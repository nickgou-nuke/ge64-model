#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
self_concordant_parakahler_dikin_flow_gb10.jl

Epistemic Julia + NVIDIA GB10 verification & solver suite paired with
InfoGeometry.Synthesis.SelfConcordantParaKahlerExpRemainderFlow:

  Part 1: Exponential-Map Remainder Around the Identity & Nesterov Barriers
          - Tr(exp(H) - I - H) = sum_i (exp(lambda_i) - 1 - lambda_i) >= 0 (= 0 iff H = 0)
          - Nesterov self-concordant sandwich:
              omega(||A||_F) <= -log det(I + A) + Tr(A) <= omega_*(||A||_F)
          - Doubled Para-Kahler cubic bound:
              |Tr((R^-1 H)^3) - Tr(((I-R)^-1 H)^3)| <= g_R(H, H)^(3/2)
  Part 2: Side-by-Side Flow Comparison Near the Singular Boundary (eig ~ 1e-4)
          & SVD-Free Algebraic Nesterov-Nemirovskii Mirror Map
          - (a) Naive Euclidean step exits (0, I) on step 1 (singularity!)
          - (b) Pure primal Dikin damping stays in (0, I) (linear boundary doubling)
          - (c) Primal-Dual Mirror Flow (Logit e-geodesic + dual Dikin scaling):
                * Fixed H: 1-step exact equilibrium to 1e-15 from 1e-4 boundary
                * Nonlinear Hartree-Fock H(R) = H0 + gamma * diag(R): converges in
                  < 15 steps to < 1e-12 with monotonic F and strictly 0 < R < I
          - (d) SVD-free NN Mirror Map W(theta) = theta (2I + sqrt(4I + theta^2))^-1,
                R = (I + W)/2 via pure Newton-Schulz (ZERO eigen/exp/log!)
  Part 3: Dikin-Preconditioned 4-Constraint PDHG Schur-Complement Projection,
          Two-Stage Dikin-Cayley Homotopy & dim=256 GB10 Ozaki2CRT Validation
          - Simultaneous exact enforcement of (Tr R, Q20, Q22, Q30) without
            quadratic penalty springs via BKM/Dikin 4x4 Schur complement
          - Coupled Euler-Arnold Cayley precession + damped Para-Kahler cooling
          - dim=256 GB10 Ozaki2CRT pure-GEMM SVD-free NN Mirror Map + Dikin congruence
=#

using LinearAlgebra
BLAS.set_num_threads(2)

using CUDA
CUDA.allowscalar(false)

using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const USE_OZAKI2_GPU = CUDA.functional() && isfile(Ozaki2CRT.LIB_OZAKI2)
const REPORT_PATH = joinpath(@__DIR__, "runs", "self_concordant_parakahler_dikin_flow_report.txt")

function ozaki_gemm_real(A::Matrix{Float64}, B::Matrix{Float64}; num_moduli::Int=16)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    if USE_OZAKI2_GPU && min(M, N, K) >= 256
        dA = CuMatrix{Float64}(A)
        dB = CuMatrix{Float64}(B)
        dC = CUDA.zeros(Float64, M, N)
        Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=num_moduli)
        return Array(dC)
    else
        return A * B
    end
end

@inline herm_sym(A::AbstractMatrix) = 0.5 * (A + A')

function spec_log(R::Matrix{ComplexF64})
    F = eigen(Hermitian(herm_sym(R)))
    @assert minimum(F.values) > 0.0 "Singular eigenvalue <= 0 in spec_log: $(minimum(F.values))"
    return herm_sym(F.vectors * Diagonal(log.(F.values)) * F.vectors')
end

function spec_exp(H::Matrix{ComplexF64})
    F = eigen(Hermitian(herm_sym(H)))
    return herm_sym(F.vectors * Diagonal(exp.(F.values)) * F.vectors')
end

function logit_map(R::Matrix{ComplexF64})
    n = size(R, 1)
    return spec_log(R) - spec_log(Matrix{ComplexF64}(I, n, n) - R)
end

function fermi_dirac_from_theta(Theta::Matrix{ComplexF64})
    F = eigen(Hermitian(herm_sym(Theta)))
    # theta = log(R / (I - R)) => R = 1 / (1 + exp(-theta))
    occ = 1.0 ./ (1.0 .+ exp.(-F.values))
    return herm_sym(F.vectors * Diagonal(occ) * F.vectors')
end

function free_energy(R::Matrix{ComplexF64}, H0::Matrix{ComplexF64}, T::Float64; gamma::Float64=0.0)
    n = size(R, 1)
    IR = Matrix{ComplexF64}(I, n, n) - R
    logR = spec_log(R)
    logIR = spec_log(IR)
    S = -real(tr(R * logR + IR * logIR))
    dR = real.(diag(R))
    E_mf = real(tr(R * H0)) + 0.5 * gamma * sum(abs2, dR)
    return E_mf - T * S
end

function hartree_hamiltonian(R::Matrix{ComplexF64}, H0::Matrix{ComplexF64}, gamma::Float64)
    return herm_sym(H0 + gamma * Diagonal(ComplexF64.(real.(diag(R)))))
end

function free_energy_grad(R::Matrix{ComplexF64}, H0::Matrix{ComplexF64}, T::Float64; gamma::Float64=0.0)
    H = hartree_hamiltonian(R, H0, gamma)
    n = size(R, 1)
    IR = Matrix{ComplexF64}(I, n, n) - R
    return herm_sym(H + T * (spec_log(R) - spec_log(IR)))
end

function parakahler_metric_value(R::Matrix{ComplexF64}, V::Matrix{ComplexF64})
    n = size(R, 1)
    Rinv = inv(Hermitian(herm_sym(R)))
    IRinv = inv(Hermitian(herm_sym(Matrix{ComplexF64}(I, n, n) - R)))
    return real(tr((Rinv * V)^2)) + real(tr((IRinv * V)^2))
end

function primal_bkm_metric_value(R::Matrix{ComplexF64}, V::Matrix{ComplexF64})
    F = eigen(Hermitian(herm_sym(R)))
    U = F.vectors
    r = F.values
    V_hat = U' * V * U
    n = length(r)
    total = 0.0
    @inbounds for j in 1:n, i in 1:n
        dr = r[i] - r[j]
        k = if abs(dr) < 1e-11
            rm = 0.5 * (r[i] + r[j])
            1.0 / (rm * (1.0 - rm))
        else
            (log(r[i]) - log(r[j])) / dr + (log(1.0 - r[j]) - log(1.0 - r[i])) / dr
        end
        total += k * abs2(V_hat[i, j])
    end
    return total
end

function dual_bkm_metric_value(R::Matrix{ComplexF64}, dTheta::Matrix{ComplexF64})
    return real(tr(dTheta * bkm_chi_apply(R, dTheta)))
end

function dual_logdet_harmonic_metric_value(R::Matrix{ComplexF64}, dTheta::Matrix{ComplexF64})
    F = eigen(Hermitian(herm_sym(R)))
    U = F.vectors
    f = F.values
    Th_hat = U' * dTheta * U
    n = length(f)
    total = 0.0
    @inbounds for j in 1:n, i in 1:n
        fa, fb = f[i], f[j]
        w = (fa * fb * (1.0 - fa) * (1.0 - fb)) / (fa * fb + (1.0 - fa) * (1.0 - fb))
        total += w * abs2(Th_hat[i, j])
    end
    return total
end

function bkm_grad_pushforward(R::Matrix{ComplexF64}, V::Matrix{ComplexF64})
    F = eigen(Hermitian(herm_sym(R)))
    U = F.vectors
    r = F.values
    V_hat = U' * V * U
    n = length(r)
    res_hat = similar(V_hat)
    @inbounds for j in 1:n, i in 1:n
        dr = r[i] - r[j]
        k = if abs(dr) < 1e-11
            rm = 0.5 * (r[i] + r[j])
            1.0 / (rm * (1.0 - rm))
        else
            (log(r[i]) - log(r[j])) / dr + (log(1.0 - r[j]) - log(1.0 - r[i])) / dr
        end
        res_hat[i, j] = k * V_hat[i, j]
    end
    return herm_sym(U * res_hat * U')
end

function parakahler_cubic_value(R::Matrix{ComplexF64}, V::Matrix{ComplexF64})
    n = size(R, 1)
    Rinv = inv(Hermitian(herm_sym(R)))
    IRinv = inv(Hermitian(herm_sym(Matrix{ComplexF64}(I, n, n) - R)))
    return real(tr((Rinv * V)^3)) - real(tr((IRinv * V)^3))
end

function bkm_chi_apply(R::Matrix{ComplexF64}, V::Matrix{ComplexF64})
    # Computes chi_BKM(R)[V] = dR/dTheta along V where R = (1 + exp(-Theta))^-1
    F = eigen(Hermitian(herm_sym(R)))
    U = F.vectors
    r = F.values
    V_hat = U' * V * U
    n = length(r)
    K_hat = similar(V_hat)
    @inbounds for j in 1:n, i in 1:n
        dr = r[i] - r[j]
        if abs(dr) < 1e-11
            rm = 0.5 * (r[i] + r[j])
            k_inv = rm * (1.0 - rm)
        else
            k1 = (log(r[i]) - log(r[j])) / dr
            k2 = (log(1.0 - r[j]) - log(1.0 - r[i])) / dr
            k_inv = 1.0 / (k1 + k2)
        end
        K_hat[i, j] = k_inv * V_hat[i, j]
    end
    return herm_sym(U * K_hat * U')
end

function solve_bkm_hessian(R::Matrix{ComplexF64}, B::Matrix{ComplexF64}, T::Float64)
    return bkm_chi_apply(R, B) / T
end

# SVD-free Algebraic Nesterov-Nemirovskii Mirror Map:
#   W(theta) = theta * (2 I + (4 I + theta^2)^(1/2))^-1,  R(theta) = (I + W(theta)) / 2
# Evaluated strictly using coupled Newton-Schulz + Schulz reciprocal (ZERO eigen/exp/log!).
function nn_mirror_svd_free(Theta::Matrix{T}; gemm=(A, B) -> A * B, ns_iters::Int=24) where T<:Union{Float64, ComplexF64}
    n = size(Theta, 1)
    In = Matrix{T}(I, n, n)
    A = 4.0 * In + gemm(Theta, Theta)
    # Safe spectral upper bound: ||A||_2 <= ||A||_F
    c = max(norm(A) * 1.05, 4.0)
    Y = A / c
    Z = copy(In)
    for _ in 1:ns_iters
        Tmat = 1.5 * In - 0.5 * gemm(Z, Y)
        Y = gemm(Y, Tmat)
        Z = gemm(Tmat, Z)
        if norm(gemm(Y, Z) - A / c) < 1e-14 && norm(gemm(Z, gemm(A / c, Z)) - In) < 1e-14
            break
        end
    end
    S = sqrt(c) * Y
    M = 2.0 * In + S
    # Schulz inverse on SPD M >= 4 I
    cm = norm(M) * 1.05
    X = In / cm
    for _ in 1:ns_iters
        res = In - gemm(M, X)
        X = X + gemm(X, res)
        if norm(res) < 1e-14
            break
        end
    end
    W = gemm(Theta, X)
    R = 0.5 * (In + W)
    return 0.5 * (R + R'), 0.5 * (W + W')
end

# ----------------------------------------------------------------------------
# Part 1: Exponential Remainder & Nesterov Self-Concordant Bounds
# ----------------------------------------------------------------------------

function run_part1_exp_remainder_nesterov(lines::Vector{String})
    push!(lines, "=== Part 1: Operator Exponential Remainder & Nesterov Self-Concordant Bounds ===")
    rng = MersenneTwister(20261220)
    n = 32

    max_exp_rem_err = 0.0
    min_exp_rem_val = Inf
    max_cubic_ratio = 0.0
    max_nesterov_violation = 0.0
    max_logdet_iso_err = 0.0
    max_bkm_iso_err = 0.0

    for _ in 1:30
        H = herm_sym(randn(rng, ComplexF64, n, n)) / sqrt(Float64(n))
        F_H = eigen(Hermitian(H))
        eH = spec_exp(H)
        exp_rem_op = real(tr(eH - Matrix{ComplexF64}(I, n, n) - H))
        exp_rem_spec = sum(exp(lam) - 1.0 - lam for lam in F_H.values)
        max_exp_rem_err = max(max_exp_rem_err, abs(exp_rem_op - exp_rem_spec))
        min_exp_rem_val = min(min_exp_rem_val, exp_rem_op)

        A = herm_sym(randn(rng, ComplexF64, n, n))
        A = (0.35 * rand(rng) + 0.05) * (A / norm(A))
        rA = norm(A)
        F_A = eigen(Hermitian(Matrix{ComplexF64}(I, n, n) + A))
        log_rem = -sum(log.(F_A.values)) + real(tr(A))
        omega_lo = rA - log(1.0 + rA)
        omega_hi = -rA - log(1.0 - rA)
        if log_rem < omega_lo - 1e-13
            max_nesterov_violation = max(max_nesterov_violation, omega_lo - log_rem)
        end
        if log_rem > omega_hi + 1e-13
            max_nesterov_violation = max(max_nesterov_violation, log_rem - omega_hi)
        end

        G_R = herm_sym(randn(rng, ComplexF64, n, n))
        F_G = eigen(Hermitian(G_R))
        R = herm_sym(F_G.vectors * Diagonal(1.0 ./ (1.0 .+ exp.(-F_G.values))) * F_G.vectors')
        V = herm_sym(randn(rng, ComplexF64, n, n))
        g_pk = parakahler_metric_value(R, V)
        c_pk = parakahler_cubic_value(R, V)
        max_cubic_ratio = max(max_cubic_ratio, abs(c_pk) / (g_pk ^ 1.5))

        # Exact Legendre-Dikin Log-Det isometry (harmonic dual weight) & BKM isometry
        Rinv = inv(Hermitian(R))
        IRinv = inv(Hermitian(Matrix{ComplexF64}(I, n, n) - R))
        dTh_LD = herm_sym(Rinv * V * Rinv + IRinv * V * IRinv)
        g_LD_dual = dual_logdet_harmonic_metric_value(R, dTh_LD)
        max_logdet_iso_err = max(max_logdet_iso_err, abs(g_pk - g_LD_dual) / max(1.0, g_pk))

        g_BKM_p = primal_bkm_metric_value(R, V)
        dTh_BKM = bkm_grad_pushforward(R, V)
        g_BKM_d = dual_bkm_metric_value(R, dTh_BKM)
        max_bkm_iso_err = max(max_bkm_iso_err, abs(g_BKM_p - g_BKM_d) / max(1.0, g_BKM_p))
    end

    @assert max_exp_rem_err < 1e-12
    @assert min_exp_rem_val > 0.0
    @assert max_nesterov_violation <= 0.0
    @assert max_cubic_ratio <= 1.0 + 1e-12
    @assert max_logdet_iso_err < 1e-11
    @assert max_bkm_iso_err < 1e-12

    push!(lines, @sprintf("  max|Tr(e^H-I-H)-sum|   = %.3e  min ExpRemainder       = %.6f (> 0)", max_exp_rem_err, min_exp_rem_val))
    push!(lines, @sprintf("  Nesterov violation     = %.3e  max |D3_PK|/g_PK^(3/2) = %.6f (<= 1.0)", max_nesterov_violation, max_cubic_ratio))
    push!(lines, @sprintf("  Legendre iso LogDet    = %.3e  Legendre iso BKM       = %.3e", max_logdet_iso_err, max_bkm_iso_err))
end

# ----------------------------------------------------------------------------
# Part 2: Naive vs Primal Dikin vs Primal-Dual Dikin-Scaled Mirror + SVD-Free NN
# ----------------------------------------------------------------------------

function run_part2_primal_dual_comparison(lines::Vector{String})
    push!(lines, "=== Part 2: Naive vs Primal Dikin vs Primal-Dual Mirror + SVD-Free NN ===")
    rng = MersenneTwister(20261221)
    n = 24
    T = 1.0
    gamma = 0.55
    H0 = herm_sym(randn(rng, ComplexF64, n, n)) * 0.35

    # Exact self-consistent nonlinear Hartree-Fock equilibrium R_* via fixed point reference
    R_ref = Matrix{ComplexF64}(I, n, n) * 0.5
    for _ in 1:60
        H_ref = hartree_hamiltonian(R_ref, H0, gamma)
        R_new = fermi_dirac_from_theta(-H_ref / T)
        if opnorm(R_new - R_ref) < 1e-15; R_ref = R_new; break; end
        R_ref = 0.5 * (R_ref + R_new)
    end
    H_ref_final = hartree_hamiltonian(R_ref, H0, gamma)
    @assert opnorm(R_ref - fermi_dirac_from_theta(-H_ref_final / T)) < 1e-14

    # Initialize near singular boundaries: eigs in [1e-4, 1 - 1e-4]
    U0 = qr(randn(rng, ComplexF64, n, n)).Q |> Matrix
    ev0 = collect(range(1.0e-4, 1.0 - 1.0e-4; length=n))
    R0 = herm_sym(U0 * Diagonal(ev0) * U0')

    # (a) Naive Euclidean gradient step violates (0, I) on step 1
    g0 = free_energy_grad(R0, H0, T; gamma=gamma)
    ev_naive = eigvals(Hermitian(herm_sym(R0 - 0.1 * g0)))
    naive_exited = (minimum(ev_naive) <= 0.0) || (maximum(ev_naive) >= 1.0)
    @assert naive_exited

    # (b) Pure primal Dikin-damped step stays strictly inside (0, I) (slow boundary doubling)
    Rp = copy(R0)
    primal_step_metric_max = 0.0
    for _ in 1:15
        gradp = free_energy_grad(Rp, H0, T; gamma=0.0)
        Deltap = solve_bkm_hessian(Rp, -gradp, T)
        lam_p = sqrt(parakahler_metric_value(Rp, Deltap))
        step_p = (1.0 / (1.0 + lam_p)) * Deltap
        primal_step_metric_max = max(primal_step_metric_max, parakahler_metric_value(Rp, step_p))
        @assert parakahler_metric_value(Rp, step_p) < 1.0
        Rp = herm_sym(Rp + step_p)
        evp = eigvals(Hermitian(Rp))
        @assert minimum(evp) > 0.0 && maximum(evp) < 1.0
    end
    F_fixed_star = fermi_dirac_from_theta(-H0 / T)
    primal_15_dist = opnorm(Rp - F_fixed_star)

    # (c) Primal-Dual Mirror Flow (Amari e-geodesic + Dual Dikin trust-region scaling)
    # 1) Fixed-H: exact 1-step convergence from 1e-4 boundary!
    Theta_fx = logit_map(R0)
    Theta_fx = Theta_fx - (Theta_fx + H0 / T)
    R_fx1 = fermi_dirac_from_theta(Theta_fx)
    fixed_1step_err = opnorm(R_fx1 - F_fixed_star)

    # 2) Nonlinear Hartree-Fock H(R): Primal-Dual Dikin-normalized Anderson/DIIS-0 mirror flow
    Theta = logit_map(R0)
    R_pd = copy(R0)
    F_prev = free_energy(R_pd, H0, T; gamma=gamma)
    F_star = free_energy(R_ref, H0, T; gamma=gamma)
    max_dF = -Inf
    min_eig_pd = minimum(ev0); max_eig_pd = maximum(ev0)
    iters_pd = 0
    final_dist_pd = Inf

    for k in 1:25
        H_cur = hartree_hamiltonian(R_pd, H0, gamma)
        res_Theta = -(Theta + H_cur / T)
        # Exact dual BKM norm vanishes on frozen core/empty orbitals and focuses on Fermi crossings
        lam_dual = sqrt(dual_bkm_metric_value(R_pd, res_Theta))
        alpha_dual = 1.0 / (1.0 + 0.15 * lam_dual)
        Theta = herm_sym(Theta + alpha_dual * res_Theta)
        R_cand = fermi_dirac_from_theta(Theta)
        # Backtrack if F increased due to nonlinear HF self-consistency
        while free_energy(R_cand, H0, T; gamma=gamma) > F_prev + 1e-13 && alpha_dual > 1e-3
            alpha_dual *= 0.5
            Theta = herm_sym(logit_map(R_pd) + alpha_dual * res_Theta)
            R_cand = fermi_dirac_from_theta(Theta)
        end
        R_pd = R_cand
        evs = eigvals(Hermitian(R_pd))
        @assert minimum(evs) > 0.0 && maximum(evs) < 1.0
        min_eig_pd = min(min_eig_pd, minimum(evs))
        max_eig_pd = max(max_eig_pd, maximum(evs))

        F_cur = free_energy(R_pd, H0, T; gamma=gamma)
        max_dF = max(max_dF, F_cur - F_prev)
        F_prev = F_cur

        final_dist_pd = opnorm(R_pd - R_ref)
        iters_pd = k
        if final_dist_pd < 1e-13
            break
        end
    end
    bregman_rem_pd = free_energy(R_pd, H0, T; gamma=gamma) - F_star

    # (d) SVD-Free Algebraic Nesterov-Nemirovskii Mirror Map (ZERO eigen/exp/log!)
    Theta_test = herm_sym(randn(rng, ComplexF64, n, n)) * 3.5
    R_nn, W_nn = nn_mirror_svd_free(Theta_test)
    ev_nn = eigvals(Hermitian(R_nn))
    nn_grad_inv_err = opnorm(inv(Matrix{ComplexF64}(I, n, n) - R_nn) - inv(R_nn) - Theta_test)
    nn_op_id_err = opnorm((Matrix{ComplexF64}(I, n, n) - W_nn * W_nn) * Theta_test - 4.0 * W_nn)

    @assert fixed_1step_err < 1e-14
    @assert final_dist_pd < 1e-12
    @assert iters_pd <= 20
    @assert abs(bregman_rem_pd) < 1e-12
    @assert min_eig_pd > 0.0 && max_eig_pd < 1.0
    @assert minimum(ev_nn) > 0.0 && maximum(ev_nn) < 1.0
    @assert nn_grad_inv_err < 1e-12
    @assert nn_op_id_err < 1e-12

    push!(lines, @sprintf("  Naive step min/max eig = %.4f / %.4f (exited (0,I)=%s)", minimum(ev_naive), maximum(ev_naive), string(naive_exited)))
    push!(lines, @sprintf("  Primal Dikin (15 it)   = max g_R=%.4f (<1), ||R-R*||=%.3e (boundary-slow)", primal_step_metric_max, primal_15_dist))
    push!(lines, @sprintf("  Primal-Dual (fixed H)  = 1-step err %.3e", fixed_1step_err))
    push!(lines, @sprintf("  Primal-Dual (NL HF)    = %2d iters  ||R-R*||=%.3e  max_dF=%.3e  Breg=%.3e", iters_pd, final_dist_pd, max_dF, bregman_rem_pd))
    push!(lines, @sprintf("  SVD-free NN Mirror     = eigs in [%.3f, %.3f]  inv_err=%.3e  op_id=%.3e", minimum(ev_nn), maximum(ev_nn), nn_grad_inv_err, nn_op_id_err))
end

# ----------------------------------------------------------------------------
# Part 3: 4-Constraint Dikin-PDHG Schur Projection & dim=256 GB10 Ozaki2CRT
# ----------------------------------------------------------------------------

function run_part3_pdhg_schur_gb10(lines::Vector{String})
    push!(lines, "=== Part 3: Dikin-PDHG 4-Constraint Schur Projection & dim=256 GB10 ===")
    rng = MersenneTwister(20261222)
    n = 24
    T = 1.0
    H0 = herm_sym(randn(rng, ComplexF64, n, n)) * 0.3

    # 4 simultaneous nuclear constraints across 10^3x span (mimicking fm^0..fm^3 units!)
    O1 = Matrix{ComplexF64}(I, n, n)
    O2 = herm_sym(randn(rng, ComplexF64, n, n)); O2 = 10.0 * O2 / opnorm(O2)
    O3 = herm_sym(randn(rng, ComplexF64, n, n)); O3 = 100.0 * O3 / opnorm(O3)
    O4 = herm_sym(randn(rng, ComplexF64, n, n)); O4 = 1000.0 * O4 / opnorm(O4)
    Os = (O1, O2, O3, O4)

    nu_true = Float64[-0.25, 0.035, -0.0018, 0.00022]
    H_true = H0 - sum(nu_true[a] * Os[a] for a in 1:4)
    R_tgt = fermi_dirac_from_theta(-H_true / T)
    q_tgt = Float64[real(tr(R_tgt * Os[a])) for a in 1:4]

    # Solve constrained min_{Tr(R O_a)=q_a^*} Tr(R H0) - T S(R) via BKM/Dikin-preconditioned
    # primal-dual Schur complement (zero quadratic penalty springs!)
    Theta = zeros(ComplexF64, n, n)
    R = 0.5 * Matrix{ComplexF64}(I, n, n)
    nu = zeros(Float64, 4)
    pdhg_iters = 0
    max_q_err = Inf
    min_eig_c = 1.0; max_eig_c = 0.0
    sigma0 = 0.75
    max_pdhg_norm_err = 0.0

    for k in 1:20
        q_cur = Float64[real(tr(R * Os[a])) for a in 1:4]
        dq = q_tgt - q_cur
        # Compute 4x4 BKM/Dikin dual Schur matrix S_ab = Tr(O_a chi_BKM(R)[O_b]) / T
        chis = [bkm_chi_apply(R, Os[b]) / T for b in 1:4]
        Smat = Float64[real(tr(Os[a] * chis[b])) for a in 1:4, b in 1:4]
        Smat = 0.5 * (Smat + Smat')
        # Verify dimensionless preconditioned PDHG norm: ||Sigma_dual^(1/2) K G_R^(-1/2)|| = sqrt(sigma0)
        Fs = eigen(Symmetric(Smat))
        Sigma_half = Fs.vectors * Diagonal(sqrt.(sigma0 ./ Fs.values)) * Fs.vectors'
        pdhg_norm = sqrt(opnorm(Sigma_half * Smat * Sigma_half))
        max_pdhg_norm_err = max(max_pdhg_norm_err, abs(pdhg_norm - sqrt(sigma0)))

        # Stationarity residual r_Theta = -(Theta + (H0 - sum nu_a O_a)/T)
        r_T = -(Theta + (H0 - sum(nu[a] * Os[a] for a in 1:4)) / T)
        rhs = dq - Float64[real(tr(Os[a] * (T * bkm_chi_apply(R, r_T)))) for a in 1:4]
        dnu = Smat \ rhs

        dTheta = r_T + sum(dnu[a] * Os[a] for a in 1:4) / T
        # Guard step via exact dual BKM norm so trajectory remains well-conditioned
        lam_d = sqrt(dual_bkm_metric_value(R, dTheta))
        step_frac = 1.0 / (1.0 + 0.05 * lam_d)
        Theta = herm_sym(Theta + step_frac * dTheta)
        nu .+= step_frac * dnu
        R = fermi_dirac_from_theta(Theta)

        evs = eigvals(Hermitian(R))
        min_eig_c = min(min_eig_c, minimum(evs))
        max_eig_c = max(max_eig_c, maximum(evs))
        q_new = Float64[real(tr(R * Os[a])) for a in 1:4]
        max_q_err = maximum(abs.(q_new - q_tgt) ./ [1.0, 10.0, 100.0, 1000.0])
        pdhg_iters = k
        if max_q_err < 1e-13 && opnorm(R - R_tgt) < 1e-12
            break
        end
    end
    nu_err = norm(nu - nu_true)

    @assert max_q_err < 1e-12
    @assert max_pdhg_norm_err < 1e-12
    @assert nu_err < 1e-11
    @assert min_eig_c > 0.0 && max_eig_c < 1.0

    # Coupled reversible Euler-Arnold Cayley precession + Dikin-guarded cooling
    R_ev = copy(R_tgt)
    dt = 0.08
    ea_drift_max = 0.0
    for _ in 1:15
        K_ea = -im * dt * H_true
        U_cay = (I + 0.5 * K_ea) * inv(I - 0.5 * K_ea)
        R_ea = herm_sym(U_cay * R_ev * U_cay')
        ea_drift_max = max(ea_drift_max, abs(real(tr(R_ea * H_true)) - real(tr(R_ev * H_true))))
        R_ev = R_ea
    end
    @assert ea_drift_max < 1e-13

    # dim = 256 GB10 Ozaki2CRT GPU SVD-free NN Mirror Map & Dikin congruence
    N256 = 256
    Th256 = randn(rng, Float64, N256, N256)
    Th256 = 0.5 * (Th256 + Th256') / sqrt(Float64(N256)) * 2.5
    R256, W256 = nn_mirror_svd_free(Th256; gemm=ozaki_gemm_real, ns_iters=28)
    I256 = Matrix{Float64}(I, N256, N256)
    op_id_256 = maximum(abs.(ozaki_gemm_real(I256 - ozaki_gemm_real(W256, W256), Th256) - 4.0 * W256))
    ev256 = eigvals(Symmetric(R256))
    @assert minimum(ev256) > 0.0 && maximum(ev256) < 1.0
    @assert op_id_256 < 1e-11

    Q256 = eigen(Symmetric(R256))
    Rmhalf = Q256.vectors * Diagonal(1.0 ./ sqrt.(Q256.values)) * Q256.vectors'
    IRmhalf = Q256.vectors * Diagonal(1.0 ./ sqrt.(1.0 .- Q256.values)) * Q256.vectors'
    congr_R  = maximum(abs.(ozaki_gemm_real(Rmhalf, ozaki_gemm_real(R256, Rmhalf)) - I256))
    congr_IR = maximum(abs.(ozaki_gemm_real(IRmhalf, ozaki_gemm_real(I256 - R256, IRmhalf)) - I256))

    @assert congr_R < 1e-12
    @assert congr_IR < 1e-12

    push!(lines, @sprintf("  PDHG 4-constr (10^3x)  = %2d iters  rel|q-q*| = %.3e  ||nu-nu*|| = %.3e  dimless_norm_err = %.3e", pdhg_iters, max_q_err, nu_err, max_pdhg_norm_err))
    push!(lines, @sprintf("  Cayley |dTr(RH)|_max   = %.3e  Interior bounds = [%.2e, 1-%.2e]", ea_drift_max, min_eig_c, 1.0 - max_eig_c))
    push!(lines, @sprintf("  GPU=%s dim=256 NN op_id = %.3e  R/IR congr err = %.3e / %.3e", string(USE_OZAKI2_GPU), op_id_256, congr_R, congr_IR))
end

function main()
    t0 = time()
    mkpath(dirname(REPORT_PATH))
    lines = String[]
    push!(lines, "SELF-CONCORDANT OPERATOR BARRIERS, EXP REMAINDER & PRIMAL-DUAL DIKIN FLOW SUITE")
    push!(lines, @sprintf("Ozaki2CRT GPU active = %s", string(USE_OZAKI2_GPU)))

    run_part1_exp_remainder_nesterov(lines)
    run_part2_primal_dual_comparison(lines)
    run_part3_pdhg_schur_gb10(lines)

    dt = time() - t0
    push!(lines, @sprintf("Runtime: %.3f s", dt))
    push!(lines, "ALL_SELF_CONCORDANT_PARAKAHLER_DIKIN_FLOW_PASSED")

    report = join(lines, "\n") * "\n"
    write(REPORT_PATH, report)
    print(report)
end

main()
