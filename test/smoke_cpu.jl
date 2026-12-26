#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
Zero-Dependency CPU Smoke Test (< 10s, standard FP64 CPU, zero CUDA required)
Reproduces the 5 core algebraic & numerical solver pillars of InfoGeometry--Ge64:
  1. 15-Prime Centered INT8 CRT GEMM (Ozaki-II exact reference reconstruction)
  2. Two-Stage Range-Projected SVD-Free Hill-Wheeler Whitening (n=48, rank=36, k+=1e4)
  3. Index-2 Spurious 1- Center-of-Mass Jordan Block Drazin Decoupling
  4. Self-Concordant Para-Kahler Dikin, SVD-Free NN Mirror Map & 4x4 Schur-PDHG
  5. Dual-Number (eps^2 = 0) NL3 Rearrangement & [2/2] Pade-Cayley SO(2M) Propagation
=#

using LinearAlgebra
using Printf
using Random

@inline herm(A::AbstractMatrix) = 0.5 * (A + A')

# ============================================================================
# 1. 15-Prime Centered INT8 CRT GEMM (Ozaki-II Reference Reconstruction)
# ============================================================================

function check_crt_gemm()
    rng = MersenneTwister(101)
    n = 32
    primes = Int128[251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173]
    M_prod = prod(primes)
    scale = Float64(1 << 50)

    A = randn(rng, n, n)
    B = randn(rng, n, n)
    Ai = round.(Int128, A .* scale)
    Bi = round.(Int128, B .* scale)

    # Garner / CRT coefficients
    C_crt = zeros(Int128, n, n)
    for p in primes
        Mp = M_prod ÷ p
        invMp = invmod(Mp, p)
        Ap = mod.(Ai, p)
        Bp = mod.(Bi, p)
        Cp = mod.(Ap * Bp, p)
        # Map into centered residue and accumulate mod M_prod
        coeff = mod.(Cp .* invMp, p) .* Mp
        C_crt .= mod.(C_crt .+ coeff, M_prod)
    end
    halfM = M_prod ÷ 2
    C_signed = ifelse.(C_crt .> halfM, C_crt .- M_prod, C_crt)
    C_rec = Float64.(C_signed) ./ (scale * scale)

    rel_err = opnorm(C_rec - A * B) / opnorm(A * B)
    @assert rel_err < 1e-14 "CRT GEMM rel_err = $rel_err"
    return rel_err
end

# ============================================================================
# 2. Two-Stage Range-Projected SVD-Free Hill-Wheeler Whitening (k+ = 1e4)
# ============================================================================

function check_range_projected_whitening()
    rng = MersenneTwister(202)
    n = 48; r = 36
    Q = qr(randn(rng, n, r)).Q[:, 1:r] |> Matrix
    U_r = qr(randn(rng, r, r)).Q |> Matrix
    svals = exp.(range(log(1.0), log(1e-4); length=r)) # k+ = 1e4
    N = herm((Q * U_r) * Diagonal(svals) * (Q * U_r)')
    P_exact = herm(Q * Q')

    # Stage 1: Drazin-Schulz range projector P = N^+ N via scaled fixed point
    c_n = opnorm(N, 1) * 1.05
    A = herm(N / c_n)
    X = copy(A)
    for _ in 1:45
        X = herm(X * (2.0 * I - A * X))
        P_cur = herm(A * X)
        if opnorm(P_cur * P_cur - P_cur) < 1e-11 && opnorm(P_cur * A - A) < 1e-11
            break
        end
    end
    P = herm(A * X)
    for _ in 1:2
        P = herm(3.0 * (P * P) - 2.0 * (P * P * P))
    end
    proj_idem = opnorm(P * P - P)

    # Stage 2: Range-projected coupled Newton-Schulz (exact ozaki2_hill_wheeler_whiten algorithm)
    beta = opnorm(N) * 1.05
    Y = N / beta
    Z = copy(P)
    for _ in 1:45
        Tmat = 0.5 .* (3.0 .* P .- Z * Y)
        Yn = Y * Tmat
        Zn = Tmat * Z
        rd = norm(Zn - Z) / max(1.0, norm(Zn))
        Y = Yn
        Z = Zn
        if rd <= 1e-12
            break
        end
    end
    W = herm(Z / sqrt(beta))
    wnw_err = opnorm(herm(W * N * W) - P)

    # Compare generalized Rayleigh eigenvalues of H on Range(P)
    H = herm(randn(rng, n, n))
    H_w = herm(W * H * W)
    eigs_w = sort(real.(eigvals(Hermitian(H_w))))
    # Nonzero r modes correspond to exact generalized eigenproblem on span(Q)
    H_sub = herm(U_r * Diagonal(1.0 ./ sqrt.(svals)) * (U_r' * Q' * H * Q * U_r) * Diagonal(1.0 ./ sqrt.(svals)) * U_r')
    eigs_exact = sort(vcat(zeros(n - r), eigvals(Hermitian(H_sub))))
    eig_err = maximum(abs.(eigs_w - eigs_exact)) / max(1.0, maximum(abs, eigs_exact))

    @assert proj_idem < 1e-12 "proj_idem = $proj_idem"
    @assert wnw_err < 1e-10 "wnw_err = $wnw_err"
    @assert eig_err < 1e-12 "rel_eig_err = $eig_err"
    return (proj_idem=proj_idem, wnw_err=wnw_err, eig_err=eig_err)
end

# ============================================================================
# 3. Index-2 Spurious 1- CM Jordan Block Drazin Decoupling
# ============================================================================

function check_index2_cm_drazin()
    rng = MersenneTwister(303)
    m_phys = 14
    dim = m_phys + 2
    # Exact Krein-symplectic QRPA generator M with a 2x2 nilpotent CM Jordan block [0 1/M_tot; 0 0]
    M_tot = 208.0
    J_cm = [0.0 1.0/M_tot; 0.0 0.0]
    omega_phys = collect(range(2.5, 16.0; length=m_phys))
    B_phys = Diagonal(omega_phys)
    M_diag = zeros(Float64, dim, dim)
    M_diag[1:2, 1:2] .= J_cm
    M_diag[3:end, 3:end] .= B_phys

    S = randn(rng, dim, dim) * 0.15 + Matrix{Float64}(I, dim, dim)
    Sinv = inv(S)
    M = S * M_diag * Sinv
    P_cm = S[:, 1]
    X_cm = S[:, 2]

    # Verify Jordan block relation: M * P_cm = 0, M * X_cm = P_cm / M_tot, M^2 * X_cm = 0
    @assert norm(M * P_cm) < 1e-13
    @assert norm(M * X_cm - P_cm / M_tot) < 1e-13
    @assert norm((M * M) * X_cm) < 1e-13

    # Drazin-Schulz on A = M^2 directly annihilates index-2 Jordan block
    A = M * M
    alpha = 1.0 / (opnorm(A, 1)^2 + 1.0)
    X_d = alpha * A
    for _ in 1:60
        X_d = X_d * (2.0 * Matrix{Float64}(I, dim, dim) - A * X_d)
        if norm((A * X_d)^2 - A * X_d) < 1e-13 && norm(A * X_d * A - A) < 1e-13
            break
        end
    end
    Pi_phys = A * X_d
    cm_p_leak = norm(Pi_phys * P_cm)
    cm_x_leak = norm(Pi_phys * X_cm)

    # Physical eigenvalues in projected subspace match omega_phys cleanly
    eigs_proj = sort(real.(eigvals(Pi_phys * M * Pi_phys)))
    eigs_nz = filter(v -> abs(v) > 0.5, eigs_proj)
    omega_err = maximum(abs.(eigs_nz - omega_phys))

    @assert cm_p_leak < 1e-12
    @assert cm_x_leak < 1e-12
    @assert omega_err < 1e-12
    return (cm_p_leak=cm_p_leak, cm_x_leak=cm_x_leak, omega_err=omega_err)
end

# ============================================================================
# 4. Self-Concordant Para-Kahler Dikin, SVD-Free NN Mirror & 4x4 Schur-PDHG
# ============================================================================

function check_dikin_primal_dual_pdhg()
    rng = MersenneTwister(404)
    n = 16; T = 1.0; gamma = 0.55
    H0 = herm(randn(rng, ComplexF64, n, n)) * 0.35

    spec_log(R) = (F = eigen(Hermitian(herm(R))); herm(F.vectors * Diagonal(log.(F.values)) * F.vectors'))
    fermi_dirac(Th) = (F = eigen(Hermitian(herm(Th))); herm(F.vectors * Diagonal(1.0 ./ (1.0 .+ exp.(-F.values))) * F.vectors'))
    logit(R) = spec_log(R) - spec_log(Matrix{ComplexF64}(I, n, n) - R)
    hartree(R) = herm(H0 + gamma * Diagonal(ComplexF64.(real.(diag(R)))))

    function bkm_chi(R, V)
        F = eigen(Hermitian(herm(R))); U = F.vectors; r = F.values
        Vh = U' * V * U; Kh = similar(Vh)
        for j in 1:n, i in 1:n
            dr = r[i] - r[j]
            k_inv = abs(dr) < 1e-11 ? (0.5*(r[i]+r[j])*(1.0 - 0.5*(r[i]+r[j]))) :
                    1.0 / ((log(r[i]) - log(r[j])) / dr + (log(1.0 - r[j]) - log(1.0 - r[i])) / dr)
            Kh[i, j] = k_inv * Vh[i, j]
        end
        return herm(U * Kh * U')
    end

    # Reference NL Hartree-Fock fixed point
    R_ref = Matrix{ComplexF64}(I, n, n) * 0.5
    for _ in 1:60
        Rn = fermi_dirac(-hartree(R_ref) / T)
        if opnorm(Rn - R_ref) < 1e-15; R_ref = Rn; break; end
        R_ref = 0.5 * (R_ref + Rn)
    end

    # Boundary start eig ~ 1e-4: naive step exits (0, I); BKM primal-dual escapes in <= 20 iters
    U0 = qr(randn(rng, ComplexF64, n, n)).Q |> Matrix
    R0 = herm(U0 * Diagonal(collect(range(1e-4, 1.0 - 1e-4; length=n))) * U0')
    g0 = herm(hartree(R0) + T * logit(R0))
    ev_naive = eigvals(Hermitian(herm(R0 - 0.15 * g0)))
    @assert minimum(ev_naive) <= 0.0 || maximum(ev_naive) >= 1.0

    Theta = logit(R0); R_pd = copy(R0); iters_pd = 0; dist_pd = Inf
    for k in 1:25
        res_T = -(Theta + hartree(R_pd) / T)
        lam_d = sqrt(real(tr(res_T * bkm_chi(R_pd, res_T))))
        alpha = 1.0 / (1.0 + 0.15 * lam_d)
        Theta = herm(Theta + alpha * res_T)
        R_pd = fermi_dirac(Theta)
        evs = eigvals(Hermitian(R_pd))
        @assert minimum(evs) > 0.0 && maximum(evs) < 1.0
        dist_pd = opnorm(R_pd - R_ref)
        iters_pd = k
        if dist_pd < 1e-13; break; end
    end
    @assert dist_pd < 1e-12 && iters_pd <= 20

    # SVD-free NN Mirror Map W(Th) = Th (2I + sqrt(4I + Th^2))^-1
    Th = herm(randn(rng, ComplexF64, n, n)) * 2.5
    In = Matrix{ComplexF64}(I, n, n)
    A = 4.0 * In + Th * Th
    c = max(norm(A) * 1.05, 4.0); Y = A / c; Z = copy(In)
    for _ in 1:24
        Tm = 1.5 * In - 0.5 * (Z * Y); Y = Y * Tm; Z = Tm * Z
    end
    M = 2.0 * In + sqrt(c) * Y
    cm = norm(M) * 1.05; X = In / cm
    for _ in 1:24
        res = In - M * X; X = X + X * res
    end
    W_nn = herm(Th * X); R_nn = herm(0.5 * (In + W_nn))
    nn_inv_err = opnorm(inv(In - R_nn) - inv(R_nn) - Th)
    @assert nn_inv_err < 1e-12

    # 4-constraint BKM Schur-PDHG across 10^3x scaling
    O1 = In
    O2 = 10.0 * (A2 = herm(randn(rng, ComplexF64, n, n)); A2 / opnorm(A2))
    O3 = 100.0 * (A3 = herm(randn(rng, ComplexF64, n, n)); A3 / opnorm(A3))
    O4 = 1000.0 * (A4 = herm(randn(rng, ComplexF64, n, n)); A4 / opnorm(A4))
    Os = (O1, O2, O3, O4)
    nu_true = Float64[-0.25, 0.035, -0.0018, 0.00022]
    H_t = H0 - sum(nu_true[a] * Os[a] for a in 1:4)
    R_tgt = fermi_dirac(-H_t / T)
    q_tgt = Float64[real(tr(R_tgt * Os[a])) for a in 1:4]

    Th_c = zeros(ComplexF64, n, n); R_c = 0.5 * In; nu = zeros(4)
    sigma0 = 0.75; max_dimless_err = 0.0; max_q_err = Inf; pdhg_it = 0
    for k in 1:15
        dq = q_tgt - Float64[real(tr(R_c * Os[a])) for a in 1:4]
        chis = [bkm_chi(R_c, Os[b]) / T for b in 1:4]
        Smat = 0.5 * ((S0 = Float64[real(tr(Os[a] * chis[b])) for a in 1:4, b in 1:4]) + S0')
        Fs = eigen(Symmetric(Smat))
        Sig_h = Fs.vectors * Diagonal(sqrt.(sigma0 ./ Fs.values)) * Fs.vectors'
        max_dimless_err = max(max_dimless_err, abs(sqrt(opnorm(Sig_h * Smat * Sig_h)) - sqrt(sigma0)))
        r_T = -(Th_c + (H0 - sum(nu[a] * Os[a] for a in 1:4)) / T)
        rhs = dq - Float64[real(tr(Os[a] * (T * bkm_chi(R_c, r_T)))) for a in 1:4]
        dnu = Smat \ rhs
        dTh = r_T + sum(dnu[a] * Os[a] for a in 1:4) / T
        sf = 1.0 / (1.0 + 0.05 * sqrt(real(tr(dTh * bkm_chi(R_c, dTh)))))
        Th_c = herm(Th_c + sf * dTh); nu .+= sf * dnu; R_c = fermi_dirac(Th_c)
        max_q_err = maximum(abs.(Float64[real(tr(R_c * Os[a])) for a in 1:4] - q_tgt) ./ [1.0, 10.0, 100.0, 1000.0])
        pdhg_it = k
        if max_q_err < 1e-13; break; end
    end
    @assert max_q_err < 1e-12 && max_dimless_err < 1e-12
    return (iters_pd=iters_pd, dist_pd=dist_pd, nn_inv_err=nn_inv_err, pdhg_it=pdhg_it, max_q_err=max_q_err, max_dimless_err=max_dimless_err)
end

# ============================================================================
# 5. Dual-Number (eps^2=0) Rearrangement & [2/2] Pade-Cayley SO(2M) Flow
# ============================================================================

struct Dual64
    v::Float64
    d::Float64
end
Base.:+(a::Dual64, b::Dual64) = Dual64(a.v + b.v, a.d + b.d)
Base.:-(a::Dual64, b::Dual64) = Dual64(a.v - b.v, a.d - b.d)
Base.:*(a::Dual64, b::Dual64) = Dual64(a.v * b.v, a.v * b.d + a.d * b.v)

function check_dualfam_and_pade22()
    rng = MersenneTwister(505)
    # Exact eps^2=0 derivative of g2 * sigma^2 - g3 * sigma^3
    g2 = Dual64(-12.108, 0.0); g3 = Dual64(-26.262, 0.0)
    s0 = 0.148; ds = 0.37
    sig = Dual64(s0, ds)
    U_nl = g2 * sig * sig - g3 * sig * sig * sig
    exact_d = (2 * g2.v * s0 - 3 * g3.v * s0^2) * ds
    dual_err = abs(U_nl.d - exact_d)
    @assert dual_err < 1e-14

    # 4th-order [2/2] Pade-Cayley propagation on SO(2M) generalized Bogoliubov density
    M = 8; twoM = 2 * M
    U = qr(randn(rng, ComplexF64, twoM, M)).Q |> Matrix
    R0 = herm(U * U')
    H = herm(randn(rng, ComplexF64, twoM, twoM))
    E0 = real(tr(H * R0))

    dt = 0.05; A_op = -im * dt * H
    I2 = Matrix{ComplexF64}(I, twoM, twoM)
    # [2/2] Pade approximant: (I + A/2 + A^2/12) * (I - A/2 + A^2/12)^-1
    P_num = I2 + 0.5 * A_op + (A_op * A_op) / 12.0
    P_den = I2 - 0.5 * A_op + (A_op * A_op) / 12.0
    U_step = P_num * inv(P_den)

    R_t = copy(R0)
    max_idem = 0.0; max_dE = 0.0
    for _ in 1:40
        R_t = herm(U_step * R_t * U_step')
        max_idem = max(max_idem, opnorm(R_t * R_t - R_t))
        max_dE = max(max_dE, abs(real(tr(H * R_t)) - E0))
    end
    @assert max_idem < 1e-13 && max_dE < 1e-13
    return (dual_err=dual_err, max_idem=max_idem, max_dE=max_dE)
end

function main()
    t0 = time()
    println("=== InfoGeometry--Ge64 Zero-Dependency CPU Smoke Test ===")
    r1 = check_crt_gemm()
    println(@sprintf("  [1] 15-prime CRT GEMM (n=32)        : rel_err = %.3e", r1))
    r2 = check_range_projected_whitening()
    println(@sprintf("  [2] Range-Proj Whitening (k+=1e4)   : idem=%.2e | WNW-P=%.2e | dEig=%.2e", r2.proj_idem, r2.wnw_err, r2.eig_err))
    r3 = check_index2_cm_drazin()
    println(@sprintf("  [3] Index-2 CM Jordan Drazin        : ||Pi P||=%.2e | ||Pi X||=%.2e | dW=%.2e", r3.cm_p_leak, r3.cm_x_leak, r3.omega_err))
    r4 = check_dikin_primal_dual_pdhg()
    println(@sprintf("  [4] Dikin Mirror & 4x4 Schur-PDHG   : HF=%dit(%.2e) | NN_inv=%.2e | PDHG=%dit(%.2e) | dimless=%.2e",
                     r4.iters_pd, r4.dist_pd, r4.nn_inv_err, r4.pdhg_it, r4.max_q_err, r4.max_dimless_err))
    r5 = check_dualfam_and_pade22()
    println(@sprintf("  [5] Dual64 NL3 & [2/2] Pade-Cayley  : dual=%.2e | ||R^2-R||=%.2e | dE=%.2e", r5.dual_err, r5.max_idem, r5.max_dE))
    println(@sprintf("Runtime: %.3f s", time() - t0))
    println("ALL_CPU_SMOKE_CHECKS_PASSED")
end

main()
