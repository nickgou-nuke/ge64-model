#!/usr/bin/env julia
#=
Dikin-Preconditioned Primal-Dual Constrained (N, Q20, Q22, Q30) PES & Algebraic
SVD-Free Mirror Map (pure-GEMM Newton-Schulz + GPU Ozaki2CRT on NVIDIA GB10)
================================================================================
1. Part 1 — Algebraic SVD-Free Nesterov-Nemirovskii Mirror Map:
   theta = (I - R)^-1 - R^-1  <=>  W = theta * (2I + (4I + theta^2)^(1/2))^-1, R = 0.5*(I + W)
   evaluated via coupled Newton-Schulz + GPU Ozaki2CRT.crt_dgemm! (0 eigen/SVD calls).
2. Part 2 — Dikin-Schur Primal-Dual Constrained (N, Q20, Q22, Q30) PES Scan:
   Exact 4x4 Dikin-metric Schur complement solves constraint targets simultaneously
   along the central path mu -> 0 with alpha_k = 1 / (1 + lambda_Dikin) < 1 and
   zero quadratic penalty springs.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const PDHG_REPORT_PATH = joinpath(@__DIR__, "runs", "dikin_pdhg_constrained_pes_report.txt")

function gpu_crt_mul(A::Matrix{Float64}, B::Matrix{Float64})
    d = size(A, 1)
    p = max(64, d)
    Ap = zeros(Float64, p, p); Bp = zeros(Float64, p, p)
    Ap[1:d, 1:d] .= A; Bp[1:d, 1:d] .= B
    dA = CuMatrix{Float64}(Ap); dB = CuMatrix{Float64}(Bp); dC = CUDA.zeros(Float64, p, p)
    Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=15)
    CUDA.synchronize()
    return Array(dC)[1:d, 1:d]
end

"""
Eigensolver-free algebraic mirror map theta -> R(theta) = 0.5 * (I + W(theta)),
W(theta) = theta * (2I + (4I + theta^2)^(1/2))^-1 via GPU Ozaki2CRT Newton-Schulz.
"""
function algebraic_mirror_map_ozaki(theta::Matrix{Float64})
    n = size(theta, 1)
    Id = Matrix{Float64}(I, n, n)
    A = 4.0 .* Id .+ gpu_crt_mul(theta, theta)
    A = 0.5 .* (A .+ A')
    # Gershgorin / Frobenius upper bound on A = 4I + theta^2 >= 4I
    c = max(4.0, opnorm(A, Inf))
    Y = A ./ c
    Z = copy(Id)
    for _ in 1:18
        ZY = gpu_crt_mul(Z, Y)
        T = 0.5 .* (3.0 .* Id .- ZY)
        Y = gpu_crt_mul(Y, T)
        Z = gpu_crt_mul(T, Z)
        Y = 0.5 .* (Y .+ Y')
        Z = 0.5 .* (Z .+ Z')
        norm(gpu_crt_mul(Y, Y) .- A ./ c) < 1e-13 && break
    end
    A_sqrt = sqrt(c) .* Y
    M = 2.0 .* Id .+ A_sqrt
    # Newton-Schulz inverse of M (>= 4I) scaled by 1 / (tr(M) or opnorm)
    cm = opnorm(M, Inf)
    X = M ./ (cm * cm)
    for _ in 1:24
        MX = gpu_crt_mul(M, X)
        X = gpu_crt_mul(X, 2.0 .* Id .- MX)
        X = 0.5 .* (X .+ X')
        norm(MX - Id) < 1e-13 && break
    end
    W = gpu_crt_mul(theta, X)
    W = 0.5 .* (W .+ W')
    R = 0.5 .* (Id .+ W)
    return 0.5 .* (R .+ R')
end

function solve_dikin_schur_primal_dual(H0::Matrix{Float64}, K_ops::Vector{Matrix{Float64}},
                                        q_targets::Vector{Float64}; T_mev::Float64=1.0)
    n = size(H0, 1)
    m = length(K_ops)
    # Initialize at analytic center R = (N/n) * I inside (0, 1)
    occ_avg = clamp(q_targets[1] / n, 0.05, 0.95)
    R = Matrix{Float64}(occ_avg * I, n, n)
    lam_dual = zeros(Float64, m)

    max_dikin_eff = 0.0
    min_eig_seen = Inf
    max_eig_seen = 0.0
    total_iters = 0
    grad_kkt = Inf
    c_res = Inf

    for (mu_b, n_st, tol_st) in ((0.20, 35, 1e-4), (0.02, 35, 1e-5), (1e-3, 35, 1e-7), (0.0, 50, 1e-10))
        for _ in 1:n_st
            total_iters += 1
            F_r = eigen(Symmetric(R))
            ev = F_r.values; V = F_r.vectors
            min_eig_seen = min(min_eig_seen, ev[1])
            max_eig_seen = max(max_eig_seen, ev[end])
            @assert 0.0 < ev[1] && ev[end] < 1.0 "Boundary breach at iter $total_iters"

            H_eff = copy(H0)
            r_vec = zeros(Float64, m)
            K_eig = Vector{Matrix{Float64}}(undef, m)
            for a in 1:m
                H_eff .+= lam_dual[a] .* K_ops[a]
                r_vec[a] = tr(K_ops[a] * R) - q_targets[a]
                K_eig[a] = V' * K_ops[a] * V
            end
            c_res = norm(r_vec, Inf)

            G_tot = V' * H_eff * V + Diagonal(T_mev .* log.(ev ./ (1.0 .- ev)) .- mu_b .* (1.0 ./ ev .- 1.0 ./ (1.0 .- ev)))
            grad_kkt = norm(G_tot)
            if grad_kkt < tol_st && c_res < tol_st
                break
            end

            H_tot = zeros(Float64, n, n)
            W_dik = zeros(Float64, n, n)
            @inbounds for j in 1:n, i in 1:n
                d_ent = if abs(ev[i] - ev[j]) < 1e-10
                    T_mev * (1.0 / ev[i] + 1.0 / (1.0 - ev[i]))
                else
                    l1 = (log(ev[i]) - log(ev[j])) / (ev[i] - ev[j])
                    l2 = (log(1.0 - ev[j]) - log(1.0 - ev[i])) / (ev[i] - ev[j])
                    T_mev * (l1 + l2)
                end
                w_ij = 1.0 / (ev[i] * ev[j]) + 1.0 / ((1.0 - ev[i]) * (1.0 - ev[j]))
                W_dik[i, j] = w_ij
                H_tot[i, j] = d_ent + mu_b * w_ij
            end

            # 4x4 Dikin-Hessian Schur complement M_{ab} = Tr(K_a H_tot^-1 K_b)
            S_grad = -(G_tot ./ H_tot)
            Hinv_K = [K_eig[b] ./ H_tot for b in 1:m]
            M_schur = zeros(Float64, m, m)
            rhs_schur = zeros(Float64, m)
            for a in 1:m
                rhs_schur[a] = r_vec[a] + dot(K_eig[a], S_grad) # since S_grad = -H_tot^-1 G_tot => Tr(K_a H^-1 G) = -dot(K_a, S_grad)
                for b in a:m
                    v = dot(K_eig[a], Hinv_K[b])
                    M_schur[a, b] = v; M_schur[b, a] = v
                end
            end
            M_schur = Symmetric(M_schur + 1e-14 * I)
            d_lam = M_schur \ rhs_schur

            S_tot = copy(S_grad)
            for b in 1:m
                S_tot .-= d_lam[b] .* Hinv_K[b]
            end

            lam_dikin = sqrt(sum(W_dik[i, j] * S_tot[i, j]^2 for i in 1:n, j in 1:n))
            alpha = 1.0 / (1.0 + lam_dikin)
            dikin_eff = lam_dikin / (1.0 + lam_dikin)
            @assert dikin_eff < 1.0
            max_dikin_eff = max(max_dikin_eff, dikin_eff)

            dR = V * (alpha .* S_tot) * V'
            R = 0.5 .* ((R .+ dR) .+ (R .+ dR)')
            lam_dual .+= alpha .* d_lam
        end
    end

    # Final exact KKT residual check
    F_r = eigen(Symmetric(R))
    ev = F_r.values; V = F_r.vectors
    H_eff = copy(H0)
    r_vec = zeros(Float64, m)
    for a in 1:m
        H_eff .+= lam_dual[a] .* K_ops[a]
        r_vec[a] = tr(K_ops[a] * R) - q_targets[a]
    end
    grad_kkt = norm(V' * H_eff * V + Diagonal(T_mev .* log.(ev ./ (1.0 .- ev))))
    c_res = norm(r_vec, Inf)
    return (; R, lam_dual, E=tr(H0 * R), total_iters, max_dikin_eff, min_eig_seen, max_eig_seen, grad_kkt, c_res)
end

function run_suite()
    lines = String[]
    function logline(s::String)
        println(s); flush(stdout); push!(lines, s)
    end
    t0 = time()
    rng = MersenneTwister(202644)

    logline("==================================================================================")
    logline("Dikin-Preconditioned Primal-Dual Constrained PES & SVD-Free Mirror Map (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warmup GPU
    W0 = CUDA.randn(Float64, 128, 128); C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=15); CUDA.synchronize()

    # Part 1: Algebraic SVD-Free Mirror Map via Coupled Newton-Schulz + GPU Ozaki2CRT
    logline("\n1. Part 1 — Eigensolver-Free Algebraic Mirror Map via GPU Ozaki2CRT (64x64):")
    n = 64
    Id = Matrix{Float64}(I, n, n)
    for theta_norm in (5.0, 30.0)
        M0 = randn(rng, Float64, n, n)
        th = 0.5 .* (M0 .+ M0')
        th .*= (theta_norm / opnorm(th, 2))

        R_gpu = algebraic_mirror_map_ozaki(th)
        # Check algebraic inverse identity (I - R)^-1 - R^-1 == theta
        inv_res = norm((inv(Id - R_gpu) - inv(R_gpu)) - th) / norm(th)

        # Compare against exact spectral diagonalization
        F_th = eigen(Symmetric(th))
        w_ref = F_th.values ./ (2.0 .+ sqrt.(4.0 .+ F_th.values .^ 2))
        R_ref = F_th.vectors * Diagonal(0.5 .* (1.0 .+ w_ref)) * F_th.vectors'
        spec_err = norm(R_gpu - R_ref) / norm(R_ref)
        lmin = eigmin(Symmetric(R_gpu)); lmax = eigmax(Symmetric(R_gpu))

        logline(@sprintf("   ||theta||=%4.1f : range=[%.4f, %.4f] | inv_res=%.2e | vs_eigen=%.2e",
                         theta_norm, lmin, lmax, inv_res, spec_err))
        @assert 0.0 < lmin && lmax < 1.0
        @assert inv_res < 1e-11 && spec_err < 1e-12
    end

    # Part 2: Dikin-Schur Primal-Dual Constrained (N, Q20, Q22, Q30) PES Scan (Zero Penalty Springs)
    logline("\n2. Part 2 — Dikin-Schur Primal-Dual Constrained (N, Q20, Q22, Q30) PES Scan:")
    logline(@sprintf("   %-10s | %5s | %10s | %22s | %10s | %9s | %9s",
                     "Shape", "Iters", "E_raw(MeV)", "Spectrum [min, max]", "max_Dikin", "c_res_inf", "KKT_grad"))

    Uh = Matrix(qr(randn(rng, Float64, n, n)).Q)
    eigs_sp = collect(range(-18.0, 22.0, length=n))
    H0 = 0.5 .* ((Uh * Diagonal(eigs_sp) * Uh') .+ (Uh * Diagonal(eigs_sp) * Uh')')

    function make_herm(scale::Float64)
        X = randn(rng, Float64, n, n)
        Y = 0.5 .* (X .+ X')
        return Y .* (scale / opnorm(Y, 2))
    end
    Q20 = make_herm(2.0); Q22 = make_herm(1.5); Q30 = make_herm(1.5)
    # Remove identity trace overlap so constraint Jacobian is well-conditioned
    Q20 .-= (tr(Q20) / n) .* Id
    Q22 .-= (tr(Q22) / n) .* Id
    Q30 .-= (tr(Q30) / n) .* Id
    K_ops = [Id, Q20, Q22, Q30]

    configs = [
        ("Prolate",  [24.0,  6.0,  0.0, 0.0]),
        ("Triaxial", [24.0,  4.5,  3.2, 0.0]),
        ("Oblate",   [24.0, -5.5,  0.0, 0.0]),
        ("Octupole", [24.0,  5.0,  1.2, 4.0]),
    ]
    for (lbl, qt) in configs
        res = solve_dikin_schur_primal_dual(H0, K_ops, qt; T_mev=2.0)
        logline(@sprintf("   %-10s | %5d | %10.4f | [%.3e, %.7f] | %10.6f | %9.2e | %9.2e",
                         lbl, res.total_iters, res.E, res.min_eig_seen, res.max_eig_seen,
                         res.max_dikin_eff, res.c_res, res.grad_kkt))
        @assert 0.0 < res.min_eig_seen && res.max_eig_seen < 1.0
        @assert res.max_dikin_eff < 1.0
        @assert res.c_res < 1e-10
        @assert res.grad_kkt < 1e-9
    end

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_DIKIN_PDHG_CONSTRAINED_PES_CHECKS_PASSED")
    mkpath(dirname(PDHG_REPORT_PATH))
    write(PDHG_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", PDHG_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
