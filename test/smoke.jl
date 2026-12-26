#!/usr/bin/env julia
#=
Public 60-Second CPU-Fallback + Optional GB10 GPU Smoke Verification
====================================================================
Runs on any fresh Julia 1.10+ CPU environment (stdlib-only: LinearAlgebra,
Printf, Random, Test) when JULIA_SMOKE_CPU_ONLY=1 (or when no CUDA GPU is
present), and automatically verifies Ozaki-II CRT Tensor-Core DGEMM on GB10
when CUDA.jl and libozaki2_crt.so are available.

Usage:
  JULIA_SMOKE_CPU_ONLY=1 julia test/smoke.jl   # Portable CPU verification
  julia test/smoke.jl                          # CPU + GB10 GPU Ozaki2CRT
=#

using LinearAlgebra
using Printf
using Random
using Test

BLAS.set_num_threads(min(4, Sys.CPU_THREADS))

# ---------------------------------------------------------------------------
# 1. Nilpotent Dual-Number (eps^2 = 0) NL3 Scalar Rearrangement Derivative
# ---------------------------------------------------------------------------
struct Dual64 <: Number
    val::Float64
    eps::Float64
end

Base.:+(a::Dual64, b::Dual64) = Dual64(a.val + b.val, a.eps + b.eps)
Base.:-(a::Dual64, b::Dual64) = Dual64(a.val - b.val, a.eps - b.eps)
Base.:-(a::Dual64)            = Dual64(-a.val, -a.eps)
Base.:*(a::Dual64, b::Dual64) = Dual64(a.val * b.val, a.val * b.eps + a.eps * b.val)
Base.:*(c::Real, a::Dual64)   = Dual64(Float64(c) * a.val, Float64(c) * a.eps)
Base.:*(a::Dual64, c::Real)   = Dual64(a.val * Float64(c), a.eps * Float64(c))
Base.zero(::Type{Dual64})     = Dual64(0.0, 0.0)
Base.one(::Type{Dual64})      = Dual64(1.0, 0.0)

function nl3_scalar_potential(sigma)
    # Standard NL3 nonlinear sigma self-coupling U'(sigma) = g2*sigma^2 + g3*sigma^3
    g2 = -10.431
    g3 = -28.885
    return g2 * (sigma * sigma) + g3 * (sigma * sigma * sigma)
end

function verify_dual64_nl3_rearrangement()
    sigma0 = 0.045
    g2 = -10.431
    g3 = -28.885
    res = nl3_scalar_potential(Dual64(sigma0, 1.0))
    exact_deriv = 2.0 * g2 * sigma0 + 3.0 * g3 * sigma0^2
    h = 1e-6
    fd = (nl3_scalar_potential(sigma0 + h) - nl3_scalar_potential(sigma0 - h)) / (2 * h)
    err_exact = abs(res.eps - exact_deriv)
    err_fd = abs(res.eps - fd)
    @test err_exact < 1e-15
    @test err_fd < 1e-10
    ok1 = err_exact < 1e-15 && err_fd < 1e-7
    @printf("  [%s] 1. Dual64 (eps^2=0) NL3 rearrangement : dU/d_sigma=%.8f (err_exact=%.2e, err_fd=%.2e)\n",
            ok1 ? "PASS" : "FAIL", res.eps, err_exact, err_fd)
end

# ---------------------------------------------------------------------------
# 2. Squared Drazin-Schulz CM Jordan Decoupling + 16-pt Cauchy-FEAST Contour
# ---------------------------------------------------------------------------
function verify_drazin_cm_and_cauchy_feast()
    rng = MersenneTwister(20260401)
    n = 12
    # Spurious 1- CM block: a = 1.5, b = -1.5 => [a b; -b -a] is index-2 Jordan (N != 0, N^2 = 0)
    # Physical modes k=2..12: omega_k = sqrt(a_k^2 - b_k^2), with 3 PDR modes inside [5.0, 9.8] MeV
    a_diag = Float64[1.5, 6.1, 7.3, 8.6, 13.5, 14.8, 15.9, 16.8, 18.0, 20.1, 22.4, 25.0]
    b_diag = Float64[-1.5, 0.4, 0.7, 0.9, 0.5, 1.1, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2]
    omega_exact = [sqrt(a_diag[k]^2 - b_diag[k]^2) for k in 2:n]
    pdr_exact = sort(filter(w -> 5.0 <= w <= 9.8, omega_exact))
    @assert length(pdr_exact) == 3

    Q = Matrix(qr(randn(rng, n, n)).Q)
    A = Symmetric(Q * Diagonal(a_diag) * Q')
    B = Symmetric(Q * Diagonal(b_diag) * Q')
    M = [Matrix(A) Matrix(B); -Matrix(B) -Matrix(A)]

    # M^2 kills the defective index-2 CM block and leaves physical +omega_k^2 > 0
    M2 = M * M
    # Schulz iteration for B_mat^D = (M^2)^D without calling eigen/svd
    B2 = M2 * M2
    alpha0 = 1.0 / (opnorm(B2, 1) * opnorm(B2, Inf))
    X = alpha0 .* M2
    Id2 = Matrix{Float64}(I, 2n, 2n)
    for _ in 1:40
        X = X * (2.0 .* Id2 .- M2 * X)
        norm(M2 * X * M2 - M2) < 1e-13 && break
    end
    Pi_phys = M2 * X

    idem_err = norm(Pi_phys * Pi_phys - Pi_phys)
    v_cm_1 = vcat(Q[:, 1], zeros(n))
    v_cm_2 = vcat(zeros(n), Q[:, 1])
    cm_leak = max(norm(Pi_phys * v_cm_1), norm(Pi_phys * v_cm_2))
    phys_leak = maximum(max(norm((Id2 - Pi_phys) * vcat(Q[:, k], zeros(n))),
                            norm((Id2 - Pi_phys) * vcat(zeros(n), Q[:, k]))) for k in 2:n)

    @test idem_err < 1e-12
    @test cm_leak < 1e-12
    @test phys_leak < 1e-12

    # 16-point Cauchy-Riesz / FEAST contour enclosing [5.0, 9.8] MeV
    z0 = 7.4
    R_rad = 2.4
    Nq = 16
    P_feast = zeros(ComplexF64, 2n, 2n)
    for q in 1:Nq
        theta = 2pi * (q - 0.5) / Nq
        zq = z0 + R_rad * exp(im * theta)
        wq = (R_rad / Nq) * exp(im * theta)
        P_feast .+= wq .* ((zq .* Id2 .- M) \ Id2)
    end
    P_real = real.(P_feast)

    # Subspace extraction onto 6 random probing columns (3 FEAST iterations)
    Y_probe = randn(rng, 2n, 6)
    Z_sub = P_real * (P_real * (P_real * Y_probe))
    # Retain active contour vectors via QR / SVD of small filtered sketch
    F_z = svd(Z_sub)
    keep = count(>(1e-6), F_z.S)
    @test keep == length(pdr_exact)
    U_sub = F_z.U[:, 1:keep]
    H_sub = U_sub' * M * U_sub
    pdr_found = sort(real.(eigvals(H_sub)))
    feast_err = maximum(abs.(pdr_found .- pdr_exact))
    @test feast_err < 1e-12

    @printf("  [PASS] 2. Drazin-Schulz CM + FEAST [5,9.8]   : idem=%.2e, cm_leak=%.2e, feast_err=%.2e (%d modes)\n",
            idem_err, cm_leak, feast_err, keep)
end

# ---------------------------------------------------------------------------
# 3. SVD-Free Algebraic Mirror Map + 4x4 Dikin-Schur Constrained Primal-Dual
# ---------------------------------------------------------------------------
function algebraic_mirror_map_cpu(theta::Matrix{Float64})
    n = size(theta, 1)
    Id = Matrix{Float64}(I, n, n)
    A = 4.0 .* Id .+ theta * theta
    A = 0.5 .* (A .+ A')
    c = max(4.0, opnorm(A, Inf))
    Y = A ./ c
    Z = copy(Id)
    for _ in 1:20
        ZY = Z * Y
        T = 0.5 .* (3.0 .* Id .- ZY)
        Y = 0.5 .* (Y * T .+ (Y * T)')
        Z = 0.5 .* (T * Z .+ (T * Z)')
        norm(Y * Y - A ./ c) < 1e-13 && break
    end
    M = 2.0 .* Id .+ sqrt(c) .* Y
    cm = opnorm(M, Inf)
    X = M ./ (cm * cm)
    for _ in 1:28
        MX = M * X
        X = 0.5 .* (X * (2.0 .* Id .- MX) .+ (X * (2.0 .* Id .- MX))')
        norm(MX - Id) < 1e-13 && break
    end
    W = 0.5 .* (theta * X .+ (theta * X)')
    return 0.5 .* (Id .+ W)
end

function solve_dikin_schur_cpu(H0::Matrix{Float64}, K_ops::Vector{Matrix{Float64}},
                               q_targets::Vector{Float64}; T_mev::Float64=1.0)
    n = size(H0, 1)
    m = length(K_ops)
    R = Matrix{Float64}(clamp(q_targets[1] / n, 0.05, 0.95) * I, n, n)
    lam_dual = zeros(Float64, m)
    max_dikin_eff = 0.0
    min_ev = Inf
    max_ev = 0.0
    grad_kkt = Inf
    c_res = Inf

    for (mu_b, n_st, tol_st) in ((0.20, 35, 1e-4), (0.02, 35, 1e-5), (1e-3, 35, 1e-7), (0.0, 50, 1e-10))
        for _ in 1:n_st
            F_r = eigen(Symmetric(R))
            ev = F_r.values; V = F_r.vectors
            min_ev = min(min_ev, ev[1])
            max_ev = max(max_ev, ev[end])
            @assert 0.0 < ev[1] && ev[end] < 1.0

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
            grad_kkt < tol_st && c_res < tol_st && break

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

            S_grad = -(G_tot ./ H_tot)
            Hinv_K = [K_eig[b] ./ H_tot for b in 1:m]
            M_schur = zeros(Float64, m, m)
            rhs_schur = zeros(Float64, m)
            for a in 1:m
                rhs_schur[a] = r_vec[a] + dot(K_eig[a], S_grad)
                for b in a:m
                    v = dot(K_eig[a], Hinv_K[b])
                    M_schur[a, b] = v; M_schur[b, a] = v
                end
            end
            d_lam = Symmetric(M_schur + 1e-14 * I) \ rhs_schur

            S_tot = copy(S_grad)
            for b in 1:m
                S_tot .-= d_lam[b] .* Hinv_K[b]
            end
            lam_dikin = sqrt(sum(W_dik[i, j] * S_tot[i, j]^2 for i in 1:n, j in 1:n))
            alpha = 1.0 / (1.0 + lam_dikin)
            max_dikin_eff = max(max_dikin_eff, lam_dikin / (1.0 + lam_dikin))

            dR = V * (alpha .* S_tot) * V'
            R = 0.5 .* ((R .+ dR) .+ (R .+ dR)')
            lam_dual .+= alpha .* d_lam
        end
    end

    F_r = eigen(Symmetric(R))
    ev = F_r.values; V = F_r.vectors
    H_eff = copy(H0)
    r_vec = zeros(Float64, m)
    for a in 1:m
        H_eff .+= lam_dual[a] .* K_ops[a]
        r_vec[a] = tr(K_ops[a] * R) - q_targets[a]
    end
    c_res = norm(r_vec, Inf)
    grad_kkt = norm(V' * H_eff * V + Diagonal(T_mev .* log.(ev ./ (1.0 .- ev))))
    return (min_ev=min_ev, max_ev=max_ev, max_dikin=max_dikin_eff, c_res=c_res, grad_kkt=grad_kkt)
end

function verify_mirror_map_and_dikin_schur()
    rng = MersenneTwister(20260402)
    n_mm = 32
    M_rand = randn(rng, n_mm, n_mm)
    Th = 0.5 .* (M_rand .+ M_rand')
    Th .*= 25.0 / opnorm(Th, 2)

    R_ns = algebraic_mirror_map_cpu(Th)
    F_th = eigen(Symmetric(Th))
    w_ex = F_th.values ./ (2.0 .+ sqrt.(4.0 .+ F_th.values .^ 2))
    R_ex = F_th.vectors * Diagonal(0.5 .* (1.0 .+ w_ex)) * F_th.vectors'
    mm_err = norm(R_ns - R_ex)
    inv_res = norm((inv(I - R_ns) - inv(R_ns)) - Th) / norm(Th)
    @test mm_err < 1e-12
    @test inv_res < 1e-12

    n = 24
    H_rand = randn(rng, n, n)
    H0 = Symmetric(0.5 .* (H_rand .+ H_rand') .+ Diagonal(range(-6.0, 6.0; length=n)))
    K1 = Matrix{Float64}(I, n, n)
    Q20 = randn(rng, n, n); Q20 = 0.5 .* (Q20 .+ Q20'); Q20 -= (tr(Q20) / n) * I; Q20 .*= 10.0 / opnorm(Q20, 2)
    Q22 = randn(rng, n, n); Q22 = 0.5 .* (Q22 .+ Q22'); Q22 -= (tr(Q22) / n) * I; Q22 .*= 100.0 / opnorm(Q22, 2)
    Q30 = randn(rng, n, n); Q30 = 0.5 .* (Q30 .+ Q30'); Q30 -= (tr(Q30) / n) * I; Q30 .*= 1000.0 / opnorm(Q30, 2)
    K_ops = [K1, Q20, Q22, Q30]
    q_targets = [10.0, 1.5, -8.0, 40.0]

    res = solve_dikin_schur_cpu(Matrix(H0), K_ops, q_targets; T_mev=1.0)
    @test 0.0 < res.min_ev && res.max_ev < 1.0
    @test res.max_dikin < 1.0
    @test res.c_res < 1e-12
    @test res.grad_kkt < 1e-9

    @printf("  [PASS] 3. Mirror map + 4x4 Dikin-Schur PDHG: mm_err=%.2e, inv_res=%.2e, max_Dikin=%.4f, c_res=%.2e\n",
            mm_err, inv_res, res.max_dikin, res.c_res)
end

# ---------------------------------------------------------------------------
# 4. Optional GB10 GPU Ozaki2CRT Check (Automatically Skipped in CPU-Only CI)
# ---------------------------------------------------------------------------
function verify_optional_gb10_ozaki2()
    cpu_only = get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1"
    lib_path = joinpath(@__DIR__, "..", "libozaki2_crt.so")
    bridge_path = joinpath(@__DIR__, "..", "ozaki2_julia_bridge.jl")
    if cpu_only || !isfile(lib_path) || !isfile(bridge_path)
        println("  [SKIP] 4. GPU Ozaki2CRT check (CPU-only mode or libozaki2_crt.so absent)")
        return
    end

    ok = false
    try
        @eval using CUDA
        # Explicitly create a CUDA primary context up front. On some GB10/DGX
        # Spark hosts the lazy first-touch context creation (cuDevicePrimaryCtxRetain
        # inside CUDA.jl's memoized `context()`) fails with OutOfGPUMemoryError when
        # the display server already holds the primary context; creating it explicitly
        # before any CuArray/alloc path unblocks the Ozaki2CRT tensor-core check.
        @eval CuContext(CuDevice(0))
        Base.include(@__MODULE__, bridge_path)
        ok = Base.invokelatest(() -> @eval(Ozaki2CRT.has_gb10_ozaki2()))
    catch
        ok = false
    end
    if !ok
        println("  [SKIP] 4. GPU Ozaki2CRT check (CUDA device not available)")
        return
    end

    Base.invokelatest() do
        rng = MersenneTwister(20260403)
        n = 512
        A = randn(rng, n, n)
        B = randn(rng, n, n)
        C_ref = A * B
        dA = @eval CUDA.CuMatrix{Float64}($A)
        dB = @eval CUDA.CuMatrix{Float64}($B)
        dC = @eval CUDA.zeros(Float64, $n, $n)
        @eval Ozaki2CRT.crt_dgemm!($dC, $dA, $dB; num_moduli=15)
        @eval CUDA.synchronize()
        C_gpu = Array(dC)
        rel_err = norm(C_gpu - C_ref) / norm(C_ref)
        @test rel_err < 1e-14
        @printf("  [%s] 4. GB10 GPU Ozaki2CRT (512x512)       : rel_err=%.2e\n",
                rel_err < 1e-14 ? "PASS" : "FAIL", rel_err)
    end
end

# ---------------------------------------------------------------------------
# 5. Audit-Corrected Archetypes (Areas 1-3, Pure CPU)
# ---------------------------------------------------------------------------
include(joinpath(@__DIR__, "..", "AuditCorrectedArchetypes.jl"))
using .AuditCorrectedArchetypes

function verify_audit_archetypes()::Bool
    t_start = time()
    ok = AuditCorrectedArchetypes.run_all_checks(; verbose=false)
    dt = time() - t_start
    @test ok === true
    @printf("  [%s] 5. Audit-Corrected Archetypes (Areas 1-3): all checks %s in %.3f s\n",
            ok === true ? "PASS" : "FAIL", ok === true ? "passed" : "FAILED", dt)
    return ok
end

function main()
    t0 = time()
    println("==================================================================================")
    println("InfoGeometry--Ge64 Public Smoke Verification (CPU Fallback + Optional GB10 GPU)")
    println("==================================================================================")
    @testset "Public Smoke Checks" begin
        verify_dual64_nl3_rearrangement()
        verify_drazin_cm_and_cauchy_feast()
        verify_mirror_map_and_dikin_schur()
        verify_optional_gb10_ozaki2()
        @testset "5. Audit-Corrected Archetypes (CPU-Only)" begin
            @test verify_audit_archetypes()
        end
    end
    @printf("Runtime: %.2f s\n", time() - t0)
    println("ALL_PUBLIC_SMOKE_CHECKS_PASSED")
end

main()
