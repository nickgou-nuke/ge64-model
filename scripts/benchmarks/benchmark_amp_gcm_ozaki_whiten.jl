#!/usr/bin/env julia
#=
Production 3D AMP+GCM SVD-Free Ozaki-II Whitening Benchmark
===========================================================

1. Compares `solve_hill_wheeler(...; method=:eigen)` against the SVD-free
   coupled Newton-Schulz whitening path `solve_hill_wheeler(...; method=:ozaki_whiten)`
   on the live 64Ge (56Ni core) 3D AMP (0+, 2+, 4+) and parity-projected
   octupole GCM (0+, 3-, B(E2), B(E3)) kernels.
2. Benchmarks scaled complex Hermitian Hill-Wheeler problems at complex
   dimensions n = 256, 512, 1024 (doubled-real 2n = 512, 1024, 2048) on the
   NVIDIA GB10 Tensor Cores via Ozaki2CRT.crt_dgemm! vs native cuBLAS FP64
   and exact generalized eigendecomposition.
=#

using CUDA
using LinearAlgebra
using Printf
using Random
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const WHITEN_REPORT_PATH = joinpath(@__DIR__, "runs", "amp_gcm_ozaki_whiten_report.txt")

function hw_residual_norm(N::Matrix{ComplexF64}, H::Matrix{ComplexF64},
                          W::Matrix{ComplexF64}, sol, state_idx::Int=1)
    Ns = 0.5 .* (N .+ N')
    Hs = 0.5 .* (H .+ H')
    E = sol.evals[state_idx]
    g = sol.vecs[:, state_idx]
    r = Hs * g .- E .* (Ns * g)
    return norm(W * r) / max(norm(Hs * g), 1e-30)
end

function make_complex_gcm_pair(n::Int, rank_r::Int; lam_min::Float64=0.1, seed::Int=42)
    rng = MersenneTwister(seed)
    A = randn(rng, ComplexF64, n, rank_r)
    Q = Matrix(qr(A).Q)
    lams = collect(range(1.0, lam_min; length=rank_r))
    Ns = Q * Diagonal(lams) * Q'
    Ns = 0.5 .* (Ns .+ Ns')

    U_h = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
    h_spec = -collect(range(40.0, 2.0; length=n))
    Hs = U_h * Diagonal(h_spec) * U_h'
    Hs = 0.5 .* (Hs .+ Hs')
    return Ns, Hs, Q
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Production 3D AMP+GCM SVD-Free Ozaki-II Whitening Benchmark ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    # Warm up GPU CRT + cuBLAS paths at doubled-real dim 512 (complex n=256)
    Nw0, Hw0, _ = make_complex_gcm_pair(256, 192; seed=11)
    _ = solve_hill_wheeler(Nw0, Hw0; method=:ozaki_whiten, use_gpu=true, use_crt=true, num_moduli=16, min_dim=256)
    _ = solve_hill_wheeler(Nw0, Hw0; method=:ozaki_whiten, use_gpu=true, use_crt=false, min_dim=256)
    CUDA.synchronize()

    # -----------------------------------------------------------------------
    # Part 1: Real 64Ge (56Ni core) 3D AMP + Parity-Projected Octupole GCM
    # -----------------------------------------------------------------------
    logline("\n--- Part 1: 64Ge (56Ni core) 3D AMP & Octupole GCM (:eigen vs :ozaki_whiten) ---")
    snt64 = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    d64 = deserialize(joinpath(@__DIR__, "runs", "64Ge", "64Ge_56Ni_gs_w0.00.jls"))
    data = load_snt_mscheme(snt64; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=16, n_gamma=12)
    C0 = extract_slater_orbitals(real.(d64[:rho]), 8)

    Q2_std = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    ker_pos = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_std)

    s0_eig = solve_hill_wheeler(ker_pos.Nmat[0], ker_pos.Hmat[0]; method=:eigen)
    s2_eig = solve_hill_wheeler(ker_pos.Nmat[2], ker_pos.Hmat[2]; method=:eigen)
    s4_eig = solve_hill_wheeler(ker_pos.Nmat[4], ker_pos.Hmat[4]; method=:eigen)

    s0_oz = solve_hill_wheeler(ker_pos.Nmat[0], ker_pos.Hmat[0]; method=:ozaki_whiten, use_gpu=true)
    s2_oz = solve_hill_wheeler(ker_pos.Nmat[2], ker_pos.Hmat[2]; method=:ozaki_whiten, use_gpu=true)
    s4_oz = solve_hill_wheeler(ker_pos.Nmat[4], ker_pos.Hmat[4]; method=:ozaki_whiten, use_gpu=true)

    wu2 = weisskopf_EL(2, 64)
    be2_eig = compute_BEL(2, 2, s2_eig.vecs[:, 1], 0, s0_eig.vecs[:, 1], ker_pos.Q2int[2], 1).B_down / wu2
    be2_oz  = compute_BEL(2, 2, s2_oz.vecs[:, 1],  0, s0_oz.vecs[:, 1],  ker_pos.Q2int[2], 1).B_down / wu2

    Q3_std = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    Q30_op = real.(0.5 .* (Q3_std[4] .+ Q3_std[4]'))
    C_oct1 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.025)
    C_oct2 = solve_constrained_octupole_slater(H, Q30_op, C0, 0.055)
    basis3 = [C0, C_oct1, C_oct2]

    ker_gcm_p = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [0, 3]; parity=+1, need_parity_mix=true, Q3=Q3_std, pi_Q_source=+1)
    ker_gcm_m = compute_amp_gcm_kernels(basis3, H, Pi_op, grid, [3]; parity=-1, need_parity_mix=true)

    s0_gcm_eig = solve_hill_wheeler(ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=1e-4, method=:eigen)
    s3_gcm_eig = solve_hill_wheeler(ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=1e-4, method=:eigen)
    s0_gcm_oz  = solve_hill_wheeler(ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0]; norm_cut=1e-4, method=:ozaki_whiten, use_gpu=true)
    s3_gcm_oz  = solve_hill_wheeler(ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3]; norm_cut=1e-4, method=:ozaki_whiten, use_gpu=true)

    wu3 = weisskopf_EL(3, 64)
    be3_eig = abs2(compute_BEL(3, 0, s0_gcm_eig.vecs[:, 1], 3, s3_gcm_eig.vecs[:, 1], ker_gcm_p.Q3int[0], 3).rme) / 7.0 / wu3
    be3_oz  = abs2(compute_BEL(3, 0, s0_gcm_oz.vecs[:, 1],  3, s3_gcm_oz.vecs[:, 1],  ker_gcm_p.Q3int[0], 3).rme) / 7.0 / wu3

    dE_0  = abs(s0_oz.evals[1] - s0_eig.evals[1])
    dEx_2 = abs((s2_oz.evals[1] - s0_oz.evals[1]) - (s2_eig.evals[1] - s0_eig.evals[1]))
    dEx_4 = abs((s4_oz.evals[1] - s0_oz.evals[1]) - (s4_eig.evals[1] - s0_eig.evals[1]))
    dE_gcm0 = abs(s0_gcm_oz.evals[1] - s0_gcm_eig.evals[1])
    dEx_3m  = abs((s3_gcm_oz.evals[1] - s0_gcm_oz.evals[1]) - (s3_gcm_eig.evals[1] - s0_gcm_eig.evals[1]))
    dBE2 = abs(be2_oz - be2_eig)
    dBE3 = abs(be3_oz - be3_eig)

    res0_oz    = hw_residual_norm(ker_pos.Nmat[0], ker_pos.Hmat[0], s0_oz.W, s0_oz, 1)
    res2_oz    = hw_residual_norm(ker_pos.Nmat[2], ker_pos.Hmat[2], s2_oz.W, s2_oz, 1)
    res4_oz    = hw_residual_norm(ker_pos.Nmat[4], ker_pos.Hmat[4], s4_oz.W, s4_oz, 1)
    resgcm0_oz = hw_residual_norm(ker_gcm_p.Nmat[0], ker_gcm_p.Hmat[0], s0_gcm_oz.W, s0_gcm_oz, 1)
    resgcm3_oz = hw_residual_norm(ker_gcm_m.Nmat[3], ker_gcm_m.Hmat[3], s3_gcm_oz.W, s3_gcm_oz, 1)

    logline(@sprintf("  AMP E(0+_1)      : eigen=%10.6f | ozaki=%10.6f | Δ=%.3e MeV | ||W N W - P||=%.2e | HWres=%.2e",
                     s0_eig.evals[1], s0_oz.evals[1], dE_0, s0_oz.wnw_p_err, res0_oz))
    logline(@sprintf("  AMP Ex(2+_1)     : eigen=%10.6f | ozaki=%10.6f | Δ=%.3e MeV | ||W N W - P||=%.2e | HWres=%.2e",
                     s2_eig.evals[1] - s0_eig.evals[1], s2_oz.evals[1] - s0_oz.evals[1], dEx_2, s2_oz.wnw_p_err, res2_oz))
    logline(@sprintf("  AMP Ex(4+_1)     : eigen=%10.6f | ozaki=%10.6f | Δ=%.3e MeV | ||W N W - P||=%.2e | HWres=%.2e",
                     s4_eig.evals[1] - s0_eig.evals[1], s4_oz.evals[1] - s0_oz.evals[1], dEx_4, s4_oz.wnw_p_err, res4_oz))
    logline(@sprintf("  GCM E(0+_1)      : eigen=%10.6f | ozaki=%10.6f | Δ=%.3e MeV | ProjIdem=%.2e | HWres=%.2e",
                     s0_gcm_eig.evals[1], s0_gcm_oz.evals[1], dE_gcm0, s0_gcm_oz.proj_idem, resgcm0_oz))
    logline(@sprintf("  GCM Ex(3-_1)     : eigen=%10.6f | ozaki=%10.6f | Δ=%.3e MeV | ProjIdem=%.2e | HWres=%.2e",
                     s3_gcm_eig.evals[1] - s0_gcm_eig.evals[1], s3_gcm_oz.evals[1] - s0_gcm_oz.evals[1], dEx_3m, s3_gcm_oz.proj_idem, resgcm3_oz))
    logline(@sprintf("  B(E2; 2+1->0+1)  : eigen=%10.4f | ozaki=%10.4f W.u. | Δ=%.3e W.u.", be2_eig, be2_oz, dBE2))
    logline(@sprintf("  B(E3; 3-1->0+1)  : eigen=%10.4f | ozaki=%10.4f W.u. | Δ=%.3e W.u.", be3_eig, be3_oz, dBE3))

    @assert length(s0_oz.evals) == length(s0_eig.evals)
    @assert length(s2_oz.evals) == length(s2_eig.evals)
    @assert length(s4_oz.evals) == length(s4_eig.evals)
    @assert length(s0_gcm_oz.evals) == length(s0_gcm_eig.evals)
    @assert length(s3_gcm_oz.evals) == length(s3_gcm_eig.evals)
    @assert max(dE_0, dEx_2, dEx_4, dE_gcm0, dEx_3m) <= 1e-9
    @assert max(dBE2, dBE3) <= 1e-8
    @assert max(res0_oz, res2_oz, res4_oz, resgcm0_oz, resgcm3_oz) <= 1e-10

    # -----------------------------------------------------------------------
    # Part 2: Scaled Complex Hermitian GCM Hill-Wheeler on GB10 Tensor Cores
    # -----------------------------------------------------------------------
    logline("\n--- Part 2: Scaled Complex Hermitian GCM Whitening on GB10 (CRT vs FP64 vs Eigen) ---")
    logline(@sprintf("%-5s | %-5s | %-4s | %-3s | %-8s | %-8s | %-7s | %-7s | %-9s | %-9s | %-9s | %-9s",
                     "n", "2n_DR", "Rank", "It", "CRT(s)", "FP64(s)", "Speedup", "TFLOPS",
                     "|ΔE/E|", "|c†Nc-1|", "ProjIdem", "WNW-P"))
    for n in (256, 512, 1024)
        r = (3 * n) ÷ 4
        Ns, Hs, Q = make_complex_gcm_pair(n, r; lam_min=0.1, seed=500 + n)

        # Exact reduced-basis generalized eigen reference
        Hq = Hermitian(0.5 .* (Q' * Hs * Q .+ (Q' * Hs * Q)'))
        Nq = Hermitian(0.5 .* (Q' * Ns * Q .+ (Q' * Ns * Q)'))
        E_ref = minimum(eigen(Hq, Nq).values)

        res_crt = solve_hill_wheeler(Ns, Hs; norm_cut=1e-5, method=:ozaki_whiten,
                                     use_gpu=true, use_crt=true, num_moduli=16, min_dim=256)
        res_fp64 = solve_hill_wheeler(Ns, Hs; norm_cut=1e-5, method=:ozaki_whiten,
                                      use_gpu=true, use_crt=false, num_moduli=16, min_dim=256)

        @assert res_crt.converged && res_fp64.converged
        @assert length(res_crt.evals) == r

        n2 = 2 * n
        flops_whiten = Float64(res_crt.iters) * 3.0 * 2.0 * Float64(n2)^3
        tflops_crt = (flops_whiten / res_crt.elapsed) * 1e-12
        speedup = res_fp64.elapsed / res_crt.elapsed

        E0 = res_crt.evals[1]
        c0 = res_crt.vecs[:, 1]
        rel_E = abs(E0 - E_ref) / abs(E_ref)
        cNc_err = abs(real(dot(c0, Ns * c0)) - 1.0)
        wnw_p = norm(res_crt.W * Ns * res_crt.W - res_crt.P) / max(1.0, norm(res_crt.P))

        logline(@sprintf("%-5d | %-5d | %-4d | %-3d | %8.4f | %8.4f | %6.2fx | %7.2f | %9.3e | %9.3e | %9.3e | %9.3e",
                         n, n2, r, res_crt.iters, res_crt.elapsed, res_fp64.elapsed, speedup, tflops_crt,
                         rel_E, cNc_err, res_crt.proj_idem, wnw_p))

        @assert rel_E <= 1e-11
        @assert cNc_err <= 1e-11
        @assert res_crt.proj_idem <= 1e-11
        @assert wnw_p <= 1e-12
    end

    logline("\nALL_AMP_GCM_OZAKI_WHITEN_CHECKS_PASSED")
    mkpath(dirname(WHITEN_REPORT_PATH))
    write(WHITEN_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", WHITEN_REPORT_PATH)
end

main()
