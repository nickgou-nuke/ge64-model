#!/usr/bin/env julia
#=
High-Condition-Number (κ⁺ ∈ [10, 10⁶]) & Large-Scale (n = 2048, 2n_DR = 4096)
Stress Test for SVD-Free Ozaki-II Hill-Wheeler Whitening on GB10
=============================================================================

Tests two whitening paths on rank-deficient complex Hermitian GCM pairs (Ns, Hs):
  1. Single-stage turnaround-plateau coupled Newton-Schulz (`solve_hill_wheeler_ozaki`)
     with `Y_{m+1} = 0.5 * Y_m * (3I - N_s Y_m^2)` starting at `Y_0 = α N_s`.
  2. Two-stage range-projected coupled Newton-Schulz (`Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt`)
     computing `P = N N^+` via `ozaki_drazin_direct_schulz` first, then iterating
     `T = 0.5 * (3 P - Z Y)` strictly inside `Range(P)` (suppressing `1.5^m` ker(N) growth).

Then benchmarks scaled `n = 2048` (`2n_DR = 4096`, `rank = 1536`) throughput on GB10.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

if !isdefined(Main, :Ozaki2HillWheelerWhiten)
    include(joinpath(@__DIR__, "ozaki2_hill_wheeler_whiten.jl"))
end
using .Ozaki2HillWheelerWhiten

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const STRESS_REPORT_PATH = joinpath(@__DIR__, "runs", "ozaki_whiten_stress_report.txt")

function make_stress_gcm_pair(n::Int, rank_r::Int, kappa::Float64; seed::Int=2026)
    rng = MersenneTwister(seed)
    Q = Matrix(qr(randn(rng, ComplexF64, n, rank_r)).Q)
    lams = exp.(range(log(1.0), log(1.0 / kappa); length=rank_r))
    Ns = Q * Diagonal(lams) * Q'
    Ns = 0.5 .* (Ns .+ Ns')

    U_h = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
    h_spec = -collect(range(45.0, 2.0; length=n))
    Hs = U_h * Diagonal(h_spec) * U_h'
    Hs = 0.5 .* (Hs .+ Hs')
    return Ns, Hs, Q
end

function solve_two_stage_ozaki(Ns::Matrix{ComplexF64}, Hs::Matrix{ComplexF64};
                               tol::Float64=1e-12, maxiter::Int=100,
                               num_moduli::Int=16, min_dim::Int=256)
    n = size(Ns, 1)
    n2 = 2 * n
    N_dr = Float64[real(Ns) -imag(Ns); imag(Ns) real(Ns)]
    N_dr = 0.5 .* (N_dr .+ N_dr')

    W_dr_g, _, P_dr_g, _, info = Ozaki2HillWheelerWhiten.ozaki_psd_inv_sqrt(
        CuMatrix{Float64}(N_dr); tol=tol, maxiter=maxiter, num_moduli=num_moduli, min_dim=min_dim
    )
    W_dr = Array(W_dr_g)
    P_dr = Array(P_dr_g)

    W_c = W_dr[1:n, 1:n] .+ im .* W_dr[(n + 1):n2, 1:n]
    W_c = 0.5 .* (W_c .+ W_c')
    P_raw = W_c * Ns * W_c
    P_c = P_dr[1:n, 1:n] .+ im .* P_dr[(n + 1):n2, 1:n]
    P_c = 0.5 .* (P_c .+ P_c')

    proj_idem = norm(P_c * P_c - P_c) / max(1.0, norm(P_c))
    wnw_p = norm(P_raw - P_c) / max(1.0, norm(P_c))

    H_w = Hermitian(0.5 .* (W_c' * Hs * W_c .+ (W_c' * Hs * W_c)'))
    G = eigen(H_w)

    keep_idx = Int[]
    g_cols = Vector{Vector{ComplexF64}}()
    for i in 1:n
        v = G.vectors[:, i]
        if norm(P_c * v) > 0.5
            g = W_c * v
            nrm = real(dot(g, Ns * g))
            if nrm > 0.0
                push!(keep_idx, i)
                push!(g_cols, g ./ sqrt(nrm))
            end
        end
    end
    g_vecs = isempty(g_cols) ? zeros(ComplexF64, n, 0) : hcat(g_cols...)
    return (evals=real.(G.values[keep_idx]), vecs=g_vecs,
            iters=(info.pinv_iters, info.ns_iters), converged=info.converged,
            proj_idem=proj_idem, wnw_p=wnw_p, elapsed=info.elapsed)
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== High-κ⁺ & Large-Scale (n=2048, 2n_DR=4096) Ozaki-II Whitening Stress Test ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    # GPU JIT Warm-up
    Nw, Hw, _ = make_stress_gcm_pair(256, 192, 10.0; seed=9)
    _ = solve_hill_wheeler(Nw, Hw; method=:ozaki_whiten, use_gpu=true, use_crt=true, num_moduli=16, min_dim=256)
    _ = solve_hill_wheeler(Nw, Hw; method=:ozaki_whiten, use_gpu=true, use_crt=false, min_dim=256)
    _ = solve_two_stage_ozaki(Nw, Hw; tol=1e-12, maxiter=80, num_moduli=16, min_dim=256)
    CUDA.synchronize()

    # -----------------------------------------------------------------------
    # Test 1A: Condition Number Sweep κ⁺ ∈ {1e1, 1e2, 1e3, 1e4, 1e5, 1e6} at n = 512
    # -----------------------------------------------------------------------
    n_s = 512
    r_s = 384
    logline("\n--- Test 1A: High-κ⁺ Condition Sweep at n=$n_s (2n_DR=$(2*n_s), rank=$r_s, ker=128) ---")
    logline("Part (i): Single-stage turnaround-plateau `solve_hill_wheeler_ozaki` (maxiter=100, norm_cut=1e-8)")
    logline(@sprintf("%-8s | %-4s | %-7s | %-9s | %-9s | %-9s | %-9s",
                     "κ⁺", "It", "Kept/r", "|ΔE/E|", "|c†Nc-1|", "ProjIdem", "WNW-P"))

    kappas = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6)
    two_stage_rows = String[]

    for (idx, kap) in enumerate(kappas)
        Ns, Hs, Q = make_stress_gcm_pair(n_s, r_s, kap; seed=700 + idx)
        Hq = Hermitian(0.5 .* (Q' * Hs * Q .+ (Q' * Hs * Q)'))
        Nq = Hermitian(0.5 .* (Q' * Ns * Q .+ (Q' * Ns * Q)'))
        E_ref = minimum(eigen(Hq, Nq).values)

        res1 = solve_hill_wheeler(Ns, Hs; norm_cut=1e-8, method=:ozaki_whiten,
                                  use_gpu=true, use_crt=true, num_moduli=16,
                                  min_dim=256, tol=1e-12, maxiter=100, sign_filter=false)
        if !res1.converged || isempty(res1.evals)
            logline(@sprintf("%-8.0e | %-4d | DIVERGE | %-9s | %-9s | %-9s | %-9s",
                             kap, res1.iters, "NaN(1.5^m)", "-", "-", "-"))
        else
            dE1 = abs(res1.evals[1] - E_ref) / abs(E_ref)
            cNc1 = abs(real(dot(res1.vecs[:, 1], Ns * res1.vecs[:, 1])) - 1.0)
            logline(@sprintf("%-8.0e | %-4d | %3d/%-3d | %9.3e | %9.3e | %9.3e | %9.3e",
                             kap, res1.iters, length(res1.evals), r_s, dE1, cNc1, res1.proj_idem, res1.wnw_p_err))
            if kap <= 1e2
                @assert length(res1.evals) == r_s
                @assert dE1 <= 1e-11
                @assert res1.proj_idem <= 1e-11
            end
        end

        res2 = solve_two_stage_ozaki(Ns, Hs; tol=1e-12, maxiter=100, num_moduli=16, min_dim=256)
        if !res2.converged || isempty(res2.evals)
            push!(two_stage_rows,
                  @sprintf("%-8.0e | %2d/%-2d | %3d/%-3d | DIVERGED  | -         | %9.3e | %9.3e | %7.4fs",
                           kap, res2.iters[1], res2.iters[2], length(res2.evals), r_s,
                           res2.proj_idem, res2.wnw_p, res2.elapsed))
        else
            dE2 = abs(res2.evals[1] - E_ref) / abs(E_ref)
            cNc2 = abs(real(dot(res2.vecs[:, 1], Ns * res2.vecs[:, 1])) - 1.0)
            push!(two_stage_rows,
                  @sprintf("%-8.0e | %2d/%-2d | %3d/%-3d | %9.3e | %9.3e | %9.3e | %9.3e | %7.4fs",
                           kap, res2.iters[1], res2.iters[2], length(res2.evals), r_s,
                           dE2, cNc2, res2.proj_idem, res2.wnw_p, res2.elapsed))
        end
    end

    logline("\nPart (ii): Two-stage range-projected `ozaki_psd_inv_sqrt` (pinv -> coupled NS inside Range(P))")
    logline(@sprintf("%-8s | %-5s | %-7s | %-9s | %-9s | %-9s | %-9s | %-8s",
                     "κ⁺", "It", "Kept/r", "|ΔE/E|", "|c†Nc-1|", "ProjIdem", "WNW-P", "Time"))
    for row in two_stage_rows
        logline(row)
    end

    GC.gc()
    CUDA.reclaim()

    # -----------------------------------------------------------------------
    # Test 1B: Large-Scale n = 2048 (2n_DR = 4096, rank = 1536, κ⁺ = 10)
    # -----------------------------------------------------------------------
    n_big = 2048
    r_big = 1536
    logline("\n--- Test 1B: Large-Scale GB10 Throughput at n=$n_big (2n_DR=$(2*n_big), rank=$r_big, κ⁺=10) ---")
    Ns_b, Hs_b, Q_b = make_stress_gcm_pair(n_big, r_big, 10.0; seed=999)
    Hq_b = Hermitian(0.5 .* (Q_b' * Hs_b * Q_b .+ (Q_b' * Hs_b * Q_b)'))
    Nq_b = Hermitian(0.5 .* (Q_b' * Ns_b * Q_b .+ (Q_b' * Ns_b * Q_b)'))
    E_ref_b = minimum(eigen(Hq_b, Nq_b).values)

    res_crt_b = solve_hill_wheeler(Ns_b, Hs_b; norm_cut=1e-5, method=:ozaki_whiten,
                                   use_gpu=true, use_crt=true, num_moduli=16, min_dim=256,
                                   sign_filter=false)
    res_fp64_b = solve_hill_wheeler(Ns_b, Hs_b; norm_cut=1e-5, method=:ozaki_whiten,
                                    use_gpu=true, use_crt=false, num_moduli=16, min_dim=256,
                                    sign_filter=false)

    n2_b = 2 * n_big
    flops_b = Float64(res_crt_b.iters) * 3.0 * 2.0 * Float64(n2_b)^3
    tflops_b = (flops_b / res_crt_b.elapsed) * 1e-12
    speedup_b = res_fp64_b.elapsed / res_crt_b.elapsed

    E0_b = res_crt_b.evals[1]
    c0_b = res_crt_b.vecs[:, 1]
    rel_E_b = abs(E0_b - E_ref_b) / abs(E_ref_b)
    cNc_b = abs(real(dot(c0_b, Ns_b * c0_b)) - 1.0)
    wnw_p_b = norm(res_crt_b.W * Ns_b * res_crt_b.W - res_crt_b.P) / max(1.0, norm(res_crt_b.P))

    logline(@sprintf("  n=%d (2n_DR=%d, rank=%d, iters=%d): CRT=%.4fs (%.2f TFLOPS) vs FP64=%.4fs -> Speedup=%.2fx",
                     n_big, n2_b, r_big, res_crt_b.iters, res_crt_b.elapsed, tflops_b, res_fp64_b.elapsed, speedup_b))
    logline(@sprintf("  Residuals: |ΔE/E|=%.3e | |c†Nc-1|=%.3e | ProjIdem=%.3e | ||WNW-P||=%.3e | Kept=%d/%d",
                     rel_E_b, cNc_b, res_crt_b.proj_idem, wnw_p_b, length(res_crt_b.evals), r_big))

    @assert res_crt_b.converged && res_fp64_b.converged
    @assert length(res_crt_b.evals) == r_big
    @assert rel_E_b <= 1e-11
    @assert cNc_b <= 1e-11
    @assert res_crt_b.proj_idem <= 1e-11
    @assert wnw_p_b <= 1e-11

    logline("\nALL_OZAKI_WHITEN_STRESS_CHECKS_PASSED")
    mkpath(dirname(STRESS_REPORT_PATH))
    write(STRESS_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", STRESS_REPORT_PATH)
end

main()
