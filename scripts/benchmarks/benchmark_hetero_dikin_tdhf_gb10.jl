#!/usr/bin/env julia
#=
benchmark_hetero_dikin_tdhf_gb10.jl
===================================
Live Heterogeneous CPU-GPU Dispatcher Benchmark:
  - Wires clean-room Cortex-X925 FP64 (libx925_ozaki_gemm.so) for N <= 256
    and GB10 Blackwell Tensor-Core Ozaki-II INT8 CRT for N > 256
  - Runs end-to-end [2/2] Pade-Cayley TDHF + Dikin-Logit-SCF iterations
    across N = 120 (live 64Ge doubled-real block), N = 512, and N = 1024
  - Compares OpenBLAS CPU vs X925_FP64 vs GPU_Ozaki2 vs HeteroDispatchGB10
=#

using LinearAlgebra
using Printf
using Random
using CUDA

include(joinpath(@__DIR__, "x925_gpu_hetero_dispatch.jl"))
using .HeteroDispatchGB10

const HETERO_REPORT = joinpath(@__DIR__, "runs", "hetero_dikin_tdhf_report.txt")

function make_doubled_nuclear_system(n::Int; seed::Int = 20261219)
    @assert iseven(n)
    m = div(n, 2)
    rng = MersenneTwister(seed + n)
    X = randn(rng, m, m)
    H0 = 0.5 * (X + transpose(X)) ./ sqrt(Float64(m))
    for i in 1:m
        H0[i, i] += (i <= div(m, 2) ? -1.5 : 1.5)
    end
    F = eigen(Symmetric(H0))
    occ = div(m, 2)
    U0 = F.vectors[:, 1:occ]
    R0_sub = U0 * transpose(U0)
    K = 0.12 * (randn(rng, m, m) .- randn(rng, m, m)) ./ sqrt(Float64(m))
    K = 0.5 * (K - transpose(K))
    Uk = exp(K)
    R_sub = 0.5 * (Uk * R0_sub * transpose(Uk) + transpose(Uk * R0_sub * transpose(Uk)))

    H_dbl = zeros(Float64, n, n)
    H_dbl[1:m, 1:m] .= H0
    H_dbl[m+1:n, m+1:n] .= H0

    R_dbl = zeros(Float64, n, n)
    R_dbl[1:m, 1:m] .= R_sub
    R_dbl[m+1:n, m+1:n] .= R_sub

    J_dbl = zeros(Float64, n, n)
    for i in 1:m
        J_dbl[i, m + i] = 1.0
        J_dbl[m + i, i] = -1.0
    end
    return H_dbl, R_dbl, J_dbl, H0, R_sub
end

function alloc_ws(n::Int; with_gpu::Bool = true)
    base = (
        HR = Matrix{Float64}(undef, n, n),
        RH = Matrix{Float64}(undef, n, n),
        A  = Matrix{Float64}(undef, n, n),
        A2 = Matrix{Float64}(undef, n, n),
        Np = Matrix{Float64}(undef, n, n),
        Dp = Matrix{Float64}(undef, n, n),
        U  = Matrix{Float64}(undef, n, n),
        UR = Matrix{Float64}(undef, n, n),
    )
    if with_gpu && HeteroDispatchGB10.Ozaki2CRT.has_gb10_ozaki2()
        return merge(base, (
            dA = CUDA.zeros(Float64, n, n),
            dB = CUDA.zeros(Float64, n, n),
            dC = CUDA.zeros(Float64, n, n),
        ))
    else
        return base
    end
end

function run_tdhf_loop(H_dbl::Matrix{Float64}, R0::Matrix{Float64}, J_dbl::Matrix{Float64}, nsteps::Int, dt::Float64, backend::Symbol; crossover::Int=256)
    n = size(H_dbl, 1)
    ws = alloc_ws(n; with_gpu=(backend == :gb10_ozaki2 || (backend == :hetero && n > crossover)))
    R = copy(R0)
    R_next = similar(R)
    tag_used = :none
    E0 = tr(H_dbl * R)
    t0 = time_ns()
    for _ in 1:nsteps
        tag_used = cayley_tdhf_step_hetero!(R_next, R, H_dbl, J_dbl, dt; backend=backend, crossover=crossover, ws=ws)
        R .= R_next
    end
    elapsed = (time_ns() - t0) * 1e-9
    E_end = tr(H_dbl * R)
    rel_dE = abs(E_end - E0) / max(1.0, abs(E0))
    idem_err = norm(R * R - R) / max(1.0, norm(R))
    return (elapsed = elapsed, R = R, tag = tag_used, rel_dE = rel_dE, idem_err = idem_err)
end

function run_dikin_scf_step!(R::Matrix{Float64}, H::Matrix{Float64}, eta::Float64, backend::Symbol, ws, crossover::Int)
    tag = dikin_cayley_step_hetero!(ws.UR, R, H, eta; backend=backend, crossover=crossover, ws=ws)
    R .= ws.UR
    return tag
end

function run_resident_gemm_loop(n::Int, niters::Int, backend::Symbol; crossover::Int = 256)
    rng = MersenneTwister(9900 + n)
    A = randn(rng, n, n)
    B = randn(rng, n, n)
    C = zeros(Float64, n, n)
    dA = n > crossover || backend == :gb10_ozaki2 ? CuMatrix{Float64}(A) : nothing
    dB = n > crossover || backend == :gb10_ozaki2 ? CuMatrix{Float64}(B) : nothing
    dC = n > crossover || backend == :gb10_ozaki2 ? CUDA.zeros(Float64, n, n) : nothing

    # Warmup
    if backend == :openblas
        mul!(C, A, B)
    elseif backend == :x925_fp64
        x925_fp64!(C, A, B)
    elseif backend == :gb10_ozaki2
        HeteroDispatchGB10.Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=16); CUDA.synchronize()
    else
        hetero_dgemm_resident!(dC, dA, dB, C, A, B; crossover=crossover, num_moduli=16)
        n > crossover && CUDA.synchronize()
    end

    t0 = time_ns()
    tag = :none
    for _ in 1:niters
        if backend == :openblas
            mul!(C, A, B); tag = :openblas
        elseif backend == :x925_fp64
            x925_fp64!(C, A, B); tag = :x925_fp64
        elseif backend == :gb10_ozaki2
            HeteroDispatchGB10.Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=16)
            tag = :gb10_ozaki2
        else
            tag = hetero_dgemm_resident!(dC, dA, dB, C, A, B; crossover=crossover, num_moduli=16)
        end
    end
    (tag == :gb10_ozaki2) && CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9
    gf = niters * 2.0 * Float64(n)^3 / (elapsed * 1e9)
    C_host = (tag == :gb10_ozaki2) ? Array(dC) : C
    C_ref = A * B
    rel_err = norm(C_host - C_ref) / norm(C_ref)
    return (elapsed = elapsed, gflops = gf, tag = tag, rel_err = rel_err)
end

function main()
    @assert isfile(LIBX925) "Missing libx925_ozaki_gemm.so at $LIBX925"
    @assert HeteroDispatchGB10.Ozaki2CRT.has_gb10_ozaki2() "GB10 GPU Ozaki2CRT unavailable"
    mkpath(dirname(HETERO_REPORT))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t_all = time()

    logline("==============================================================================================================")
    logline("LIVE HETEROGENEOUS CPU-GPU DISPATCH BENCHMARK: X925_FP64 (N<=256) + GB10 Ozaki2CRT (N>256)")
    logline("==============================================================================================================")

    # Warmup one small call on both paths
    H_w, R_w, J_w, _, _ = make_doubled_nuclear_system(64)
    _ = run_tdhf_loop(H_w, R_w, J_w, 2, 0.02, :x925_fp64)
    _ = run_tdhf_loop(H_w, R_w, J_w, 2, 0.02, :gb10_ozaki2)

    logline("\n--- Part 1: Resident Inner-Loop Matrix Kernel Dispatch (crossover = 256) ---")
    logline("   N | iters |  OpenBLAS | X925_FP64 | GPU_Ozaki2 | HeteroDispatch | HeteroTag     | Speedup vs OB | RelErr")
    logline("-----+-------+-----------+-----------+------------+----------------+---------------+---------------+---------")
    gemm_configs = [(120, 200), (256, 80), (512, 40), (1024, 20), (2048, 10)]
    for (n, iters) in gemm_configs
        ob  = run_resident_gemm_loop(n, iters, :openblas)
        x9  = run_resident_gemm_loop(n, iters, :x925_fp64)
        gp  = run_resident_gemm_loop(n, iters, :gb10_ozaki2)
        het = run_resident_gemm_loop(n, iters, :hetero; crossover=256)
        spd = ob.elapsed / het.elapsed
        logline(@sprintf("%4d | %5d | %6.1f GF | %6.1f GF | %7.1f GF | %11.1f GF | %-13s | %12.2fx | %.2e",
                         n, iters, ob.gflops, x9.gflops, gp.gflops, het.gflops, string(het.tag), spd, het.rel_err))
        @assert het.rel_err < 1e-13
        if n <= 256
            @assert het.tag == :x925_fp64
        else
            @assert het.tag == :gb10_ozaki2
        end
    end

    logline("\n--- Part 2: End-to-End [2/2] Pade-Cayley TDHF + Dikin Projector Trajectory Loop ---")
    logline("   N | steps |   dt | OpenBLAS [ms] | X925_FP64 [ms] | GPU_Ozaki2 [ms] | Hetero [ms] | Backend      | rel||R^2-R|| | rel|dE/E| | R_diff")
    logline("-----+-------+------+---------------+----------------+-----------------+-------------+--------------+--------------+-----------+---------")

    tdhf_configs = [(120, 100, 0.04), (512, 20, 0.02), (1024, 10, 0.02)]
    for (n, steps, dt) in tdhf_configs
        H_dbl, R0, J_dbl, H_sub, R_sub = make_doubled_nuclear_system(n)
        res_ob  = run_tdhf_loop(H_dbl, R0, J_dbl, steps, dt, :openblas)
        res_x9  = run_tdhf_loop(H_dbl, R0, J_dbl, steps, dt, :x925_fp64)
        res_gp  = run_tdhf_loop(H_dbl, R0, J_dbl, steps, dt, :gb10_ozaki2)
        res_het = run_tdhf_loop(H_dbl, R0, J_dbl, steps, dt, :hetero; crossover=256)
        rdiff = norm(res_het.R - res_ob.R) / norm(res_ob.R)
        logline(@sprintf("%4d | %5d | %.2f | %13.2f | %14.2f | %15.2f | %11.2f | %-12s | %.2e     | %.2e  | %.2e",
                         n, steps, dt,
                         1e3 * res_ob.elapsed, 1e3 * res_x9.elapsed, 1e3 * res_gp.elapsed, 1e3 * res_het.elapsed,
                         string(res_het.tag), res_het.idem_err, res_het.rel_dE, rdiff))
        @assert res_het.idem_err < 1e-12 "Idempotency error too large at N=$n: $(res_het.idem_err)"
        @assert res_het.rel_dE < 1e-11 "Energy drift too large at N=$n: $(res_het.rel_dE)"
        @assert rdiff < 1e-12 "Trajectory mismatch vs OpenBLAS at N=$n: $rdiff"
        @assert (n <= 256 ? res_het.tag == :x925_fp64 : res_het.tag == :gb10_ozaki2)
    end

    # Quick Dikin-Cayley gradient descent verification at N=120 using hetero dispatcher
    _, _, _, H_d, R_d = make_doubled_nuclear_system(240; seed=777) # 120x120 real subspace
    ws_d = alloc_ws(120; with_gpu=false)
    E_start = tr(H_d * R_d)
    for k in 1:60
        run_dikin_scf_step!(R_d, H_d, 0.25, :hetero, ws_d, 256)
    end
    E_min_exact = sum(eigen(Symmetric(H_d)).values[1:60])
    E_after = tr(H_d * R_d)
    dE_drop = E_after - E_start
    grad_norm = norm(H_d * R_d - R_d * H_d)
    logline(@sprintf("\n64Ge N=120 Dikin-Cayley SCF (60 steps, :x925_fp64): E_start=%.4f -> E_end=%.4f (E_HF_exact=%.4f, drop=%.4f, ||[H,R]||=%.2e)",
                     E_start, E_after, E_min_exact, dE_drop, grad_norm))
    @assert dE_drop < -0.01 && abs(E_after - E_min_exact) < 1e-3

    rt = time() - t_all
    logline(@sprintf("Runtime: %.2f s", rt))
    logline("ALL_HETERO_DIKIN_TDHF_CHECKS_PASSED")
    write(HETERO_REPORT, join(lines, "\n") * "\n")
    println("Wrote report: ", HETERO_REPORT)
end

main()
