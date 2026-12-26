#!/usr/bin/env julia
#=
Cortex-X925 CPU Microkernel (FP64 NEON + i8mm SMMLA Ozaki-II) vs OpenBLAS & GB10 GPU
====================================================================================
Benchmarks N in {60, 120, 256, 512, 1024, 2048} across:
  1. Default Julia OpenBLAS (unpinned generic armv8)
  2. OpenBLAS forced to NEOVERSEV2 pinned to 10 Cortex-X925 cores (5-9, 15-19)
  3. Clean-room Apache-2.0 x925_dgemm_fp64 (8x6 NEON float64x2_t, X925-pinned)
  4. Clean-room Apache-2.0 x925_dgemm_i8mm_ozaki2 (8x8 SMMLA int8 16-mod CRT, X925-pinned)
  5. GB10 GPU cuBLAS FP64 & GB10 GPU Ozaki2CRT (INT8 Tensor Cores, 16 moduli)
=#

using CUDA
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(10)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const LIBX925 = joinpath(@__DIR__, "libx925_ozaki_gemm.so")
const REPORT_PATH = joinpath(@__DIR__, "runs", "x925_ozaki_cpu_gpu_report.txt")

x925_fp64!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}) = ccall(
    (:x925_dgemm_fp64, LIBX925), Cvoid,
    (Cint, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
    size(A, 1), size(B, 2), size(A, 2), A, B, C
)

x925_i8mm!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}) = ccall(
    (:x925_dgemm_i8mm_ozaki2, LIBX925), Cvoid,
    (Cint, Cint, Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
    size(A, 1), size(B, 2), size(A, 2), A, B, C
)

function time_median_s(fn; warmup::Int=1, trials::Int=5)
    for _ in 1:warmup
        fn()
    end
    ts = Float64[]
    for _ in 1:trials
        t0 = time_ns()
        fn()
        push!(ts, (time_ns() - t0) * 1e-9)
    end
    return sort(ts)[cld(length(ts), 2)]
end

function run_openblas_subprocess(sizes::Vector{Int}; env_extra::Dict{String,String}=Dict{String,String}(), pin_x925::Bool=false)
    jl_code = """
    using LinearAlgebra, Random, Printf
    BLAS.set_num_threads(10)
    core = unsafe_string(ccall((:openblas_get_corename64_, "libopenblas64_"), Cstring, ()))
    rng = MersenneTwister(12345)
    for n in $(repr(sizes))
        A = randn(rng, n, n); B = randn(rng, n, n); C = similar(A)
        mul!(C, A, B)
        trials = n <= 256 ? 9 : (n <= 1024 ? 5 : 3)
        ts = Float64[]
        for _ in 1:trials
            t0 = time_ns()
            mul!(C, A, B)
            push!(ts, (time_ns() - t0) * 1e-9)
        end
        tmed = sort(ts)[cld(length(ts), 2)]
        gf = 2.0 * n^3 / (tmed * 1e9)
        @printf("%s|%d|%.6f\\n", core, n, gf)
    end
    """
    env = copy(ENV)
    for (k, v) in env_extra
        env[k] = v
    end
    cmd = pin_x925 ? `taskset -c 5-9,15-19 julia -e $jl_code` : `julia -e $jl_code`
    out = read(setenv(cmd, env), String)
    res = Dict{Int, Float64}()
    core_name = ""
    for line in split(strip(out), '\n')
        parts = split(strip(line), '|')
        length(parts) == 3 || continue
        core_name = parts[1]
        res[parse(Int, parts[2])] = parse(Float64, parts[3])
    end
    return core_name, res
end

function main()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    sizes = [60, 120, 256, 512, 1024, 2048]
    logline("========================================================================================================")
    logline("GB10 Cortex-X925 (3.90 GHz) Microkernel Benchmark: OpenBLAS vs X925 NEON/i8mm vs GB10 GPU Ozaki-II CRT")
    logline("CUDA device: $(CUDA.name(CUDA.device())) | OMP_NUM_THREADS=$(get(ENV, "OMP_NUM_THREADS", "default"))")
    logline("========================================================================================================")

    # Measure isolated OpenBLAS baselines cleanly (both default unpinned armv8 and X925-pinned NEOVERSEV2)
    env_def = Dict("OPENBLAS_CORETYPE" => "")
    delete!(env_def, "OPENBLAS_CORETYPE")
    core_def, ob_def = run_openblas_subprocess(sizes; pin_x925=false)
    core_nv2, ob_nv2 = run_openblas_subprocess(sizes; env_extra=Dict("OPENBLAS_CORETYPE" => "NEOVERSEV2"), pin_x925=true)
    logline(@sprintf("  OpenBLAS baseline cores: default='%s' (unpinned) vs tuned='%s' (pinned X925 5-9,15-19)", core_def, core_nv2))
    logline("")
    logline("    N |  OB_armv8 |  OB_NV2(X925) | X925_FP64 | X925_i8mm_CRT | GPU_FP64 | GPU_Ozaki2 | err_FP64 | err_i8mm | err_GPU_CRT")
    logline("------+-----------+---------------+-----------+---------------+----------+------------+----------+----------+------------")

    rng = MersenneTwister(20261219)
    max_err_fp64 = 0.0
    max_err_i8mm = 0.0
    max_err_gpucrt = 0.0

    for n in sizes
        A = randn(rng, n, n)
        B = randn(rng, n, n)
        C_ref = A * B

        C_fp64 = zeros(Float64, n, n)
        C_i8mm = zeros(Float64, n, n)

        trials = n <= 256 ? 9 : (n <= 1024 ? 5 : 3)
        flops = 2.0 * Float64(n)^3

        t_x925 = time_median_s(() -> x925_fp64!(C_fp64, A, B); warmup=1, trials=trials)
        gf_x925 = flops / (t_x925 * 1e9)
        err_fp64 = norm(C_fp64 - C_ref) / norm(C_ref)
        max_err_fp64 = max(max_err_fp64, err_fp64)
        @assert err_fp64 < 1e-14 "X925 FP64 accuracy failure at N=$n: $err_fp64"

        t_i8mm = time_median_s(() -> x925_i8mm!(C_i8mm, A, B); warmup=1, trials=trials)
        gf_i8mm = flops / (t_i8mm * 1e9)
        err_i8mm = norm(C_i8mm - C_ref) / norm(C_ref)
        max_err_i8mm = max(max_err_i8mm, err_i8mm)
        @assert err_i8mm < 1e-13 "X925 i8mm Ozaki-II accuracy failure at N=$n: $err_i8mm"

        # GPU cuBLAS FP64 & GPU Ozaki2CRT (measured on pre-resident CuMatrix to reflect compute kernel + CRT)
        dA = CuMatrix{Float64}(A); dB = CuMatrix{Float64}(B)
        dC_fp = CUDA.zeros(Float64, n, n)
        dC_oz = CUDA.zeros(Float64, n, n)

        t_gpu_fp = time_median_s(() -> (mul!(dC_fp, dA, dB); CUDA.synchronize()); warmup=1, trials=trials)
        gf_gpu_fp = flops / (t_gpu_fp * 1e9)

        t_gpu_oz = time_median_s(() -> (Ozaki2CRT.crt_dgemm!(dC_oz, dA, dB; num_moduli=16); CUDA.synchronize()); warmup=1, trials=trials)
        gf_gpu_oz = flops / (t_gpu_oz * 1e9)
        err_gpu_oz = norm(Array(dC_oz) - C_ref) / norm(C_ref)
        max_err_gpucrt = max(max_err_gpucrt, err_gpu_oz)
        @assert err_gpu_oz < 1e-14 "GPU Ozaki2CRT accuracy failure at N=$n: $err_gpu_oz"

        logline(@sprintf(" %4d | %7.1f   | %11.1f   | %7.1f   | %11.1f   | %6.1f   | %8.1f   | %.2e | %.2e | %.2e",
                         n, ob_def[n], ob_nv2[n], gf_x925, gf_i8mm, gf_gpu_fp, gf_gpu_oz,
                         err_fp64, err_i8mm, err_gpu_oz))
    end

    logline("")
    logline(@sprintf("Peak errors: X925_FP64=%.2e | X925_i8mm_CRT=%.2e | GPU_Ozaki2CRT=%.2e (all GFLOPS)",
                     max_err_fp64, max_err_i8mm, max_err_gpucrt))
    @printf("\nRuntime: %.2f s\n", time() - t0)
    push!(lines, @sprintf("Runtime: %.2f s", time() - t0))
    logline("ALL_X925_OZAKI_CPU_GPU_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

main()
