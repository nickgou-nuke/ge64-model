#!/usr/bin/env bash
set -euo pipefail

SO_SRC="/tmp/libozaki2_preload.so"
SO_DST="/home/goutev/ge64-model/libozaki2_preload.so"
if [[ -f "$SO_SRC" ]]; then
    cp -f "$SO_SRC" "$SO_DST"
fi

BENCH_JL="/home/goutev/ge64-model/_bench_ozaki_sweep.jl"
cat << 'EOF' > "$BENCH_JL"
using CUDA, LinearAlgebra, Printf, Random
include("/home/goutev/ge64-model/ozaki2_julia_bridge.jl")
using .Ozaki2CRT

function bench_op!(fn)
    fn()
    CUDA.synchronize()
    return fn
end

function run_sweep()
    Random.seed!(42)
    CUDA.seed!(42)
    dims = [256, 512, 1024, 2048, 4096]

    println("================================================================================================================")
    println("  GB10 (sm_121) Crossover Sweep: Native FP64 cuBLAS vs Ozaki-II CRT (S=15 & S=16)")
    println("================================================================================================================")
    @printf("%-6s | %-15s | %10s | %11s | %10s | %8s | %10s\n",
            "N", "Mode", "Block(Nx4)", "Square(NxN)", "TFLOPS(Sq)", "Speedup", "RelFrobSq")
    println("----------------------------------------------------------------------------------------------------------------")

    for N in dims
        A = CUDA.randn(Float64, N, N)
        B_sq = CUDA.randn(Float64, N, N)
        V_blk = CUDA.randn(Float64, N, 4)
        C_ref = CUDA.zeros(Float64, N, N)
        C_sq = CUDA.zeros(Float64, N, N)
        W_blk = CUDA.zeros(Float64, N, 4)

        n_iters = N <= 512 ? 20 : (N <= 2048 ? 10 : 3)

        # Warmup & Reference FP64
        mul!(C_ref, A, B_sq)
        mul!(W_blk, A, V_blk)
        CUDA.synchronize()
        norm_ref = norm(C_ref)

        t0 = time()
        for _ in 1:n_iters
            mul!(W_blk, A, V_blk)
        end
        CUDA.synchronize()
        ms_blk_fp64 = (time() - t0) * 1000.0 / n_iters

        t1 = time()
        for _ in 1:n_iters
            mul!(C_ref, A, B_sq)
        end
        CUDA.synchronize()
        ms_sq_fp64 = (time() - t1) * 1000.0 / n_iters
        tf_fp64 = (2.0 * Float64(N)^3) / (ms_sq_fp64 * 1e9)

        @printf("%-6d | %-15s | %7.3f ms | %8.3f ms | %10.2f | %7.2fx | %10s\n",
                N, "NATIVE_FP64", ms_blk_fp64, ms_sq_fp64, tf_fp64, 1.0, "0.0 (ref)")

        for S in (15, 16)
            Ozaki2CRT.crt_dgemm!(W_blk, A, V_blk; num_moduli=S)
            Ozaki2CRT.crt_dgemm!(C_sq, A, B_sq; num_moduli=S)
            CUDA.synchronize()
            rel_frob = norm(C_sq .- C_ref) / norm_ref

            tb = time()
            for _ in 1:n_iters
                Ozaki2CRT.crt_dgemm!(W_blk, A, V_blk; num_moduli=S)
            end
            CUDA.synchronize()
            ms_blk = (time() - tb) * 1000.0 / n_iters

            ts = time()
            for _ in 1:n_iters
                Ozaki2CRT.crt_dgemm!(C_sq, A, B_sq; num_moduli=S)
            end
            CUDA.synchronize()
            ms_sq = (time() - ts) * 1000.0 / n_iters
            tf_sq = (2.0 * Float64(N)^3) / (ms_sq * 1e9)
            spd = ms_sq_fp64 / ms_sq

            @printf("%-6d | %-15s | %7.3f ms | %8.3f ms | %10.2f | %7.2fx | %10.3e\n",
                    N, "OZAKI2_CRT_S$S", ms_blk, ms_sq, tf_sq, spd, rel_frob)
        end
        println("----------------------------------------------------------------------------------------------------------------")
        CUDA.unsafe_free!(A); CUDA.unsafe_free!(B_sq); CUDA.unsafe_free!(V_blk)
        CUDA.unsafe_free!(C_ref); CUDA.unsafe_free!(C_sq); CUDA.unsafe_free!(W_blk)
        GC.gc(false)
    end
end

run_sweep()
EOF

JULIA_CUDA_SOFT_MEMORY_LIMIT=4GiB JULIA_CUDA_MEMORY_POOL=none /home/goutev/.local/bin/julia "$BENCH_JL"
rm -f "$BENCH_JL"
