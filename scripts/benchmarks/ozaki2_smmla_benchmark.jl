#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
# Accuracy and performance comparison of our aarch64 i8mm SMMLA assembly
# Ozaki-II kernel against OpenBLAS Float64, pure-Julia Ozaki2.crt_dgemm_cpu!,
# and MPFR BigFloat reference (Kouya arXiv:2609.27831v1 benchmark).

using LinearAlgebra
using Printf
using Random
using NuclearV2

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "Ozaki2SMMLA.jl"))
using .Ozaki2SMMLA

function main()
    Random.seed!(20261223)

    println("=== 1. Exact INT8 x INT8 -> INT32 SMMLA Assembly Verification ===")
    for (M, K, N) in ((7, 13, 9), (64, 64, 64), (256, 256, 256), (512, 512, 512))
        A = rand(Int8(-127):Int8(127), M, K)
        B = rand(Int8(-127):Int8(127), K, N)
        C_asm = smmla_int8_gemm(A, B)
        C_ref = Int32.(A) * Int32.(B)
        max_err = maximum(abs.(C_asm .- C_ref))
        @printf("  INT8 (%4d x %4d x %4d): max |C_smmla - C_ref| = %d\n", M, K, N, max_err)
        @assert max_err == 0
    end

    println("\n=== 2. Standalone aarch64 SMMLA INT8 GEMM Throughput (20 cores) ===")
    for N in (512, 1024, 2048)
        A = rand(Int8(-127):Int8(127), N, N)
        B = rand(Int8(-127):Int8(127), N, N)
        C = Matrix{Int32}(undef, N, N)
        smmla_int8_gemm!(C, A, B) # warmup
        nrep = N <= 1024 ? 10 : 5
        t0 = time_ns()
        for _ in 1:nrep
            smmla_int8_gemm!(C, A, B)
        end
        dt = (time_ns() - t0) / 1e9 / nrep
        tops = (2.0 * N^3) / dt / 1e12
        @printf("  N=%4d: %.4f ms/GEMM  (%.3f INT8 TOP/s)\n", N, dt * 1e3, tops)
    end

    println("\n=== 3. End-to-End Accuracy & Speed Comparison vs Standard Implementations ===")
    setprecision(BigFloat, 256)
    @printf("%-6s | %-11s %-11s %-11s %-11s | %-10s %-10s %-10s\n",
            "N", "MPFR(s)", "BLAS(s)", "Ozaki2JL(s)", "SMMLA(s)",
            "err_BLAS", "err_OzJL", "err_SMMLA")
    println("-"^95)

    for N in (256, 512)
        A = randn(N, N)
        B = randn(N, N)

        # Warmups
        _ = A * B
        C_oz = zeros(Float64, N, N)
        crt_dgemm_cpu!(C_oz, A, B; num_moduli=16)
        _ = ozaki2_smmla_gemm(A, B)

        t_mpfr = @elapsed begin
            C_mpfr = BigFloat.(A) * BigFloat.(B)
        end
        t_blas = @elapsed begin
            C_blas = A * B
        end
        t_ozjl = @elapsed begin
            crt_dgemm_cpu!(C_oz, A, B; num_moduli=16)
        end
        t_smmla = @elapsed begin
            C_smmla = ozaki2_smmla_gemm(A, B)
        end

        ref64 = Float64.(C_mpfr)
        denom = norm(ref64)
        err_blas = norm(C_blas .- ref64) / denom
        err_ozjl = norm(C_oz .- ref64) / denom
        err_smmla = norm(C_smmla .- ref64) / denom

        @printf("%-6d | %-11.4f %-11.5f %-11.4f %-11.4f | %-10.2e %-10.2e %-10.2e\n",
                N, t_mpfr, t_blas, t_ozjl, t_smmla, err_blas, err_ozjl, err_smmla)
    end
end

main()
