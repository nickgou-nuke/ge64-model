# SPDX-License-Identifier: Apache-2.0
# Benchmark for Mazumder, Calotoiu, Hoefler (arXiv:2609.37693):
#   1. Scheme counts Q across formats (:int8, :e4m3, :int4, :e2m1) at K = 2^12, 2^14, 2^16
#   2. Skewed-row dynamic range effect (d = 0 vs d = 16 -> 53+16 bits)
#   3. Accuracy vs BigFloat(256) on normal (row-scaled 2^[-20, 20)) and skewed (2^[-32, 0]) matrices
#   4. End-to-end Julia timings vs BigFloat(256) and OpenBLAS Float64

using LinearAlgebra
using Random
using Printf
using NuclearV2

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "Ozaki2LowPrecision.jl"))
using .Ozaki2LowPrecision

println("=== 1. Mazumder–Calotoiu–Hoefler Scheme Table (our solver) ===")
for fmt in (:int8, :e4m3, :int4, :e2m1)
    print(@sprintf("  %-6s :", string(fmt)))
    for K in (2^12, 2^14, 2^16)
        sch = build_scheme(fmt, K)
        print(@sprintf("  K=2^%d -> Q=%2d (%2d ch, %d-bit)", Int(log2(K)), sch.Q, length(sch.channels), sch.prod_bits))
    end
    println()
end

println("\n=== 2. Skewed-Row Dynamic Range (E2M1 at K=2^14) ===")
for d in (0, 8, 16)
    sch = build_scheme(:e2m1, 2^14; extra_bits=d)
    println(@sprintf("  d=%2d (%2d bits): Q=%3d GEMMs (%2d channels, %d-bit CRT product)",
                     d, 53 + d, sch.Q, length(sch.channels), sch.prod_bits))
end

println("\n=== 3. Accuracy & Speed vs BigFloat(256) and OpenBLAS (N=64, Gaussian * 2^e, e in [-20, 20)) ===")
rng = MersenneTwister(20261223)
N = 64
setprecision(BigFloat, 256) do
    A = randn(rng, N, N) .* (2.0 .^ rand(rng, -20:19, N))
    B = randn(rng, N, N) .* (2.0 .^ rand(rng, -20:19, N))'

    t_mpfr = @elapsed C_ref = Float64.(BigFloat.(A) * BigFloat.(B))
    t_blas = @elapsed C_blas = A * B
    err_blas = norm(C_blas - C_ref) / norm(C_ref)
    println(@sprintf("  %-14s | time=%8.4f s | rel_frob_err=%.3e", "MPFR BigFloat", t_mpfr, 0.0))
    println(@sprintf("  %-14s | time=%8.4f s | rel_frob_err=%.3e", "OpenBLAS FP64", t_blas, err_blas))

    for fmt in (:int8, :e4m3, :int4, :e2m1)
        sch = build_scheme(fmt, N)
        # warmup
        ozaki2_lowprec_gemm(A, B; format=fmt, scheme=sch)
        t_el = @elapsed C_em, _ = ozaki2_lowprec_gemm(A, B; format=fmt, scheme=sch)
        err = norm(C_em - C_ref) / norm(C_ref)
        println(@sprintf("  %-14s | time=%8.4f s | rel_frob_err=%.3e | Q=%2d (%d ch)",
                         string(fmt), t_el, err, sch.Q, length(sch.channels)))
    end

    println("\n=== 4. Skewed-Row Caveat Check (row span 2^16, K=64) ===")
    # Each row has one large entry (~2^16) and smaller entries (~1), testing truncation loss vs extra_bits=16
    A_skew = randn(rng, N, N)
    A_skew[:, 1] .*= 2.0^16
    B_skew = randn(rng, N, N)
    C_ref_s = Float64.(BigFloat.(A_skew) * BigFloat.(B_skew))
    C_blas_s = A_skew * B_skew
    C_e2m1_53, sch53 = ozaki2_lowprec_gemm(A_skew, B_skew; format=:e2m1, extra_bits=0)
    C_e2m1_69, sch69 = ozaki2_lowprec_gemm(A_skew, B_skew; format=:e2m1, extra_bits=16)
    println(@sprintf("  OpenBLAS FP64           : rel_frob_err=%.3e", norm(C_blas_s - C_ref_s) / norm(C_ref_s)))
    println(@sprintf("  E2M1 (53-bit, Q=%2d)     : rel_frob_err=%.3e", sch53.Q, norm(C_e2m1_53 - C_ref_s) / norm(C_ref_s)))
    println(@sprintf("  E2M1 (53+16-bit, Q=%2d)  : rel_frob_err=%.3e", sch69.Q, norm(C_e2m1_69 - C_ref_s) / norm(C_ref_s)))
end
