#!/usr/bin/env julia
# bin/ozaki2_gemm.jl
# Standalone demonstration of the Ozaki-II CRT GEMM dispatcher.
#
#   julia --project=. bin/ozaki2_gemm.jl cpu 256
#   julia --project=dmrg_env bin/ozaki2_gemm.jl gpu 512 15
#
# Uses the unified `Ozaki2CRT.ozaki2_gemm!` dispatcher (backend=:auto) from
# ozaki2_julia_bridge.jl: routes to the GB10 fine-tuned Ozaki-II
# INT8->INT32 CRT Tensor-Core kernel (`libozaki2_crt.so`) when a GPU is
# available and min(M,N,K) >= min_dim, otherwise to the CPU `crt_dgemm_cpu!`
# emulator. Prints relative error vs BLAS A*B.

using LinearAlgebra
using Random

# Load CUDA.jl if it is installed (for the GPU path). World-age fix:
# eager primary-context creation before any CuArray allocation, same as
# test/smoke.jl. Wrapped in a check so CPU-only hosts skip cleanly.
if Base.find_package("CUDA") !== nothing
    Base.eval(Main, :(using CUDA))
    Base.eval(Main, :(CuContext(CuDevice(0))))
end

# Include the bridge verbatim; Ozaki2CRT's `_HAS_CUDA` then becomes true
# in sessions where CUDA.jl was loaded above.
include(joinpath(@__DIR__, "..", "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

function run_gemm(args::Vector{String})
    if length(args) < 2
        println(stderr, "Usage: julia bin/ozaki2_gemm.jl <cpu|gpu> <n> [num_moduli]")
        exit(2)
    end
    mode = lowercase(args[1])
    n = parse(Int, args[2])
    num_moduli = length(args) >= 3 ? parse(Int, args[3]) : 16
    @assert n > 0 "n must be positive"
    @assert num_moduli in (15, 16) "num_moduli must be 15 or 16"

    backend = mode == "cpu" ? :cpu_ozaki2 : (mode == "gpu" ? :gpu_ozaki2 : error("mode must be cpu|gpu"))
    if backend == :gpu_ozaki2 && !Ozaki2CRT.has_gb10_ozaki2()
        println("GPU Ozaki-II CRT not available (CUDA device or libozaki2_crt.so absent).")
        exit(0)
    end

    rng = MersenneTwister(1234)
    A = randn(rng, n, n)
    B = randn(rng, n, n)
    C = zeros(n, n)
    Ozaki2CRT.ozaki2_gemm!(C, A, B;
                          alpha=1.0, beta=0.0,
                          num_moduli=num_moduli,
                          backend=backend)
    ref = A * B
    rel = norm(C - ref) / norm(ref)
    println("Ozaki2_gemm backend=$backend  n=$n  num_moduli=$num_moduli  rel_err=$rel")
end

run_gemm(ARGS)
