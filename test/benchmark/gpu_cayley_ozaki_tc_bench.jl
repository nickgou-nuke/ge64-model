#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
using CUDA
using LinearAlgebra
using Printf
using Random

include(joinpath(@__DIR__, "..", "..", "src", "SuperGrassmannian", "CayleyOzakiTensorCoreGPU.jl"))
using .CayleyOzakiTensorCoreGPU

function main()
    if !CUDA.functional()
        println("CUDA.functional() == false; skipping GPU Tensor Core benchmark.")
        return
    end
    CUDA.allowscalar(false)
    rng = MersenneTwister(20261226)
    println("=== GPU Cayley-Ozaki-II Tensor Core Benchmark ===")
    @printf("%5s | %9s | %10s | %10s | %10s\n", "N", "Time(s)", "idem_err", "tr_drift", "dE")
    println("-"^56)
    for N in (128, 256, 512, 1024)
        k = N ÷ 2
        d = vcat(range(-2.0, -0.1; length=k), range(0.1, 2.0; length=N - k))
        H = Diagonal(d) |> Matrix{Float64}
        H[1, k + 1] = 0.2; H[k + 1, 1] = 0.2
        P0 = Diagonal(vcat(ones(Float64, k), zeros(Float64, N - k))) |> Matrix{Float64}
        P0[1, k + 1] = 0.1; P0[k + 1, 1] = 0.1
        for _ in 1:3
            P2 = P0 * P0
            P0 = 3.0 .* P2 .- 2.0 .* (P2 * P0)
        end
        crt = run_gpu_resident_crt_bch4(P0, H; dt=0.08, n_steps=20, gamma=1.0, mcweeny_passes=2, num_moduli=16)
        if N <= 512
            res = run_cayley_ozaki_gpu_flow(P0, H; dt=0.08, n_steps=20, n_slices=6)
            @printf("%5d | %9.4f | %10.2e | %10.2e | %10.4f  || CRT-BCH4: %7.4fs idem=%.2e dE=%.4f\n",
                    N, res.elapsed_s, res.idem_err, res.tr_drift, res.dE,
                    crt.elapsed_s, crt.idem_err, crt.dE)
        else
            @printf("%5d | %9s | %10s | %10s | %10s  || CRT-BCH4: %7.4fs idem=%.2e dE=%.4f\n",
                    N, "—", "—", "—", "—",
                    crt.elapsed_s, crt.idem_err, crt.dE)
        end
    end
end

main()
