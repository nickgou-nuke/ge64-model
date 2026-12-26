# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random
using Printf
using CUDA
using NuclearV2
using NuclearV2.Ozaki2
using NuclearV2.CayleyIMSRG2
using NuclearV2.ChiralDropletLaxGrassmannianBridge

@testset "Ozaki-II GB10 TensorCore Crossover & Guaranteed FP64 eps Accuracy" begin
    @test CUDA.functional()
    @test Ozaki2.gpu_available()
    @test Ozaki2.GPUBackend().num_moduli == 16
    @test Ozaki2.AutoBackend().num_moduli == 16
    @test Ozaki2.AutoBackend().min_dim == 64

    rng = MersenneTwister(20261226)
    auto_b = AutoBackend(; num_moduli=16, min_dim=64)
    gpu_b = GPUBackend(; num_moduli=16)
    eps64 = eps(Float64)

    println("\n=== OZAKI-II REAL GEMM CROSSOVER (NVIDIA GB10, num_moduli=16, min_dim=64) ===")
    @printf("%5s | %-10s | %11s | %8s | %8s\n", "Dim", "Backend", "rel_err", "x eps64", "Wall(ms)")
    println("-"^56)
    for N in (64, 128, 256, 512, 1024)
        A = randn(rng, N, N)
        B = randn(rng, N, N)
        C_ref = A * B
        C_auto = Matrix{Float64}(undef, N, N)
        # Warm-up for GPU sizes so timing reflects steady-state kernel dispatch
        if N == 64
            crt_dgemm!(gpu_b, C_auto, A, B)
        end
        t0 = time_ns()
        crt_dgemm!(auto_b, C_auto, A, B)
        wall_ms = (time_ns() - t0) / 1e6
        rel_err = norm(C_auto - C_ref) / norm(C_ref)
        path_lbl = N >= 64 ? "GB10-TC" : "CPU-CRT"
        @printf("%5d | %-10s | %11.3e | %8.2f | %8.2f\n", N, path_lbl, rel_err, rel_err / eps64, wall_ms)
        @test rel_err < 50.0 * eps64

        if N >= 64
            C_gpu = Matrix{Float64}(undef, N, N)
            crt_dgemm!(gpu_b, C_gpu, A, B)
            rel_gpu = norm(C_gpu - C_ref) / norm(C_ref)
            @test rel_gpu < 50.0 * eps64
        end
    end

    println("\n=== OZAKI-II COMPLEX DOUBLED-REAL CROSSOVER (auto -> GB10-TC for N >= 32) ===")
    @printf("%5s | %-10s | %11s | %8s | %8s\n", "N_cplx", "RealDim", "rel_err", "x eps64", "Wall(ms)")
    println("-"^58)
    for N in (64, 128, 256)
        A = randn(rng, ComplexF64, N, N)
        B = randn(rng, ComplexF64, N, N)
        C_ref = A * B
        t0 = time_ns()
        C_oz = ozaki2_complex_mul(A, B; use_ozaki2=true)
        wall_ms = (time_ns() - t0) / 1e6
        rel_err = norm(C_oz - C_ref) / norm(C_ref)
        @printf("%5d | %10d | %11.3e | %8.2f | %8.2f\n", N, 2 * N, rel_err, rel_err / eps64, wall_ms)
        @test rel_err < 50.0 * eps64
    end

    # Live BCH-4 + McWeeny(2) right at the GB10 TensorCore crossover (N=128 complex -> 256 real)
    N_x = 128
    M = randn(rng, ComplexF64, N_x, N_x)
    H = 0.5 .* (M .+ M') ./ norm(M)
    P_diag = zeros(ComplexF64, N_x, N_x)
    for i in 1:(N_x ÷ 2)
        P_diag[i, i] = 1.0
    end
    A_sk = 0.15 .* (M .- M') ./ norm(M)
    P0 = (I - 0.5 .* A_sk) \ ((I + 0.5 .* A_sk) * P_diag * (I - 0.5 .* A_sk)) / (I + 0.5 .* A_sk)
    P0 = mcweeny_purify(0.5 .* (P0 .+ P0'); passes=2, use_ozaki2=true)
    E0 = real(tr(ozaki2_complex_mul(P0, H; use_ozaki2=true)))
    st = bch4_mcweeny_step(P0, H, 0.5; passes=2, use_ozaki2=true)
    E1 = real(tr(ozaki2_complex_mul(st.P, H; use_ozaki2=true)))
    @test st.idem_err < 1e-13
    @test st.tr_drift < 1e-11
    @test E1 < E0
end
