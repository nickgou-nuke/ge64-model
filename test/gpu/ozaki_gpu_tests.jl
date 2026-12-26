# SPDX-License-Identifier: Apache-2.0
# Dedicated GB10 GPU unit tests for NuclearV2.Ozaki2 + NuclearV2CUDAExt.
# Requires `--project=dmrg_env` (or an environment with CUDA.jl) and a
# functional CUDA GPU + `libozaki2_crt.so`. Zero skips, zero broken.

using Test
using LinearAlgebra
using Random
using CUDA
using NuclearV2

@testset "Ozaki-II CRT GEMM GPU backend (NuclearV2 + CUDA)" begin
    @testset "Dynamic CUDA & Extension Dispatch Verification" begin
        @test CUDA.functional()
        @test isfile(joinpath(dirname(dirname(@__DIR__)), "libozaki2_crt.so"))
        @test NuclearV2.gpu_available() === true
        @test NuclearV2.Ozaki2.Ozaki2CRT.has_gb10_ozaki2() === true
        @test NuclearV2.crt_dgemm! === NuclearV2.Ozaki2.crt_dgemm!
        @test NuclearV2.crt_dgemm! === NuclearV2.Ozaki2.Ozaki2CRT.crt_dgemm!
    end

    @testset "3-arg crt_dgemm! on CuMatrix (15 and 16 moduli)" begin
        rng = Random.MersenneTwister(20260403)
        for num_moduli in (15, 16)
            for (m, k, n) in ((128, 128, 128), (256, 256, 256), (128, 160, 96))
                A = randn(rng, m, k)
                B = randn(rng, k, n)
                C_ref = A * B
                dA = CUDA.CuMatrix{Float64}(A)
                dB = CUDA.CuMatrix{Float64}(B)
                dC = CUDA.zeros(Float64, m, n)
                NuclearV2.crt_dgemm!(dC, dA, dB; num_moduli=num_moduli)
                CUDA.synchronize()
                C_gpu = Array(dC)
                rel = norm(C_gpu - C_ref) / norm(C_ref)
                @test rel < 1e-13
            end
        end
    end

    @testset "3-arg crt_dgemm_auto! on CuMatrix" begin
        rng = Random.MersenneTwister(20260405)
        for n in (64, 256)
            A = randn(rng, n, n)
            B = randn(rng, n, n)
            C_ref = A * B
            dA = CUDA.CuMatrix{Float64}(A)
            dB = CUDA.CuMatrix{Float64}(B)
            dC = CUDA.zeros(Float64, n, n)
            NuclearV2.crt_dgemm_auto!(dC, dA, dB; num_moduli=15, min_dim=128)
            CUDA.synchronize()
            rel = norm(Array(dC) - C_ref) / norm(C_ref)
            @test rel < 1e-13
        end
    end

    @testset "4-arg GPUBackend crt_dgemm! and ozaki2_gemm! / ozaki2_complex_gemm!" begin
        rng = Random.MersenneTwister(20260406)
        A = randn(rng, 128, 128)
        B = randn(rng, 128, 128)
        C = zeros(Float64, 128, 128)
        NuclearV2.crt_dgemm!(GPUBackend(; num_moduli=15), C, A, B)
        @test norm(C - A * B) / norm(A * B) < 1e-13

        C16 = zeros(Float64, 128, 128)
        NuclearV2.crt_dgemm!(GPUBackend(; num_moduli=16), C16, A, B)
        @test norm(C16 - A * B) / norm(A * B) < 1e-13

        dA = CUDA.CuMatrix{Float64}(A)
        dB = CUDA.CuMatrix{Float64}(B)
        dC = CUDA.zeros(Float64, 128, 128)
        NuclearV2.ozaki2_gemm!(dC, dA, dB; backend=:gpu_ozaki2, num_moduli=15)
        CUDA.synchronize()
        @test norm(Array(dC) - A * B) / norm(A * B) < 1e-13

        # Complex rectangular doubled-real GPU GEMM
        Az = randn(rng, ComplexF64, 64, 80)
        Bz = randn(rng, ComplexF64, 80, 48)
        dAz = CUDA.CuMatrix{ComplexF64}(Az)
        dBz = CUDA.CuMatrix{ComplexF64}(Bz)
        dCz = CUDA.zeros(ComplexF64, 64, 48)
        NuclearV2.ozaki2_complex_gemm!(dCz, dAz, dBz; backend=:gpu_ozaki2, num_moduli=16)
        CUDA.synchronize()
        @test norm(Array(dCz) - Az * Bz) / norm(Az * Bz) < 1e-12
    end
end
