# SPDX-License-Identifier: Apache-2.0
# Unit tests for the Ozaki-II CRT GEMM CPU backend abstraction (strictly
# CPU/stdlib-only, zero skips, zero broken; GPU tests live in test/gpu/).
using Test
using NuclearV2
using Random
using LinearAlgebra

@testset "Ozaki-II CRT GEMM CPU backend" begin
    @testset "CPU backend matches OpenBLAS (15 and 16 moduli)" begin
        rng = Random.MersenneTwister(20260402)
        for num_moduli in (15, 16)
            for n in (1, 16, 33, 64)
                A = randn(rng, n, n)
                B = randn(rng, n, n)
                C = zeros(Float64, n, n)
                crt_dgemm!(CPUBackend(; num_moduli=num_moduli), C, A, B)
                @test norm(C - A * B) / norm(A * B) < 1e-13
            end
        end
        # rectangular
        A = randn(rng, 24, 40)
        B = randn(rng, 40, 30)
        C = zeros(Float64, 24, 30)
        crt_dgemm!(CPUBackend(), C, A, B; num_moduli=16)
        @test norm(C - A * B) / norm(A * B) < 1e-14
    end

    @testset "ozaki2_gemm! and ozaki2_complex_gemm! CPU dispatch" begin
        rng = Random.MersenneTwister(20260404)
        A = randn(rng, 18, 22)
        B = randn(rng, 22, 14)
        C = zeros(Float64, 18, 14)
        ozaki2_gemm!(C, A, B; backend=:cpu_ozaki2, num_moduli=16)
        @test norm(C - A * B) / norm(A * B) < 1e-14

        Az = randn(rng, ComplexF64, 12, 16)
        Bz = randn(rng, ComplexF64, 16, 10)
        Cz = zeros(ComplexF64, 12, 10)
        ozaki2_complex_gemm!(Cz, Az, Bz; backend=:cpu_ozaki2, num_moduli=16)
        @test norm(Cz - Az * Bz) / norm(Az * Bz) < 1e-13
        @test doubled_real_extract(doubled_real_embed(Az)) == Az
    end

    @testset "gpu_available() returns Bool (false under JULIA_SMOKE_CPU_ONLY=1)" begin
        @test gpu_available() isa Bool
        if get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1"
            @test gpu_available() === false
        end
    end
end
