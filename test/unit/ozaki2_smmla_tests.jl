using Test
using LinearAlgebra
using Random
using NuclearV2
using NuclearV2.Ozaki2SMMLA

@testset "Ozaki2SMMLA aarch64 i8mm unit tests" begin
    @test smmla_available()

    rng = MersenneTwister(20261223)

    @testset "Exact INT8 x INT8 -> INT32 SMMLA" begin
        for (M, K, N) in ((7, 13, 9), (16, 24, 16), (64, 64, 64))
            A = Int8.(rand(rng, -127:127, M, K))
            B = Int8.(rand(rng, -127:127, K, N))
            C_smmla = smmla_int8_gemm(A, B)
            C_ref = Int32.(A) * Int32.(B)
            @test size(C_smmla) == (M, N)
            @test C_smmla == C_ref
        end
    end

    @testset "End-to-end Ozaki-II SMMLA Float64 accuracy vs BigFloat(256)" begin
        setprecision(BigFloat, 256) do
            A = randn(rng, 32, 32)
            B = randn(rng, 32, 32)
            C_smmla = ozaki2_smmla_gemm(A, B)
            C_ref = Float64.(BigFloat.(A) * BigFloat.(B))
            rel_err = maximum(abs.(C_smmla .- C_ref)) / maximum(abs.(C_ref))
            @test rel_err < 1e-14
        end
    end
end
