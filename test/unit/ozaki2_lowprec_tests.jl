using Test
using LinearAlgebra
using Random
using NuclearV2
using NuclearV2.Ozaki2LowPrecision

@testset "Ozaki2LowPrecision (Mazumder et al. arXiv:2609.37693) tests" begin
    rng = MersenneTwister(20261223)
    N = 16
    setprecision(BigFloat, 256) do
        A = randn(rng, N, N)
        B = randn(rng, N, N)
        C_ref = Float64.(BigFloat.(A) * BigFloat.(B))
        for fmt in (:int8, :e4m3, :int4, :e2m1)
            C_em, sch = ozaki2_lowprec_gemm(A, B; format=fmt)
            rel_err = norm(C_em - C_ref) / norm(C_ref)
            @test rel_err < 1e-14
            @test sch.prod_bits >= 107 + Int(ceil(log2(N)))
        end
        # Skewed-row 53+16-bit extension
        A_skew = copy(A)
        A_skew[:, 1] .*= 2.0^16
        C_ref_s = Float64.(BigFloat.(A_skew) * BigFloat.(B))
        C_s69, sch69 = ozaki2_lowprec_gemm(A_skew, B; format=:e2m1, extra_bits=16)
        @test norm(C_s69 - C_ref_s) / norm(C_ref_s) < 1e-15
        @test sch69.extra_bits == 16
    end
end
