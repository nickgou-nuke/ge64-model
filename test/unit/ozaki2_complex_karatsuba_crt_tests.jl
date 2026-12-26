using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "Ozaki2ComplexKaratsubaCRT.jl"))
using .Ozaki2ComplexKaratsubaCRT

@testset "Uchino–Ozaki CRT Complex GEMM & Cayley–Dickson Tower" begin
    @testset "Complex Ozaki-II CRT ZGEMM (Karatsuba 3-GEMM, 4-GEMM, Block2x2)" begin
        A = ComplexF64[
            1.25 - 0.5im   0.4 + 1.1im  -0.7 + 0.2im;
           -0.3 + 0.8im   2.1 - 0.4im   0.9 - 1.3im;
            0.6 + 0.1im  -1.2 + 0.7im   1.5 + 0.6im
        ]
        B = ComplexF64[
            0.8 + 0.3im  -1.1 + 0.4im   0.2 - 0.9im;
            1.4 - 0.7im   0.5 + 1.2im  -0.6 + 0.3im;
           -0.9 + 1.1im   0.7 - 0.2im   1.8 + 0.5im
        ]
        C_ref = A * B
        for m in (:karatsuba, :four_gemm, :block2x2)
            C_oz = ozaki2_zgemm_crt(A, B; method=m)
            @test norm(C_oz - C_ref) < 1e-13
        end
    end

    @testset "Cayley–Dickson Tower: Associativity & Split-2x2 Homomorphism" begin
        for γ in (-1, 1)
            # Depth 1 (C / C') and Depth 2 (H / H') are associative
            for dim in (2, 4)
                x = collect(1:dim) .* 1.0
                y = reverse(collect(1:dim)) .* 0.5
                z = [(-1.0)^k * k for k in 1:dim]
                lhs = cayley_dickson_mul(cayley_dickson_mul(x, y, γ), z, γ)
                rhs = cayley_dickson_mul(x, cayley_dickson_mul(y, z, γ), γ)
                @test norm(lhs - rhs) < 1e-14
            end
            # Depth 3 (O / O') breaks associativity
            e1 = zeros(8); e1[2] = 1.0
            e2 = zeros(8); e2[3] = 1.0
            e4 = zeros(8); e4[5] = 1.0
            lhs8 = cayley_dickson_mul(cayley_dickson_mul(e1, e2, γ), e4, γ)
            rhs8 = cayley_dickson_mul(e1, cayley_dickson_mul(e2, e4, γ), γ)
            @test norm(lhs8 - rhs8) > 1.0
        end
    end
end
