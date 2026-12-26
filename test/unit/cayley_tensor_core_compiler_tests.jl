using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "CayleyTensorCoreCompiler.jl"))
using .CayleyTensorCoreCompiler

@testset "CayleyTensorCoreCompiler" begin
    @testset "Complex & Split Unrolling Homomorphisms" begin
        A = [1.0 0.5; -0.3 2.0] + im * [0.2 -0.4; 0.7 0.1]
        B = [0.6 -0.8; 1.1 0.4] + im * [-0.5 0.9; 0.2 -0.3]
        @test norm(compile_and_ozaki_mul(A, B) - A * B) < 1e-13

        D1, O1 = [1.2 0.3; 0.3 -0.7], [0.4 -0.1; -0.1 0.8]
        D2, O2 = [-0.5 0.2; 0.2 1.1], [0.3 0.6; 0.6 -0.2]
        @test norm(unroll_split(D1, O1) * unroll_split(D2, O2) -
                   unroll_split(D1 * D2 + O1 * O2, D1 * O2 + O1 * D2)) < 1e-14
    end

    @testset "Nambu RHB Unrolling & Hermitian Preservation" begin
        H_sp = ComplexF64[1.5 0.2+0.1im; 0.2-0.1im -0.8]
        Δ = ComplexF64[0.0 0.4-0.3im; -0.4+0.3im 0.0]
        H_rhb = unroll_nambu_rhb(H_sp, Δ)
        @test size(H_rhb) == (8, 8)
        @test norm(H_rhb - H_rhb') < 1e-14
        T_u = unroll_to_tensor_core(H_sp, Δ)
        @test size(T_u) == (8, 8)
    end

    @testset "8x8 Split-Octonion Associator Defect" begin
        e1 = [0, 1, 0, 0, 0, 0, 0, 0]
        e2 = [0, 0, 1, 0, 0, 0, 0, 0]
        e4 = [0, 0, 0, 0, 1, 0, 0, 0]
        D12 = associator_defect(e1, e2)
        D14 = associator_defect(e1, e4)
        @test norm(D12) > 0
        @test norm(D14) > 0
        # Associator defect vanishes on identity
        e0 = [1, 0, 0, 0, 0, 0, 0, 0]
        @test norm(associator_defect(e0, e4)) == 0
    end
end
