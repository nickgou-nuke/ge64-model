# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "IterativeProjectorSplit.jl"))
using .IterativeProjectorSplit

@testset "Inductive Newton-Schulz Drazin & Moore-Penrose Projector Split" begin
    @testset "Moore-Penrose Orthogonal Range vs. Zero-Volume Kernel" begin
        rng = Random.MersenneTwister(20261226)
        U = Matrix(qr(randn(rng, 5, 5) + im * randn(rng, 5, 5)).Q)
        V = Matrix(qr(randn(rng, 5, 5) + im * randn(rng, 5, 5)).Q)
        A = U * Diagonal([3.0, 1.2, 0.4, 0.0, 0.0]) * V'

        mp = moore_penrose_projector_split(A)
        @test norm(mp.P_range * mp.P_range - mp.P_range) < 1e-13
        @test norm(mp.Q_ker * mp.Q_ker - mp.Q_ker) < 1e-13
        @test norm(mp.P_range' - mp.P_range) < 1e-13
        @test norm(mp.Q_ker' - mp.Q_ker) < 1e-13
        @test norm(A * mp.Q_ker) < 1e-13
        @test norm((I - mp.P_range) * A) < 1e-13
        @test norm(mp.A_pinv * A * mp.A_pinv - mp.A_pinv) < 1e-12
    end

    @testset "Drazin Core-Nilpotent Split (Index k = 2 Jordan Block)" begin
        # Non-normal 4x4 matrix: invertible 2x2 core + 2x2 nilpotent Jordan block (J^2 = 0)
        rng = Random.MersenneTwister(20261227)
        S = Matrix(qr(randn(rng, 4, 4)).Q)
        B_core = [2.5 0.4; -0.3 1.1]
        J_nilp = [0.0 1.0; 0.0 0.0]
        A_blk = zeros(Float64, 4, 4)
        A_blk[1:2, 1:2] .= B_core
        A_blk[3:4, 3:4] .= J_nilp
        A = S * A_blk * S'

        dr = drazin_projector_split(A, 2)
        @test norm(dr.P_core * dr.P_core - dr.P_core) < 1e-13
        @test norm(dr.Q_rad * dr.Q_rad - dr.Q_rad) < 1e-13
        @test norm(dr.P_core * dr.Q_rad) < 1e-13
        @test norm(A * dr.P_core - dr.P_core * A) < 1e-13
        @test norm(A - (dr.A_core + dr.A_rad)) < 1e-13
        @test norm(dr.A_rad * dr.A_rad) < 1e-13
        @test norm(dr.A_D * dr.Q_rad) < 1e-13

        # Project a mass-coupling operator onto active core vs zero-volume radical
        M_op = randn(rng, 4, 4) + im * randn(rng, 4, 4)
        sp = project_coupled_mass_space(M_op, dr.P_core, dr.Q_rad)
        @test norm(ComplexF64.(M_op) - (sp.M_active + sp.M_null + sp.M_cross)) < 1e-13
    end
end
