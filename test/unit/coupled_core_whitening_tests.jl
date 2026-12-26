# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "CoupledCoreWhiteningAndSpinorEvolution.jl"))
using .CoupledCoreWhiteningAndSpinorEvolution

@testset "Coupled Core Whitening & Core-Protected Cayley Evolution" begin
    @testset "Coupled Inverse-Square-Root Strictly Inside im(P_core)" begin
        rng = Random.MersenneTwister(20261228)
        S = Matrix(qr(randn(rng, 5, 5)).Q)
        A_blk = zeros(Float64, 5, 5)
        A_blk[1:3, 1:3] .= [2.4 0.3 -0.2; 0.3 1.5 0.1; -0.2 0.1 0.8]
        A_blk[4:5, 4:5] .= [0.0 1.0; 0.0 0.0] # Index-2 nilpotent kernel
        A = S * A_blk * S'

        wh = coupled_core_inv_sqrt(A; index_k=2)
        @test wh.err_hist[end] < 1e-13
        @test norm(wh.M_sqrt * wh.M_sqrt - wh.M_core) < 1e-12
        @test norm(wh.M_inv_sqrt * wh.M_sqrt - wh.P_core) < 1e-12
        @test norm(wh.M_sqrt * wh.Q_rad) < 1e-13
        @test norm(wh.Q_rad * wh.M_sqrt) < 1e-13
        @test norm(wh.M_inv_sqrt * wh.Q_rad) < 1e-13
        @test norm(wh.Q_rad * wh.M_inv_sqrt) < 1e-13
    end

    @testset "Core-Protected Cayley Evolution Annihilates Index-2 CM Kernel" begin
        rng = Random.MersenneTwister(20261229)
        S = Matrix(qr(randn(rng, 5, 5)).Q)
        A_blk = zeros(Float64, 5, 5)
        A_blk[1:3, 1:3] .= [2.0 0.2 0.0; 0.2 1.2 -0.3; 0.0 -0.3 0.7]
        A_blk[4:5, 4:5] .= [0.0 1.0; 0.0 0.0] # Index-2 CM/gauge zero mode
        A_cm = S * A_blk * S'

        H_raw = randn(rng, 5, 5) + im * randn(rng, 5, 5)
        H = 0.5 .* (H_raw + H_raw')
        psi0 = randn(rng, 5) + im * randn(rng, 5)

        ev = evolve_core_projected_cayley(A_cm, H, psi0; index_k=2, n_steps=25, tau0=0.1)
        @test ev.max_kernel_leak < 1e-12
        @test ev.max_idem_err < 1e-13
        @test norm(ev.Q_rad * ev.psi) < 1e-12
    end
end
