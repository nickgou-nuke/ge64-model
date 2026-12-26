# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "RealKreinCPT.jl"))
using .RealKreinCPT

@testset "Doubled-Real Krein Space CPT Equivariance" begin
    d = 3
    n = 2 * d
    J = doubled_real_J(n)
    K_sheet = Diagonal(vcat(ones(d), -ones(d))) |> Matrix{Float64}
    Theta = real_cpt_operator(n, K_sheet)

    # 1. Exact doubled-real algebra: J^2 = -I, Theta^2 = I, Theta * J = -J * Theta
    @test norm(J * J + I) < 1e-15
    @test norm(Theta * Theta - I) < 1e-15
    @test norm(Theta * J + J * Theta) < 1e-15

    # 2. CPT-symmetric real Hamiltonian & projector stay CPT-invariant under Cayley flow
    rng = Random.MersenneTwister(20261225)
    # Build a Theta-commuting symmetric H_real and projector R_real
    A_raw = randn(rng, 2 * n, 2 * n)
    H_sym = 0.5 .* (A_raw + A_raw')
    H_real = 0.5 .* (H_sym + Theta * H_sym * Theta)
    @test real_cpt_residual(H_real, Theta) < 1e-14

    # Project an initial subspace inside the +1 eigenspace of Theta
    U_plus = qr(randn(rng, n, n)).Q |> Matrix{Float64}
    # Build a Theta-commuting projector R_real (block-diagonal in Theta's +1/-1 eigenbasis)
    R_raw = zeros(Float64, 2 * n, 2 * n)
    R_raw[1:d, 1:d] .= U_plus[1:d, 1:2] * U_plus[1:d, 1:2]'
    R_raw[(n + d + 1):(2 * n), (n + d + 1):(2 * n)] .= U_plus[(d + 1):n, 1:2] * U_plus[(d + 1):n, 1:2]'
    R_real = 0.5 .* (R_raw + Theta * R_raw * Theta)
    # Make R_real an exact projector commuting with Theta by eigendecomposing each Theta-sector
    P_tplus = 0.5 .* (I + Theta)
    evals, evecs = eigen(Symmetric(R_real))
    R0 = zeros(Float64, 2 * n, 2 * n)
    for k in 1:(2 * n)
        if evals[k] > 0.25
            v = evecs[:, k]
            R0 .+= v * v'
        end
    end
    R0 = 0.5 .* (R0 + R0')
    @test norm(R0 * R0 - R0) < 1e-13
    @test real_cpt_residual(R0, Theta) < 1e-13

    R_cur = copy(R0)
    for _ in 1:15
        step = real_cayley_cpt_step(R_cur, H_real, Theta; tau0=0.1)
        @test step.idem_err < 1e-13
        @test step.cpt_err < 1e-13
        @test real_cpt_residual(step.C, Theta) < 1e-13
        R_cur = step.R_next
    end

    # 3. Pure real-space antipodal star duality check
    xy_plus = [(0.5, 0.25), (-1.2, 0.4), (0.3, -0.7)]
    xy_minus_T = [(-p[1] / (p[1]^2 + p[2]^2), -p[2] / (p[1]^2 + p[2]^2)) for p in reverse(xy_plus)]
    @test real_antipodal_star_check(xy_plus, xy_minus_T) < 1e-14

    xy_minus_broken = [(0.9, 0.1), (-0.5, 0.8), (0.1, 0.2)]
    @test real_antipodal_star_check(xy_plus, xy_minus_broken) > 0.1
end
