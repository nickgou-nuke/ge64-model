# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "..", "..", "src", "Metriplectic", "ClosedLoopMetriplecticEngine.jl"))
using .ClosedLoopMetriplecticEngine

@testset "Closed-Loop 4-Step Metriplectic Evolution Engine" begin
    @testset "Step 1: QGT Maurer-Cartan Decomposition & Uncertainty Bound" begin
        theta = 0.73
        phi = 1.15
        psi(t, p) = ComplexF64[cos(t / 2), exp(im * p) * sin(t / 2)]
        R_fn(t, p) = let v = psi(t, p); v * v' end

        eps = 1e-6
        R0 = R_fn(theta, phi)
        dR_theta = (R_fn(theta + eps, phi) - R_fn(theta - eps, phi)) / (2 * eps)
        dR_phi   = (R_fn(theta, phi + eps) - R_fn(theta, phi - eps)) / (2 * eps)

        qgt = qgt_maurer_cartan(R0, [dR_theta, dR_phi])
        @test isapprox(qgt.g[1, 1], 0.25; atol=1e-7)
        @test isapprox(qgt.g[2, 2], 0.25 * sin(theta)^2; atol=1e-7)
        @test isapprox(abs(qgt.omega[1, 2]), 0.25 * sin(theta); atol=1e-7)
        @test det(qgt.g) >= 0.25 * abs(qgt.omega[1, 2])^2 - 1e-12
    end

    @testset "Steps 2 & 3: Metric-to-Rotor Parity Flip & Dirac-Sea K-Commutant" begin
        rng = Random.MersenneTwister(20261220)
        n = 6
        K = Diagonal(vcat(ones(3), -ones(3))) |> Matrix{ComplexF64}

        U_p = Matrix(qr(randn(rng, 3, 3) + im * randn(rng, 3, 3)).Q)
        U_m = Matrix(qr(randn(rng, 3, 3) + im * randn(rng, 3, 3)).Q)
        R_p = U_p[:, 1:2] * U_p[:, 1:2]'
        R_m = U_m[:, 1:1] * U_m[:, 1:1]'
        R = zeros(ComplexF64, n, n)
        R[1:3, 1:3] .= R_p
        R[4:6, 4:6] .= R_m

        X = randn(rng, n, n) + im * randn(rng, n, n)
        H = 0.5 .* (X + krein_adjoint(X, K))

        @test norm(R * R - R) < 1e-14
        @test norm(R * K - K * R) < 1e-14
        @test norm(krein_adjoint(R, K) - R) < 1e-14
        @test norm(krein_adjoint(H, K) - H) < 1e-14

        rot = metric_to_sea_safe_rotor(R, H, K)
        @test norm(krein_adjoint(rot.omega_rot, K) + rot.omega_rot) < 1e-14
        @test norm(rot.omega_safe * K - K * rot.omega_safe) < 1e-14
        @test norm(krein_adjoint(rot.omega_safe, K) + rot.omega_safe) < 1e-14
        @test norm(rot.omega_safe' + rot.omega_safe) < 1e-14

        H_even = 0.5 .* (H + K * H * K)
        @test norm(rot.omega_safe - (R * H_even - H_even * R)) < 1e-14
    end

    @testset "Step 4: Dikin-Damped Cayley Loop Minimizes Energy with Exact Manifold Preservation" begin
        rng = Random.MersenneTwister(20261221)
        n = 8
        K = Diagonal(vcat(ones(4), -ones(4))) |> Matrix{ComplexF64}

        U_p = Matrix(qr(randn(rng, 4, 4) + im * randn(rng, 4, 4)).Q)
        U_m = Matrix(qr(randn(rng, 4, 4) + im * randn(rng, 4, 4)).Q)
        R0 = zeros(ComplexF64, n, n)
        R0[1:4, 1:4] .= U_p[:, 1:2] * U_p[:, 1:2]'
        R0[5:8, 5:8] .= U_m[:, 1:2] * U_m[:, 1:2]'

        A = randn(rng, n, n) + im * randn(rng, n, n)
        H_op = 0.5 .* (A + A')
        # For C(G) = (I - G)(I + G)^-1 ~ I - 2G, C R C# ~ R - 2[G, R],
        # so dE = -2 tr([R, H_op] * G). Taking delta_metric = -H_op gives
        # G = -tau * [R, H_even], so dE = +2 tau tr([R, H_even]^2) = -2 tau ||[R, H_even]||_F^2 <= 0.
        grad_fn(R) = (real(tr(H_op * R)), -H_op)

        res = run_closed_loop_metriplectic(R0, grad_fn, K; n_steps=40, tau0=0.1)
        @test res.max_idem_err < 1e-13
        @test res.max_sea_err < 1e-14
        @test res.max_adj_err < 1e-13
        @test res.energies[end] < res.energies[1]
        @test all(diff(res.energies) .<= 1e-12)
        @test all(0.0 .< res.taus .<= 0.1)

        # Interior Dikin density test: 0 < R_int < I stays strictly interior
        evals_int = [0.15, 0.35, 0.65, 0.85, 0.2, 0.4, 0.6, 0.8]
        R_int = Diagonal(ComplexF64.(evals_int)) |> Matrix{ComplexF64}
        step_int = cayley_metriplectic_step(R_int, -H_op, K; tau0=0.5)
        eigs_next = eigvals(Hermitian(0.5 .* (step_int.R_next + step_int.R_next')))
        @test all(0.0 .< eigs_next .< 1.0)
        @test norm(step_int.R_next * K - K * step_int.R_next) < 1e-14
    end
end
