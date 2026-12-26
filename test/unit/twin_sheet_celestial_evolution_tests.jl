# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "..", "..", "src", "Metriplectic", "TwinSheetCelestialEvolution.jl"))
using .TwinSheetCelestialEvolution

@testset "Twin-Sheeted Celestial Sphere & Drazin Schur Evolution" begin
    @testset "Massless (M = 0) Preserves Sheet Weights; Massive (M != 0) Induces Zitterbewegung Mixing" begin
        rng = Random.MersenneTwister(20261222)
        J = 1.5 # spin-3/2 -> d = 2J + 1 = 4 states per sheet, 2J = 3 Majorana stars per sphere
        d = 4

        A1 = randn(rng, d, d) + im * randn(rng, d, d)
        A2 = randn(rng, d, d) + im * randn(rng, d, d)
        H_plus = 0.5 .* (A1 + A1')
        H_minus = 0.5 .* (A2 + A2')
        M_zero = zeros(ComplexF64, d, d)
        M_mass = 0.7 .* (randn(rng, d, d) + im * randn(rng, d, d))

        # Initial state starting purely on the forward CP^1_+ sheet (uncoupled K_sheet eigenstate)
        psi0_fwd = ComplexF64[
            0.6, 0.2im, -0.3, 0.1,    # CP^1_+ forward wave
            0.0, 0.0, 0.0, 0.0        # CP^1_- backward wave initially empty
        ]
        psi0_fwd ./= norm(psi0_fwd)

        # 1. Massless evolution (M = 0): forward sheet stays strictly isolated (w_minus == 0)
        res_free = evolve_twin_sheet_celestial(J, psi0_fwd, H_plus, H_minus, M_zero; n_steps=25, tau0=0.08)
        @test res_free.max_idem_err < 1e-13
        @test res_free.max_unit_err < 1e-13
        @test maximum(abs.(res_free.w_plus .- 1.0)) < 1e-13
        @test maximum(abs.(res_free.w_minus)) < 1e-13
        @test length(res_free.stars_plus[end].roots) == 3
        @test res_free.stars_minus[end] === nothing

        # 2. Massive evolution (M != 0): Zitterbewegung populates & mixes CP^1_- while preserving R^2 = R
        res_mass = evolve_twin_sheet_celestial(J, psi0_fwd, H_plus, H_minus, M_mass; n_steps=25, tau0=0.08)
        @test res_mass.max_idem_err < 1e-13
        @test res_mass.max_unit_err < 1e-13
        @test res_mass.energies[end] < res_mass.energies[1]
        @test all(diff(res_mass.energies) .<= 1e-12)
        # Sheet populations genuinely tremble / transfer across P_+ <-> P_-
        @test res_mass.w_minus[end] > 1e-2
        @test all(isapprox.(res_mass.w_plus .+ res_mass.w_minus, 1.0; atol=1e-13))
        # Both CP^1_+ and CP^1_- now carry 2J = 3 Majorana stars
        @test length(res_mass.stars_plus[end].stars_S2) == 3
        @test length(res_mass.stars_minus[end].stars_S2) == 3
    end

    @testset "Distinct K_sea Protects Internal Sea Gap Without Killing P_+ <-> P_- Coupling" begin
        rng = Random.MersenneTwister(20261223)
        J = 1.0 # d = 3 per sheet
        d = 3
        # Internal sea parity on each 3-state sheet: diag(1, 1, -1)
        k_block = Diagonal(ComplexF64[1.0, 1.0, -1.0]) |> Matrix{ComplexF64}
        K_sea = zeros(ComplexF64, 2 * d, 2 * d)
        K_sea[1:d, 1:d] .= k_block
        K_sea[(d + 1):(2 * d), (d + 1):(2 * d)] .= k_block

        H_plus = Diagonal(ComplexF64[0.5, 1.2, -0.8]) |> Matrix{ComplexF64}
        H_minus = Diagonal(ComplexF64[-0.4, 0.9, 1.1]) |> Matrix{ComplexF64}
        M_mass = zeros(ComplexF64, d, d)
        M_mass[1:2, 1:2] .= ComplexF64[0.5 0.2im; -0.2im 0.4] # K_sea-commuting mass coupling!

        # Initial K_sea-eigenvector state across both sheets
        psi0 = ComplexF64[0.6, 0.2, 0.0, 0.5, -0.3im, 0.0]
        psi0 ./= norm(psi0)
        R0 = psi0 * psi0'
        @test norm(R0 * K_sea - K_sea * R0) < 1e-14

        res = evolve_twin_sheet_celestial(J, psi0, H_plus, H_minus, M_mass;
                                          n_steps=20, tau0=0.15, K_sea=K_sea)
        @test res.max_idem_err < 1e-13
        @test res.max_sea_err < 1e-13
        @test maximum(abs.(res.w_plus .- res.w_plus[1])) > 1e-2
    end

    @testset "SVD-Free Newton-Schulz Drazin Schur Complement on Singular Block (det A = 0)" begin
        # Singular 3x3 block A with rank 2 (eigenvalues 2.0, 0.5, 0.0)
        U = [1.0 0.0 0.0; 0.0 cos(0.4) -sin(0.4); 0.0 sin(0.4) cos(0.4)]
        A = U * Diagonal([2.0, 0.5, 0.0]) * U'
        @test abs(det(A)) < 1e-15

        # Range-compatible B, C (supported on first two eigenvectors in U-basis)
        P_range = U * Diagonal([1.0, 1.0, 0.0]) * U'
        B = P_range * [1.2 0.3 -0.5; -0.4 0.8 0.2; 0.7 -0.1 0.9]
        C = [0.5 -0.3 0.2; 1.1 0.4 -0.6; -0.2 0.7 0.3] * P_range
        D = [3.0 0.2 0.1; 0.2 2.5 -0.3; 0.1 -0.3 1.8]

        sch = drazin_schur_newton_schulz(A, B, C, D; index_k=1)
        @test sch.drazin_residual < 1e-12
        @test sch.ldu_residual < 1e-12

        # Compare against exact analytical Drazin inverse U * diag(0.5, 2.0, 0.0) * U'
        A_D_exact = U * Diagonal([0.5, 2.0, 0.0]) * U'
        @test norm(sch.S_A - (D - C * A_D_exact * B)) < 1e-12
    end

    @testset "Nonequilibrium Excited-State Dynamics Requires & Builds Off-Diagonal Coherence" begin
        rng = Random.MersenneTwister(20261224)
        J = 1.0 # d = 3 per sheet, 2J = 2 Majorana stars per sphere
        d = 3
        A1 = randn(rng, d, d) + im * randn(rng, d, d)
        A2 = randn(rng, d, d) + im * randn(rng, d, d)
        H_plus = 0.5 .* (A1 + A1')
        H_minus = 0.5 .* (A2 + A2')
        M_mass = 0.6 .* (randn(rng, d, d) + im * randn(rng, d, d))

        # Start in an excited state on CP^1_+ with zero initial off-diagonal coherence
        psi0 = ComplexF64[0.0, 0.8, 0.6im, 0.0, 0.0, 0.0]
        psi0 ./= norm(psi0)

        neq = evolve_nonequilibrium_excited_twin_sheets(
            J, psi0, H_plus, H_minus, M_mass; n_steps=40, tau0=0.12, gamma=0.15
        )
        @test neq.max_idem_err < 1e-13
        @test neq.max_unit_err < 1e-13
        # Initially zero off-diagonal coherence P_+ R P_- grows dynamically
        @test neq.offdiag_coherence[1] < 1e-14
        @test maximum(neq.offdiag_coherence) > 0.1
        # Excited-state coherent + dissipative dynamics lowers energy while populating CP^1_-
        @test neq.energies[end] < neq.energies[1]
        @test length(neq.stars_plus[end].stars_S2) == 2
        @test length(neq.stars_minus[end].stars_S2) == 2
    end
end
