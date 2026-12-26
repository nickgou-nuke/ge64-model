#!/usr/bin/env julia
using Test
using LinearAlgebra

if !isdefined(Main, :FiveDCHPipeline)
    include(joinpath(@__DIR__, "..", "src", "Collective", "FiveDCHPipeline.jl"))
end
using .FiveDCHPipeline

@testset "R3: Automatic 5D Collective Hamiltonian (5DCH) Pipeline" begin
    ctx = default_5dch_hamiltonian_context()

    @testset "1. Dikin-Schur Constrained PES & Interior Feasibility" begin
        for (b2, gdeg) in [(0.0, 0.0), (0.18, 0.0), (0.25, 30.0), (0.30, 60.0)]
            pes = dikin_schur_pes_point(ctx.H_sp, ctx.V_2b, ctx.Q20, ctx.Q22, ctx.N_op, 5, 5, b2, gdeg)
            @test pes.converged
            @test pes.dikin_res < 1e-8
            @test 0.0 < pes.min_ev && pes.max_ev < 1.0
            @test norm(pes.h_eff * pes.R - pes.R * pes.h_eff) < 1e-8
        end
    end

    @testset "2. Dual-FAM Moments (M_{-1}, M_{-3}) vs QRPA Sums & SPD Mass Tensor" begin
        mesh = QuadrupoleMesh2D(n_beta = 5, n_gamma = 5, beta_max = 0.35)
        grid_pts = FiveDCHGridPoint[]

        for b2 in mesh.beta_grid, gdeg in mesh.gamma_grid_deg
            pes = dikin_schur_pes_point(ctx.H_sp, ctx.V_2b, ctx.Q20, ctx.Q22, ctx.N_op, 5, 5, b2, gdeg)
            fam = dual_fam_mass_and_inertia(pes.R, pes.h_eff, ctx.Q20, ctx.Q22, ctx.J_ops;
                                            q_scale = pes.q_scale, gamma_deg = gdeg)

            # Dual-FAM matches explicit QRPA spectral sums M_{-1}, M_{-3}
            @test fam.fam_res < 1e-12
            @test abs(fam.B_bg - fam.B_polar[2, 1]) < 1e-12
            @test norm(fam.B_polar - fam.B_polar') < 1e-12
            # Mass tensor is strictly symmetric positive-definite
            @test eigmin(Symmetric(fam.B_polar)) > 0.0

            # Bohr axial symmetry identities at nonzero deformation
            if b2 > 0.05 && gdeg == 0.0
                @test abs(fam.J_x - fam.J_y) / max(fam.J_x, 1e-8) < 1e-6
                @test fam.J_z < 1e-10
            elseif b2 > 0.05 && gdeg == 60.0
                @test abs(fam.J_y - fam.J_z) / max(fam.J_y, 1e-8) < 1e-6
                @test fam.J_x < 1e-10
            end

            push!(grid_pts, FiveDCHGridPoint(
                b2, gdeg, pes.E_pes,
                fam.B_bb, fam.B_bg, fam.B_gg,
                fam.J_x, fam.J_y, fam.J_z,
                pes.dikin_res, fam.fam_res,
            ))
        end

        sol = solve_5dch_bohr_hamiltonian(grid_pts)
        @test sol isa FiveDCHSolution
        @test sol.energies_Jpi[0][1] == 0.0
        @test sol.energies_Jpi[2][1] > 0.0
        @test sol.energies_Jpi[4][1] > sol.energies_Jpi[2][1]
        @test sol.B_E2[((2, 1), (0, 1))] > 0.0
        @test sol.B_E2[((4, 1), (2, 1))] > 0.0
    end

    @testset "3. Analytic 5D Harmonic Vibrator Benchmark (E(4+_1)/E(2+_1) = 2.0)" begin
        mesh = QuadrupoleMesh2D(n_beta = 9, n_gamma = 7, beta_max = 0.45)
        B0 = 100.0
        C = 40.0
        hw = sqrt(C / B0)
        hv_pts = FiveDCHGridPoint[]
        for b in mesh.beta_grid, g in mesh.gamma_grid_deg
            gr = deg2rad(g)
            J1 = 4.0 * B0 * b^2 * sin(gr - pi / 3.0)^2
            J2 = 4.0 * B0 * b^2 * sin(gr + pi / 3.0)^2
            J3 = 4.0 * B0 * b^2 * sin(gr)^2
            push!(hv_pts, FiveDCHGridPoint(b, g, 0.5 * C * b^2, B0, 0.0, B0, J1, J2, J3, 0.0, 0.0))
        end
        sol_hv = solve_5dch_bohr_hamiltonian(hv_pts)
        E_21 = sol_hv.energies_Jpi[2][1]
        E_41 = sol_hv.energies_Jpi[4][1]
        E_22 = sol_hv.energies_Jpi[2][2]
        E_02 = sol_hv.energies_Jpi[0][2]

        @test isapprox(E_21, hw; rtol = 1e-3)
        @test isapprox(E_41, 2.0 * hw; rtol = 1e-3)
        @test isapprox(E_22, 2.0 * hw; rtol = 1e-3)
        @test isapprox(E_02, 2.0 * hw; rtol = 1e-3)
        @test isapprox(E_41 / E_21, 2.0; atol = 1e-3)
        @test isapprox(sol_hv.B_E2[((4, 1), (2, 1))] / sol_hv.B_E2[((2, 1), (0, 1))], 2.0; atol = 1e-2)
    end
end
