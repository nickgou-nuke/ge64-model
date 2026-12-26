#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_r5_dwba_optical.jl
=============================
Acceptance & physics verification suite for R5: DWBAOpticalSolver.jl.
=#

using Test
using LinearAlgebra

if !isdefined(@__MODULE__, :DWBAOpticalSolver)
    include(joinpath(@__DIR__, "..", "src", "Reactions", "DWBAOpticalSolver.jl"))
end
using .DWBAOpticalSolver

@testset "R5: Native Julia DWBA & Optical-Model Reaction Solver" begin

    @testset "1. Coulomb Wave Function Wronskian |F' G - F G' - 1| < 1e-12" begin
        for l in (0, 1, 2, 5, 8)
            for eta in (0.0, 0.4, 3.5, 12.0)
                for rho in (0.8, 3.0, 8.0, 22.0)
                    F, Fp, G, Gp = coulomb_FG(l, eta, rho)
                    wr_err = abs(Fp * G - F * Gp - 1.0)
                    @test wr_err < 1e-12
                end
            end
        end
    end

    @testset "2. Global OMPs & Scattering Unitarity vs Absorption" begin
        omp_kd_p = koning_delaroche_omp(15.0, 64, 32; is_proton=true)
        omp_kd_n = koning_delaroche_omp(15.0, 64, 32; is_proton=false)
        omp_d    = daehnick_deuteron_omp(15.0, 64, 32)
        omp_he3  = gdp08_mass3_omp(25.0, 64, 32; is_he3=true)
        omp_t    = gdp08_mass3_omp(18.0, 64, 32; is_he3=false)
        @test omp_kd_p.V_v > 30.0 && omp_kd_n.V_v > 30.0
        @test omp_d.V_v > 60.0 && omp_he3.V_v > 80.0 && omp_t.V_v > 80.0

        # Real potential (W_v = W_d = W_so = 0): exact unitarity |S_l| = 1, sigma_R = 0
        omp_real = OpticalPotentialParams(52.0, 1.25, 0.65,
                                          0.0, 1.25, 0.65,
                                          0.0, 1.25, 0.65,
                                          6.0, 1.15, 0.60, 0.0, 1.25)
        mu_p = 938.272 * (64.0 / 65.0)
        res_real = solve_optical_scattering(omp_real, 1, 32, mu_p, 15.0, 12; A_targ=64.0)
        @test maximum(abs.(abs.(res_real.S_matrix) .- 1.0)) < 1e-10
        @test res_real.sigma_R_mb < 1e-10

        # Absorptive potential (W > 0): |S_l| < 1 for low l, sigma_R > 0
        res_abs = solve_optical_scattering(omp_kd_p, 1, 32, mu_p, 15.0, 12; A_targ=64.0)
        @test all(abs.(res_abs.S_matrix) .<= 1.0 + 1e-12)
        @test minimum(abs.(res_abs.S_matrix)) < 0.85
        @test res_abs.sigma_R_mb > 100.0
    end

    @testset "3. MatrixTripotentFrame Adapter (gradeP1 & gradeP2)" begin
        F = make_tripotent_frame(4, 4, 4)
        X = zeros(Float64, 12, 12)
        # Grade +1 matrix elements (Pp-P0 and P0-Pm)
        X[9, 5]  = 0.72
        X[6, 2]  = -0.35
        # Grade +2 matrix elements (Pp-Pm)
        X[9, 1]  = 0.55
        X[10, 2] = 0.48

        amp_dp = transfer_amplitude_from_tripotent(F.Pp, F.P0, F.Pm, X; channel=:dp)
        amp_dp_frame = transfer_amplitude_from_tripotent(F, X; channel=:dp)
        @test amp_dp.grade == :gradeP1
        @test abs(amp_dp.amplitude - hypot(0.72, -0.35)) < 1e-13
        @test abs(amp_dp.amplitude - amp_dp_frame.amplitude) < 1e-13

        amp_tp = transfer_amplitude_from_tripotent(F, X; channel=:tp)
        @test amp_tp.grade == :gradeP2
        @test length(amp_tp.amplitudes) == 2
        @test Set(round.(amp_tp.amplitudes; digits=6)) == Set([0.55, 0.48])
    end

    @testset "4. PWBA Limit Matches Analytic Spherical Bessel Peak" begin
        chan = ReactionChannel(:dp, 2, 1, 64, 32, 16.0, 2, 5, 4.5, 1.0)
        th = collect(0.0:2.0:90.0)
        dwba_pwba = compute_dwba_differential_cross_section(chan, 1.0; theta_deg=th, pwba=true, l_max=32)
        analytic  = pwba_analytic_cross_section(chan, 1.0, th)

        @test all(isfinite, dwba_pwba.dsigma_domega_mb_sr)
        @test all(>=(0.0), dwba_pwba.dsigma_domega_mb_sr)
        # Peak angle and magnitude match analytic PWBA j_l(qR)
        idx_num = argmax(dwba_pwba.dsigma_domega_mb_sr)
        idx_ana = argmax(analytic)
        @test abs(th[idx_num] - th[idx_ana]) <= 2.0
        rel_diff = maximum(abs.(dwba_pwba.dsigma_domega_mb_sr .- analytic)) / maximum(analytic)
        @test rel_diff < 1e-3
    end

    @testset "5. All 4 Channels (:dp, :pd, :He3d, :tp), |S|^2 Scaling & Coherent 2N Form Factor" begin
        th = collect(0.0:5.0:180.0)
        channels = [
            ReactionChannel(:dp,   2, 1, 64, 32, 16.0, 1, 3, 4.5, 0.8),
            ReactionChannel(:pd,   1, 1, 64, 32, 22.0, 3, 7, -5.0, 1.2),
            ReactionChannel(:He3d, 3, 2, 64, 32, 25.0, 4, 9, 2.5, 0.7),
            ReactionChannel(:tp,   3, 1, 64, 32, 20.0, 0, 1, 7.5, 1.0),
        ]

        for ch in channels
            res1 = compute_dwba_differential_cross_section(ch, ch.reaction == :tp ? [0.6, 0.5] : 1.0;
                                                           theta_deg=th, l_max=22)
            res2 = compute_dwba_differential_cross_section(ch, ch.reaction == :tp ? 2.5 .* [0.6, 0.5] : 2.5;
                                                           theta_deg=th, l_max=22)
            @test all(isfinite, res1.dsigma_domega_mb_sr)
            @test all(>=(0.0), res1.dsigma_domega_mb_sr)
            @test res1.sigma_tot_mb > 0.0
            # Exact linear scaling with |S_gradeP|^2
            ratio = res2.dsigma_domega_mb_sr ./ max.(res1.dsigma_domega_mb_sr, 1e-30)
            valid = res1.dsigma_domega_mb_sr .> 1e-12 * maximum(res1.dsigma_domega_mb_sr)
            @test maximum(abs.(ratio[valid] .- 6.25)) < 1e-10
        end

        # Coherent two-nucleon radial form factor F_tp(r) constructive pairing interference
        ch_tp = channels[4]
        res_cons = compute_dwba_differential_cross_section(ch_tp, [0.6, 0.6]; theta_deg=th, l_max=20)
        res_dest = compute_dwba_differential_cross_section(ch_tp, [0.6, -0.6]; theta_deg=th, l_max=20)
        res_s1   = compute_dwba_differential_cross_section(ch_tp, [0.6, 0.0]; theta_deg=th, l_max=20)
        res_s2   = compute_dwba_differential_cross_section(ch_tp, [0.0, 0.6]; theta_deg=th, l_max=20)
        @test res_cons.sigma_tot_mb > res_dest.sigma_tot_mb
        # Constructive coherent pairing exceeds incoherent sum sigma(A1) + sigma(A2)
        @test res_cons.sigma_tot_mb > res_s1.sigma_tot_mb + res_s2.sigma_tot_mb
    end
end
