#!/usr/bin/env julia
using Test
using LinearAlgebra

if !isdefined(Main, :DensityDependentRMF)
    include(joinpath(@__DIR__, "..", "src", "v2", "DensityDependentRMF.jl"))
end
using .DensityDependentRMF

const HBARC = DensityDependentRMF.HBARC

@testset "R1: Density-Dependent & Nonlinear Relativistic EDFs + NO2B 3N Monopole" begin

    @testset "1. Literature Parameters & Analytical Coupling Derivatives" begin
        p_me2 = ddme2_params()
        p_pc1 = ddpc1_params()
        p_pk1 = pcpk1_params()

        @test p_me2.rho_sat ≈ 0.152
        @test p_me2.m_sig ≈ 550.1238
        @test p_pc1.delta_S ≈ -0.8149
        @test p_pk1.alpha_S ≈ -3.96298e-4

        for rv in (0.08, 0.152, 0.22)
            h = 2.5e-4
            gs, gw, gr, dgs, dgw, dgr = meson_couplings(p_me2, rv)
            gs_p1, gw_p1, gr_p1, _, _, _ = meson_couplings(p_me2, rv + h)
            gs_m1, gw_m1, gr_m1, _, _, _ = meson_couplings(p_me2, rv - h)
            gs_p2, gw_p2, gr_p2, _, _, _ = meson_couplings(p_me2, rv + 2h)
            gs_m2, gw_m2, gr_m2, _, _, _ = meson_couplings(p_me2, rv - 2h)
            @test abs(dgs - (-gs_p2 + 8gs_p1 - 8gs_m1 + gs_m2) / (12h)) < 5e-10
            @test abs(dgw - (-gw_p2 + 8gw_p1 - 8gw_m1 + gw_m2) / (12h)) < 5e-10
            @test abs(dgr - (-gr_p2 + 8gr_p1 - 8gr_m1 + gr_m2) / (12h)) < 5e-10

            aS, aV, aTV, daS, daV, daTV = point_couplings(p_pc1, rv)
            aS_p1, aV_p1, aTV_p1, _, _, _ = point_couplings(p_pc1, rv + h)
            aS_m1, aV_m1, aTV_m1, _, _, _ = point_couplings(p_pc1, rv - h)
            aS_p2, aV_p2, aTV_p2, _, _, _ = point_couplings(p_pc1, rv + 2h)
            aS_m2, aV_m2, aTV_m2, _, _, _ = point_couplings(p_pc1, rv - 2h)
            @test abs(daS - (-aS_p2 + 8aS_p1 - 8aS_m1 + aS_m2) / (12h)) < 5e-10
            @test abs(daV - (-aV_p2 + 8aV_p1 - 8aV_m1 + aV_m2) / (12h)) < 5e-10
            @test abs(daTV - (-aTV_p2 + 8aTV_p1 - 8aTV_m1 + aTV_m2) / (12h)) < 5e-10
        end
    end

    @testset "2. Exact Rearrangement Potential Sigma_R & Units (MeV)" begin
        p_me2 = ddme2_params()
        p_pc1 = ddpc1_params()
        p_pk1 = pcpk1_params()

        rq = [1.0, 2.0, 3.0]
        wq = [0.5, 0.5, 0.5]
        rho_s = [0.140, 0.110, 0.050]
        rho_p = [0.068, 0.054, 0.024]
        rho_n = [0.084, 0.066, 0.030]
        rho_v = rho_p .+ rho_n
        z3 = zeros(3)

        # DD-ME2: exact derivative of E_int wrt rho_v at fixed (rho_s, rho_tv) and meson fields
        fields_me2 = DensityFields(rq, wq, rho_s, rho_v, rho_p, rho_n, z3, z3, z3;
                                   sigma = 0.08 .* rho_s, omega0 = 0.05 .* rho_v, rho0 = 0.02 .* (rho_n .- rho_p))
        srS_me2, srV_me2, erear_me2 = rearrangement_potential(p_me2, fields_me2)
        @test all(iszero, srS_me2)
        for i in 1:3
            e_int_me2(rv_val) = begin
                gs, gw, gr, _, _, _ = meson_couplings(p_me2, rv_val)
                -gs * HBARC * fields_me2.sigma[i] * rho_s[i] +
                 gw * HBARC * fields_me2.omega0[i] * rho_v[i] +
                 gr * HBARC * fields_me2.rho0[i] * (rho_n[i] - rho_p[i])
            end
            h = 2.5e-4
            fd = (-e_int_me2(rho_v[i] + 2h) + 8e_int_me2(rho_v[i] + h) - 8e_int_me2(rho_v[i] - h) + e_int_me2(rho_v[i] - 2h)) / (12h)
            @test abs(srV_me2[i] - fd) < 5e-9
            @test isapprox(erear_me2[i], -0.5 * srV_me2[i] * rho_v[i]; atol = 1e-12)
        end

        # DD-PC1: exact derivative of 1/2 sum alpha_i(rho_v) * HBARC * rho_i^2 wrt rho_v
        fields_pc1 = DensityFields(rq, wq, rho_s, rho_v, rho_p, rho_n, z3, z3, z3)
        srS_pc1, srV_pc1, erear_pc1 = rearrangement_potential(p_pc1, fields_pc1)
        @test all(iszero, srS_pc1)
        for i in 1:3
            e_int_pc1(rv_val) = begin
                aS, aV, aTV, _, _, _ = point_couplings(p_pc1, rv_val)
                0.5 * HBARC * (aS * rho_s[i]^2 + aV * rho_v[i]^2 + aTV * (rho_n[i] - rho_p[i])^2)
            end
            h = 2.5e-4
            fd = (-e_int_pc1(rho_v[i] + 2h) + 8e_int_pc1(rho_v[i] + h) - 8e_int_pc1(rho_v[i] - h) + e_int_pc1(rho_v[i] - 2h)) / (12h)
            @test abs(srV_pc1[i] - fd) < 5e-9
            @test isapprox(erear_pc1[i], -0.5 * srV_pc1[i] * rho_v[i]; atol = 1e-12)
        end

        # PC-PK1: exact MeV rearrangement formulas & double-counting E_rear
        srS_pk1, srV_pk1, erear_pk1 = rearrangement_potential(p_pk1, fields_pc1)
        hbarc3 = HBARC^3
        for i in 1:3
            rts = rho_s[i] * hbarc3
            rtv = rho_v[i] * hbarc3
            expected_srS = (1.0 / 3.0) * p_pk1.beta_S * rts^2 + 0.5 * p_pk1.gamma_S * rts^3
            expected_srV = 0.5 * p_pk1.gamma_V * rtv^3
            S_val = p_pk1.alpha_S * rts + p_pk1.beta_S * rts^2 + p_pk1.gamma_S * rts^3
            V_val = p_pk1.alpha_V * rtv + p_pk1.gamma_V * rtv^3
            E_int = (0.5 * p_pk1.alpha_S * rts^2 + (1.0 / 3.0) * p_pk1.beta_S * rts^3 + 0.25 * p_pk1.gamma_S * rts^4 +
                     0.5 * p_pk1.alpha_V * rtv^2 + 0.25 * p_pk1.gamma_V * rtv^4) / hbarc3
            E_rear_exact = E_int - 0.5 * (S_val * rho_s[i] + V_val * rho_v[i])
            @test abs(srS_pk1[i] - expected_srS) < 1e-13
            @test abs(srV_pk1[i] - expected_srV) < 1e-13
            @test abs(erear_pk1[i] - E_rear_exact) < 1e-12
            @test abs(srS_pk1[i]) > 1.0  # Physical scale in MeV (not MeV^-5)
        end
    end

    @testset "3. Nuclear Matter EOS & Hugenholtz-Van Hove Consistency" begin
        for (name, p) in [("DD-ME2", ddme2_params()), ("DD-PC1", ddpc1_params()), ("PC-PK1", pcpk1_params())]
            eos_sym = nuclear_matter_eos(p, 0.152; asymmetry = 0.0)
            @test 0.145 <= eos_sym.rho_sat <= 0.160
            @test -16.6 <= eos_sym.E0 <= -15.5
            @test 210.0 <= eos_sym.K_inf <= 270.0
            @test 30.0 <= eos_sym.J <= 38.0
            @test abs(eos_sym.hvh_residual) < 1e-5
            @test abs(eos_sym.hvh_residual) < 1e-8

            eos_asym = nuclear_matter_eos(p, 0.165; asymmetry = 0.25)
            @test abs(eos_asym.hvh_residual) < 1e-5
            @test eos_asym.E_per_A > eos_sym.E_per_A

            # Density-dependent functionals strictly require Sigma_R for HvH
            if !(p isa PCPK1Params)
                @test abs(eos_sym.hvh_residual_no_sr) > 1.0
            end
        end
    end

    @testset "4. Spherical Dirac-RHB Convergence & 208Pb Neutron Skin" begin
        # 40Ca across all 3 functionals
        for (name, p) in [("DD-ME2", ddme2_params()), ("DD-PC1", ddpc1_params()), ("PC-PK1", pcpk1_params())]
            res40 = solve_spherical_edf_rhb(20, 20, p; N_ho = 12, N_quad = 120)
            @test res40.converged
            @test -355.0 <= res40.E_tot <= -335.0
            @test 3.25 <= res40.r_p <= 3.50
            @test abs(res40.E_rear) > 10.0
        end

        # 64Ge with DD-ME2 and DD-PC1
        for (name, p) in [("DD-ME2", ddme2_params()), ("DD-PC1", ddpc1_params())]
            res64 = solve_spherical_edf_rhb(32, 32, p; N_ho = 12, N_quad = 120)
            @test res64.converged
            @test -555.0 <= res64.E_tot <= -515.0
        end

        # 208Pb neutron skin in [0.14, 0.25] fm for DD-ME2 and DD-PC1
        for (name, p) in [("DD-ME2", ddme2_params()), ("DD-PC1", ddpc1_params())]
            res208 = solve_spherical_edf_rhb(82, 126, p; N_ho = 12, N_quad = 120)
            @test res208.converged
            @test -1660.0 <= res208.E_tot <= -1610.0
            @test 0.14 <= res208.r_skin <= 0.25
        end
    end

    @testset "5. NO2B 3N Monopole Shifts (Ge64_Ca40core_chiEFT 2N vs 2N+3N)" begin
        root = joinpath(@__DIR__, "..")
        snt_2n = joinpath(root, "Ge64_Ca40core_chiEFT.snt")
        snt_3n = joinpath(root, "Ge64_Ca40core_chiEFT_2n3n.snt")
        @test isfile(snt_2n)
        @test isfile(snt_3n)

        # Fractional orbital occupation rho_occ in [0, 1] for 12 valence protons + 12 neutrons in fp+g9/2
        # (f7/2 full = 1.0, p3/2 half = 0.5, f5/2 = 1/3, p1/2 = 0.0, g9/2 = 0.0 -> 8 + 2 + 2 = 12 each)
        rho_occ = Float64[1.0, 0.5, 1.0/3.0, 0.0, 0.0,  1.0, 0.5, 1.0/3.0, 0.0, 0.0]
        shift = compute_no2b_monopole_shifts(snt_2n, snt_3n, rho_occ)
        @test shift isa NO2B3NMonopoleShift
        @test length(shift.orbits) == 10
        @test norm(shift.v3n_mono_pp) > 0.1
        @test norm(shift.v3n_mono_nn) > 0.1
        @test norm(shift.v3n_mono_pn) > 0.1
        @test norm(shift.delta_spe) > 0.5

        # Verify exact linear relation Delta_eps_a = sum_b (2j_b + 1) V_3N^mono(a,b) rho_occ[b]
        for a in 1:10
            expected = sum((shift.orbits[b].j2 + 1) *
                           (shift.v3n_mono_pp[a, b] + shift.v3n_mono_nn[a, b] + shift.v3n_mono_pn[a, b]) *
                           rho_occ[b] for b in 1:10)
            @test abs(shift.delta_spe[a] - expected) < 1e-13
        end

        # Verify non-fractional rho_occ > 1.0 is rejected (no (2j+1) double-counting)
        @test_throws AssertionError compute_no2b_monopole_shifts(snt_2n, snt_3n, 2.0 .* rho_occ)

        spe = zeros(10)
        apply_3n_monopole_shift!(spe, shift)
        @test spe == shift.delta_spe
    end
end
