#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_v2_nuclear_engine.jl
================================
Independent black-box acceptance and regression test suite for the v2.0
chart-wide nuclear physics engine (`src/v2/`), validating public contracts
and conservation/self-consistency laws in SPEC.md §2.1–§2.5 & §2.7 (R1–R6).

Run:
  julia /home/goutev/ge64-model/tests/test_v2_nuclear_engine.jl
=#

using Test
using LinearAlgebra
using TOML
using Random

const ROOT_DIR = dirname(@__DIR__)
const V2_DIR = joinpath(ROOT_DIR, "src", "v2")

include(joinpath(V2_DIR, "InfoGeometryV2.jl"))
const V2 = InfoGeometryV2

const DDRMF = V2.DensityDependentRMF
const TOB   = V2.TimeOddBlockingPnRHB
const C5D   = V2.Collective5DCH
const BGB   = V2.BerggrenGamowBasis
const RDC   = V2.ReactionDWBACurrents
const ECLI  = V2.ExportAndCLI

@testset "v2.0 Chart-Wide Nuclear Physics Engine Acceptance Suite (R1-R6)" begin

    # -------------------------------------------------------------------------
    # R1: DensityDependentRMF (DD-PC1, DD-ME2, HvH Sigma_R, Spherical, NO2B 3N)
    # -------------------------------------------------------------------------
    @testset "R1: DensityDependentRMF (DD-PC1 & DD-ME2, HvH, Spherical, NO2B)" begin
        p_pc1 = DDRMF.ddpc1_default()
        p_me2 = DDRMF.ddme2_default()
        @test p_pc1 isa DDRMF.DDPC1Params
        @test p_me2 isa DDRMF.DDME2Params

        # Couplings & derivatives at saturation
        cd_pc1 = DDRMF.dd_couplings_and_derivs(p_pc1, 0.152)
        cd_me2 = DDRMF.dd_couplings_and_derivs(p_me2, 0.152)
        @test cd_pc1 isa NamedTuple
        @test cd_me2 isa NamedTuple

        # Direct rearrangement_sigma_r check for DD-PC1
        sr_pc1 = DDRMF.rearrangement_sigma_r(p_pc1, 0.152, 0.140, 0.0)
        @test isfinite(sr_pc1)

        # Nuclear matter saturation & Hugenholtz-Van Hove consistency
        for (label, p) in [("DD-PC1", p_pc1), ("DD-ME2", p_me2)]
            @testset "HvH & Saturation ($label)" begin
                hvh = DDRMF.verify_hvh_consistency(p; rho_sat_guess=0.152)
                @test 0.140 <= hvh.rho0 <= 0.165
                @test abs(hvh.P_at_rho0) < 1e-6
                @test abs(hvh.hvh_residual_with_sigmaR) < 1e-10
                @test abs(hvh.hvh_residual_without_sigmaR) > 1e-2

                pt_sat = DDRMF.nm_eos(p, hvh.rho0; delta=0.0)
                @test pt_sat isa DDRMF.DDNuclearMatterPoint
                @test -18.5 <= (pt_sat.energy_per_nucleon - p.M) <= -14.0
                @test 0.45 * p.M <= pt_sat.M_star <= 0.85 * p.M
                @test abs(pt_sat.hvh_residual) < 1e-10
                # mu_HvH = E_F^sp includes V0_meson + sigma_R (no double counting)
                @test abs(pt_sat.mu_hvh - pt_sat.energy_per_nucleon) < 1e-6

                # Isospin-asymmetric EOS increases E/A and satisfies Euler-HvH:
                # P = rho_v^2 * d(eps/rho_v)/d(rho_v) = rho_v * mu_hvh - eps
                pt_asym = DDRMF.nm_eos(p, hvh.rho0; delta=0.25)
                @test pt_asym.energy_per_nucleon > pt_sat.energy_per_nucleon
                @test abs(pt_asym.hvh_residual - pt_asym.pressure / pt_asym.rho_v) < 1e-10
                dr = 1e-5
                e_plus  = DDRMF.nm_eos(p, hvh.rho0 + dr; delta=0.25).energy_per_nucleon
                e_minus = DDRMF.nm_eos(p, hvh.rho0 - dr; delta=0.25).energy_per_nucleon
                P_fd = hvh.rho0^2 * (e_plus - e_minus) / (2.0 * dr)
                @test abs(pt_asym.pressure - P_fd) < 1e-6
            end
        end

        # Finite-nucleus spherical DD-RMF: 40Ca (20,20) and 64Ge (32,32)
        @testset "Spherical DD-RMF (40Ca & 64Ge)" begin
            for (Z, N, func) in [(20, 20, :DDPC1), (20, 20, :DDME2), (32, 32, :DDPC1)]
                res = DDRMF.solve_spherical_dd_rmf(Z, N; functional=func, N_ho=10, pairing=:TMR, max_iter=150, tol=1e-6)
                @test res isa DDRMF.SphericalDDRMFResult
                @test res.Z == Z && res.N == N && res.functional == func
                @test res.converged
                @test res.E_tot < 0.0
                @test 2.5 < res.r_ch < 6.0
                @test 2.5 < res.r_n < 6.0
                @test 2.5 < res.r_p < 6.0
                @test all(isfinite, res.rho_v) && all(>=(0.0), res.rho_v)
                @test maximum(abs, res.sigma_R) > 0.0
                @test length(res.U_p) == length(res.V_p) > 0
                @test length(res.U_n) == length(res.V_n) > 0
                @test all(uv -> abs(uv[1]^2 + uv[2]^2 - 1.0) < 1e-8, zip(res.U_p, res.V_p))
                @test all(uv -> abs(uv[1]^2 + uv[2]^2 - 1.0) < 1e-8, zip(res.U_n, res.V_n))
            end
        end

        # Valence-space NO2B 3N monopole shifts & gap evolution
        @testset "NO2B 3N Monopole Shifts" begin
            orbits = [
                (n=0, l=3, j2=7, tz=-1, label="p0f7/2"),
                (n=1, l=1, j2=3, tz=-1, label="p1p3/2"),
                (n=0, l=3, j2=5, tz=-1, label="p0f5/2"),
                (n=1, l=1, j2=1, tz=-1, label="p1p1/2"),
                (n=0, l=4, j2=9, tz=-1, label="p0g9/2"),
            ]
            core_occ = [1.0, 0.25, 0.1, 0.05, 0.0]
            shift_def = DDRMF.compute_no2b_monopole_shifts(orbits, core_occ; c_D=-0.2, c_E=-0.2, Lambda_MeV=500.0)
            shift_alt = DDRMF.compute_no2b_monopole_shifts(orbits, core_occ; c_D=0.5, c_E=0.3, Lambda_MeV=500.0)
            @test shift_def isa DDRMF.NO2BMonopoleShift
            @test length(shift_def.delta_spe) == length(orbits)
            @test size(shift_def.delta_V_mono) == (length(orbits), length(orbits))
            @test maximum(abs, shift_def.delta_spe) > 0.0
            @test maximum(abs, shift_def.delta_V_mono) > 0.0
            # Matrix of monopole shifts must be symmetric
            @test norm(shift_def.delta_V_mono - transpose(shift_def.delta_V_mono)) < 1e-12
            # Changing (c_D, c_E) evolves shell gaps
            gap_def = (shift_def.delta_spe[3] - shift_def.delta_spe[1])
            gap_alt = (shift_alt.delta_spe[3] - shift_alt.delta_spe[1])
            @test abs(gap_def - gap_alt) > 1e-4

            spe0 = [-5.65, -2.21, 1.60, 3.56, 6.21]
            V2b0 = zeros(Float64, 5, 5)
            spe_upd, V_upd = DDRMF.apply_no2b_3n_monopole(spe0, V2b0, shift_def)
            @test isapprox(spe_upd, spe0 .+ shift_def.delta_spe; atol=1e-12)
            @test isapprox(V_upd, V2b0 .+ shift_def.delta_V_mono; atol=1e-12)

            # (2J+1)-weighted monopole centroid check
            VJ = Dict(0 => -1.5, 2 => -0.5, 4 => 0.25)
            expected_cent = (1 * (-1.5) + 5 * (-0.5) + 9 * 0.25) / (1 + 5 + 9)
            @test isapprox(DDRMF.monopole_centroid(VJ, 2.5, 2.5), expected_cent; atol=1e-12)
        end
    end

    # -------------------------------------------------------------------------
    # R2: TimeOddBlockingPnRHB
    # -------------------------------------------------------------------------
    @testset "R2: TimeOddBlockingPnRHB (Time-Odd, Blocking, 4N pn-Nambu)" begin
        # 1. Time-odd currents & cranked RMF
        @testset "Time-Odd Vector Fields (omega, rho)" begin
            n_sp = 6
            # Kramers-paired block Hamiltonian (pairs (1,2), (3,4), (5,6))
            h0_p = diagm(0 => [-4.0, -4.0, -1.5, -1.5, 1.0, 1.0])
            h0_n = diagm(0 => [-4.5, -4.5, -1.8, -1.8, 0.8, 0.8])
            # Time-odd angular momentum J_x respecting Kramers TR (T J_x T^-1 = -J_x):
            # zero on diagonal (so even-even TR-invariant state has zero site current at omega=0)
            # and coupling occupied {1,2} to unoccupied {3,4} for nonzero cranking response.
            Jx = zeros(ComplexF64, n_sp, n_sp)
            for k in 1:2:n_sp
                Jx[k, k+1] = 0.5
                Jx[k+1, k] = 0.5
            end
            Jx[1, 4] = 0.8; Jx[4, 1] = 0.8
            Jx[2, 3] = 0.8; Jx[3, 2] = 0.8
            @test norm(h0_p - h0_p') < 1e-13
            @test norm(Jx - Jx') < 1e-13

            res0 = TOB.solve_cranked_time_odd_rmf(h0_p, h0_n, Jx, Jx, 2, 2; omega_crank=0.0)
            @test res0 isa TOB.TimeOddCurrentResult
            @test res0.tr_broken == false
            @test maximum(abs, res0.j_baryon) < 1e-12
            @test maximum(abs, res0.j_isovec) < 1e-12
            @test maximum(abs, res0.V_omega) < 1e-12
            @test maximum(abs, res0.V_rho) < 1e-12
            @test maximum(abs, res0.sp_splitting) < 1e-12

            res1 = TOB.solve_cranked_time_odd_rmf(h0_p, h0_n, Jx, Jx, 2, 2; omega_crank=0.25, g_to_ome=0.06, g_to_rho=0.02)
            @test res1.tr_broken == true
            @test maximum(abs, res1.j_baryon) > 1e-6
            @test maximum(abs, res1.V_omega) > 1e-6
            @test maximum(abs, res1.sp_splitting) > 1e-4
            @test res1.moment_of_inertia > 0.0

            # Direct compute_time_odd_currents test (vanishes for Kramers-paired U_occ)
            n_grid = 8
            U_sym = zeros(ComplexF64, n_grid, 2)
            U_sym[1:4, 1] .= 0.5
            U_sym[1:4, 2] .= 0.5
            sigma_x = ComplexF64[0 1; 1 0]
            alpha_x = kron(Matrix{ComplexF64}(I, div(n_grid, 2), div(n_grid, 2)), sigma_x)
            alpha_y = zeros(ComplexF64, n_grid, n_grid)
            alpha_z = zeros(ComplexF64, n_grid, n_grid)
            wq = ones(Float64, n_grid)
            tau3 = ones(Float64, 2)
            # With opposite currents on Kramers pair (2nd col conjugated/flipped)
            U_kramers = zeros(ComplexF64, n_grid, 2)
            U_kramers[1:2:n_grid, 1] .= 0.5
            U_kramers[2:2:n_grid, 1] .= 0.5im
            U_kramers[1:2:n_grid, 2] .= 0.5
            U_kramers[2:2:n_grid, 2] .= -0.5im
            cur_tr = TOB.compute_time_odd_currents(U_kramers, (alpha_x, alpha_y, alpha_z), [1.0, 1.0], 10.0, 4.0, wq)
            @test maximum(abs, cur_tr.j_baryon) < 1e-12
            @test maximum(abs, cur_tr.V_omega) < 1e-12
        end

        # 2. Odd-A / odd-odd quasiparticle blocking
        @testset "Quasiparticle Blocking (Odd-A)" begin
            n_orb = 8
            # 4 Kramers-degenerate levels
            h_sp = diagm(0 => ComplexF64[-3.0, -3.0, -1.5, -1.5, 0.5, 0.5, 2.0, 2.0])
            # Attractive pairing matrix V_pair in Kramers-pair space (V[2a-1,2b-1], V[2a,2b])
            V_pair = -0.85 * ones(ComplexF64, n_orb, n_orb)

            # Test direct projector blocking swap
            U0 = Matrix{ComplexF64}(I, n_orb, n_orb) .* sqrt(0.6)
            V0 = zeros(ComplexF64, n_orb, n_orb)
            for k in 1:2:n_orb
                V0[k, k+1] = sqrt(0.4)
                V0[k+1, k] = -sqrt(0.4)
            end
            R_blk = TOB.build_blocked_nambu_projector(U0, V0, [3])
            @test size(R_blk) == (2 * n_orb, 2 * n_orb)
            @test norm(R_blk^2 - R_blk) < 1e-12
            @test norm(R_blk' - R_blk) < 1e-12
            @test isapprox(real(tr(R_blk)), n_orb; atol=1e-10)

            res_even = TOB.solve_blocked_odd_hfb(h_sp, V_pair, 4; max_iter=200, tol=1e-8)
            res_odd  = TOB.solve_blocked_odd_hfb(h_sp, V_pair, 5; max_iter=200, tol=1e-8)
            @test res_odd isa TOB.BlockedHFBResult
            @test abs(res_odd.occ_number - 5.0) < 1e-6
            @test abs(real(tr(res_odd.rho)) - 5.0) < 1e-6
            @test res_odd.idempotency_err < 1e-12
            @test norm(res_odd.R_blocked^2 - res_odd.R_blocked) < 1e-12
            @test norm(res_odd.R_blocked' - res_odd.R_blocked) < 1e-12
            @test res_odd.delta_norm < res_even.delta_norm
        end

        # 3. 4N x 4N T=0 (+) T=1 pn-Nambu mixing
        @testset "4N x 4N T=0 + T=1 pn-Nambu Doubling" begin
            N_orb = 4
            h_p = diagm(0 => ComplexF64[-2.5, -2.5, 0.8, 0.8]) + 0.1 * ComplexF64[0 1 0 0; 1 0 0 0; 0 0 0 1; 0 0 1 0]
            h_n = diagm(0 => ComplexF64[-2.6, -2.6, 0.7, 0.7])
            h_pn = 0.05 * Matrix{ComplexF64}(I, N_orb, N_orb)

            # Antisymmetric T=1 gaps and symmetric T=0 gap
            A_asym = ComplexF64[0 0.6 0 0.1; -0.6 0 0.1 0; 0 -0.1 0 0.5; -0.1 0 -0.5 0]
            S_sym  = ComplexF64[0 0.4 0 0.1; 0.4 0 0.1 0; 0 0.1 0 0.4; 0.1 0 0.4 0]
            H4N_manual = TOB.build_pn_4n_hfb_hamiltonian(h_p, h_n, h_pn, A_asym, 0.9 * A_asym, 0.5 * A_asym, S_sym, -0.8, -0.9)
            @test size(H4N_manual) == (4 * N_orb, 4 * N_orb)
            @test norm(H4N_manual - H4N_manual') < 1e-13

            C_mat = zeros(ComplexF64, 4 * N_orb, 4 * N_orb)
            C_mat[1:(2*N_orb), (2*N_orb+1):(4*N_orb)] .= Matrix{ComplexF64}(I, 2 * N_orb, 2 * N_orb)
            C_mat[(2*N_orb+1):(4*N_orb), 1:(2*N_orb)] .= Matrix{ComplexF64}(I, 2 * N_orb, 2 * N_orb)
            @test norm(C_mat * conj(H4N_manual) * C_mat' + H4N_manual) < 1e-13

            # Self-consistent 4N solver: T=1 only (g_T0=0) vs T=0 dominated (large g_T0)
            V_T1 = -0.9 * ones(ComplexF64, N_orb, N_orb)
            V_T0 = -0.9 * ones(ComplexF64, N_orb, N_orb)
            res_t1 = TOB.solve_pn_4n_hfb(h_p, h_n, V_T1, V_T0, 2, 2; g_T1=1.2, g_T0=0.0, max_iter=250, tol=1e-8)
            res_t0 = TOB.solve_pn_4n_hfb(h_p, h_n, V_T1, V_T0, 2, 2; g_T1=0.6, g_T0=2.5, max_iter=250, tol=1e-8)

            for res in (res_t1, res_t0)
                @test res isa TOB.PnNambu4NResult
                @test res.converged
                @test res.hermitian_err < 1e-13
                @test res.charge_conj_err < 1e-13
                @test res.idempotency_err < 1e-12

                sym = TOB.pn_nambu_symmetries_check(res.H_4N, res.R_4N)
                @test sym.hermitian_err < 1e-13
                @test sym.charge_conj_err < 1e-13
                @test sym.idempotency_err < 1e-12
                @test sym.rank_2N_err < 1e-10
                @test sym.spectrum_pair_err < 1e-10

                evals_sorted = sort(res.qp_energies)
                @test maximum(abs, evals_sorted .+ reverse(evals_sorted)) < 1e-10
            end

            @test abs(res_t1.E_pair_T0) < 1e-9
            @test abs(res_t0.E_pair_T0) > abs(res_t1.E_pair_T0) + 1e-3
        end
    end

    # -------------------------------------------------------------------------
    # R3: Collective5DCH
    # -------------------------------------------------------------------------
    @testset "R3: Collective5DCH (Inertias, Metric Positivity, 2D Eigenvalues, B(E2))" begin
        # 1. Direct Inglis-Belyaev cranking test
        n_qp = 6
        E_qp = [1.2, 1.5, 2.1, 2.6, 3.2, 3.8]
        U = Matrix{Float64}(I, n_qp, n_qp) .* 0.75
        V = Matrix{Float64}(I, n_qp, n_qp) .* sqrt(1.0 - 0.75^2)
        rng = MersenneTwister(42)
        Q20 = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        Q22 = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        J1  = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        J2  = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        J3  = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix

        pt = C5D.inglis_belyaev_inertias(E_qp, U, V, Q20, Q22, J1, J2, J3, 0.25, 25.0; Q0_scale=1.0)
        @test pt isa C5D.CollectiveGridPoint
        # All 6 mass parameters + 3 moments of inertia finite & metric positive
        @test all(isfinite, (pt.B_bb, pt.B_bg, pt.B_gg, pt.B_00, pt.B_02, pt.B_22, pt.J1, pt.J2, pt.J3))
        @test pt.B_bb > 0.0
        @test pt.B_gg > 0.0
        @test pt.D_vib > 0.0
        @test isapprox(pt.D_vib, pt.B_bb * pt.B_gg - pt.B_bg^2; atol=1e-11)
        @test pt.J1 > 0.0 && pt.J2 > 0.0 && pt.J3 > 0.0
        @test pt.w_vol > 0.0

        # 2. Default 2D (beta2, gamma) surface + Pauli-Podolsky 5DCH solver
        b2_grid = collect(range(0.05, 0.50; length=10))
        g_grid  = collect(range(5.0, 55.0; length=9))
        surf = C5D.build_default_5dch_surface(64, b2_grid, g_grid; beta_min=0.25, gamma_min_deg=26.0)
        @test surf isa C5D.CollectiveInertiaSurface
        @test size(surf.points) == (length(b2_grid), length(g_grid))
        @test all(p -> p.D_vib > 0.0 && p.J1 > 0.0 && p.J2 > 0.0 && p.J3 > 0.0 && p.w_vol > 0.0, surf.points)

        res = C5D.solve_5dch_2d(surf, [0, 2, 4]; A_mass=64, n_states=3)
        @test res isa C5D.Collective5DCHResult
        @test res.min_D_vib > 0.0
        @test res.min_J_kappa > 0.0
        @test res.kinetic_psd_min_eig >= -1e-11
        @test length(res.energies_by_spin[0]) >= 2
        @test length(res.energies_by_spin[2]) >= 1
        @test length(res.energies_by_spin[4]) >= 1
        @test res.energies_by_spin[0][1] < res.energies_by_spin[2][1] < res.energies_by_spin[4][1]
        @test res.R42 > 1.5
        @test res.be2_2p_to_0p_Wu > 0.0
        @test res.be2_4p_to_2p_Wu > 0.0

        be2_20 = C5D.compute_5dch_be2(res, surf, 2, 1, 0, 1; A_mass=64)
        @test be2_20.BE2_efm4 > 0.0
        @test be2_20.BE2_Wu > 0.0
        @test isapprox(be2_20.BE2_Wu, res.be2_2p_to_0p_Wu; atol=1e-9)
    end

    # -------------------------------------------------------------------------
    # R4: BerggrenGamowBasis
    # -------------------------------------------------------------------------
    @testset "R4: BerggrenGamowBasis (Hankel, Poles, ECS c-Product, Completeness, Contour Invariance)" begin
        # 1. Complex outgoing Hankel asymptotics
        H0, dH0 = BGB.outgoing_hankel_plus(0, 0.0 + 0.0im, 8.0 - 0.5im)
        @test abs(H0) > 0.0
        @test abs(dH0 / H0 - im) < 1e-10
        H2, dH2 = BGB.outgoing_hankel_plus(2, 0.1 + 0.0im, 10.0 - 0.4im)
        @test isfinite(abs(H2)) && isfinite(abs(dH2))

        # 2. Woods-Saxon d5/2 neutron-like resonance + bound s1/2 or deep potential
        ws_bound_gamow = BGB.WoodsSaxonParams(52.0, 7.5, 4.2, 0.65, 939.0, 32, 0, 2, 3)
        poles = BGB.find_bound_and_gamow_poles(ws_bound_gamow; k_re_range=(0.05, 1.5), k_im_min=-0.45, R_max=15.0)
        @test !isempty(poles.bound_ks) || !isempty(poles.gamow_ks)

        # Explicitly check a deeper l=0 Woods-Saxon has a bound state and l=2/3 has a Gamow pole
        ws_s = BGB.WoodsSaxonParams(55.0, 0.0, 4.0, 0.65, 939.0, 32, 0, 0, 1)
        poles_s = BGB.find_bound_and_gamow_poles(ws_s; k_re_range=(0.05, 1.5), k_im_min=-0.4, R_max=15.0)
        @test !isempty(poles_s.bound_ks)
        @test all(k -> imag(k) > 0.0 && abs(real(k)) < 1e-8, poles_s.bound_ks)

        ws_res = BGB.WoodsSaxonParams(44.0, 7.0, 4.30, 0.65, 939.0, 32, 0, 3, 5)
        poles_res = BGB.find_bound_and_gamow_poles(ws_res; k_re_range=(0.05, 1.5), k_im_min=-0.45, R_max=15.0)
        @test !isempty(poles_res.gamow_ks)
        @test all(k -> real(k) > 0.0 && imag(k) < 0.0, poles_res.gamow_ks)

        # 3. Build Berggren basis on L+ contour enclosing the narrowest Gamow pole
        k_g = poles_res.gamow_ks[argmin(abs.(imag.(poles_res.gamow_ks)))]
        theta_ecs = max(0.50, min(1.45, abs(angle(k_g)) + 0.15))
        im_depth = min(-0.20, 1.5 * imag(k_g) - 0.05)
        re_left = min(0.10, 0.5 * real(k_g))
        re_mid = max(real(k_g) + 0.15, 0.5)
        verts1 = ComplexF64[0.0 + 0.0im, re_left + im_depth * im, re_mid + im_depth * im, re_mid + 0.15 + 0.0im, 3.5 + 0.0im]
        verts2 = ComplexF64[0.0 + 0.0im, 0.8 * re_left + (im_depth - 0.08) * im, re_mid + 0.10 + (im_depth - 0.08) * im, re_mid + 0.25 + 0.0im, 3.5 + 0.0im]

        c1 = BGB.build_berggren_contour(verts1; n_per_seg=16, theta_ecs=theta_ecs, R_max=15.0)
        c2 = BGB.build_berggren_contour(verts2; n_per_seg=16, theta_ecs=theta_ecs, R_max=15.0)
        @test c1 isa BGB.BerggrenContour

        b1 = BGB.build_berggren_basis(ws_res, c1; include_gamow=true, n_r=250)
        b2 = BGB.build_berggren_basis(ws_res, c2; include_gamow=true, n_r=250)
        @test b1 isa BGB.BerggrenBasis
        @test !isempty(b1.gamow_states)
        @test b1.biortho_err < 1e-10
        @test norm(transpose(b1.H_mat) - b1.H_mat) < 1e-10
        @test norm(transpose(b1.metric_c) - b1.metric_c) < 1e-10

        # 4. Diagonalize localized perturbation -> complex symmetric & biorthogonal
        r_grid = b1.all_states[1].r_grid
        V_pert = -1.2 .* exp.(-(r_grid ./ 3.5).^2)
        diag1 = BGB.diagonalize_berggren_hamiltonian(b1, V_pert)
        diag2 = BGB.diagonalize_berggren_hamiltonian(b2, V_pert)
        @test diag1.sym_err < 1e-10
        @test diag1.biortho_err < 1e-10
        @test norm(transpose(diag1.L_vecs) * diag1.R_vecs - I) < 1e-10

        # Contour invariance of Gamow resonance pole under perturbation
        # Pick the eigenvalue closest to the unperturbed Gamow energy E_g = hbar^2 k_g^2 / (2 mu)
        E_g = b1.gamow_states[1].energy
        e1_match = diag1.evals[argmin(abs.(diag1.evals .- E_g))]
        e2_match = diag2.evals[argmin(abs.(diag2.evals .- E_g))]
        @test abs(e1_match - e2_match) < 1e-2

        # 5. Resolution of identity (completeness)
        test_fn = r -> (r^(ws_res.l + 1)) * exp(-0.18 * r^2) + 0.0im
        comp = BGB.verify_berggren_completeness(b1, test_fn)
        @test comp.biortho_err < 1e-10
        @test comp.completeness_err < 1e-3
        @test abs(imag(comp.norm_sum_B + comp.norm_sum_R + comp.norm_sum_C)) < 1e-6

        # 6. Continuum RHB (Gamow-HFB) pairing solver on BerggrenBasis
        crhb = BGB.solve_continuum_berggren_rhb(b1, 6.0; g_pair=0.35, max_iter=120, tol=1e-7)
        @test crhb.converged
        @test abs(crhb.particle_number - 6.0) < 1e-6
        @test isfinite(real(crhb.E_hfb)) && isfinite(imag(crhb.E_hfb))
        @test crhb.rms_radius_fm > 1.0 && isfinite(crhb.rms_radius_fm)
        @test crhb.continuum_width_MeV >= 0.0
    end

    # -------------------------------------------------------------------------
    # R5: ReactionDWBACurrents
    # -------------------------------------------------------------------------
    @testset "R5: ReactionDWBACurrents (Optical, DWBA gradeP1/gradeP2, 0nubb 2b + g_nu^NN)" begin
        # 1. Optical potential & scattering (neutron optical theorem + proton Coulomb)
        opt_n = RDC.koning_delaroche_potential(32, 64, 14.0; projectile=:n)
        opt_p = RDC.koning_delaroche_potential(32, 64, 14.0; projectile=:p)
        @test opt_n isa RDC.OpticalPotential
        @test opt_p isa RDC.OpticalPotential

        sc_n = RDC.solve_optical_scattering(opt_n; l_max=14, r_match=15.0)
        sc_p = RDC.solve_optical_scattering(opt_p; l_max=14, r_match=15.0)
        @test sc_n isa RDC.OpticalScatteringResult
        @test sc_p isa RDC.OpticalScatteringResult
        @test sc_n.optical_theorem_err < 1e-9
        @test sc_n.sigma_reaction_mb > 0.0
        @test sc_p.sigma_reaction_mb > 0.0
        @test all(>=(0.0), sc_n.dsigma_domega_mb_sr)
        @test all(>=(0.0), sc_p.dsigma_domega_mb_sr)

        # Direct Coulomb F_l, G_l Wronskian check (always executed)
        F0, dF0, G0, dG0 = RDC.coulomb_FG(2, 1.8, 12.0)
        @test abs(dF0 * G0 - F0 * dG0 - 1.0) < 1e-11

        # 2. DWBA cross section & exact |amp|^2 scaling across all 3 gradeP1/gradeP2 shapes
        opt_d = RDC.koning_delaroche_potential(32, 64, 14.0; projectile=:p)
        bind_1n = RDC.BoundStateParams(50.0, 6.0, 1.25, 0.65, 1.25, 0, 3, 5, 6.5, 32, 64, 0, 1)
        bind_2n = RDC.BoundStateParams(52.0, 0.0, 1.25, 0.65, 1.25, 1, 2, 4, 12.0, 32, 64, 0, 2)

        dwba_1a = RDC.compute_dwba_cross_section(0.5 + 0.0im, 3, 5, opt_d, opt_p, bind_1n; grade=1)
        dwba_1b = RDC.compute_dwba_cross_section(1.0 + 0.0im, 3, 5, opt_d, opt_p, bind_1n; grade=1)
        @test dwba_1a isa RDC.DWBAReactionResult
        @test all(>=(0.0), dwba_1a.dsigma_domega_mb_sr)
        @test dwba_1a.sigma_integrated_mb > 0.0
        @test dwba_1a.scaling_residual < 1e-11
        @test maximum(abs, dwba_1b.dsigma_domega_mb_sr .- 4.0 .* dwba_1a.dsigma_domega_mb_sr) < 1e-10

        # Adapter Shape 1: FiveGradedBohrMottelson scalar NamedTuple
        nt_p1 = (amplitude=0.75, S_factor=0.5625)
        nt_p2 = (amplitude=0.45, S_2n=0.2025)
        res_s1 = RDC.compute_dwba_cross_section(nt_p1, 3, 5, opt_d, opt_p, bind_1n)
        res_s2 = RDC.compute_dwba_cross_section(nt_p2, 2, 4, opt_d, opt_p, bind_2n)
        @test res_s1.grade == 1 && all(>=(0.0), res_s1.dsigma_domega_mb_sr) && res_s1.scaling_residual < 1e-11
        @test res_s2.grade == 2 && all(>=(0.0), res_s2.dsigma_domega_mb_sr) && res_s2.scaling_residual < 1e-11

        # Adapter Shape 2: FiveGradedBMTransfer vector/matrix NamedTuples
        nt_vec = (amps=[0.5, 0.25], S_fac=[0.25, 0.0625], G_str=[1.0, 0.5])
        nt_mat = (amps=[0.3 0.6; 0.1 0.2], S_fac=[0.09 0.36; 0.01 0.04])
        res_v = RDC.compute_dwba_cross_section(nt_vec, 1, 3, 5, opt_d, opt_p, bind_1n; grade=1)
        res_m = RDC.compute_dwba_cross_section(nt_mat, (1, 2), 3, 5, opt_d, opt_p, bind_1n; grade=1)
        @test all(>=(0.0), res_v.dsigma_domega_mb_sr) && res_v.scaling_residual < 1e-11
        @test all(>=(0.0), res_m.dsigma_domega_mb_sr) && res_m.scaling_residual < 1e-11
        @test isapprox(res_v.dsigma_domega_mb_sr, dwba_1a.dsigma_domega_mb_sr; atol=1e-11)

        # Adapter Shape 3: MatrixTripotentFrame grade-1 / grade-2 operator block
        Pp = zeros(Float64, 4, 4); Pp[4, 4] = 1.0
        P0 = zeros(Float64, 4, 4); P0[2:3, 2:3] .= Matrix{Float64}(I, 2, 2)
        Pm = zeros(Float64, 4, 4); Pm[1, 1] = 1.0
        X_op = [0.0 0.2 0.3 0.0; 0.4 0.0 0.0 0.5; 0.6 0.0 0.0 0.7; 0.45 0.5 0.7 0.0]
        blk_p1 = Pp * X_op * P0 + P0 * X_op * Pm
        blk_p2 = Pp * X_op * Pm
        res_f1 = RDC.compute_dwba_cross_section_from_frame(blk_p1, 4, 2, 3, 5, opt_d, opt_p, bind_1n; grade=1)
        res_f2 = RDC.compute_dwba_cross_section_from_frame(blk_p2, 4, 1, 2, 4, opt_d, opt_p, bind_2n; grade=2)
        @test all(>=(0.0), res_f1.dsigma_domega_mb_sr) && res_f1.scaling_residual < 1e-11
        @test all(>=(0.0), res_f2.dsigma_domega_mb_sr) && res_f2.scaling_residual < 1e-11
        @test isapprox(res_f2.dsigma_domega_mb_sr, res_s2.dsigma_domega_mb_sr; atol=1e-11)

        # 3. Chiral N2LO 2-body currents & g_nu^NN contact counterterm for 0nubb
        cparams = RDC.Chiral0nubbParams(1.27, 1.0, -3.4, 3.4, -0.2, 0.11, 0.85, 500.0, 9.0)
        q0 = RDC.chiral_2b_axial_form_factor(0.0, cparams)
        q200 = RDC.chiral_2b_axial_form_factor(200.0, cparams)
        @test isfinite(q0) && isfinite(q200)

        r_grid = collect(range(0.05, 10.0; length=100))
        wq = fill(r_grid[2] - r_grid[1], length(r_grid))
        rho_n_tr = exp.(-(r_grid ./ 4.2).^2) .* (r_grid .^ 2)
        rho_p_tr = 0.9 .* exp.(-(r_grid ./ 4.1).^2) .* (r_grid .^ 2)
        rho_n_tr ./= sum(wq .* rho_n_tr)
        rho_p_tr ./= sum(wq .* rho_p_tr)

        res_0nu = RDC.compute_0nubb_chiral_2b_and_contact(
            r_grid, wq, rho_n_tr, rho_p_tr, 6.0, cparams;
            A_mass=76, Lambda_sweep=[450.0, 500.0, 600.0]
        )
        @test res_0nu isa RDC.Chiral0nubbResult
        @test 0.0 < res_0nu.quenching_ratio_2b < 1.0
        @test abs(res_0nu.M0nu_cont) > 0.0
        @test haskey(res_0nu.rg_variation_by_Lambda, 450.0)
        @test haskey(res_0nu.rg_variation_by_Lambda, 500.0)
        @test haskey(res_0nu.rg_variation_by_Lambda, 600.0)
        # RG variation check across Lambda in {450, 500, 600}
        vals_rg = [res_0nu.rg_variation_by_Lambda[L] for L in (450.0, 500.0, 600.0)]
        @test all(isfinite, vals_rg)
        @test maximum(vals_rg) > minimum(vals_rg)
    end

    # -------------------------------------------------------------------------
    # R6: ExportAndCLI (input.toml, end-to-end CLI, RIPL-3 & ENSDF exports)
    # -------------------------------------------------------------------------
    @testset "R6: ExportAndCLI (TOML Parser, End-to-End CLI, RIPL-3 & ENSDF)" begin
        demo_toml = joinpath(ROOT_DIR, "examples", "ge64_v2_demo.toml")
        @test isfile(demo_toml)

        cfg = ECLI.parse_v2_input(demo_toml)
        @test cfg isa Dict{String,Any}
        for sec in ("nucleus", "functional", "collective_5dch", "berggren", "reaction_dwba", "double_beta", "export")
            @test haskey(cfg, sec)
        end

        mktempdir() do tmpdir
            # Rewrite output_dir into tmpdir so test leaves workspace clean
            cfg_tmp = deepcopy(cfg)
            cfg_tmp["export"]["output_dir"] = tmpdir
            tmp_toml = joinpath(tmpdir, "ge64_v2_test.toml")
            open(tmp_toml, "w") do io
                TOML.print(io, cfg_tmp)
            end

            cli_res = ECLI.run_v2_cli(tmp_toml)
            @test cli_res isa NamedTuple
            for k in (:config, :rmf, :rmf_3d, :time_odd, :pn_4n, :collective_5dch, :amp_gcm, :berggren, :dwba, :double_beta, :exported_files)
                @test haskey(cli_res, k)
            end
            @test cli_res.rmf_3d !== nothing
            @test cli_res.rmf_3d.functional == :DDPC1
            @test cli_res.rmf_3d.helmholtz_meson_solves == 0
            @test cli_res.rmf_3d.converged
            @test cli_res.collective_5dch isa C5D.Collective5DCHResult
            @test cli_res.collective_5dch.min_D_vib > 0.0
            @test cli_res.collective_5dch.min_J_kappa > 0.0
            @test !isempty(cli_res.collective_5dch.energies_by_spin[0])
            @test !isempty(cli_res.collective_5dch.energies_by_spin[2])
            @test cli_res.amp_gcm !== nothing
            @test cli_res.amp_gcm.overlap_method == :bogoliubov_pfaffian
            @test haskey(cli_res.amp_gcm.E_yrast, 0) && isfinite(cli_res.amp_gcm.E_yrast[0])

            # Direct N=4 Bogoliubov AMPGCM kernel check on a (2, 2, 2) Euler grid
            orbits4 = [(n=1, l=1, j2=3, tz=-1)]
            morbs4 = [(orbit=1, j2=3, m2=m2, tz=-1) for m2 in -3:2:3]
            V4 = zeros(Float64, 4, 4, 4, 4)
            for i in 1:4, j in 1:4
                if morbs4[i].m2 == -morbs4[j].m2 && morbs4[i].m2 > 0
                    si = isodd((morbs4[i].j2 - morbs4[i].m2) ÷ 2) ? -1.0 : 1.0
                    for k in 1:4, l in 1:4
                        if morbs4[k].m2 == -morbs4[l].m2 && morbs4[k].m2 > 0
                            sk = isodd((morbs4[k].j2 - morbs4[k].m2) ÷ 2) ? -1.0 : 1.0
                            V4[i, j, k, l] = -0.35 * si * sk; V4[i, j, l, k] = 0.35 * si * sk
                            V4[j, i, l, k] = -0.35 * si * sk; V4[j, i, k, l] = 0.35 * si * sk
                        end
                    end
                end
            end
            data4 = (orbits=orbits4, morbs=morbs4, spe=fill(-1.5, 4), V=V4)
            amp_mod = ECLI.AMPGCM3D
            Jops4 = amp_mod.build_J_operators(data4)
            Pi4 = amp_mod.build_parity_operator(data4)
            H4 = amp_mod.build_sparse_H(data4)
            bog4 = amp_mod.bogoliubov_states_from_rhb(nothing, nothing, data4, 30, 30; beta_list=[0.1, 0.25])
            egrid4 = amp_mod.build_euler_grid(data4, Jops4; n_alpha=2, n_beta=2, n_gamma=2)
            kern4 = amp_mod.compute_amp_gcm_kernels(bog4, H4, Pi4, egrid4, [0, 2]; parity=1)
            @test haskey(kern4.Nmat, 0) && haskey(kern4.Hmat, 0)
            @test norm(kern4.Nmat[0] - kern4.Nmat[0]') < 1e-12
            @test norm(kern4.Hmat[0] - kern4.Hmat[0]') < 1e-11
            @test real(tr(kern4.Nmat[0])) > 0.0
            @test !isempty(cli_res.exported_files)
            for f in cli_res.exported_files
                @test isfile(f)
            end

            # Validate exported RIPL-3, ENSDF 80-col cards, and ENSDF CSV produced by run_v2_cli
            @test isdefined(ECLI, :export_ripl3_levels)
            @test isdefined(ECLI, :export_ensdf_cards)
            @test isdefined(ECLI, :export_ensdf_csv)

            ripl_files  = filter(f -> occursin("ripl", lowercase(basename(f))), cli_res.exported_files)
            ensdf_files = filter(f -> occursin("ensdf", lowercase(basename(f))) && !endswith(lowercase(f), ".csv"), cli_res.exported_files)
            csv_files   = filter(f -> endswith(lowercase(f), ".csv"), cli_res.exported_files)

            @test !isempty(ripl_files)
            @test !isempty(ensdf_files)
            @test !isempty(csv_files)

            for rf in ripl_files
                v_ripl = ECLI.validate_ripl3_file(rf)
                @test v_ripl.ok
                @test v_ripl.n_levels > 0
                @test v_ripl.n_gammas > 0
                @test isempty(v_ripl.errors)
            end

            for ef in ensdf_files
                v_ensdf = ECLI.validate_ensdf_cards(ef)
                @test v_ensdf.ok
                @test v_ensdf.max_line_len <= 80
                @test v_ensdf.n_cards > 0
                @test isempty(v_ensdf.errors)
            end

            for cf in csv_files
                csv_lines = readlines(cf)
                @test length(csv_lines) >= 2
                header = csv_lines[1]
                for col in ("z", "n", "symbol", "start_level_idx", "end_level_idx", "energy", "multipolarity", "b_e2")
                    @test occursin(col, header)
                end
            end
        end
    end

end
