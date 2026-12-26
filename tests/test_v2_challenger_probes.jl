#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_v2_challenger_probes.jl
==================================
Independent Gate 2 empirical boundary, reference-differential, real-caller
integration, and stress regression probes across R1-R6 for `src/v2/`.

Run:
  JULIA_LOAD_PATH="@:@stdlib" julia --startup-file=no /home/goutev/ge64-model/tests/test_v2_challenger_probes.jl
=#

using Test
using LinearAlgebra
using Random
using TOML

const ROOT_DIR = dirname(@__DIR__)
const V2_DIR = joinpath(ROOT_DIR, "src", "v2")

include(joinpath(V2_DIR, "InfoGeometryV2.jl"))
using .InfoGeometryV2

const DDRMF = InfoGeometryV2.DensityDependentRMF
const TOB   = InfoGeometryV2.TimeOddBlockingPnRHB
const C5D   = InfoGeometryV2.Collective5DCH
const BGB   = InfoGeometryV2.BerggrenGamowBasis
const RDC   = InfoGeometryV2.ReactionDWBACurrents
const ECLI  = InfoGeometryV2.ExportAndCLI

const _TRHB = ECLI.TriaxialNL3RHB
const _EMT  = ECLI.EMTransitions
const _SRIM = @isdefined(NuclearV2) ? NuclearV2.SRIMTables : (include(joinpath(ROOT_DIR, "src", "Reactions", "SRIMTables.jl")); SRIMTables)
const _DT   = @isdefined(NuclearV2) ? NuclearV2.DopplerTomography : (include(joinpath(ROOT_DIR, "src", "Reactions", "DopplerTomography.jl")); DopplerTomography)

# Include real Track 1 callers for R5 integration probes
include(joinpath(ROOT_DIR, "scripts", "experiments", "feshbach_tripotent_unified_gb10.jl"))
const FTU   = FeshbachTripotentUnified
const FGBM  = FTU.FiveGradedBohrMottelson
const FGBMT = FTU.FiveGradedBMTransfer

@testset "Gate 2 Challenger Empirical Probes (R1-R6)" begin

    # -------------------------------------------------------------------------
    # R1: Differential EOS, Sigma_R Consistency, Spherical Particle Number, NO2B
    # -------------------------------------------------------------------------
    @testset "R1 Differential, Sigma_R & NO2B Conservation" begin
        dr = 1e-6
        for (label, p) in [("DD-PC1", DDRMF.ddpc1_default()), ("DD-ME2", DDRMF.ddme2_default())]
            for rho in (0.05, 0.10, 0.152, 0.22, 0.30)
                for delta in (0.0, 0.15, 0.30, 0.50, 0.90, 1.0)
                    pt = DDRMF.nm_eos(p, rho; delta=delta)
                    ep = DDRMF.nm_eos(p, rho + dr; delta=delta).energy_per_nucleon
                    em = DDRMF.nm_eos(p, rho - dr; delta=delta).energy_per_nucleon
                    P_fd = rho^2 * (ep - em) / (2.0 * dr)
                    @test abs(pt.pressure - P_fd) / max(1.0, abs(pt.pressure)) < 1e-6
                    @test abs((pt.mu_hvh - pt.energy_per_nucleon) - pt.pressure / pt.rho_v) < 1e-11
                end
            end
        end

        # DD-ME2 rearrangement_sigma_r default equilibrium fields vs explicit (sigma, omega, rho03)
        p_me2 = DDRMF.ddme2_default()
        pt_me2 = DDRMF.nm_eos(p_me2, 0.152; delta=0.25)
        c_me2 = DDRMF.dd_couplings_and_derivs(p_me2, 0.152)
        ms_fm = p_me2.m_sig / DDRMF.HBC
        mo_fm = p_me2.m_ome / DDRMF.HBC
        mr_fm = p_me2.m_rho / DDRMF.HBC
        rho_tv = 0.25 * 0.152
        sig_eq = (c_me2.g_sig / ms_fm^2) * pt_me2.rho_s
        ome_eq = (c_me2.g_ome / mo_fm^2) * 0.152
        rho03_eq = (c_me2.g_rho / mr_fm^2) * rho_tv
        sr_auto = DDRMF.rearrangement_sigma_r(p_me2, 0.152, pt_me2.rho_s, rho_tv)
        sr_expl = DDRMF.rearrangement_sigma_r(p_me2, 0.152, pt_me2.rho_s, rho_tv, sig_eq, ome_eq, rho03_eq)
        @test isapprox(sr_auto, sr_expl; atol=1e-13)
        @test isapprox(sr_auto, pt_me2.sigma_R; atol=1e-13)

        # Spherical DD-RMF baryon number conservation sum(wq .* rho_v) == Z + N
        for (Z, N, func) in ((20, 20, :DDME2), (32, 44, :DDME2))
            res = DDRMF.solve_spherical_dd_rmf(Z, N; functional=func, N_ho=10, pairing=:TMR, max_iter=150, tol=1e-7)
            @test res.converged
            @test isapprox(sum(res.wq .* res.rho_v), Float64(Z + N); atol=1e-7)
        end

        # NO2B 3N monopole contraction symmetry, zero-core limit, c_D linearity, constant centroid
        orbs = [
            (n=0, l=3, j2=7, tz=-1),
            (n=1, l=1, j2=3, tz=-1),
            (n=0, l=3, j2=5, tz=1),
            (n=1, l=1, j2=1, tz=1),
        ]
        s0 = DDRMF.compute_no2b_monopole_shifts(orbs, [0.0, 0.0, 0.0, 0.0])
        @test maximum(abs, s0.delta_spe) == 0.0
        @test maximum(abs, s0.delta_V_mono) == 0.0

        s_a = DDRMF.compute_no2b_monopole_shifts(orbs, [1.0, 0.5, 1.0, 0.0]; c_D=0.0, c_E=0.0)
        s_b = DDRMF.compute_no2b_monopole_shifts(orbs, [1.0, 0.5, 1.0, 0.0]; c_D=1.0, c_E=0.0)
        s_c = DDRMF.compute_no2b_monopole_shifts(orbs, [1.0, 0.5, 1.0, 0.0]; c_D=2.0, c_E=0.0)
        @test norm((s_c.delta_V_mono - s_a.delta_V_mono) - 2.0 * (s_b.delta_V_mono - s_a.delta_V_mono)) < 1e-13
        @test norm(s_b.delta_V_mono - transpose(s_b.delta_V_mono)) < 1e-13
        @test isapprox(DDRMF.monopole_centroid(Dict(1 => -0.75, 2 => -0.75, 3 => -0.75, 4 => -0.75), 2.5, 1.5), -0.75; atol=1e-13)
    end

    # -------------------------------------------------------------------------
    # R2: Odd-Odd Blocking & 4N x 4N Random Hermitian Mixing
    # -------------------------------------------------------------------------
    @testset "R2 Odd-Odd Blocking & 4N Random Hermitian Invariants" begin
        M = 6
        h_sp = diagm(0 => ComplexF64[-3.0, -3.0, -1.0, -1.0, 1.5, 1.5])
        V_pair = -0.9 * ones(ComplexF64, M, M)

        # Two separate odd sectors (e.g. odd-Z, odd-N)
        res_p = TOB.solve_blocked_odd_hfb(h_sp, V_pair, 3)
        res_n = TOB.solve_blocked_odd_hfb(h_sp, V_pair, 3)
        @test isapprox(res_p.occ_number, 3.0; atol=1e-6)
        @test isapprox(res_n.occ_number, 3.0; atol=1e-6)
        @test res_p.idempotency_err < 1e-12
        @test res_n.idempotency_err < 1e-12

        # Direct 2-index odd-odd projector blocking
        H2 = [h_sp zeros(ComplexF64, M, M); zeros(ComplexF64, M, M) -conj.(h_sp)]
        F2 = eigen(Hermitian(H2))
        U0 = F2.vectors[1:M, (M + 1):(2 * M)]
        V0 = F2.vectors[(M + 1):(2 * M), (M + 1):(2 * M)]
        R_oo = TOB.build_blocked_nambu_projector(U0, V0, [2, 4])
        @test norm(R_oo^2 - R_oo) < 1e-12
        @test norm(R_oo' - R_oo) < 1e-12
        @test isapprox(real(tr(R_oo)), Float64(M); atol=1e-12)

        # Random Hermitian h_p, h_n, h_pn + coexisting Delta_pn^{T=1} + Delta_pn^{T=0}
        rng = MersenneTwister(2026)
        N_pn = 6
        Ar = randn(rng, ComplexF64, N_pn, N_pn); hp_r = 0.5 * (Ar + Ar')
        Br = randn(rng, ComplexF64, N_pn, N_pn); hn_r = 0.5 * (Br + Br')
        hpn_r = 0.4 * randn(rng, ComplexF64, N_pn, N_pn)
        D1 = randn(rng, ComplexF64, N_pn, N_pn); D1 = D1 - transpose(D1)
        D2 = randn(rng, ComplexF64, N_pn, N_pn); D2 = D2 - transpose(D2)
        Dpn1 = randn(rng, ComplexF64, N_pn, N_pn); Dpn1 = Dpn1 - transpose(Dpn1)
        Dpn0 = randn(rng, ComplexF64, N_pn, N_pn); Dpn0 = Dpn0 + transpose(Dpn0)

        H4N_r = TOB.build_pn_4n_hfb_hamiltonian(hp_r, hn_r, hpn_r, D1, D2, Dpn1, Dpn0, -0.3, -0.5)
        F4r = eigen(Hermitian(0.5 * (H4N_r + H4N_r')))
        W_occ = F4r.vectors[:, 1:(2 * N_pn)]
        R4r = W_occ * W_occ'
        sym_r = TOB.pn_nambu_symmetries_check(H4N_r, R4r)
        @test sym_r.hermitian_err < 1e-13
        @test sym_r.charge_conj_err < 1e-13
        @test sym_r.idempotency_err < 1e-12
        @test sym_r.rank_2N_err < 1e-12
        @test sym_r.spectrum_pair_err < 1e-12

        # Self-consistent 4N solver with nonzero h_pn and coexisting T=1 + T=0 pairing
        hp_d = diagm(0 => ComplexF64[-2.0, -2.0, 0.5, 0.5])
        hn_d = diagm(0 => ComplexF64[-2.2, -2.2, 0.4, 0.4])
        hpn_d = ComplexF64[0.2 0 0.1 0; 0 0.2 0 0.1; 0.1 0 -0.15 0; 0 0.1 0 -0.15]
        V1 = -1.2 * Matrix{ComplexF64}(I, 4, 4)
        V0 = -1.5 * Matrix{ComplexF64}(I, 4, 4)
        res_coex = TOB.solve_pn_4n_hfb(hp_d, hn_d, V1, V0, 3, 1; g_T1=1.5, g_T0=1.8, h_pn=hpn_d, max_iter=300, tol=1e-8)
        @test res_coex.converged
        # N - Z = 2 (Z=3, N=1): mismatched proton/neutron Fermi surfaces block T=0 pn pairing
        # (no pn pair can form between non-overlapping Fermi seas), while T=1 pairing survives.
        @test abs(res_coex.E_pair_T1) > 1e-3
        @test abs(res_coex.E_pair_T0) < 1e-10
        # N = Z (Z=N=2): T=0 pn pairing condenses above its critical strength and lowers the
        # energy variationally relative to the no-T0 solution; below threshold it is absent.
        res_nz_on  = TOB.solve_pn_4n_hfb(hp_d, hn_d, V1, V0, 2, 2; g_T1=1.5, g_T0=1.8, max_iter=600, tol=1e-10)
        res_nz_off = TOB.solve_pn_4n_hfb(hp_d, hn_d, V1, V0, 2, 2; g_T1=1.5, g_T0=0.0, max_iter=600, tol=1e-10)
        res_nz_sub = TOB.solve_pn_4n_hfb(hp_d, hn_d, V1, V0, 2, 2; g_T1=1.5, g_T0=0.3, max_iter=600, tol=1e-10)
        @test res_nz_on.converged && res_nz_off.converged && res_nz_sub.converged
        @test abs(res_nz_on.E_pair_T0) > 1e-3
        @test res_nz_on.E_hfb < res_nz_off.E_hfb - 1e-6
        @test abs(res_nz_sub.E_pair_T0) < 1e-10
        @test isapprox(real(tr(res_coex.R_4N[1:4, 1:4])), 3.0; atol=1e-7)
        @test isapprox(real(tr(res_coex.R_4N[5:8, 5:8])), 1.0; atol=1e-7)
        sym_c = TOB.pn_nambu_symmetries_check(res_coex.H_4N, res_coex.R_4N)
        @test sym_c.hermitian_err < 1e-13
        @test sym_c.charge_conj_err < 1e-13
        @test sym_c.idempotency_err < 1e-12
        @test sym_c.spectrum_pair_err < 1e-12
    end

    # -------------------------------------------------------------------------
    # R3: 5DCH Metric Boundary Limits, Scale-Invariance, Convergence & Detailed Balance
    # -------------------------------------------------------------------------
    @testset "R3 5DCH Boundary Limits, Scale-Invariance & Detailed Balance" begin
        rng = MersenneTwister(42)
        n_qp = 6
        E_qp = [1.2, 1.5, 2.1, 2.6, 3.2, 3.8]
        U = Matrix{Float64}(I, n_qp, n_qp) .* 0.75
        V = Matrix{Float64}(I, n_qp, n_qp) .* sqrt(1.0 - 0.75^2)
        Q20 = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        Q22 = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        J1  = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        J2  = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix
        J3  = Symmetric(randn(rng, n_qp, n_qp)) |> Matrix

        pt1 = C5D.inglis_belyaev_inertias(E_qp, U, V, Q20, Q22, J1, J2, J3, 0.25, 25.0; Q0_scale=1.0)
        c_q = 3.7
        pt_q = C5D.inglis_belyaev_inertias(E_qp, U, V, c_q .* Q20, c_q .* Q22, J1, J2, J3, 0.25, 25.0; Q0_scale=c_q)
        @test isapprox(pt1.B_bb, pt_q.B_bb; atol=1e-12)
        @test isapprox(pt1.B_bg, pt_q.B_bg; atol=1e-12)
        @test isapprox(pt1.B_gg, pt_q.B_gg; atol=1e-12)

        c_e = 2.5
        pt_e = C5D.inglis_belyaev_inertias(c_e .* E_qp, U, V, Q20, Q22, J1, J2, J3, 0.25, 25.0; Q0_scale=1.0)
        @test isapprox(c_e * pt_e.B_bb, pt1.B_bb; atol=1e-11)
        @test isapprox(c_e * pt_e.J1, pt1.J1; atol=1e-11)

        # Prolate (gamma -> 0+) and oblate (gamma -> 60-) limits + endpoint grid [0, 60]
        nil = C5D._build_nilsson_fpg_operators(64)
        pt_pro = C5D._solve_nilsson_bcs_point(nil, 64, 0.25, 0.001)
        pt_obl = C5D._solve_nilsson_bcs_point(nil, 64, 0.25, 59.999)
        @test pt_pro.D_vib > 0.0 && isapprox(pt_pro.J1, pt_pro.J2; rtol=1e-3) && pt_pro.J3 < 1e-6
        @test pt_obl.D_vib > 0.0 && isapprox(pt_obl.J1, pt_obl.J3; rtol=1e-3) && pt_obl.J2 < 1e-6

        b_end = collect(range(0.01, 0.45; length=6))
        g_end = collect(range(0.0, 60.0; length=7))
        s_end = C5D.build_default_5dch_surface(64, b_end, g_end)
        r_end = C5D.solve_5dch_2d(s_end, [0, 2, 4]; A_mass=64, n_states=2)
        @test r_end.kinetic_psd_min_eig >= -1e-11
        @test r_end.energies_by_spin[2][1] > 0.0

        # Coarse vs fine (beta2, gamma) convergence + exact detailed balance
        s_c = C5D.build_default_5dch_surface(64, range(0.05, 0.50; length=8), range(5.0, 55.0; length=7))
        r_c = C5D.solve_5dch_2d(s_c, [0, 2, 4]; A_mass=64, n_states=2)
        s_f = C5D.build_default_5dch_surface(64, range(0.05, 0.50; length=14), range(5.0, 55.0; length=13))
        r_f = C5D.solve_5dch_2d(s_f, [0, 2, 4]; A_mass=64, n_states=2)

        @test abs(r_c.energies_by_spin[2][1] - r_f.energies_by_spin[2][1]) / r_f.energies_by_spin[2][1] < 0.02
        @test abs(r_c.be2_2p_to_0p_Wu - r_f.be2_2p_to_0p_Wu) / r_f.be2_2p_to_0p_Wu < 0.06

        be2_2to0 = C5D.compute_5dch_be2(r_f, s_f, 2, 1, 0, 1; A_mass=64)
        be2_0to2 = C5D.compute_5dch_be2(r_f, s_f, 0, 1, 2, 1; A_mass=64)
        @test isapprox(be2_0to2.BE2_Wu, 5.0 * be2_2to0.BE2_Wu; rtol=1e-12)
    end

    # -------------------------------------------------------------------------
    # R4: Broad Gamow Pole & Coulomb Resonance ECS + R_max Independence
    # -------------------------------------------------------------------------
    @testset "R4 Berggren Broad Gamow & Coulomb ECS/R_max Independence" begin
        ws_broad = BGB.WoodsSaxonParams(34.0, 7.0, 4.3, 0.65, 939.0 * 64 / 65, 32, 0, 3, 5)
        pl = BGB.find_bound_and_gamow_poles(ws_broad; k_re_range=(0.1, 1.0), k_im_min=-0.25, R_max=14.0)
        @test !isempty(pl.gamow_ks)
        kr = pl.gamow_ks[1]
        @test 0.08 < abs(angle(kr)) < 0.35

        verts = ComplexF64[0.0 + 0.0im, 0.10 - 0.16im, 0.75 - 0.16im, 0.90 + 0.0im, 2.8 + 0.0im]
        energies = ComplexF64[]
        for (th, Rm) in ((0.35, 14.0), (0.55, 14.0), (0.35, 16.0), (0.55, 16.0))
            c = BGB.build_berggren_contour(verts; n_per_seg=12, theta_ecs=th, R_max=Rm)
            b = BGB.build_berggren_basis(ws_broad, c; include_gamow=true, n_r=200)
            @test !isempty(b.gamow_states)
            @test b.biortho_err < 1e-11
            V_pert = -0.8 .* exp.(-(b.all_states[1].r_grid ./ 3.5).^2)
            d = BGB.diagonalize_berggren_hamiltonian(b, V_pert)
            E_g = b.gamow_states[1].energy
            e_m = d.evals[argmin(abs.(d.evals .- E_g))]
            push!(energies, e_m)
        end
        # theta_ecs independence at fixed R_max
        @test abs(energies[1] - energies[2]) < 1e-6
        @test abs(energies[3] - energies[4]) < 1e-6
        # R_max independence between 14 fm and 16 fm
        @test abs(energies[1] - energies[3]) < 1e-4

        # Proton Coulomb resonance (Z_core=20, Z_p=1)
        ws_coul = BGB.WoodsSaxonParams(50.0, 6.0, 3.8, 0.65, 938.27 * 40 / 41, 20, 1, 3, 7)
        pl_c = BGB.find_bound_and_gamow_poles(ws_coul; k_re_range=(0.05, 1.5), k_im_min=-0.35, R_max=14.0)
        @test !isempty(pl_c.gamow_ks)
        kr_c = pl_c.gamow_ks[1]
        verts_c = ComplexF64[0.0 + 0.0im, 0.1 - 0.15im, max(real(kr_c) + 0.2, 0.6) - 0.15im, max(real(kr_c) + 0.35, 0.8) + 0.0im, 3.0 + 0.0im]
        c_c = BGB.build_berggren_contour(verts_c; n_per_seg=12, theta_ecs=0.45, R_max=14.0)
        b_c = BGB.build_berggren_basis(ws_coul, c_c; include_gamow=true, n_r=180)
        @test length(b_c.gamow_states) >= 1
        @test b_c.biortho_err < 1e-11
        comp_c = BGB.verify_berggren_completeness(b_c, r -> (r^(ws_coul.l + 1)) * exp(-0.18 * r^2) + 0.0im)
        @test comp_c.completeness_err < 5e-3
    end

    # -------------------------------------------------------------------------
    # R5: Real Caller Integration (FeshbachTripotentUnified + FiveGradedBM) & 0nubb
    # -------------------------------------------------------------------------
    @testset "R5 Real Caller Integration & 0nubb Sensitivity" begin
        opt_d = RDC.koning_delaroche_potential(32, 64, 15.0; projectile=:d)
        opt_p = RDC.koning_delaroche_potential(32, 64, 13.0; projectile=:p)
        opt_t = RDC.koning_delaroche_potential(32, 64, 15.0; projectile=:t)
        bind_1n = RDC.BoundStateParams(50.0, 6.0, 1.25, 0.65, 1.25, 0, 4, 9, 6.5, 32, 64, 0, 1)
        bind_2n = RDC.BoundStateParams(52.0, 0.0, 1.25, 0.65, 1.25, 1, 0, 0, 12.0, 32, 64, 0, 2)

        # 1. Real MatrixTripotentFrame -> gradeP1 / gradeP2 -> compute_dwba_cross_section_from_frame
        F_tri = FTU.make_tripotent_frame(2, 3, 2)
        rng = MersenneTwister(77)
        X_mat = randn(rng, 7, 7)
        P1_blk = FTU.gradeP1(F_tri, X_mat)
        P2_blk = FTU.gradeP2(F_tri, X_mat)
        dwba_fr1 = RDC.compute_dwba_cross_section_from_frame(P1_blk, 6, 3, 4, 9, opt_d, opt_p, bind_1n; grade=1)
        dwba_fr2 = RDC.compute_dwba_cross_section_from_frame(P2_blk, 6, 1, 0, 0, opt_t, opt_p, bind_2n; grade=2, L_pair=0, J_pair=0)
        @test dwba_fr1.sigma_integrated_mb > 0.0 && dwba_fr1.scaling_residual < 1e-11
        @test dwba_fr2.sigma_integrated_mb > 0.0 && dwba_fr2.scaling_residual < 1e-11

        # 2. Real FiveGradedBohrMottelson -> compute_dwba_cross_section
        p_bm = FGBM.CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 54.0, 0.45, 3.5)
        s0_c = FGBM.solve_grade_m2_core(0, p_bm)
        s92_o = FGBM.solve_grade_pm1_oddA(4.5, -1, p_bm)
        s0_oo = FGBM.solve_grade_0_oddodd(0, p_bm)
        tr_bm1 = FGBM.transfer_gradeP1_core_to_oddA(s0_c, 1, s92_o, 1)
        tr_bm2 = FGBM.transfer_gradeP2_core_to_pair(s0_c, 1, s0_oo, 1, 0)
        dwba_bm1 = RDC.compute_dwba_cross_section(tr_bm1, 4, 9, opt_d, opt_p, bind_1n)
        dwba_bm2 = RDC.compute_dwba_cross_section(tr_bm2, 0, 0, opt_t, opt_p, bind_2n)
        @test dwba_bm1.grade == 1 && dwba_bm1.sigma_integrated_mb > 0.0 && dwba_bm1.scaling_residual < 1e-11
        @test dwba_bm2.grade == 2 && dwba_bm2.sigma_integrated_mb > 0.0 && dwba_bm2.scaling_residual < 1e-11

        # 3. Real FiveGradedBMTransfer -> compute_dwba_cross_section
        p_bmt = FGBMT.CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)
        st0 = FGBMT.solve_grade_m2_core(0, p_bmt)
        st92 = FGBMT.solve_grade_pm1_oddA(4.5, -1, p_bmt)
        st_ge66 = FGBMT.solve_grade_0_exact(0, p_bmt; channel=:pair_T1)
        tr_t1 = FGBMT.transfer_gradeP1_m2_to_m1(st0, 1, st92)
        tr_t1m = FGBMT.transfer_gradeP1_m1_to_0(st92, st_ge66)
        tr_t2 = FGBMT.transfer_gradeP2_direct(st0, 1, st_ge66, 0)
        dwba_t1 = RDC.compute_dwba_cross_section(tr_t1, 1, 4, 9, opt_d, opt_p, bind_1n; grade=1)
        dwba_t1m = RDC.compute_dwba_cross_section(tr_t1m, (1, 1), 4, 9, opt_d, opt_p, bind_1n; grade=1)
        dwba_t2 = RDC.compute_dwba_cross_section(tr_t2, 1, 0, 0, opt_t, opt_p, bind_2n; grade=2, L_pair=0, J_pair=0)
        @test dwba_t1.sigma_integrated_mb > 0.0 && dwba_t1.scaling_residual < 1e-11
        @test dwba_t1m.sigma_integrated_mb > 0.0 && dwba_t1m.scaling_residual < 1e-11
        @test dwba_t2.sigma_integrated_mb > 0.0 && dwba_t2.scaling_residual < 1e-11

        # 4. 0nubb g_nu^NN linearity and chiral quenching monotonicity with rho_eff
        r_g = collect(range(0.05, 10.0; length=100))
        wq_g = fill(r_g[2] - r_g[1], length(r_g))
        rn = exp.(-(r_g ./ 4.2).^2) .* (r_g .^ 2); rn ./= sum(wq_g .* rn)
        rp = 0.9 .* exp.(-(r_g ./ 4.1).^2) .* (r_g .^ 2); rp ./= sum(wq_g .* rp)
        m_g = [RDC.compute_0nubb_chiral_2b_and_contact(r_g, wq_g, rn, rp, 6.0, RDC.Chiral0nubbParams(1.27, 1.0, -3.4, 3.4, -0.2, 0.11, g, 500.0, 9.0)).M0nu_tot for g in (0.0, 0.5, 1.0)]
        @test isapprox(m_g[2] - m_g[1], m_g[3] - m_g[2]; atol=1e-11)
        @test abs(m_g[3] - m_g[1]) > 0.1

        q_r = [RDC.compute_0nubb_chiral_2b_and_contact(r_g, wq_g, rn, rp, 6.0, RDC.Chiral0nubbParams(1.27, 1.0, -3.4, 3.4, -0.2, rh, 0.85, 500.0, 9.0)).quenching_ratio_2b for rh in (0.02, 0.06, 0.11, 0.16)]
        @test issorted(q_r; rev=true)
        @test all(x -> 0.0 < x < 1.0, q_r)
    end

    # -------------------------------------------------------------------------
    # R6: CLI Robustness (76Ge DD-ME2, toggled sections, omitted [time_odd]) & Export Edge Cases
    # -------------------------------------------------------------------------
    @testset "R6 CLI Robustness & RIPL-3 / ENSDF Card Validation" begin
        mktempdir() do td
            toml_path = joinpath(td, "ge76_ddme2_toggled.toml")
            open(toml_path, "w") do io
                write(io, """
[nucleus]
Z = 32
N = 44
symbol = "Ge"

[functional]
name = "DDME2"
N_ho = 10
pairing = "BCS"
compute_no2b = false

[collective_5dch]
beta2_min = 0.05
beta2_max = 0.40
n_beta2 = 6
gamma_min_grid = 10.0
gamma_max_grid = 50.0
n_gamma = 5
spins = [0, 2, 4]
n_states = 2

[berggren]
V0_MeV = 46.0
n_per_seg = 8
n_r = 160

[reaction_dwba]
projectile_in = "d"
projectile_out = "p"
E_lab_MeV = 18.0
l_tr = 3
j2_tr = 5
grade = 1
amplitude = 0.65

[double_beta]
g_nu_NN = 1.1
Lambda_MeV = 500.0

[export]
output_dir = "$(escape_string(td))"
prefix = "ge76_test"
write_ripl3 = true
write_ensdf_cards = true
write_ensdf_csv = false
""")
            end
            res_cli = ECLI.run_v2_cli(toml_path)
            @test res_cli.rmf.converged
            @test res_cli.rmf.functional == :DDME2
            @test length(res_cli.exported_files) == 2
            for f in res_cli.exported_files
                @test isfile(f)
                if occursin("ripl", f)
                    vr = ECLI.validate_ripl3_file(f)
                    @test vr.ok && vr.n_levels == 6 && vr.n_gammas == 8 && isempty(vr.errors)
                elseif occursin("ensdf", f)
                    ve = ECLI.validate_ensdf_cards(f)
                    @test ve.ok && ve.max_line_len == 80 && ve.n_cards == 16 && isempty(ve.errors)
                end
            end

            # Also validate 1-char symbol (16O) and 3-digit mass (132Sn)
            lvs = [
                (idx=0, energy_MeV=0.0, J=0.0, parity=1, half_life_s=1e3),
                (idx=1, energy_MeV=1.25, J=2.0, parity=1, half_life_s=1e-12),
                (idx=2, energy_MeV=2.85, J=4.0, parity=1, half_life_s=1e-12),
            ]
            gms = [
                (start_level_idx=1, end_level_idx=0, energy_MeV=1.25, relative_intensity=100.0, multipolarity="E2"),
                (start_level_idx=2, end_level_idx=1, energy_MeV=1.60, relative_intensity=100.0, multipolarity="E2"),
            ]
            for (Z, A, sym) in ((8, 16, "O"), (50, 132, "Sn"))
                rp = ECLI.export_ripl3_levels(joinpath(td, "$(A)$(sym).ripl"), Z, A, sym, lvs, gms)
                ep = ECLI.export_ensdf_cards(joinpath(td, "$(A)$(sym).ens"), Z, A, sym, lvs, gms)
                @test ECLI.validate_ripl3_file(rp).ok
                ve = ECLI.validate_ensdf_cards(ep)
                @test ve.ok && ve.max_line_len == 80
            end
        end
    end

    # -------------------------------------------------------------------------
    # R2 / 3D DD-PC1 Zero-Helmholtz Probe & R3 DSAM Closed-Loop Fixture Probe
    # -------------------------------------------------------------------------
    @testset "R2 DD-PC1 3D Zero-Helmholtz Probe" begin
        grid16 = _TRHB.build_cartesian_octant_grid(16; N_1d=10)
        bos_pc = _TRHB.build_boson_helmholtz_3d(grid16; N_B=6, include_mesons=false)
        @test isempty(bos_pc.inv_sig) && isempty(bos_pc.inv_ome) && isempty(bos_pc.inv_rho)
        @test !isempty(bos_pc.K_B)

        res_3d = _TRHB.solve_triaxial_3d_ddpc1_tmr(
            "16O", 8, 8;
            N_sh=2, N_B=6, N_1d=10, include_uehling=false, max_iter=35, tol=1e-4,
        )
        @test res_3d.functional == :DDPC1
        @test res_3d.helmholtz_meson_solves == 0
        @test res_3d.converged
        @test isempty(res_3d.bos.inv_sig) && isempty(res_3d.bos.inv_ome) && isempty(res_3d.bos.inv_rho)
        @test !isempty(res_3d.bos.K_B)
        @test isapprox(res_3d.int_rp, 8.0; atol=1e-4)
        @test isapprox(res_3d.int_rn, 8.0; atol=1e-4)
        @test res_3d.E_tot < -100.0

        # Regression: constrained 3D DD-PC1 V_con energy must be variational (>= unconstrained)
        sol_unc = _TRHB.solve_triaxial_3d_ddpc1_tmr(
            "16O", 8, 8;
            N_sh=3, N_B=8, N_1d=12, include_uehling=false,
            beta_target=nothing, max_iter=100, tol=1e-4,
        )
        sol_con_conv = _TRHB.solve_triaxial_3d_ddpc1_tmr(
            "16O", 8, 8;
            N_sh=3, N_B=8, N_1d=12, include_uehling=false,
            beta_target=0.04, C2=0.002, max_iter=120, tol=1e-4,
        )
        sol_con_strong = _TRHB.solve_triaxial_3d_ddpc1_tmr(
            "16O", 8, 8;
            N_sh=3, N_B=8, N_1d=12, include_uehling=false,
            beta_target=0.15, C2=0.002, max_iter=80, tol=1e-4,
        )
        @test sol_unc.converged && sol_con_conv.converged
        @test sol_con_conv.E_tot >= sol_unc.E_tot - 1e-6
        @test sol_con_strong.E_tot >= sol_unc.E_tot - 1e-6
    end

    @testset "R2/R6 AMPGCM Hermiticity (64Ge DDPC1) & Odd-Z Guard" begin
        demo_toml = joinpath(ROOT_DIR, "examples", "ge64_v2_demo.toml")
        cfg_ge = ECLI.parse_v2_input(demo_toml)
        mktempdir() do td
            cfg_ge["export"]["output_dir"] = td
            cfg_ge["functional"]["N_sh_3d"] = 3
            cfg_ge["functional"]["N_B_3d"] = 8
            cfg_ge["functional"]["N_1d_3d"] = 12
            cfg_ge["functional"]["max_iter_3d"] = 40
            p_ge = joinpath(td, "ge64_herm.toml")
            open(p_ge, "w") do io; TOML.print(io, cfg_ge); end
            res_ge = ECLI.run_v2_cli(p_ge)
            @test res_ge.amp_gcm !== nothing
            @test res_ge.amp_gcm.skipped_odd_Z == false
            for J in res_ge.amp_gcm.J_list
                HJ = res_ge.amp_gcm.kernels.Hmat[J]
                @test norm(HJ - HJ') < 1e-11
            end

            # Odd-Z nucleus check (63Ga: Z=31, N=32) skips proton-only AMPGCM safely
            cfg_odd = deepcopy(cfg_ge)
            cfg_odd["nucleus"]["Z"] = 31
            cfg_odd["nucleus"]["N"] = 32
            cfg_odd["nucleus"]["A"] = 63
            cfg_odd["nucleus"]["symbol"] = "Ga"
            cfg_odd["functional"]["N_ho"] = 8
            cfg_odd["functional"]["triaxial_3d"] = false
            cfg_odd["functional"]["compute_no2b"] = false
            cfg_odd["collective_5dch"]["n_beta2"] = 4
            cfg_odd["collective_5dch"]["n_gamma"] = 4
            cfg_odd["berggren"]["n_per_seg"] = 6
            cfg_odd["berggren"]["n_r"] = 120
            p_odd = joinpath(td, "ga63_odd.toml")
            open(p_odd, "w") do io; TOML.print(io, cfg_odd); end
            res_odd = ECLI.run_v2_cli(p_odd)
            @test res_odd.amp_gcm !== nothing
            @test res_odd.amp_gcm.skipped_odd_Z == true
            @test isempty(res_odd.amp_gcm.J_list)
        end
    end

    @testset "R3 DSAM Closed-Loop Fixture Probe (64Ge Multi-Angle)" begin
        fixture_path = joinpath(ROOT_DIR, "test", "fixtures", "ge64_dsam_multiangle_fixture.dat")
        srim_dir = get(ENV, "SRIM_DATA_DIR", joinpath(ROOT_DIR, "data", "srim2013"))
        @test isfile(fixture_path)
        spec = _DT.load_multiangle_ascii_spectra(fixture_path)
        @test length(spec.det_angles_deg) == 5

        Z1, A1, A_int = 32, 64.0, 64
        E0_MeV = 49.0
        E_gamma_keV = 2068.0
        E_gamma_MeV = 1.0e-3 * E_gamma_keV
        b_e2 = _EMT.wu_to_be(2, A_int, 2.0)
        b_m1 = 0.001 * _EMT.weisskopf_M(1, A_int)
        partial_rates = [
            _EMT.rate_E(2, E_gamma_MeV, b_e2),
            _EMT.rate_M(1, E_gamma_MeV, b_m1),
        ]

        opt_in = RDC.koning_delaroche_potential(Z1, A_int, 16.0; projectile=:d)
        opt_out = RDC.koning_delaroche_potential(Z1, A_int, 14.0; projectile=:p)
        bind_p = RDC.BoundStateParams(50.0, 6.0, 1.25, 0.65, 1.25, 0, 3, 5, 6.5, Z1, A_int, 0, 1)
        dwba = RDC.compute_dwba_cross_section(0.72, 3, 5, opt_in, opt_out, bind_p; grade=1)

        layers = [
            _DT.TargetLayer(20, 40.0, 1.55, 0.5),
            _DT.TargetLayer(79, 196.97, 19.32, 20.0),
        ]
        stopping_fn = if isdir(srim_dir)
            ts = _SRIM.load_srim_tables(srim_dir)
            (E_MeV, lay::_DT.TargetLayer) -> (
                _SRIM.srim_electronic_stopping_mev_per_um(ts, E_MeV, Z1, A1, lay.Z2, lay.A2, lay.rho_g_cm3),
                _SRIM.srim_nuclear_stopping(ts, E_MeV, Z1, A1, lay.Z2, lay.A2, lay.rho_g_cm3),
                32.53 * lay.A2 * (E_MeV * 1000.0) / (Z1 * lay.Z2 * (A1 + lay.A2)),
            )
        else
            nothing
        end
        resp = _DT.DetectorResponseSpec(fwhm_keV=2.2, tail_frac=0.05, tail_slope_keV_inv=0.5)

        res_dwba = _DT.predict_dsam_theory_comparison(
            spec, Z1, A1, E0_MeV, layers, E_gamma_keV;
            partial_rates_s_inv=partial_rates,
            dwba_theta_deg=dwba.theta_deg,
            dwba_dsigma=dwba.dsigma_domega_mb_sr,
            stopping_fn=stopping_fn,
            response=resp,
            n_traj=1200,
            t_max_ps=4.0,
            dt_ps=0.02,
            rl_iter=40,
            rng=MersenneTwister(2026),
        )
        res_iso = _DT.predict_dsam_theory_comparison(
            spec, Z1, A1, E0_MeV, layers, E_gamma_keV;
            partial_rates_s_inv=partial_rates,
            a2=0.0,
            a4=0.0,
            stopping_fn=stopping_fn,
            response=resp,
            n_traj=1200,
            t_max_ps=4.0,
            dt_ps=0.02,
            rl_iter=40,
            rng=MersenneTwister(2026),
        )
        @test isfinite(res_dwba.tau_theory_ps) && res_dwba.tau_theory_ps > 0.0
        @test res_dwba.rel_tau_err < 0.05
        @test res_dwba.lineshape_l1_rel_err < 0.05
        @test res_dwba.chi2_theory < res_iso.chi2_theory
        @test all(isfinite, res_dwba.angle_centroids_obs_keV)
        @test all(isfinite, res_dwba.angle_centroids_theory_keV)

        # Zero-count column centroid guard (no NaN)
        counts_z = copy(spec.counts)
        counts_z[:, 3] .= 0.0
        spec_z = _DT.MultiAngleSpectrum(spec.E_edges_keV, spec.det_angles_deg, counts_z)
        res_z = _DT.predict_dsam_theory_comparison(
            spec_z, Z1, A1, E0_MeV, layers, E_gamma_keV;
            partial_rates_s_inv=partial_rates,
            a2=0.0, a4=0.0, response=resp,
            n_traj=100, t_max_ps=2.0, dt_ps=0.05, rl_iter=10,
        )
        @test all(isfinite, res_z.angle_centroids_obs_keV)
        @test res_z.angle_centroids_obs_keV[3] == E_gamma_keV
    end

end
