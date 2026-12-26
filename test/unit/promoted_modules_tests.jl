# SPDX-License-Identifier: Apache-2.0
# Unit tests for promoted NuclearV2 modules, R1 thin compatibility aliases,
# bounded R2 microscopic chain primitives, and bounded R3 DSAM closed-loop checks.
using Test
using LinearAlgebra
using Random
using NuclearV2

@testset "Promoted NuclearV2 modules" begin
    # 1. EMTransitions: exact Weisskopf, CG, Alaga, and EM rates
    @test abs(EMTransitions.clebsch_gordan(4, 0, 4, 0, 4, 0)^2 - 2.0 / 7.0) < 1e-14
    @test abs(EMTransitions.alaga_factor(2, 0, 2, 0, 0) - 0.2) < 1e-14
    @test EMTransitions.weisskopf_E(2, 64) > 0.0
    @test EMTransitions.rate_E(2, 1.0, EMTransitions.weisskopf_E(2, 64)) > 0.0
    @test EMTransitions.rate_M(1, 1.0, 1.0) ≈ 1.779e13

    # 2. Stopping: ZBL screening factor and monotonic DSAM F(tau)
    eps_au = Stopping.zbl_reduced_energy(49.0, 32, 64.0, 79, 197.0)
    sn_au = Stopping.zbl_nuclear_stopping_mev_per_um(49.0, 32, 64.0, 79, 197.0, 19.32)
    @test eps_au > 0.0 && sn_au > 0.0
    f_fast = Stopping.dsam_attenuation_factor(0.1, 49.0, 32, 64.0, 79, 197.0, 19.32)
    f_slow = Stopping.dsam_attenuation_factor(2.0, 49.0, 32, 64.0, 79, 197.0, 19.32)
    @test 0.0 < f_slow < f_fast < 1.0

    # 3. ShellModel: .snt m-scheme loader (relative path)
    snt_path = joinpath(@__DIR__, "..", "..", "Ge64_Ni56core_fpg92.snt")
    @test isfile(snt_path)
    snt = ShellModel.load_snt_mscheme(snt_path; A_target=64)
    @test length(snt.morbs) == 44
    @test snt.max_j_err < 1e-11

    # 4. AndreevKleinHawkingHorizon: BTK current conservation
    btk = AndreevKleinHawkingHorizon.solve_btk_scattering(0.5, 1.2, 0.8)
    @test btk.current_err < 1e-12

    # 5. MajoranaQGTDiagnostics: J=0 guard and tetrahedral constellation
    @test isempty(MajoranaQGTDiagnostics.majorana_stars(0.0, ComplexF64[1.0 + 0im]).stars_S2)
    psi_tet = ComplexF64[1.0, 0.0, 0.0, sqrt(2.0), 0.0] ./ sqrt(3.0)
    stars_tet = MajoranaQGTDiagnostics.majorana_stars(2.0, psi_tet).stars_S2
    mp = MajoranaQGTDiagnostics.constellation_multipoles(stars_tet)
    @test mp.T1 < 1e-12 && mp.T2 < 1e-12

    # 6. CoreNumerics: Gauss-Legendre & Clebsch-Gordan
    x_gl, w_gl = CoreNumerics.gauss_legendre_unit(8)
    @test abs(sum(w_gl) - 2.0) < 1e-14
    @test abs(sum(w_gl .* (x_gl .^ 4)) - 0.4) < 1e-14
    @test abs(CoreNumerics.clebsch_gordan(4, 0, 4, 0, 4, 0)^2 - 2.0 / 7.0) < 1e-14

    # 7. TriaxialPRM2P & AuditCorrectedArchetypes via NuclearV2
    @test isdefined(TriaxialPRM2P, :solve_triaxial_prm_2p)
    @test isdefined(AuditCorrectedArchetypes, :run_all_checks)
end

@testset "R1 Thin Compatibility Aliases vs Canonical Modules" begin
    @test NuclearV2.EDF === DensityDependentRMF
    @test NuclearV2.Collective === Collective5DCH
    @test NuclearV2.Continuum === BerggrenGamowBasis
    @test NuclearV2.Cranking === TimeOddBlockingPnRHB
    @test NuclearV2.Reactions === ReactionDWBACurrents

    # 1. BerggrenGamow === BerggrenGamowBasis
    @test BerggrenGamow.HBARC_MEV_FM == BerggrenGamowBasis.HBARC_MEV_FM
    @test BerggrenGamow.BerggrenContour === BerggrenGamowBasis.MatrixBerggrenContour
    @test BerggrenGamow.BerggrenState === BerggrenGamowBasis.MatrixBerggrenState
    @test BerggrenGamow.BerggrenBasis === BerggrenGamowBasis.MatrixBerggrenBasis
    for sym in (:build_berggren_contour, :solve_gamow_siegert_poles, :build_berggren_basis_matrix,
                :berggren_completeness_matrix, :ho_radial_basis, :compute_rms_radius,
                :woods_saxon_potential, :gauss_legendre, :riccati_bessel_j, :hankel_h1_log_deriv,
                :_composite_gl_radial)
        @test getfield(BerggrenGamow, sym) === getfield(BerggrenGamowBasis, sym)
    end
    c_legacy = BerggrenGamow.build_berggren_contour(0.4 - 0.1im, 0.8 + 0.0im, 2.0; n_seg=(4, 4, 4))
    @test c_legacy isa BerggrenGamowBasis.MatrixBerggrenContour

    # 2. FiveDCHPipeline === Collective5DCH
    for sym in (:QuadrupoleMesh2D, :FiveDCHGridPoint, :FiveDCHSolution, :DualFreq,
                :default_5dch_hamiltonian_context, :dikin_schur_pes_point,
                :dual_fam_mass_and_inertia, :solve_5dch_bohr_hamiltonian)
        @test getfield(FiveDCHPipeline, sym) === getfield(Collective5DCH, sym)
    end

    # 3. TimeOddBlocking === TimeOddBlockingPnRHB
    for sym in (:TimeOddFields, :BlockingConfig, :CrankedHFBContext,
                :default_cranked_hfb_context, :build_cranked_dirac_hamiltonian,
                :compute_time_odd_currents, :block_quasiparticle_nambu!,
                :nambu_density, :bogoliubov_number_parity,
                :solve_self_consistent_cranked_blocked_hfb)
        @test getfield(TimeOddBlocking, sym) === getfield(TimeOddBlockingPnRHB, sym)
    end

    # 4. DWBAOpticalSolver === ReactionDWBACurrents
    for sym in (:ALPHA_EM, :OpticalPotentialParams, :ReactionChannel, :DWBResult,
                :MatrixTripotentFrame, :make_tripotent_frame,
                :gradeP2, :gradeP1, :grade0, :gradeM1, :gradeM2,
                :koning_delaroche_omp, :daehnick_deuteron_omp, :gdp08_mass3_omp,
                :coulomb_FG, :coulomb_phase_shift, :solve_optical_scattering,
                :transfer_amplitude_from_tripotent, :solve_bound_radial_state,
                :build_2n_coherent_form_factor, :compute_dwba_differential_cross_section,
                :pwba_analytic_cross_section, :clebsch_gordan)
        @test getfield(DWBAOpticalSolver, sym) === getfield(ReactionDWBACurrents, sym)
    end
end

@testset "R2 Bounded Unit Checks (DD-PC1 3D, Dual-FAM, Bogoliubov Pfaffian)" begin
    # 1. DD-PC1 3D zero-Helmholtz check on small 16O grid
    grid16 = TriaxialNL3RHB.build_cartesian_octant_grid(16; N_1d=10)
    bos_pc = TriaxialNL3RHB.build_boson_helmholtz_3d(grid16; N_B=6, include_mesons=false)
    @test isempty(bos_pc.inv_sig) && isempty(bos_pc.inv_ome) && isempty(bos_pc.inv_rho)
    @test !isempty(bos_pc.K_B)

    ws16 = TriaxialNL3RHB.build_triaxial_3d_workspace(
        16;
        N_sh=2, N_B=6, N_1d=10, include_uehling=false, functional=:DDPC1,
    )
    @test ws16.functional == :DDPC1
    @test isempty(ws16.bos.inv_sig) && isempty(ws16.bos.inv_ome) && isempty(ws16.bos.inv_rho)
    @test !isempty(ws16.bos.K_B)
    @test ws16.sym_leak == 0.0

    # 2. Dual-FAM vs Inglis-Belyaev inertias on a 6-state matrix
    rng = MersenneTwister(2026)
    n_qp = 6
    E_qp = [1.1, 1.5, 2.0, 2.5, 3.1, 3.9]
    U6 = Matrix{Float64}(I, n_qp, n_qp) .* 0.78
    V6 = Matrix{Float64}(I, n_qp, n_qp) .* sqrt(1.0 - 0.78^2)
    Q20 = Matrix(Symmetric(randn(rng, n_qp, n_qp)))
    Q22 = Matrix(Symmetric(randn(rng, n_qp, n_qp)))
    J1  = Matrix(Symmetric(randn(rng, n_qp, n_qp)))
    J2  = Matrix(Symmetric(randn(rng, n_qp, n_qp)))
    J3  = Matrix(Symmetric(randn(rng, n_qp, n_qp)))

    df = Collective5DCH.dual_fam_2qp_inertias(E_qp, U6, V6, Q20, Q22, J1, J2, J3, 0.25, 24.0)
    ib = Collective5DCH.inglis_belyaev_inertias(E_qp, U6, V6, Q20, Q22, J1, J2, J3, 0.25, 24.0)
    @test df.fam_res < 1e-12
    for field in (:B_bb, :B_bg, :B_gg, :B_00, :B_02, :B_22, :J1, :J2, :J3, :D_vib, :w_vol)
        @test abs(getfield(df.point, field) - getfield(ib, field)) < 1e-10
    end

    # 3. Bogoliubov Robledo-Pfaffian overlaps & Wick contractions (N=4..6, v_k=0, odd n_occ=3, parity mismatch)
    function _make_uv(e_pairs, deltas, mu, N_tot)
        U = zeros(ComplexF64, N_tot, N_tot)
        V = zeros(ComplexF64, N_tot, N_tot)
        n_occ = 0
        for k in eachindex(e_pairs)
            c1, c2 = 2 * k - 1, 2 * k
            if deltas[k] == 0.0
                U[c1, c1] = 1.0
                U[c2, c2] = 1.0
            else
                ek = e_pairs[k] - mu
                eqp = hypot(ek, deltas[k])
                vk2 = 0.5 * (1.0 - ek / eqp)
                vk = sqrt(vk2)
                uk = sqrt(1.0 - vk2)
                U[c1, c1] = uk; U[c2, c2] = uk
                V[c1, c2] = -vk; V[c2, c1] = vk
                n_occ += 2
            end
        end
        return U, V, n_occ
    end

    # N = 6 with 2 occupied Kramers pairs + 1 empty pair (v_k = 0)
    Ua, Va, na = _make_uv([-2.0, 0.4, 4.5], [1.1, 1.3, 0.0], 0.0, 6)
    Ub, Vb, nb = _make_uv([-1.6, 0.7, 4.5], [0.9, 1.2, 0.0], 0.15, 6)
    @test na == 4 && nb == 4

    c1, s1 = cos(0.35), sin(0.35)
    c2, s2 = cos(0.55), sin(0.55)
    R_orth = ComplexF64[
         c1  0.0  s1  0.0  0.0  0.0;
        0.0   c2 0.0   s2  0.0  0.0;
        -s1  0.0  c1  0.0  0.0  0.0;
        0.0  -s2 0.0   c2  0.0  0.0;
        0.0  0.0 0.0  0.0   c1   s1;
        0.0  0.0 0.0  0.0  -s1   c1;
    ]
    ov_pf = AMPGCM3D.robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=R_orth)
    O_onishi = Ua' * (conj.(R_orth) * Ub) + Va' * (R_orth * Vb)
    @test abs(ov_pf^2 - det(O_onishi)) < 1e-12
    @test abs(abs(ov_pf) - sqrt(abs(det(O_onishi)))) < 1e-12

    wk = AMPGCM3D.robledo_pfaffian_wick(Ua, Va, Ub, Vb; R=R_orth)
    @test abs(wk.ov - ov_pf) < 1e-14
    @test isapprox(tr(wk.rho_tr), tr(Vb * inv(O_onishi) * Va' * R_orth); atol=1e-12)

    # Odd n_occ = 3 (1 Kramers pair + 1 blocked orbital, 1 empty pair)
    Uo = zeros(ComplexF64, 6, 6)
    Vo = zeros(ComplexF64, 6, 6)
    uk, vk = sqrt(0.62), sqrt(0.38)
    Uo[1, 1] = uk; Uo[2, 2] = uk; Vo[1, 2] = -vk; Vo[2, 1] = vk
    Vo[3, 3] = 1.0; Uo[4, 4] = 1.0  # blocked orbital (n_occ = 3)
    Uo[5, 5] = 1.0; Uo[6, 6] = 1.0  # empty orbitals (v_k = 0)
    @test isapprox(AMPGCM3D.robledo_pfaffian_overlap(Uo, Vo, Uo, Vo), 1.0 + 0.0im; atol=1e-12)

    ov_odd_rot = AMPGCM3D.robledo_pfaffian_overlap(Uo, Vo, Uo, Vo; R=R_orth)
    O_odd = Uo' * (conj.(R_orth) * Uo) + Vo' * (R_orth * Vo)
    @test abs(abs(ov_odd_rot) - sqrt(abs(det(O_odd)))) < 1e-12

    # Number-parity mismatch -> exact 0.0im
    @test AMPGCM3D.robledo_pfaffian_overlap(Ua, Va, Uo, Vo; R=R_orth) === 0.0 + 0.0im
end

@testset "R3 Bounded Unit Check (EM + DWBA -> DopplerTomography DSAM Loop)" begin
    fixture_path = joinpath(@__DIR__, "..", "fixtures", "ge64_dsam_multiangle_fixture.dat")
    @test isfile(fixture_path)
    spec = DopplerTomography.load_multiangle_ascii_spectra(fixture_path)

    E_gamma_keV = 2068.0
    E_gamma_MeV = 1.0e-3 * E_gamma_keV
    b_e2 = EMTransitions.wu_to_be(2, 64, 2.0)
    b_m1 = 0.001 * EMTransitions.weisskopf_M(1, 64)
    rates = [
        EMTransitions.rate_E(2, E_gamma_MeV, b_e2),
        EMTransitions.rate_M(1, E_gamma_MeV, b_m1),
    ]
    @test all(>(0.0), rates)

    opt_in = ReactionDWBACurrents.koning_delaroche_potential(32, 64, 16.0; projectile=:d)
    opt_out = ReactionDWBACurrents.koning_delaroche_potential(32, 64, 14.0; projectile=:p)
    bind_p = ReactionDWBACurrents.BoundStateParams(50.0, 6.0, 1.25, 0.65, 1.25, 0, 3, 5, 6.5, 32, 64, 0, 1)
    dwba = ReactionDWBACurrents.compute_dwba_cross_section(0.72, 3, 5, opt_in, opt_out, bind_p; grade=1)
    leg = DopplerTomography.legendre_angular_coefficients(dwba.theta_deg, dwba.dsigma_domega_mb_sr)
    @test isfinite(leg.a2) && isfinite(leg.a4)

    layers = [
        DopplerTomography.TargetLayer(20, 40.0, 1.55, 0.5),
        DopplerTomography.TargetLayer(79, 196.97, 19.32, 20.0),
    ]
    resp = DopplerTomography.DetectorResponseSpec(fwhm_keV=2.2, tail_frac=0.05, tail_slope_keV_inv=0.5)
    res_dsam = DopplerTomography.predict_dsam_theory_comparison(
        spec, 32, 64.0, 49.0, layers, E_gamma_keV;
        partial_rates_s_inv=rates,
        dwba_theta_deg=dwba.theta_deg,
        dwba_dsigma=dwba.dsigma_domega_mb_sr,
        stopping_fn=nothing,
        response=resp,
        n_traj=100,
        t_max_ps=2.0,
        dt_ps=0.05,
        rl_iter=20,
    )
    @test isfinite(res_dsam.tau_theory_ps) && res_dsam.tau_theory_ps > 0.0
    @test isfinite(res_dsam.tau_fit_ps) && res_dsam.tau_fit_ps > 0.0
    @test res_dsam.a2 == res_dsam.a2 && res_dsam.a4 == res_dsam.a4
    @test all(isfinite, res_dsam.angle_centroids_obs_keV)
    @test all(isfinite, res_dsam.angle_centroids_theory_keV)

    # Zero-count column centroid fallback (must return E_gamma_keV, never NaN)
    counts_z = copy(spec.counts)
    counts_z[:, 2] .= 0.0
    spec_z = DopplerTomography.MultiAngleSpectrum(spec.E_edges_keV, spec.det_angles_deg, counts_z)
    res_z = DopplerTomography.predict_dsam_theory_comparison(
        spec_z, 32, 64.0, 49.0, layers, E_gamma_keV;
        partial_rates_s_inv=rates,
        dwba_theta_deg=dwba.theta_deg,
        dwba_dsigma=dwba.dsigma_domega_mb_sr,
        response=resp,
        n_traj=20,
        t_max_ps=1.0,
        dt_ps=0.1,
        rl_iter=5,
    )
    @test all(isfinite, res_z.angle_centroids_obs_keV)
    @test res_z.angle_centroids_obs_keV[2] == E_gamma_keV
end
