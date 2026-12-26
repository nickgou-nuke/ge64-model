# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2
using NuclearV2.TriaxialNL3RHB
using NuclearV2.TwistedOrbitsFiveGradedConnection
using NuclearV2.SuperGrassmannianKreinRHB
using NuclearV2.OSpSuperGrassmannianBerezinian
using NuclearV2.CovariantMajoranaZornRHB

@testset "Live TriaxialNL3RHB -> Super-Grassmannian Nucleus Bridge" begin
    static_16o = solve_triaxial_3d_nl3_tmr(
        "16O_sph", 8, 8;
        beta_target=0.0, gamma_deg_target=0.0, C2=0.001,
        N_sh=5, N_B=16, N_1d=20, include_uehling=true,
        use_gpu=false, max_iter=300,
    )
    @test static_16o.converged

    res_16o = build_nucleus_supergrassmannian_from_rhb(static_16o; max_modes_per_block=2, dim_B=4)
    model = res_16o.model
    emb = res_16o.emb

    @test model.Z == 8 && model.N == 8
    @test emb.so3_full_dirac_residual < 1e-10
    @test model.rhb.rf_idem_err < 1e-10
    @test model.rhb.j_comm_err < 1e-12
    @test model.rhb.bridge_residuals.frame_quintic < 1e-12
    @test model.rhb.bridge_residuals.little_group_algebra < 1e-12

    ev = evolve_nucleus_supergrassmannian_model(model, 0.05; nsteps=4)
    @test ev.osp_idem_err < 1e-10
    @test ev.supertrace_drift < 1e-10
    @test ev.osp_metric_err < 1e-10
    @test isfinite(real(ev.obs.supertrace_val))
    @test ev.obs.fisher_norm >= 0.0

    # Ozaki-II polar Weyl-dilation split & Gibbs density-cone congruence relaxation
    K_real = model.rhb.Phi_H[1:8, 1:8] ./ max(1.0, norm(model.rhb.Phi_H[1:8, 1:8]))
    M_test = ComplexF64.(Matrix{Float64}(I, 8, 8) .+ 0.08 .* K_real .+ 0.04 .* (K_real .- K_real'))
    pol = ozaki_polar_weyl_dilation_split(M_test; maxiter=30, tol=1e-12)
    @test pol.unit_err < 1e-10
    @test norm(pol.D_dil - pol.D_dil') < 1e-10
    @test pol.recon_err < 1e-10

    rel = nucleus_gibbs_congruence_relaxation(model; beta=[1.0, 0.25], dt=0.05, nsteps=8, gamma=0.5)
    @test rel.monotone_err <= 1e-12
    @test rel.herm_err < 1e-11
    @test rel.trace_err < 1e-10

    # OSp Berezinian check on live superprojector shift I + 0.05 * R_sup
    I_sup = super_id(model.rhb.dim_F, size(model.R_sup.D0, 1))
    M_sup = super_add(I_sup, model.R_sup, 1.0, 0.05)
    ber = super_berezinian(M_sup)
    @test isfinite(ber.c0) && ber.c0 > 0.0
    @test isfinite(ber.c12)

    # Cranked 64Ge + Covariant Majorana-Zorn RHB coupling
    static_64ge = solve_triaxial_3d_nl3_tmr(
        "64Ge_triax30", 32, 32;
        beta_target=0.22, gamma_deg_target=30.0, C2=0.001,
        N_sh=5, N_B=16, N_1d=20, include_uehling=true,
        use_gpu=false, max_iter=350,
    )
    @test static_64ge.converged
    cranked_64ge = solve_cranked_triaxial_3d_nl3_tmr(
        static_64ge; omega_vec=(0.0, 0.0, 0.25), use_time_odd_omega=true, max_iter=80,
    )
    @test cranked_64ge.converged

    res_64ge = build_nucleus_supergrassmannian_from_rhb(static_64ge; cranked=cranked_64ge, max_modes_per_block=2, dim_B=4)
    ev_64ge = evolve_nucleus_supergrassmannian_model(res_64ge.model, 0.04; nsteps=3)
    @test ev_64ge.osp_idem_err < 1e-10
    @test ev_64ge.supertrace_drift < 1e-10

    cmz = build_covariant_majorana_zorn_rhb(32, 32; N_sp=12, dim_B=4, rapidity=0.25)
    ev_cmz = evolve_covariant_majorana_zorn_rhb(cmz; dt=0.04, nsteps=4)
    @test ev_cmz.osp.osp_idem_err < 1e-10
    @test ev_cmz.gibbs.monotone_err <= 1e-12
    @test ev_cmz.berezinian_drift < 1e-10

    # Erlangen 2.0 Para-Kähler homogeneous-coordinate real modular surprisal parameterization
    ms_5g = modular_surprisal_homogeneous_parameterization(res_64ge.model, [0.4, 0.15, 0.08, 0.05])
    @test ms_5g.surprisal_log_err < 1e-10
    @test ms_5g.legendre_res < 1e-10
    @test ms_5g.real_sym_err < 1e-12
    @test ms_5g.real_j_comm_err < 1e-12
    @test ms_5g.idem_err < 1e-11
    @test ms_5g.affine_err < 1e-10
    @test norm(ms_5g.g_fisher - transpose(ms_5g.g_fisher)) < 1e-12
    @test norm(ms_5g.omega_berry + transpose(ms_5g.omega_berry)) < 1e-12
    @test all(>=(0.0), diag(ms_5g.g_fisher))

    # GL(k) gauge invariance of homogeneous coordinates: P(W * g) == P(W)
    k_sub = size(ms_5g.W_beta, 2)
    g_gl = Matrix{ComplexF64}(I, k_sub, k_sub) .+ 0.07 .* ComplexF64[sin(i + 2j) + 0.3im * cos(i - j) for i in 1:k_sub, j in 1:k_sub]
    proj_gauge = homogeneous_grassmann_projector(ms_5g.W_beta * g_gl)
    @test norm(proj_gauge.P - ms_5g.P) < 1e-10

    # Live RHB Nambu symmetry-adapted coordinates (H_nambu in MeV -> beta_H = 2e-4, Jx, Jy, Jz, Np, Nn)
    ms_rhb = modular_surprisal_homogeneous_parameterization(res_16o.model, [2e-4, 0.01, 0.005, 0.02, 0.03, 0.03]; emb=res_16o.emb)
    @test ms_rhb.surprisal_log_err < 1e-9
    @test ms_rhb.legendre_res < 1e-9
    @test ms_rhb.real_sym_err < 1e-12
    @test ms_rhb.real_j_comm_err < 1e-12
    @test ms_rhb.idem_err < 1e-10

    # Erlangen symmetry-adapted invariant coordinates on live 64Ge bundle using derived Z_affine
    f_64 = res_64ge.model.state.bundle.orbit_base
    r_64 = res_64ge.model.state.bundle.stabilizer
    Z_64 = ms_5g.Z_affine
    @test Z_64 !== nothing
    @test res_64ge.derived_slope_scale > 0.0
    @test res_64ge.derived_delta > 0.0
    inv_64 = NuclearV2.CovariantDiracBdGZornBridge.erlangen_symmetry_adapted_invariants(Z_64, f_64, r_64)

    # Chiral Birefringent (n_+, n_-) Lax-Madelung-Grassmannian Bridge on live 64Ge
    biref_64 = birefringent_chiral_lax_madelung_bridge(res_64ge.model; P_proj=ms_5g.P, dt=0.04, nsteps=6, gamma=0.25)
    @test biref_64.real_split_err < 1e-12
    @test biref_64.imag_split_err < 1e-12
    @test biref_64.psi_plus_sq_err < 1e-12
    @test biref_64.psi_minus_sq_err < 1e-12
    @test biref_64.zero_curv_err < 1e-13
    @test biref_64.idem_err_max < 1e-11
    @test biref_64.trace_err_max < 1e-11
    @test isfinite(biref_64.m_biref)
    @test length(inv_64.coord_vec) == 6
    @test all(isfinite, inv_64.coord_vec)
    @test inv_64.g_fisher >= 0.0
    @test inv_64.gauss_codazzi_res < 1e-12
    @test inv_64.gauge_norm < 1e-12
    @test inv_64.drazin_comm_err < 1e-11

    # Multi-nucleus live TriaxialNL3RHB -> Super-Grassmannian sweep: 40Ca (20, 20) & 72Kr (36, 36)
    for (nuc_name, Z_n, N_n, beta2_n) in [("40Ca_sph", 20, 20, 0.0), ("72Kr_prol", 36, 36, 0.28)]
        sol_n = solve_triaxial_3d_nl3_tmr(
            nuc_name, Z_n, N_n;
            beta_target=beta2_n, gamma_deg_target=0.0, C2=0.001,
            N_sh=5, N_B=16, N_1d=20, include_uehling=true,
            use_gpu=false, max_iter=350,
        )
        @test sol_n.converged
        res_n = build_nucleus_supergrassmannian_from_rhb(sol_n; max_modes_per_block=2, dim_B=4)
        ev_n = evolve_nucleus_supergrassmannian_model(res_n.model, 0.04; nsteps=3)
        @test ev_n.osp_idem_err < 1e-10
        @test ev_n.supertrace_drift < 1e-10
        ms_n = modular_surprisal_homogeneous_parameterization(res_n.model, [0.35, 0.12, 0.06, 0.04])
        @test ms_n.surprisal_log_err < 1e-10
        @test ms_n.legendre_res < 1e-10
        @test ms_n.idem_err < 1e-11
    end
end
