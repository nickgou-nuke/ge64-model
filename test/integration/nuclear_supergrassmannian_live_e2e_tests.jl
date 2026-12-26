# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Printf
using NuclearV2
using NuclearV2.TriaxialNL3RHB
using NuclearV2.TwistedOrbitsFiveGradedConnection
using NuclearV2.SuperGrassmannianKreinRHB
using NuclearV2.OSpSuperGrassmannianBerezinian
using NuclearV2.CovariantMajoranaZornBdG
using NuclearV2.ChiralDropletLaxGrassmannianBridge
using NuclearV2.CovariantSouriauBakamjianThomas

@testset "Nuclear Super-Grassmannian Live E2E Integration Tests" begin
    @testset "1. CAS Foundation & 5-Nucleus Catalogue Smoke" begin
        cl_chk = verify_cas_majorana_clifford_lorentz()
        g22_chk = verify_cas_zorn_g22_derivations()
        @test cl_chk.ok
        @test g22_chk.ok

        cat = run_nuclear_supergrassmannian_catalogue()
        @test cat.cas_cl31_ok
        @test cat.cas_g22_ok
        @test cat.all_ok
        @test length(cat.entries) == 5
        z_norms_cat = [e.zorn_norm for e in cat.entries]
        @test length(unique(round.(z_norms_cat; digits=8))) == 5
    end

    live_configs = [
        (name="16O_sph",        Z=8,  N=8,  beta=0.00, gamma=0.0,  crank=false),
        (name="40Ca_sph",       Z=20, N=20, beta=0.00, gamma=0.0,  crank=false),
        (name="48Ca_sph_nrich", Z=20, N=28, beta=0.00, gamma=0.0,  crank=false),
        (name="64Ge_triax30",   Z=32, N=32, beta=0.22, gamma=30.0, crank=true),
    ]

    summaries = NamedTuple[]

    @testset "2. Live TriaxialNL3RHB -> Super-Grassmannian Multi-Nucleus Bridge (Ab Initio)" begin
        println("\n=== LIVE TRIAXIAL NL3+TMR RHB -> SUPER-GRASSMANNIAN E2E SUMMARY (AB INITIO) ===")
        for cfg in live_configs
            @testset "$(cfg.name) (Z=$(cfg.Z), N=$(cfg.N))" begin
                sol = solve_triaxial_3d_nl3_tmr(
                    cfg.name, cfg.Z, cfg.N;
                    beta_target=cfg.beta, gamma_deg_target=cfg.gamma, C2=0.001,
                    N_sh=5, N_B=16, N_1d=20, include_uehling=true,
                    use_gpu=false, max_iter=350,
                )
                @test sol.converged
                @test isfinite(sol.E_tot)

                crk = if cfg.crank
                    c = solve_cranked_triaxial_3d_nl3_tmr(
                        sol; omega_vec=(0.0, 0.0, 0.25), use_time_odd_omega=true, max_iter=80,
                    )
                    @test c.converged
                    c
                else
                    nothing
                end

                res = build_nucleus_supergrassmannian_from_rhb(
                    sol; cranked=crk, max_modes_per_block=2, dim_B=4,
                )
                model = res.model
                emb = res.emb

                @test model.Z == cfg.Z && model.N == cfg.N
                @test emb.so3_full_dirac_residual < 1e-10
                @test model.rhb.rf_idem_err < 1e-10
                @test model.rhb.j_comm_err < 1e-12
                @test model.rhb.bridge_residuals.frame_quintic < 1e-12
                @test model.rhb.bridge_residuals.little_group_algebra < 1e-12

                ev = evolve_nucleus_supergrassmannian_model(model, 0.04; nsteps=4)
                @test ev.osp_idem_err < 1e-10
                @test ev.supertrace_drift < 1e-10
                @test ev.osp_metric_err < 1e-10
                @test isfinite(real(ev.obs.supertrace_val))
                @test ev.obs.fisher_norm >= 0.0

                # Ab initio grand-canonical Routhian modular Hamiltonian from live RHB duals
                mod_gc = ab_initio_nuclear_modular_hamiltonian(sol, emb; cranked=crk)
                @test isfinite(mod_gc.lam_p) && isfinite(mod_gc.lam_n)
                @test mod_gc.dms.scale > 1.0
                @test mod_gc.dms.rel_match_err < 1e-10
                @test mod_gc.dms.sym_err < 1e-12
                @test mod_gc.dms.gauge_err < 1e-12
                @test isfinite(mod_gc.dms.psi_dimless)

                # Derive ALL covariant, Zorn, Souriau, homogeneous, tangent & coupling data ab initio
                drv = derive_covariant_nuclear_data_from_rhb(sol, emb, model; cranked=crk)

                f = model.state.bundle.orbit_base
                r = model.state.bundle.stabilizer
                nb = f.n_p + f.n_c + f.n_h

                pk = erlangen20_parakahler_homogeneous_invariants(
                    drv.X, drv.Y, drv.g_gl, drv.dZ1, drv.dZ2, drv.dW1, drv.dW2, f, r;
                    alpha_H=drv.alpha_H, alpha_J=drv.alpha_J, alpha_G=drv.alpha_G,
                )
                @test pk.ok
                @test pk.cs_margin >= -1e-11
                @test pk.gauss_codazzi_err < 1e-11
                @test pk.amari_bianchi < 1e-11

                sa = verify_symmetry_adapted_coords_invariance(
                    drv.X, drv.Y, drv.g_gl, drv.U_spin, drv.dZ1, drv.dZ2, drv.z, f, r;
                    alpha_H=drv.alpha_H, alpha_J=drv.alpha_J, alpha_G=drv.alpha_G,
                )
                @test sa.ok
                @test sa.gl_coord_err < 1e-11
                @test sa.spin_coord_err < 1e-11

                # Live Majorana-Zorn OSp lift, 3-channel Berezinian split, Souriau iso(3,1) relaxation & colimit tower
                sch = zorn_schur_berezinian_check(drv.z)
                @test sch.ok

                X_osp = majorana_zorn_to_osp_supermat(drv.p3, drv.m_eff, drv.z; dim_B=4)
                I8 = Matrix{ComplexF64}(I, 8, 8)
                IB = Matrix{ComplexF64}(I, 4, 4)
                F_even = 1.2 .* I8 .+ 0.12 .* ComplexF64.(X_osp.A0) .+ 0.05 .* ComplexF64.(X_osp.A0 * transpose(X_osp.A0))
                F_odd = 1.15 .* IB .+ 0.1 .* ComplexF64.(X_osp.D0)
                ber_sp = orthogonal_berezinian_potential_split(F_even, F_odd)
                @test ber_sp.ortho_err < 1e-11
                @test ber_sp.vol_identity_err < 1e-10

                rel = covariant_souriau_majorana_zorn_relaxation(
                    drv.p3, drv.m_eff, drv.z, drv.zeta; dt=0.04, nsteps=8, gamma=0.5,
                )
                @test rel.monotone_err <= 1e-11
                @test rel.herm_err < 1e-12
                @test rel.trace_err < 1e-12

                cstep = colimit_refine_five_graded_frame(f, 1, 1, 1)
                X_probe = emb.H_nambu[1:nb, 1:nb] ./ max(1.0, norm(emb.H_nambu[1:nb, 1:nb]))
                cver = colimit_tower_verify(cstep, X_probe)
                @test cver.ok

                # Ozaki-II polar Weyl-dilation split on live-derived 8x8 matrix
                K_real = model.rhb.Phi_H[1:8, 1:8] ./ max(1.0, norm(model.rhb.Phi_H[1:8, 1:8]))
                M_test = ComplexF64.(Matrix{Float64}(I, 8, 8) .+ 0.08 .* K_real .+ 0.04 .* (K_real .- K_real'))
                pol = ozaki_polar_weyl_dilation_split(M_test; maxiter=30, tol=1e-12)
                @test pol.unit_err < 1e-10
                @test norm(pol.D_dil - pol.D_dil') < 1e-10
                @test pol.recon_err < 1e-10

                # OSp Berezinian check on live superprojector shift
                I_sup = super_id(model.rhb.dim_F, size(model.R_sup.D0, 1))
                M_sup = super_add(I_sup, model.R_sup, 1.0, 0.05)
                ber = super_berezinian(M_sup)
                @test isfinite(ber.c0) && ber.c0 > 0.0
                @test isfinite(ber.c12)

                # Chiral quantum liquid droplet (Arnold SDiff + Conformal Scale-Anomaly RG)
                drp = chiral_quantum_droplet_from_rhb_modular(sol, emb, model; cranked=crk)
                @test drp.ok
                @test drp.cartan_ortho_err < 1e-12
                @test drp.sdiff_trace_err < 1e-12
                @test drp.drop_recon_err < 1e-12
                @test drp.drop_incompressible
                @test drp.casimir_dot_err < 1e-12
                @test drp.energy_dot <= 1e-12
                @test drp.contact_eq_ok
                @test isfinite(drp.mermin_ho_val)

                # Chiral birefringent (n+, n-) Lax-Madelung-Grassmannian bridge
                lax = chiral_birefringent_lax_madelung_bridge(sol, emb, model; cranked=crk)
                @test lax.ok
                @test lax.disp.ok
                @test lax.disp.disp_err < 1e-12
                @test lax.real_split_err < 1e-11
                @test lax.imag_split_err < 1e-11
                @test lax.bohm_mom_err < 1e-11
                @test lax.bohm_vort_err < 1e-11
                @test lax.lax_diag_err < 1e-11
                @test lax.lax_tr_err < 1e-11
                @test lax.lax_tangent_manifold_err < 1e-11
                @test lax.diss_identity_err < 1e-11
                @test lax.is_dissipative
                @test lax.lax_idem_err < 1e-11
                @test lax.lax_tr_drift < 1e-11
                @test lax.mc_flat_err < 1e-11
                @test lax.strutinsky_decomp_err < 1e-12
                @test lax.strutinsky_weyl_shift_err < 1e-12

                @printf("%-14s (%2d,%2d) | E_tot=%9.3f m_eff=%.6f | lp=%7.3f ln=%7.3f | zorn=%7.5f scale=%7.2f | drp_mh=%6.3f cs=%9.2e lax_mc=%9.2e bohm=%9.2e\n",
                        cfg.name, cfg.Z, cfg.N, sol.E_tot, drv.m_eff,
                        mod_gc.lam_p, mod_gc.lam_n, sch.zorn_norm,
                        mod_gc.dms.scale, drp.mermin_ho_val,
                        drp.rg.anomaly, lax.mc_flat_err, lax.bohm_mom_err)

                push!(summaries, (
                    name=cfg.name,
                    Z=cfg.Z,
                    N=cfg.N,
                    E_tot=sol.E_tot,
                    m_eff=drv.m_eff,
                    lam_p=mod_gc.lam_p,
                    lam_n=mod_gc.lam_n,
                    scale=mod_gc.dms.scale,
                    rel_match_err=mod_gc.dms.rel_match_err,
                    zorn_norm=sch.zorn_norm,
                    psi_vol=sa.coords.psi_vol,
                    fisher_norm=sa.coords.fisher_norm,
                    gl_coord_err=sa.gl_coord_err,
                    spin_coord_err=sa.spin_coord_err,
                    osp_idem_err=ev.osp_idem_err,
                ))
            end
        end
    end

    @testset "3. Cross-Nucleus Distinctness" begin
        @test length(summaries) == length(live_configs)
        @test length(unique(round.([s.E_tot for s in summaries]; digits=3))) == length(live_configs)
        @test length(unique(round.([s.m_eff for s in summaries]; digits=6))) == length(live_configs)
        @test length(unique(round.([s.zorn_norm for s in summaries]; digits=8))) == length(live_configs)
        @test length(unique(round.([s.scale for s in summaries]; digits=4))) == length(live_configs)
        @test length(unique(round.([s.lam_n for s in summaries]; digits=3))) == length(live_configs)
    end
end
