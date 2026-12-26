# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2

@testset "CovariantMajoranaZornBdG (CAS Cl(3,1), Zorn G2(2), 3-Channel Berezinian, Souriau)" begin
    M = NuclearV2.CovariantMajoranaZornBdG
    S = NuclearV2.SuperGrassmannianKreinRHB
    C = NuclearV2.CovariantSouriauBakamjianThomas

    @testset "1. CAS-Derived Real Majorana Cl(3,1) & Lorentz sp(4,R)" begin
        gen = M.load_cas_majorana_zorn_generators()
        @test occursin("SymPy", gen.source)
        @test length(gen.gammas) == 4
        @test length(gen.lorentz_generators) == 6
        @test length(gen.g22_derivations) == 14

        chk = M.verify_cas_majorana_clifford_lorentz()
        @test chk.ok === true
        @test chk.clifford_ok === true
        @test chk.conj_ok === true
        @test chk.chiral_ok === true
        @test chk.sp4_ok === true
    end

    @testset "2. CAS-Derived Zorn O_s Derivations g_{2(2)} & Schur-Berezinian" begin
        g22 = M.verify_cas_zorn_g22_derivations()
        @test g22.ok === true
        @test g22.n_derivations == 14
        @test g22.metric_ok === true
        @test g22.deriv_ok === true

        z1 = M.ZornField(2.5, 1.8, (0.3, -0.4, 0.2), (0.5, 0.1, -0.6))
        z2 = M.ZornField(-1.2, 3.0, (0.2, 0.7, -0.1), (-0.4, 0.3, 0.2))
        # Exact multiplicativity of Zorn norm
        @test isapprox(M.zorn_field_norm(M.zorn_field_mul(z1, z2)),
                       M.zorn_field_norm(z1) * M.zorn_field_norm(z2); atol=1e-12)

        sch = M.zorn_schur_berezinian_check(z1)
        @test sch.ok === true
        @test sch.norm_err < 1e-11
        @test sch.berezinian_err < 1e-11
    end

    @testset "3. Real Majorana-Zorn BdG Operator & OSp(8|4) Lift" begin
        z = M.ZornField(1.6, 2.2, (0.4, -0.25, 0.15), (0.3, 0.2, -0.35))
        p3 = [0.35, -0.2, 0.45]
        H_bdg = M.build_majorana_zorn_bdg_operator(p3, 0.939, z)
        @test size(H_bdg) == (8, 8)
        @test norm(H_bdg .- transpose(H_bdg)) < 1e-13

        X_osp = M.majorana_zorn_to_osp_supermat(p3, 0.939, z; dim_B=4)
        @test X_osp isa S.EvenSuperMat
        @test size(X_osp.A0) == (8, 8)
        @test size(X_osp.D0) == (4, 4)
        @test isfinite(S.super_norm(X_osp))
    end

    @testset "4. Separated Orthogonal 3-Channel Berezinian Generating Potential" begin
        F_even = ComplexF64[1.4 0.25 - 0.1im 0.05;
                            -0.1 + 0.2im 1.1 0.15;
                            0.08 -0.12 1.3]
        F_odd = ComplexF64[1.2 0.18im;
                           -0.15 0.95]
        sp = M.orthogonal_berezinian_potential_split(F_even, F_odd; use_ozaki2=true)
        @test sp.ortho_err < 1e-12
        @test sp.vol_identity_err < 1e-11
        @test sp.even_split.recon_err < 1e-12
        @test sp.odd_split.recon_err < 1e-12
        @test abs(real(tr(sp.even_split.dilation))) < 1e-12
        @test abs(real(tr(sp.odd_split.dilation))) < 1e-12
    end

    @testset "5. Covariant Souriau iso(3,1) Majorana-Zorn Metriplectic Relaxation" begin
        z = M.ZornField(1.4, 1.9, (0.3, -0.2, 0.1), (0.25, 0.15, -0.2))
        zeta = C.rest_frame_souriau_element(1.2, [0.05, 0.0, 0.12]; accel=[0.02, 0.0, 0.0])
        rel = M.covariant_souriau_majorana_zorn_relaxation(
            [0.3, -0.15, 0.4], 0.939, z, zeta; dt=0.05, nsteps=12, gamma=0.5, use_ozaki2=true,
        )
        @test rel.beta_eff > 0.0
        @test rel.monotone_err <= 1e-11
        @test rel.free_energy_hist[end] < rel.free_energy_hist[1]
        @test rel.diss_norm_hist[end] < rel.diss_norm_hist[1]
        @test rel.herm_err < 1e-12
        @test rel.trace_err < 1e-12
    end

    @testset "6. 5-Nucleus Unified Super-Grassmannian Catalogue (16O, 40Ca, 64Ge, 72Kr, 208Pb)" begin
        cat = M.run_nuclear_supergrassmannian_catalogue(; N_sp=8, dim_B=4, dt=0.05, nsteps=8, use_ozaki2=true)
        @test cat.cas_cl31_ok === true
        @test cat.cas_g22_ok === true
        @test length(cat.entries) == 5
        @test cat.all_ok === true
        @test length(unique(round.(getfield.(cat.entries, :zorn_norm); digits=8))) == 5
        @test length(unique(round.(getfield.(cat.entries, :log_ber_potential); digits=8))) == 5
        for e in cat.entries
            @test e.ok === true
            @test e.osp_idem_err < 1e-10
            @test e.supertrace_drift < 1e-10
            @test e.osp_metric_err < 1e-10
            @test e.quintic_err < 1e-12
            @test e.ber_ortho_err < 1e-11
            @test e.ber_vol_err < 1e-10
            @test e.relax_monotone_err <= 1e-11
            @test e.relax_trace_err < 1e-12
            @test e.surp_gl_inv_err < 1e-11
            @test e.surp_match_err < 1e-10
            @test e.colimit_ok === true
        end
    end

    @testset "7. Projective GL_m Homogeneous-Coordinate Real Modular Surprisal Invariance" begin
        T = NuclearV2.TwistedOrbitsFiveGradedConnection
        frame = T.build_five_graded_nuclear_frame(2, 2, 2)
        rep = T.build_little_group_rep(frame)
        X = ComplexF64[1.1 0.15 - 0.1im 0.05 0.0;
                       0.08 1.25 0.12im -0.04;
                       -0.06 0.09 0.95 0.1;
                       0.03 -0.05 0.07 1.15]
        Y = ComplexF64[0.2 -0.1im 0.15 0.08;
                       -0.12 0.25 0.05im -0.14]
        g = ComplexF64[1.4 0.3 - 0.15im 0.05 0.0;
                       -0.1 0.9 0.2 0.08im;
                       0.04 0.12 1.3 -0.1;
                       0.02 -0.08 0.15 1.15]
        chk = M.verify_homogeneous_surprisal_gl_invariance(X, Y, g, frame, rep; use_ozaki2=true)
        @test chk.ok === true
        @test chk.slope_inv_err < 1e-12
        @test chk.proj_inv_err < 1e-12
        @test chk.surp_inv_err < 1e-11
        @test chk.psi_inv_err < 1e-12
        @test chk.surp_match_err < 1e-10
        @test chk.gauge_err < 1e-12
        @test chk.sym_err < 1e-12
        @test chk.j_comm_err < 1e-12
    end

    @testset "8. Erlangen 2.0 Para-Kahler Homogeneous-Coordinate Geometric Invariants" begin
        T = NuclearV2.TwistedOrbitsFiveGradedConnection
        frame = T.build_five_graded_nuclear_frame(2, 2, 2)
        rep = T.build_little_group_rep(frame)
        X = ComplexF64[1.1 0.15 - 0.1im 0.05 0.0;
                       0.08 1.25 0.12im -0.04;
                       -0.06 0.09 0.95 0.1;
                       0.03 -0.05 0.07 1.15]
        Y = ComplexF64[0.2 -0.1im 0.15 0.08;
                       -0.12 0.25 0.05im -0.14]
        g = ComplexF64[1.4 0.3 - 0.15im 0.05 0.0;
                       -0.1 0.9 0.2 0.08im;
                       0.04 0.12 1.3 -0.1;
                       0.02 -0.08 0.15 1.15]
        dZ1 = ComplexF64[0.3 0.1 - 0.2im -0.15 0.05;
                         -0.08 0.25 0.12im 0.18]
        dZ2 = ComplexF64[-0.14 0.22 0.09im -0.2;
                         0.19 -0.1 0.28 0.07im]
        dW1 = ComplexF64[0.12 -0.18im 0.21 0.04;
                         0.09 0.14 -0.11im 0.26]
        dW2 = ComplexF64[0.27 0.06 -0.13 0.15im;
                         -0.16 0.2 0.08 -0.19im]
        er = M.erlangen20_parakahler_homogeneous_invariants(
            X, Y, g, dZ1, dZ2, dW1, dW2, frame, rep; use_ozaki2=true,
        )
        @test er.ok === true
        @test er.cs_margin >= -1e-11
        @test er.berry_dom_margin >= -1e-11
        @test er.fisher_gl_inv_err < 1e-11
        @test er.berry_gl_inv_err < 1e-11
        @test er.surp_gl_inv_err < 1e-11
        @test er.pk_lag_plus_err < 1e-12
        @test er.pk_lag_minus_err < 1e-12
        @test er.pk_skew_err < 1e-12
        @test er.pk_anti_err < 1e-12
        @test er.gauss_codazzi_err < 1e-11
        @test er.amari_skew12 < 1e-11
        @test er.amari_skew34 < 1e-11
        @test er.amari_pair < 1e-11
        @test er.amari_bianchi < 1e-11
        @test er.ber_gauge_err < 1e-12
        @test er.ber_ortho_err < 1e-12
        @test er.surp_match_err < 1e-10
    end

    @testset "9. Geometry Invariants as Symmetry-Adapted Coordinates" begin
        T = NuclearV2.TwistedOrbitsFiveGradedConnection
        frame = T.build_five_graded_nuclear_frame(2, 2, 2)
        rep = T.build_little_group_rep(frame)
        z = M.ZornField(1.8, 1.5, (0.25, -0.3, 0.15), (0.4, 0.1, -0.2))
        X = ComplexF64[1.1 0.15 - 0.1im 0.05 0.0;
                       0.08 1.25 0.12im -0.04;
                       -0.06 0.09 0.95 0.1;
                       0.03 -0.05 0.07 1.15]
        Y = ComplexF64[0.2 -0.1im 0.15 0.08;
                       -0.12 0.25 0.05im -0.14]
        g_gl = ComplexF64[1.4 0.3 - 0.15im 0.05 0.0;
                          -0.1 0.9 0.2 0.08im;
                          0.04 0.12 1.3 -0.1;
                          0.02 -0.08 0.15 1.15]
        dZ1 = ComplexF64[0.3 0.1 - 0.2im -0.15 0.05;
                         -0.08 0.25 0.12im 0.18]
        dZ2 = ComplexF64[-0.14 0.22 0.09im -0.2;
                         0.19 -0.1 0.28 0.07im]
        A6 = ComplexF64.(reshape(1:36, 6, 6) ./ 36.0)
        U_spin = T.cayley_unitary(0.5 .* (A6 .- A6'); use_ozaki2=true)

        chk = M.verify_symmetry_adapted_coords_invariance(
            X, Y, g_gl, U_spin, dZ1, dZ2, z, frame, rep; use_ozaki2=true,
        )
        @test chk.ok === true
        @test chk.coords isa M.ErlangenSymmetryAdaptedCoords
        @test chk.gl_coord_err < 1e-11
        @test chk.spin_coord_err < 1e-11
        @test chk.surp.surp_match_err < 1e-10
        @test chk.surp.sym_err < 1e-12
        @test chk.surp.gauge_err < 1e-12
        @test isfinite(chk.coords.sectional_R0)
        @test isapprox(chk.coords.zorn_norm, M.zorn_field_norm(z); atol=1e-13)
    end

    @testset "10. Dimensionless Conditioning for MeV-Scale Nuclear Hamiltonians (M_nuc = 939 MeV)" begin
        T = NuclearV2.TwistedOrbitsFiveGradedConnection
        z_mev = M.ZornField(22.0, 18.0, (4.5, -3.2, 2.8), (3.8, 2.1, -4.0))
        H_mev = M.build_majorana_zorn_bdg_operator([180.0, -95.0, 210.0], 939.0, z_mev)
        @test norm(H_mev) > 500.0
        Z_slope = ComplexF64[0.2 -0.1im 0.15 0.08;
                             -0.12 0.25 0.05im -0.14;
                             0.07 0.11 -0.18 0.22;
                             0.14 -0.09 0.16 0.05im]
        P_c = T.krein_graph_projector(Z_slope; use_ozaki2=true)
        res = M.dimensionless_modular_surprisal(H_mev; P_core=P_c, max_norm=2.0, use_ozaki2=true)
        @test res.scale > 200.0
        @test res.rel_match_err < 1e-11
        @test res.sym_err < 1e-11
        @test res.gauge_err < 1e-12
        @test res.split.ortho_err < 1e-10
    end
end
