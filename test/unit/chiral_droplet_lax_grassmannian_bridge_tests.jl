# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2
using NuclearV2.ChiralDropletLaxGrassmannianBridge
using NuclearV2.NavierMadelungBohmClosure
using NuclearV2.ArnoldSDiffNuclearDroplet
using NuclearV2.ConformalScaleAnomalyDropletRG

@testset "ChiralDropletLaxGrassmannianBridge Unit Tests" begin
    @testset "1. Birefringent (n+, n-) sqrt-Dirac Dispersion" begin
        for (kp, km, mb) in [(0.55, 0.45, 0.12), (0.8, 0.8, 0.0), (1.2, 0.3, -0.45)]
            d = birefringent_sqrt_dirac_dispersion(kp, km, mb)
            @test d.ok
            @test d.disp_err < 1e-13
            @test d.det_err < 1e-13
            @test d.tr_err < 1e-13
            @test d.gap_sq ≈ (0.5 * (kp + km))^2 + mb^2 atol=1e-14
        end
    end

    @testset "2. Peirce-Madelung Chiral Schrodinger Split (N+, N-)" begin
        P = peirce_projector(4)
        A = ComplexF64[0.1 0.3+0.1im -0.2 0.4; 0.2 -0.1 0.5 0.1im; -0.3 0.2 0.4 0.2; 0.1 0.0 -0.2 0.3]
        C = ComplexF64[0.2 -0.1 0.3 0.0; 0.4+0.2im 0.1 -0.2 0.3; -0.1 0.5 0.2 0.1im; 0.3 -0.2 0.1 0.4]
        Z = ComplexF64[0.2 0.1 -0.1 0.3; 0.1 0.4 0.2 -0.2; -0.3 0.2 0.1 0.0; 0.2 -0.1 0.3 0.5]
        sp = ns_madelung_chiral_split(P, A, C, Z)
        @test norm(sp.real_split) < 1e-12
        @test norm(sp.imag_split) < 1e-12
        @test norm(sp.vel_plus) < 1e-12
        @test norm(sp.vel_minus) < 1e-12
        @test norm(bohm_momentum_closure(P, A, C)[1]) < 1e-12
        @test norm(bohm_vorticity_closure(P, A, C)[1]) < 1e-12
    end

    @testset "3. Arnold SDiff Droplet Cartan Split & Conformal Contact Law" begin
        A_drop = [0.2 -0.5 0.3; 0.5 -0.1 -0.4; -0.3 0.4 -0.1]
        om, S = sl3_cartan_split(A_drop)
        @test abs(frob_inner(om, S)) < 1e-14
        @test abs(tr(S)) < 1e-14
        eq = metriplectic_dilation_rotation(0.0, 0.0, Matrix{Float64}(I, 3, 3), om)
        @test contact_implies_trace_free(0.0, eq)
        rg = droplet_rg_flow(1.2, 0.4, 0.5)
        @test rg.anomaly ≈ -0.4 * 0.5^2 atol=1e-14
        @test rg.turnover ≈ 1.2 / 0.8 atol=1e-14

        df = incompressible_droplet_decomposition(A_drop)
        @test df.recon_err < 1e-13
        @test df.skew_err < 1e-13
        @test df.traceless_err < 1e-13
        @test df.is_incompressible

        A_comp = A_drop .+ 0.2 .* Matrix{Float64}(I, 3, 3)
        dfc = incompressible_droplet_decomposition(A_comp)
        @test dfc.recon_err < 1e-13
        @test !dfc.is_incompressible
    end

    @testset "4. Metriplectic Double-Bracket Dissipation Inequality" begin
        P = peirce_projector(4)
        H0 = ComplexF64[1.0 0.2-0.1im 0.3 0.0; 0.2+0.1im -0.5 0.1 0.2; 0.3 0.1 0.4 -0.3im; 0.0 0.2 0.3im 0.8]
        diss = metriplectic_double_bracket_step(P, H0, 0.15)
        @test diss.dissipation_identity_err < 1e-12
        @test diss.is_dissipative
        @test diss.energy_rate < 0.0
    end

    @testset "5. McWeeny Quadratic Purification & Metriplectic-McWeeny Step" begin
        P = peirce_projector(4)
        H0 = ComplexF64[1.0 0.2-0.1im 0.3 0.0; 0.2+0.1im -0.5 0.1 0.2; 0.3 0.1 0.4 -0.3im; 0.0 0.2 0.3im 0.8]
        P_pert = P .+ 0.04 .* (H0 .- H0' * 0.0) .* 0.01
        P_pert = 0.5 .* (P_pert .+ P_pert')
        P_pur = mcweeny_purify(P_pert; passes=3)
        @test norm(P_pur * P_pur - P_pur) < 1e-13

        E0 = real(tr(P * H0))
        st = metriplectic_mcweeny_step(P, H0, 0.12; passes=3)
        E1 = real(tr(st.P * H0))
        @test st.idem_err < 1e-13
        @test st.tr_drift < 1e-4
        @test E1 < E0

        bm = bch4_mcweeny_step(P, H0, 0.25; passes=2)
        E_bm = real(tr(bm.P * H0))
        @test bm.idem_err < 1e-13
        @test bm.tr_drift < 1e-10
        @test E_bm < E0
    end
end
