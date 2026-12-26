# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2

@testset "ChiralBirefringentLaxBridge (Sqrt-Dirac, Birefringence, Lax & Double Bracket)" begin
    CB = NuclearV2.ChiralBirefringentLaxBridge
    T = NuclearV2.TwistedOrbitsFiveGradedConnection

    @testset "1. Chiral Sqrt(Dirac) Nested Double-Commutator Decoupling" begin
        frame = T.build_five_graded_nuclear_frame(2, 2, 2)
        rep = T.build_little_group_rep(frame)
        Phi = frame.H
        J = rep.Jx
        Z = rep.Jy .+ 0.25 .* frame.Gamma
        sp = CB.chiral_double_commutator_split(Phi, J, Z)
        @test sp.disp_err < 1e-12
        @test sp.vort_err < 1e-12
    end

    @testset "2. Birefringent Chiral Dirac-BdG Dispersion" begin
        Sigma0, v, k, np, nm = 0.35, 1.2, 0.75, 1.6, 1.1
        mb = 0.5 * (np - nm)
        E_plus = Sigma0 + sqrt((v * k)^2 + mb^2)
        @test CB.chiral_bdg_dispersion_residual(E_plus, Sigma0, v, k, np, nm) < 1e-14
        H = CB.chiral_dirac_bdg_matrix(Sigma0, v, k, np, nm)
        M = E_plus .* Matrix{Float64}(I, 2, 2) .- H
        @test abs(M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]) < 1e-14
    end

    @testset "3. Isospectral Lax Flow & Metriplectic Double-Bracket Dissipation" begin
        bundle = T.build_twisted_orbit_bundle(2, 2, 2)
        P = bundle.orbit_base.P_p .+ bundle.orbit_base.P_c
        B = bundle.connection
        lax = CB.lax_flow_tangent_and_invariants(P, B)
        @test lax.tang_err < 1e-12
        @test lax.trace_err < 1e-12

        H = 0.5 .* (bundle.orbit_base.H .+ bundle.orbit_base.H') .+ 0.2 .* (bundle.stabilizer.Jx .+ bundle.stabilizer.Jx')
        diss = CB.metriplectic_double_bracket_dissipation(P, H, 0.5)
        @test diss.rate_match_err < 1e-12
        @test diss.rate <= 1e-12
    end

    @testset "4. Incompressible Droplet Decomposition & Multi-Nucleus Bridge (16O, 40Ca, 48Ca, 64Ge)" begin
        X_incomp = [0.0 0.3 -0.2 0.1;
                    -0.1 0.2 0.4 -0.3;
                    0.5 -0.2 -0.2 0.15;
                    -0.25 0.1 0.05 0.0]
        d_incomp = CB.incompressible_droplet_decomposition(X_incomp)
        @test d_incomp.recon_err < 1e-12
        @test d_incomp.skew_err < 1e-12
        @test d_incomp.traceless_err < 1e-12
        @test d_incomp.is_incompressible

        X_comp = X_incomp .+ 0.25 .* Matrix{Float64}(I, 4, 4)
        d_comp = CB.incompressible_droplet_decomposition(X_comp)
        @test d_comp.recon_err < 1e-12
        @test d_comp.skew_err < 1e-12
        @test d_comp.traceless_err < 1e-12
        @test !d_comp.is_incompressible

        nuclei = [(8, 8, 2), (20, 20, 3), (20, 28, 3), (32, 32, 4)]
        for (Z_nuc, N_nuc, n_dim) in nuclei
            bundle = T.build_twisted_orbit_bundle(n_dim, n_dim, n_dim)
            frame = bundle.orbit_base
            rep = bundle.stabilizer
            P_p = frame.P_p
            P_n = frame.P_c
            H_p = 0.5 .* (frame.H .+ frame.H') .+ (Z_nuc / (Z_nuc + N_nuc)) .* (rep.Jz .+ rep.Jz')
            H_n = 0.5 .* (frame.H .+ frame.H') .+ (N_nuc / (Z_nuc + N_nuc)) .* (rep.Jx .+ rep.Jx')
            np, nm, mb = CB.extract_birefringent_indices(P_p, P_n, H_p, H_n)
            P = P_p .+ P_n
            H = 0.5 .* (H_p .+ H_n)
            state = CB.ChiralBirefringentBridgeState(
                Matrix{ComplexF64}(P),
                Matrix{ComplexF64}(H),
                Matrix{ComplexF64}(frame.H),
                Matrix{ComplexF64}(rep.Jx),
                np, nm, mb,
            )
            Z_op = rep.Jy .+ 0.25 .* frame.Gamma
            res = CB.verify_bridge_identities(state, Z_op, X_incomp; gamma=0.25)
            @test res.dispersive_residual < 1e-12
            @test res.vorticity_residual < 1e-12
            @test res.lax_tangent_residual < 1e-12
            @test res.casimir_trace_drift < 1e-12
            @test res.dissipation_identity_err < 1e-12
            @test res.is_dissipative
            @test res.droplet_recon_err < 1e-12
            @test res.droplet_skew_err < 1e-12
            @test res.droplet_traceless_err < 1e-12
            @test res.is_incompressible

            H_smooth = 0.5 .* (frame.H .+ frame.H')
            st = CB.strutinsky_peirce_shell_droplet_split(P, H, H_smooth)
            @test st.tot_split_err < 1e-12
            @test st.block_trace_err < 1e-12
            @test st.strutinsky_err < 1e-12
            @test st.peirce_ortho_err < 1e-12

            # Weyl volume-shift invariance on incompressible shell fluctuation δρ (tr(δρ) = 0)
            δρ_shell = P .- (tr(P) / size(P, 1)) .* Matrix{ComplexF64}(I, size(P, 1), size(P, 1))
            H_shifted = H .+ 3.75 .* Matrix{ComplexF64}(I, size(P, 1), size(P, 1))
            @test abs(real(tr(δρ_shell * H_shifted)) - real(tr(δρ_shell * H))) < 1e-12

            # Second-order Strutinsky stationarity when Tr(δρ * H_smooth) + Tr(ρ_smooth * δH) == 0
            δH = H .- H_smooth
            ρ_smooth = 0.5 .* (P .+ P')
            # Construct δρ with Tr(δρ * H_smooth) == -Tr(ρ_smooth * δH) via rank-1 shift on I
            # (for unit test check of the algebraic identity)
            δρ = zeros(ComplexF64, size(P, 1), size(P, 1))
            if abs(tr(H_smooth)) > 1e-12
                δρ = (-tr(ρ_smooth * δH) / tr(H_smooth)) .* Matrix{ComplexF64}(I, size(P, 1), size(P, 1))
                lhs_2nd = tr((ρ_smooth .+ δρ) * (H_smooth .+ δH))
                rhs_2nd = tr(ρ_smooth * H_smooth) + tr(δρ * δH)
                @test abs(lhs_2nd - rhs_2nd) < 1e-12
            end
        end
    end

    @testset "5. McWeeny-Purified Metriplectic Avoided-Crossing Sweep (dim=16, 32, 64)" begin
        for dim in (16, 32, 64)
            A = [complex(sin(0.37 * i + 0.19 * j), 0.25 * cos(0.41 * i - 0.29 * j)) for i in 1:dim, j in 1:dim]
            H0 = 0.5 .* (A .+ adjoint(A))
            V = [complex(cos(0.13 * i * j), 0.1 * sin(0.21 * i + j)) for i in 1:dim, j in 1:dim]
            V = 0.5 .* (V .+ adjoint(V))
            P = zeros(ComplexF64, dim, dim)
            for k in 1:(dim ÷ 2); P[k, k] = 1.0; end

            max_idem_err = 0.0
            max_tang_err = 0.0
            max_trace_drift = 0.0
            t0 = time()
            for step in 1:20
                lam = -1.0 + 0.1 * step
                H = H0 .+ lam .* V
                st = CB.metriplectic_mcweeny_step(P, H, 1e-3; passes=2, use_ozaki2=false)
                P = st.P
                bch = CB.bch4_unitary_retract(P, H, 1e-3; passes=2, use_ozaki2=false)
                @test bch.idem_err < 1e-13
                lax = CB.akns_lax_flatness_residual(P, H, 0.25; use_ozaki2=false)
                max_idem_err = max(max_idem_err, st.idem_err)
                max_tang_err = max(max_tang_err, lax.tangent_residual)
                max_trace_drift = max(max_trace_drift, lax.casimir_trace_drift)
            end
            dt_wall = time() - t0
            @test max_idem_err < 1e-13
            @test max_tang_err < 1e-13
            @test max_trace_drift < 1e-14
            @test abs(real(tr(P)) - (dim ÷ 2)) < 1e-12
            println("McWeeny-Metriplectic dim=$dim: wall=$(round(dt_wall; digits=4))s, max_idem_err=$(max_idem_err), max_tang_err=$(max_tang_err), max_trace_drift=$(max_trace_drift)")
        end
    end
end
