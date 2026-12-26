# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2

@testset "Strutinsky (P, Q) Split & Incompressible Droplet Across 16O, 40Ca, 48Ca, 64Ge" begin
    CB = NuclearV2.ChiralBirefringentLaxBridge
    T = NuclearV2.TwistedOrbitsFiveGradedConnection

    nuclei = [
        ("16O", 8, 8, 2),
        ("40Ca", 20, 20, 3),
        ("48Ca", 20, 28, 3),
        ("64Ge", 32, 32, 4),
    ]

    for (name, Z_nuc, N_nuc, n_dim) in nuclei
        @testset "$name ($Z_nuc, $N_nuc)" begin
            bundle = T.build_twisted_orbit_bundle(n_dim, n_dim, n_dim)
            frame = bundle.orbit_base
            rep = bundle.stabilizer
            n = size(frame.H, 1)
            Id = Matrix{Float64}(I, n, n)

            P = real.(frame.P_p)
            Q = Id .- P
            H = real.(0.5 .* (frame.H .+ frame.H')) .+
                (Z_nuc / (Z_nuc + N_nuc)) .* real.(0.5 .* (rep.Jz .+ rep.Jz'))

            # 1. Exact Peirce (P, Q) bulk-cavity-polarization split
            rho_comm = P * 0.65 .+ Q * 0.25
            E_tot = tr(rho_comm * H)
            E_drop = tr(P * rho_comm * P * H)
            E_shell = tr(Q * rho_comm * Q * H)
            E_coup = tr(P * rho_comm * Q * H + Q * rho_comm * P * H)
            @test abs(E_coup) < 1e-12
            @test abs(E_tot - (E_drop + E_shell)) < 1e-12

            # 2. Non-commuting perturbation -> 3-term split + Weyl-shift invariance of traceless delta_rho
            delta_rho = P * (0.1 * (H - (tr(P * H) / max(1.0, tr(P))) .* Id)) * P
            delta_rho = delta_rho .- (tr(delta_rho) / n) .* Id
            @test abs(tr(delta_rho)) < 1e-12
            c_weyl = 2.75
            @test abs(tr(delta_rho * (H + c_weyl .* Id)) - tr(delta_rho * H)) < 1e-12

            # 3. Incompressible droplet decomposition on traceless deformation tensor
            X_deform = real.(0.5 .* (rep.Jx .+ rep.Jx'))
            X_incomp = X_deform .- (tr(X_deform) / n) .* Id
            drop = CB.incompressible_droplet_decomposition(X_incomp)
            @test drop.recon_err < 1e-12
            @test drop.skew_err < 1e-12
            @test drop.traceless_err < 1e-12
            @test drop.is_incompressible

            # 4. Birefringent indices & bridge verification
            H_p = real.(0.5 .* (frame.H .+ frame.H')) .+ (Z_nuc / (Z_nuc + N_nuc)) .* real.(0.5 .* (rep.Jz .+ rep.Jz'))
            H_n = real.(0.5 .* (frame.H .+ frame.H')) .+ (N_nuc / (Z_nuc + N_nuc)) .* real.(0.5 .* (rep.Jx .+ rep.Jx'))
            np, nm, mb = CB.extract_birefringent_indices(P, Q, H_p, H_n)
            state = CB.ChiralBirefringentBridgeState(
                Matrix{ComplexF64}(P),
                Matrix{ComplexF64}(H),
                Matrix{ComplexF64}(frame.H),
                Matrix{ComplexF64}(rep.Jx),
                np, nm, mb,
            )
            res = CB.verify_bridge_identities(state, ComplexF64.(rep.Jy), X_incomp; gamma=0.15)
            @test res.dispersive_residual < 1e-12
            @test res.vorticity_residual < 1e-12
            @test res.lax_tangent_residual < 1e-12
            @test res.casimir_trace_drift < 1e-12
            @test res.dissipation_identity_err < 1e-12
            @test res.is_dissipative
            @test res.droplet_recon_err < 1e-12
            @test res.droplet_traceless_err < 1e-12
            @test res.is_incompressible
        end
    end
end
