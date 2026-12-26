# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Printf
using NuclearV2
using NuclearV2.TriaxialNL3RHB
using NuclearV2.TwistedOrbitsFiveGradedConnection
using NuclearV2.ChiralBirefringentLaxBridge
using NuclearV2.ChiralDropletLaxGrassmannianBridge

@testset "Stress Test #1: Drip-Line O (16->22->24) & 64Ge Quadrupole Sweep" begin
    println("\n=== 1. Drip-Line Oxygen Chain (16O -> 22O -> 24O, Z=8) ===")
    @printf("%-12s | %5s | %9s | %7s | %7s | %7s | %9s | %9s | %9s\n",
            "Nucleus", "conv", "E_tot", "lam_n", "delta_n", "m_biref", "disp_err", "lax_tang", "osp_idem")
    println("-"^95)

    for (name, N_nuc) in [("16O_sph", 8), ("22O_sph", 14), ("24O_dripline", 16)]
        sol = solve_triaxial_3d_nl3_tmr(
            name, 8, N_nuc;
            beta_target=0.0, gamma_deg_target=0.0, C2=0.001,
            N_sh=5, N_B=16, N_1d=20, include_uehling=true,
            use_gpu=false, max_iter=350,
        )
        @test sol.converged
        res = build_nucleus_supergrassmannian_from_rhb(sol; max_modes_per_block=2, dim_B=4)
        ev = evolve_nucleus_supergrassmannian_model(res.model, 0.04; nsteps=3)

        b = res.model.state.bundle
        f = b.orbit_base
        rep = b.stabilizer
        n_dim = size(f.H, 1)
        Id = Matrix{Float64}(I, n_dim, n_dim)
        P_p = real.(f.P_p)
        P_n = real.(f.P_c)
        H_p = real.(0.5 .* (f.H .+ f.H')) .+ (8.0 / (8.0 + N_nuc)) .* real.(0.5 .* (rep.Jz .+ rep.Jz'))
        H_n = real.(0.5 .* (f.H .+ f.H')) .+ (Float64(N_nuc) / (8.0 + N_nuc)) .* real.(0.5 .* (rep.Jx .+ rep.Jx'))
        np, nm, mb = extract_birefringent_indices(P_p, P_n, H_p, H_n)
        disp = birefringent_sqrt_dirac_dispersion(np, nm, mb)
        @test disp.disp_err < 1e-12

        X_def = real.(0.5 .* (rep.Jx .+ rep.Jx'))
        X_inc = X_def .- (tr(X_def) / n_dim) .* Id
        st = ChiralBirefringentBridgeState(
            Matrix{ComplexF64}(P_p .+ P_n),
            Matrix{ComplexF64}(0.5 .* (H_p .+ H_n)),
            Matrix{ComplexF64}(f.H),
            Matrix{ComplexF64}(rep.Jx),
            np, nm, mb,
        )
        chk = verify_bridge_identities(st, ComplexF64.(rep.Jy), X_inc; gamma=0.1)
        @test chk.dispersive_residual < 1e-12
        @test chk.vorticity_residual < 1e-12
        @test chk.lax_tangent_residual < 1e-12
        @test chk.casimir_trace_drift < 1e-12
        @test chk.droplet_recon_err < 1e-12
        @test ev.osp_idem_err < 1e-10

        lam_n = hasproperty(sol, :lambda_n) ? Float64(sol.lambda_n) : (hasproperty(sol, :lam_n) ? Float64(sol.lam_n) : NaN)
        dn = hasproperty(sol, :delta_n) ? Float64(sol.delta_n) : 0.0
        @printf("%-12s | %5s | %9.3f | %7.3f | %7.3f | %7.4f | %9.2e | %9.2e | %9.2e\n",
                name, string(sol.converged), sol.E_tot, lam_n, dn, mb,
                chk.dispersive_residual, chk.lax_tangent_residual, ev.osp_idem_err)
    end

    println("\n=== 2. Quadrupole-Constrained 64Ge Sweep (beta2 in [-0.30, +0.40]) ===")
    @printf("%-14s | %5s | %9s | %7s | %8s | %9s | %9s | %9s\n",
            "Point", "conv", "E_tot", "m_biref", "|Sigma|", "E_shell", "lax_tang", "osp_idem")
    println("-"^90)

    for beta2 in (-0.30, -0.15, 0.0, 0.22, 0.40)
        lbl = @sprintf("64Ge_b%+0.2f", beta2)
        sol = solve_triaxial_3d_nl3_tmr(
            lbl, 32, 32;
            beta_target=beta2, gamma_deg_target=(beta2 < 0 ? 60.0 : 0.0), C2=0.001,
            N_sh=5, N_B=16, N_1d=20, include_uehling=true,
            use_gpu=false, max_iter=350,
        )
        @test sol.converged
        res = build_nucleus_supergrassmannian_from_rhb(sol; max_modes_per_block=2, dim_B=4)
        ev = evolve_nucleus_supergrassmannian_model(res.model, 0.04; nsteps=3)

        b = res.model.state.bundle
        f = b.orbit_base
        rep = b.stabilizer
        n_dim = size(f.H, 1)
        Id = Matrix{Float64}(I, n_dim, n_dim)
        P_p = real.(f.P_p)
        P_n = real.(f.P_c)
        P_tot = P_p .+ P_n
        Q_cav = Id .- P_tot
        H_p = real.(0.5 .* (f.H .+ f.H')) .+ 0.5 .* real.(0.5 .* (rep.Jz .+ rep.Jz'))
        H_n = real.(0.5 .* (f.H .+ f.H')) .+ 0.5 .* real.(0.5 .* (rep.Jx .+ rep.Jx'))
        H_avg = 0.5 .* (H_p .+ H_n)
        np, nm, mb = extract_birefringent_indices(P_p, P_n, H_p, H_n)

        # Strutinsky (P, Q) shell energy
        rho_comm = 0.6 .* P_tot .+ 0.2 .* Q_cav
        E_shell = tr(Q_cav * rho_comm * Q_cav * H_avg)

        X_def = real.(0.5 .* (rep.Jx .+ rep.Jx')) .+ abs(beta2) .* real.(0.5 .* (f.H .+ f.H'))
        X_inc = X_def .- (tr(X_def) / n_dim) .* Id
        drop = ChiralBirefringentLaxBridge.incompressible_droplet_decomposition(X_inc)
        st = ChiralBirefringentBridgeState(
            Matrix{ComplexF64}(P_tot),
            Matrix{ComplexF64}(H_avg),
            Matrix{ComplexF64}(f.H),
            Matrix{ComplexF64}(rep.Jx),
            np, nm, mb,
        )
        chk = verify_bridge_identities(st, ComplexF64.(rep.Jy), X_inc; gamma=0.1)
        @test chk.dispersive_residual < 1e-12
        @test chk.lax_tangent_residual < 1e-12
        @test chk.droplet_recon_err < 1e-12
        @test ev.osp_idem_err < 1e-10

        @printf("%-14s | %5s | %9.3f | %7.4f | %8.4f | %9.4f | %9.2e | %9.2e\n",
                lbl, string(sol.converged), sol.E_tot, mb, norm(drop.Sigma_shear),
                E_shell, chk.lax_tangent_residual, ev.osp_idem_err)
    end
end
