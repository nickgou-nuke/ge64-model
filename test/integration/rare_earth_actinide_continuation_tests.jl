# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Printf
using NuclearV2
using NuclearV2.CylindricalNL3RHB

@testset "Rare-Earth (152Sm) & Actinide (240Pu) Hybrid BCH4->And1 Continuation" begin
    @testset "1. 152Sm (Z=62, N=90, N_sh=12) Hybrid Grassmannian Sweep" begin
        println("\n=== 152Sm (N_sh=12, use_hybrid_grassmannian=true) ===")
        @printf("%-8s | %-5s | %-5s | %-11s | %-8s\n",
                "beta2_in", "conv", "iters", "E_tot(MeV)", "beta2")
        println("-"^48)
        for b2 in (0.00, 0.30)
            res = CylindricalNL3RHB.solve_cylindrical_nl3_tmr(
                @sprintf("152Sm_b%.2f", b2), 62, 90;
                N_sh=12, beta2_seed=b2,
                use_hybrid_grassmannian=true, bch_warmup=15, mcweeny_passes=2,
                max_iter=120, return_orbitals=(b2 == 0.30),
            )
            @test isfinite(res.E_tot)
            @test isfinite(res.beta2)
            @printf("%8.2f | %-5s | %5d | %11.4f | %8.4f\n",
                    b2, string(res.converged), res.iters, res.E_tot, res.beta2)
        end
    end

    @testset "2. Direct hybrid_bch4_anderson_step! on Live 152Sm (N_sh=12) & 240Pu (N_sh=14) Blocks" begin
        for (nuc, Z_nuc, N_nuc, N_sh_val) in [("152Sm", 62, 90, 12), ("240Pu", 94, 146, 14)]
            grid = CylindricalNL3RHB.build_aniso_cylindrical_grid(Z_nuc + N_nuc; beta0=0.25, N_z=24, N_r=14)
            blocks = CylindricalNL3RHB.build_symmetry_blocks(grid; N_sh=N_sh_val, max_omega2=7, sym_mode=:omega_pi)
            blk = blocks[1]
            H = 0.5 .* (blk.H_kin .+ blk.H_kin')
            dim = size(H, 1)
            F = eigen(Symmetric(H))
            pos = findall(>(0.0), F.values)
            nocc = min(length(pos), max(2, blk.nu ÷ 2))
            Vseed = F.vectors[:, pos[1:nocc]]
            R = 0.5 .* (Vseed * Vseed' .+ (Vseed * Vseed')')
            # Add non-commuting off-diagonal residual coupling so [R, H] != 0
            Voff = [sin(0.17 * i + 0.23 * j) for i in 1:dim, j in 1:dim]
            H_pert = H .+ 2.5 .* (Voff .+ Voff')
            R_prev = nothing
            F_prev = nothing
            E0 = real(tr(R * H_pert))
            max_idem = 0.0
            used_anderson = false
            for it in 1:30
                st = CylindricalNL3RHB.hybrid_bch4_anderson_step!(
                    R, R_prev, F_prev, H_pert, it;
                    bch_warmup=10, gamma0=1.2, mcweeny_passes=2,
                )
                R = st.R
                R_prev = st.R_prev
                F_prev = st.F_prev
                used_anderson |= !st.used_bch
                max_idem = max(max_idem, norm(R * R .- R))
            end
            Ef = real(tr(R * H_pert))
            @test max_idem < 1e-13
            @test Ef < E0
            @test used_anderson
            @printf("%s (N_sh=%d, block dim=%d): max_idem=%.2e, dE=%.4f, anderson_active=%s\n",
                    nuc, N_sh_val, dim, max_idem, Ef - E0, string(used_anderson))
        end
    end
end
