# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Printf
using NuclearV2
using NuclearV2.CylindricalNL3RHB

@testset "152Sm (Z=62, N=90) CylindricalNL3RHB N_sh=12 Adiabatic Hybrid Continuation" begin
    println("\n=== 152Sm (Z=62, N=90) CylindricalNL3RHB (N_sh=12, use_hybrid_grassmannian=true) ===")
    @printf("%-16s | %5s | %6s | %10s | %8s | %8s | %8s\n",
            "Point", "conv", "iters", "E_tot", "beta2", "delta_p", "delta_n")
    println("-"^78)

    results = NamedTuple[]
    prev_fields = nothing
    for b2 in (0.0, 0.20, 0.32, 0.45, 0.60)
        lbl = @sprintf("152Sm_b%.2f", b2)
        sol = solve_cylindrical_nl3_tmr(
            lbl, 62, 90;
            N_sh=12, max_omega2=15,
            beta0=b2, beta2_seed=b2,
            max_iter=200, tol=2e-6,
            include_uehling=true,
            use_hybrid_grassmannian=true,
            bch_warmup=15,
            mcweeny_passes=2,
            init_fields=prev_fields,
            use_gpu=false,
        )
        @printf("%-16s | %5s | %6d | %10.3f | %8.4f | %8.4f | %8.4f\n",
                lbl, string(sol.converged), sol.iters, sol.E_tot, sol.beta2, sol.delta_p, sol.delta_n)
        @test isfinite(sol.E_tot)
        if b2 == 0.0
            # Verify converged or well-relaxed physical prolate state
            @test sol.E_tot < -1245.0
        end
        prev_fields = (; sig_t=sol.sig_t, ome_0=sol.ome_0, rho_0=sol.rho_0, V_C=sol.V_C)
        push!(results, (; b2, sol))
    end

    # Direct verification of CylindricalNL3RHB.hybrid_bch4_anderson_step!
    H_blk = Diagonal(vcat(range(-40.0, -5.0; length=16), range(2.0, 30.0; length=16))) |> Matrix{Float64}
    H_blk[16, 17] = 1.2; H_blk[17, 16] = 1.2
    P_diag = Diagonal(vcat(ones(Float64, 16), zeros(Float64, 16))) |> Matrix{Float64}
    A_s = zeros(Float64, 32, 32); A_s[16, 17] = 0.25; A_s[17, 16] = -0.25
    R = P_diag .+ 0.25 .* (A_s * P_diag - P_diag * A_s)
    for _ in 1:3
        R2 = R * R
        R = 3.0 .* R2 .- 2.0 .* (R2 * R)
    end
    E0 = real(tr(R * H_blk))
    R_prev = nothing; F_prev = nothing
    for it in 1:30
        step = CylindricalNL3RHB.hybrid_bch4_anderson_step!(R, R_prev, F_prev, H_blk, it; bch_warmup=15, gamma0=1.2, mcweeny_passes=2)
        R, R_prev, F_prev = step.R, step.R_prev, step.F_prev
    end
    @test norm(R * R .- R) < 1e-13
    @test real(tr(R * H_blk)) <= E0 + 1e-12
end
