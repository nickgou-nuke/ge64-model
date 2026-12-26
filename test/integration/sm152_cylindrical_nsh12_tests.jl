# SPDX-License-Identifier: Apache-2.0
using Test
using Printf
using NuclearV2
using NuclearV2.CylindricalNL3RHB

@testset "Large-Basis Rare-Earth 152Sm (Z=62, N=90) CylindricalNL3RHB N_sh=12" begin
    println("\n=== 152Sm (Z=62, N=90) CYLINDRICAL NL3+TMR RHB (N_sh=12, CPU) ===")
    @printf("%-16s | %5s | %4s | %10s | %6s | %6s | %6s | %6s | %6s\n",
            "Config", "Conv", "Iter", "E_tot(MeV)", "B/A", "beta2", "r_ch", "del_p", "del_n")
    println("-"^92)

    results = NamedTuple[]
    for b0 in (0.0, 0.25, 0.45)
        sol = solve_cylindrical_nl3_tmr(
            "152Sm_b$(b0)", 62, 90;
            N_sh=12, beta2_seed=b0,
            use_diis=true, use_gpu=false, max_iter=300,
        )
        @printf("%-16s | %5s | %4d | %10.3f | %6.3f | %6.3f | %6.3f | %6.3f | %6.3f\n",
                sol.name, string(sol.converged), sol.iters, sol.E_tot,
                sol.B_per_A, sol.beta2, sol.r_ch, sol.delta_p, sol.delta_n)
        @test isfinite(sol.E_tot)
        @test sol.converged
        if b0 > 0.0
            @test sol.beta2 > 0.20
        end
        push!(results, (name=sol.name, b0=b0, E_tot=sol.E_tot, beta2=sol.beta2, converged=sol.converged))
    end
end
