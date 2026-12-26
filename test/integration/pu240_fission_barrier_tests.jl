# SPDX-License-Identifier: Apache-2.0
using Test
using CUDA
using LinearAlgebra
using Printf
using NuclearV2
using NuclearV2.CylindricalNL3RHB

const OZ = NuclearV2.Ozaki2.Ozaki2CRT

@testset "240Pu (Z=94, N=146, N_sh=14) Actinide Fission-Barrier & GPU-Resident CRT Propagator" begin
    println("\n=== 240Pu (Z=94, N=146, N_sh=14) FISSION-BARRIER DEFORMATION SWEEP ===")
    @printf("%-8s | %-5s | %-5s | %-11s | %-7s | %-7s | %-10s | %-10s\n",
            "beta2_in", "conv", "iters", "E_tot(MeV)", "beta2", "delta_n", "gpu_wall", "gpu_idem")
    println("-"^84)

    betas = [0.25, 0.45, 0.65, 0.85]
    prev_fields = nothing

    for b2 in betas
        sol = CylindricalNL3RHB.solve_cylindrical_nl3_tmr(
            @sprintf("240Pu_b%.2f", b2), 94, 146;
            N_sh=14, beta2_seed=b2, N_z=28, N_r=16,
            use_diis=true, use_hybrid_grassmannian=true, bch_warmup=15, mcweeny_passes=2,
            init_fields=prev_fields, max_iter=80,
        )
        prev_fields = (sig_t=sol.sig_t, ome_0=sol.ome_0, rho_0=sol.rho_0, V_C=sol.V_C)
        @test isfinite(sol.E_tot)
        @test isfinite(sol.beta2)

        # Extract the first Omega-pi block Hamiltonian & run 20-step GPU-resident CRT BCH-4+McW(2)
        blk = sol.blocks[1]
        H_blk = 0.5 .* (blk.H_kin .+ adjoint(blk.H_kin))
        n = size(H_blk, 1)
        F = eigen(Symmetric(H_blk))
        pos = findall(>(0.0), F.values)
        nocc = min(length(pos), max(2, blk.nu ÷ 2))
        Vseed = F.vectors[:, pos[1:nocc]]
        P0 = 0.5 .* (Vseed * adjoint(Vseed) .+ adjoint(Vseed * adjoint(Vseed)))
        Voff = [0.5 * sin(0.19 * i + 0.23 * j) for i in 1:n, j in 1:n]
        H_pert = (H_blk .+ (Voff .+ adjoint(Voff))) ./ max(1.0, norm(H_blk))

        P_gpu = CuMatrix{Float64}(P0)
        H_gpu = CuMatrix{Float64}(H_pert)
        Om = CUDA.zeros(Float64, n, n)
        c1 = CUDA.zeros(Float64, n, n)
        c2 = CUDA.zeros(Float64, n, n)
        c3 = CUDA.zeros(Float64, n, n)
        c4 = CUDA.zeros(Float64, n, n)
        T1 = CUDA.zeros(Float64, n, n)
        P2 = CUDA.zeros(Float64, n, n)
        P3 = CUDA.zeros(Float64, n, n)

        dcomm!(Out, A, B) = begin
            OZ.crt_dgemm!(Out, A, B; alpha=1.0, beta=0.0, num_moduli=16)
            OZ.crt_dgemm!(T1,  B, A; alpha=1.0, beta=0.0, num_moduli=16)
            Out .-= T1
        end

        dt = 0.08
        t1 = dt; t2 = 0.5 * dt^2; t3 = (1.0 / 6.0) * dt^3; t4 = (1.0 / 24.0) * dt^4
        dcomm!(Om, P_gpu, H_gpu); CUDA.synchronize()

        t0 = time_ns()
        for _ in 1:20
            dcomm!(Om, P_gpu, H_gpu)
            dcomm!(c1, Om, P_gpu)
            dcomm!(c2, Om, c1)
            dcomm!(c3, Om, c2)
            dcomm!(c4, Om, c3)
            @. P_gpu = P_gpu + t1 * c1 + t2 * c2 + t3 * c3 + t4 * c4
            for _ in 1:2
                OZ.crt_dgemm!(P2, P_gpu, P_gpu; alpha=1.0, beta=0.0, num_moduli=16)
                OZ.crt_dgemm!(P3, P2,    P_gpu; alpha=1.0, beta=0.0, num_moduli=16)
                @. P_gpu = 3.0 * P2 - 2.0 * P3
            end
        end
        CUDA.synchronize()
        wall_ms = (time_ns() - t0) / 1e6
        P_out = Array(P_gpu)
        idem = norm(P_out * P_out - P_out)

        @test idem < 1e-13
        @test abs(tr(P_out) - nocc) < 1e-12
        @printf("%8.2f | %-5s | %5d | %11.4f | %7.4f | %7.4f | %7.2f ms | %10.2e\n",
                b2, string(sol.converged), sol.iters, sol.E_tot, sol.beta2, sol.delta_n, wall_ms, idem)
    end
end
