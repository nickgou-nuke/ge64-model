#!/usr/bin/env julia
#=
Heavy Actinide NL3 + Cutoff-Free Separable TMR RHB & GB10 Ozaki-II CRT Scaling
===============================================================================
1. 224Ra (Z=88, N=136) shell-size convergence N_sh=12 -> N_sh=14 (:omega_only).
2. 240Pu (Z=94, N=146, N_sh=14): spherical, normal-deformed GS, and unconstrained
   superdeformed (SD) fission-isomer pocket, with Schur & Dirac SeaGap audits.
3. GB10 Ozaki-II CRT INT8 Tensor-Core verification on converged 240Pu_GS Omega^pi
   Dirac block + N=512, 1024, 2048 Krein-Cayley rotor GEMM scaling vs cuBLAS FP64.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_cylindrical_tmr_rhb_gb10.jl"))

const ACTINIDE_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_actinide_pu240_ra224_report.txt")

function main_actinide()
    lines = String[]
    function logline(s::String)
        println(s); flush(stdout); push!(lines, s)
    end
    t0 = time()

    logline("==================================================================================")
    logline("Heavy Actinide Full-Space NL3+TMR RHB & GB10 Ozaki-II CRT (224Ra & 240Pu)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("Parameters: NL3 + G_TMR=$(G_TMR) MeV·fm³, a=$(A_TMR) fm (ALL E>0 states)")
    logline("==================================================================================")

    # Warmup GPU Ozaki2CRT
    W0 = CUDA.randn(Float64, 256, 256)
    C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=15)
    CUDA.synchronize()

    # 1. 224Ra (Z=88, N=136) Shell-Space Convergence N_sh=12 vs N_sh=14 (:omega_only)
    logline("\n1. 224Ra Octupole Minimum Shell Convergence (N_sh=12 -> N_sh=14, max_omega2=17, :omega_only):")
    logline(@sprintf("   %-14s | %5s | %11s | %7s | %7s | %6s | %11s | %7s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "beta2", "beta3", "r_ch", "Δ_p/Δ_n", "SeaGap", "MaxSchur"))

    r_ra12 = solve_cylindrical_nl3_tmr("224Ra_N12", 88, 136; N_sh=12, max_omega2=17, sym_mode=:omega_only,
                                       beta0=0.20, beta2_seed=0.20, beta3_seed=0.14, N_z=34, N_r=20, N_B=18, max_iter=240)
    logline(@sprintf("   %-14s | %5d | %11.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %7.2f | %8.2e",
                     r_ra12.name, r_ra12.iters, r_ra12.E_tot, r_ra12.beta2, r_ra12.beta3, r_ra12.r_ch,
                     r_ra12.delta_p, r_ra12.delta_n, r_ra12.sea_min, r_ra12.max_schur))

    r_ra14 = solve_cylindrical_nl3_tmr("224Ra_N14", 88, 136; N_sh=14, max_omega2=17, sym_mode=:omega_only,
                                       beta0=0.20, beta2_seed=0.20, beta3_seed=0.14, N_z=34, N_r=20, N_B=18, max_iter=360)
    logline(@sprintf("   %-14s | %5d | %11.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %7.2f | %8.2e",
                     r_ra14.name, r_ra14.iters, r_ra14.E_tot, r_ra14.beta2, r_ra14.beta3, r_ra14.r_ch,
                     r_ra14.delta_p, r_ra14.delta_n, r_ra14.sea_min, r_ra14.max_schur))

    dE_ra = r_ra14.E_tot - r_ra12.E_tot
    logline(@sprintf("   Shell gain ΔE(N_sh=14 - N_sh=12) = %+.3f MeV | β₃=%+.4f -> %+.4f",
                     dE_ra, r_ra12.beta3, r_ra14.beta3))
    for r in (r_ra12, r_ra14)
        @assert abs(r.int_rp - 88.0) < 1e-8 && abs(r.int_rn - 136.0) < 1e-8
        @assert r.max_schur < 1e-10 && r.sea_min > 150.0
        @assert abs(r.beta3) > 0.03 && r.beta2 > 0.10
    end

    # 2. 240Pu (Z=94, N=146, N_sh=14): Spherical, Deformed GS, & Superdeformed Isomer Pocket
    logline("\n2. 240Pu Shape & Fission-Isomer Pocket (N_sh=14, max_omega2=17, :omega_pi):")
    logline(@sprintf("   %-14s | %5s | %11s | %6s | %7s | %6s | %11s | %7s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta2", "r_ch", "Δ_p/Δ_n", "SeaGap", "MaxSchur"))

    r_pu_sph = solve_cylindrical_nl3_tmr("240Pu_b0_seed", 94, 146; N_sh=14, max_omega2=17, sym_mode=:omega_pi,
                                         beta0=0.0, beta2_seed=0.0, N_z=36, N_r=20, N_B=18, max_iter=240)
    logline(@sprintf("   %-14s | %5d | %11.3f | %6.3f | %+7.4f | %6.3f | %5.3f/%5.3f | %7.2f | %8.2e",
                     r_pu_sph.name, r_pu_sph.iters, r_pu_sph.E_tot, r_pu_sph.B_per_A, r_pu_sph.beta2,
                     r_pu_sph.r_ch, r_pu_sph.delta_p, r_pu_sph.delta_n, r_pu_sph.sea_min, r_pu_sph.max_schur))

    r_pu_gs = solve_cylindrical_nl3_tmr("240Pu_GS", 94, 146; N_sh=14, max_omega2=17, sym_mode=:omega_pi,
                                        beta0=0.28, beta2_seed=0.28, N_z=36, N_r=20, N_B=18, max_iter=240)
    logline(@sprintf("   %-14s | %5d | %11.3f | %6.3f | %+7.4f | %6.3f | %5.3f/%5.3f | %7.2f | %8.2e",
                     r_pu_gs.name, r_pu_gs.iters, r_pu_gs.E_tot, r_pu_gs.B_per_A, r_pu_gs.beta2,
                     r_pu_gs.r_ch, r_pu_gs.delta_p, r_pu_gs.delta_n, r_pu_gs.sea_min, r_pu_gs.max_schur))

    r_pu_sd = solve_cylindrical_nl3_tmr("240Pu_SD", 94, 146; N_sh=14, max_omega2=17, sym_mode=:omega_pi,
                                        beta0=0.68, beta2_seed=0.72, N_z=36, N_r=20, N_B=18, max_iter=240)
    logline(@sprintf("   %-14s | %5d | %11.3f | %6.3f | %+7.4f | %6.3f | %5.3f/%5.3f | %7.2f | %8.2e",
                     r_pu_sd.name, r_pu_sd.iters, r_pu_sd.E_tot, r_pu_sd.B_per_A, r_pu_sd.beta2,
                     r_pu_sd.r_ch, r_pu_sd.delta_p, r_pu_sd.delta_n, r_pu_sd.sea_min, r_pu_sd.max_schur))

    dE_sd_gs = r_pu_sd.E_tot - r_pu_gs.E_tot
    logline(@sprintf("   240Pu Basis-Consistency |ΔE(b0=0 - b0=0.28)| = %.3f MeV | SD Exc (E_SD - E_GS) = %+.3f MeV",
                     abs(r_pu_sph.E_tot - r_pu_gs.E_tot), dE_sd_gs))

    for r in (r_pu_sph, r_pu_gs, r_pu_sd)
        @assert abs(r.int_rp - 94.0) < 1e-8 && abs(r.int_rn - 146.0) < 1e-8
        @assert r.max_schur < 1e-10 && r.sea_min > 150.0
    end
    @assert abs(r_pu_gs.beta2 - r_pu_sph.beta2) < 0.02 && abs(r_pu_gs.E_tot - r_pu_sph.E_tot) < 1.5
    @assert 0.20 < r_pu_gs.beta2 < 0.38
    @assert r_pu_sd.beta2 > 0.55 && dE_sd_gs > 5.0

    # 3. GB10 Ozaki-II CRT Block Verification on 240Pu_GS + Actinide Rotor Scaling
    verify_gb10_ozaki_on_block(r_pu_gs, logline)

    logline("\n5. GB10 Ozaki-II CRT INT8 vs cuBLAS FP64 Scaling on Doubled-Real Krein Matrices:")
    logline(@sprintf("   %-6s | %11s | %11s | %8s | %10s",
                     "Dim N", "FP64 TFLOPS", "CRT TFLOPS", "Speedup", "RelErr"))
    rng = MersenneTwister(24094)
    for N_mat in (512, 1024, 2048)
        A_h = randn(rng, Float64, N_mat, N_mat) ./ sqrt(Float64(N_mat))
        B_h = randn(rng, Float64, N_mat, N_mat) ./ sqrt(Float64(N_mat))
        dA = CuMatrix{Float64}(A_h)
        dB = CuMatrix{Float64}(B_h)
        dC_fp = CUDA.zeros(Float64, N_mat, N_mat)
        dC_crt = CUDA.zeros(Float64, N_mat, N_mat)

        # Warmup
        mul!(dC_fp, dA, dB); Ozaki2CRT.crt_dgemm!(dC_crt, dA, dB; num_moduli=15); CUDA.synchronize()

        reps = N_mat == 2048 ? 6 : 12
        t_fp0 = time()
        for _ in 1:reps
            mul!(dC_fp, dA, dB)
        end
        CUDA.synchronize()
        dt_fp = (time() - t_fp0) / reps

        t_c0 = time()
        for _ in 1:reps
            Ozaki2CRT.crt_dgemm!(dC_crt, dA, dB; num_moduli=15)
        end
        CUDA.synchronize()
        dt_crt = (time() - t_c0) / reps

        flops = 2.0 * Float64(N_mat)^3
        tf_fp = flops / (dt_fp * 1e12)
        tf_crt = flops / (dt_crt * 1e12)
        rel_e = norm(dC_crt .- dC_fp) / max(norm(dC_fp), 1e-30)
        logline(@sprintf("   %-6d | %11.3f | %11.3f | %7.2fx | %10.2e",
                         N_mat, tf_fp, tf_crt, dt_fp / dt_crt, rel_e))
        @assert rel_e < 1e-14 "Ozaki-II CRT error too large at N=$N_mat: $rel_e"
    end

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_ACTINIDE_PU240_RA224_CHECKS_PASSED")
    mkpath(dirname(ACTINIDE_REPORT_PATH))
    write(ACTINIDE_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", ACTINIDE_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_actinide()
end
