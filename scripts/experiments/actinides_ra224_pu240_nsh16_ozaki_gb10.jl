#!/usr/bin/env julia
#=
Step 1: Full-Space Heavy Actinides (224Ra & 240Pu at N_sh = 16) NL3 + TMR RHB
and GB10 Ozaki-II INT8 CRT Verification.
Reuses `solve_cylindrical_nl3_tmr` and `verify_gb10_ozaki_on_block` from
`dirac_walecka_cylindrical_tmr_rhb_gb10.jl`.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_cylindrical_tmr_rhb_gb10.jl"))

const ACTINIDES_REPORT_PATH = joinpath(@__DIR__, "runs", "actinides_ra224_pu240_nsh16_ozaki_report.txt")

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Full-Space Heavy Actinides (224Ra, 240Pu at N_sh = 16): NL3+TMR RHB & Ozaki-II CRT")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warmup GPU Ozaki-II CRT kernel
    W0 = CUDA.randn(Float64, 256, 256)
    C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=15)
    CUDA.synchronize()

    logline("\n--- 1. Self-Consistent Cylindrical NL3+TMR RHB at N_sh = 16, max_omega2 = 19, N_z = 36, N_r = 20 ---")
    logline(@sprintf("   %-12s | %-10s | %5s | %11s | %6s | %7s | %7s | %6s | %11s | %8s | %8s",
                     "Nucleus", "SymMode", "Iters", "E_tot(MeV)", "B/A", "beta2", "beta3", "r_ch", "Δ_p/Δ_n", "∫ρ_s/A", "MaxSchur"))

    r_ra_refl = solve_cylindrical_nl3_tmr("224Ra_refl", 88, 136;
                                          N_sh=16, max_omega2=19, sym_mode=:omega_pi,
                                          beta0=0.20, beta2_seed=0.20, beta3_seed=0.0,
                                          N_z=36, N_r=20, max_iter=240, use_diis=true)
    logline(@sprintf("   %-12s | %-10s | %5d | %11.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.5f | %8.2e",
                     r_ra_refl.name, String(r_ra_refl.sym_mode), r_ra_refl.iters, r_ra_refl.E_tot, r_ra_refl.B_per_A,
                     r_ra_refl.beta2, r_ra_refl.beta3, r_ra_refl.r_ch, r_ra_refl.delta_p, r_ra_refl.delta_n,
                     r_ra_refl.krein_ratio, r_ra_refl.max_schur))

    r_ra_oct = solve_cylindrical_nl3_tmr("224Ra_oct", 88, 136;
                                         N_sh=16, max_omega2=19, sym_mode=:omega_only,
                                         beta0=0.20, beta2_seed=0.20, beta3_seed=0.14,
                                         N_z=36, N_r=20, max_iter=240, use_diis=true)
    logline(@sprintf("   %-12s | %-10s | %5d | %11.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.5f | %8.2e",
                     r_ra_oct.name, String(r_ra_oct.sym_mode), r_ra_oct.iters, r_ra_oct.E_tot, r_ra_oct.B_per_A,
                     r_ra_oct.beta2, r_ra_oct.beta3, r_ra_oct.r_ch, r_ra_oct.delta_p, r_ra_oct.delta_n,
                     r_ra_oct.krein_ratio, r_ra_oct.max_schur))

    r_pu_gs = solve_cylindrical_nl3_tmr("240Pu_gs", 94, 146;
                                        N_sh=16, max_omega2=19, sym_mode=:omega_pi,
                                        beta0=0.28, beta2_seed=0.28, beta3_seed=0.0,
                                        N_z=36, N_r=20, max_iter=240, use_diis=true)
    logline(@sprintf("   %-12s | %-10s | %5d | %11.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.5f | %8.2e",
                     r_pu_gs.name, String(r_pu_gs.sym_mode), r_pu_gs.iters, r_pu_gs.E_tot, r_pu_gs.B_per_A,
                     r_pu_gs.beta2, r_pu_gs.beta3, r_pu_gs.r_ch, r_pu_gs.delta_p, r_pu_gs.delta_n,
                     r_pu_gs.krein_ratio, r_pu_gs.max_schur))

    r_pu_sd = solve_cylindrical_nl3_tmr("240Pu_sd", 94, 146;
                                        N_sh=16, max_omega2=19, sym_mode=:omega_pi,
                                        beta0=0.75, beta2_seed=0.75, beta3_seed=0.0,
                                        N_z=36, N_r=20, max_iter=240, use_diis=true)
    logline(@sprintf("   %-12s | %-10s | %5d | %11.3f | %6.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.5f | %8.2e",
                     r_pu_sd.name, String(r_pu_sd.sym_mode), r_pu_sd.iters, r_pu_sd.E_tot, r_pu_sd.B_per_A,
                     r_pu_sd.beta2, r_pu_sd.beta3, r_pu_sd.r_ch, r_pu_sd.delta_p, r_pu_sd.delta_n,
                     r_pu_sd.krein_ratio, r_pu_sd.max_schur))

    # Physics & numerical assertions
    for (r, Zt, Nt) in ((r_ra_refl, 88, 136), (r_ra_oct, 88, 136), (r_pu_gs, 94, 146), (r_pu_sd, 94, 146))
        @assert r.max_schur < 1e-10 "$(r.name) Schur residual too large: $(r.max_schur)"
        @assert abs(r.int_rp - Zt) < 1e-7 "$(r.name) proton particle-number error: $(abs(r.int_rp - Zt))"
        @assert abs(r.int_rn - Nt) < 1e-7 "$(r.name) neutron particle-number error: $(abs(r.int_rn - Nt))"
    end
    @assert abs(r_ra_oct.beta3) > 0.08 "Expected octupole minimum beta3 > 0.08 in 224Ra_oct, got $(r_ra_oct.beta3)"
    @assert r_ra_oct.beta2 > 0.14 "Expected beta2 > 0.14 in 224Ra_oct, got $(r_ra_oct.beta2)"
    @assert r_ra_oct.E_tot < r_ra_refl.E_tot "Expected 224Ra_oct below reflection-symmetric minimum"
    @assert 0.22 < r_pu_gs.beta2 < 0.36 "Expected prolate 240Pu_gs beta2 in (0.22, 0.36), got $(r_pu_gs.beta2)"
    @assert r_pu_sd.beta2 > 0.55 && r_pu_sd.E_tot > r_pu_gs.E_tot "Expected superdeformed fission isomer in 240Pu_sd (beta2=$(r_pu_sd.beta2), E=$(r_pu_sd.E_tot))"

    # AME2020 experimental comparison & fission-isomer excitation
    E_ame_ra224 = -1720.301
    E_ame_pu240 = -1813.455
    dE_oct_ra = r_ra_refl.E_tot - r_ra_oct.E_tot
    E_sd_exc = r_pu_sd.E_tot - r_pu_gs.E_tot
    logline("\n--- 2. AME2020 Binding Energy & Deformation/Fission-Isomer Benchmarks ---")
    logline(@sprintf("  224Ra_oct : E=%.3f MeV (AME2020=%.3f, Δ=%.3f MeV) | ΔE_oct=%.3f MeV | r_skin=%.3f fm",
                     r_ra_oct.E_tot, E_ame_ra224, r_ra_oct.E_tot - E_ame_ra224, dE_oct_ra, r_ra_oct.r_skin))
    logline(@sprintf("  240Pu_gs  : E=%.3f MeV (AME2020=%.3f, Δ=%.3f MeV) | beta2=%+.4f | r_ch=%.3f fm | r_skin=%.3f fm",
                     r_pu_gs.E_tot, E_ame_pu240, r_pu_gs.E_tot - E_ame_pu240, r_pu_gs.beta2, r_pu_gs.r_ch, r_pu_gs.r_skin))
    logline(@sprintf("  240Pu_sd  : E=%.3f MeV | E_x(SD)=%.3f MeV above GS | beta2=%+.4f | Δ_p/Δ_n=%.3f/%.3f",
                     r_pu_sd.E_tot, E_sd_exc, r_pu_sd.beta2, r_pu_sd.delta_p, r_pu_sd.delta_n))

    # 3. GB10 Ozaki-II CRT Block Verification on 224Ra_oct and 240Pu_gs
    logline("\n--- 3. GB10 Ozaki-II CRT Block Checks (224Ra_oct & 240Pu_gs, N_sh=16) ---")
    verify_gb10_ozaki_on_block(r_ra_oct, logline)
    verify_gb10_ozaki_on_block(r_pu_gs, logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_ACTINIDES_RA224_PU240_NSH16_OZAKI_PASSED")
    mkpath(dirname(ACTINIDES_REPORT_PATH))
    write(ACTINIDES_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", ACTINIDES_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
