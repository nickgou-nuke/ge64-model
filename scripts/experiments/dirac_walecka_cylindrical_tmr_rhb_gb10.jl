#!/usr/bin/env julia
"""
Symmetry-Adapted Anisotropic Cylindrical NL3 + Tian-Ma-Ring Separable RHB CLI Driver
===================================================================================
Thin wrapper delegating core physics to `NuclearV2.CylindricalNL3RHB`, with optional
CUDA / Ozaki-II CRT block verification when CUDA is loaded and not in CPU-only mode.
"""

using LinearAlgebra
using Printf

const _CYL_CPU_ONLY = get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1"
const _CYL_HAS_CUDA = !_CYL_CPU_ONLY && try
    @eval using CUDA
    if abspath(PROGRAM_FILE) == @__FILE__
        CUDA.allowscalar(false)
    end
    CUDA.functional()
catch
    false
end

if _CYL_HAS_CUDA && !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end

if isdefined(Main, :NuclearV2) && isdefined(Main.NuclearV2, :CylindricalNL3RHB)
    using Main.NuclearV2.CylindricalNL3RHB
else
    if !isdefined(@__MODULE__, :CylindricalNL3RHB)
        include(joinpath(@__DIR__, "src", "NL3RHB", "CylindricalNL3RHB.jl"))
    end
    using .CylindricalNL3RHB
end

const NL3 = CylindricalNL3RHB.NL3
const HBC = CylindricalNL3RHB.HBC
const E2_COUL = CylindricalNL3RHB.E2_COUL
const G_TMR = CylindricalNL3RHB.G_TMR
const A_TMR = CylindricalNL3RHB.A_TMR

const CYL_TMR_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_cylindrical_tmr_rhb_report.txt")

function verify_gb10_ozaki_on_block(res, logline)
    blk = res.blocks[1]
    Sr = -NL3.gsig * HBC .* res.sig_t
    Vp = NL3.gome * HBC .* res.ome_0 .+ NL3.grho * HBC .* res.rho_0 .+ res.V_C
    Mp = NL3.M .+ Sr .+ Vp
    Mm = -(NL3.M .+ Sr) .+ Vp
    H_uu = zeros(Float64, blk.nu, blk.nu)
    blk.nu1 > 0 && (H_uu[1:blk.nu1, 1:blk.nu1] .= blk.U1_grid' * ((res.grid.w2d .* Mp) .* blk.U1_grid))
    blk.nu > blk.nu1 && (H_uu[(blk.nu1 + 1):blk.nu, (blk.nu1 + 1):blk.nu] .= blk.U2_grid' * ((res.grid.w2d .* Mp) .* blk.U2_grid))
    H_ll = zeros(Float64, blk.nl, blk.nl)
    blk.nl1 > 0 && (H_ll[1:blk.nl1, 1:blk.nl1] .= blk.L1_grid' * ((res.grid.w2d .* Mm) .* blk.L1_grid))
    blk.nl > blk.nl1 && (H_ll[(blk.nl1 + 1):blk.nl, (blk.nl1 + 1):blk.nl] .= blk.L2_grid' * ((res.grid.w2d .* Mm) .* blk.L2_grid))
    H = copy(blk.H_kin)
    H[1:blk.nu, 1:blk.nu] .+= 0.5 .* (H_uu .+ H_uu')
    H[(blk.nu + 1):end, (blk.nu + 1):end] .+= 0.5 .* (H_ll .+ H_ll')
    H = 0.5 .* (H .+ H')

    d_raw = size(H, 1)
    d_pad = max(256, cld(d_raw, 16) * 16)
    H_pad = zeros(Float64, d_pad, d_pad)
    H_pad[1:d_raw, 1:d_raw] .= H

    if _CYL_HAS_CUDA && isdefined(Main, :Ozaki2CRT) && Main.Ozaki2CRT.has_gb10_ozaki2()
        Hd = CUDA.CuMatrix(H_pad)
        C_crt = CUDA.zeros(Float64, d_pad, d_pad)
        C_fp = CUDA.zeros(Float64, d_pad, d_pad)
        Main.Ozaki2CRT.crt_dgemm!(C_crt, Hd, Hd; num_moduli=15)
        mul!(C_fp, Hd, Hd)
        CUDA.synchronize()
        rel_err = norm(C_crt .- C_fp) / max(norm(C_fp), 1e-30)
        logline(@sprintf("\n4. GB10 Ozaki-II CRT Block Check (%s, sym=%s, dim=%d -> pad=%d): rel_err(H^2) = %.2e",
                         res.name, String(res.sym_mode), d_raw, d_pad, rel_err))
        @assert rel_err < 1e-13 "GB10 Ozaki-II CRT error too large: $rel_err"
    else
        C_ref = H_pad * H_pad
        logline(@sprintf("\n4. CPU Block H^2 Check (%s, sym=%s, dim=%d -> pad=%d): ||H^2|| = %.3e (GPU skipped)",
                         res.name, String(res.sym_mode), d_raw, d_pad, norm(C_ref)))
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Symmetry-Adapted Anisotropic Cylindrical NL3 + Tian-Ma-Ring Separable RHB")
    logline("Backend: $(_CYL_HAS_CUDA ? CUDA.name(CUDA.device()) : "CPU")")
    logline("Parameters: NL3 + G_TMR=$(G_TMR) MeV·fm³, a=$(A_TMR) fm (ALL E>0 states, zero cutoff, Uehling QED)")
    logline("==================================================================================")

    if _CYL_HAS_CUDA && isdefined(Main, :Ozaki2CRT) && Main.Ozaki2CRT.has_gb10_ozaki2()
        W0 = CUDA.randn(Float64, 256, 256)
        C0 = similar(W0)
        Main.Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=15)
        CUDA.synchronize()
    end

    logline("\n1. Spherical-Limit 2D-vs-1D Cross-Check (sym_mode = :omega_pi, beta0 = 0.0, N_sh = 12):")
    logline(@sprintf("   %-12s | %5s | %11s | %6s | %6s | %6s | %11s | %8s | %7s | %8s",
                     "Nucleus", "Iters", "E_tot(MeV)", "B/A", "r_ch", "r_skin", "Δ_p/Δ_n", "∫ρ_s/A", "SeaGap", "MaxSchur"))

    r_sn = solve_cylindrical_nl3_tmr("120Sn_2D_sph", 50, 70; N_sh=12, max_omega2=15, sym_mode=:omega_pi, beta0=0.0, max_iter=260, include_uehling=true, use_diis=true)
    logline(@sprintf("   %-12s | %5d | %11.3f | %6.3f | %6.3f | %6.3f | %5.3f/%5.3f | %8.5f | %7.2f | %8.2e",
                     r_sn.name, r_sn.iters, r_sn.E_tot, r_sn.B_per_A, r_sn.r_ch, r_sn.r_skin,
                     r_sn.delta_p, r_sn.delta_n, r_sn.krein_ratio, r_sn.sea_min, r_sn.max_schur))
    @assert r_sn.converged
    @assert abs(r_sn.int_rp - 50.0) < 1e-8 && abs(r_sn.int_rn - 70.0) < 1e-8
    @assert r_sn.delta_p < 1e-4
    @assert 0.85 < r_sn.delta_n < 1.35
    @assert abs(r_sn.beta2) < 1e-3 && abs(r_sn.beta3) < 1e-10
    @assert r_sn.max_schur < 1e-10 && r_sn.sea_min > 150.0

    r_pb = solve_cylindrical_nl3_tmr("208Pb_2D_sph", 82, 126; N_sh=12, max_omega2=15, sym_mode=:omega_pi, beta0=0.0, N_z=32, N_r=18, max_iter=260, include_uehling=true, use_diis=true)
    logline(@sprintf("   %-12s | %5d | %11.3f | %6.3f | %6.3f | %6.3f | %5.3f/%5.3f | %8.5f | %7.2f | %8.2e",
                     r_pb.name, r_pb.iters, r_pb.E_tot, r_pb.B_per_A, r_pb.r_ch, r_pb.r_skin,
                     r_pb.delta_p, r_pb.delta_n, r_pb.krein_ratio, r_pb.sea_min, r_pb.max_schur))
    @assert r_pb.converged
    @assert abs(r_pb.int_rp - 82.0) < 1e-8 && abs(r_pb.int_rn - 126.0) < 1e-8
    @assert r_pb.delta_p < 1e-4 && r_pb.delta_n < 1e-4
    @assert 0.26 < r_pb.r_skin < 0.30
    @assert abs(r_pb.beta2) < 1e-3 && abs(r_pb.beta3) < 1e-10
    @assert r_pb.max_schur < 1e-10 && r_pb.sea_min > 150.0

    logline("\n2. Anisotropic (b_z != b_perp, beta0 = 0.20) 64Ge Quadrupole TMR RHB (sym_mode = :omega_pi):")
    logline(@sprintf("   %-14s | %5s | %10s | %6s | %7s | %6s | %11s | %8s | %8s",
                     "Config", "Iters", "E_tot(MeV)", "B/A", "beta2", "r_ch", "Δ_p/Δ_n", "∫ρ_s/A", "MaxSchur"))
    for (lbl, b0, b2s) in [("64Ge_sph", 0.0, 0.0), ("64Ge_pro_aniso", 0.20, 0.25), ("64Ge_obl_aniso", -0.20, -0.25)]
        r = solve_cylindrical_nl3_tmr(lbl, 32, 32; N_sh=10, max_omega2=13, sym_mode=:omega_pi,
                                      beta0=b0, beta2_seed=b2s, max_iter=260, include_uehling=true, use_diis=true)
        logline(@sprintf("   %-14s | %5d | %10.3f | %6.3f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.5f | %8.2e",
                         lbl, r.iters, r.E_tot, r.B_per_A, r.beta2, r.r_ch,
                         r.delta_p, r.delta_n, r.krein_ratio, r.max_schur))
        @assert r.converged
        @assert abs(r.int_rp - 32.0) < 1e-8 && abs(r.int_rn - 32.0) < 1e-8
        @assert r.max_schur < 1e-10 && r.sea_min > 150.0
    end

    logline("\n3. Heavy Octupole Minima (144Ba & 224Ra, N_sh = 12, beta0 = 0.20): :omega_pi vs :omega_only:")
    logline(@sprintf("   %-15s | %-10s | %5s | %11s | %7s | %7s | %6s | %11s | %8s",
                     "Nucleus", "SymMode", "Iters", "E_tot(MeV)", "beta2", "beta3", "r_ch", "Δ_p/Δ_n", "MaxSchur"))

    r_ba_sym = solve_cylindrical_nl3_tmr("144Ba_refl", 56, 88; N_sh=12, max_omega2=15, sym_mode=:omega_pi,
                                         beta0=0.20, beta2_seed=0.20, beta3_seed=0.0, max_iter=280, include_uehling=true, use_diis=true)
    logline(@sprintf("   %-15s | %-10s | %5d | %11.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.2e",
                     r_ba_sym.name, String(r_ba_sym.sym_mode), r_ba_sym.iters, r_ba_sym.E_tot,
                     r_ba_sym.beta2, r_ba_sym.beta3, r_ba_sym.r_ch, r_ba_sym.delta_p, r_ba_sym.delta_n, r_ba_sym.max_schur))

    r_ba_oct = solve_cylindrical_nl3_tmr("144Ba_oct", 56, 88; N_sh=12, max_omega2=15, sym_mode=:omega_only,
                                         beta0=0.20, beta2_seed=0.20, beta3_seed=0.14, max_iter=280, include_uehling=true, use_diis=true)
    logline(@sprintf("   %-15s | %-10s | %5d | %11.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.2e",
                     r_ba_oct.name, String(r_ba_oct.sym_mode), r_ba_oct.iters, r_ba_oct.E_tot,
                     r_ba_oct.beta2, r_ba_oct.beta3, r_ba_oct.r_ch, r_ba_oct.delta_p, r_ba_oct.delta_n, r_ba_oct.max_schur))
    @assert abs(r_ba_oct.beta3) > 0.05 && r_ba_oct.E_tot < r_ba_sym.E_tot
    @assert r_ba_oct.max_schur < 1e-10 && abs(r_ba_oct.int_rp - 56.0) < 1e-8

    r_ra_sym = solve_cylindrical_nl3_tmr("224Ra_refl", 88, 136; N_sh=12, max_omega2=15, sym_mode=:omega_pi,
                                         beta0=0.20, beta2_seed=0.20, beta3_seed=0.0, N_z=32, N_r=18, max_iter=280, include_uehling=true, use_diis=true)
    logline(@sprintf("   %-15s | %-10s | %5d | %11.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.2e",
                     r_ra_sym.name, String(r_ra_sym.sym_mode), r_ra_sym.iters, r_ra_sym.E_tot,
                     r_ra_sym.beta2, r_ra_sym.beta3, r_ra_sym.r_ch, r_ra_sym.delta_p, r_ra_sym.delta_n, r_ra_sym.max_schur))

    r_ra_oct = solve_cylindrical_nl3_tmr("224Ra_oct", 88, 136; N_sh=12, max_omega2=15, sym_mode=:omega_only,
                                         beta0=0.20, beta2_seed=0.20, beta3_seed=0.14, N_z=32, N_r=18, max_iter=280, include_uehling=true, use_diis=true)
    logline(@sprintf("   %-15s | %-10s | %5d | %11.3f | %+7.4f | %+7.4f | %6.3f | %5.3f/%5.3f | %8.2e",
                     r_ra_oct.name, String(r_ra_oct.sym_mode), r_ra_oct.iters, r_ra_oct.E_tot,
                     r_ra_oct.beta2, r_ra_oct.beta3, r_ra_oct.r_ch, r_ra_oct.delta_p, r_ra_oct.delta_n, r_ra_oct.max_schur))
    @assert abs(r_ra_oct.beta3) > 0.05 && r_ra_oct.beta2 > 0.10 && r_ra_oct.E_tot < r_ra_sym.E_tot
    @assert r_ra_oct.max_schur < 1e-10 && abs(r_ra_oct.int_rp - 88.0) < 1e-8

    verify_gb10_ozaki_on_block(r_ra_oct, logline)

    logline("\nALL_CYLINDRICAL_TMR_NL3_RHB_CHECKS_PASSED")
    mkpath(dirname(CYL_TMR_REPORT_PATH))
    write(CYL_TMR_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
