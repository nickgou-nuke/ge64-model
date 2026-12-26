#!/usr/bin/env julia
"""
Finite-Range Separable Tian-Ma-Ring NL3 Relativistic Hartree-Bogoliubov CLI Driver
==================================================================================
Thin wrapper delegating core physics to `NuclearV2.SphericalNL3RHB`.
"""

using LinearAlgebra
using Printf

const _REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

if isdefined(Main, :NuclearV2) && isdefined(Main.NuclearV2, :SphericalNL3RHB)
    using Main.NuclearV2.SphericalNL3RHB
else
    if !isdefined(@__MODULE__, :SphericalNL3RHB)
        include(joinpath(_REPO_ROOT, "src", "NL3RHB", "SphericalNL3RHB.jl"))
    end
    using .SphericalNL3RHB
end

const TMR_REPORT_PATH = joinpath(_REPO_ROOT, "runs", "dirac_walecka_tmr_separable_rhb_report.txt")

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    logline("=== Finite-Range Separable Tian-Ma-Ring NL3 Relativistic Hartree-Bogoliubov ===")
    logline(@sprintf("Parameters: NL3 + G_TMR = %.1f MeV·fm³, a = %.3f fm (ALL E > 0 states, self-consistent Uehling QED)", G_TMR, A_TMR))

    logline("\n1. UV-Convergence Sweep on Semi-Magic ¹²⁰Sn (Z = 50, N = 70, N_ho = 14 -> 20):")
    logline(@sprintf("   %-5s | %5s | %11s | %7s | %6s | %6s | %6s | %6s | %8s | %7s | %9s",
                     "N_ho", "Iters", "E_tot(MeV)", "B/A", "r_ch", "r_skin", "Δ_p", "Δ_n", "∫ρ_s/A", "SeaGap", "MaxSchur"))

    sn_results = []
    for nho in (14, 16, 18, 20)
        r = solve_spherical_nl3_tmr(50, 70; N_ho=nho, N_quad=180, NB=28, max_kap=8, include_uehling=true)
        push!(sn_results, r)
        logline(@sprintf("   %-5d | %5d | %11.3f | %7.3f | %6.3f | %6.3f | %6.3f | %6.3f | %8.5f | %7.2f | %9.2e",
                         nho, r.iters, r.E_tot, r.B_per_A, r.r_ch, r.r_skin,
                         r.gap_p, r.gap_n, r.int_rhos / 120.0, r.krein_sea_min_abs, r.max_schur))
        @assert r.converged
        @assert abs(r.int_rhop - 50.0) < 1e-8
        @assert abs(r.int_rhon - 70.0) < 1e-8
        @assert r.gap_p < 1e-4
        @assert 0.8 < r.gap_n < 2.2
        @assert r.int_rhos < 120.0
        @assert r.max_schur < 1e-10
        @assert r.krein_sea_min_abs > 150.0
    end
    d_gap_18_20 = abs(sn_results[end].gap_n - sn_results[end - 1].gap_n)
    d_e_18_20 = abs(sn_results[end].E_tot - sn_results[end - 1].E_tot)
    logline(@sprintf("   UV stability N_ho=18 -> 20: |Δ_n(20) - Δ_n(18)| = %.4f MeV, |E_tot(20) - E_tot(18)| = %.4f MeV",
                     d_gap_18_20, d_e_18_20))
    @assert d_gap_18_20 < 0.03
    @assert d_e_18_20 < 0.25

    logline("\n2. Doubly Magic ²⁰⁸Pb (Z = 82, N = 126, N_ho = 18, max_κ = 9):")
    r_pb = solve_spherical_nl3_tmr(82, 126; N_ho=18, N_quad=200, NB=30, max_kap=9, include_uehling=true)
    r_pb_bare = solve_spherical_nl3_tmr(82, 126; N_ho=18, N_quad=200, NB=30, max_kap=9, include_uehling=false)
    logline(@sprintf("   [Uehling QED] Iters=%d | E_tot=%.3f MeV (B/A=%.3f) | r_ch=%.3f fm | r_skin=%.3f fm | E_Ueh=+%.3f MeV | Δ_p=%.4f, Δ_n=%.4f MeV",
                     r_pb.iters, r_pb.E_tot, r_pb.B_per_A, r_pb.r_ch, r_pb.r_skin, r_pb.E_ueh, r_pb.gap_p, r_pb.gap_n))
    logline(@sprintf("   [Bare Coulomb] E_tot=%.3f MeV | ∫ρ_s/A=%.5f | SeaGap=%.2f MeV | MaxSchur=%.2e",
                     r_pb_bare.E_tot, r_pb.int_rhos / 208.0, r_pb.krein_sea_min_abs, r_pb.max_schur))
    @assert r_pb.converged && r_pb_bare.converged
    @assert abs(r_pb.int_rhop - 82.0) < 1e-8
    @assert abs(r_pb.int_rhon - 126.0) < 1e-8
    @assert r_pb.gap_p < 1e-4 && r_pb.gap_n < 1e-4
    @assert -1642.0 < r_pb_bare.E_tot < -1635.0
    @assert -1640.0 < r_pb.E_tot < -1632.0
    @assert r_pb.E_ueh > 3.0 && r_pb.E_tot > r_pb_bare.E_tot
    @assert 5.48 < r_pb.r_ch < 5.56
    @assert 0.26 < r_pb.r_skin < 0.30
    @assert r_pb.int_rhos < 208.0
    @assert r_pb.max_schur < 1e-10

    logline("\nALL_DIRAC_WALECKA_TMR_SEPARABLE_RHB_CHECKS_PASSED")
    mkpath(dirname(TMR_REPORT_PATH))
    write(TMR_REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
