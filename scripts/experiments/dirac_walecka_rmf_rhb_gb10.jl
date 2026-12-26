#!/usr/bin/env julia
"""
Self-Consistent Relativistic Mean-Field (NL3 Dirac-Walecka) & Paired RHB/BCS CLI Driver
=======================================================================================
Thin wrapper delegating core physics to `NuclearV2.SphericalNL3RHB`.
"""

using LinearAlgebra
using Printf

if isdefined(Main, :NuclearV2) && isdefined(Main.NuclearV2, :SphericalNL3RHB)
    using Main.NuclearV2.SphericalNL3RHB
else
    if !isdefined(@__MODULE__, :SphericalNL3RHB)
        include(joinpath(@__DIR__, "src", "NL3RHB", "SphericalNL3RHB.jl"))
    end
    using .SphericalNL3RHB
end

const REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_rmf_rhb_report.txt")

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Self-Consistent Relativistic Mean-Field (NL3 Dirac-Walecka & Paired RHB/BCS) ===")

    nm = nuclear_matter_nl3_check()
    logline(@sprintf("\n1. NL3 Nuclear Matter @ ρ₀ = %.3f fm⁻³: E/A = %.3f MeV, M*/M = %.4f, a_sym = %.2f MeV",
                     nm.rho0, nm.EA, nm.Mstar_ratio, nm.asym))
    @assert abs(nm.EA - (-16.24)) < 0.25
    @assert 0.57 < nm.Mstar_ratio < 0.62
    @assert abs(nm.asym - 37.4) < 0.5

    logline("\n2. Self-Consistent Spherical Doubly Magic Nuclei (NL3, Direct Coulomb, E_CM = -3/4 * 41 A^(-1/3)):")
    logline(@sprintf("%-7s | %5s | %11s | %7s | %7s | %7s | %9s | %10s | %10s",
                     "Nucleus", "Iters", "E_tot(MeV)", "B/A", "r_ch", "r_skin", "∫ρ_s/A", "S(0) MeV", "MaxSchur"))

    specs = [
        ("16O",   8,  8,  8.03, 2.73),
        ("40Ca", 20, 20,  8.55, 3.47),
        ("48Ca", 20, 28,  8.65, 3.47),
        ("208Pb",82,126,  7.89, 5.52),
    ]
    res_o16 = nothing
    res_ca40 = nothing
    for (label, Z, N, ref_BA, ref_rch) in specs
        r = solve_spherical_nl3(Z, N; N_ho=16, max_kap=7, include_uehling=false)
        if label == "16O";  res_o16 = r;  end
        if label == "40Ca"; res_ca40 = r; end
        logline(@sprintf("%-7s | %5d | %11.3f | %7.3f | %7.3f | %7.3f | %9.5f | %10.2f | %10.2e",
                         label, r.iters, r.E_tot, r.B_per_A, r.r_ch, r.r_skin,
                         r.int_rhos / r.A, r.S0, r.max_schur))
        @assert abs(r.int_rhop - Z) < 1e-10
        @assert abs(r.int_rhon - N) < 1e-10
        @assert r.int_rhos < r.A "Krein relativistic scalar contraction ∫ρ_s < A violated"
        @assert r.max_schur < 1e-10 "Dirac Schur-complement residual too large: $(r.max_schur)"
        @assert r.krein_sea_min_abs > 150.0 "Negative-energy Dirac sea gap collapsed: $(r.krein_sea_min_abs)"
        @assert abs(r.B_per_A - ref_BA) < 0.20 "$label B/A $(r.B_per_A) vs NL3 ref $ref_BA"
        @assert abs(r.r_ch - ref_rch) < 0.08 "$label r_ch $(r.r_ch) vs NL3 ref $ref_rch"
    end

    p32_o16 = find_level(res_o16.levels_n, -2, 1).energy
    p12_o16 = find_level(res_o16.levels_n,  1, 1).energy
    d52_ca  = find_level(res_ca40.levels_n, -3, 1).energy
    d32_ca  = find_level(res_ca40.levels_n,  2, 1).energy
    so_o16 = p12_o16 - p32_o16
    so_ca40 = d32_ca - d52_ca
    logline("\n3. Natural Relativistic Spin-Orbit Splittings (∇(V - S), zero ad-hoc V_LS):")
    logline(@sprintf("   16O  ν(0p_1/2 - 0p_3/2) = %.3f MeV  (Exp: 6.18 MeV)", so_o16))
    logline(@sprintf("   40Ca ν(0d_3/2 - 0d_5/2) = %.3f MeV  (Exp: ~6.0 MeV)", so_ca40))
    @assert 5.0 < so_o16 < 7.5
    @assert 5.0 < so_ca40 < 8.5

    G_ge = 16.5 / 64.0
    r_ge64 = solve_spherical_nl3(32, 32; G_pair_p=G_ge, G_pair_n=G_ge, N_ho=16, max_kap=7, include_uehling=false)
    logline("\n4. Open-Shell Paired Relativistic Hartree-BCS/RHB: ⁶⁴Ge (Z=32, N=32, G=16.5/A=$(round(G_ge, digits=4)) MeV)")
    logline(@sprintf("   E_tot = %.3f MeV (B/A = %.3f MeV), r_ch = %.3f fm, Δ_p = %.3f MeV, Δ_n = %.3f MeV",
                     r_ge64.E_tot, r_ge64.B_per_A, r_ge64.r_ch, r_ge64.delta_p, r_ge64.delta_n))
    logline(@sprintf("   ∫ρ_s = %.4f < A = 64 (Krein contraction = %.5f), Sea gap min |E_-| = %.2f MeV, MaxSchur = %.2e",
                     r_ge64.int_rhos, r_ge64.int_rhos / 64.0, r_ge64.krein_sea_min_abs, r_ge64.max_schur))
    @assert abs(r_ge64.int_rhop - 32.0) < 1e-10
    @assert abs(r_ge64.int_rhon - 32.0) < 1e-10
    @assert 0.5 < r_ge64.delta_p < 4.0 && 0.5 < r_ge64.delta_n < 4.0
    @assert 7.8 < r_ge64.B_per_A < 9.2 && 3.5 < r_ge64.r_ch < 4.3
    @assert r_ge64.int_rhos < 64.0
    @assert r_ge64.max_schur < 1e-10

    logline("\nALL_DIRAC_WALECKA_RMF_RHB_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
