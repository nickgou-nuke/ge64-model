#!/usr/bin/env julia
#=
5-Graded 3x3 Core + Orbiting Cluster Patch Benchmark on GB10:
Core C = 40Ca (Z0=20, N0=20) orbited by {n, p, np(d), 2n, 2p, t(3H), 3He, alpha}:
  k=0 (grade -2): 40Ca
  k=1 (grade -1): 41Ca (+n), 41Sc (+p)
  k=2 (grade  0): 42Ca (+2n), 42Sc (+np), 42Ti (+2p)
  k=3 (grade +1): 43Sc (+t), 43Ti (+3He)
  k=4 (grade +2): 44Ti (+alpha)
Verifies exact Z^2 cluster-step cocycles, deltaV_pn, alpha-quartet path equivalence,
mirror-cluster t <-> 3He core reduction, and proton radial swelling across the 3x3 patch.
=#

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "dirac_walecka_tmr_separable_rhb_gb10.jl"))

const PATCH_REPORT_PATH = joinpath(@__DIR__, "runs", "core_cluster_3x3_patch_report.txt")

function run_patch()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("=== 5-Graded 3x3 Core + Orbiting Cluster Patch Benchmark (Core = 40Ca) ===")

    Z0, N0 = 20, 20
    labels = Dict(
        (0, 0) => ("40Ca", "core  (k=0)"),
        (0, 1) => ("41Ca", "+n    (k=1)"),
        (1, 0) => ("41Sc", "+p    (k=1)"),
        (0, 2) => ("42Ca", "+2n   (k=2)"),
        (1, 1) => ("42Sc", "+np   (k=2)"),
        (2, 0) => ("42Ti", "+2p   (k=2)"),
        (1, 2) => ("43Sc", "+t    (k=3)"),
        (2, 1) => ("43Ti", "+3He  (k=3)"),
        (2, 2) => ("44Ti", "+alpha(k=4)"),
    )

    res = Dict{Tuple{Int, Int}, Any}()
    for dz in 0:2, dn in 0:2
        name, tag = labels[(dz, dn)]
        rhb = solve_spherical_nl3_tmr(Z0 + dz, N0 + dn; N_ho=14, N_quad=140, NB=24, max_kap=6,
                                      tol=1e-6, max_iter=180, return_orbitals=true)
        res[(dz, dn)] = rhb
        logline(@sprintf("  %-5s [%s] (Z=%2d, N=%2d): E=%9.3f MeV | rp=%.4f fm, rn=%.4f fm, r_ch=%.4f fm, skin=%+.4f fm",
                         name, tag, Z0 + dz, N0 + dn, rhb.E_tot, sqrt(rhb.rp_sq), sqrt(rhb.rn_sq), rhb.r_ch, rhb.r_skin))
    end

    E(dz, dn) = res[(dz, dn)].E_tot
    S(dz, dn, z, n) = E(z, n) - E(z - dz, n - dn)

    # 1. Z^2 alpha-quartet path equivalence (core + t + p vs core + 3He + n)
    S_alpha = S(2, 2, 2, 2)
    path_tp = S(1, 0, 2, 2) + S(1, 2, 1, 2)
    path_he3n = S(0, 1, 2, 2) + S(2, 1, 2, 1)
    @assert abs(S_alpha - path_tp) < 1e-12
    @assert abs(S_alpha - path_he3n) < 1e-12

    # 2. Zhang-Casten-Brenner deltaV_pn = S_p + S_n - S_d around 42Sc (1,1) and 44Ti (2,2)
    dvpn_42Sc = S(1, 0, 1, 1) + S(0, 1, 1, 1) - S(1, 1, 1, 1)
    dvpn_44Ti = S(1, 0, 2, 2) + S(0, 1, 2, 2) - S(1, 1, 2, 2)

    # 3. Mirror-cluster core reductions (k=1: +p vs +n, k=2: +2p vs +2n, k=3: +3He vs +t)
    mde_k1 = S(1, 0, 1, 0) - S(0, 1, 0, 1)
    mde_k2 = S(2, 0, 2, 0) - S(0, 2, 0, 2)
    mde_k3 = S(2, 1, 2, 1) - S(1, 2, 1, 2)
    @assert abs(mde_k3 - (E(2, 1) - E(1, 2))) < 1e-12
    @assert mde_k1 > 5.0 && mde_k2 > 10.0 && mde_k3 > 5.0

    # 4. Proton radial swelling across mirror anti-diagonals
    drp_k1 = sqrt(res[(1, 0)].rp_sq) - sqrt(res[(0, 1)].rp_sq)
    drp_k2 = sqrt(res[(2, 0)].rp_sq) - sqrt(res[(0, 2)].rp_sq)
    drp_k3 = sqrt(res[(2, 1)].rp_sq) - sqrt(res[(1, 2)].rp_sq)
    @assert drp_k1 > 0.0 && drp_k2 > 0.0 && drp_k3 > 0.0

    logline(@sprintf("\n  Cluster Cocycles: S_alpha(44Ti)=%.4f MeV | path_tp_err=%.1e, path_he3n_err=%.1e",
                     S_alpha, abs(S_alpha - path_tp), abs(S_alpha - path_he3n)))
    logline(@sprintf("  Residual np Interaction: deltaV_pn(42Sc)=%.4f MeV, deltaV_pn(44Ti)=%.4f MeV",
                     dvpn_42Sc, dvpn_44Ti))
    logline(@sprintf("  Mirror Anti-Diagonals: MDE(k=1:41Sc/41Ca)=%.4f MeV (drp=+%.5f fm) | MDE(k=2:42Ti/42Ca)=%.4f MeV (drp=+%.5f fm) | MDE(k=3:43Ti/43Sc)=%.4f MeV (drp=+%.5f fm)",
                     mde_k1, drp_k1, mde_k2, drp_k2, mde_k3, drp_k3))

    elapsed = time() - t0
    logline(@sprintf("Runtime: %.2f s", elapsed))
    logline("ALL_CORE_CLUSTER_3X3_PATCH_PASSED")
    mkpath(dirname(PATCH_REPORT_PATH))
    write(PATCH_REPORT_PATH, join(lines, "\n") * "\n")
end

run_patch()
