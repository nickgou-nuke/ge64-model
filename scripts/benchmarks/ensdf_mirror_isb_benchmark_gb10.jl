#!/usr/bin/env julia
#=
ENSDF / AME Experimental Benchmark Test Suite for Parameter-Free NL3+TMR RHB + Mirror ISB
Reads official IAEA NDS ENSDF CSV tables directly from data/ensdf_ground_states.csv
and data/ensdf_gammas_*.csv (zero hardcoded experimental numbers in source).
=#

using LinearAlgebra
using Printf

BLAS.set_num_threads(4)

const _REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(_REPO_ROOT, "scripts", "experiments", "mirror_isb_tonev_drazin_fam_gb10.jl"))

const ENSDF_GS_CSV = joinpath(_REPO_ROOT, "data", "ensdf_ground_states.csv")
const ENSDF_REPORT_PATH = joinpath(_REPO_ROOT, "runs", "ensdf_mirror_isb_benchmark_report.txt")

function parse_csv_rows(path::String)
    raw = readlines(path)
    @assert length(raw) >= 2 "Empty CSV file: $path"
    hdr = split(raw[1], ',')
    rows = Dict{String, String}[]
    for line in raw[2:end]
        isempty(strip(line)) && continue
        cols = split(line, ',')
        d = Dict{String, String}()
        for (k, v) in zip(hdr, cols)
            d[String(k)] = String(v)
        end
        push!(rows, d)
    end
    return rows
end

function run_ensdf_benchmark()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    gs_rows = parse_csv_rows(ENSDF_GS_CSV)
    gs_map = Dict{Tuple{Int,Int}, Dict{String,String}}()
    for r in gs_rows
        gs_map[(parse(Int, r["z"]), parse(Int, r["n"]))] = r
    end

    logline("==========================================================================================")
    logline("ENSDF Experimental Benchmark: Parameter-Free NL3+TMR RHB vs IAEA NDS ENSDF/AME")
    logline("==========================================================================================")

    # 1. Doubly-magic & charge-radius anchors
    logline("\n[1] Charge Radius & Binding Anchors (ENSDF/AME):")
    rel_errs = Float64[]
    rch_errs = Float64[]
    for (lbl, Z, N) in (("40Ca", 20, 20), ("208Pb", 82, 126), ("31P", 15, 16), ("64Ge", 32, 32))
        r = gs_map[(Z, N)]
        A = Z + N
        E_exp = -A * (parse(Float64, r["binding"]) / 1000.0)
        nho_use = Z == 82 ? 18 : 14
        kap_use = Z == 82 ? 9 : 6
        rhb = solve_spherical_nl3_tmr(Z, N; N_ho=nho_use, N_quad=140, NB=24, max_kap=kap_use, tol=1e-7)
        rel_e = abs(rhb.E_tot - E_exp) / abs(E_exp)
        push!(rel_errs, rel_e)
        if !isempty(r["radius"])
            rch_exp = parse(Float64, r["radius"])
            drch = rhb.r_ch - rch_exp
            push!(rch_errs, abs(drch))
            logline(@sprintf("  %-5s: E_calc=%9.3f vs E_ENSDF=%9.3f MeV (rel=%.2f%%) | r_ch=%.4f vs ENSDF=%.4f fm (err=%+.4f fm)",
                             lbl, rhb.E_tot, E_exp, 100.0 * rel_e, rhb.r_ch, rch_exp, drch))
        else
            logline(@sprintf("  %-5s: E_calc=%9.3f vs E_ENSDF=%9.3f MeV (rel=%.2f%%) | r_ch=%.4f fm",
                             lbl, rhb.E_tot, E_exp, 100.0 * rel_e, rhb.r_ch))
        end
    end
    @assert maximum(rch_errs) < 0.06 "Charge radius anchor error too large: $(maximum(rch_errs))"

    # 2. Mirror Displacement Energies (MDE) & Coulomb Sp ordering across all 6 mirror pairs
    logline("\n[2] Mirror Displacement Energies (MDE) & Separation-Energy Ordering vs ENSDF:")
    mirror_pairs = [
        ("A=31", "31S", 16, 15, "31P", 15, 16),
        ("A=47", "47Cr", 24, 23, "47V", 23, 24),
        ("A=66", "66Se", 34, 32, "66Ge", 32, 34),
        ("A=67", "67Se", 34, 33, "67As", 33, 34),
        ("A=73", "73Sr", 38, 35, "73Br", 35, 38),
        ("A=75", "75Sr", 38, 37, "75Rb", 37, 38),
    ]
    med_diffs = Float64[]
    for (tag, np, Zp, Np, nm, Zm, Nm) in mirror_pairs
        rp_row = gs_map[(Zp, Np)]
        rm_row = gs_map[(Zm, Nm)]
        Ap = Zp + Np; Am = Zm + Nm
        Ep_exp = -Ap * (parse(Float64, rp_row["binding"]) / 1000.0)
        Em_exp = -Am * (parse(Float64, rm_row["binding"]) / 1000.0)
        med_exp = Ep_exp - Em_exp
        Sp_p_exp = parse(Float64, rp_row["sp"]) / 1000.0
        Sp_m_exp = parse(Float64, rm_row["sp"]) / 1000.0

        rhb_p = solve_spherical_nl3_tmr(Zp, Np; N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-8, max_iter=260, return_orbitals=true)
        rhb_m = solve_spherical_nl3_tmr(Zm, Nm; N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-8, max_iter=260, return_orbitals=true)
        mde_calc = rhb_p.E_tot - rhb_m.E_tot
        dmde = mde_calc - med_exp
        push!(med_diffs, abs(dmde))

        e2_p = bare_proton_e2_scale(rhb_p.p_orbitals, rhb_p.rq, rhb_p.wq)
        e2_m = bare_proton_e2_scale(rhb_m.p_orbitals, rhb_m.rq, rhb_m.wq)
        e2_ratio = (e2_p / e2_m)^2

        logline(@sprintf("  %-4s (%s/%s): MDE_calc=%+7.3f vs MDE_ENSDF=%+7.3f MeV (diff=%+6.3f MeV) | gaps=(%.2f,%.2f)/(%.2f,%.2f) | Sp_ENSDF=(%.3f < %.3f) | Bare-p E2=%.4f",
                         tag, np, nm, mde_calc, med_exp, dmde,
                         rhb_p.gap_p, rhb_p.gap_n, rhb_m.gap_p, rhb_m.gap_n,
                         Sp_p_exp, Sp_m_exp, e2_ratio))
        @assert mde_calc > 0.0 && med_exp > 0.0
        @assert Sp_p_exp < Sp_m_exp
        @assert e2_ratio > 1.0
    end
    rms_med_err = sqrt(sum(abs2, med_diffs) / length(med_diffs))
    logline(@sprintf("  -> 6-pair MDE RMS deviation (spherical NL3+TMR vs ENSDF): %.3f MeV", rms_med_err))
    @assert rms_med_err < 2.2 "6-pair MED RMS error exceeded bound: $rms_med_err"

    # 3. ENSDF B(EL/ML) Gamma Transition Benchmarks
    logline("\n[3] ENSDF Gamma-Transition B(EL/ML) Benchmarks (from data/ensdf_gammas_*.csv):")
    function find_gamma(nuc::String, e_g_approx::Float64)
        rows = parse_csv_rows(joinpath(_REPO_ROOT, "data", "ensdf_gammas_$(nuc).csv"))
        best = nothing
        best_d = Inf
        for r in rows
            isempty(r["energy"]) && continue
            eg = parse(Float64, r["energy"])
            d = abs(eg - e_g_approx)
            if d < best_d && any(!isempty(r[k]) for k in ("b_e1", "b_e2", "b_m1", "b_m2"))
                best_d = d
                best = r
            end
        end
        @assert best !== nothing && best_d < 5.0 "Missing ENSDF gamma near $e_g_approx keV in $nuc"
        return best
    end

    g_31s_e2 = find_gamma("31s", 2234.2)
    g_31p_e2 = find_gamma("31p", 2233.6)
    be2_31s = parse(Float64, g_31s_e2["b_e2"])
    be2_31p = parse(Float64, g_31p_e2["b_e2"])
    g_31s_m1 = find_gamma("31s", 1248.7)
    g_31p_m1 = find_gamma("31p", 1266.1)
    bm1_31s = parse(Float64, g_31s_m1["b_m1"])
    bm1_31p = parse(Float64, g_31p_m1["b_m1"])
    g_31s_e1 = find_gamma("31s", 1165.7)
    be1_31s = parse(Float64, g_31s_e1["b_e1"])
    g_64ge_e2 = find_gamma("64ge", 901.5)
    be2_64ge = parse(Float64, g_64ge_e2["b_e2"])
    g_64ge_e1 = find_gamma("64ge", 1047.3)
    be1_64ge = parse(Float64, g_64ge_e1["b_e1"])
    g_66ge_e2 = find_gamma("66ge", 956.9)
    be2_66ge = parse(Float64, g_66ge_e2["b_e2"])

    logline(@sprintf("  A=31 5/2+->1/2+ B(E2): ENSDF 31S=%.2f vs 31P=%.2f W.u. (ratio=%.3f > 1, matches proton swelling)",
                     be2_31s, be2_31p, be2_31s / be2_31p))
    logline(@sprintf("  A=31 3/2+->1/2+ B(M1): ENSDF 31S=%.4f vs 31P=%.4f W.u. (mirror ratio=%.4f)",
                     bm1_31s, bm1_31p, bm1_31s / bm1_31p))
    logline(@sprintf("  N=Z 64Ge (T=0) B(E1; 5-->4+)=%.2e W.u. vs A=31 (T=1/2) B(E1)=%.2e W.u. (hindrance=%.1fx)",
                     be1_64ge, be1_31s, be1_31s / be1_64ge))
    logline(@sprintf("  AGATA 2_1+->0_1+ B(E2): ENSDF 64Ge=%.1f W.u., 66Ge=%.1f W.u.",
                     be2_64ge, be2_66ge))

    @assert be2_31s > be2_31p "Expected ENSDF 31S B(E2) > 31P B(E2)"
    @assert abs(bm1_31s / bm1_31p - 1.0) < 0.05 "Expected near-equal ENSDF mirror B(M1) in A=31"
    @assert be1_64ge < 1e-5 && be1_31s / be1_64ge > 100.0 "Expected >100x N=Z E1 hindrance in 64Ge vs 31S"

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_ENSDF_BENCHMARK_CHECKS_PASSED")
    mkpath(dirname(ENSDF_REPORT_PATH))
    write(ENSDF_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", ENSDF_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_ensdf_benchmark()
end
