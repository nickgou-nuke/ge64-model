#!/usr/bin/env julia
#=
agata_excitation_fom_scan_gb10.jl
==================================
9-Point Beam-Energy Excitation-Function FoM Scan (105..145 MeV, 5 MeV steps)
Couples CCFULL (32S[2+] + 40Ca[3-]) -> TALYS-2.2 (Kr72* compound evaporation)
to test whether E_lab = 125 MeV (119 MeV mid-target) sits at the quantitative
optimum for a low-spin 3^-_1 Plunger RDDS measurement in 64Ge.
=#

using Printf

const CCFULL_BIN = "/home/goutev/tools/ccfull/ccfull"
const TALYS_BIN  = "/home/goutev/tools/talys/bin/talys"
const REPORT_OUT = joinpath(@__DIR__, "runs", "agata_excitation_fom_scan_report.txt")
const FIG_DAT    = joinpath(@__DIR__, "paper", "figures", "fig_excitation_fom.dat")

const DM_S32  = -26.0155
const DM_CA40 = -34.8464
const DM_KR72 = -53.9410
const Q_FUS   = (DM_S32 + DM_CA40) - DM_KR72  # -6.9209 MeV
const M32_MEV = 32.0 * 931.4941024 + DM_S32
const M40_MEV = 40.0 * 931.4941024 + DM_CA40

function run_ccfull_and_talys(E_lab::Float64)
    E_lab_mid = E_lab - 6.0               # ~6 MeV half-target loss in 1 mg/cm^2 40Ca
    E_cm = E_lab_mid * (40.0 / 72.0)
    Ex_cn = E_cm + Q_FUS
    beta_in = sqrt(2.0 * M32_MEV * E_lab) / (M32_MEV + M40_MEV)

    wdir = mktempdir("/tmp")
    # Write CCFULL input with identical 40Ca(3-) & 32S(2+) couplings to s32_ca40/ccfull.inp
    ccfull_inp = """32.,16.,40.,20.
1.15,0,1.15,0
3.737,0.30,3,1
0.0,0.0,2,0
2.230,0.31,2,1
0,0.,0.
60.0,1.17,0.63
$(@sprintf("%.4f,%.4f,1.0", E_cm, E_cm))
30.,0.05
"""
    write(joinpath(wdir, "ccfull.inp"), ccfull_inp)
    cd(wdir) do
        run(pipeline(`$CCFULL_BIN`; stdin=IOBuffer("n\nn\nn\n"), stdout=devnull, stderr=devnull))
    end

    # Parse CCFULL partial.dat (keep positive partial waves)
    sig_l = Float64[]
    for line in eachline(joinpath(wdir, "partial.dat"))
        p = split(strip(line))
        length(p) >= 3 || continue
        sv = parse(Float64, p[3])
        sv > 0.0 && push!(sig_l, sv)
    end
    sig_fus = sum(sig_l)
    l_mean = sum((i - 1) * sig_l[i] for i in eachindex(sig_l)) / sig_fus
    p_lowJ = sum(sig_l[1:min(6, length(sig_l))]) / sig_fus # P_entry(l <= 5)

    # TALYS-2.2 compound population supports J = 0..40 (41 bins)
    sig_talys = length(sig_l) > 41 ? sig_l[1:41] : sig_l
    nJ = length(sig_talys)
    open(joinpath(wdir, "energies"), "w") do io
        @printf(io, "1 %d 1\n", nJ)
        @printf(io, "%.4f", Ex_cn)
        for s in sig_talys
            @printf(io, " %.6f", s)
        end
        println(io)
    end
    talys_inp = """projectile 0
element kr
mass 72
energy energies
bins 60
outpopulation y
"""
    write(joinpath(wdir, "talys.inp"), talys_inp)
    cd(wdir) do
        withenv("TALYS_DIR" => "/home/goutev/tools/talys") do
            run(pipeline(`$TALYS_BIN`; stdin="talys.inp", stdout="talys.out"))
        end
    end

    # Parse TALYS residual production cross sections (Section 4a)
    res_mb = Dict{Tuple{Int, Int}, Float64}()
    in_sec4 = false
    for line in eachline(joinpath(wdir, "talys.out"))
        if occursin("4. Residual production cross sections", line)
            in_sec4 = true
            continue
        end
        in_sec4 || continue
        if occursin("4.b", line) || occursin("Total particle production", line)
            break
        end
        # Match: "   32  64 ( 64Ge) 2.66397E-01    0    2.66397E-01"
        m = match(r"^\s*(\d+)\s+(\d+)\s+\(\s*\d+[A-Za-z]+\)\s+([0-9.+-Ee]+)", line)
        if m !== nothing
            z = parse(Int, m.captures[1])
            a = parse(Int, m.captures[2])
            sig = parse(Float64, m.captures[3])
            res_mb[(z, a)] = sig
        end
    end

    rm(wdir; recursive=true, force=true)
    return (E_lab=E_lab, E_cm=E_cm, Ex=Ex_cn, sig_fus=sig_fus, l_mean=l_mean,
            p_lowJ=p_lowJ, beta_in=beta_in, res=res_mb)
end

function main()
    @assert isfile(CCFULL_BIN) && isfile(TALYS_BIN)
    mkpath(dirname(REPORT_OUT))
    mkpath(dirname(FIG_DAT))
    lines = String[]
    logline(s::String) = (println(s); flush(stdout); push!(lines, s))
    t0 = time()

    logline("===========================================================================================================")
    logline("9-POINT EXCITATION-FUNCTION FoM SCAN (105..145 MeV): CCFULL (32S+40Ca) + TALYS-2.2 (Kr72*)")
    logline("===========================================================================================================")
    logline("E_lab | E_cm  | Ex    | v/c   | sig_fus | <ell> | P(J<=5) | 64Ge(mb) | 66Ge(mb) | 65Ga(mb) | 62Zn(mb) | 64Zn(mb) | FoM      | FoM_RDDS")
    logline("------+-------+-------+-------+---------+-------+---------+----------+----------+----------+----------+----------+----------+---------")

    energies = [105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0]
    rows = Any[]
    for E in energies
        r = run_ccfull_and_talys(E)
        s_ge64 = get(r.res, (32, 64), 0.0)
        s_ge66 = get(r.res, (32, 66), 0.0)
        s_ga65 = get(r.res, (31, 65), 0.0)
        s_zn62 = get(r.res, (30, 62), 0.0)
        s_zn64 = get(r.res, (30, 64), 0.0)
        bg = max(1e-9, s_zn62 + s_ga65 + s_ge66)
        fom = s_ge64 * r.p_lowJ * (s_ge64 / bg)
        fom_rdds = fom * r.beta_in
        push!(rows, (r=r, s64=s_ge64, s66=s_ge66, s65g=s_ga65, s62z=s_zn62, s64z=s_zn64, fom=fom, fom_rdds=fom_rdds))
        logline(@sprintf("%5.0f | %5.2f | %5.2f | %4.2f%% | %7.1f | %5.2f | %6.3f%% | %8.4f | %8.3f | %8.3f | %8.3f | %8.3f | %8.2e | %8.2e",
                         E, r.E_cm, r.Ex, 100.0 * r.beta_in, r.sig_fus, r.l_mean, 100.0 * r.p_lowJ,
                         s_ge64, s_ge66, s_ga65, s_zn62, s_zn64, fom, fom_rdds))
    end

    # Peak FoM identification
    idx_best = argmax([x.fom for x in rows])
    idx_rdds = argmax([x.fom_rdds for x in rows])
    idx_125  = findfirst(x -> abs(x.r.E_lab - 125.0) < 0.1, rows)
    @assert rows[idx_125].s64 > 0.15
    @assert 130.0 <= rows[idx_best].r.E_lab <= 145.0
    @assert 130.0 <= rows[idx_rdds].r.E_lab <= 145.0

    # Export PGFPlots .dat
    fom_max = maximum(x.fom for x in rows)
    fom_rdds_max = maximum(x.fom_rdds for x in rows)
    open(FIG_DAT, "w") do io
        println(io, "Elab\tsig64\tsig66\tsig65Ga\tsig62Zn\tlmean\tp_lowJ_pct\tfom_norm\tfom_rdds_norm")
        for x in rows
            @printf(io, "%.1f\t%.5f\t%.4f\t%.4f\t%.4f\t%.3f\t%.4f\t%.5f\t%.5f\n",
                    x.r.E_lab, x.s64, x.s66, x.s65g, x.s62z, x.r.l_mean, 100.0 * x.r.p_lowJ,
                    x.fom / fom_max, x.fom_rdds / fom_rdds_max)
        end
    end

    logline(@sprintf("\nPeak Plunger FoM(E_lab) at %.0f MeV (%.1f%% of max at 125 MeV) | Peak FoM_RDDS at %.0f MeV (%.1f%% of max at 125 MeV)",
                     rows[idx_best].r.E_lab, 100.0 * rows[idx_125].fom / fom_max,
                     rows[idx_rdds].r.E_lab, 100.0 * rows[idx_125].fom_rdds / fom_rdds_max))
    logline(@sprintf("Total runtime: %.2f s", time() - t0))
    logline("ALL_AGATA_EXCITATION_FOM_SCAN_PASSED")
    write(REPORT_OUT, join(lines, "\n") * "\n")
    println("Wrote report: ", REPORT_OUT)
end

main()
