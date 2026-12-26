#!/usr/bin/env julia
#=
ge64_beam_energy_excitation_scan_gb10.jl
========================================
9-point 32S + 40Ca -> 72Kr* -> 64Ge + 2alpha excitation-function scan
across E_lab_in in {105, 110, 115, 120, 125, 130, 135, 140, 145} MeV
using coupled CCFULL partial waves + TALYS-2.2 Hauser-Feshbach OMP
dispatched across 9 Grace Cortex-X925 cores.
=#

using Printf

const CCFULL_BIN   = "/home/goutev/tools/ccfull/ccfull"
const TALYS_BIN    = "/home/goutev/tools/talys/bin/talys"
const SCAN_REPORT  = joinpath(@__DIR__, "runs", "ge64_beam_energy_excitation_scan_report.txt")

const C_CM_NS = 29.9792458

function write_ccfull_inp(path::String, E_cm_mid::Float64)
    # Exact 32S(2+) + 40Ca(3-) coupled-channels parameters from ccfull/s32_ca40/ccfull.inp
    txt = @sprintf("""32.,16.,40.,20.
1.15,0,1.15,0
3.737,0.30,3,1
0.0,0.0,2,0
2.230,0.31,2,1
0,0.,0.
60.0,1.17,0.63
%.2f,%.2f,1.0
30.,0.05
""", E_cm_mid, E_cm_mid)
    write(path, txt)
end

function parse_ccfull_partial(path::String)
    ell = Int[]
    sig = Float64[]
    for line in eachline(path)
        parts = split(strip(line))
        length(parts) >= 3 || continue
        lval = round(Int, parse(Float64, parts[2]))
        sval = parse(Float64, parts[3])
        push!(ell, lval)
        push!(sig, sval)
    end
    @assert !isempty(ell)
    return ell, sig
end

function parse_talys_residual_xs(path::String)
    xs = Dict{Tuple{Int, Int}, Float64}()
    in_sec4 = false
    in_iso = false
    for line in eachline(path)
        if occursin("4. Residual production cross sections", line)
            in_sec4 = true
            continue
        end
        in_sec4 || continue
        if occursin("a. Per isotope", line)
            in_iso = true
            continue
        end
        in_iso || continue
        if occursin("b. Per", line) || occursin("Total residual", line)
            break
        end
        m = match(r"^\s*(\d+)\s+(\d+)\s+\(\s*\d+[A-Za-z]+\)\s+([0-9.E+-]+)\s+\d+\s+", line)
        if m !== nothing
            z = parse(Int, m.captures[1])
            a = parse(Int, m.captures[2])
            val = parse(Float64, m.captures[3])
            xs[(z, a)] = val
        end
    end
    return xs
end

function parse_talys_ge64_population(pop_path::String)
    pop_le5 = 0.0
    pop_tot = 0.0
    pop_3m = 0.0
    pop_5m = 0.0
    pop_7m = 0.0

    lines = readlines(pop_path)
    i = 1
    n = length(lines)
    while i <= n
        if occursin("nuclide: Ge64", lines[i])
            # Inspect metadata up to datablock or next header
            is_pop = false
            parity = 0
            entries = 0
            j = i + 1
            while j <= n && !occursin("#   datablock:", lines[j]) && !occursin("# header:", lines[j])
                if occursin("type: population", lines[j])
                    is_pop = true
                elseif occursin("parity:", lines[j])
                    m = match(r"parity:\s*([+-]?\d+)", lines[j])
                    m !== nothing && (parity = parse(Int, m.captures[1]))
                end
                j += 1
            end
            if is_pop && j <= n && occursin("#   datablock:", lines[j])
                while j <= n && !occursin("entries:", lines[j])
                    j += 1
                end
                m_ent = match(r"entries:\s*(\d+)", lines[j])
                entries = parse(Int, m_ent.captures[1])
                # Skip two ## header lines
                j += 1
                while j <= n && startswith(strip(lines[j]), "#")
                    j += 1
                end
                for k in 0:(entries - 1)
                    row = split(strip(lines[j + k]))
                    length(row) >= 10 || continue
                    lvl = parse(Int, row[1])
                    ex = parse(Float64, row[2])
                    p_par = parse(Float64, row[4])
                    p_le5 = sum(parse(Float64, row[c]) for c in 5:10) # JP=0..5
                    pop_tot += p_par
                    pop_le5 += p_le5
                    if parity == -1
                        if lvl == 6 && abs(ex - 2.9697) < 0.05
                            pop_3m = parse(Float64, row[8])   # JP=3-
                        elseif lvl == 9 && abs(ex - 3.7169) < 0.05
                            pop_5m = parse(Float64, row[10])  # JP=5-
                        elseif lvl == 10 && abs(ex - 4.2457) < 0.05
                            pop_7m = parse(Float64, row[12])  # JP=7-
                        end
                    end
                end
                j += entries
                i = j
                continue
            end
        end
        i += 1
    end
    return (pop_le5 = pop_le5, pop_tot = pop_tot, pop_3m = pop_3m, pop_5m = pop_5m, pop_7m = pop_7m)
end

function run_single_energy(E_lab_in::Float64, cpu_id::Int, base_tmp::String)
    wdir = joinpath(base_tmp, @sprintf("elab_%03d", round(Int, E_lab_in)))
    mkpath(wdir)

    dM_S32 = -26.0155
    dM_Ca40 = -34.8464
    dM_Kr72 = -53.9410
    Q_fus = (dM_S32 + dM_Ca40) - dM_Kr72 # -6.9209 MeV

    E_lab_mid = E_lab_in - 6.0
    E_cm_mid = E_lab_mid * (40.0 / 72.0)
    Ex_cn = E_cm_mid + Q_fus
    m32_MeV = 32.0 * 931.4941024 + dM_S32
    m40_MeV = 40.0 * 931.4941024 + dM_Ca40
    beta_in = sqrt(2.0 * m32_MeV * E_lab_in) / (m32_MeV + m40_MeV)

    write_ccfull_inp(joinpath(wdir, "ccfull.inp"), E_cm_mid)
    run(pipeline(Cmd(`taskset -c $cpu_id $CCFULL_BIN`; dir=wdir); stdin=IOBuffer("n\nn\nn\nn\nn\n"), stdout=devnull))

    ell, sig_l = parse_ccfull_partial(joinpath(wdir, "partial.dat"))
    sig_fus = sum(sig_l)
    l_mean = sum(Float64(ell[i]) * sig_l[i] for i in eachindex(ell)) / sig_fus

    # Build TALYS energies file with 41 spin entries (J = 0..40) as in kr72_run/energies
    spin_vec = zeros(Float64, 41)
    for (lv, sv) in zip(ell, sig_l)
        if 0 <= lv <= 40
            spin_vec[lv + 1] = sv
        end
    end
    energies_str = @sprintf("1 41 1\n%.2f ", Ex_cn) * join([@sprintf("%.6f", s) for s in spin_vec], " ") * "\n"
    write(joinpath(wdir, "energies"), energies_str)
    write(joinpath(wdir, "talys.inp"), "projectile 0\nelement kr\nmass 72\nenergy energies\nbins 60\noutpopulation y\n")

    talys_out = joinpath(wdir, "talys.out")
    talys_env = copy(ENV)
    talys_env["TALYS_DIR"] = "/home/goutev/tools/talys"
    open(talys_out, "w") do io
        open(joinpath(wdir, "talys.inp"), "r") do inp
            run(pipeline(Cmd(`taskset -c $cpu_id $TALYS_BIN`; dir=wdir, env=talys_env); stdin=inp, stdout=io))
        end
    end

    xs = parse_talys_residual_xs(talys_out)
    sig_ge64 = get(xs, (32, 64), 0.0)
    sig_ge65 = get(xs, (32, 65), 0.0)
    sig_ge66 = get(xs, (32, 66), 0.0)
    sig_ga65 = get(xs, (31, 65), 0.0)
    sig_zn62 = get(xs, (30, 62), 0.0)
    sig_zn64 = get(xs, (30, 64), 0.0)

    pop_files = filter(f -> startswith(basename(f), "populationE") && endswith(f, ".out"), readdir(wdir; join=true))
    @assert length(pop_files) == 1 "Expected 1 populationE*.out in $wdir, got $(length(pop_files))"
    pop = parse_talys_ge64_population(pop_files[1])
    p_le5 = pop.pop_tot > 0.0 ? pop.pop_le5 / pop.pop_tot : 0.0

    sig_bg = sig_zn62 + sig_ga65 + sig_ge66
    fom_mb = sig_bg > 0.0 ? sig_ge64 * p_le5 * (sig_ge64 / sig_bg) : 0.0

    return (
        E_lab_in = E_lab_in,
        E_lab_mid = E_lab_mid,
        E_cm_mid = E_cm_mid,
        Ex_cn = Ex_cn,
        beta_in = beta_in,
        sig_fus = sig_fus,
        l_mean = l_mean,
        sig_ge64 = sig_ge64,
        sig_ge65 = sig_ge65,
        sig_ge66 = sig_ge66,
        sig_ga65 = sig_ga65,
        sig_zn62 = sig_zn62,
        sig_zn64 = sig_zn64,
        sig_bg = sig_bg,
        p_le5 = p_le5,
        pop_tot = pop.pop_tot,
        pop_3m = pop.pop_3m,
        pop_5m = pop.pop_5m,
        pop_7m = pop.pop_7m,
        fom_ub = 1000.0 * fom_mb,
    )
end

function run_suite()
    @assert isfile(CCFULL_BIN) && isfile(TALYS_BIN)
    mkpath(dirname(SCAN_REPORT))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    energies_lab = [105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0]
    x925_cpus = [5, 6, 7, 8, 9, 15, 16, 17, 18]
    tmp_root = mktempdir()
    results = Vector{Any}(undef, length(energies_lab))

    @sync for idx in eachindex(energies_lab)
        @async begin
            results[idx] = run_single_energy(energies_lab[idx], x925_cpus[idx], tmp_root)
        end
    end
    rm(tmp_root; recursive=true, force=true)

    logline("===========================================================================================================================")
    logline("64Ge (32S + 40Ca -> 72Kr* -> 64Ge + 2alpha) EXCITATION FUNCTION SCAN: CCFULL + TALYS-2.2 (105..145 MeV)")
    logline("FoM(E_lab) = sigma(64Ge) * P_entry(J <= 5) * [sigma(64Ge) / (sigma(62Zn) + sigma(65Ga) + sigma(66Ge))]")
    logline("===========================================================================================================================")
    logline("E_lab | E_cm  | Ex(72Kr) | sig_fus | <ell> |  v/c  | sig(64Ge) | sig(Bg3) | P(J<=5) | 64Ge/Bg3 |  FoM [nb] | tag")
    logline("------+-------+----------+---------+-------+-------+-----------+----------+---------+----------+-----------+----")

    best_idx = argmax([r.fom_ub for r in results])
    for (idx, r) in enumerate(results)
        ratio_pct = 100.0 * r.sig_ge64 / r.sig_bg
        tag = idx == best_idx ? "<-- PEAK" : (abs(r.E_lab_in - 125.0) < 0.1 ? "(125)" : "")
        logline(@sprintf("%5.0f | %5.2f | %8.2f | %7.2f | %5.2f | %4.2f%% | %9.4f | %8.3f | %6.2f%% | %7.3f%% | %9.3f | %s",
                         r.E_lab_in, r.E_cm_mid, r.Ex_cn, r.sig_fus, r.l_mean, 100.0 * r.beta_in,
                         r.sig_ge64, r.sig_bg, 100.0 * r.p_le5, ratio_pct, 1000.0 * r.fom_ub, tag))
    end

    logline("\n--- 64Ge Discrete Negative-Parity Feeding & Contaminant Breakdown (TALYS-2.2) ---")
    logline("E_lab | 64Ge [mb] | 65Ge [mb] | 65Ga [mb] | 62Zn [mb] | 66Ge [mb] | 3^-_1 [ub] | 5^-_1 [ub] | 7^-_1 [ub] | 7^- / 3^-")
    logline("------+-----------+-----------+-----------+-----------+-----------+------------+------------+------------+----------")
    for r in results
        r73 = r.pop_3m > 0.0 ? r.pop_7m / r.pop_3m : 0.0
        logline(@sprintf("%5.0f | %9.4f | %9.4f | %9.4f | %9.4f | %9.4f | %10.3f | %10.3f | %10.3f | %8.2fx",
                         r.E_lab_in, r.sig_ge64, r.sig_ge65, r.sig_ga65, r.sig_zn62, r.sig_ge66,
                         1000.0 * r.pop_3m, 1000.0 * r.pop_5m, 1000.0 * r.pop_7m, r73))
    end

    r125 = results[5]
    rbest = results[best_idx]
    logline(@sprintf("\nPeak FoM at E_lab = %.0f MeV (FoM = %.3f nb, sig(64Ge)=%.4f mb, P(J<=5)=%.2f%%, 64Ge/Bg3=%.3f%%)",
                     rbest.E_lab_in, 1000.0 * rbest.fom_ub, rbest.sig_ge64, 100.0 * rbest.p_le5, 100.0 * rbest.sig_ge64 / rbest.sig_bg))
    logline(@sprintf("Nominal 125 MeV reference: FoM = %.3f nb (ratio best/125 = %.3fx), 7^-/3^- direct ratio = %.2fx",
                     1000.0 * r125.fom_ub, rbest.fom_ub / r125.fom_ub, r125.pop_7m / r125.pop_3m))

    # Assertions
    for i in 1:(length(results) - 1)
        @assert results[i + 1].sig_fus > results[i].sig_fus "sig_fus not monotonic at $(results[i].E_lab_in)"
    end
    @assert abs(r125.sig_ge64 - 0.266397) < 0.005 "125 MeV 64Ge mismatch: $(r125.sig_ge64)"
    @assert all(r -> 0.05 < r.p_le5 < 0.95 && r.fom_ub > 0.0, results)

    rt = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", rt))
    logline("ALL_GE64_BEAM_ENERGY_EXCITATION_SCAN_PASSED")
    write(SCAN_REPORT, join(lines, "\n") * "\n")
    println("Wrote report: ", SCAN_REPORT)
end

run_suite()
