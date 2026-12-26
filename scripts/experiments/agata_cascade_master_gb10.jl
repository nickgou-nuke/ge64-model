#!/usr/bin/env julia
#=
agata_cascade_master_gb10.jl
============================
Master Heavy-Ion Fusion-Evaporation & AGATA+Plunger Doppler Simulator:
  1. CCFULL (coupled-channels 32S[2+] + 40Ca[3-]) entrance fusion partial waves (partial.dat)
  2. GEMINI++ C++ Hauser-Feshbach Monte Carlo cascade (1,000,000 events across 10 Cortex-X925 cores via @ccall libgemini_cwrap.so)
  3. Event-by-event 3D Recoil-Vector Integration into AGATA + EUCLIDES + NEDA + PLUNGER (FIG. 5: 90, 500, 1300 um)
     anchored to verified ge64-model Tier 1 lifetimes (74.28, 20.00, 16.08, 10.74 ps) and exported to paper/fig_agata_plunger_doppler.tex.
=#

using LinearAlgebra
using Printf
using Random
using Serialization

const LIBGEMINI_CWRAP = "/home/goutev/tools/gemini_install/lib/gemini++/libgemini_cwrap.so"
const CCFULL_PARTIAL  = "/home/goutev/tools/ccfull/s32_ca40/partial.dat"
const MASTER_REPORT   = joinpath(@__DIR__, "runs", "agata_cascade_master_report.txt")
const FIG_DOPPLER_TEX = joinpath(@__DIR__, "paper", "fig_agata_plunger_doppler.tex")

const C_CM_NS = 29.9792458          # c in cm / ns (1 cm/ns = 10 um/ps)
const C_UM_PS = 299.792458          # c in um / ps

const DISPLAY_ORDER = [
    (31,65), (30,62), (30,64), (32,66), (31,63), (32,65),
    (33,67), (33,66), (32,64), (34,68), (30,60), (31,62),
]

function parse_ccfull_partial(path::String)
    ell = Float32[]
    sig = Float64[]
    @assert isfile(path) "Missing CCFULL partial.dat at $path"
    for line in eachline(path)
        parts = split(strip(line))
        length(parts) >= 3 || continue
        lval = parse(Float32, parts[2])
        sval = parse(Float64, parts[3])
        if sval > 0.0
            push!(ell, lval)
            push!(sig, sval)
        end
    end
    @assert !isempty(ell)
    return ell, sig
end

function entrance_kinematics()
    ell_vals, sig_l = parse_ccfull_partial(CCFULL_PARTIAL)
    sig_fus = sum(sig_l)
    l_mean = sum(Float64(ell_vals[i]) * sig_l[i] for i in eachindex(ell_vals)) / sig_fus

    # AME2020 mass excesses [MeV]: 32S=-26.0155, 40Ca=-34.8464, 72Kr=-53.9410
    dM_S32 = -26.0155
    dM_Ca40 = -34.8464
    dM_Kr72 = -53.9410
    Q_fus = (dM_S32 + dM_Ca40) - dM_Kr72       # -6.9209 MeV
    E_lab_in = 125.0                            # Entrance beam energy [MeV]
    E_lab_mid = 119.0                           # Center-of-target [MeV]
    E_cm_mid = E_lab_mid * (40.0 / 72.0)        # 66.111 MeV
    Ex_cn = Float32(E_cm_mid + Q_fus)           # 59.190 MeV
    m32_MeV = 32.0 * 931.4941024 + dM_S32
    m40_MeV = 40.0 * 931.4941024 + dM_Ca40
    beta_in = sqrt(2.0 * m32_MeV * E_lab_in) / (m32_MeV + m40_MeV)
    beta_mid = sqrt(2.0 * m32_MeV * E_lab_mid) / (m32_MeV + m40_MeV)
    beta_ref = 0.0407
    vz_cm_ns = Float32(beta_ref * C_CM_NS)
    return (
        ell_vals = ell_vals,
        sig_l = sig_l,
        sig_fus = sig_fus,
        l_mean = l_mean,
        Q_fus = Q_fus,
        E_cm_mid = E_cm_mid,
        Ex_cn = Ex_cn,
        beta_in = beta_in,
        beta_mid = beta_mid,
        vz_cm_ns = vz_cm_ns,
    )
end

function run_worker_batch(wid::Int, n_ev::Int, out_path::String)
    @assert isfile(LIBGEMINI_CWRAP) "Missing libgemini_cwrap.so at $LIBGEMINI_CWRAP"
    kin = entrance_kinematics()
    seed = UInt32(20261219 + 7919 * wid)
    rng = MersenneTwister(Int(seed))
    ccall((:gemini_set_seed, LIBGEMINI_CWRAP), Cvoid, (Cuint,), seed)

    cdf = cumsum(kin.sig_l) ./ kin.sig_fus
    J_spin = Vector{Float32}(undef, n_ev)
    phi_spin = Vector{Float32}(undef, n_ev)
    @inbounds for ev in 1:n_ev
        idx = searchsortedfirst(cdf, rand(rng))
        J_spin[ev] = kin.ell_vals[min(idx, length(kin.ell_vals))]
        phi_spin[ev] = Float32(2.0 * pi * rand(rng))
    end

    out_Z = Vector{Int32}(undef, n_ev)
    out_A = Vector{Int32}(undef, n_ev)
    out_vx = Vector{Float32}(undef, n_ev)
    out_vy = Vector{Float32}(undef, n_ev)
    out_vz = Vector{Float32}(undef, n_ev)
    out_mn = Vector{Int32}(undef, n_ev)
    out_mp = Vector{Int32}(undef, n_ev)
    out_ma = Vector{Int32}(undef, n_ev)
    out_valid = Vector{Int32}(undef, n_ev)

    n_valid = Int(ccall((:gemini_run_cascade, LIBGEMINI_CWRAP), Cint,
        (Cint, Cint, Cint, Cfloat, Cfloat,
         Ptr{Cfloat}, Ptr{Cfloat},
         Ptr{Int32}, Ptr{Int32},
         Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat},
         Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}),
        n_ev, 36, 72, kin.Ex_cn, kin.vz_cm_ns,
        J_spin, phi_spin,
        out_Z, out_A,
        out_vx, out_vy, out_vz,
        out_mn, out_mp, out_ma, out_valid))

    display_set = Set(DISPLAY_ORDER)
    counts = Dict{Tuple{Int, Int}, Int}()
    vel_vecs = Dict{Tuple{Int, Int}, Vector{NTuple{3, Float64}}}()
    ge64_channels = Dict{NTuple{3, Int}, Int}()

    for ev in 1:n_ev
        out_valid[ev] == 1 || continue
        z = Int(out_Z[ev]); a = Int(out_A[ev])
        a >= 40 || continue
        key = (z, a)
        counts[key] = get(counts, key, 0) + 1
        if key in display_set
            vec_list = get!(vel_vecs, key, NTuple{3, Float64}[])
            push!(vec_list, (Float64(out_vx[ev]), Float64(out_vy[ev]), Float64(out_vz[ev])))
        end
        if key == (32, 64)
            ch = (Int(out_ma[ev]), Int(out_mp[ev]), Int(out_mn[ev]))
            ge64_channels[ch] = get(ge64_channels, ch, 0) + 1
        end
    end

    serialize(out_path, (n_valid = n_valid, counts = counts, vel_vecs = vel_vecs, ge64_channels = ge64_channels))
    return nothing
end

function write_doppler_pgfplots_tex(
    out_tex::String,
    recoil_64::Vector{NTuple{3, Float64}},
    models_tau::Vector{Tuple{String, String, Float64}},
    dists_um::Vector{Tuple{Float64, String}},
    r_shift_mat::Matrix{Float64},
    Eg0::Float64,
    th_fwd::Float64,
    sigma_det::Float64,
)
    mkpath(dirname(out_tex))
    E_grid = collect(2052.0:1.0:2176.0)
    inv_norm = 1.0 / (sqrt(2.0 * pi) * sigma_det)

    # Precompute live 3D forward Doppler-shifted energy and z-velocity [um/ps] for every 64Ge recoil
    live_recoils = Tuple{Float64, Float64}[]
    for (vx, vy, vz) in recoil_64
        vz > 0.01 || continue
        bx = vx / C_CM_NS
        by = vy / C_CM_NS
        bz = vz / C_CM_NS
        b2 = bx^2 + by^2 + bz^2
        gamma_rel = 1.0 / sqrt(max(1e-12, 1.0 - b2))
        cos_f = bx * sin(th_fwd) + bz * cos(th_fwd)
        Es_i = Eg0 / (gamma_rel * (1.0 - cos_f))
        push!(live_recoils, (10.0 * vz, Es_i))
    end
    n_live = length(live_recoils)
    @assert n_live >= 40 "Insufficient live 64Ge recoils ($n_live) for event-by-event lineshape"

    styles = [
        "red!80!black, dashed, very thick",
        "blue!80!black, solid, very thick",
        "green!55!black, dash pattern=on 4pt off 2pt on 1pt off 2pt, very thick",
        "orange!85!black, dotted, very thick",
    ]

    io = IOBuffer()
    println(io, "\\documentclass[border=4pt]{standalone}")
    println(io, "\\usepackage{pgfplots}")
    println(io, "\\pgfplotsset{compat=1.18}")
    println(io, "\\usepgfplotslibrary{groupplots}")
    println(io, "\\usepackage{amsmath}")
    println(io)
    println(io, "\\begin{document}")
    println(io, "\\begin{tikzpicture}")
    println(io, "\\begin{groupplot}[")
    println(io, "  group style={")
    println(io, "    group size=3 by 1,")
    println(io, "    horizontal sep=0.85cm,")
    println(io, "    yticklabels at=edge left,")
    println(io, "  },")
    println(io, "  width=5.6cm,")
    println(io, "  height=4.8cm,")
    println(io, "  xmin=2052, xmax=2176,")
    println(io, "  ymin=0, ymax=0.145,")
    println(io, "  xlabel={\$E_\\gamma\$ [keV] (AGATA \$\\theta=35^\\circ\$)},")
    println(io, "  grid=both,")
    println(io, "  major grid style={gray!22},")
    println(io, "  tick label style={font=\\footnotesize},")
    println(io, "  label style={font=\\small},")
    println(io, "  title style={font=\\small\\bfseries},")
    println(io, "  legend style={font=\\scriptsize, at={(0.98,0.97)}, anchor=north east, fill=white, fill opacity=0.88, draw=gray!50},")
    println(io, "]")
    println(io)

    for (di, (d_um, d_title)) in enumerate(dists_um)
        println(io, "% Panel ($di): d = $(Int(d_um)) um (N=$n_live live 3D GEMINI++ 64Ge recoils)")
        if di == 1
            println(io, "\\nextgroupplot[")
            println(io, "  title={$d_title},")
            println(io, "  ylabel={Normalized Intensity \$dI/dE_\\gamma\$ [keV\$^{-1}\$]},")
            println(io, "]")
        else
            println(io, "\\nextgroupplot[")
            println(io, "  title={$d_title},")
            println(io, "]")
        end

        for (mi, (short_lbl, _, tau_ps)) in enumerate(models_tau)
            println(io, "\\addplot[$(styles[mi])] coordinates {")
            print(io, "  ")
            for (ei, E) in enumerate(E_grid)
                gu = inv_norm * exp(-0.5 * ((E - Eg0) / sigma_det)^2)
                val = 0.0
                @inbounds for (vz_i, Es_i) in live_recoils
                    pu = exp(-d_um / (vz_i * tau_ps))
                    ps = 1.0 - pu
                    gs = inv_norm * exp(-0.5 * ((E - Es_i) / sigma_det)^2)
                    val += pu * gu + ps * gs
                end
                val /= n_live
                print(io, @sprintf("(%.1f,%.6f)", E, val))
                if ei % 8 == 0 && ei < length(E_grid)
                    print(io, "\n  ")
                elseif ei < length(E_grid)
                    print(io, " ")
                end
            end
            println(io, "\n};")
            r_pct = r_shift_mat[mi, di]
            if di == 1
                println(io, @sprintf("\\addlegendentry{%s \$%.1f\\,\\mathrm{ps}\$ (\$%.1f\\%%\$)}", short_lbl, tau_ps, r_pct))
            else
                lbl_only = split(short_lbl)[1]
                println(io, @sprintf("\\addlegendentry{%s (\$%.1f\\%%\$)}", lbl_only, r_pct))
            end
        end
        if di == 1
            println(io, "\\node[anchor=north, font=\\scriptsize] at (axis cs:2068,0.141) {unshifted};")
            println(io, "\\node[anchor=south, font=\\scriptsize] at (axis cs:2138.4,0.024) {shifted};")
        end
        println(io)
    end

    println(io, "\\end{groupplot}")
    println(io, "\\end{tikzpicture}")
    println(io, "\\end{document}")
    write(out_tex, String(take!(io)))
end

function run_suite()
    @assert isfile(LIBGEMINI_CWRAP) "Missing libgemini_cwrap.so at $LIBGEMINI_CWRAP"
    mkpath(dirname(MASTER_REPORT))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    kin = entrance_kinematics()
    x925_cpus = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
    n_workers = length(x925_cpus)
    ev_per_worker = 100_000
    n_ev = n_workers * ev_per_worker

    logline("=====================================================================================================")
    logline("AGATA CASCADE MASTER: CCFULL (32S+40Ca) + GEMINI++ (1M MC, 10x X925 via @ccall) + GE64-MODEL PLUNGER")
    logline("=====================================================================================================")
    logline(@sprintf("CCFULL 32S+40Ca: E_cm(mid)=%.2f MeV | sigma_fus=%.2f mb | <ell>=%.2f hbar",
                     kin.E_cm_mid, kin.sig_fus, kin.l_mean))
    logline(@sprintf("AME2020 Q_fus=%.3f MeV -> Ex(72Kr*)=%.2f MeV | v_cm/c = %.2f%% (125 MeV in) / %.2f%% (119 MeV mid)",
                     kin.Q_fus, kin.Ex_cn, 100.0 * kin.beta_in, 100.0 * kin.beta_mid))
    @assert abs(kin.sig_fus - 836.15) < 0.5
    @assert abs(kin.l_mean - 25.61) < 0.1
    @assert abs(kin.beta_in - 0.0407) < 0.0005

    # Launch 10 independent GEMINI++ worker processes pinned to Cortex-X925 CPUs 5-9,15-19
    t_gem = time()
    tmp_dir = mktempdir()
    worker_paths = [joinpath(tmp_dir, "worker_$(wid).jls") for wid in 1:n_workers]
    script_path = abspath(@__FILE__)
    julia_bin = joinpath(Sys.BINDIR, "julia")

    @sync for wid in 1:n_workers
        @async begin
            cpu = x925_cpus[wid]
            out_p = worker_paths[wid]
            cmd = `taskset -c $cpu $julia_bin --startup-file=no $script_path --worker $wid $ev_per_worker $out_p`
            run(cmd)
        end
    end
    dt_gem = time() - t_gem

    # Merge worker results and check RNG stream independence
    n_valid = 0
    counts = Dict{Tuple{Int, Int}, Int}()
    vel_vecs = Dict{Tuple{Int, Int}, Vector{NTuple{3, Float64}}}()
    ge64_channels = Dict{NTuple{3, Int}, Int}()
    worker_ge66 = Int[]
    worker_ge64 = Int[]

    for wid in 1:n_workers
        res = deserialize(worker_paths[wid])
        n_valid += res.n_valid
        push!(worker_ge66, get(res.counts, (32, 66), 0))
        push!(worker_ge64, get(res.counts, (32, 64), 0))
        for (k, c) in res.counts
            counts[k] = get(counts, k, 0) + c
        end
        for (k, v) in res.vel_vecs
            append!(get!(vel_vecs, k, NTuple{3, Float64}[]), v)
        end
        for (ch, c) in res.ge64_channels
            ge64_channels[ch] = get(ge64_channels, ch, 0) + c
        end
    end
    rm(tmp_dir; recursive=true, force=true)

    @assert n_valid > div(95 * n_ev, 100)
    @assert length(Set(worker_ge66)) > 1 || length(Set(worker_ge64)) > 1 "Worker streams appear identical!"

    names_map = Dict(
        (30, 60) => ("60Zn", "3alpha"),
        (30, 62) => ("62Zn", "2alpha2p"),
        (30, 64) => ("64Zn", "1alpha4p"),
        (31, 62) => ("62Ga", "2alphapn"),
        (31, 63) => ("63Ga", "2alpha1p"),
        (31, 64) => ("64Ga", "1alpha3pn"),
        (31, 65) => ("65Ga", "1alpha3p"),
        (32, 64) => ("64Ge", "2alpha/a2p2n"),
        (32, 65) => ("65Ge", "1alpha2p1n"),
        (32, 66) => ("66Ge", "1alpha2p"),
        (32, 68) => ("68Ge", "4p"),
        (33, 66) => ("66As", "1alpha1p1n"),
        (33, 67) => ("67As", "1alpha1p"),
        (34, 68) => ("68Se", "1alpha"),
        (34, 69) => ("69Se", "2pn/3He"),
    )

    logline(@sprintf("\n--- GEMINI++ 1M Cascade Summary (10x X925 | dt=%.2f s | valid=%d/%d) ---", dt_gem, n_valid, n_ev))
    logline("Nucl | Tag          | Counts |  Frac(%) | sigma [mb] | <v/c> [%] | sig(v/c) | theta_rms [deg]")
    logline("-----+--------------+--------+----------+------------+-----------+----------+----------------")

    for key in DISPLAY_ORDER
        cnt = get(counts, key, 0)
        (nucl, tag) = get(names_map, key, ("Z$(key[1])A$(key[2])", "evap"))
        frac = 100.0 * cnt / n_valid
        sig_mb = kin.sig_fus * cnt / n_valid
        if cnt > 0
            vs = vel_vecs[key]
            mags = [sqrt(vx*vx + vy*vy + vz*vz) / C_CM_NS for (vx, vy, vz) in vs]
            ths = [rad2deg(atan(sqrt(vx*vx + vy*vy), vz)) for (vx, vy, vz) in vs]
            mean_vc = 100.0 * sum(mags) / cnt
            std_vc = 100.0 * sqrt(max(0.0, sum(m^2 for m in mags)/cnt - (sum(mags)/cnt)^2))
            th_rms = sqrt(sum(t^2 for t in ths) / cnt)
            logline(@sprintf("%-4s | %-12s | %6d | %7.3f%% | %10.3f | %8.3f%% | %7.3f%% | %15.2f",
                             nucl, tag, cnt, frac, sig_mb, mean_vc, std_vc, th_rms))
        else
            logline(@sprintf("%-4s | %-12s | %6d | %7.3f%% | %10.3f |       n/a |      n/a |             n/a",
                             nucl, tag, 0, 0.0, 0.0))
        end
    end

    cnt_ge64 = get(counts, (32, 64), 0)
    cnt_ge65 = get(counts, (32, 65), 0)
    sig_ge64 = kin.sig_fus * cnt_ge64 / n_valid
    sig_ge65 = kin.sig_fus * cnt_ge65 / n_valid
    logline(@sprintf("\n64Ge Yield & Sub-channels: sigma(64Ge)=%.3f mb (%d events) | sigma(65Ge 1n)=%.3f mb (NEDA veto ratio = %.1fx)",
                     sig_ge64, cnt_ge64, sig_ge65, cnt_ge64 > 0 ? cnt_ge65 / cnt_ge64 : Inf))
    if cnt_ge64 > 0
        ch_str = join(["($(a)a,$(p)p,$(n)n)=$(c)" for ((a,p,n), c) in sort(collect(ge64_channels), by=x->-x[2])], ", ")
        logline("  64Ge decay partitions: " * ch_str)
    end
    @assert cnt_ge64 >= 40 "Expected >= 40 64Ge events in 1M cascade, got $cnt_ge64"
    @assert 0.05 < sig_ge64 < 3.0
    @assert cnt_ge65 > cnt_ge64

    # 3. Event-by-event 3D GEMINI++ Recoil Integration into AGATA Plunger Doppler Lineshape (FIG. 5)
    logline("\n--- Part 3: Live 3D GEMINI++ Plunger Doppler Simulation (2068 keV 3^-_1 -> 2^+_1, FIG. 5) ---")
    recoil_64 = vel_vecs[(32, 64)]
    recoil_z32 = vcat(vel_vecs[(32, 64)], get(vel_vecs, (32, 66), NTuple{3, Float64}[]))
    Eg0 = 2068.0 # keV
    sigma_det = 2.80 # keV AGATA forward-ring resolution
    th_fwd = deg2rad(35.0)
    th_bwd = deg2rad(145.0)
    betas_3d = [(vx / C_CM_NS, vy / C_CM_NS, vz / C_CM_NS) for (vx, vy, vz) in recoil_64 if vz > 0.01]
    vz_64 = [10.0 * vz for (_, _, vz) in recoil_64 if vz > 0.01]
    vz_z32 = [10.0 * vz for (_, _, vz) in recoil_z32 if vz > 0.01]
    mean_vz_64 = sum(vz_64) / length(vz_64)

    de_fwd = Float64[]
    de_bwd = Float64[]
    for (bx, by, bz) in betas_3d
        b2 = bx^2 + by^2 + bz^2
        gamma_rel = 1.0 / sqrt(max(1e-12, 1.0 - b2))
        cos_f = bx * sin(th_fwd) + bz * cos(th_fwd)
        cos_b = bx * sin(th_bwd) + bz * cos(th_bwd)
        push!(de_fwd, Eg0 * (1.0 / (gamma_rel * (1.0 - cos_f)) - 1.0))
        push!(de_bwd, Eg0 * (1.0 / (gamma_rel * (1.0 - cos_b)) - 1.0))
    end
    mf = sum(de_fwd)/length(de_fwd); sf = sqrt(max(0.0, sum((x - mf)^2 for x in de_fwd)/length(de_fwd)))
    mb = sum(de_bwd)/length(de_bwd); sb = sqrt(max(0.0, sum((x - mb)^2 for x in de_bwd)/length(de_bwd)))
    logline(@sprintf("Live 64Ge 3D Recoils (N=%d; Z=32 ensemble N=%d): <v_z>=%.3f um/ps | AGATA 35 deg = %+.2f +/- %.2f keV | 145 deg = %+.2f +/- %.2f keV",
                     length(vz_64), length(vz_z32), mean_vz_64, mf, sf, mb, sb))

    dists_um = [
        (90.0,   "(a) \$d = 90\\,\\mu\\mathrm{m}\$ (\$t_{\\mathrm{flight}} \\approx 7.3\\,\$ps)"),
        (500.0,  "(b) \$d = 500\\,\\mu\\mathrm{m}\$ (\$t_{\\mathrm{flight}} \\approx 40.8\\,\$ps)"),
        (1300.0, "(c) \$d = 1300\\,\\mu\\mathrm{m}\$ (\$t_{\\mathrm{flight}} \\approx 106.1\\,\$ps)"),
    ]
    models_tau = [
        ("D1S",               "Axial Gogny D1S (2.26 W.u.)",          74.28),
        ("QPM",               "OSp(176|24) Soloviev QPM (8.41 W.u.)", 20.00),
        ("\\texttt{std}",     "40Ca 3D AMP+GCM std (10.46 W.u.)",     16.08),
        ("\\texttt{LOI}",     "40Ca 3D AMP+GCM LOI (15.66 W.u.)",     10.74),
    ]
    logline("\nPlunger Shifted Fraction R_shift = I_s / (I_s + I_u) Integrated Over Exact 3D GEMINI++ 64Ge Recoils:")
    logline("Model                                 | tau(3^-) [ps] | d=90 um (7.3 ps) | d=500 um (41 ps) | d=1300 um (106 ps) | Z=32 @90um")
    logline("--------------------------------------+---------------+------------------+------------------+--------------------+-----------")
    r_shift_mat = zeros(Float64, length(models_tau), length(dists_um))
    r90_map = Dict{String, Float64}()
    for (mi, (_, lbl, tau_ps)) in enumerate(models_tau)
        for (di, (d_um, _)) in enumerate(dists_um)
            r_shift_mat[mi, di] = 100.0 * sum(1.0 - exp(-d_um / (vz * tau_ps)) for vz in vz_64) / length(vz_64)
        end
        r90_z32 = 100.0 * sum(1.0 - exp(-90.0 / (vz * tau_ps)) for vz in vz_z32) / length(vz_z32)
        r90_map[lbl] = r_shift_mat[mi, 1]
        logline(@sprintf("%-37s | %13.2f | %15.2f%% | %15.2f%% | %17.2f%% | %9.2f%%",
                         lbl, tau_ps, r_shift_mat[mi, 1], r_shift_mat[mi, 2], r_shift_mat[mi, 3], r90_z32))
    end
    @assert r90_map["Axial Gogny D1S (2.26 W.u.)"] < 15.0
    @assert r90_map["OSp(176|24) Soloviev QPM (8.41 W.u.)"] > 28.0
    @assert r90_map["40Ca 3D AMP+GCM LOI (15.66 W.u.)"] > 45.0

    write_doppler_pgfplots_tex(FIG_DOPPLER_TEX, recoil_64, models_tau, dists_um, r_shift_mat, Eg0, th_fwd, sigma_det)
    logline("\nExported event-by-event PGFPlots lineshape to: " * FIG_DOPPLER_TEX)

    rt = time() - t0
    logline(@sprintf("Total runtime: %.2f s", rt))
    logline("ALL_AGATA_CASCADE_MASTER_PASSED")

    write(MASTER_REPORT, join(lines, "\n") * "\n")
    println("Wrote report: ", MASTER_REPORT)
end

if length(ARGS) >= 1 && ARGS[1] == "--worker"
    wid = parse(Int, ARGS[2])
    n_ev_w = parse(Int, ARGS[3])
    out_p = ARGS[4]
    run_worker_batch(wid, n_ev_w, out_p)
else
    run_suite()
end
