#!/usr/bin/env julia
#=
ge64_gemini_exfn_105_145_gb10.jl
================================
9-point 32S + 40Ca -> 72Kr* -> 64Ge + 2alpha excitation-function scan
across E_lab_in in {105, 110, 115, 120, 125, 130, 135, 140, 145} MeV
using coupled CCFULL partial waves + GEMINI++ (200,000 events per point = 1.8M total)
dispatched across 9 Grace Cortex-X925 cores via OS-isolated seed processes.
=#

using Printf
using Random
using Serialization

const CCFULL_BIN      = "/home/goutev/tools/ccfull/ccfull"
const LIBGEMINI_CWRAP = "/home/goutev/tools/gemini_install/lib/gemini++/libgemini_cwrap.so"
const GEMINI_REPORT   = joinpath(@__DIR__, "runs", "ge64_gemini_exfn_105_145_report.txt")

const C_CM_NS = 29.9792458

function write_ccfull_inp(path::String, E_cm_mid::Float64)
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
    ell = Float32[]
    sig = Float64[]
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

function run_worker_energy(idx::Int, E_lab_in::Float64, n_ev::Int, out_jls::String)
    @assert isfile(CCFULL_BIN) && isfile(LIBGEMINI_CWRAP)
    wdir = mktempdir()
    dM_S32 = -26.0155
    dM_Ca40 = -34.8464
    dM_Kr72 = -53.9410
    Q_fus = (dM_S32 + dM_Ca40) - dM_Kr72

    E_lab_mid = E_lab_in - 6.0
    E_cm_mid = E_lab_mid * (40.0 / 72.0)
    Ex_cn = Float32(E_cm_mid + Q_fus)
    m32_MeV = 32.0 * 931.4941024 + dM_S32
    m40_MeV = 40.0 * 931.4941024 + dM_Ca40
    beta_in = sqrt(2.0 * m32_MeV * E_lab_in) / (m32_MeV + m40_MeV)
    vz_cm_ns = Float32(beta_in * C_CM_NS)

    write_ccfull_inp(joinpath(wdir, "ccfull.inp"), E_cm_mid)
    run(pipeline(Cmd(`$CCFULL_BIN`; dir=wdir); stdin=IOBuffer("n\nn\nn\nn\nn\n"), stdout=devnull))
    ell_vals, sig_l = parse_ccfull_partial(joinpath(wdir, "partial.dat"))
    rm(wdir; recursive=true, force=true)

    sig_fus = sum(sig_l)
    l_mean = sum(Float64(ell_vals[i]) * sig_l[i] for i in eachindex(ell_vals)) / sig_fus
    cdf = cumsum(sig_l) ./ sig_fus

    seed = UInt32(20261219 + 104729 * idx)
    rng = MersenneTwister(Int(seed))
    ccall((:gemini_set_seed, LIBGEMINI_CWRAP), Cvoid, (Cuint,), seed)

    J_spin = Vector{Float32}(undef, n_ev)
    phi_spin = Vector{Float32}(undef, n_ev)
    @inbounds for ev in 1:n_ev
        i_cdf = searchsortedfirst(cdf, rand(rng))
        J_spin[ev] = ell_vals[min(i_cdf, length(ell_vals))]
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
        n_ev, 36, 72, Ex_cn, vz_cm_ns,
        J_spin, phi_spin,
        out_Z, out_A,
        out_vx, out_vy, out_vz,
        out_mn, out_mp, out_ma, out_valid))

    cnt_ge64 = 0
    cnt_ge65 = 0
    cnt_ge66 = 0
    cnt_ga65 = 0
    cnt_zn62 = 0
    cnt_zn64 = 0
    cnt_ga63 = 0
    cnt_as66 = 0
    ge64_mags = Float64[]
    ge64_ths = Float64[]

    for ev in 1:n_ev
        out_valid[ev] == 1 || continue
        z = Int(out_Z[ev]); a = Int(out_A[ev])
        if z == 32 && a == 64
            cnt_ge64 += 1
            vx = Float64(out_vx[ev]); vy = Float64(out_vy[ev]); vz = Float64(out_vz[ev])
            push!(ge64_mags, sqrt(vx*vx + vy*vy + vz*vz) / C_CM_NS)
            push!(ge64_ths, rad2deg(atan(sqrt(vx*vx + vy*vy), vz)))
        elseif z == 32 && a == 65
            cnt_ge65 += 1
        elseif z == 32 && a == 66
            cnt_ge66 += 1
        elseif z == 31 && a == 65
            cnt_ga65 += 1
        elseif z == 30 && a == 62
            cnt_zn62 += 1
        elseif z == 30 && a == 64
            cnt_zn64 += 1
        elseif z == 31 && a == 63
            cnt_ga63 += 1
        elseif z == 33 && a == 66
            cnt_as66 += 1
        end
    end

    mean_vc = isempty(ge64_mags) ? 0.0 : 100.0 * sum(ge64_mags) / length(ge64_mags)
    th_rms = isempty(ge64_ths) ? 0.0 : sqrt(sum(t^2 for t in ge64_ths) / length(ge64_ths))

    res = (
        E_lab_in = E_lab_in,
        E_cm_mid = E_cm_mid,
        Ex_cn = Float64(Ex_cn),
        sig_fus = sig_fus,
        l_mean = l_mean,
        n_valid = n_valid,
        cnt_ge64 = cnt_ge64,
        cnt_ge65 = cnt_ge65,
        cnt_ge66 = cnt_ge66,
        cnt_ga65 = cnt_ga65,
        cnt_zn62 = cnt_zn62,
        cnt_zn64 = cnt_zn64,
        cnt_ga63 = cnt_ga63,
        cnt_as66 = cnt_as66,
        mean_vc = mean_vc,
        th_rms = th_rms,
    )
    serialize(out_jls, res)
    return nothing
end

function run_suite()
    @assert isfile(CCFULL_BIN) && isfile(LIBGEMINI_CWRAP)
    mkpath(dirname(GEMINI_REPORT))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    energies_lab = [105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0]
    x925_cpus = [5, 6, 7, 8, 9, 15, 16, 17, 18]
    n_ev = 200_000
    tmp_dir = mktempdir()
    out_paths = [joinpath(tmp_dir, "exfn_$(i).jls") for i in eachindex(energies_lab)]
    script_path = abspath(@__FILE__)
    julia_bin = joinpath(Sys.BINDIR, "julia")

    @sync for i in eachindex(energies_lab)
        @async begin
            cpu = x925_cpus[i]
            e_in = energies_lab[i]
            op = out_paths[i]
            run(`taskset -c $cpu $julia_bin --startup-file=no $script_path --worker $i $e_in $n_ev $op`)
        end
    end

    results = [deserialize(p) for p in out_paths]
    rm(tmp_dir; recursive=true, force=true)

    logline("=========================================================================================================================================")
    logline("64Ge (32S + 40Ca -> 72Kr*) EXCITATION FUNCTION SCAN: CCFULL + GEMINI++ (200k events/pt = 1.8M total across 9x X925)")
    logline("FoM_proxy(E_lab) = sigma(64Ge)^2 / (sigma(62Zn) + sigma(65Ga) + sigma(66Ge))")
    logline("=========================================================================================================================================")
    logline("E_lab | Ex(72Kr) | sig_fus | <ell> | 64Ge cnt | sig(64Ge) +/- stat [mb] | sig(65Ga) | sig(62Zn) | sig(66Ge) | sig(65Ge) | 64Ge/Bg3 | FoM_proxy [ub] | tag")
    logline("------+----------+---------+-------+----------+-------------------------+-----------+-----------+-----------+-----------+----------+----------------+----")

    fom_vals = Float64[]
    sig64_vals = Float64[]
    for r in results
        s64 = r.sig_fus * r.cnt_ge64 / r.n_valid
        s_bg = r.sig_fus * (r.cnt_zn62 + r.cnt_ga65 + r.cnt_ge66) / r.n_valid
        push!(sig64_vals, s64)
        push!(fom_vals, s_bg > 0.0 ? 1000.0 * (s64 * s64 / s_bg) : 0.0)
    end
    best_sig_idx = argmax(sig64_vals)
    best_fom_idx = argmax(fom_vals)

    for (i, r) in enumerate(results)
        s64 = sig64_vals[i]
        stat64 = r.cnt_ge64 > 0 ? s64 / sqrt(r.cnt_ge64) : (r.sig_fus / r.n_valid)
        sga65 = r.sig_fus * r.cnt_ga65 / r.n_valid
        szn62 = r.sig_fus * r.cnt_zn62 / r.n_valid
        sge66 = r.sig_fus * r.cnt_ge66 / r.n_valid
        sge65 = r.sig_fus * r.cnt_ge65 / r.n_valid
        s_bg = szn62 + sga65 + sge66
        ratio_pct = s_bg > 0.0 ? 100.0 * s64 / s_bg : 0.0
        tag = i == best_sig_idx && i == best_fom_idx ? "<-- PEAK(xs+FoM)" :
              (i == best_sig_idx ? "<-- PEAK_XS" : (i == best_fom_idx ? "<-- PEAK_FoM" : (abs(r.E_lab_in - 125.0) < 0.1 ? "(125)" : "")))
        logline(@sprintf("%5.0f | %8.2f | %7.2f | %5.2f | %8d |     %6.4f +/- %6.4f   | %9.2f | %9.2f | %9.2f | %9.2f | %7.4f%% | %14.4f | %s",
                         r.E_lab_in, r.Ex_cn, r.sig_fus, r.l_mean, r.cnt_ge64, s64, stat64,
                         sga65, szn62, sge66, sge65, ratio_pct, fom_vals[i], tag))
    end

    logline("\n--- 64Ge Kinematic Cone & Extra Channels across 105..145 MeV (GEMINI++) ---")
    logline("E_lab | 64Ge <v/c> | theta_rms | 64Zn [mb] | 63Ga [mb] | 66As [mb] | 65Ge/64Ge veto")
    logline("------+------------+-----------+-----------+-----------+-----------+---------------")
    for r in results
        szn64 = r.sig_fus * r.cnt_zn64 / r.n_valid
        sga63 = r.sig_fus * r.cnt_ga63 / r.n_valid
        sas66 = r.sig_fus * r.cnt_as66 / r.n_valid
        veto = r.cnt_ge64 > 0 ? r.cnt_ge65 / r.cnt_ge64 : Inf
        vc_str = r.cnt_ge64 > 0 ? @sprintf("%8.3f%%", r.mean_vc) : "      n/a"
        th_str = r.cnt_ge64 > 0 ? @sprintf("%8.2f", r.th_rms) : "     n/a"
        logline(@sprintf("%5.0f | %s | %s | %9.2f | %9.2f | %9.2f | %13.1fx",
                         r.E_lab_in, vc_str, th_str, szn64, sga63, sas66, veto))
    end

    r_sig = results[best_sig_idx]
    r_fom = results[best_fom_idx]
    r_125 = results[5]
    logline(@sprintf("\nGEMINI++ Peak sigma(64Ge) at E_lab = %.0f MeV (%.4f mb, %d/200k counts)",
                     r_sig.E_lab_in, sig64_vals[best_sig_idx], r_sig.cnt_ge64))
    logline(@sprintf("GEMINI++ Peak FoM_proxy   at E_lab = %.0f MeV (%.4f ub, sigma(64Ge)=%.4f mb)",
                     r_fom.E_lab_in, fom_vals[best_fom_idx], sig64_vals[best_fom_idx]))
    logline(@sprintf("Nominal 125 MeV reference: sigma(64Ge) = %.4f mb (%d/200k counts, FoM_proxy = %.4f ub)",
                     sig64_vals[5], r_125.cnt_ge64, fom_vals[5]))

    @assert all(r -> r.n_valid > 190_000, results)
    for i in 1:(length(results) - 1)
        @assert results[i + 1].sig_fus > results[i].sig_fus
    end
    @assert 0.02 < sig64_vals[5] < 0.25 "Unexpected 125 MeV GEMINI++ 64Ge xs: $(sig64_vals[5])"

    rt = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", rt))
    logline("ALL_GE64_GEMINI_EXFN_105_145_PASSED")
    write(GEMINI_REPORT, join(lines, "\n") * "\n")
    println("Wrote report: ", GEMINI_REPORT)
end

if length(ARGS) >= 1 && ARGS[1] == "--worker"
    idx = parse(Int, ARGS[2])
    e_in = parse(Float64, ARGS[3])
    n_ev_w = parse(Int, ARGS[4])
    out_p = ARGS[5]
    run_worker_energy(idx, e_in, n_ev_w, out_p)
else
    run_suite()
end
