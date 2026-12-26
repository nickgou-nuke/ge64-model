#!/usr/bin/env julia
#=
agata_srim_dsam_euclides_gb10.jl
================================
Target/Stopper ZBL+LSS Stopping Power (dE/dx), Day-6 DSAM F(tau) Attenuation,
and EUCLIDES + NEDA Binomial Particle-Leakage Audit on Top of 10^6 GEMINI++ 3D Recoils.

Inputs:
  - /home/goutev/tools/gemini/runs_1m/w_*_ge64_recoils.txt (N = 141 live 64Ge 3D vectors)
  - /home/goutev/tools/gemini/runs_1m/w_*_counts.txt       (1,000,000 cascade yields)
Output:
  - /home/goutev/ge64-model/runs/agata_srim_dsam_euclides_report.txt
=#

using Printf

if !isdefined(Main, :NuclearV2)
    if !((@__DIR__) in LOAD_PATH)
        push!(LOAD_PATH, @__DIR__)
    end
    using NuclearV2
end
using NuclearV2: Stopping

const C_UM_PS = 299.792458
const C_CM_NS = 29.9792458
const M_U_MEV = 931.4941024

const RUNS_1M_DIR = "/home/goutev/tools/gemini/runs_1m"
const REPORT_PATH = joinpath(@__DIR__, "runs", "agata_srim_dsam_euclides_report.txt")

const stop_power_MeV_per_mgcm2 = Stopping.lss_bethe_stopping_mev_per_mgcm2
const speed_um_ps = Stopping.recoil_speed_um_ps
const integrate_slab = Stopping.integrate_slab

"""
Trace velocity magnitude history `v(t)/v(0)` across target remainder `rem_Ca_mgcm2` (rho=1.55)
followed directly by `Au_mgcm2` backing (rho=19.30) at fixed time grid `dt_ps` for DSAM F(tau).
"""
function trace_dsam_trajectory(E0_MeV::Float64, rem_Ca_mgcm2::Float64, Au_mgcm2::Float64,
                               Z1::Int, A1::Int; dt_ps::Float64=0.002, t_max_ps::Float64=4.0)
    rho_Ca = 1.55
    rho_Au = 19.30
    mgcm2_per_um_Ca = rho_Ca / 10.0
    mgcm2_per_um_Au = rho_Au / 10.0

    E = E0_MeV
    v0 = speed_um_ps(E0_MeV, A1)
    x_ca = 0.0
    x_au = 0.0
    nsteps = Int(round(t_max_ps / dt_ps))
    ratios = Vector{Float64}(undef, nsteps + 1)
    ratios[1] = 1.0

    for k in 1:nsteps
        if E <= 0.02 || x_au >= Au_mgcm2
            ratios[k + 1] = x_au >= Au_mgcm2 ? speed_um_ps(E, A1) / v0 : 0.0
            continue
        end
        v = speed_um_ps(E, A1)
        in_ca = x_ca < rem_Ca_mgcm2
        Z2, A2 = in_ca ? (20, 40) : (79, 197)
        conv = in_ca ? mgcm2_per_um_Ca : mgcm2_per_um_Au
        dedx1, _, _ = stop_power_MeV_per_mgcm2(E, Z1, A1, Z2, A2)
        dE1 = dedx1 * (v * dt_ps * conv)
        E_mid = max(0.01, E - 0.5 * dE1)
        v_mid = speed_um_ps(E_mid, A1)
        dedx2, _, _ = stop_power_MeV_per_mgcm2(E_mid, Z1, A1, Z2, A2)
        dm = v_mid * dt_ps * conv
        if in_ca
            x_ca += dm
        else
            x_au += dm
        end
        E = max(0.0, E - dedx2 * dm)
        ratios[k + 1] = E > 0.02 ? speed_um_ps(E, A1) / v0 : 0.0
    end
    return ratios
end

function load_1m_gemini()
    recoils = NTuple{3, Float64}[]
    for rf in sort(filter(f -> endswith(f, "_ge64_recoils.txt"), readdir(RUNS_1M_DIR; join=true)))
        for line in eachline(rf)
            s = strip(line)
            (isempty(s) || startswith(s, "#")) && continue
            p = split(s)
            push!(recoils, (parse(Float64, p[1]), parse(Float64, p[2]), parse(Float64, p[3])))
        end
    end

    counts = Dict{Tuple{Int, Int}, Int}()
    total_valid = 0
    sum_sig = 836.15084
    for cf in sort(filter(f -> endswith(f, "_counts.txt"), readdir(RUNS_1M_DIR; join=true)))
        for line in eachline(cf)
            s = strip(line)
            isempty(s) && continue
            if startswith(s, "#")
                for tok in split(s[2:end])
                    k, v = split(tok, "=")
                    if k == "valid"; total_valid += parse(Int, v)
                    elseif k == "sum_sig"; sum_sig = parse(Float64, v)
                    end
                end
            else
                p = split(s)
                z, a, c = parse(Int, p[1]), parse(Int, p[2]), parse(Int, p[3])
                counts[(z, a)] = get(counts, (z, a), 0) + c
            end
        end
    end
    return recoils, counts, total_valid, sum_sig
end

function run_suite()
    t0 = time()
    mkpath(dirname(REPORT_PATH))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    recoils, counts, total_valid, sum_sig = load_1m_gemini()
    @assert length(recoils) == 141 && total_valid == 1_000_000

    logline("=====================================================================================================")
    logline("AGATA ZBL/LSS STOPPING POWER (dE/dx), DAY-6 DSAM F(tau) & EUCLIDES BINOMIAL LEAKAGE AUDIT")
    logline("=====================================================================================================")

    # --- Part 1: ZBL/LSS stopping power & target/stopper calibration ---
    s32_dEdx, _, _ = stop_power_MeV_per_mgcm2(125.0, 16, 32, 20, 40)
    E_beam_mid, _, _, _ = integrate_slab(125.0, 0.5, 1.55, 16, 32, 20, 40)
    @assert abs(E_beam_mid - 119.0) < 0.5

    g64_ca_dEdx, sn_ca, se_ca = stop_power_MeV_per_mgcm2(50.0, 32, 64, 20, 40)
    g64_au_dEdx, sn_au, se_au = stop_power_MeV_per_mgcm2(50.0, 32, 64, 79, 197)
    _, rng_50, tstop_50, stp_50 = integrate_slab(50.0, 20.0, 19.30, 32, 64, 79, 197)
    _, rng_35, tstop_35, stp_35 = integrate_slab(35.0, 20.0, 19.30, 32, 64, 79, 197)
    @assert stp_50 && 6.0 < rng_50 < 12.0 && 0.5 < tstop_50 < 1.5
    @assert stp_35 && 5.0 < rng_35 < 10.0

    logline(@sprintf("Beam calibration: 32S (125 MeV) in 40Ca dE/dx = %.3f MeV/(mg/cm^2) -> 0.5 mg/cm^2 mid-target E = %.2f MeV (proposal: 119 MeV)",
                     s32_dEdx, E_beam_mid))
    logline(@sprintf("64Ge (50 MeV) stopping: in 40Ca dE/dx = %.3f (Sn=%.3f, Se=%.3f) | in 197Au dE/dx = %.3f (Sn=%.3f, Se=%.3f) MeV/(mg/cm^2)",
                     g64_ca_dEdx, sn_ca, se_ca, g64_au_dEdx, sn_au, se_au))
    logline(@sprintf("64Ge full range in 197Au (19.30 g/cm^3): E=50 MeV -> %.3f mg/cm^2 (%.3f um, t_stop=%.3f ps) | E=35 MeV -> %.3f mg/cm^2 (%.3f um, t_stop=%.3f ps)",
                     rng_50, rng_50 * (10.0 / 19.30), tstop_50, rng_35, rng_35 * (10.0 / 19.30), tstop_35))

    # --- Part 1B: Target exit broadening (1.0 mg/cm^2 40Ca) & 5.0 vs 10.0 mg/cm^2 Au stopper check ---
    n_depth = 20
    depths_ca = [(k - 0.5) / n_depth * 1.0 for k in 1:n_depth]
    vz_bare = [10.0 * vz for (_, _, vz) in recoils]
    vz_exit_all = Float64[]
    E_exit_all = Float64[]
    punch_5mg = 0
    vexit_5mg_sum = 0.0
    punch_10mg = 0
    vexit_10mg_sum = 0.0
    punch_15mg = 0

    for (vx, vy, vz) in recoils
        v_cm_ns = sqrt(vx^2 + vy^2 + vz^2)
        beta = v_cm_ns / C_CM_NS
        E_rec = 0.5 * 64.0 * M_U_MEV * beta^2
        cos_th = vz / v_cm_ns
        for z0 in depths_ca
            rem_ca = (1.0 - z0) / max(0.2, cos_th)
            E_ca_out, _, _, st_ca = integrate_slab(E_rec, rem_ca, 1.55, 32, 64, 20, 40; dx=0.005)
            @assert !st_ca
            push!(E_exit_all, E_ca_out)
            v_exit = speed_um_ps(E_ca_out, 64)
            push!(vz_exit_all, v_exit * cos_th)

            # Test 5.0 vs 10.0 vs 15.0 mg/cm^2 Au stopper
            E_5, _, _, st_5 = integrate_slab(E_ca_out, 5.0 / max(0.2, cos_th), 19.30, 32, 64, 79, 197; dx=0.005)
            if !st_5
                punch_5mg += 1
                vexit_5mg_sum += speed_um_ps(E_5, 64) / C_UM_PS
            end
            E_10, _, _, st_10 = integrate_slab(E_ca_out, 10.0 / max(0.2, cos_th), 19.30, 32, 64, 79, 197; dx=0.005)
            if !st_10
                punch_10mg += 1
                vexit_10mg_sum += speed_um_ps(E_10, 64) / C_UM_PS
            end
            _, _, _, st_15 = integrate_slab(E_ca_out, 15.0 / max(0.2, cos_th), 19.30, 32, 64, 79, 197; dx=0.005)
            if !st_15
                punch_15mg += 1
            end
        end
    end
    @assert punch_15mg == 0
    mean_vz_bare = sum(vz_bare) / length(vz_bare)
    mean_vz_exit = sum(vz_exit_all) / length(vz_exit_all)
    mean_E_exit = sum(E_exit_all) / length(E_exit_all)
    frac_punch_5 = 100.0 * punch_5mg / length(E_exit_all)
    mean_vc_punch_5 = punch_5mg > 0 ? 100.0 * vexit_5mg_sum / punch_5mg : 0.0
    frac_punch_10 = 100.0 * punch_10mg / length(E_exit_all)
    mean_vc_punch_10 = punch_10mg > 0 ? 100.0 * vexit_10mg_sum / punch_10mg : 0.0

    logline(@sprintf("\n1.0 mg/cm^2 40Ca target exit (N=141 recoils x 20 depths = %d trajectories):", length(vz_exit_all)))
    logline(@sprintf("  <v_z> bare = %.3f um/ps -> <v_z> Ca-exit = %.3f um/ps (<E_exit> = %.2f MeV)", mean_vz_bare, mean_vz_exit, mean_E_exit))
    logline(@sprintf("  Stopper check: 5.0 mg/cm^2 Au punches %.1f%% (<v_exit/c>=%.2f%%) | 10.0 mg/cm^2 Au punches %.1f%% (<v_exit/c>=%.2f%%) | 15.0 mg/cm^2 Au stops 100.0%%",
                     frac_punch_5, mean_vc_punch_5, frac_punch_10, mean_vc_punch_10))

    dists = [50.0, 90.0, 180.0, 320.0, 1000.0]
    models_tau = [
        ("Axial Gogny D1S (74.28 ps)", 74.28),
        ("OSp(176|24) QPM (20.00 ps)", 20.00),
        ("3D AMP+GCM std (16.08 ps)",  16.08),
        ("3D AMP+GCM LOI (10.74 ps)",  10.74),
    ]
    logline("\nPlunger R_shift Target-Thickness Comparison (Bare Vacuum vs. 1.0 mg/cm^2 40Ca Target Slowed):")
    logline("Model                      |   50 um (bare/Ca) |   90 um (bare/Ca) |  180 um (bare/Ca) |  320 um (bare/Ca) | 1000 um (bare/Ca)")
    logline("---------------------------+-------------------+-------------------+-------------------+-------------------+------------------")
    for (lbl, tau) in models_tau
        cols = String[]
        for d in dists
            rb = 100.0 * sum(1.0 - exp(-d / (vz * tau)) for vz in vz_bare) / length(vz_bare)
            rc = 100.0 * sum(1.0 - exp(-d / (vz * tau)) for vz in vz_exit_all) / length(vz_exit_all)
            push!(cols, @sprintf("%5.2f%% / %5.2f%%", rb, rc))
        end
        logline(@sprintf("%-26s | %s", lbl, join(cols, " | ")))
    end

    # --- Part 1C: Day-6 DSAM F(tau) in 10.0 mg/cm^2 Au backing ---
    dt_ps = 0.002
    t_max_ps = 4.0
    nsteps = Int(round(t_max_ps / dt_ps))
    tgrid = [(k - 1) * dt_ps for k in 1:(nsteps + 1)]
    mean_ratios = zeros(Float64, nsteps + 1)
    n_traj_dsam = 0
    for (vx, vy, vz) in recoils
        v_cm_ns = sqrt(vx^2 + vy^2 + vz^2)
        beta = v_cm_ns / C_CM_NS
        E_rec = 0.5 * 64.0 * M_U_MEV * beta^2
        cos_th = vz / v_cm_ns
        for z0 in depths_ca
            rem_ca = (1.0 - z0) / max(0.2, cos_th)
            mean_ratios .+= trace_dsam_trajectory(E_rec, rem_ca, 10.0 / max(0.2, cos_th), 32, 64; dt_ps=dt_ps, t_max_ps=t_max_ps)
            n_traj_dsam += 1
        end
    end
    mean_ratios ./= n_traj_dsam

    function compute_F_tau(tau_ps::Float64)::Float64
        acc = 0.0
        for k in 1:nsteps
            # Trapezoidal integration of (1/tau) * ratio(t) * exp(-t/tau)
            f1 = mean_ratios[k] * exp(-tgrid[k] / tau_ps)
            f2 = mean_ratios[k + 1] * exp(-tgrid[k + 1] / tau_ps)
            acc += 0.5 * (f1 + f2) * dt_ps
        end
        return acc / tau_ps
    end

    logline("\nDay-6 DSAM Doppler Attenuation Factors F(tau) (1.0 mg/cm^2 40Ca on 10.0 mg/cm^2 Au Backing):")
    dsam_states = [
        ("66Ge DSAM fast    ", 0.15),
        ("66Ge DSAM mid-fast", 0.30),
        ("66Ge DSAM mid-slow", 0.50),
        ("64Ge 4+_1 (LOI)   ", 0.612),
        ("66Ge DSAM slow    ", 0.75),
        ("64Ge 4+_1 (std)   ", 0.858),
        ("64Ge 2+_1 (LOI)   ", 2.858),
        ("64Ge 2+_1 (std)   ", 4.012),
    ]
    prev_F = 1.0
    for (lbl, tau) in dsam_states
        Fval = compute_F_tau(tau)
        @assert 0.0 < Fval < prev_F
        prev_F = Fval
        logline(@sprintf("  %-20s (tau = %5.3f ps): F(tau) = %.4f (effective <v_z>/<v_z0> = %5.2f%%)",
                         lbl, tau, Fval, 100.0 * Fval))
    end

    # --- Part 2: EUCLIDES + NEDA Binomial Leakage Matrix into the 2alpha Gate ---
    eps_alpha = 0.45
    eps_n = 0.30
    sig_g64 = sum_sig * get(counts, (32, 64), 0) / total_valid
    sig_g63 = sum_sig * get(counts, (32, 63), 0) / total_valid
    sig_ga63 = sum_sig * get(counts, (31, 63), 0) / total_valid
    sig_zn62 = sum_sig * get(counts, (30, 62), 0) / total_valid
    sig_zn60 = sum_sig * get(counts, (30, 60), 0) / total_valid

    gem_channels = [
        ("64Ge (2a)  ", 2, 0, 0, sig_g64),
        ("63Ge (2a1n)", 2, 0, 1, sig_g63),
        ("63Ga (2a1p)", 2, 1, 0, sig_ga63),
        ("62Zn (2a2p)", 2, 2, 0, sig_zn62),
        ("60Zn (3a)  ", 3, 0, 0, sig_zn60),
    ]
    euro_channels = [
        ("64Ge (2a)  ", 2, 0, 0, 0.64),
        ("63Ge (2a1n)", 2, 0, 1, 0.11),
        ("63Ga (2a1p)", 2, 1, 0, 20.0),
        ("62Zn (2a2p)", 2, 2, 0, 130.0),
    ]

    function p_2a_gate(na::Int, np::Int, nn::Int, ep::Float64)::Float64
        na >= 2 || return 0.0
        p_a = na == 2 ? eps_alpha^2 : (1.0 - (1.0 - eps_alpha)^na - na * eps_alpha * (1.0 - eps_alpha)^(na - 1))
        return p_a * ((1.0 - ep)^np) * ((1.0 - eps_n)^nn)
    end

    logline("\nPart 2: EUCLIDES + NEDA Binomial 2alpha-Gate Leakage Matrix (eps_alpha = 0.45, eps_n = 0.30):")
    for (scen, chans) in [("1M GEMINI++ Cross Sections", gem_channels), ("EUROBALL 125 MeV Reference", euro_channels)]
        logline("\n  Scenario: $scen")
        logline("  eps_p | sig_eff(64Ge) | leak(63Ge) | leak(63Ga) | leak(62Zn) | S/B Ratio | 2a-Gate Purity")
        logline("  ------+---------------+------------+------------+------------+-----------+---------------")
        prev_pur = 0.0
        for ep in [0.60, 0.65, 0.70, 0.75]
            vals = Dict{String, Float64}()
            for (name, na, np, nn, sig) in chans
                vals[strip(name)] = sig * p_2a_gate(na, np, nn, ep)
            end
            s_sig = vals["64Ge (2a)"]
            bg = sum(v for (k, v) in vals if k != "64Ge (2a)")
            sb = s_sig / bg
            pur = 100.0 * s_sig / (s_sig + bg)
            @assert pur > prev_pur
            prev_pur = pur
            logline(@sprintf("  %.2f  | %10.4f mb | %7.4f mb | %7.3f mb | %7.3f mb | %9.4f | %12.2f%%",
                             ep, s_sig, vals["63Ge (2a1n)"], vals["63Ga (2a1p)"], vals["62Zn (2a2p)"], sb, pur))
        end
    end

    rt = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", rt))
    logline("ALL_AGATA_SRIM_DSAM_EUCLIDES_CHECKS_PASSED")
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Wrote report: ", REPORT_PATH)
end

run_suite()
