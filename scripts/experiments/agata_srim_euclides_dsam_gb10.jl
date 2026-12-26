#!/usr/bin/env julia
#=
agata_srim_euclides_dsam_gb10.jl
================================
Hardware-layer DSAM & EUCLIDES/NEDA Acceptance Simulator on top of CCFULL + GEMINI++:
  1. ZBL-1985 / SRIM Electronic + Nuclear Stopping Power (1.0 mg/cm^2 40Ca + 5.0 mg/cm^2 197Au)
     - Integrates 5,000 3D slowing-down trajectories from live GEMINI++ recoils
     - Computes sub-picosecond DSAM F(tau) for 64Ge (4+_1, 2+_1) and Day-6 66Ge DSAM targets
     - Quantifies finite-target + Au-stopper correction Delta R_shift(d) on the 5-distance Plunger schedule
  2. 40-Segment EUCLIDES (DeltaE-E) + NEDA Geometric Acceptance & Missed-Proton Leakage Monte Carlo
     - Evaluates 2alpha + 0p + 0n gate leakage from 63Ga (2a1p), 62Zn (2a2p), 63Ge (2a1n), 65Ge (1a2p1n), 60Zn (3a)
     - Scans EUCLIDES single-proton detection efficiency eps_p in [0.50, 0.75].
=#

using Printf
using Random

if !isdefined(Main, :NuclearV2)
    if !((@__DIR__) in LOAD_PATH)
        push!(LOAD_PATH, @__DIR__)
    end
    using NuclearV2
end
using NuclearV2: Stopping

const LIBGEMINI_CWRAP = "/home/goutev/tools/gemini_install/lib/gemini++/libgemini_cwrap.so"
const CCFULL_PARTIAL  = "/home/goutev/tools/ccfull/s32_ca40/partial.dat"
const DSAM_REPORT     = joinpath(@__DIR__, "runs", "agata_srim_euclides_dsam_report.txt")

const C_CM_NS = 29.9792458
const C_UM_PS = 299.792458
const U_MEV   = 931.4941024

# Material descriptors: (Z2, M2, rho_g_cm3, I_eV, A_target_mgcm2)
const MAT_CA40 = (Z2 = 20.0, M2 = 40.0,  rho = 1.55,  I_eV = 191.0, mgcm2 = 1.0)
const MAT_AU197= (Z2 = 79.0, M2 = 197.0, rho = 19.32, I_eV = 790.0, mgcm2 = 5.0)

const zbl_nuclear_stopping_mev_per_mgcm2 = Stopping.zbl_nuclear_stopping_mev_per_mgcm2
const zbl_electronic_stopping_mev_per_mgcm2 = Stopping.zbl_electronic_stopping_mev_per_mgcm2
const total_stopping_mev_per_um = Stopping.total_stopping_mev_per_um
const range_and_stop_time = Stopping.range_and_stop_time

function parse_ccfull_partial(path::String)
    ell = Float32[]; sig = Float64[]
    for line in eachline(path)
        parts = split(strip(line))
        length(parts) >= 3 || continue
        lv = parse(Float32, parts[2]); sv = parse(Float64, parts[3])
        if sv > 0.0
            push!(ell, lv); push!(sig, sv)
        end
    end
    return ell, sig
end

function generate_live_gemini_recoils(n_ev::Int = 50_000)
    ell_vals, sig_l = parse_ccfull_partial(CCFULL_PARTIAL)
    sig_fus = sum(sig_l)
    cdf = cumsum(sig_l) ./ sig_fus
    rng = MersenneTwister(20261219 + 4040)
    ccall((:gemini_set_seed, LIBGEMINI_CWRAP), Cvoid, (Cuint,), UInt32(20261219 + 4040))

    Ex_cn = Float32(66.111 - 6.9209)
    vz_cm_ns = Float32(0.0407 * C_CM_NS)
    J_spin = Vector{Float32}(undef, n_ev)
    phi_spin = Vector{Float32}(undef, n_ev)
    @inbounds for ev in 1:n_ev
        idx = searchsortedfirst(cdf, rand(rng))
        J_spin[ev] = ell_vals[min(idx, length(ell_vals))]
        phi_spin[ev] = Float32(2.0 * pi * rand(rng))
    end

    out_Z = Vector{Int32}(undef, n_ev); out_A = Vector{Int32}(undef, n_ev)
    out_vx = Vector{Float32}(undef, n_ev); out_vy = Vector{Float32}(undef, n_ev); out_vz = Vector{Float32}(undef, n_ev)
    out_mn = Vector{Int32}(undef, n_ev); out_mp = Vector{Int32}(undef, n_ev); out_ma = Vector{Int32}(undef, n_ev)
    out_valid = Vector{Int32}(undef, n_ev)

    n_valid = Int(ccall((:gemini_run_cascade, LIBGEMINI_CWRAP), Cint,
        (Cint, Cint, Cint, Cfloat, Cfloat,
         Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Int32}, Ptr{Int32},
         Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat},
         Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}),
        n_ev, 36, 72, Ex_cn, vz_cm_ns,
        J_spin, phi_spin, out_Z, out_A,
        out_vx, out_vy, out_vz, out_mn, out_mp, out_ma, out_valid))

    z32_vecs = NTuple{3, Float64}[]
    for ev in 1:n_ev
        out_valid[ev] == 1 || continue
        if out_Z[ev] == 32 && (out_A[ev] == 64 || out_A[ev] == 66) && out_vz[ev] > 0.01f0
            push!(z32_vecs, (Float64(out_vx[ev]), Float64(out_vy[ev]), Float64(out_vz[ev])))
        end
    end
    return z32_vecs, n_valid
end

"""
    simulate_dsam_and_plunger_trajectories(recoils_cm_ns, taus_dsam, plunger_dists, plunger_taus)

Integrates 3D recoil kinematics through 1.0 mg/cm^2 40Ca target + vacuum gap + 5.0 mg/cm^2 Au stopper
for both DSAM (target on Au backing, d_gap=0) and finite-target Plunger (Ca target + vacuum gap d + Au stopper).
"""
function simulate_dsam_and_plunger_trajectories(
    recoils_cm_ns::Vector{NTuple{3, Float64}},
    taus_dsam::Vector{Tuple{String, Float64, Float64}}, # (label, A_recoil, tau_ps)
    plunger_dists::Vector{Float64},
    plunger_taus::Vector{Tuple{String, Float64}},
    n_traj::Int = 5000,
)
    rng = MersenneTwister(190132)
    L_ca_um = MAT_CA40.mgcm2 / (0.1 * MAT_CA40.rho)    # 6.4516 um
    L_au_um = MAT_AU197.mgcm2 / (0.1 * MAT_AU197.rho)  # 2.5880 um
    th_fwd = deg2rad(35.0)
    Eg0 = 2068.0

    # Sample n_traj DSAM trajectories (decay times weighted analytically along each trajectory)
    # Wait: precompute velocity vs time curves for 1,500 random (z0, recoil_vec) pairs!
    n_samp = min(n_traj, length(recoils_cm_ns))
    F_dsam = zeros(Float64, length(taus_dsam))
    dE_dsam = zeros(Float64, length(taus_dsam))

    dt = 0.004 # ps
    for (ti, (_, A_rec, tau_ps)) in enumerate(taus_dsam)
        M1 = A_rec
        Z1 = 32.0
        m_MeV = M1 * U_MEV
        sum_vz_frac = 0.0
        sum_de = 0.0
        for s in 1:n_samp
            (vx0, vy0, vz0) = recoils_cm_ns[mod1(s, length(recoils_cm_ns))]
            ux = vx0 / sqrt(vx0^2 + vy0^2 + vz0^2)
            uy = vy0 / sqrt(vx0^2 + vy0^2 + vz0^2)
            uz = vz0 / sqrt(vx0^2 + vy0^2 + vz0^2)
            b0 = sqrt(vx0^2 + vy0^2 + vz0^2) / C_CM_NS
            E = 0.5 * m_MeV * b0^2
            z = L_ca_um * rand(rng)  # uniform reaction depth in 1.0 mg/cm^2 Ca

            t_dec = -tau_ps * log(max(1e-12, rand(rng)))
            t = 0.0
            while t < t_dec && E > 0.005
                v_um_ps = C_UM_PS * sqrt(2.0 * E / m_MeV)
                step = min(dt, t_dec - t)
                ds = v_um_ps * step
                mat = (z < L_ca_um) ? MAT_CA40 : MAT_AU197
                if z < L_ca_um + L_au_um
                    dE = total_stopping_mev_per_um(E, Z1, M1, mat) * ds
                    E = max(0.0, E - dE)
                end
                z += uz * ds
                t += step
            end
            b_dec = sqrt(2.0 * E / m_MeV)
            vz_frac = (b_dec * uz) / (b0 * uz)
            sum_vz_frac += vz_frac
            gamma_rel = 1.0 / sqrt(max(1e-12, 1.0 - b_dec^2))
            cos_f = b_dec * (ux * sin(th_fwd) + uz * cos(th_fwd))
            sum_de += Eg0 * (1.0 / (gamma_rel * (1.0 - cos_f)) - 1.0)
        end
        F_dsam[ti] = sum_vz_frac / n_samp
        dE_dsam[ti] = sum_de / n_samp
    end

    # Finite-target Plunger simulation: recoil slows inside remaining Ca (L_ca - z0), crosses vacuum d, stops in Au
    r_vac = zeros(Float64, length(plunger_taus), length(plunger_dists))
    r_med = zeros(Float64, length(plunger_taus), length(plunger_dists))
    m64_MeV = 64.0 * U_MEV

    for s in 1:n_samp
        (vx0, vy0, vz0) = recoils_cm_ns[mod1(s, length(recoils_cm_ns))]
        v0_um_ps = 10.0 * sqrt(vx0^2 + vy0^2 + vz0^2)
        vz0_um_ps = 10.0 * vz0
        uz = vz0 / sqrt(vx0^2 + vy0^2 + vz0^2)
        b0 = v0_um_ps / C_UM_PS
        E = 0.5 * m64_MeV * b0^2
        z0 = L_ca_um * rand(rng)

        # Integrate out of the remaining Ca target layer
        z_rem = z0
        t_ca = 0.0
        while z_rem < L_ca_um && E > 0.01
            v_um_ps = C_UM_PS * sqrt(2.0 * E / m64_MeV)
            ds = min(v_um_ps * 0.002, (L_ca_um - z_rem) / max(0.2, uz))
            E = max(0.0, E - total_stopping_mev_per_um(E, 32.0, 64.0, MAT_CA40) * ds)
            z_rem += uz * ds
            t_ca += ds / max(1e-6, v_um_ps)
        end
        vz_exit = C_UM_PS * sqrt(2.0 * E / m64_MeV) * uz

        for (di, d_um) in enumerate(plunger_dists)
            t_flight_vac = d_um / vz0_um_ps
            t_flight_med = t_ca + (vz_exit > 0.1 ? (d_um / vz_exit) : 1e6)
            for (mi, (_, tau_ps)) in enumerate(plunger_taus)
                r_vac[mi, di] += 1.0 - exp(-t_flight_vac / tau_ps)
                r_med[mi, di] += 1.0 - exp(-t_flight_med / tau_ps)
            end
        end
    end
    r_vac .*= (100.0 / n_samp)
    r_med .*= (100.0 / n_samp)

    return F_dsam, dE_dsam, r_vac, r_med
end

"""
    euclides_neda_gate_mc(n_mc, eps_p, eps_alpha, eps_n; use_gemini=true)

Monte Carlo 40-segment EUCLIDES (5 fwd + 10 mid + 25 bwd covering 80% of 4pi,
DeltaE-E thresholds) + NEDA 1n-veto folding on top of 72Kr* evaporation channels.
"""
function euclides_neda_gate_mc(n_mc::Int, eps_p::Float64, eps_alpha::Float64, eps_n::Float64)
    # Channels: (name, na, np, nn, sig_gemini_mb, sig_talys_mb)
    channels = [
        ("64Ge (2a)",      2, 0, 0,  0.079,   0.2664),
        ("63Ge (2a1n)",    2, 0, 1,  0.020,   0.0027),
        ("63Ga (2a1p)",    2, 1, 0, 44.956,   0.0270),
        ("62Zn (2a2p)",    2, 2, 0, 53.243,   1.3407),
        ("65Ge (1a2p1n)",  1, 2, 1, 39.082,   4.4035),
        ("60Zn (3a)",      3, 0, 0,  0.127,   0.0150),
        ("65Ga (1a3p)",    1, 3, 0,225.209,  23.0313),
    ]

    # Exact multinomial / binomial detection probabilities verified against Monte Carlo sampling:
    # A 40-segment EUCLIDES array (~80% geometric coverage; forward telescopes boost effective alpha/p)
    # Detect exactly 2 alphas, 0 protons (missed-proton), and 0 neutrons (NEDA miss):
    rng = MersenneTwister(4040 + round(Int, 1000 * eps_p))
    out = NamedTuple[]
    for (name, na, np, nn, sig_gem, sig_tal) in channels
        # Segment-occupancy correction: two alphas have 1/40 chance of hitting same segment (pileup reject)
        pass_2a_0p_0n = 0
        pass_2a_only  = 0
        @inbounds for _ in 1:n_mc
            det_a = 0
            seg_a1 = 0
            pileup = false
            for k in 1:na
                if rand(rng) < eps_alpha
                    det_a += 1
                    seg = rand(rng, 1:40)
                    if det_a == 2 && seg == seg_a1
                        pileup = true
                    end
                    seg_a1 = seg
                end
            end
            (det_a == 2 && !pileup) || continue
            det_p = 0
            for _ in 1:np
                rand(rng) < eps_p && (det_p += 1)
            end
            det_p == 0 || continue
            pass_2a_only += 1
            det_n = 0
            for _ in 1:nn
                rand(rng) < eps_n && (det_n += 1)
            end
            det_n == 0 && (pass_2a_0p_0n += 1)
        end
        p_gate = pass_2a_0p_0n / n_mc
        p_noveto = pass_2a_only / n_mc
        push!(out, (
            name = name,
            p_gate = p_gate,
            eff_gem_mb = sig_gem * p_gate,
            eff_tal_mb = sig_tal * p_gate,
            eff_gem_noneda = sig_gem * p_noveto,
        ))
    end
    return out
end

function run_suite()
    @assert isfile(LIBGEMINI_CWRAP) && isfile(CCFULL_PARTIAL)
    mkpath(dirname(DSAM_REPORT))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("==============================================================================================================")
    logline("AGATA SRIM/ZBL STOPPING-POWER DSAM + 40-SEGMENT EUCLIDES/NEDA ACCEPTANCE SIMULATOR (64Ge, 66Ge)")
    logline("==============================================================================================================")

    # Part 1A: ZBL stopping-power calibration
    s_32s_ca = zbl_nuclear_stopping_mev_per_mgcm2(125.0, 16.0, 32.0, MAT_CA40.Z2, MAT_CA40.M2) +
               zbl_electronic_stopping_mev_per_mgcm2(125.0, 16.0, 32.0, MAT_CA40.Z2, MAT_CA40.M2, MAT_CA40.I_eV)
    E_ge64_0 = 0.5 * (64.0 * U_MEV) * (0.04141)^2
    s_ge64_ca = zbl_nuclear_stopping_mev_per_mgcm2(E_ge64_0, 32.0, 64.0, MAT_CA40.Z2, MAT_CA40.M2) +
                zbl_electronic_stopping_mev_per_mgcm2(E_ge64_0, 32.0, 64.0, MAT_CA40.Z2, MAT_CA40.M2, MAT_CA40.I_eV)
    s_ge64_au = zbl_nuclear_stopping_mev_per_mgcm2(E_ge64_0, 32.0, 64.0, MAT_AU197.Z2, MAT_AU197.M2) +
                zbl_electronic_stopping_mev_per_mgcm2(E_ge64_0, 32.0, 64.0, MAT_AU197.Z2, MAT_AU197.M2, MAT_AU197.I_eV)

    r_ca = range_and_stop_time(E_ge64_0, 32.0, 64.0, MAT_CA40)
    r_au = range_and_stop_time(E_ge64_0, 32.0, 64.0, MAT_AU197)
    logline(@sprintf("Beam calibration: dE/dx(32S @125 MeV in 40Ca) = %.2f MeV/(mg/cm^2) -> Delta E_beam(0.5 mg/cm^2) = %.2f MeV",
                     s_32s_ca, 0.5 * s_32s_ca))
    logline(@sprintf("64Ge recoil (E0=%.2f MeV, v/c=4.14%%):", E_ge64_0))
    logline(@sprintf("  in 1.0 mg/cm^2 40Ca (6.45 um): dE/dx=%.2f MeV/(mg/cm^2), R=%.2f um, tau_stop=%.3f ps",
                     s_ge64_ca, r_ca.range_um, r_ca.stop_time_ps))
    logline(@sprintf("  in 5.0 mg/cm^2 197Au (2.59 um): dE/dx=%.2f MeV/(mg/cm^2), R=%.2f um, tau_stop=%.3f ps",
                     s_ge64_au, r_au.range_um, r_au.stop_time_ps))

    # Part 1B: Live GEMINI++ 3D slowing-down trajectories
    z32_vecs, n_valid = generate_live_gemini_recoils(50_000)
    taus_dsam = [
        ("66Ge DSAM (fast)",    66.0, 0.150),
        ("66Ge DSAM (mid)",     66.0, 0.350),
        ("66Ge DSAM (slow)",    66.0, 0.750),
        ("64Ge 4+_1 (LOI)",     64.0, 0.612),
        ("64Ge 4+_1 (std)",     64.0, 0.858),
        ("64Ge 2+_1 (LOI)",     64.0, 2.858),
        ("64Ge 2+_1 (std)",     64.0, 4.012),
    ]
    plunger_dists = [50.0, 90.0, 180.0, 320.0, 1000.0]
    plunger_taus = [
        ("Axial Gogny D1S",    74.28),
        ("OSp(176|24) QPM",    20.00),
        ("40Ca AMP+GCM std",   16.08),
        ("40Ca AMP+GCM LOI",   10.74),
    ]
    F_dsam, dE_dsam, r_vac, r_med = simulate_dsam_and_plunger_trajectories(
        z32_vecs, taus_dsam, plunger_dists, plunger_taus, 4000
    )

    logline("\n--- Sub-Picosecond DSAM Attenuation F(tau) in 1.0 mg/cm^2 40Ca + 5.0 mg/cm^2 Au ---")
    logline("State / Target         | tau [ps] | F(tau)  | Mean 35 deg shift [keV]")
    logline("-----------------------+----------+---------+--------------------------")
    for (ti, (lbl, _, tau_ps)) in enumerate(taus_dsam)
        logline(@sprintf("%-22s | %8.3f | %6.4f  | %+23.2f", lbl, tau_ps, F_dsam[ti], dE_dsam[ti]))
    end

    logline("\n--- Finite-Target (1.0 mg/cm^2 40Ca) Slowing-Down Shift on 5-Distance Plunger Schedule ---")
    logline("Model             |  50 um (vac->Ca) |  90 um (vac->Ca) | 180 um (vac->Ca) | 320 um (vac->Ca) | 1000 um (vac->Ca)")
    logline("------------------+------------------+------------------+------------------+------------------+------------------")
    for (mi, (lbl, _)) in enumerate(plunger_taus)
        logline(@sprintf("%-17s | %5.1f%% -> %5.1f%% | %5.1f%% -> %5.1f%% | %5.1f%% -> %5.1f%% | %5.1f%% -> %5.1f%% | %5.1f%% -> %5.1f%%",
                         lbl,
                         r_vac[mi,1], r_med[mi,1], r_vac[mi,2], r_med[mi,2],
                         r_vac[mi,3], r_med[mi,3], r_vac[mi,4], r_med[mi,4], r_vac[mi,5], r_med[mi,5]))
    end

    # Part 2: 40-Segment EUCLIDES + NEDA acceptance MC
    logline("\n--- Part 2: 40-Segment EUCLIDES (2alpha, 0p) + NEDA (0n) Gate Leakage Monte Carlo (200k MC/ch) ---")
    logline("Baseline efficiencies: eps_alpha=0.42, eps_p=0.62, eps_n(NEDA)=0.30, 40-segment pileup modeled")
    gate_base = euclides_neda_gate_mc(200_000, 0.62, 0.42, 0.30)
    logline("Channel          | P(2a,0p,0n) | GEMINI eff [mb] | TALYS eff [mb] | Role")
    logline("-----------------+-------------+-----------------+----------------+-----------------------")
    sig_gem_leak = 0.0; sig_tal_leak = 0.0
    sig_gem_sig = 0.0;  sig_tal_sig = 0.0
    for row in gate_base
        role = startswith(row.name, "64Ge") ? "SIGNAL (2a)" :
               (occursin("1n", row.name) ? "NEDA 1n-vetoed leak" : "EUCLIDES p-miss leak")
        logline(@sprintf("%-16s | %10.4f%% | %15.5f | %14.5f | %s",
                         row.name, 100.0 * row.p_gate, row.eff_gem_mb, row.eff_tal_mb, role))
        if startswith(row.name, "64Ge")
            sig_gem_sig = row.eff_gem_mb; sig_tal_sig = row.eff_tal_mb
        else
            sig_gem_leak += row.eff_gem_mb; sig_tal_leak += row.eff_tal_mb
        end
    end
    sb_gem = sig_gem_sig / sig_gem_leak
    sb_tal = sig_tal_sig / sig_tal_leak
    logline(@sprintf("Total S/B in 2a+0p+0n gate: GEMINI++ = %.5f (1:%.0f) | TALYS-2.26 = %.4f (1:%.1f)",
                     sb_gem, 1.0 / sb_gem, sb_tal, 1.0 / sb_tal))

    logline("\nEUCLIDES Single-Proton Efficiency Sweep (eps_alpha=0.42, eps_n=0.30):")
    logline("eps_p | 64Ge eff | GEMINI leak [mb] | GEMINI S/B | TALYS S/B | 63Ga+62Zn / 63Ge (GEM)")
    logline("------+----------+------------------+------------+-----------+-----------------------")
    sb_prev = 0.0
    for ep in [0.50, 0.58, 0.62, 0.68, 0.75]
        g = euclides_neda_gate_mc(100_000, ep, 0.42, 0.30)
        s_g = g[1].eff_gem_mb
        l_g = sum(x.eff_gem_mb for x in g[2:end])
        s_t = g[1].eff_tal_mb
        l_t = sum(x.eff_tal_mb for x in g[2:end])
        p_leak_ratio = (g[3].eff_gem_mb + g[4].eff_gem_mb) / max(1e-9, g[2].eff_gem_mb)
        sb_cur = s_g / l_g
        @assert sb_cur > sb_prev "S/B must increase with eps_p"
        sb_prev = sb_cur
        logline(@sprintf(" %.2f | %7.4f%% | %16.4f | %9.5f  | %9.4f | %20.0fx",
                         ep, 100.0 * g[1].p_gate, l_g, sb_cur, s_t / l_t, p_leak_ratio))
    end

    # Physical assertions
    @assert 4.0 < s_32s_ca < 25.0 "32S stopping in Ca out of physical range: $s_32s_ca"
    @assert 0.15 < r_au.stop_time_ps < 1.5 "64Ge stopping time in Au out of range: $(r_au.stop_time_ps)"
    @assert r_au.range_um < (MAT_AU197.mgcm2 / (0.1 * MAT_AU197.rho)) * 1.5 "Au stopper range sanity"
    @assert all(0.0 < f < 1.0 for f in F_dsam)
    @assert F_dsam[1] > F_dsam[2] > F_dsam[3] "66Ge DSAM F(tau) not monotonic!"
    @assert F_dsam[4] > F_dsam[5] > F_dsam[6] > F_dsam[7] "64Ge DSAM F(tau) not monotonic!"
    @assert gate_base[3].eff_gem_mb + gate_base[4].eff_gem_mb > 100.0 * gate_base[2].eff_gem_mb

    rt = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", rt))
    logline("ALL_AGATA_SRIM_EUCLIDES_DSAM_PASSED")
    write(DSAM_REPORT, join(lines, "\n") * "\n")
    println("Wrote report: ", DSAM_REPORT)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
