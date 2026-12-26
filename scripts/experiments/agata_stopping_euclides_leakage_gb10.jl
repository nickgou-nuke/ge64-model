#!/usr/bin/env julia
#=
agata_stopping_euclides_leakage_gb10.jl
=======================================
Hardware Response Layers 1 & 2 on top of CCFULL + GEMINI++ + TALYS-2.2:
  Part 1: Lindhard-Scharff electronic + Ziegler universal nuclear stopping powers
          in 1.0 mg/cm^2 40Ca target + 5.0 mg/cm^2 197Au stopper (RK4 slowdown):
          - DSAM attenuation factor F(tau) for 64Ge (4+_1, 2+_1) and Day-6 DSAM (64Zn, 66Ge 3^-_1)
          - Finite-stopper slowing-down shift dR_shift on 64Ge 3^-_1 (d = 90, 500, 1300 um)
  Part 2: EUCLIDES DeltaE-E Proton-Leakage & NEDA 1n-Veto Purity Matrix into 2alpha gate
          across eps_p in {0.55, 0.65, 0.70, 0.75} for GEMINI++ (10^6) & TALYS-2.2 yields.
=#

using Printf

if !isdefined(Main, :NuclearV2)
    if !((@__DIR__) in LOAD_PATH)
        push!(LOAD_PATH, @__DIR__)
    end
    using NuclearV2
end
using NuclearV2: Stopping

const REPORT_OUT = joinpath(@__DIR__, "runs", "agata_stopping_euclides_leakage_report.txt")

const AMU_MEV = 931.4941024
const C_UM_PS = 299.792458

function stopping_power_MeV_per_mgcm2(E_MeV::Float64, Z1::Int, A1::Float64, Z2::Int, A2::Float64)::Float64
    return Stopping.lss_bethe_stopping_mev_per_mgcm2(E_MeV, Z1, A1, Z2, A2)[1]
end

# Integrate 1D recoil trajectory v(t) [um/ps] in Au stopper from v0 = beta0 * c to stop via RK4
function integrate_au_slowdown(beta0::Float64, Z1::Int, A1::Float64)
    rho_Au = 19.32
    mgcm2_per_um = 0.1 * rho_Au
    M_MeV = A1 * AMU_MEV
    v0 = beta0 * C_UM_PS
    dt = 0.002

    function dvdt(v::Float64)::Float64
        v <= 1e-6 && return 0.0
        E_MeV = 0.5 * M_MeV * (v / C_UM_PS)^2
        S_MeV_um = Stopping.total_stopping_mev_per_um(E_MeV, Z1, A1, 79, 196.967, rho_Au)
        return -(C_UM_PS^2 / M_MeV) * S_MeV_um
    end

    ts = Float64[0.0]
    vs = Float64[v0]
    t = 0.0; v = v0
    while v > 1e-4 * v0 && t < 5.0
        k1 = dvdt(v)
        k2 = dvdt(max(0.0, v + 0.5 * dt * k1))
        k3 = dvdt(max(0.0, v + 0.5 * dt * k2))
        k4 = dvdt(max(0.0, v + dt * k3))
        v_next = max(0.0, v + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        t += dt
        v = v_next
        push!(ts, t); push!(vs, v)
    end
    x_stop = sum(0.5 * (vs[i] + vs[i + 1]) * dt for i in 1:(length(ts) - 1))
    return (ts=ts, vs=vs, dt=dt, t_stop=t, x_stop=x_stop, v0=v0, Z1=Z1, A1=A1, E0_MeV=0.5 * M_MeV * beta0^2)
end

function dsam_attenuation(traj, tau_ps::Float64)::Float64
    return Stopping.dsam_attenuation_factor(tau_ps, traj.E0_MeV, traj.Z1, traj.A1, 79, 196.967, 19.32)
end

function run_suite()
    mkpath(dirname(REPORT_OUT))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("========================================================================================================")
    logline("HARDWARE RESPONSE LAYER: ZIEGLER/LSS STOPPING POWER + EUCLIDES PROTON LEAKAGE / NEDA VETO PURITY")
    logline("========================================================================================================")

    # Part 1: Target energy loss check (32S at 125 MeV in 1.0 mg/cm^2 40Ca) & Au stopper slowdown
    S_32S_Ca = stopping_power_MeV_per_mgcm2(122.0, 16, 31.972, 20, 39.963)
    dE_Ca_full = S_32S_Ca * 1.0   # 1.0 mg/cm^2 40Ca target
    logline("\n--- Part 1: LSS + ZBL Stopping Powers in 40Ca Target (1.0 mg/cm^2) & 197Au Stopper (5.0 mg/cm^2) ---")
    logline(@sprintf("32S (122 MeV) in 40Ca: S_tot = %.2f MeV/(mg/cm^2) -> 1.0 mg/cm^2 loss = %.2f MeV (half-target = %.2f MeV)",
                     S_32S_Ca, dE_Ca_full, 0.5 * dE_Ca_full))

    traj_ge64 = integrate_au_slowdown(0.0407, 32, 63.942)
    traj_zn64 = integrate_au_slowdown(0.0407, 30, 63.929)
    traj_ge66 = integrate_au_slowdown(0.0407, 32, 65.934)
    logline(@sprintf("64Ge (v0/c=4.07%%, E0=%.2f MeV) in 197Au: t_stop = %.3f ps | range = %.2f um (%.2f mg/cm^2)",
                     0.5 * 63.942 * AMU_MEV * 0.0407^2, traj_ge64.t_stop, traj_ge64.x_stop, traj_ge64.x_stop * 1.932))
    @assert 0.4 < traj_ge64.t_stop < 2.5
    @assert 3.0 < traj_ge64.x_stop * 1.932 < 12.0  # Note: >= 10 mg/cm^2 Au required for 100% stop; 5 mg/cm^2 punches through!

    logline("\nDSAM Attenuation Factors F(tau) in 197Au Stopper (Sub-ps 4+_1, 2+_1 & Day-6 DSAM 64Zn/66Ge):")
    logline("Nuclide & State                  | tau [ps] |   F(tau) | <v_emit>/c [%] | Regime")
    logline("---------------------------------+----------+----------+----------------+-------------------------------")
    dsam_cases = [
        ("64Ge 4^+_1 (AMP+GCM LOI)",        traj_ge64, 0.612, "RDDS + Au DSAM overlap"),
        ("64Ge 4^+_1 (AMP+GCM std)",        traj_ge64, 0.858, "RDDS + Au DSAM overlap"),
        ("64Ge 2^+_1 (AMP+GCM LOI)",        traj_ge64, 2.858, "RDDS (< 15% Au shift)"),
        ("64Ge 2^+_1 (AMP+GCM std)",        traj_ge64, 4.012, "RDDS (< 12% Au shift)"),
        ("64Zn 3^-_1 (Day-6 DSAM exp)",     traj_zn64, 0.152, "Direct Day-6 DSAM sensitive"),
        ("66Ge 3^-_1 (Day-6 DSAM fast)",    traj_ge64, 0.149, "Direct Day-6 DSAM sensitive"),
        ("66Ge 3^-_1 (Day-6 DSAM mid)",     traj_ge66, 0.249, "Direct Day-6 DSAM sensitive"),
        ("66Ge 3^-_1 (Day-6 DSAM slow)",    traj_ge66, 0.747, "Day-6 DSAM / short-RDDS edge"),
        ("64Ge 3^-_1 (AMP+GCM LOI)",        traj_ge64, 10.74, "Pure Plunger RDDS (F < 5%)"),
        ("64Ge 3^-_1 (AMP+GCM std)",        traj_ge64, 16.08, "Pure Plunger RDDS (F < 3%)"),
    ]
    for (lbl, tr, tau, reg) in dsam_cases
        ft = dsam_attenuation(tr, tau)
        @assert 0.0 < ft < 1.0
        logline(@sprintf("%-32s | %8.3f | %8.4f | %13.3f%% | %s", lbl, tau, ft, 4.07 * ft, reg))
    end

    # Check finite stopper slowing-down residual shift on 64Ge 3^-_1 plunger shifted fraction R_shift
    # Effective Doppler-shifted fraction including decays while slowing inside Au (F(tau) * exp(-d/(v0*tau))):
    logline("\nFinite Au-Stopper Slowing-Down Shift dR_shift = exp(-d/(v0*tau)) * F(tau) on 64Ge 3^-_1:")
    v0_um = 0.0407 * C_UM_PS
    for (lbl, tau) in [("64Ge 3^-_1 LOI (10.74 ps)", 10.74), ("64Ge 3^-_1 std (16.08 ps)", 16.08),
                       ("64Ge 3^-_1 QPM (20.00 ps)", 20.00), ("64Ge 3^-_1 D1S (74.28 ps)", 74.28)]
        ft = dsam_attenuation(traj_ge64, tau)
        d90  = 100.0 * exp(-90.0 / (v0_um * tau)) * ft
        d500 = 100.0 * exp(-500.0 / (v0_um * tau)) * ft
        logline(@sprintf("  %-26s: F(tau)=%.4f | dR_shift(90 um)=+%.2f%% | dR_shift(500 um)=+%.2f%%",
                         lbl, ft, d90, d500))
        @assert d90 < 3.0
    end

    # Part 2: EUCLIDES DeltaE-E Proton-Leakage & NEDA 1n-Veto Purity Matrix into 2alpha Gate
    logline("\n--- Part 2: EUCLIDES Proton-Leakage & NEDA 1n-Veto Purity Into Nominal 2alpha Gate ---")
    # Nominal EUCLIDES single-alpha efficiency eps_a = sqrt(0.20) = 0.4472 (2alpha eff = 20.0%)
    eps_2a = 0.20
    # Cross sections [mb] from GEMINI++ (10^6) & TALYS-2.2 & Proposal Empirical (0.64 mb for 64Ge):
    # Note missed-proton probability: 2a1p (63Ga) leaks via (1 - eps_p); 2a2p (62Zn) leaks via (1 - eps_p)^2;
    # 1a2p1n (65Ge) leaks only if 1p->a misID (~0.01) or missed neutron (1 - eps_n_veto). Here quantify pure 2aXp proton leakage + NEDA 1n leakage!
    logline("Model / Benchmark    | eps_p | S(64Ge) [mb*eff] | 2a1p(63Ga)->2a | 2a2p(62Zn)->2a | 1a2p1n(65Ge) NEDA | Purity S/(S+B)")
    logline("---------------------+-------+------------------+----------------+----------------+-------------------+---------------")

    datasets = [
        ("GEMINI++ 10^6 (raw)", 0.0794, 44.618, 52.958, 38.764),
        ("TALYS-2.2 + Exp Ge",  0.6400, 10.000,  1.341,  4.403), # TALYS 62Zn=1.341, 65Ge=4.403; 63Ga ~ 10 mb scaled
    ]
    neda_1n_leak = 0.05 # 95% 1n rejection by NEDA+2a mis-tag suppression (already small via 2a gate eps_1a_only)
    p_a_miss = 0.02     # small 1p -> false 2nd-alpha particle mis-ID probability for 1aXp channels
    for (dname, s_ge64, s_ga63, s_zn62, s_ge65) in datasets
        pur_55 = 0.0; pur_75 = 0.0
        for eps_p in (0.55, 0.65, 0.70, 0.75)
            sig_S = s_ge64 * eps_2a
            leak_2a1p = s_ga63 * eps_2a * (1.0 - eps_p)
            leak_2a2p = s_zn62 * eps_2a * ((1.0 - eps_p)^2)
            leak_65ge = s_ge65 * (0.4472 * p_a_miss) * (1.0 - eps_p)^2 * neda_1n_leak
            tot_B = leak_2a1p + leak_2a2p + leak_65ge
            purity = sig_S / (sig_S + tot_B)
            eps_p == 0.55 && (pur_55 = purity)
            eps_p == 0.75 && (pur_75 = purity)
            logline(@sprintf("%-20s | %4.0f%% | %16.4f | %14.4f | %14.4f | %17.5f | %12.2f%%",
                             dname, 100.0 * eps_p, sig_S, leak_2a1p, leak_2a2p, leak_65ge, 100.0 * purity))
        end
        @assert pur_75 > 1.5 * pur_55
    end

    logline(@sprintf("\nTotal runtime: %.2f s", time() - t0))
    logline("ALL_AGATA_STOPPING_EUCLIDES_LEAKAGE_PASSED")
    write(REPORT_OUT, join(lines, "\n") * "\n")
    println("Wrote report: ", REPORT_OUT)
end

run_suite()
