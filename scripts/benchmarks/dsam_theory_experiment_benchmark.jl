#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
"""
Closed-Loop DSAM Theory-Experiment Benchmark (R3)

Connects:
  1. `data/ensdf_gammas_64ge.csv` (64Ge transition metadata)
  2. `EMTransitions` (`rate_E`, `rate_M`, `lifetime_from_branches`)
  3. `ReactionDWBACurrents.compute_dwba_cross_section` -> `DopplerTomography.legendre_angular_coefficients`
  4. `SRIMTables` (`data/srim2013` slowing-down stopping in 40Ca + 197Au at 49 MeV)
  5. `DopplerTomography.predict_dsam_theory_comparison` against
     `test/fixtures/ge64_dsam_multiangle_fixture.dat`
"""

const _REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

using NuclearV2
using Printf
using Random

function _read_ensdf_64ge_gamma(csv_path::AbstractString, target_egamma_keV::Float64=2067.8)
    best = nothing
    best_diff = Inf
    for (idx, line) in enumerate(eachline(csv_path))
        idx == 1 && continue
        s = strip(line)
        isempty(s) && continue
        cols = split(s, ",")
        length(cols) >= 13 || continue
        eg = tryparse(Float64, strip(cols[13]))
        eg === nothing && continue
        d = abs(eg - target_egamma_keV)
        if d < best_diff
            best_diff = d
            best = (
                level_i = strip(cols[5]),
                jp_i = strip(cols[7]),
                level_f = strip(cols[9]),
                jp_f = strip(cols[11]),
                egamma_keV = eg,
            )
        end
    end
    return best
end

function run_benchmark()
    t0 = time()

    ensdf_csv = joinpath(_REPO_ROOT, "data", "ensdf_gammas_64ge.csv")
    srim_dir = get(ENV, "SRIM_DATA_DIR", joinpath(_REPO_ROOT, "data", "srim2013"))
    fixture_path = joinpath(_REPO_ROOT, "test", "fixtures", "ge64_dsam_multiangle_fixture.dat")

    isfile(ensdf_csv) || error("Missing ENSDF CSV: $ensdf_csv")
    isfile(fixture_path) || error("Missing DSAM fixture: $fixture_path")

    ensdf_row = _read_ensdf_64ge_gamma(ensdf_csv, 2067.8)
    ensdf_row !== nothing || error("Could not locate 64Ge ~2067.8 keV transition in $ensdf_csv")

    ts = isdir(srim_dir) ? SRIMTables.load_srim_tables(srim_dir) : nothing
    spec = DopplerTomography.load_multiangle_ascii_spectra(fixture_path)

    Z1, A1, A_int = 32, 64.0, 64
    E0_MeV = 49.0
    E_gamma_keV = 2068.0
    be2_wu = 2.0
    bm1_wu = 0.001

    layers = [
        DopplerTomography.TargetLayer(20, 40.0, 1.55, 0.5),
        DopplerTomography.TargetLayer(79, 196.97, 19.32, 20.0),
    ]
    stopping_fn = if ts !== nothing
        (E_MeV, lay::DopplerTomography.TargetLayer) -> (
            SRIMTables.srim_electronic_stopping_mev_per_um(ts, E_MeV, Z1, A1, lay.Z2, lay.A2, lay.rho_g_cm3),
            SRIMTables.srim_nuclear_stopping(ts, E_MeV, Z1, A1, lay.Z2, lay.A2, lay.rho_g_cm3),
            32.53 * lay.A2 * (E_MeV * 1000.0) / (Z1 * lay.Z2 * (A1 + lay.A2)),
        )
    else
        nothing
    end

    # 1. Nuclear structure transition rates via EMTransitions
    E_gamma_MeV = 1.0e-3 * E_gamma_keV
    b_e2 = EMTransitions.wu_to_be(2, A_int, be2_wu)
    b_m1 = bm1_wu * EMTransitions.weisskopf_M(1, A_int)
    partial_rates = [
        EMTransitions.rate_E(2, E_gamma_MeV, b_e2),
        EMTransitions.rate_M(1, E_gamma_MeV, b_m1),
    ]

    # 2. Reaction angular distribution via ReactionDWBACurrents -> Legendre coefficients
    opt_in = ReactionDWBACurrents.koning_delaroche_potential(Z1, A_int, 16.0; projectile=:d)
    opt_out = ReactionDWBACurrents.koning_delaroche_potential(Z1, A_int, 14.0; projectile=:p)
    bind_p = ReactionDWBACurrents.BoundStateParams(50.0, 6.0, 1.25, 0.65, 1.25, 0, 3, 5, 6.5, Z1, A_int, 0, 1)
    dwba = ReactionDWBACurrents.compute_dwba_cross_section(0.72, 3, 5, opt_in, opt_out, bind_p; grade=1)

    resp = DopplerTomography.DetectorResponseSpec(fwhm_keV=2.2, tail_frac=0.05, tail_slope_keV_inv=0.5)

    # 3. Closed-loop theory-experiment comparison (DWBA angular distribution)
    res_dwba = DopplerTomography.predict_dsam_theory_comparison(
        spec, Z1, A1, E0_MeV, layers, E_gamma_keV;
        partial_rates_s_inv=partial_rates,
        dwba_theta_deg=dwba.theta_deg,
        dwba_dsigma=dwba.dsigma_domega_mb_sr,
        stopping_fn=stopping_fn,
        response=resp,
        n_traj=1500,
        t_max_ps=4.0,
        dt_ps=0.02,
        rl_iter=60,
        rng=MersenneTwister(2026),
    )

    # 4. Baseline isotropic comparison (a2 = 0, a4 = 0)
    res_iso = DopplerTomography.predict_dsam_theory_comparison(
        spec, Z1, A1, E0_MeV, layers, E_gamma_keV;
        partial_rates_s_inv=partial_rates,
        a2=0.0,
        a4=0.0,
        stopping_fn=stopping_fn,
        response=resp,
        n_traj=1500,
        t_max_ps=4.0,
        dt_ps=0.02,
        rl_iter=60,
        rng=MersenneTwister(2026),
    )

    elapsed = time() - t0

    println("=================================================================")
    println("  64Ge DSAM Theory-Experiment Closed-Loop Benchmark (R3)")
    println("=================================================================")
    @printf("  ENSDF anchor        : %s (%s) -> %s (%s), E_gamma = %.1f keV (model %.1f keV)\n",
            ensdf_row.level_i, ensdf_row.jp_i, ensdf_row.level_f, ensdf_row.jp_f,
            ensdf_row.egamma_keV, E_gamma_keV)
    @printf("  Stopping backend    : %s (40Ca 0.5um + 197Au 20.0um, E0=%.1f MeV)\n",
            ts !== nothing ? "SRIM-2013 ($srim_dir)" : "ZBL fallback", E0_MeV)
    @printf("  EMTransitions       : B(E2)=%.2f W.u., B(M1)=%.4f W.u. => tau_theory = %.4f ps\n",
            be2_wu, bm1_wu, res_dwba.tau_theory_ps)
    @printf("  DWBA (grade=1,l=3)  : (a2, a4) = (%.4f, %.4f), sigma_int = %.3f mb\n",
            res_dwba.a2, res_dwba.a4, dwba.sigma_integrated_mb)
    println("-----------------------------------------------------------------")
    @printf("  [DWBA-coupled]  tau_fit = %.4f ps | rel_tau_err = %.4f | chi2_theory = %.2f | L1_rel = %.4f | RL_KL = %.3e\n",
            res_dwba.tau_fit_ps, res_dwba.rel_tau_err, res_dwba.chi2_theory,
            res_dwba.lineshape_l1_rel_err, res_dwba.rl.kl_div)
    @printf("  [Isotropic 0,0] tau_fit = %.4f ps | rel_tau_err = %.4f | chi2_theory = %.2f | L1_rel = %.4f | RL_KL = %.3e\n",
            res_iso.tau_fit_ps, res_iso.rel_tau_err, res_iso.chi2_theory,
            res_iso.lineshape_l1_rel_err, res_iso.rl.kl_div)
    println("-----------------------------------------------------------------")
    println("  Per-angle centroid shifts (keV relative to E_gamma):")
    for (idx, th) in enumerate(spec.det_angles_deg)
        @printf("    theta = %5.1f deg : dE_obs = %+7.3f keV | dE_theory = %+7.3f keV | diff = %+6.3f keV\n",
                th,
                res_dwba.angle_centroids_obs_keV[idx] - E_gamma_keV,
                res_dwba.angle_centroids_theory_keV[idx] - E_gamma_keV,
                res_dwba.angle_centroids_theory_keV[idx] - res_dwba.angle_centroids_obs_keV[idx])
    end
    @printf("  Elapsed wall time   : %.2f s\n", elapsed)
    println("=================================================================")

    @assert isfinite(res_dwba.tau_theory_ps) && res_dwba.tau_theory_ps > 0.0
    @assert res_dwba.rel_tau_err < 0.05 "Expected rel_tau_err < 5%, got $(res_dwba.rel_tau_err)"
    @assert res_dwba.lineshape_l1_rel_err < 0.05 "Expected L1 rel err < 5%, got $(res_dwba.lineshape_l1_rel_err)"
    @assert res_dwba.chi2_theory < res_iso.chi2_theory "Expected DWBA angular distribution to outperform isotropic"
    @assert all(isfinite, res_dwba.angle_centroids_obs_keV)
    @assert all(isfinite, res_dwba.angle_centroids_theory_keV)

    return res_dwba
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmark()
end
