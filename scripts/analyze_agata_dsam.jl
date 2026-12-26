#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
"""
AGATA / EUCLIDES / Plunger Multi-Angle DSAM Doppler Tomography Driver

Usage:
  # 1) Demo on synthetic 64Ge with closed theory-experiment loop (Eγ = 2068.0 keV, 49 MeV in 40Ca + 197Au, SRIM-2013):
  SRIM_DATA_DIR=data/srim2013 julia --project=. scripts/analyze_agata_dsam.jl --demo

  # 2) Multi-angle fixture / ASCII spectrum with closed theory-experiment loop:
  SRIM_DATA_DIR=data/srim2013 julia --project=. scripts/analyze_agata_dsam.jl --fixture test/fixtures/ge64_dsam_multiangle_fixture.dat --theory-loop

  # 3) Multi-column ASCII/CSV spectrum with `# angles: ...` header:
  SRIM_DATA_DIR=data/srim2013 julia --project=. scripts/analyze_agata_dsam.jl --ascii path/to/spectra.dat --egamma 2068.0

  # 4) Per-angle RadWare-style ASCII .spe histograms:
  SRIM_DATA_DIR=data/srim2013 julia --project=. scripts/analyze_agata_dsam.jl --spe det1.spe,det2.spe --angles 30,150 --egamma 2068.0
"""

using NuclearV2
using Printf
using Random

function _parse_cli(args::Vector{String})
    opts = Dict{String,String}()
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--demo"
            opts["demo"] = "true"
            i += 1
        elseif a == "--theory-loop"
            opts["theory-loop"] = "true"
            i += 1
        elseif startswith(a, "--") && occursin("=", a)
            k, v = split(a[3:end], "="; limit=2)
            opts[String(k)] = String(v)
            i += 1
        elseif startswith(a, "--") && i < length(args)
            opts[a[3:end]] = args[i + 1]
            i += 2
        else
            i += 1
        end
    end
    return opts
end

function main(args::Vector{String}=ARGS)
    opts = _parse_cli(args)
    srim_dir = get(opts, "srim", get(ENV, "SRIM_DATA_DIR", joinpath(@__DIR__, "..", "data", "srim2013")))
    ts = isdir(srim_dir) ? SRIMTables.load_srim_tables(srim_dir) : nothing

    Z1 = parse(Int, get(opts, "Z1", "32"))
    A1 = parse(Float64, get(opts, "A1", "64.0"))
    A_int = round(Int, A1)
    E0_MeV = parse(Float64, get(opts, "E0", "49.0"))
    E_gamma = parse(Float64, get(opts, "egamma", "2068.0"))

    layers = [
        DopplerTomography.TargetLayer(20, 40.0, 1.55, 0.5),    # 0.5 μm 40Ca target
        DopplerTomography.TargetLayer(79, 196.97, 19.32, 20.0), # 20 μm 197Au stopper
    ]

    stopping_fn = if ts !== nothing
        (E_MeV, lay::DopplerTomography.TargetLayer) -> begin
            se = SRIMTables.srim_electronic_stopping_mev_per_um(ts, E_MeV, Z1, A1, lay.Z2, lay.A2, lay.rho_g_cm3)
            sn = SRIMTables.srim_nuclear_stopping(ts, E_MeV, Z1, A1, lay.Z2, lay.A2, lay.rho_g_cm3)
            eps = 32.53 * lay.A2 * (E_MeV * 1000.0) / (Z1 * lay.Z2 * (A1 + lay.A2))
            return (se, sn, eps)
        end
    else
        nothing
    end

    resp = DopplerTomography.DetectorResponseSpec(
        fwhm_keV=parse(Float64, get(opts, "fwhm", "2.2")),
        tail_frac=parse(Float64, get(opts, "tail_frac", "0.05")),
        tail_slope_keV_inv=0.5,
    )

    explicit_ang = haskey(opts, "a2") || haskey(opts, "a4")
    is_demo = haskey(opts, "demo") || (!haskey(opts, "ascii") && !haskey(opts, "spe") && !haskey(opts, "fixture"))
    run_theory_loop = haskey(opts, "theory-loop") || (is_demo && !explicit_ang)

    # EMTransitions & DWBA theory inputs
    be2_wu = parse(Float64, get(opts, "be2-wu", "2.0"))
    bm1_wu = parse(Float64, get(opts, "bm1-wu", "0.001"))
    dwba_grade = parse(Int, get(opts, "dwba-grade", "1"))
    dwba_l = parse(Int, get(opts, "dwba-l", "3"))
    dwba_j2 = parse(Int, get(opts, "dwba-j2", "5"))

    partial_rates = Float64[]
    dwba = nothing
    leg_dwba = (a2=0.0, a4=0.0)
    if run_theory_loop
        E_gamma_MeV = 1.0e-3 * E_gamma
        b_e2 = EMTransitions.wu_to_be(2, A_int, be2_wu)
        b_m1 = bm1_wu * EMTransitions.weisskopf_M(1, A_int)
        be2_wu > 0.0 && push!(partial_rates, EMTransitions.rate_E(2, E_gamma_MeV, b_e2))
        bm1_wu > 0.0 && push!(partial_rates, EMTransitions.rate_M(1, E_gamma_MeV, b_m1))
        isempty(partial_rates) && push!(partial_rates, 0.0)

        opt_in = ReactionDWBACurrents.koning_delaroche_potential(Z1, A_int, 16.0; projectile=:d)
        opt_out = ReactionDWBACurrents.koning_delaroche_potential(Z1, A_int, 14.0; projectile=:p)
        bind_p = ReactionDWBACurrents.BoundStateParams(
            50.0, 6.0, 1.25, 0.65, 1.25,
            0, dwba_l, dwba_j2, 6.5,
            Z1, A_int, 0, dwba_grade == 2 ? 2 : 1,
        )
        dwba = ReactionDWBACurrents.compute_dwba_cross_section(
            0.72, dwba_l, dwba_j2, opt_in, opt_out, bind_p; grade=dwba_grade
        )
        leg_dwba = DopplerTomography.legendre_angular_coefficients(dwba.theta_deg, dwba.dsigma_domega_mb_sr)
    end

    # Angular distribution coefficients (explicit overrides take precedence over DWBA/default)
    a2 = haskey(opts, "a2") ? parse(Float64, opts["a2"]) : (run_theory_loop ? leg_dwba.a2 : 0.15)
    a4 = haskey(opts, "a4") ? parse(Float64, opts["a4"]) : (run_theory_loop ? leg_dwba.a4 : -0.05)

    spec = if haskey(opts, "fixture")
        ang = haskey(opts, "angles") ? parse.(Float64, split(opts["angles"], ",")) : nothing
        DopplerTomography.load_multiangle_ascii_spectra(opts["fixture"]; angles_deg=ang)
    elseif haskey(opts, "ascii")
        ang = haskey(opts, "angles") ? parse.(Float64, split(opts["angles"], ",")) : nothing
        DopplerTomography.load_multiangle_ascii_spectra(opts["ascii"]; angles_deg=ang)
    elseif haskey(opts, "spe")
        paths = String.(split(opts["spe"], ","))
        ang = parse.(Float64, split(opts["angles"], ","))
        e0_ch = parse(Float64, get(opts, "e0_keV", "0.0"))
        gain = parse(Float64, get(opts, "gain", "1.0"))
        DopplerTomography.load_radware_spe_ascii(paths, ang; e0_keV=e0_ch, gain_keV_per_ch=gain)
    else
        # Built-in 64Ge AGATA demo benchmark (aligned with theory-loop when no explicit --a2/--a4 override)
        angles = [30.0, 60.0, 90.0, 120.0, 150.0]
        E_edges = collect((E_gamma - 60.0):1.0:(E_gamma + 60.0))
        hist_sim = DopplerTomography.simulate_3d_recoil_histories(
            Z1, A1, E0_MeV, layers;
            n_traj=1500, t_max_ps=4.0, dt_ps=0.02,
            theta0_spread_rad=0.03, stopping_fn=stopping_fn, rng=MersenneTwister(2026),
        )
        a2_sim, a4_sim = a2, a4
        if run_theory_loop
            w_min = minimum(
                1.0 + a2_sim * (0.5 * (3.0 * cosd(th)^2 - 1.0)) +
                a4_sim * (0.125 * (35.0 * cosd(th)^4 - 30.0 * cosd(th)^2 + 3.0))
                for th in angles
            )
            if w_min <= 0.0
                scale = (1.0 - 0.05) / (1.0 - w_min)
                a2_sim *= scale
                a4_sim *= scale
            end
        end
        K_sim = DopplerTomography.build_tomography_kernel(hist_sim, E_gamma, angles, E_edges; response=resp, a2=a2_sim, a4=a4_sim)
        tau_true = run_theory_loop ? (1.0e12 * EMTransitions.lifetime_from_branches(partial_rates)) : 0.612
        t_edges = vcat([0.0], hist_sim.t_grid_ps .+ 0.5 * hist_sim.dt_ps)
        n_t = length(hist_sim.t_grid_ps)
        p_true = Vector{Float64}(undef, n_t)
        for k in 1:(n_t - 1)
            p_true[k] = exp(-t_edges[k] / tau_true) - exp(-t_edges[k + 1] / tau_true)
        end
        p_true[n_t] = exp(-t_edges[n_t] / tau_true)
        Y_demo = K_sim * (2.0e5 .* p_true)
        counts_mat = reshape(Y_demo, length(E_edges) - 1, length(angles))
        DopplerTomography.MultiAngleSpectrum(E_edges, angles, counts_mat)
    end

    if run_theory_loop
        res = DopplerTomography.predict_dsam_theory_comparison(
            spec, Z1, A1, E0_MeV, layers, E_gamma;
            partial_rates_s_inv=partial_rates,
            dwba_theta_deg=(explicit_ang ? nothing : dwba.theta_deg),
            dwba_dsigma=(explicit_ang ? nothing : dwba.dsigma_domega_mb_sr),
            a2=(haskey(opts, "a2") ? a2 : nothing),
            a4=(haskey(opts, "a4") ? a4 : nothing),
            stopping_fn=stopping_fn,
            response=resp,
            n_traj=1500,
            t_max_ps=4.0,
            dt_ps=0.02,
            rl_iter=60,
        )

        @printf("AGATA DSAM Theory-Experiment Loop Summary (SRIMTables=%s)\n", ts !== nothing ? "ON" : "ZBL-fallback")
        @printf("  Angles (deg)         : %s\n", string(spec.det_angles_deg))
        @printf("  Theory tau_ps        : %.4f ps (B(E2)=%.3f W.u., B(M1)=%.4f W.u.)\n",
                res.tau_theory_ps, be2_wu, bm1_wu)
        @printf("  Fitted tau_ps        : %.4f ps (N0 = %.1f, chi2_lambda = %.3f, rel_err = %.4e)\n",
                res.tau_fit_ps, res.fit.N0, res.fit.chi2_lambda, res.rel_tau_err)
        @printf("  Angular (a2, a4)     : (%.4f, %.4f) [raw DWBA: (%.4f, %.4f)]\n",
                res.a2, res.a4, res.a2_raw, res.a4_raw)
        @printf("  Theory chi2_lambda   : %.3f, Lineshape L1 rel_err = %.4e\n",
                res.chi2_theory, res.lineshape_l1_rel_err)
        @printf("  RL KL-div            : %.6e\n", res.rl.kl_div)
        for (idx, th) in enumerate(spec.det_angles_deg)
            @printf("  Angle %5.1f deg      : centroid_obs = %8.3f keV (dE=%+6.2f), centroid_th = %8.3f keV (dE=%+6.2f)\n",
                    th,
                    res.angle_centroids_obs_keV[idx], res.angle_centroids_obs_keV[idx] - E_gamma,
                    res.angle_centroids_theory_keV[idx], res.angle_centroids_theory_keV[idx] - E_gamma)
        end
        return res
    else
        res = DopplerTomography.analyze_dsam_spectra(
            spec, Z1, A1, E0_MeV, layers, E_gamma;
            response=resp, a2=a2, a4=a4,
            n_traj=1500, t_max_ps=4.0, dt_ps=0.02,
            stopping_fn=stopping_fn, rl_iter=60,
        )

        @printf("AGATA DSAM Tomography Summary (SRIMTables=%s)\n", ts !== nothing ? "ON" : "ZBL-fallback")
        @printf("  Angles (deg)   : %s\n", string(spec.det_angles_deg))
        @printf("  Fitted tau_ps  : %.4f ps (N0 = %.1f, chi2_lambda = %.3f)\n",
                res.fit.tau_ps, res.fit.N0, res.fit.chi2_lambda)
        @printf("  RL KL-div      : %.6e\n", res.rl.kl_div)
        return res
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
