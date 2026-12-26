using Test
using Random

if !isdefined(Main, :NuclearV2) && !@isdefined(NuclearV2)
    include("../../src/Reactions/SRIMTables.jl")
    include("../../src/Reactions/DopplerTomography.jl")
    using .SRIMTables
    using .DopplerTomography
else
    using NuclearV2.SRIMTables
    using NuclearV2.DopplerTomography
end

const SRIM_DATA_DIR = let env_dir = get(ENV, "SRIM_DATA_DIR", ""),
    repo_dir = normpath(joinpath(@__DIR__, "../../data/srim2013")),
    scratch_dir = "/home/goutev/.gemini/antigravity-cli/brain/0042973d-db1c-467a-b5bf-da52ee768528/scratch/srim2013/Data"
    if !isempty(env_dir) && isdir(env_dir)
        env_dir
    elseif isdir(repo_dir)
        repo_dir
    else
        scratch_dir
    end
end

@testset "SRIMTables & DopplerTomography Prototype" begin
    @testset "SRIMTables runtime .DAT loading & stopping formulas" begin
        if isdir(SRIM_DATA_DIR)
            ts = load_srim_tables(SRIM_DATA_DIR)

            # Universal / ZBL pair potential at x = 0 should be ~ 1.0
            @test isapprox(srim_potential(ts, 32, 79, 0.0), 1.0; atol=1e-4)
            @test srim_potential(ts, 32, 79, 2.0) < srim_potential(ts, 32, 79, 0.5)
            @test srim_potential(ts, 32, 79, 2.0) > 0.0

            # Proton stopping at 100 keV/u for C (Z=6) and Au (Z=79)
            @test isapprox(srim_proton_stopping_eV_cm2_1e15(ts, 100.0, 6), 8.319; atol=0.05)
            @test isapprox(srim_proton_stopping_eV_cm2_1e15(ts, 100.0, 79), 35.643; atol=0.05)

            # Nuclear, electronic, total stopping in MeV/um for 49 MeV 64Ge in 197Au (rho = 19.32 g/cm3)
            sn = srim_nuclear_stopping(ts, 49.0, 32, 64.0, 79, 196.97, 19.32)
            se = srim_electronic_stopping_mev_per_um(ts, 49.0, 32, 64.0, 79, 196.97, 19.32)
            st = srim_total_stopping_mev_per_um(ts, 49.0, 32, 64.0, 79, 196.97, 19.32)
            @test sn > 0.0
            @test se > sn
            @test isapprox(st, se + sn; rtol=1e-12)
        else
            @info "Skipping SRIM_DATA_DIR tests (directory not found)" SRIM_DATA_DIR
            @test true
        end

        # Synthetic SRIM output table parsing & interpolation
        mktempdir() do tmp
            srim_txt = joinpath(tmp, "ge_in_au.txt")
            write(srim_txt, """
            ====================================================================
             SRIM-2013.00
             Ion = Ge [32], Mass = 63.929 amu
             Target Density = 1.9320E+01 g/cm3
             Stopping Units = MeV / (mg/cm2)
            --------------------------------------------------------------------
             Ion       dE/dX      dE/dX     Projected   Longitudinal   Lateral
             Energy    Elec.      Nuclear     Range      Straggling   Straggling
            --------------------------------------------------------------------
             1.00 MeV  2.100E+00  1.400E+00  1.20 um     0.30 um      0.20 um
             10.0 MeV  8.500E+00  3.000E-01  3.50 um     0.45 um      0.35 um
             50.0 MeV  1.500E+01  8.000E-02  9.80 um     0.60 um      0.50 um
            --------------------------------------------------------------------
            """)
            tbl = parse_srim_output_table(srim_txt; density_g_cm3=19.32)
            @test length(tbl.E_MeV) >= 3
            s_mid = interpolate_srim_output(tbl, 30.0)
            @test isfinite(s_mid) && s_mid > 0.0
        end
    end

    @testset "Detector response bin fractions" begin
        edges = collect(2040.0:0.5:2100.0)
        E0 = 2068.0
        g_sum = sum(gaussian_bin_fraction(E0, edges[i], edges[i+1], 2.2) for i in 1:length(edges)-1)
        @test isapprox(g_sum, 1.0; atol=1e-6)

        spec = DetectorResponseSpec(fwhm_keV=2.2, tail_frac=0.15, tail_slope_keV_inv=0.6, tail_sigma_scale=1.0)
        h_sum = sum(hypermet_bin_fraction(E0, edges[i], edges[i+1], spec) for i in 1:length(edges)-1)
        @test isapprox(h_sum, 1.0; atol=1e-4)
    end

    @testset "3D recoil histories (ZBL & SRIMTables callback)" begin
        au = TargetLayer(79, 196.97, 19.32, 20.0)
        ca = TargetLayer(20, 40.0, 1.55, 0.5)

        hist_zbl = simulate_3d_recoil_histories(
            32, 64.0, 49.0, [au];
            n_traj=400, t_max_ps=3.0, dt_ps=0.02,
            theta0_spread_rad=0.04, rng=MersenneTwister(101)
        )
        @test size(hist_zbl.bz, 2) == 400
        @test hist_zbl.bz[1, 1] > hist_zbl.bz[end, 1] >= 0.0

        # Multi-layer Ca40 + Au197
        hist_multi = simulate_3d_recoil_histories(
            32, 64.0, 49.0, [ca, au];
            n_traj=300, t_max_ps=3.0, dt_ps=0.02,
            theta0_spread_rad=0.04, rng=MersenneTwister(102)
        )
        @test size(hist_multi.bz, 2) == 300
        @test maximum(abs.(hist_multi.bz[1, :])) > 0.01

        if isdir(SRIM_DATA_DIR)
            ts = load_srim_tables(SRIM_DATA_DIR)
            srim_cb = (E_MeV, lay::TargetLayer) -> begin
                se = srim_electronic_stopping_mev_per_um(ts, E_MeV, 32, 64.0, lay.Z2, lay.A2, lay.rho_g_cm3)
                sn = srim_nuclear_stopping(ts, E_MeV, 32, 64.0, lay.Z2, lay.A2, lay.rho_g_cm3)
                # dimensionless reduced energy eps (same Lindhard scaling)
                rm = 0.8853 * 0.529177 / (32^(0.23) + lay.Z2^(0.23))
                eps = 32.53 * lay.A2 * (E_MeV * 1000.0) / (32 * lay.Z2 * (64.0 + lay.A2))
                return (se, sn, eps)
            end
            hist_srim = simulate_3d_recoil_histories(
                32, 64.0, 49.0, [au];
                n_traj=400, t_max_ps=3.0, dt_ps=0.02,
                theta0_spread_rad=0.04, stopping_fn=srim_cb, rng=MersenneTwister(101)
            )
            @test hist_srim.bz[1, 1] > hist_srim.bz[end, 1] >= 0.0
        end
    end

    @testset "Multi-angle Doppler tomography & DSAM lifetime fitting" begin
        au = TargetLayer(79, 196.97, 19.32, 20.0)
        hist = simulate_3d_recoil_histories(
            32, 64.0, 49.0, [au];
            n_traj=1500, t_max_ps=4.0, dt_ps=0.02,
            theta0_spread_rad=0.03, rng=MersenneTwister(2026)
        )
        E0_keV = 2068.0
        angles = [30.0, 60.0, 90.0, 120.0, 150.0]
        E_edges = collect(2000.0:1.0:2140.0)
        resp = DetectorResponseSpec(fwhm_keV=2.2, tail_frac=0.05, tail_slope_keV_inv=0.5, tail_sigma_scale=1.0)
        K = build_tomography_kernel(hist, E0_keV, angles, E_edges; response=resp, a2=0.15, a4=-0.05)

        @test size(K, 1) == length(angles) * (length(E_edges) - 1)
        @test size(K, 2) == length(hist.t_grid_ps)
        @test all(isfinite, K)
        @test all(>=(0.0), K)

        for tau_true in (0.612, 0.350)
            p_true = (1.0 / tau_true) .* exp.(-hist.t_grid_ps ./ tau_true) .* hist.dt_ps
            p_true ./= sum(p_true)
            N_total = 2.0e5
            Y_mean = K * (N_total .* p_true)

            # Deterministic / high-stats Poisson-like check
            rng = MersenneTwister(round(Int, 1000 * tau_true))
            Y_obs = [max(0.0, y + sqrt(max(y, 1.0)) * randn(rng)) for y in Y_mean]

            fit = fit_dsam_lifetime(K, Y_obs, hist.t_grid_ps, hist.dt_ps; tau_grid_ps=collect(0.1:0.01:2.0))
            @test abs(fit.tau_ps - tau_true) / tau_true < 0.05

            rl_early = invert_tomography_rl(K, Y_obs; n_iter=5)
            rl = invert_tomography_rl(K, Y_obs; n_iter=80)
            @test length(rl.p_t) == length(hist.t_grid_ps)
            @test all(>=(0.0), rl.p_t)
            @test rl.kl_div <= rl_early.kl_div + 1e-9
            p_norm = rl.p_t ./ sum(rl.p_t)
            # Once the recoil stops (t >= t_stop), K columns are degenerate (unshifted peak),
            # so RL identifies the active slowing-down distribution + total stopped fraction & spectrum.
            Y_rec = K * rl.p_t
            rel_spec_err = sum(abs.(Y_rec .- Y_obs)) / sum(Y_obs)
            @test rel_spec_err < 0.02
            t_stop_idx = findfirst(k -> maximum(abs.(hist.bz[k, :])) < 1e-4, 1:length(hist.t_grid_ps))
            if t_stop_idx !== nothing
                stopped_rl = sum(p_norm[t_stop_idx:end])
                stopped_true = sum(p_true[t_stop_idx:end])
                @test abs(stopped_rl - stopped_true) < 0.05
            end
        end

        @testset "Experimental AGATA/Plunger ASCII & .spe spectrum ingestion" begin
            tau_exp = 0.520
            p_exp = (1.0 / tau_exp) .* exp.(-hist.t_grid_ps ./ tau_exp) .* hist.dt_ps
            p_exp ./= sum(p_exp)
            Y_exp = K * (1.5e5 .* p_exp)
            n_E = length(E_edges) - 1
            n_det = length(angles)
            counts_mat = reshape(Y_exp, n_E, n_det)
            E_centers = 0.5 .* (E_edges[1:end-1] .+ E_edges[2:end])

            mktempdir() do tmp
                # 1. Multi-column AGATA/EUCLIDES ASCII spectrum with # angles: header
                ascii_path = joinpath(tmp, "agata_multiangle.dat")
                open(ascii_path, "w") do io
                    println(io, "# AGATA multi-angle Doppler spectrum")
                    println(io, "# angles: ", join(angles, " "))
                    for i in 1:n_E
                        println(io, E_centers[i], " ", join(round.(counts_mat[i, :]; digits=4), " "))
                    end
                end
                spec_ascii = load_multiangle_ascii_spectra(ascii_path)
                @test length(spec_ascii.det_angles_deg) == n_det
                @test size(spec_ascii.counts) == (n_E, n_det)

                res_pipe = analyze_dsam_spectra(
                    spec_ascii, 32, 64.0, 49.0, [au], E0_keV;
                    response=resp, a2=0.15, a4=-0.05,
                    n_traj=1200, t_max_ps=4.0, dt_ps=0.02,
                    theta0_spread_rad=0.03,
                    tau_grid_ps=collect(0.1:0.01:1.5), rl_iter=40,
                )
                @test abs(res_pipe.fit.tau_ps - tau_exp) / tau_exp < 0.08
                @test all(>=(0.0), res_pipe.rl.p_t)

                # 2. Per-angle RadWare-style ASCII .spe histograms
                spe_paths = String[]
                for j in 1:n_det
                    p = joinpath(tmp, "det_$(j).spe")
                    open(p, "w") do io
                        for i in 1:n_E
                            println(io, E_centers[i], " ", counts_mat[i, j])
                        end
                    end
                    push!(spe_paths, p)
                end
                spec_spe = load_radware_spe_ascii(spe_paths, angles)
                @test size(spec_spe.counts) == (n_E, n_det)
                @test isapprox(sum(spec_spe.counts), sum(counts_mat); rtol=1e-6)
            end
        end
    end
end
