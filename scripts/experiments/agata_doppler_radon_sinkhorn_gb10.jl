#!/usr/bin/env julia
#=
agata_doppler_radon_sinkhorn_gb10.jl
====================================
Live AGATA 3D Doppler Tomography + Stopped-Cascade Sinkhorn Calibration +
Deviance-Regularized Poisson-Bregman Inversion on N = 141 Live 3D GEMINI++ 64Ge Recoils.

Bridges InfoGeometry.Inference Lean 4 formalizations:
  - RegularizedPoissonDeviance.lean  (exp(-D / eps) Poisson-Bregman Gibbs factors)
  - PoissonGoodBadGibbs.lean         (signal vs. Compton background responsibility split)
  - LatentCoincidenceTriFactor.lean  (sum-of-marginals-products & gauge invariance)
  - MaskedUnbalancedSinkhornGNMTF.lean / PoissonSinkhornPrimalDual.lean

Inputs:
  - /home/goutev/tools/gemini/runs_1m/w_*_ge64_recoils.txt (N = 141 live 64Ge 3D vectors)
Output:
  - /home/goutev/ge64-model/runs/agata_doppler_radon_sinkhorn_report.txt
=#

using LinearAlgebra
using Printf
using Random
using Statistics

const C_CM_NS = 29.9792458
const C_UM_PS = 299.792458
const E0_KEV  = 2068.0
const SIG_KEV = 2.8
const SIG_P   = SIG_KEV / E0_KEV

const RUNS_1M_DIR = "/home/goutev/tools/gemini/runs_1m"
const REPORT_PATH = joinpath(@__DIR__, "runs", "agata_doppler_radon_sinkhorn_report.txt")

function load_live_ge64_recoils()
    recoils = NTuple{3, Float64}[]
    files = sort(filter(f -> endswith(f, "_ge64_recoils.txt"), readdir(RUNS_1M_DIR; join=true)))
    for rf in files
        for line in eachline(rf)
            s = strip(line)
            (isempty(s) || startswith(s, "#")) && continue
            p = split(s)
            length(p) >= 3 || continue
            push!(recoils, (parse(Float64, p[1]), parse(Float64, p[2]), parse(Float64, p[3])))
        end
    end
    return recoils
end

@inline function rand_poisson(rng::AbstractRNG, lam::Float64)::Float64
    lam <= 0.0 && return 0.0
    if lam < 30.0
        L = exp(-lam)
        k = 0
        p = 1.0
        while p > L
            k += 1
            p *= rand(rng)
        end
        return Float64(k - 1)
    else
        # Normal approximation rounded to >= 0 is accurate to O(1/lam) for N >> 30
        val = round(lam + sqrt(lam) * randn(rng))
        return max(0.0, val)
    end
end

@inline function legendre_P2(x::Float64)::Float64
    return 0.5 * (3.0 * x * x - 1.0)
end

@inline function legendre_P4(x::Float64)::Float64
    x2 = x * x
    return 0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0)
end

function symmetric_sinkhorn_calibrate(C::Matrix{Float64}, W::Matrix{Float64}; n_iter::Int=250)
    D = size(C, 1)
    r_C = vec(sum(C; dims=2))
    u = ones(Float64, D)
    for _ in 1:n_iter
        Wu = W * u
        @inbounds for d in 1:D
            u[d] = sqrt(u[d] * (r_C[d] / max(Wu[d], 1e-18)))
        end
    end
    u ./= mean(u)
    return u
end

function poisson_bregman_deviance(Y::AbstractArray{Float64}, Yhat::AbstractArray{Float64})::Float64
    acc = 0.0
    @inbounds for idx in eachindex(Y, Yhat)
        y = Y[idx]
        lam = max(Yhat[idx], 1e-15)
        if y <= 0.0
            acc += 2.0 * lam
        else
            acc += 2.0 * (y * log(y / lam) - (y - lam))
        end
    end
    return acc
end

function reconstruct_radon_bregman(
    A::Matrix{Float64},
    Y_tilde::Matrix{Float64};
    n_iter::Int=200,
)
    D, Mp = size(Y_tilde)
    V = size(A, 2)
    y_vec = vec(Y_tilde)
    colsum_f = max.(vec(sum(A; dims=1)), 1e-15)

    total_mass = sum(Y_tilde)
    f = fill(0.75 * total_mass / max(sum(colsum_f), 1e-15), V)
    b = fill(0.25 * total_mass / (D * Mp), Mp)

    dev_hist = Float64[]
    Yhat = Matrix{Float64}(undef, D, Mp)
    ratio = Matrix{Float64}(undef, D, Mp)
    Af = Vector{Float64}(undef, D * Mp)
    grad_f = Vector{Float64}(undef, V)

    for it in 1:n_iter
        mul!(Af, A, f)
        @inbounds for m in 1:Mp, d in 1:D
            idx = d + (m - 1) * D
            yh = Af[idx] + b[m]
            Yhat[d, m] = yh
            ratio[d, m] = Y_tilde[d, m] / max(yh, 1e-15)
        end
        if it == 1 || it == 10 || it == 50 || it == 100 || it == n_iter
            push!(dev_hist, poisson_bregman_deviance(Y_tilde, Yhat))
        else
            push!(dev_hist, poisson_bregman_deviance(Y_tilde, Yhat))
        end

        mul!(grad_f, transpose(A), vec(ratio))
        @inbounds for v in 1:V
            f[v] *= grad_f[v] / colsum_f[v]
        end
        b_num = vec(sum(ratio; dims=1))
        @inbounds for m in 1:Mp
            b[m] *= b_num[m] / D
        end
    end

    # Final predicted sinogram and deviance
    mul!(Af, A, f)
    @inbounds for m in 1:Mp, d in 1:D
        Yhat[d, m] = Af[d + (m - 1) * D] + b[m]
    end
    D_final = poisson_bregman_deviance(Y_tilde, Yhat)
    push!(dev_hist, D_final)

    sig_mat = reshape(copy(Af), D, Mp)
    bg_mat = repeat(reshape(b, 1, Mp), D, 1)
    vol_sig = sum(sig_mat)
    vol_bg = sum(bg_mat)
    bg_frac = vol_bg / max(vol_sig + vol_bg, 1e-15)

    # Deviance-regularized Gibbs weights exp(-D_i / eps) & good/bad responsibility
    mean_bin_dev = D_final / (D * Mp)
    eps_gibbs = max(mean_bin_dev, 1.0)
    gibbs_w = Matrix{Float64}(undef, D, Mp)
    good_resp = Matrix{Float64}(undef, D, Mp)
    @inbounds for m in 1:Mp, d in 1:D
        y = Y_tilde[d, m]
        yh = max(Yhat[d, m], 1e-15)
        d_i = y <= 0.0 ? 2.0 * yh : 2.0 * (y * log(y / yh) - (y - yh))
        gibbs_w[d, m] = exp(-d_i / eps_gibbs)
        # Good = signal + bg model, Bad = pure bg hypothesis
        s_i = max(sig_mat[d, m], 0.0)
        b_i = max(bg_mat[d, m], 1e-15)
        d_good = d_i
        d_bad = y <= 0.0 ? 2.0 * b_i : 2.0 * (y * log(y / b_i) - (y - b_i))
        lg = 0.75 * exp(-d_good / eps_gibbs)
        lb = 0.25 * exp(-d_bad / eps_gibbs)
        good_resp[d, m] = (s_i > 0 ? lg / max(lg + lb, 1e-30) : 0.0)
    end
    gibbs_w ./= sum(gibbs_w)

    return (
        f = f,
        b = b,
        Yhat = Yhat,
        sig_mat = sig_mat,
        bg_mat = bg_mat,
        dev_hist = dev_hist,
        bg_frac = bg_frac,
        sig_frac = 1.0 - bg_frac,
        eff_good_frac = mean(good_resp),
        gibbs_w = gibbs_w,
    )
end

function cloud_moments(betas::Vector{NTuple{3, Float64}}, weights::Vector{Float64})
    wsum = sum(weights)
    w = weights ./ wsum
    vz = sum(w[i] * betas[i][3] * C_UM_PS for i in eachindex(betas))
    svz = sqrt(sum(w[i] * (betas[i][3] * C_UM_PS - vz)^2 for i in eachindex(betas)))
    bmean = sum(w[i] * sqrt(betas[i][1]^2 + betas[i][2]^2 + betas[i][3]^2) for i in eachindex(betas))
    th2 = sum(w[i] * (rad2deg(atan(sqrt(betas[i][1]^2 + betas[i][2]^2), betas[i][3])))^2 for i in eachindex(betas))
    return (mean_vz = vz, std_vz = svz, mean_beta = bmean, theta_rms = sqrt(th2))
end

function run_benchmark()
    t0 = time()
    rng = MersenneTwister(20261219)
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    logline("="^106)
    logline("AGATA 3D DOPPLER TOMOGRAPHY + SINKHORN CALIBRATION + DEVIANCE-REGULARIZED POISSON-BREGMAN BENCHMARK")
    logline("="^106)

    # 1. Load live GEMINI++ 64Ge recoils
    recoils = load_live_ge64_recoils()
    @assert length(recoils) == 141 "Expected 141 live 64Ge recoils, got $(length(recoils))"
    betas_true = [(vx / C_CM_NS, vy / C_CM_NS, vz / C_CM_NS) for (vx, vy, vz) in recoils]
    w_true = ones(Float64, length(betas_true))
    mom_true = cloud_moments(betas_true, w_true)

    logline(@sprintf("\nLive 3D GEMINI++ 64Ge cloud (N = %d recoils):", length(betas_true)))
    logline(@sprintf("  Ground truth: <v_z> = %.4f um/ps | sigma(v_z) = %.4f um/ps | <|beta|> = %.4f%% | theta_rms = %.3f deg",
        mom_true.mean_vz, mom_true.std_vz, 100.0 * mom_true.mean_beta, mom_true.theta_rms))

    # 2. AGATA 8x8 pixel sphere (missing beam-pipe cones theta < 25 deg and theta > 155 deg)
    thetas_deg = collect(range(25.0, 155.0; length=8))
    phis_rad = [(j - 1) * (2.0 * pi / 8.0) + 0.15 for j in 1:8]
    dirs = NTuple{3, Float64}[]
    dir_thetas = Float64[]
    eps_true = Float64[]
    for (ti, th_deg) in enumerate(thetas_deg), (pi_idx, ph) in enumerate(phis_rad)
        th = deg2rad(th_deg)
        nx = sin(th) * cos(ph)
        ny = sin(th) * sin(ph)
        nz = cos(th)
        push!(dirs, (nx, ny, nz))
        push!(dir_thetas, th_deg)
        e_raw = 1.0 + 0.30 * sin(2.0 * ph + 0.35) + 0.14 * cos(3.0 * th - 0.2)
        push!(eps_true, e_raw)
    end
    eps_true ./= mean(eps_true)
    D = length(dirs)
    @assert D == 64
    @assert minimum(eps_true) >= 0.50 && maximum(eps_true) <= 1.50

    # 3. Stage 1: Stopped-cascade Sinkhorn calibration vs. Trap 1
    W = zeros(Float64, D, D)
    for d1 in 1:D, d2 in 1:D
        c12 = clamp(dirs[d1][1]*dirs[d2][1] + dirs[d1][2]*dirs[d2][2] + dirs[d1][3]*dirs[d2][3], -1.0, 1.0)
        W[d1, d2] = 1.0 + 0.1020 * legendre_P2(c12) + 0.0091 * legendre_P4(c12)
    end
    C_cal_exact = Diagonal(eps_true) * W * Diagonal(eps_true)
    N_cal = 5.0e6
    scale_cal = N_cal / sum(C_cal_exact)
    C_cal_noisy = zeros(Float64, D, D)
    for d1 in 1:D, d2 in d1:D
        cnt = rand_poisson(rng, scale_cal * C_cal_exact[d1, d2])
        C_cal_noisy[d1, d2] = cnt
        C_cal_noisy[d2, d1] = cnt
    end

    eps_hat_exact = symmetric_sinkhorn_calibrate(C_cal_exact, W)
    eps_hat_noisy = symmetric_sinkhorn_calibrate(C_cal_noisy, W)
    err_cal_exact = maximum(abs.(eps_hat_exact .- eps_true))
    err_cal_noisy = maximum(abs.(eps_hat_noisy .- eps_true))
    rel_cal_noisy = maximum(abs.(eps_hat_noisy .- eps_true) ./ eps_true)

    # Trap 1: Naive Sinkhorn on in-flight matrix with relativistic solid-angle boost B_d
    B_boost = zeros(Float64, D)
    for d in 1:D
        nx, ny, nz = dirs[d]
        acc = 0.0
        for (bx, by, bz) in betas_true
            b2 = bx*bx + by*by + bz*bz
            bn = bx*nx + by*ny + bz*nz
            acc += (1.0 - b2) / ((1.0 - bn)^2)
        end
        B_boost[d] = acc / length(betas_true)
    end
    eps_inflight_eff = eps_true .* B_boost
    C_inflight = Diagonal(eps_inflight_eff) * W * Diagonal(eps_inflight_eff)
    eps_hat_naive_trap = symmetric_sinkhorn_calibrate(C_inflight, W)
    trap1_max_rel_bias = maximum(abs.(eps_hat_naive_trap .- eps_true) ./ eps_true)
    fwd_boost = mean(B_boost[d] for d in 1:D if dir_thetas[d] < 45.0)
    bwd_boost = mean(B_boost[d] for d in 1:D if dir_thetas[d] > 135.0)

    logline(@sprintf("\n--- Stage 1: Stopped 4+->2+->0+ Sinkhorn Efficiency Calibration (D = %d pixels, theta in [25, 155] deg) ---", D))
    logline(@sprintf("  Synthetic eps_true range   : [%.4f, %.4f] (mean = %.4f)", minimum(eps_true), maximum(eps_true), mean(eps_true)))
    logline(@sprintf("  Exact stopped calibration  : max |eps_hat - eps_true| = %.3e", err_cal_exact))
    logline(@sprintf("  Poisson stopped (5e6 cnts) : max |eps_hat - eps_true| = %.5f (max rel = %.3f%%)", err_cal_noisy, 100.0 * rel_cal_noisy))
    logline(@sprintf("  Trap 1 (in-flight Sinkhorn): forward boost = %.4f (25-45 deg) vs backward = %.4f (135-155 deg)", fwd_boost, bwd_boost))
    logline(@sprintf("  Trap 1 naive bias          : max rel error = %.2f%% (erases forward/backward boost asymmetry!)", 100.0 * trap1_max_rel_bias))

    @assert err_cal_exact < 1e-10
    @assert err_cal_noisy < 0.02
    @assert trap1_max_rel_bias > 0.04

    # 4. Stage 2: Forward 3D Radon Sinogram (E0 = 2068 keV, sigma = 2.8 keV) + 25% Compton BG
    Mp = 131
    p_grid = collect(range(-0.065, 0.065; length=Mp))
    dp = p_grid[2] - p_grid[1]
    S_sig_raw = zeros(Float64, D, Mp)
    for d in 1:D
        nx, ny, nz = dirs[d]
        for (bx, by, bz) in betas_true
            b2 = bx*bx + by*by + bz*bz
            bn = bx*nx + by*ny + bz*nz
            p_di = sqrt(1.0 - b2) / (1.0 - bn) - 1.0
            w_di = (1.0 - b2) / ((1.0 - bn)^2)
            # Normalized discrete Gaussian line kernel
            kvec = exp.(-0.5 .* ((p_grid .- p_di) ./ SIG_P) .^ 2)
            kvec ./= sum(kvec)
            S_sig_raw[d, :] .+= eps_true[d] * w_di .* kvec
        end
    end

    N_gamma = 2.0e5
    S_sig = S_sig_raw .* (0.75 * N_gamma / sum(S_sig_raw))

    b0 = [1.0 - 0.35 * (p / 0.065) + 0.15 * exp(-0.5 * (p / 0.030)^2) for p in p_grid]
    B_raw = [eps_true[d] * b0[m] for d in 1:D, m in 1:Mp]
    B_true = B_raw .* (0.25 * N_gamma / sum(B_raw))

    Y_clean = S_sig .+ B_true
    Y_noisy = [rand_poisson(rng, Y_clean[d, m]) for d in 1:D, m in 1:Mp]

    logline(@sprintf("\n--- Stage 2: Forward 3D Radon Sinogram (E0=%.0f keV, sig=%.1f keV, dp/p=%.4f%%) ---",
        E0_KEV, SIG_KEV, 100.0 * SIG_P))
    logline(@sprintf("  Sinogram grid              : %d pixels x %d shift bins (%d observations)", D, Mp, D * Mp))
    logline(@sprintf("  Signal / Compton BG split  : %.1f%% / %.1f%% (clean sum=%.0f, noisy sum=%.0f counts)",
        100.0 * sum(S_sig) / sum(Y_clean), 100.0 * sum(B_true) / sum(Y_clean), sum(Y_clean), sum(Y_noisy)))

    # 5. Stage 3: 3D Velocity Voxel Grid & Poisson-Bregman / RL Inversion
    bx_grid = collect(range(-0.025, 0.025; length=11))
    by_grid = collect(range(-0.025, 0.025; length=11))
    bz_grid = collect(range(0.015, 0.065; length=15))
    voxels = NTuple{3, Float64}[]
    for bz in bz_grid, by in by_grid, bx in bx_grid
        push!(voxels, (bx, by, bz))
    end
    V = length(voxels)
    @assert V == 1815

    A = Matrix{Float64}(undef, D * Mp, V)
    kbuf = Vector{Float64}(undef, Mp)
    for v in 1:V
        bx, by, bz = voxels[v]
        b2 = bx*bx + by*by + bz*bz
        gam_inv = sqrt(max(1.0 - b2, 1e-12))
        for d in 1:D
            nx, ny, nz = dirs[d]
            bn = bx*nx + by*ny + bz*nz
            p_dv = gam_inv / (1.0 - bn) - 1.0
            w_dv = (1.0 - b2) / ((1.0 - bn)^2)
            ksum = 0.0
            @inbounds for m in 1:Mp
                kv = exp(-0.5 * ((p_grid[m] - p_dv) / SIG_P)^2)
                kbuf[m] = kv
                ksum += kv
            end
            inv_ksum = w_dv / max(ksum, 1e-30)
            @inbounds for m in 1:Mp
                A[d + (m - 1) * D, v] = kbuf[m] * inv_ksum
            end
        end
    end

    # Divide out Sinkhorn-calibrated efficiencies before Radon inversion
    Y_tilde_clean = Y_clean ./ reshape(eps_hat_exact, D, 1)
    Y_tilde_noisy = Y_noisy ./ reshape(eps_hat_noisy, D, 1)

    res_clean = reconstruct_radon_bregman(A, Y_tilde_clean; n_iter=200)
    res_noisy = reconstruct_radon_bregman(A, Y_tilde_noisy; n_iter=200)

    mom_clean = cloud_moments(voxels, res_clean.f)
    mom_noisy = cloud_moments(voxels, res_noisy.f)

    # Verify monotone Poisson-Bregman deviance decrease
    max_dev_increase_clean = maximum(diff(res_clean.dev_hist))
    max_dev_increase_noisy = maximum(diff(res_noisy.dev_hist))

    logline(@sprintf("\n--- Stage 3: Non-Negative 3D Radon + Deviance-Regularized Volume Inversion (V = %d voxels, 200 iters) ---", V))
    logline(@sprintf("  Noiseless Deviance D_Pois  : init = %.3e -> final = %.3e (max step diff = %.2e)",
        res_clean.dev_hist[1], res_clean.dev_hist[end], max_dev_increase_clean))
    logline(@sprintf("  Poisson 2e5 Deviance D_Pois: init = %.3e -> final = %.3e (max step diff = %.2e)",
        res_noisy.dev_hist[1], res_noisy.dev_hist[end], max_dev_increase_noisy))
    logline(@sprintf("  Non-negativity check       : min(f_clean)=%.2e, min(b_clean)=%.2e | min(f_noisy)=%.2e, min(b_noisy)=%.2e",
        minimum(res_clean.f), minimum(res_clean.b), minimum(res_noisy.f), minimum(res_noisy.b)))
    logline(@sprintf("  Volume split (clean)       : signal = %.2f%% | background = %.2f%% (true: 75.00%% / 25.00%%) | eff_good = %.2f%%",
        100.0 * res_clean.sig_frac, 100.0 * res_clean.bg_frac, 100.0 * res_clean.eff_good_frac))
    logline(@sprintf("  Volume split (2e5 Poisson) : signal = %.2f%% | background = %.2f%% (true: 75.00%% / 25.00%%) | eff_good = %.2f%%",
        100.0 * res_noisy.sig_frac, 100.0 * res_noisy.bg_frac, 100.0 * res_noisy.eff_good_frac))

    logline("\n  3D Velocity Cloud Reconstruction Summary:")
    logline("  Case               | <v_z> [um/ps] | err(<v_z>) | sigma(v_z) | <|beta|> [%] | theta_rms [deg] | err(theta_rms)")
    logline("  -------------------+---------------+------------+------------+--------------+-----------------+---------------")
    logline(@sprintf("  GEMINI++ True      | %13.4f |        --- | %10.4f | %11.4f%% | %15.3f |            ---",
        mom_true.mean_vz, mom_true.std_vz, 100.0 * mom_true.mean_beta, mom_true.theta_rms))
    logline(@sprintf("  Clean Sinogram     | %13.4f | %9.3f%% | %10.4f | %11.4f%% | %15.3f | %+13.3f",
        mom_clean.mean_vz, 100.0 * abs(mom_clean.mean_vz - mom_true.mean_vz) / mom_true.mean_vz,
        mom_clean.std_vz, 100.0 * mom_clean.mean_beta, mom_clean.theta_rms, mom_clean.theta_rms - mom_true.theta_rms))
    logline(@sprintf("  Poisson 2e5 Counts | %13.4f | %9.3f%% | %10.4f | %11.4f%% | %15.3f | %+13.3f",
        mom_noisy.mean_vz, 100.0 * abs(mom_noisy.mean_vz - mom_true.mean_vz) / mom_true.mean_vz,
        mom_noisy.std_vz, 100.0 * mom_noisy.mean_beta, mom_noisy.theta_rms, mom_noisy.theta_rms - mom_true.theta_rms))

    @assert minimum(res_clean.f) >= 0.0 && minimum(res_clean.b) >= 0.0
    @assert minimum(res_noisy.f) >= 0.0 && minimum(res_noisy.b) >= 0.0
    @assert res_clean.dev_hist[end] < res_clean.dev_hist[1] && max_dev_increase_clean <= 1e-8
    @assert res_noisy.dev_hist[end] < res_noisy.dev_hist[1] && max_dev_increase_noisy <= 1e-8
    @assert abs(mom_clean.mean_vz - mom_true.mean_vz) / mom_true.mean_vz < 0.02
    @assert abs(mom_noisy.mean_vz - mom_true.mean_vz) / mom_true.mean_vz < 0.03
    @assert abs(mom_clean.theta_rms - mom_true.theta_rms) < 1.5
    @assert abs(mom_noisy.theta_rms - mom_true.theta_rms) < 2.0
    @assert abs(res_clean.bg_frac - 0.25) < 0.03
    @assert abs(res_noisy.bg_frac - 0.25) < 0.04

    elapsed = time() - t0
    logline(@sprintf("\nTotal runtime: %.2f s", elapsed))
    logline("ALL_AGATA_DOPPLER_RADON_SINKHORN_PASSED")

    mkpath(dirname(REPORT_PATH))
    open(REPORT_PATH, "w") do io
        for l in lines
            println(io, l)
        end
    end
    println("Wrote report: $REPORT_PATH")
end

run_benchmark()
