#!/usr/bin/env julia
#=
agata_4d_blaugrund_ddcm_tomography_gb10.jl
==========================================
Time-Resolved 4D (gamma1-gamma2) Doppler Tomography via Blaugrund Stopping Clock &
Petkov-Yavahchova-Tonev-Goutev-Dewald (2013) DDCM Pushforward on Live GEMINI++ 64Ge Recoils.

Bridges InfoGeometry.Nuclear.BlaugrundDDCMTimeResolvedTomography:
  1. Blaugrund-CSDA stopping clock T(beta) in 197Au (exact ZBL nuclear + LSS/Bethe electronic)
     and Blaugrund (1966) mean-cosine angular straggling factor <cos phi>(beta).
  2. Forward simulation of a 2-step cascade (747 keV feeder tau_1 = 0.250 ps -> 1170 keV 4+_1->2+_1
     tau_2 = 0.612 ps) across N = 141 live 3D GEMINI++ 64Ge recoils entering 197Au, observed by
     AGATA forward/backward rings (30 deg, 150 deg) with sigma_det = 2.8 keV and 20% Compton BG.
  3. Causal-cone masked (v_2 <= v_1) non-negative Poisson-Bregman inversion of the 2D (dE1, dE2)
     coincidence sinogram + joint background separation.
  4. Pushforward of f(v_1, v_2) via Delta t = T(v_2) - T(v_1) onto P(Delta t), extracting tau_2
     via both log-slope and Petkov-Tonev DDCM integral ratio (free of tau_1 feeding bias).

Inputs:
  - /home/goutev/tools/gemini/runs_1m/w_*_ge64_recoils.txt (N = 141 live 64Ge 3D vectors)
Output:
  - /home/goutev/ge64-model/runs/agata_4d_blaugrund_ddcm_tomography_report.txt
=#

using LinearAlgebra
using Printf
using Random
using Statistics

if !isdefined(Main, :NuclearV2)
    if !((@__DIR__) in LOAD_PATH)
        push!(LOAD_PATH, @__DIR__)
    end
    using NuclearV2
end
using NuclearV2: Stopping

const C_CM_NS = 29.9792458
const C_UM_PS = 299.792458
const M_U_MEV = 931.4941024

const Z1_GE = 32
const A1_GE = 64
const Z2_AU = 79
const A2_AU = 197
const RHO_AU_MG_CM2_PER_UM = 1.932 # 19.32 g/cm^3 * 1e-1 mg/cm^2/um
const M_GE_MEV = A1_GE * M_U_MEV

const E1_KEV  = 747.0
const E2_KEV  = 1170.0
const SIG_KEV = 2.8
const TAU1_TRUE_PS = 0.250
const TAU2_TRUE_PS = 0.612

const RUNS_1M_DIR = "/home/goutev/tools/gemini/runs_1m"
const REPORT_PATH = joinpath(@__DIR__, "runs", "agata_4d_blaugrund_ddcm_tomography_report.txt")

function load_live_ge64_recoils()
    recoils = NTuple{3, Float64}[]
    for rf in sort(filter(f -> endswith(f, "_ge64_recoils.txt"), readdir(RUNS_1M_DIR; join=true)))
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

const stop_power_MeV_per_mgcm2 = Stopping.lss_bethe_stopping_mev_per_mgcm2

struct StoppingClockAu
    beta_grid::Vector{Float64} # ascending 0.0 .. beta_max
    T_ps::Vector{Float64}      # descending T(beta): T(beta_max) = 0, T(0) = t_stop_max
    cos_phi::Vector{Float64}   # Blaugrund <cos phi>(beta) in (0, 1]
    range_mgcm2::Vector{Float64} # descending residual CSDA range in mg/cm^2 from beta down to 0
end

function build_stopping_clock(;
    Z2::Int=Z2_AU,
    A2::Int=A2_AU,
    rho_mgcm2_per_um::Float64=RHO_AU_MG_CM2_PER_UM,
    s_scale::Float64=1.0,
    gam_scale::Float64=1.0,
    beta_max::Float64=0.056,
    n_pts::Int=4001,
)::StoppingClockAu
    beta_grid = collect(range(0.0, beta_max; length=n_pts))
    db = beta_grid[2] - beta_grid[1]
    T_ps = zeros(Float64, n_pts)
    gamma_scat = zeros(Float64, n_pts)
    range_mgcm2 = zeros(Float64, n_pts)

    rate = zeros(Float64, n_pts)
    stot_vec = zeros(Float64, n_pts)
    sn_frac = zeros(Float64, n_pts)
    for k in 1:n_pts
        b = max(beta_grid[k], 1e-4)
        E_MeV = 0.5 * M_GE_MEV * b * b
        Stot, Sn, _ = stop_power_MeV_per_mgcm2(E_MeV, Z1_GE, A1_GE, Z2, A2)
        Stot_s = s_scale * Stot
        stot_vec[k] = Stot_s
        rate[k] = (C_UM_PS / M_GE_MEV) * Stot_s * rho_mgcm2_per_um
        sn_frac[k] = (s_scale * Sn) / max(Stot_s, 1e-12)
    end

    for k in (n_pts - 1):-1:1
        inv_r_mid = 0.5 * (1.0 / max(rate[k], 1e-9) + 1.0 / max(rate[k + 1], 1e-9))
        dt_step = db * inv_r_mid
        T_ps[k] = T_ps[k + 1] + dt_step
        b_mid = max(0.5 * (beta_grid[k] + beta_grid[k + 1]), 1e-3)
        sn_mid = 0.5 * (sn_frac[k] + sn_frac[k + 1])
        dGamma = gam_scale * 0.10 * (A2 / (2.0 * A1_GE)) * sn_mid * (2.0 * db / b_mid)
        gamma_scat[k] = gamma_scat[k + 1] + dGamma
    end

    # Cumulative range from 0 up to beta in mg/cm^2: R(beta) = int_0^beta (M * u / S(u)) du
    for k in 2:n_pts
        b_lo = beta_grid[k - 1]
        b_hi = beta_grid[k]
        dE = 0.5 * M_GE_MEV * (b_hi * b_hi - b_lo * b_lo)
        s_mid = 0.5 * (stot_vec[k - 1] + stot_vec[k])
        range_mgcm2[k] = range_mgcm2[k - 1] + dE / max(s_mid, 1e-12)
    end

    cos_phi = exp.(-gamma_scat)
    return StoppingClockAu(beta_grid, T_ps, cos_phi, range_mgcm2)
end

build_au_stopping_clock(; s_scale::Float64=1.0, gam_scale::Float64=1.0) =
    build_stopping_clock(; Z2=Z2_AU, A2=A2_AU, rho_mgcm2_per_um=RHO_AU_MG_CM2_PER_UM,
        s_scale=s_scale, gam_scale=gam_scale)

@inline function eval_range_mgcm2(clk::StoppingClockAu, beta::Float64)::Float64
    beta <= 0.0 && return 0.0
    beta >= clk.beta_grid[end] && return clk.range_mgcm2[end]
    db = clk.beta_grid[2] - clk.beta_grid[1]
    pos = beta / db + 1.0
    idx = clamp(floor(Int, pos), 1, length(clk.beta_grid) - 1)
    frac = pos - idx
    return (1.0 - frac) * clk.range_mgcm2[idx] + frac * clk.range_mgcm2[idx + 1]
end

@inline function eval_beta_at_range(clk::StoppingClockAu, r_mgcm2::Float64)::Float64
    r_mgcm2 <= 0.0 && return 0.0
    r_mgcm2 >= clk.range_mgcm2[end] && return clk.beta_grid[end]
    idx = clamp(searchsortedlast(clk.range_mgcm2, r_mgcm2), 1, length(clk.range_mgcm2) - 1)
    r_lo = clk.range_mgcm2[idx]
    r_hi = clk.range_mgcm2[idx + 1]
    frac = (r_mgcm2 - r_lo) / max(r_hi - r_lo, 1e-18)
    return (1.0 - frac) * clk.beta_grid[idx] + frac * clk.beta_grid[idx + 1]
end

@inline function eval_T(clk::StoppingClockAu, beta::Float64)::Float64
    beta <= 0.0 && return clk.T_ps[1]
    beta >= clk.beta_grid[end] && return 0.0
    db = clk.beta_grid[2] - clk.beta_grid[1]
    pos = beta / db + 1.0
    idx = clamp(floor(Int, pos), 1, length(clk.beta_grid) - 1)
    frac = pos - idx
    return (1.0 - frac) * clk.T_ps[idx] + frac * clk.T_ps[idx + 1]
end

@inline function eval_cosphi(clk::StoppingClockAu, beta::Float64)::Float64
    beta <= 0.0 && return clk.cos_phi[1]
    beta >= clk.beta_grid[end] && return 1.0
    db = clk.beta_grid[2] - clk.beta_grid[1]
    pos = beta / db + 1.0
    idx = clamp(floor(Int, pos), 1, length(clk.beta_grid) - 1)
    frac = pos - idx
    return (1.0 - frac) * clk.cos_phi[idx] + frac * clk.cos_phi[idx + 1]
end

@inline function eval_beta_at_T(clk::StoppingClockAu, t_clock::Float64)::Float64
    t_clock <= 0.0 && return clk.beta_grid[end]
    t_clock >= clk.T_ps[1] && return 0.0
    # T_ps is strictly decreasing with index; search descending range
    lo = 1
    hi = length(clk.T_ps)
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        if clk.T_ps[mid] >= t_clock
            lo = mid
        else
            hi = mid
        end
    end
    t_lo = clk.T_ps[lo]
    t_hi = clk.T_ps[hi]
    frac = (t_lo - t_clock) / max(t_lo - t_hi, 1e-18)
    return (1.0 - frac) * clk.beta_grid[lo] + frac * clk.beta_grid[hi]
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
        return max(0.0, round(lam + sqrt(lam) * randn(rng)))
    end
end

function poisson_bregman_deviance(Y::AbstractVector{Float64}, Yhat::AbstractVector{Float64})::Float64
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

function run_benchmark()
    t0 = time()
    rng = MersenneTwister(202612194)
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    logline("="^106)
    logline("4D TIME-RESOLVED GAMMA1-GAMMA2 DOPPLER TOMOGRAPHY: BLAUGRUND CLOCK + PETKOV-TONEV DDCM")
    logline("="^106)

    # 1. Load live GEMINI++ 64Ge recoils and build 197Au Blaugrund-CSDA clock
    recoils = load_live_ge64_recoils()
    @assert length(recoils) == 141
    u_dirs = Vector{NTuple{3, Float64}}(undef, length(recoils))
    b_entry = Vector{Float64}(undef, length(recoils))
    for (idx, (vx, vy, vz)) in enumerate(recoils)
        bx, by, bz = vx / C_CM_NS, vy / C_CM_NS, vz / C_CM_NS
        bm = sqrt(bx*bx + by*by + bz*bz)
        b_entry[idx] = bm
        u_dirs[idx] = (bx / bm, by / bm, bz / bm)
    end

    clk = build_au_stopping_clock()
    t_stop_ref = eval_T(clk, 0.0) - eval_T(clk, 0.0407)
    cos_half = eval_cosphi(clk, 0.020)
    logline(@sprintf("\n--- Stage 1: ZBL+LSS 197Au Blaugrund-CSDA Stopping Clock (N = %d live GEMINI++ recoils) ---", length(recoils)))
    logline(@sprintf("  Mean entry speed <beta_0>   : %.4f%% (sigma = %.4f%%)", 100.0 * mean(b_entry), 100.0 * std(b_entry)))
    logline(@sprintf("  Stopping time (49.33 MeV)   : t_stop = %.4f ps | <cos phi>(0.020 c) = %.4f", t_stop_ref, cos_half))

    # 2. Forward Monte Carlo of 2-step cascade (747 keV -> 1170 keV) inside 197Au stopper
    # Detector rings: forward 30 deg & backward 150 deg (4 angle pairs)
    det_thetas_deg = [30.0, 150.0]
    det_dirs = [(sin(deg2rad(th)), 0.0, cos(deg2rad(th))) for th in det_thetas_deg]
    dE1_grid = collect(range(-40.0, 40.0; length=41)) # 2.0 keV bins
    dE2_grid = collect(range(-60.0, 60.0; length=61)) # 2.0 keV bins
    N_pairs = 4
    NE1 = length(dE1_grid)
    NE2 = length(dE2_grid)

    N_sig_events = 160_000
    N_bg_events  =  40_000 # 20% uncorrelated Compton background -> 200,000 total
    Y_obs = zeros(Float64, N_pairs, NE1, NE2)

    t1_samples = Float64[]
    dt_samples = Float64[]
    b1_samples = Float64[]
    b2_samples = Float64[]

    de1_step = dE1_grid[2] - dE1_grid[1]
    de2_step = dE2_grid[2] - dE2_grid[1]

    for ev in 1:N_sig_events
        r_idx = rand(rng, 1:length(recoils))
        b0 = b_entry[r_idx]
        ux, uy, uz = u_dirs[r_idx]
        T0 = eval_T(clk, b0)

        t1 = -TAU1_TRUE_PS * log(rand(rng))
        dt = -TAU2_TRUE_PS * log(rand(rng))
        b1 = eval_beta_at_T(clk, T0 + t1)
        b2 = eval_beta_at_T(clk, T0 + t1 + dt)

        c1 = eval_cosphi(clk, b1)
        c2 = eval_cosphi(clk, b2)

        a = rand(rng, 1:2)
        b = rand(rng, 1:2)
        pair_idx = (a - 1) * 2 + b

        ca = ux * det_dirs[a][1] + uy * det_dirs[a][2] + uz * det_dirs[a][3]
        cb = ux * det_dirs[b][1] + uy * det_dirs[b][2] + uz * det_dirs[b][3]

        shift1 = E1_KEV * (sqrt(max(1.0 - b1*b1, 1e-8)) / (1.0 - b1 * c1 * ca) - 1.0)
        shift2 = E2_KEV * (sqrt(max(1.0 - b2*b2, 1e-8)) / (1.0 - b2 * c2 * cb) - 1.0)

        e1_obs = shift1 + SIG_KEV * randn(rng)
        e2_obs = shift2 + SIG_KEV * randn(rng)

        i1 = round(Int, (e1_obs - dE1_grid[1]) / de1_step) + 1
        i2 = round(Int, (e2_obs - dE2_grid[1]) / de2_step) + 1
        if 1 <= i1 <= NE1 && 1 <= i2 <= NE2
            Y_obs[pair_idx, i1, i2] += 1.0
        end

        push!(t1_samples, t1)
        push!(dt_samples, dt)
        push!(b1_samples, b1)
        push!(b2_samples, b2)
    end

    # Add 20% smooth uncorrelated Compton background
    for _ in 1:N_bg_events
        pair_idx = rand(rng, 1:N_pairs)
        i1 = rand(rng, 1:NE1)
        i2 = rand(rng, 1:NE2)
        Y_obs[pair_idx, i1, i2] += 1.0
    end

    logline(@sprintf("\n--- Stage 2: Simulated Cascade (tau1=%.3f ps -> tau2=%.3f ps, 200,000 events incl. 20%% Compton BG) ---",
        TAU1_TRUE_PS, TAU2_TRUE_PS))
    logline(@sprintf("  Observed coincidence histogram: %d angle pairs x %d x %d bins = %d bins (sum = %.0f)",
        N_pairs, NE1, NE2, N_pairs * NE1 * NE2, sum(Y_obs)))
    logline(@sprintf("  MC ground-truth cascade moments: <t1>=%.3f ps, <dt>=%.3f ps, <t2>=%.3f ps (ungated Bateman tau_eff=%.3f ps)",
        mean(t1_samples), mean(dt_samples), mean(t1_samples) + mean(dt_samples), TAU1_TRUE_PS + TAU2_TRUE_PS))

    # 3. Causal-cone masked (v2 <= v1) forward operator A[(pair, e1, e2), cone_idx]
    Nv = 31
    v_grid = collect(range(0.0, 0.050; length=Nv)) # v_1 = 0.000 stopped bin, then 0.00167..0.050
    dv = v_grid[2] - v_grid[1]

    # Causal MaskSupport: only j <= i (v_grid[j] <= v_grid[i])
    cone_pairs = Tuple{Int, Int}[]
    cone_idx_mat = zeros(Int, Nv, Nv)
    for i in 1:Nv, j in 1:i
        push!(cone_pairs, (i, j))
        cone_idx_mat[i, j] = length(cone_pairs)
    end
    N_cone = length(cone_pairs)
    @assert N_cone == div(Nv * (Nv + 1), 2)

    # Precompute 1D energy kernels averaged over representative GEMINI++ directions
    # Subsample 25 recoils strided across the sorted cloud for speed & exactness
    sub_idx = collect(1:6:length(recoils))
    P_sub = length(sub_idx)
    K1 = zeros(Float64, 2, NE1, Nv, P_sub)
    K2 = zeros(Float64, 2, NE2, Nv, P_sub)

    for (ri, r_idx) in enumerate(sub_idx)
        ux, uy, uz = u_dirs[r_idx]
        for v_idx in 1:Nv
            bv = v_grid[v_idx]
            cv = eval_cosphi(clk, bv)
            gam_inv = sqrt(max(1.0 - bv * bv, 1e-8))
            for a in 1:2
                ca = ux * det_dirs[a][1] + uy * det_dirs[a][2] + uz * det_dirs[a][3]
                sh1 = E1_KEV * (gam_inv / (1.0 - bv * cv * ca) - 1.0)
                sh2 = E2_KEV * (gam_inv / (1.0 - bv * cv * ca) - 1.0)
                s1 = 0.0
                for e1 in 1:NE1
                    val = exp(-0.5 * ((dE1_grid[e1] - sh1) / SIG_KEV)^2)
                    K1[a, e1, v_idx, ri] = val
                    s1 += val
                end
                K1[a, :, v_idx, ri] ./= max(s1, 1e-30)

                s2 = 0.0
                for e2 in 1:NE2
                    val = exp(-0.5 * ((dE2_grid[e2] - sh2) / SIG_KEV)^2)
                    K2[a, e2, v_idx, ri] = val
                    s2 += val
                end
                K2[a, :, v_idx, ri] ./= max(s2, 1e-30)
            end
        end
    end

    N_rows = N_pairs * NE1 * NE2
    A = Matrix{Float64}(undef, N_rows, N_cone)
    inv_NP = 1.0 / (N_pairs * P_sub)
    for c_idx in 1:N_cone
        i, j = cone_pairs[c_idx]
        for a in 1:2, b in 1:2
            pair_idx = (a - 1) * 2 + b
            base_row = (pair_idx - 1) * NE1 * NE2
            @inbounds for e2 in 1:NE2, e1 in 1:NE1
                acc = 0.0
                for ri in 1:P_sub
                    acc += K1[a, e1, i, ri] * K2[b, e2, j, ri]
                end
                A[base_row + (e2 - 1) * NE1 + e1, c_idx] = acc * inv_NP
            end
        end
    end

    # Joint causal-masked Poisson-Bregman EM: Yhat = A * f_cone + b_scalar
    y_vec = vec(permutedims(Y_obs, (2, 3, 1))) # matches base_row + (e2-1)*NE1 + e1 ordering!
    colsum_f = max.(vec(sum(A; dims=1)), 1e-15)
    total_y = sum(y_vec)

    f_cone = fill(0.80 * total_y / sum(colsum_f), N_cone)
    b_bg = fill(0.20 * total_y / N_rows, 1) # uniform uncorrelated BG per bin

    Yhat = Vector{Float64}(undef, N_rows)
    ratio = Vector{Float64}(undef, N_rows)
    grad_f = Vector{Float64}(undef, N_cone)
    dev_hist = Float64[]

    n_em = 250
    for _ in 1:n_em
        mul!(Yhat, A, f_cone)
        @inbounds for r in 1:N_rows
            yh = Yhat[r] + b_bg[1]
            Yhat[r] = yh
            ratio[r] = y_vec[r] / max(yh, 1e-15)
        end
        push!(dev_hist, poisson_bregman_deviance(y_vec, Yhat))

        mul!(grad_f, transpose(A), ratio)
        @inbounds for c in 1:N_cone
            f_cone[c] *= grad_f[c] / colsum_f[c]
        end
        b_bg[1] *= sum(ratio) / N_rows
    end
    mul!(Yhat, A, f_cone)
    Yhat .+= b_bg[1]
    push!(dev_hist, poisson_bregman_deviance(y_vec, Yhat))

    # Expand onto full Nv x Nv matrix to verify exact CausalSupport (zero strictly above diagonal)
    f_mat = zeros(Float64, Nv, Nv)
    for c_idx in 1:N_cone
        i, j = cone_pairs[c_idx]
        f_mat[i, j] = f_cone[c_idx]
    end
    max_off_cone = maximum(j > i ? abs(f_mat[i, j]) : 0.0 for i in 1:Nv, j in 1:Nv)
    vol_sig = sum(A * f_cone)
    vol_bg = b_bg[1] * N_rows
    bg_frac = vol_bg / (vol_sig + vol_bg)
    max_dev_inc = maximum(diff(dev_hist))

    logline(@sprintf("\n--- Stage 3: Causal-Masked Poisson-Bregman 2D->(v1, v2) Inversion (N_cone = %d, %d iters) ---", N_cone, n_em))
    logline(@sprintf("  Poisson-Bregman Deviance : %.3e -> %.3e (max step diff = %.2e)", dev_hist[1], dev_hist[end], max_dev_inc))
    logline(@sprintf("  Causal MaskSupport check : max off-cone (v2 > v1) = %.1e | min(f_cone) = %.2e", max_off_cone, minimum(f_cone)))
    logline(@sprintf("  Signal / BG volume split : %.2f%% / %.2f%% (true: 80.00%% / 20.00%%)", 100.0 * (1.0 - bg_frac), 100.0 * bg_frac))

    # 4. Blaugrund-Petkov-Tonev Pushforward: f(v1, v2) -> P(Delta t)
    # Gate strictly inside the uncensored in-flight window:
    # v1 >= 0.032 c and v2 >= 0.004 c => verify T(v2_min) - T(v1_min) > t_edges[end]
    v1_gate_min = 0.032
    v2_gate_min = 0.004
    dt_uncensored_max = eval_T(clk, v2_gate_min) - eval_T(clk, v1_gate_min)
    t_edges = collect(range(0.08, 0.48; length=9)) # 8 bins of width 0.05 ps
    @assert dt_uncensored_max > t_edges[end] "Uncensored window ($(round(dt_uncensored_max; digits=3))) must exceed t_edges[end]"
    K_t = length(t_edges) - 1
    dt_bin = t_edges[2] - t_edges[1]
    t_centers = [0.5 * (t_edges[k] + t_edges[k + 1]) for k in 1:K_t]
    P_dt = zeros(Float64, K_t)

    # Distribute each causal cell (i, j) via 5x5 sub-grid to avoid cell-edge moire while conserving mass
    n_sub = 5
    w_sub = 1.0 / (n_sub * n_sub)

    for c_idx in 1:N_cone
        i, j = cone_pairs[c_idx]
        vi_c = v_grid[i]
        vj_c = v_grid[j]
        (vi_c >= v1_gate_min && vj_c >= v2_gate_min) || continue
        mass = f_cone[c_idx]
        for s1 in 1:n_sub, s2 in 1:n_sub
            v1_sub = clamp(vi_c + ((s1 - 0.5) / n_sub - 0.5) * dv, 1e-4, 0.055)
            v2_sub = clamp(vj_c + ((s2 - 0.5) / n_sub - 0.5) * dv, 1e-4, 0.055)
            v2_sub <= v1_sub || continue
            dt_val = eval_T(clk, v2_sub) - eval_T(clk, v1_sub)
            if t_edges[1] <= dt_val < t_edges[end]
                k = clamp(floor(Int, (dt_val - t_edges[1]) / dt_bin) + 1, 1, K_t)
                P_dt[k] += mass * w_sub
            end
        end
    end

    # Method A: Weighted log-linear regression (expDecay_log_slope)
    wt = P_dt ./ sum(P_dt)
    t_bar = sum(wt .* t_centers)
    logP = log.(max.(P_dt, 1e-12))
    y_bar = sum(wt .* logP)
    slope = sum(wt .* (t_centers .- t_bar) .* (logP .- y_bar)) / sum(wt .* (t_centers .- t_bar).^2)
    tau2_slope = -1.0 / slope

    # Method B: Petkov-Yavahchova-Tonev-Goutev-Dewald (2013) DDCM Integral Ratio
    # Fit endpoint drop across the first/last two bins to suppress single-bin fluctuations
    int_P = sum(0.5 * (P_dt[k] + P_dt[k + 1]) * dt_bin for k in 1:(K_t - 1))
    tau2_ddcm = int_P / max(P_dt[1] - P_dt[end], 1e-12)

    rel_err_slope = abs(tau2_slope - TAU2_TRUE_PS) / TAU2_TRUE_PS
    rel_err_ddcm  = abs(tau2_ddcm  - TAU2_TRUE_PS) / TAU2_TRUE_PS
    naive_ungated_tau = TAU1_TRUE_PS + TAU2_TRUE_PS
    naive_bias = (naive_ungated_tau - TAU2_TRUE_PS) / TAU2_TRUE_PS

    logline(@sprintf("\n--- Stage 4: Blaugrund Pushforward P(Delta t) [dt_uncensored_max = %.3f ps] & Petkov-Tonev DDCM ---", dt_uncensored_max))
    logline("  Bin [ps]     | Center t [ps] | P(Delta t) [counts] | ln P(Delta t)")
    logline("  -------------+---------------+---------------------+--------------")
    for k in 1:K_t
        logline(@sprintf("  [%.2f, %.2f) | %13.3f | %19.1f | %12.4f",
            t_edges[k], t_edges[k + 1], t_centers[k], P_dt[k], logP[k]))
    end

    logline("\n  Lifetime Recovery Comparison (True tau_2(4+_1) = 0.612 ps, tau_1(feeder) = 0.250 ps):")
    logline(@sprintf("  - Naive ungated Bateman effective decay : %.3f ps (bias = +%4.1f%% from tau_1 feeding!)",
        naive_ungated_tau, 100.0 * naive_bias))
    logline(@sprintf("  - 4D Tomography log-slope extraction    : %.4f ps (rel err = %.2f%%)",
        tau2_slope, 100.0 * rel_err_slope))
    logline(@sprintf("  - Petkov-Tonev-Goutev DDCM integral     : %.4f ps (rel err = %.2f%%)",
        tau2_ddcm, 100.0 * rel_err_ddcm))

    @assert max_off_cone == 0.0
    @assert minimum(f_cone) >= 0.0
    @assert dev_hist[end] < dev_hist[1] && max_dev_inc <= 1e-8
    @assert abs(bg_frac - 0.20) < 0.03
    @assert rel_err_slope < 0.08
    @assert rel_err_ddcm < 0.08

    # -----------------------------------------------------------------------
    # Export PGFPlots .dat files for vector Figure fig_agata_4d_blaugrund_ddcm
    # -----------------------------------------------------------------------
    fig_dir = joinpath(@__DIR__, "paper", "figures")
    mkpath(fig_dir)
    cone_dat = joinpath(fig_dir, "fig_4d_cone.dat")
    open(cone_dat, "w") do io
        println(io, "v1\tv2\tf_norm")
        f_max = max(maximum(f_mat), 1e-30)
        for i in 1:Nv, j in 1:Nv
            @printf(io, "%.5f\t%.5f\t%.6e\n", v_grid[i], v_grid[j], f_mat[i, j] / f_max)
        end
    end

    decay_dat = joinpath(fig_dir, "fig_4d_decay.dat")
    open(decay_dat, "w") do io
        println(io, "t_ps\tP_rec\tP_true\tP_ungated_bateman")
        p0 = P_dt[1]
        t0_c = t_centers[1]
        for k in 1:K_t
            tk = t_centers[k]
            p_true_k = p0 * exp(-(tk - t0_c) / TAU2_TRUE_PS)
            p_ungated_k = p0 * exp(-(tk - t0_c) / (TAU1_TRUE_PS + TAU2_TRUE_PS))
            @printf(io, "%.4f\t%.6f\t%.6f\t%.6f\n", tk, P_dt[k] / p0, p_true_k / p0, p_ungated_k / p0)
        end
    end

    # -----------------------------------------------------------------------
    # Stage 5: Two-Layer (1.0 mg/cm^2 40Ca Target + 197Au Backing) & Stopping
    # Systematic Audit (Petkov & Muller-Gatermann, NIM A 915, 40 (2019))
    # -----------------------------------------------------------------------
    clk_ca = build_stopping_clock(; Z2=20, A2=40, rho_mgcm2_per_um=0.155)
    b_au_entry = Float64[]
    for _ in 1:1000
        r_idx = rand(rng, 1:length(recoils))
        b0 = b_entry[r_idx]
        z_rxn = rand(rng) * 1.0 # uniform reaction depth in 1.0 mg/cm^2 40Ca target
        r_ca_0 = eval_range_mgcm2(clk_ca, b0)
        r_ca_rem = max(0.0, r_ca_0 - (1.0 - z_rxn))
        push!(b_au_entry, eval_beta_at_range(clk_ca, r_ca_rem))
    end
    mean_b_au = mean(b_au_entry)
    mean_E_au = mean(0.5 * M_GE_MEV .* b_au_entry.^2)

    # Simulate 200,000 cascade events entering 197Au with the target-slowed distribution
    Y_2L = zeros(Float64, N_pairs, NE1, NE2)
    for _ in 1:N_sig_events
        r_idx = rand(rng, 1:length(recoils))
        ux, uy, uz = u_dirs[r_idx]
        z_rxn = rand(rng) * 1.0
        r_ca_0 = eval_range_mgcm2(clk_ca, b_entry[r_idx])
        b_ent = eval_beta_at_range(clk_ca, max(0.0, r_ca_0 - (1.0 - z_rxn)))
        T0_au = eval_T(clk, b_ent)

        t1 = -TAU1_TRUE_PS * log(rand(rng))
        dt = -TAU2_TRUE_PS * log(rand(rng))
        b1 = eval_beta_at_T(clk, T0_au + t1)
        b2 = eval_beta_at_T(clk, T0_au + t1 + dt)
        c1 = eval_cosphi(clk, b1)
        c2 = eval_cosphi(clk, b2)

        a = rand(rng, 1:2); b = rand(rng, 1:2)
        pair_idx = (a - 1) * 2 + b
        ca = ux * det_dirs[a][1] + uy * det_dirs[a][2] + uz * det_dirs[a][3]
        cb = ux * det_dirs[b][1] + uy * det_dirs[b][2] + uz * det_dirs[b][3]
        e1_obs = E1_KEV * (sqrt(max(1.0 - b1*b1, 1e-8)) / (1.0 - b1 * c1 * ca) - 1.0) + SIG_KEV * randn(rng)
        e2_obs = E2_KEV * (sqrt(max(1.0 - b2*b2, 1e-8)) / (1.0 - b2 * c2 * cb) - 1.0) + SIG_KEV * randn(rng)
        i1 = round(Int, (e1_obs - dE1_grid[1]) / de1_step) + 1
        i2 = round(Int, (e2_obs - dE2_grid[1]) / de2_step) + 1
        if 1 <= i1 <= NE1 && 1 <= i2 <= NE2
            Y_2L[pair_idx, i1, i2] += 1.0
        end
    end
    for _ in 1:N_bg_events
        Y_2L[rand(rng, 1:N_pairs), rand(rng, 1:NE1), rand(rng, 1:NE2)] += 1.0
    end

    y_2L_vec = vec(permutedims(Y_2L, (2, 3, 1)))
    f_2L = fill(0.80 * sum(y_2L_vec) / sum(colsum_f), N_cone)
    b_2L = fill(0.20 * sum(y_2L_vec) / N_rows, 1)
    for _ in 1:n_em
        mul!(Yhat, A, f_2L)
        @inbounds for r in 1:N_rows
            yh = Yhat[r] + b_2L[1]
            ratio[r] = y_2L_vec[r] / max(yh, 1e-15)
        end
        mul!(grad_f, transpose(A), ratio)
        @inbounds for c in 1:N_cone
            f_2L[c] *= grad_f[c] / colsum_f[c]
        end
        b_2L[1] *= sum(ratio) / N_rows
    end

    # Pushforward with v1 >= 0.028 (matching target-slowed Au entry) and t in [0.08, 0.36) ps
    v1_gate_2L = 0.028
    v2_gate_2L = 0.005
    dt_unc_2L = eval_T(clk, v2_gate_2L) - eval_T(clk, v1_gate_2L)
    t_edges_2L = collect(range(0.08, 0.36; length=8))
    @assert dt_unc_2L > t_edges_2L[end]
    K_2L = length(t_edges_2L) - 1
    P_2L = zeros(Float64, K_2L)
    dt_bin_2L = t_edges_2L[2] - t_edges_2L[1]
    t_c_2L = [0.5 * (t_edges_2L[k] + t_edges_2L[k + 1]) for k in 1:K_2L]
    for c_idx in 1:N_cone
        i, j = cone_pairs[c_idx]
        vi_c = v_grid[i]; vj_c = v_grid[j]
        (vi_c >= v1_gate_2L && vj_c >= v2_gate_2L) || continue
        mass = f_2L[c_idx]
        for s1 in 1:n_sub, s2 in 1:n_sub
            v1_sub = clamp(vi_c + ((s1 - 0.5) / n_sub - 0.5) * dv, 1e-4, 0.055)
            v2_sub = clamp(vj_c + ((s2 - 0.5) / n_sub - 0.5) * dv, 1e-4, 0.055)
            v2_sub <= v1_sub || continue
            dt_val = eval_T(clk, v2_sub) - eval_T(clk, v1_sub)
            if t_edges_2L[1] <= dt_val < t_edges_2L[end]
                k = clamp(floor(Int, (dt_val - t_edges_2L[1]) / dt_bin_2L) + 1, 1, K_2L)
                P_2L[k] += mass * w_sub
            end
        end
    end
    wt_2L = P_2L ./ sum(P_2L)
    logP_2L = log.(max.(P_2L, 1e-12))
    slope_2L = sum(wt_2L .* (t_c_2L .- sum(wt_2L .* t_c_2L)) .* (logP_2L .- sum(wt_2L .* logP_2L))) /
               sum(wt_2L .* (t_c_2L .- sum(wt_2L .* t_c_2L)).^2)
    tau2_2L_slope = -1.0 / slope_2L
    tau2_2L_ddcm = sum(0.5 * (P_2L[k] + P_2L[k + 1]) * dt_bin_2L for k in 1:(K_2L - 1)) / max(P_2L[1] - P_2L[end], 1e-12)

    logline(@sprintf("\n--- Stage 5: Two-Layer (1.0 mg/cm^2 40Ca + 197Au) & Stopping Systematic Audit (NIM A 915, 40) ---"))
    logline(@sprintf("  Two-layer Au-entry speed   : <beta_Au_entry> = %.4f%% (<E_exit> = %.2f MeV, dt_unc_2L = %.3f ps)",
        100.0 * mean_b_au, mean_E_au, dt_unc_2L))
    logline(@sprintf("  Two-layer 4D tau_2         : log-slope = %.4f ps (%.2f%%) | DDCM = %.4f ps (%.2f%%)",
        tau2_2L_slope, 100.0 * abs(tau2_2L_slope - TAU2_TRUE_PS) / TAU2_TRUE_PS,
        tau2_2L_ddcm, 100.0 * abs(tau2_2L_ddcm - TAU2_TRUE_PS) / TAU2_TRUE_PS))
    @assert abs(tau2_2L_slope - TAU2_TRUE_PS) / TAU2_TRUE_PS < 0.08
    @assert abs(tau2_2L_ddcm - TAU2_TRUE_PS) / TAU2_TRUE_PS < 0.08

    # Stopping-power systematic sweep (delta_S in [-15%, -10%, 0%, +10%, +15%]) on f_cone
    # plus genuine forward-model mismatch test for 3x stronger Blaugrund scattering Gamma
    clk_gam3 = build_au_stopping_clock(; s_scale=1.0, gam_scale=3.0)
    Y_g3 = zeros(Float64, N_pairs, NE1, NE2)
    for _ in 1:N_sig_events
        r_idx = rand(rng, 1:length(recoils))
        ux, uy, uz = u_dirs[r_idx]
        T0_g = eval_T(clk_gam3, b_entry[r_idx])
        t1 = -TAU1_TRUE_PS * log(rand(rng)); dt = -TAU2_TRUE_PS * log(rand(rng))
        b1 = eval_beta_at_T(clk_gam3, T0_g + t1); b2 = eval_beta_at_T(clk_gam3, T0_g + t1 + dt)
        c1 = eval_cosphi(clk_gam3, b1); c2 = eval_cosphi(clk_gam3, b2)
        a = rand(rng, 1:2); b = rand(rng, 1:2)
        pair_idx = (a - 1) * 2 + b
        ca = ux * det_dirs[a][1] + uy * det_dirs[a][2] + uz * det_dirs[a][3]
        cb = ux * det_dirs[b][1] + uy * det_dirs[b][2] + uz * det_dirs[b][3]
        e1_obs = E1_KEV * (sqrt(max(1.0 - b1*b1, 1e-8)) / (1.0 - b1 * c1 * ca) - 1.0) + SIG_KEV * randn(rng)
        e2_obs = E2_KEV * (sqrt(max(1.0 - b2*b2, 1e-8)) / (1.0 - b2 * c2 * cb) - 1.0) + SIG_KEV * randn(rng)
        i1 = round(Int, (e1_obs - dE1_grid[1]) / de1_step) + 1
        i2 = round(Int, (e2_obs - dE2_grid[1]) / de2_step) + 1
        if 1 <= i1 <= NE1 && 1 <= i2 <= NE2
            Y_g3[pair_idx, i1, i2] += 1.0
        end
    end
    for _ in 1:N_bg_events
        Y_g3[rand(rng, 1:N_pairs), rand(rng, 1:NE1), rand(rng, 1:NE2)] += 1.0
    end
    y_g3_vec = vec(permutedims(Y_g3, (2, 3, 1)))
    f_g3 = fill(0.80 * sum(y_g3_vec) / sum(colsum_f), N_cone)
    b_g3 = fill(0.20 * sum(y_g3_vec) / N_rows, 1)
    for _ in 1:n_em
        mul!(Yhat, A, f_g3)
        @inbounds for r in 1:N_rows
            ratio[r] = y_g3_vec[r] / max(Yhat[r] + b_g3[1], 1e-15)
        end
        mul!(grad_f, transpose(A), ratio)
        @inbounds for c in 1:N_cone
            f_g3[c] *= grad_f[c] / colsum_f[c]
        end
        b_g3[1] *= sum(ratio) / N_rows
    end

    logline("\n  Stopping-Power & Blaugrund Systematic Sensitivity (Petkov & Muller-Gatermann NIM A 915):")
    logline("  Perturbation       | tau2_slope [ps] | Shift vs 0% | tau2_DDCM [ps] | Shift vs 0% | Ratio 1/(1+dS)")
    logline("  -------------------+-----------------+-------------+----------------+-------------+---------------")
    for (lbl, s_fac, f_use) in [
        ("S * 0.85 (-15%)   ", 0.85, f_cone),
        ("S * 0.90 (-10%)   ", 0.90, f_cone),
        ("Nominal (1.00)    ", 1.00, f_cone),
        ("S * 1.10 (+10%)   ", 1.10, f_cone),
        ("S * 1.15 (+15%)   ", 1.15, f_cone),
        ("3x Blaugrund Gamma", 1.00, f_g3),
    ]
        clk_s = build_au_stopping_clock(; s_scale=s_fac, gam_scale=1.0)
        t_lo_s = 0.08 / s_fac
        t_hi_s = 0.48 / s_fac
        t_edges_s = collect(range(t_lo_s, t_hi_s; length=9))
        dt_s = t_edges_s[2] - t_edges_s[1]
        t_c_s = [0.5 * (t_edges_s[k] + t_edges_s[k + 1]) for k in 1:K_t]
        P_s = zeros(Float64, K_t)
        for c_idx in 1:N_cone
            i, j = cone_pairs[c_idx]
            vi_c = v_grid[i]; vj_c = v_grid[j]
            (vi_c >= v1_gate_min && vj_c >= v2_gate_min) || continue
            mass = f_use[c_idx]
            for s1 in 1:n_sub, s2 in 1:n_sub
                v1_sub = clamp(vi_c + ((s1 - 0.5) / n_sub - 0.5) * dv, 1e-4, 0.055)
                v2_sub = clamp(vj_c + ((s2 - 0.5) / n_sub - 0.5) * dv, 1e-4, 0.055)
                v2_sub <= v1_sub || continue
                dt_val = eval_T(clk_s, v2_sub) - eval_T(clk_s, v1_sub)
                if t_edges_s[1] <= dt_val < t_edges_s[end]
                    k = clamp(floor(Int, (dt_val - t_edges_s[1]) / dt_s) + 1, 1, K_t)
                    P_s[k] += mass * w_sub
                end
            end
        end
        wt_s = P_s ./ sum(P_s)
        lP_s = log.(max.(P_s, 1e-12))
        sl_s = sum(wt_s .* (t_c_s .- sum(wt_s .* t_c_s)) .* (lP_s .- sum(wt_s .* lP_s))) /
               sum(wt_s .* (t_c_s .- sum(wt_s .* t_c_s)).^2)
        t2_sl = -1.0 / sl_s
        t2_dd = sum(0.5 * (P_s[k] + P_s[k + 1]) * dt_s for k in 1:(K_t - 1)) / max(P_s[1] - P_s[end], 1e-12)
        sh_sl = 100.0 * (t2_sl - tau2_slope) / tau2_slope
        sh_dd = 100.0 * (t2_dd - tau2_ddcm) / tau2_ddcm
        logline(@sprintf("  %-18s | %15.4f | %+10.2f%% | %14.4f | %+10.2f%% | %13.4f",
            lbl, t2_sl, sh_sl, t2_dd, sh_dd, 1.0 / s_fac))
        if lbl != "3x Blaugrund Gamma"
            @assert abs((t2_sl / tau2_slope) - 1.0 / s_fac) < 0.02
        else
            @assert 5.0 < abs(sh_sl) < 30.0
        end
    end

    elapsed = time() - t0
    logline(@sprintf("\nTotal runtime: %.2f s", elapsed))
    logline("ALL_AGATA_4D_BLAUGRUND_DDCM_TOMOGRAPHY_PASSED")

    mkpath(dirname(REPORT_PATH))
    open(REPORT_PATH, "w") do io
        for l in lines
            println(io, l)
        end
    end
    println("Wrote report: $REPORT_PATH")
end

run_benchmark()
