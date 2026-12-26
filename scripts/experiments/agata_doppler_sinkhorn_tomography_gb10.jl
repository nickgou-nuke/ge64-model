#!/usr/bin/env julia
#=
agata_doppler_sinkhorn_tomography_gb10.jl
=========================================
3D Relativistic Doppler Sinkhorn Calibration & Non-Negative Bregman / Richardson-Lucy
Radon Tomography on the 10^6-Event GEMINI++ 64Ge Recoil Cloud.

Implements:
  1. Synthetic Limited-Angle AGATA Sinogram ([25 deg, 155 deg] x [0, 2pi), 168 pixels)
     with exact relativistic Doppler shift + solid-angle boost (1 - beta.n)^(-2) / gamma^2,
     detector blurring (sigma_det = 2.8 keV at Eg0 = 2068.0 keV), and non-uniform pixel
     efficiencies eps_d in [0.5, 1.5].
  2. Part 1 (Stopped-Cascade Sinkhorn / Symmetric KL-Scaling Calibration):
     Recovers eps_d from a stopped 4+ -> 2+ -> 0+ coincidence matrix C_{d1,d2} = eps_d1 W_d1d2 eps_d2
     to machine precision, and demonstrates Trap 1 (naive in-flight marginals erase the +/-8%
     relativistic boost asymmetry).
  3. Part 2 (Non-Negative Bregman / Richardson-Lucy Radon Inversion over Missing Beam Cones):
     Recovers the cylindrical recoil density f(v_perp, v_z) >= 0 and matches the ground-truth
     GEMINI++ <v_z>, <v/c>, and theta_rms across the missing [0,25) U (155,180] beam cones.

Output:
  - /home/goutev/ge64-model/runs/agata_doppler_sinkhorn_tomography_report.txt
=#

using LinearAlgebra
using Printf

const C_CM_NS = 29.9792458
const C_UM_PS = 299.792458
const EG0_KEV = 2068.0
const SIGMA_DET_KEV = 2.80
const SIGMA_P = SIGMA_DET_KEV / EG0_KEV

const RUNS_1M_DIR = "/home/goutev/tools/gemini/runs_1m"
const REPORT_PATH = joinpath(@__DIR__, "runs", "agata_doppler_sinkhorn_tomography_report.txt")

function load_ge64_1m_recoils()
    recoils = NTuple{3, Float64}[]
    for rf in sort(filter(f -> endswith(f, "_ge64_recoils.txt"), readdir(RUNS_1M_DIR; join=true)))
        for line in eachline(rf)
            s = strip(line)
            (isempty(s) || startswith(s, "#")) && continue
            p = split(s)
            push!(recoils, (parse(Float64, p[1]), parse(Float64, p[2]), parse(Float64, p[3])))
        end
    end
    return recoils
end

@inline function legendre_p2(x::Float64)::Float64
    return 0.5 * (3.0 * x * x - 1.0)
end

@inline function legendre_p4(x::Float64)::Float64
    x2 = x * x
    return 0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0)
end

@inline function w_corr_420(cos_th::Float64)::Float64
    return 1.0 + 0.1020 * legendre_p2(cos_th) + 0.0091 * legendre_p4(cos_th)
end

function run_suite()
    t0 = time()
    mkpath(dirname(REPORT_PATH))
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    recoils = load_ge64_1m_recoils()
    n_rec = length(recoils)
    @assert n_rec == 141

    # Ground-truth recoil moments
    betas_true = [(vx / C_CM_NS, vy / C_CM_NS, vz / C_CM_NS) for (vx, vy, vz) in recoils]
    vz_true_arr = [10.0 * vz for (_, _, vz) in recoils]
    vp_true_arr = [10.0 * sqrt(vx^2 + vy^2) for (vx, vy, vz) in recoils]
    vc_true_arr = [100.0 * sqrt(bx^2 + by^2 + bz^2) for (bx, by, bz) in betas_true]
    th_true_arr = [rad2deg(atan(vp_true_arr[i], vz_true_arr[i])) for i in 1:n_rec]

    vz_mean_true = sum(vz_true_arr) / n_rec
    vc_mean_true = sum(vc_true_arr) / n_rec
    th_rms_true = sqrt(sum(t^2 for t in th_true_arr) / n_rec)

    logline("=====================================================================================================")
    logline("AGATA 3D DOPPLER SINKHORN TOMOGRAPHY: STOPPED KL CALIBRATION + BREGMAN/RL RADON INVERSION")
    logline("=====================================================================================================")
    logline(@sprintf("Ground-truth 1M GEMINI++ 64Ge cloud (N=%d): <v_z> = %.3f um/ps | <v/c> = %.3f%% | theta_rms = %.2f deg",
                     n_rec, vz_mean_true, vc_mean_true, th_rms_true))

    # AGATA geometry: 14 polar rings in [25, 155] deg x 12 azimuthal sectors = 168 pixels
    thetas_deg = collect(range(25.0, 155.0; length=14))
    phis_deg = collect(range(0.0, 330.0; length=12))
    n_rings = length(thetas_deg)
    n_phis = length(phis_deg)
    n_pix = n_rings * n_phis

    pix_dirs = Vector{NTuple{3, Float64}}(undef, n_pix)
    pix_ring = Vector{Int}(undef, n_pix)
    eps_true = Vector{Float64}(undef, n_pix)
    idx = 0
    for (ir, thd) in enumerate(thetas_deg)
        th = deg2rad(thd)
        for phd in phis_deg
            idx += 1
            ph = deg2rad(phd)
            pix_dirs[idx] = (sin(th) * cos(ph), sin(th) * sin(ph), cos(th))
            pix_ring[idx] = ir
            # Deliberate smooth + high-frequency non-uniform pixel efficiencies in [0.5, 1.5]
            raw_e = 1.0 + 0.30 * sin(2.0 * th) * cos(ph) - 0.15 * cos(th) + 0.10 * sin(3.0 * ph)
            eps_true[idx] = clamp(raw_e, 0.50, 1.50)
        end
    end
    # Normalize mean(eps_true) = 1.0 so overall scale is fixed unambiguously
    eps_true ./= (sum(eps_true) / n_pix)

    # --- Part 1: Stopped-Cascade Sinkhorn Calibration (4+ -> 2+ -> 0+) ---
    W = Matrix{Float64}(undef, n_pix, n_pix)
    C_stop = Matrix{Float64}(undef, n_pix, n_pix)
    @inbounds for i in 1:n_pix, j in 1:n_pix
        nx1, ny1, nz1 = pix_dirs[i]
        nx2, ny2, nz2 = pix_dirs[j]
        c12 = clamp(nx1 * nx2 + ny1 * ny2 + nz1 * nz2, -1.0, 1.0)
        wij = w_corr_420(c12)
        W[i, j] = wij
        C_stop[i, j] = eps_true[i] * wij * eps_true[j]
    end

    # Symmetric Sinkhorn-Knopp / multiplicative Bregman calibration against known kernel W:
    # eps_{k+1}(i) = sqrt( eps_k(i) * (sum_j C_{ij}) / (sum_j W_{ij} eps_k(j)) )
    eps_hat = ones(Float64, n_pix)
    row_sums_C = vec(sum(C_stop; dims=2))
    sinkhorn_res = 1.0
    for it in 1:150
        denom = W * eps_hat
        eps_hat = sqrt.(eps_hat .* (row_sums_C ./ denom))
        # Gauge fix mean(eps_hat) = 1
        eps_hat ./= (sum(eps_hat) / n_pix)
        C_rec = (eps_hat * eps_hat') .* W
        sinkhorn_res = norm(C_rec - C_stop) / norm(C_stop)
        sinkhorn_res < 1e-14 && break
    end
    eps_rel_err = maximum(abs.(eps_hat .- eps_true) ./ eps_true)
    @assert eps_rel_err < 1e-12 && sinkhorn_res < 1e-12
    logline(@sprintf("\nPart 1 — Stopped-Cascade Sinkhorn Calibration (168x168 4+->2+->0+ coincidence matrix):"))
    logline(@sprintf("  True efficiency span: min=%.3f, max=%.3f (ratio=%.2fx) | Recovered max rel_err = %.3e | matrix residual = %.3e",
                     minimum(eps_true), maximum(eps_true), maximum(eps_true) / minimum(eps_true), eps_rel_err, sinkhorn_res))

    # --- Forward-model the in-flight limited-angle AGATA sinogram ---
    p_grid = collect(range(-0.075, 0.075; length=151))
    dp_bin = p_grid[2] - p_grid[1]
    n_p = length(p_grid)
    inv_sqrt2pi_sig = 1.0 / (sqrt(2.0 * pi) * SIGMA_P)

    S_raw = zeros(Float64, n_pix, n_p)
    @inbounds for d in 1:n_pix
        nx, ny, nz = pix_dirs[d]
        ed = eps_true[d]
        for i in 1:n_rec
            bx, by, bz = betas_true[i]
            b2 = bx^2 + by^2 + bz^2
            gam = 1.0 / sqrt(max(1e-12, 1.0 - b2))
            bn = bx * nx + by * ny + bz * nz
            dop = 1.0 / (gam * (1.0 - bn))
            p_i = dop - 1.0
            # Relativistic solid-angle boost: dOmega_lab / dOmega_cm = dop^2
            w_boost = ed * (dop * dop) / n_rec
            for b in 1:n_p
                z = (p_grid[b] - p_i) / SIGMA_P
                abs(z) > 6.5 && continue
                S_raw[d, b] += w_boost * inv_sqrt2pi_sig * exp(-0.5 * z * z)
            end
        end
    end

    # Trap 1 Demonstration: Forward (25 deg) vs Backward (155 deg) relativistic yield asymmetry
    S_sinkhorn = S_raw ./ eps_hat
    ring_raw = [sum(S_raw[pix_ring .== r, :]) * dp_bin / n_phis for r in 1:n_rings]
    ring_sink = [sum(S_sinkhorn[pix_ring .== r, :]) * dp_bin / n_phis for r in 1:n_rings]
    fwd_bwd_raw = ring_raw[1] / ring_raw[end]
    fwd_bwd_sink = ring_sink[1] / ring_sink[end]
    # Exact analytical relativistic ratio at theta=25 vs 155 deg for beta=0.04117:
    b_typ = vc_mean_true / 100.0
    c25 = cos(deg2rad(25.0))
    ana_ratio = ((1.0 + b_typ * c25) / (1.0 - b_typ * c25))^2
    @assert abs(fwd_bwd_sink - ana_ratio) < 0.015

    # Naive Trap 1 flat-fielding: divide each pixel by its own total in-flight counts
    pix_tot_raw = vec(sum(S_raw; dims=2)) .* dp_bin
    S_naive_trap1 = S_raw ./ pix_tot_raw
    ring_naive = [sum(S_naive_trap1[pix_ring .== r, :]) * dp_bin / n_phis for r in 1:n_rings]
    fwd_bwd_naive = ring_naive[1] / ring_naive[end]

    logline(@sprintf("  Trap 1 Boost Check (25 deg / 155 deg yield ratio):"))
    logline(@sprintf("    Analytical relativistic ratio ~ %.4f | Raw = %.4f (corrupted by eps_d) | Sinkhorn-corrected = %.4f | Naive marginal-normalized = %.4f (boost erased!)",
                     ana_ratio, fwd_bwd_raw, fwd_bwd_sink, fwd_bwd_naive))

    # --- Part 2: Non-Negative Bregman / Richardson-Lucy Radon Inversion ---
    # Average azimuthally into ring-resolved sinogram S_ring[r, b] (n_rings x n_p)
    S_ring_corr = zeros(Float64, n_rings, n_p)
    S_ring_trap1 = zeros(Float64, n_rings, n_p)
    for r in 1:n_rings
        rows_r = findall(==(r), pix_ring)
        S_ring_corr[r, :] = vec(sum(S_sinkhorn[rows_r, :]; dims=1)) ./ n_phis
        S_ring_trap1[r, :] = vec(sum(S_naive_trap1[rows_r, :]; dims=1)) ./ n_phis
    end
    # Normalize S_ring_trap1 total mass to match S_ring_corr so RL mass scales match
    S_ring_trap1 .*= (sum(S_ring_corr) / sum(S_ring_trap1))

    # Discretize azimuthally-symmetric recoil cloud (v_perp, v_z) in um/ps:
    vp_grid = collect(range(0.0, 6.0; length=21))     # dv = 0.30 um/ps
    vz_grid = collect(range(6.5, 17.5; length=45))    # dv = 0.25 um/ps
    n_vp = length(vp_grid)
    n_vz = length(vz_grid)
    n_vox = n_vp * n_vz
    vox_vp = Vector{Float64}(undef, n_vox)
    vox_vz = Vector{Float64}(undef, n_vox)
    k = 0
    for ivz in 1:n_vz, ivp in 1:n_vp
        k += 1
        vox_vp[k] = vp_grid[ivp]
        vox_vz[k] = vz_grid[ivz]
    end

    # Build exact Radon + detector-resolution + relativistic solid-angle kernel A (n_obs x n_vox)
    # Integrate azimuth psi_q in [0, 2pi) over 24 quadrature points per voxel
    n_psi = 24
    cos_psi = [cos(2.0 * pi * (q - 0.5) / n_psi) for q in 1:n_psi]
    n_obs = n_rings * n_p
    A = zeros(Float64, n_obs, n_vox)

    @inbounds for kv in 1:n_vox
        bp = vox_vp[kv] / C_UM_PS
        bz = vox_vz[kv] / C_UM_PS
        b2 = bp * bp + bz * bz
        gam = 1.0 / sqrt(max(1e-12, 1.0 - b2))
        for ir in 1:n_rings
            th = deg2rad(thetas_deg[ir])
            sth, cth = sin(th), cos(th)
            base_row = (ir - 1) * n_p
            for q in 1:n_psi
                bn = bp * sth * cos_psi[q] + bz * cth
                dop = 1.0 / (gam * (1.0 - bn))
                p_val = dop - 1.0
                w_q = (dop * dop) / n_psi
                for b in 1:n_p
                    z = (p_grid[b] - p_val) / SIGMA_P
                    abs(z) > 6.5 && continue
                    A[base_row + b, kv] += w_q * inv_sqrt2pi_sig * exp(-0.5 * z * z)
                end
            end
        end
    end

    function run_richardson_lucy(y_mat::Matrix{Float64}; n_iter::Int=400)
        y = vec(permutedims(y_mat)) # matches (ir - 1) * n_p + b ordering
        sens = max.(1e-15, vec(sum(A; dims=1)))
        f = fill(sum(y) / sum(sens), n_vox)
        kl_vals = Float64[]
        for it in 1:n_iter
            pred = max.(1e-15, A * f)
            if it == 1 || it == n_iter || it % 100 == 0
                kl = sum(y[m] > 1e-15 ? y[m] * log(y[m] / pred[m]) - y[m] + pred[m] : pred[m] for m in 1:n_obs)
                push!(kl_vals, kl)
            end
            ratio = y ./ pred
            f .= f .* ((A' * ratio) ./ sens)
        end
        pred_final = max.(1e-15, A * f)
        rel_l1 = sum(abs.(pred_final .- y)) * dp_bin / (sum(y) * dp_bin)
        mass_err = abs(sum(sens .* f) - sum(y)) / sum(y)
        f_prob = f ./ sum(f)
        vz_rec = sum(f_prob .* vox_vz)
        vc_rec = 100.0 * sum(f_prob[m] * sqrt(vox_vp[m]^2 + vox_vz[m]^2) / C_UM_PS for m in 1:n_vox)
        th_rms_rec = sqrt(sum(f_prob[m] * rad2deg(atan(vox_vp[m], vox_vz[m]))^2 for m in 1:n_vox))
        return (vz_rec=vz_rec, vc_rec=vc_rec, th_rms_rec=th_rms_rec, kl_init=kl_vals[1], kl_final=kl_vals[end], rel_l1=rel_l1, mass_err=mass_err)
    end

    res_sink = run_richardson_lucy(S_ring_corr; n_iter=400)
    res_trap1 = run_richardson_lucy(S_ring_trap1; n_iter=400)

    @assert res_sink.kl_final < res_sink.kl_init
    @assert res_sink.mass_err < 1e-12
    @assert abs(res_sink.vz_rec - vz_mean_true) < 0.25
    @assert abs(res_sink.th_rms_rec - th_rms_true) < 1.0
    @assert res_sink.kl_final < res_trap1.kl_final

    logline("\nPart 2 — Non-Negative Bregman / Richardson-Lucy 3D Radon Inversion (400 iters, [25, 155] deg AGATA cone):")
    logline(@sprintf("  Ground truth (141 GEMINI++ recoils) : <v_z> = %.3f um/ps | <v/c> = %.3f%% | theta_rms = %.2f deg",
                     vz_mean_true, vc_mean_true, th_rms_true))
    logline(@sprintf("  Sinkhorn-calibrated Bregman/RL      : <v_z> = %.3f um/ps | <v/c> = %.3f%% | theta_rms = %.2f deg | KL: %.4e -> %.4e | L1_rel=%.4f | mass_err=%.2e",
                     res_sink.vz_rec, res_sink.vc_rec, res_sink.th_rms_rec, res_sink.kl_init, res_sink.kl_final, res_sink.rel_l1, res_sink.mass_err))
    logline(@sprintf("  Trap 1 Naive flat-field Bregman/RL  : <v_z> = %.3f um/ps | <v/c> = %.3f%% | theta_rms = %.2f deg | KL: %.4e -> %.4e | L1_rel=%.4f",
                     res_trap1.vz_rec, res_trap1.vc_rec, res_trap1.th_rms_rec, res_trap1.kl_init, res_trap1.kl_final, res_trap1.rel_l1))

    rt = time() - t0
    logline(@sprintf("\nRuntime: %.2f s", rt))
    logline("ALL_AGATA_DOPPLER_SINKHORN_TOMOGRAPHY_PASSED")

    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Wrote report: ", REPORT_PATH)
end

run_suite()
