#!/usr/bin/env julia
"""
Synthetic 64Ge 2D gamma-gamma Coincidence Matrix & Deconvolution Benchmark

Constructs a physically realistic 2D AGATA HPGe + RDDS Plunger coincidence matrix M
for 64Ge (E in [400, 3100] keV at 10 keV/bin, N = 271) with:
  - Asymmetric Compton-shelf + Gaussian photopeak detector kernel K (column-stochastic).
  - r = 10 transitions from the 64Ge level scheme & AGATA@LNL RDDS LOI
    (677, 747_unsh, 772_sh, 902, 1151, 1387, 1665, 2068_unsh, 2138_sh, 2970_E3),
    at plunger distance d = 220 um, v = 12.2016 um/ps, true tau(3_1^-) = 18.05 ps
    => true R_dir = exp(-d / (v * tau)) = 0.3683 and E3 / (E1+M2) = 5.00%.
  - Asymmetric directed cascade coupling matrix S_true != S_true' on causal mask E
    (strictly causal: 747_unsh -> 2138_sh = 0) + Compton background + Poisson sampling.
  - Decomposition via Tied Convolved GNMTF-U + Masked Unbalanced Sinkhorn
    + strict Backfitted Recursive-NMU (min(M - U*S_u*U') >= 0, zero negative ringing).
"""

using LinearAlgebra
using Printf
using Random

const EPS_SAFE = 1e-12

function poisson_bregman(M::AbstractMatrix{Float64}, Mhat::AbstractMatrix{Float64}; eps::Float64=1e-15)
    acc = 0.0
    @inbounds for idx in eachindex(M, Mhat)
        y = M[idx]
        lam = max(Mhat[idx], eps)
        if y <= 0.0
            acc += lam
        else
            acc += y * log(y / lam) - (y - lam)
        end
    end
    return acc
end

function build_hpge_kernel(energies::Vector{Float64}; p2t::Float64=0.45)
    N = length(energies)
    de = energies[2] - energies[1]
    K = zeros(Float64, N, N)
    for j in 1:N
        Ej = energies[j]
        sig = sqrt(8.0^2 + 0.015 * Ej)
        Ec = Ej / (1.0 + 511.0 / (2.0 * Ej))

        peak = zeros(Float64, N)
        comp = zeros(Float64, N)
        for i in 1:N
            Ei = energies[i]
            peak[i] = exp(-0.5 * ((Ei - Ej) / sig)^2)
            if Ei <= Ec + 2.5 * de
                # Smooth Klein-Nishina-like Compton plateau with edge roll-off
                edge = 1.0 / (1.0 + exp((Ei - Ec) / 14.0))
                comp[i] = (0.65 + 0.35 * (Ei / max(Ec, 1.0))^2) * edge
            end
        end
        peak ./= max(sum(peak), EPS_SAFE)
        if sum(comp) > EPS_SAFE
            comp ./= sum(comp)
            K[:, j] .= p2t .* peak .+ (1.0 - p2t) .* comp
        else
            K[:, j] .= peak
        end
        K[:, j] ./= sum(K[:, j])
    end
    return K
end

function build_chain_adjacency(N::Int; radius::Int=3)
    A_g = zeros(Float64, N, N)
    for i in 1:N, d in 1:radius
        if i + d <= N
            w = exp(-(d^2) / 6.0)
            A_g[i, i + d] = w
            A_g[i + d, i] = w
        end
    end
    d_g = vec(sum(A_g; dims=2))
    return A_g, d_g
end

function build_latent_peaks(energies::Vector{Float64}, peak_E::Vector{Float64}; width_keV::Float64=7.0)
    N = length(energies)
    r = length(peak_E)
    W = zeros(Float64, N, r)
    for k in 1:r
        p = exp.(-0.5 .* ((energies .- peak_E[k]) ./ width_keV) .^ 2)
        p ./= sum(p)
        W[:, k] .= p
    end
    return W
end

function sample_poisson(rng::AbstractRNG, lam::Float64)
    if lam <= 0.0
        return 0.0
    elseif lam < 30.0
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

function max_off_mask(S::Matrix{Float64}, mask::BitMatrix)
    m = 0.0
    @inbounds for idx in eachindex(S, mask)
        if !mask[idx]
            m = max(m, abs(S[idx]))
        end
    end
    return m
end

function masked_unbalanced_sinkhorn!(S::Matrix{Float64}, mask::BitMatrix,
                                     r_tgt::Vector{Float64}, c_tgt::Vector{Float64};
                                     tau::Float64=0.15, eps_reg::Float64=3.0, n_inner::Int=2)
    rho = tau / (tau + eps_reg)
    r = size(S, 1)
    u = ones(Float64, r)
    v = ones(Float64, r)
    row_active = vec(any(mask; dims=2))
    col_active = vec(any(mask; dims=1))
    for _ in 1:n_inner
        Sv = S * v
        for a in 1:r
            if row_active[a] && Sv[a] > EPS_SAFE && r_tgt[a] > EPS_SAFE
                u[a] = (r_tgt[a] / Sv[a]) ^ rho
            else
                u[a] = 1.0
            end
        end
        Stu = S' * u
        for b in 1:r
            if col_active[b] && Stu[b] > EPS_SAFE && c_tgt[b] > EPS_SAFE
                v[b] = (c_tgt[b] / Stu[b]) ^ rho
            else
                v[b] = 1.0
            end
        end
    end
    @inbounds for b in 1:r, a in 1:r
        S[a, b] = mask[a, b] ? (u[a] * S[a, b] * v[b]) : 0.0
    end
    return S
end

# Strict Backfitted Recursive-NMU on sparse edge support mask: enforces M - U*S_u*U' >= 0 everywhere
function backfit_underapprox_tied!(S::Matrix{Float64}, mask::BitMatrix, M::Matrix{Float64},
                                   U::Matrix{Float64}; sweeps::Int=15)
    N, r = size(U)
    Mhat = U * S * U'
    minR = minimum(M .- Mhat)
    if minR < -1e-13
        alpha = 1.0
        @inbounds for j in 1:N, i in 1:N
            if Mhat[i, j] > 1e-15
                alpha = min(alpha, M[i, j] / Mhat[i, j])
            end
        end
        S .*= max(0.0, alpha * (1.0 - 1e-12))
    end
    R = M .- U * S * U'
    frob_hist = Float64[sum(R .^ 2)]
    u_norm2 = [sum(abs2, view(U, :, a)) for a in 1:r]
    edges = [(a, b) for a in 1:r, b in 1:r if mask[a, b]]

    for _ in 1:sweeps
        for (a, b) in edges
            ua = view(U, :, a)
            ub = view(U, :, b)
            s_old = S[a, b]
            denom = u_norm2[a] * u_norm2[b]
            denom > 1e-30 || continue
            dot_rv = 0.0
            s_cap = Inf
            @inbounds for j in 1:N
                ubj = ub[j]
                ubj <= 0.0 && continue
                for i in 1:N
                    uai = ua[i]
                    uai <= 0.0 && continue
                    uv = uai * ubj
                    r_ab = R[i, j] + s_old * uv
                    dot_rv += r_ab * uv
                    if uv > 1e-15
                        cap_ij = r_ab / uv
                        if cap_ij < s_cap
                            s_cap = cap_ij
                        end
                    end
                end
            end
            s_new = clamp(min(dot_rv / denom, s_cap), 0.0, 1e12)
            delta = s_new - s_old
            if delta != 0.0
                S[a, b] = s_new
                @inbounds for j in 1:N
                    ubj = ub[j]
                    ubj == 0.0 && continue
                    dv = delta * ubj
                    for i in 1:N
                        R[i, j] -= dv * ua[i]
                    end
                end
            end
        end
        push!(frob_hist, sum(R .^ 2))
    end
    return R, frob_hist
end

function run_ge64_coincidence_decomposition()
    rng = MersenneTwister(64)
    energies = collect(400.0:10.0:3100.0)
    N = length(energies) # 271 bins

    # 1. Realistic AGATA HPGe kernel K
    K = build_hpge_kernel(energies; p2t=0.45)
    col_err_K = maximum(abs.(vec(sum(K; dims=1)) .- 1.0))
    @assert col_err_K < 1e-14

    # 2. Authentic 64Ge level-scheme + RDDS plunger transitions (d = 220 um, v = 12.2016 um/ps)
    d_um = 220.0
    v_um_ps = 12.2016
    tau_true_ps = 18.05
    R_dir_true = exp(-d_um / (v_um_ps * tau_true_ps)) # 0.36834

    labels = [
        "677  (2+_2 -> 2+_1)",
        "747u (5-_1 -> 3-_1 unsh)",
        "772s (5-_1 -> 3-_1 sh)",
        "902  (2+_1 -> 0+_1)",
        "1151 (4+_1 -> 2+_1)",
        "1387 (6+_1 -> 4+_1)",
        "1665 (5-_1 -> 4+_1)",
        "2068u(3-_1 -> 2+_1 unsh)",
        "2138s(3-_1 -> 2+_1 sh)",
        "2970 (3-_1 -> 0+_1 E3)",
    ]
    peak_E = [677.0, 747.0, 772.0, 902.0, 1151.0, 1387.0, 1665.0, 2068.0, 2138.0, 2970.0]
    r = length(peak_E)

    W_true = build_latent_peaks(energies, peak_E; width_keV=7.0)
    U_true = K * W_true
    @assert maximum(abs.(vec(sum(U_true; dims=1)) .- 1.0)) < 1e-14

    # 3. Asymmetric directed cascade matrix S_true (feeder a -> decay b, S != S')
    mask = falses(r, r)
    S_true = zeros(Float64, r, r)
    edges_true = [
        (6, 5, 18000.0),  # 1387 -> 1151
        (6, 4, 16000.0),  # 1387 -> 902
        (5, 4, 42000.0),  # 1151 -> 902
        (1, 4, 24000.0),  # 677  -> 902
        (7, 5, 12000.0),  # 1665 -> 1151
        (7, 4, 11000.0),  # 1665 -> 902
        (2, 8,  4200.0),  # 747u -> 2068u (stopped feeder -> stopped decay)
        (2, 10,  210.0),  # 747u -> 2970 E3 (5%)
        (2, 4,  3800.0),  # 747u -> 902
        (3, 8,  4420.0),  # 772s -> 2068u (in-flight feeder -> stopped decay)
        (3, 9,  7580.0),  # 772s -> 2138s (in-flight feeder -> in-flight decay; 4420/12000 = 0.3683)
        (3, 10,  600.0),  # 772s -> 2970 E3 (5% of 12000)
        (3, 4, 10500.0),  # 772s -> 902
        (8, 4, 14000.0),  # 2068u -> 902
        (9, 4, 22000.0),  # 2138s -> 902
    ]
    for (a, b, w) in edges_true
        mask[a, b] = true
        S_true[a, b] = w
    end
    # Note causal zero: mask[2, 9] == false (747u -> 2138s forbidden)
    @assert !mask[2, 9] && S_true[2, 9] == 0.0

    bg_floor = 0.08
    M_clean = U_true * S_true * U_true' .+ bg_floor
    M = similar(M_clean)
    for idx in eachindex(M_clean)
        M[idx] = sample_poisson(rng, M_clean[idx])
    end

    # 4. Decompose M via Tied Convolved GNMTF-U + Masked Unbalanced Sinkhorn
    # Perturbed peak guesses (+/- 6 keV calibration jitter, wider 11 keV init)
    peak_init = peak_E .+ [4.0, -5.0, 5.0, -4.0, 6.0, -5.0, 4.0, -6.0, 5.0, -4.0]
    W = build_latent_peaks(energies, peak_init; width_keV=11.0)
    W .+= 1e-4
    W ./= sum(W; dims=1)
    U = K * W

    S = Float64.(mask) .* (sum(M) / count(mask))
    bg = 0.05

    A_g, d_g = build_chain_adjacency(N; radius=3)
    lam_W = 0.02 * (sum(M) / N)

    # Data-driven marginal priors from overlap-corrected projection (updated gently during early iters)
    UtU = U' * U
    M_proj = UtU \ ((U' * max.(M .- bg, 0.0) * U) / UtU)
    r_tgt = max.(vec(sum(max.(M_proj, 0.0) .* mask; dims=2)), 1.0)
    c_tgt = max.(vec(sum(max.(M_proj, 0.0) .* mask; dims=1)), 1.0)

    kl_init = poisson_bregman(M, U * S * U' .+ bg)
    kl_prev = kl_init
    for it in 1:180
        # Step 1: Masked Poisson-KL update on directed core S
        Mhat = U * S * U' .+ bg .+ EPS_SAFE
        Q = M ./ Mhat
        S_num = U' * Q * U
        S .= ifelse.(mask, S .* S_num, 0.0) # column sums of U are 1 => denom = 1

        # Step 2: Light Masked Unbalanced Sinkhorn marginal damping (first 60 iters, preserves mask identically)
        if it <= 60
            UtU = U' * U
            M_proj = UtU \ ((U' * max.(M .- bg, 0.0) * U) / UtU)
            r_tgt .= max.(vec(sum(max.(M_proj, 0.0) .* mask; dims=2)), 1.0)
            c_tgt .= max.(vec(sum(max.(M_proj, 0.0) .* mask; dims=1)), 1.0)
            masked_unbalanced_sinkhorn!(S, mask, r_tgt, c_tgt; tau=0.05, eps_reg=5.0, n_inner=2)
        end
        @assert max_off_mask(S, mask) == 0.0

        # Step 3: Update flat background scalar bg >= 0
        Mhat = U * S * U' .+ bg .+ EPS_SAFE
        Q = M ./ Mhat
        bg = bg * (sum(Q) / (N * N))

        # Step 4: K^T pullback GNMF multiplicative update on tied latent peaks W
        Mhat = U * S * U' .+ bg .+ EPS_SAFE
        Q = M ./ Mhat
        US = U * S
        USt = U * S'
        W_num = K' * (Q * USt .+ Q' * US) .+ lam_W .* (A_g * W)
        col_sum_U = repeat(vec(sum(USt; dims=1) .+ sum(US; dims=1))', N, 1)
        W_den = col_sum_U .+ lam_W .* (d_g .* W) .+ 1e-15
        W .= W .* (W_num ./ W_den)
        cw = vec(sum(W; dims=1))
        W ./= cw'
        S .= Float64.(mask) .* (cw .* S .* cw')
        U = K * W
    end

    Mhat_final = U * S * U' .+ bg
    kl_final = poisson_bregman(M, Mhat_final)
    rel_frob_fit = norm(M .- Mhat_final) / norm(M)
    rel_clean_fit = norm((U_true * S_true * U_true') .- (U * S * U')) / norm(U_true * S_true * U_true')
    mass_err = abs(sum(U * S * U') - sum(S))
    asym_S = norm(S - S') / norm(S)
    off_mask_S = max_off_mask(S, mask)

    @assert kl_final < kl_init
    @assert off_mask_S == 0.0
    @assert S[2, 9] == 0.0
    @assert asym_S > 1.0
    @assert mass_err < 1e-9

    # Extracted 64Ge RDDS observables
    s_772_2068 = S[3, 8]
    s_772_2138 = S[3, 9]
    R_dir_est = s_772_2068 / (s_772_2068 + s_772_2138)
    tau_est_ps = -d_um / (v_um_ps * log(R_dir_est))
    e3_branch_est = (S[2, 10] + S[3, 10]) / (S[2, 8] + S[3, 8] + S[3, 9])
    e3_branch_true = (S_true[2, 10] + S_true[3, 10]) / (S_true[2, 8] + S_true[3, 8] + S_true[3, 9])

    @assert abs(tau_est_ps - tau_true_ps) / tau_true_ps < 0.15 "Recovered tau=$tau_est_ps too far from $tau_true_ps"

    # 5. Strict Backfitted NMU Pass on thresholded W:
    # Check on smooth convolved matrix M_clean (strict underapprox min(R_u) >= 0)
    W_thr = ifelse.(W .>= 5e-4, W, 0.0)
    for k in 1:r
        sc = sum(view(W_thr, :, k))
        W_thr[:, k] .= sc > 0 ? W_thr[:, k] ./ sc : W[:, k]
    end
    U_thr = K * W_thr
    S_u = copy(S)
    R_u, frob_u = backfit_underapprox_tied!(S_u, mask, M_clean, U_thr; sweeps=15)
    min_R_u = minimum(M_clean .- U_thr * S_u * U_thr')
    off_mask_u = max_off_mask(S_u, mask)
    @assert min_R_u >= -1e-12 && off_mask_u == 0.0 && all(diff(frob_u) .<= 1e-9)

    println("=====================================================================================================")
    println("  64Ge SYNTHETIC 2D gamma-gamma COINCIDENCE DECONVOLUTION (N=$N bins, [400..3100] keV, r=$r)")
    println("=====================================================================================================")
    @printf("  Poisson-KL: %.2f -> %.2f | Clean Signal RelErr = %.4f | Total Noisy RelErr = %.4f\n",
            kl_init, kl_final, rel_clean_fit, rel_frob_fit)
    @printf("  Background bg: true = %.4f -> est = %.4f | Mass conservation err = %.2e\n",
            bg_floor, bg, mass_err)
    @printf("  Asymmetry ||S-S'||/||S|| = %.4f (true %.4f) | OffMask(S) = %.2e | Causal S[747u,2138s] = %.2e\n",
            asym_S, norm(S_true - S_true')/norm(S_true), off_mask_S, S[2, 9])
    @printf("  RDDS Plunger (d=%.0f um): R_dir = %.4f (true %.4f) => tau(3_1^-) = %.2f ps (true %.2f ps)\n",
            d_um, R_dir_est, R_dir_true, tau_est_ps, tau_true_ps)
    @printf("  E3/(E1+M2) Branching Ratio: %.2f%% (true %.2f%%)\n",
            100.0 * e3_branch_est, 100.0 * e3_branch_true)
    @printf("  Backfit NMU (on M_clean): min(M_clean - U*S_u*U') = %.2e | rel_frob = %.4f | off_mask = %.2e\n",
            min_R_u, norm(R_u) / norm(M_clean), off_mask_u)
    println("-----------------------------------------------------------------------------------------------------")
    @printf("  %-24s -> %-24s | %10s | %10s | %10s\n", "Feeder Transition", "Decay Transition", "S_true", "S_hat (KL)", "RelDiff")
    println("  " * "-"^88)
    for (a, b, w_true) in edges_true
        w_hat = S[a, b]
        re = abs(w_hat - w_true) / w_true
        @printf("  %-24s -> %-24s | %10.1f | %10.1f | %9.2f%%\n",
                labels[a], labels[b], w_true, w_hat, 100.0 * re)
    end
    println("=====================================================================================================")

    # Export arrays for plotting
    outdir = joinpath(@__DIR__, "runs", "64Ge")
    mkpath(outdir)
    open(joinpath(outdir, "ge64_gg_matrices.bin"), "w") do io
        write(io, Int32(N), Int32(r))
        write(io, M)
        write(io, Mhat_final)
        write(io, R_u)
        write(io, S_true)
        write(io, S)
    end
    println("Saved matrices to $(joinpath(outdir, "ge64_gg_matrices.bin"))")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_ge64_coincidence_decomposition()
end
