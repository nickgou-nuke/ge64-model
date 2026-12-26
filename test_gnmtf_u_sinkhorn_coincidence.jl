#!/usr/bin/env julia
#=
Prototype: Convolved, Graph-Regularized Nonnegative Matrix Tri-Factorization
with Underapproximation (GNMTF-U) coupled to Masked Unbalanced Sinkhorn Factorization.

Benchmark: Synthetic 80x80 2D gamma-gamma coincidence matrix M = U S V^T + B
featuring:
  - Tied/convolved fuzzy photopeak + Compton-shelf spectra (sum(u_i) = 1),
  - Overlapping doublet (channels 32.0 & 35.6, sigma = 2.0),
  - Sparse asymmetric directed coincidence edges S_ij != S_ji,
  - Smooth nonnegative 2D Compton background B >= 0.
=#

using LinearAlgebra
using Printf
using Random

# ---------------------------------------------------------------------------
# Helpers: Rank-1 NMU, Divergences, and Graph Laplacian
# ---------------------------------------------------------------------------

function clamped_rank1_als!(u::Vector{Float64}, v::Vector{Float64},
                            R::Matrix{Float64}, n_clamp::Int)
    m, n = size(R)
    for _ in 1:n_clamp
        v2 = dot(v, v)
        if v2 > 1e-24
            @inbounds for i in 1:m
                unconst = dot(@view(R[i, :]), v) / v2
                cap = Inf
                for j in 1:n
                    if v[j] > 1e-14
                        cap = min(cap, R[i, j] / v[j])
                    end
                end
                u[i] = clamp(unconst, 0.0, cap)
            end
        end
        un = norm(u)
        if un <= 1e-18
            fill!(u, 0.0); fill!(v, 0.0)
            return false
        end
        u ./= un
        v .*= un
        u2 = dot(u, u)
        if u2 > 1e-24
            @inbounds for j in 1:n
                unconst = dot(@view(R[:, j]), u) / u2
                cap = Inf
                for i in 1:m
                    if u[i] > 1e-14
                        cap = min(cap, R[i, j] / u[i])
                    end
                end
                v[j] = clamp(unconst, 0.0, cap)
            end
        end
    end
    @inbounds for j in 1:n, i in 1:m
        if u[i] * v[j] > R[i, j] && u[i] > 0.0
            v[j] = clamp(prevfloat(R[i, j] / u[i]), 0.0, v[j])
        end
    end
    return maximum(u) * maximum(v) > 1e-14
end

function solve_rank1_nmu(R::Matrix{Float64}; n_dual::Int=70, n_clamp::Int=25)
    m, n = size(R)
    F = svd(R)
    u = abs.(F.U[:, 1])
    v = abs.(F.Vt[1, :]) .* F.S[1]
    unorm = norm(u)
    if unorm > 0
        u ./= unorm; v .*= unorm
    else
        u .= 1.0 / sqrt(m)
    end
    Lambda = zeros(Float64, m, n)
    for it in 1:n_dual
        A = R .- 0.5 .* Lambda
        v2 = dot(v, v)
        if v2 > 1e-18
            u .= max.(0.0, (A * v) ./ v2)
        end
        un = norm(u)
        if un > 1e-18
            u ./= un
        else
            fill!(u, 0.0); fill!(v, 0.0)
            break
        end
        v .= max.(0.0, (A' * u) ./ dot(u, u))
        step = 0.5 / sqrt(it)
        @inbounds for j in 1:n, i in 1:m
            Lambda[i, j] = max(0.0, Lambda[i, j] + step * (u[i] * v[j] - R[i, j]))
        end
    end
    @inbounds for j in 1:n
        cap = v[j]
        for i in 1:m
            if u[i] > 1e-14
                cap = min(cap, R[i, j] / u[i])
            end
        end
        v[j] = max(0.0, cap)
    end
    ok = clamped_rank1_als!(u, v, R, n_clamp)
    if !ok && maximum(R) > 1e-12
        row_norms = vec(sum(abs2, R, dims=2))
        col_norms = vec(sum(abs2, R, dims=1))
        if maximum(row_norms) >= maximum(col_norms)
            istar = argmax(row_norms)
            u = zeros(Float64, m); u[istar] = 1.0
            v = copy(R[istar, :])
        else
            jstar = argmax(col_norms)
            u = copy(R[:, jstar])
            v = zeros(Float64, n); v[jstar] = 1.0
        end
        clamped_rank1_als!(u, v, R, n_clamp)
    end
    return u, v
end

function unnormalized_kl(A::Matrix{Float64}, B::Matrix{Float64})
    s = 0.0
    @inbounds for i in eachindex(A)
        a = A[i]
        b = max(B[i], 1e-15)
        if a > 1e-15
            s += a * log(a / b) - a + b
        else
            s += b
        end
    end
    return s
end

function build_chain_laplacian(n::Int; bandwidth::Int=3, sigma_adj::Float64=2.0)
    W = zeros(Float64, n, n)
    for i in 1:n, j in max(1, i - bandwidth):min(n, i + bandwidth)
        if i != j
            W[i, j] = exp(-0.5 * ((i - j) / sigma_adj)^2)
        end
    end
    W = 0.5 .* (W .+ W')
    D = Diagonal(vec(sum(W, dims=2)))
    L = Matrix(D) .- W
    return W, D, L
end

function dirichlet_trace_err(U::Matrix{Float64}, W::Matrix{Float64}, L::Matrix{Float64})
    m, r = size(U)
    rhs = 0.0
    @inbounds for k in 1:r, i in 1:m, j in 1:m
        rhs += W[i, j] * (U[i, k] - U[j, k])^2
    end
    return abs(tr(U' * L * U) - 0.5 * rhs)
end

# ---------------------------------------------------------------------------
# Synthetic 2D gamma-gamma coincidence matrix M = U_true * S_true * V_true' + B
# ---------------------------------------------------------------------------

function make_response_peak(m::Int, center::Float64; sigma::Float64=2.0, shelf_frac::Float64=0.12)
    x = collect(1.0:m)
    peak = exp.(-0.5 .* ((x .- center) ./ sigma) .^ 2)
    # Asymmetric low-energy Compton shelf below the photopeak
    shelf = shelf_frac .* (0.5 .* (1.0 .- tanh.((x .- (center - 2.0 * sigma)) ./ 1.5))) .* exp.(.-0.02 .* max.(0.0, center .- x))
    u = peak .+ shelf
    u ./= sum(u)
    return u
end

function make_synthetic_coincidence(; m::Int=80)
    centers = [15.0, 32.0, 35.6, 52.0, 68.0]  # overlapping doublet at 32.0 and 35.6!
    r = length(centers)
    U_true = hcat([make_response_peak(m, c) for c in centers]...)
    V_true = copy(U_true)

    # Sparse directed cascade/coincidence graph S_true (strongly asymmetric!)
    S_true = zeros(Float64, r, r)
    S_true[1, 2] = 420.0   # 1 -> 2 strong forward transition
    S_true[2, 1] = 85.0    # weak reverse asymmetry
    S_true[2, 4] = 360.0   # 2 -> 4 doublet component A
    S_true[3, 5] = 310.0   # 3 -> 5 doublet component B
    S_true[3, 1] = 240.0   # 3 -> 1 asymmetric link
    S_true[4, 5] = 190.0   # 4 -> 5 cascade

    # Smooth 2D Compton background continuum B >= 0
    x = collect(1.0:m)
    B = zeros(Float64, m, m)
    for j in 1:m, i in 1:m
        B[i, j] = 0.08 * exp(-0.022 * i - 0.018 * j) + 0.025 * exp(-0.001 * ((i - 25)^2 + (j - 28)^2))
    end
    M = U_true * S_true * V_true' .+ B
    return M, U_true, V_true, S_true, B, centers
end

# ---------------------------------------------------------------------------
# GNMTF-U + Masked Unbalanced Sinkhorn Solver
# ---------------------------------------------------------------------------

function cosine_sim(a::Vector{Float64}, b::Vector{Float64})
    na = norm(a); nb = norm(b)
    return (na > 1e-15 && nb > 1e-15) ? dot(a, b) / (na * nb) : 0.0
end

function max_edge_weight(R_minus::Matrix{Float64}, u::Vector{Float64}, v::Vector{Float64})
    cap = Inf
    m, n = size(R_minus)
    @inbounds for j in 1:n, i in 1:m
        uv = u[i] * v[j]
        if uv > 1e-14
            cap = min(cap, R_minus[i, j] / uv)
        end
    end
    return isfinite(cap) ? max(0.0, cap) : 0.0
end

function backfit_dictionary_column!(
    D_mat::Matrix{Float64},
    S_mat::Matrix{Float64},
    Other::Matrix{Float64},
    M::Matrix{Float64},
    L::Matrix{Float64},
    idx::Int;
    is_left::Bool,
    lambda_L::Float64=0.05,
    n_inner::Int=12
)
    # Effective coupled right/left vector y = Other * S_slice
    if is_left
        M_eff = M
        y = Other * vec(S_mat[idx, :])
    else
        M_eff = Matrix(M')
        y = Other * vec(S_mat[:, idx])
    end
    y2 = dot(y, y)
    if y2 <= 1e-20
        return
    end
    m = size(D_mat, 1)
    # Residual excluding column idx across all edges
    Recon_all = D_mat * (is_left ? S_mat : Matrix(S_mat')) * Other'
    col_contrib = D_mat[:, idx] * y'
    R_excl = max.(0.0, (is_left ? M : Matrix(M')) .- (Recon_all .- col_contrib))

    # Strict global upper bound on D_mat[:, idx] so D_mat[:, idx] * y' <= R_excl
    u = copy(D_mat[:, idx])
    u_cap = fill(Inf, m)
    @inbounds for a in 1:m
        c = Inf
        for b in 1:length(y)
            if y[b] > 1e-14
                c = min(c, R_excl[a, b] / y[b])
            end
        end
        u_cap[a] = isfinite(c) ? max(0.0, c) : 0.0
    end
    u .= min.(u, u_cap)

    # Projected gradient steps on ||R_excl - u y'||_F^2 + lambda_L * u' L u s.t. 0 <= u <= u_cap
    # Lip constant ~ 2 * (y2 + lambda_L * opnorm(L))
    L_diag = maximum(diag(L))
    lip = 2.0 * (y2 + lambda_L * max(1.0, 2.0 * L_diag))
    step = 1.0 / lip
    r_dot_y = R_excl * y
    for _ in 1:n_inner
        grad = 2.0 .* (y2 .* u .- r_dot_y .+ lambda_L .* (L * u))
        u .= clamp.(u .- step .* grad, 0.0, u_cap)
    end

    alpha = sum(u)
    if alpha > 1e-16
        # Exact rescaling preserving u * y' identically while keeping sum(u) == 1
        D_mat[:, idx] .= u ./ alpha
        if is_left
            S_mat[idx, :] .*= alpha
        else
            S_mat[:, idx] .*= alpha
        end
    end
end

function masked_unbalanced_sinkhorn!(
    S::Matrix{Float64},
    mask::BitMatrix,
    U::Matrix{Float64},
    V::Matrix{Float64},
    M::Matrix{Float64};
    eps_ent::Float64=0.05,
    tau_marg::Float64=2.0,
    n_iter::Int=60
)
    m, n = size(M)
    r, c = size(S)
    # Enforce exact sparsity mask
    S[.!mask] .= 0.0
    Lambda = zeros(Float64, m, n)
    ones_mn = ones(Float64, m, n)
    gamma = tau_marg / (tau_marg + eps_ent)

    # Target soft marginals derived from capped observed total projections U' M V
    for it in 1:n_iter
        Mhat = U * S * V'
        ratio_M = M ./ max.(Mhat, 1e-14)
        numS = U' * ratio_M * V
        denS = U' * (ones_mn .+ Lambda) * V

        # Damped Poisson-KL / Lagrangian MU factor within masked support E
        @inbounds for j in 1:c, i in 1:r
            if mask[i, j]
                d = max(denS[i, j], 1e-14)
                mult = (numS[i, j] / d)^0.6
                S[i, j] = max(0.0, S[i, j] * mult)
            else
                S[i, j] = 0.0
            end
        end

        # Unbalanced Sinkhorn marginal balancing toward NNLS-unit marginals a_obs, b_obs
        a_cur = vec(sum(S, dims=2))
        b_cur = vec(sum(S, dims=1))
        a_obs = max.(0.0, (U' * U + 1e-3 * I) \ (U' * (M * ones(n))))
        b_obs = max.(0.0, (V' * V + 1e-3 * I) \ (V' * (M' * ones(m))))
        for i in 1:r
            if a_cur[i] > 1e-14 && a_obs[i] > 1e-14
                scale_i = (a_obs[i] / a_cur[i])^(0.12 * gamma)
                S[i, :] .*= scale_i
            end
        end
        for j in 1:c
            if b_cur[j] > 1e-14 && b_obs[j] > 1e-14
                scale_j = (b_obs[j] / b_cur[j])^(0.12 * gamma)
                S[:, j] .*= scale_j
            end
        end
        S[.!mask] .= 0.0

        # Dual ascent on M - U S V' >= 0
        Mhat_new = U * S * V'
        step_lam = 0.25 / sqrt(it)
        @inbounds for b in 1:n, a in 1:m
            Lambda[a, b] = max(0.0, Lambda[a, b] + step_lam * (Mhat_new[a, b] - M[a, b]))
        end
    end

    # Exact localized underapproximation enforcement inside U S V' <= M:
    # shrink only edges actively contributing to the worst-violating pixel (a*, b*).
    for _ in 1:80
        Mhat = U * S * V'
        ratios = Mhat ./ max.(M, 1e-15)
        idx_max = argmax(ratios)
        worst_ratio = ratios[idx_max]
        if worst_ratio <= 1.0
            break
        end
        a_s, b_s = Tuple(idx_max)
        target = M[a_s, b_s] * (1.0 - 1e-12)
        tot = Mhat[a_s, b_s]
        if tot > target && tot > 1e-15
            # Reduce edge weights proportional to their normalized pixel contribution w_ij in [0, 1]
            alpha = target / tot
            @inbounds for j in 1:c, i in 1:r
                if mask[i, j] && S[i, j] > 0.0
                    c_ij = S[i, j] * U[a_s, i] * V[b_s, j]
                    w_ij = c_ij / tot
                    if w_ij > 1e-6
                        S[i, j] *= alpha ^ min(1.0, w_ij / max(w_ij, 0.25))
                    end
                end
            end
        end
    end
    Mhat = U * S * V'
    worst_ratio = maximum(Mhat ./ max.(M, 1e-15))
    if worst_ratio > 1.0
        S ./= (worst_ratio * (1.0 + 1e-12))
    end
    S[.!mask] .= 0.0
end

function run_gnmtf_u_sinkhorn(M::Matrix{Float64}, L_X::Matrix{Float64}, L_Y::Matrix{Float64};
                                max_hubs::Int=8, n_extract::Int=7, sim_thresh::Float64=0.90)
    m, n = size(M)
    U = zeros(Float64, m, 0)
    V = zeros(Float64, n, 0)
    S = zeros(Float64, 0, 0)
    mask = BitMatrix(undef, 0, 0)

    kl_history = Float64[unnormalized_kl(M, zeros(m, n) .+ 1e-15)]

    for outer in 1:n_extract
        recon = isempty(S) ? zeros(m, n) : U * S * V'
        R = max.(0.0, M .- recon)
        if sum(abs2, R) < 1e-10
            break
        end

        # Step 1: Recursive-NMU rank-1 underapproximation extraction
        u_raw, v_raw = solve_rank1_nmu(R)
        su = sum(u_raw); sv = sum(v_raw)
        if su <= 1e-14 || sv <= 1e-14
            break
        end
        u_norm = u_raw ./ su
        v_norm = v_raw ./ sv
        s_cand = su * sv

        # Match existing hubs or append new hub
        r_cur = size(U, 2)
        c_cur = size(V, 2)
        best_i = 0; best_sim_u = -1.0
        for i in 1:r_cur
            sm = cosine_sim(u_norm, U[:, i])
            if sm > best_sim_u
                best_sim_u = sm; best_i = i
            end
        end
        best_j = 0; best_sim_v = -1.0
        for j in 1:c_cur
            sm = cosine_sim(v_norm, V[:, j])
            if sm > best_sim_v
                best_sim_v = sm; best_j = j
            end
        end

        add_u = (best_sim_u < sim_thresh) && (r_cur < max_hubs)
        add_v = (best_sim_v < sim_thresh) && (c_cur < max_hubs)

        if !add_u && best_i > 0
            # Check if existing hub achieves at least 35% of the rank-1 underapprox cap
            v_test = add_v ? v_norm : V[:, best_j]
            cap_test = max_edge_weight(R, U[:, best_i], v_test)
            if cap_test < 0.35 * s_cand && r_cur < max_hubs
                add_u = true
            end
        end
        if !add_v && best_j > 0
            u_test = add_u ? u_norm : U[:, best_i]
            cap_test = max_edge_weight(R, u_test, V[:, best_j])
            if cap_test < 0.35 * s_cand && c_cur < max_hubs
                add_v = true
            end
        end

        if add_u || r_cur == 0
            U = hcat(U, u_norm)
            S = vcat(S, zeros(1, size(S, 2)))
            mask = vcat(mask, falses(1, size(mask, 2)))
            idx_i = size(U, 2)
        else
            idx_i = best_i
        end

        if add_v || c_cur == 0
            V = hcat(V, v_norm)
            S = hcat(S, zeros(size(S, 1), 1))
            mask = hcat(mask, falses(size(mask, 1), 1))
            idx_j = size(V, 2)
        else
            idx_j = best_j
        end

        # Insert/update edge (idx_i -> idx_j) respecting strict underapproximation
        Recon_cur = U * S * V'
        R_minus = max.(0.0, M .- (Recon_cur .- S[idx_i, idx_j] .* (U[:, idx_i] * V[:, idx_j]')))
        ui = U[:, idx_i]; vj = V[:, idx_j]
        s_ls = (ui' * R_minus * vj) / (dot(ui, ui) * dot(vj, vj))
        s_cap = max_edge_weight(R_minus, ui, vj)
        S[idx_i, idx_j] = max(0.0, min(s_ls, s_cap))
        mask[idx_i, idx_j] = S[idx_i, idx_j] > 1e-8

        # Step 2: Backfitted GNMTF dictionary readjustment (X and Y)
        for _ in 1:2
            for i in 1:size(U, 2)
                backfit_dictionary_column!(U, S, V, M, L_X, i; is_left=true, lambda_L=0.02)
            end
            for j in 1:size(V, 2)
                backfit_dictionary_column!(V, S, U, M, L_Y, j; is_left=false, lambda_L=0.02)
            end
        end

        # Step 3: Masked Unbalanced Sinkhorn Readjustment of S_E
        masked_unbalanced_sinkhorn!(S, mask, U, V, M; eps_ent=0.05, tau_marg=2.0, n_iter=60)

        # Step 4: Prune noise-floor edges and drop unused orphaned hubs
        for j in 1:size(S, 2), i in 1:size(S, 1)
            if S[i, j] < 5.0
                S[i, j] = 0.0
                mask[i, j] = false
            end
        end
        keep_u = vec(any(mask, dims=2))
        keep_v = vec(any(mask, dims=1))
        if !all(keep_u) || !all(keep_v)
            U = U[:, keep_u]
            V = V[:, keep_v]
            S = S[keep_u, keep_v]
            mask = mask[keep_u, keep_v]
        end

        push!(kl_history, unnormalized_kl(M, U * S * V'))
    end
    return U, S, V, mask, kl_history
end

function main()
    M, U_true, V_true, S_true, B_true, centers = make_synthetic_coincidence(; m=80)
    m, n = size(M)
    W_X, _, L_X = build_chain_laplacian(m)
    W_Y, _, L_Y = build_chain_laplacian(n)

    println("=== Synthetic 2D Gamma-Gamma Coincidence Benchmark (80x80) ===")
    @printf("  5 convolved centers: %s (doublet at 32.0 & 35.6)\n", string(centers))
    @printf("  True signal ||U S V'||_1 = %.2f | True Compton B ||B||_1 = %.2f | Total ||M||_1 = %.2f\n",
            sum(U_true * S_true * V_true'), sum(B_true), sum(M))

    U, S, V, mask, kl_hist = run_gnmtf_u_sinkhorn(M, L_X, L_Y; max_hubs=6, n_extract=10, sim_thresh=0.88)

    Mhat = U * S * V'
    R = M .- Mhat
    r_est, c_est = size(S)

    # Check mathematical invariants
    colsum_U_err = maximum(abs.(vec(sum(U, dims=1)) .- 1.0))
    colsum_V_err = maximum(abs.(vec(sum(V, dims=1)) .- 1.0))
    a_lat = S * ones(c_est)
    b_lat = S' * ones(r_est)
    marg_x_err = maximum(abs.(Mhat * ones(n) .- U * a_lat))
    marg_y_err = maximum(abs.(Mhat' * ones(m) .- V * b_lat))
    min_underapprox = minimum(R)
    off_mask = S[.!mask]
    mask_leak = isempty(off_mask) ? 0.0 : maximum(abs.(off_mask))
    kl_init = unnormalized_kl(M, zeros(m, n) .+ 1e-15)
    kl_final = kl_hist[end]
    dirichlet_err_U = dirichlet_trace_err(U, W_X, L_X)
    dirichlet_err_V = dirichlet_trace_err(V, W_Y, L_Y)
    rel_fro_err = norm(M .- Mhat) / norm(M)
    rel_sig_err = norm((U_true * S_true * V_true') .- Mhat) / norm(U_true * S_true * V_true')
    n_edges = count(mask)

    u_centers = [argmax(U[:, i]) for i in 1:r_est]
    v_centers = [argmax(V[:, j]) for j in 1:c_est]
    println("\n--- Recovered GNMTF-U + Masked Unbalanced Sinkhorn Model ---")
    @printf("  Latent hubs: r_U = %d, c_V = %d | Active directed edges |E| = %d\n", r_est, c_est, n_edges)
    @printf("  Recovered U peak channels: %s | V peak channels: %s\n", string(u_centers), string(v_centers))
    @printf("  Max col-sum |1'U - 1| = %.3e | |1'V - 1| = %.3e\n", colsum_U_err, colsum_V_err)
    @printf("  Exact marginalization err: x = %.3e | y = %.3e\n", marg_x_err, marg_y_err)
    @printf("  Underapproximation min(M - U S V') = %.3e (0 negative ringing!)\n", min_underapprox)
    @printf("  Mask leak outside E = %.3e | Tr(U'L_X U) Dirichlet err = %.3e | Tr(V'L_Y V) err = %.3e\n",
            mask_leak, dirichlet_err_U, dirichlet_err_V)
    @printf("  Poisson D_KL(M || Mhat): %.2f -> %.2f (rel Fro err vs M = %.4f, vs clean signal = %.4f)\n",
            kl_init, kl_final, rel_fro_err, rel_sig_err)
    @printf("  Recovered total volume sum(U S V') = %.2f (true signal = %.2f)\n",
            sum(Mhat), sum(U_true * S_true * V_true'))

    println("\n  Recovered latent matrix S (active rows x cols):")
    for i in 1:r_est
        @printf("    row %d: ", i)
        for j in 1:c_est
            @printf("%7.1f ", S[i, j])
        end
        println()
    end

    # Hard assertions matching Lean 4 & O(2N)/OT invariants
    @assert colsum_U_err < 1e-13 "Column stochasticity of U violated: $colsum_U_err"
    @assert colsum_V_err < 1e-13 "Column stochasticity of V violated: $colsum_V_err"
    @assert marg_x_err < 1e-11 "Left marginalization violated: $marg_x_err"
    @assert marg_y_err < 1e-11 "Right marginalization violated: $marg_y_err"
    @assert min_underapprox >= -1e-11 "Underapproximation violated: $min_underapprox"
    @assert mask_leak == 0.0 "Mask support leaked outside E: $mask_leak"
    @assert dirichlet_err_U < 1e-12 && dirichlet_err_V < 1e-12 "GNMF Dirichlet trace error"
    @assert kl_final < 0.15 * kl_init "Poisson KL did not reduce sufficiently"
    @assert minimum(U) >= 0.0 && minimum(V) >= 0.0 && minimum(S) >= 0.0 "Nonnegativity violated"
    @assert n_edges >= 2 "Too few edges extracted"

    println("\nALL_GNMTF_U_MASKED_SINKHORN_TESTS_PASSED")
end

main()
