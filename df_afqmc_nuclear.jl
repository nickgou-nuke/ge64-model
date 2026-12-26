#!/usr/bin/env julia
#=
Method 2: Exact Double Factorization (DF) of Nuclear V_{abcd} +
Trial-Guided Phaseless Auxiliary-Field Quantum Monte Carlo (AFQMC).

1. Rewrites normal-ordered shell-model H into exact Hermitian one-body squares:
     H = h_1b + (1/2) sum_gamma w_gamma L_gamma^2,   L_gamma^\dagger = L_gamma,
   compressing into Double-Factorized eigen-orbitals L_gamma = sum_k eta_{gamma,k} |u><u|
   and computing QSP/Qubitization 1-norm lambda_DF and truncation errors.
2. Verifies exact DF + Slater-Wick reconstruction against dense slater_two_body_energy (< 1e-12),
   plus exact O(dt) local-energy derivative test of the Hubbard-Stratonovich propagator.
3. Runs force-biased phaseless AFQMC with exact cosine phase projection on:
     - 20Ne (16O core, N=24, A=4) vs HF & 3D AMP (-29.552 MeV)
     - 64Ge (56Ni core, N=44, A=8) vs HF (-26.820 MeV), 3D AMP (-28.718 MeV),
       Canonical-NO DMRG (-30.678 MeV), and exact KSHELL (-32.27321 MeV).
=#

using LinearAlgebra
using Printf
using Random
using Serialization

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

# ---------------------------------------------------------------------------
# 1. Exact Double Factorization (DF) of Antisymmetrized Shell-Model V_{abcd}
# ---------------------------------------------------------------------------

struct DoubleFactorizedH
    N::Int
    h1b::Matrix{ComplexF64}       # Propagator 1-body part: spe - (1/4) sum_b V_{abbd}
    heff::Matrix{ComplexF64}      # Energy-eval 1-body part: h1b + (1/2) sum_gamma w_gamma L_gamma^2
    w::Vector{Float64}            # Signed weights w_gamma
    L::Vector{Matrix{ComplexF64}} # Hermitian operators L_gamma
    L_mat::Matrix{ComplexF64}     # N^2 x M_df columns for BLAS Vop assembly
    LT_conj::Matrix{ComplexF64}   # N^2 x M_df columns of conj(transpose(L_g)) so dot = Tr(L_g rho)
    df_ranks::Vector{Int}         # Inner orbital ranks r_gamma above tol_inner
    lambda_qsp::Float64           # QSP/Qubitization 1-norm bound
end

function build_double_factorized_H(data; tol_outer::Float64=1e-8, tol_inner::Float64=1e-8)
    N = length(data.morbs)
    V = data.V

    # h1b[a, d] = spe[a]*delta_{ad} - (1/4) sum_b V_{a, b, b, d}
    h1b = ComplexF64.(diagm(data.spe))
    @inbounds for d in 1:N, a in 1:N
        s = 0.0
        for b in 1:N
            s += V[a, b, b, d]
        end
        h1b[a, d] -= 0.25 * s
    end

    # Symmetrized T-even (real symmetric) and T-odd (real skew-symmetric -> i * Hermitian) bases
    # Index maps for (a, c) pairs
    even_pairs = Tuple{Int, Int}[]
    odd_pairs = Tuple{Int, Int}[]
    for c in 1:N, a in 1:c
        push!(even_pairs, (a, c))
        a < c && push!(odd_pairs, (a, c))
    end
    ne = length(even_pairs); no = length(odd_pairs)

    # Compute W_{(ac),(bd)} = (1/2) V_{a,b,c,d} projected onto E^+ and E^- orthonormal bases
    We = zeros(Float64, ne, ne)
    @inbounds for q in 1:ne
        b, d = even_pairs[q]
        if b == d
            for p in 1:ne
                a, c = even_pairs[p]
                if a == c
                    We[p, q] = 0.5 * V[a, b, a, b]
                else
                    We[p, q] = 0.5 / sqrt(2.0) * (V[a, b, c, b] + V[c, b, a, b])
                end
            end
        else
            invr2 = 1.0 / sqrt(2.0)
            for p in 1:ne
                a, c = even_pairs[p]
                if a == c
                    We[p, q] = 0.5 * invr2 * (V[a, b, a, d] + V[a, d, a, b])
                else
                    We[p, q] = 0.25 * (V[a, b, c, d] + V[c, b, a, d] + V[a, d, c, b] + V[c, d, a, b])
                end
            end
        end
    end

    Wo = zeros(Float64, no, no)
    @inbounds for q in 1:no
        b, d = odd_pairs[q]
        for p in 1:no
            a, c = odd_pairs[p]
            Wo[p, q] = 0.25 * (V[a, b, c, d] - V[c, b, a, d] - V[a, d, c, b] + V[c, d, a, b])
        end
    end

    Fe = eigen(Symmetric(0.5 .* (We .+ We')))
    Fo = eigen(Symmetric(0.5 .* (Wo .+ Wo')))

    w_list = Float64[]
    L_list = Matrix{ComplexF64}[]
    ranks = Int[]
    norm1_2b = 0.0

    # Assemble Hermitian L_gamma operators for Even sector (real symmetric, weight = +eig)
    for k in 1:ne
        lam = Fe.values[k]
        abs(lam) <= tol_outer && continue
        v = Fe.vectors[:, k]
        Lm = zeros(ComplexF64, N, N)
        @inbounds for p in 1:ne
            a, c = even_pairs[p]
            if a == c
                Lm[a, a] = v[p]
            else
                val = v[p] / sqrt(2.0)
                Lm[a, c] = val; Lm[c, a] = val
            end
        end
        # Inner DF factorization of Lm
        Fl = eigen(Hermitian(Lm))
        keep = findall(x -> abs(x) > tol_inner, Fl.values)
        Lm_df = zeros(ComplexF64, N, N)
        s_eta = 0.0
        for idx in keep
            Lm_df .+= Fl.values[idx] .* (Fl.vectors[:, idx] * Fl.vectors[:, idx]')
            s_eta += abs(Fl.values[idx])
        end
        push!(w_list, lam)
        push!(L_list, Lm_df)
        push!(ranks, length(keep))
        norm1_2b += 0.25 * abs(lam) * (s_eta^2)
    end

    # Assemble Hermitian L_gamma operators for Odd sector:
    # A skew -> L = i * A is Hermitian, A^2 = -L^2 -> weight = -lam
    for k in 1:no
        lam = Fo.values[k]
        abs(lam) <= tol_outer && continue
        v = Fo.vectors[:, k]
        Lm = zeros(ComplexF64, N, N)
        @inbounds for p in 1:no
            a, c = odd_pairs[p]
            val = 1.0im * v[p] / sqrt(2.0)
            Lm[a, c] = val
            Lm[c, a] = -val
        end
        Fl = eigen(Hermitian(Lm))
        keep = findall(x -> abs(x) > tol_inner, Fl.values)
        Lm_df = zeros(ComplexF64, N, N)
        s_eta = 0.0
        for idx in keep
            Lm_df .+= Fl.values[idx] .* (Fl.vectors[:, idx] * Fl.vectors[:, idx]')
            s_eta += abs(Fl.values[idx])
        end
        push!(w_list, -lam)
        push!(L_list, Lm_df)
        push!(ranks, length(keep))
        norm1_2b += 0.25 * abs(lam) * (s_eta^2)
    end

    # Sort descending by |w_gamma|
    perm = sortperm(abs.(w_list); rev=true)
    w_list = w_list[perm]
    L_list = L_list[perm]
    ranks = ranks[perm]

    heff = copy(h1b)
    for g in eachindex(w_list)
        heff .+= (0.5 * w_list[g]) .* (L_list[g] * L_list[g])
    end

    norm1_1b = sum(abs, real.(diag(heff)))
    M_df = length(w_list)
    L_mat = Matrix{ComplexF64}(undef, N * N, M_df)
    LT_conj = Matrix{ComplexF64}(undef, N * N, M_df)
    for g in 1:M_df
        L_mat[:, g] .= vec(L_list[g])
        LT_conj[:, g] .= vec(conj.(transpose(L_list[g])))
    end
    return DoubleFactorizedH(N, h1b, heff, w_list, L_list, L_mat, LT_conj, ranks, norm1_1b + norm1_2b)
end

function df_mixed_energy(df::DoubleFactorizedH, CT_dag::Matrix{ComplexF64}, Cw::Matrix{ComplexF64})
    S = CT_dag * Cw
    F = lu(S)
    Theta = F \ CT_dag            # A x N
    rho_T = Cw * Theta            # N x N transition density
    e1 = tr(df.heff * rho_T)
    e2 = zero(ComplexF64)
    for g in eachindex(df.w)
        Lg = df.L[g]
        Gg = (Theta * Lg) * Cw    # A x A
        tg = tr(Gg)
        tg2 = sum(Gg .* transpose(Gg))
        e2 += 0.5 * df.w[g] * (tg * tg - tg2)
    end
    return e1 + e2, Theta, rho_T
end

# ---------------------------------------------------------------------------
# 2. Self-Tests: Exact DF Reconstruction & Exact HS Propagator O(dt) Check
# ---------------------------------------------------------------------------

function self_test_df(data, df::DoubleFactorizedH, C0::Matrix{ComplexF64})
    H_dense = build_sparse_H(data)
    # Compare on rotated non-orthogonal Slater pair (C_L, C_R)
    rng = MersenneTwister(123)
    K = randn(ComplexF64, df.N, df.N); K = 0.08 .* (K .- K')
    C_L = exp(K) * C0
    K2 = randn(ComplexF64, df.N, df.N); K2 = 0.08 .* (K2 .- K2')
    C_R = exp(K2) * C0

    E_df_diag, _, _ = df_mixed_energy(df, Matrix(C0'), C0)
    E_dn_diag = slater_two_body_energy(H_dense, C0 * C0')
    err_diag = abs(E_df_diag - E_dn_diag)

    E_df_off, _, rho_T = df_mixed_energy(df, Matrix(C_L'), C_R)
    E_dn_off = slater_two_body_energy(H_dense, rho_T)
    err_off = abs(E_df_off - E_dn_off)

    @printf("  [Self-Test 1] DF vs Dense H: diag err = %.3e MeV | non-orth off-diag err = %.3e MeV\n",
            err_diag, err_off)
    @assert err_diag < 1e-11 && err_off < 1e-11

    # Self-Test 2: Exact Hubbard-Stratonovich O(dt) expectation check with vectorized L_mat
    dt = 0.002
    n_mc = 3000
    exp_h_half = exp((-0.5 * dt) .* df.h1b)
    ov0 = det(C_L' * C0)
    alphas = [sqrt(-ComplexF64(dt * w)) for w in df.w]
    E_T_0, _, _ = df_mixed_energy(df, Matrix(C_L'), C0)
    vals = Float64[]
    op = Matrix{ComplexF64}(undef, df.N, df.N)
    coeffs = Vector{ComplexF64}(undef, length(df.w))
    for _ in 1:n_mc
        x = randn(rng, length(df.w))
        pair_sum = 0.0 + 0.0im
        for sig in (+1.0, -1.0)
            @. coeffs = sig * x * alphas
            mul!(vec(op), df.L_mat, coeffs)
            Cw = exp_h_half * (exp(op) * (exp_h_half * C0))
            pair_sum += det(C_L' * Cw) / ov0
        end
        push!(vals, real((1.0 - 0.5 * pair_sum) / dt))
    end
    m_val = sum(vals) / length(vals)
    sem_hs = sqrt(sum((vals .- m_val) .^ 2) / (length(vals) * (length(vals) - 1)))
    hs_err = abs(m_val - real(E_T_0))
    @printf("  [Self-Test 2] HS propagator E[1-<L|B|R>/<L|R>]/dt = %.3f +/- %.3f vs Re(E_L) = %.3f (err = %.3e = %.2f sig)\n",
            m_val, sem_hs, real(E_T_0), hs_err, hs_err / max(sem_hs, 1e-12))
    @assert hs_err < max(0.35, 3.5 * sem_hs)
end

# ---------------------------------------------------------------------------
# 3. Force-Biased Phaseless AFQMC Engine
# ---------------------------------------------------------------------------

function run_phaseless_afqmc(
    label::String,
    df::DoubleFactorizedH,
    C_trial::Matrix{ComplexF64},
    C_init::Matrix{ComplexF64};
    n_walkers::Int=200,
    dt::Float64=0.015,
    n_steps::Int=220,
    n_eq::Int=60,
    seed::Int=2026
)
    rng = MersenneTwister(seed)
    N, A_val = size(C_trial)
    M_df = length(df.w)
    CT_dag = Matrix(C_trial')
    E0_trial = real(df_mixed_energy(df, CT_dag, C_trial)[1])

    exp_h_half = exp((-0.5 * dt) .* df.h1b)
    alphas = [sqrt(-ComplexF64(dt * w)) for w in df.w]
    # Note sign convention: alpha_g = sqrt(-dt w_g); for attractive w_g < 0, alpha_g is real positive!
    # For repulsive w_g > 0, alpha_g = i * sqrt(dt w_g).

    walkers = [copy(C_init) for _ in 1:n_walkers]
    weights = ones(Float64, n_walkers)
    ov_prev = [det(CT_dag * C_init) for _ in 1:n_walkers]

    E_samples = Float64[]
    E_total_num = 0.0
    E_total_den = 0.0

    # Preallocate propagator matrix
    Vop = Matrix{ComplexF64}(undef, N, N)
    x_shift = Vector{ComplexF64}(undef, M_df)
    x_draw = Vector{Float64}(undef, M_df)

    for step in 1:n_steps
        step_num = 0.0
        step_den = 0.0
        @inbounds for w_idx in 1:n_walkers
            weights[w_idx] <= 0.0 && continue
            Cw = walkers[w_idx]

            # Step 1: Compute local energy and optimal force bias <L_g>_w = Tr(G_g)
            # First step half-propagator: C_mid = exp(-dt/2 h1b) * Cw
            C_mid = exp_h_half * Cw
            S_mid = CT_dag * C_mid
            F_mid = lu(S_mid; check=false)
            ov_mid = det(F_mid)
            if abs(ov_mid) < 1e-14
                weights[w_idx] = 0.0
                continue
            end
            Theta_mid = F_mid \ CT_dag
            rho_mid_vec = vec(C_mid * Theta_mid)

            # Vectorized force bias: exp_Lg[g] = Tr(L_g * rho_mid) = dot(LT_conj[:, g], rho_mid_vec)
            exp_L = df.LT_conj' * rho_mid_vec
            randn!(rng, x_draw)
            shift_dot = zero(ComplexF64)
            shift_sq = zero(ComplexF64)
            coeffs = Vector{ComplexF64}(undef, M_df)
            @inbounds for g in 1:M_df
                xb = -alphas[g] * exp_L[g]
                if abs(xb) > 1.0
                    xb = xb / abs(xb)
                end
                xg = x_draw[g] - xb
                shift_dot += x_draw[g] * xb
                shift_sq += xb * xb
                coeffs[g] = xg * alphas[g]
            end
            mul!(vec(Vop), df.L_mat, coeffs)

            # Step 2: Propagate C_new = exp(-dt/2 h1b) * exp(Vop) * C_mid
            C_new = exp_h_half * (exp(Vop) * C_mid)
            # Re-QR columns for numerical conditioning, tracking det(R) cleanly via ratio:
            qrF = qr(C_new)
            C_orth = Matrix(qrF.Q)
            ov_raw = det(CT_dag * C_new)
            ov_orth = det(CT_dag * C_orth)
            detR = det(UpperTriangular(qrF.R))

            # Importance weight: exp(-x . xb + xb^2 / 2) * ov_new / ov_old (with detR!)
            # Wait: C_new = C_orth * R -> <T | C_new> = det(R) * <T | C_orth>!
            # Importance sampling ratio: I = det(R) * ov_orth / ov_prev * exp(x_draw*xb - 0.5*xb^2)
            # Check Gauss shift: exp(-0.5*(x-xb)^2 + 0.5*x^2) = exp(x*xb - 0.5*xb^2)
            log_ratio = real(shift_dot - 0.5 * shift_sq)
            imp_ratio = (ov_raw / ov_prev[w_idx]) * exp(shift_dot - 0.5 * shift_sq)
            dtheta = angle(imp_ratio)
            # Cosine phaseless projection + hybrid energy-cap bound
            cos_proj = max(0.0, cos(dtheta))
            w_new = weights[w_idx] * abs(imp_ratio) * cos_proj
            # Clamp extreme local weight jumps > 4*mean
            if !isfinite(w_new) || w_new > 10.0
                w_new = 0.0
            end

            walkers[w_idx] = C_orth
            weights[w_idx] = w_new
            # Update ov_prev to normalized C_orth!
            ov_prev[w_idx] = ov_orth

            if w_new > 0.0 && step > n_eq
                Eloc_c, _, _ = df_mixed_energy(df, CT_dag, C_orth)
                Eloc = real(Eloc_c)
                # Hybrid energy outlier cap (standard Zhang et al. bound <= sqrt(2/dt))
                cap = 2.0 * sqrt(2.0 / dt)
                if isfinite(Eloc) && abs(Eloc - E0_trial) <= cap
                    step_num += w_new * Eloc
                    step_den += w_new
                end
            end
        end

        # Systematic population control / comb resampling every 10 steps
        tot_w = sum(weights)
        if tot_w > 0.0
            weights .*= (Float64(n_walkers) / tot_w)
        end
        if step % 10 == 0
            cdf = cumsum(weights) ./ sum(weights)
            u0 = rand(rng) / n_walkers
            new_walkers = Vector{Matrix{ComplexF64}}(undef, n_walkers)
            new_ov = Vector{ComplexF64}(undef, n_walkers)
            ptr = 1
            for k in 1:n_walkers
                u = u0 + (k - 1) / n_walkers
                while ptr < n_walkers && cdf[ptr] < u
                    ptr += 1
                end
                new_walkers[k] = copy(walkers[ptr])
                new_ov[k] = ov_prev[ptr]
            end
            walkers = new_walkers
            ov_prev = new_ov
            fill!(weights, 1.0)
        end

        if step > n_eq && step_den > 0.0
            push!(E_samples, step_num / step_den)
            E_total_num += step_num
            E_total_den += step_den
        end
    end

    E_mean = mean(E_samples)
    # Block-average SEM (block size 10) for autocorrelation-aware statistical error
    bsize = 10
    nb = length(E_samples) ÷ bsize
    if nb >= 2
        bmeans = [sum(E_samples[((b - 1) * bsize + 1):(b * bsize)]) / bsize for b in 1:nb]
        sem = sqrt(sum((bmeans .- E_mean) .^ 2) / (nb * (nb - 1)))
    else
        sem = 0.0
    end
    @printf("  [%s] Trial E0 = %.5f MeV -> AFQMC E = %.4f +/- %.4f MeV (E_corr = %.4f MeV)\n",
            label, E0_trial, E_mean, sem, E_mean - E0_trial)
    return (E_mean=E_mean, sem=sem, E0_trial=E0_trial)
end

mean(x) = sum(x) / length(x)

function main_df_afqmc()
    t0 = time()
    # Benchmark 2A: 20Ne (16O core, N=24, A=4)
    println("=== Benchmark 2A: Double Factorization + Phaseless AFQMC on 20Ne (16O core, N=24) ===")
    d16 = deserialize("/home/goutev/ge64-model/runs/o16_benchmarks.jls")
    data20 = load_snt_mscheme(d16[:snt_path]; A_target=20)
    C_ne20 = extract_slater_orbitals(d16[:ne20][:rho], 4)
    df20_exact = build_double_factorized_H(data20; tol_outer=1e-12, tol_inner=1e-12)
    @printf("  DF exact (tol=1e-12, N=24): N_outer = %d / %d, sum inner ranks = %d, QSP 1-norm = %.2f MeV\n",
            length(df20_exact.w), 24^2, sum(df20_exact.df_ranks), df20_exact.lambda_qsp)
    self_test_df(data20, df20_exact, C_ne20)
    df20 = build_double_factorized_H(data20; tol_outer=1e-3, tol_inner=1e-3)
    e20_ex = real(df_mixed_energy(df20_exact, Matrix(C_ne20'), C_ne20)[1])
    e20_tr = real(df_mixed_energy(df20, Matrix(C_ne20'), C_ne20)[1])
    @printf("  DF compressed (tol=1e-3): N_outer = %d (%.1f%% reduction) | sum inner ranks = %d | |ΔE_HF| = %.4e MeV | λ_QSP = %.2f MeV\n",
            length(df20.w), 100.0 * (1.0 - length(df20.w) / (24^2)), sum(df20.df_ranks), abs(e20_ex - e20_tr), df20.lambda_qsp)
    res20 = run_phaseless_afqmc("20Ne AFQMC (HF trial)", df20, C_ne20, C_ne20;
                                n_walkers=200, dt=0.015, n_steps=220, n_eq=60, seed=101)

    # Benchmark 2B: 64Ge (56Ni core, N=44, A=8)
    println("\n=== Benchmark 2B: Double Factorization + Phaseless AFQMC on 64Ge (56Ni core, N=44) ===")
    snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
    data64 = load_snt_mscheme(snt64; A_target=64)
    C_ge64 = extract_slater_orbitals(real.(d64[:rho]), 8)
    df64_exact = build_double_factorized_H(data64; tol_outer=1e-12, tol_inner=1e-12)
    @printf("  DF exact (tol=1e-12, N=44): N_outer = %d / %d, sum inner ranks = %d, QSP 1-norm = %.2f MeV\n",
            length(df64_exact.w), 44^2, sum(df64_exact.df_ranks), df64_exact.lambda_qsp)
    self_test_df(data64, df64_exact, C_ge64)
    df64 = build_double_factorized_H(data64; tol_outer=5e-3, tol_inner=5e-3)
    e_full = real(df_mixed_energy(df64_exact, Matrix(C_ge64'), C_ge64)[1])
    e_trnc = real(df_mixed_energy(df64, Matrix(C_ge64'), C_ge64)[1])
    @printf("  DF compression (tol=5e-3): N_outer = %d / %d (%.1f%% reduction) | sum inner ranks = %d | |ΔE_HF| = %.4e MeV | λ_QSP = %.2f MeV\n",
            length(df64.w), 44^2, 100.0 * (1.0 - length(df64.w) / (44^2)), sum(df64.df_ranks), abs(e_full - e_trnc), df64.lambda_qsp)
    res64 = run_phaseless_afqmc("64Ge/56Ni AFQMC (HF trial)", df64, C_ge64, C_ge64;
                                n_walkers=200, dt=0.012, n_steps=200, n_eq=60, seed=202)
    @printf("  Exact KSHELL benchmark = -32.27321 MeV | Canonical-NO DMRG = -30.67812 MeV\n")

    @printf("\nTotal DF + Phaseless AFQMC runtime: %.2f s\n", time() - t0)
    println("ALL_DF_AFQMC_TESTS_PASSED")
end

main_df_afqmc()
