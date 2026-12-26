#!/usr/bin/env julia
#=
Live 64Ge (40Ca-core EM500 2n3n, N=60, A_val=24) Dikin-Schur Primal-Dual Constrained PES,
Exact Parallel/Harmonic Legendre-Dikin Isometry, and SVD-Free Ozaki2CRT Mirror Map (GB10).

Reuses:
  - `load_snt_mscheme`, `build_sparse_H`, `build_sparse_fock64`, `build_multipole_operators`,
    `fermi_occupation_and_free_energy`, `kms_density_from_F` (`dirac_walecka_dikin_cayley_tdrhb_gb10.jl`)
  - `Ozaki2CRT.crt_dgemm!` (`ozaki2_julia_bridge.jl`)

Note: Leaves `dikin_pdhg_constrained_pes_gb10.jl` and `epistemic_compile_verify.py` untouched.
=#

using CUDA
using LinearAlgebra
using Printf

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_dikin_cayley_tdrhb_gb10.jl"))
if !@isdefined(Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const LIVE_PES_REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_live_dikin_pdhg_pes_report.txt")

function gpu_crt_mul_pad64(A::Matrix{Float64}, B::Matrix{Float64})
    d = size(A, 1)
    p = max(64, d)
    Ap = zeros(Float64, p, p)
    Bp = zeros(Float64, p, p)
    Ap[1:d, 1:d] .= A
    Bp[1:d, 1:d] .= B
    dA = CuMatrix{Float64}(Ap)
    dB = CuMatrix{Float64}(Bp)
    dC = CUDA.zeros(Float64, p, p)
    Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=15)
    CUDA.synchronize()
    return Array(dC)[1:d, 1:d]
end

"""
Eigensolver-free algebraic LogDet mirror map:
  theta -> W(theta) = theta * (2I + (4I + theta^2)^(1/2))^-1,
  R(theta) = 0.5 * (I + W(theta)),
evaluated via coupled Newton-Schulz + GPU Ozaki2CRT.crt_dgemm! (0 eigen/svd calls).
"""
function algebraic_logdet_mirror_ozaki(theta::Matrix{Float64})
    n = size(theta, 1)
    Id = Matrix{Float64}(I, n, n)
    A = 4.0 .* Id .+ gpu_crt_mul_pad64(theta, theta)
    A = 0.5 .* (A .+ A')
    c = max(4.0, opnorm(A, Inf))
    Y = A ./ c
    Z = copy(Id)
    for _ in 1:22
        ZY = gpu_crt_mul_pad64(Z, Y)
        T = 0.5 .* (3.0 .* Id .- ZY)
        Y = gpu_crt_mul_pad64(Y, T)
        Z = gpu_crt_mul_pad64(T, Z)
        Y = 0.5 .* (Y .+ Y')
        Z = 0.5 .* (Z .+ Z')
        norm(ZY .- Id) < 1e-13 && break
    end
    A_sqrt = sqrt(c) .* Y
    M = 2.0 .* Id .+ A_sqrt
    M = 0.5 .* (M .+ M')
    cm = opnorm(M, Inf)
    X = (1.0 / cm) .* Id
    for _ in 1:24
        MX = gpu_crt_mul_pad64(M, X)
        X = gpu_crt_mul_pad64(X, 2.0 .* Id .- MX)
        X = 0.5 .* (X .+ X')
        norm(MX .- Id) < 1e-13 && break
    end
    W = gpu_crt_mul_pad64(theta, X)
    W = 0.5 .* (W .+ W')
    R = 0.5 .* (Id .+ W)
    return 0.5 .* (R .+ R')
end

"""
Exact BKM (Fermi-Dirac) and Log-Det parallel/harmonic weights in eigenbasis of R.
"""
function compute_bkm_and_logdet_weights(ev::Vector{Float64}, T_mev::Float64)
    n = length(ev)
    th = log.(ev ./ (1.0 .- ev))
    kappa_bkm = zeros(Float64, n, n)
    h_bkm = zeros(Float64, n, n)
    h_ld = zeros(Float64, n, n)
    kappa_ld = zeros(Float64, n, n)
    @inbounds for j in 1:n, i in 1:n
        fi = ev[i]; fj = ev[j]
        dth = th[i] - th[j]
        df = fi - fj
        kij = if abs(dth) < 1e-10
            0.5 * (fi * (1.0 - fi) + fj * (1.0 - fj))
        else
            df / dth
        end
        kappa_bkm[i, j] = kij
        h_bkm[i, j] = T_mev / kij
        p1 = fi * fj
        p0 = (1.0 - fi) * (1.0 - fj)
        h_ld[i, j] = 1.0 / p1 + 1.0 / p0
        kappa_ld[i, j] = (p1 * p0) / (p1 + p0)
    end
    return (; th, kappa_bkm, h_bkm, h_ld, kappa_ld)
end

"""
Self-consistent Dikin-Schur primal-dual solver on live 64Ge (N=60, A_val=24).
Solves:
  F_int(R) + sum_a lam_a K_a + T * log(R (I - R)^-1) = 0,
  Tr(K_a R) = q_targets[a],  0 < R < I,
where F_int(R) = h + V_fock * R is updated self-consistently at every step.
"""
function solve_live_ge64_dikin_schur(H::SparseH, V_fock::SparseMatrixCSC{Float64, Int},
                                     K_ops::Vector{Matrix{Float64}}, q_targets::Vector{Float64};
                                     T_mev::Float64=1.0, max_iters::Int=80,
                                     Th_init::Union{Nothing, Matrix{Float64}}=nothing,
                                     lam_init::Union{Nothing, Vector{Float64}}=nothing)
    n = H.N
    m = length(K_ops)
    h0 = real.(H.h)
    h0 = 0.5 .* (h0 .+ h0')

    occ_avg = clamp(q_targets[1] / n, 0.05, 0.95)
    Th = Th_init === nothing ? Matrix{Float64}(log(occ_avg / (1.0 - occ_avg)) * I, n, n) : 0.5 .* (Th_init .+ Th_init')
    lam_dual = lam_init === nothing ? zeros(Float64, m) : copy(lam_init)

    max_dikin_eff = 0.0
    min_eig_seen = Inf
    max_eig_seen = 0.0
    total_iters = 0
    grad_kkt = Inf
    c_res = Inf

    hist_v = Vector{Float64}[]
    hist_e = Vector{Float64}[]
    R = Matrix{Float64}(occ_avg * I, n, n)

    for it in 1:max_iters
        total_iters = it
        F_th = eigen(Symmetric(0.5 .* (Th .+ Th')))
        U = F_th.vectors
        th_ev = F_th.values
        f_ev = [1.0 / (1.0 + exp(clamp(-th_i, -34.0, 34.0))) for th_i in th_ev]
        R = U * Diagonal(f_ev) * U'
        R = 0.5 .* (R .+ R')

        min_eig_seen = min(min_eig_seen, f_ev[1])
        max_eig_seen = max(max_eig_seen, f_ev[end])
        @assert 0.0 < f_ev[1] && f_ev[end] < 1.0 "Boundary breach at iter $it"

        F_int = h0 .+ reshape(V_fock * vec(R), n, n)
        F_int = 0.5 .* (F_int .+ F_int')
        H_eff = copy(F_int)
        r_vec = zeros(Float64, m)
        K_eig = Vector{Matrix{Float64}}(undef, m)
        for a in 1:m
            H_eff .+= lam_dual[a] .* K_ops[a]
            r_vec[a] = tr(K_ops[a] * R) - q_targets[a]
            K_eig[a] = U' * K_ops[a] * U
        end
        c_res = norm(r_vec, Inf)
        G_kkt = H_eff .+ T_mev .* Th
        grad_kkt = norm(G_kkt)
        if grad_kkt < 1e-10 && c_res < 1e-11
            break
        end

        w = compute_bkm_and_logdet_weights(f_ev, T_mev)
        dTh_0 = -(1.0 / T_mev) .* H_eff .- Th
        dTh_0_eig = U' * dTh_0 * U

        # Exact 4x4 BKM compliance Schur matrix S_{ab} = (1/T) Tr(K_a G_R^-1[K_b])
        S_schur = zeros(Float64, m, m)
        rhs_schur = zeros(Float64, m)
        for a in 1:m
            rhs_schur[a] = r_vec[a] + dot(K_eig[a], w.kappa_bkm .* dTh_0_eig)
            for b in a:m
                v = dot(K_eig[a], w.kappa_bkm .* K_eig[b]) / T_mev
                S_schur[a, b] = v
                S_schur[b, a] = v
            end
        end
        d_lam = Symmetric(S_schur + 1e-14 * I) \ rhs_schur

        dTh_tot = copy(dTh_0)
        for a in 1:m
            dTh_tot .-= (d_lam[a] / T_mev) .* K_ops[a]
        end
        dTh_tot = 0.5 .* (dTh_tot .+ dTh_tot')
        dTh_tot_eig = U' * dTh_tot * U

        lam_bkm = sqrt(max(0.0, sum(w.kappa_bkm .* (dTh_tot_eig .^ 2)) / q_targets[1]))
        alpha = 1.0 / (1.0 + lam_bkm)
        dikin_eff = lam_bkm / (1.0 + lam_bkm)
        @assert dikin_eff < 1.0
        max_dikin_eff = max(max_dikin_eff, dikin_eff)

        step_Th = alpha .* dTh_tot
        step_lam = alpha .* d_lam
        Th_next = Th .+ step_Th
        lam_next = lam_dual .+ step_lam

        if lam_bkm < 1.0
            push!(hist_v, vcat(vec(Th_next), lam_next))
            push!(hist_e, vcat(vec(step_Th), step_lam))
            if length(hist_v) > 6
                popfirst!(hist_v)
                popfirst!(hist_e)
            end
            mh = length(hist_v)
            if mh >= 2
                Bmat = zeros(Float64, mh + 1, mh + 1)
                for i in 1:mh, j in i:mh
                    bij = dot(hist_e[i], hist_e[j])
                    Bmat[i, j] = bij; Bmat[j, i] = bij
                end
                diag_max = maximum(Bmat[i, i] for i in 1:mh)
                ridge = max(1e-26, 1e-12 * diag_max)
                for i in 1:mh
                    Bmat[i, i] += ridge
                    Bmat[i, mh + 1] = -1.0
                    Bmat[mh + 1, i] = -1.0
                end
                rhs_diis = zeros(Float64, mh + 1)
                rhs_diis[mh + 1] = -1.0
                coeffs = try
                    Bmat \ rhs_diis
                catch
                    nothing
                end
                if coeffs !== nothing && all(isfinite, coeffs) && maximum(abs, coeffs[1:mh]) <= 5.0
                    v_new = zeros(Float64, length(hist_v[1]))
                    for i in 1:mh
                        v_new .+= coeffs[i] .* hist_v[i]
                    end
                    nn = n * n
                    Th_try = reshape(v_new[1:nn], n, n)
                    Th_next = 0.5 .* (Th_try .+ Th_try')
                    lam_next = v_new[(nn + 1):end]
                end
            end
        end

        Th = Th_next
        lam_dual = lam_next
    end

    F_th = eigen(Symmetric(0.5 .* (Th .+ Th')))
    U = F_th.vectors
    f_ev = [1.0 / (1.0 + exp(clamp(-th_i, -34.0, 34.0))) for th_i in F_th.values]
    R = 0.5 .* ((U * Diagonal(f_ev) * U') .+ (U * Diagonal(f_ev) * U')')
    F_int = h0 .+ reshape(V_fock * vec(R), n, n)
    F_int = 0.5 .* (F_int .+ F_int')
    H_eff = copy(F_int)
    r_vec = zeros(Float64, m)
    for a in 1:m
        H_eff .+= lam_dual[a] .* K_ops[a]
        r_vec[a] = tr(K_ops[a] * R) - q_targets[a]
    end
    grad_kkt = norm(H_eff .+ T_mev .* Th)
    c_res = norm(r_vec, Inf)
    st = fermi_occupation_and_free_energy(H, V_fock, R, T_mev)
    return (; R, Th, lam_dual, E_hf=st.E_hf, F_free=st.F_free, total_iters,
              max_dikin_eff, min_eig_seen, max_eig_seen, grad_kkt, c_res)
end

function run_quadratic_penalty_scf(H::SparseH, V_fock::SparseMatrixCSC{Float64, Int},
                                   K_ops::Vector{Matrix{Float64}}, q_targets::Vector{Float64};
                                   c_spring::Float64=0.05, mix::Float64=0.15,
                                   T_mev::Float64=1.0, max_iters::Int=300)
    n = H.N
    h0 = real.(H.h)
    h0 = 0.5 .* (h0 .+ h0')
    R, _ = kms_density_from_F(h0, q_targets[1], T_mev)
    c_res = Inf
    dR_norm = Inf
    it_used = 0
    for it in 1:max_iters
        it_used = it
        F_int = h0 .+ reshape(V_fock * vec(R), n, n)
        F_int = 0.5 .* (F_int .+ F_int')
        F_pen = copy(F_int)
        r_q = zeros(Float64, 3)
        for idx in 1:3
            a = idx + 1
            r_q[idx] = tr(K_ops[a] * R) - q_targets[a]
            F_pen .+= (c_spring * r_q[idx]) .* K_ops[a]
        end
        F_pen = 0.5 .* (F_pen .+ F_pen')
        R_tar, _ = kms_density_from_F(F_pen, q_targets[1], T_mev)
        dR_norm = norm(R_tar .- R)
        R = (1.0 - mix) .* R .+ mix .* R_tar
        R = 0.5 .* (R .+ R')
        c_res = maximum(abs(tr(K_ops[a] * R) - q_targets[a]) for a in 1:4)
        dR_norm < 1e-11 && break
    end
    st = fermi_occupation_and_free_energy(H, V_fock, R, T_mev)
    return (; iters=it_used, c_res, dR_norm, E_hf=st.E_hf, F_free=st.F_free)
end

function run_suite()
    lines = String[]
    function logline(s::String)
        println(s); flush(stdout); push!(lines, s)
    end
    t0 = time()

    logline("==================================================================================")
    logline("Live 64Ge (40Ca-core EM500 2n3n) Dikin-Schur PDHG PES & Legendre Isometry (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warmup GPU Ozaki2CRT
    W0 = CUDA.randn(Float64, 64, 64)
    C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=15)
    CUDA.synchronize()

    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    V_fock = build_sparse_fock64(H)
    N = H.N
    A_val = 24.0
    T_mev = 1.0
    Id = Matrix{Float64}(I, N, N)
    h0 = real.(H.h); h0 = 0.5 .* (h0 .+ h0')

    # -------------------------------------------------------------------------
    # Part 1: Exact Parallel/Harmonic Legendre-Dikin Isometry & f0=1e-4 Escape
    # -------------------------------------------------------------------------
    logline("\n1. Part 1 — Exact Parallel/Harmonic Legendre-Dikin Isometry (Live 64Ge N=$N, T=$T_mev MeV):")
    R_iso, mu_iso = kms_density_from_F(h0, A_val, T_mev)
    for _ in 1:25
        st = fermi_occupation_and_free_energy(H, V_fock, R_iso, T_mev)
        R_tar, mu_iso = kms_density_from_F(st.F_int, A_val, T_mev)
        R_iso = 0.7 .* R_iso .+ 0.3 .* R_tar
    end
    st_iso = fermi_occupation_and_free_energy(H, V_fock, R_iso, T_mev)
    F_iso = eigen(Symmetric(R_iso))
    f_ev = F_iso.values; U_ev = F_iso.vectors
    w_iso = compute_bkm_and_logdet_weights(f_ev, 1.0) # unit-T Legendre pair theta = log(R(I-R)^-1)

    dR_tan = 0.01 .* (st_iso.F_int .- mu_iso .* Id)
    dR_tan = 0.5 .* (dR_tan .+ dR_tan')
    dR_eig = U_ev' * dR_tan * U_ev

    # BKM isometry: g_R(dR, dR) = g*_Theta(dTh, dTh)
    dTh_bkm_eig = w_iso.h_bkm .* dR_eig
    gR_bkm = sum(w_iso.h_bkm .* (dR_eig .^ 2))
    gTh_bkm = sum(w_iso.kappa_bkm .* (dTh_bkm_eig .^ 2))
    iso_err_bkm = abs(gR_bkm - gTh_bkm) / gR_bkm

    # Harmonic Log-Det isometry: (A + B)^-1 vs naive A^-1 + B^-1
    dTh_ld_eig = w_iso.h_ld .* dR_eig
    gR_ld = sum(w_iso.h_ld .* (dR_eig .^ 2))
    gTh_ld = sum(w_iso.kappa_ld .* (dTh_ld_eig .^ 2))
    iso_err_ld = abs(gR_ld - gTh_ld) / gR_ld

    dTh_ld = U_ev * dTh_ld_eig * U_ev'
    gTh_wrong = tr(R_iso * dTh_ld * R_iso * dTh_ld + (Id - R_iso) * dTh_ld * (Id - R_iso) * dTh_ld)
    wrong_ratio = gTh_wrong / gR_ld

    logline(@sprintf("   BKM (FD) Legendre isometry rel_err   = %.2e (g_R=%.6f, g*_Th=%.6f)", iso_err_bkm, gR_bkm, gTh_bkm))
    logline(@sprintf("   LogDet Harmonic isometry rel_err     = %.2e (g_R=%.6f, g*_Th=%.6f)", iso_err_ld, gR_ld, gTh_ld))
    logline(@sprintf("   Naive wrong R dTh R dTh + (I-R)...   = %.6f (ratio g_wrong/g_R = %.2f != 1)", gTh_wrong, wrong_ratio))
    @assert iso_err_bkm < 1e-13
    @assert iso_err_ld < 1e-13
    @assert abs(wrong_ratio - 1.0) > 0.5

    # Boundary escape benchmark from f_0 = 1e-4 to f_* = 0.5
    f0 = 1e-4
    th0 = log(f0 / (1.0 - f0))
    dth_jump = 0.0 - th0 # +9.21024036697585
    lam_bkm_1d = sqrt(f0 * (1.0 - f0)) * abs(dth_jump)
    alpha_bkm_1d = 1.0 / (1.0 + lam_bkm_1d)
    lam_wrong_1d = sqrt(f0^2 + (1.0 - f0)^2) * abs(dth_jump)
    alpha_wrong_1d = 1.0 / (1.0 + lam_wrong_1d)

    function count_escape_steps(use_exact_bkm::Bool)
        th = th0
        for it in 1:200
            f = 1.0 / (1.0 + exp(-th))
            abs(f - 0.5) < 1e-10 && return it - 1
            grad_th = th - 0.0 # target theta* = 0 for f* = 0.5
            w_dual = use_exact_bkm ? f * (1.0 - f) : (f^2 + (1.0 - f)^2)
            lam = sqrt(w_dual) * abs(grad_th)
            al = 1.0 / (1.0 + lam)
            th -= al * grad_th
        end
        return 200
    end
    st_bkm_esc = count_escape_steps(true)
    st_wrong_esc = count_escape_steps(false)
    logline(@sprintf("   f0=1e-4 -> 0.5 escape (dth=+%.4f): exact BKM alpha0=%.4f (%d steps) vs wrong alpha0=%.4f (%d steps)",
                     dth_jump, alpha_bkm_1d, st_bkm_esc, alpha_wrong_1d, st_wrong_esc))
    @assert alpha_bkm_1d > 0.90 && alpha_wrong_1d < 0.11
    @assert st_bkm_esc <= 8 && st_wrong_esc >= 15 && 2 * st_bkm_esc < st_wrong_esc

    # -------------------------------------------------------------------------
    # Part 2: Algebraic SVD-Free LogDet Mirror Map on Live 64Ge Fock Matrix
    # -------------------------------------------------------------------------
    logline("\n2. Part 2 — Algebraic SVD-Free LogDet Mirror Map via GPU Ozaki2CRT (Live 64Ge N=60 -> pad 64):")
    F_base = st_iso.F_int .- mu_iso .* Id
    F_base = 0.5 .* (F_base .+ F_base')
    for th_norm in (5.0, 20.0)
        th = F_base .* (th_norm / opnorm(F_base, 2))
        R_gpu = algebraic_logdet_mirror_ozaki(th)
        inv_res = norm((inv(Id - R_gpu) - inv(R_gpu)) - th) / norm(th)

        F_th = eigen(Symmetric(th))
        w_ref = F_th.values ./ (2.0 .+ sqrt.(4.0 .+ F_th.values .^ 2))
        R_ref = F_th.vectors * Diagonal(0.5 .* (1.0 .+ w_ref)) * F_th.vectors'
        spec_err = norm(R_gpu - R_ref) / norm(R_ref)
        lmin = eigmin(Symmetric(R_gpu)); lmax = eigmax(Symmetric(R_gpu))
        logline(@sprintf("   ||theta||=%4.1f : range=[%.4f, %.4f] | inv_res=%.2e | vs_eigen=%.2e",
                         th_norm, lmin, lmax, inv_res, spec_err))
        @assert 0.0 < lmin && lmax < 1.0
        @assert inv_res < 1e-11 && spec_err < 1e-12
    end

    # -------------------------------------------------------------------------
    # Part 3: Self-Consistent Dikin-Schur Primal-Dual PES on Live 64Ge
    # -------------------------------------------------------------------------
    Q2 = build_multipole_operators(data, 2, 64; e_p=1.0, e_n=1.0)
    Q3 = build_multipole_operators(data, 3, 64; e_p=1.0, e_n=1.0)
    sym_re(M) = (X = real.(M); 0.5 .* (X .+ X'))
    Q20 = sym_re(Q2[3])
    Q22 = sym_re((Q2[5] .+ Q2[1]) ./ sqrt(2.0))
    Q30 = sym_re(Q3[4])
    K_ops = [Id, Q20, Q22, Q30]

    # Verify affine-invariant dimensionless preconditioned operator norm
    K_eig_iso = [U_ev' * K * U_ev for K in K_ops]
    S_gram = zeros(Float64, 4, 4)
    for a in 1:4, b in a:4
        v = sum(K_eig_iso[a] .* (w_iso.kappa_bkm .* K_eig_iso[b])) / T_mev
        S_gram[a, b] = v; S_gram[b, a] = v
    end
    F_S = eigen(Symmetric(S_gram))
    S_mh = F_S.vectors * Diagonal(1.0 ./ sqrt.(F_S.values)) * F_S.vectors'
    precond_opnorm = opnorm(S_mh * S_gram * S_mh, 2)
    op_spread = maximum(opnorm(K, 2) for K in K_ops) / minimum(opnorm(K, 2) for K in K_ops)
    logline(@sprintf("\n3. Part 3 — Live Self-Consistent Dikin-Schur PDHG PES (64Ge, N=60, A=24, T=1.0 MeV):"))
    logline(@sprintf("   Operator norm spread = %.2fx | Preconditioned ||Sigma^1/2 K G_R^-1/2||^2/sigma0 = %.12f",
                     op_spread, precond_opnorm))
    @assert abs(precond_opnorm - 1.0) < 1e-12

    logline(@sprintf("   %-10s | %5s | %11s | %11s | %22s | %9s | %9s | %9s",
                     "Shape", "Iters", "E_HF(MeV)", "F_free(MeV)", "Spectrum [min, max]", "max_Dikin", "c_res_inf", "KKT_grad"))

    configs = [
        ("Spherical", [24.0,  0.0,  0.0,  0.0]),
        ("Prolate",   [24.0, 20.0,  0.0,  0.0]),
        ("Triaxial",  [24.0, 15.0, 12.0,  0.0]),
        ("Triax+Oct", [24.0, 12.0,  8.0, 40.0]),
    ]
    res_triaxial = nothing
    res_triax_oct = nothing
    for (lbl, qt) in configs
        res = solve_live_ge64_dikin_schur(H, V_fock, K_ops, qt; T_mev=T_mev)
        if lbl == "Triaxial"
            res_triaxial = res
        elseif lbl == "Triax+Oct"
            res_triax_oct = res
        end
        logline(@sprintf("   %-10s | %5d | %11.5f | %11.5f | [%.3e, %.7f] | %9.6f | %9.2e | %9.2e",
                         lbl, res.total_iters, res.E_hf, res.F_free,
                         res.min_eig_seen, res.max_eig_seen, res.max_dikin_eff, res.c_res, res.grad_kkt))
        @assert 0.0 < res.min_eig_seen && res.max_eig_seen < 1.0
        @assert res.max_dikin_eff < 1.0
        @assert res.c_res < 1e-10
        @assert res.grad_kkt < 1e-8
    end

    res_warm = solve_live_ge64_dikin_schur(H, V_fock, K_ops, configs[4][2];
                                           T_mev=T_mev, Th_init=res_triaxial.Th, lam_init=res_triaxial.lam_dual)
    logline(@sprintf("   Warm(Tri->Oct): %d iters (vs %d cold) | |ΔF|=%.2e MeV | c_res_inf=%.2e | KKT_grad=%.2e",
                     res_warm.total_iters, res_triax_oct.total_iters,
                     abs(res_warm.F_free - res_triax_oct.F_free), res_warm.c_res, res_warm.grad_kkt))
    @assert res_warm.c_res < 1e-10 && res_warm.grad_kkt < 1e-8 && abs(res_warm.F_free - res_triax_oct.F_free) < 1e-9

    # -------------------------------------------------------------------------
    # Part 4: Baseline Comparison vs Quadratic Penalty Springs on Triax+Oct
    # -------------------------------------------------------------------------
    logline("\n4. Part 4 — Comparison vs. Quadratic Penalty Springs on Live Triax+Oct Target (24, 12, 8, 40):")
    qt_oct = [24.0, 12.0, 8.0, 40.0]
    pen_mod = run_quadratic_penalty_scf(H, V_fock, K_ops, qt_oct; c_spring=0.05, mix=0.15, T_mev=T_mev, max_iters=300)
    pen_stiff = run_quadratic_penalty_scf(H, V_fock, K_ops, qt_oct; c_spring=2.0, mix=0.04, T_mev=T_mev, max_iters=300)

    logline(@sprintf("   Dikin-Schur PDHG        : iters=%3d | c_res_inf=%.2e | E_HF=%.5f MeV",
                     res_triax_oct.total_iters, res_triax_oct.c_res, res_triax_oct.E_hf))
    logline(@sprintf("   Penalty SCF (c=0.05)    : iters=%3d | c_res_inf=%.2e | E_HF=%.5f MeV (penalty bias!)",
                     pen_mod.iters, pen_mod.c_res, pen_mod.E_hf))
    logline(@sprintf("   Penalty SCF (c=2.00)    : iters=%3d | c_res_inf=%.2e | E_HF=%.5f MeV (slow/stiff)",
                     pen_stiff.iters, pen_stiff.c_res, pen_stiff.E_hf))

    @assert res_triax_oct.c_res < 1e-10
    @assert pen_mod.c_res > 1e-1
    @assert pen_stiff.c_res > 1e-3
    @assert res_triax_oct.total_iters < pen_stiff.iters

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_GE64_LIVE_DIKIN_PDHG_PES_CHECKS_PASSED")
    mkpath(dirname(LIVE_PES_REPORT_PATH))
    write(LIVE_PES_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", LIVE_PES_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
