#!/usr/bin/env julia
"""
Numerical Verification Suite for:
  1. Uncentered Positive Cone P_+ & Affine-Invariant Metric (Weyl weight 0)
  2. Uncentered Duhamel / Spectral BKM Bilinear Form (Weyl weight +1) & Horizontal Centering
  3. Global KAN / AN-Cholesky Cone Parametrization (left K-invariance & Weyl scaling)
  4. 5-Graded Nilpotent Radical & Exact Degree-2 Unipotent Exponential (X_+^3 = 0)

Tested on real 60x60 40Ca-core 64Ge operators:
  - Ge64_Ca40core_chiEFT.snt (40Ca core, 0f7/2 + fp + 0g9/2, N = 60 m-orbitals)
  - runs/64Ge/hfb_ca40_rho.jls (converged 60x60 HFB density)
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "snt_mscheme.jl"))

const TOL = 1e-13

function check_residual(label::String, val::Real, tol::Real=TOL)
    if !(isfinite(val) && val < tol)
        error(@sprintf("FAILED [%s]: residual = %.6e >= tol = %.2e", label, val, tol))
    end
end

"""
    gauss_legendre_01(n::Int) -> (nodes, weights)

Golub-Welsch Gauss-Legendre quadrature nodes and weights on [0, 1].
"""
function gauss_legendre_01(n::Int)
    beta = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), beta)
    F = eigen(J)
    nodes = 0.5 .* (F.values .+ 1.0)
    weights = (F.vectors[1, :] .^ 2)
    return nodes, weights
end

"""
    log_mean(p::Float64, q::Float64)

Spectral logarithmic mean Lambda(p, q) = (p - q) / (log p - log q) for p, q > 0.
Uses u = (p - q) / (p + q) so log(p/q) = 2 * atanh(u), avoiding catastrophic
cancellation across all near-degenerate regimes (|u| < 1e-4 uses Taylor series
accurate to O(u^8) < 1e-32).
"""
function log_mean(p::Float64, q::Float64)::Float64
    @assert p > 0.0 && q > 0.0 "log_mean requires strictly positive arguments"
    s = p + q
    d = p - q
    u = d / s
    if abs(u) < 1e-4
        u2 = u * u
        return (0.5 * s) / (1.0 + u2 / 3.0 + (u2 * u2) / 5.0 + (u2 * u2 * u2) / 7.0)
    else
        return d / (2.0 * atanh(u))
    end
end

"""
    bkm_spectral(rho::AbstractMatrix, X::AbstractMatrix, Y::AbstractMatrix)

Spectral logarithmic-mean evaluation of the uncentered BKM bilinear form:
  BKM_rho(X, Y) = sum_{i,j} Lambda(lambda_i, lambda_j) * (U' X U)_{ij} * (U' Y U)_{ji}.
"""
function bkm_spectral(rho::AbstractMatrix{Float64},
                      X::AbstractMatrix{Float64},
                      Y::AbstractMatrix{Float64})::Float64
    F = eigen(Symmetric(rho))
    lam = F.values
    U = F.vectors
    @assert minimum(lam) > 0.0 "rho must be strictly positive definite"
    Xt = U' * X * U
    Yt = U' * Y * U
    n = length(lam)
    acc = 0.0
    @inbounds for j in 1:n, i in 1:n
        acc += log_mean(lam[i], lam[j]) * Xt[i, j] * Yt[j, i]
    end
    return acc
end

"""
    bkm_duhamel_quadrature(rho, X, Y; nquad=32)

Direct Duhamel integral int_0^1 Tr(rho^s X rho^(1-s) Y) ds via Gauss-Legendre quadrature.
"""
function bkm_duhamel_quadrature(rho::AbstractMatrix{Float64},
                                X::AbstractMatrix{Float64},
                                Y::AbstractMatrix{Float64};
                                nquad::Int=32)::Float64
    F = eigen(Symmetric(rho))
    lam = F.values
    U = F.vectors
    @assert minimum(lam) > 0.0 "rho must be strictly positive definite"
    Xt = U' * X * U
    Yt = U' * Y * U
    nodes, weights = gauss_legendre_01(nquad)
    acc = 0.0
    for (s, w) in zip(nodes, weights)
        lam_s = lam .^ s
        lam_1ms = lam .^ (1.0 - s)
        # Tr(diag(lam^s) * Xt * diag(lam^(1-s)) * Yt) = sum_{i,j} lam_i^s Xt_{ij} lam_j^(1-s) Yt_{ji}
        integrand = sum((lam_s .* Xt) .* ((lam_1ms) .* Yt)')
        acc += w * integrand
    end
    return acc
end

"""
    centered(rho, X)

Horizontal centering projection transverse to the Weyl ray I:
  centered(rho, X) = X - (tr(rho * X) / tr(rho)) * I.
"""
function centered(rho::AbstractMatrix{Float64}, X::AbstractMatrix{Float64})::Matrix{Float64}
    N = size(rho, 1)
    I_N = Matrix{Float64}(I, N, N)
    return X .- (tr(rho * X) / tr(rho)) .* I_N
end

"""
    unipotentExp(Z)

Exact degree-2 truncated exponential I + Z + (1/2) Z^2 for step-3 nilpotent elements (Z^3 = 0).
"""
function unipotentExp(Z::AbstractMatrix{Float64})::Matrix{Float64}
    N = size(Z, 1)
    I_N = Matrix{Float64}(I, N, N)
    return I_N .+ Z .+ 0.5 .* (Z * Z)
end

function main()
    println("==========================================================================")
    println("  64Ge (40Ca-core, N=60): Uncentered P_+, Weyl Gauge, KAN, 5-Graded Exp")
    println("==========================================================================")

    # ----------------------------------------------------------------------
    # 1. Load real 60x60 40Ca-core 64Ge operators
    # ----------------------------------------------------------------------
    snt_path = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
    rho_path = "/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls"

    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)
    @assert N == 60 "Expected N = 60 m-orbitals for 40Ca-core 64Ge, got $N"
    I_N = Matrix{Float64}(I, N, N)

    rho_hfb = Matrix{Float64}(deserialize(rho_path))
    @assert size(rho_hfb) == (N, N)

    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    Gamma = reshape(V_hf_mat * vec(rho_hfb'), N, N)
    Gamma = 0.5 .* (Gamma .+ Gamma')
    H0 = 0.5 .* ((Diagonal(data.spe) .+ Gamma) .+ (Diagonal(data.spe) .+ Gamma)')

    beta = 0.08
    rho = exp(-beta .* Symmetric(H0))
    rho = 0.5 .* (rho .+ rho')

    eigs_rho = eigvals(Symmetric(rho))
    lam_min = minimum(eigs_rho)
    lam_max = maximum(eigs_rho)
    cond_rho = lam_max / lam_min
    tr_rho = tr(rho)
    @assert lam_min > 0.0 "rho must be strictly positive definite"
    @assert abs(tr_rho - 1.0) > 1.0 "rho must be uncentered (Tr(rho) != 1)"

    X = Matrix{Float64}(Diagonal(data.spe))
    Y = Matrix{Float64}(Gamma)

    comm_X_rho = norm(X * rho - rho * X)
    comm_Y_rho = norm(Y * rho - rho * Y)
    comm_H0_X  = norm(H0 * X - X * H0)
    comm_H0_Y  = norm(H0 * Y - Y * H0)
    @assert comm_X_rho > 1.0 "Expected ||[X, rho]||_F > 1.0, got $comm_X_rho"
    @assert comm_Y_rho > 1.0 "Expected ||[Y, rho]||_F > 1.0, got $comm_Y_rho"
    @assert comm_H0_X  > 1.0 "Expected ||[H0, X]||_F > 1.0, got $comm_H0_X"
    @assert comm_H0_Y  > 1.0 "Expected ||[H0, Y]||_F > 1.0, got $comm_H0_Y"

    @printf("\n[1. System & Operator Diagnostics (N = %d)]\n", N)
    @printf("  max_j_err (SNT round-trip) : %.3e\n", data.max_j_err)
    @printf("  rho = exp(-0.08 H0)        : tr(rho) = %.6f, min_eig = %.6e, max_eig = %.6e, cond = %.4f\n",
            tr_rho, lam_min, lam_max, cond_rho)
    @printf("  Non-commutativity norms    : ||[X, rho]||_F = %.4f, ||[Y, rho]||_F = %.4f\n",
            comm_X_rho, comm_Y_rho)
    @printf("                               ||[H0, X]||_F  = %.4f, ||[H0, Y]||_F  = %.4f\n",
            comm_H0_X, comm_H0_Y)

    # 3-projector nuclear shell Peirce partition (P1, P2, P3)
    P1 = zeros(Float64, N, N) # 0f7/2 (l=3, j2=7)
    P2 = zeros(Float64, N, N) # fp    (1p3/2, 0f5/2, 1p1/2)
    P3 = zeros(Float64, N, N) # 0g9/2 (l=4, j2=9)
    for m in data.morbs
        i = m.idx
        orb = data.orbits[m.orbit]
        if orb.l == 3 && orb.j2 == 7
            P1[i, i] = 1.0
        elseif orb.l == 4 && orb.j2 == 9
            P3[i, i] = 1.0
        else
            P2[i, i] = 1.0
        end
    end

    @assert abs(tr(P1) - 16.0) < TOL
    @assert abs(tr(P2) - 24.0) < TOL
    @assert abs(tr(P3) - 20.0) < TOL
    peirce_idem_err = max(norm(P1 * P1 - P1), norm(P2 * P2 - P2), norm(P3 * P3 - P3))
    peirce_orth_err = max(norm(P1 * P2), norm(P2 * P1), norm(P1 * P3), norm(P3 * P1), norm(P2 * P3), norm(P3 * P2))
    peirce_comp_err = norm(P1 + P2 + P3 - I_N)
    check_residual("peirce_idempotency", peirce_idem_err)
    check_residual("peirce_orthogonality", peirce_orth_err)
    check_residual("peirce_completeness", peirce_comp_err)
    @printf("  Peirce partition traces    : Tr(P1)=%.0f, Tr(P2)=%.0f, Tr(P3)=%.0f (idem=%.2e, orth=%.2e, comp=%.2e)\n",
            tr(P1), tr(P2), tr(P3), peirce_idem_err, peirce_orth_err, peirce_comp_err)

    # ----------------------------------------------------------------------
    # 2. Affine-Invariant Metric (Weyl Weight 0) & Uncentered BKM (Weight +1)
    # ----------------------------------------------------------------------
    scales = [0.35, 1.75, 4.2]

    rho_inv = inv(Symmetric(rho))
    g_ai_0 = tr(rho_inv * X * rho_inv * Y)

    bkm_0 = bkm_spectral(rho, X, Y)
    bkm_quad = bkm_duhamel_quadrature(rho, X, Y; nquad=32)
    bkm_quad_rel_err = abs(bkm_quad - bkm_0) / max(abs(bkm_0), 1.0)
    check_residual("bkm_spectral_vs_quadrature", bkm_quad_rel_err)

    @printf("\n[2. Affine-Invariant Metric (Weight 0) & Uncentered BKM (Weight +1)]\n")
    @printf("  g^AI_rho(X, Y)             : %.12e\n", g_ai_0)
    @printf("  BKM_rho(X, Y) spectral     : %.12e\n", bkm_0)
    @printf("  BKM_rho(X, Y) GL-32 quad   : %.12e (rel err = %.3e)\n", bkm_quad, bkm_quad_rel_err)

    for c in scales
        rho_c = c .* rho
        rho_c_inv = inv(Symmetric(rho_c))
        X_c = c .* X
        Y_c = c .* Y

        g_ai_c = tr(rho_c_inv * X_c * rho_c_inv * Y_c)
        g_ai_rel_err = abs(g_ai_c - g_ai_0) / max(abs(g_ai_0), 1.0)
        check_residual(@sprintf("affine_invariant_weyl_c=%.2f", c), g_ai_rel_err)

        bkm_c = bkm_spectral(rho_c, X, Y)
        bkm_c_rel_err = abs(bkm_c - c * bkm_0) / max(abs(c * bkm_0), 1.0)
        check_residual(@sprintf("uncentered_bkm_weyl_c=%.2f", c), bkm_c_rel_err)

        @printf("  c = %4.2f : g^AI rel_err = %.3e | BKM weight+1 rel_err = %.3e\n",
                c, g_ai_rel_err, bkm_c_rel_err)
    end

    # Near-degenerate eigenvalue regression check (prevents 1e-12 <= |p-q|/max(p,q) <= 1e-6 cancellation)
    println("\n  [2b. Near-Degenerate BKM / log_mean Regression Check]")
    p_ref = 3.7
    for delta in [1e-11, 1e-8]
        q_ref = p_ref * (1.0 + delta)
        lm_f64 = log_mean(p_ref, q_ref)
        bp = BigFloat(p_ref)
        bq = BigFloat(q_ref)
        lm_big = Float64((bp - bq) / (log(bp) - log(bq)))
        lm_rel_err = abs(lm_f64 - lm_big) / abs(lm_big)
        check_residual(@sprintf("log_mean_near_deg_delta=%.0e", delta), lm_rel_err)
        @printf("  scalar log_mean(delta=%.0e) rel_err vs BigFloat = %.3e\n", delta, lm_rel_err)
    end

    # 4x4 non-commuting SPD matrix with near-degenerate eigenvalues (splittings 1e-11 and 1e-8)
    Q4, _ = qr([ 1.2 -0.7  0.3  0.9;
                 0.4  1.5 -0.8  0.2;
                -0.6  0.3  1.1 -0.5;
                 0.8  0.1  0.6  1.3])
    U4 = Matrix{Float64}(Q4)
    lam4 = [1.0, 1.0 + 1e-11, 1.0 + 1e-8, 2.5]
    rho4 = 0.5 .* (U4 * Diagonal(lam4) * U4' .+ (U4 * Diagonal(lam4) * U4')')
    A4 = [ 1.3 -0.4  0.7  0.2;
          -0.4  0.8  0.5 -0.6;
           0.7  0.5 -1.1  0.9;
           0.2 -0.6  0.9  0.4]
    B4 = [-0.5  0.9 -0.3  0.6;
           0.9  1.2  0.4 -0.7;
          -0.3  0.4  0.6  0.8;
           0.6 -0.7  0.8 -0.9]
    @assert norm(A4 * rho4 - rho4 * A4) > 0.5 && norm(B4 * rho4 - rho4 * B4) > 0.5

    bkm4_spec = bkm_spectral(rho4, A4, B4)
    # Dense 64-pt Gauss-Legendre quadrature using exp(s * log(rho4)) directly
    F4 = eigen(Symmetric(rho4))
    log_rho4 = F4.vectors * Diagonal(log.(F4.values)) * F4.vectors'
    nodes64, weights64 = gauss_legendre_01(64)
    bkm4_dense_quad = 0.0
    for (s, w) in zip(nodes64, weights64)
        rho4_s = exp(s .* log_rho4)
        rho4_1ms = exp((1.0 - s) .* log_rho4)
        bkm4_dense_quad += w * tr(rho4_s * A4 * rho4_1ms * B4)
    end
    bkm4_rel_err = abs(bkm4_spec - bkm4_dense_quad) / max(abs(bkm4_dense_quad), 1.0)
    check_residual("bkm_4x4_near_deg_vs_dense_GL64", bkm4_rel_err)
    @printf("  4x4 near-deg BKM spectral vs dense GL-64 exp(s log rho) rel_err = %.3e\n", bkm4_rel_err)

    # ----------------------------------------------------------------------
    # 3. Horizontal Centering Projection
    # ----------------------------------------------------------------------
    cX = centered(rho, X)
    cI = centered(rho, I_N)
    ccX = centered(rho, cX)

    tr_rho_X = tr(rho * X)
    err_tr_cX_raw = abs(tr(rho * cX))
    err_tr_cX_rel = err_tr_cX_raw / max(abs(tr_rho_X), 1.0)
    err_cI = norm(cI)
    err_idem = norm(ccX - cX)

    rho_s = rho ./ norm(rho)
    X_s = X ./ norm(X)
    @assert abs(tr(rho_s) - 1.0) > 1.0 "Rescaled rho_s must remain uncentered (tr(rho_s) != 1)"
    cX_s = centered(rho_s, X_s)
    err_tr_cX_s_abs = abs(tr(rho_s * cX_s))

    check_residual("trace_mul_centered_eq_zero_rel", err_tr_cX_rel)
    check_residual("trace_mul_centered_rescaled_abs", err_tr_cX_s_abs)
    check_residual("centered_one", err_cI)
    check_residual("centered_idem", err_idem)

    @printf("\n[3. Horizontal Centering Projection]\n")
    @printf("  |Tr(rho * centered(rho, X))| raw     = %.3e (Tr(rho*X) = %.4f)\n", err_tr_cX_raw, tr_rho_X)
    @printf("  |Tr(rho * centered(rho, X))| rel     = %.3e\n", err_tr_cX_rel)
    @printf("  |Tr(rho_s * centered(rho_s, X_s))|   = %.3e (Tr(rho_s) = %.6f)\n", err_tr_cX_s_abs, tr(rho_s))
    @printf("  ||centered(rho, I)||_F               = %.3e\n", err_cI)
    @printf("  ||centered^2(rho, X) - centered||_F  = %.3e\n", err_idem)

    for c in scales
        err_weyl_c = norm(centered(c .* rho, X) - cX)
        check_residual(@sprintf("centered_weyl_invariant_c=%.2f", c), err_weyl_c)
        @printf("  c = %4.2f : ||centered(c*rho, X) - centered(rho, X)||_F = %.3e\n", c, err_weyl_c)
    end

    # ----------------------------------------------------------------------
    # 4. Global KAN / AN-Cholesky Cone Parametrization
    # ----------------------------------------------------------------------
    C = Matrix{Float64}(cholesky(Symmetric(rho)).U)
    A = Diagonal(diag(C))
    @assert minimum(diag(A)) > 0.0 "Cholesky diagonal must be strictly positive"
    N_tri = A \ C

    err_N_upper = norm(N_tri - UpperTriangular(N_tri))
    err_N_unitdiag = norm(diag(N_tri) .- 1.0)
    err_AN_factor = norm(A * N_tri - C) / max(norm(C), 1.0)
    check_residual("AN_upper_triangular", err_N_upper)
    check_residual("AN_unit_diagonal", err_N_unitdiag)
    check_residual("AN_factorization", err_AN_factor)

    comm_raw = H0 * X - X * H0
    G_anti = 0.5 .* (comm_raw .- comm_raw')
    K = exp((0.25 / norm(G_anti)) .* G_anti)
    err_K_orth = norm(K' * K - I_N)
    dist_K_I = norm(K - I_N)
    check_residual("K_orthogonality", err_K_orth)
    @assert dist_K_I > 0.1 "Expected nontrivial orthogonal K (||K - I||_F > 0.1), got $dist_K_I"

    KAN = K * A * N_tri
    cone_AN = N_tri' * (A' * A) * N_tri
    cone_KAN = KAN' * KAN

    err_kan_left = norm(cone_KAN - cone_AN) / max(norm(rho), 1.0)
    err_kan_rho = norm(cone_KAN - rho) / max(norm(rho), 1.0)
    check_residual("kan_cone_left_K_invariant", err_kan_left)
    check_residual("kan_cone_reconstructs_rho", err_kan_rho)

    @printf("\n[4. Global KAN / AN-Cholesky Cone Parametrization]\n")
    @printf("  AN split errs : upper=%.3e, unit_diag=%.3e, rel_AN=%.3e\n",
            err_N_upper, err_N_unitdiag, err_AN_factor)
    @printf("  K diagnostics : ||K'K - I||_F = %.3e, ||K - I||_F = %.6f\n",
            err_K_orth, dist_K_I)
    @printf("  left-K invar  : rel_err(KAN, AN) = %.3e, rel_err(KAN, rho) = %.3e\n",
            err_kan_left, err_kan_rho)

    lam_list = vcat(sqrt.(scales), [-1.7])
    for lam in lam_list
        KAN_lam = K * (lam .* A) * N_tri
        lhs = KAN_lam' * KAN_lam
        rhs = (lam * lam) .* cone_AN
        err_lam = norm(lhs - rhs) / max(norm((lam * lam) .* rho), 1.0)
        check_residual(@sprintf("kan_cone_weyl_scale_lam=%.4f", lam), err_lam)
        @printf("  lam = %+8.5f : kan_cone_weyl_scale rel_err = %.3e\n", lam, err_lam)
    end

    # ----------------------------------------------------------------------
    # 5. 5-Graded Nilpotent Radical & Unipotent Exponential
    # ----------------------------------------------------------------------
    M = H0 .+ 0.5 .* X
    g1 = P2 * M * P1 .+ P3 * M * P2
    g2 = P3 * M * P1
    X_plus = g1 .+ g2

    err_cube = norm(X_plus * X_plus * X_plus)
    U_plus = unipotentExp(X_plus)
    U_minus = unipotentExp(-X_plus)
    err_exp_match = norm(U_plus - exp(X_plus))
    err_inv_r = norm(U_plus * U_minus - I_N)
    err_inv_l = norm(U_minus * U_plus - I_N)
    err_det = abs(det(U_plus) - 1.0)

    check_residual("peirce_nilpotent_cube_zero", err_cube)
    check_residual("unipotentExp_eq_matrix_exp", err_exp_match)
    check_residual("unipotentExp_mul_neg", err_inv_r)
    check_residual("unipotentExp_neg_mul", err_inv_l)
    check_residual("unipotentExp_det_eq_one", err_det)

    @printf("\n[5. 5-Graded Nilpotent Radical & Unipotent Exponential]\n")
    @printf("  [5a. Parity-conserving shell partition (P1=0f7/2, P2=fp, P3=0g9/2)]\n")
    @printf("  ||X_+||_F = %.4f (||g1||_F = %.4f, ||g2||_F = %.4f)\n",
            norm(X_plus), norm(g1), norm(g2))
    @printf("  ||X_+^3||_F                        = %.3e\n", err_cube)
    @printf("  ||unipotentExp(X_+) - exp(X_+)||_F = %.3e\n", err_exp_match)
    @printf("  ||exp(X_+) * exp(-X_+) - I||_F     = %.3e\n", err_inv_r)
    @printf("  ||exp(-X_+) * exp(X_+) - I||_F     = %.3e\n", err_inv_l)
    @printf("  |det(unipotentExp(X_+)) - 1|       = %.3e\n", err_det)

    # 5b. Non-degenerate real 64Ge H0 3-projector shell refinement:
    #     Q1 = 0f7/2 (Tr=16), Q2 = 1p3/2 (Tr=8), Q3 = 0f5/2 + 1p1/2 + 0g9/2 (Tr=36)
    Q1 = zeros(Float64, N, N)
    Q2 = zeros(Float64, N, N)
    Q3 = zeros(Float64, N, N)
    for m in data.morbs
        i = m.idx
        orb = data.orbits[m.orbit]
        if orb.l == 3 && orb.j2 == 7
            Q1[i, i] = 1.0
        elseif orb.l == 1 && orb.j2 == 3
            Q2[i, i] = 1.0
        else
            Q3[i, i] = 1.0
        end
    end
    @assert abs(tr(Q1) - 16.0) < TOL && abs(tr(Q2) - 8.0) < TOL && abs(tr(Q3) - 36.0) < TOL
    q_idem_err = max(norm(Q1 * Q1 - Q1), norm(Q2 * Q2 - Q2), norm(Q3 * Q3 - Q3))
    q_orth_err = max(norm(Q1 * Q2), norm(Q2 * Q1), norm(Q1 * Q3), norm(Q3 * Q1), norm(Q2 * Q3), norm(Q3 * Q2))
    q_comp_err = norm(Q1 + Q2 + Q3 - I_N)
    check_residual("Q_peirce_idempotency", q_idem_err)
    check_residual("Q_peirce_orthogonality", q_orth_err)
    check_residual("Q_peirce_completeness", q_comp_err)

    g1_Q = Q2 * M * Q1 .+ Q3 * M * Q2
    g2_Q = Q3 * M * Q1
    X_Q = g1_Q .+ g2_Q
    X_Q_sq = X_Q * X_Q

    @assert norm(g1_Q) > 1.0 "Expected nontrivial ||g1_Q||_F > 1.0, got $(norm(g1_Q))"
    @assert norm(g2_Q) > 1.0 "Expected nontrivial ||g2_Q||_F > 1.0, got $(norm(g2_Q))"
    @assert norm(X_Q_sq) > 1.0 "Expected nontrivial ||X_Q^2||_F > 1.0, got $(norm(X_Q_sq))"

    err_Q_cube = norm(X_Q * X_Q * X_Q)
    U_Q_plus = unipotentExp(X_Q)
    U_Q_minus = unipotentExp(-X_Q)
    exp_X_Q = exp(X_Q)
    err_Q_exp_abs = norm(U_Q_plus - exp_X_Q)
    err_Q_exp_rel = err_Q_exp_abs / max(norm(exp_X_Q), 1.0)
    err_Q_inv_r = norm(U_Q_plus * U_Q_minus - I_N)
    err_Q_inv_l = norm(U_Q_minus * U_Q_plus - I_N)
    err_Q_det = abs(det(U_Q_plus) - 1.0)

    check_residual("Q_peirce_nilpotent_cube_zero", err_Q_cube)
    check_residual("Q_unipotentExp_eq_matrix_exp_rel", err_Q_exp_rel)
    check_residual("Q_unipotentExp_mul_neg", err_Q_inv_r)
    check_residual("Q_unipotentExp_neg_mul", err_Q_inv_l)
    check_residual("Q_unipotentExp_det_eq_one", err_Q_det)

    @printf("\n  [5b. Non-degenerate shell refinement (Q1=0f7/2, Q2=1p3/2, Q3=0f5/2+1p1/2+0g9/2; Tr=16,8,36)]\n")
    @printf("  ||X_Q||_F = %.4f (||g1_Q||_F = %.4f, ||g2_Q||_F = %.4f, ||X_Q^2||_F = %.4f)\n",
            norm(X_Q), norm(g1_Q), norm(g2_Q), norm(X_Q_sq))
    @printf("  ||X_Q^3||_F                                   = %.3e\n", err_Q_cube)
    @printf("  ||unipotentExp(X_Q) - exp(X_Q)||_F abs / rel  = %.3e / %.3e\n", err_Q_exp_abs, err_Q_exp_rel)
    @printf("  ||U_Q(+) * U_Q(-) - I||_F                     = %.3e\n", err_Q_inv_r)
    @printf("  ||U_Q(-) * U_Q(+) - I||_F                     = %.3e\n", err_Q_inv_l)
    @printf("  |det(unipotentExp(X_Q)) - 1|                  = %.3e\n", err_Q_det)

    println("\nALL CHECKS PASSED (all residuals < 1e-13).")
end

main()
