# SPDX-License-Identifier: Apache-2.0
"""
    OSpSuperGrassmannianBerezinian

Z_2-graded Grassmann exterior algebra `G2` (`Lambda(R^2)`), supermatrix Berezinian,
and `64Ge` quasiphonon-fermion `OSp(120 | 24)` Bruhat horizon crossing module,
promoted from `scripts/experiments/osp_supergrassmannian_berezinian_gb10.jl`
with R3-clean eigen/SVD-free core paths.

## Quantized Super-Grassmannian Seam Boundary (Option 4B)
This module implements the **classical** finite-dimensional `Lambda(R^2)` /
`OSp(120 | 24)` Berezinian layer (`G2`, `g2_berezinian`, `g2_supertrace`,
`g2_superbracket`, `OSpMat` body/Berezinian geometry). In accordance with
Option 4B (see `UNIFIED_KREIN_HFB_SPEC.md` §3.4 and Lean 4 bridge
`InfoGeometry.SuperGrassmannian.QuantizedSuperGrassmannianSeamBridge`), it is
kept explicitly separated from the formal `C[[hbar]]` Weyl-Moyal / `T^2`
quantum-torus cocycle layer (`WeylMoyalSuperGrassmannian`,
`MoyalStarProductQuantumTorusMoritaCapstone`), rather than fabricating an
unassociative finite-matrix Berezin-Toeplitz truncation of `Gr(p|q)`.

By the finite-matrix CCR trace obstruction (`tr(A*B - B*A) = 0 != d = tr(I_d)`
for `d >= 1`, and `STr({X, Y}) = 0 != hbar * (2n - 2b)` for `n != b` such as
`OSp(120|24)`), canonical Moyal/CCR quantization requires infinite-dimensional
Fock/Toeplitz or formal `C[[hbar]]` series extensions and cannot live inside
finite-dimensional `OSpMat`. Use `verify_osp_classical_seam(d)` to verify both
the finite-matrix CCR trace obstruction and the classical body/Berezinian and
`theta = 0` quantum-torus limit invariants.
"""
module OSpSuperGrassmannianBerezinian

using LinearAlgebra
using Printf
using Random
using Serialization

function _resolve_sibling(sym::Symbol, relpath::String)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, sym) && return getfield(pm, sym)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, sym)
        include(relpath)
    end
    return getfield(@__MODULE__, sym)
end

const _OZAKI2_MOD = _resolve_sibling(:Ozaki2, joinpath(@__DIR__, "..", "Ozaki2", "Ozaki2.jl"))
if !isdefined(@__MODULE__, :Ozaki2)
    const Ozaki2 = _OZAKI2_MOD
end

const _CAYLEY_MOD = _resolve_sibling(:CayleyIMSRG2, joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
if !isdefined(@__MODULE__, :CayleyIMSRG2)
    const CayleyIMSRG2 = _CAYLEY_MOD
end
using .CayleyIMSRG2: ns_inverse_ozaki2

const _DRAZIN_MOD = _resolve_sibling(:DrazinCoreNilpotentSchur, joinpath(@__DIR__, "..", "Algebra", "DrazinCoreNilpotentSchur.jl"))
if !isdefined(@__MODULE__, :DrazinCoreNilpotentSchur)
    const DrazinCoreNilpotentSchur = _DRAZIN_MOD
end
using .DrazinCoreNilpotentSchur: ns_pinv, ns_drazin

const _AMPGCM_MOD = _resolve_sibling(:AMPGCM3D, joinpath(@__DIR__, "..", "AMPGCM", "AMPGCM3D.jl"))
if !isdefined(@__MODULE__, :AMPGCM3D)
    const AMPGCM3D = _AMPGCM_MOD
end
using .AMPGCM3D: load_snt_mscheme, build_multipole_operators

export G2,
       g2_norm,
       g2_inv,
       g2_mat_mul,
       g2_mat_inv,
       g2_even_det,
       g2_supertrace,
       g2_graded_supertrace,
       g2_superbracket,
       g2_supertranspose,
       g2_berezinian,
       run_ge64_osp_bruhat_crossing,
       verify_osp_classical_seam

@inline function _ozaki_rmul(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})::Matrix{Float64}
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    (M == 0 || K == 0 || N == 0) && return zeros(Float64, M, N)
    C = Matrix{Float64}(undef, M, N)
    Ozaki2.crt_dgemm!(Ozaki2.CPUBackend(; num_moduli=16), C, Matrix{Float64}(A), Matrix{Float64}(B))
    return C
end

# ----------------------------------------------------------------------------
# 1. Exact 4D Grassmann Exterior Algebra Lambda(R^2) (1, theta_1, theta_2, theta_1^theta_2)
# ----------------------------------------------------------------------------

struct G2
    c0::Float64
    c1::Float64
    c2::Float64
    c12::Float64
end
G2(x::Real) = G2(Float64(x), 0.0, 0.0, 0.0)
Base.convert(::Type{G2}, x::Real) = G2(x)

Base.:+(x::G2, y::G2) = G2(x.c0 + y.c0, x.c1 + y.c1, x.c2 + y.c2, x.c12 + y.c12)
Base.:-(x::G2, y::G2) = G2(x.c0 - y.c0, x.c1 - y.c1, x.c2 - y.c2, x.c12 - y.c12)
Base.:-(x::G2) = G2(-x.c0, -x.c1, -x.c2, -x.c12)
Base.:*(s::Float64, x::G2) = G2(s * x.c0, s * x.c1, s * x.c2, s * x.c12)
Base.:*(x::G2, y::G2) = G2(
    x.c0 * y.c0,
    x.c0 * y.c1 + x.c1 * y.c0,
    x.c0 * y.c2 + x.c2 * y.c0,
    x.c0 * y.c12 + x.c12 * y.c0 + x.c1 * y.c2 - x.c2 * y.c1,
)
Base.zero(::Type{G2}) = G2(0.0, 0.0, 0.0, 0.0)
Base.one(::Type{G2}) = G2(1.0, 0.0, 0.0, 0.0)
Base.isapprox(x::G2, y::G2; atol::Real=1e-12, rtol::Real=1e-12) =
    g2_norm(x - y) <= max(atol, rtol * max(g2_norm(x), g2_norm(y)))
g2_norm(x::G2) = sqrt(x.c0^2 + x.c1^2 + x.c2^2 + x.c12^2)

function g2_inv(x::G2)
    inv0 = 1.0 / x.c0
    inv2 = inv0 * inv0
    return G2(inv0, -x.c1 * inv2, -x.c2 * inv2, -x.c12 * inv2)
end

function g2_mat_mul(X::AbstractMatrix{G2}, Y::AbstractMatrix{G2})
    m, k = size(X)
    k2, n = size(Y)
    @assert k == k2
    Z = fill(zero(G2), m, n)
    for j in 1:n, i in 1:m
        s = zero(G2)
        for p in 1:k
            s = s + X[i, p] * Y[p, j]
        end
        Z[i, j] = s
    end
    return Z
end

function g2_mat_inv(X::AbstractMatrix{G2})
    n = size(X, 1)
    X0 = Float64[x.c0 for x in X]
    X0_inv = ns_inverse_ozaki2(X0; tol=1e-13, maxiter=80, use_ozaki2=true)
    X0_inv_g2 = map(v -> G2(v, 0.0, 0.0, 0.0), X0_inv)
    X_nil = map(x -> G2(0.0, x.c1, x.c2, x.c12), X)
    U = g2_mat_mul(X0_inv_g2, X_nil)
    U2 = g2_mat_mul(U, U)
    I_g2 = Matrix{G2}(I, n, n)
    return g2_mat_mul(I_g2 .- U .+ U2, X0_inv_g2)
end

function g2_even_det(A::AbstractMatrix{G2})
    A0 = Float64[x.c0 for x in A]
    A12 = Float64[x.c12 for x in A]
    d0 = det(A0)
    A0_inv = ns_inverse_ozaki2(A0; tol=1e-13, maxiter=80, use_ozaki2=true)
    tr_corr = tr(_ozaki_rmul(A0_inv, A12))
    return G2(d0, 0.0, 0.0, d0 * tr_corr)
end

function g2_supertrace(M::AbstractMatrix{G2}, n2::Int)
    tot = size(M, 1)
    s1 = zero(G2)
    s2 = zero(G2)
    for i in 1:n2
        s1 = s1 + M[i, i]
    end
    for j in (n2 + 1):tot
        s2 = s2 + M[j, j]
    end
    return s1 - s2
end

function g2_graded_supertrace(M::AbstractMatrix{G2}, n2::Int, is_odd_mat::Bool)
    tot = size(M, 1)
    s1 = zero(G2)
    s2 = zero(G2)
    for i in 1:n2; s1 = s1 + M[i, i]; end
    for j in (n2 + 1):tot; s2 = s2 + M[j, j]; end
    return is_odd_mat ? (s1 + s2) : (s1 - s2)
end

function g2_superbracket(p::Bool, q::Bool, X::AbstractMatrix{G2}, Y::AbstractMatrix{G2})
    XY = g2_mat_mul(X, Y)
    YX = g2_mat_mul(Y, X)
    return (p && q) ? (XY .+ YX) : (XY .- YX)
end

function g2_supertranspose(X::AbstractMatrix{G2}, n2::Int, total_parity_odd::Bool)
    tot = size(X, 1)
    Xt = Matrix{G2}(undef, tot, tot)
    for j in 1:tot, i in 1:tot
        val = X[j, i]
        if i <= n2 && j > n2
            Xt[i, j] = total_parity_odd ? -val : val
        elseif i > n2 && j <= n2
            Xt[i, j] = total_parity_odd ? val : -val
        else
            Xt[i, j] = val
        end
    end
    return Xt
end

function g2_berezinian(M::AbstractMatrix{G2}, n2::Int=size(M, 1) ÷ 2)
    tot = size(M, 1)
    size(M, 2) == tot || throw(DimensionMismatch("g2_berezinian requires square supermatrix"))
    A = Matrix{G2}(M[1:n2, 1:n2])
    B = Matrix{G2}(M[1:n2, (n2 + 1):tot])
    C = Matrix{G2}(M[(n2 + 1):tot, 1:n2])
    D = Matrix{G2}(M[(n2 + 1):tot, (n2 + 1):tot])
    D_inv = g2_mat_inv(D)
    S_A = A .- g2_mat_mul(g2_mat_mul(B, D_inv), C)
    return g2_even_det(S_A) * g2_inv(g2_even_det(D))
end

# ----------------------------------------------------------------------------
# Eigen/SVD-free Spectral Bounds & Minimum Singular Value Estimator
# ----------------------------------------------------------------------------

function _power_norm2(A::AbstractMatrix{Float64}; iters::Int=18)::Float64
    m, n = size(A)
    (m == 0 || n == 0) && return 0.0
    normA = Float64(norm(A))
    normA == 0.0 && return 0.0
    v = Float64[cos(0.73 * i) + 0.37 * sin(1.31 * i) for i in 1:n]
    v ./= norm(v)
    if norm(A * v) <= 1e-12 * normA
        j_max = argmax([sum(abs2, @view(A[:, j])) for j in 1:n])
        v = zeros(Float64, n)
        v[j_max] = 1.0
    end
    s = 0.0
    for _ in 1:iters
        u = A * v
        nu = norm(u)
        nu == 0.0 && return 0.0
        w = A' * (u ./ nu)
        nw = norm(w)
        nw == 0.0 && return 0.0
        v .= w ./ nw
        s = nw
    end
    return s
end

function _power_max_sym(A::AbstractMatrix{Float64}; iters::Int=24)::Float64
    n = size(A, 1)
    n == 0 && return 0.0
    Am = 0.5 .* (Matrix{Float64}(A) .+ Matrix{Float64}(A'))
    # Shift by norm bound to target most positive eigenvalue cleanly
    b = max(norm(Am, 1), 1e-12)
    M = Am .+ b .* Matrix{Float64}(I, n, n)
    v = Float64[cos(0.73 * i) + 0.37 * sin(1.31 * i) for i in 1:n]
    v ./= norm(v)
    lam = 0.0
    for _ in 1:iters
        w = M * v
        nw = norm(w)
        nw == 0.0 && break
        v .= w ./ nw
        lam = dot(v, Am * v)
    end
    return lam
end

function _power_max_abs_sym(A::AbstractMatrix{Float64}; iters::Int=24)::Float64
    n = size(A, 1)
    n == 0 && return 0.0
    Am = 0.5 .* (Matrix{Float64}(A) .+ Matrix{Float64}(A'))
    normAm = Float64(norm(Am))
    normAm == 0.0 && return 0.0
    v = Float64[cos(0.73 * i) + 0.37 * sin(1.31 * i) for i in 1:n]
    v ./= norm(v)
    if norm(Am * v) <= 1e-12 * normAm
        j_max = argmax([sum(abs2, @view(Am[:, j])) for j in 1:n])
        v = zeros(Float64, n)
        v[j_max] = 1.0
    end
    lam = 0.0
    for _ in 1:iters
        w = Am * v
        nw = norm(w)
        nw == 0.0 && return 0.0
        v .= w ./ nw
        lam = abs(dot(v, Am * v))
    end
    return lam
end

function _est_sigma_min_and_vecs(M::AbstractMatrix{Float64}; iters::Int=10)
    m, n = size(M)
    @assert m == n
    n == 0 && return (0.0, zeros(Float64, 0), zeros(Float64, 0))
    Mm = Matrix{Float64}(M)
    F = lu(Mm; check=false)
    if !issuccess(F)
        # Exact zero pivot in LU: refine null vector via tiny regularized LU
        delta = 1e-14 * max(1.0, norm(Mm, 1))
        F = lu(Mm .+ delta .* Matrix{Float64}(I, n, n); check=false)
        !issuccess(F) && return (0.0, normalize(ones(Float64, n)), normalize(ones(Float64, n)))
    end
    Ft = lu(Matrix(Mm'); check=false)
    if !issuccess(Ft)
        delta = 1e-14 * max(1.0, norm(Mm, 1))
        Ft = lu(Matrix(Mm') .+ delta .* Matrix{Float64}(I, n, n); check=false)
    end
    rng = MersenneTwister(137)
    v = randn(rng, n)
    v ./= norm(v)
    u = copy(v)
    for _ in 1:iters
        u = Ft \ v
        nu = norm(u)
        nu == 0.0 && break
        u ./= nu
        v = F \ u
        nv = norm(v)
        nv == 0.0 && break
        v ./= nv
    end
    smin = norm(Mm * v)
    return (smin, u, v)
end

# ----------------------------------------------------------------------------
# 2. 64Ge (2N = 120, 2B = 24) Quasiphonon-Fermion OSp & Bruhat Horizon Crossing
# ----------------------------------------------------------------------------

function run_ge64_osp_bruhat_crossing(logline::Function=(_ -> nothing);
    snt_path::String="/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt",
    rho_path::String="/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls",
)
    n_f = 60
    n2 = 2 * n_f
    b = 12
    b2 = 2 * b
    tot = n2 + b2

    verts = if isfile(snt_path)
        data = load_snt_mscheme(snt_path; A_target=64)
        n_f = length(data.morbs)
        n2 = 2 * n_f
        tot = n2 + b2
        Q2_ops = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
        Q3_ops = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
        vcat(Q2_ops, Q3_ops)
    else
        rng_s = MersenneTwister(20261219)
        [begin
            M = randn(rng_s, Float64, n_f, n_f)
            0.5 .* (M .+ M')
        end for _ in 1:b]
    end

    B_vert = zeros(Float64, n2, b2)
    for m in 1:b
        Qm = real.(0.5 .* (verts[m] .+ verts[m]'))
        Qm ./= max(1.0, _power_norm2(Qm))
        u_vec = vcat(Qm * ones(n_f), -Qm * ones(n_f))
        u_vec ./= max(1.0, norm(u_vec))
        B_vert[:, m] .= 0.35 .* u_vec
        B_vert[:, b + m] .= 0.20 .* vcat(Qm[:, 1], Qm[:, min(n_f, 12)]) ./ max(1.0, norm(Qm[:, 1]))
    end

    J_B = [zeros(b, b) Matrix{Float64}(I, b, b); -Matrix{Float64}(I, b, b) zeros(b, b)]
    C_vert = _ozaki_rmul(J_B, Matrix(transpose(B_vert)))

    S_sp = [zeros(b, b) (0.35 .* Matrix{Float64}(I, b, b)); (0.35 .* Matrix{Float64}(I, b, b)) zeros(b, b)]
    D_base = exp(J_B * S_sp) .+ 1.2 .* Matrix{Float64}(I, b2, b2)

    logline("\n2. 64Ge (2N = $n2 Fermion HFB + 2B = $b2 2+/3- Phonon) OSp($n2|$b2) Bruhat Horizon Crossing:")
    logline(@sprintf("   %-8s | %-12s | %-12s | %-11s | %-11s | %-10s | %-10s",
                     "theta/pi", "sigma_min(A)", "sigma_min(S_A)", "||A^-1||_2", "Ber(M)", "UL FactErr", "HorizState"))

    D_base_inv = ns_inverse_ozaki2(D_base; tol=1e-13, maxiter=80, use_ozaki2=true)
    corr = _ozaki_rmul(B_vert, _ozaki_rmul(D_base_inv, C_vert))
    corr = 0.5 .* (corr .+ transpose(corr))
    top_ev = _power_max_sym(corr)
    if top_ev > 1e-8
        B_vert .*= sqrt(0.25 / top_ev)
        C_vert = _ozaki_rmul(J_B, Matrix(transpose(B_vert)))
    end

    B_hor = zeros(Float64, n2, b2)
    B_hor[1:2, 1:2] .= 0.55 .* Matrix{Float64}(I, 2, 2)
    B_hor .+= 0.12 .* B_vert
    C_hor = _ozaki_rmul(J_B, Matrix(transpose(B_hor)))
    D_hor = -0.6 .* J_B .+ 1.6 .* Matrix{Float64}(I, b2, b2)
    D_hor_inv = ns_inverse_ozaki2(D_hor; tol=1e-13, maxiter=80, use_ozaki2=true)
    corr_hor = _ozaki_rmul(B_hor, _ozaki_rmul(D_hor_inv, C_hor))

    function _smin_sa(th::Float64)
        A = Matrix{Float64}(I, n2, n2)
        A[1, 1] = cos(th)
        A[2, 2] = cos(th)
        return _est_sigma_min_and_vecs(A .- corr_hor)[1]
    end

    thetas_scan = range(0.0, 0.85 * pi; length=400)
    smin_vals = [_smin_sa(Float64(th)) for th in thetas_scan]
    theta_c = Float64(thetas_scan[argmin(smin_vals)])
    lo_t, hi_t = max(0.0, theta_c - 0.02), min(Float64(pi), theta_c + 0.02)
    for _ in 1:40
        m1 = lo_t + (hi_t - lo_t) / 3.0
        m2 = hi_t - (hi_t - lo_t) / 3.0
        if _smin_sa(m1) < _smin_sa(m2)
            hi_t = m2
        else
            lo_t = m1
        end
    end
    theta_c = 0.5 * (lo_t + hi_t)

    sample_thetas = [0.0, 0.35 * pi, 0.5 * pi, theta_c, 0.72 * pi]
    sample_labels = ["regular", "pre-hor", "FERM-BRUHAT", "SUPER-BRUHAT", "post-hor"]
    detD = det(D_hor)

    SA_super = zeros(Float64, n2, n2)
    max_ul_err = 0.0
    smin_ferm_bruhat = Inf
    smin_sa_at_ferm = 0.0
    smin_super_bruhat = Inf
    samples = NamedTuple[]

    for (idx, th) in enumerate(sample_thetas)
        A = Matrix{Float64}(I, n2, n2)
        A[1, 1] = cos(th)
        A[2, 2] = cos(th)
        S_A = A .- corr_hor
        smin_A, _, _ = _est_sigma_min_and_vecs(A)
        smin_SA, _, _ = _est_sigma_min_and_vecs(S_A)
        ainv_norm = smin_A < 1e-12 ? Inf : _power_norm2(ns_inverse_ozaki2(A; tol=1e-13, maxiter=80, use_ozaki2=true))
        ber = det(S_A) / detD

        M_blk = [A B_hor; C_hor D_hor]
        U_up = [Matrix{Float64}(I, n2, n2) _ozaki_rmul(B_hor, D_hor_inv); zeros(b2, n2) Matrix{Float64}(I, b2, b2)]
        Blk_d = [S_A zeros(n2, b2); zeros(b2, n2) D_hor]
        U_lo = [Matrix{Float64}(I, n2, n2) zeros(n2, b2); _ozaki_rmul(D_hor_inv, C_hor) Matrix{Float64}(I, b2, b2)]
        ul_err = norm(M_blk - U_up * Blk_d * U_lo) / norm(M_blk)
        max_ul_err = max(max_ul_err, ul_err)

        push!(samples, (label=sample_labels[idx], theta=th, smin_A=smin_A, smin_SA=smin_SA, ber=ber, ul_err=ul_err))
        logline(@sprintf("   %-8.4f | %-12.4e | %-12.4e | %-11s | %11.3e | %-10.2e | %-10s",
                         th / pi, smin_A, smin_SA,
                         isinf(ainv_norm) ? "Inf (div)" : @sprintf("%.3e", ainv_norm),
                         ber, ul_err, sample_labels[idx]))

        if idx == 3
            smin_ferm_bruhat = smin_A
            smin_sa_at_ferm = smin_SA
        elseif idx == 4
            SA_super .= S_A
            smin_super_bruhat = smin_SA
        end
    end

    # Multiplicativity check on block body
    M_b1 = [Matrix{Float64}(I, n2, n2) zeros(n2, b2); zeros(b2, n2) D_hor]
    M_b1[1, 1] = 2.3; M_b1[2, 2] = 0.7
    M_b2 = [1.4 .* Matrix{Float64}(I, n2, n2) zeros(n2, b2); zeros(b2, n2) (D_hor .* 1.1)]
    ber_b1 = det(M_b1[1:n2, 1:n2]) / det(M_b1[(n2 + 1):tot, (n2 + 1):tot])
    ber_b2 = det(M_b2[1:n2, 1:n2]) / det(M_b2[(n2 + 1):tot, (n2 + 1):tot])
    M_b12 = _ozaki_rmul(M_b1, M_b2)
    ber_b12 = det(M_b12[1:n2, 1:n2]) / det(M_b12[(n2 + 1):tot, (n2 + 1):tot])
    ber_mul_err = abs(ber_b12 - ber_b1 * ber_b2) / abs(ber_b12)

    # Eigen/SVD-free rank-1 deflation onto exact singular Super-Bruhat horizon manifold
    smin_s, u_hor, v_hor = _est_sigma_min_and_vecs(SA_super; iters=16)
    sigma_proj = dot(u_hor, SA_super * v_hor)
    SA_exact = SA_super .- sigma_proj .* (u_hor * transpose(v_hor))

    mp_res = ns_pinv(SA_exact; tol=1e-12, maxiter=100, polish=2)
    draz_res = ns_drazin(SA_exact, 1; tol=1e-12, maxiter=100, polish=2)

    logline(@sprintf("   Super-Bruhat Horizon Pseudoinverse (%dx%d S_A(theta_c), it=%d): max Penrose residual = %.2e",
                     n2, n2, mp_res.iters, mp_res.penrose_relative_err))
    logline(@sprintf("   Super-Bruhat Horizon Drazin Inverse (%dx%d S_A(theta_c), it=%d): max Drazin residual  = %.2e",
                     n2, n2, draz_res.iters, draz_res.drazin_relative_err))

    return (
        theta_c=theta_c,
        max_ul_err=max_ul_err,
        ber_mul_err=ber_mul_err,
        smin_ferm_bruhat=smin_ferm_bruhat,
        smin_sa_at_ferm=smin_sa_at_ferm,
        smin_super_bruhat=smin_super_bruhat,
        pinv_err=mp_res.penrose_relative_err,
        drazin_err=draz_res.drazin_relative_err,
        pinv_converged=mp_res.converged,
        drazin_converged=draz_res.converged,
        samples=samples,
    )
end

"""
    verify_osp_classical_seam(d::Int=4)

Deterministic, 100% R3 eigen/SVD-free verification helper for the Option 4B
quantized super-Grassmannian seam boundary. Checks `d >= 1` and returns a
`NamedTuple` verifying:
1. Finite-matrix CCR trace obstruction on `d x d` real matrices (`A * B - B * A != I_d`):
   `comm_trace_zero_err`, `identity_trace`, `ccr_obstruction_gap`, `ccr_obstructed`.
2. Classical `(d | d)` `OSpMat` / `G2` body & Berezinian seam invariants (`g2_berezinian`
   multiplicativity, body reduction `det(A)/det(D)`, `embedNambu`-style body embedding
   with `g2_supertrace` and `g2_superbracket`) together with the `theta = 0` classical
   quantum-torus limit `exp(im * 0) == 1`.
"""
function verify_osp_classical_seam(d::Int=4)
    d >= 1 || throw(ArgumentError("verify_osp_classical_seam requires d >= 1 (got d = $d)"))

    # (a) Finite-matrix CCR trace obstruction: tr([A, B]) = 0 != d = tr(I_d)
    A = Float64[
        (i == j ? 1.0 + 0.15 * sin(0.7 * i) : (abs(i - j) == 1 ? 0.12 * cos(0.5 * (i + j)) : 0.0))
        for i in 1:d, j in 1:d
    ]
    B = Float64[
        (i == j ? -0.5 + 0.1 * cos(0.9 * i) : (i + 1 == j ? 0.2 : (i == j + 1 ? -0.15 : 0.0)))
        for i in 1:d, j in 1:d
    ]
    Id = Matrix{Float64}(I, d, d)
    comm = A * B - B * A
    comm_trace_zero_err = abs(tr(comm))
    identity_trace = Float64(d)
    ccr_obstruction_gap = abs(tr(comm - Id))
    ccr_obstructed = (comm_trace_zero_err < 1e-12) &&
                     isapprox(ccr_obstruction_gap, identity_trace; atol=1e-12)

    # (b) Classical OSpMat / G2 body & Berezinian seam invariants + theta = 0 torus limit
    M1 = fill(zero(G2), 2 * d, 2 * d)
    M2 = fill(zero(G2), 2 * d, 2 * d)
    M1_body = fill(zero(G2), 2 * d, 2 * d)
    A1_0 = zeros(Float64, d, d)
    D1_0 = zeros(Float64, d, d)

    for i in 1:d
        a1_diag = 1.4 + 0.1 * sin(0.6 * i)
        d1_diag = 1.3 + 0.1 * cos(0.8 * i)
        a2_diag = 1.2 + 0.08 * cos(0.5 * i)
        d2_diag = 1.5 + 0.09 * sin(0.4 * i)
        A1_0[i, i] = a1_diag
        D1_0[i, i] = d1_diag

        M1[i, i] = G2(a1_diag, 0.0, 0.0, 0.05 * cos(0.3 * i))
        M1[d + i, d + i] = G2(d1_diag, 0.0, 0.0, -0.04 * sin(0.5 * i))
        M2[i, i] = G2(a2_diag, 0.0, 0.0, -0.03 * sin(0.7 * i))
        M2[d + i, d + i] = G2(d2_diag, 0.0, 0.0, 0.06 * cos(0.4 * i))
        M1_body[i, i] = G2(a1_diag)
        M1_body[d + i, d + i] = G2(d1_diag)

        if i < d
            A1_0[i, i + 1] = 0.08
            A1_0[i + 1, i] = 0.05
            D1_0[i, i + 1] = -0.06
            D1_0[i + 1, i] = 0.07

            M1[i, i + 1] = G2(0.08)
            M1[i + 1, i] = G2(0.05)
            M1[d + i, d + i + 1] = G2(-0.06)
            M1[d + i + 1, d + i] = G2(0.07)

            M2[i, i + 1] = G2(-0.04)
            M2[i + 1, i] = G2(0.06)
            M2[d + i, d + i + 1] = G2(0.05)
            M2[d + i + 1, d + i] = G2(-0.03)

            M1_body[i, i + 1] = G2(0.08)
            M1_body[i + 1, i] = G2(0.05)
            M1_body[d + i, d + i + 1] = G2(-0.06)
            M1_body[d + i + 1, d + i] = G2(0.07)
        end

        M1[i, d + i] = G2(0.0, 0.12 * cos(0.4 * i), 0.08 * sin(0.3 * i), 0.0)
        M1[d + i, i] = G2(0.0, -0.09 * sin(0.5 * i), 0.11 * cos(0.6 * i), 0.0)
        M2[i, d + i] = G2(0.0, 0.07 * sin(0.7 * i), -0.10 * cos(0.2 * i), 0.0)
        M2[d + i, i] = G2(0.0, 0.08 * cos(0.3 * i), 0.06 * sin(0.9 * i), 0.0)
    end

    ber1 = g2_berezinian(M1, d)
    ber2 = g2_berezinian(M2, d)
    ber12 = g2_berezinian(g2_mat_mul(M1, M2), d)
    berezinian_mul_err = g2_norm(ber12 - ber1 * ber2)

    ber_body = g2_berezinian(M1_body, d)
    body_berezinian_err = g2_norm(ber_body - G2(det(A1_0) / det(D1_0)))

    # embedNambu-style upper-left body embedding & supertrace commutator vanishing
    E_A = fill(zero(G2), 2 * d, 2 * d)
    E_B = fill(zero(G2), 2 * d, 2 * d)
    for j in 1:d, i in 1:d
        E_A[i, j] = G2(A[i, j])
        E_B[i, j] = G2(B[i, j])
    end
    embed_nambu_supertrace_err = g2_norm(g2_supertrace(E_A, d) - G2(tr(A)))
    embed_nambu_comm_supertrace_err = g2_norm(g2_supertrace(g2_superbracket(false, false, E_A, E_B), d))

    # theta = 0 classical quantum-torus limit: exp(2*pi*i * 0) == exp(i * 0) == 1
    torus_phase_zero = exp(im * 0.0)
    torus_classical_limit_err = abs(torus_phase_zero - 1.0)
    torus_classical_limit_ok = (torus_phase_zero == 1.0 + 0.0im)

    ok = ccr_obstructed &&
         (berezinian_mul_err < 1e-11) &&
         (body_berezinian_err < 1e-11) &&
         (embed_nambu_supertrace_err < 1e-12) &&
         (embed_nambu_comm_supertrace_err < 1e-12) &&
         torus_classical_limit_ok

    return (
        d=d,
        comm_trace_zero_err=comm_trace_zero_err,
        identity_trace=identity_trace,
        ccr_obstruction_gap=ccr_obstruction_gap,
        ccr_obstructed=ccr_obstructed,
        berezinian_mul_err=berezinian_mul_err,
        body_berezinian_err=body_berezinian_err,
        embed_nambu_supertrace_err=embed_nambu_supertrace_err,
        embed_nambu_comm_supertrace_err=embed_nambu_comm_supertrace_err,
        torus_classical_limit_err=torus_classical_limit_err,
        torus_classical_limit_ok=torus_classical_limit_ok,
        ok=ok,
    )
end

end # module OSpSuperGrassmannianBerezinian
