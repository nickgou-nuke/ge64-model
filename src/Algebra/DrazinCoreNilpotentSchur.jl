# SPDX-License-Identifier: Apache-2.0
"""
    DrazinCoreNilpotentSchur

SVD-free, pure-GEMM (Newton–Schulz) implementation of:
1. Moore–Penrose projectors (`P_range = A * A⁺`, `P_ker = I - A⁺ * A`) via
   `X₀ = α Aᵀ`, `X_{t+1} = X_t (2I - A X_t)`.
2. Drazin core–nilpotent split (`P_D = A * A^D`, `Q_D = I - A * A^D`) via a range-seeded
   Schulz iteration in the self-adjoint case, and a Cline–Greville construction otherwise.
   The reported Drazin equations and nilpotent residual are numerical checks, not convergence
   guarantees for arbitrary inputs.
3. Drazin Schur expression `S_A = D - C * A₀^D * B`; the returned block-LDU residual
   checks reconstruction and is zero only under the required range-compatibility conditions.
"""
module DrazinCoreNilpotentSchur

using LinearAlgebra

if !isdefined(@__MODULE__, :CayleyIMSRG2)
    include(joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
end
using .CayleyIMSRG2: ozaki2_complex_mul

export ns_pinv,
       ns_drazin,
       drazin_schur_newton_schulz

@inline _mm(A::AbstractMatrix, B::AbstractMatrix) =
    ozaki2_complex_mul(Matrix{ComplexF64}(A), Matrix{ComplexF64}(B); use_ozaki2=true)

function _matpow(A::AbstractMatrix{ComplexF64}, p::Int)
    p >= 0 || throw(ArgumentError("matrix power must be nonnegative"))
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix power requires square input"))
    n = size(A, 1)
    result = Matrix{ComplexF64}(I, n, n)
    base = copy(A)
    e = p
    while e > 0
        isodd(e) && (result = _mm(result, base))
        e ÷= 2
        e > 0 && (base = _mm(base, base))
    end
    return result
end

function _schulz_right(A::AbstractMatrix{ComplexF64}, X::AbstractMatrix{ComplexF64};
                       maxiter::Int, tol::Float64)
    m = size(A, 1)
    I_m = Matrix{ComplexF64}(I, m, m)
    rel_diff = Inf
    prev_rel_diff = Inf
    for it in 1:maxiter
        AX = _mm(A, X)
        Xnext = _mm(X, 2.0 .* I_m .- AX)
        if it >= 2
            rel_diff = norm(Xnext .- X) / max(1.0, norm(Xnext))
            if rel_diff <= tol
                return Xnext, it, true, rel_diff
            end
            if prev_rel_diff < 1e-8 && rel_diff > 2.0 * prev_rel_diff
                return X, it - 1, true, prev_rel_diff
            end
            prev_rel_diff = rel_diff
        end
        X = Xnext
    end
    return X, maxiter, false, rel_diff
end

function _safe_norm2_bound(A::AbstractMatrix{<:Number})
    isempty(A) && return 0.0
    return sqrt(Float64(norm(A, 1)) * Float64(norm(A, Inf)))
end

function _est_norm_sq(A::AbstractMatrix{<:Number}; power_iters::Int=12)::Float64
    m, n = size(A)
    v = ones(ComplexF64, n); v ./= norm(v)
    s2 = 0.0
    for _ in 1:power_iters
        u = A * v
        nu = norm(u)
        nu == 0.0 && return 0.0
        w = A' * (u ./ nu)
        nw = norm(w)
        nw == 0.0 && return 0.0
        v .= w ./ nw
        s2 = nw * nu
    end
    return s2
end

"""
    ns_pinv(A; tol=1e-12, maxiter=80, polish=2)

SVD-free Moore–Penrose pseudoinverse via Newton–Schulz `X_{t+1} = X_t (2I - A X_t)`
seeded at `X₀ = α A*`, with a conservative induced-norm scale
`α = 1 / (1.05 * ‖A‖₁ ‖A‖∞)`. `converged` is decided from the normalized
four Penrose residuals, not from a small iterate difference alone.
Returns the pseudoinverse candidate, range/kernel projectors, iteration and Penrose residuals,
plus a `converged` flag based on the normalized Penrose residuals.
"""
function ns_pinv(A::AbstractMatrix{<:Number}; tol::Float64=1e-12, maxiter::Int=80, polish::Int=2)
    m, n = size(A)
    A_c = ComplexF64.(A)
    normA = norm(A_c)
    if normA == 0.0
        return (
            A_plus = zeros(ComplexF64, n, m),
            P_range = zeros(ComplexF64, m, m),
            P_ker = Matrix{ComplexF64}(I, n, n),
            iters = 0, converged = true, penrose_err = 0.0,
            iteration_residual = 0.0, penrose_relative_err = 0.0,
        )
    end
    s2_bound = max(_est_norm_sq(A_c; power_iters=12), eps(Float64))
    alpha = 1.0 / (1.05 * s2_bound)
    X = alpha .* Matrix(A_c')
    I_m = Matrix{ComplexF64}(I, m, m)
    X, iters, _, iteration_residual = _schulz_right(A_c, X; maxiter=maxiter, tol=tol)
    for _ in 1:polish
        AX = _mm(A_c, X)
        X = _mm(X, 2.0 .* I_m .- AX)
    end
    P_range = _mm(A_c, X)
    XA = _mm(X, A_c)
    P_ker = Matrix{ComplexF64}(I, n, n) .- XA
    p1 = norm(_mm(P_range, A_c) - A_c)
    p2 = norm(_mm(XA, X) - X)
    p3 = norm(P_range - P_range')
    p4 = norm(XA - XA')
    penrose_scale = max(
        p1 / max(1.0, norm(A_c)),
        p2 / max(1.0, norm(X)),
        p3 / max(1.0, norm(P_range)),
        p4 / max(1.0, norm(XA)),
    )
    return (A_plus=X, P_range=P_range, P_ker=P_ker, iters=iters,
            converged=(penrose_scale <= tol), iteration_residual=iteration_residual,
            penrose_err=max(p1, p2, p3, p4), penrose_relative_err=penrose_scale)
end

"""
    ns_drazin(A, k; tol=1e-12, maxiter=100, polish=2)

SVD-free Drazin inverse candidate `A^D` for a supplied index `k ≥ 1`. The self-adjoint
branch uses a range seed and a Schulz iteration; the non-self-adjoint branch uses the
Cline–Greville expression `A^k (A^{2k+1})^+ A^k`, with the pseudoinverse itself computed
by the iterative routine above. Convergence is not unconditional: `converged` reports the
normalized Drazin-equation and nilpotent-residual checks for this input.
"""
function ns_drazin(A::AbstractMatrix{<:Number}, k::Int; tol::Float64=1e-12, maxiter::Int=100, polish::Int=2)
    m, n = size(A)
    m == n || throw(DimensionMismatch("Drazin inverse requires square matrix"))
    k >= 1 || throw(ArgumentError("Index k must be >= 1"))
    A_c = ComplexF64.(A)
    Ak = _matpow(A_c, k)
    if norm(Ak) == 0.0
        Z = zeros(ComplexF64, n, n)
        return (
            A_D = Z, P_D = Z, Q_D = Matrix{ComplexF64}(I, n, n),
            core = Z, radical = A_c, radical_pow_err = norm(Ak), drazin_err = 0.0,
            drazin_relative_err = 0.0, radical_relative_err = 0.0,
            converged = true, iters = 0,
        )
    end
    # Direct range-Schulz is used only for self-adjoint A, where A^(l+1) is
    # positive semidefinite for odd l. General nonnormal inputs use Cline–Greville.
    is_selfadjoint = norm(A_c - A_c') <= 1e-12 * max(1.0, norm(A_c))
    A_D, converged, iters = if is_selfadjoint
        l = isodd(k) ? k : k + 1
        Al = _matpow(A_c, l)
        AAl = _mm(A_c, Al)
        s_max_bound = _safe_norm2_bound(AAl)
        alpha = s_max_bound == 0.0 ? 0.0 : 1.0 / (1.05 * s_max_bound)
        X = alpha .* Al
        I_n = Matrix{ComplexF64}(I, n, n)
        X, its, ok, _ = _schulz_right(A_c, X; maxiter=maxiter, tol=tol)
        for _ in 1:polish
            X = _mm(X, 2.0 .* I_n .- _mm(A_c, X))
        end
        (X, ok, its)
    else
        A2k1 = _mm(_mm(Ak, Ak), A_c)
        mp = ns_pinv(A2k1; tol=tol, maxiter=maxiter, polish=polish)
        (_mm(_mm(Ak, mp.A_plus), Ak), mp.converged, mp.iters)
    end

    P_D = _mm(A_c, A_D)
    Q_D = Matrix{ComplexF64}(I, n, n) .- P_D
    core = _mm(A_c, P_D)
    radical = _mm(A_c, Q_D)
    Ak1 = _matpow(A_c, k + 1)
    d1 = norm(_mm(Ak1, A_D) - Ak)
    d2 = norm(_mm(_mm(A_D, A_c), A_D) - A_D)
    AD_A = _mm(A_D, A_c)
    A_AD = _mm(A_c, A_D)
    d3 = norm(A_AD - AD_A)
    rad_err = norm(_matpow(radical, k))
    drazin_err = max(d1, d2, d3)
    drazin_scale = max(1.0, norm(Ak), norm(A_D), norm(AD_A), norm(A_AD))
    radical_scale = max(1.0, norm(A_c)^k)
    drazin_relative_err = drazin_err / drazin_scale
    radical_relative_err = rad_err / radical_scale
    return (
        A_D = A_D, P_D = P_D, Q_D = Q_D,
        core = core, radical = radical,
        radical_pow_err = rad_err, drazin_err = drazin_err,
        drazin_relative_err = drazin_relative_err,
        radical_relative_err = radical_relative_err,
        converged = drazin_relative_err <= tol && radical_relative_err <= tol,
        iters = iters,
    )
end

"""
    drazin_schur_newton_schulz(A0, B, C, D, k; tol=1e-12, maxiter=100)

Forms the Drazin Schur expression `S_A = D - C * A0^D * B` for a square block `A0`.
The computed block-LDU residual measures reconstruction error; exact reconstruction requires
range compatibility (in particular, `A0 * A0^D * B = B` and `C * A0^D * A0 = C`).
The returned `converged` flag includes both the Drazin residual checks and the normalized
block reconstruction residual.
"""
function drazin_schur_newton_schulz(
    A0::AbstractMatrix{<:Number},
    B::AbstractMatrix{<:Number},
    C::AbstractMatrix{<:Number},
    D::AbstractMatrix{<:Number},
    k::Int;
    tol::Float64=1e-12,
    maxiter::Int=100,
)
    dres = ns_drazin(A0, k; tol=tol, maxiter=maxiter)
    A_D = dres.A_D
    Cc, Bc, Dc = ComplexF64.(C), ComplexF64.(B), ComplexF64.(D)
    S_A = Dc .- _mm(_mm(Cc, A_D), Bc)
    n0 = size(A0, 1)
    nd = size(D, 1)
    I0 = Matrix{ComplexF64}(I, n0, n0)
    Id = Matrix{ComplexF64}(I, nd, nd)
    Z0d = zeros(ComplexF64, n0, nd)
    Zd0 = zeros(ComplexF64, nd, n0)
    L = vcat(hcat(I0, Z0d), hcat(_mm(Cc, A_D), Id))
    M = vcat(hcat(ComplexF64.(A0), Z0d), hcat(Zd0, S_A))
    U = vcat(hcat(I0, _mm(A_D, Bc)), hcat(Zd0, Id))
    full_M = vcat(hcat(ComplexF64.(A0), Bc), hcat(Cc, Dc))
    ldu_err = norm(full_M - _mm(_mm(L, M), U))
    ldu_relative_err = ldu_err / max(1.0, norm(full_M))
    return (
        S_A = S_A,
        A_D = A_D,
        P_D = dres.P_D,
        Q_D = dres.Q_D,
        drazin_err = dres.drazin_err,
        drazin_relative_err = dres.drazin_relative_err,
        ldu_err = ldu_err,
        ldu_relative_err = ldu_relative_err,
        converged = dres.converged && ldu_relative_err <= tol,
        iters = dres.iters,
        radical_pow_err = dres.radical_pow_err,
    )
end

end # module DrazinCoreNilpotentSchur
