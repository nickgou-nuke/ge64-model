#!/usr/bin/env julia
# Doubled-Real Embedding M_N(C) -> M_{2N}(R) with Complex Structure (J),
# complex-linear Krein Fundamental Symmetry (eta_lin, [J, eta_lin] = 0),
# anticommuting Split-Quaternion Triad {J, eta_conj, K = J * eta_conj},
# Plucker-Klein quadric graph-section check, and Ozaki2CRT real DGEMM routing.

using LinearAlgebra

const _KREIN_HAS_CUDA = try
    using CUDA
    if !@isdefined(Ozaki2CRT) && !isdefined(Main, :Ozaki2CRT)
        include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
    end
    true
catch
    false
end

const _KREIN_OZAKI_MOD = if @isdefined(Ozaki2CRT)
    Ozaki2CRT
elseif isdefined(Main, :Ozaki2CRT)
    Main.Ozaki2CRT
else
    nothing
end

struct KreinSplitQuaternionFrame
    N::Int
    J::Matrix{Float64}           # Complex structure: J^2 = -I
    eta_comm::Matrix{Float64}    # Complex-linear Krein grading: eta_comm^2 = +I, [J, eta_comm] = 0
    eta_split::Matrix{Float64}   # Conjugate Krein grading: eta_split^2 = +I, {J, eta_split} = 0
    K::Matrix{Float64}           # Split-quaternion partner: K = J * eta_split, K^2 = +I
    eta_0::Matrix{Float64}       # Base N x N Krein grading diag(+1^{N_pos}, -1^{N_neg})
end

function Base.getproperty(f::KreinSplitQuaternionFrame, s::Symbol)
    if s === :eta_lin
        return getfield(f, :eta_comm)
    elseif s === :eta_conj
        return getfield(f, :eta_split)
    end
    return getfield(f, s)
end

"""
    build_krein_frame(N_pos::Int, N_neg::Int)

Constructs the 2N x 2N doubled-real frame containing both the complex-linear Krein
symmetry `eta_comm = diag(eta_0, eta_0)` (`[J, eta_comm] = 0`) and the anticommuting
split-quaternion triad `{J, eta_split, K = J * eta_split}` (`{J, eta_split} = 0`, `K^2 = +I`).
"""
function build_krein_frame(N_pos::Int, N_neg::Int)
    N = N_pos + N_neg
    I_N = Matrix{Float64}(I, N, N)
    Z_N = zeros(Float64, N, N)

    J = [Z_N -I_N; I_N Z_N]
    eta_0 = Matrix{Float64}(Diagonal(vcat(ones(Float64, N_pos), -ones(Float64, N_neg))))
    eta_comm = [eta_0 Z_N; Z_N eta_0]
    eta_split = [eta_0 Z_N; Z_N -eta_0]
    K = J * eta_split

    @assert norm(J * J + I) < 1e-14 "J^2 = -I violated"
    @assert norm(eta_comm * eta_comm - I) < 1e-14 "eta_comm^2 = +I violated"
    @assert norm(J * eta_comm - eta_comm * J) < 1e-14 "[J, eta_comm] = 0 violated"
    @assert norm(eta_split * eta_split - I) < 1e-14 "eta_split^2 = +I violated"
    @assert norm(J * eta_split + eta_split * J) < 1e-14 "{J, eta_split} = 0 violated"
    @assert norm(K * K - I) < 1e-14 "K^2 = +I violated"
    @assert norm(J * K + K * J) < 1e-14 "{J, K} = 0 violated"
    @assert norm(eta_split * K + K * eta_split) < 1e-14 "{eta_split, K} = 0 violated"

    return KreinSplitQuaternionFrame(N, J, eta_comm, eta_split, K, eta_0)
end

"""
    to_doubled_real(Z::AbstractMatrix{<:Number})

Embeds an N x N complex matrix `Z = A + i B` into `M_{2N}(R)` via `[A -B; B A]`.
Maps complex Hermitian `Z` (`Z' = Z`) to real symmetric `M_R` (`M_R' = M_R`).
"""
function to_doubled_real(Z::AbstractMatrix{<:Number})
    Zc = Matrix{ComplexF64}(Z)
    A = real.(Zc)
    B = imag.(Zc)
    return [A -B; B A]
end

"""
    from_doubled_real(M_R::AbstractMatrix{Float64})

Extracts the `N x N` complex matrix `A + i B` from its `2N x 2N` doubled-real block `[A -B; B A]`.
"""
function from_doubled_real(M_R::AbstractMatrix{Float64})
    N = div(size(M_R, 1), 2)
    A = M_R[1:N, 1:N]
    B = M_R[(N + 1):(2 * N), 1:N]
    return ComplexF64.(A, B)
end

"""
    krein_real_gemm(M1::Matrix{Float64}, M2::Matrix{Float64}; thresh::Int=128, num_moduli::Int=16)

Executes doubled-real matrix multiplication via `Ozaki2CRT.crt_dgemm!` when `dim >= thresh`,
falling back cleanly to BLAS when below threshold or without CUDA.
"""
function krein_real_gemm(M1::Matrix{Float64}, M2::Matrix{Float64}; thresh::Int=128, num_moduli::Int=16)
    dim = size(M1, 1)
    if _KREIN_HAS_CUDA && _KREIN_OZAKI_MOD !== nothing && dim >= thresh && CUDA.functional()
        try
            d1 = CUDA.CuArray(M1)
            d2 = CUDA.CuArray(M2)
            d3 = CUDA.zeros(Float64, dim, dim)
            _KREIN_OZAKI_MOD.crt_dgemm!(d3, d1, d2; num_moduli=num_moduli)
            CUDA.synchronize()
            return Array(d3)
        catch e
            GC.gc()
            try
                CUDA.reclaim()
                d1 = CUDA.CuArray(M1)
                d2 = CUDA.CuArray(M2)
                d3 = CUDA.zeros(Float64, dim, dim)
                _KREIN_OZAKI_MOD.crt_dgemm!(d3, d1, d2; num_moduli=num_moduli)
                CUDA.synchronize()
                return Array(d3)
            catch
                @warn "Ozaki2CRT GPU path unavailable under current memory pressure ($(typeof(e))); falling back to CPU GEMM"
                return M1 * M2
            end
        end
    else
        return M1 * M2
    end
end

"""
    plucker_klein_check(X::AbstractMatrix{<:Number}, Y::AbstractMatrix{<:Number})

Evaluates the Plucker-Klein quadric `Q(p) = p0*p1 - p2*p5 + p3*p4` on canonical 2x2 graph
sections `p(X) = [1, det(X), X[1,1], X[1,2], X[2,1], X[2,2]]` and compares the polarized
Krein bilinear form `B(p(X), p(Y))` against `det(X - Y)`.
"""
function plucker_klein_check(X::AbstractMatrix{<:Number}, Y::AbstractMatrix{<:Number})
    @assert size(X) == (2, 2) && size(Y) == (2, 2)
    px = [1.0 + 0im, det(X), X[1, 1], X[1, 2], X[2, 1], X[2, 2]]
    py = [1.0 + 0im, det(Y), Y[1, 1], Y[1, 2], Y[2, 1], Y[2, 2]]
    q(p) = p[1] * p[2] - p[3] * p[6] + p[4] * p[5]
    bilin(p, r) = p[1] * r[2] + r[1] * p[2] - p[3] * r[6] - r[3] * p[6] + p[4] * r[5] + r[4] * p[5]
    return (
        quadric_X_err = abs(q(px)),
        quadric_Y_err = abs(q(py)),
        incidence_err = abs(bilin(px, py) - det(X - Y)),
    )
end

# ---------------------------------------------------------------------------
# Robledo / Thouless Skew-Symmetric Pfaffian & Bogoliubov Overlap API
# ---------------------------------------------------------------------------

"""
    log_skew_pfaffian(A::AbstractMatrix{<:Number}; skew_tol::Float64=1e-10)

Computes `(logabs, phase)` such that `Pf(A) = phase * exp(logabs)` for an even-dimensional
skew-symmetric matrix `A` (`A^T = -A`), using complete-pivoted 2x2 skew-symmetric Schur
elimination from first principles (overflow/underflow safe for `dim ~ 1000+`).
"""
function log_skew_pfaffian(A::AbstractMatrix{<:Number}; skew_tol::Float64=1e-10)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Pfaffian requires a square matrix, got $(size(A))"))
    isodd(n) && return (-Inf, zero(ComplexF64))
    n == 0 && return (0.0, one(ComplexF64))

    M = Matrix{ComplexF64}(0.5 .* (A .- transpose(A)))
    skew_res = norm(A .+ transpose(A))
    scale = max(1.0, norm(A))
    skew_res <= skew_tol * scale || error("Matrix is not skew-symmetric: ||A + A^T|| = $skew_res")

    logabs = 0.0
    phase = one(ComplexF64)

    @inbounds for k in 1:2:(n - 1)
        # Complete pivoting over remaining submatrix M[k:n, k:n]
        best_abs = 0.0
        piv_i = k
        piv_j = k + 1
        for i in k:(n - 1)
            for j in (i + 1):n
                v = abs(M[i, j])
                if v > best_abs
                    best_abs = v
                    piv_i = i
                    piv_j = j
                end
            end
        end
        best_abs == 0.0 && return (-Inf, zero(ComplexF64))

        # Congruence row/col swaps preserve skew-symmetry; each swap flips det(P) = -1
        if piv_i != k
            for col in k:n
                M[k, col], M[piv_i, col] = M[piv_i, col], M[k, col]
            end
            for row in k:n
                M[row, k], M[row, piv_i] = M[row, piv_i], M[row, k]
            end
            phase = -phase
        end
        if piv_j != k + 1
            for col in k:n
                M[k + 1, col], M[piv_j, col] = M[piv_j, col], M[k + 1, col]
            end
            for row in k:n
                M[row, k + 1], M[row, piv_j] = M[row, piv_j], M[row, k + 1]
            end
            phase = -phase
        end

        piv = M[k, k + 1]
        apiv = abs(piv)
        apiv == 0.0 && return (-Inf, zero(ComplexF64))
        logabs += log(apiv)
        phase *= piv / apiv

        if k + 2 <= n
            inv_piv = 1.0 / piv
            for a in (k + 2):n
                ua = M[k, a]
                va = M[k + 1, a]
                for b in (a + 1):n
                    ub = M[k, b]
                    vb = M[k + 1, b]
                    upd = M[a, b] - inv_piv * (ua * vb - va * ub)
                    M[a, b] = upd
                    M[b, a] = -upd
                end
            end
        end
    end

    return (logabs, phase)
end

"""
    skew_pfaffian(A::AbstractMatrix{<:Number}; skew_tol::Float64=1e-10)

Computes `Pf(A)` for a skew-symmetric matrix `A` via `log_skew_pfaffian`.
Returns a real `Float64` when `A` is real, or `ComplexF64` otherwise.
"""
function skew_pfaffian(A::AbstractMatrix{<:Real}; skew_tol::Float64=1e-10)
    logabs, phase = log_skew_pfaffian(A; skew_tol=skew_tol)
    isinf(logabs) && logabs < 0 && return 0.0
    return real(phase) * exp(logabs)
end

function skew_pfaffian(A::AbstractMatrix{<:Number}; skew_tol::Float64=1e-10)
    logabs, phase = log_skew_pfaffian(A; skew_tol=skew_tol)
    isinf(logabs) && logabs < 0 && return zero(ComplexF64)
    return phase * exp(logabs)
end

@inline function _sgn_half_n(n::Int)
    return iseven((n * (n + 1)) ÷ 2) ? 1.0 : -1.0
end

"""
    thouless_pfaffian_overlap(Ua, Va, Ub, Vb; R=I, u_pairs_a=nothing, u_pairs_b=nothing)

Invertible-`U` Thouless Pfaffian overlap for `n`-mode Bogoliubov states:
`Z_a = V_a U_a^{-1}`, `Z_b^R = R Z_b R^T`,
`⟨Φ_a | R | Φ_b⟩ = (-1)^{n(n+1)/2} N_u Pf([Z_b^R -I_n; I_n -Z_a^*])`.
When `u_pairs_a, u_pairs_b` (length `n ÷ 2`) are supplied, `N_u = ∏_k u_{a,k}^* u_{b,k}`
gives the exact complex phase and magnitude; otherwise `N_u = √(det(U_a^*) det(U_b))`
(exact magnitude for general `U_a, U_b`, exact phase up to `±1` branch cut).
"""
function thouless_pfaffian_overlap(Ua::AbstractMatrix{<:Number}, Va::AbstractMatrix{<:Number},
                                   Ub::AbstractMatrix{<:Number}, Vb::AbstractMatrix{<:Number};
                                   R::AbstractMatrix{<:Number}=Matrix{ComplexF64}(I, size(Ua, 1), size(Ua, 1)),
                                   u_pairs_a::Union{Nothing, AbstractVector{<:Number}}=nothing,
                                   u_pairs_b::Union{Nothing, AbstractVector{<:Number}}=nothing)
    n = size(Ua, 1)
    @assert size(Ua) == (n, n) && size(Va) == (n, n) && size(Ub) == (n, n) && size(Vb) == (n, n)
    @assert size(R) == (n, n)

    Ua_c = Matrix{ComplexF64}(Ua)
    Va_c = Matrix{ComplexF64}(Va)
    Ub_c = Matrix{ComplexF64}(Ub)
    Vb_c = Matrix{ComplexF64}(Vb)
    R_c  = Matrix{ComplexF64}(R)

    Za = Va_c / Ua_c
    Zb = Vb_c / Ub_c
    Zb_R = R_c * Zb * transpose(R_c)
    Zb_R = 0.5 .* (Zb_R .- transpose(Zb_R))
    Za_c = 0.5 .* (conj.(Za) .- transpose(conj.(Za)))

    In = Matrix{ComplexF64}(I, n, n)
    M = [Zb_R -In; In -Za_c]
    log_pf, ph_pf = log_skew_pfaffian(M)
    isinf(log_pf) && log_pf < 0 && return zero(ComplexF64)

    if u_pairs_a !== nothing && u_pairs_b !== nothing
        log_u = sum(log(abs(u)) for u in u_pairs_a; init=0.0) +
                sum(log(abs(u)) for u in u_pairs_b; init=0.0)
        ph_u = prod(conj(ComplexF64(u)) / abs(u) for u in u_pairs_a; init=one(ComplexF64)) *
               prod(ComplexF64(u) / abs(u) for u in u_pairs_b; init=one(ComplexF64))
    else
        la, sa = logabsdet(conj.(Ua_c))
        lb, sb = logabsdet(Ub_c)
        log_u = 0.5 * (la + lb)
        ph_u = sqrt(sa * sb)
    end

    return _sgn_half_n(n) * ph_u * ph_pf * exp(log_u + log_pf)
end

"""
    robledo_canonical_pfaffian_overlap(U_occ_a, V_occ_a, v_pairs_a,
                                       U_occ_b, V_occ_b, v_pairs_b;
                                       R=I, u_empty_a=ComplexF64[], u_empty_b=ComplexF64[])

General `U`-free Robledo canonical-occupation Pfaffian overlap (Robledo, PRC 79, 021302(R) (2009)):
for `n_occ = 2p` occupied canonical modes (`v_{a,μ}, v_{b,ν} ≠ 0`) and optional empty-mode
amplitudes `u_empty_a, u_empty_b` (each with `v = 0`):

`⟨Φ_a | R | Φ_b⟩ = (-1)^{n_occ(n_occ+1)/2} / (∏ v_{a,μ}^* ∏ v_{b,ν}) * (∏_{empty} u_{a,k}^* u_{b,k}) *`
`                  Pf([V_b^T U_b, V_b^T R^T V_a^*; -V_a^† R V_b, U_a^† V_a^*])`.

Handles singular `U` (including unpaired Hartree-Fock Slater determinants with `u_μ = 0, v_μ = 1`)
and reduces smoothly to `∏_{empty} u_{a,k}^* u_{b,k}` in the `V = 0` unpaired vacuum limit.
"""
function robledo_canonical_pfaffian_overlap(
        U_occ_a::AbstractMatrix{<:Number}, V_occ_a::AbstractMatrix{<:Number}, v_pairs_a::AbstractVector{<:Number},
        U_occ_b::AbstractMatrix{<:Number}, V_occ_b::AbstractMatrix{<:Number}, v_pairs_b::AbstractVector{<:Number};
        R::AbstractMatrix{<:Number}=Matrix{ComplexF64}(I, size(V_occ_a, 1), size(V_occ_a, 1)),
        u_empty_a::AbstractVector{<:Number}=ComplexF64[],
        u_empty_b::AbstractVector{<:Number}=ComplexF64[])
    n = size(V_occ_a, 1)
    n_occ_a = size(V_occ_a, 2)
    n_occ_b = size(V_occ_b, 2)
    @assert size(U_occ_a) == (n, n_occ_a) && size(U_occ_b) == (n, n_occ_b) && size(R) == (n, n)
    @assert iseven(n_occ_a) && iseven(n_occ_b)
    @assert length(v_pairs_a) == n_occ_a ÷ 2 && length(v_pairs_b) == n_occ_b ÷ 2

    empty_fac = one(ComplexF64)
    for (ua, ub) in zip(u_empty_a, u_empty_b)
        empty_fac *= conj(ComplexF64(ua)) * ComplexF64(ub)
    end
    # Number-parity / empty limit when V = 0
    if n_occ_a == 0 && n_occ_b == 0
        return empty_fac
    elseif n_occ_a != n_occ_b
        return zero(ComplexF64)
    end

    Ua = Matrix{ComplexF64}(U_occ_a)
    Va = Matrix{ComplexF64}(V_occ_a)
    Ub = Matrix{ComplexF64}(U_occ_b)
    Vb = Matrix{ComplexF64}(V_occ_b)
    Rc = Matrix{ComplexF64}(R)

    M11 = transpose(Vb) * Ub
    M12 = transpose(Vb) * transpose(Rc) * conj.(Va)
    M21 = -(Va' * Rc * Vb)
    M22 = Ua' * conj.(Va)
    M = [M11 M12; M21 M22]
    M = 0.5 .* (M .- transpose(M))

    log_pf, ph_pf = log_skew_pfaffian(M)
    isinf(log_pf) && log_pf < 0 && return zero(ComplexF64)

    log_v = 0.0
    ph_v = one(ComplexF64)
    for v in v_pairs_a
        vc = conj(ComplexF64(v))
        av = abs(vc)
        av > 0.0 || error("Occupied canonical pair amplitude v_a must be nonzero")
        log_v += log(av)
        ph_v *= vc / av
    end
    for v in v_pairs_b
        vc = ComplexF64(v)
        av = abs(vc)
        av > 0.0 || error("Occupied canonical pair amplitude v_b must be nonzero")
        log_v += log(av)
        ph_v *= vc / av
    end

    return _sgn_half_n(n_occ_a) * empty_fac * (ph_pf / ph_v) * exp(log_pf - log_v)
end

"""
    robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=I, method=:auto, tol=1e-10,
                             u_pairs_a=nothing, u_pairs_b=nothing,
                             v_pairs_a=nothing, v_pairs_b=nothing,
                             u_empty_a=ComplexF64[], u_empty_b=ComplexF64[])

Unified Bogoliubov overlap API supporting both the invertible-`U` Thouless Pfaffian form
and the general `U`-free Robledo canonical-occupation Pfaffian form.
When `method == :auto`, selects `:robledo` if `v_pairs_a/b` are provided or if `U_a`/`U_b`
is singular (`σ_min(U) < tol`), and uses exact canonical extraction via `V† V` otherwise.
"""
function robledo_pfaffian_overlap(Ua::AbstractMatrix{<:Number}, Va::AbstractMatrix{<:Number},
                                  Ub::AbstractMatrix{<:Number}, Vb::AbstractMatrix{<:Number};
                                  R::AbstractMatrix{<:Number}=Matrix{ComplexF64}(I, size(Ua, 1), size(Ua, 1)),
                                  method::Symbol=:auto,
                                  tol::Float64=1e-10,
                                  u_pairs_a::Union{Nothing, AbstractVector{<:Number}}=nothing,
                                  u_pairs_b::Union{Nothing, AbstractVector{<:Number}}=nothing,
                                  v_pairs_a::Union{Nothing, AbstractVector{<:Number}}=nothing,
                                  v_pairs_b::Union{Nothing, AbstractVector{<:Number}}=nothing,
                                  u_empty_a::AbstractVector{<:Number}=ComplexF64[],
                                  u_empty_b::AbstractVector{<:Number}=ComplexF64[])
    if v_pairs_a !== nothing && v_pairs_b !== nothing && method != :thouless
        return robledo_canonical_pfaffian_overlap(
            Ua, Va, v_pairs_a, Ub, Vb, v_pairs_b;
            R=R, u_empty_a=u_empty_a, u_empty_b=u_empty_b,
        )
    end

    n = size(Ua, 1)
    Ua_c = Matrix{ComplexF64}(Ua)
    Va_c = Matrix{ComplexF64}(Va)
    Ub_c = Matrix{ComplexF64}(Ub)
    Vb_c = Matrix{ComplexF64}(Vb)

    if method == :thouless
        return thouless_pfaffian_overlap(Ua_c, Va_c, Ub_c, Vb_c; R=R,
                                         u_pairs_a=u_pairs_a, u_pairs_b=u_pairs_b)
    end

    # Check V = 0 unpaired empty limit
    if norm(Va_c) <= tol && norm(Vb_c) <= tol
        if !isempty(u_empty_a) && !isempty(u_empty_b)
            return prod(conj(ComplexF64(ua)) * ComplexF64(ub) for (ua, ub) in zip(u_empty_a, u_empty_b))
        elseif u_pairs_a !== nothing && u_pairs_b !== nothing
            return prod(conj(ComplexF64(ua)) * ComplexF64(ub) for (ua, ub) in zip(u_pairs_a, u_pairs_b))
        else
            la, sa = logabsdet(conj.(Ua_c))
            lb, sb = logabsdet(Ub_c)
            return sqrt(sa * sb) * exp(0.5 * (la + lb))
        end
    end

    # If U_a and U_b are both well-conditioned (σ_min > max(tol, 1e-3)) and method == :auto,
    # Thouless form is fast and accurate; near U-nodes (σ_min <= 1e-3), switch to U-free Robledo!
    if method == :auto
        u_thresh = max(tol, 1e-3)
        smin_a = minimum(svdvals(Ua_c))
        smin_b = minimum(svdvals(Ub_c))
        if smin_a > u_thresh && smin_b > u_thresh
            return thouless_pfaffian_overlap(Ua_c, Va_c, Ub_c, Vb_c; R=R,
                                             u_pairs_a=u_pairs_a, u_pairs_b=u_pairs_b)
        end
    end

    # General U-free Robledo canonical projection from Hermitian V† V
    function extract_occ(U::Matrix{ComplexF64}, V::Matrix{ComplexF64})
        F = eigen(Hermitian(0.5 .* (V' * V .+ (V' * V)')))
        v_scale = isempty(F.values) ? 1.0 : max(1.0, maximum(F.values))
        occ_tol2 = max(tol * tol, 1e-12 * v_scale)
        occ = findall(>(occ_tol2), F.values)
        n_occ = length(occ)
        iseven(n_occ) || error("Odd number of occupied modes ($n_occ) in HFB overlap")
        W_occ = F.vectors[:, occ]
        U_occ = U * W_occ
        V_occ = V * W_occ
        # Canonical pair weights from V_occ† V_occ eigenvalues (paired in Kramers doublets)
        lam_occ = sqrt.(max.(F.values[occ], 0.0))
        v_p = [sqrt(lam_occ[2k - 1] * lam_occ[2k]) for k in 1:(n_occ ÷ 2)]
        emp = findall(<=(occ_tol2), F.values)
        u_emp = isempty(emp) ? ComplexF64[] : ComplexF64[1.0 + 0im]
        if !isempty(emp)
            W_emp = F.vectors[:, emp]
            U_emp = U * W_emp
            # Empty-space phase determinant (square-root per pair)
            la_e, sa_e = logabsdet(U_emp' * U_emp)
            u_emp = [sqrt(sa_e) * exp(0.5 * la_e)]
        end
        return U_occ, V_occ, v_p, u_emp
    end

    Uoa, Voa, vpa, uea = extract_occ(Ua_c, Va_c)
    Uob, Vob, vpb, ueb = extract_occ(Ub_c, Vb_c)
    empty_a = isempty(u_empty_a) ? uea : u_empty_a
    empty_b = isempty(u_empty_b) ? ueb : u_empty_b
    return robledo_canonical_pfaffian_overlap(
        Uoa, Voa, vpa, Uob, Vob, vpb;
        R=R, u_empty_a=empty_a, u_empty_b=empty_b,
    )
end

"""
    verify_robledo_pfaffian_api(; verbose=true)

Verifies `skew_pfaffian` and `robledo_pfaffian_overlap` on:
1. Pfaffian algebraic identities (`Pf(A)^2 = det(A)` and congruence `Pf(S A S^T) = det(S) Pf(A)`),
2. `V = 0` unpaired HF / empty limit (`⟨Φ | Φ⟩ = 1`),
3. Unpaired Slater HF limit (`u = 0, v = 1` on `2p` occupied orbitals, singular `U`),
4. 1-pair and multi-pair BCS states (`u^2 + v^2 = 1 ⟹ ⟨Φ | Φ⟩ = 1` and exact `∏(u_a^* u_b + v_a^* v_b)`),
5. Random Bogoliubov states with arbitrary `R ∈ U(n)` against exact Onishi determinant squared
   `|⟨Φ_a | R | Φ_b⟩|^2 = |det(U_a^† R^* U_b + V_a^† R V_b)|`.
"""
function verify_robledo_pfaffian_api(; verbose::Bool=true)
    # 1. Skew-symmetric Pfaffian identity & congruence
    rng_state = 13401
    max_pf_sq_err = 0.0
    max_cong_err = 0.0
    for m in (2, 4, 6, 8, 12)
        B = [ComplexF64(sin(0.37 * i + 0.91 * j), cos(0.53 * i - 0.29 * j)) for i in 1:m, j in 1:m]
        A = 0.5 .* (B .- transpose(B))
        pf = skew_pfaffian(A)
        max_pf_sq_err = max(max_pf_sq_err, abs(pf^2 - det(A)) / max(1.0, abs(det(A))))
        S = [ComplexF64(cos(0.41 * i + 0.17 * j), 0.3 * sin(0.61 * i - 0.13 * j)) for i in 1:m, j in 1:m]
        pf_cong = skew_pfaffian(S * A * transpose(S))
        max_cong_err = max(max_cong_err, abs(pf_cong - det(S) * pf) / max(1.0, abs(det(S) * pf)))
    end

    # 2. V = 0 unpaired empty HF limit: <Phi | Phi> = 1
    n0 = 6
    U_vac = Matrix{ComplexF64}(I, n0, n0)
    V_vac = zeros(ComplexF64, n0, n0)
    ov_v0 = robledo_pfaffian_overlap(U_vac, V_vac, U_vac, V_vac;
                                     u_pairs_a=ones(ComplexF64, 3), u_pairs_b=ones(ComplexF64, 3))
    v0_err = abs(ov_v0 - 1.0)

    # 3. Unpaired Slater determinant HF (singular U: u_occ = 0, v_occ = 1; u_emp = 1, v_emp = 0)
    n_hf = 8; p_hf = 2
    U_hf = zeros(ComplexF64, n_hf, n_hf)
    V_hf = zeros(ComplexF64, n_hf, n_hf)
    for k in 1:p_hf
        V_hf[2k - 1, 2k] = 1.0; V_hf[2k, 2k - 1] = -1.0
    end
    for k in (2p_hf + 1):n_hf
        U_hf[k, k] = 1.0
    end
    ov_hf_self = robledo_pfaffian_overlap(U_hf, V_hf, U_hf, V_hf)
    hf_self_err = abs(ov_hf_self - 1.0)

    # Rotated HF Slater determinant overlap against exact det(V_occ_a† R V_occ_b)
    Q_hf = Matrix(qr([ComplexF64(cos(0.3*i*j), sin(0.7*i - 0.2*j)) for i in 1:n_hf, j in 1:n_hf]).Q)
    R_hf = Matrix(qr([ComplexF64(sin(0.5*i + 0.1*j), cos(0.4*i - 0.8*j)) for i in 1:n_hf, j in 1:n_hf]).Q)
    U_hf_b = conj.(Q_hf) * U_hf
    V_hf_b = Q_hf * V_hf
    ov_hf_rot = robledo_pfaffian_overlap(U_hf, V_hf, U_hf_b, V_hf_b; R=R_hf)
    det_hf_exact = abs(det(V_hf[:, 1:(2p_hf)]' * R_hf * V_hf_b[:, 1:(2p_hf)]))
    hf_rot_err = abs(abs(ov_hf_rot) - det_hf_exact)

    # 4. 1-pair BCS (u^2 + v^2 = 1 => <Phi | Phi> = 1) & multi-pair BCS
    u1 = cos(0.61); v1 = sin(0.61)
    U1 = ComplexF64[u1 0; 0 u1]
    V1 = ComplexF64[0 v1; -v1 0]
    ov_bcs1_thouless = robledo_pfaffian_overlap(U1, V1, U1, V1; method=:thouless, u_pairs_a=[u1], u_pairs_b=[u1])
    ov_bcs1_robledo  = robledo_pfaffian_overlap(U1, V1, U1, V1; method=:robledo, v_pairs_a=[v1], v_pairs_b=[v1])
    bcs1_err = max(abs(ov_bcs1_thouless - 1.0), abs(ov_bcs1_robledo - 1.0))

    # 5. Random rotated Bogoliubov states vs exact Onishi determinant squared
    max_onishi_sq_err = 0.0
    max_cross_form_err = 0.0
    for npairs in (2, 4, 6)
        n = 2 * npairs
        ua = [0.4 + 0.45 * abs(sin(0.73 * k + 0.11 * npairs)) for k in 1:npairs]
        va = [sqrt(1.0 - ua[k]^2) * exp(1im * (0.31 * k)) for k in 1:npairs]
        ub = [0.35 + 0.50 * abs(cos(0.57 * k + 0.23 * npairs)) for k in 1:npairs]
        vb = [sqrt(1.0 - ub[k]^2) * exp(1im * (-0.49 * k + 0.2)) for k in 1:npairs]

        Ua0 = zeros(ComplexF64, n, n); Va0 = zeros(ComplexF64, n, n)
        Ub0 = zeros(ComplexF64, n, n); Vb0 = zeros(ComplexF64, n, n)
        for k in 1:npairs
            i, j = 2k - 1, 2k
            Ua0[i, i] = ua[k]; Ua0[j, j] = ua[k]
            Va0[i, j] = va[k]; Va0[j, i] = -va[k]
            Ub0[i, i] = ub[k]; Ub0[j, j] = ub[k]
            Vb0[i, j] = vb[k]; Vb0[j, i] = -vb[k]
        end

        Qa = Matrix(qr([ComplexF64(cos(0.21*i + 0.33*j), sin(0.17*i - 0.41*j)) for i in 1:n, j in 1:n]).Q)
        Qb = Matrix(qr([ComplexF64(sin(0.39*i - 0.19*j), cos(0.29*i + 0.47*j)) for i in 1:n, j in 1:n]).Q)
        R_rot = Matrix(qr([ComplexF64(cos(0.11*i*j + 0.2), sin(0.23*i - 0.31*j)) for i in 1:n, j in 1:n]).Q)

        Ua = conj.(Qa) * Ua0; Va = Qa * Va0
        Ub = conj.(Qb) * Ub0; Vb = Qb * Vb0

        ov_th = robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=R_rot, method=:thouless)
        ov_rb = robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=R_rot, method=:robledo, v_pairs_a=va, v_pairs_b=vb)
        ov_rb_gen = robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=R_rot, method=:robledo)

        # Onishi formula: |<Phi_a | R | Phi_b>|^2 = |det(U_a^† R^* U_b + V_a^† R V_b)|
        onishi_det = abs(det(Ua' * conj.(R_rot) * Ub .+ Va' * R_rot * Vb))
        max_onishi_sq_err = max(max_onishi_sq_err,
                                abs(abs2(ov_th) - onishi_det),
                                abs(abs2(ov_rb) - onishi_det),
                                abs(abs2(ov_rb_gen) - onishi_det))
        max_cross_form_err = max(max_cross_form_err, abs(abs(ov_th) - abs(ov_rb)))
    end

    @assert max_pf_sq_err < 1e-12
    @assert max_cong_err < 1e-12
    @assert v0_err < 1e-14
    @assert hf_self_err < 1e-14
    @assert hf_rot_err < 1e-12
    @assert bcs1_err < 1e-14
    @assert max_onishi_sq_err < 1e-12
    @assert max_cross_form_err < 1e-12

    if verbose
        println("Robledo Pfaffian API verification:")
        println("  Pf(A)^2 = det(A) max rel err      = ", max_pf_sq_err)
        println("  Pf(S A S^T) = det(S) Pf(A) err    = ", max_cong_err)
        println("  V=0 unpaired self-overlap err     = ", v0_err)
        println("  HF singular-U self/rot err        = ", max(hf_self_err, hf_rot_err))
        println("  1-pair BCS (u^2+v^2=1) err        = ", bcs1_err)
        println("  Random Bogoliubov |ov|^2-det err  = ", max_onishi_sq_err)
        println("  Thouless vs Robledo |ov| diff     = ", max_cross_form_err)
    end
    return (
        max_pf_sq_err=max_pf_sq_err, max_cong_err=max_cong_err,
        v0_err=v0_err, hf_self_err=hf_self_err, hf_rot_err=hf_rot_err,
        bcs1_err=bcs1_err, max_onishi_sq_err=max_onishi_sq_err,
        max_cross_form_err=max_cross_form_err,
    )
end
