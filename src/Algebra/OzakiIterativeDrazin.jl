# SPDX-License-Identifier: Apache-2.0
"""
    OzakiIterativeDrazin

Ozaki-II INT8->FP64 split-GEMM iterative hyperpower solver for index-2 Drazin
core/radical decomposition, radical cranking inversion, and Souriau symplectic
2-cocycle / Thouless–Valatin inertia extraction.

Reuses `Ozaki2` (`ozaki2_gemm!`, `ozaki2_complex_gemm!`, `crt_dgemm_cpu!`) for
all matrix multiplications and `GoldstoneThoulessValatin` (`DrazinCoreRadical`,
`extract_thouless_valatin_tensor`, `extract_inverse_inertia`,
`verify_drazin_symplectic_certificates`, `verify_parabolic_souriau_flow`).
Never uses `eigen`, `svd`, or Tikhonov-shifted pseudoinverses.
"""
module OzakiIterativeDrazin

using LinearAlgebra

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

const _GTV_MOD = _resolve_sibling(:GoldstoneThoulessValatin, joinpath(@__DIR__, "GoldstoneThoulessValatin.jl"))
if !isdefined(@__MODULE__, :GoldstoneThoulessValatin)
    const GoldstoneThoulessValatin = _GTV_MOD
end

using .GoldstoneThoulessValatin: DrazinCoreRadical,
                                 extract_inverse_inertia,
                                 extract_thouless_valatin_tensor,
                                 verify_drazin_symplectic_certificates,
                                 rpa_symplectic_form,
                                 qrpa_stability_generator,
                                 verify_parabolic_souriau_flow

export ozaki_matmul,
       ozaki_hyperpower_step,
       ozaki_hyperpower_init,
       ozaki_iterative_drazin,
       extract_souriau_cocycle_inertia,
       extract_souriau_inverse_inertia,
       solve_radical_cranking_ozaki

# ============================================================================
# 1. Ozaki-II Split-GEMM Wrapper & Eigen-Free Spectral Bounds
# ============================================================================

"""
    ozaki_matmul(A, B; num_moduli=16, backend=:cpu_ozaki2)

Compute `A * B` via Ozaki-II INT8->FP64 CRT split-GEMM (`Ozaki2.ozaki2_gemm!`
for real matrices, `Ozaki2.ozaki2_complex_gemm!` for complex matrices),
forcing Ozaki-II execution (`force_ozaki=true`) regardless of matrix dimension.
Validates `num_moduli in (15, 16)` when Ozaki-II CRT is selected.
"""
function ozaki_matmul(
    A::AbstractMatrix,
    B::AbstractMatrix;
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    m, k1 = size(A)
    k2, n = size(B)
    k1 == k2 || throw(DimensionMismatch("Cannot multiply $(size(A)) by $(size(B))"))
    backend in (:cpu_ozaki2, :gpu_ozaki2, :auto, :blas) ||
        throw(ArgumentError("Unsupported backend: $backend (expected :cpu_ozaki2, :gpu_ozaki2, :auto, or :blas)"))
    if backend != :blas && !(num_moduli in (15, 16))
        throw(ArgumentError("Ozaki-II CRT requires num_moduli in (15, 16), got $num_moduli"))
    end

    is_complex = (eltype(A) <: Complex) || (eltype(B) <: Complex)
    if is_complex
        A_mat = Matrix{ComplexF64}(A)
        B_mat = Matrix{ComplexF64}(B)
        if m == 0 || k1 == 0 || n == 0
            return zeros(ComplexF64, m, n)
        end
        C = Matrix{ComplexF64}(undef, m, n)
        Ozaki2.ozaki2_complex_gemm!(
            C, A_mat, B_mat;
            num_moduli = num_moduli,
            min_dim = 1,
            backend = backend,
            force_ozaki = true,
        )
        return C
    else
        A_mat = Matrix{Float64}(A)
        B_mat = Matrix{Float64}(B)
        if m == 0 || k1 == 0 || n == 0
            return zeros(Float64, m, n)
        end
        C = Matrix{Float64}(undef, m, n)
        Ozaki2.ozaki2_gemm!(
            C, A_mat, B_mat;
            num_moduli = num_moduli,
            min_dim = 1,
            backend = backend,
            force_ozaki = true,
        )
        return C
    end
end

function _ozaki_matpow(
    A::AbstractMatrix,
    p::Int;
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    p >= 0 || throw(ArgumentError("Exponent p must be >= 0, got $p"))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Matrix must be square, got $(size(A))"))
    F_T = (eltype(A) <: Complex) ? ComplexF64 : Float64
    p == 0 && return Matrix{F_T}(I, n, n)
    p == 1 && return Matrix{F_T}(A)

    res = Matrix{F_T}(I, n, n)
    base = Matrix{F_T}(A)
    e = p
    while e > 0
        if isodd(e)
            res = ozaki_matmul(res, base; num_moduli = num_moduli, backend = backend)
        end
        e ÷= 2
        if e > 0
            base = ozaki_matmul(base, base; num_moduli = num_moduli, backend = backend)
        end
    end
    return res
end

"""
Eigen-free spectral radius upper bound combining deterministic power iteration
and rescaled Gelfand 8th-power norm bound `ρ(B) ≤ s * ||(B/s)^8||^(1/8)`.
Never calls `eigen` or `svd`.
"""
function _estimate_spectral_radius_bound(
    B::AbstractMatrix;
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)::Float64
    n = size(B, 1)
    size(B, 2) == n || throw(DimensionMismatch("Spectral radius requires square matrix, got $(size(B))"))
    n == 0 && return 0.0

    F_T = (eltype(B) <: Complex) ? ComplexF64 : Float64
    B_mat = Matrix{F_T}(B)
    all(isfinite, B_mat) || throw(DomainError(B, "Matrix entries must be finite"))

    norm1_inf = sqrt(Float64(opnorm(B_mat, 1)) * Float64(opnorm(B_mat, Inf)))
    norm_fro = Float64(norm(B_mat))
    b_scale = min(norm1_inf, norm_fro)
    b_scale == 0.0 && return 0.0

    B_unit = B_mat ./ b_scale

    # Deterministic power iteration on B_unit (column-aligned fallback if seed hits kernel)
    v = if F_T === ComplexF64
        ComplexF64[cos(0.713 * i + 0.19) + im * sin(0.317 * i + 0.11) for i in 1:n]
    else
        Float64[cos(0.713 * i + 0.19) + 0.31 * sin(0.419 * i) for i in 1:n]
    end
    nv = norm(v)
    v = nv > 0.0 ? (v ./ nv) : zeros(F_T, n)
    w0 = B_unit * v
    if norm(w0) <= 1e-14
        best_j = 1
        best_c = -1.0
        for j in 1:n
            c = Float64(norm(@view B_unit[:, j]))
            if c > best_c
                best_c = c
                best_j = j
            end
        end
        v = zeros(F_T, n)
        v[best_j] = one(F_T)
    end

    rho_power = 0.0
    for _ in 1:14
        w = B_unit * v
        nw = Float64(norm(w))
        if nw == 0.0
            rho_power = 0.0
            break
        end
        v_next = w ./ nw
        rho_power = b_scale * abs(dot(v_next, B_unit * v_next))
        v = v_next
    end

    # Rescaled Gelfand 8th-power upper bound via Ozaki-II matmul: guaranteed >= ρ(B)
    B2 = ozaki_matmul(B_unit, B_unit; num_moduli = num_moduli, backend = backend)
    n2 = min(Float64(norm(B2)), sqrt(Float64(opnorm(B2, 1)) * Float64(opnorm(B2, Inf))))
    n2 == 0.0 && return 0.0

    B4 = ozaki_matmul(B2, B2; num_moduli = num_moduli, backend = backend)
    n4 = min(Float64(norm(B4)), sqrt(Float64(opnorm(B4, 1)) * Float64(opnorm(B4, Inf))))
    n4 == 0.0 && return 0.0

    B8 = ozaki_matmul(B4, B4; num_moduli = num_moduli, backend = backend)
    n8 = min(Float64(norm(B8)), sqrt(Float64(opnorm(B8, 1)) * Float64(opnorm(B8, Inf))))
    n8 == 0.0 && return 0.0

    rho_gelfand = b_scale * (n8 ^ (1.0 / 8.0))
    return max(rho_power, rho_gelfand)
end

# ============================================================================
# 2. Hyperpower Step & Initializations
# ============================================================================

"""
    ozaki_hyperpower_step(A, X; order=2, num_moduli=16, backend=:cpu_ozaki2)

Perform one order-`p` (`order >= 2`) hyperpower step using `ozaki_matmul`:
- `order == 2`: `X * (2I - A * X)` (= `X * (I + R)`)
- `order == 3`: `X * (I + R + R^2)` where `R = I - A * X`
- general `order >= 2`: `X * sum_{j=0}^{order-1} R^j`
"""
function ozaki_hyperpower_step(
    A::AbstractMatrix,
    X::AbstractMatrix;
    order::Int = 2,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    order >= 2 || throw(ArgumentError("Hyperpower order must be >= 2, got $order"))
    m, k1 = size(A)
    k2, n = size(X)
    k1 == k2 || throw(DimensionMismatch("Size mismatch between A=$(size(A)) and X=$(size(X))"))
    m == n || throw(DimensionMismatch("Expected A*X to be square, got ($m, $n)"))

    AX = ozaki_matmul(A, X; num_moduli = num_moduli, backend = backend)
    F_T = eltype(AX)
    Id = Matrix{F_T}(I, m, m)
    R = Id - AX

    S = if order == 2
        (F_T(2) .* Id) - AX
    elseif order == 3
        R2 = ozaki_matmul(R, R; num_moduli = num_moduli, backend = backend)
        Id + R + R2
    else
        S_acc = Id + R
        Rpow = R
        for _ in 2:(order - 1)
            Rpow = ozaki_matmul(Rpow, R; num_moduli = num_moduli, backend = backend)
            S_acc = S_acc + Rpow
        end
        S_acc
    end

    return ozaki_matmul(X, S; num_moduli = num_moduli, backend = backend)
end

"""
    ozaki_hyperpower_init(M; init=:m2, alpha=nothing, num_moduli=16, backend=:cpu_ozaki2, operator_power=1)

Construct the index-2 radical-annihilating seed `X0 = alpha * X0_base` satisfying
`X0 * Q_rad = 0` from step 0:
- `init == :m2`: `X0_base = M^2`
- `init == :m2tm2`: `X0_base = (M^2)' * M^2`

When `alpha === nothing`, computes an eigen-free scale
`alpha = 1 / (1.05 * ρ̂(M^operator_power * X0_base))`.
Returns `(X0 = X0, alpha = alpha_val, X0_base = X0_base)`.
"""
function ozaki_hyperpower_init(
    M::AbstractMatrix;
    init::Symbol = :m2,
    alpha::Union{Nothing,Real} = nothing,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
    operator_power::Int = 1,
)
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("M must be square, got $(size(M))"))
    init in (:m2, :m2tm2) ||
        throw(ArgumentError("Unsupported init: $init (expected :m2 or :m2tm2)"))
    operator_power in (1, 2) ||
        throw(ArgumentError("operator_power must be 1 or 2, got $operator_power"))

    F_T = (eltype(M) <: Complex) ? ComplexF64 : Float64
    M_mat = Matrix{F_T}(M)
    all(isfinite, M_mat) || throw(DomainError(M, "M must contain only finite entries"))

    M2 = ozaki_matmul(M_mat, M_mat; num_moduli = num_moduli, backend = backend)
    X0_base = if init == :m2
        M2
    else
        ozaki_matmul(Matrix(M2'), M2; num_moduli = num_moduli, backend = backend)
    end

    alpha_val = if alpha === nothing
        A_op = operator_power == 1 ? M_mat : M2
        B_op = ozaki_matmul(A_op, X0_base; num_moduli = num_moduli, backend = backend)
        rho_bound = _estimate_spectral_radius_bound(B_op; num_moduli = num_moduli, backend = backend)
        rho_bound > 0.0 ? (1.0 / (1.05 * rho_bound)) : 0.0
    else
        a = Float64(alpha)
        isfinite(a) || throw(ArgumentError("alpha must be finite, got $alpha"))
        a
    end

    X0 = alpha_val .* X0_base
    return (X0 = X0, alpha = alpha_val, X0_base = X0_base)
end

# ============================================================================
# 3. Iterative Drazin Solver (Direct, Squared, Cline–Greville Fallback)
# ============================================================================

function _eval_drazin_certificates_ozaki(
    M_mat::AbstractMatrix{F_T},
    M2::AbstractMatrix{F_T},
    M3::AbstractMatrix{F_T},
    M_D::AbstractMatrix{F_T},
    Id::AbstractMatrix{F_T},
    normM::Float64,
    normM2::Float64;
    num_moduli::Int,
    backend::Symbol,
) where {F_T}
    P_core = ozaki_matmul(M_mat, M_D; num_moduli = num_moduli, backend = backend)
    Q_rad = Id - P_core
    M_core = ozaki_matmul(M_mat, P_core; num_moduli = num_moduli, backend = backend)
    N_rad = M_mat - M_core
    N_rad2 = ozaki_matmul(N_rad, N_rad; num_moduli = num_moduli, backend = backend)

    MD_M = ozaki_matmul(M_D, M_mat; num_moduli = num_moduli, backend = backend)
    MD_M_MD = ozaki_matmul(MD_M, M_D; num_moduli = num_moduli, backend = backend)
    M3_MD = ozaki_matmul(M3, M_D; num_moduli = num_moduli, backend = backend)

    normMD = Float64(norm(M_D))
    err_comm = Float64(norm(P_core - MD_M)) / max(1.0, normM * normMD)
    err_reflex = Float64(norm(MD_M_MD - M_D)) / max(1.0, normMD)
    err_pow = Float64(norm(M3_MD - M2)) / max(1.0, normM2)

    drazin_err = max(err_comm, err_reflex, err_pow)
    nilpotent_err = Float64(norm(N_rad2)) / max(1.0, normM2)
    return (
        P_core = P_core,
        Q_rad = Q_rad,
        M_core = M_core,
        N_rad = N_rad,
        drazin_err = drazin_err,
        nilpotent_err = nilpotent_err,
    )
end

function _lift_iterate_to_MD(
    M_mat::AbstractMatrix{F_T},
    M2::AbstractMatrix{F_T},
    X::AbstractMatrix{F_T},
    mode_tag::Symbol,
    init::Symbol;
    num_moduli::Int,
    backend::Symbol,
) where {F_T}
    if mode_tag == :direct
        if init == :m2
            return Matrix{F_T}(X)
        else
            # Oblique Q_rad lift: P_core = (M^2 * X) * X, M_D = P_core * X
            M2X = ozaki_matmul(M2, X; num_moduli = num_moduli, backend = backend)
            P_lift = ozaki_matmul(M2X, X; num_moduli = num_moduli, backend = backend)
            return ozaki_matmul(P_lift, X; num_moduli = num_moduli, backend = backend)
        end
    elseif mode_tag == :squared
        P_lift = ozaki_matmul(M2, X; num_moduli = num_moduli, backend = backend)
        MY = ozaki_matmul(M_mat, X; num_moduli = num_moduli, backend = backend)
        return ozaki_matmul(P_lift, MY; num_moduli = num_moduli, backend = backend)
    else # :cline_greville
        M2X = ozaki_matmul(M2, X; num_moduli = num_moduli, backend = backend)
        return ozaki_matmul(M2X, M2; num_moduli = num_moduli, backend = backend)
    end
end

function _eval_with_optional_direct_polish(
    M_mat::AbstractMatrix{F_T},
    M2::AbstractMatrix{F_T},
    M3::AbstractMatrix{F_T},
    M_D_raw::AbstractMatrix{F_T},
    Id::AbstractMatrix{F_T},
    normM::Float64,
    normM2::Float64,
    allow_direct_polish::Bool;
    num_moduli::Int,
    backend::Symbol,
) where {F_T}
    eval_raw = _eval_drazin_certificates_ozaki(
        M_mat, M2, M3, M_D_raw, Id, normM, normM2;
        num_moduli = num_moduli, backend = backend,
    )
    if !allow_direct_polish
        return M_D_raw, eval_raw
    end
    M_D_cur = M_D_raw
    eval_cur = eval_raw
    err_cur = max(eval_raw.drazin_err, eval_raw.nilpotent_err)
    for _ in 1:2
        M_D_pol = ozaki_hyperpower_step(M_mat, M_D_cur; order = 2, num_moduli = num_moduli, backend = backend)
        all(isfinite, M_D_pol) || break
        eval_pol = _eval_drazin_certificates_ozaki(
            M_mat, M2, M3, M_D_pol, Id, normM, normM2;
            num_moduli = num_moduli, backend = backend,
        )
        err_pol = max(eval_pol.drazin_err, eval_pol.nilpotent_err)
        if err_pol < err_cur
            M_D_cur = M_D_pol
            eval_cur = eval_pol
            err_cur = err_pol
        else
            break
        end
    end
    return M_D_cur, eval_cur
end

function _run_hyperpower_branch(
    M_mat::AbstractMatrix{F_T},
    M2::AbstractMatrix{F_T},
    M3::AbstractMatrix{F_T},
    A_op::AbstractMatrix{F_T},
    X0::AbstractMatrix{F_T},
    Id::AbstractMatrix{F_T},
    mode_tag::Symbol,
    init::Symbol,
    order::Int,
    tol_f::Float64,
    budget::Int,
    polish::Int,
    normM::Float64,
    normM2::Float64;
    num_moduli::Int,
    backend::Symbol,
) where {F_T}
    X = Matrix{F_T}(X0)
    AX0 = ozaki_matmul(A_op, X; num_moduli = num_moduli, backend = backend)
    R0 = Id - AX0
    normR0 = max(1.0, Float64(norm(R0)))

    history = Float64[]
    iters_best = 0
    converged = false
    diverged = false
    min_step_rel = Inf
    rebound_count = 0

    M_D_best = _lift_iterate_to_MD(M_mat, M2, X, mode_tag, init; num_moduli = num_moduli, backend = backend)
    eval_best = _eval_drazin_certificates_ozaki(
        M_mat, M2, M3, M_D_best, Id, normM, normM2;
        num_moduli = num_moduli, backend = backend,
    )
    best_err = max(eval_best.drazin_err, eval_best.nilpotent_err)

    for it in 1:budget
        X_next = ozaki_hyperpower_step(A_op, X; order = order, num_moduli = num_moduli, backend = backend)
        if !all(isfinite, X_next)
            diverged = true
            break
        end
        AX_next = ozaki_matmul(A_op, X_next; num_moduli = num_moduli, backend = backend)
        R_next = Id - AX_next
        if !all(isfinite, R_next) || Float64(norm(R_next)) > 1e8 * normR0
            diverged = true
            break
        end

        step_rel = Float64(norm(X_next - X)) / max(1e-300, Float64(norm(X_next)))
        X = X_next
        if step_rel < min_step_rel
            min_step_rel = step_rel
            rebound_count = 0
        elseif min_step_rel < 1e-6 && step_rel > 8.0 * min_step_rel
            rebound_count += 1
        end

        # Evaluate full Drazin certificates when approaching basin or at boundary
        if step_rel <= 0.1 || it == 1 || it == budget || rebound_count >= 2
            M_D_raw = _lift_iterate_to_MD(M_mat, M2, X, mode_tag, init; num_moduli = num_moduli, backend = backend)
            M_D_cand, eval_cand = _eval_with_optional_direct_polish(
                M_mat, M2, M3, M_D_raw, Id, normM, normM2, step_rel <= 1e-4;
                num_moduli = num_moduli, backend = backend,
            )
            cand_err = max(eval_cand.drazin_err, eval_cand.nilpotent_err)
            push!(history, cand_err)

            if cand_err < best_err
                M_D_best = M_D_cand
                eval_best = eval_cand
                best_err = cand_err
                iters_best = it
            end

            if eval_cand.drazin_err <= tol_f && eval_cand.nilpotent_err <= tol_f
                converged = true
                # Optional polishing steps within hyperpower subspace
                for p_step in 1:polish
                    X_pol = ozaki_hyperpower_step(A_op, X; order = order, num_moduli = num_moduli, backend = backend)
                    all(isfinite, X_pol) || break
                    M_D_pol_raw = _lift_iterate_to_MD(M_mat, M2, X_pol, mode_tag, init; num_moduli = num_moduli, backend = backend)
                    M_D_pol, eval_pol = _eval_with_optional_direct_polish(
                        M_mat, M2, M3, M_D_pol_raw, Id, normM, normM2, true;
                        num_moduli = num_moduli, backend = backend,
                    )
                    pol_err = max(eval_pol.drazin_err, eval_pol.nilpotent_err)
                    if pol_err <= best_err
                        X = X_pol
                        M_D_best = M_D_pol
                        eval_best = eval_pol
                        best_err = pol_err
                        iters_best = it + p_step
                        push!(history, pol_err)
                    else
                        break
                    end
                end
                break
            end

            if rebound_count >= 2
                break
            end
        else
            push!(history, step_rel)
        end
    end

    if !converged && eval_best.drazin_err <= tol_f && eval_best.nilpotent_err <= tol_f
        converged = true
    end

    return (
        M_D = M_D_best,
        eval = eval_best,
        X0 = Matrix{F_T}(X0),
        iters = iters_best,
        converged = converged && (!diverged || eval_best.drazin_err <= tol_f && eval_best.nilpotent_err <= tol_f),
        history = history,
    )
end

"""
Eigen-free contraction score for sign selection `±α₀` in `:squared` mode:
compares `||B0 * R0^8||` against `||B0||` and `||R0^8 - R0^4||`.
"""
function _contraction_score(
    B0::AbstractMatrix{F_T},
    Id::AbstractMatrix{F_T};
    num_moduli::Int,
    backend::Symbol,
) where {F_T}
    R0 = Id - B0
    R2 = ozaki_matmul(R0, R0; num_moduli = num_moduli, backend = backend)
    R4 = ozaki_matmul(R2, R2; num_moduli = num_moduli, backend = backend)
    R8 = ozaki_matmul(R4, R4; num_moduli = num_moduli, backend = backend)
    BR8 = ozaki_matmul(B0, R8; num_moduli = num_moduli, backend = backend)
    normB0 = max(1e-300, Float64(norm(B0)))
    ratio = Float64(norm(BR8)) / normB0
    diff48 = Float64(norm(R8 - R4))
    return (ratio = ratio, diff48 = diff48)
end

function _build_drazin_return(
    M_mat::AbstractMatrix{F_T},
    M_D::AbstractMatrix{F_T},
    P_core::AbstractMatrix{F_T},
    Q_rad::AbstractMatrix{F_T},
    M_core::AbstractMatrix{F_T},
    N_rad::AbstractMatrix{F_T},
    X0::AbstractMatrix{F_T},
    iters::Int,
    converged::Bool,
    mode_used::Symbol,
    history::Vector{Float64},
    drazin_err::Float64,
    nilpotent_err::Float64,
) where {F_T}
    n = size(M_mat, 1)
    core_dim = clamp(round(Int, real(tr(P_core))), 0, n)
    rad_dim = n - core_dim
    split = DrazinCoreRadical{F_T}(
        Matrix{F_T}(M_mat),
        Matrix{F_T}(M_D),
        Matrix{F_T}(P_core),
        Matrix{F_T}(Q_rad),
        Matrix{F_T}(M_core),
        Matrix{F_T}(N_rad),
        core_dim,
        rad_dim,
    )
    return (
        split = split,
        M_D = split.M_D,
        P_core = split.P_core,
        Q_rad = split.Q_rad,
        M_core = split.M_core,
        N_rad = split.N_rad,
        X0 = Matrix{F_T}(X0),
        iters = iters,
        converged = converged,
        mode_used = mode_used,
        residual_history = history,
        drazin_err = drazin_err,
        nilpotent_err = nilpotent_err,
    )
end

"""
    ozaki_iterative_drazin(M; order=2, init=:m2, mode=:auto, alpha=nothing,
                           tol=1e-11, maxiter=120, polish=2,
                           num_moduli=16, backend=:cpu_ozaki2)

Compute the index-2 Drazin core/radical decomposition of `M` via Ozaki-II
hyperpower iteration of order `order >= 2` (`p=2` Newton–Schulz, `p=3` Chebyshev,
or general `p >= 2`) using radical-annihilating seeds `init in (:m2, :m2tm2)`:
- `:direct`: hyperpower on `A = M` (`P_core = (M^2 X_m) X_m`, `M_D = P_core X_m`).
- `:squared`: hyperpower on `A = M^2` (`P_core = M^2 Y_m`, `M_D = P_core (M Y_m)`),
  testing `±α₀` eigen-free for `:m2tm2` and reporting `converged=false` if indefinite.
- `:cline_greville`: bounded-`κ` (`κ^10 ≲ 10^12`) index-2 fallback `M^2 (M^5)^+ M^2`.
- `:auto`: prioritizes `:direct` → `:squared` → `:cline_greville` (only when `κ̂(M)` safe).

Returns `(split, M_D, P_core, Q_rad, M_core, N_rad, X0, iters, converged,
mode_used, residual_history, drazin_err, nilpotent_err)`.
"""
function ozaki_iterative_drazin(
    M::AbstractMatrix;
    order::Int = 2,
    init::Symbol = :m2,
    mode::Symbol = :auto,
    alpha::Union{Nothing,Real} = nothing,
    tol::Real = 1e-11,
    maxiter::Int = 120,
    polish::Int = 2,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("M must be square, got $(size(M))"))
    order >= 2 || throw(ArgumentError("order must be >= 2, got $order"))
    init in (:m2, :m2tm2) || throw(ArgumentError("init must be :m2 or :m2tm2, got $init"))
    mode in (:auto, :direct, :squared, :cline_greville) ||
        throw(ArgumentError("mode must be :auto, :direct, :squared, or :cline_greville, got $mode"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be >= 1, got $maxiter"))
    polish >= 0 || throw(ArgumentError("polish must be >= 0, got $polish"))
    tol_f = Float64(tol)
    (tol_f >= 0.0 && isfinite(tol_f)) || throw(ArgumentError("tol must be finite and >= 0, got $tol"))

    if backend != :blas && !(num_moduli in (15, 16))
        throw(ArgumentError("Ozaki-II CRT requires num_moduli in (15, 16), got $num_moduli"))
    end

    F_T = (eltype(M) <: Complex) ? ComplexF64 : Float64
    M_mat = Matrix{F_T}(M)
    all(isfinite, M_mat) || throw(DomainError(M, "M must contain only finite entries"))

    Id = Matrix{F_T}(I, n, n)
    Z0 = zeros(F_T, n, n)

    if n == 0
        return _build_drazin_return(M_mat, Z0, Z0, Id, Z0, M_mat, Z0, 0, true, :nilpotent, Float64[], 0.0, 0.0)
    end

    normM = Float64(norm(M_mat))
    M2 = ozaki_matmul(M_mat, M_mat; num_moduli = num_moduli, backend = backend)
    normM2 = Float64(norm(M2))
    eps_R = eps(Float64)

    # Pure index-2 nilpotent check (M^2 ≈ 0)
    if normM2 <= eps_R * max(1.0, normM * normM)
        nil_err = normM2 / max(1.0, normM * normM)
        conv = nil_err <= tol_f
        return _build_drazin_return(
            M_mat, Z0, Z0, Id, Z0, copy(M_mat), Z0,
            0, conv, :nilpotent, Float64[nil_err], 0.0, nil_err,
        )
    end

    M3 = ozaki_matmul(M2, M_mat; num_moduli = num_moduli, backend = backend)
    best_attempt = nothing

    # ------------------------------------------------------------------------
    # Branch 1: :direct (A = M)
    # ------------------------------------------------------------------------
    if mode in (:auto, :direct)
        init_dir = ozaki_hyperpower_init(
            M_mat;
            init = init, alpha = alpha, num_moduli = num_moduli,
            backend = backend, operator_power = 1,
        )
        budget_dir = mode == :auto ? min(maxiter, 60) : maxiter
        res_dir = _run_hyperpower_branch(
            M_mat, M2, M3, M_mat, init_dir.X0, Id, :direct, init,
            order, tol_f, budget_dir, polish, normM, normM2;
            num_moduli = num_moduli, backend = backend,
        )
        if res_dir.converged || mode == :direct
            return _build_drazin_return(
                M_mat, res_dir.M_D, res_dir.eval.P_core, res_dir.eval.Q_rad,
                res_dir.eval.M_core, res_dir.eval.N_rad, res_dir.X0,
                res_dir.iters, res_dir.converged, :direct, res_dir.history,
                res_dir.eval.drazin_err, res_dir.eval.nilpotent_err,
            )
        end
        best_attempt = (mode = :direct, res = res_dir)
    end

    # ------------------------------------------------------------------------
    # Branch 2: :squared (A = M^2, primary QRPA / ±symplectic solver)
    # ------------------------------------------------------------------------
    if mode in (:auto, :squared)
        X0_base = init == :m2 ? M2 : ozaki_matmul(Matrix(M2'), M2; num_moduli = num_moduli, backend = backend)
        B_base = ozaki_matmul(M2, X0_base; num_moduli = num_moduli, backend = backend)

        cand_alphas = if alpha !== nothing
            [Float64(alpha)]
        else
            rho_b = _estimate_spectral_radius_bound(B_base; num_moduli = num_moduli, backend = backend)
            a0 = rho_b > 0.0 ? (1.0 / (1.05 * rho_b)) : 0.0
            if a0 == 0.0
                Float64[]
            elseif init == :m2
                real(tr(B_base)) >= 0.0 ? [a0, -a0] : [-a0, a0]
            else
                # Test ±α₀ via eigen-free residual contraction on (I - M^2 Y_0)
                c_pos = _contraction_score(a0 .* B_base, Id; num_moduli = num_moduli, backend = backend)
                c_neg = _contraction_score((-a0) .* B_base, Id; num_moduli = num_moduli, backend = backend)
                if c_pos.ratio <= c_neg.ratio
                    [a0, -a0]
                else
                    [-a0, a0]
                end
            end
        end

        res_sq_best = nothing
        for a_cand in cand_alphas
            Y0 = a_cand .* X0_base
            res_sq = _run_hyperpower_branch(
                M_mat, M2, M3, M2, Y0, Id, :squared, init,
                order, tol_f, maxiter, polish, normM, normM2;
                num_moduli = num_moduli, backend = backend,
            )
            if res_sq.converged
                return _build_drazin_return(
                    M_mat, res_sq.M_D, res_sq.eval.P_core, res_sq.eval.Q_rad,
                    res_sq.eval.M_core, res_sq.eval.N_rad, res_sq.X0,
                    res_sq.iters, true, :squared, res_sq.history,
                    res_sq.eval.drazin_err, res_sq.eval.nilpotent_err,
                )
            end
            if res_sq_best === nothing ||
               max(res_sq.eval.drazin_err, res_sq.eval.nilpotent_err) <
               max(res_sq_best.eval.drazin_err, res_sq_best.eval.nilpotent_err)
                res_sq_best = res_sq
            end
        end

        if mode == :squared
            if res_sq_best === nothing
                return _build_drazin_return(
                    M_mat, Z0, Z0, Id, Z0, copy(M_mat), Z0,
                    0, false, :squared, Float64[], 1.0, 1.0,
                )
            end
            return _build_drazin_return(
                M_mat, res_sq_best.M_D, res_sq_best.eval.P_core, res_sq_best.eval.Q_rad,
                res_sq_best.eval.M_core, res_sq_best.eval.N_rad, res_sq_best.X0,
                res_sq_best.iters, false, :squared, res_sq_best.history,
                res_sq_best.eval.drazin_err, res_sq_best.eval.nilpotent_err,
            )
        end

        if res_sq_best !== nothing && (
            best_attempt === nothing ||
            max(res_sq_best.eval.drazin_err, res_sq_best.eval.nilpotent_err) <
            max(best_attempt.res.eval.drazin_err, best_attempt.res.eval.nilpotent_err)
        )
            best_attempt = (mode = :squared, res = res_sq_best)
        end
    end

    # ------------------------------------------------------------------------
    # Branch 3: :cline_greville (bounded-κ fallback: κ^10 ≲ 10^12)
    # ------------------------------------------------------------------------
    B_cg = ozaki_matmul(M2, M3; num_moduli = num_moduli, backend = backend) # M^5
    B_cg_adj = Matrix{F_T}(B_cg')
    B2_cg = ozaki_matmul(B_cg, B_cg_adj; num_moduli = num_moduli, backend = backend)
    rho_cg = _estimate_spectral_radius_bound(B2_cg; num_moduli = num_moduli, backend = backend)
    if rho_cg > 0.0
        a_cg = 1.0 / (1.05 * rho_cg)
        Y0_cg = a_cg .* B_cg_adj
        res_cg = _run_hyperpower_branch(
            M_mat, M2, M3, B_cg, Y0_cg, Id, :cline_greville, init,
            order, tol_f, maxiter, polish, normM, normM2;
            num_moduli = num_moduli, backend = backend,
        )
        kappa_hat = normM * Float64(norm(res_cg.M_D))
        kappa_safe = isfinite(kappa_hat) && (kappa_hat <= 16.5 || mode == :cline_greville)
        if (res_cg.converged && kappa_safe) || mode == :cline_greville
            return _build_drazin_return(
                M_mat, res_cg.M_D, res_cg.eval.P_core, res_cg.eval.Q_rad,
                res_cg.eval.M_core, res_cg.eval.N_rad, res_cg.X0,
                res_cg.iters, res_cg.converged && kappa_safe, :cline_greville, res_cg.history,
                res_cg.eval.drazin_err, res_cg.eval.nilpotent_err,
            )
        end
        if best_attempt === nothing ||
           max(res_cg.eval.drazin_err, res_cg.eval.nilpotent_err) <
           max(best_attempt.res.eval.drazin_err, best_attempt.res.eval.nilpotent_err)
            best_attempt = (mode = :cline_greville, res = res_cg)
        end
    end

    if best_attempt !== nothing
        r = best_attempt.res
        return _build_drazin_return(
            M_mat, r.M_D, r.eval.P_core, r.eval.Q_rad,
            r.eval.M_core, r.eval.N_rad, r.X0,
            r.iters, false, best_attempt.mode, r.history,
            r.eval.drazin_err, r.eval.nilpotent_err,
        )
    end

    return _build_drazin_return(
        M_mat, Z0, Z0, Id, Z0, copy(M_mat), Z0,
        0, false, mode, Float64[], 1.0, 1.0,
    )
end

# ============================================================================
# 4. Souriau Symplectic 2-Cocycle Inertia & Radical Cranking Inversion
# ============================================================================

function _resolve_split_input(
    split_or_M::Union{DrazinCoreRadical,AbstractMatrix,NamedTuple};
    order::Int = 2,
    init::Symbol = :m2,
    mode::Symbol = :auto,
    alpha::Union{Nothing,Real} = nothing,
    tol::Real = 1e-11,
    maxiter::Int = 120,
    polish::Int = 2,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    if split_or_M isa DrazinCoreRadical
        return split_or_M
    elseif split_or_M isa NamedTuple
        hasproperty(split_or_M, :split) && split_or_M.split isa DrazinCoreRadical ||
            throw(ArgumentError("NamedTuple input must contain a `split::DrazinCoreRadical` field"))
        return split_or_M.split
    else
        res = ozaki_iterative_drazin(
            split_or_M;
            order = order, init = init, mode = mode, alpha = alpha,
            tol = tol, maxiter = maxiter, polish = polish,
            num_moduli = num_moduli, backend = backend,
        )
        return res.split
    end
end

"""
    extract_souriau_cocycle_inertia(split_or_M, J, U_crank; t1=0.35, t2=-0.2, kwargs...)

Extract the symmetric Thouless–Valatin inertia tensor
`I_TV[a, b] = ω(N_rad u_a, u_b) = (N_rad u_a)^T J u_b` by reusing
`GoldstoneThoulessValatin.extract_thouless_valatin_tensor`, together with
`verify_drazin_symplectic_certificates` and `verify_parabolic_souriau_flow`.
"""
function extract_souriau_cocycle_inertia(
    split_or_M::Union{DrazinCoreRadical,AbstractMatrix,NamedTuple},
    J::AbstractMatrix,
    U_crank::AbstractMatrix;
    t1::Real = 0.35,
    t2::Real = -0.2,
    order::Int = 2,
    init::Symbol = :m2,
    mode::Symbol = :auto,
    alpha::Union{Nothing,Real} = nothing,
    tol::Real = 1e-11,
    maxiter::Int = 120,
    polish::Int = 2,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    split = _resolve_split_input(
        split_or_M;
        order = order, init = init, mode = mode, alpha = alpha,
        tol = tol, maxiter = maxiter, polish = polish,
        num_moduli = num_moduli, backend = backend,
    )
    n = size(split.M, 1)
    size(J) == (n, n) || throw(DimensionMismatch("J must have size ($n, $n), got $(size(J))"))
    size(U_crank, 1) == n || throw(DimensionMismatch("U_crank must have $n rows, got $(size(U_crank, 1))"))

    F_T = promote_type(eltype(split.M), eltype(J), eltype(U_crank), Float64)
    J_cast = Matrix{F_T}(J)
    U_cast = Matrix{F_T}(U_crank)
    U_rad = Matrix{F_T}(ozaki_matmul(split.Q_rad, U_cast; num_moduli = num_moduli, backend = backend))

    I_TV = extract_thouless_valatin_tensor(split, J_cast, U_rad)
    certs = verify_drazin_symplectic_certificates(split, J_cast)
    flow = verify_parabolic_souriau_flow(split, J_cast, t1, t2)

    return (
        I_TV = I_TV,
        inertia = I_TV,
        split = split,
        certificates = certs,
        souriau_flow = flow,
        symmetry_err = Float64(norm(I_TV - transpose(I_TV))),
    )
end

"""
    extract_souriau_inverse_inertia(split_or_M, J, p_trial; t1=0.35, t2=-0.2, kwargs...)

Extract the scalar inverse inertia `I_TV⁻¹ = (N_rad p_trial)^T J p_trial` via
`GoldstoneThoulessValatin.extract_inverse_inertia`, together with
`verify_drazin_symplectic_certificates` and `verify_parabolic_souriau_flow`.
"""
function extract_souriau_inverse_inertia(
    split_or_M::Union{DrazinCoreRadical,AbstractMatrix,NamedTuple},
    J::AbstractMatrix,
    p_trial::AbstractVector;
    t1::Real = 0.35,
    t2::Real = -0.2,
    order::Int = 2,
    init::Symbol = :m2,
    mode::Symbol = :auto,
    alpha::Union{Nothing,Real} = nothing,
    tol::Real = 1e-11,
    maxiter::Int = 120,
    polish::Int = 2,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    split = _resolve_split_input(
        split_or_M;
        order = order, init = init, mode = mode, alpha = alpha,
        tol = tol, maxiter = maxiter, polish = polish,
        num_moduli = num_moduli, backend = backend,
    )
    n = size(split.M, 1)
    size(J) == (n, n) || throw(DimensionMismatch("J must have size ($n, $n), got $(size(J))"))
    length(p_trial) == n || throw(DimensionMismatch("p_trial must have length $n, got $(length(p_trial))"))

    F_T = promote_type(eltype(split.M), eltype(J), eltype(p_trial), Float64)
    J_cast = Matrix{F_T}(J)
    p_cast = Vector{F_T}(p_trial)
    p_rad = vec(Matrix{F_T}(ozaki_matmul(split.Q_rad, reshape(p_cast, :, 1); num_moduli = num_moduli, backend = backend)))

    I_TV_inv = extract_inverse_inertia(split, J_cast, p_rad)
    certs = verify_drazin_symplectic_certificates(split, J_cast)
    flow = verify_parabolic_souriau_flow(split, J_cast, t1, t2)

    return (
        I_TV_inv = I_TV_inv,
        inverse_inertia = I_TV_inv,
        split = split,
        certificates = certs,
        souriau_flow = flow,
    )
end

"""
    solve_radical_cranking_ozaki(split::DrazinCoreRadical, J, q;
                                 order=2, tol=1e-11, maxiter=120,
                                 num_moduli=16, backend=:cpu_ozaki2)

Solve the radical cranking equation `N_rad * u = Q_rad * q` strictly inside
`im(Q_rad)` using Ozaki-II hyperpower Moore–Penrose iteration on `N_rad`
(starting from `X_0 = α * N_rad'`, never calling Tikhonov-shifted `pinv`).
Returns `(u = u, residual = residual, radical_leakage = radical_leakage)`.
"""
function solve_radical_cranking_ozaki(
    split::DrazinCoreRadical,
    J::AbstractMatrix,
    q::AbstractVecOrMat;
    order::Int = 2,
    tol::Real = 1e-11,
    maxiter::Int = 120,
    num_moduli::Int = 16,
    backend::Symbol = :cpu_ozaki2,
)
    n = size(split.M, 1)
    size(J) == (n, n) || throw(DimensionMismatch("J must have size ($n, $n), got $(size(J))"))
    size(q, 1) == n || throw(DimensionMismatch("q must have $n rows, got $(size(q, 1))"))
    order >= 2 || throw(ArgumentError("order must be >= 2, got $order"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be >= 1, got $maxiter"))
    tol_f = Float64(tol)
    (tol_f >= 0.0 && isfinite(tol_f)) || throw(ArgumentError("tol must be finite and >= 0, got $tol"))
    if backend != :blas && !(num_moduli in (15, 16))
        throw(ArgumentError("Ozaki-II CRT requires num_moduli in (15, 16), got $num_moduli"))
    end

    F_T = promote_type(Float64, eltype(split.N_rad), eltype(J), eltype(q))
    N_rad = Matrix{F_T}(split.N_rad)
    Q_rad = Matrix{F_T}(split.Q_rad)
    P_core = Matrix{F_T}(split.P_core)

    q_mat = q isa AbstractVector ? reshape(Vector{F_T}(q), :, 1) : Matrix{F_T}(q)
    if n == 0
        u0 = q isa AbstractVector ? F_T[] : zeros(F_T, 0, size(q_mat, 2))
        return (u = u0, residual = 0.0, radical_leakage = 0.0)
    end

    q_rad = ozaki_matmul(Q_rad, q_mat; num_moduli = num_moduli, backend = backend)
    NQ = ozaki_matmul(N_rad, Q_rad; num_moduli = num_moduli, backend = backend)
    N_rad_eff = ozaki_matmul(Q_rad, NQ; num_moduli = num_moduli, backend = backend)
    noise_tol = 1e-12 * max(1.0, Float64(norm(split.M)))
    rho_tol = noise_tol * noise_tol
    norm_Neff = Float64(norm(N_rad_eff))

    N_adj = Matrix{F_T}(N_rad_eff')
    rho_AAt = if split.rad_dim == 0 || norm_Neff <= noise_tol
        0.0
    else
        AAt = ozaki_matmul(N_rad_eff, N_adj; num_moduli = num_moduli, backend = backend)
        _estimate_spectral_radius_bound(AAt; num_moduli = num_moduli, backend = backend)
    end

    if split.rad_dim == 0 || norm_Neff <= noise_tol || rho_AAt <= rho_tol
        u_mat = zeros(F_T, size(q_mat))
    else
        alpha_mp = 1.0 / (1.05 * rho_AAt)
        X = alpha_mp .* N_adj
        best_X = copy(X)
        normN = max(1.0, Float64(norm(N_rad_eff)))
        best_score = Inf
        best_mp1 = Inf
        min_mp2 = Inf
        norm_blowup_factor = max(10.0, 2.0 * Float64(order))

        for it in 1:maxiter
            X_next = ozaki_hyperpower_step(
                N_rad_eff, X;
                order = order, num_moduli = num_moduli, backend = backend,
            )
            all(isfinite, X_next) || break
            normX = Float64(norm(X))
            normX_next = Float64(norm(X_next))
            if it >= 2 && best_mp1 <= max(tol_f, 1e-8) && normX_next > norm_blowup_factor * max(1e-300, normX)
                break
            end

            step_rel = Float64(norm(X_next - X)) / max(1e-300, normX_next)
            X = X_next

            if step_rel <= 0.25 || it == 1 || it == maxiter
                NX = ozaki_matmul(N_rad_eff, X; num_moduli = num_moduli, backend = backend)
                XN = ozaki_matmul(X, N_rad_eff; num_moduli = num_moduli, backend = backend)
                NXN = ozaki_matmul(NX, N_rad_eff; num_moduli = num_moduli, backend = backend)
                XNX = ozaki_matmul(X, NX; num_moduli = num_moduli, backend = backend)

                mp1 = Float64(norm(NXN - N_rad_eff)) / normN
                mp2 = Float64(norm(XNX - X)) / max(1.0, normX_next)
                mp3 = Float64(norm(NX' - NX)) / max(1.0, Float64(norm(NX)))
                mp4 = Float64(norm(XN' - XN)) / max(1.0, Float64(norm(XN)))

                if mp2 < min_mp2
                    min_mp2 = mp2
                end
                score = max(mp1, mp3, mp4) + 0.01 * mp2
                if score < best_score && (min_mp2 == Inf || mp2 <= 2.5 * max(min_mp2, eps(Float64)))
                    best_X = copy(X)
                    best_score = score
                    best_mp1 = mp1
                end

                if max(mp1, mp2, mp3, mp4) <= tol_f
                    # One polish step if it preserves/improves residual
                    X_pol = ozaki_hyperpower_step(
                        N_rad_eff, X;
                        order = order, num_moduli = num_moduli, backend = backend,
                    )
                    if all(isfinite, X_pol)
                        NX_p = ozaki_matmul(N_rad_eff, X_pol; num_moduli = num_moduli, backend = backend)
                        NXN_p = ozaki_matmul(NX_p, N_rad_eff; num_moduli = num_moduli, backend = backend)
                        if Float64(norm(NXN_p - N_rad_eff)) / normN <= max(mp1, eps(Float64))
                            best_X = X_pol
                        end
                    end
                    break
                end

                # Semiconvergence / rebound guard: stop when rounding singular values start amplifying mp2
                if best_mp1 <= max(tol_f, 1e-10) && mp2 > 4.0 * max(min_mp2, eps(Float64))
                    break
                end
            end
        end

        u_raw = ozaki_matmul(best_X, q_rad; num_moduli = num_moduli, backend = backend)
        u_mat = ozaki_matmul(Q_rad, u_raw; num_moduli = num_moduli, backend = backend)
    end

    Nu = ozaki_matmul(N_rad, u_mat; num_moduli = num_moduli, backend = backend)
    Pu = ozaki_matmul(P_core, u_mat; num_moduli = num_moduli, backend = backend)
    residual = Float64(norm(Nu - q_rad))
    radical_leakage = Float64(norm(Pu))
    u = q isa AbstractVector ? vec(u_mat) : u_mat

    return (u = u, residual = residual, radical_leakage = radical_leakage)
end

end # module OzakiIterativeDrazin
