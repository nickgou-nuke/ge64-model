module DrazinTensorCores

using LinearAlgebra

function _resolve_ozaki_iterative()
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, :OzakiIterativeDrazin) && return getfield(pm, :OzakiIterativeDrazin)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, :OzakiIterativeDrazin)
        include(joinpath(@__DIR__, "OzakiIterativeDrazin.jl"))
    end
    return getfield(@__MODULE__, :OzakiIterativeDrazin)
end

const OzakiIterative = _resolve_ozaki_iterative()

export DrazinSplitting,
       drazin,
       drazin_projectors,
       drazin_radical,
       drazin_split,
       estimate_drazin_index

"""
    DrazinSplitting{T, M}

Holds the full spectral core-radical decomposition of a square matrix `A`:
- `A`       : Original square matrix
- `A_D`     : Drazin inverse `A^D`
- `P_core`  : Oblique active core projector `P_core = A * A^D` (`[A, P_core] = 0`)
- `Q_rad`   : Nilpotent radical projector `Q_rad = I - P_core`
- `N_rad`   : Nilpotent radical operator `N_rad = A * Q_rad` (`N_rad^k = 0`)
- `k`       : Drazin index (smallest `k >= 0` such that `rank(A^(k+1)) == rank(A^k)`)
- `res`     : Residual norm `||A^(k+1) * A^D - A^k||`
- `comm`    : Commutator norm `||A * A^D - A^D * A||`
"""
struct DrazinSplitting{T<:Number, M<:AbstractMatrix{T}}
    A::M
    A_D::M
    P_core::M
    Q_rad::M
    N_rad::M
    k::Int
    res::Float64
    comm::Float64
end

"""
    estimate_drazin_index(A; tol=1e-12)

Estimate the Drazin index `k` of `A`: the smallest integer `k >= 0` such that
`rank(A^(k+1)) == rank(A^k)`.
"""
function estimate_drazin_index(A::AbstractMatrix{T}; tol::Real=1e-12) where {T<:Number}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))

    rank_k = rank(A; rtol=tol)
    if rank_k == n
        return 0
    end

    A_pow = Matrix{T}(A)
    for k in 1:n
        A_pow_next = A_pow * A
        rank_next = rank(A_pow_next; rtol=tol)
        if rank_next == rank_k
            return k
        end
        rank_k = rank_next
        A_pow = A_pow_next
    end
    return n
end

"""
    drazin_split(A; k=nothing, algorithm=:schur_sylvester, tol=1e-12, max_iter=150, num_moduli=16, ozaki_backend=:cpu_ozaki2, spectrum_hint=:auto, dikin_renorm=true)

Compute the complete Drazin core-radical splitting of `A`.
Supported algorithms:
- `:schur_sylvester`     : Ordered Schur + Sylvester block-diagonalization (`O(N^3)`)
- `:newton_schulz`       : Standard FP64 hyperpower / Newton-Schulz iteration
- `:ozaki_newton_schulz` : Eigen-free, SVD-free iterative Newton-Schulz where every
                           matrix multiplication (`A^k`, `B * X`, `X * (2I - B * X)`,
                           `X * B * X`, `A * A_D`) executes via Ozaki-II INT8->FP64
                           CRT split-GEMMs (`OzakiIterativeDrazin.ozaki_matmul`).
                           When `dikin_renorm=true`, rescales `B` into the unit Dikin
                           operator ball (`B_unit = B / s`, `s = ||B||_F`) before
                           Ozaki-II CRT quantization, applies a Dikin-damped step
                           guard when needed, and unscales `B^D = (B_unit)^D / s`.
                           For oscillatory / QRPA spectra (`±iω`), pass
                           `spectrum_hint=:imaginary_qrpa` (or `:auto`, which detects
                           `real(tr(A^2)) < 0`) to iterate on `B = -A^2` and recover
                           `A^D = -A * (-A^2)^D`.
"""
function drazin_split(
    A::AbstractMatrix{T};
    k::Union{Nothing, Int}=nothing,
    algorithm::Symbol=:schur_sylvester,
    tol::Real=1e-12,
    max_iter::Int=150,
    num_moduli::Int=16,
    ozaki_backend::Symbol=:cpu_ozaki2,
    spectrum_hint::Symbol=:auto,
    dikin_renorm::Bool=true,
) where {T<:Number}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))

    idx_k = if k !== nothing
        k
    elseif algorithm == :ozaki_newton_schulz
        2
    else
        estimate_drazin_index(A; tol=tol)
    end

    if idx_k == 0
        A_mat = Matrix{T}(A)
        A_D = Matrix{T}(inv(A_mat))
        Id = Matrix{T}(I, n, n)
        Z0 = zeros(T, n, n)
        return DrazinSplitting(A_mat, A_D, Id, Z0, Z0, 0, 0.0, 0.0)
    end

    if algorithm == :schur_sylvester
        return _drazin_schur_sylvester(A, idx_k; tol=tol)
    elseif algorithm == :newton_schulz
        return _drazin_newton_schulz(A, idx_k; max_iter=max_iter, tol=tol)
    elseif algorithm == :ozaki_newton_schulz
        return _drazin_ozaki_newton_schulz(
            A, idx_k;
            max_iter=max_iter,
            tol=tol,
            num_moduli=num_moduli,
            ozaki_backend=ozaki_backend,
            spectrum_hint=spectrum_hint,
            dikin_renorm=dikin_renorm,
        )
    else
        throw(ArgumentError("Unknown algorithm: $algorithm. Use :schur_sylvester, :newton_schulz, or :ozaki_newton_schulz"))
    end
end

function _drazin_schur_sylvester(A::AbstractMatrix{T}, k::Int; tol::Real=1e-12) where {T<:Number}
    n = size(A, 1)
    A_mat = Matrix{T}(A)
    r = rank(A_mat^k; rtol=tol)

    if r == 0
        Z0 = zeros(T, n, n)
        Id = Matrix{T}(I, n, n)
        return DrazinSplitting(A_mat, Z0, Z0, Id, A_mat, k, 0.0, 0.0)
    end
    if r == n
        A_D = Matrix{T}(inv(A_mat))
        Id = Matrix{T}(I, n, n)
        Z0 = zeros(T, n, n)
        return DrazinSplitting(A_mat, A_D, Id, Z0, Z0, 0, 0.0, 0.0)
    end

    F = schur(complex(Matrix{Float64}(A_mat)))
    # Select the top `r = rank(A^k)` eigenvalues by magnitude so O(eps^(1/k))
    # perturbations of defective zero-eigenvalues are never misclassified as core.
    perm = sortperm(abs.(F.values); rev=true)
    select = falses(n)
    select[perm[1:r]] .= true
    ordschur!(F, select)

    Z = F.Z
    S = F.T

    T11 = S[1:r, 1:r]
    T12 = S[1:r, (r+1):n]
    T22 = S[(r+1):n, (r+1):n]

    # Solve T11 * Y - Y * T22 + T12 = 0
    Y = sylvester(T11, -T22, T12)
    T11_inv = inv(T11)

    P_schur = zeros(ComplexF64, n, n)
    P_schur[1:r, 1:r] .= I(r)
    P_schur[1:r, (r+1):n] .= -Y

    MD_schur = zeros(ComplexF64, n, n)
    MD_schur[1:r, 1:r] .= T11_inv
    MD_schur[1:r, (r+1):n] .= -(T11_inv * Y)

    P_core_c = Z * P_schur * Z'
    M_D_c = Z * MD_schur * Z'

    A_D = T <: Real ? Matrix{T}(real.(M_D_c)) : Matrix{T}(M_D_c)
    P_core = T <: Real ? Matrix{T}(real.(P_core_c)) : Matrix{T}(P_core_c)
    Q_rad = Matrix{T}(I, n, n) - P_core
    N_rad = A_mat * Q_rad

    res = norm(A_mat^(k + 1) * A_D - A_mat^k)
    comm = norm(A_mat * A_D - A_D * A_mat)

    return DrazinSplitting(A_mat, A_D, P_core, Q_rad, N_rad, k, res, comm)
end

function _newton_schulz_positive_core(B::AbstractMatrix{T}, k_B::Int; max_iter::Int=150, tol::Real=1e-12) where {T<:Number}
    n = size(B, 1)
    Id = Matrix{T}(I, n, n)
    Bk = B^k_B
    Bk1 = B * Bk
    # Choose alpha <= 1 / ||B^{k_B + 1}||_2^2 (bounded above by Frobenius norm squared)
    denom = sum(abs2, Bk1)
    if denom <= tol^2
        return zeros(T, n, n)
    end
    alpha = 1.0 / denom
    X = alpha * Bk
    for _ in 1:max_iter
        BX = B * X
        X_next = X * (2.0 * Id - BX)
        if norm(X_next - X, Inf) < tol
            X = X_next
            break
        end
        X = X_next
    end
    return X * B * X
end

function _drazin_newton_schulz(A::AbstractMatrix{T}, k::Int; max_iter::Int=150, tol::Real=1e-12) where {T<:Number}
    n = size(A, 1)
    A_mat = Matrix{T}(A)
    Id = Matrix{T}(I, n, n)

    r_core = rank(A_mat^k; atol=tol)
    if r_core == 0
        Z0 = zeros(T, n, n)
        return DrazinSplitting(A_mat, Z0, Z0, Id, A_mat, k, 0.0, 0.0)
    end

    # Use direct Newton-Schulz when core eigenvalues of A^{k+1} have positive real part;
    # for pure imaginary / oscillatory spectra (e.g., QRPA ±iω), use B = -A^2 whose
    # core eigenvalues are positive real (ω^2), and recover A^D = -A * (-A^2)^D.
    vals = sort(eigvals(complex(Matrix{Float64}(A_mat))); by=abs, rev=true)
    core_vals = vals[1:r_core]
    all_pos_real = all(v -> real(v^(k + 1)) > 0.1 * abs(v^(k + 1)), core_vals)
    all_imag = all(v -> real(-(v^2)) > 0.1 * abs(v^2), core_vals)

    if all_pos_real
        A_D = _newton_schulz_positive_core(A_mat, k; max_iter=max_iter, tol=tol)
    elseif all_imag
        k2 = cld(k, 2)
        B = -(A_mat * A_mat)
        B_D = _newton_schulz_positive_core(B, k2; max_iter=max_iter, tol=tol)
        A_D = -(A_mat * B_D)
    else
        # General complex spectrum fallback: use Schur-Sylvester so result is exact
        return _drazin_schur_sylvester(A_mat, k; tol=tol)
    end

    P_core = A_mat * A_D
    Q_rad = Id - P_core
    N_rad = A_mat * Q_rad

    res = norm(A_mat^(k + 1) * A_D - A_mat^k)
    comm = norm(A_mat * A_D - A_D * A_mat)

    return DrazinSplitting(A_mat, A_D, P_core, Q_rad, N_rad, k, res, comm)
end

function _ozaki_pow(
    A::AbstractMatrix{T},
    p::Int;
    num_moduli::Int=16,
    ozaki_backend::Symbol=:cpu_ozaki2,
) where {T<:Number}
    n = size(A, 1)
    if p == 0
        return Matrix{T}(I, n, n)
    elseif p == 1
        return Matrix{T}(A)
    end
    res = Matrix{T}(A)
    for _ in 2:p
        res = Matrix{T}(OzakiIterative.ozaki_matmul(res, A; num_moduli=num_moduli, backend=ozaki_backend))
    end
    return res
end

function _newton_schulz_ozaki_positive_core(
    B::AbstractMatrix{T},
    k_B::Int;
    max_iter::Int=150,
    tol::Real=1e-12,
    num_moduli::Int=16,
    ozaki_backend::Symbol=:cpu_ozaki2,
    dikin_renorm::Bool=true,
) where {T<:Number}
    n = size(B, 1)
    Id = Matrix{T}(I, n, n)
    s = dikin_renorm ? Float64(norm(B)) : 1.0
    if s <= tol
        return zeros(T, n, n)
    end
    B_unit = dikin_renorm ? Matrix{T}(B ./ s) : Matrix{T}(B)

    Bk = _ozaki_pow(B_unit, k_B; num_moduli=num_moduli, ozaki_backend=ozaki_backend)
    Bk1 = Matrix{T}(OzakiIterative.ozaki_matmul(B_unit, Bk; num_moduli=num_moduli, backend=ozaki_backend))
    denom = sum(abs2, Bk1)
    if denom <= tol^2
        return zeros(T, n, n)
    end
    alpha = 1.0 / denom
    X = alpha * Bk
    for _ in 1:max_iter
        BX = Matrix{T}(OzakiIterative.ozaki_matmul(B_unit, X; num_moduli=num_moduli, backend=ozaki_backend))
        # Dikin step: X_{m+1} = X_m + eta * X_m * (I - B_unit * X_m), with eta = 1
        # inside the quadratic basin and damped eta = 1 / (1 + ||B_unit * X_m||) if > 2.
        step = Matrix{T}(OzakiIterative.ozaki_matmul(X, Id - BX; num_moduli=num_moduli, backend=ozaki_backend))
        bx_norm = norm(BX, Inf)
        eta = (dikin_renorm && bx_norm > 2.0) ? (1.0 / (1.0 + bx_norm)) : 1.0
        X_next = X + eta * step
        if norm(X_next - X, Inf) < tol * max(1.0, norm(X, Inf))
            X = X_next
            break
        end
        X = X_next
    end
    XB = Matrix{T}(OzakiIterative.ozaki_matmul(X, B_unit; num_moduli=num_moduli, backend=ozaki_backend))
    B_unit_D = Matrix{T}(OzakiIterative.ozaki_matmul(XB, X; num_moduli=num_moduli, backend=ozaki_backend))
    return dikin_renorm ? Matrix{T}(B_unit_D ./ s) : B_unit_D
end

function _drazin_ozaki_newton_schulz(
    A::AbstractMatrix{T},
    k::Int;
    max_iter::Int=150,
    tol::Real=1e-12,
    num_moduli::Int=16,
    ozaki_backend::Symbol=:cpu_ozaki2,
    spectrum_hint::Symbol=:auto,
    dikin_renorm::Bool=true,
) where {T<:Number}
    n = size(A, 1)
    A_mat = Matrix{T}(A)
    Id = Matrix{T}(I, n, n)

    sA = dikin_renorm ? Float64(norm(A_mat)) : 1.0
    if sA <= tol
        Z0 = zeros(T, n, n)
        return DrazinSplitting(A_mat, Z0, Z0, Id, A_mat, k, 0.0, 0.0)
    end
    A_unit = dikin_renorm ? Matrix{T}(A_mat ./ sA) : A_mat

    Ak_unit = _ozaki_pow(A_unit, k; num_moduli=num_moduli, ozaki_backend=ozaki_backend)
    if norm(Ak_unit) <= tol
        Z0 = zeros(T, n, n)
        return DrazinSplitting(A_mat, Z0, Z0, Id, A_mat, k, 0.0, 0.0)
    end

    use_imag = if spectrum_hint == :imaginary_qrpa
        true
    elseif spectrum_hint == :positive_real
        false
    elseif spectrum_hint == :auto
        A2 = Matrix{T}(OzakiIterative.ozaki_matmul(A_unit, A_unit; num_moduli=num_moduli, backend=ozaki_backend))
        real(tr(A2)) < -tol
    else
        throw(ArgumentError("Unknown spectrum_hint: $spectrum_hint. Use :auto, :positive_real, or :imaginary_qrpa"))
    end

    if use_imag
        k2 = cld(k, 2)
        B = -Matrix{T}(OzakiIterative.ozaki_matmul(A_unit, A_unit; num_moduli=num_moduli, backend=ozaki_backend))
        B_D = _newton_schulz_ozaki_positive_core(
            B, k2;
            max_iter=max_iter, tol=tol, num_moduli=num_moduli,
            ozaki_backend=ozaki_backend, dikin_renorm=dikin_renorm,
        )
        A_unit_D = -Matrix{T}(OzakiIterative.ozaki_matmul(A_unit, B_D; num_moduli=num_moduli, backend=ozaki_backend))
    else
        A_unit_D = _newton_schulz_ozaki_positive_core(
            A_unit, k;
            max_iter=max_iter, tol=tol, num_moduli=num_moduli,
            ozaki_backend=ozaki_backend, dikin_renorm=dikin_renorm,
        )
    end

    A_D = dikin_renorm ? Matrix{T}(A_unit_D ./ sA) : A_unit_D
    P_core = Matrix{T}(OzakiIterative.ozaki_matmul(A_unit, A_unit_D; num_moduli=num_moduli, backend=ozaki_backend))
    Q_rad = Id - P_core
    N_rad = Matrix{T}(OzakiIterative.ozaki_matmul(A_mat, Q_rad; num_moduli=num_moduli, backend=ozaki_backend))

    Ak = _ozaki_pow(A_mat, k; num_moduli=num_moduli, ozaki_backend=ozaki_backend)
    Ak1_AD = Matrix{T}(OzakiIterative.ozaki_matmul(
        Matrix{T}(OzakiIterative.ozaki_matmul(Ak, A_mat; num_moduli=num_moduli, backend=ozaki_backend)),
        A_D; num_moduli=num_moduli, backend=ozaki_backend,
    ))
    res = norm(Ak1_AD - Ak)
    comm = norm(
        Matrix{T}(OzakiIterative.ozaki_matmul(A_mat, A_D; num_moduli=num_moduli, backend=ozaki_backend)) -
        Matrix{T}(OzakiIterative.ozaki_matmul(A_D, A_mat; num_moduli=num_moduli, backend=ozaki_backend))
    )

    return DrazinSplitting(A_mat, A_D, P_core, Q_rad, N_rad, k, res, comm)
end

drazin(A::AbstractMatrix; kwargs...) = drazin_split(A; kwargs...).A_D
drazin_projectors(A::AbstractMatrix; kwargs...) = (s = drazin_split(A; kwargs...); (s.P_core, s.Q_rad))
drazin_radical(A::AbstractMatrix; kwargs...) = drazin_split(A; kwargs...).N_rad

end # module DrazinTensorCores
