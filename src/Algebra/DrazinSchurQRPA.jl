# SPDX-License-Identifier: Apache-2.0
"""
    DrazinSchurQRPA

Schur–Sylvester Drazin core/radical decomposition for QRPA stability generators
and Penrose infinity-twistor symmetry breaking across the `Λ → 0 / Δ → 0`
index-2 nilpotent transition, without throwing `SingularException`.

Aligned with:
- `InfoGeometry.Algebraic.GoldstoneThoulessValatinDrazin` (`ParabolicSouriauFlow`)
- `InfoGeometry.PartitionBridge` (`DrazinMoorePenrosePartitionBridge`)
- `InfoGeometry.Synthesis.BakamjianThomasTwistorLift`
"""
module DrazinSchurQRPA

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

const _GTV_MOD = _resolve_sibling(:GoldstoneThoulessValatin, joinpath(@__DIR__, "GoldstoneThoulessValatin.jl"))
if !isdefined(@__MODULE__, :GoldstoneThoulessValatin)
    const GoldstoneThoulessValatin = _GTV_MOD
end

const _DCNS_MOD = _resolve_sibling(:DrazinCoreNilpotentSchur, joinpath(@__DIR__, "DrazinCoreNilpotentSchur.jl"))
if !isdefined(@__MODULE__, :DrazinCoreNilpotentSchur)
    const DrazinCoreNilpotentSchur = _DCNS_MOD
end

const _CSBT_MOD = _resolve_sibling(:CovariantSouriauBakamjianThomas, joinpath(@__DIR__, "CovariantSouriauBakamjianThomas.jl"))
if !isdefined(@__MODULE__, :CovariantSouriauBakamjianThomas)
    const CovariantSouriauBakamjianThomas = _CSBT_MOD
end

using .GoldstoneThoulessValatin: DrazinCoreRadical,
                                 extract_inverse_inertia,
                                 extract_thouless_valatin_tensor,
                                 verify_drazin_symplectic_certificates
using .DrazinCoreNilpotentSchur: drazin_schur_newton_schulz
using .CovariantSouriauBakamjianThomas: ETA_MINK,
                                       CovariantSouriauElement,
                                       minkowski_dot,
                                       rest_frame_souriau_element,
                                       lorentz_bivector_matrix,
                                       lorentz_boost_matrix,
                                       lorentz_transform_souriau_element,
                                       lorentz_transform_poincare_charges,
                                       covariant_souriau_pairing

export DrazinSchurQRPASplit,
       drazin_schur_qrpa,
       to_drazin_core_radical,
       solve_cranking_response,
       extract_qrpa_inverse_inertia,
       extract_qrpa_stability_pairing,
       extract_qrpa_inertia_tensor,
       compute_rotational_band,
       twistor_symplectic_form,
       infinity_twistor_matrix,
       lambda_delta_deformation_matrix,
       lambda_delta_transition_check,
       twistor_infinity_pairing,
       twistor_bakamjian_thomas_lift

"""
    DrazinSchurQRPASplit{T<:Number}

Schur–Sylvester Drazin core/radical decomposition `(M, J)` preserving the
exact Sylvester decoupling `X` (`T11 * X - X * T22 = T12`) and Schur blocks
`(Z, T, T11, T12, T22)` across invertible (`Λ ≠ 0 / Δ ≠ 0`) and index-2
nilpotent (`Λ → 0 / Δ → 0`) regimes.
"""
struct DrazinSchurQRPASplit{T<:Number}
    M::Matrix{ComplexF64}
    J::Matrix{ComplexF64}
    M_D::Matrix{ComplexF64}
    P_core::Matrix{ComplexF64}
    Q_rad::Matrix{ComplexF64}
    M_core::Matrix{ComplexF64}
    N_rad::Matrix{ComplexF64}
    Z::Matrix{ComplexF64}
    T::Matrix{ComplexF64}
    T11::Matrix{ComplexF64}
    T12::Matrix{ComplexF64}
    T22::Matrix{ComplexF64}
    X::Matrix{ComplexF64}
    S_schur::Matrix{ComplexF64}
    core_dim::Int
    rad_dim::Int
    is_nilpotent_limit::Bool
    drazin_residual::Float64
    nilpotent_residual::Float64
    symplectic_residual::Float64
    ldu_residual::Float64
end

function DrazinSchurQRPASplit(M::AbstractMatrix, J::AbstractMatrix; kwargs...)
    return drazin_schur_qrpa(M, J; kwargs...)
end

function DrazinSchurQRPASplit(
    A0::AbstractMatrix,
    B::AbstractMatrix,
    C::AbstractMatrix,
    D::AbstractMatrix,
    J::AbstractMatrix;
    kwargs...,
)
    return drazin_schur_qrpa(A0, B, C, D, J; kwargs...)
end

"""
    to_drazin_core_radical(split::DrazinSchurQRPASplit) -> DrazinCoreRadical{ComplexF64}

Adapt a `DrazinSchurQRPASplit` to `GoldstoneThoulessValatin.DrazinCoreRadical`
for read-only certificate verification and inertia extraction.
"""
function to_drazin_core_radical(split::DrazinSchurQRPASplit)
    return DrazinCoreRadical(
        split.M,
        split.M_D,
        split.P_core,
        split.Q_rad,
        split.M_core,
        split.N_rad,
        split.core_dim,
        split.rad_dim,
    )
end

@inline function _solve_upper_triangular_inv(T11::Matrix{ComplexF64})::Matrix{ComplexF64}
    r = size(T11, 1)
    r == 0 && return zeros(ComplexF64, 0, 0)
    Ir = Matrix{ComplexF64}(I, r, r)
    return Matrix{ComplexF64}(UpperTriangular(T11) \ Ir)
end

@inline function _solve_schur_sylvester(
    T11::Matrix{ComplexF64},
    T12::Matrix{ComplexF64},
    T22::Matrix{ComplexF64},
)::Matrix{ComplexF64}
    C_out, scale = LAPACK.trsyl!('N', 'N', copy(T11), copy(T22), copy(T12), -1)
    if abs(scale) > 1e-300
        return C_out ./ scale
    end
    return sylvester(T11, -T22, -T12)
end

@inline function _resolve_schur_tol(
    Mc::Matrix{ComplexF64},
    tol::Union{Nothing,Real},
    index_k::Int,
)::Float64
    if tol !== nothing
        tol_f = Float64(tol)
        tol_f >= 0.0 && isfinite(tol_f) ||
            throw(ArgumentError("tol must be finite and non-negative"))
        return tol_f
    end
    isempty(Mc) && return 1e-6
    m_norm = max(1.0, opnorm(Mc))
    k_eff = max(1, index_k)
    return max(1e-6, 100.0 * (m_norm * eps(Float64))^(1.0 / k_eff))
end

function _schur_drazin_core_only(
    A0::Matrix{ComplexF64};
    tol::Union{Nothing,Real}=nothing,
    index_k::Int=2,
)::Matrix{ComplexF64}
    n = size(A0, 1)
    n == 0 && return zeros(ComplexF64, 0, 0)
    tol_f = _resolve_schur_tol(A0, tol, index_k)
    F = schur(A0)
    select = abs.(F.values) .> tol_f
    r = count(select)
    if r == 0
        return zeros(ComplexF64, n, n)
    elseif r == n
        Z = Matrix{ComplexF64}(F.Z)
        T11 = Matrix{ComplexF64}(F.T)
        T11_inv = _solve_upper_triangular_inv(T11)
        return Z * T11_inv * Z'
    end
    ordschur!(F, select)
    Z = Matrix{ComplexF64}(F.Z)
    T = Matrix{ComplexF64}(F.T)
    T11 = T[1:r, 1:r]
    T12 = T[1:r, (r + 1):n]
    T22 = T[(r + 1):n, (r + 1):n]
    X = _solve_schur_sylvester(T11, T12, T22)
    T11_inv = _solve_upper_triangular_inv(T11)
    MD_schur = zeros(ComplexF64, n, n)
    MD_schur[1:r, 1:r] .= T11_inv
    MD_schur[1:r, (r + 1):n] .= T11_inv * X
    return Z * MD_schur * Z'
end

"""
    drazin_schur_qrpa(M, J; tol=nothing, nilpotent_tol=1e-10, index_k=2, maxiter=150)

Compute the Schur–Sylvester Drazin core/radical decomposition of `(M, J)`
without ever calling `inv(M)` or `inv(T22)`. Handles `r == 0` (pure radical),
`r == n` (pure core), and `0 < r < n` (mixed core + radical) across the
`Λ → 0 / Δ → 0` transition with zero `SingularException`.
When `tol === nothing`, uses an operator-norm and index-aware threshold
`max(1e-6, 100 * (max(1, ‖M‖₂) * eps(Float64))^(1 / index_k))`.
"""
function drazin_schur_qrpa(
    M::AbstractMatrix{T_el},
    J::AbstractMatrix;
    tol::Union{Nothing,Real}=nothing,
    nilpotent_tol::Real=1e-10,
    index_k::Int=2,
    maxiter::Int=150,
) where {T_el<:Number}
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("M must be square, got $(size(M))"))
    size(J, 1) == n && size(J, 2) == n ||
        throw(DimensionMismatch("J must be square of size ($n, $n), got $(size(J))"))

    nil_tol_f = Float64(nilpotent_tol)
    nil_tol_f >= 0.0 && isfinite(nil_tol_f) ||
        throw(ArgumentError("nilpotent_tol must be finite and non-negative"))
    index_k >= 1 || throw(ArgumentError("index_k must be >= 1, got $index_k"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be >= 1, got $maxiter"))

    Mc = Matrix{ComplexF64}(M)
    Jc = Matrix{ComplexF64}(J)
    all(isfinite, Mc) || throw(ArgumentError("M entries must be finite"))
    all(isfinite, Jc) || throw(ArgumentError("J entries must be finite"))
    tol_f = _resolve_schur_tol(Mc, tol, index_k)

    if n == 0
        Z0 = zeros(ComplexF64, 0, 0)
        return DrazinSchurQRPASplit{ComplexF64}(
            Mc, Jc, Z0, Z0, Z0, Z0, Z0, Z0, Z0, Z0, Z0, Z0, Z0, Z0,
            0, 0, true, 0.0, 0.0, 0.0, 0.0,
        )
    end

    F = schur(Mc)
    select = abs.(F.values) .> tol_f
    r = count(select)

    if r == 0
        Z = Matrix{ComplexF64}(F.Z)
        T = Matrix{ComplexF64}(F.T)
        M_D = zeros(ComplexF64, n, n)
        P_core = zeros(ComplexF64, n, n)
        Q_rad = Matrix{ComplexF64}(I, n, n)
        M_core = zeros(ComplexF64, n, n)
        N_rad = copy(Mc)
        T11 = zeros(ComplexF64, 0, 0)
        T12 = zeros(ComplexF64, 0, n)
        T22 = copy(T)
        X = zeros(ComplexF64, 0, n)
        S_schur = zeros(ComplexF64, 0, 0)
        is_nilpotent_limit = true
    elseif r == n
        Z = Matrix{ComplexF64}(F.Z)
        T = Matrix{ComplexF64}(F.T)
        T11 = copy(T)
        T12 = zeros(ComplexF64, n, 0)
        T22 = zeros(ComplexF64, 0, 0)
        X = zeros(ComplexF64, n, 0)
        T11_inv = _solve_upper_triangular_inv(T11)
        M_D = Z * T11_inv * Z'
        P_core = Matrix{ComplexF64}(I, n, n)
        Q_rad = zeros(ComplexF64, n, n)
        M_core = copy(Mc)
        N_rad = zeros(ComplexF64, n, n)
        S_schur = copy(T11)
        is_nilpotent_limit = false
    else
        ordschur!(F, select)
        Z = Matrix{ComplexF64}(F.Z)
        T = Matrix{ComplexF64}(F.T)
        T11 = T[1:r, 1:r]
        T12 = T[1:r, (r + 1):n]
        T22 = T[(r + 1):n, (r + 1):n]

        X = _solve_schur_sylvester(T11, T12, T22)
        T11_inv = _solve_upper_triangular_inv(T11)

        P_schur = zeros(ComplexF64, n, n)
        P_schur[1:r, 1:r] .= Matrix{ComplexF64}(I, r, r)
        P_schur[1:r, (r + 1):n] .= X

        MD_schur = zeros(ComplexF64, n, n)
        MD_schur[1:r, 1:r] .= T11_inv
        MD_schur[1:r, (r + 1):n] .= T11_inv * X

        P_core = Z * P_schur * Z'
        M_D = Z * MD_schur * Z'
        Q_rad = Matrix{ComplexF64}(I, n, n) - P_core
        M_core = Mc * P_core
        N_rad = Mc * Q_rad
        S_schur = copy(T11)
        N_pow = N_rad^index_k
        is_nilpotent_limit = norm(N_pow) <= nil_tol_f * max(1.0, norm(N_rad)^index_k)
    end

    Mc_pow_k = Mc^index_k
    drazin_residual = max(
        norm(Mc * M_D - M_D * Mc),
        norm(M_D * Mc * M_D - M_D),
        norm((Mc_pow_k * Mc) * M_D - Mc_pow_k),
    )
    nilpotent_residual = norm(N_rad^index_k)
    symplectic_residual = norm(Jc * Mc + transpose(Mc) * Jc)

    return DrazinSchurQRPASplit{ComplexF64}(
        Mc, Jc, M_D, P_core, Q_rad, M_core, N_rad,
        Z, T, T11, T12, T22, X, S_schur,
        r, n - r, is_nilpotent_limit,
        drazin_residual, nilpotent_residual, symplectic_residual, 0.0,
    )
end

"""
    drazin_schur_qrpa(A0, B, C, D, J; tol=1e-6, nilpotent_tol=1e-10, index_k=2, maxiter=150)

Block-partitioned overload building `M_full = [A0 B; C D]` and computing
the Schur–Drazin complement `S_schur = D - C * A0_D * B` and `ldu_residual`.
"""
function drazin_schur_qrpa(
    A0::AbstractMatrix,
    B::AbstractMatrix,
    C::AbstractMatrix,
    D::AbstractMatrix,
    J::AbstractMatrix;
    tol::Union{Nothing,Real}=nothing,
    nilpotent_tol::Real=1e-10,
    index_k::Int=2,
    maxiter::Int=150,
)
    n0 = size(A0, 1)
    size(A0, 2) == n0 || throw(DimensionMismatch("A0 must be square, got $(size(A0))"))
    nd = size(D, 1)
    size(D, 2) == nd || throw(DimensionMismatch("D must be square, got $(size(D))"))
    size(B) == (n0, nd) || throw(DimensionMismatch("B must have size ($n0, $nd), got $(size(B))"))
    size(C) == (nd, n0) || throw(DimensionMismatch("C must have size ($nd, $n0), got $(size(C))"))

    A0_c = Matrix{ComplexF64}(A0)
    Bc = Matrix{ComplexF64}(B)
    Cc = Matrix{ComplexF64}(C)
    Dc = Matrix{ComplexF64}(D)
    M_full = vcat(hcat(A0_c, Bc), hcat(Cc, Dc))

    full_split = drazin_schur_qrpa(
        M_full, J;
        tol=tol, nilpotent_tol=nilpotent_tol, index_k=index_k, maxiter=maxiter,
    )

    A0_D = _schur_drazin_core_only(A0_c; tol=tol, index_k=index_k)
    S_schur = Dc - Cc * A0_D * Bc
    ldu_residual = norm(Dc - Cc * A0_D * Bc - S_schur)

    return DrazinSchurQRPASplit{ComplexF64}(
        full_split.M, full_split.J, full_split.M_D,
        full_split.P_core, full_split.Q_rad,
        full_split.M_core, full_split.N_rad,
        full_split.Z, full_split.T,
        full_split.T11, full_split.T12, full_split.T22,
        full_split.X, S_schur,
        full_split.core_dim, full_split.rad_dim,
        full_split.is_nilpotent_limit,
        full_split.drazin_residual, full_split.nilpotent_residual,
        full_split.symplectic_residual, ldu_residual,
    )
end

"""
    solve_cranking_response(split::DrazinSchurQRPASplit, q; reg_tol=1e-12)

Solve the Thouless–Valatin cranking response `M * u = q`.
When `split.rad_dim > 0`, never computes `M_D * q` (which vanishes on `ker M ⊆ im Q_rad`);
instead solves `T22 * w2 = q2` via rank-safe `pinv(split.T22; rtol=reg_tol) * q2`
and reconstructs `u = split.Z * vcat(-split.X * w2, w2)` strictly inside `im Q_rad`.
When `split.rad_dim == 0`, returns the core response `u = split.M_D * q`.
"""
function solve_cranking_response(
    split::DrazinSchurQRPASplit,
    q::AbstractVector;
    reg_tol::Real=1e-12,
)
    n = size(split.M, 1)
    length(q) == n || throw(DimensionMismatch("q must have length $n, got $(length(q))"))
    rtol_f = Float64(reg_tol)
    rtol_f >= 0.0 && isfinite(rtol_f) ||
        throw(ArgumentError("reg_tol must be finite and non-negative"))

    qc = Vector{ComplexF64}(q)
    if n == 0
        return (u=ComplexF64[], residual=0.0, radical_leakage=0.0, in_radical=false)
    end

    if split.rad_dim == 0
        u = split.M_D * qc
        residual = norm(split.M * u - qc)
        return (u=u, residual=residual, radical_leakage=0.0, in_radical=false)
    end

    r = split.core_dim
    q_Z = split.Z' * qc
    q2 = q_Z[(r + 1):n]
    atol_f = rtol_f * max(1.0, opnorm(split.M))
    w2 = pinv(split.T22; atol=atol_f, rtol=rtol_f) * q2
    u = split.Z * vcat(-split.X * w2, w2)
    residual = norm(split.M * u - qc)
    radical_leakage = norm(split.P_core * u)
    return (u=u, residual=residual, radical_leakage=radical_leakage, in_radical=true)
end

"""
    extract_qrpa_inverse_inertia(split::DrazinSchurQRPASplit, p_trial)

Contamination-invariant Drazin radical inverse inertia
`I_TV⁻¹ = (N_rad * p_trial)ᵀ * J * p_trial`.
"""
function extract_qrpa_inverse_inertia(split::DrazinSchurQRPASplit, p_trial::AbstractVector)
    n = size(split.M, 1)
    length(p_trial) == n ||
        throw(DimensionMismatch("p_trial must have length $n, got $(length(p_trial))"))
    return extract_inverse_inertia(to_drazin_core_radical(split), split.J, Vector{ComplexF64}(p_trial))
end

"""
    extract_qrpa_stability_pairing(split::DrazinSchurQRPASplit, p_trial)

Total stability pairing `(M * p_trial)ᵀ * J * p_trial`, matching
`(M_core * p)ᵀ J p + (N_rad * p)ᵀ J p` across both `Δ ≠ 0` and `Δ → 0`.
"""
function extract_qrpa_stability_pairing(split::DrazinSchurQRPASplit, p_trial::AbstractVector)
    n = size(split.M, 1)
    length(p_trial) == n ||
        throw(DimensionMismatch("p_trial must have length $n, got $(length(p_trial))"))
    pc = Vector{ComplexF64}(p_trial)
    return transpose(split.M * pc) * split.J * pc
end

"""
    extract_qrpa_inertia_tensor(split::DrazinSchurQRPASplit, U)

Thouless–Valatin inertia tensor `I[a, b] = (N_rad * u_a)ᵀ * J * u_b`
delegated to `GoldstoneThoulessValatin.extract_thouless_valatin_tensor`.
"""
function extract_qrpa_inertia_tensor(split::DrazinSchurQRPASplit, U::AbstractMatrix)
    n = size(split.M, 1)
    size(U, 1) == n ||
        throw(DimensionMismatch("U must have $n rows, got $(size(U, 1))"))
    return extract_thouless_valatin_tensor(to_drazin_core_radical(split), split.J, Matrix{ComplexF64}(U))
end

"""
    compute_rotational_band(I_TV_or_mu, J_spins; E0=0.0, hbar=1.0, M_inv=nothing, P3=nothing, inv_inertia_mode=false)
    compute_rotational_band(split::DrazinSchurQRPASplit, p_trial::AbstractVector, J_spins; ...)
    compute_rotational_band(split::DrazinSchurQRPASplit, U::AbstractMatrix, J_spins; ...)

Compute nuclear rotational band energies `E(J) = E0 + (ħ² / 2 I_TV) J(J+1)`
and optional Bakamjian–Thomas invariant mass / Pauli–Lubanski Casimir
`W² = -M_inv(J)² J(J+1)`. Handles `μ = 0` (`I_TV = Inf`) cleanly.
"""
function compute_rotational_band(
    I_TV_or_mu::Real,
    J_spins::AbstractVector{<:Real};
    E0::Real=0.0,
    hbar::Real=1.0,
    M_inv::Union{Nothing,Real}=nothing,
    P3::Union{Nothing,AbstractVector{<:Real}}=nothing,
    inv_inertia_mode::Bool=false,
)
    E0_f = Float64(E0)
    hbar_f = Float64(hbar)
    isfinite(E0_f) || throw(ArgumentError("E0 must be finite"))
    hbar_f > 0.0 && isfinite(hbar_f) || throw(ArgumentError("hbar must be finite and positive"))
    all(j -> isfinite(Float64(j)) && Float64(j) >= 0.0, J_spins) ||
        throw(ArgumentError("J_spins entries must be finite and non-negative"))

    val = Float64(I_TV_or_mu)
    !isnan(val) || throw(ArgumentError("I_TV_or_mu must not be NaN"))

    if inv_inertia_mode
        isfinite(val) && val >= 0.0 ||
            throw(ArgumentError("inverse inertia mu must be finite and non-negative, got $val"))
        mu = val
        I_TV = mu > 0.0 ? inv(mu) : Inf
    else
        val > 0.0 || throw(ArgumentError("moment of inertia I_TV must be positive, got $val"))
        I_TV = val
        mu = inv(I_TV)
    end

    J_vec = Float64.(J_spins)
    rot_energies = (0.5 * hbar_f * hbar_f * mu) .* (J_vec .* (J_vec .+ 1.0))
    energies = E0_f .+ rot_energies
    transition_energies = length(energies) >= 2 ? diff(energies) : Float64[]

    if M_inv === nothing
        M_inv_band = nothing
        bt_energies = nothing
        casimir_W2 = nothing
    else
        m0 = Float64(M_inv)
        m0 >= 0.0 && isfinite(m0) || throw(ArgumentError("M_inv must be finite and non-negative"))
        p3 = P3 === nothing ? zeros(Float64, 3) : Float64.(P3)
        length(p3) == 3 || throw(DimensionMismatch("P3 must have length 3, got $(length(p3))"))
        all(isfinite, p3) || throw(ArgumentError("P3 entries must be finite"))
        p3_sq = dot(p3, p3)
        M_inv_band = m0 .+ rot_energies
        bt_energies = sqrt.(M_inv_band .^ 2 .+ p3_sq)
        casimir_W2 = .-(M_inv_band .^ 2) .* J_vec .* (J_vec .+ 1.0)
    end

    return (
        J_spins=J_vec,
        I_TV=I_TV,
        mu=mu,
        E0=E0_f,
        hbar=hbar_f,
        energies=energies,
        transition_energies=transition_energies,
        M_inv_band=M_inv_band,
        bt_energies=bt_energies,
        casimir_W2=casimir_W2,
    )
end

function compute_rotational_band(
    split::DrazinSchurQRPASplit,
    p_trial::AbstractVector,
    J_spins::AbstractVector{<:Real};
    E0::Real=0.0,
    hbar::Real=1.0,
    M_inv::Union{Nothing,Real}=nothing,
    P3::Union{Nothing,AbstractVector{<:Real}}=nothing,
)
    mu_raw = extract_qrpa_inverse_inertia(split, p_trial)
    abs(imag(mu_raw)) <= 1e-10 * max(1.0, abs(mu_raw)) ||
        throw(ArgumentError("extracted inverse inertia has non-negligible imaginary part: $mu_raw"))
    mu = real(mu_raw)
    if -1e-10 <= mu < 0.0
        mu = 0.0
    end
    mu >= 0.0 || throw(ArgumentError("extracted inverse inertia must be non-negative, got $mu"))
    return compute_rotational_band(
        mu, J_spins;
        E0=E0, hbar=hbar, M_inv=M_inv, P3=P3, inv_inertia_mode=true,
    )
end

function compute_rotational_band(
    split::DrazinSchurQRPASplit,
    U::AbstractMatrix,
    J_spins::AbstractVector{<:Real};
    E0::Real=0.0,
    hbar::Real=1.0,
    M_inv::Union{Nothing,Real}=nothing,
    P3::Union{Nothing,AbstractVector{<:Real}}=nothing,
    axis::Union{Nothing,Int}=nothing,
)
    I_tensor = extract_qrpa_inertia_tensor(split, U)
    k = size(I_tensor, 1)
    k >= 1 || throw(ArgumentError("cranking matrix U must have at least 1 column"))
    I_real = 0.5 .* real.(I_tensor .+ transpose(I_tensor))
    I_eff = if axis !== nothing
        1 <= axis <= k || throw(ArgumentError("axis must be in 1:$k, got $axis"))
        I_real[axis, axis]
    elseif k == 1
        I_real[1, 1]
    else
        nz = count(x -> abs(x) > 1e-12, diag(I_real))
        nz > 0 ? tr(I_real) / nz : 0.0
    end

    band = if abs(I_eff) <= 1e-12
        compute_rotational_band(
            0.0, J_spins;
            E0=E0, hbar=hbar, M_inv=M_inv, P3=P3, inv_inertia_mode=true,
        )
    else
        I_eff > 0.0 || throw(ArgumentError("effective inertia must be positive, got $I_eff"))
        compute_rotational_band(
            I_eff, J_spins;
            E0=E0, hbar=hbar, M_inv=M_inv, P3=P3, inv_inertia_mode=false,
        )
    end
    return merge(band, (; I_tensor=I_tensor))
end

# ============================================================================
# Twistor Symmetry Breaking & Relativistic Bakamjian–Thomas Lift Helpers
# ============================================================================

"""
    twistor_symplectic_form() -> Matrix{Float64}

Construct the `4×4` twistor symplectic form `J_twistor = [0 Eminus; Eminus 0]`
with `Eminus = [0 1; -1 0]`, satisfying `J_twistorᵀ = -J_twistor`, `J_twistor² = -I₄`,
and `J_twistor * O_Lambda + O_Lambdaᵀ * J_twistor = 0` for all `Lambda`.
"""
function twistor_symplectic_form()::Matrix{Float64}
    Eminus = Float64[0.0 1.0; -1.0 0.0]
    Z2 = zeros(Float64, 2, 2)
    return vcat(hcat(Z2, Eminus), hcat(Eminus, Z2))
end

"""
    infinity_twistor_matrix(; Lambda=0.0) -> Matrix{Float64}

Construct the `4×4` real raised infinity-twistor generator `O_Lambda`
satisfying `O_Lambda² = -(Lambda / 6) * I₄` and `O_0² = 0` (index-2 nilpotent).
"""
function infinity_twistor_matrix(; Lambda::Real=0.0)::Matrix{Float64}
    lam = Float64(Lambda)
    isfinite(lam) || throw(ArgumentError("Lambda must be finite"))
    lam6 = lam / 6.0
    return Float64[
        0.0   0.0  0.0  -lam6;
        0.0   0.0  lam6  0.0;
        0.0  -1.0  0.0   0.0;
        1.0   0.0  0.0   0.0
    ]
end

"""
    lambda_delta_deformation_matrix(kappa, delta) -> (M, J)

Return the `2×2` Goldstone–infinity deformation pair
`M = [0 kappa; delta 0]` and `J = [0 1; -1 0]`, satisfying `J*M + Mᵀ*J = 0`
for all `(kappa, delta)` and transitioning from invertible/diagonalizable
(`kappa * delta != 0`) to index-2 nilpotent (`delta = 0`).
"""
function lambda_delta_deformation_matrix(kappa::Real, delta::Real)
    k = Float64(kappa)
    d = Float64(delta)
    isfinite(k) && isfinite(d) || throw(ArgumentError("kappa and delta must be finite"))
    M = Float64[0.0 k; d 0.0]
    J = Float64[0.0 1.0; -1.0 0.0]
    return M, J
end

"""
    lambda_delta_transition_check(kappa, delta; tol=1e-6)

Run `drazin_schur_qrpa` across the `Λ ↔ Δ` deformation without `SingularException`,
returning `(split, mu_radical, mu_total, is_nilpotent_limit, casimir_delta)`.
"""
function lambda_delta_transition_check(kappa::Real, delta::Real; tol::Real=1e-6)
    M, J = lambda_delta_deformation_matrix(kappa, delta)
    split = drazin_schur_qrpa(M, J; tol=tol)
    p_trial = Float64[0.0, 1.0]
    mu_radical = real(extract_qrpa_inverse_inertia(split, p_trial))
    mu_total = real(extract_qrpa_stability_pairing(split, p_trial))
    return (
        split=split,
        mu_radical=mu_radical,
        mu_total=mu_total,
        is_nilpotent_limit=split.is_nilpotent_limit,
        casimir_delta=Float64(kappa) * Float64(delta),
    )
end

"""
    twistor_infinity_pairing(Z1, Z2)

Evaluate the Penrose infinity-twistor pairing `I_Z = π₁[1] π₂[2] - π₁[2] π₂[1]`,
invariant rest mass `M_inv = |I_Z|`, `paper_mass_sq = 2 |I_Z|²`, and Pauli-extracted
4-momentum `P4` from `H = π₁† π₁ + π₂† π₂` (`minkowski_dot(P4, P4) ≈ |I_Z|²`).
"""
function twistor_infinity_pairing(Z1::AbstractVector{<:Number}, Z2::AbstractVector{<:Number})
    length(Z1) == 4 && length(Z2) == 4 ||
        throw(DimensionMismatch("twistors Z1 and Z2 must have length 4"))
    z1 = Vector{ComplexF64}(Z1)
    z2 = Vector{ComplexF64}(Z2)
    all(isfinite, z1) && all(isfinite, z2) ||
        throw(ArgumentError("twistor entries must be finite"))

    pi1 = z1[3:4]
    pi2 = z2[3:4]
    I_Z = pi1[1] * pi2[2] - pi1[2] * pi2[1]
    M_inv_sq = abs2(I_Z)
    M_inv = sqrt(M_inv_sq)
    paper_mass_sq = 2.0 * M_inv_sq

    # H[a, b] = conj(pi1[a]) * pi1[b] + conj(pi2[a]) * pi2[b]
    H = conj.(pi1) * transpose(pi1) + conj.(pi2) * transpose(pi2)
    P4 = Float64[
        real(H[1, 1] + H[2, 2]) / 2.0,
        real(H[1, 2] + H[2, 1]) / 2.0,
        imag(H[2, 1] - H[1, 2]) / 2.0,
        real(H[1, 1] - H[2, 2]) / 2.0,
    ]
    P2 = minkowski_dot(P4, P4)

    return (
        I_Z=I_Z,
        M_inv=M_inv,
        M_inv_sq=M_inv_sq,
        paper_mass_sq=paper_mass_sq,
        H=H,
        P4=P4,
        P2=P2,
        det_H=det(H),
    )
end

@inline function _cross3(a::Vector{Float64}, b::Vector{Float64})::Vector{Float64}
    return Float64[
        a[2] * b[3] - a[3] * b[2],
        a[3] * b[1] - a[1] * b[3],
        a[1] * b[2] - a[2] * b[1],
    ]
end

"""
    twistor_bakamjian_thomas_lift(Z1, Z2; J_spin=(0.0, 0.0, 0.5), X_cm=(0.0, 0.0, 0.0),
                                  T_MeV=1.0, omega=(0.0, 0.0, 0.0), accel=(0.0, 0.0, 0.0), Lambda=0.0)

Lift a two-twistor pair `(Z1, Z2)` to Bakamjian–Thomas Poincaré generators
`(P4, J_tot, K_bt, W4)` with invariant mass `M_inv = |I_{αβ} Z1^α Z2^β|`,
verify `P² = M_inv²`, `W·P = 0`, `W² = -M_inv² ||J_spin||²`, and evaluate
`covariant_souriau_pairing` plus `SO⁺(3,1)` boost invariance via
`CovariantSouriauBakamjianThomas`.
"""
function twistor_bakamjian_thomas_lift(
    Z1::AbstractVector{<:Number},
    Z2::AbstractVector{<:Number};
    J_spin::Union{AbstractVector{<:Real},NTuple{3,<:Real}}=(0.0, 0.0, 0.5),
    X_cm::Union{AbstractVector{<:Real},NTuple{3,<:Real}}=(0.0, 0.0, 0.0),
    T_MeV::Real=1.0,
    omega::Union{AbstractVector{<:Real},NTuple{3,<:Real}}=(0.0, 0.0, 0.0),
    accel::Union{AbstractVector{<:Real},NTuple{3,<:Real}}=(0.0, 0.0, 0.0),
    Lambda::Real=0.0,
)
    length(J_spin) == 3 || throw(DimensionMismatch("J_spin must have 3 components"))
    length(X_cm) == 3 || throw(DimensionMismatch("X_cm must have 3 components"))
    j_spin = Float64[Float64(J_spin[1]), Float64(J_spin[2]), Float64(J_spin[3])]
    x_cm = Float64[Float64(X_cm[1]), Float64(X_cm[2]), Float64(X_cm[3])]
    all(isfinite, j_spin) || throw(ArgumentError("J_spin must be finite"))
    all(isfinite, x_cm) || throw(ArgumentError("X_cm must be finite"))

    pair = twistor_infinity_pairing(Z1, Z2)
    M_inv = pair.M_inv
    P4 = pair.P4
    P0 = P4[1]
    p3 = P4[2:4]

    L_orb = _cross3(x_cm, p3)
    J_tot = L_orb .+ j_spin
    denom = M_inv + P0
    K_bt = if denom > 0.0
        P0 .* x_cm .+ _cross3(p3, j_spin) ./ denom
    else
        zeros(Float64, 3)
    end

    W0 = dot(p3, J_tot)
    W_vec = P0 .* J_tot .- _cross3(K_bt, p3)
    W4 = Float64[W0, W_vec[1], W_vec[2], W_vec[3]]

    casimir_P2_err = abs(minkowski_dot(P4, P4) - M_inv * M_inv)
    pauli_orth_err = abs(minkowski_dot(W4, P4))
    casimir_W2_err = abs(minkowski_dot(W4, W4) + (M_inv * M_inv) * dot(j_spin, j_spin))

    M_bivector = lorentz_bivector_matrix(J_tot, -K_bt)
    zeta = rest_frame_souriau_element(T_MeV, omega; accel=accel)
    souriau_pairing = covariant_souriau_pairing(zeta, P4, M_bivector)

    Lambda_boost = lorentz_boost_matrix([0.3, -0.4, 0.5], 0.45)
    zeta_boost = lorentz_transform_souriau_element(Lambda_boost, zeta)
    Q_boost = lorentz_transform_poincare_charges(Lambda_boost, P4, M_bivector)
    souriau_pairing_boosted = covariant_souriau_pairing(zeta_boost, Q_boost.P, Q_boost.M)
    boost_invariance_err = abs(souriau_pairing_boosted - souriau_pairing)

    O_Lambda = infinity_twistor_matrix(; Lambda=Lambda)
    J_twistor = twistor_symplectic_form()
    twistor_split = drazin_schur_qrpa(O_Lambda, J_twistor)

    ok = max(casimir_P2_err, pauli_orth_err, casimir_W2_err, boost_invariance_err) < 1e-10

    return (
        I_Z=pair.I_Z,
        M_inv=M_inv,
        paper_mass_sq=pair.paper_mass_sq,
        P4=P4,
        J_tot=J_tot,
        K_bt=K_bt,
        W4=W4,
        M_bivector=M_bivector,
        zeta=zeta,
        souriau_pairing=souriau_pairing,
        souriau_pairing_boosted=souriau_pairing_boosted,
        boost_invariance_err=boost_invariance_err,
        casimir_P2_err=casimir_P2_err,
        pauli_orth_err=pauli_orth_err,
        casimir_W2_err=casimir_W2_err,
        O_Lambda=O_Lambda,
        J_twistor=J_twistor,
        twistor_split=twistor_split,
        ok=ok,
    )
end

end # module DrazinSchurQRPA
