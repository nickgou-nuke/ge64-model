# SPDX-License-Identifier: Apache-2.0
# Module: SouriauNuclearThermodynamics
# Lean 4 Owners:
#   - InfoGeometry.Physics.SouriauLieThermodynamics
#   - InfoGeometry.Physics.SouriauMassieuPlanckFunctional
#   - InfoGeometry.Thermo.RealPhaseSouriauMetriplectic
#   - InfoGeometry.Thermo.AmariSouriauBridge
#   - InfoGeometry.Thermo.SouriauOnsagerBKMOperatorForms

module SouriauNuclearThermodynamics

using LinearAlgebra
using SparseArrays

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

const _CORE_NUMERICS_MOD = _resolve_sibling(:CoreNumerics, joinpath(@__DIR__, "..", "Core", "CoreNumerics.jl"))
if !isdefined(@__MODULE__, :CoreNumerics)
    const CoreNumerics = _CORE_NUMERICS_MOD
end

const _CAYLEY_IMSRG2_MOD = _resolve_sibling(:CayleyIMSRG2, joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
if !isdefined(@__MODULE__, :CayleyIMSRG2)
    const CayleyIMSRG2 = _CAYLEY_IMSRG2_MOD
end

const _DCNS_MOD = _resolve_sibling(:DrazinCoreNilpotentSchur, joinpath(@__DIR__, "DrazinCoreNilpotentSchur.jl"))
if !isdefined(@__MODULE__, :DrazinCoreNilpotentSchur)
    const DrazinCoreNilpotentSchur = _DCNS_MOD
end

const _IPS_MOD = _resolve_sibling(:IterativeProjectorSplit, joinpath(@__DIR__, "IterativeProjectorSplit.jl"))
if !isdefined(@__MODULE__, :IterativeProjectorSplit)
    const IterativeProjectorSplit = _IPS_MOD
end

const _CLM_MOD = _resolve_sibling(:ClosedLoopMetriplectic, joinpath(@__DIR__, "ClosedLoopMetriplectic.jl"))
if !isdefined(@__MODULE__, :ClosedLoopMetriplectic)
    const ClosedLoopMetriplectic = _CLM_MOD
end

const _CLME_MOD = _resolve_sibling(:ClosedLoopMetriplecticEngine, joinpath(@__DIR__, "..", "Metriplectic", "ClosedLoopMetriplecticEngine.jl"))
if !isdefined(@__MODULE__, :ClosedLoopMetriplecticEngine)
    const ClosedLoopMetriplecticEngine = _CLME_MOD
end

const _SPO_MOD = _resolve_sibling(:SuperPoincareObservables, joinpath(@__DIR__, "SuperPoincareObservables.jl"))
if !isdefined(@__MODULE__, :SuperPoincareObservables)
    const SuperPoincareObservables = _SPO_MOD
end

using .CoreNumerics: gauss_legendre_unit_ef
using .CayleyIMSRG2: ozaki2_complex_mul, cayley_rotor_complex_ozaki2, ns_inverse_ozaki2_complex
using .DrazinCoreNilpotentSchur: ns_pinv, ns_drazin
using .IterativeProjectorSplit: moore_penrose_projector_split, drazin_projector_split,
                                project_coupled_mass_space
using .ClosedLoopMetriplectic: omega_rot, omega_safe, krein_adjoint
using .ClosedLoopMetriplecticEngine: para_kahler_dikin_metric, damped_parakahler_dikin_step,
                                     generator_damping_scale, qgt_maurer_cartan
using .SuperPoincareObservables: ETA_MINK,
                                  lorentz_sl2c_generators, Tripotent5Frame,
                                  grade_0, grade_p1, grade_p2,
                                  pauli_lubanski_vector, superpoincare_casimirs,
                                  verify_finite_dim_iso31_no_go,
                                  dirac_gamma_matrices,
                                  dirac_slash_matrix,
                                  dirac_square_root_factorization_check,
                                  dirac_hamiltonian,
                                  dirac_matrix_sign_ns,
                                  dirac_polar_sheet_projectors,
                                  spin_j_generators,
                                  BakamjianThomasSystem,
                                  bakamjian_thomas_system,
                                  bakamjian_thomas_gaussian_wavepacket,
                                  bt_apply_P,
                                  bt_apply_X,
                                  bt_apply_J,
                                  bt_apply_K,
                                  bt_apply_W,
                                  verify_bakamjian_thomas_algebra

export SouriauLieSystem,
       ParityBlockOperator,
       ETA_MINK,
       CovariantSouriauTemperature,
       CovariantPoincareCharge,
       covariant_souriau_rest,
       covariant_poincare_charge,
       lorentz_boost_so31,
       is_proper_orthochronous_lorentz,
       lorentz_transform_temperature,
       lorentz_transform_charge,
       covariant_souriau_pairing,
       covariant_nuclear_souriau_observables,
       verify_finite_dim_iso31_no_go,
       dirac_gamma_matrices,
       dirac_slash_matrix,
       dirac_square_root_factorization_check,
       dirac_hamiltonian,
       dirac_matrix_sign_ns,
       dirac_polar_sheet_projectors,
       spin_j_generators,
       BakamjianThomasSystem,
       bakamjian_thomas_system,
       bakamjian_thomas_gaussian_wavepacket,
       bt_apply_P,
       bt_apply_X,
       bt_apply_J,
       bt_apply_K,
       bt_apply_W,
       verify_bakamjian_thomas_algebra,
       build_bakamjian_thomas_from_rhb,
       souriau_bakamjian_thomas_realization,
       ozaki_pade_exp,
       ozaki_gl_log,
       embed_triaxial_rhb_blocks_to_nambu_tripotent,
       build_souriau_system_from_triaxial_rhb,
       souriau_ozaki_mm,
       souriau_drazin_core_split,
       souriau_parakahler_dikin_metric,
       souriau_parakahler_dikin_step,
       souriau_supergrassmannian_cayley_evolve,
       build_souriau_system_from_nambu_rhb,
       complement_souriau_superpoincare,
       souriau_superpoincare_seed_closure_diagnostic,
       souriau_superpoincare_generated_closure,
       verify_souriau_superpoincare_closure,
       nuclear_superpoincare_souriau_identification,
       souriau_gibbs_state,
       souriau_massieu_planck,
       souriau_momentum_map,
       souriau_entropy,
       souriau_legendre_residual,
       souriau_fisher_bkm_metric,
       kks_symplectic_form,
       kks_jacobi_residual,
       souriau_1cocycle,
       verify_souriau_cocycle_identity,
       souriau_free_energy,
       souriau_metriplectic_rhs,
       souriau_metriplectic_evolve,
       souriau_fisher_bkm_christoffel,
       souriau_fisher_bkm_riemann,
       souriau_fisher_bkm_sectional,
       souriau_fisher_bkm_ricci,
       souriau_fisher_bkm_scalar,
       souriau_fisher_bkm_curvature_report,
       build_nuclear_cranked_rhb_system,
       nuclear_souriau_observables,
       solver_output_to_nambu_rhb,
       verify_souriau_nambu_representation,
       souriau_modular_hamiltonian,
       souriau_modular_surprisal,
       souriau_modular_gradient_flow,
       sp2_siegel_diagnostics

# ============================================================================
# Structured Block-Diagonal Operator & Polymorphic Operator Algebra
# ============================================================================

"""
    ParityBlockOperator{T<:Number} <: AbstractMatrix{T}

Block-diagonal operator storing independent parity/sector blocks `blocks[ib]`
without forcing dense `(∑ d_ib) × (∑ d_ib)` coercion.
"""
struct ParityBlockOperator{T<:Number} <: AbstractMatrix{T}
    blocks::Vector{Matrix{T}}
    offsets::Vector{Int}
    dim::Int
end

function ParityBlockOperator(blocks::Vector{Matrix{T}}) where {T<:Number}
    offsets = Vector{Int}(undef, length(blocks))
    acc = 0
    for (ib, B) in enumerate(blocks)
        size(B, 1) == size(B, 2) || throw(DimensionMismatch("ParityBlockOperator requires square blocks"))
        offsets[ib] = acc
        acc += size(B, 1)
    end
    return ParityBlockOperator{T}(blocks, offsets, acc)
end

Base.size(A::ParityBlockOperator) = (A.dim, A.dim)
Base.copy(A::ParityBlockOperator{T}) where {T} =
    ParityBlockOperator{T}([copy(B) for B in A.blocks], copy(A.offsets), A.dim)

function Base.getindex(A::ParityBlockOperator{T}, i::Int, j::Int) where {T}
    (1 <= i <= A.dim && 1 <= j <= A.dim) || throw(BoundsError(A, (i, j)))
    for (ib, B) in enumerate(A.blocks)
        off = A.offsets[ib]
        d = size(B, 1)
        if off < i <= off + d
            if off < j <= off + d
                return B[i - off, j - off]
            else
                return zero(T)
            end
        end
    end
    return zero(T)
end

function Base.setindex!(A::ParityBlockOperator{T}, val, i::Int, j::Int) where {T}
    (1 <= i <= A.dim && 1 <= j <= A.dim) || throw(BoundsError(A, (i, j)))
    for (ib, B) in enumerate(A.blocks)
        off = A.offsets[ib]
        d = size(B, 1)
        if off < i <= off + d && off < j <= off + d
            B[i - off, j - off] = convert(T, val)
            return val
        end
    end
    throw(ArgumentError("Cannot set off-block entry ($i, $j) in ParityBlockOperator"))
end

function Base.similar(A::ParityBlockOperator{T}, ::Type{S}=T) where {T,S}
    return ParityBlockOperator{S}([similar(B, S) for B in A.blocks], copy(A.offsets), A.dim)
end

function Base.zero(A::ParityBlockOperator{T}) where {T}
    return ParityBlockOperator{T}([zeros(T, size(B)) for B in A.blocks], copy(A.offsets), A.dim)
end

Base.:+(A::ParityBlockOperator, B::ParityBlockOperator) =
    ParityBlockOperator([A.blocks[i] + B.blocks[i] for i in eachindex(A.blocks)], copy(A.offsets), A.dim)
Base.:-(A::ParityBlockOperator, B::ParityBlockOperator) =
    ParityBlockOperator([A.blocks[i] - B.blocks[i] for i in eachindex(A.blocks)], copy(A.offsets), A.dim)
Base.:-(A::ParityBlockOperator) =
    ParityBlockOperator([-B for B in A.blocks], copy(A.offsets), A.dim)
Base.:*(c::Number, A::ParityBlockOperator) =
    ParityBlockOperator([c .* B for B in A.blocks], copy(A.offsets), A.dim)
Base.:*(A::ParityBlockOperator, c::Number) = c * A
Base.:/(A::ParityBlockOperator, c::Number) =
    ParityBlockOperator([B ./ c for B in A.blocks], copy(A.offsets), A.dim)
Base.:+(A::ParityBlockOperator, J::UniformScaling) =
    ParityBlockOperator([B + J for B in A.blocks], copy(A.offsets), A.dim)
Base.:+(J::UniformScaling, A::ParityBlockOperator) = A + J
Base.:-(A::ParityBlockOperator, J::UniformScaling) =
    ParityBlockOperator([B - J for B in A.blocks], copy(A.offsets), A.dim)
Base.:-(J::UniformScaling, A::ParityBlockOperator) =
    ParityBlockOperator([J - B for B in A.blocks], copy(A.offsets), A.dim)
Base.adjoint(A::ParityBlockOperator) =
    ParityBlockOperator([Matrix(B') for B in A.blocks], copy(A.offsets), A.dim)
Base.transpose(A::ParityBlockOperator) =
    ParityBlockOperator([Matrix(transpose(B)) for B in A.blocks], copy(A.offsets), A.dim)
Base.conj(A::ParityBlockOperator) =
    ParityBlockOperator([conj.(B) for B in A.blocks], copy(A.offsets), A.dim)
LinearAlgebra.tr(A::ParityBlockOperator) = sum(tr, A.blocks)
LinearAlgebra.norm(A::ParityBlockOperator) = sqrt(sum(B -> abs2(norm(B)), A.blocks))

function Base.:*(A::ParityBlockOperator{ComplexF64}, B::ParityBlockOperator{ComplexF64})
    length(A.blocks) == length(B.blocks) || throw(DimensionMismatch("ParityBlockOperator block counts differ"))
    return ParityBlockOperator{ComplexF64}(
        [ozaki2_complex_mul(A.blocks[i], B.blocks[i]; use_ozaki2=true) for i in eachindex(A.blocks)],
        copy(A.offsets),
        A.dim,
    )
end

function Base.:*(A::ParityBlockOperator, B::ParityBlockOperator)
    length(A.blocks) == length(B.blocks) || throw(DimensionMismatch("ParityBlockOperator block counts differ"))
    return ParityBlockOperator([A.blocks[i] * B.blocks[i] for i in eachindex(A.blocks)], copy(A.offsets), A.dim)
end

@inline _op_mul(A::Matrix{ComplexF64}, B::Matrix{ComplexF64}) =
    ozaki2_complex_mul(A, B; use_ozaki2=true)
@inline _op_mul(A::ParityBlockOperator{ComplexF64}, B::ParityBlockOperator{ComplexF64}) =
    ParityBlockOperator{ComplexF64}(
        [ozaki2_complex_mul(A.blocks[i], B.blocks[i]; use_ozaki2=true) for i in eachindex(A.blocks)],
        copy(A.offsets),
        A.dim,
    )
@inline _op_mul(A::Diagonal, B::Diagonal) = Diagonal(A.diag .* B.diag)
@inline _op_mul(A::Diagonal, B::SparseMatrixCSC) = A * B
@inline _op_mul(A::SparseMatrixCSC, B::Diagonal) = A * B
@inline _op_mul(A::Diagonal, B::Matrix{ComplexF64}) = A * B
@inline _op_mul(A::Matrix{ComplexF64}, B::Diagonal) = A * B
@inline _op_mul(A::SparseMatrixCSC, B::SparseMatrixCSC) = A * B
@inline function _op_mul(A::AbstractMatrix, B::AbstractMatrix)
    if A isa Matrix && B isa Matrix
        return ozaki2_complex_mul(ComplexF64.(A), ComplexF64.(B); use_ozaki2=true)
    elseif A isa ParityBlockOperator || B isa ParityBlockOperator
        Ac = A isa ParityBlockOperator ? A : _to_parity_blocks(A, B)
        Bc = B isa ParityBlockOperator ? B : _to_parity_blocks(B, A)
        return _op_mul(Ac, Bc)
    end
    return A * B
end

function _to_parity_blocks(M::AbstractMatrix, ref::ParityBlockOperator)
    blocks = Matrix{ComplexF64}[
        Matrix{ComplexF64}(M[(ref.offsets[i] + 1):(ref.offsets[i] + size(B, 1)),
                            (ref.offsets[i] + 1):(ref.offsets[i] + size(B, 1))])
        for (i, B) in enumerate(ref.blocks)
    ]
    return ParityBlockOperator{ComplexF64}(blocks, copy(ref.offsets), ref.dim)
end

@inline _op_tr(A::ParityBlockOperator) = sum(tr, A.blocks)
@inline _op_tr(A::AbstractMatrix) = tr(A)

@inline _op_herm(A::Matrix{ComplexF64}) = 0.5 .* (A .+ A')
@inline _op_herm(A::ParityBlockOperator{ComplexF64}) =
    ParityBlockOperator{ComplexF64}([0.5 .* (B .+ B') for B in A.blocks], copy(A.offsets), A.dim)
@inline _op_herm(A::Diagonal) = Diagonal(ComplexF64.(real.(A.diag)))
@inline function _op_herm(A::SparseMatrixCSC)
    Ac = A isa SparseMatrixCSC{ComplexF64} ? A : SparseMatrixCSC{ComplexF64,Int}(A)
    return 0.5 * (Ac + sparse(Ac'))
end
@inline _op_herm(A::AbstractMatrix) = Matrix{ComplexF64}(0.5 .* (A .+ A'))

@inline _op_skew(A::Matrix{ComplexF64}) = 0.5 .* (A .- A')
@inline _op_skew(A::ParityBlockOperator{ComplexF64}) =
    ParityBlockOperator{ComplexF64}([0.5 .* (B .- B') for B in A.blocks], copy(A.offsets), A.dim)
@inline _op_skew(A::Diagonal) = Diagonal(ComplexF64.(1.0im .* imag.(A.diag)))
@inline function _op_skew(A::SparseMatrixCSC)
    Ac = A isa SparseMatrixCSC{ComplexF64} ? A : SparseMatrixCSC{ComplexF64,Int}(A)
    return 0.5 * (Ac - sparse(Ac'))
end
@inline _op_skew(A::AbstractMatrix) = Matrix{ComplexF64}(0.5 .* (A .- A'))

@inline _op_cayley_rotor(G::Matrix{ComplexF64}) =
    cayley_rotor_complex_ozaki2(G; use_ozaki2=true)
@inline function _op_cayley_rotor(G::ParityBlockOperator{ComplexF64})
    return ParityBlockOperator{ComplexF64}(
        [cayley_rotor_complex_ozaki2(B; use_ozaki2=true) for B in G.blocks],
        copy(G.offsets),
        G.dim,
    )
end
@inline _op_cayley_rotor(G::Diagonal) =
    Diagonal(ComplexF64.((1.0 .- G.diag) ./ (1.0 .+ G.diag)))
function _op_cayley_rotor(G::SparseMatrixCSC; tol::Float64=1e-13, maxiter::Int=50)
    I_sp = _op_eye(G)
    M = I_sp + G
    nrm_g = _op_norm_inf(G)
    alpha = 1.0 / (1.05 * (1.0 + nrm_g * nrm_g + 1e-12))
    X = alpha * sparse(M')
    for _ in 1:maxiter
        MX = M * X
        R = I_sp - MX
        X = X * (I_sp + R)
        norm(R) <= tol && break
    end
    return (I_sp - G) * X
end
@inline _op_cayley_rotor(G::AbstractMatrix) =
    cayley_rotor_complex_ozaki2(Matrix{ComplexF64}(G); use_ozaki2=true)

@inline _op_omega_rot(R::AbstractMatrix, H::AbstractMatrix) = _op_mul(R, H) - _op_mul(H, R)
@inline _op_omega_safe(K::AbstractMatrix, Om::AbstractMatrix) =
    0.5 * (Om + _op_mul(_op_mul(K, Om), K))
@inline _op_krein_adjoint(K::AbstractMatrix, X::AbstractMatrix) =
    _op_mul(_op_mul(K, X'), K)

function _op_qgt_maurer_cartan(R::AbstractMatrix, dR::AbstractVector{<:AbstractMatrix})
    p = length(dR)
    A = [_op_mul(R, dR[mu]) for mu in 1:p]
    Q = zeros(ComplexF64, p, p)
    for mu in 1:p, nu in 1:p
        Q[mu, nu] = _op_tr(_op_mul(A[mu]', A[nu]))
    end
    g = 0.5 .* (real.(Q) .+ real.(Q)')
    omega = 0.5 .* (imag.(Q) .- imag.(Q)')
    return (A=A, Q=Q, g=g, omega=omega)
end

function _op_grade0(frame::Tripotent5Frame, X::ParityBlockOperator{ComplexF64})
    blocks = Matrix{ComplexF64}[]
    for (i, B) in enumerate(X.blocks)
        off = X.offsets[i]
        d = size(B, 1)
        rng = (off + 1):(off + d)
        Pp_b = frame.Pp[rng, rng]
        P0_b = frame.P0[rng, rng]
        Pm_b = frame.Pm[rng, rng]
        push!(blocks, Pp_b * B * Pp_b + P0_b * B * P0_b + Pm_b * B * Pm_b)
    end
    return ParityBlockOperator{ComplexF64}(blocks, copy(X.offsets), X.dim)
end
_op_grade0(frame::Tripotent5Frame, X::AbstractMatrix) = grade_0(frame, X)

function _op_dikin_metric_safe(R::ParityBlockOperator{ComplexF64}, H::ParityBlockOperator{ComplexF64})
    acc = 0.0
    for i in eachindex(R.blocks)
        try
            acc += para_kahler_dikin_metric(R.blocks[i], H.blocks[i])
        catch
            return NaN
        end
    end
    return acc
end
function _op_dikin_metric_safe(R::SparseMatrixCSC, H::SparseMatrixCSC)
    # Polymorphic without dense coercion; returns NaN if singular/boundary
    I_sp = _op_eye(R)
    Rh = _op_herm(R)
    Hh = _op_herm(H)
    comp = I_sp - Rh
    try
        invR = _op_inv(Rh; tol=1e-12, maxiter=max(100, 4 * size(R, 1)))
        invC = _op_inv(comp; tol=1e-12, maxiter=max(100, 4 * size(R, 1)))
        if norm(Rh * invR - I_sp) > 1e-6 || norm(comp * invC - I_sp) > 1e-6
            return NaN
        end
        L = invR * Hh
        Rm = invC * Hh
        val = real(_op_tr(L * L)) + real(_op_tr(Rm * Rm))
        return (isfinite(val) && val >= -1e-11) ? val : NaN
    catch
        return NaN
    end
end
function _op_dikin_metric_safe(R::AbstractMatrix, H::AbstractMatrix)
    try
        return para_kahler_dikin_metric(R, H)
    catch
        return NaN
    end
end

@inline _op_eye(A::Matrix) = Matrix{ComplexF64}(I, size(A, 1), size(A, 1))
@inline _op_eye(A::ParityBlockOperator) =
    ParityBlockOperator{ComplexF64}([Matrix{ComplexF64}(I, size(B, 1), size(B, 1)) for B in A.blocks],
                                    copy(A.offsets), A.dim)
@inline _op_eye(A::Diagonal) = Diagonal(ones(ComplexF64, size(A, 1)))
@inline _op_eye(A::SparseMatrixCSC) = sparse(ComplexF64(1.0) * I, size(A, 1), size(A, 1))
@inline _op_eye(A::AbstractMatrix) = Matrix{ComplexF64}(I, size(A, 1), size(A, 1))

@inline _op_zeros(A::Matrix) = zeros(ComplexF64, size(A))
@inline _op_zeros(A::ParityBlockOperator) =
    ParityBlockOperator{ComplexF64}([zeros(ComplexF64, size(B)) for B in A.blocks], copy(A.offsets), A.dim)
@inline _op_zeros(A::Diagonal) = Diagonal(zeros(ComplexF64, size(A, 1)))
@inline _op_zeros(A::SparseMatrixCSC) = spzeros(ComplexF64, size(A, 1), size(A, 2))
@inline _op_zeros(A::AbstractMatrix) = zeros(ComplexF64, size(A))

function _op_gershgorin_upper(A::Matrix)
    n = size(A, 1)
    n == 0 && return 0.0
    hi = -Inf
    @inbounds for i in 1:n
        row_sum = 0.0
        for j in 1:n
            j == i && continue
            row_sum += abs(A[i, j])
        end
        hi = max(hi, real(A[i, i]) + row_sum)
    end
    return hi
end
_op_gershgorin_upper(A::ParityBlockOperator) =
    isempty(A.blocks) ? 0.0 : maximum(_op_gershgorin_upper, A.blocks)
_op_gershgorin_upper(A::Diagonal) =
    isempty(A.diag) ? 0.0 : maximum(real, A.diag)
function _op_gershgorin_upper(A::SparseMatrixCSC)
    n = size(A, 1)
    n == 0 && return 0.0
    diag_re = zeros(Float64, n)
    off_sum = zeros(Float64, n)
    rows = rowvals(A)
    vals = nonzeros(A)
    for col in 1:n
        for idx in nzrange(A, col)
            r = rows[idx]
            v = vals[idx]
            if r == col
                diag_re[r] += real(v)
            else
                off_sum[r] += abs(v)
            end
        end
    end
    return maximum(i -> diag_re[i] + off_sum[i], 1:n)
end
_op_gershgorin_upper(A::AbstractMatrix) = _op_gershgorin_upper(Matrix{ComplexF64}(A))

_op_norm_inf(A::Matrix) = opnorm(A, Inf)
_op_norm_inf(A::ParityBlockOperator) = isempty(A.blocks) ? 0.0 : maximum(B -> opnorm(B, Inf), A.blocks)
_op_norm_inf(A::Diagonal) = isempty(A.diag) ? 0.0 : maximum(abs, A.diag)
function _op_norm_inf(A::SparseMatrixCSC)
    n = size(A, 1)
    n == 0 && return 0.0
    row_sum = zeros(Float64, n)
    rows = rowvals(A)
    vals = nonzeros(A)
    for col in 1:n
        for idx in nzrange(A, col)
            row_sum[rows[idx]] += abs(vals[idx])
        end
    end
    return maximum(row_sum)
end
_op_norm_inf(A::AbstractMatrix) = opnorm(A, Inf)

function _cg_solve_hpd_vec(A::AbstractMatrix, b::AbstractVector{ComplexF64};
                           tol::Float64=1e-13, maxiter::Int=200)
    x = zeros(ComplexF64, length(b))
    r = copy(b)
    p = copy(r)
    rsold = real(dot(r, r))
    bnorm2 = max(1.0, rsold)
    for _ in 1:maxiter
        sqrt(rsold / bnorm2) <= tol && break
        Ap = A * p
        denom = real(dot(p, Ap))
        abs(denom) <= 1e-30 && break
        alpha = rsold / denom
        x .+= alpha .* p
        r .-= alpha .* Ap
        rsnew = real(dot(r, r))
        sqrt(rsnew / bnorm2) <= tol && break
        p .= r .+ (rsnew / rsold) .* p
        rsold = rsnew
    end
    return x
end

@inline function _op_inv(A::Matrix{ComplexF64}; tol::Float64=1e-14, maxiter::Int=50)
    return ns_inverse_ozaki2_complex(A; tol=tol, maxiter=maxiter, use_ozaki2=true)
end
function _op_inv(A::ParityBlockOperator{ComplexF64}; tol::Float64=1e-14, maxiter::Int=50)
    return ParityBlockOperator{ComplexF64}(
        [ns_inverse_ozaki2_complex(B; tol=tol, maxiter=maxiter, use_ozaki2=true) for B in A.blocks],
        copy(A.offsets),
        A.dim,
    )
end
_op_inv(A::Diagonal; tol::Float64=1e-14, maxiter::Int=50) = Diagonal(ComplexF64.(1.0 ./ A.diag))
function _op_inv(A::SparseMatrixCSC; tol::Float64=1e-14, maxiter::Int=50)
    n = size(A, 1)
    # Matrix-free HPD Conjugate Gradient solve for sparse operator inverse columns
    cols = Vector{Vector{ComplexF64}}(undef, n)
    for j in 1:n
        ej = zeros(ComplexF64, n)
        ej[j] = 1.0 + 0.0im
        cols[j] = _cg_solve_hpd_vec(A, ej; tol=tol, maxiter=max(maxiter, 4 * n))
    end
    return sparse(hcat(cols...))
end
function _op_inv(A::AbstractMatrix; tol::Float64=1e-14, maxiter::Int=50)
    return ns_inverse_ozaki2_complex(Matrix{ComplexF64}(A); tol=tol, maxiter=maxiter, use_ozaki2=true)
end

function _op_drazin_split(A::ParityBlockOperator{ComplexF64}, index_k::Int=1)
    splits = [drazin_projector_split(B, index_k) for B in A.blocks]
    A_D = ParityBlockOperator{ComplexF64}([s.A_D for s in splits], copy(A.offsets), A.dim)
    P_core = ParityBlockOperator{ComplexF64}([s.P_core for s in splits], copy(A.offsets), A.dim)
    Q_rad = ParityBlockOperator{ComplexF64}([s.Q_rad for s in splits], copy(A.offsets), A.dim)
    A_core = ParityBlockOperator{ComplexF64}([s.A_core for s in splits], copy(A.offsets), A.dim)
    A_rad = ParityBlockOperator{ComplexF64}([s.A_rad for s in splits], copy(A.offsets), A.dim)
    return (
        A_D=A_D,
        P_core=P_core,
        Q_rad=Q_rad,
        A_core=A_core,
        A_rad=A_rad,
        drazin_residual=maximum(s -> s.drazin_residual, splits),
        nilpotent_residual=maximum(s -> s.nilpotent_residual, splits),
        iters=maximum(s -> s.iters, splits),
        converged=all(s -> s.converged, splits),
    )
end
function _op_drazin_split(A::Diagonal, index_k::Int=1)
    scale = max(1.0, maximum(abs, A.diag))
    ad = ComplexF64[abs(d) > 1e-12 * scale ? 1.0 / d : 0.0 + 0.0im for d in A.diag]
    pc = ComplexF64[abs(d) > 1e-12 * scale ? 1.0 + 0.0im : 0.0 + 0.0im for d in A.diag]
    q_rad = ComplexF64[abs(d) > 1e-12 * scale ? 0.0 + 0.0im : 1.0 + 0.0im for d in A.diag]
    A_D = Diagonal(ad); P_core = Diagonal(pc); Q_rad = Diagonal(q_rad)
    A_core = Diagonal(A.diag .* pc); A_rad = Diagonal(A.diag .* q_rad)
    return (A_D=A_D, P_core=P_core, Q_rad=Q_rad, A_core=A_core, A_rad=A_rad,
            drazin_residual=0.0, nilpotent_residual=norm(A_rad^index_k), iters=0, converged=true)
end
function _op_drazin_split(A::SparseMatrixCSC, index_k::Int=1; tol::Float64=1e-12, maxiter::Int=100)
    m, n = size(A)
    m == n || throw(DimensionMismatch("Drazin inverse requires square matrix"))
    Ac = A isa SparseMatrixCSC{ComplexF64} ? A : SparseMatrixCSC{ComplexF64,Int}(A)
    I_sp = _op_eye(Ac)
    Ak = Ac^index_k
    if norm(Ak) <= 1e-30
        Z_sp = spzeros(ComplexF64, n, n)
        return (A_D=Z_sp, P_core=Z_sp, Q_rad=I_sp, A_core=Z_sp, A_rad=Ac,
                drazin_residual=0.0, nilpotent_residual=norm(Ak), iters=0, converged=true)
    end
    is_sa = norm(Ac - sparse(Ac')) <= 1e-12 * max(1.0, norm(Ac))
    X, iters = if is_sa
        l = isodd(index_k) ? index_k : index_k + 1
        Al = Ac^l
        AAl = Ac * Al
        s_bound = max(_op_norm_inf(AAl), 1e-30)
        X_cur = (1.0 / (1.05 * s_bound)) * Al
        its_done = 0
        for it in 1:maxiter
            its_done = it
            X_next = X_cur * (2.0 * I_sp - Ac * X_cur)
            rel = norm(X_next - X_cur) / max(1.0, norm(X_next))
            X_cur = X_next
            it >= 2 && rel <= tol && break
        end
        for _ in 1:2
            X_cur = X_cur * (2.0 * I_sp - Ac * X_cur)
        end
        (X_cur, its_done)
    else
        A2k1 = Ak * Ak * Ac
        s2_bound = max(_op_norm_inf(A2k1' * A2k1), 1e-30)
        Xp = (1.0 / (1.05 * s2_bound)) * sparse(A2k1')
        its_done = 0
        for it in 1:maxiter
            its_done = it
            Xp_next = Xp * (2.0 * I_sp - A2k1 * Xp)
            rel = norm(Xp_next - Xp) / max(1.0, norm(Xp_next))
            Xp = Xp_next
            it >= 2 && rel <= tol && break
        end
        (Ak * Xp * Ak, its_done)
    end
    P_D = Ac * X
    Q_D = I_sp - P_D
    core = Ac * P_D
    radical = Ac * Q_D
    Ak1 = Ac^(index_k + 1)
    d1 = norm(Ak1 * X - Ak)
    d2 = norm(X * Ac * X - X)
    d3 = norm(Ac * X - X * Ac)
    rad_err = norm(radical^index_k)
    drazin_err = max(d1, d2, d3)
    drazin_scale = max(1.0, norm(Ak), norm(X), norm(P_D))
    rad_scale = max(1.0, norm(Ac)^index_k)
    return (A_D=X, P_core=P_D, Q_rad=Q_D, A_core=core, A_rad=radical,
            drazin_residual=drazin_err, nilpotent_residual=rad_err,
            iters=iters, converged=(drazin_err / drazin_scale <= tol && rad_err / rad_scale <= tol))
end
function _op_drazin_split(A::AbstractMatrix, index_k::Int=1)
    return drazin_projector_split(Matrix{ComplexF64}(A), index_k)
end

const _GL_NODES_8, _GL_WEIGHTS_8 = gauss_legendre_unit_ef(8)
const _GL_NODES_6, _GL_WEIGHTS_6 = gauss_legendre_unit_ef(6)

"""
    SouriauLieSystem{Op}
Finite-dimensional quantum/nuclear realization of Jean-Marie Souriau's
Lie-group thermodynamics:
- `generators`: Hermitian operators `{X_a}_{a=1}^d` of polymorphic operator type `Op`
  (e.g. `Matrix{ComplexF64}`, `ParityBlockOperator{ComplexF64}`, `SparseMatrixCSC`, `Diagonal`)
- `labels`: human-readable generator names
- `central_shift`: optional central-extension vector `c₀ ∈ ℝ^d` for non-equivariant cocycle `θ`.
"""
struct SouriauLieSystem{Op}
    generators::Vector{Op}
    labels::Vector{String}
    central_shift::Vector{Float64}
end

function SouriauLieSystem(generators::Vector{Op}, labels::Vector{String};
                          central_shift::Vector{Float64}=zeros(Float64, length(generators))) where {Op}
    @assert !isempty(generators)
    @assert length(generators) == length(labels)
    @assert length(central_shift) == length(generators)
    return SouriauLieSystem{Op}(generators, labels, central_shift)
end

function SouriauLieSystem(generators::AbstractVector, labels::AbstractVector{<:AbstractString};
                          central_shift::Vector{Float64}=zeros(Float64, length(generators)))
    gens = collect(generators)
    return SouriauLieSystem(gens, String[String(l) for l in labels]; central_shift=central_shift)
end

"""
    _contract_beta(sys, beta)
Forms the Hermitian surprisal generator `K(β) = ∑_a β_a X_a`, preserving operator type `Op`.
"""
function _contract_beta(sys::SouriauLieSystem{Op}, beta::AbstractVector{Float64}) where {Op}
    d = length(sys.generators)
    @assert length(beta) == d
    K = _op_zeros(sys.generators[1])
    for a in 1:d
        K = K + beta[a] * sys.generators[a]
    end
    return _op_herm(K)
end

const _PADE13_COEFFS = (
    64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
    1187353796428800.0,  129060195264000.0,   10559470521600.0,
    670442572800.0,      33522128640.0,       1323241920.0,
    40840800.0,          960960.0,            16380.0,
    182.0,               1.0,
)
const _PADE13_THETA = 5.371920351148152

"""
    ozaki_pade_exp(K)
Computes the normalized Souriau–Gibbs state `ρ = exp(-K) / Tr(exp(-K))` and
Massieu–Planck potential `Ψ = ln Tr(exp(-K))` strictly without `eigen` via:
1. Eigen-free Gershgorin upper-bound shift on `A = -K` (`A_s = A - λ_hi I ⪯ 0`),
2. `[13/13]` Padé scaling-and-squaring with `Ozaki2` GEMM / Newton–Schulz inverse
   (or operator-polymorphic `_op_mul` / `_op_inv`),
3. Per-step squaring normalization (`z_k = Re Tr(T_k)`, `S_k = T_k / z_k`,
   `L_k = 2 L_{k-1} + ln z_k`), preventing overflow/underflow even at `T_MeV = 0.05`.
"""
function ozaki_pade_exp(K::AbstractMatrix)
    A = -_op_herm(K)
    lam_hi = _op_gershgorin_upper(A)
    I_op = _op_eye(A)
    As = A - lam_hi * I_op
    norm_inf = _op_norm_inf(As)
    s = max(0, ceil(Int, log2(max(1.0, norm_inf / _PADE13_THETA))))
    X = As / (2.0^s)

    b = _PADE13_COEFFS
    X2 = _op_mul(X, X)
    X4 = _op_mul(X2, X2)
    X6 = _op_mul(X2, X4)
    W_odd = _op_mul(X6, b[14] * X6 + b[12] * X4 + b[10] * X2) +
            b[8] * X6 + b[6] * X4 + b[4] * X2 + b[2] * I_op
    U = _op_mul(X, W_odd)
    V = _op_mul(X6, b[13] * X6 + b[11] * X4 + b[9] * X2) +
        b[7] * X6 + b[5] * X4 + b[3] * X2 + b[1] * I_op
    P = V + U
    Q = V - U
    Qinv = _op_inv(Q; tol=1e-14, maxiter=50)
    E0 = _op_herm(_op_mul(Qinv, P))
    z0 = real(_op_tr(E0))
    S = E0 / z0
    L = log(z0)

    for _ in 1:s
        T = _op_herm(_op_mul(S, S))
        zk = real(_op_tr(T))
        S = T / zk
        L = 2.0 * L + log(zk)
    end
    psi = lam_hi + L
    Z_shifted = exp(clamp(L, -700.0, 700.0))
    return (; rho=S, psi, log_Z_shifted=L, Z_shifted, lambda_hi=lam_hi, squarings=s)
end

function _tr_r_log_r_dense(R::Matrix{ComplexF64}; max_panels::Int=49)
    n = size(R, 1)
    In = Matrix{ComplexF64}(I, n, n)
    Rh = 0.5 .* (R .+ R')
    R2mR = ozaki2_complex_mul(Rh, Rh .- In; use_ozaki2=true)
    tr_rlogr = 0.0
    X = copy(In)
    max_x_base = 2.5 * sqrt(Float64(n))
    for p in 1:max_panels
        a = p == 1 ? 0.0 : 1.0 - 2.0^(-(p - 1))
        b = 1.0 - 2.0^(-p)
        h = b - a
        nodes, weights = p <= 24 ? (_GL_NODES_8, _GL_WEIGHTS_8) : (_GL_NODES_6, _GL_WEIGHTS_6)
        panel_acc = 0.0
        for k in eachindex(nodes)
            s = a + h * nodes[k]
            M = (1.0 - s) .* In .+ s .* Rh
            x_cap = max_x_base / max(1.0 - s, 1e-15)
            for it in 1:18
                MX = ozaki2_complex_mul(M, X; use_ozaki2=true)
                nmx = opnorm(MX, Inf)
                if !isfinite(nmx) || nmx >= 1.85
                    if !isfinite(nmx)
                        X = copy(In)
                    else
                        X .*= (1.0 / nmx)
                    end
                    continue
                end
                res = In .- MX
                X_next = ozaki2_complex_mul(X, In .+ res; use_ozaki2=true)
                X_next = 0.5 .* (X_next .+ X_next')
                nx_next = norm(X_next)
                (!isfinite(nx_next) || nx_next > x_cap) && break
                rel = norm(X_next - X) / max(1.0, nx_next)
                X = X_next
                if it >= 2 && rel <= 1e-13
                    break
                end
            end
            panel_acc += h * weights[k] * real(tr(ozaki2_complex_mul(R2mR, X; use_ozaki2=true)))
        end
        tr_rlogr += panel_acc
        if p >= 12 && abs(panel_acc) < 1e-15
            break
        end
    end
    return tr_rlogr
end

function _tr_r_log_r(R::ParityBlockOperator{ComplexF64}; max_panels::Int=49)
    return sum(B -> _tr_r_log_r_dense(B; max_panels=max_panels), R.blocks)
end
function _tr_r_log_r(R::Diagonal; max_panels::Int=49)
    return sum(R.diag) do v
        r = real(v)
        r > 1e-300 ? r * log(r) : 0.0
    end
end
function _tr_r_log_r(R::SparseMatrixCSC; max_panels::Int=49)
    n = size(R, 1)
    I_sp = sparse(ComplexF64(1.0) * I, n, n)
    Rh = _op_herm(R)
    R2mR = Rh * (Rh - I_sp)
    tr_rlogr = 0.0
    for p in 1:max_panels
        a = p == 1 ? 0.0 : 1.0 - 2.0^(-(p - 1))
        b = 1.0 - 2.0^(-p)
        h = b - a
        nodes, weights = p <= 24 ? (_GL_NODES_8, _GL_WEIGHTS_8) : (_GL_NODES_6, _GL_WEIGHTS_6)
        panel_acc = 0.0
        for k in eachindex(nodes)
            s = a + h * nodes[k]
            M = (1.0 - s) * I_sp + s * Rh
            # Compute Tr(R(R-I) M^-1) columnwise via matrix-free HPD CG without dense coercion
            tr_term = 0.0
            for j in 1:n
                rhs_j = Vector{ComplexF64}(R2mR[:, j])
                norm(rhs_j) <= 1e-30 && continue
                sol_j = _cg_solve_hpd_vec(M, rhs_j; tol=1e-13, maxiter=max(100, 4 * n))
                tr_term += real(sol_j[j])
            end
            panel_acc += h * weights[k] * tr_term
        end
        tr_rlogr += panel_acc
        if p >= 12 && abs(panel_acc) < 1e-15
            break
        end
    end
    return tr_rlogr
end
_tr_r_log_r(R::AbstractMatrix; max_panels::Int=49) = _tr_r_log_r_dense(Matrix{ComplexF64}(R); max_panels=max_panels)

function _coupled_ns_sqrt_attempt(Ah::Matrix{ComplexF64}, shift::Float64;
                                   tol::Float64=1e-12, maxiter::Int=55)
    n = size(Ah, 1)
    In = Matrix{ComplexF64}(I, n, n)
    A_cur = shift == 0.0 ? Ah : 0.5 .* (Ah .+ Ah') .+ shift .* In
    ub = max(1e-30, _op_gershgorin_upper(A_cur))
    scale = ub > 1.0 ? ub : 1.0
    As = A_cur ./ scale
    Y = copy(As)
    Z = copy(In)
    normA = max(1.0, norm(Y))
    y_cap = 2.0 * sqrt(Float64(n)) + 1.0
    z_cap = 1e9 * sqrt(Float64(n))
    for it in 1:maxiter
        ZY = ozaki2_complex_mul(Z, Y; use_ozaki2=true)
        T = 0.5 .* (3.0 .* In .- ZY)
        nt = norm(T)
        (!isfinite(nt) || nt > 1e10 * sqrt(Float64(n))) && return nothing, false
        YT = ozaki2_complex_mul(Y, T; use_ozaki2=true)
        TZ = ozaki2_complex_mul(T, Z; use_ozaki2=true)
        Y_next = 0.5 .* (YT .+ YT')
        Z_next = 0.5 .* (TZ .+ TZ')
        ny = norm(Y_next)
        nz = norm(Z_next)
        (!isfinite(ny) || !isfinite(nz) || ny > y_cap || nz > z_cap) && return nothing, false
        rel = norm(Y_next - Y) / max(1.0, ny)
        Y = Y_next
        Z = Z_next
        if it >= 4 && rel <= tol
            sq_err = norm(ozaki2_complex_mul(Y, Y; use_ozaki2=true) - As) / normA
            sq_err <= tol && return sqrt(scale) .* Y, true
        end
    end
    sq_err = norm(ozaki2_complex_mul(Y, Y; use_ozaki2=true) - As) / normA
    return sq_err <= 1e-4 ? (sqrt(scale) .* Y, true) : (nothing, false)
end

function _coupled_ns_sqrt(A::Matrix{ComplexF64}; tol::Float64=1e-12, maxiter::Int=55)
    Ah = 0.5 .* (A .+ A')
    norm(Ah) <= 1e-30 && return zeros(ComplexF64, size(Ah))
    for shift in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
        res, ok = _coupled_ns_sqrt_attempt(Ah, shift; tol=tol, maxiter=maxiter)
        ok && return res
    end
    # Final fallback shift proportional to norm(Ah) if matrix had larger negative rounding artifact
    res, ok = _coupled_ns_sqrt_attempt(Ah, max(1e-2, 0.05 * norm(Ah)); tol=tol, maxiter=maxiter)
    return ok ? res : Ah
end

function _coupled_ns_sqrt_sparse_attempt(Ah::SparseMatrixCSC{ComplexF64,Int}, shift::Float64;
                                          tol::Float64=1e-12, maxiter::Int=55)
    n = size(Ah, 1)
    I_sp = _op_eye(Ah)
    A_cur = shift == 0.0 ? Ah : _op_herm(Ah + shift * I_sp)
    ub = max(1e-30, _op_gershgorin_upper(A_cur))
    scale = ub > 1.0 ? ub : 1.0
    As = A_cur / scale
    Y = copy(As)
    Z = copy(I_sp)
    normA = max(1.0, norm(Y))
    y_cap = 2.0 * sqrt(Float64(n)) + 1.0
    z_cap = 1e9 * sqrt(Float64(n))
    for it in 1:maxiter
        ZY = Z * Y
        T = 0.5 * (3.0 * I_sp - ZY)
        nt = norm(T)
        (!isfinite(nt) || nt > 1e10 * sqrt(Float64(n))) && return nothing, false
        Y_next = _op_herm(Y * T)
        Z_next = _op_herm(T * Z)
        ny = norm(Y_next)
        nz = norm(Z_next)
        (!isfinite(ny) || !isfinite(nz) || ny > y_cap || nz > z_cap) && return nothing, false
        rel = norm(Y_next - Y) / max(1.0, ny)
        Y = Y_next
        Z = Z_next
        if it >= 4 && rel <= tol
            sq_err = norm(Y * Y - As) / normA
            sq_err <= tol && return sqrt(scale) * Y, true
        end
    end
    sq_err = norm(Y * Y - As) / normA
    return sq_err <= 1e-4 ? (sqrt(scale) * Y, true) : (nothing, false)
end

function _coupled_ns_sqrt_sparse(A::SparseMatrixCSC; tol::Float64=1e-12, maxiter::Int=55)
    Ah = _op_herm(A)
    norm(Ah) <= 1e-30 && return spzeros(ComplexF64, size(Ah, 1), size(Ah, 2))
    for shift in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
        res, ok = _coupled_ns_sqrt_sparse_attempt(Ah, shift; tol=tol, maxiter=maxiter)
        ok && return res
    end
    res, ok = _coupled_ns_sqrt_sparse_attempt(Ah, max(1e-2, 0.05 * norm(Ah)); tol=tol, maxiter=maxiter)
    return ok ? res : Ah
end

function _ozaki_gl_log_dense(R::Matrix{ComplexF64};
                             P_core::Union{Nothing,Matrix{ComplexF64}}=nothing,
                             k_sqrt::Int=5,
                             floor_val::Float64=1e-14)
    n = size(R, 1)
    In = Matrix{ComplexF64}(I, n, n)
    Rh = 0.5 .* (R .+ R')
    if P_core !== nothing
        Q_rad = In .- P_core
        R_core = 0.5 .* (ozaki2_complex_mul(ozaki2_complex_mul(P_core, Rh; use_ozaki2=true), P_core; use_ozaki2=true))
        R_core = R_core .+ R_core'
        Rk = R_core .+ floor_val .* P_core .+ Q_rad
    else
        Rk = Rh .+ floor_val .* In
    end

    for _ in 1:k_sqrt
        Rk = _coupled_ns_sqrt(Rk; tol=1e-12, maxiter=55)
    end

    RmI = Rk .- In
    acc = zeros(ComplexF64, n, n)
    for (s, w) in zip(_GL_NODES_8, _GL_WEIGHTS_8)
        M = (1.0 - s) .* In .+ s .* Rk
        Minv = ns_inverse_ozaki2_complex(M; tol=1e-13, maxiter=35, use_ozaki2=true)
        acc .+= w .* ozaki2_complex_mul(RmI, Minv; use_ozaki2=true)
    end
    out = (2.0^k_sqrt) .* acc
    out = 0.5 .* (out .+ out')
    if P_core !== nothing
        out = ozaki2_complex_mul(ozaki2_complex_mul(P_core, out; use_ozaki2=true), P_core; use_ozaki2=true)
        out = 0.5 .* (out .+ out')
    end
    return out
end

function _ozaki_gl_log_sparse(R::SparseMatrixCSC;
                              P_core::Union{Nothing,SparseMatrixCSC}=nothing,
                              k_sqrt::Int=5,
                              floor_val::Float64=1e-14)
    n = size(R, 1)
    I_sp = _op_eye(R)
    Rh = _op_herm(R)
    Pc = P_core === nothing ? nothing : (P_core isa SparseMatrixCSC{ComplexF64} ? P_core : SparseMatrixCSC{ComplexF64,Int}(P_core))
    if Pc !== nothing
        Q_rad = I_sp - Pc
        R_core = _op_herm(Pc * Rh * Pc)
        Rk = R_core + floor_val * Pc + Q_rad
    else
        Rk = Rh + floor_val * I_sp
    end

    for _ in 1:k_sqrt
        Rk = _coupled_ns_sqrt_sparse(Rk; tol=1e-12, maxiter=55)
    end

    RmI = Rk - I_sp
    acc = spzeros(ComplexF64, n, n)
    cg_maxiter = max(100, 4 * n)
    for (s, w) in zip(_GL_NODES_8, _GL_WEIGHTS_8)
        M = (1.0 - s) * I_sp + s * Rk
        Minv = _op_inv(M; tol=1e-13, maxiter=cg_maxiter)
        acc = acc + w * (RmI * Minv)
    end
    out = _op_herm((2.0^k_sqrt) * acc)
    if Pc !== nothing
        out = _op_herm(Pc * out * Pc)
    end
    return out
end

"""
    ozaki_gl_log(R; P_core=nothing, k_sqrt=5, floor_val=1e-14)
Computes the modular log-operator `ln R` via eigen-free coupled Newton–Schulz
square-root reduction `log(R) = 2^k ∫₀¹ (R_k - I)((1 - s)I + s R_k)⁻¹ ds` with
`CoreNumerics.gauss_legendre_unit_ef` nodes and `Ozaki2` / Newton–Schulz inverses.
When `P_core` is supplied, floors `R` on `im(P_core)`, regularizes `ker(P_core)`
with `Q_rad = I - P_core`, and projects `P_core * log(R_safe) * P_core`.
"""
function ozaki_gl_log(R::Matrix{ComplexF64};
                      P_core::Union{Nothing,Matrix{ComplexF64}}=nothing,
                      k_sqrt::Int=5,
                      floor_val::Float64=1e-14)
    return _ozaki_gl_log_dense(R; P_core=P_core, k_sqrt=k_sqrt, floor_val=floor_val)
end
function ozaki_gl_log(R::ParityBlockOperator{ComplexF64};
                      P_core::Union{Nothing,ParityBlockOperator{ComplexF64}}=nothing,
                      k_sqrt::Int=5,
                      floor_val::Float64=1e-14)
    blocks = Matrix{ComplexF64}[
        _ozaki_gl_log_dense(R.blocks[ib];
                            P_core=(P_core === nothing ? nothing : P_core.blocks[ib]),
                            k_sqrt=k_sqrt, floor_val=floor_val)
        for ib in eachindex(R.blocks)
    ]
    return ParityBlockOperator{ComplexF64}(blocks, copy(R.offsets), R.dim)
end
function ozaki_gl_log(R::SparseMatrixCSC;
                      P_core::Union{Nothing,AbstractMatrix}=nothing,
                      k_sqrt::Int=5,
                      floor_val::Float64=1e-14)
    Pc = P_core === nothing ? nothing : (P_core isa SparseMatrixCSC ? P_core : sparse(ComplexF64.(P_core)))
    return _ozaki_gl_log_sparse(R; P_core=Pc, k_sqrt=k_sqrt, floor_val=floor_val)
end
function ozaki_gl_log(R::Diagonal;
                      P_core::Union{Nothing,Diagonal}=nothing,
                      k_sqrt::Int=5,
                      floor_val::Float64=1e-14)
    if P_core === nothing
        return Diagonal(ComplexF64[log(max(real(d), floor_val)) for d in R.diag])
    else
        return Diagonal(ComplexF64[
            abs(P_core.diag[i]) > 0.5 ? P_core.diag[i] * log(max(real(R.diag[i]), floor_val)) * P_core.diag[i] : 0.0 + 0.0im
            for i in eachindex(R.diag)
        ])
    end
end
function ozaki_gl_log(R::AbstractMatrix;
                      P_core::Union{Nothing,AbstractMatrix}=nothing,
                      k_sqrt::Int=5,
                      floor_val::Float64=1e-14)
    Pc = P_core === nothing ? nothing : Matrix{ComplexF64}(P_core)
    return _ozaki_gl_log_dense(Matrix{ComplexF64}(R); P_core=Pc, k_sqrt=k_sqrt, floor_val=floor_val)
end

"""
    souriau_gibbs_state(sys, beta)
Computes the Souriau–Gibbs density matrix `ρ(β) = exp(-K(β)) / Z(β)`
and Massieu–Planck potential `Ψ(β) = ln Z(β)` via eigen-free `ozaki_pade_exp`
(Gershgorin upper-bound shift + `[13/13]` Padé scaling-and-squaring with
per-step squaring normalization).
"""
function souriau_gibbs_state(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    K = _contract_beta(sys, beta)
    res = ozaki_pade_exp(K)
    return (; rho=res.rho, psi=res.psi, Z_shifted=res.Z_shifted,
              log_Z_shifted=res.log_Z_shifted, lambda_hi=res.lambda_hi,
              squarings=res.squarings, K=K)
end

"""
    souriau_massieu_planck(sys, beta)
Returns the Massieu–Planck potential `Ψ(β) = ln Tr(exp(-∑_a β_a X_a))`.
"""
souriau_massieu_planck(sys::SouriauLieSystem, beta::AbstractVector{Float64}) =
    souriau_gibbs_state(sys, beta).psi

"""
    souriau_momentum_map(sys, beta)
Computes the covariant Souriau momentum map `Q(β) ∈ 𝔤^*`:
  `Q_a(β) = Tr(ρ(β) X_a) = -∂Ψ/∂β_a`.
"""
function souriau_momentum_map(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    st = souriau_gibbs_state(sys, beta)
    Q = [real(_op_tr(_op_mul(st.rho, X))) for X in sys.generators]
    return Q
end

"""
    souriau_entropy(sys, beta)
Computes the von Neumann / Souriau entropy `S(Q) = -Tr(ρ ln ρ)` directly from
`ρ(β)` via the bounded resolvent integral `-∫₀¹ Tr(ρ(ρ - I)((1 - s)I + s ρ)⁻¹) ds`
using dyadic eigen-free Gauss–Legendre quadrature.
"""
function souriau_entropy(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    st = souriau_gibbs_state(sys, beta)
    return -_tr_r_log_r(st.rho)
end

"""
    souriau_legendre_residual(sys, beta)
Verifies the Legendre–Fenchel identity `|Ψ(β) + ⟨Q(β), β⟩ - S(Q)|`
matching `SouriauMassieuPlanckFunctional.lean`.
"""
function souriau_legendre_residual(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    st = souriau_gibbs_state(sys, beta)
    Q = [real(_op_tr(_op_mul(st.rho, X))) for X in sys.generators]
    S = -_tr_r_log_r(st.rho)
    return abs(st.psi + dot(Q, beta) - S)
end

"""
    souriau_fisher_bkm_metric(sys, beta)
Computes the exact Souriau–Fisher–Koszul–BKM covariance metric `g_{ab}(β) = ∂²Ψ/∂β_a∂β_b`:
  `g_{ab}(β) = ∫_0^1 Tr(ρ(β)^{1-s} X̃_a ρ(β)^s X̃_b) ds`,
where `X̃_a = X_a - Q_a(β) I`, evaluated directly from shifted `K_s` via
eigen-free block-triangular Fréchet `[13/13]` Padé scaling-and-squaring
`exp([-K_s X̃_b; 0 -K_s]) / Z_shifted` with per-step squaring normalization.
Symmetric positive-semidefinite; matches `SouriauFisherMetric` & `AmariSouriauBridge.lean`.
"""
function souriau_fisher_bkm_metric(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    K = _contract_beta(sys, beta)
    d = length(sys.generators)
    A = -_op_herm(K)
    lam_hi = _op_gershgorin_upper(A)
    I_op = _op_eye(A)
    As = A - lam_hi * I_op
    norm_inf = _op_norm_inf(As)
    s = max(0, ceil(Int, log2(max(1.0, norm_inf / _PADE13_THETA))))
    X = As / (2.0^s)

    b = _PADE13_COEFFS
    X2 = _op_mul(X, X)
    X4 = _op_mul(X2, X2)
    X6 = _op_mul(X2, X4)
    T_u = b[14] * X6 + b[12] * X4 + b[10] * X2
    W_odd = _op_mul(X6, T_u) + b[8] * X6 + b[6] * X4 + b[4] * X2 + b[2] * I_op
    U = _op_mul(X, W_odd)
    T_v = b[13] * X6 + b[11] * X4 + b[9] * X2
    V = _op_mul(X6, T_v) + b[7] * X6 + b[5] * X4 + b[3] * X2 + b[1] * I_op
    P = V + U
    Q_den = V - U
    Qinv = _op_inv(Q_den; tol=1e-14, maxiter=50)
    E0 = _op_herm(_op_mul(Qinv, P))
    z0 = real(_op_tr(E0))
    S = E0 / z0

    # First obtain rho(beta) for centering X_b -> X_b - Q_b I
    S_rho = S
    for _ in 1:s
        T_s = _op_herm(_op_mul(S_rho, S_rho))
        zk = real(_op_tr(T_s))
        S_rho = T_s / zk
    end
    Q_mom = [real(_op_tr(_op_mul(S_rho, X_gen))) for X_gen in sys.generators]
    X_centered = [_op_herm(sys.generators[a] - Q_mom[a] * I_op) for a in 1:d]

    inv_2s = 2.0^(-s)
    G_list = Vector{Any}(undef, d)
    for idx in 1:d
        Y = X_centered[idx] * inv_2s
        D2 = _op_mul(X, Y) + _op_mul(Y, X)
        D4 = _op_mul(X2, D2) + _op_mul(D2, X2)
        D6 = _op_mul(X2, D4) + _op_mul(D2, X4)
        DT_u = b[14] * D6 + b[12] * D4 + b[10] * D2
        DU_inner = _op_mul(D6, T_u) + _op_mul(X6, DT_u) + b[8] * D6 + b[6] * D4 + b[4] * D2
        DU = _op_mul(Y, W_odd) + _op_mul(X, DU_inner)
        DT_v = b[13] * D6 + b[11] * D4 + b[9] * D2
        DV = _op_mul(D6, T_v) + _op_mul(X6, DT_v) + b[7] * D6 + b[5] * D4 + b[3] * D2
        DP = DV + DU
        DQ = DV - DU
        F0 = _op_mul(Qinv, DP - _op_mul(DQ, E0))
        G_list[idx] = _op_herm(F0) / z0
    end

    S_cur = S
    for _ in 1:s
        T_s = _op_herm(_op_mul(S_cur, S_cur))
        zk = real(_op_tr(T_s))
        for idx in 1:d
            Gk = _op_mul(S_cur, G_list[idx]) + _op_mul(G_list[idx], S_cur)
            G_list[idx] = _op_herm(Gk) / zk
        end
        S_cur = T_s / zk
    end

    g = zeros(Float64, d, d)
    for a in 1:d, b_idx in a:d
        val = real(_op_tr(_op_mul(X_centered[a], G_list[b_idx])))
        g[a, b_idx] = val
        g[b_idx, a] = val
    end
    return 0.5 * (g + g')
end

# ============================================================================
# Fisher–BKM curvature of the Souriau–Massieu–Planck potential
# The metric g_ab(β) = ∂²Ψ/∂β_a∂β_b is a Riemannian metric on the thermal
# parameter space. Its Levi-Civita connection, Riemann tensor, sectional,
# Ricci, and scalar curvature are computed by centered finite differences
# on the metric. Matches SouriauFisherMetric / AmariSouriauBridge.lean.
# ============================================================================

"""
    _souriau_fisher_bkm_metric_at(sys, beta)
Internal helper returning `g_bkm(β)` as a `Matrix{Float64}`.
"""
function _souriau_fisher_bkm_metric_at(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    return Float64.(souriau_fisher_bkm_metric(sys, beta))
end

"""
    _souriau_fisher_bkm_first_derivatives(sys, beta; h=1e-5)
Returns `dg[c,a,b] = ∂_c g_ab(β)` via centered finite differences.
"""
function _souriau_fisher_bkm_first_derivatives(sys::SouriauLieSystem, beta::AbstractVector{Float64}; h::Float64=1e-5)
    d = length(beta)
    dg = zeros(Float64, d, d, d)
    for c in 1:d
        ep = copy(beta); ep[c] += h
        em = copy(beta); em[c] -= h
        gp = _souriau_fisher_bkm_metric_at(sys, ep)
        gm = _souriau_fisher_bkm_metric_at(sys, em)
        dg[c, :, :] = 0.5 * (gp - gm) / h
    end
    return dg
end

"""
    _souriau_fisher_bkm_second_derivatives(sys, beta; h=1e-4)
Returns `d2g[c,d,a,b] = ∂_c∂_d g_ab(β)` via centered finite differences,
symmetrized in c↔d.
"""
function _souriau_fisher_bkm_second_derivatives(sys::SouriauLieSystem, beta::AbstractVector{Float64}; h::Float64=1e-4)
    d = length(beta)
    d2g = zeros(Float64, d, d, d, d)
    for c in 1:d, dd in 1:d
        acc = zeros(Float64, d, d)
        for (s1, s2) in ((1,1),(1,-1),(-1,1),(-1,-1))
            eβ = copy(beta)
            eβ[c] += s1 * h
            eβ[dd] += s2 * h
            g_eval = _souriau_fisher_bkm_metric_at(sys, eβ)
            acc += (s1 * s2) * g_eval
        end
        d2g[c, dd, :, :] = acc / (4 * h^2)
    end
    for c in 1:d, dd in 1:d
        d2g[c, dd, :, :] = 0.5 * (d2g[c, dd, :, :] + d2g[dd, c, :, :])
    end
    return d2g
end

"""
    souriau_fisher_bkm_christoffel(sys, beta)
Christoffel symbols Γ^k_ij = ½ g^{kl}(∂_i g_jl + ∂_j g_il − ∂_l g_ij)
of the Souriau–Fisher–BKM metric. Returns `Gamma[k,i,j]`, symmetric in i↔j.
"""
function souriau_fisher_bkm_christoffel(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    d = length(beta)
    g = _souriau_fisher_bkm_metric_at(sys, beta)
    dg = _souriau_fisher_bkm_first_derivatives(sys, beta)
    g_inv = inv(Matrix{Float64}(Symmetric(g)))
    Gamma = zeros(Float64, d, d, d)
    for k in 1:d, i in 1:d, j in 1:d
        s = 0.0
        for l in 1:d
            s += g_inv[k, l] * (dg[i, j, l] + dg[j, i, l] - dg[l, i, j])
        end
        Gamma[k, i, j] = 0.5 * s
    end
    # Enforce torsion-free symmetry Γ^k_ij = Γ^k_ji
    for k in 1:d, i in 1:d, j in 1:d
        Gamma[k, i, j] = 0.5 * (Gamma[k, i, j] + Gamma[k, j, i])
    end
    return Gamma
end

"""
    souriau_fisher_bkm_riemann(sys, beta)
Riemann curvature tensor R^i_{jkl} = ∂_k Γ^i_{jl} − ∂_l Γ^i_{jk}
    + Γ^i_{km} Γ^m_{jl} − Γ^i_{lm} Γ^m_{jk}.
Returns `Riem[i,j,k,l]` (upper index i, lower j,k,l).
"""
function souriau_fisher_bkm_riemann(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    d = length(beta)
    g = _souriau_fisher_bkm_metric_at(sys, beta)
    dg = _souriau_fisher_bkm_first_derivatives(sys, beta)
    d2g = _souriau_fisher_bkm_second_derivatives(sys, beta)
    g_inv = inv(Matrix{Float64}(Symmetric(g)))
    Gamma = souriau_fisher_bkm_christoffel(sys, beta)

    # dg_inv[m,k,l] = ∂_m g^{kl} = −∑_{p,q} g^{kp} (∂_m g_pq) g^{ql}
    dg_inv = zeros(Float64, d, d, d)
    for m in 1:d, k in 1:d, l in 1:d
        s = 0.0
        for p in 1:d, q in 1:d
            s += -g_inv[k, p] * dg[m, p, q] * g_inv[q, l]
        end
        dg_inv[m, k, l] = s
    end

    # dGamma[m,k,i,j] = ∂_m Γ^k_{ij}
    dGamma = zeros(Float64, d, d, d, d)
    for m in 1:d, k in 1:d, i in 1:d, j in 1:d
        s1 = 0.0; s2 = 0.0
        for l in 1:d
            s1 += dg_inv[m, k, l] * (dg[i, j, l] + dg[j, i, l] - dg[l, i, j])
            s2 += g_inv[k, l] * (d2g[m, i, j, l] + d2g[m, j, i, l] - d2g[m, l, i, j])
        end
        dGamma[m, k, i, j] = 0.5 * (s1 + s2)
    end

    # R^i_{jkl} = ∂_k Γ^i_{jl} − ∂_l Γ^i_{jk} + Γ^i_{km} Γ^m_{jl} − Γ^i_{lm} Γ^m_{jk}
    Riem = zeros(Float64, d, d, d, d)
    for i in 1:d, j in 1:d, k in 1:d, l in 1:d
        term3 = 0.0; term4 = 0.0
        for m in 1:d
            term3 += Gamma[i, k, m] * Gamma[m, j, l]
            term4 += Gamma[i, l, m] * Gamma[m, j, k]
        end
        Riem[i, j, k, l] = dGamma[k, i, j, l] - dGamma[l, i, j, k] + term3 - term4
    end
    return Riem
end

"""
    _souriau_fisher_bkm_riemann_lowered(sys, beta)
All-lower-index curvature R_{ijkl} = g_{im} R^m_{jkl}.
"""
function _souriau_fisher_bkm_riemann_lowered(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    d = length(beta)
    g = _souriau_fisher_bkm_metric_at(sys, beta)
    Riem = souriau_fisher_bkm_riemann(sys, beta)
    R4 = zeros(Float64, d, d, d, d)
    for i in 1:d, j in 1:d, k in 1:d, l in 1:d
        s = 0.0
        for m in 1:d
            s += g[i, m] * Riem[m, j, k, l]
        end
        R4[i, j, k, l] = s
    end
    return R4
end

"""
    souriau_fisher_bkm_sectional(sys, beta, u, v)
Sectional curvature K(u,v) = R(u,v,v,u) / (g(u,u)g(v,v) − g(u,v)²)
of the Souriau–Fisher–BKM metric for the 2-plane spanned by `u` and `v`.
Returns `NaN` if the plane is degenerate (denominator ≈ 0).
"""
function souriau_fisher_bkm_sectional(sys::SouriauLieSystem, beta::AbstractVector{Float64},
                                      u::AbstractVector{<:Real}, v::AbstractVector{<:Real})
    d = length(beta)
    length(u) == d || throw(ArgumentError("u must have length $d"))
    length(v) == d || throw(ArgumentError("v must have length $d"))
    g = _souriau_fisher_bkm_metric_at(sys, beta)
    R4 = _souriau_fisher_bkm_riemann_lowered(sys, beta)
    uf = Float64.(u); vf = Float64.(v)

    guu = dot(uf, g * uf)
    gvv = dot(vf, g * vf)
    guv = dot(uf, g * vf)
    denom = guu * gvv - guv * guv
    abs(denom) < 1e-14 && return NaN

    num = 0.0
    for i in 1:d, j in 1:d, k in 1:d, l in 1:d
        num += R4[i, j, k, l] * uf[i] * vf[j] * vf[k] * uf[l]
    end
    return num / denom
end

"""
    souriau_fisher_bkm_ricci(sys, beta)
Ricci tensor R_{jl} = R^i_{jil} = ∑_i Riem[i,j,i,l] of the Souriau–Fisher–BKM metric.
Returns a `d×d` symmetric matrix.
"""
function souriau_fisher_bkm_ricci(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    d = length(beta)
    Riem = souriau_fisher_bkm_riemann(sys, beta)
    Ric = zeros(Float64, d, d)
    for j in 1:d, l in 1:d
        s = 0.0
        for i in 1:d
            s += Riem[i, j, i, l]
        end
        Ric[j, l] = s
    end
    return 0.5 * (Ric + Ric')
end

"""
    souriau_fisher_bkm_scalar(sys, beta)
Scalar curvature R = g^{jl} R_{jl} of the Souriau–Fisher–BKM metric.
"""
function souriau_fisher_bkm_scalar(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    d = length(beta)
    g = _souriau_fisher_bkm_metric_at(sys, beta)
    Ric = souriau_fisher_bkm_ricci(sys, beta)
    g_inv = inv(Matrix{Float64}(Symmetric(g)))
    return sum(g_inv[j, l] * Ric[j, l] for j in 1:d, l in 1:d)
end

"""
    souriau_fisher_bkm_curvature_report(sys, beta; u=nothing, v=nothing)
Convenience wrapper returning metric, sectional curvature (if u,v supplied),
Ricci tensor, and scalar curvature of the Souriau–Fisher–BKM metric at β.
"""
function souriau_fisher_bkm_curvature_report(sys::SouriauLieSystem, beta::AbstractVector{Float64};
                                             u::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                             v::Union{Nothing,AbstractVector{<:Real}}=nothing)
    g = _souriau_fisher_bkm_metric_at(sys, beta)
    Ric = souriau_fisher_bkm_ricci(sys, beta)
    R = souriau_fisher_bkm_scalar(sys, beta)
    K = nothing
    if u !== nothing && v !== nothing
        K = souriau_fisher_bkm_sectional(sys, beta, u, v)
    end
    return (metric=g, ricci=Ric, scalar=R, sectional=K)
end

"""
    kks_symplectic_form(sys, beta, A, B)
Evaluates the Kirillov–Kostant–Souriau (KKS) symplectic 2-form on the coadjoint
orbit at `ρ(β)` (matching `gibbsSouriauForm` in `RealPhaseSouriauMetriplectic.lean`):
  `ω_KKS(A, B) = -i Tr(ρ(β) [A, B])`,
using the Hermitian commutator `(-i)[A, B]`.
"""
function kks_symplectic_form(sys::SouriauLieSystem, beta::AbstractVector{Float64},
                             A::AbstractMatrix, B::AbstractMatrix)
    st = souriau_gibbs_state(sys, beta)
    bracket = (-im) * (_op_mul(A, B) - _op_mul(B, A))
    return real(_op_tr(_op_mul(st.rho, bracket)))
end

"""
    kks_jacobi_residual(sys, beta, A, B, C)
Verifies the Lie-algebraic Jacobi identity `gibbsSouriauForm_jacobi`:
  `ω(A, [B,C]) + ω(B, [C,A]) + ω(C, [A,B]) = 0`.
"""
function kks_jacobi_residual(sys::SouriauLieSystem, beta::AbstractVector{Float64},
                             A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    br(X, Y) = (-im) * (X * Y - Y * X)
    t1 = kks_symplectic_form(sys, beta, A, br(B, C))
    t2 = kks_symplectic_form(sys, beta, B, br(C, A))
    t3 = kks_symplectic_form(sys, beta, C, br(A, B))
    return abs(t1 + t2 + t3)
end

"""
    souriau_1cocycle(sys, g_mat, Q0)
Computes Souriau's non-equivariance symplectic 1-cocycle `θ(g) ∈ 𝔤^*` under
unitary/group transformation `g_mat`:
  `θ_a(g) = Tr(g_mat * Q_op * g_mat' * X_a) - Tr(Q_op * (g_mat' * X_a * g_mat)) + c₀_a - ...`
More directly, for an affine/coadjoint cocycle `θ(g) = c_0 - Ad_g^* c_0` (coboundary)
plus quantum state shift `Q(Ad_g β) - Ad_g^* Q(β)`, returns the cocycle vector `θ(g) ∈ ℝ^d`.
"""
function souriau_1cocycle(sys::SouriauLieSystem, g_mat::AbstractMatrix)
    d = length(sys.generators)
    c0 = sys.central_shift
    # Compute Ad_g^* c0 via Dual pairing in the Lie algebra basis
    C0_op = _op_zeros(sys.generators[1])
    for a in 1:d
        C0_op = C0_op + c0[a] * sys.generators[a]
    end
    C0_conj = _op_mul(_op_mul(g_mat, C0_op), g_mat')
    # Dual projection against generators via Ozaki-II Newton–Schulz Moore–Penrose pseudoinverse
    G_hs = [real(_op_tr(_op_mul(sys.generators[a], sys.generators[b]))) for a in 1:d, b in 1:d]
    rhs = [real(_op_tr(_op_mul(C0_conj, sys.generators[a]))) for a in 1:d]
    mp = moore_penrose_projector_split(ComplexF64.(G_hs))
    Ad_g_c0 = real.(mp.A_pinv * ComplexF64.(rhs))
    return c0 .- Ad_g_c0
end

"""
    verify_souriau_cocycle_identity(sys, g1, g2)
Verifies Souriau's group 1-cocycle identity:
  `θ(g1 * g2) = θ(g1) + Ad_{g1}^* θ(g2)`.
"""
function verify_souriau_cocycle_identity(sys::SouriauLieSystem,
                                         g1::AbstractMatrix,
                                         g2::AbstractMatrix)
    d = length(sys.generators)
    θ1 = souriau_1cocycle(sys, g1)
    θ2 = souriau_1cocycle(sys, g2)
    θ12 = souriau_1cocycle(sys, _op_mul(g1, g2))

    # Ad_{g1}^* θ2
    G_hs = [real(_op_tr(_op_mul(sys.generators[a], sys.generators[b]))) for a in 1:d, b in 1:d]
    op2 = _op_zeros(sys.generators[1])
    for a in 1:d
        op2 = op2 + θ2[a] * sys.generators[a]
    end
    op2_conj = _op_mul(_op_mul(g1, op2), g1')
    rhs = [real(_op_tr(_op_mul(op2_conj, sys.generators[a]))) for a in 1:d]
    mp_g1 = moore_penrose_projector_split(ComplexF64.(G_hs))
    Ad_g1_θ2 = real.(mp_g1.A_pinv * ComplexF64.(rhs))

    return norm(θ12 .- (θ1 .+ Ad_g1_θ2))
end

"""
    souriau_free_energy(R, sys, beta)
Computes the Souriau–Massieu relative free energy:
  `Φ_Souriau(R; β) = Tr(R ln R) + Tr(R K(β)) ≥ -Ψ(β)`,
with equality iff `R = ρ(β)` (the Souriau–Gibbs equilibrium).
"""
function souriau_free_energy(R::AbstractMatrix, sys::SouriauLieSystem, beta::AbstractVector{Float64})
    K = _contract_beta(sys, beta)
    Rh = _op_herm(R)
    S_neg = _tr_r_log_r(Rh)
    return S_neg + real(_op_tr(_op_mul(Rh, K)))
end

"""
    souriau_metriplectic_rhs(R, sys, beta; gamma=0.25, P_core=nothing)
Evaluates the intrinsic Souriau–Metriplectic right-hand side on the density space,
driven by the modular surprisal generator `G_eff = K(β) + ln R` (computed via
eigen-free `ozaki_gl_log`):
  `dR/dt = -i [K(β), R] - γ [R, [R, K(β) + ln R]]`
which preserves `Tr(R) = 1` and Hermiticity while monotonically decreasing
the Souriau free energy `Φ_Souriau(R; β)` toward `ρ(β)`.
When `P_core` is supplied, `ln R` is regularized on `ker(P_core)` and projected onto
`im(P_core)`.
"""
function souriau_metriplectic_rhs(R::AbstractMatrix, sys::SouriauLieSystem,
                                  beta::AbstractVector{Float64};
                                  gamma::Float64=0.25,
                                  P_core::Union{Nothing,AbstractMatrix}=nothing)
    K = _contract_beta(sys, beta)
    Rh = _op_herm(R)
    logR = ozaki_gl_log(Rh; P_core=P_core)
    G_eff = K + logR

    reversible = -im * (_op_mul(K, Rh) - _op_mul(Rh, K))
    comm_RG = _op_mul(Rh, G_eff) - _op_mul(G_eff, Rh)
    dissipative = -gamma * (_op_mul(Rh, comm_RG) - _op_mul(comm_RG, Rh))
    return _op_herm(reversible + dissipative)
end

"""
    souriau_metriplectic_evolve(R0, sys, beta; dt=0.05, nsteps=80, gamma=0.5)
Integrates the Souriau–Metriplectic flow and returns the final state plus
the initial/final free energies `(Phi_init, Phi_final)` and `Tr(R_final)`.
"""
function _align_op(M::AbstractMatrix, ref::ParityBlockOperator)
    M isa ParityBlockOperator && return M
    return _to_parity_blocks(M, ref)
end
function _align_op(M::AbstractMatrix, ref::SparseMatrixCSC)
    M isa SparseMatrixCSC{ComplexF64} && return M
    return SparseMatrixCSC{ComplexF64,Int}(sparse(ComplexF64.(M)))
end
function _align_op(M::AbstractMatrix, ref::Diagonal)
    M isa Diagonal && return Diagonal(ComplexF64.(M.diag))
    return Matrix{ComplexF64}(M)
end
_align_op(M::AbstractMatrix, ref::Matrix) = Matrix{ComplexF64}(M)

function _default_krein_op(ref::ParityBlockOperator{ComplexF64})
    blocks = Matrix{ComplexF64}[
        Matrix{ComplexF64}(Diagonal(vcat(ones(ComplexF64, size(B, 1) ÷ 2),
                                        -ones(ComplexF64, size(B, 1) - size(B, 1) ÷ 2))))
        for B in ref.blocks
    ]
    return ParityBlockOperator{ComplexF64}(blocks, copy(ref.offsets), ref.dim)
end
function _default_krein_op(ref::SparseMatrixCSC)
    n = size(ref, 1)
    return sparse(Diagonal(vcat(ones(ComplexF64, n ÷ 2), -ones(ComplexF64, n - n ÷ 2))))
end
function _default_krein_op(ref::AbstractMatrix)
    n = size(ref, 1)
    return Diagonal(vcat(ones(ComplexF64, n ÷ 2), -ones(ComplexF64, n - n ÷ 2)))
end

"""
    souriau_metriplectic_evolve(R0, sys, beta; dt=0.05, nsteps=80, gamma=0.5, index_k=1)
Integrates the Souriau–Metriplectic flow via positivity-preserving Cayley unitary
rotation + Padé symmetric congruence cooling inside `im(P_core)` in the native
operator type `Op`, preserving `R ⪰ 0`, Hermiticity, `im(P_core)` invariance
(zero leakage into `im(Q_rad)`), and `Tr(R) = 1` (including on rank-deficient
boundary states) while monotonically decreasing `Φ_Souriau(R; β)`.
"""
function souriau_metriplectic_evolve(R0::AbstractMatrix, sys::SouriauLieSystem,
                                     beta::AbstractVector{Float64};
                                     dt::Float64=0.05, nsteps::Int=80, gamma::Float64=0.5,
                                     index_k::Int=1)
    K = _contract_beta(sys, beta)
    dr = _op_drazin_split(K, index_k)
    P_core = norm(dr.P_core) > 1e-12 ? dr.P_core : _op_eye(K)
    R = _op_herm(_align_op(R0, K))
    R = _op_herm(_op_mul(_op_mul(P_core, R), P_core))
    tr0 = real(_op_tr(R))
    abs(tr0) > 1e-14 && (R = R / tr0)
    Phi_init = souriau_free_energy(R, sys, beta)
    Phi_hist = Float64[Phi_init]
    for _ in 1:nsteps
        logR = ozaki_gl_log(R; P_core=P_core)
        G_eff = _op_herm(K + logR)
        Om_rot = _op_omega_rot(R, gamma * G_eff)
        Om_core = _op_mul(_op_mul(P_core, (-1.0im * K) + Om_rot), P_core)
        Om_skew = _op_skew(Om_core)
        C = _op_cayley_rotor((-0.5 * dt) * Om_skew)
        R_rot = _op_herm(_op_mul(_op_mul(C, R), C'))
        R_rot = _op_herm(_op_mul(_op_mul(P_core, R_rot), P_core))
        tr_rot = real(_op_tr(R_rot))
        abs(tr_rot) > 1e-14 && (R_rot = R_rot / tr_rot)

        logR_rot = ozaki_gl_log(R_rot; P_core=P_core)
        G_core = _op_herm(_op_mul(_op_mul(P_core, K + logR_rot), P_core))
        E_cool = ozaki_pade_exp((0.5 * dt * gamma) * G_core).rho
        E_core = _op_herm(_op_mul(_op_mul(P_core, E_cool), P_core))
        R = _op_herm(_op_mul(_op_mul(E_core, R_rot), E_core'))
        R = _op_herm(_op_mul(_op_mul(P_core, R), P_core))
        R = R / real(_op_tr(R))
        push!(Phi_hist, souriau_free_energy(R, sys, beta))
    end
    return (; R_final=R, Phi_init, Phi_final=Phi_hist[end],
              Phi_hist, trace_final=real(_op_tr(R)))
end

"""
    souriau_ozaki_mm(A, B)
Complex matrix multiplication routed through the repository's Ozaki-II CRT
tensor-core GEMM (`CayleyIMSRG2.ozaki2_complex_mul`) or polymorphic operator product.
"""
@inline souriau_ozaki_mm(A::AbstractMatrix, B::AbstractMatrix) = _op_mul(A, B)

"""
    souriau_drazin_core_split(sys, beta; index_k=1)
Splits the Souriau Lie generator `K(β)` into its Drazin core projector
`P_core = K * K^D`, nilpotent radical `Q_rad = I - P_core`, and Peirce block
decomposition `(M_active, M_null, M_cross)` via `IterativeProjectorSplit`.
"""
function souriau_drazin_core_split(sys::SouriauLieSystem, beta::AbstractVector{Float64}; index_k::Int=1)
    K = _contract_beta(sys, beta)
    dr = _op_drazin_split(K, index_k)
    peirce = if K isa Matrix
        project_coupled_mass_space(Matrix{ComplexF64}(K), Matrix{ComplexF64}(dr.P_core), Matrix{ComplexF64}(dr.Q_rad))
    else
        M_active = _op_mul(_op_mul(dr.P_core, K), dr.P_core)
        M_null = _op_mul(_op_mul(dr.Q_rad, K), dr.Q_rad)
        M_cross = _op_mul(_op_mul(dr.P_core, K), dr.Q_rad) + _op_mul(_op_mul(dr.Q_rad, K), dr.P_core)
        I_op = _op_eye(K)
        (; M_active, M_null, M_cross,
           reconstruction_residual=norm(K - (M_active + M_null + M_cross)),
           complement_residual=norm(dr.P_core + dr.Q_rad - I_op))
    end
    return (; K, P_core=dr.P_core, Q_rad=dr.Q_rad, A_D=dr.A_D,
              peirce, drazin_res=dr.drazin_residual,
              nilpotent_res=dr.nilpotent_residual)
end

"""
    souriau_parakahler_dikin_metric(R, H)
Evaluates the Para-Kähler Dikin metric `Re tr((R⁻¹H)^2) + Re tr(((I-R)⁻¹H)^2)`
via `ClosedLoopMetriplecticEngine.para_kahler_dikin_metric` (Ozaki-II Newton–Schulz).
"""
souriau_parakahler_dikin_metric(R::AbstractMatrix, H::AbstractMatrix) =
    para_kahler_dikin_metric(R, H)

"""
    souriau_parakahler_dikin_step(R, Delta)
Applies the Dikin-damped Para-Kähler step `R₊ = R + Δ / (1 + √g_R(Δ,Δ))`
via `ClosedLoopMetriplecticEngine.damped_parakahler_dikin_step`.
"""
souriau_parakahler_dikin_step(R::AbstractMatrix, Delta::AbstractMatrix) =
    damped_parakahler_dikin_step(R, Delta)

"""
    souriau_supergrassmannian_cayley_evolve(R0, sys, beta; K_krein=nothing, frame=nothing, tau0=0.04, nsteps=30, gamma_diss=0.35)
Intrinsic super-Grassmannian Souriau–Metriplectic evolution on the homogeneous space `G/H`:
1. Polymorphic Ozaki-II / block / sparse operator algebra (`_op_mul`, `_op_inv`),
2. Drazin core–nilpotent projection (`_op_drazin_split`),
3. Eigen-free modular surprisal `G_eff = K(β) + P_core ln(R_safe) P_core` via `ozaki_gl_log`,
4. Maurer–Cartan 1-forms `R dR` & QGT `(g, ω)` (`_op_qgt_maurer_cartan`), plus safe interior Para-Kähler Dikin metric,
5. Dirac-sea `K_krein`-commutant projection (`_op_omega_safe`), optional `Tripotent5Frame` `grade_0` alignment,
   generator-damped rational Cayley rotor (`_op_cayley_rotor`) + Krein-adjoint conjugation,
   and positivity-preserving Padé symmetric congruence cooling on `im(P_core)`,
preserving positivity (`R ⪰ 0` even for rank-deficient states in `im(P_core)`), trace,
Hermiticity, `im(P_core)`, and `K_krein`-equivariance while monotonically decreasing
`Φ_Souriau(R; β)` toward the Souriau–Gibbs equilibrium.
"""
function souriau_supergrassmannian_cayley_evolve(
    R0::AbstractMatrix,
    sys::SouriauLieSystem,
    beta::AbstractVector{Float64};
    K_krein::Union{Nothing,AbstractMatrix}=nothing,
    frame::Union{Nothing,Tripotent5Frame}=nothing,
    tau0::Float64=0.04,
    nsteps::Int=30,
    gamma_diss::Float64=0.35,
)
    K_mat = _contract_beta(sys, beta)
    K_op = K_krein === nothing ? _default_krein_op(K_mat) :
        (K_mat isa Matrix ? Matrix{ComplexF64}(K_krein) : _align_op(K_krein, K_mat))
    dr = souriau_drazin_core_split(sys, beta)
    P_core = dr.P_core
    Q_rad = dr.Q_rad

    R = _op_herm(_align_op(R0, K_mat))
    R = _op_herm(_op_mul(_op_mul(P_core, R), P_core))
    trR = real(_op_tr(R))
    abs(trR) > 1e-14 && (R = R / trR)

    Phi_init = souriau_free_energy(R, sys, beta)
    Phi_hist = Float64[Phi_init]
    krein_comm_errs = Float64[]
    core_leak_errs = Float64[]
    final_qgt = nothing
    dikin_metric_final = NaN

    for _ in 1:nsteps
        Rh = _op_herm(R)
        logR = ozaki_gl_log(Rh; P_core=P_core)
        G_eff = _op_herm(K_mat + logR)

        # Reversible Hamiltonian generator (-i K_mat) + double-bracket rotor (+[R, γ G_eff])
        comm_RG = _op_mul(Rh, G_eff) - _op_mul(G_eff, Rh)
        dR_symp = -1.0im * (_op_mul(K_mat, Rh) - _op_mul(Rh, K_mat))
        dR_diss = -gamma_diss * (_op_mul(Rh, comm_RG) - _op_mul(comm_RG, Rh))
        final_qgt = _op_qgt_maurer_cartan(Rh, [dR_symp, dR_diss])

        Om_rot = _op_omega_rot(Rh, gamma_diss * G_eff)
        Om_total = (-1.0im * K_mat) + Om_rot
        Om_safe = _op_omega_safe(K_op, Om_total)
        Om_core = _op_mul(_op_mul(P_core, Om_safe), P_core)
        if frame !== nothing
            Om_core = _op_grade0(frame, Om_core)
        end
        Om_skew = _op_skew(Om_core)

        # Generator-damped rational Cayley unitary step + Krein-compatible congruence
        tau = generator_damping_scale(Om_skew; tau0=tau0)
        C = _op_cayley_rotor((-0.5 * tau) * Om_skew)
        Csharp = _op_krein_adjoint(K_op, C)
        R_conj = norm(Csharp - C') <= 1e-12 * max(1.0, norm(C)) ? Csharp : C'
        R_rot = _op_herm(_op_mul(_op_mul(C, Rh), R_conj))
        R_rot = _op_herm(_op_mul(_op_mul(P_core, R_rot), P_core))
        tr_rot = real(_op_tr(R_rot))
        abs(tr_rot) > 1e-14 && (R_rot = R_rot / tr_rot)

        # Positivity-preserving Padé symmetric congruence cooling inside im(P_core)
        logR_rot = ozaki_gl_log(R_rot; P_core=P_core)
        G_core_rot = _op_herm(_op_mul(_op_mul(P_core, K_mat + logR_rot), P_core))
        E_cool = ozaki_pade_exp((0.5 * tau * gamma_diss) * G_core_rot).rho
        E_core = _op_herm(_op_mul(_op_mul(P_core, E_cool), P_core))
        R_next = _op_herm(_op_mul(_op_mul(E_core, R_rot), E_core'))
        R_next = _op_herm(_op_mul(_op_mul(P_core, R_next), P_core))
        R_next = R_next / real(_op_tr(R_next))

        R = R_next
        push!(Phi_hist, souriau_free_energy(R, sys, beta))
        push!(krein_comm_errs, norm(_op_mul(K_op, Om_safe) - _op_mul(Om_safe, K_op)))
        push!(core_leak_errs, norm(_op_mul(Q_rad, R)))
    end

    dikin_metric_final = _op_dikin_metric_safe(R, K_mat)

    return (; R_final=R, Phi_init, Phi_final=Phi_hist[end],
              Phi_hist, trace_final=real(_op_tr(R)),
              max_krein_comm_err=isempty(krein_comm_errs) ? 0.0 : maximum(krein_comm_errs),
              max_core_leak_err=isempty(core_leak_errs) ? 0.0 : maximum(core_leak_errs),
              drazin_res=dr.drazin_res,
              final_qgt, dikin_metric_final, frame)
end

"""
    build_souriau_system_from_nambu_rhb(h_p, h_n, Delta_2N, J_sp; Z, N)
Constructs a `SouriauLieSystem` directly from real Proton-Neutron Nambu-Gor'kov
RHB single-particle Hamiltonians `(h_p, h_n)`, pairing field `Delta_2N`, and
single-particle angular momentum generators `J_sp = (Jx, Jy, Jz)` in the 4N × 4N
Nambu space of `ProtonNeutronRHB0NuBB`.
"""
function build_souriau_system_from_nambu_rhb(
    h_p::AbstractMatrix,
    h_n::AbstractMatrix,
    Delta_2N::AbstractMatrix,
    J_sp::NTuple{3,<:AbstractMatrix};
    Z::Int,
    N::Int,
)
    n_sp = size(h_p, 1)
    n2 = 2 * n_sp
    Z_sp = zeros(ComplexF64, n_sp, n_sp)
    h2N = [ComplexF64.(h_p) Z_sp; Z_sp ComplexF64.(h_n)]
    h2N = 0.5 .* (h2N .+ h2N')
    Del = 0.5 .* (ComplexF64.(Delta_2N) .- transpose(ComplexF64.(Delta_2N)))
    H4N = [h2N Del; -conj.(Del) -conj.(h2N)]
    H4N = 0.5 .* (H4N .+ H4N')

    nambu_lift(Op) = begin
        O2N = [ComplexF64.(Op) Z_sp; Z_sp ComplexF64.(Op)]
        [O2N zeros(ComplexF64, n2, n2); zeros(ComplexF64, n2, n2) -conj.(O2N)]
    end

    Jx_4N = nambu_lift(J_sp[1])
    Jy_4N = nambu_lift(J_sp[2])
    Jz_4N = nambu_lift(J_sp[3])

    Ip = Matrix{ComplexF64}(I, n_sp, n_sp)
    Np_2N = [Ip Z_sp; Z_sp Z_sp]
    Nn_2N = [Z_sp Z_sp; Z_sp Ip]
    Np_4N = [Np_2N zeros(ComplexF64, n2, n2); zeros(ComplexF64, n2, n2) -Np_2N]
    Nn_4N = [Nn_2N zeros(ComplexF64, n2, n2); zeros(ComplexF64, n2, n2) -Nn_2N]

    return SouriauLieSystem(
        Matrix{ComplexF64}[H4N, Jx_4N, Jy_4N, Jz_4N, Np_4N, Nn_4N],
        ["H", "Jx", "Jy", "Jz", "Np", "Nn"];
        central_shift=[0.0, 0.0, 0.0, 0.0, Float64(Z), Float64(N)],
    )
end

"""
    build_nuclear_cranked_rhb_system(; A, Z, hw=..., pairing_gap=1.2)

8×8 toy Lie-algebra test system (`H_intr, Jx, Jy, Jz, Np, Nn`) using a schematic
`hw = 41 / A^(1/3)` splitting and `pairing_gap * tau_x`. NOT a self-consistent
relativistic Hartree–Bogoliubov solver. For genuine converged RHB results, use
`NuclearV2.SouriauLieGroupThermodynamics.solve_rhb_configuration_catalogue`.
"""
function build_nuclear_cranked_rhb_system(; A::Int, Z::Int,
                                          hw::Float64=41.0 / (A^(1/3)),
                                          pairing_gap::Float64=1.2)
    N = A - Z
    lor = lorentz_sl2c_generators()
    I2 = Matrix{ComplexF64}(I, 2, 2)
    I4 = Matrix{ComplexF64}(I, 4, 4)
    Z4 = zeros(ComplexF64, 4, 4)
    # Chirality/parity splitting from Dirac bispinor block structure (1/2,0) ⊕ (0,1/2)
    tau_z = kron(ComplexF64[-0.5 0; 0 0.5], I2)
    tau_x = kron(ComplexF64[0 1; 1 0], I2)

    h_p = hw .* tau_z .+ pairing_gap .* tau_x
    h_n = (0.9 * hw) .* (tau_z .- 0.05 .* I4) .+ pairing_gap .* tau_x
    H_intr = [h_p Z4; Z4 h_n]

    Jx = [lor.J[1] Z4; Z4 lor.J[1]]
    Jy = [lor.J[2] Z4; Z4 lor.J[2]]
    Jz = [lor.J[3] Z4; Z4 lor.J[3]]

    Np = [I4 Z4; Z4 Z4]
    Nn = [Z4 Z4; Z4 I4]

    c0 = [0.0, 0.0, 0.0, 0.0, Float64(Z), Float64(N)]

    return SouriauLieSystem(
        Matrix{ComplexF64}[H_intr, Jx, Jy, Jz, Np, Nn],
        ["H", "Jx", "Jy", "Jz", "Np", "Nn"];
        central_shift=c0,
    )
end

"""
    nuclear_souriau_observables(; A, Z, T_MeV=1.0, omega=[0.0,0.0,0.3],
                                  mu_p=0.5, mu_n=0.5, pairing_gap=1.2)
Evaluates the full Souriau Lie-group thermodynamic state for a nucleus `(A, Z)`
at temperature `T_MeV`, cranking vector `omega`, and chemical potentials `(mu_p, mu_n)`:
- Temperature vector `β = (1/T) * [1, -ω_x, -ω_y, -ω_z, -μ_p, -μ_n]`
- Massieu–Planck potential `Ψ(β)` & Souriau entropy `S(Q)`
- Momentum map `Q(β) = (⟨H⟩, ⟨Jx⟩, ⟨Jy⟩, ⟨Jz⟩, ⟨Np⟩, ⟨Nn⟩)`
- Souriau–Fisher–BKM metric `g_β = D²Ψ(β)`
- Specific heat `C_V = β₀² g_{HH}` and cranking moment-of-inertia tensor `ℐ_{ij} = β₀ g_{J_i J_j}`.
"""
function nuclear_souriau_observables(; A::Int, Z::Int,
                                     T_MeV::Float64=1.0,
                                     omega::AbstractVector{Float64}=[0.0, 0.0, 0.3],
                                     mu_p::Float64=0.5,
                                     mu_n::Float64=0.5,
                                     pairing_gap::Float64=1.2)
    sys = build_nuclear_cranked_rhb_system(; A=A, Z=Z, pairing_gap=pairing_gap)
    beta0 = 1.0 / T_MeV
    beta = beta0 .* [1.0, -omega[1], -omega[2], -omega[3], -mu_p, -mu_n]

    st = souriau_gibbs_state(sys, beta)
    Q = souriau_momentum_map(sys, beta)
    S = souriau_entropy(sys, beta)
    leg_res = souriau_legendre_residual(sys, beta)
    g = souriau_fisher_bkm_metric(sys, beta)

    C_V = beta0^2 * g[1, 1]
    inertia_tensor = beta0 .* g[2:4, 2:4]
    jac_res = kks_jacobi_residual(sys, beta, sys.generators[1], sys.generators[2], sys.generators[3])

    return (; sys, beta, psi=st.psi, Q, S, legendre_residual=leg_res,
              g_bkm=g, C_V, inertia_tensor, kks_jacobi_residual=jac_res)
end

"""
    complement_souriau_superpoincare(sys::SouriauLieSystem)
Assembles a 17-matrix seed on `Tripotent5Frame(2, 2 + n_rhb, 2)`: the RHB
operators occupy the middle block, while the Weyl-sector translations and
supercharges occupy auxiliary endpoint blocks. The returned matrices are not
asserted to form one closed Lie superalgebra; use
`verify_souriau_superpoincare_closure` to check the listed relations and the
linear-span closure residual.

In this finite carrier, the RHB Hamiltonian matrix `H` and the auxiliary
nilpotent translation `P[1]` have different supports and grades. This
representation-level distinction does not identify the expectation of `H`
with a Poincare generator, nor prove an operator intertwiner.
"""
function complement_souriau_superpoincare(
    sys::SouriauLieSystem;
    K_rhb::Union{Nothing,NTuple{3,Matrix{ComplexF64}}}=nothing,
)
    @assert length(sys.generators) >= 6 "Expected (H, Jx, Jy, Jz, Np, Nn)"
    H_rhb, Jx_rhb, Jy_rhb, Jz_rhb, Np_rhb, Nn_rhb = sys.generators[1:6]
    n_rhb = size(H_rhb, 1)
    n_tot = 2 + 2 + n_rhb + 2
    frame = Tripotent5Frame(2, 2 + n_rhb, 2)

    σ0 = ComplexF64[1 0; 0 1]
    σ1 = ComplexF64[0 1; 1 0]
    σ2 = ComplexF64[0 -im; im 0]
    σ3 = ComplexF64[1 0; 0 -1]
    sig = (σ0, σ1, σ2, σ3)

    function blk(Xp, Xrhb, Xm)
        M = zeros(ComplexF64, n_tot, n_tot)
        M[1:2, 1:2] .= Xp
        M[5:(4 + n_rhb), 5:(4 + n_rhb)] .= Xrhb
        M[(5 + n_rhb):n_tot, (5 + n_rhb):n_tot] .= Xm
        return M
    end

    Z_rhb = zeros(ComplexF64, n_rhb, n_rhb)
    Z2 = zeros(ComplexF64, 2, 2)
    if K_rhb === nothing
        if n_rhb == 8
            lor = lorentz_sl2c_generators()
            Z4 = zeros(ComplexF64, 4, 4)
            K_rhb_ops = ntuple(k -> [lor.K[k] Z4; Z4 lor.K[k]], 3)
        else
            K_rhb_ops = (Z_rhb, Z_rhb, Z_rhb)
        end
    else
        K_rhb_ops = K_rhb
    end

    J = (
        blk(0.5 .* σ1, Jx_rhb, 0.5 .* σ1),
        blk(0.5 .* σ2, Jy_rhb, 0.5 .* σ2),
        blk(0.5 .* σ3, Jz_rhb, 0.5 .* σ3),
    )
    K = (
        blk((-0.5im) .* σ1, K_rhb_ops[1], (0.5im) .* σ1),
        blk((-0.5im) .* σ2, K_rhb_ops[2], (0.5im) .* σ2),
        blk((-0.5im) .* σ3, K_rhb_ops[3], (0.5im) .* σ3),
    )

    H = blk(Z2, H_rhb, Z2)
    Np = blk(Z2, Np_rhb, Z2)
    Nn = blk(Z2, Nn_rhb, Z2)

    P = ntuple(4) do μ
        M = zeros(ComplexF64, n_tot, n_tot)
        M[1:2, (5 + n_rhb):n_tot] .= sig[μ]
        M
    end

    s2 = sqrt(2.0)
    Q = ntuple(2) do a
        M = zeros(ComplexF64, n_tot, n_tot)
        M[a, 3] = s2
        M
    end
    Qbar = ntuple(2) do b
        M = zeros(ComplexF64, n_tot, n_tot)
        M[3, 4 + n_rhb + b] = s2
        M
    end

    return (; frame, H, J, K, Np, Nn, P, Q, Qbar)
end

"""
    souriau_superpoincare_seed_closure_diagnostic(sp)

Compute the largest normalized graded-commutator residual from the linear
span of the 17 returned matrices. Products use the Ozaki-II kernel. The span
projection uses the repository's iterative Moore–Penrose projector directly
on the tall matrix of vectorized generators, avoiding a normal-equation Gram
matrix. This is a floating-point diagnostic, not an exact rank certificate.
"""
function souriau_superpoincare_seed_closure_diagnostic(sp; tol::Float64=1e-10)
    even_generators = (sp.H, sp.J..., sp.K..., sp.Np, sp.Nn, sp.P...)
    odd_generators = (sp.Q..., sp.Qbar...)
    generators = (even_generators..., odd_generators...)
    is_odd = vcat(fill(false, length(even_generators)), fill(true, length(odd_generators)))
    labels = ("H", "Jx", "Jy", "Jz", "Kx", "Ky", "Kz", "Np", "Nn",
              "P0", "Px", "Py", "Pz", "Q1", "Q2", "Qbar1", "Qbar2")

    basis = hcat((vec(Matrix{ComplexF64}(X)) for X in generators)...)
    basis_mp = moore_penrose_projector_split(basis; tol=tol)

    max_residual = 0.0
    witness = ("", "")
    witness_norm = 0.0
    for i in eachindex(generators), j in i:length(generators)
        A, B = generators[i], generators[j]
        AB = souriau_ozaki_mm(A, B)
        BA = souriau_ozaki_mm(B, A)
        bracket = is_odd[i] && is_odd[j] ? AB + BA : AB - BA
        bracket_vector = reshape(vec(bracket), :, 1)
        coefficients = souriau_ozaki_mm(basis_mp.A_pinv, bracket_vector)
        projected = souriau_ozaki_mm(basis, coefficients)
        residual = norm(bracket_vector - projected) / max(1.0, norm(bracket_vector))
        if residual > max_residual
            max_residual = residual
            witness = (labels[i], labels[j])
            witness_norm = norm(bracket)
        end
    end

    return (; residual=max_residual, witness, witness_norm,
            projector_converged=basis_mp.converged,
            projector_penrose_residual=basis_mp.penrose_residual,
            generator_count=length(generators),
            closed=basis_mp.converged && max_residual <= tol)
end

"""
    souriau_superpoincare_generated_closure(sp; tol=1e-10)

Iteratively adjoin graded brackets that have a nonzero residual outside the
current generator span. This computes a finite-dimensional numerical basis
for the graded matrix algebra generated by the supplied 17-matrix seed. The
result is closed only when the iterative Moore–Penrose projectors converge
and every graded bracket lies in the final span to tolerance `tol`.
"""
function souriau_superpoincare_generated_closure(sp; tol::Float64=1e-10, progress::Bool=false)
    even_generators = (sp.H, sp.J..., sp.K..., sp.Np, sp.Nn, sp.P...)
    odd_generators = (sp.Q..., sp.Qbar...)
    seed = (even_generators..., odd_generators...)
    generators = Matrix{ComplexF64}[Matrix{ComplexF64}(X) for X in seed]
    for X in generators
        nX = norm(X)
        nX > 0.0 && (X ./= nX)
    end
    is_odd = vcat(fill(false, length(even_generators)), fill(true, length(odd_generators)))
    labels = String["H", "Jx", "Jy", "Jz", "Kx", "Ky", "Kz", "Np", "Nn",
                    "P0", "Px", "Py", "Pz", "Q1", "Q2", "Qbar1", "Qbar2"]
    max_generators = size(sp.H, 1)^2
    iterations = 0

    while length(generators) <= max_generators
        iterations += 1
        basis = hcat((vec(X) for X in generators)...)
        basis_mp = moore_penrose_projector_split(basis; tol=tol)
        if !basis_mp.converged
            progress && @info "graded closure projector failed" iteration=iterations basis_size=length(generators) penrose_residual=basis_mp.penrose_residual
            return (; generators, is_odd, labels, generator_count=length(generators),
                    even_count=count(!, is_odd), odd_count=count(identity, is_odd),
                    iterations, closure_residual=Inf, witness=("", ""),
                    projector_converged=false, projector_penrose_residual=basis_mp.penrose_residual,
                    closed=false)
        end

        max_residual = 0.0
        witness = ("", "")
        witness_norm = 0.0
        changed = false
        for i in eachindex(generators)
            for j in i:length(generators)
                A, B = generators[i], generators[j]
                AB = souriau_ozaki_mm(A, B)
                BA = souriau_ozaki_mm(B, A)
                bracket = is_odd[i] && is_odd[j] ? AB + BA : AB - BA
                bracket_vector = reshape(vec(bracket), :, 1)
                coefficients = souriau_ozaki_mm(basis_mp.A_pinv, bracket_vector)
                projected = souriau_ozaki_mm(basis, coefficients)
                residual = norm(bracket_vector - projected) / max(1.0, norm(bracket_vector))
                max_residual = max(max_residual, residual)
                if residual > tol
                    witness = (labels[i], labels[j])
                    witness_norm = norm(bracket)
                    bracket_norm = norm(bracket)
                    push!(generators, Matrix{ComplexF64}(bracket ./ bracket_norm))
                    push!(is_odd, xor(is_odd[i], is_odd[j]))
                    push!(labels, "[" * labels[i] * "," * labels[j] * "]")
                    changed = true
                    break
                end
            end
            changed && break
        end

        if !changed
            progress && @info "graded closure stabilized" iteration=iterations basis_size=length(generators) residual=max_residual
            return (; generators, is_odd, labels, generator_count=length(generators),
                    even_count=count(!, is_odd), odd_count=count(identity, is_odd),
                    iterations, closure_residual=max_residual, witness, witness_norm,
                    projector_converged=true,
                    projector_penrose_residual=basis_mp.penrose_residual,
                    closed=max_residual <= tol)
        end
        progress && @info "graded closure adjoined bracket" iteration=iterations basis_size=length(generators) witness=witness residual=max_residual witness_norm=witness_norm
    end

    return (; generators, is_odd, labels, generator_count=length(generators),
            even_count=count(!, is_odd), odd_count=count(identity, is_odd),
            iterations, closure_residual=Inf, witness=("", ""),
            projector_converged=false, projector_penrose_residual=Inf,
            closed=false)
end

"""
    verify_souriau_superpoincare_closure(sp)
Checks the listed auxiliary Weyl Super-Poincare relations, tests whether the
17-matrix seed itself is closed, and computes the iterated graded-bracket span
generated by that seed. Matrix products use the Ozaki-II kernel and the
vectorized span projectors use the repository's iterative Moore–Penrose
routine. These are floating-point checks for this finite input, not an exact
proof for arbitrary floating-point matrices.
"""
function verify_souriau_superpoincare_closure(sp)
    comm(A, B) = souriau_ozaki_mm(A, B) - souriau_ozaki_mm(B, A)
    acomm(A, B) = souriau_ozaki_mm(A, B) + souriau_ozaki_mm(B, A)
    F, J, K, P, Q, Qb = sp.frame, sp.J, sp.K, sp.P, sp.Q, sp.Qbar

    grade_err = maximum((
        norm(grade_0(F, sp.H) - sp.H),
        norm(grade_0(F, J[1]) - J[1]),
        norm(grade_0(F, K[1]) - K[1]),
        norm(grade_p1(F, Q[1]) - Q[1]),
        norm(grade_p1(F, Qb[2]) - Qb[2]),
        norm(grade_p2(F, P[1]) - P[1]),
        norm(grade_p2(F, P[4]) - P[4]),
    ))

    lorentz_err = maximum(
        max(
            norm(comm(J[i], J[mod1(i + 1, 3)]) - im * J[mod1(i + 2, 3)]),
            norm(comm(J[i], K[mod1(i + 1, 3)]) - im * K[mod1(i + 2, 3)]),
            norm(comm(K[i], K[mod1(i + 1, 3)]) + im * J[mod1(i + 2, 3)]),
        ) for i in 1:3
    )

    jp_err = maximum((
        maximum(norm(comm(J[i], P[1])) for i in 1:3),
        maximum(norm(comm(J[i], P[1 + mod1(i + 1, 3)]) - im * P[1 + mod1(i + 2, 3)]) for i in 1:3),
        maximum(norm(comm(K[i], P[1]) + im * P[1 + i]) for i in 1:3),
        maximum(norm(comm(K[i], P[1 + j]) + (i == j ? im * P[1] : zeros(ComplexF64, size(P[1])))) for i in 1:3, j in 1:3),
    ))

    pp_err = maximum(norm(souriau_ozaki_mm(P[μ], P[ν])) for μ in 1:4, ν in 1:4)

    susy_err = maximum((
        norm(acomm(Q[1], Qb[1]) - (P[1] + P[4])),
        norm(acomm(Q[1], Qb[2]) - (P[2] + im * P[3])),
        norm(acomm(Q[2], Qb[1]) - (P[2] - im * P[3])),
        norm(acomm(Q[2], Qb[2]) - (P[1] - P[4])),
        maximum(norm(acomm(Q[a], Q[b])) for a in 1:2, b in 1:2),
        maximum(norm(acomm(Qb[a], Qb[b])) for a in 1:2, b in 1:2),
        maximum(max(norm(comm(P[μ], Q[a])), norm(comm(P[μ], Qb[a]))) for μ in 1:4, a in 1:2),
    ))

    internal_err = maximum((
        maximum(norm(comm(sp.H, X)) for X in (P..., Q..., Qb..., sp.Np, sp.Nn)),
        maximum(norm(comm(sp.Np, X)) for X in (J..., K..., P..., Q..., Qb...)),
        maximum(norm(comm(sp.Nn, X)) for X in (J..., K..., P..., Q..., Qb...)),
    ))

    seed_span = souriau_superpoincare_seed_closure_diagnostic(sp)
    generated = souriau_superpoincare_generated_closure(sp)
    listed_relations_err = max(grade_err, lorentz_err, jp_err, pp_err, susy_err, internal_err)

    return (; grade_err, lorentz_err, jp_err, pp_err, susy_err, internal_err,
              listed_relations_err,
              seed_span_closure_err=seed_span.residual,
              seed_span_witness=seed_span.witness,
              seed_span_witness_norm=seed_span.witness_norm,
              seed_span_projector_converged=seed_span.projector_converged,
              seed_span_projector_penrose_residual=seed_span.projector_penrose_residual,
              seed_span_closed=seed_span.closed,
              generated_closure_dimension=generated.generator_count,
              generated_closure_even_count=generated.even_count,
              generated_closure_odd_count=generated.odd_count,
              generated_closure_residual=generated.closure_residual,
              generated_closure_projector_converged=generated.projector_converged,
              generated_closure_projector_penrose_residual=generated.projector_penrose_residual,
              generated_closure_closed=generated.closed,
              max_err=max(listed_relations_err, generated.closure_residual))
end

"""
    nuclear_superpoincare_souriau_identification(sys, beta; A, u_four=[1,0,0,0], m_nucleon=938.91875)
Computes the selected rest-frame mass prescription and associated kinematic
four-vector from a finite Souriau Gibbs state:
- `M_inv = A * m_nucleon + ⟨H⟩` is the model's mass prescription,
- `P_four = M_inv * u_four` and `beta_four = β₀ * u_four` are supplied/selected
  kinematics, from which the function computes `β · P`, `W^μ`, and `(P²,W²)`.

This calculation does not identify the RHB operator `H` with the auxiliary
matrix `P[1]`, prove Lorentz covariance of the RHB operators, or establish a
Lie-algebra intertwiner between the two carriers.
"""
function nuclear_superpoincare_souriau_identification(
    sys::SouriauLieSystem,
    beta::AbstractVector{Float64};
    A::Int,
    u_four::AbstractVector{Float64}=[1.0, 0.0, 0.0, 0.0],
    m_nucleon::Float64=938.91875,
)
    sp = complement_souriau_superpoincare(sys)
    st = souriau_gibbs_state(sys, beta)
    Q_nuc = souriau_momentum_map(sys, beta)
    H_expect = Q_nuc[1]
    J_expect = Float64[Q_nuc[2], Q_nuc[3], Q_nuc[4]]
    K_expect = zeros(Float64, 3)
    if size(st.rho, 1) == 8
        lor = lorentz_sl2c_generators()
        Z4 = zeros(ComplexF64, 4, 4)
        for k in 1:3
            Kk = [lor.K[k] Z4; Z4 lor.K[k]]
            K_expect[k] = real(tr(souriau_ozaki_mm(st.rho, Kk)))
        end
    end

    M_inv = A * m_nucleon + H_expect
    P_four = M_inv .* Float64.(u_four)
    beta_four = beta[1] .* Float64.(u_four)
    beta_dot_P = beta_four[1] * P_four[1] - dot(beta_four[2:4], P_four[2:4])
    W_vec = pauli_lubanski_vector(J_expect, K_expect, P_four)
    cas = superpoincare_casimirs(P_four, W_vec)

    return (; sp, M_inv, P_four, beta_four, beta_dot_P,
              J_expect, K_expect, W_vec, casimirs=cas,
              psi=st.psi, legendre_res=souriau_legendre_residual(sys, beta))
end

# ============================================================================
# Block-to-Nambu representation map (Souriau gap #1)
#
# The triaxial RHB solver returns per-parity-block Hamiltonians and Bogoliubov
# data rather than the global h_p, h_n, Delta_2N matrices expected by
# build_souriau_system_from_nambu_rhb. This section builds the representation
# map block-by-block, reusing the solver's own block structure so that the
# assembled carriers have provably compatible dimensions and symmetry.
# ============================================================================

"""
    solver_output_to_nambu_rhb(static_sol, cranked_sol)

Build the block-to-Nambu representation map from converged triaxial RHB solver
output to the global `(h_p, h_n, Delta_2N, J_sp)` expected by
`build_souriau_system_from_nambu_rhb`.

The static solver returns parity-block Hamiltonians `Hp_blks`/`Hn_blks` (one
`d_ib × d_ib` Hermitian matrix per parity block `ib`) in the spatial grid basis,
plus per-block Bogoliubov data (`sp_p`, `sp_n` with `bcs.deltas`) and the block
state structure (`blocks[i].up_states`, `.lo_states`). These are assembled
block-diagonally into the global single-particle Hamiltonians, pairing field, and
angular momentum generators.

Returns a `NamedTuple` `(h_p=h_p, h_n=h_n, Delta_2N=Delta_2N, J_sp=J_sp)` with
compatibility assertions:
  * `h_p`, `h_n` Hermitian, shared block structure, dimension `n_sp × n_sp`
  * `Delta_2N` antisymmetric, dimension `2n_sp × 2n_sp`
  * `J_sp` Hermitian, dimension `n_sp × n_sp`
"""
function solver_output_to_nambu_rhb(static_sol, cranked_sol)
    blocks = static_sol.blocks
    n_blk = length(blocks)
    isempty(blocks) && throw(ArgumentError("static solver output has no parity blocks"))

    Hp_blks = static_sol.Hp_blks
    Hn_blks = static_sol.Hn_blks
    length(Hp_blks) == n_blk ||
        throw(ArgumentError("Hp_blks block count must match number of parity blocks"))
    length(Hn_blks) == n_blk ||
        throw(ArgumentError("Hn_blks block count must match number of parity blocks"))

    dims = Int[size(Hp_blks[ib], 1) for ib in 1:n_blk]
    all(size(Hp_blks[ib], 1) == size(Hp_blks[ib], 2) for ib in 1:n_blk) ||
        throw(ArgumentError("every Hp_blks block must be square"))
    all(size(Hn_blks[ib], 1) == size(Hn_blks[ib], 2) for ib in 1:n_blk) ||
        throw(ArgumentError("every Hn_blks block must be square"))
    all(size(Hn_blks[ib], 1) == dims[ib] for ib in 1:n_blk) ||
        throw(ArgumentError("Hn_blks block dimensions must match Hp_blks"))

    n_sp = sum(dims)
    h_p = zeros(ComplexF64, n_sp, n_sp)
    h_n = zeros(ComplexF64, n_sp, n_sp)

    offset = 1
    for ib in 1:n_blk
        d = dims[ib]
        hp = 0.5 * (ComplexF64.(Hp_blks[ib]) + ComplexF64.(Hp_blks[ib])')
        hn = 0.5 * (ComplexF64.(Hn_blks[ib]) + ComplexF64.(Hn_blks[ib])')
        h_p[offset:offset+d-1, offset:offset+d-1] = hp
        h_n[offset:offset+d-1, offset:offset+d-1] = hn
        offset += d
    end

    # Particle-sector angular momentum generators per parity block
    J_blocks = _souriau_block_angular_momentum_particle(blocks)
    J_sp = ntuple(k -> _souriau_block_diagonal(J_blocks, k, dims), 3)

    # Pairing field: block-diagonal antisymmetric Delta_2N (2n_sp × 2n_sp)
    Delta_2N = _souriau_block_pairing_field(static_sol, blocks, dims)

    return (h_p=h_p, h_n=h_n, Delta_2N=Delta_2N, J_sp=J_sp)
end

"""
    _souriau_block_angular_momentum_particle(blocks)

Build the particle-sector (`is_up == true`) angular momentum operators
`(J_x, J_y, J_z)` for each parity block, as `d_ib × d_ib` Hermitian matrices
in the block's spatial state basis. Follows the same one-body matrix elements as
the repository's `_build_block_j_ops` (spin-flip diagonal terms and spatial
ladder terms), restricted to the particle sector.
"""
function _souriau_block_angular_momentum_particle(blocks::AbstractVector)
    n_blk = length(blocks)
    J_blocks = Vector{NTuple{3, Matrix{ComplexF64}}}(undef, n_blk)
    for ib in 1:n_blk
        blk = blocks[ib]
        nu = blk.nu; nl = blk.nl; d = nu + nl
        # Particle-sector states (is_up = true), indices 1:d
        states = Vector{NamedTuple{(:nx,:ny,:nz,:spin,:ph),
                                  Tuple{Int,Int,Int,Int,Float64}}}(undef, d)
        for i in 1:nu
            s = blk.up_states[i]
            states[i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=s.spin, ph=1.0)
        end
        for i in 1:nl
            s = blk.lo_states[i]
            states[nu + i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=s.spin, ph=1.0)
        end
        Jx = zeros(ComplexF64, d, d)
        Jy = zeros(ComplexF64, d, d)
        Jz = zeros(ComplexF64, d, d)
        for j in 1:d
            b = states[j]
            for i in 1:d
                a = states[i]
                p = a.ph * b.ph  # = 1.0 for particle sector
                if a.nx == b.nx && a.ny == b.ny && a.nz == b.nz
                    if a.spin != b.spin
                        Jx[i, j] += p * 0.5
                        Jy[i, j] += p * 0.5 * (a.spin == 1 ? -1.0im : 1.0im)
                    else
                        Jz[i, j] += p * 0.5 * Float64(a.spin)
                    end
                end
                if a.spin == b.spin
                    if a.nx == b.nx
                        if a.ny == b.ny + 1 && a.nz == b.nz - 1
                            Jx[i, j] += p * (-1.0im * sqrt(Float64((b.ny + 1) * b.nz)))
                        elseif a.ny == b.ny - 1 && a.nz == b.nz + 1
                            Jx[i, j] += p * (1.0im * sqrt(Float64(b.ny * (b.nz + 1))))
                        end
                    end
                    if a.ny == b.ny
                        if a.nz == b.nz + 1 && a.nx == b.nx - 1
                            Jy[i, j] += p * (-1.0im * sqrt(Float64((b.nz + 1) * b.nx)))
                        elseif a.nz == b.nz - 1 && a.nx == b.nx + 1
                            Jy[i, j] += p * (1.0im * sqrt(Float64(b.nz * (b.nx + 1))))
                        end
                    end
                    if a.nz == b.nz
                        if a.nx == b.nx + 1 && a.ny == b.ny - 1
                            Jz[i, j] += p * (-1.0im * sqrt(Float64((b.nx + 1) * b.ny)))
                        elseif a.nx == b.nx - 1 && a.ny == b.ny + 1
                            Jz[i, j] += p * (1.0im * sqrt(Float64(b.nx * (b.ny + 1))))
                        end
                    end
                end
            end
        end
        Jx = 0.5 * (Jx + Jx'); Jy = 0.5 * (Jy + Jy'); Jz = 0.5 * (Jz + Jz')
        J_blocks[ib] = (Jx, Jy, Jz)
    end
    return J_blocks
end

"""
    _souriau_block_diagonal(J_blocks, k, dims)

Assemble the `k`-th angular momentum generator (k=1:Jx, 2:Jy, 3:Jz)
block-diagonally over parity blocks into an `n_sp × n_sp` Hermitian matrix.
"""
function _souriau_block_diagonal(J_blocks::AbstractVector, k::Int,
                                 dims::AbstractVector{Int})
    n_sp = sum(dims)
    J = zeros(ComplexF64, n_sp, n_sp)
    offset = 1
    for ib in 1:length(J_blocks)
        d = dims[ib]
        J[offset:offset+d-1, offset:offset+d-1] = J_blocks[ib][k]
        offset += d
    end
    return 0.5 * (J + J')
end

"""
    _souriau_block_pairing_field(static_sol, blocks, dims)

Build the block-diagonal antisymmetric pairing field `Delta_2N` (`2n_sp × 2n_sp`)
from the Bogoliubov pairing gaps. The space is ordered as `[proton; neutron]`
(each `n_sp` dimensional), and `Delta_2N = [Delta_p 0; 0 Delta_n]` with each
species' pairing block-diagonal over parity blocks.

Pairing magnitudes are taken from `sp_p.bcs.deltas` / `sp_n.bcs.deltas` when
available, falling back to the scalar `delta_p` / `delta_n` from the solver
output. Within each block, adjacent states `(2k-1, 2k)` are treated as
time-reversed pairing partners; `Delta[2k-1, 2k] = +delta[k]`,
`Delta[2k, 2k-1] = -delta[k]`, enforcing antisymmetry by construction.
"""
function _souriau_block_pairing_field(static_sol, blocks::AbstractVector,
                                      dims::AbstractVector{Int})
    n_blk = length(blocks)
    n_sp = sum(dims)
    Delta_2N = zeros(ComplexF64, 2 * n_sp, 2 * n_sp)

    delta_p_blocks = _souriau_extract_block_deltas(static_sol.sp_p, blocks,
                                                   n_blk, :p, static_sol)
    delta_n_blocks = _souriau_extract_block_deltas(static_sol.sp_n, blocks,
                                                   n_blk, :n, static_sol)

    offset = 1
    for ib in 1:n_blk
        d = dims[ib]
        # Proton pairing sub-block (indices offset:offset+d-1 in proton subspace)
        dp = delta_p_blocks[ib]
        for k in 1:div(d, 2)
            i = offset + 2k - 2; j = offset + 2k - 1
            val = k <= length(dp) ? Float64(dp[k]) : 0.0
            Delta_2N[i, j] = val
            Delta_2N[j, i] = -val
        end
        # Neutron pairing sub-block (shifted by n_sp)
        dn = delta_n_blocks[ib]
        base = n_sp + offset
        for k in 1:div(d, 2)
            i = base + 2k - 2; j = base + 2k - 1
            val = k <= length(dn) ? Float64(dn[k]) : 0.0
            Delta_2N[i, j] = val
            Delta_2N[j, i] = -val
        end
        offset += d
    end
    return 0.5 * (Delta_2N - Delta_2N')  # enforce antisymmetry
end

"""
    _souriau_extract_block_deltas(sp_sol, blocks, n_blk, species, static_sol)

Extract per-block pairing gap vectors from the Bogoliubov solution. Tries
`sp_sol.bcs.deltas` (per-state gaps in the quasiparticle basis) restricted to
the block's positive-energy range; falls back to the scalar `delta_p`/`delta_n`
from the static solver output replicated across the block dimension.
"""
function _souriau_extract_block_deltas(sp_sol, blocks::AbstractVector, n_blk::Int,
                                       species::Symbol, static_sol)
    deltas = Vector{Vector{Float64}}(undef, n_blk)
    scalar_gap = species == :p ? Float64(static_sol.delta_p) :
                              Float64(static_sol.delta_n)
    for ib in 1:n_blk
        d = blocks[ib].nu + blocks[ib].nl
        try
            bcs = getfield(sp_sol, :bcs)
            ds = Float64.(getfield(bcs, :deltas))
            er = getfield(sp_sol, :blk_ranges)[ib]
            deltas[ib] = ds[er]
        catch
            deltas[ib] = fill(scalar_gap, d)
        end
    end
    return deltas
end

"""
    verify_souriau_nambu_representation(data; tol=1e-10)

Check the block-to-Nambu representation map output for internal consistency:
Hermiticity of `h_p`, `h_n`, `J_sp`; antisymmetry of `Delta_2N`; matching
dimensions across all carriers. Returns a `NamedTuple` of residuals.
"""
function verify_souriau_nambu_representation(data::NamedTuple;
                                             tol::Real=1e-10)
    h_p = data.h_p; h_n = data.h_n; Delta_2N = data.Delta_2N; J_sp = data.J_sp
    n_sp = size(h_p, 1)
    size(h_n) == (n_sp, n_sp) ||
        throw(ArgumentError("h_p and h_n must have the same dimension"))
    size(Delta_2N) == (2 * n_sp, 2 * n_sp) ||
        throw(ArgumentError("Delta_2N must be 2n_sp × 2n_sp"))
    length(J_sp) == 3 ||
        throw(ArgumentError("J_sp must contain three generators"))
    all(size(J_sp[k]) == (n_sp, n_sp) for k in 1:3) ||
        throw(ArgumentError("each J_sp generator must be n_sp × n_sp"))

    res_hp = norm(h_p - h_p')
    res_hn = norm(h_n - h_n')
    res_d2 = norm(Delta_2N + Delta_2N')  # antisymmetry: Delta + Delta' = 0
    res_js = maximum(norm(J_sp[k] - J_sp[k]') for k in 1:3)

    return (hermitian_hp=res_hp, hermitian_hn=res_hn,
            antisymmetric_delta=res_d2, hermitian_js=res_js,
            n_sp=n_sp, n_blk=length(data.h_p),
            all_ok=(res_hp < tol && res_hn < tol && res_d2 < tol && res_js < tol))
end

# ============================================================================
# Honest Parity-Block RHB-to-Nambu-to-Tripotent Representation Map
# ============================================================================

function _souriau_block_j_ops_doubled(blk)
    nu, nl = blk.nu, blk.nl
    d = nu + nl
    J_x = zeros(ComplexF64, 2d, 2d)
    J_y = zeros(ComplexF64, 2d, 2d)
    J_z = zeros(ComplexF64, 2d, 2d)
    all_states = Vector{NamedTuple{(:nx,:ny,:nz,:spin,:ph,:is_up), Tuple{Int,Int,Int,Int,Float64,Bool}}}(undef, 2d)
    for (i, s) in enumerate(blk.up_states)
        all_states[i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=s.spin, ph=1.0, is_up=true)
        all_states[d + i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=-s.spin, ph=-Float64(s.spin), is_up=true)
    end
    for (i, s) in enumerate(blk.lo_states)
        all_states[nu + i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=s.spin, ph=1.0, is_up=false)
        all_states[d + nu + i] = (nx=s.nx, ny=s.ny, nz=s.nz, spin=-s.spin, ph=-Float64(s.spin), is_up=false)
    end
    @inbounds for j in 1:2d
        b = all_states[j]
        for i in 1:2d
            a = all_states[i]
            a.is_up == b.is_up || continue
            p = a.ph * b.ph
            if a.nx == b.nx && a.ny == b.ny && a.nz == b.nz
                if a.spin != b.spin
                    J_x[i, j] += p * 0.5
                    J_y[i, j] += p * 0.5 * (a.spin == 1 ? -1.0im : 1.0im)
                else
                    J_z[i, j] += p * 0.5 * Float64(a.spin)
                end
            end
            if a.spin == b.spin
                if a.nx == b.nx
                    if a.ny == b.ny + 1 && a.nz == b.nz - 1
                        J_x[i, j] += p * (-1.0im * sqrt(Float64((b.ny + 1) * b.nz)))
                    elseif a.ny == b.ny - 1 && a.nz == b.nz + 1
                        J_x[i, j] += p * (1.0im * sqrt(Float64(b.ny * (b.nz + 1))))
                    end
                end
                if a.ny == b.ny
                    if a.nz == b.nz + 1 && a.nx == b.nx - 1
                        J_y[i, j] += p * (-1.0im * sqrt(Float64((b.nz + 1) * b.nx)))
                    elseif a.nz == b.nz - 1 && a.nx == b.nx + 1
                        J_y[i, j] += p * (1.0im * sqrt(Float64(b.nz * (b.nx + 1))))
                    end
                end
                if a.nz == b.nz
                    if a.nx == b.nx + 1 && a.ny == b.ny - 1
                        J_z[i, j] += p * (-1.0im * sqrt(Float64((b.nx + 1) * b.ny)))
                    elseif a.nx == b.nx - 1 && a.ny == b.ny + 1
                        J_z[i, j] += p * (1.0im * sqrt(Float64(b.nx * (b.ny + 1))))
                    end
                end
            end
        end
    end
    return (0.5 .* (J_x .+ J_x'), 0.5 .* (J_y .+ J_y'), 0.5 .* (J_z .+ J_z'))
end

function _project_block_j_with_vpos(J_full::NTuple{3,<:AbstractMatrix}, Vpos::AbstractMatrix, n_pos::Int)
    d = size(Vpos, 1)
    size(J_full[1], 1) == 2 * d ||
        throw(DimensionMismatch("Grid J_blk dimension $(size(J_full[1], 1)) != 2*size(Vpos, 1)=$(2*d)"))
    U2 = zeros(ComplexF64, 2 * d, 2 * n_pos)
    U2[1:d, 1:n_pos] .= ComplexF64.(Vpos)
    U2[(d + 1):(2 * d), (n_pos + 1):(2 * n_pos)] .= conj.(ComplexF64.(Vpos))
    return ntuple(k -> 0.5 .* (U2' * ComplexF64.(J_full[k]) * U2 .+ (U2' * ComplexF64.(J_full[k]) * U2)'), 3)
end

function _extract_species_rhb_blocks(blocks, sp)
    n_blk = length(blocks)
    h0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
    D0_blk = Vector{Matrix{ComplexF64}}(undef, n_blk)
    Js_blk = Vector{NTuple{3,Matrix{ComplexF64}}}(undef, n_blk)
    bcs = sp.bcs
    for (ib, blk) in enumerate(blocks)
        Vpos = sp.V_pos_list[ib]
        er = sp.blk_ranges[ib]
        n_pos = length(er)
        e_b = Float64.(bcs.e_eff[er] .- bcs.lambda)
        d_b = Float64.(bcs.deltas[er])
        D0 = zeros(ComplexF64, 2 * n_pos, 2 * n_pos)
        block_idx = hasproperty(bcs, :block_idx) ? bcs.block_idx : nothing
        for k in 1:n_pos
            is_blk_k = (block_idx !== nothing && er[k] == block_idx)
            dk = is_blk_k ? 0.0 : d_b[k]
            D0[k, n_pos + k] = -dk
            D0[n_pos + k, k] = dk
        end
        h0_blk[ib] = Matrix{ComplexF64}(Diagonal(vcat(e_b, e_b)))
        D0_blk[ib] = 0.5 .* (D0 .- transpose(D0))
        J_doubled = _souriau_block_j_ops_doubled(blk)
        Js_blk[ib] = _project_block_j_with_vpos(J_doubled, Vpos, n_pos)
    end
    return h0_blk, D0_blk, Js_blk, sp.V_pos_list, sp.blk_ranges
end

"""
    embed_triaxial_rhb_blocks_to_nambu_tripotent(
        h0_p_blks, h0_n_blks, D0_p_blks, D0_n_blks, Js_p_blks, Js_n_blks;
        V_pos_p=nothing, V_pos_n=nothing, blk_ranges_p=nothing, blk_ranges_n=nothing,
        Z=0, N=0, dense=false
    )
    embed_triaxial_rhb_blocks_to_nambu_tripotent(static_sol; dense=false)

Constructs an explicit parity-block direct-sum and pairing embedding from
`TriaxialNL3RHB`'s `(h0_blk, D0_blk, Js_blk)` and state-basis data `(V_pos_list, blk_ranges)`
into the Nambu carrier `[h_2N Δ; -conj(Δ) -conj(h_2N)]` (as a `ParityBlockOperator`
without forced dense `Matrix{ComplexF64}` coercion unless `dense=true`), and maps the
Nambu carrier into the `grade_0` middle block of `Tripotent5Frame(2, 2 + n_rhb, 2)`.

Separates exact algebraic identities (particle-hole symmetry `Σ conj(X) Σ = -X`,
antisymmetry `Δ^T = -Δ`, Krein compatibility, `grade_0` containment, and `H ∈ g_0`
with `grade_p2(H) = 0 ≠ P_0 ∈ g_{+2}`) from floating-point projection residuals
(`so3_bracket_err`), and makes zero unproved RHB-to-Poincaré intertwiner claims.
"""
function embed_triaxial_rhb_blocks_to_nambu_tripotent(
    h0_p_blks::AbstractVector{<:AbstractMatrix},
    h0_n_blks::AbstractVector{<:AbstractMatrix},
    D0_p_blks::AbstractVector{<:AbstractMatrix},
    D0_n_blks::AbstractVector{<:AbstractMatrix},
    Js_p_blks::AbstractVector,
    Js_n_blks::AbstractVector;
    V_pos_p=nothing,
    V_pos_n=nothing,
    blk_ranges_p=nothing,
    blk_ranges_n=nothing,
    Z::Int=0,
    N::Int=0,
    dense::Bool=false,
)
    n_blk = length(h0_p_blks)
    n_blk >= 1 || throw(ArgumentError("Expected at least one parity block"))
    length(h0_n_blks) == n_blk && length(D0_p_blks) == n_blk && length(D0_n_blks) == n_blk &&
        length(Js_p_blks) == n_blk && length(Js_n_blks) == n_blk ||
        throw(DimensionMismatch("All block arrays must have identical parity-block count $n_blk"))

    h2N_blocks = Matrix{ComplexF64}[]
    Del2N_blocks = Matrix{ComplexF64}[]
    H_blocks = Matrix{ComplexF64}[]
    Jx_blocks = Matrix{ComplexF64}[]
    Jy_blocks = Matrix{ComplexF64}[]
    Jz_blocks = Matrix{ComplexF64}[]
    Np_blocks = Matrix{ComplexF64}[]
    Nn_blocks = Matrix{ComplexF64}[]
    Sigma_blocks = Matrix{ComplexF64}[]
    K_krein_blocks = Matrix{ComplexF64}[]
    h_nambu_diag_blocks = Matrix{ComplexF64}[]

    for ib in 1:n_blk
        hp = 0.5 .* (ComplexF64.(h0_p_blks[ib]) .+ ComplexF64.(h0_p_blks[ib])')
        hn = 0.5 .* (ComplexF64.(h0_n_blks[ib]) .+ ComplexF64.(h0_n_blks[ib])')
        dp = size(hp, 1)
        dn = size(hn, 1)
        size(hp, 2) == dp && size(hn, 2) == dn ||
            throw(DimensionMismatch("Parity block $ib single-particle Hamiltonians must be square"))

        Dp_raw = ComplexF64.(D0_p_blks[ib])
        Dn_raw = ComplexF64.(D0_n_blks[ib])
        size(Dp_raw) == (dp, dp) && size(Dn_raw) == (dn, dn) ||
            throw(DimensionMismatch("Parity block $ib pairing dimensions must match (dp=$dp, dn=$dn)"))
        Dp = 0.5 .* (Dp_raw .- transpose(Dp_raw))
        Dn = 0.5 .* (Dn_raw .- transpose(Dn_raw))

        Jp_tuple = Js_p_blks[ib]
        if size(Jp_tuple[1], 1) != dp
            V_pos_p === nothing && throw(DimensionMismatch("Js_p_blks[$ib] size mismatch without V_pos_p"))
            np_pos = blk_ranges_p === nothing ? size(V_pos_p[ib], 2) : length(blk_ranges_p[ib])
            Jp_tuple = _project_block_j_with_vpos(Jp_tuple, V_pos_p[ib], np_pos)
        end
        Jn_tuple = Js_n_blks[ib]
        if size(Jn_tuple[1], 1) != dn
            V_pos_n === nothing && throw(DimensionMismatch("Js_n_blks[$ib] size mismatch without V_pos_n"))
            nn_pos = blk_ranges_n === nothing ? size(V_pos_n[ib], 2) : length(blk_ranges_n[ib])
            Jn_tuple = _project_block_j_with_vpos(Jn_tuple, V_pos_n[ib], nn_pos)
        end

        Zpn = zeros(ComplexF64, dp, dn)
        Znp = zeros(ComplexF64, dn, dp)
        d2N = dp + dn
        Z2N = zeros(ComplexF64, d2N, d2N)
        I2N = Matrix{ComplexF64}(I, d2N, d2N)

        h2N_ib = [hp Zpn; Znp hn]
        h2N_ib = 0.5 .* (h2N_ib .+ h2N_ib')
        Del2N_ib = [Dp Zpn; Znp Dn]
        Del2N_ib = 0.5 .* (Del2N_ib .- transpose(Del2N_ib))

        H_ib = [h2N_ib Del2N_ib; -conj.(Del2N_ib) -conj.(h2N_ib)]
        H_ib = 0.5 .* (H_ib .+ H_ib')
        H_diag_ib = [h2N_ib Z2N; Z2N -conj.(h2N_ib)]

        function lift_2N(Op_p, Op_n)
            Op2N = [0.5 .* (ComplexF64.(Op_p) .+ ComplexF64.(Op_p)') Zpn;
                    Znp 0.5 .* (ComplexF64.(Op_n) .+ ComplexF64.(Op_n)')]
            return [Op2N Z2N; Z2N -conj.(Op2N)]
        end

        Jx_ib = lift_2N(Jp_tuple[1], Jn_tuple[1])
        Jy_ib = lift_2N(Jp_tuple[2], Jn_tuple[2])
        Jz_ib = lift_2N(Jp_tuple[3], Jn_tuple[3])

        Ip = Matrix{ComplexF64}(I, dp, dp)
        In = Matrix{ComplexF64}(I, dn, dn)
        Np_2N = [Ip Zpn; Znp zeros(ComplexF64, dn, dn)]
        Nn_2N = [zeros(ComplexF64, dp, dp) Zpn; Znp In]
        Np_ib = [Np_2N Z2N; Z2N -Np_2N]
        Nn_ib = [Nn_2N Z2N; Z2N -Nn_2N]

        Sigma_ib = [Z2N I2N; I2N Z2N]
        K_ib = [I2N Z2N; Z2N -I2N]

        push!(h2N_blocks, h2N_ib)
        push!(Del2N_blocks, Del2N_ib)
        push!(H_blocks, H_ib)
        push!(Jx_blocks, Jx_ib)
        push!(Jy_blocks, Jy_ib)
        push!(Jz_blocks, Jz_ib)
        push!(Np_blocks, Np_ib)
        push!(Nn_blocks, Nn_ib)
        push!(Sigma_blocks, Sigma_ib)
        push!(K_krein_blocks, K_ib)
        push!(h_nambu_diag_blocks, H_diag_ib)
    end

    to_op(blks) = dense ? Matrix{ComplexF64}(ParityBlockOperator(blks)) : ParityBlockOperator(blks)
    h_2N = to_op(h2N_blocks)
    Delta_2N = to_op(Del2N_blocks)
    H_nambu = to_op(H_blocks)
    Jx_nambu = to_op(Jx_blocks)
    Jy_nambu = to_op(Jy_blocks)
    Jz_nambu = to_op(Jz_blocks)
    Np_nambu = to_op(Np_blocks)
    Nn_nambu = to_op(Nn_blocks)
    Sigma_nambu = to_op(Sigma_blocks)
    K_krein_nambu = to_op(K_krein_blocks)
    H_diag_nambu = to_op(h_nambu_diag_blocks)

    n_rhb = size(H_nambu, 1)
    n_tot = 6 + n_rhb
    frame_dims = (n_plus=2, n_zero=2 + n_rhb, n_minus=2)
    frame = (n_tot <= 512 || dense) ? Tripotent5Frame(2, 2 + n_rhb, 2) : nothing

    function embed_trip(blks)
        if dense
            M = zeros(ComplexF64, n_tot, n_tot)
            P_op = ParityBlockOperator(blks)
            M[5:(4 + n_rhb), 5:(4 + n_rhb)] .= Matrix{ComplexF64}(P_op)
            return M
        else
            Z2 = zeros(ComplexF64, 2, 2)
            return ParityBlockOperator(vcat(Matrix{ComplexF64}[copy(Z2), copy(Z2)], blks, Matrix{ComplexF64}[copy(Z2)]))
        end
    end

    H_trip = embed_trip(H_blocks)
    Jx_trip = embed_trip(Jx_blocks)
    Jy_trip = embed_trip(Jy_blocks)
    Jz_trip = embed_trip(Jz_blocks)
    Np_trip = embed_trip(Np_blocks)
    Nn_trip = embed_trip(Nn_blocks)

    nambu_gens = (H_nambu, Jx_nambu, Jy_nambu, Jz_nambu, Np_nambu, Nn_nambu)
    trip_gens = (H_trip, Jx_trip, Jy_trip, Jz_trip, Np_trip, Nn_trip)

    ph_symmetry_err = maximum(
        norm(_op_mul(_op_mul(Sigma_nambu, conj(X)), Sigma_nambu) + X) for X in nambu_gens
    )
    antisymmetry_delta_err = norm(Delta_2N + transpose(Delta_2N))
    hermiticity_err = maximum(norm(X - X') for X in nambu_gens)
    krein_comm_err_conserved = maximum(
        norm(_op_mul(K_krein_nambu, X) - _op_mul(X, K_krein_nambu))
        for X in (Jx_nambu, Jy_nambu, Jz_nambu, Np_nambu, Nn_nambu)
    )
    krein_pairing_split_err = norm(
        0.5 * (H_nambu + _op_mul(_op_mul(K_krein_nambu, H_nambu), K_krein_nambu)) - H_diag_nambu
    )

    c_xy = _op_mul(Jx_nambu, Jy_nambu) - _op_mul(Jy_nambu, Jx_nambu) - (1.0im) * Jz_nambu
    c_yz = _op_mul(Jy_nambu, Jz_nambu) - _op_mul(Jz_nambu, Jy_nambu) - (1.0im) * Jx_nambu
    c_zx = _op_mul(Jz_nambu, Jx_nambu) - _op_mul(Jx_nambu, Jz_nambu) - (1.0im) * Jy_nambu
    so3_bracket_err = max(
        norm(c_xy) / max(1.0, norm(Jz_nambu)),
        norm(c_yz) / max(1.0, norm(Jx_nambu)),
        norm(c_zx) / max(1.0, norm(Jy_nambu)),
    )

    # Auxiliary Weyl sl(2, C) bracket residual on endpoint blocks (1:2 and (5+n_rhb):n_tot)
    lor = lorentz_sl2c_generators()
    σ1 = ComplexF64[0 1; 1 0]; σ2 = ComplexF64[0 -im; im 0]; σ3 = ComplexF64[1 0; 0 -1]
    J_weyl = (0.5 .* σ1, 0.5 .* σ2, 0.5 .* σ3)
    K_weyl = ((-0.5im) .* σ1, (-0.5im) .* σ2, (-0.5im) .* σ3)
    sl2c_weyl_bracket_err = maximum(
        max(
            norm((J_weyl[i] * J_weyl[mod1(i + 1, 3)] - J_weyl[mod1(i + 1, 3)] * J_weyl[i]) - 1.0im * J_weyl[mod1(i + 2, 3)]),
            norm((J_weyl[i] * K_weyl[mod1(i + 1, 3)] - K_weyl[mod1(i + 1, 3)] * J_weyl[i]) - 1.0im * K_weyl[mod1(i + 2, 3)]),
            norm((K_weyl[i] * K_weyl[mod1(i + 1, 3)] - K_weyl[mod1(i + 1, 3)] * K_weyl[i]) + 1.0im * J_weyl[mod1(i + 2, 3)]),
        ) for i in 1:3
    )

    if frame !== nothing
        grade0_containment_err = maximum(
            norm(grade_0(frame, Matrix{ComplexF64}(X)) - Matrix{ComplexF64}(X)) for X in trip_gens
        )
        grade_p2_zero_err = norm(grade_p2(frame, Matrix{ComplexF64}(H_trip)))
    else
        # Structural check for ParityBlockOperator: first 2 blocks (indices 1:4) and last block (end-1:end) are zero
        grade0_containment_err = maximum(
            max(norm(X.blocks[1]), norm(X.blocks[2]), norm(X.blocks[end])) for X in trip_gens
        )
        grade_p2_zero_err = max(norm(H_trip.blocks[1]), norm(H_trip.blocks[end]))
    end

    c0 = [0.0, 0.0, 0.0, 0.0, Float64(Z), Float64(N)]
    nambu_sys = SouriauLieSystem(
        [H_nambu, Jx_nambu, Jy_nambu, Jz_nambu, Np_nambu, Nn_nambu],
        ["H", "Jx", "Jy", "Jz", "Np", "Nn"];
        central_shift=c0,
    )
    tripotent_sys = SouriauLieSystem(
        [H_trip, Jx_trip, Jy_trip, Jz_trip, Np_trip, Nn_trip],
        ["H", "Jx", "Jy", "Jz", "Np", "Nn"];
        central_shift=c0,
    )

    return (;
        h_2N,
        Delta_2N,
        H_nambu,
        J_nambu=(Jx_nambu, Jy_nambu, Jz_nambu),
        Np_nambu,
        Nn_nambu,
        Sigma_nambu,
        K_krein_nambu,
        H_trip,
        J_trip=(Jx_trip, Jy_trip, Jz_trip),
        Np_trip,
        Nn_trip,
        frame,
        frame_dims,
        n_rhb,
        n_tot,
        nambu_sys,
        tripotent_sys,
        # Honest diagnostics (exact algebraic identities vs floating-point residuals)
        ph_symmetry_err,
        antisymmetry_delta_err,
        hermiticity_err,
        krein_comm_err_conserved,
        krein_pairing_split_err,
        so3_bracket_err,
        sl2c_weyl_bracket_err,
        grade0_containment_err,
        grade_p2_zero_err,
        H_in_grade0=(grade0_containment_err < 1e-12 && grade_p2_zero_err < 1e-12),
        H_is_P0_g2=false,
        intertwiner_claimed=false,
        algebraic_ok=(ph_symmetry_err < 1e-12 && antisymmetry_delta_err < 1e-12 &&
                      hermiticity_err < 1e-12 && krein_comm_err_conserved < 1e-12 &&
                      krein_pairing_split_err < 1e-12 && grade0_containment_err < 1e-12 &&
                      grade_p2_zero_err < 1e-12),
    )
end

function embed_triaxial_rhb_blocks_to_nambu_tripotent(
    h0_blk::AbstractVector{<:AbstractMatrix},
    D0_blk::AbstractVector{<:AbstractMatrix},
    Js_blk::AbstractVector;
    V_pos_list=nothing,
    blk_ranges=nothing,
    Z::Int=0,
    N::Int=0,
    dense::Bool=false,
)
    return embed_triaxial_rhb_blocks_to_nambu_tripotent(
        h0_blk, h0_blk, D0_blk, D0_blk, Js_blk, Js_blk;
        V_pos_p=V_pos_list, V_pos_n=V_pos_list,
        blk_ranges_p=blk_ranges, blk_ranges_n=blk_ranges,
        Z=Z, N=N, dense=dense,
    )
end

function embed_triaxial_rhb_blocks_to_nambu_tripotent(sol; dense::Bool=false)
    if hasproperty(sol, :h0_blk) && hasproperty(sol, :D0_blk) && hasproperty(sol, :Js_blk)
        V_pos = hasproperty(sol, :V_pos_list) ? sol.V_pos_list : nothing
        br = hasproperty(sol, :blk_ranges) ? sol.blk_ranges : nothing
        Z = hasproperty(sol, :Z) ? Int(sol.Z) : 0
        N = hasproperty(sol, :N) ? Int(sol.N) : 0
        return embed_triaxial_rhb_blocks_to_nambu_tripotent(
            sol.h0_blk, sol.D0_blk, sol.Js_blk;
            V_pos_list=V_pos, blk_ranges=br, Z=Z, N=N, dense=dense,
        )
    end
    hasproperty(sol, :blocks) && hasproperty(sol, :sp_p) && hasproperty(sol, :sp_n) ||
        throw(ArgumentError("Expected TriaxialNL3RHB solution with (blocks, sp_p, sp_n) or (h0_blk, D0_blk, Js_blk)"))
    hp_blks, Dp_blks, Jp_blks, Vp, brp = _extract_species_rhb_blocks(sol.blocks, sol.sp_p)
    hn_blks, Dn_blks, Jn_blks, Vn, brn = _extract_species_rhb_blocks(sol.blocks, sol.sp_n)
    Z_val = hasproperty(sol, :int_rp) ? round(Int, sol.int_rp) : 0
    N_val = hasproperty(sol, :int_rn) ? round(Int, sol.int_rn) : 0
    return embed_triaxial_rhb_blocks_to_nambu_tripotent(
        hp_blks, hn_blks, Dp_blks, Dn_blks, Jp_blks, Jn_blks;
        V_pos_p=Vp, V_pos_n=Vn, blk_ranges_p=brp, blk_ranges_n=brn,
        Z=Z_val, N=N_val, dense=dense,
    )
end

"""
    build_souriau_system_from_triaxial_rhb(args...; Z=nothing, N=nothing, on_tripotent=false, dense=false)

Builds a `SouriauLieSystem` directly from `TriaxialNL3RHB` parity-block data
(either a converged `TriaxialNL3RHB` output or explicit `(h0_blk, D0_blk, Js_blk)`
block arrays) via `embed_triaxial_rhb_blocks_to_nambu_tripotent`.
By default uses `ParityBlockOperator` without dense `Matrix{ComplexF64}` coercion.
"""
function build_souriau_system_from_triaxial_rhb(
    h0_p_blks::AbstractVector{<:AbstractMatrix},
    h0_n_blks::AbstractVector{<:AbstractMatrix},
    D0_p_blks::AbstractVector{<:AbstractMatrix},
    D0_n_blks::AbstractVector{<:AbstractMatrix},
    Js_p_blks::AbstractVector,
    Js_n_blks::AbstractVector;
    V_pos_p=nothing,
    V_pos_n=nothing,
    blk_ranges_p=nothing,
    blk_ranges_n=nothing,
    Z::Int=0,
    N::Int=0,
    on_tripotent::Bool=false,
    dense::Bool=false,
)
    emb = embed_triaxial_rhb_blocks_to_nambu_tripotent(
        h0_p_blks, h0_n_blks, D0_p_blks, D0_n_blks, Js_p_blks, Js_n_blks;
        V_pos_p=V_pos_p, V_pos_n=V_pos_n,
        blk_ranges_p=blk_ranges_p, blk_ranges_n=blk_ranges_n,
        Z=Z, N=N, dense=dense,
    )
    return on_tripotent ? emb.tripotent_sys : emb.nambu_sys
end

function build_souriau_system_from_triaxial_rhb(
    h0_blk::AbstractVector{<:AbstractMatrix},
    D0_blk::AbstractVector{<:AbstractMatrix},
    Js_blk::AbstractVector;
    V_pos_list=nothing,
    blk_ranges=nothing,
    Z::Int=0,
    N::Int=0,
    on_tripotent::Bool=false,
    dense::Bool=false,
)
    emb = embed_triaxial_rhb_blocks_to_nambu_tripotent(
        h0_blk, D0_blk, Js_blk;
        V_pos_list=V_pos_list, blk_ranges=blk_ranges,
        Z=Z, N=N, dense=dense,
    )
    return on_tripotent ? emb.tripotent_sys : emb.nambu_sys
end

function build_souriau_system_from_triaxial_rhb(
    sol;
    Z::Union{Nothing,Int}=nothing,
    N::Union{Nothing,Int}=nothing,
    on_tripotent::Bool=false,
    dense::Bool=false,
)
    emb = embed_triaxial_rhb_blocks_to_nambu_tripotent(sol; dense=dense)
    sys = on_tripotent ? emb.tripotent_sys : emb.nambu_sys
    if Z !== nothing || N !== nothing
        c0 = copy(sys.central_shift)
        Z !== nothing && (c0[5] = Float64(Z))
        N !== nothing && (c0[6] = Float64(N))
        return SouriauLieSystem(sys.generators, sys.labels; central_shift=c0)
    end
    return sys
end

# ============================================================================
# Modular Hamiltonian / modular surprisal — gradient flow generator
#
# The modular Hamiltonian H_mod(β) = -log ρ(β) = K(β) − Ψ(β) I is the
# de Rham cohomology generator of the thermal state's surprisal 1-form.
# Its gradient flow on the super-Grassmannian (Felix Klein geometry:
# homogeneous space of the Super-Poincaré group acting by conjugation)
# is driven by dS_modular = −Tr(dρ log ρ), raised by the inverse
# Fisher–BKM metric. Matches the modular surprisal / Tomita–Takesaki
# structure in InfoGeometry.Modular and the Souriau–Gibbs equilibrium
# as the fixed point of the metriplectic flow.
# ============================================================================

"""
    souriau_modular_hamiltonian(sys, beta)
Returns the shifted modular operator `H_mod(β) = K(β) − Ψ(β) I` and the exact
logarithmic surprisal `K_log(β) = -ln ρ(β) = K(β) + Ψ(β) I` (satisfying
`exp(-K_log) = ρ`), together with `psi = Ψ(β)` and `rho = ρ(β)`.
Because `Ψ(β) I` is central, `[H_mod, ⋅] = [K_log, ⋅] = [K(β), ⋅]`.
"""
function souriau_modular_hamiltonian(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    st = souriau_gibbs_state(sys, beta)
    I_op = _op_eye(st.K)
    H_mod = _op_herm(st.K - st.psi * I_op)  # shifted modular generator; [H_mod, ⋅] = [K_log, ⋅]
    K_log = _op_herm(st.K + st.psi * I_op)  # exact -ln ρ satisfying exp(-K_log) = ρ
    return (H_mod=H_mod, K_log=K_log, psi=st.psi, rho=st.rho)
end

"""
    souriau_modular_surprisal(sys, beta)
Returns the modular surprisal
    S_mod(β) = -Tr(ρ log ρ) = Ψ(β) + ⟨Q(β), β⟩ = Tr(ρ K_log(β))
and the decomposed pieces `(Ψ, ⟨Q,β⟩, S_vN)`. The Legendre–Fenchel residual
`|Ψ + ⟨Q,β⟩ − S_vN|` is evaluated via eigen-free bounded resolvent quadrature.
"""
function souriau_modular_surprisal(sys::SouriauLieSystem, beta::AbstractVector{Float64})
    mod_res = souriau_modular_hamiltonian(sys, beta)
    Q = [real(_op_tr(_op_mul(mod_res.rho, X))) for X in sys.generators]
    psi = mod_res.psi
    q_beta = dot(Q, beta)
    S_vN = -_tr_r_log_r(mod_res.rho)
    S_mod = psi + q_beta
    legendre_res = abs(S_mod - S_vN)
    return (S_mod=S_mod, psi=psi, q_beta=q_beta, S_vN=S_vN,
            legendre_res=legendre_res, Q=Q)
end

"""
    souriau_modular_gradient_flow(sys, beta, X0; h=1e-5, nsteps=50, step_scale=0.1)
Natural gradient flow of the modular surprisal `S_mod(β) = Ψ(β) + ⟨Q(β), β⟩`
on the thermal parameter space, with the Fisher–BKM metric raising/lowering
indices:

    dβ/dt = −g_bkm(β)⁻¹ ∇_β S_mod(β),   ∇_β S_mod(β) = g_bkm(β) · β

so `dβ/dt = −β`, driving `β → 0` (the infinite-temperature, maximally mixed
state with `S_mod → ln d`). This is the modular-gradient counterpart to the
metriplectic flow on `R` that decreases the Souriau–Massieu free energy toward
the Gibbs equilibrium `ρ(β) = exp(-K(β))/Z`. Each step uses centered finite
differences for the metric and the momentum map.
Returns the trajectory `(beta_traj, S_mod_traj, Q_traj, grad_traj)` and final β.
"""
function souriau_modular_gradient_flow(sys::SouriauLieSystem, beta::AbstractVector{Float64},
                                       X0::AbstractVector{<:Real};
                                       h::Float64=1e-5, nsteps::Int=50,
                                       step_scale::Float64=0.1)
    d = length(beta)
    length(X0) == d || throw(ArgumentError("X0 must have length $d"))
    h > 0 || throw(ArgumentError("finite-difference step h must be positive"))
    nsteps >= 1 || throw(ArgumentError("nsteps must be positive"))
    step_scale > 0 || throw(ArgumentError("step_scale must be positive"))

    beta_traj = Vector{Vector{Float64}}(undef, nsteps + 1)
    S_mod_traj = Vector{Float64}(undef, nsteps + 1)
    Q_traj = Vector{Vector{Float64}}(undef, nsteps + 1)
    grad_traj = Vector{Vector{Float64}}(undef, nsteps + 1)

    b = Float64.(copy(beta))
    beta_traj[1] = copy(b)
    sm0 = souriau_modular_surprisal(sys, b)
    S_mod_traj[1] = sm0.S_mod
    Q_traj[1] = copy(sm0.Q)
    grad_traj[1] = zeros(Float64, d)

    for t in 1:nsteps
        sm = souriau_modular_surprisal(sys, b)
        Q = Float64.(sm.Q)

        # ∇_β S_mod = g(β) · β  (since ∂Ψ/∂β = -Q and ∂Q/∂β = g,
        #  the Q terms cancel leaving the metric times β)
        g = _souriau_fisher_bkm_metric_at(sys, b)
        gradS = g * b

        g_inv = inv(Matrix{Float64}(Symmetric(g)))

        # Natural gradient flow: dβ/dt = −g⁻¹ ∇S_mod = −β
        dbeta = -g_inv * gradS
        b = b + step_scale * dbeta

        beta_traj[t + 1] = copy(b)
        sm_next = souriau_modular_surprisal(sys, b)
        S_mod_traj[t + 1] = sm_next.S_mod
        Q_traj[t + 1] = copy(sm_next.Q)
        grad_traj[t + 1] = copy(gradS)
    end

    return (beta_traj=beta_traj, S_mod_traj=S_mod_traj, Q_traj=Q_traj,
            grad_traj=grad_traj, beta_final=b, S_mod_final=S_mod_traj[end])
end

# ============================================================================
# R1: Covariant iso(3,1) Souriau Pairing & SO+(3,1) Boost Invariance
# ============================================================================

"""
    CovariantSouriauTemperature

Poincaré Lie-algebra temperature element `ζ = (β^μ, Ω^{μν}) ∈ iso(3,1)`
accompanied by Lorentz-scalar nuclear proton/neutron fugacities
`(α_p, α_n) = (-μ_p/T, -μ_n/T)`:
- `beta`: future-directed timelike 4-temperature (`β[1] > 0`, `β[1]^2 - ||β[2:4]||^2 > 0`)
- `Omega`: antisymmetric `4×4` thermal vorticity (`Ω + Ωᵀ = 0`)
- `alpha_p`, `alpha_n`: Lorentz-scalar chemical fugacities.
"""
struct CovariantSouriauTemperature
    beta::Vector{Float64}
    Omega::Matrix{Float64}
    alpha_p::Float64
    alpha_n::Float64

    function CovariantSouriauTemperature(beta::AbstractVector{<:Real},
                                         Omega::AbstractMatrix{<:Real},
                                         alpha_p::Real,
                                         alpha_n::Real)
        length(beta) == 4 || throw(ArgumentError("beta must have length 4"))
        size(Omega) == (4, 4) || throw(ArgumentError("Omega must be 4×4"))
        b = Float64.(collect(beta))
        Om = Float64.(Matrix(Omega))
        ap = Float64(alpha_p)
        an = Float64(alpha_n)
        all(isfinite, b) || throw(ArgumentError("beta entries must be finite"))
        all(isfinite, Om) || throw(ArgumentError("Omega entries must be finite"))
        (isfinite(ap) && isfinite(an)) || throw(ArgumentError("alpha_p and alpha_n must be finite"))
        norm(Om + transpose(Om)) <= 1e-12 ||
            throw(ArgumentError("Omega must be skew-symmetric (norm(Omega + Omega') <= 1e-12)"))
        b[1] > 0.0 || throw(ArgumentError("beta must be future-directed (beta[1] > 0)"))
        b[1]^2 - sum(abs2, @view b[2:4]) > 0.0 ||
            throw(ArgumentError("beta must be timelike (beta[1]^2 - sum(abs2, beta[2:4]) > 0)"))
        Om_clean = 0.5 .* (Om .- transpose(Om))
        return new(b, Om_clean, ap, an)
    end
end

"""
    CovariantPoincareCharge

Poincaré dual charge `Q = (P^μ, M^{μν}) ∈ iso(3,1)^*` together with
Lorentz-scalar proton/neutron charges `(Z, N)`:
- `P`: 4-momentum `[E, P_x, P_y, P_z]`
- `M`: antisymmetric `4×4` Lorentz angular-momentum/boost bivector (`M^{0i} = K_i`, `M^{ij} = ε_{ijk} J_k`)
- `Z`, `N`: Lorentz-scalar proton and neutron numbers.
"""
struct CovariantPoincareCharge
    P::Vector{Float64}
    M::Matrix{Float64}
    Z::Float64
    N::Float64

    function CovariantPoincareCharge(P::AbstractVector{<:Real},
                                     M::AbstractMatrix{<:Real},
                                     Z::Real,
                                     N::Real)
        length(P) == 4 || throw(ArgumentError("P must have length 4"))
        size(M) == (4, 4) || throw(ArgumentError("M must be 4×4"))
        Pv = Float64.(collect(P))
        Mm = Float64.(Matrix(M))
        Zv = Float64(Z)
        Nv = Float64(N)
        all(isfinite, Pv) || throw(ArgumentError("P entries must be finite"))
        all(isfinite, Mm) || throw(ArgumentError("M entries must be finite"))
        (isfinite(Zv) && isfinite(Nv)) || throw(ArgumentError("Z and N must be finite"))
        norm(Mm + transpose(Mm)) <= 1e-12 ||
            throw(ArgumentError("M must be skew-symmetric (norm(M + M') <= 1e-12)"))
        M_clean = 0.5 .* (Mm .- transpose(Mm))
        return new(Pv, M_clean, Zv, Nv)
    end
end

"""
    covariant_souriau_rest(T_MeV, omega; a=zeros(3), mu_p=0.0, mu_n=0.0)

Constructs the rest-frame `CovariantSouriauTemperature`:
- `β = [1/T, 0, 0, 0]`
- `Ω^{0i} = a_i / T` (`Omega[1, 2:4] = a / T`, antisymmetrized)
- `Ω^{ij} = -ε_{ijk} ω_k / T` (`Omega[2,3] = -ω_3/T`, `Omega[3,4] = -ω_1/T`, `Omega[4,2] = -ω_2/T`, antisymmetrized)
- `α_p = -μ_p / T`, `α_n = -μ_n / T`.
"""
function covariant_souriau_rest(T_MeV::Real,
                                omega::AbstractVector{<:Real};
                                a::AbstractVector{<:Real}=zeros(3),
                                mu_p::Real=0.0,
                                mu_n::Real=0.0)::CovariantSouriauTemperature
    T = Float64(T_MeV)
    (isfinite(T) && T > 0.0) || throw(ArgumentError("T_MeV must be finite and positive"))
    length(omega) == 3 || throw(ArgumentError("omega must have length 3"))
    length(a) == 3 || throw(ArgumentError("a must have length 3"))

    invT = 1.0 / T
    w = Float64.(collect(omega))
    av = Float64.(collect(a))
    (all(isfinite, w) && all(isfinite, av)) || throw(ArgumentError("omega and a must be finite"))

    beta = Float64[invT, 0.0, 0.0, 0.0]
    Omega = zeros(Float64, 4, 4)
    for i in 1:3
        Omega[1, i + 1] = av[i] * invT
        Omega[i + 1, 1] = -av[i] * invT
    end
    Omega[2, 3] = -w[3] * invT
    Omega[3, 2] = w[3] * invT
    Omega[3, 4] = -w[1] * invT
    Omega[4, 3] = w[1] * invT
    Omega[4, 2] = -w[2] * invT
    Omega[2, 4] = w[2] * invT

    return CovariantSouriauTemperature(beta, Omega, -Float64(mu_p) * invT, -Float64(mu_n) * invT)
end

"""
    covariant_poincare_charge(E, J, Z, N; P_spatial=zeros(3), K=zeros(3))

Constructs a `CovariantPoincareCharge` with `P = [E, P_spatial...]`,
`M^{0i} = K_i`, `M^{ij} = ε_{ijk} J_k` (`M[2,3] = J[3]`, `M[3,4] = J[1]`, `M[4,2] = J[2]`),
and scalar charges `(Z, N)`.
"""
function covariant_poincare_charge(E::Real,
                                   J::AbstractVector{<:Real},
                                   Z::Real,
                                   N::Real;
                                   P_spatial::AbstractVector{<:Real}=zeros(3),
                                   K::AbstractVector{<:Real}=zeros(3))::CovariantPoincareCharge
    length(J) == 3 || throw(ArgumentError("J must have length 3"))
    length(P_spatial) == 3 || throw(ArgumentError("P_spatial must have length 3"))
    length(K) == 3 || throw(ArgumentError("K must have length 3"))

    Jv = Float64.(collect(J))
    P3 = Float64.(collect(P_spatial))
    Kv = Float64.(collect(K))

    P = Float64[Float64(E), P3[1], P3[2], P3[3]]
    M = zeros(Float64, 4, 4)
    for i in 1:3
        M[1, i + 1] = Kv[i]
        M[i + 1, 1] = -Kv[i]
    end
    M[2, 3] = Jv[3]
    M[3, 2] = -Jv[3]
    M[3, 4] = Jv[1]
    M[4, 3] = -Jv[1]
    M[4, 2] = Jv[2]
    M[2, 4] = -Jv[2]

    return CovariantPoincareCharge(P, M, Z, N)
end

"""
    lorentz_boost_so31(v::AbstractVector{<:Real})::Matrix{Float64}

Constructs the active proper orthochronous Lorentz boost `Λ(v) ∈ SO⁺(3,1)`
for `||v|| < 1`:
`Λ_{00} = γ`, `Λ_{0i} = Λ_{i0} = γ v_i`, `Λ_{ij} = δ_{ij} + (γ - 1) v_i v_j / v^2`.
"""
function lorentz_boost_so31(v::AbstractVector{<:Real})::Matrix{Float64}
    length(v) == 3 || throw(ArgumentError("v must have length 3"))
    vf = Float64.(collect(v))
    all(isfinite, vf) || throw(ArgumentError("velocity v must be finite"))
    v2 = sum(abs2, vf)
    v2 < 1.0 || throw(ArgumentError("velocity must satisfy ||v|| < 1 (got ||v||^2 = $v2)"))

    Lambda = Matrix{Float64}(I, 4, 4)
    if v2 > 0.0
        gamma = 1.0 / sqrt(1.0 - v2)
        Lambda[1, 1] = gamma
        for i in 1:3
            Lambda[1, i + 1] = gamma * vf[i]
            Lambda[i + 1, 1] = gamma * vf[i]
            for j in 1:3
                Lambda[i + 1, j + 1] = (i == j ? 1.0 : 0.0) + (gamma - 1.0) * (vf[i] * vf[j]) / v2
            end
        end
    end
    return Lambda
end

"""
    is_proper_orthochronous_lorentz(Λ::AbstractMatrix{<:Real}; tol::Float64=1e-10)::Bool

Verifies `Λ ∈ SO⁺(3,1)`: `size(Λ) == (4, 4)`, `||Λᵀ η Λ - η|| <= tol`,
`|det(Λ) - 1| <= tol`, and `Λ[1, 1] > 0`.
"""
function is_proper_orthochronous_lorentz(Λ::AbstractMatrix{<:Real}; tol::Float64=1e-10)::Bool
    size(Λ) == (4, 4) || return false
    L = Float64.(Matrix(Λ))
    all(isfinite, L) || return false
    return norm(transpose(L) * ETA_MINK * L - ETA_MINK) <= tol &&
           abs(det(L) - 1.0) <= tol &&
           L[1, 1] > 0.0
end

"""
    lorentz_transform_temperature(Λ, zeta)::CovariantSouriauTemperature

Transforms `ζ = (β^μ, Ω^{μν}, α_p, α_n)` under `Λ ∈ SO⁺(3,1)`:
`β' = Λ β`, `Ω' = 0.5 * (Λ Ω Λᵀ - (Λ Ω Λᵀ)ᵀ)`, keeping `(α_p, α_n)` invariant.
"""
function lorentz_transform_temperature(Λ::AbstractMatrix{<:Real},
                                       zeta::CovariantSouriauTemperature)::CovariantSouriauTemperature
    is_proper_orthochronous_lorentz(Λ) ||
        throw(ArgumentError("Λ must be a proper orthochronous Lorentz matrix in SO+(3,1)"))
    L = Float64.(Matrix(Λ))
    beta_p = L * zeta.beta
    Om_tmp = L * zeta.Omega * transpose(L)
    Omega_p = 0.5 .* (Om_tmp .- transpose(Om_tmp))
    return CovariantSouriauTemperature(beta_p, Omega_p, zeta.alpha_p, zeta.alpha_n)
end

"""
    lorentz_transform_charge(Λ, Q)::CovariantPoincareCharge

Transforms `Q = (P^μ, M^{μν}, Z, N)` under `Λ ∈ SO⁺(3,1)`:
`P' = Λ P`, `M' = 0.5 * (Λ M Λᵀ - (Λ M Λᵀ)ᵀ)`, keeping `(Z, N)` invariant.
"""
function lorentz_transform_charge(Λ::AbstractMatrix{<:Real},
                                  Q::CovariantPoincareCharge)::CovariantPoincareCharge
    is_proper_orthochronous_lorentz(Λ) ||
        throw(ArgumentError("Λ must be a proper orthochronous Lorentz matrix in SO+(3,1)"))
    L = Float64.(Matrix(Λ))
    P_p = L * Q.P
    M_tmp = L * Q.M * transpose(L)
    M_p = 0.5 .* (M_tmp .- transpose(M_tmp))
    return CovariantPoincareCharge(P_p, M_p, Q.Z, Q.N)
end

"""
    covariant_souriau_pairing(zeta, Q)::Float64

Evaluates the Lorentz-invariant Souriau Gibbs pairing:
`β_μ P^μ + (1/2) Ω_{μν} M^{μν} + α_p Z + α_n N`,
where `β_μ = (η β)_μ` and `Ω_{μν} = (η Ω η)_{μν}`.
"""
function covariant_souriau_pairing(zeta::CovariantSouriauTemperature,
                                   Q::CovariantPoincareCharge)::Float64
    beta_cov = ETA_MINK * zeta.beta
    Omega_cov = ETA_MINK * zeta.Omega * ETA_MINK
    return dot(beta_cov, Q.P) + 0.5 * sum(Omega_cov .* Q.M) + zeta.alpha_p * Q.Z + zeta.alpha_n * Q.N
end

"""
    covariant_nuclear_souriau_observables(; A, Z, T_MeV=1.0, omega=[0,0,0.3],
        a=[0,0,0], mu_p=0.5, mu_n=0.5, pairing_gap=1.2, velocity=[0,0,0])

Evaluates `nuclear_souriau_observables(...)`, lifts `(Q[1], Q[2:4], Q[5], Q[6])`
into the covariant `(ζ_rest, Q_rest)` pairing on `iso(3,1)`, boosts both by
`Λ = lorentz_boost_so31(velocity)`, and returns rest-frame equivalence and
boost-invariance diagnostics.
"""
function covariant_nuclear_souriau_observables(;
    A::Int,
    Z::Int,
    T_MeV::Float64=1.0,
    omega::AbstractVector{Float64}=[0.0, 0.0, 0.3],
    a::AbstractVector{Float64}=[0.0, 0.0, 0.0],
    mu_p::Float64=0.5,
    mu_n::Float64=0.5,
    pairing_gap::Float64=1.2,
    velocity::AbstractVector{Float64}=[0.0, 0.0, 0.0],
)
    obs = nuclear_souriau_observables(;
        A=A, Z=Z, T_MeV=T_MeV, omega=omega, mu_p=mu_p, mu_n=mu_n, pairing_gap=pairing_gap,
    )
    zeta_rest = covariant_souriau_rest(T_MeV, omega; a=a, mu_p=mu_p, mu_n=mu_n)
    Q_rest = covariant_poincare_charge(obs.Q[1], obs.Q[2:4], obs.Q[5], obs.Q[6])

    Λ = lorentz_boost_so31(velocity)
    zeta_boost = lorentz_transform_temperature(Λ, zeta_rest)
    Q_boost = lorentz_transform_charge(Λ, Q_rest)

    pairing_rest = covariant_souriau_pairing(zeta_rest, Q_rest)
    pairing_boost = covariant_souriau_pairing(zeta_boost, Q_boost)
    rest_frame_beta_dot_Q = dot(obs.beta, obs.Q)

    boost_invariance_err = abs(pairing_boost - pairing_rest)
    rest_equivalence_err = abs(pairing_rest - rest_frame_beta_dot_Q)
    future_timelike_norm_rest = dot(ETA_MINK * zeta_rest.beta, zeta_rest.beta)
    future_timelike_norm_boost = dot(ETA_MINK * zeta_boost.beta, zeta_boost.beta)

    return (;
        obs,
        Λ,
        zeta_rest,
        Q_rest,
        zeta_boost,
        Q_boost,
        pairing_rest,
        pairing_boost,
        rest_frame_beta_dot_Q,
        boost_invariance_err,
        rest_equivalence_err,
        future_timelike_norm_rest,
        future_timelike_norm_boost,
    )
end

# ============================================================================
# R2: RHB-to-Bakamjian-Thomas Bridge on L^2_grid(R^3_P) ⊗ H_RHB
# ============================================================================

"""
    build_bakamjian_thomas_from_rhb(sys::SouriauLieSystem;
        A::Int, m_nucleon::Float64=938.91875, Np::Int=41, L_max::Float64=1000.0)
    build_bakamjian_thomas_from_rhb(sys::SouriauLieSystem, beta::AbstractVector{<:Real}; ...)

Constructs the infinite-dimensional-carrier `BakamjianThomasSystem` on
`L^2_grid(R^3_P) ⊗ H_RHB` from rest-frame RHB operators `(H_intr, J_rhb)` in
`sys`, forming `M_inv = A * m_nucleon * I + H_intr` with `[M_inv, J_rhb[k]] = 0`
in compliance with the finite-dimensional `SL(2,C)/ISO+(3,1)` no-go theorem.
"""
function build_bakamjian_thomas_from_rhb(
    sys::SouriauLieSystem;
    A::Int,
    m_nucleon::Float64=938.91875,
    Np::Int=41,
    L_max::Float64=1000.0,
)
    A >= 1 || throw(ArgumentError("Mass number A must be >= 1"))
    m_nucleon > 0.0 || throw(ArgumentError("m_nucleon must be positive"))
    length(sys.generators) >= 4 ||
        throw(ArgumentError("SouriauLieSystem must contain at least (H, Jx, Jy, Jz)"))

    H_intr = Matrix{ComplexF64}(sys.generators[1])
    H_intr = 0.5 .* (H_intr .+ H_intr')
    d = size(H_intr, 1)
    J_rhb = ntuple(k -> begin
        Jk = Matrix{ComplexF64}(sys.generators[k + 1])
        0.5 .* (Jk .+ Jk')
    end, 3)

    I_d = Matrix{ComplexF64}(I, d, d)
    M_inv = Float64(A) * m_nucleon * I_d + H_intr
    M_inv = 0.5 .* (M_inv .+ M_inv')

    M_scale = max(1.0, opnorm(M_inv, Inf))
    comm_MJ_err = maximum(
        norm(M_inv * J_rhb[k] - J_rhb[k] * M_inv) / (M_scale * max(1.0, opnorm(J_rhb[k], Inf)))
        for k in 1:3
    )

    so3_err = maximum((
        norm(J_rhb[1] * J_rhb[2] - J_rhb[2] * J_rhb[1] - im * J_rhb[3]) / max(1.0, norm(J_rhb[3])),
        norm(J_rhb[2] * J_rhb[3] - J_rhb[3] * J_rhb[2] - im * J_rhb[1]) / max(1.0, norm(J_rhb[1])),
        norm(J_rhb[3] * J_rhb[1] - J_rhb[1] * J_rhb[3] - im * J_rhb[2]) / max(1.0, norm(J_rhb[2])),
    ))
    J_sq = J_rhb[1] * J_rhb[1] + J_rhb[2] * J_rhb[2] + J_rhb[3] * J_rhb[3]
    J_sq_comm_err = maximum(
        norm(J_sq * J_rhb[k] - J_rhb[k] * J_sq) / max(1.0, norm(J_sq))
        for k in 1:3
    )
    J_sq_err = max(so3_err, J_sq_comm_err)

    M_inv_scalar_mean = real(tr(M_inv)) / d
    bt = bakamjian_thomas_system(M_inv, J_rhb; Np=Np, L_max=L_max)

    return (; bt, M_inv, J_int=J_rhb, comm_MJ_err, J_sq_err, M_inv_scalar_mean)
end

function build_bakamjian_thomas_from_rhb(
    sys::SouriauLieSystem,
    beta::AbstractVector{<:Real};
    A::Int,
    m_nucleon::Float64=938.91875,
    Np::Int=41,
    L_max::Float64=1000.0,
)
    length(beta) == length(sys.generators) ||
        throw(ArgumentError("beta length must match sys.generators"))
    return build_bakamjian_thomas_from_rhb(sys; A=A, m_nucleon=m_nucleon, Np=Np, L_max=L_max)
end

"""
    souriau_bakamjian_thomas_realization(sys::SouriauLieSystem, beta::AbstractVector{Float64};
        A::Int, m_nucleon::Float64=938.91875, p0=[40.0,-30.0,20.0], sigma_p=125.0,
        Np::Int=41, L_max::Float64=1000.0)

Constructs the genuine `iso(3,1)` Bakamjian–Thomas representation on the
infinite-dimensional carrier `L^2_grid(R^3_P) ⊗ H_RHB` (discretized on an
`Np × Np × Np` momentum grid, avoiding the finite-dimensional `SL(2,C)/ISO+(3,1)`
unitary no-go theorem), builds an explicit RHB Gibbs-supported wavepacket `psi`
without spectral decomposition, verifies full `iso(3,1)` algebra closure and
Casimir identities `P^2 = M_inv^2`, `W^2 = -M_inv^2 J_int^2`, and pairs it with
`nuclear_superpoincare_souriau_identification`.
"""
function souriau_bakamjian_thomas_realization(
    sys::SouriauLieSystem,
    beta::AbstractVector{Float64};
    A::Int,
    m_nucleon::Float64=938.91875,
    p0::AbstractVector{Float64}=[40.0, -30.0, 20.0],
    sigma_p::Float64=125.0,
    Np::Int=41,
    L_max::Float64=1000.0,
)
    st = souriau_gibbs_state(sys, beta)
    rho_mat = Matrix{ComplexF64}(st.rho)
    d = size(rho_mat, 1)
    col_norms = Float64[norm(view(rho_mat, :, j)) for j in 1:d]
    best_col = argmax(col_norms)
    chi_rhb = if col_norms[best_col] > 1e-30
        ComplexF64.(rho_mat[:, best_col]) ./ col_norms[best_col]
    else
        v = zeros(ComplexF64, d)
        v[1] = 1.0 + 0.0im
        v
    end

    built = build_bakamjian_thomas_from_rhb(sys, beta; A=A, m_nucleon=m_nucleon, Np=Np, L_max=L_max)
    bt = built.bt
    psi = bakamjian_thomas_gaussian_wavepacket(bt, p0, sigma_p, chi_rhb)
    algebra = verify_bakamjian_thomas_algebra(bt, psi)

    P_psi = bt_apply_P(bt, psi)
    W_psi = bt_apply_W(bt, psi)
    P2_psi = bt_apply_P(bt, P_psi[1])[1] .-
             bt_apply_P(bt, P_psi[2])[2] .-
             bt_apply_P(bt, P_psi[3])[3] .-
             bt_apply_P(bt, P_psi[4])[4]
    W2_psi = bt_apply_W(bt, W_psi[1])[1] .-
             bt_apply_W(bt, W_psi[2])[2] .-
             bt_apply_W(bt, W_psi[3])[3] .-
             bt_apply_W(bt, W_psi[4])[4]

    P_expect = Float64[real(dot(psi, P_psi[mu])) for mu in 1:4]
    W_expect = Float64[real(dot(psi, W_psi[mu])) for mu in 1:4]
    P_sq_expect = real(dot(psi, P2_psi))
    W_sq_expect = real(dot(psi, W2_psi))

    identification = nuclear_superpoincare_souriau_identification(sys, beta; A=A, m_nucleon=m_nucleon)
    carrier_dimension = Np^3 * d
    infinite_dim_carrier = "L^2_grid(R^3_P) ⊗ H_RHB (Np=$Np, d_RHB=$d, dim=$carrier_dimension; complies with finite-dim SL(2,C)/ISO+(3,1) no-go theorem)"

    return (;
        bt,
        M_inv=built.M_inv,
        J_int=built.J_int,
        comm_MJ_err=built.comm_MJ_err,
        J_sq_err=built.J_sq_err,
        M_inv_scalar_mean=built.M_inv_scalar_mean,
        st,
        chi_rhb,
        psi,
        algebra,
        P_expect,
        W_expect,
        P_sq_expect,
        W_sq_expect,
        identification,
        carrier_dimension,
        infinite_dim_carrier,
    )
end

"""
    sp2_siegel_diagnostics(sys::SouriauLieSystem; β=1.0/1.2, shear=0.05)

Compute noncommutative `Sp₂(M_n(ℂ))` / Siegel upper half-plane / Cayley-defect
diagnostics for a nuclear cranked RHB `SouriauLieSystem`:
- Builds `Z = H + i β I` from the Hermitianized Hamiltonian generator `H = sys.generators[1]`
- Applies the upper-triangular symplectic shear `g = [[I, shear * J_z], [0, I]]`
- Evaluates the cocycle `u = c Z + d`, Möbius image `W = (a Z + b) u⁻¹`, Souriau momentum
  `Q = -(i / (2β)) I`, and Cayley transform `W_cay = (W - i I)(W + i I)⁻¹`
"""
function sp2_siegel_diagnostics(sys::SouriauLieSystem; β::Real=1.0 / 1.2, shear::Real=0.05)
    H = Matrix{ComplexF64}(sys.generators[1])
    Jz = Matrix{ComplexF64}(sys.generators[4])
    H = (H + H') / 2
    Jz = (Jz + Jz') / 2
    n = size(H, 1)
    I_n = Matrix{ComplexF64}(I, n, n)
    Z_n = zeros(ComplexF64, n, n)

    β_f = Float64(β)
    Z = H + im * β_f * I_n
    op_im_Z = -(im / 2) * (Z - Z')
    im_Z_err = norm(op_im_Z - β_f * I_n)

    B = Float64(shear) * Jz
    a, b, c, d = I_n, B, Z_n, I_n
    sp2_defect = maximum((
        norm(a' * c - c' * a),
        norm(b' * d - d' * b),
        norm(a' * d - c' * b - I_n),
        norm(a * b' - b * a'),
        norm(c * d' - d * c'),
        norm(a * d' - b * c' - I_n),
    ))

    u = c * Z + d
    W = (a * Z + b) * inv(u)
    Q = -(im / (2 * β_f)) * I_n
    momentum_modular_err = norm((u * Q * u') * (W - W') - I_n)

    v = W + im * I_n
    W_cay = (W - im * I_n) * inv(v)
    vu_inv = inv(v * u)
    cayley_defect_err = norm((I_n - W_cay' * W_cay) - 4.0 * β_f * (vu_inv' * vu_inv))

    return (;
        n,
        sp2_defect,
        im_Z_err,
        momentum_modular_err,
        cayley_defect_err,
        W,
        W_cay,
    )
end

end # module
