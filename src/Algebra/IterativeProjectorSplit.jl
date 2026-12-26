# SPDX-License-Identifier: Apache-2.0
module IterativeProjectorSplit

using LinearAlgebra

if !isdefined(@__MODULE__, :DrazinCoreNilpotentSchur)
    include(joinpath(@__DIR__, "DrazinCoreNilpotentSchur.jl"))
end
using .DrazinCoreNilpotentSchur: ns_pinv, ns_drazin
using .DrazinCoreNilpotentSchur: _mm

export moore_penrose_projector_split, drazin_projector_split,
       compare_support_projectors, project_coupled_mass_space

"""
    moore_penrose_projector_split(A; max_iter=80, tol=1e-12)

Use the shared Newton–Schulz/Ozaki Moore–Penrose recurrence to return the
orthogonal codomain range projector `A*A⁺`, domain kernel projector `I-A⁺*A`,
and pseudoinverse. These are different projectors when the domain and codomain
range data differ; in particular, `I-A*A⁺` is the left-nullspace projector,
not generally the kernel projector.
"""
function moore_penrose_projector_split(
    A::AbstractMatrix;
    max_iter::Int=80,
    tol::Float64=1e-12,
)
    result = ns_pinv(A; maxiter=max_iter, tol=tol)
    return (
        A_pinv=result.A_plus,
        P_range=result.P_range,
        Q_ker=result.P_ker,
        iters=result.iters,
        converged=result.converged,
        iteration_residual=result.iteration_residual,
        penrose_residual=result.penrose_err,
    )
end

"""
    drazin_projector_split(A, index_k=1; max_iter=100, tol=1e-12)

Use the shared iterative Drazin implementation. `P_core=A*Aᴰ` is the (generally
oblique) Fitting-range projector and `Q_rad=I-P_core` projects onto the
generalized zero space `ker(A^k)` when `index_k` is a stabilized Drazin index.
The returned residuals are numerical checks of the Drazin and nilpotency laws;
they are not a proof for arbitrary floating-point inputs.
"""
function drazin_projector_split(
    A::AbstractMatrix,
    index_k::Int=1;
    max_iter::Int=100,
    tol::Float64=1e-12,
)
    result = ns_drazin(A, index_k; maxiter=max_iter, tol=tol)
    return (
        A_D=result.A_D,
        P_core=result.P_D,
        Q_rad=result.Q_D,
        A_core=result.core,
        A_rad=result.radical,
        drazin_residual=result.drazin_err,
        nilpotent_residual=result.radical_pow_err,
        iters=result.iters,
        converged=result.converged,
    )
end

"""
    compare_support_projectors(A, index_k=1; kwargs...)

Compute the Moore–Penrose and Drazin support projectors independently and
report their norm difference. Agreement is expected in the self-adjoint/EP
case; it is not imposed for a general non-normal operator.
"""
function compare_support_projectors(A::AbstractMatrix, index_k::Int=1; kwargs...)
    mp = moore_penrose_projector_split(A; kwargs...)
    dz = drazin_projector_split(A, index_k; kwargs...)
    return (moore_penrose=mp, drazin=dz,
            range_projector_gap=norm(mp.P_range - dz.P_core))
end

"""
    project_coupled_mass_space(M_op, P_active, Q_null)

Resolve an operator into its four Peirce blocks relative to complementary
projectors: active-active, generalized-kernel, and both active/kernel cross
blocks. The cross term is retained; this routine does not suppress
nonequilibrium coupling. Exact reconstruction requires `P_active+Q_null=I`.
"""
function project_coupled_mass_space(
    M_op::AbstractMatrix,
    P_active::AbstractMatrix,
    Q_null::AbstractMatrix,
)
    n, m = size(M_op)
    size(P_active) == (n, n) && size(Q_null) == (n, n) && n == m ||
        throw(DimensionMismatch("operator and projectors must have matching square dimensions"))
    M_c = ComplexF64.(M_op)
    P = ComplexF64.(P_active)
    Q = ComplexF64.(Q_null)
    M_active = _mm(_mm(P, M_c), P)
    M_null = _mm(_mm(Q, M_c), Q)
    M_cross = _mm(_mm(P, M_c), Q) + _mm(_mm(Q, M_c), P)
    reconstruction = M_active + M_null + M_cross
    return (
        M_active=M_active,
        M_null=M_null,
        M_cross=M_cross,
        reconstruction_residual=norm(M_c - reconstruction),
        complement_residual=norm(P + Q - Matrix{ComplexF64}(I, n, n)),
    )
end

end
