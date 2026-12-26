# SPDX-License-Identifier: Apache-2.0
module ClosedLoopMetriplecticEngine

using LinearAlgebra
if !isdefined(@__MODULE__, :CayleyIMSRG2)
    include(joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
end
using .CayleyIMSRG2: ozaki2_complex_mul, cayley_rotor_complex_ozaki2


export krein_adjoint, qgt_maurer_cartan, metric_to_sea_safe_rotor,
       para_kahler_dikin_metric, damped_parakahler_dikin_step,
       generator_damping_scale, ozaki2_complex_mul, cayley_rotor_complex_ozaki2,
       cayley_metriplectic_step, run_closed_loop_metriplectic

"""
    krein_adjoint(X, K)

Krein adjoint `X# = K * X' * K` for an involution `K` (`K^2 = I`, `K' = K`).
"""
krein_adjoint(X::AbstractMatrix, K::AbstractMatrix) = K * X' * K

"""
    qgt_maurer_cartan(R, dR)

Step 1: Compute Maurer-Cartan 1-forms `A_mu = R * dR[mu]` for a projector `R`
(`R^2 = R`) and tangent variations `dR`, returning `(A_forms, Q, g, omega)`
where `Q[mu, nu] = tr(A_mu' * A_nu)`, `g = real.(Q)`, and `omega = imag.(Q)`.
"""
function qgt_maurer_cartan(R::AbstractMatrix{<:Number}, dR::AbstractVector{<:AbstractMatrix})
    p = length(dR)
    A = [R * dR[mu] for mu in 1:p]
    Q = zeros(ComplexF64, p, p)
    for mu in 1:p, nu in 1:p
        Q[mu, nu] = tr(A[mu]' * A[nu])
    end
    g = 0.5 .* (real.(Q) .+ real.(Q)')
    omega = 0.5 .* (imag.(Q) .- imag.(Q)')
    return (A=A, Q=Q, g=g, omega=omega)
end

"""
    metric_to_sea_safe_rotor(R, delta_metric, K)

Steps 2 & 3: Convert a Krein-self-adjoint metric gradient `delta_metric` into a
Krein-skew rotor `Omega_rot = [R, delta_metric]` and project into the
`K`-commutant `Omega_safe = 0.5 * (Omega_rot + K * Omega_rot * K)` so that
`[Omega_safe, K] = 0` and `Omega_safe# = -Omega_safe`.
"""
function metric_to_sea_safe_rotor(R::AbstractMatrix, delta_metric::AbstractMatrix, K::AbstractMatrix)
    omega_rot = R * delta_metric - delta_metric * R
    omega_safe = 0.5 .* (omega_rot + K * omega_rot * K)
    return (omega_rot=omega_rot, omega_safe=omega_safe)
end

"""
    para_kahler_dikin_metric(R, H)

Evaluate the repository's operator formula
Re tr((R⁻¹H)^2) + Re tr(((I-R)⁻¹H)^2)
for Hermitian R and H with R and I-R positive definite. Positivity is checked
by Cholesky; inverses and products use the existing Newton-Schulz/Ozaki kernels.
"""
function para_kahler_dikin_metric(R::AbstractMatrix, H::AbstractMatrix)
    n = size(R, 1)
    size(R) == (n, n) && size(H) == (n, n) ||
        throw(DimensionMismatch("R and H must be square matrices of equal size"))
    Rc = ComplexF64.(R)
    Hc = ComplexF64.(H)
    isapprox(Rc, Rc'; atol=1e-12, rtol=1e-12) ||
        throw(ArgumentError("R must be Hermitian"))
    isapprox(Hc, Hc'; atol=1e-12, rtol=1e-12) ||
        throw(ArgumentError("H must be Hermitian"))
    Ic = Matrix{ComplexF64}(I, n, n)
    cholesky(Hermitian(Rc); check=true)
    complement = Ic - Rc
    cholesky(Hermitian(complement); check=true)
    invR = CayleyIMSRG2.ns_inverse_ozaki2_complex(Rc; use_ozaki2=true)
    invComplement = CayleyIMSRG2.ns_inverse_ozaki2_complex(complement; use_ozaki2=true)
    left = ozaki2_complex_mul(invR, Hc; use_ozaki2=true)
    right = ozaki2_complex_mul(invComplement, Hc; use_ozaki2=true)
    q = real(tr(ozaki2_complex_mul(left, left; use_ozaki2=true))) +
        real(tr(ozaki2_complex_mul(right, right; use_ozaki2=true)))
    isfinite(q) || throw(ErrorException("Dikin metric evaluation was non-finite"))
    return q
end

"""
    damped_parakahler_dikin_step(R, Delta)

Apply the additive mixed-state update specified by the Lean confinement theorem:
R₊ = R + Delta/(1 + sqrt(g_R(Delta,Delta))).
Requires 0 < R < I and Hermitian Delta. This is not a pure-projector Cayley step.
"""
function damped_parakahler_dikin_step(R::AbstractMatrix, Delta::AbstractMatrix)
    metric = para_kahler_dikin_metric(R, Delta)
    metric >= -1e-11 || throw(ErrorException("computed Dikin metric is negative"))
    lambda = sqrt(max(0.0, metric))
    step = ComplexF64.(Delta) ./ (1 + lambda)
    return (R_next=ComplexF64.(R) + step, step=step, metric=metric, lambda=lambda)
end

"""
    generator_damping_scale(Omega; tau0)

Frobenius-scaled dimensionless time step for a Lie-algebra generator. This is
used on pure/projector Cayley orbits, where the mixed-state Dikin metric is
undefined. It is not called a Dikin norm.
"""
function generator_damping_scale(Omega::AbstractMatrix; tau0::Real)
    tau0 > 0 || throw(ArgumentError("tau0 must be positive"))
    return Float64(tau0) / (1 + norm(Omega))
end

"""
    cayley_metriplectic_step(R, delta_metric, K; tau0=1.0)

Execute Steps 2-4 of the closed-loop metriplectic update:
1. `Omega_rot = [R, delta_metric]`
2. `Omega_safe = 0.5 * (Omega_rot + K * Omega_rot * K)`
3. `tau = tau0 / (1 + lambda_dual)`
4. `C = (I - tau * Omega_safe) * inv(I + tau * Omega_safe)`
5. `R_next = C * R * krein_adjoint(C, K)`
"""
function cayley_metriplectic_step(
    R::AbstractMatrix,
    delta_metric::AbstractMatrix,
    K::AbstractMatrix;
    tau0::Float64=1.0,
)
    rot = metric_to_sea_safe_rotor(R, delta_metric, K)
    tau = generator_damping_scale(rot.omega_safe; tau0=tau0)
    G = (tau / 2) .* ComplexF64.(rot.omega_safe)
    C = cayley_rotor_complex_ozaki2(G; use_ozaki2=true)
    Csharp = krein_adjoint(C, K)
    CR = ozaki2_complex_mul(C, ComplexF64.(R); use_ozaki2=true)
    R_next = ozaki2_complex_mul(CR, Csharp; use_ozaki2=true)
    return (
        R_next=R_next,
        omega_rot=rot.omega_rot,
        omega_safe=rot.omega_safe,
        tau=tau,
        generator_norm=norm(rot.omega_safe),
        C=C,
    )
end
"""
    run_closed_loop_metriplectic(R0, grad_fn, K; n_steps=30, tau0=0.8)

Run `n_steps` of the closed-loop 4-step metriplectic solver where `grad_fn(R)`
returns `(energy, delta_metric)`.
"""
function run_closed_loop_metriplectic(
    R0::AbstractMatrix,
    grad_fn::Function,
    K::AbstractMatrix;
    n_steps::Int=30,
    tau0::Float64=0.8,
)
    R = copy(R0)
    energies = Float64[]
    idem_errs = Float64[]
    sea_errs = Float64[]
    adj_errs = Float64[]
    taus = Float64[]

    for _ in 1:n_steps
        E, delta_metric = grad_fn(R)
        push!(energies, real(E))
        step = cayley_metriplectic_step(R, delta_metric, K; tau0=tau0)
        R = step.R_next
        push!(taus, step.tau)
        push!(idem_errs, norm(R * R - R))
        push!(sea_errs, norm(R * K - K * R))
        push!(adj_errs, norm(krein_adjoint(R, K) - R))
    end
    E_final, _ = grad_fn(R)
    push!(energies, real(E_final))

    return (
        R=R,
        energies=energies,
        max_idem_err=maximum(idem_errs),
        max_sea_err=maximum(sea_errs),
        max_adj_err=maximum(adj_errs),
        taus=taus,
    )
end

end
