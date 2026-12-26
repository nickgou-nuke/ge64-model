# SPDX-License-Identifier: Apache-2.0
module CoupledCoreWhiteningAndSpinorEvolution

using LinearAlgebra

if !isdefined(@__MODULE__, :IterativeProjectorSplit)
    include(joinpath(@__DIR__, "IterativeProjectorSplit.jl"))
end
using .IterativeProjectorSplit: drazin_projector_split

export coupled_core_inv_sqrt, evolve_core_projected_cayley

"""
    coupled_core_inv_sqrt(A; index_k=1, max_iter=30, tol=1e-13)

Compute the Drazin core projector `P_core = A * A_D` and run the coupled
Newton-Schulz inverse-square-root iteration strictly on `im(P_core)` for
`M = P_core * (A' * A) * P_core`:
  `T_m = 0.5 * (3 * P_core - Z_m * Y_m)`, `Y_{m+1} = Y_m * T_m`, `Z_{m+1} = T_m * Z_m`
recovering `M^{1/2}` (`Y_m`) and `M^{+1/2}` (`Z_m`) with zero kernel leakage.
"""
function coupled_core_inv_sqrt(
    A::AbstractMatrix;
    index_k::Int=1,
    max_iter::Int=30,
    tol::Float64=1e-13,
)
    dr = drazin_projector_split(A, index_k)
    P = dr.P_core
    Q = dr.Q_rad
    A_c = ComplexF64.(A)
    M_core = P * (A_c' * A_c) * P
    M_core = 0.5 .* (M_core + M_core')

    scale = max(norm(M_core), 1e-12)
    c = 1.0 / scale
    Y = sqrt(c) .* M_core
    Z = sqrt(c) .* P

    # Wait: for Y_0 = c * M_core and Z_0 = P, Z_0 * Y_0 = c * M_core,
    # so Z_m * Y_m -> P, Y_m -> c^{1/2} * M^{1/2}, Z_m -> c^{-1/2} * M^{+1/2}.
    Y = c .* M_core
    Z = copy(P)
    err_hist = Float64[]
    for _ in 1:max_iter
        T = 0.5 .* (3.0 .* P - Z * Y)
        Y_next = Y * T
        Z_next = T * Z
        push!(err_hist, norm(P - Z_next * Y_next))
        Y = Y_next
        Z = Z_next
        err_hist[end] <= tol && break
    end

    M_sqrt = Y ./ sqrt(c)
    M_inv_sqrt = Z .* sqrt(c)
    return (
        P_core=P,
        Q_rad=Q,
        M_core=M_core,
        M_sqrt=M_sqrt,
        M_inv_sqrt=M_inv_sqrt,
        err_hist=err_hist,
    )
end

"""
    evolve_core_projected_cayley(A_cm, H, psi0; index_k=2, n_steps=25, tau0=0.1)

Isolate the Drazin core `P_core = A_cm * A_cm^D` of an index-`k` operator `A_cm`
(annihilating `ker(A_cm^k)` such as CM translations), project `H` and `psi0` onto
`im(P_core)`, and evolve via the unitary Cayley rotor `C(tau * (-im * H_core))`.
"""
function evolve_core_projected_cayley(
    A_cm::AbstractMatrix,
    H::AbstractMatrix,
    psi0::AbstractVector;
    index_k::Int=2,
    n_steps::Int=25,
    tau0::Float64=0.1,
)
    dr = drazin_projector_split(A_cm, index_k)
    P = dr.P_core
    Q = dr.Q_rad
    H_c = ComplexF64.(H)
    H_core = P * H_c * P
    H_core = 0.5 .* (H_core + H_core')

    psi = P * ComplexF64.(psi0)
    psi ./= norm(psi)
    R = psi * psi'

    n = size(H_c, 1)
    I_n = Matrix{ComplexF64}(I, n, n)
    omega = -1.0im .* H_core
    tau = tau0 / (1.0 + norm(omega))
    G = tau .* omega
    C = (I_n - G) / (I_n + G)

    kern_leak_errs = Float64[]
    idem_errs = Float64[]
    for _ in 1:n_steps
        psi = C * psi
        psi ./= norm(psi)
        R = psi * psi'
        push!(kern_leak_errs, norm(Q * psi))
        push!(idem_errs, norm(R * R - R))
    end

    return (
        psi=psi,
        R=R,
        P_core=P,
        Q_rad=Q,
        max_kernel_leak=maximum(kern_leak_errs),
        max_idem_err=maximum(idem_errs),
    )
end

end
