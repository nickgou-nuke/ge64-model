# SPDX-License-Identifier: Apache-2.0
"""
    ChiralBirefringentLaxBridge

R3-clean Julia bridge connecting:
1. Chiral `sqrt(Dirac)` operators `Psi_+ = Phi + J`, `Psi_- = Phi - J` and
   nested double-commutator decoupling into dispersive (real) and chiral
   vorticity (imaginary) sectors (`NavierMadelungBohmClosure` algebra).
2. 2-component chiral Dirac-BdG dispersion `(E - Sigma_0)^2 = (v k)^2 + ((n_+ - n_-)/2)^2`
   and birefringent mode-coupling gap.
3. Isospectral Lax flow `P_dot = [B, P]` vs. metriplectic double-bracket
   dissipation `P_diss = -gamma * [P, [P, H]]` using Ozaki-II complex matrix
   products (`ozaki2_complex_mul`).
"""
module ChiralBirefringentLaxBridge

using LinearAlgebra

function _resolve_sibling(sym::Symbol, relpath::String)
    cur = @__MODULE__
    while true
        isdefined(cur, sym) && return getfield(cur, sym)
        pm = parentmodule(cur)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, sym)
        include(relpath)
    end
    return getfield(@__MODULE__, sym)
end

const _CAYLEY_CB = _resolve_sibling(
    :CayleyIMSRG2,
    joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"),
)
const _TW_CB = _resolve_sibling(
    :TwistedOrbitsFiveGradedConnection,
    joinpath(@__DIR__, "TwistedOrbitsFiveGradedConnection.jl"),
)

export chiral_double_commutator_split,
       chiral_dirac_bdg_matrix,
       chiral_bdg_dispersion_residual,
       lax_flow_tangent_and_invariants,
       metriplectic_double_bracket_dissipation,
       ChiralBirefringentBridgeState,
       extract_birefringent_indices,
       chiral_sqrt_dirac_split,
       akns_lax_flatness_residual,
       metriplectic_double_bracket_step,
       incompressible_droplet_decomposition,
       strutinsky_peirce_shell_droplet_split,
       mcweeny_purify,
       metriplectic_mcweeny_step,
       bch4_unitary_retract,
       verify_bridge_identities

@inline function _comm(A::AbstractMatrix{<:Number}, B::AbstractMatrix{<:Number}; use_ozaki2::Bool=true)
    Ac = Matrix{ComplexF64}(A)
    Bc = Matrix{ComplexF64}(B)
    return _CAYLEY_CB.ozaki2_complex_mul(Ac, Bc; use_ozaki2=use_ozaki2) .-
           _CAYLEY_CB.ozaki2_complex_mul(Bc, Ac; use_ozaki2=use_ozaki2)
end

"""
    chiral_double_commutator_split(Phi, J, Z; use_ozaki2=true)

Computes `Psi_+ = Phi + J`, `Psi_- = Phi - J`, `S_pm = [Psi_+, [Psi_-, Z]]`,
`S_mp = [Psi_-, [Psi_+, Z]]`, and verifies the exact decoupling identities:
- `S_pm + S_mp == 2([Phi, [Phi, Z]] - [J, [J, Z]])`
- `S_pm - S_mp == 2[[J, Phi], Z]`
"""
function chiral_double_commutator_split(
    Phi::AbstractMatrix{<:Number},
    J::AbstractMatrix{<:Number},
    Z::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)
    Phic = Matrix{ComplexF64}(Phi)
    Jc = Matrix{ComplexF64}(J)
    Zc = Matrix{ComplexF64}(Z)
    Psi_p = Phic .+ Jc
    Psi_m = Phic .- Jc

    S_pm = _comm(Psi_p, _comm(Psi_m, Zc; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2)
    S_mp = _comm(Psi_m, _comm(Psi_p, Zc; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2)

    disp_rhs = 2.0 .* (_comm(Phic, _comm(Phic, Zc; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2) .-
                       _comm(Jc, _comm(Jc, Zc; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2))
    vort_rhs = 2.0 .* _comm(_comm(Jc, Phic; use_ozaki2=use_ozaki2), Zc; use_ozaki2=use_ozaki2)

    return (
        S_pm=S_pm,
        S_mp=S_mp,
        dispersive=S_pm .+ S_mp,
        vorticity=S_pm .- S_mp,
        disp_err=norm((S_pm .+ S_mp) .- disp_rhs),
        vort_err=norm((S_pm .- S_mp) .- vort_rhs),
    )
end

"""
    chiral_dirac_bdg_matrix(Sigma0, v, k, n_plus, n_minus) -> Matrix{Float64}

2x2 chiral Dirac-BdG matrix with birefringent mass gap `m_biref = (n_+ - n_-) / 2`.
"""
function chiral_dirac_bdg_matrix(
    Sigma0::Real,
    v::Real,
    k::Real,
    n_plus::Real,
    n_minus::Real,
)::Matrix{Float64}
    m_b = 0.5 * (Float64(n_plus) - Float64(n_minus))
    vk = Float64(v) * Float64(k)
    s0 = Float64(Sigma0)
    return Float64[s0 + vk  m_b;
                   m_b      s0 - vk]
end

"""
    chiral_bdg_dispersion_residual(E, Sigma0, v, k, n_plus, n_minus) -> Float64

Evaluates `|det(E I - H_BdG) - ((E - Sigma0)^2 - ((v*k)^2 + ((n_+ - n_-)/2)^2))|`.
"""
function chiral_bdg_dispersion_residual(
    E::Real,
    Sigma0::Real,
    v::Real,
    k::Real,
    n_plus::Real,
    n_minus::Real,
)::Float64
    H = chiral_dirac_bdg_matrix(Sigma0, v, k, n_plus, n_minus)
    M = Float64(E) .* Matrix{Float64}(I, 2, 2) .- H
    det_M = M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]
    m_b = 0.5 * (Float64(n_plus) - Float64(n_minus))
    rhs = (Float64(E) - Float64(Sigma0))^2 - ((Float64(v) * Float64(k))^2 + m_b^2)
    return abs(det_M - rhs)
end

"""
    lax_flow_tangent_and_invariants(P, B; use_ozaki2=true)

Computes the isospectral Lax tangent `P_dot = [B, P]` and verifies projector
tangency `||P_dot P + P P_dot - P_dot||` and trace conservation `|tr(P_dot)|`.
"""
function lax_flow_tangent_and_invariants(
    P::AbstractMatrix{<:Number},
    B::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)
    Pc = Matrix{ComplexF64}(P)
    Bc = Matrix{ComplexF64}(B)
    P_dot = _comm(Bc, Pc; use_ozaki2=use_ozaki2)
    tang_err = norm(
        _CAYLEY_CB.ozaki2_complex_mul(P_dot, Pc; use_ozaki2=use_ozaki2) .+
        _CAYLEY_CB.ozaki2_complex_mul(Pc, P_dot; use_ozaki2=use_ozaki2) .-
        P_dot,
    )
    trace_err = abs(tr(P_dot))
    return (P_dot=P_dot, tang_err=tang_err, trace_err=trace_err)
end

"""
    metriplectic_double_bracket_dissipation(P, H, gamma; use_ozaki2=true)

Computes `P_diss = -gamma * [P, [P, H]]` for Hermitian `P, H` and verifies
`Re tr(H * P_diss) == -gamma * Re tr([P, H]' * [P, H]) <= 0`.
"""
function metriplectic_double_bracket_dissipation(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    gamma::Real;
    use_ozaki2::Bool=true,
)
    Ph = 0.5 .* (Matrix{ComplexF64}(P) .+ Matrix{ComplexF64}(P)')
    Hh = 0.5 .* (Matrix{ComplexF64}(H) .+ Matrix{ComplexF64}(H)')
    gf = Float64(gamma)
    C = _comm(Ph, Hh; use_ozaki2=use_ozaki2)
    P_diss = -gf .* _comm(Ph, C; use_ozaki2=use_ozaki2)
    rate_lhs = real(tr(_CAYLEY_CB.ozaki2_complex_mul(Hh, P_diss; use_ozaki2=use_ozaki2)))
    rate_rhs = -gf * real(tr(_CAYLEY_CB.ozaki2_complex_mul(Matrix(C'), C; use_ozaki2=use_ozaki2)))
    return (
        P_diss=P_diss,
        rate=rate_lhs,
        rate_match_err=abs(rate_lhs - rate_rhs),
    )
end

"""
    ChiralBirefringentBridgeState{T}

Division-free R3-compliant algebraic container bridging live RHB density projectors,
Peirce-Madelung amplitude/current pairs `(Phi, J)`, proton-neutron mean-field fractions,
and Arnold-SDiff quadrupole deformation tensors.
"""
struct ChiralBirefringentBridgeState{T<:Number}
    P::Matrix{T}
    H::Matrix{T}
    Phi::Matrix{T}
    J::Matrix{T}
    n_plus::Real
    n_minus::Real
    m_biref::Real
end

"""
    extract_birefringent_indices(P_p, P_n, H_p, H_n; use_ozaki2=true) -> (n_plus, n_minus, m_biref)

Constructs R3-compliant (division-free) birefringent indices `(n_+, n_-)` and chiral mass
`m_biref = n_+ - n_-` directly from proton/neutron RHB traces without division or inversion.
"""
function extract_birefringent_indices(
    P_p::AbstractMatrix{<:Number},
    P_n::AbstractMatrix{<:Number},
    H_p::AbstractMatrix{<:Number},
    H_n::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)
    Ppc = Matrix{ComplexF64}(P_p)
    Pnc = Matrix{ComplexF64}(P_n)
    Hpc = Matrix{ComplexF64}(H_p)
    Hnc = Matrix{ComplexF64}(H_n)
    n_plus = real(tr(_CAYLEY_CB.ozaki2_complex_mul(Ppc, Hpc; use_ozaki2=use_ozaki2))) +
             real(tr(_CAYLEY_CB.ozaki2_complex_mul(Pnc, Hnc; use_ozaki2=use_ozaki2)))
    n_minus = real(tr(_CAYLEY_CB.ozaki2_complex_mul(Ppc, Hnc; use_ozaki2=use_ozaki2))) +
              real(tr(_CAYLEY_CB.ozaki2_complex_mul(Pnc, Hpc; use_ozaki2=use_ozaki2)))
    m_biref = n_plus - n_minus
    return (n_plus, n_minus, m_biref)
end

"""
    chiral_sqrt_dirac_split(Phi, J, Z; use_ozaki2=true)

Evaluates `Psi_plus = Phi + J`, `Psi_minus = Phi - J`, and returns the dispersive and
vorticity decoupling residuals.
"""
function chiral_sqrt_dirac_split(
    Phi::AbstractMatrix{<:Number},
    J::AbstractMatrix{<:Number},
    Z::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)
    Phic = Matrix{ComplexF64}(Phi)
    Jc = Matrix{ComplexF64}(J)
    sp = chiral_double_commutator_split(Phic, Jc, Z; use_ozaki2=use_ozaki2)
    return (
        Psi_plus=Phic .+ Jc,
        Psi_minus=Phic .- Jc,
        dispersive_residual=sp.disp_err,
        vorticity_residual=sp.vort_err,
    )
end

"""
    akns_lax_flatness_residual(P, H, m_biref; use_ozaki2=true)

Constructs the isospectral Lax generator `B = m_biref * [P, H]`, tangent flow `P_dot = [B, P]`,
and projector-tangent / Casimir-trace drift residuals.
"""
function akns_lax_flatness_residual(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    m_biref::Real;
    use_ozaki2::Bool=true,
)
    B = Float64(m_biref) .* _comm(P, H; use_ozaki2=use_ozaki2)
    lax = lax_flow_tangent_and_invariants(P, B; use_ozaki2=use_ozaki2)
    return (
        B=B,
        P_dot=lax.P_dot,
        tangent_residual=lax.tang_err,
        casimir_trace_drift=lax.trace_err,
    )
end

"""
    metriplectic_double_bracket_step(P, H, gamma; use_ozaki2=true)

Evaluates `P_diss = -gamma * [P, [P, H]]` (`gamma >= 0`) and verifies the dissipation identity.
"""
function metriplectic_double_bracket_step(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    gamma::Real;
    use_ozaki2::Bool=true,
)
    @assert gamma >= 0 "Metriplectic damping parameter gamma must be non-negative"
    diss = metriplectic_double_bracket_dissipation(P, H, gamma; use_ozaki2=use_ozaki2)
    return (
        P_diss=diss.P_diss,
        energy_rate=diss.rate,
        dissipation_identity_err=diss.rate_match_err,
        is_dissipative=(diss.rate <= 1e-12),
    )
end

"""
    incompressible_droplet_decomposition(X::AbstractMatrix{<:Real})

Division-free R3-compliant decomposition of `2n * X` for an `n x n` real deformation matrix `X`:
`2n * X = Omega_rot + Sigma_shear + Delta_weyl`.
"""
function incompressible_droplet_decomposition(X::AbstractMatrix{<:Real})
    n = size(X, 1)
    @assert size(X, 2) == n "Deformation tensor X must be square"
    Id = Matrix{eltype(X)}(I, n, n)
    trX = tr(X)
    Omega_rot = n .* (X .- transpose(X))
    Sigma_shear = n .* (X .+ transpose(X)) .- (2 * trX) .* Id
    Delta_weyl = (2 * trX) .* Id

    recon_err = norm((Omega_rot .+ Sigma_shear .+ Delta_weyl) .- (2 * n) .* X)
    skew_err = norm(Omega_rot .+ transpose(Omega_rot))
    traceless_err = abs(tr(Sigma_shear))

    return (
        Omega_rot=Omega_rot,
        Sigma_shear=Sigma_shear,
        Delta_weyl=Delta_weyl,
        recon_err=recon_err,
        skew_err=skew_err,
        traceless_err=traceless_err,
        is_incompressible=(abs(trX) <= 1e-12),
    )
end

"""
    verify_bridge_identities(state::ChiralBirefringentBridgeState, Z, X_deform; gamma=0.1, use_ozaki2=true)

Runs the full numerical verification suite on a `ChiralBirefringentBridgeState`.
"""
function verify_bridge_identities(
    state::ChiralBirefringentBridgeState,
    Z::AbstractMatrix{<:Number},
    X_deform::AbstractMatrix{<:Real};
    gamma::Real=0.1,
    use_ozaki2::Bool=true,
)
    split_res = chiral_sqrt_dirac_split(state.Phi, state.J, Z; use_ozaki2=use_ozaki2)
    lax_res = akns_lax_flatness_residual(state.P, state.H, state.m_biref; use_ozaki2=use_ozaki2)
    diss_res = metriplectic_double_bracket_step(state.P, state.H, gamma; use_ozaki2=use_ozaki2)
    drop_res = incompressible_droplet_decomposition(X_deform)
    return (
        dispersive_residual=split_res.dispersive_residual,
        vorticity_residual=split_res.vorticity_residual,
        lax_tangent_residual=lax_res.tangent_residual,
        casimir_trace_drift=lax_res.casimir_trace_drift,
        dissipation_identity_err=diss_res.dissipation_identity_err,
        is_dissipative=diss_res.is_dissipative,
        droplet_recon_err=drop_res.recon_err,
        droplet_skew_err=drop_res.skew_err,
        droplet_traceless_err=drop_res.traceless_err,
        is_incompressible=drop_res.is_incompressible,
    )
end

"""
    strutinsky_peirce_shell_droplet_split(P, H, H_smooth; use_ozaki2=true)

Division-free R3-compliant Strutinsky shell-plus-droplet decomposition via the
Peirce `(P, Q = I - P)` bulk-cavity trace split using `ozaki2_complex_mul`.
"""
function strutinsky_peirce_shell_droplet_split(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    H_smooth::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)
    Pc = Matrix{ComplexF64}(P)
    Hc = Matrix{ComplexF64}(H)
    Hsc = Matrix{ComplexF64}(H_smooth)
    n = size(Pc, 1)
    Id = Matrix{ComplexF64}(I, n, n)
    Qc = Id .- Pc

    PH = _CAYLEY_CB.ozaki2_complex_mul(Pc, Hc; use_ozaki2=use_ozaki2)
    QH = _CAYLEY_CB.ozaki2_complex_mul(Qc, Hc; use_ozaki2=use_ozaki2)
    PHP = _CAYLEY_CB.ozaki2_complex_mul(PH, Pc; use_ozaki2=use_ozaki2)
    QHQ = _CAYLEY_CB.ozaki2_complex_mul(QH, Qc; use_ozaki2=use_ozaki2)

    E_bulk = real(tr(PH))
    E_cavity = real(tr(QH))
    E_macro = real(tr(_CAYLEY_CB.ozaki2_complex_mul(Pc, Hsc; use_ozaki2=use_ozaki2)))
    E_shell = real(tr(_CAYLEY_CB.ozaki2_complex_mul(Pc, Hc .- Hsc; use_ozaki2=use_ozaki2)))
    E_tot = real(tr(Hc))

    return (
        E_macro_droplet=E_macro,
        E_shell_pairing=E_shell,
        E_bulk=E_bulk,
        E_cavity=E_cavity,
        tot_split_err=abs(E_tot - (E_bulk + E_cavity)),
        block_trace_err=abs((real(tr(PHP)) + real(tr(QHQ))) - E_tot),
        strutinsky_err=abs(E_bulk - (E_macro + E_shell)),
        peirce_ortho_err=norm(_CAYLEY_CB.ozaki2_complex_mul(Pc, Qc; use_ozaki2=use_ozaki2)),
    )
end

"""
    mcweeny_purify(P; passes=2, use_ozaki2=true)

Division-free R3-compliant cubic polynomial purification `P -> 3P^2 - 2P^3`,
suppressing `O(dt)` Euler projector-tangency drift quadratically to machine precision.
"""
function mcweeny_purify(
    P::AbstractMatrix{<:Number};
    passes::Int=2,
    use_ozaki2::Bool=true,
)
    P_cur = Matrix{ComplexF64}(P)
    for _ in 1:passes
        P2 = _CAYLEY_CB.ozaki2_complex_mul(P_cur, P_cur; use_ozaki2=use_ozaki2)
        P3 = _CAYLEY_CB.ozaki2_complex_mul(P2, P_cur; use_ozaki2=use_ozaki2)
        P_cur = 3.0 .* P2 .- 2.0 .* P3
    end
    return P_cur
end

"""
    metriplectic_mcweeny_step(P, H, gamma; passes=2, use_ozaki2=true)

Executes one division-free metriplectic double-bracket step `P - gamma * [P, [P, H]]`
followed by `passes` iterations of McWeeny purification `3P^2 - 2P^3`.
"""
function metriplectic_mcweeny_step(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    gamma::Real;
    passes::Int=2,
    use_ozaki2::Bool=true,
)
    @assert gamma >= 0 "Metriplectic damping parameter gamma must be non-negative"
    Pc = Matrix{ComplexF64}(P)
    Hc = Matrix{ComplexF64}(H)
    C = _comm(Pc, Hc; use_ozaki2=use_ozaki2)
    P_euler = Pc .- Float64(gamma) .* _comm(Pc, C; use_ozaki2=use_ozaki2)
    P_next = mcweeny_purify(P_euler; passes=passes, use_ozaki2=use_ozaki2)
    P_next = 0.5 .* (P_next .+ adjoint(P_next))
    P2 = _CAYLEY_CB.ozaki2_complex_mul(P_next, P_next; use_ozaki2=use_ozaki2)
    idem_err = norm(P2 .- P_next)
    return (P=P_next, idem_err=idem_err)
end

"""
    bch4_unitary_retract(P, H, dt; passes=2, use_ozaki2=true)

Division-free 4th-order Baker-Campbell-Hausdorff unitary retraction
`exp(-dt * [P, H]) P exp(dt * [P, H])` followed by `passes` iterations of
McWeeny purification `3P^2 - 2P^3`.
"""
function bch4_unitary_retract(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    dt::Real;
    passes::Int=2,
    use_ozaki2::Bool=true,
)
    Pc = Matrix{ComplexF64}(P)
    Hc = Matrix{ComplexF64}(H)
    Omega = _comm(Pc, Hc; use_ozaki2=use_ozaki2)
    c1 = _comm(Omega, Pc; use_ozaki2=use_ozaki2)
    c2 = _comm(Omega, c1; use_ozaki2=use_ozaki2)
    c3 = _comm(Omega, c2; use_ozaki2=use_ozaki2)
    c4 = _comm(Omega, c3; use_ozaki2=use_ozaki2)
    t1 = Float64(dt)
    t2 = 0.5 * t1 * t1
    t3 = 0.16666666666666666 * t1 * t1 * t1
    t4 = 0.041666666666666664 * t1 * t1 * t1 * t1
    P_bch = Pc .- t1 .* c1 .+ t2 .* c2 .- t3 .* c3 .+ t4 .* c4
    P_next = passes > 0 ? mcweeny_purify(P_bch; passes=passes, use_ozaki2=use_ozaki2) : P_bch
    P_next = 0.5 .* (P_next .+ adjoint(P_next))
    P2 = _CAYLEY_CB.ozaki2_complex_mul(P_next, P_next; use_ozaki2=use_ozaki2)
    return (P=P_next, idem_err=norm(P2 .- P_next))
end

end # module ChiralBirefringentLaxBridge
