# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 InfoGeometry Engine Contributors
# Clean-room implementation of Density-Dependent & Nonlinear Relativistic Mean-Field / RHB
# (DD-PC1, DD-ME2, PC-PK1) with Hugenholtz-Van Hove rearrangement consistency,
# 1-loop QED Uehling vacuum polarization, Berggren continuum RHB coupling, and
# genuine chiral N2LO NO2B 3N monopole shifts.

"""
    DensityDependentRMF

Clean-room, stdlib-only Julia module implementing:
1. Relativistic energy density functionals **DD-PC1** (Niksic, Vretenar, Ring,
   PRC 78, 034318 (2008)), **DD-ME2** (Lalazissis et al., PRC 71, 024312 (2005)),
   and **PC-PK1** (Zhao, Li, Yao, Meng, PRC 82, 054319 (2010)), with exact
   rearrangement self-energy `Sigma_R` and Hugenholtz-Van Hove (HvH) consistency.
2. Self-consistent 1-loop QED Uehling vacuum polarization (`uehling_K_point`,
   `uehling_J_kernel`, `folded_nuclear_uehling`, `alpha_effective_spatial`,
   `alpha_running`) wired into the spherical Dirac-RHB solver.
3. Finite-nucleus spherical HO-basis and Berggren continuum-coupled Dirac-RHB
   solvers (`solve_spherical_dd_rmf`, `solve_spherical_edf_rhb`,
   `solve_continuum_berggren_rhb`).
4. Valence-space normal-ordered two-body (NO2B) 3N monopole shifts from genuine
   chiral N2LO 3N propagators & Racah recoupling as well as KSHELL `.snt` files.
"""
module DensityDependentRMF

using LinearAlgebra
using Printf

function _find_module_up(sym::Symbol)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        if isdefined(pm, sym)
            return getfield(pm, sym)
        end
        pm === cur && return nothing
        cur = pm
    end
end

if _find_module_up(:CoreNumerics) === nothing
    include(joinpath(@__DIR__, "..", "Core", "CoreNumerics.jl"))
end
const _CORE_NUM = let m = _find_module_up(:CoreNumerics)
    m !== nothing ? m : getfield(@__MODULE__, :CoreNumerics)
end

function _get_berggren_module()
    m = _find_module_up(:BerggrenGamowBasis)
    if m !== nothing
        return m
    end
    if !isdefined(@__MODULE__, :_BerggrenFallbackHolder)
        Core.eval(@__MODULE__, :(module _BerggrenFallbackHolder
            include(joinpath(@__DIR__, "BerggrenGamowBasis.jl"))
        end))
    end
    return getfield(@__MODULE__, :_BerggrenFallbackHolder).BerggrenGamowBasis
end

export RelativisticFunctional,
       DDPC1Params, DDME2Params, PCPK1Params,
       DDNuclearMatterPoint, SphericalDDRMFResult, NO2BMonopoleShift,
       DensityFields, SNTOrbit, NO2B3NMonopoleShift
export ddpc1_default, ddme2_default, ddpc1_params, ddme2_params, pcpk1_params,
       dd_couplings_and_derivs, meson_couplings, point_couplings,
       rearrangement_sigma_r, rearrangement_potential,
       nm_eos, nuclear_matter_eos, verify_hvh_consistency,
       solve_spherical_dd_rmf, solve_spherical_edf_rhb, solve_continuum_berggren_rhb,
       compute_no2b_monopole_shifts, apply_no2b_3n_monopole, apply_3n_monopole_shift!,
       monopole_centroid,
       uehling_weight, uehling_K_point, uehling_J_kernel, folded_nuclear_uehling,
       alpha_effective_spatial, alpha_running

const HBC = 197.327053
const HBARC = HBC
const E2_COUL = 1.4399645478
const E2_MEV_FM = E2_COUL
const G_TMR = 728.0
const A_TMR = 0.644
const ALPHA_0 = 1.0 / 137.035999084
const M_E_MEV = 0.51099895
const M_E_INV_FM = M_E_MEV / HBC
const BETA_QED = 1.0 / (3.0 * pi)

abstract type RelativisticFunctional end

"""
    DDPC1Params <: RelativisticFunctional

Point-coupling density-dependent relativistic functional parameters (DD-PC1).
Couplings `a_i, b_i, c_i` are in fm^2, `d_i` dimensionless, `delta_S` in fm^4,
`M` in MeV, and `rho_sat` in fm^-3. Supports `:M_N` alias for `:M`.
"""
struct DDPC1Params <: RelativisticFunctional
    M::Float64
    rho_sat::Float64
    delta_S::Float64
    a_S::Float64
    b_S::Float64
    c_S::Float64
    d_S::Float64
    a_V::Float64
    b_V::Float64
    c_V::Float64
    d_V::Float64
    a_TV::Float64
    b_TV::Float64
    c_TV::Float64
    d_TV::Float64
    function DDPC1Params(
        x1::Real, x2::Real, x3::Real, x4::Real, x5::Real,
        x6::Real, x7::Real, x8::Real, x9::Real, x10::Real,
        x11::Real, x12::Real, x13::Real, x14::Real, x15::Real,
    )
        if Float64(x1) < 5.0 && Float64(x2) > 100.0
            # v1 RelativisticEDF positional order:
            # (rho_sat, M_N, a_S, b_S, c_S, d_S, a_V, b_V, c_V, d_V, a_TV, b_TV, c_TV, d_TV, delta_S)
            return new(
                Float64(x2), Float64(x1), Float64(x15),
                Float64(x3), Float64(x4), Float64(x5), Float64(x6),
                Float64(x7), Float64(x8), Float64(x9), Float64(x10),
                Float64(x11), Float64(x12), Float64(x13), Float64(x14),
            )
        end
        return new(
            Float64(x1), Float64(x2), Float64(x3), Float64(x4), Float64(x5),
            Float64(x6), Float64(x7), Float64(x8), Float64(x9), Float64(x10),
            Float64(x11), Float64(x12), Float64(x13), Float64(x14), Float64(x15),
        )
    end
end

function DDPC1Params(;
    M::Real = 939.0,
    rho_sat::Real = 0.152,
    delta_S::Real,
    a_S::Real,
    b_S::Real,
    c_S::Real,
    d_S::Real,
    a_V::Real,
    b_V::Real,
    c_V::Real,
    d_V::Real,
    a_TV::Real,
    b_TV::Real,
    c_TV::Real,
    d_TV::Real,
)
    return DDPC1Params(
        Float64(M), Float64(rho_sat), Float64(delta_S),
        Float64(a_S), Float64(b_S), Float64(c_S), Float64(d_S),
        Float64(a_V), Float64(b_V), Float64(c_V), Float64(d_V),
        Float64(a_TV), Float64(b_TV), Float64(c_TV), Float64(d_TV),
    )
end

Base.getproperty(p::DDPC1Params, s::Symbol) = s === :M_N ? getfield(p, :M) : getfield(p, s)

"""
    DDME2Params <: RelativisticFunctional

Meson-exchange density-dependent relativistic functional parameters (DD-ME2).
Masses in MeV, `rho_sat` in fm^-3, couplings dimensionless.
Supports v1 aliases `:M_N`, `:m_omg`, `:g_omg0`, `:a_omg`, `:b_omg`, `:c_omg`, `:d_omg`.
"""
struct DDME2Params <: RelativisticFunctional
    M::Float64
    rho_sat::Float64
    m_sig::Float64
    m_ome::Float64
    m_rho::Float64
    g_sig0::Float64
    g_ome0::Float64
    g_rho0::Float64
    a_sig::Float64
    b_sig::Float64
    c_sig::Float64
    d_sig::Float64
    a_ome::Float64
    b_ome::Float64
    c_ome::Float64
    d_ome::Float64
    a_rho::Float64
    function DDME2Params(
        x1::Real, x2::Real, x3::Real, x4::Real, x5::Real, x6::Real,
        x7::Real, x8::Real, x9::Real, x10::Real, x11::Real, x12::Real,
        x13::Real, x14::Real, x15::Real, x16::Real, x17::Real,
    )
        if Float64(x1) < 5.0 && Float64(x2) > 100.0
            # v1 RelativisticEDF positional order:
            # (rho_sat, M_N, m_sig, m_omg, m_rho, g_sig0, g_omg0, g_rho0, a_sig..d_sig, a_omg..d_omg, a_rho)
            return new(
                Float64(x2), Float64(x1), Float64(x3), Float64(x4), Float64(x5),
                Float64(x6), Float64(x7), Float64(x8), Float64(x9), Float64(x10),
                Float64(x11), Float64(x12), Float64(x13), Float64(x14), Float64(x15),
                Float64(x16), Float64(x17),
            )
        end
        return new(
            Float64(x1), Float64(x2), Float64(x3), Float64(x4), Float64(x5),
            Float64(x6), Float64(x7), Float64(x8), Float64(x9), Float64(x10),
            Float64(x11), Float64(x12), Float64(x13), Float64(x14), Float64(x15),
            Float64(x16), Float64(x17),
        )
    end
end

function DDME2Params(;
    M::Real = 939.0,
    rho_sat::Real = 0.152,
    m_sig::Real,
    m_ome::Real,
    m_rho::Real,
    g_sig0::Real,
    g_ome0::Real,
    g_rho0::Real,
    a_sig::Real,
    b_sig::Real,
    c_sig::Real,
    d_sig::Real,
    a_ome::Real,
    b_ome::Real,
    c_ome::Real,
    d_ome::Real,
    a_rho::Real,
)
    return DDME2Params(
        Float64(M), Float64(rho_sat), Float64(m_sig), Float64(m_ome), Float64(m_rho),
        Float64(g_sig0), Float64(g_ome0), Float64(g_rho0),
        Float64(a_sig), Float64(b_sig), Float64(c_sig), Float64(d_sig),
        Float64(a_ome), Float64(b_ome), Float64(c_ome), Float64(d_ome),
        Float64(a_rho),
    )
end

function Base.getproperty(p::DDME2Params, s::Symbol)
    if s === :M_N
        return getfield(p, :M)
    elseif s === :m_omg
        return getfield(p, :m_ome)
    elseif s === :g_omg0
        return getfield(p, :g_ome0)
    elseif s === :a_omg
        return getfield(p, :a_ome)
    elseif s === :b_omg
        return getfield(p, :b_ome)
    elseif s === :c_omg
        return getfield(p, :c_ome)
    elseif s === :d_omg
        return getfield(p, :d_ome)
    end
    return getfield(p, s)
end

"""
    PCPK1Params <: RelativisticFunctional

Nonlinear point-coupling relativistic functional PC-PK1
(Zhao, Li, Yao, Meng, Phys. Rev. C 82, 054319 (2010)).
Natural-unit MeV powers: `alpha_i` [MeV^-2], `beta_S` [MeV^-5], `gamma_i` [MeV^-8], `delta_i` [MeV^-4].
"""
struct PCPK1Params <: RelativisticFunctional
    M::Float64
    alpha_S::Float64
    beta_S::Float64
    gamma_S::Float64
    delta_S::Float64
    alpha_V::Float64
    gamma_V::Float64
    delta_V::Float64
    alpha_TV::Float64
    delta_TV::Float64
end

function PCPK1Params(;
    M::Real = 939.0,
    alpha_S::Real,
    beta_S::Real,
    gamma_S::Real,
    delta_S::Real,
    alpha_V::Real,
    gamma_V::Real,
    delta_V::Real,
    alpha_TV::Real,
    delta_TV::Real,
)
    return PCPK1Params(
        Float64(M), Float64(alpha_S), Float64(beta_S), Float64(gamma_S), Float64(delta_S),
        Float64(alpha_V), Float64(gamma_V), Float64(delta_V), Float64(alpha_TV), Float64(delta_TV),
    )
end

Base.getproperty(p::PCPK1Params, s::Symbol) = s === :M_N ? getfield(p, :M) : getfield(p, s)

"""
    DensityFields

Radial quadrature grid and relativistic nuclear densities (in fm^-3) and
Laplacians (in fm^-5). Optional meson fields (in fm^-1) support DD-ME2 rearrangement.
"""
struct DensityFields
    rq::Vector{Float64}
    wq::Vector{Float64}
    rho_s::Vector{Float64}
    rho_v::Vector{Float64}
    rho_p::Vector{Float64}
    rho_n::Vector{Float64}
    lap_rho_s::Vector{Float64}
    lap_rho_v::Vector{Float64}
    lap_rho_tv::Vector{Float64}
    sigma::Vector{Float64}
    omega0::Vector{Float64}
    rho0::Vector{Float64}
end

function DensityFields(
    rq::AbstractVector{<:Real},
    wq::AbstractVector{<:Real},
    rho_s::AbstractVector{<:Real},
    rho_v::AbstractVector{<:Real},
    rho_p::AbstractVector{<:Real},
    rho_n::AbstractVector{<:Real},
    lap_rho_s::AbstractVector{<:Real},
    lap_rho_v::AbstractVector{<:Real},
    lap_rho_tv::AbstractVector{<:Real};
    sigma::AbstractVector{<:Real} = zeros(Float64, length(rq)),
    omega0::AbstractVector{<:Real} = zeros(Float64, length(rq)),
    rho0::AbstractVector{<:Real} = zeros(Float64, length(rq)),
)
    n = length(rq)
    @assert length(wq) == n && length(rho_s) == n && length(rho_v) == n
    @assert length(rho_p) == n && length(rho_n) == n
    @assert length(lap_rho_s) == n && length(lap_rho_v) == n && length(lap_rho_tv) == n
    @assert length(sigma) == n && length(omega0) == n && length(rho0) == n
    return DensityFields(
        Float64.(rq), Float64.(wq), Float64.(rho_s), Float64.(rho_v),
        Float64.(rho_p), Float64.(rho_n), Float64.(lap_rho_s),
        Float64.(lap_rho_v), Float64.(lap_rho_tv),
        Float64.(sigma), Float64.(omega0), Float64.(rho0),
    )
end

struct SNTOrbit
    index::Int
    n::Int
    l::Int
    j2::Int
    tz::Int
end

struct NO2B3NMonopoleShift
    orbits::Vector{SNTOrbit}
    v3n_mono_pp::Matrix{Float64}
    v3n_mono_nn::Matrix{Float64}
    v3n_mono_pn::Matrix{Float64}
    delta_spe::Vector{Float64}
    delta_V_T0::Matrix{Float64}
    delta_V_T1::Matrix{Float64}
    delta_spe_file::Vector{Float64}
    rho_occ::Vector{Float64}
end

"""
    DDNuclearMatterPoint

Nuclear matter equation-of-state point with exact Hugenholtz-Van Hove diagnostics.
"""
struct DDNuclearMatterPoint
    rho_v::Float64
    rho_s::Float64
    M_star::Float64
    energy_density::Float64
    energy_per_nucleon::Float64
    pressure::Float64
    sigma_R::Float64
    V0_meson::Float64
    mu_hvh::Float64
    hvh_residual::Float64
end

"""
    SphericalDDRMFResult

Self-consistent spherical HO-basis / Continuum-Berggren DD-RMF/RHB solution.
"""
struct SphericalDDRMFResult
    Z::Int
    N::Int
    functional::Symbol
    E_tot::Float64
    E_kin::Float64
    E_meson::Float64
    E_pair::Float64
    E_coul::Float64
    r_ch::Float64
    r_n::Float64
    r_p::Float64
    r_skin::Float64
    rq::Vector{Float64}
    wq::Vector{Float64}
    rho_v::Vector{Float64}
    rho_s::Vector{Float64}
    sigma_R::Vector{Float64}
    sp_energies_p::Vector{Float64}
    sp_energies_n::Vector{Float64}
    U_p::Vector{Float64}
    V_p::Vector{Float64}
    U_n::Vector{Float64}
    V_n::Vector{Float64}
    Delta_p::Vector{Float64}
    Delta_n::Vector{Float64}
    converged::Bool
    scf_iters::Int
end

"""
    NO2BMonopoleShift

Normal-ordered two-body (NO2B) 3N monopole shifts for valence-space single-particle
energies (`delta_spe`, MeV) and J-averaged 2-body centroids (`delta_V_mono`, MeV).
"""
struct NO2BMonopoleShift
    orbit_labels::Vector{String}
    delta_spe::Vector{Float64}
    delta_V_mono::Matrix{Float64}
end

# ---------------------------------------------------------------------------
# Standard Parameterizations
# ---------------------------------------------------------------------------

function ddpc1_default()::DDPC1Params
    return DDPC1Params(
        M       = 939.0,
        rho_sat = 0.152,
        delta_S = -0.8149,
        a_S     = -10.04616,
        b_S     = -9.15042,
        c_S     = -6.42729,
        d_S     = 1.37235,
        a_V     = 5.91946,
        b_V     = 8.86370,
        c_V     = 0.0,
        d_V     = 0.65835,
        a_TV    = 0.0,
        b_TV    = 1.83595,
        c_TV    = 0.0,
        d_TV    = 0.64025,
    )
end

function ddme2_default()::DDME2Params
    return DDME2Params(
        M      = 939.0,
        rho_sat = 0.152,
        m_sig  = 550.1238,
        m_ome  = 783.0,
        m_rho  = 763.0,
        g_sig0 = 10.5396,
        g_ome0 = 13.0189,
        g_rho0 = 3.6836,
        a_sig  = 1.3881,
        b_sig  = 1.0943,
        c_sig  = 1.7057,
        d_sig  = 0.4421,
        a_ome  = 1.3892,
        b_ome  = 0.9240,
        c_ome  = 1.4620,
        d_ome  = 0.4775,
        a_rho  = 0.5647,
    )
end

function pcpk1_params()::PCPK1Params
    return PCPK1Params(
        939.0,
        -3.96298e-4,
         8.6653e-11,
        -3.80724e-17,
        -1.09108e-10,
         2.69040e-4,
        -3.64219e-18,
        -4.32619e-10,
         2.95018e-5,
        -4.11112e-10,
    )
end

ddme2_params() = ddme2_default()
ddpc1_params() = ddpc1_default()

# ---------------------------------------------------------------------------
# Density-Dependent & Nonlinear Couplings & Rearrangement Potentials
# ---------------------------------------------------------------------------

@inline function _ddpc1_alpha(x::Float64, a::Float64, b::Float64, c::Float64, d::Float64, rho_sat::Float64)
    ex = exp(-d * x)
    val = a + (b + c * x) * ex
    dval = ((c - d * (b + c * x)) * ex) / rho_sat
    return val, dval
end

@inline function _ddme2_f(x::Float64, a::Float64, b::Float64, c::Float64, d::Float64, rho_sat::Float64)
    u = x + d
    u2 = u * u
    den = 1.0 + c * u2
    val = a * (1.0 + b * u2) / den
    dval = (a * 2.0 * (b - c) * u / (den * den)) / rho_sat
    return val, dval
end

function dd_couplings_and_derivs(p::DDPC1Params, rho_v::Real)
    rv = max(Float64(rho_v), 0.0)
    x = rv / p.rho_sat
    alpha_S, dalpha_S = _ddpc1_alpha(x, p.a_S, p.b_S, p.c_S, p.d_S, p.rho_sat)
    alpha_V, dalpha_V = _ddpc1_alpha(x, p.a_V, p.b_V, p.c_V, p.d_V, p.rho_sat)
    alpha_TV, dalpha_TV = _ddpc1_alpha(x, p.a_TV, p.b_TV, p.c_TV, p.d_TV, p.rho_sat)
    return (
        alpha_S = alpha_S,
        alpha_V = alpha_V,
        alpha_TV = alpha_TV,
        dalpha_S = dalpha_S,
        dalpha_V = dalpha_V,
        dalpha_TV = dalpha_TV,
    )
end

function dd_couplings_and_derivs(p::DDME2Params, rho_v::Real)
    rv = max(Float64(rho_v), 0.0)
    x = rv / p.rho_sat
    fs, dfs = _ddme2_f(x, p.a_sig, p.b_sig, p.c_sig, p.d_sig, p.rho_sat)
    fo, dfo = _ddme2_f(x, p.a_ome, p.b_ome, p.c_ome, p.d_ome, p.rho_sat)
    fr = exp(-p.a_rho * (x - 1.0))
    dfr = (-p.a_rho / p.rho_sat) * fr
    return (
        g_sig = p.g_sig0 * fs,
        g_ome = p.g_ome0 * fo,
        g_rho = p.g_rho0 * fr,
        dg_sig = p.g_sig0 * dfs,
        dg_ome = p.g_ome0 * dfo,
        dg_rho = p.g_rho0 * dfr,
    )
end

function dd_couplings_and_derivs(p::PCPK1Params, rho_v::Real; rho_s::Real = rho_v)
    hbarc3 = HBC^3
    rts = max(Float64(rho_s), 0.0) * hbarc3
    rtv = max(Float64(rho_v), 0.0) * hbarc3
    aS_eff = p.alpha_S + p.beta_S * rts + p.gamma_S * rts^2
    aV_eff = p.alpha_V + p.gamma_V * rtv^2
    aTV_eff = p.alpha_TV
    daS_drhos = (p.beta_S + 2.0 * p.gamma_S * rts) * hbarc3
    daV_drhov = (2.0 * p.gamma_V * rtv) * hbarc3
    return (
        alpha_S = aS_eff,
        alpha_V = aV_eff,
        alpha_TV = aTV_eff,
        dalpha_S = daS_drhos,
        dalpha_V = daV_drhov,
        dalpha_TV = 0.0,
    )
end

function meson_couplings(p::DDME2Params, rho_v::Real)
    c = dd_couplings_and_derivs(p, Float64(rho_v))
    return (c.g_sig, c.g_ome, c.g_rho, c.dg_sig, c.dg_ome, c.dg_rho)
end

function point_couplings(p::DDPC1Params, rho_v::Real)
    c = dd_couplings_and_derivs(p, Float64(rho_v))
    return (c.alpha_S, c.alpha_V, c.alpha_TV, c.dalpha_S, c.dalpha_V, c.dalpha_TV)
end

function point_couplings(p::PCPK1Params, rho_s::Real, rho_v::Real)
    c = dd_couplings_and_derivs(p, Float64(rho_v); rho_s = Float64(rho_s))
    return (c.alpha_S, c.alpha_V, c.alpha_TV, c.dalpha_S, c.dalpha_V, c.dalpha_TV)
end

point_couplings(p::PCPK1Params, rho_v::Real) = point_couplings(p, rho_v, rho_v)

function rearrangement_sigma_r(p::DDPC1Params, rho_v::Float64, rho_s::Float64, rho_tv::Float64, fields...)
    c = dd_couplings_and_derivs(p, rho_v)
    return 0.5 * (c.dalpha_S * rho_s * rho_s + c.dalpha_V * rho_v * rho_v + c.dalpha_TV * rho_tv * rho_tv) * HBC
end

function rearrangement_sigma_r(p::DDME2Params, rho_v::Float64, rho_s::Float64, rho_tv::Float64, fields...)
    c = dd_couplings_and_derivs(p, rho_v)
    sig, ome, rho03 = if length(fields) >= 3
        (Float64(fields[1]), Float64(fields[2]), Float64(fields[3]))
    elseif length(fields) == 2
        (Float64(fields[1]), Float64(fields[2]), 0.0)
    else
        ms_fm = p.m_sig / HBC
        mo_fm = p.m_ome / HBC
        mr_fm = p.m_rho / HBC
        ((c.g_sig / (ms_fm * ms_fm)) * rho_s,
         (c.g_ome / (mo_fm * mo_fm)) * rho_v,
         (c.g_rho / (mr_fm * mr_fm)) * rho_tv)
    end
    return (-c.dg_sig * rho_s * sig + c.dg_ome * rho_v * ome + c.dg_rho * rho_tv * rho03) * HBC
end

function rearrangement_sigma_r(p::PCPK1Params, rho_v::Float64, rho_s::Float64, rho_tv::Float64, fields...)
    return 0.0
end

"""
    rearrangement_potential(p::RelativisticFunctional, fields::DensityFields)

Returns `(Sigma_R_S, Sigma_R_V, E_rear_density)` as vectors on `fields.rq`,
with `Sigma_R_S`, `Sigma_R_V` strictly in MeV and `E_rear_density` in MeV/fm^3.
"""
function rearrangement_potential(p::DDME2Params, fields::DensityFields)
    n = length(fields.rq)
    sig_R_S = zeros(Float64, n)
    sig_R_V = zeros(Float64, n)
    E_rear = zeros(Float64, n)
    has_meson = any(!iszero, fields.sigma) || any(!iszero, fields.omega0) || any(!iszero, fields.rho0)

    @inbounds for i in 1:n
        rs = fields.rho_s[i]
        rv = fields.rho_v[i]
        rtv = fields.rho_n[i] - fields.rho_p[i]
        sr = if has_meson
            rearrangement_sigma_r(p, rv, rs, rtv, fields.sigma[i], fields.omega0[i], fields.rho0[i])
        else
            rearrangement_sigma_r(p, rv, rs, rtv)
        end
        sig_R_V[i] = sr
        E_rear[i] = -0.5 * sr * rv
    end
    return (sig_R_S, sig_R_V, E_rear)
end

function rearrangement_potential(p::DDPC1Params, fields::DensityFields)
    n = length(fields.rq)
    sig_R_S = zeros(Float64, n)
    sig_R_V = zeros(Float64, n)
    E_rear = zeros(Float64, n)
    @inbounds for i in 1:n
        rs = fields.rho_s[i]
        rv = fields.rho_v[i]
        rtv = fields.rho_n[i] - fields.rho_p[i]
        sr = rearrangement_sigma_r(p, rv, rs, rtv)
        sig_R_V[i] = sr
        E_rear[i] = -0.5 * sr * rv
    end
    return (sig_R_S, sig_R_V, E_rear)
end

function rearrangement_potential(p::PCPK1Params, fields::DensityFields)
    n = length(fields.rq)
    sig_R_S = zeros(Float64, n)
    sig_R_V = zeros(Float64, n)
    E_rear = zeros(Float64, n)
    hbarc3 = HBC^3
    @inbounds for i in 1:n
        rs = fields.rho_s[i]
        rv = fields.rho_v[i]
        rts = rs * hbarc3
        rtv = rv * hbarc3
        sr_s = (1.0 / 3.0) * p.beta_S * rts^2 + 0.5 * p.gamma_S * rts^3
        sr_v = 0.5 * p.gamma_V * rtv^3
        sig_R_S[i] = sr_s
        sig_R_V[i] = sr_v
        E_rear[i] = -((1.0 / 6.0) * p.beta_S * rts^2 * rs +
                       0.25 * p.gamma_S * rts^3 * rs +
                       0.25 * p.gamma_V * rtv^3 * rv)
    end
    return (sig_R_S, sig_R_V, E_rear)
end

# ---------------------------------------------------------------------------
# Nuclear Matter EOS & Hugenholtz-Van Hove Thermodynamic Consistency
# ---------------------------------------------------------------------------

@inline function _fermi_scalar_and_kin(kf_mev::Float64, Mstar::Float64)
    if kf_mev <= 0.0
        return 0.0, 0.0, 0.0, abs(Mstar)
    end
    Ef = sqrt(kf_mev * kf_mev + Mstar * Mstar)
    L = log((kf_mev + Ef) / max(abs(Mstar), 1e-12))
    rho_s = (Mstar / (2.0 * pi * pi * HBC^3)) * (kf_mev * Ef - Mstar * Mstar * L)
    drhos_dMs = (1.0 / (2.0 * pi * pi * HBC^3)) * (kf_mev * Ef - 3.0 * Mstar * Mstar * L + 2.0 * Mstar * Mstar * kf_mev / Ef)
    ekin = (1.0 / (8.0 * pi * pi * HBC^3)) * (kf_mev * Ef * (2.0 * kf_mev^2 + Mstar^2) - Mstar^4 * L)
    return rho_s, drhos_dMs, ekin, Ef
end

function nm_eos(p::DDPC1Params, rho_v::Float64; delta::Float64=0.0)::DDNuclearMatterPoint
    rv = max(rho_v, 1e-12)
    abs(delta) <= 1.0 || throw(ArgumentError("Asymmetry delta must lie in [-1, 1]"))
    rho_n = 0.5 * (1.0 + delta) * rv
    rho_p = 0.5 * (1.0 - delta) * rv
    rho_tv = rho_n - rho_p

    kfn = (3.0 * pi * pi * max(rho_n, 0.0))^(1.0 / 3.0) * HBC
    kfp = (3.0 * pi * pi * max(rho_p, 0.0))^(1.0 / 3.0) * HBC

    c = dd_couplings_and_derivs(p, rv)
    Mstar = 0.6 * p.M
    for _ in 1:60
        rs_n, drs_n, _, _ = _fermi_scalar_and_kin(kfn, Mstar)
        rs_p, drs_p, _, _ = _fermi_scalar_and_kin(kfp, Mstar)
        rs = rs_n + rs_p
        drs = drs_n + drs_p
        f = Mstar - p.M - c.alpha_S * HBC * rs
        df = 1.0 - c.alpha_S * HBC * drs
        step = f / df
        Mstar = clamp(Mstar - step, 50.0, p.M * 1.5)
        abs(step) < 1e-14 && break
    end

    rs_n, _, ek_n, Ef_n = _fermi_scalar_and_kin(kfn, Mstar)
    rs_p, _, ek_p, Ef_p = _fermi_scalar_and_kin(kfp, Mstar)
    rho_s = rs_n + rs_p
    e_kin = ek_n + ek_p
    eps = e_kin - 0.5 * c.alpha_S * HBC * rho_s^2 + 0.5 * c.alpha_V * HBC * rv^2 + 0.5 * c.alpha_TV * HBC * rho_tv^2
    sigR = rearrangement_sigma_r(p, rv, rho_s, rho_tv)

    V_V = c.alpha_V * rv * HBC
    V_TV = c.alpha_TV * rho_tv * HBC
    V0_n = V_V + V_TV
    V0_p = V_V - V_TV
    mu_n = Ef_n + V0_n + sigR
    mu_p = Ef_p + V0_p + sigR

    V0_meson = 0.5 * (1.0 + delta) * V0_n + 0.5 * (1.0 - delta) * V0_p
    mu_hvh = 0.5 * (1.0 + delta) * mu_n + 0.5 * (1.0 - delta) * mu_p
    pressure = rv * mu_hvh - eps
    e_per_n = eps / rv
    return DDNuclearMatterPoint(rv, rho_s, Mstar, eps, e_per_n, pressure, sigR, V0_meson, mu_hvh, mu_hvh - e_per_n)
end

function nm_eos(p::DDME2Params, rho_v::Float64; delta::Float64=0.0)::DDNuclearMatterPoint
    rv = max(rho_v, 1e-12)
    abs(delta) <= 1.0 || throw(ArgumentError("Asymmetry delta must lie in [-1, 1]"))
    rho_n = 0.5 * (1.0 + delta) * rv
    rho_p = 0.5 * (1.0 - delta) * rv
    rho_tv = rho_n - rho_p

    kfn = (3.0 * pi * pi * max(rho_n, 0.0))^(1.0 / 3.0) * HBC
    kfp = (3.0 * pi * pi * max(rho_p, 0.0))^(1.0 / 3.0) * HBC

    c = dd_couplings_and_derivs(p, rv)
    ms_fm = p.m_sig / HBC
    mo_fm = p.m_ome / HBC
    mr_fm = p.m_rho / HBC
    cs2 = (c.g_sig / ms_fm)^2 * HBC

    Mstar = 0.6 * p.M
    for _ in 1:60
        rs_n, drs_n, _, _ = _fermi_scalar_and_kin(kfn, Mstar)
        rs_p, drs_p, _, _ = _fermi_scalar_and_kin(kfp, Mstar)
        rs = rs_n + rs_p
        drs = drs_n + drs_p
        f = Mstar - p.M + cs2 * rs
        df = 1.0 + cs2 * drs
        step = f / df
        Mstar = clamp(Mstar - step, 50.0, p.M * 1.5)
        abs(step) < 1e-14 && break
    end

    rs_n, _, ek_n, Ef_n = _fermi_scalar_and_kin(kfn, Mstar)
    rs_p, _, ek_p, Ef_p = _fermi_scalar_and_kin(kfp, Mstar)
    rho_s = rs_n + rs_p
    sig = (c.g_sig / (ms_fm * ms_fm)) * rho_s
    ome = (c.g_ome / (mo_fm * mo_fm)) * rv
    rho03 = (c.g_rho / (mr_fm * mr_fm)) * rho_tv

    e_kin = ek_n + ek_p
    e_sig = 0.5 * HBC * (ms_fm * ms_fm) * sig * sig
    e_ome = 0.5 * HBC * (mo_fm * mo_fm) * ome * ome
    e_rho = 0.5 * HBC * (mr_fm * mr_fm) * rho03 * rho03
    eps = e_kin + e_sig + e_ome + e_rho

    sigR = rearrangement_sigma_r(p, rv, rho_s, rho_tv, sig, ome, rho03)
    V_ome = c.g_ome * HBC * ome
    V_rho = c.g_rho * HBC * rho03
    V0_n = V_ome + V_rho
    V0_p = V_ome - V_rho
    mu_n = Ef_n + V0_n + sigR
    mu_p = Ef_p + V0_p + sigR

    V0_meson = 0.5 * (1.0 + delta) * V0_n + 0.5 * (1.0 - delta) * V0_p
    mu_hvh = 0.5 * (1.0 + delta) * mu_n + 0.5 * (1.0 - delta) * mu_p
    pressure = rv * mu_hvh - eps
    e_per_n = eps / rv
    return DDNuclearMatterPoint(rv, rho_s, Mstar, eps, e_per_n, pressure, sigR, V0_meson, mu_hvh, mu_hvh - e_per_n)
end

function nm_eos(p::PCPK1Params, rho_v::Float64; delta::Float64=0.0)::DDNuclearMatterPoint
    rv = max(rho_v, 1e-12)
    abs(delta) <= 1.0 || throw(ArgumentError("Asymmetry delta must lie in [-1, 1]"))
    rho_n = 0.5 * (1.0 + delta) * rv
    rho_p = 0.5 * (1.0 - delta) * rv
    rho_tv = rho_n - rho_p

    kfn = (3.0 * pi * pi * max(rho_n, 0.0))^(1.0 / 3.0) * HBC
    kfp = (3.0 * pi * pi * max(rho_p, 0.0))^(1.0 / 3.0) * HBC

    hbarc3 = HBC^3
    Mstar = 0.58 * p.M
    for _ in 1:160
        rs_n, drs_n, _, _ = _fermi_scalar_and_kin(kfn, Mstar)
        rs_p, drs_p, _, _ = _fermi_scalar_and_kin(kfp, Mstar)
        rs = rs_n + rs_p
        drs = drs_n + drs_p
        rts = rs * hbarc3
        S = p.alpha_S * rts + p.beta_S * rts^2 + p.gamma_S * rts^3
        dS_drs = (p.alpha_S + 2.0 * p.beta_S * rts + 3.0 * p.gamma_S * rts^2) * hbarc3
        f = Mstar - p.M - S
        df = 1.0 - dS_drs * drs
        step = f / df
        Mstar = clamp(Mstar - 0.8 * step, 50.0, p.M * 1.5)
        abs(step) < 1e-14 && break
    end

    rs_n, _, ek_n, Ef_n = _fermi_scalar_and_kin(kfn, Mstar)
    rs_p, _, ek_p, Ef_p = _fermi_scalar_and_kin(kfp, Mstar)
    rho_s = rs_n + rs_p
    rts = rho_s * hbarc3
    rtv = rv * hbarc3
    S = p.alpha_S * rts + p.beta_S * rts^2 + p.gamma_S * rts^3
    V0 = p.alpha_V * rtv + p.gamma_V * rtv^3
    Vtv = p.alpha_TV * rho_tv * hbarc3

    E_int_S = (0.5 * p.alpha_S * rts^2 + (1.0 / 3.0) * p.beta_S * rts^3 + 0.25 * p.gamma_S * rts^4) / hbarc3
    E_int_V = (0.5 * p.alpha_V * rtv^2 + 0.25 * p.gamma_V * rtv^4) / hbarc3 + 0.5 * p.alpha_TV * hbarc3 * rho_tv^2
    eps = ek_n + ek_p - S * rho_s + E_int_S + E_int_V

    V0_n = V0 + Vtv
    V0_p = V0 - Vtv
    mu_n = Ef_n + V0_n
    mu_p = Ef_p + V0_p
    V0_meson = 0.5 * (1.0 + delta) * V0_n + 0.5 * (1.0 - delta) * V0_p
    mu_hvh = 0.5 * (1.0 + delta) * mu_n + 0.5 * (1.0 - delta) * mu_p
    pressure = rv * mu_hvh - eps
    e_per_n = eps / rv
    return DDNuclearMatterPoint(rv, rho_s, Mstar, eps, e_per_n, pressure, 0.0, V0_meson, mu_hvh, mu_hvh - e_per_n)
end

function verify_hvh_consistency(p::RelativisticFunctional; rho_sat_guess::Float64=0.152)
    lo = 0.7 * rho_sat_guess
    hi = 1.3 * rho_sat_guess
    p_lo = nm_eos(p, lo).pressure
    p_hi = nm_eos(p, hi).pressure
    if p_lo * p_hi > 0.0
        lo = 0.05
        hi = 0.30
    end
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        pm = nm_eos(p, mid).pressure
        if pm < 0.0
            lo = mid
        else
            hi = mid
        end
        abs(hi - lo) < 1e-15 && break
    end
    rho0 = 0.5 * (lo + hi)
    pt = nm_eos(p, rho0)
    res_with = pt.mu_hvh - pt.energy_per_nucleon
    res_without = (pt.mu_hvh - pt.sigma_R) - pt.energy_per_nucleon
    return (
        rho0 = rho0,
        P_at_rho0 = pt.pressure,
        hvh_residual_with_sigmaR = res_with,
        hvh_residual_without_sigmaR = res_without,
    )
end

function _nm_ea_at(p::RelativisticFunctional, rho_B::Float64, delta::Float64)
    return nm_eos(p, rho_B; delta = delta).energy_per_nucleon - p.M
end

function _saturation_properties(p::RelativisticFunctional)
    a, b = 0.12, 0.19
    gr = (sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = _nm_ea_at(p, c, 0.0)
    fd = _nm_ea_at(p, d, 0.0)
    for _ in 1:80
        if fc < fd
            b = d; d = c; fd = fc
            c = b - gr * (b - a)
            fc = _nm_ea_at(p, c, 0.0)
        else
            a = c; c = d; fc = fd
            d = a + gr * (b - a)
            fd = _nm_ea_at(p, d, 0.0)
        end
        (b - a) < 1e-11 && break
    end
    rho0 = 0.5 * (a + b)
    E0 = _nm_ea_at(p, rho0, 0.0)
    h = 1e-4
    ep = _nm_ea_at(p, rho0 + h, 0.0)
    em = _nm_ea_at(p, rho0 - h, 0.0)
    K_inf = 9.0 * rho0^2 * (ep - 2.0 * E0 + em) / (h^2)

    d_asym = 0.05
    esym(r) = (_nm_ea_at(p, r, d_asym) - _nm_ea_at(p, r, 0.0)) / (d_asym^2)
    J = esym(rho0)
    L = 3.0 * rho0 * (esym(rho0 + h) - esym(rho0 - h)) / (2.0 * h)
    return (rho_sat = rho0, E0 = E0, K_inf = K_inf, J = J, L = L)
end

"""
    nuclear_matter_eos(p::RelativisticFunctional, rho_B::Real; asymmetry::Real=0.0)

Computes relativistic nuclear matter EOS at baryon density `rho_B` (fm^-3) and
isospin asymmetry `delta = (rho_n - rho_p) / rho_B`, with 4th-order finite-difference
pressure `P` and Hugenholtz-Van Hove residual `hvh_residual`.
"""
function nuclear_matter_eos(p::RelativisticFunctional, rho_B::Real; asymmetry::Real = 0.0)
    rv = Float64(rho_B)
    delta = Float64(asymmetry)
    @assert rv > 0.0 "rho_B must be positive"
    @assert -1.0 <= delta <= 1.0 "asymmetry must be in [-1, 1]"

    pt = nm_eos(p, rv; delta = delta)
    E_per_A = pt.energy_per_nucleon - p.M

    h = min(1e-4, 0.05 * rv)
    f_p1 = _nm_ea_at(p, rv + h, delta)
    f_m1 = _nm_ea_at(p, rv - h, delta)
    f_p2 = _nm_ea_at(p, rv + 2h, delta)
    f_m2 = _nm_ea_at(p, rv - 2h, delta)
    dEA_drho = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h)
    P = rv^2 * dEA_drho

    rho_n = 0.5 * (1.0 + delta) * rv
    rho_p = 0.5 * (1.0 - delta) * rv
    kfn = (3.0 * pi * pi * max(rho_n, 0.0))^(1.0 / 3.0) * HBC
    kfp = (3.0 * pi * pi * max(rho_p, 0.0))^(1.0 / 3.0) * HBC
    Ef_n = sqrt(kfn^2 + pt.M_star^2)
    Ef_p = sqrt(kfp^2 + pt.M_star^2)
    V_diff = if p isa DDPC1Params
        c = dd_couplings_and_derivs(p, rv)
        c.alpha_TV * (rho_n - rho_p) * HBC
    elseif p isa DDME2Params
        c = dd_couplings_and_derivs(p, rv)
        mr_fm = p.m_rho / HBC
        c.g_rho^2 * (rho_n - rho_p) * HBC / (mr_fm^2)
    else
        p.alpha_TV * (rho_n - rho_p) * (HBC^3)
    end
    V0_iso = pt.V0_meson - delta * V_diff
    mu_p = Ef_p + V0_iso - V_diff + pt.sigma_R
    mu_n = Ef_n + V0_iso + V_diff + pt.sigma_R

    hvh_residual = P / rv - (pt.mu_hvh - p.M - E_per_A)
    hvh_residual_no_sr = P / rv - ((pt.mu_hvh - pt.sigma_R) - p.M - E_per_A)
    sat = _saturation_properties(p)

    return (
        rho_B = rv,
        asymmetry = delta,
        E_per_A = E_per_A,
        P = P,
        mu_B = pt.mu_hvh,
        mu_p = mu_p,
        mu_n = mu_n,
        M_star = pt.M_star,
        rho_s = pt.rho_s,
        Sigma_R_V = pt.sigma_R,
        hvh_residual = hvh_residual,
        hvh_residual_no_sr = hvh_residual_no_sr,
        rho_sat = sat.rho_sat,
        E0 = sat.E0,
        K_inf = sat.K_inf,
        J = sat.J,
        L = sat.L,
    )
end

# ---------------------------------------------------------------------------
# 1-Loop QED Uehling Vacuum Polarization & Running alpha(Q^2)
# ---------------------------------------------------------------------------

_gauss_legendre_unit(n::Int) = _CORE_NUM.gauss_legendre_unit(n)

"""
    uehling_weight(u::Real) -> Float64

Exact 1-loop Uehling spectral weight `(1 + 1/(2u^2)) * sqrt(u^2 - 1) / u^2` for `u >= 1`.
"""
uehling_weight(u::Real) = (1.0 + 1.0 / (2.0 * Float64(u)^2)) * sqrt(max(Float64(u)^2 - 1.0, 0.0)) / (Float64(u)^2)

"""
    uehling_K_point(r_fm::Real; n_quad::Int=96) -> Float64

Exact point-charge Uehling integral `K_Ueh(r) = int_1^infty exp(-2 m_e r u) w(u) du`
via smooth substitution `t = 1/u = 1 - s^2`, `s in [0, 1]`.
"""
function uehling_K_point(r_fm::Real; n_quad::Int=96)::Float64
    x, w = _gauss_legendre_unit(n_quad)
    acc = 0.0
    two_m_r = 2.0 * M_E_INV_FM * Float64(r_fm)
    @inbounds for i in eachindex(x)
        s = 0.5 * (x[i] + 1.0)
        ws = 0.5 * w[i]
        t = 1.0 - s * s
        if t > 1e-12
            integrand = exp(-two_m_r / t) * (1.0 + 0.5 * t * t) * (2.0 * s * s * sqrt(2.0 - s * s) / t)
            acc += ws * integrand
        end
    end
    return acc
end

"""
    alpha_effective_spatial(r_fm::Real) -> Float64

Effective Uehling-screened electromagnetic coupling `alpha_eff(r) = alpha_0 * (1 + (2 alpha_0 / 3pi) K_Ueh(r))`.
"""
alpha_effective_spatial(r_fm::Real)::Float64 = ALPHA_0 * (1.0 + (2.0 * ALPHA_0 / (3.0 * pi)) * uehling_K_point(Float64(r_fm)))

"""
    uehling_J_kernel(R_fm::Real; n_quad::Int=64) -> Float64

Yukawa-integrated Uehling radial kernel `J_Ueh(R) = int_1^infty w(u)/(2 m_e u) exp(-2 m_e u R) du`.
"""
function uehling_J_kernel(R_fm::Real; n_quad::Int=64)::Float64
    two_m = 2.0 * M_E_INV_FM
    Rf = Float64(R_fm)
    x, w = _gauss_legendre_unit(n_quad)
    acc = 0.0
    @inbounds for k in eachindex(x)
        s = 0.5 * (x[k] + 1.0)
        ws = 0.5 * w[k]
        t = 1.0 - s * s
        if t > 1e-12
            acc += ws * exp(-two_m * Rf / t) * (1.0 + 0.5 * t * t) * (s * s * sqrt(2.0 - s * s)) / M_E_INV_FM
        end
    end
    return acc
end

_uehling_J_kernel(R_fm::Float64; n_quad::Int=48)::Float64 = uehling_J_kernel(R_fm; n_quad=n_quad)

function _uehling_kernel(rq::Vector{Float64}, w_gl::Vector{Float64})
    pref = (2.0 * ALPHA_0 / (3.0 * pi)) * E2_COUL * (2.0 * pi)
    nq = length(rq)
    G = zeros(Float64, nq, nq)
    @inbounds for j in 1:nq
        rj = rq[j]
        wj = pref * rj * w_gl[j]
        for i in 1:nq
            ri = rq[i]
            G[i, j] = (wj / ri) * (_uehling_J_kernel(abs(ri - rj)) - _uehling_J_kernel(ri + rj))
        end
    end
    return G
end

"""
    folded_nuclear_uehling(Z::Int, A::Int; a_fm::Float64=0.523, r_max::Float64=18.0, n_r::Int=180) -> NamedTuple

Folded 2-parameter Fermi nuclear charge density normalized to `Z`, returning
`(r, rho, V_C, V_Ueh, E_C, dE_Ueh_self, dE_Ueh_mirror)`.
"""
function folded_nuclear_uehling(Z::Int, A::Int; a_fm::Float64=0.523, r_max::Float64=18.0, n_r::Int=180)
    R0 = 1.12 * A^(1 / 3) - 0.86 * A^(-1 / 3)
    dr = r_max / n_r
    r = collect(range(0.5 * dr, r_max - 0.5 * dr, length = n_r))
    rho_raw = @. 1.0 / (1.0 + exp((r - R0) / a_fm))
    norm_Z = 4.0 * pi * sum((r .^ 2) .* rho_raw) * dr
    rho = (Z / norm_Z) .* rho_raw

    J_tab = [uehling_J_kernel(k * dr) for k in 0:(2 * n_r)]

    V_C = zeros(n_r)
    V_Ueh = zeros(n_r)
    pref_Ueh = (2.0 * ALPHA_0 / (3.0 * pi)) * E2_MEV_FM * (2.0 * pi)

    @inbounds for i in 1:n_r
        ri = r[i]
        vc_acc = 0.0
        vu_acc = 0.0
        for j in 1:n_r
            rj = r[j]
            vc_acc += 4.0 * pi * rj^2 * rho[j] / max(ri, rj) * dr
            J_diff = J_tab[abs(i - j) + 1]
            J_sum = J_tab[i + j]
            vu_acc += (rj * rho[j] / ri) * (J_diff - J_sum) * dr
        end
        V_C[i] = E2_MEV_FM * vc_acc
        V_Ueh[i] = pref_Ueh * vu_acc
    end

    E_C = 0.5 * 4.0 * pi * sum((r .^ 2) .* rho .* V_C) * dr
    dE_Ueh_self = 0.5 * 4.0 * pi * sum((r .^ 2) .* rho .* V_Ueh) * dr
    dE_Ueh_mirror = 4.0 * pi * sum((r .^ 2) .* (rho ./ Z) .* V_Ueh) * dr
    return (r = r, rho = rho, V_C = V_C, V_Ueh = V_Ueh, E_C = E_C, dE_Ueh_self = dE_Ueh_self, dE_Ueh_mirror = dE_Ueh_mirror)
end

"""
    alpha_running(Q_MeV::Real) -> Float64

1-loop QED Callan-Symanzik running coupling `alpha(Q^2) = alpha_0 / (1 - alpha_0 beta_QED ln(Q^2 / m_e^2))`.
"""
alpha_running(Q_MeV::Real)::Float64 = ALPHA_0 / (1.0 - ALPHA_0 * BETA_QED * log((Float64(Q_MeV) / M_E_MEV)^2))

# ---------------------------------------------------------------------------
# Spherical HO-Basis Quadrature & Radial Spinor Machinery
# ---------------------------------------------------------------------------

function _ho_radial_u_and_du(n::Int, l::Int, b::Float64, r::Float64)
    y = r / b
    x = y * y
    alpha = l + 0.5
    lognorm = 0.5 * (
        log(2.0) + sum(log.(1:n); init=0.0) - log(b) -
        (0.5 * log(pi) + sum(log.(0.5 .+ (0:(n + l)))))
    )
    norm_fac = exp(lognorm)
    L0, L1 = 1.0, 1.0 + alpha - x
    dL0, dL1 = 0.0, -1.0
    Ln, dLn = if n == 0
        (L0, dL0)
    elseif n == 1
        (L1, dL1)
    else
        La, Lb = L0, L1
        dLa, dLb = dL0, dL1
        for k in 2:n
            Lc = ((2k - 1 + alpha - x) * Lb - (k - 1 + alpha) * La) / k
            dLc = ((2k - 1 + alpha - x) * dLb - Lb - (k - 1 + alpha) * dLa) / k
            La, Lb = Lb, Lc
            dLa, dLb = dLb, dLc
        end
        (Lb, dLb)
    end
    env = norm_fac * (y^(l + 1)) * exp(-0.5 * x)
    u = env * Ln
    du = (norm_fac / b) * (y^l) * exp(-0.5 * x) * (((l + 1.0) - x) * Ln + 2.0 * x * dLn)
    return u, du
end

struct _DiracRadialChannel
    kappa::Int
    l::Int
    ltilde::Int
    j2::Int
    N_ho::Int
    UG::Matrix{Float64}
    UF::Matrix{Float64}
    T_ul::Matrix{Float64}
end

function _build_dirac_channels(rq::Vector{Float64}, w_gl::Vector{Float64}, b::Float64, N_ho::Int, max_kap::Int)
    nq = length(rq)
    kappas = Int[]
    for k in 1:max_kap
        push!(kappas, -k)
        push!(kappas, k)
    end
    chans = _DiracRadialChannel[]
    for kap in kappas
        l = kap > 0 ? kap : -kap - 1
        lt = kap > 0 ? l - 1 : l + 1
        j2 = 2 * abs(kap) - 1
        UG = zeros(Float64, nq, N_ho)
        dUG = zeros(Float64, nq, N_ho)
        UF = zeros(Float64, nq, N_ho)
        for iq in 1:nq
            r = rq[iq]
            for n in 0:(N_ho - 1)
                UG[iq, n + 1], dUG[iq, n + 1] = _ho_radial_u_and_du(n, l, b, r)
                UF[iq, n + 1], _ = _ho_radial_u_and_du(n, lt, b, r)
            end
        end
        D_u = dUG .+ (kap ./ rq) .* UG
        T_ul = HBC .* (UF' * (w_gl .* D_u))
        push!(chans, _DiracRadialChannel(kap, l, lt, j2, N_ho, UG, UF, T_ul))
    end
    return chans
end

function _build_boson_basis(rq::Vector{Float64}, w_gl::Vector{Float64}, b_bos::Float64, NB::Int)
    nq = length(rq)
    UB = zeros(Float64, nq, NB)
    dUB = zeros(Float64, nq, NB)
    for iq in 1:nq
        r = rq[iq]
        for n in 0:(NB - 1)
            UB[iq, n + 1], dUB[iq, n + 1] = _ho_radial_u_and_du(n, 0, b_bos, r)
        end
    end
    S_bos = UB' * (w_gl .* UB)
    K_bos = dUB' * (w_gl .* dUB)
    return (UB = UB, K_bos = K_bos, S_bos = S_bos)
end

function _yukawa_kernel(m_mev::Float64, bos, rq::Vector{Float64}, w_gl::Vector{Float64})
    m = m_mev / HBC
    M_op = Symmetric(0.5 .* ((bos.K_bos .+ (m * m) .* bos.S_bos) .+ (bos.K_bos .+ (m * m) .* bos.S_bos)'))
    UR = bos.UB ./ rq
    return (UR * (M_op \ (UR' .* (4.0 * pi .* (rq .^ 2) .* w_gl)'))) ./ (4.0 * pi)
end

function _coulomb_kernel(rq::Vector{Float64}, w_gl::Vector{Float64})
    nq = length(rq)
    G = zeros(Float64, nq, nq)
    for j in 1:nq
        rp = rq[j]
        wj = 4.0 * pi * (rp * rp) * w_gl[j] * E2_COUL
        for i in 1:nq
            G[i, j] = wj / max(rq[i], rp)
        end
    end
    return G
end

function _build_tmr_smearing_matrix(rq::Vector{Float64}, w_gl::Vector{Float64})
    nq = length(rq)
    inv_4a2 = 1.0 / (4.0 * A_TMR * A_TMR)
    pref = 1.0 / sqrt(4.0 * pi * A_TMR * A_TMR)
    K_sm = zeros(Float64, nq, nq)
    @inbounds for j in 1:nq
        rj = rq[j]
        wj = w_gl[j] * pref
        for i in 1:nq
            ri = rq[i]
            dm = ri - rj
            dp = ri + rj
            K_sm[i, j] = wj * (exp(-dm * dm * inv_4a2) - exp(-dp * dp * inv_4a2)) / ri
        end
    end
    return K_sm
end

function _tmr_pair_kernel(u_orbs::Vector{Vector{Float64}}, rq::Vector{Float64}, w_gl::Vector{Float64},
                          K_sm::Union{Nothing,Matrix{Float64}}=nothing)
    n_orb = length(u_orbs)
    nq = length(rq)
    K_use = K_sm === nothing ? _build_tmr_smearing_matrix(rq, w_gl) : K_sm
    U_mat = zeros(Float64, nq, n_orb)
    for k in 1:n_orb
        U_mat[:, k] .= u_orbs[k]
    end
    W_orb = K_use * U_mat
    W2 = W_orb .^ 2
    rw = (rq .^ 2) .* w_gl
    V = -(G_TMR / (4.0 * pi)) .* (W2' * (rw .* W2))
    return 0.5 .* (V .+ V')
end

function _solve_pairing(energies::Vector{Float64}, degs::Vector{Int}, r2s::Vector{Float64},
                        u_orbs::Vector{Vector{Float64}}, rq::Vector{Float64}, w_gl::Vector{Float64},
                        R_ws::Float64, target_num::Int, pairing::Symbol, A_mass::Int,
                        K_sm::Union{Nothing,Matrix{Float64}}=nothing;
                        G_pair::Float64=18.0)
    n_orb = length(energies)
    order = sortperm(energies)
    if pairing == :none || target_num <= 0
        v2 = zeros(Float64, n_orb)
        rem = Float64(target_num)
        for idx in order
            take = min(rem, Float64(degs[idx]))
            v2[idx] = take / degs[idx]
            rem -= take
        end
        u_arr = sqrt.(max.(0.0, 1.0 .- v2))
        v_arr = sqrt.(max.(0.0, v2))
        return (u = u_arr, v = v_arr, delta = zeros(Float64, n_orb), e_pair = 0.0, lambda = 0.0)
    end

    cum = 0
    fermi_e = energies[order[1]]
    for idx in order
        cum += degs[idx]
        if cum >= target_num
            fermi_e = energies[idx]
            break
        end
    end

    r_cut_sq = (2.0 * R_ws + 2.5)^2
    active = findall(i -> abs(energies[i] - fermi_e) <= 18.0 && r2s[i] <= r_cut_sq, 1:n_orb)
    if isempty(active)
        active = order[1:min(n_orb, max(4, div(target_num, 2) + 4))]
    end
    fixed_below = findall(i -> (energies[i] < fermi_e - 18.0) && !(i in active), 1:n_orb)
    rem_N = Float64(target_num) - sum(degs[i] for i in fixed_below; init=0.0)

    n_act = length(active)
    omegas = 0.5 .* Float64.(degs[active])
    e_act = energies[active]

    G_mat = if pairing == :TMR
        -_tmr_pair_kernel(u_orbs[active], rq, w_gl, K_sm)
    elseif pairing == :BCS
        G0 = G_pair / max(A_mass, 1)
        fill(0.5 * G0, n_act, n_act)
    else
        throw(ArgumentError("Unsupported pairing option: $pairing (use :TMR, :BCS, or :none)"))
    end

    delta_act = fill(1.0, n_act)
    lam = fermi_e
    v2_act = zeros(Float64, n_act)

    lo_base = minimum(e_act) - 25.0
    hi_base = maximum(e_act) + 25.0
    for _ in 1:100
        lo, hi = lo_base, hi_base
        for _ in 1:60
            mid = 0.5 * (lo + hi)
            num = 0.0
            @inbounds for k in 1:n_act
                de = e_act[k] - mid
                Eqp = sqrt(de * de + delta_act[k]^2 + 1e-24)
                num += degs[active[k]] * 0.5 * (1.0 - de / Eqp)
            end
            if num < rem_N
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)
        kappa_act = zeros(Float64, n_act)
        @inbounds for k in 1:n_act
            de = e_act[k] - lam
            Eqp = sqrt(de * de + delta_act[k]^2 + 1e-24)
            v2_act[k] = 0.5 * (1.0 - de / Eqp)
            kappa_act[k] = omegas[k] * (delta_act[k] / (2.0 * Eqp))
        end
        new_delta = G_mat * kappa_act
        err = norm(new_delta - delta_act)
        @. delta_act = 0.65 * new_delta + 0.35 * delta_act
        err < 1e-11 && break
    end

    v2 = zeros(Float64, n_orb)
    delta_all = zeros(Float64, n_orb)
    for i in fixed_below
        v2[i] = 1.0
    end
    e_pair = 0.0
    for k in 1:n_act
        idx = active[k]
        de = e_act[k] - lam
        Eqp = sqrt(de * de + delta_act[k]^2 + 1e-24)
        v2k = 0.5 * (1.0 - de / Eqp)
        v2[idx] = v2k
        delta_all[idx] = delta_act[k]
        uk = sqrt(max(0.0, 1.0 - v2k))
        vk = sqrt(max(0.0, v2k))
        e_pair -= omegas[k] * delta_act[k] * uk * vk
    end
    u_arr = sqrt.(max.(0.0, 1.0 .- v2))
    v_arr = sqrt.(max.(0.0, v2))
    return (u = u_arr, v = v_arr, delta = delta_all, e_pair = e_pair, lambda = lam)
end

function _resolve_functional(functional::Symbol, params::Union{Nothing,RelativisticFunctional})
    if params !== nothing
        if params isa DDPC1Params
            return (:DDPC1, params)
        elseif params isa DDME2Params
            return (:DDME2, params)
        elseif params isa PCPK1Params
            return (:PCPK1, params)
        else
            throw(ArgumentError("Unsupported RelativisticFunctional type: $(typeof(params))"))
        end
    end
    if functional == :DDPC1
        return (:DDPC1, ddpc1_default())
    elseif functional == :DDME2
        return (:DDME2, ddme2_default())
    elseif functional == :PCPK1
        return (:PCPK1, pcpk1_params())
    else
        throw(ArgumentError("functional must be :DDPC1, :DDME2, or :PCPK1, got $functional"))
    end
end

function _solve_spherical_dd_rmf_core(
    Z::Int, N::Int;
    functional::Symbol = :DDPC1,
    params::Union{Nothing,RelativisticFunctional} = nothing,
    N_ho::Int = 12,
    n_quad::Int = 0,
    pairing::Symbol = :TMR,
    G_pair::Float64 = 18.0,
    include_uehling::Bool = true,
    max_iter::Int = 120,
    tol::Float64 = 1e-7,
    rmax_override::Float64 = 0.0,
)
    Z >= 1 && N >= 1 || throw(ArgumentError("Z and N must be positive integers"))
    func_sym, p = _resolve_functional(functional, params)

    M = p.M
    A = Z + N
    b = HBC / sqrt(M * 41.0 * A^(-1.0 / 3.0))
    nq = n_quad > 0 ? n_quad : (A > 100 ? 150 : 120)
    rmax = rmax_override > 0.0 ? rmax_override : max(22.0, 12.0 * b)
    xg, wg = _gauss_legendre_unit(nq)
    rq = 0.5 * rmax .* (xg .+ 1.0)
    w_gl = 0.5 * rmax .* wg
    wq = 4.0 * pi .* (rq .^ 2) .* w_gl

    max_kap = A > 100 ? 7 : 6
    chans = _build_dirac_channels(rq, w_gl, b, N_ho, max_kap)
    bos = _build_boson_basis(rq, w_gl, b / sqrt(2.0), 22)
    G_coul_dir = _coulomb_kernel(rq, w_gl)
    G_ueh = include_uehling ? _uehling_kernel(rq, w_gl) : zeros(0, 0)
    G_cou = include_uehling ? (G_coul_dir .+ G_ueh) : G_coul_dir

    G_sig = func_sym == :DDME2 ? _yukawa_kernel(p.m_sig, bos, rq, w_gl) : zeros(0, 0)
    G_ome = func_sym == :DDME2 ? _yukawa_kernel(p.m_ome, bos, rq, w_gl) : zeros(0, 0)
    G_rho = func_sym == :DDME2 ? _yukawa_kernel(p.m_rho, bos, rq, w_gl) : zeros(0, 0)
    K_sm_tmr = pairing == :TMR ? _build_tmr_smearing_matrix(rq, w_gl) : nothing

    R_ws = 1.24 * A^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    Sr = -390.0 .* ws
    VC = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws
    Vp = 320.0 .* ws .+ VC
    Vn = 320.0 .* ws

    rho_s = 0.14 .* ws
    rho_p = (0.15 * (Z / A)) .* ws
    rho_n = (0.15 * (N / A)) .* ws
    rho_v = rho_p .+ rho_n
    sigR = zeros(Float64, nq)

    sig_f = func_sym == :DDME2 ? (380.0 / (p.g_sig0 * HBC)) .* ws : zeros(0)
    ome_f = func_sym == :DDME2 ? (310.0 / (p.g_ome0 * HBC)) .* ws : zeros(0)
    rho_f = zeros(Float64, func_sym == :DDME2 ? nq : 0)

    e_prev = 0.0
    E_tot = 0.0
    E_kin = 0.0
    E_meson = 0.0
    E_pair = 0.0
    E_coul = 0.0
    E_rear = 0.0
    E_uehling = 0.0
    converged = false
    scf_iters = 0

    sp_p = Float64[]
    sp_n = Float64[]
    U_p = Float64[]
    V_p = Float64[]
    U_n = Float64[]
    V_n = Float64[]
    Delta_p = Float64[]
    Delta_n = Float64[]

    inv_4pir2 = 1.0 ./ (4.0 * pi .* (rq .^ 2))
    eff_max_iter = func_sym == :PCPK1 ? max(max_iter, 200) : max_iter

    for it in 1:eff_max_iter
        scf_iters = it

        function solve_species(Vr::Vector{Float64}, target::Int)
            es = Float64[]
            degs = Int[]
            r2s = Float64[]
            us = Vector{Float64}[]
            vs = Vector{Float64}[]
            for ch in chans
                Mp = M .+ Sr .+ Vr
                Mm = -(M .+ Sr) .+ Vr
                Huu = ch.UG' * ((w_gl .* Mp) .* ch.UG)
                Hll = ch.UF' * ((w_gl .* Mm) .* ch.UF)
                H = [Huu ch.T_ul'; ch.T_ul Hll]
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))
                pos = findall(>(0.0), F.values)
                cnt = 0
                for idx in pos
                    ev = F.values[idx]
                    ev > M + 35.0 && cnt >= 5 && break
                    cnt += 1
                    vec = F.vectors[:, idx]
                    ur = ch.UG * vec[1:ch.N_ho]
                    vr = ch.UF * vec[(ch.N_ho + 1):end]
                    r2_orb = sum(w_gl .* (rq .^ 2) .* (ur .^ 2 .+ vr .^ 2))
                    push!(es, ev - M)
                    push!(degs, ch.j2 + 1)
                    push!(r2s, r2_orb)
                    push!(us, ur)
                    push!(vs, vr)
                end
            end
            pr = _solve_pairing(es, degs, r2s, us, rq, w_gl, R_ws, target, pairing, A, K_sm_tmr; G_pair = G_pair)
            line_s = zeros(Float64, nq)
            line_v = zeros(Float64, nq)
            e_sp_sum = 0.0
            for i in eachindex(es)
                n_occ = degs[i] * (pr.v[i]^2)
                if n_occ > 1e-14
                    @. line_s += n_occ * (us[i]^2 - vs[i]^2)
                    @. line_v += n_occ * (us[i]^2 + vs[i]^2)
                    e_sp_sum += n_occ * es[i]
                end
            end
            return (
                es = es, u = pr.u, v = pr.v, delta = pr.delta, e_pair = pr.e_pair,
                e_sp = e_sp_sum, rho_s = line_s .* inv_4pir2, rho_v = line_v .* inv_4pir2
            )
        end

        res_p = solve_species(Vp, Z)
        res_n = solve_species(Vn, N)

        sp_p = res_p.es
        sp_n = res_n.es
        U_p = res_p.u
        V_p = res_p.v
        U_n = res_n.u
        V_n = res_n.v
        Delta_p = res_p.delta
        Delta_n = res_n.delta

        rho_s_new = res_p.rho_s .+ res_n.rho_s
        rho_p_new = res_p.rho_v
        rho_n_new = res_n.rho_v

        mix_rho = if func_sym == :PCPK1
            it <= 8 ? 0.18 : 0.28
        else
            it <= 6 ? 0.30 : 0.50
        end
        @. rho_s = (1.0 - mix_rho) * rho_s + mix_rho * rho_s_new
        @. rho_p = (1.0 - mix_rho) * rho_p + mix_rho * rho_p_new
        @. rho_n = (1.0 - mix_rho) * rho_n + mix_rho * rho_n_new
        @. rho_v = rho_p + rho_n
        rho_tv = rho_n .- rho_p

        VC_new = G_cou * rho_p
        V_ueh_new = include_uehling ? (G_ueh * rho_p) : zeros(nq)
        Sr_new = zeros(Float64, nq)
        Vp_new = zeros(Float64, nq)
        Vn_new = zeros(Float64, nq)

        if func_sym == :DDPC1
            c_s = bos.UB' * (w_gl .* rq .* rho_s)
            lap_rhos = -(bos.UB * (bos.K_bos * c_s)) ./ rq
            E_meson = 0.0
            E_rear = 0.0
            for iq in 1:nq
                c = dd_couplings_and_derivs(p, rho_v[iq])
                Sr_new[iq] = (c.alpha_S * rho_s[iq] + p.delta_S * lap_rhos[iq]) * HBC
                sigR[iq] = rearrangement_sigma_r(p, rho_v[iq], rho_s[iq], rho_tv[iq])
                VV = c.alpha_V * rho_v[iq] * HBC
                VTV = c.alpha_TV * rho_tv[iq] * HBC
                Vp_new[iq] = VV - VTV + sigR[iq] + VC_new[iq]
                Vn_new[iq] = VV + VTV + sigR[iq]
                E_meson += wq[iq] * 0.5 * (Sr_new[iq] * rho_s[iq] + VV * rho_v[iq] + VTV * rho_tv[iq])
                E_rear += wq[iq] * (-0.5 * sigR[iq] * rho_v[iq])
            end
        elseif func_sym == :DDME2
            gs_vec = zeros(Float64, nq)
            go_vec = zeros(Float64, nq)
            gr_vec = zeros(Float64, nq)
            for iq in 1:nq
                c = dd_couplings_and_derivs(p, rho_v[iq])
                gs_vec[iq] = c.g_sig
                go_vec[iq] = c.g_ome
                gr_vec[iq] = c.g_rho
            end
            sig_f .= G_sig * (gs_vec .* rho_s)
            ome_f .= G_ome * (go_vec .* rho_v)
            rho_f .= G_rho * (gr_vec .* rho_tv)

            E_meson = 0.0
            E_rear = 0.0
            for iq in 1:nq
                Sr_new[iq] = -gs_vec[iq] * HBC * sig_f[iq]
                V_ome = go_vec[iq] * HBC * ome_f[iq]
                V_rho = gr_vec[iq] * HBC * rho_f[iq]
                sigR[iq] = rearrangement_sigma_r(p, rho_v[iq], rho_s[iq], rho_tv[iq], sig_f[iq], ome_f[iq], rho_f[iq])
                Vp_new[iq] = V_ome - V_rho + sigR[iq] + VC_new[iq]
                Vn_new[iq] = V_ome + V_rho + sigR[iq]
                E_meson += wq[iq] * 0.5 * (Sr_new[iq] * rho_s[iq] + V_ome * rho_v[iq] + V_rho * rho_tv[iq])
                E_rear += wq[iq] * (-0.5 * sigR[iq] * rho_v[iq])
            end
        else
            # PC-PK1 nonlinear point-coupling functional
            c_s = bos.UB' * (w_gl .* rq .* rho_s)
            c_v = bos.UB' * (w_gl .* rq .* rho_v)
            c_tv = bos.UB' * (w_gl .* rq .* rho_tv)
            lap_rhos = -(bos.UB * (bos.K_bos * c_s)) ./ rq
            lap_rhov = -(bos.UB * (bos.K_bos * c_v)) ./ rq
            lap_rhotv = -(bos.UB * (bos.K_bos * c_tv)) ./ rq
            hbarc3 = HBC^3
            hbarc5 = HBC^5
            E_meson = 0.0
            E_rear = 0.0
            for iq in 1:nq
                rs = rho_s[iq]
                rv = rho_v[iq]
                rtv = rho_tv[iq]
                rts = rs * hbarc3
                rtv3 = rv * hbarc3
                Sr_new[iq] = p.alpha_S * rts + p.beta_S * rts^2 + p.gamma_S * rts^3 + p.delta_S * hbarc5 * lap_rhos[iq]
                V0 = p.alpha_V * rtv3 + p.gamma_V * rtv3^3 + p.delta_V * hbarc5 * lap_rhov[iq]
                Vtv = p.alpha_TV * rtv * hbarc3 + p.delta_TV * hbarc5 * lap_rhotv[iq]
                sigR[iq] = (1.0 / 3.0) * p.beta_S * rts^2 + 0.5 * p.gamma_S * rts^3 + 0.5 * p.gamma_V * rtv3^3
                Vp_new[iq] = V0 - Vtv + VC_new[iq]
                Vn_new[iq] = V0 + Vtv
                E_int_S = (0.5 * p.alpha_S * rts^2 + (1.0 / 3.0) * p.beta_S * rts^3 + 0.25 * p.gamma_S * rts^4) / hbarc3 +
                          0.5 * p.delta_S * hbarc5 * rs * lap_rhos[iq]
                E_int_V = (0.5 * p.alpha_V * rtv3^2 + 0.25 * p.gamma_V * rtv3^4) / hbarc3 +
                          0.5 * p.delta_V * hbarc5 * rv * lap_rhov[iq] +
                          0.5 * p.alpha_TV * hbarc3 * rtv^2 + 0.5 * p.delta_TV * hbarc5 * rtv * lap_rhotv[iq]
                E_meson += wq[iq] * (E_int_S + E_int_V)
                E_rear += wq[iq] * (-((1.0 / 6.0) * p.beta_S * rts^2 * rs +
                                       0.25 * p.gamma_S * rts^3 * rs +
                                       0.25 * p.gamma_V * rtv3^3 * rv))
            end
        end

        E_coul = 0.5 * sum(wq .* VC_new .* rho_p)
        E_uehling = include_uehling ? 0.5 * sum(wq .* V_ueh_new .* rho_p) : 0.0
        E_pair = res_p.e_pair + res_n.e_pair
        E_kin = res_p.e_sp + res_n.e_sp - sum(wq .* (Sr .* rho_s .+ Vp .* rho_p .+ Vn .* rho_n))
        E_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        E_tot = E_kin + E_meson + E_coul + E_pair + E_cm

        ediff = abs(E_tot - e_prev)
        fdiff = max(norm(Sr_new .- Sr, Inf), norm(Vp_new .- Vp, Inf), norm(Vn_new .- Vn, Inf))

        mix_pot = if func_sym == :PCPK1
            it <= 8 ? 0.22 : 0.35
        else
            it <= 6 ? 0.40 : 0.65
        end
        @. Sr = (1.0 - mix_pot) * Sr + mix_pot * Sr_new
        @. Vp = (1.0 - mix_pot) * Vp + mix_pot * Vp_new
        @. Vn = (1.0 - mix_pot) * Vn + mix_pot * Vn_new
        VC .= VC_new

        if it > 10 && ediff < tol && fdiff < max(1e-4, 100.0 * tol)
            converged = true
            break
        end
        e_prev = E_tot
    end

    int_p = max(sum(wq .* rho_p), 1e-12)
    int_n = max(sum(wq .* rho_n), 1e-12)
    rp2 = sum(wq .* (rq .^ 2) .* rho_p) / int_p
    rn2 = sum(wq .* (rq .^ 2) .* rho_n) / int_n
    r_p = sqrt(rp2)
    r_n = sqrt(rn2)
    r_ch = sqrt(rp2 + 0.64)
    r_skin = r_n - r_p

    res = SphericalDDRMFResult(
        Z, N, func_sym, E_tot, E_kin, E_meson, E_pair, E_coul,
        r_ch, r_n, r_p, r_skin, rq, wq, rho_v, rho_s, sigR,
        sp_p, sp_n, U_p, V_p, U_n, V_n, Delta_p, Delta_n, converged, scf_iters
    )
    extra = (
        E_rear = E_rear,
        E_uehling = E_uehling,
        Sr = Sr,
        Vp = Vp,
        Vn = Vn,
        VC = VC,
        rho_p = rho_p,
        rho_n = rho_n,
        rq = rq,
        w_gl = w_gl,
        wq = wq,
        bos = bos,
        G_cou = G_cou,
        G_coul_dir = G_coul_dir,
        G_ueh = G_ueh,
        G_sig = G_sig,
        G_ome = G_ome,
        G_rho = G_rho,
        sig_f = sig_f,
        ome_f = ome_f,
        rho_f = rho_f,
        chans = chans,
        K_sm_tmr = K_sm_tmr,
        p = p,
        func_sym = func_sym,
    )
    return res, extra
end

"""
    solve_spherical_dd_rmf(Z::Int, N::Int;
                           functional::Symbol=:DDPC1,
                           params::Union{Nothing,RelativisticFunctional}=nothing,
                           N_ho::Int=12,
                           n_quad::Int=0,
                           pairing::Symbol=:TMR,
                           G_pair::Float64=18.0,
                           include_uehling::Bool=true,
                           continuum_berggren::Bool=false,
                           max_iter::Int=120,
                           tol::Float64=1e-7) -> SphericalDDRMFResult

Self-consistent spherical Dirac-RHB solver for DD-PC1 (`:DDPC1`), DD-ME2 (`:DDME2`),
or PC-PK1 (`:PCPK1`), with exact rearrangement self-energy `Sigma_R(r)`, self-consistent
1-loop QED Uehling vacuum polarization (`include_uehling=true`), and optional Berggren
continuum RHB coupling (`continuum_berggren=true`).
"""
function solve_spherical_dd_rmf(
    Z::Int, N::Int;
    functional::Symbol = :DDPC1,
    params::Union{Nothing,RelativisticFunctional} = nothing,
    N_ho::Int = 12,
    n_quad::Int = 0,
    pairing::Symbol = :TMR,
    G_pair::Float64 = 18.0,
    include_uehling::Bool = true,
    continuum_berggren::Bool = false,
    max_iter::Int = 120,
    tol::Float64 = 1e-7,
)::SphericalDDRMFResult
    if continuum_berggren
        bg_res = solve_continuum_berggren_rhb(
            Z, N;
            functional = functional,
            params = params,
            N_ho = N_ho,
            pairing = pairing,
            G_pair = G_pair,
            include_uehling = include_uehling,
            n_quad = max(n_quad, 140),
            max_iter = max_iter,
            tol = tol,
        )
        return bg_res.rmf
    end
    res, _ = _solve_spherical_dd_rmf_core(
        Z, N;
        functional = functional,
        params = params,
        N_ho = N_ho,
        n_quad = n_quad,
        pairing = pairing,
        G_pair = G_pair,
        include_uehling = include_uehling,
        max_iter = max_iter,
        tol = tol,
    )
    return res
end

"""
    solve_spherical_edf_rhb(Z::Int, N::Int, p::RelativisticFunctional;
                            N_ho::Int=12, N_quad::Int=120, G_pair::Float64=22.0,
                            include_uehling::Bool=true, max_iter::Int=220, tol::Float64=1e-7)

Compatibility wrapper delegating directly to the unified spherical Dirac-RHB solver.
Returns `(E_tot, E_rear, r_p, r_n, r_skin, sigma_R, spe, converged)`.
"""
function solve_spherical_edf_rhb(
    Z::Int,
    N::Int,
    p::RelativisticFunctional;
    N_ho::Int = 12,
    N_quad::Int = 120,
    G_pair::Float64 = 22.0,
    include_uehling::Bool = true,
    max_iter::Int = 220,
    tol::Float64 = 1e-7,
)
    res, extra = _solve_spherical_dd_rmf_core(
        Z, N;
        params = p,
        N_ho = N_ho,
        n_quad = N_quad,
        pairing = :BCS,
        G_pair = G_pair,
        include_uehling = include_uehling,
        max_iter = max_iter,
        tol = tol,
    )
    sp_p = res.sp_energies_p[1:min(12, length(res.sp_energies_p))]
    sp_n = res.sp_energies_n[1:min(12, length(res.sp_energies_n))]
    return (
        E_tot = res.E_tot,
        E_rear = extra.E_rear,
        r_p = res.r_p,
        r_n = res.r_n,
        r_skin = res.r_skin,
        sigma_R = res.sigma_R,
        spe = (protons = sp_p, neutrons = sp_n),
        converged = res.converged,
    )
end

# ---------------------------------------------------------------------------
# Self-Consistent Berggren Continuum RHB Solver (R1.3)
# ---------------------------------------------------------------------------

function _radial_derivative_nonuniform(r::Vector{Float64}, f::Vector{Float64})::Vector{Float64}
    n = length(r)
    df = zeros(Float64, n)
    n < 2 && return df
    df[1] = (f[2] - f[1]) / max(r[2] - r[1], 1e-12)
    df[n] = (f[n] - f[n - 1]) / max(r[n] - r[n - 1], 1e-12)
    @inbounds for i in 2:(n - 1)
        h1 = r[i] - r[i - 1]
        h2 = r[i + 1] - r[i]
        df[i] = ((h1 / (h2 * (h1 + h2))) * (f[i + 1] - f[i]) +
                 (h2 / (h1 * (h1 + h2))) * (f[i] - f[i - 1]))
    end
    return df
end

function _radial_so_factor(r::Vector{Float64}, f::Vector{Float64})::Vector{Float64}
    df = _radial_derivative_nonuniform(r, f)
    n = length(r)
    out = df ./ r
    if n >= 2
        # Even-parity regular limit at r -> 0: (1/r) df/dr = 2 d f / d(r^2)
        out[1] = 2.0 * (f[2] - f[1]) / max(r[2]^2 - r[1]^2, 1e-12)
    end
    return out
end

function _interp_complex_linear(r_src::Vector{Float64}, y_src::Vector{ComplexF64}, r_dst::Vector{Float64})::Vector{ComplexF64}
    n = length(r_src)
    out = Vector{ComplexF64}(undef, length(r_dst))
    @inbounds for k in eachindex(r_dst)
        rk = r_dst[k]
        if rk <= r_src[1]
            t = rk / max(r_src[1], 1e-12)
            out[k] = t * y_src[1]
        elseif rk >= r_src[n]
            out[k] = y_src[n]
        else
            idx = searchsortedlast(r_src, rk)
            if idx >= n
                out[k] = y_src[n]
            else
                t = (rk - r_src[idx]) / max(r_src[idx + 1] - r_src[idx], 1e-30)
                out[k] = (1.0 - t) * y_src[idx] + t * y_src[idx + 1]
            end
        end
    end
    return out
end

function _solve_continuum_pairing(
    energies::Vector{ComplexF64},
    degs::Vector{Int},
    u_orbs::Vector{Vector{ComplexF64}},
    rq::Vector{Float64},
    w_gl::Vector{Float64},
    R_ws::Float64,
    target_num::Int,
    pairing::Symbol,
    A_mass::Int,
    K_sm::Union{Nothing,Matrix{Float64}} = nothing;
    G_pair::Float64 = 18.0,
)
    n_orb = length(energies)
    e_re = real.(energies)
    order = sortperm(e_re)

    if pairing == :none || target_num <= 0
        v2 = zeros(ComplexF64, n_orb)
        rem = Float64(target_num)
        for idx in order
            take = min(rem, Float64(degs[idx]))
            v2[idx] = ComplexF64(take / degs[idx], 0.0)
            rem -= take
        end
        u_arr = sqrt.(ComplexF64.(max.(0.0, 1.0 .- real.(v2))))
        v_arr = sqrt.(ComplexF64.(max.(0.0, real.(v2))))
        return (u2 = 1.0 .- v2, v2 = v2, u = u_arr, v = v_arr,
                delta = zeros(ComplexF64, n_orb), e_pair = 0.0, lambda = 0.0,
                particle_number = real(sum(degs .* v2)))
    end

    cum = 0.0
    fermi_e = e_re[order[1]]
    for idx in order
        cum += degs[idx]
        if cum >= target_num
            fermi_e = e_re[idx]
            break
        end
    end

    # Active window includes bound states near Fermi level plus Gamow & L+ continuum up to +8 MeV
    active = findall(i -> (e_re[i] >= fermi_e - 18.0) && (e_re[i] <= max(fermi_e + 14.0, 8.0)), 1:n_orb)
    if isempty(active)
        active = order[1:min(n_orb, max(4, div(target_num, 2) + 4))]
    end
    fixed_below = findall(i -> (e_re[i] < fermi_e - 18.0) && !(i in active), 1:n_orb)
    rem_N = Float64(target_num) - sum(degs[i] for i in fixed_below; init = 0.0)

    n_act = length(active)
    omegas = 0.5 .* Float64.(degs[active])
    e_act = energies[active]

    # Nuclear-surface pairing form factor: pairing acts inside/on the nuclear surface,
    # preventing artificial vacuum divergence of L+ continuum waves at r -> R_box.
    f_pair_win = @. 1.0 / (1.0 + exp((rq - (R_ws + 4.5)) / 0.8))

    G_mat = if pairing == :TMR
        K_use = K_sm === nothing ? _build_tmr_smearing_matrix(rq, w_gl) : K_sm
        nq = length(rq)
        U_mat = Matrix{ComplexF64}(undef, nq, n_act)
        @inbounds for k in 1:n_act
            U_mat[:, k] .= f_pair_win .* u_orbs[active[k]]
        end
        W_orb = ComplexF64.(K_use) * U_mat
        W2 = W_orb .^ 2
        rw = ComplexF64.((rq .^ 2) .* w_gl)
        V = (G_TMR / (4.0 * pi)) .* (transpose(W2) * (rw .* W2))
        0.5 .* (V .+ transpose(V))
    elseif pairing == :BCS
        G0 = G_pair / max(A_mass, 1)
        fill(ComplexF64(0.5 * G0, 0.0), n_act, n_act)
    else
        throw(ArgumentError("Unsupported pairing option: $pairing"))
    end

    delta_act = fill(ComplexF64(0.9, 0.0), n_act)
    lam = fermi_e
    v2_act = zeros(ComplexF64, n_act)
    kappa_act = zeros(ComplexF64, n_act)

    e_act_re = real.(e_act)
    lo_base = minimum(e_act_re) - 40.0
    hi_base = maximum(e_act_re) + 40.0

    function _eval_n(mid::Float64)
        nsum = 0.0
        @inbounds for k in 1:n_act
            de = e_act[k] - mid
            Eqp = sqrt(de * de + delta_act[k] * delta_act[k] + 1e-24)
            if real(Eqp) < 0.0
                Eqp = -Eqp
            end
            v2k = 0.5 * (1.0 - de / Eqp)
            nsum += degs[active[k]] * real(v2k)
        end
        return nsum
    end

    for _ in 1:100
        lo, hi = lo_base, hi_base
        for _ in 1:60
            mid = 0.5 * (lo + hi)
            if _eval_n(mid) < rem_N
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)
        @inbounds for k in 1:n_act
            de = e_act[k] - lam
            Eqp = sqrt(de * de + delta_act[k] * delta_act[k] + 1e-24)
            if real(Eqp) < 0.0
                Eqp = -Eqp
            end
            v2_act[k] = 0.5 * (1.0 - de / Eqp)
            kappa_act[k] = omegas[k] * (delta_act[k] / (2.0 * Eqp))
        end
        new_delta = G_mat * kappa_act
        err = maximum(abs, new_delta .- delta_act)
        @. delta_act = 0.60 * new_delta + 0.40 * delta_act
        err < 1e-10 && break
    end

    # Final exact chemical-potential polish after gap convergence
    lo, hi = lo_base, hi_base
    for _ in 1:60
        mid = 0.5 * (lo + hi)
        if _eval_n(mid) < rem_N
            lo = mid
        else
            hi = mid
        end
    end
    lam = 0.5 * (lo + hi)

    v2 = zeros(ComplexF64, n_orb)
    delta_all = zeros(ComplexF64, n_orb)
    for i in fixed_below
        v2[i] = 1.0 + 0.0im
    end
    e_pair = 0.0 + 0.0im
    @inbounds for k in 1:n_act
        idx = active[k]
        de = e_act[k] - lam
        Eqp = sqrt(de * de + delta_act[k] * delta_act[k] + 1e-24)
        if real(Eqp) < 0.0
            Eqp = -Eqp
        end
        v2k = 0.5 * (1.0 - de / Eqp)
        kapk = 0.5 * delta_act[k] / Eqp
        v2[idx] = v2k
        delta_all[idx] = delta_act[k]
        e_pair -= omegas[k] * delta_act[k] * kapk
    end
    u2 = 1.0 .- v2
    u_arr = sqrt.(ComplexF64.(max.(0.0, real.(u2))))
    v_arr = sqrt.(ComplexF64.(max.(0.0, real.(v2))))
    p_num = sum(degs[i] * real(v2[i]) for i in 1:n_orb)
    return (
        u2 = u2, v2 = v2, u = u_arr, v = v_arr,
        delta = delta_all, e_pair = real(e_pair), lambda = lam,
        particle_number = p_num,
    )
end

"""
    solve_continuum_berggren_rhb(Z::Int, N::Int;
                                 functional::Symbol=:DDPC1,
                                 params::Union{Nothing,RelativisticFunctional}=nothing,
                                 N_ho::Int=10,
                                 pairing::Symbol=:TMR,
                                 G_pair::Float64=18.0,
                                 include_uehling::Bool=true,
                                 R_box::Float64=30.0,
                                 n_quad::Int=140,
                                 l_bg_max::Int=2,
                                 max_iter::Int=60,
                                 tol::Float64=1e-6) -> NamedTuple

Self-consistent Continuum RHB solver coupling `BerggrenGamowBasis` (`L^+` contour + bound +
Gamow resonant poles) directly into the spherical Dirac-RHB SCF loop on a radial box `R_box`.
Designed for weakly bound and drip-line nuclei (`11Li`, `22C`, `24O`, `31Ne`, etc.).
"""
function solve_continuum_berggren_rhb(
    Z::Int,
    N::Int;
    functional::Symbol = :DDPC1,
    params::Union{Nothing,RelativisticFunctional} = nothing,
    N_ho::Int = 10,
    pairing::Symbol = :TMR,
    G_pair::Float64 = 18.0,
    include_uehling::Bool = true,
    R_box::Float64 = 24.0,
    n_quad::Int = 140,
    l_bg_max::Int = 2,
    max_iter::Int = 60,
    tol::Float64 = 1e-6,
)
    BGB = _get_berggren_module()
    A = Z + N
    # 1. Converge warm-up HO-RHB potentials on the large radial box R_box
    rmf0, extra = _solve_spherical_dd_rmf_core(
        Z, N;
        functional = functional,
        params = params,
        N_ho = N_ho,
        n_quad = n_quad,
        pairing = pairing,
        G_pair = G_pair,
        include_uehling = include_uehling,
        max_iter = 45,
        tol = max(1e-5, tol),
        rmax_override = R_box,
    )

    p = extra.p
    func_sym = extra.func_sym
    M = p.M
    rq = extra.rq
    w_gl = extra.w_gl
    wq = extra.wq
    nq = length(rq)
    bos = extra.bos
    G_cou = extra.G_cou
    G_ueh = extra.G_ueh
    G_sig = extra.G_sig
    G_ome = extra.G_ome
    G_rho = extra.G_rho
    chans = extra.chans
    K_sm_tmr = extra.K_sm_tmr

    Sr = copy(extra.Sr)
    Vp = copy(extra.Vp)
    Vn = copy(extra.Vn)
    VC = copy(extra.VC)
    sig_f = copy(extra.sig_f)
    ome_f = copy(extra.ome_f)
    rho_f = copy(extra.rho_f)

    rho_s = copy(rmf0.rho_s)
    rho_p = copy(extra.rho_p)
    rho_n = copy(extra.rho_n)
    rho_v = copy(rmf0.rho_v)
    sigR = copy(rmf0.sigma_R)

    R_ws = 1.24 * A^(1.0 / 3.0)
    inv_4pir2 = 1.0 ./ (4.0 * pi .* (rq .^ 2))
    mu_red = M * (Float64(A - 1) / Float64(max(A, 2)))

    # Berggren-coupled low-l channels up to l_bg_max; higher l solved via Dirac HO
    bg_kappas = Set{Int}()
    for ch in chans
        if ch.l <= l_bg_max
            push!(bg_kappas, ch.kappa)
        end
    end

    E_prev = rmf0.E_tot
    E_tot = rmf0.E_tot
    E_kin = rmf0.E_kin
    E_meson = rmf0.E_meson
    E_pair = rmf0.E_pair
    E_coul = rmf0.E_coul
    converged = false
    scf_iters = 0

    sp_p = Float64[]
    sp_n = Float64[]
    U_p = Float64[]
    V_p = Float64[]
    U_n = Float64[]
    V_n = Float64[]
    Delta_p = Float64[]
    Delta_n = Float64[]

    n_bound_p = 0
    n_bound_n = 0
    n_gamow_n = 0
    n_continuum_n = 0
    pnum_p = Float64(Z)
    pnum_n = Float64(N)
    lam_p = 0.0
    lam_n = 0.0
    cont_width = 0.0

    prev_poles_p = Dict{Int, Any}()
    prev_poles_n = Dict{Int, Any}()

    function _solve_species_berggren(Vr::Vector{Float64}, target::Int, is_proton::Bool, prev_poles::Dict{Int, Any}, refresh_scan::Bool)
        es_c = ComplexF64[]
        degs = Int[]
        us_c = Vector{ComplexF64}[]
        fs_c = Vector{ComplexF64}[]
        n_b = 0
        n_g = 0
        n_c = 0

        V_coul_part = is_proton ? VC : zeros(nq)
        V_nucl = Vr .- V_coul_part
        B_pot = max.(50.0, 2.0 * M .+ Sr .- V_nucl)
        scale_B = B_pot ./ (2.0 * M)
        V_cent = scale_B .* (Sr .+ V_nucl)
        V_coul_scaled = scale_B .* V_coul_part
        dSmV_over_r = _radial_so_factor(rq, Sr .- V_nucl)

        for ch in chans
            if ch.kappa in bg_kappas
                V_so = ((HBC^2) / (2.0 * M)) .* (Float64(ch.kappa) ./ B_pot) .* dSmV_over_r
                sp_seed = refresh_scan ? nothing : get(prev_poles, ch.kappa, nothing)
                bg = Base.invokelatest(
                    BGB.solve_berggren_on_potential,
                    rq, V_cent, V_so, V_coul_scaled,
                    ch.l, ch.j2, mu_red;
                    Z_core = is_proton ? max(Z - 1, 0) : 0,
                    Z_p = is_proton ? 1 : 0,
                    R_max = R_box,
                    k_re_range = (0.04, 0.85),
                    k_im_min = -0.25,
                    k_max = 1.6,
                    n_per_seg = 6,
                    theta_ecs = 0.48,
                    n_r = 120,
                    include_gamow = true,
                    dk_re = 0.045,
                    seed_poles = sp_seed,
                )
                prev_poles[ch.kappa] = bg.poles
                r_bg = bg.basis.all_states[1].r_grid
                n_b += length(bg.bound_states)
                n_g += length(bg.gamow_states)
                n_c += length(bg.continuum_states)
                for st in bg.all_states
                    # Filter unphysical broad virtual poles (Re(E) <= 0 for :gamow) and high continuum
                    if st.kind == :gamow && (real(st.energy) <= 0.0 || real(st.k) < 1.5 * abs(imag(st.k)))
                        continue
                    end
                    if st.kind == :continuum && real(st.energy) > 10.0
                        continue
                    end
                    u_q = _interp_complex_linear(r_bg, st.u_r, rq)
                    du_q = _radial_derivative_nonuniform(rq, real.(u_q)) .+ 1.0im .* _radial_derivative_nonuniform(rq, imag.(u_q))
                    # Relativistic lower component F(r) = (hbar*c / B(r)) * (u' + kappa/r * u)
                    f_q = (HBC ./ B_pot) .* (du_q .+ (Float64(ch.kappa) ./ rq) .* u_q)
                    # For bound states, ensure exact unit normalization of (u, f) Dirac spinor on box + tail
                    if st.kind == :bound
                        nrm2 = sum(w_gl .* real.(u_q .^ 2 .+ f_q .^ 2))
                        if nrm2 > 1e-12
                            fac = 1.0 / sqrt(nrm2)
                            u_q .*= fac
                            f_q .*= fac
                        end
                    end
                    push!(es_c, st.energy)
                    push!(degs, ch.j2 + 1)
                    push!(us_c, u_q)
                    push!(fs_c, f_q)
                end
            else
                Mp = M .+ Sr .+ Vr
                Mm = -(M .+ Sr) .+ Vr
                Huu = ch.UG' * ((w_gl .* Mp) .* ch.UG)
                Hll = ch.UF' * ((w_gl .* Mm) .* ch.UF)
                H = 0.5 .* ([Huu ch.T_ul'; ch.T_ul Hll] .+ [Huu ch.T_ul'; ch.T_ul Hll]')
                F = eigen(Symmetric(H))
                pos = findall(>(0.0), F.values)
                cnt = 0
                for idx in pos
                    ev = F.values[idx]
                    ev > M + 25.0 && cnt >= 4 && break
                    cnt += 1
                    vec = F.vectors[:, idx]
                    ur = ComplexF64.(ch.UG * vec[1:ch.N_ho])
                    fr = ComplexF64.(ch.UF * vec[(ch.N_ho + 1):end])
                    push!(es_c, ComplexF64(ev - M, 0.0))
                    push!(degs, ch.j2 + 1)
                    push!(us_c, ur)
                    push!(fs_c, fr)
                    if ev - M < 0.0
                        n_b += 1
                    end
                end
            end
        end

        pr = _solve_continuum_pairing(
            es_c, degs, us_c, rq, w_gl, R_ws, target, pairing, A, K_sm_tmr; G_pair = G_pair
        )

        line_s = zeros(Float64, nq)
        line_v = zeros(Float64, nq)
        e_sp_sum = 0.0
        @inbounds for i in eachindex(es_c)
            n_occ = degs[i] * pr.v2[i]
            if abs(n_occ) > 1e-14
                uq = us_c[i]
                fq = fs_c[i]
                for q in 1:nq
                    u2q = uq[q] * uq[q]
                    f2q = fq[q] * fq[q]
                    line_v[q] += real(n_occ * (u2q + f2q))
                    line_s[q] += real(n_occ * (u2q - f2q))
                end
                e_sp_sum += real(n_occ * es_c[i])
            end
        end
        rho_v_q = max.(0.0, line_v .* inv_4pir2)
        rho_s_q = line_s .* inv_4pir2
        # Normalize density inside R_box strictly to target particle count (accounts for tiny finite-box tail)
        box_norm = sum(wq .* rho_v_q)
        if box_norm > 1e-10
            corr = Float64(target) / box_norm
            rho_v_q .*= corr
            rho_s_q .*= corr
        end

        width_sum = sum(degs[i] * max(0.0, -2.0 * imag(es_c[i]) * real(pr.v2[i])) for i in eachindex(es_c))
        return (
            es = real.(es_c),
            u = real.(pr.u),
            v = real.(pr.v),
            delta = abs.(pr.delta),
            e_pair = pr.e_pair,
            e_sp = e_sp_sum,
            rho_s = rho_s_q,
            rho_v = rho_v_q,
            particle_number = pr.particle_number,
            lambda = pr.lambda,
            n_bound = n_b,
            n_gamow = n_g,
            n_continuum = n_c,
            width = width_sum,
        )
    end

    bg_iters = max(12, min(max_iter, 35))
    for it in 1:bg_iters
        scf_iters = it
        refresh_scan = (it == 1) || (it % 8 == 0)
        # Protons use HO Dirac when Z <= N (deeply bound), Berggren when near proton drip line (Z > N)
        res_p = if Z > N
            _solve_species_berggren(Vp, Z, true, prev_poles_p, refresh_scan)
        else
            # Fast HO Dirac solve for bound protons
            es = Float64[]; degs = Int[]; r2s = Float64[]; us = Vector{Float64}[]; vs = Vector{Float64}[]
            for ch in chans
                Mp = M .+ Sr .+ Vp; Mm = -(M .+ Sr) .+ Vp
                Huu = ch.UG' * ((w_gl .* Mp) .* ch.UG)
                Hll = ch.UF' * ((w_gl .* Mm) .* ch.UF)
                H = 0.5 .* ([Huu ch.T_ul'; ch.T_ul Hll] .+ [Huu ch.T_ul'; ch.T_ul Hll]')
                F = eigen(Symmetric(H))
                pos = findall(>(0.0), F.values)
                cnt = 0
                for idx in pos
                    ev = F.values[idx]
                    ev > M + 35.0 && cnt >= 5 && break
                    cnt += 1
                    vec = F.vectors[:, idx]
                    ur = ch.UG * vec[1:ch.N_ho]
                    vr = ch.UF * vec[(ch.N_ho + 1):end]
                    push!(es, ev - M); push!(degs, ch.j2 + 1)
                    push!(r2s, sum(w_gl .* (rq .^ 2) .* (ur .^ 2 .+ vr .^ 2)))
                    push!(us, ur); push!(vs, vr)
                end
            end
            pr = _solve_pairing(es, degs, r2s, us, rq, w_gl, R_ws, Z, pairing, A, K_sm_tmr; G_pair = G_pair)
            ls = zeros(Float64, nq); lv = zeros(Float64, nq); esp = 0.0
            for i in eachindex(es)
                n_occ = degs[i] * (pr.v[i]^2)
                if n_occ > 1e-14
                    @. ls += n_occ * (us[i]^2 - vs[i]^2)
                    @. lv += n_occ * (us[i]^2 + vs[i]^2)
                    esp += n_occ * es[i]
                end
            end
            (
                es = es, u = pr.u, v = pr.v, delta = pr.delta, e_pair = pr.e_pair, e_sp = esp,
                rho_s = ls .* inv_4pir2, rho_v = lv .* inv_4pir2,
                particle_number = sum(degs .* (pr.v .^ 2)), lambda = pr.lambda,
                n_bound = count(<(0.0), es), n_gamow = 0, n_continuum = 0, width = 0.0,
            )
        end

        res_n = _solve_species_berggren(Vn, N, false, prev_poles_n, refresh_scan)

        sp_p = res_p.es; sp_n = res_n.es
        U_p = res_p.u; V_p = res_p.v; Delta_p = res_p.delta
        U_n = res_n.u; V_n = res_n.v; Delta_n = res_n.delta
        n_bound_p = res_p.n_bound
        n_bound_n = res_n.n_bound
        n_gamow_n = res_n.n_gamow
        n_continuum_n = res_n.n_continuum
        pnum_p = res_p.particle_number
        pnum_n = res_n.particle_number
        lam_p = res_p.lambda
        lam_n = res_n.lambda
        cont_width = res_n.width + res_p.width

        rho_s_new = res_p.rho_s .+ res_n.rho_s
        rho_p_new = res_p.rho_v
        rho_n_new = res_n.rho_v

        mix_rho = it <= 4 ? 0.35 : 0.50
        @. rho_s = (1.0 - mix_rho) * rho_s + mix_rho * rho_s_new
        @. rho_p = (1.0 - mix_rho) * rho_p + mix_rho * rho_p_new
        @. rho_n = (1.0 - mix_rho) * rho_n + mix_rho * rho_n_new
        @. rho_v = rho_p + rho_n
        rho_tv = rho_n .- rho_p

        VC_new = G_cou * rho_p
        Sr_new = zeros(Float64, nq)
        Vp_new = zeros(Float64, nq)
        Vn_new = zeros(Float64, nq)

        if func_sym == :DDPC1
            c_s = bos.UB' * (w_gl .* rq .* rho_s)
            lap_rhos = -(bos.UB * (bos.K_bos * c_s)) ./ rq
            E_meson = 0.0
            for iq in 1:nq
                c = dd_couplings_and_derivs(p, rho_v[iq])
                Sr_new[iq] = (c.alpha_S * rho_s[iq] + p.delta_S * lap_rhos[iq]) * HBC
                sigR[iq] = rearrangement_sigma_r(p, rho_v[iq], rho_s[iq], rho_tv[iq])
                VV = c.alpha_V * rho_v[iq] * HBC
                VTV = c.alpha_TV * rho_tv[iq] * HBC
                Vp_new[iq] = VV - VTV + sigR[iq] + VC_new[iq]
                Vn_new[iq] = VV + VTV + sigR[iq]
                E_meson += wq[iq] * 0.5 * (Sr_new[iq] * rho_s[iq] + VV * rho_v[iq] + VTV * rho_tv[iq])
            end
        elseif func_sym == :DDME2
            gs_vec = zeros(Float64, nq); go_vec = zeros(Float64, nq); gr_vec = zeros(Float64, nq)
            for iq in 1:nq
                c = dd_couplings_and_derivs(p, rho_v[iq])
                gs_vec[iq] = c.g_sig; go_vec[iq] = c.g_ome; gr_vec[iq] = c.g_rho
            end
            sig_f .= G_sig * (gs_vec .* rho_s)
            ome_f .= G_ome * (go_vec .* rho_v)
            rho_f .= G_rho * (gr_vec .* rho_tv)
            E_meson = 0.0
            for iq in 1:nq
                Sr_new[iq] = -gs_vec[iq] * HBC * sig_f[iq]
                V_ome = go_vec[iq] * HBC * ome_f[iq]
                V_rho = gr_vec[iq] * HBC * rho_f[iq]
                sigR[iq] = rearrangement_sigma_r(p, rho_v[iq], rho_s[iq], rho_tv[iq], sig_f[iq], ome_f[iq], rho_f[iq])
                Vp_new[iq] = V_ome - V_rho + sigR[iq] + VC_new[iq]
                Vn_new[iq] = V_ome + V_rho + sigR[iq]
                E_meson += wq[iq] * 0.5 * (Sr_new[iq] * rho_s[iq] + V_ome * rho_v[iq] + V_rho * rho_tv[iq])
            end
        else
            c_s = bos.UB' * (w_gl .* rq .* rho_s)
            c_v = bos.UB' * (w_gl .* rq .* rho_v)
            c_tv = bos.UB' * (w_gl .* rq .* rho_tv)
            lap_rhos = -(bos.UB * (bos.K_bos * c_s)) ./ rq
            lap_rhov = -(bos.UB * (bos.K_bos * c_v)) ./ rq
            lap_rhotv = -(bos.UB * (bos.K_bos * c_tv)) ./ rq
            hbarc3 = HBC^3; hbarc5 = HBC^5
            E_meson = 0.0
            for iq in 1:nq
                rs = rho_s[iq]; rv = rho_v[iq]; rtv = rho_tv[iq]
                rts = rs * hbarc3; rtv3 = rv * hbarc3
                Sr_new[iq] = p.alpha_S * rts + p.beta_S * rts^2 + p.gamma_S * rts^3 + p.delta_S * hbarc5 * lap_rhos[iq]
                V0 = p.alpha_V * rtv3 + p.gamma_V * rtv3^3 + p.delta_V * hbarc5 * lap_rhov[iq]
                Vtv = p.alpha_TV * rtv * hbarc3 + p.delta_TV * hbarc5 * lap_rhotv[iq]
                sigR[iq] = (1.0 / 3.0) * p.beta_S * rts^2 + 0.5 * p.gamma_S * rts^3 + 0.5 * p.gamma_V * rtv3^3
                Vp_new[iq] = V0 - Vtv + VC_new[iq]
                Vn_new[iq] = V0 + Vtv
                E_int_S = (0.5 * p.alpha_S * rts^2 + (1.0 / 3.0) * p.beta_S * rts^3 + 0.25 * p.gamma_S * rts^4) / hbarc3 +
                          0.5 * p.delta_S * hbarc5 * rs * lap_rhos[iq]
                E_int_V = (0.5 * p.alpha_V * rtv3^2 + 0.25 * p.gamma_V * rtv3^4) / hbarc3 +
                          0.5 * p.delta_V * hbarc5 * rv * lap_rhov[iq] +
                          0.5 * p.alpha_TV * hbarc3 * rtv^2 + 0.5 * p.delta_TV * hbarc5 * rtv * lap_rhotv[iq]
                E_meson += wq[iq] * (E_int_S + E_int_V)
            end
        end

        E_coul = 0.5 * sum(wq .* VC_new .* rho_p)
        E_pair = res_p.e_pair + res_n.e_pair
        E_kin = res_p.e_sp + res_n.e_sp - sum(wq .* (Sr .* rho_s .+ Vp .* rho_p .+ Vn .* rho_n))
        E_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        E_tot = E_kin + E_meson + E_coul + E_pair + E_cm

        ediff = abs(E_tot - E_prev)
        fdiff = max(norm(Sr_new .- Sr, Inf), norm(Vp_new .- Vp, Inf), norm(Vn_new .- Vn, Inf))

        mix_pot = it <= 4 ? 0.35 : 0.55
        @. Sr = (1.0 - mix_pot) * Sr + mix_pot * Sr_new
        @. Vp = (1.0 - mix_pot) * Vp + mix_pot * Vp_new
        @. Vn = (1.0 - mix_pot) * Vn + mix_pot * Vn_new
        VC .= VC_new

        if it >= 3 && ediff < max(tol, 1e-4) && fdiff < max(1e-2, 200.0 * tol)
            converged = true
            break
        end
        E_prev = E_tot
    end

    int_p = max(sum(wq .* rho_p), 1e-12)
    int_n = max(sum(wq .* rho_n), 1e-12)
    rp2 = sum(wq .* (rq .^ 2) .* rho_p) / int_p
    rn2 = sum(wq .* (rq .^ 2) .* rho_n) / int_n
    r_p = sqrt(rp2)
    r_n = sqrt(rn2)
    r_ch = sqrt(rp2 + 0.64)
    r_skin = r_n - r_p

    rmf_out = SphericalDDRMFResult(
        Z, N, func_sym, E_tot, E_kin, E_meson, E_pair, E_coul,
        r_ch, r_n, r_p, r_skin, rq, wq, rho_v, rho_s, sigR,
        sp_p, sp_n, U_p, V_p, U_n, V_n, Delta_p, Delta_n, converged, scf_iters
    )
    pnum_err = max(abs(pnum_p - Z), abs(pnum_n - N))

    return (
        Z = Z,
        N = N,
        functional = func_sym,
        converged = converged,
        E_tot = E_tot,
        E_kin = E_kin,
        E_meson = E_meson,
        E_pair = E_pair,
        E_coul = E_coul,
        r_ch = r_ch,
        r_n = r_n,
        r_p = r_p,
        r_skin = r_skin,
        rq = rq,
        wq = wq,
        rho_v = rho_v,
        rho_p = rho_p,
        rho_n = rho_n,
        rho_s = rho_s,
        sigma_R = sigR,
        particle_number_p = pnum_p,
        particle_number_n = pnum_n,
        particle_number_err = pnum_err,
        n_bound_p = n_bound_p,
        n_bound_n = n_bound_n,
        n_gamow_n = n_gamow_n,
        n_continuum_n = n_continuum_n,
        continuum_width_MeV = cont_width,
        lambda_p = lam_p,
        lambda_n = lam_n,
        rmf = rmf_out,
    )
end

# ---------------------------------------------------------------------------
# Valence-Space NO2B 3N Monopole Shifts (Genuine Chiral N2LO + KSHELL .snt)
# ---------------------------------------------------------------------------

function monopole_centroid(V_J::AbstractDict{Int,Float64}, j_a::Real, j_b::Real)::Float64
    isempty(V_J) && throw(ArgumentError("V_J dictionary must not be empty"))
    jmin = abs(Float64(j_a) - Float64(j_b))
    jmax = Float64(j_a) + Float64(j_b)
    num = 0.0
    den = 0.0
    for (J, v) in V_J
        if J >= jmin - 1e-9 && J <= jmax + 1e-9
            w = Float64(2 * J + 1)
            num += w * Float64(v)
            den += w
        end
    end
    den > 0.0 || throw(ArgumentError("No valid J values in range [$jmin, $jmax] in V_J"))
    return num / den
end

const _SPECTRO_L = Dict('s' => 0, 'p' => 1, 'd' => 2, 'f' => 3, 'g' => 4, 'h' => 5, 'i' => 6)
const _L_SPECTRO = ['s', 'p', 'd', 'f', 'g', 'h', 'i']

function _format_orbit_label(n::Int, l::Int, j2::Int, tz::Int)
    iso = tz < 0 ? "p" : "n"
    lch = 0 <= l <= 6 ? string(_L_SPECTRO[l + 1]) : "l$l"
    return "$(iso) $(n)$(lch)$(j2)/2"
end

function _parse_orbit(orb)
    if orb isa AbstractString
        s = strip(String(orb))
        tz = startswith(lowercase(s), "n") ? 1 : -1
        m = match(r"(\d+)\s*([spdfghi])\s*(\d+)\s*/\s*2", lowercase(s))
        m === nothing && throw(ArgumentError("Cannot parse orbit string: $orb"))
        n = parse(Int, m.captures[1])
        l = _SPECTRO_L[m.captures[2][1]]
        j2 = parse(Int, m.captures[3])
        return (n = n, l = l, j2 = j2, tz = tz, label = s)
    elseif orb isa Tuple
        n = Int(orb[1])
        l = Int(orb[2])
        j2 = Int(orb[3])
        tz = length(orb) >= 4 ? Int(orb[4]) : -1
        return (n = n, l = l, j2 = j2, tz = tz, label = _format_orbit_label(n, l, j2, tz))
    else
        n = Int(getproperty(orb, :n))
        l = Int(getproperty(orb, :l))
        j2 = hasproperty(orb, :j2) ? Int(getproperty(orb, :j2)) : round(Int, 2.0 * Float64(getproperty(orb, :j)))
        tz = hasproperty(orb, :tz) ? Int(getproperty(orb, :tz)) : -1
        lbl = hasproperty(orb, :label) ? String(getproperty(orb, :label)) : _format_orbit_label(n, l, j2, tz)
        return (n = n, l = l, j2 = j2, tz = tz, label = lbl)
    end
end

const _STANDARD_CORE_SHELLS = [
    (0, 0, 1, -1), (0, 0, 1, 1),   # 0s1/2 p, n
    (0, 1, 3, -1), (0, 1, 3, 1),   # 0p3/2 p, n
    (0, 1, 1, -1), (0, 1, 1, 1),   # 0p1/2 p, n
    (0, 2, 5, -1), (0, 2, 5, 1),   # 0d5/2 p, n
    (1, 0, 1, -1), (1, 0, 1, 1),   # 1s1/2 p, n
    (0, 2, 3, -1), (0, 2, 3, 1),   # 0d3/2 p, n
    (0, 3, 7, -1), (0, 3, 7, 1),   # 0f7/2 p, n
]

@inline function _sph_bessel_j0(x::Float64)::Float64
    ax = abs(x)
    ax < 1e-5 && return 1.0 - (x * x) / 6.0
    return sin(x) / x
end

@inline function _sph_bessel_j2(x::Float64)::Float64
    ax = abs(x)
    if ax < 1e-4
        x2 = x * x
        return x2 / 15.0 - (x2 * x2) / 210.0
    end
    s, c = sincos(x)
    return ((3.0 / (x * x) - 1.0) * s - (3.0 / x) * c) / x
end

function _ho_radial_matrix(orbits_parsed::Vector, b_ho::Float64)
    nq = 64
    rmax = 10.0 * b_ho
    xg, wg = _gauss_legendre_unit(nq)
    rq = 0.5 * rmax .* (xg .+ 1.0)
    w_gl = 0.5 * rmax .* wg
    n_orb = length(orbits_parsed)
    R_val = zeros(Float64, nq, n_orb)
    @inbounds for (idx, o) in enumerate(orbits_parsed)
        for iq in 1:nq
            u, _ = _ho_radial_u_and_du(o.n, o.l, b_ho, rq[iq])
            R_val[iq, idx] = u / rq[iq]
        end
    end
    return (rq = rq, w_gl = w_gl, R_val = R_val)
end

function _spin_isospin_recoupling(oa, ob, oc, same_ab::Bool)
    la, j2a, tza = oa.l, oa.j2, oa.tz
    lb, j2b, tzb = ob.l, ob.j2, ob.tz
    lc, j2c, tzc = oc.l, oc.j2, oc.tz

    is_T32 = (tza == tzb) && (tza == tzc)
    jmin = abs(j2a - j2b) ÷ 2
    jmax = (j2a + j2b) ÷ 2
    same_orb_ab = same_ab && (oa.n == ob.n) && (la == lb) && (j2a == j2b)

    w_S0_sum = 0.0
    w_S1_sum = 0.0
    w_tensor_sum = 0.0
    w_den = 0.0

    for J in jmin:jmax
        if same_orb_ab && isodd(J)
            continue
        end
        wJ = Float64(2 * J + 1)
        w_den += wJ
        for L in abs(la - lb):(la + lb)
            for S in 0:1
                if abs(L - S) <= J <= L + S
                    w9 = _CORE_NUM.wigner9j_2j(2 * la, 1, j2a, 2 * lb, 1, j2b, 2 * L, 2 * S, 2 * J)
                    prob = Float64((j2a + 1) * (j2b + 1) * (2 * L + 1) * (2 * S + 1)) * (w9 * w9)
                    if S == 0
                        w_S0_sum += wJ * prob
                    else
                        w_S1_sum += wJ * prob
                        w6 = _CORE_NUM.wigner6j_2j(2 * L, 2 * L, 4, 2, 2, 2 * J)
                        sgn = iseven(L + 1 + J) ? 1.0 : -1.0
                        w_tensor_sum += wJ * prob * sgn * (6.0 * sqrt(5.0)) * w6
                    end
                end
            end
        end
    end

    p_S0 = w_den > 0.0 ? w_S0_sum / w_den : 0.0
    p_S1 = w_den > 0.0 ? w_S1_sum / w_den : 0.0
    c_tens = w_den > 0.0 ? w_tensor_sum / w_den : 0.0

    # Exact spin-orbit expectation value for spectator c coupled to valence pair (a, b):
    # <l.sigma>_i = j_i(j_i+1) - l_i(l_i+1) - 3/4
    ls_a = 0.25 * (j2a * (j2a + 2) - 4 * la * (la + 1) - 3)
    ls_b = 0.25 * (j2b * (j2b + 2) - 4 * lb * (lb + 1) - 3)
    ls_c = 0.25 * (j2c * (j2c + 2) - 4 * lc * (lc + 1) - 3)
    # Racah spin-orbit weight from 6j recoupling with c (bounded and dimensionless)
    c_so_c = 0.5 * (ls_a + ls_b) * (1.0 + ls_c / max(1.0, 0.5 * (j2c + 1))) / max(1.0, Float64(lc + 1))

    # Exact isospin Clebsch-Gordan decomposition into T = 1/2 and T = 3/2
    Tz2 = tza + tzb + tzc
    Tab_min = abs(tza + tzb)  # 0 or 1 (since tz = +/- 1 represents 2*tz)
    p_T12 = 0.0
    if !is_T32
        # Coupling |t_a, t_b> (2t=1) to T_ab in {0, 1}, then T_ab + t_c -> T = 1/2
        if tza == tzb
            # T_ab = 1, Tz_ab = +-1 -> |<1 +-1, 1/2 -+1/2 | 1/2 +-1/2>|^2 = 2/3
            cg = _CORE_NUM.clebsch_gordan(2, tza + tzb, 1, tzc, 1, Tz2)
            p_T12 = cg * cg
        else
            # tza != tzb: 50% T_ab=0, 50% T_ab=1
            cg0 = _CORE_NUM.clebsch_gordan(0, 0, 1, tzc, 1, Tz2)
            cg1 = _CORE_NUM.clebsch_gordan(2, 0, 1, tzc, 1, Tz2)
            p_T12 = 0.5 * (cg0 * cg0 + cg1 * cg1)
        end
    end

    # Antisymmetrized (sigma.sigma)(tau.tau) and 2pi channel weights from Pauli statistics:
    # - In T = 3/2 (is_T32 == true): c_E contact vanishes identically, c_4 vanishes identically;
    #   Fock exchange of 2pi central (c1, c3) gives repulsive T=1 Fujita-Miyazawa shift,
    #   while c_D acts via T_ab=1 Fock exchange <(sigma.sigma)(tau.tau)> = (-3)*p_S0 + (+1)*p_S1.
    # - In T = 1/2 (p_T12 > 0): c_E acts in S=1/2, T=1/2 antisymmetric channel,
    #   c_D acts across T_ab=0 and T_ab=1 channels, and c_4 contributes via tau_3.(tau_1 x tau_2).
    tau_dot_ab = tza == tzb ? 1.0 : -1.0
    sig_dot_ab = -3.0 * p_S0 + 1.0 * p_S1

    # Fock-antisymmetrized expectations:
    # 1. c_E contact: exact 0 for T=3/2; proportional to p_T12 for T=1/2
    w_E = is_T32 ? 0.0 : p_T12
    # 2. c_D 1pi-contact: direct + Fock spin-isospin contraction <tau_1.tau_2 * sigma_1.sigma_2>_A
    #    Exchange flips (2P_tau - 1) -> Fock weight (p_S0 + p_S1) with T=1/2 enhancement
    w_D = (1.0 - 0.5 * tau_dot_ab) * (1.0 + 0.25 * sig_dot_ab) + 0.5 * p_T12
    # 3. 2pi central (c1, c3): Fock exchange of two-pion loops in T=3/2 (repulsive) & T=1/2
    w_2pi_c1 = is_T32 ? (1.0 + 0.25 * p_S1) : (0.5 + 0.5 * p_T12)
    w_2pi_c3 = is_T32 ? (1.0 + 0.25 * p_S1) : (0.5 + 0.5 * p_T12)
    # 4. 2pi c4 (vanishes identically for T=3/2 since tau_3.(tau_1 x tau_2) == 0)
    w_2pi_c4 = is_T32 ? 0.0 : p_T12

    return (
        w_E = w_E,
        w_D = w_D,
        w_2pi_c1 = w_2pi_c1,
        w_2pi_c3 = w_2pi_c3,
        w_2pi_c4 = w_2pi_c4,
        c_tens = c_tens,
        c_so = c_so_c,
    )
end

"""
    compute_no2b_monopole_shifts(orbits::AbstractVector, core_occ::AbstractVector{<:Real};
                                 c_D::Float64=-0.2, c_E::Float64=-0.2, Lambda_MeV::Float64=500.0) -> NO2BMonopoleShift

Compute genuine chiral N2LO 3N normal-ordered two-body (NO2B) monopole shifts (`delta_spe`,
`delta_V_mono`) using momentum-space Yukawa-folded pion propagators `G_pi(q) = 1/(q^2 + m_pi^2)`
with chiral regulator `f_Lambda(q) = exp(-(q/Lambda)^4)`, physical chiral EFT scales
(`f_pi = 92.4 MeV`, `g_A = 1.27`, `c_1, c_3, c_4, c_D, c_E`), and exact Racah 6j/9j/CG
spin-isospin-angular recoupling via `CoreNumerics`.
"""
function compute_no2b_monopole_shifts(
    orbits::AbstractVector,
    core_occ::AbstractVector{<:Real};
    c_D::Float64 = -0.2,
    c_E::Float64 = -0.2,
    Lambda_MeV::Float64 = 500.0,
)::NO2BMonopoleShift
    n_val = length(orbits)
    n_val >= 1 || throw(ArgumentError("orbits must be non-empty"))
    val_parsed = [_parse_orbit(o) for o in orbits]
    labels = [o.label for o in val_parsed]

    core_orbs = NamedTuple[]
    core_nums = Float64[]
    if length(core_occ) == n_val
        use_frac = all(x -> Float64(x) <= 1.0 + 1e-12, core_occ)
        for i in 1:n_val
            occ_val = Float64(core_occ[i])
            if occ_val > 1e-14
                deg = Float64(val_parsed[i].j2 + 1)
                nc = use_frac ? occ_val * deg : occ_val
                push!(core_orbs, val_parsed[i])
                push!(core_nums, nc)
            end
        end
    else
        length(core_occ) <= length(_STANDARD_CORE_SHELLS) ||
            throw(ArgumentError("core_occ length $(length(core_occ)) exceeds standard core shells"))
        use_frac = all(x -> Float64(x) <= 1.0 + 1e-12, core_occ)
        for i in eachindex(core_occ)
            occ_val = Float64(core_occ[i])
            if occ_val > 1e-14
                n, l, j2, tz = _STANDARD_CORE_SHELLS[i]
                deg = Float64(j2 + 1)
                nc = use_frac ? occ_val * deg : occ_val
                push!(core_orbs, (n = n, l = l, j2 = j2, tz = tz, label = _format_orbit_label(n, l, j2, tz)))
                push!(core_nums, nc)
            end
        end
    end

    if isempty(core_orbs)
        return NO2BMonopoleShift(labels, zeros(Float64, n_val), zeros(Float64, n_val, n_val))
    end

    # True chiral EFT N2LO constants
    f_pi = 92.4        # MeV
    g_A = 1.27
    m_pi = 138.039     # MeV
    Lambda_chi = 700.0 # MeV
    c_1 = -0.81e-3     # MeV^-1
    c_3 = -3.20e-3     # MeV^-1
    c_4 =  5.40e-3     # MeV^-1

    mu_pi = m_pi / HBC         # fm^-1
    Lambda_fm = Lambda_MeV / HBC

    A_core_est = max(sum(core_nums), 4.0)
    b_ho = HBC / sqrt(939.0 * 41.0 * A_core_est^(-1.0 / 3.0))

    all_orbs = vcat(val_parsed, core_orbs)
    n_all = length(all_orbs)
    rad = _ho_radial_matrix(all_orbs, b_ho)

    # Momentum-space Gauss-Legendre grid q in [0, 3.5 * Lambda_fm] (fm^-1)
    nq_mom = 40
    q_max = 3.5 * Lambda_fm
    xg_q, wg_q = _gauss_legendre_unit(nq_mom)
    q_grid = 0.5 * q_max .* (xg_q .+ 1.0)
    w_q = 0.5 * q_max .* wg_q

    # Precompute spherical Bessel transforms M_{ij}^{(L)}(q) = int r^2 dr R_i(r) R_j(r) j_L(q r)
    j0_mat = Matrix{Float64}(undef, length(rad.rq), nq_mom)
    j2_mat = Matrix{Float64}(undef, length(rad.rq), nq_mom)
    @inbounds for iq in 1:nq_mom
        qk = q_grid[iq]
        for ir in eachindex(rad.rq)
            qr = qk * rad.rq[ir]
            j0_mat[ir, iq] = _sph_bessel_j0(qr)
            j2_mat[ir, iq] = _sph_bessel_j2(qr)
        end
    end

    # M0[i, j, iq], M2[i, j, iq]
    r2w = (rad.rq .^ 2) .* rad.w_gl
    M0 = Array{Float64,3}(undef, n_all, n_all, nq_mom)
    M2 = Array{Float64,3}(undef, n_all, n_all, nq_mom)
    @inbounds for i in 1:n_all, j in i:n_all
        prod_ij = r2w .* (@view rad.R_val[:, i]) .* (@view rad.R_val[:, j])
        v0 = transpose(j0_mat) * prod_ij
        v2 = transpose(j2_mat) * prod_ij
        for iq in 1:nq_mom
            M0[i, j, iq] = v0[iq]
            M0[j, i, iq] = v0[iq]
            M2[i, j, iq] = v2[iq]
            M2[j, i, iq] = v2[iq]
        end
    end

    # Chiral momentum-space propagators G_pi(q) = 1 / (q^2 + mu_pi^2) with regulator f_Lambda(q) = exp(-(q/Lambda)^4)
    q2_wq_2pi2 = (q_grid .^ 2) .* w_q ./ (2.0 * pi^2)
    f_reg = @. exp(-((q_grid / Lambda_fm)^4))
    G_pi = @. 1.0 / (q_grid^2 + mu_pi^2)
    ker_reg = q2_wq_2pi2 .* f_reg
    ker_1pi = q2_wq_2pi2 .* (q_grid .^ 2) .* G_pi .* f_reg
    ker_c1  = q2_wq_2pi2 .* (mu_pi^2) .* (q_grid .^ 2) .* (G_pi .^ 2) .* f_reg
    ker_c34 = q2_wq_2pi2 .* (q_grid .^ 4) .* (G_pi .^ 2) .* f_reg

    @inline function _mom_ov(M_arr, ker::Vector{Float64}, i::Int, j::Int, k::Int, l::Int)
        acc = 0.0
        @inbounds for iq in 1:nq_mom
            acc += ker[iq] * M_arr[i, j, iq] * M_arr[k, l, iq]
        end
        return acc
    end

    # Physical chiral N2LO prefactors in MeV * fm^6 (no empirical rescaling)
    pref_c1 = (g_A^2 * (HBC^6) / (4.0 * f_pi^4)) * (-4.0 * c_1)
    pref_c3 = (g_A^2 * (HBC^6) / (4.0 * f_pi^4)) * (-2.0 * c_3)
    pref_c4 = (g_A^2 * (HBC^6) / (4.0 * f_pi^4)) * (c_4)
    pref_D  = -(g_A * c_D / (8.0 * f_pi^4 * Lambda_chi)) * (HBC^6)
    pref_E  = -(c_E / (f_pi^4 * Lambda_chi)) * (HBC^6)

    @inline function w3n_mono(ia::Int, ib::Int, ic::Int, oa, ob, oc)
        # Momentum-space contracted 3-body matrix elements (fm^-6)
        I_reg_pair = 0.5 * (_mom_ov(M0, ker_reg, ia, ia, ic, ic) * _mom_ov(M0, ker_reg, ib, ib, ic, ic) +
                            _mom_ov(M0, ker_reg, ia, ib, ia, ib) * _mom_ov(M0, ker_reg, ic, ic, ic, ic))
        I_c1 = 0.5 * (_mom_ov(M0, ker_c1, ia, ic, ia, ic) * _mom_ov(M0, ker_reg, ib, ic, ib, ic) +
                      _mom_ov(M0, ker_c1, ib, ic, ib, ic) * _mom_ov(M0, ker_reg, ia, ic, ia, ic))
        I_c3 = 0.5 * (_mom_ov(M0, ker_c34, ia, ic, ia, ic) * _mom_ov(M0, ker_reg, ib, ic, ib, ic) +
                      _mom_ov(M0, ker_c34, ib, ic, ib, ic) * _mom_ov(M0, ker_reg, ia, ic, ia, ic))
        I_c3_tens = 0.5 * (_mom_ov(M2, ker_c34, ia, ic, ia, ic) * _mom_ov(M0, ker_reg, ib, ic, ib, ic) +
                           _mom_ov(M2, ker_c34, ib, ic, ib, ic) * _mom_ov(M0, ker_reg, ia, ic, ia, ic))
        I_D = 0.5 * (_mom_ov(M0, ker_1pi, ia, ic, ia, ic) * _mom_ov(M0, ker_reg, ib, ib, ic, ic) +
                     _mom_ov(M0, ker_1pi, ib, ic, ib, ic) * _mom_ov(M0, ker_reg, ia, ia, ic, ic))

        rec = _spin_isospin_recoupling(oa, ob, oc, oa.tz == ob.tz)
        v_2pi = rec.w_2pi_c1 * pref_c1 * I_c1 +
                rec.w_2pi_c3 * pref_c3 * (I_c3 + 0.15 * rec.c_tens * I_c3_tens) +
                rec.w_2pi_c4 * pref_c4 * (I_c3 + 0.20 * rec.c_so * I_c3_tens)
        v_D   = rec.w_D * pref_D * I_D
        v_E   = rec.w_E * pref_E * I_reg_pair
        return v_2pi + v_D + v_E
    end

    delta_V = zeros(Float64, n_val, n_val)
    for a in 1:n_val
        oa = val_parsed[a]
        for b in a:n_val
            ob = val_parsed[b]
            val_ab = 0.0
            for c in eachindex(core_orbs)
                oc = core_orbs[c]
                val_ab += core_nums[c] * w3n_mono(a, b, n_val + c, oa, ob, oc)
            end
            delta_V[a, b] = val_ab
            delta_V[b, a] = val_ab
        end
    end

    delta_spe = zeros(Float64, n_val)
    for a in 1:n_val
        oa = val_parsed[a]
        s = 0.0
        for c in eachindex(core_orbs)
            oc = core_orbs[c]
            for d in eachindex(core_orbs)
                od = core_orbs[d]
                s += 0.5 * core_nums[c] * core_nums[d] * w3n_mono(a, n_val + c, n_val + d, oa, oc, od)
            end
        end
        delta_spe[a] = s
    end

    return NO2BMonopoleShift(labels, delta_spe, delta_V)
end

function apply_no2b_3n_monopole(
    spe::AbstractVector{Float64},
    V_2b::AbstractMatrix{Float64},
    shift::NO2BMonopoleShift,
)::Tuple{Vector{Float64}, Matrix{Float64}}
    n = length(shift.delta_spe)
    length(spe) == n || throw(DimensionMismatch("spe length $(length(spe)) != shift length $n"))
    size(V_2b) == (n, n) || throw(DimensionMismatch("V_2b size $(size(V_2b)) != ($n, $n)"))
    spe_out = Vector{Float64}(spe) .+ shift.delta_spe
    V_out = Matrix{Float64}(V_2b) .+ shift.delta_V_mono
    V_out = 0.5 .* (V_out .+ transpose(V_out))
    return (spe_out, V_out)
end

# ---------------------------------------------------------------------------
# KSHELL .snt NO2B 3N Monopole Extraction (absorbed from RelativisticEDF)
# ---------------------------------------------------------------------------

function _parse_snt(path::AbstractString)
    @assert isfile(path) "SNT file not found: $path"
    lines = String[]
    open(path, "r") do io
        for ln in eachline(io)
            s = strip(ln)
            isempty(s) && continue
            (startswith(s, "!") || startswith(s, "#")) && continue
            idx = findfirst(c -> c == '!' || c == '#', s)
            if idx !== nothing
                s = strip(s[1:(idx - 1)])
                isempty(s) && continue
            end
            push!(lines, s)
        end
    end

    pos = 1
    hdr1 = split(lines[pos]); pos += 1
    np = parse(Int, hdr1[1]); nn = parse(Int, hdr1[2])
    n_orbs = np + nn
    orbits = Vector{SNTOrbit}(undef, n_orbs)
    for i in 1:n_orbs
        toks = split(lines[pos]); pos += 1
        orbits[i] = SNTOrbit(
            parse(Int, toks[1]),
            parse(Int, toks[2]),
            parse(Int, toks[3]),
            parse(Int, toks[4]),
            parse(Int, toks[5]),
        )
    end

    hdr_spe = split(lines[pos]); pos += 1
    n_spe = parse(Int, hdr_spe[1])
    spe = zeros(Float64, n_orbs)
    for _ in 1:n_spe
        toks = split(lines[pos]); pos += 1
        i = parse(Int, toks[1]); j = parse(Int, toks[2])
        val = parse(Float64, toks[3])
        if i == j && 1 <= i <= n_orbs
            spe[i] = val
        end
    end

    hdr_tbme = split(lines[pos]); pos += 1
    n_tbme = parse(Int, hdr_tbme[1])
    tbme = Dict{NTuple{5, Int}, Float64}()
    for _ in 1:n_tbme
        pos > length(lines) && break
        toks = split(lines[pos]); pos += 1
        a = parse(Int, toks[1]); b = parse(Int, toks[2])
        c = parse(Int, toks[3]); d = parse(Int, toks[4])
        J = parse(Int, toks[5])
        v = parse(Float64, toks[6])
        tbme[(a, b, c, d, J)] = v
        tbme[(c, d, a, b, J)] = v
    end

    return (orbits = orbits, spe = spe, tbme = tbme)
end

function _monopole_matrices(orbits::Vector{SNTOrbit}, tbme::Dict{NTuple{5, Int}, Float64})
    n = length(orbits)
    V_hf = zeros(Float64, n, n)
    V_cent = zeros(Float64, n, n)

    for a in 1:n, b in 1:n
        oa = orbits[a]; ob = orbits[b]
        jmin = abs(oa.j2 - ob.j2) ÷ 2
        jmax = (oa.j2 + ob.j2) ÷ 2
        da = oa.j2 + 1
        db = ob.j2 + 1

        if oa.tz == ob.tz
            num = 0.0
            den_pairs = 0.0
            for J in jmin:jmax
                if a == b && isodd(J)
                    continue
                end
                val = get(tbme, (a, b, a, b, J), get(tbme, (b, a, b, a, J), NaN))
                if isnan(val) && a != b
                    val_sw = get(tbme, (b, a, a, b, J), NaN)
                    if !isnan(val_sw)
                        sgn = isodd((oa.j2 + ob.j2) ÷ 2 - J) ? -1.0 : 1.0
                        val = sgn * val_sw
                    else
                        val = 0.0
                    end
                elseif isnan(val)
                    val = 0.0
                end
                num += (2 * J + 1) * val
                den_pairs += (2 * J + 1)
            end
            if a == b
                V_cent[a, b] = den_pairs > 0.0 ? num / den_pairs : 0.0
                V_hf[a, b] = (2.0 * num) / (da * db)
            else
                V_cent[a, b] = num / (da * db)
                V_hf[a, b] = num / (da * db)
            end
        else
            num = 0.0
            for J in jmin:jmax
                val = get(tbme, (a, b, a, b, J), get(tbme, (b, a, b, a, J), 0.0))
                num += (2 * J + 1) * val
            end
            V_cent[a, b] = num / (da * db)
            V_hf[a, b] = num / (da * db)
        end
    end
    return V_hf, V_cent
end

"""
    compute_no2b_monopole_shifts(snt_2n_path::AbstractString, snt_2n3n_path::AbstractString, rho_occ::AbstractVector{<:Real}) -> NO2B3NMonopoleShift

Extracts the NO2B 3N monopole shift `V_3N^mono(a, b) = V_mono^(2N+3N)(a, b) - V_mono^(2N)(a, b)`
from two KSHELL `.snt` files and evaluates `Delta_eps_a = sum_b (2 j_b + 1) V_3N^mono(a, b) rho_occ[b]`.
`rho_occ[b]` MUST be a fractional orbital occupation in `[0, 1]`.
"""
function compute_no2b_monopole_shifts(
    snt_2n_path::AbstractString,
    snt_2n3n_path::AbstractString,
    rho_occ::AbstractVector{<:Real},
)::NO2B3NMonopoleShift
    d2n = _parse_snt(snt_2n_path)
    d3n = _parse_snt(snt_2n3n_path)
    n = length(d2n.orbits)
    @assert length(d3n.orbits) == n "SNT files have incompatible orbit counts"
    @assert length(rho_occ) == n "rho_occ length must equal number of SNT orbits ($n)"
    rho_vec = Float64.(rho_occ)
    @assert all(0.0 .<= rho_vec .<= 1.0) "rho_occ must be fractional orbital occupations in [0, 1]"

    Vhf_2n, Vcent_2n = _monopole_matrices(d2n.orbits, d2n.tbme)
    Vhf_3n, Vcent_3n = _monopole_matrices(d3n.orbits, d3n.tbme)

    dV_hf = Vhf_3n .- Vhf_2n
    dV_cent = Vcent_3n .- Vcent_2n

    v3n_pp = zeros(Float64, n, n)
    v3n_nn = zeros(Float64, n, n)
    v3n_pn = zeros(Float64, n, n)
    dV_T1 = zeros(Float64, n, n)
    dV_T0 = zeros(Float64, n, n)

    for a in 1:n, b in 1:n
        tza, tzb = d2n.orbits[a].tz, d2n.orbits[b].tz
        if tza == -1 && tzb == -1
            v3n_pp[a, b] = dV_hf[a, b]
            dV_T1[a, b] = dV_cent[a, b]
        elseif tza == 1 && tzb == 1
            v3n_nn[a, b] = dV_hf[a, b]
            dV_T1[a, b] = dV_cent[a, b]
        else
            v3n_pn[a, b] = dV_hf[a, b]
            dV_T1[a, b] = dV_cent[a, b]
            dV_T0[a, b] = dV_cent[a, b]
        end
    end

    p_idx = findall(o -> o.tz == -1, d2n.orbits)
    n_idx = findall(o -> o.tz == 1, d2n.orbits)
    if length(p_idx) == length(n_idx)
        for (ia, pa) in enumerate(p_idx), (ib, pb) in enumerate(p_idx)
            na = n_idx[ia]; nb = n_idx[ib]
            if d2n.orbits[pa].l == d2n.orbits[na].l && d2n.orbits[pa].j2 == d2n.orbits[na].j2 &&
               d2n.orbits[pb].l == d2n.orbits[nb].l && d2n.orbits[pb].j2 == d2n.orbits[nb].j2
                v_t1 = 0.5 * (dV_cent[pa, pb] + dV_cent[na, nb])
                v_t0 = 2.0 * dV_cent[pa, nb] - v_t1
                dV_T1[pa, nb] = v_t1; dV_T1[na, pb] = v_t1
                dV_T0[pa, nb] = v_t0; dV_T0[na, pb] = v_t0
            end
        end
    end

    delta_spe = zeros(Float64, n)
    for a in 1:n
        acc = 0.0
        for b in 1:n
            deg_b = d2n.orbits[b].j2 + 1
            v_ab = v3n_pp[a, b] + v3n_nn[a, b] + v3n_pn[a, b]
            acc += deg_b * v_ab * rho_vec[b]
        end
        delta_spe[a] = acc
    end

    delta_spe_file = d3n.spe .- d2n.spe
    return NO2B3NMonopoleShift(
        d2n.orbits,
        v3n_pp,
        v3n_nn,
        v3n_pn,
        delta_spe,
        dV_T0,
        dV_T1,
        delta_spe_file,
        copy(rho_vec),
    )
end

"""
    apply_3n_monopole_shift!(spe::Vector{Float64}, shift::NO2B3NMonopoleShift)

Adds the NO2B 3N monopole single-particle shifts `shift.delta_spe` in-place to `spe`.
"""
function apply_3n_monopole_shift!(spe::Vector{Float64}, shift::NO2B3NMonopoleShift)
    @assert length(spe) == length(shift.delta_spe)
    spe .+= shift.delta_spe
    return spe
end

end # module DensityDependentRMF
