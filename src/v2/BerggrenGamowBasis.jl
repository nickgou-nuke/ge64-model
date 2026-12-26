# Copyright (c) 2026 InfoGeometry Authors. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.

"""
    BerggrenGamowBasis

Clean-room Julia 1.10+ stdlib-only implementation of the Berggren (Gamow)
complex-momentum single-particle basis for nuclear structure and continuum
spectroscopy:

- Pure-Julia complex outgoing spherical Hankel / Coulomb functions
  ``H_\\ell^+(\\eta, z)`` and derivatives for complex ``\\eta, z \\in \\mathbb{C}``;
- Radial Woods-Saxon + spin-orbit + Coulomb regular solver at complex ``k``;
- Bound-state (``k = i\\kappa_b``) and 4th-quadrant Gamow resonance pole
  (``k_r = \\kappa_r - i\\gamma_r``) finder via Wronskian matching;
- Piecewise complex contour ``L^+`` discretization with Gauss-Legendre nodes;
- Exterior Complex Scaling (ECS) non-conjugated c-inner product
  ``r = R_{\\max} + e^{i\\theta} t`` (``\\theta > \\max |\\arg k_r|``);
- Complex-symmetric Hamiltonian diagonalization (``H^T = H``, ``L^T R = I``)
  and Berggren completeness ``P_B + P_R + P_C \\approx I`` verification.
"""
module BerggrenGamowBasis

using LinearAlgebra

export WoodsSaxonParams,
       NumericalPotentialParams,
       BerggrenContour,
       BerggrenState,
       BerggrenBasis,
       solve_continuum_berggren_rhb,
       solve_deformed_continuum_berggren_rhb,
       solve_coupled_channel_berggren_rhb,
       solve_berggren_on_potential,
       outgoing_hankel_plus,
       solve_radial_regular,
       find_bound_and_gamow_poles,
       build_berggren_contour,
       c_inner_ecs,
       build_berggren_basis,
       diagonalize_berggren_hamiltonian,
       verify_berggren_completeness,
       MatrixBerggrenContour,
       MatrixBerggrenState,
       MatrixBerggrenBasis,
       solve_gamow_siegert_poles,
       build_berggren_basis_matrix,
       berggren_completeness_matrix,
       ho_radial_basis,
       compute_rms_radius,
       woods_saxon_potential,
       gauss_legendre,
       riccati_bessel_j,
       hankel_h1_log_deriv

# Physical constants (CODATA / standard nuclear physics units)
const HBARC_MEV_FM = 197.3269804
const E2_MEV_FM    = 1.439964547842567
const R_PI2_FM2    = 2.0  # (hbar / (m_pi c))^2 ~ 2.0 fm^2

# ---------------------------------------------------------------------------
# Public Structs (Exact Frozen Schema)
# ---------------------------------------------------------------------------

struct WoodsSaxonParams
    V0_MeV::Float64
    Vso_MeV::Float64
    R0_fm::Float64
    a_fm::Float64
    mu_MeV::Float64
    Z_core::Int
    Z_p::Int
    l::Int
    j2::Int
end

function WoodsSaxonParams(;
    V0_MeV::Real = 50.0,
    Vso_MeV::Real = 7.0,
    R0_fm::Real = 3.5,
    a_fm::Real = 0.65,
    mu_MeV::Real = 939.0 * (16.0 / 17.0),
    Z_core::Integer = 0,
    Z_p::Integer = 0,
    l::Integer = 0,
    j2::Integer = 1,
)
    return WoodsSaxonParams(
        Float64(V0_MeV),
        Float64(Vso_MeV),
        Float64(R0_fm),
        Float64(a_fm),
        Float64(mu_MeV),
        Int(Z_core),
        Int(Z_p),
        Int(l),
        Int(j2),
    )
end

struct NumericalPotentialParams
    r_grid::Vector{Float64}
    V_cent::Vector{Float64}
    V_so::Vector{Float64}
    V_coul::Vector{Float64}
    V_tot::Vector{Float64}
    spline_m2::Vector{Float64}
    mu_MeV::Float64
    Z_core::Int
    Z_p::Int
    l::Int
    j2::Int
    R_max::Float64
end

function _natural_cubic_spline_m2(x::Vector{Float64}, y::Vector{Float64})::Vector{Float64}
    n = length(x)
    m2 = zeros(Float64, n)
    n <= 2 && return m2
    dl = zeros(Float64, n - 1)
    d = ones(Float64, n)
    du = zeros(Float64, n - 1)
    rhs = zeros(Float64, n)
    @inbounds for i in 2:(n - 1)
        h_l = x[i] - x[i - 1]
        h_r = x[i + 1] - x[i]
        dl[i - 1] = h_l
        d[i] = 2.0 * (h_l + h_r)
        du[i] = h_r
        rhs[i] = 6.0 * ((y[i + 1] - y[i]) / h_r - (y[i] - y[i - 1]) / h_l)
    end
    return Tridiagonal(dl, d, du) \ rhs
end

function NumericalPotentialParams(
    r_grid::AbstractVector{<:Real},
    V_cent::AbstractVector{<:Real},
    V_so::AbstractVector{<:Real},
    V_coul::AbstractVector{<:Real},
    mu_MeV::Real,
    Z_core::Integer,
    Z_p::Integer,
    l::Integer,
    j2::Integer,
    R_max::Real = Float64(r_grid[end]),
)
    rg = Float64.(r_grid)
    vc = Float64.(V_cent)
    vs = Float64.(V_so)
    vcoul = Float64.(V_coul)
    @assert length(rg) == length(vc) == length(vs) == length(vcoul) >= 2
    @assert issorted(rg)
    vtot = vc .+ vs .+ vcoul
    m2 = _natural_cubic_spline_m2(rg, vtot)
    return NumericalPotentialParams(
        rg, vc, vs, vcoul, vtot, m2,
        Float64(mu_MeV), Int(Z_core), Int(Z_p), Int(l), Int(j2), Float64(R_max),
    )
end

const _RadialPotential = Union{WoodsSaxonParams, NumericalPotentialParams}

struct BerggrenContour
    vertices::Vector{ComplexF64}
    k_nodes::Vector{ComplexF64}
    k_weights::Vector{ComplexF64}
    theta_ecs::Float64
    R_max::Float64
end

struct BerggrenState
    kind::Symbol
    k::ComplexF64
    energy::ComplexF64
    r_grid::Vector{Float64}
    u_r::Vector{ComplexF64}
    tail_amp::ComplexF64
end

struct BerggrenBasis
    ws::WoodsSaxonParams
    contour::BerggrenContour
    bound_states::Vector{BerggrenState}
    gamow_states::Vector{BerggrenState}
    continuum_states::Vector{BerggrenState}
    all_states::Vector{BerggrenState}
    H_mat::Matrix{ComplexF64}
    metric_c::Matrix{ComplexF64}
    biortho_err::Float64
end

# ---------------------------------------------------------------------------
# Internal Utilities: Special Functions, Quadrature, ODE Integration
# ---------------------------------------------------------------------------

@inline function _kinetic_factor(ws::_RadialPotential)::Float64
    return (HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * ws.mu_MeV)
end

@inline function _sommerfeld_eta(ws::_RadialPotential, k::ComplexF64)::ComplexF64
    zz = ws.Z_core * ws.Z_p
    if zz == 0
        return 0.0 + 0.0im
    end
    ckin = _kinetic_factor(ws)
    return (zz * E2_MEV_FM) / (2.0 * ckin * k)
end

# Lanczos log-gamma for complex arguments (g = 7, 9 terms)
const _LANCZOS_G = 7.0
const _LANCZOS_P = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)

function _complex_loggamma(z::ComplexF64)::ComplexF64
    if real(z) < 0.5
        return log(ComplexF64(pi)) - log(sin(pi * z)) - _complex_loggamma(1.0 - z)
    end
    zm1 = z - 1.0
    x = ComplexF64(_LANCZOS_P[1])
    @inbounds for i in 2:9
        x += _LANCZOS_P[i] / (zm1 + (i - 1))
    end
    t = zm1 + _LANCZOS_G + 0.5
    return 0.5 * log(2.0 * pi) + (zm1 + 0.5) * log(t) - t + log(x)
end

function _coulomb_phase_shift(l::Int, eta::ComplexF64)::ComplexF64
    if abs(eta) < 1e-15
        return 0.0 + 0.0im
    end
    sigma = -0.5im * (_complex_loggamma(1.0 + 1.0im * eta) - _complex_loggamma(1.0 - 1.0im * eta))
    for m in 1:l
        sigma += -0.5im * log((m + 1.0im * eta) / (m - 1.0im * eta))
    end
    return sigma
end

# Gauss-Legendre nodes & weights on [-1, 1] via Golub-Welsch
function _gauss_legendre(n::Int)::Tuple{Vector{Float64}, Vector{Float64}}
    @assert n >= 1 "Gauss-Legendre order must be >= 1"
    if n == 1
        return [0.0], [2.0]
    end
    beta = [k / sqrt(4.0 * k * k - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(n), beta)
    F = eigen(J)
    nodes = Vector{Float64}(F.values)
    weights = Vector{Float64}(2.0 .* (F.vectors[1, :] .^ 2))
    return nodes, weights
end

# Dormand-Prince 5(4) coefficients
const _DP_C2 = 1.0 / 5.0
const _DP_C3 = 3.0 / 10.0
const _DP_C4 = 4.0 / 5.0
const _DP_C5 = 8.0 / 9.0

const _DP_A21 = 1.0 / 5.0
const _DP_A31 = 3.0 / 40.0
const _DP_A32 = 9.0 / 40.0
const _DP_A41 = 44.0 / 45.0
const _DP_A42 = -56.0 / 15.0
const _DP_A43 = 32.0 / 9.0
const _DP_A51 = 19372.0 / 6561.0
const _DP_A52 = -25360.0 / 2187.0
const _DP_A53 = 64448.0 / 6561.0
const _DP_A54 = -212.0 / 729.0
const _DP_A61 = 9017.0 / 3168.0
const _DP_A62 = -355.0 / 33.0
const _DP_A63 = 46732.0 / 5247.0
const _DP_A64 = 49.0 / 176.0
const _DP_A65 = -5103.0 / 18656.0

const _DP_B1 = 35.0 / 384.0
const _DP_B3 = 500.0 / 1113.0
const _DP_B4 = 125.0 / 192.0
const _DP_B5 = -2187.0 / 6784.0
const _DP_B6 = 11.0 / 84.0

const _DP_E1 = 71.0 / 57600.0
const _DP_E3 = -71.0 / 16695.0
const _DP_E4 = 71.0 / 1920.0
const _DP_E5 = -17253.0 / 339200.0
const _DP_E6 = 22.0 / 525.0
const _DP_E7 = -1.0 / 40.0

# Adaptive Dormand-Prince RK5(4) for 2-component linear ODE:
# d/ds [y1, y2] = dz * [y2, q(z(s)) * y1], where z(s) = z0 + s * dz, s in [0, 1].
function _integrate_coulomb_segment(
    l::Int,
    eta::ComplexF64,
    z0::ComplexF64,
    dz::ComplexF64,
    u0::ComplexF64,
    du0::ComplexF64;
    rtol::Float64 = 1e-14,
)::Tuple{ComplexF64, ComplexF64}
    ll1 = Float64(l * (l + 1))
    @inline function q_coul(s::Float64)::ComplexF64
        z = z0 + s * dz
        return ll1 / (z * z) + (2.0 * eta) / z - 1.0
    end

    init_scale = max(abs(u0), abs(du0))
    if init_scale == 0.0
        return 0.0 + 0.0im, 0.0 + 0.0im
    end

    s = 0.0
    y1 = u0 / init_scale
    y2 = du0 / init_scale
    log_scale = log(init_scale)
    h = min(0.02, 0.1 / max(1.0, abs(dz)))
    h_min = 1e-13

    k1_1 = dz * y2
    k1_2 = dz * q_coul(s) * y1

    for _ in 1:200000
        if s >= 1.0 - 1e-15
            break
        end
        if s + h > 1.0
            h = 1.0 - s
        end

        y1_2 = y1 + h * _DP_A21 * k1_1
        y2_2 = y2 + h * _DP_A21 * k1_2
        k2_1 = dz * y2_2
        k2_2 = dz * q_coul(s + _DP_C2 * h) * y1_2

        y1_3 = y1 + h * (_DP_A31 * k1_1 + _DP_A32 * k2_1)
        y2_3 = y2 + h * (_DP_A31 * k1_2 + _DP_A32 * k2_2)
        k3_1 = dz * y2_3
        k3_2 = dz * q_coul(s + _DP_C3 * h) * y1_3

        y1_4 = y1 + h * (_DP_A41 * k1_1 + _DP_A42 * k2_1 + _DP_A43 * k3_1)
        y2_4 = y2 + h * (_DP_A41 * k1_2 + _DP_A42 * k2_2 + _DP_A43 * k3_2)
        k4_1 = dz * y2_4
        k4_2 = dz * q_coul(s + _DP_C4 * h) * y1_4

        y1_5 = y1 + h * (_DP_A51 * k1_1 + _DP_A52 * k2_1 + _DP_A53 * k3_1 + _DP_A54 * k4_1)
        y2_5 = y2 + h * (_DP_A51 * k1_2 + _DP_A52 * k2_2 + _DP_A53 * k3_2 + _DP_A54 * k4_2)
        k5_1 = dz * y2_5
        k5_2 = dz * q_coul(s + _DP_C5 * h) * y1_5

        y1_6 = y1 + h * (_DP_A61 * k1_1 + _DP_A62 * k2_1 + _DP_A63 * k3_1 + _DP_A64 * k4_1 + _DP_A65 * k5_1)
        y2_6 = y2 + h * (_DP_A61 * k1_2 + _DP_A62 * k2_2 + _DP_A63 * k3_2 + _DP_A64 * k4_2 + _DP_A65 * k5_2)
        k6_1 = dz * y2_6
        k6_2 = dz * q_coul(s + h) * y1_6

        y1_new = y1 + h * (_DP_B1 * k1_1 + _DP_B3 * k3_1 + _DP_B4 * k4_1 + _DP_B5 * k5_1 + _DP_B6 * k6_1)
        y2_new = y2 + h * (_DP_B1 * k1_2 + _DP_B3 * k3_2 + _DP_B4 * k4_2 + _DP_B5 * k5_2 + _DP_B6 * k6_2)

        k7_1 = dz * y2_new
        k7_2 = dz * q_coul(s + h) * y1_new

        err1 = h * (_DP_E1 * k1_1 + _DP_E3 * k3_1 + _DP_E4 * k4_1 + _DP_E5 * k5_1 + _DP_E6 * k6_1 + _DP_E7 * k7_1)
        err2 = h * (_DP_E1 * k1_2 + _DP_E3 * k3_2 + _DP_E4 * k4_2 + _DP_E5 * k5_2 + _DP_E6 * k6_2 + _DP_E7 * k7_2)

        sc1 = rtol * max(abs(y1), abs(y1_new), 1e-30)
        sc2 = rtol * max(abs(y2), abs(y2_new), 1e-30)
        err = sqrt(0.5 * ((abs(err1) / sc1)^2 + (abs(err2) / sc2)^2))

        if err <= 1.0 || h <= h_min
            s += h
            y1 = y1_new
            y2 = y2_new
            k1_1 = k7_1
            k1_2 = k7_2
            m = max(abs(y1), abs(y2))
            if m > 1e6 || m < 1e-6
                y1 /= m
                y2 /= m
                k1_1 /= m
                k1_2 /= m
                log_scale += log(m)
            end
            if err == 0.0
                h = min(0.25, 2.0 * h)
            else
                h = min(0.25, h * min(3.0, 0.9 * err^(-0.2)))
            end
        else
            h = max(h_min, h * max(0.2, 0.9 * err^(-0.25)))
        end
    end

    total_scale = exp(log_scale)
    return y1 * total_scale, y2 * total_scale
end

# ---------------------------------------------------------------------------
# 1. Outgoing Spherical Hankel / Coulomb Function H_l^+(eta, z)
# ---------------------------------------------------------------------------

function _hankel_zero_eta(l::Int, z::ComplexF64)::Tuple{ComplexF64, ComplexF64}
    if abs(z) == 0.0
        error("outgoing_hankel_plus: z must be nonzero")
    end
    ez = exp(1.0im * z)
    if l == 0
        return ez, 1.0im * ez
    end
    inv_z = 1.0 / z
    h_prev = ez
    h_curr = ez * (inv_z - 1.0im)
    for ell in 1:(l - 1)
        h_next = ((2 * ell + 1) * inv_z) * h_curr - h_prev
        h_prev = h_curr
        h_curr = h_next
    end
    dh = h_prev - (l * inv_z) * h_curr
    return h_curr, dh
end

function _coulomb_hankel_asym(l::Int, eta::ComplexF64, z::ComplexF64)::Tuple{ComplexF64, ComplexF64}
    # H_l^+(eta, z) = exp(pi*eta/2 + i*(sigma_l(eta) - l*pi/2)) * W_{-i*eta, l+1/2}(-2iz)
    # Using ln(-2iz) = ln(2z) - i*pi/2 for arg(z) in (-pi/2, pi].
    # Thus (-2iz)^{-i*eta} * exp(pi*eta/2) = exp(-i*eta * ln(2z)).
    sigma = _coulomb_phase_shift(l, eta)
    pref = exp(1.0im * (sigma - 0.5 * l * pi + z) - 1.0im * eta * log(2.0 * z))

    S = 1.0 + 0.0im
    dS = 0.0 + 0.0im
    term = 1.0 + 0.0im
    inv_2iz = 1.0 / (2.0im * z)
    prev_abs = 1.0

    for n in 1:64
        num = (l + n + 1.0im * eta) * (-l + n - 1 + 1.0im * eta)
        term_next = term * (num / n) * inv_2iz
        abs_next = abs(term_next)
        if abs_next > prev_abs && n > 4
            break
        end
        S += term_next
        dS += (-n) * term_next / z
        if abs_next < 1e-16 * abs(S)
            break
        end
        term = term_next
        prev_abs = abs_next
    end

    H = pref * S
    dH = pref * ((1.0im - (1.0im * eta) / z) * S + dS)
    return H, dH
end

"""
    outgoing_hankel_plus(l::Int, eta::ComplexF64, z::ComplexF64) -> Tuple{ComplexF64, ComplexF64}

Compute the outgoing Coulomb-Hankel function ``H_\\ell^+(\\eta, z) = G_\\ell(\\eta, z) + i F_\\ell(\\eta, z)``
and its derivative ``d H_\\ell^+ / dz`` for complex Sommerfeld parameter ``\\eta`` and complex
argument ``z``. Reduces identically to the Riccati-Hankel function ``i z h_\\ell^{(1)}(z)`` when ``\\eta = 0``.
"""
function outgoing_hankel_plus(l::Int, eta::ComplexF64, z::ComplexF64)::Tuple{ComplexF64, ComplexF64}
    @assert l >= 0 "Angular momentum l must be non-negative"
    if abs(eta) < 1e-15
        return _hankel_zero_eta(l, z)
    end
    if abs(z) == 0.0
        error("outgoing_hankel_plus: z must be nonzero")
    end

    R_asym = max(30.0, 2.5 * abs(eta) + 1.5 * l + 12.0)
    # Use asymptotic expansion directly when |z| is large enough and away from -i*R cut
    if abs(z) >= R_asym && !(real(z) <= 0.0 && abs(real(z)) < 0.05 * abs(imag(z)) && imag(z) < 0.0)
        return _coulomb_hankel_asym(l, eta, z)
    end

    # Choose an exponentially stable / non-amplifying integration path from z_inf to z:
    # 1. If Im(z) >= 0 and Re(z) <= Im(z) + 4: integrate vertically downward from z + i*dy
    #    where H_l^+ grows as exp(+dy) while H_l^- decays as exp(-dy).
    # 2. If Re(z) > 0: integrate horizontally from z + dx where Im(z) is constant
    #    so H_l^+ and H_l^- maintain constant relative amplitude.
    # 3. Otherwise (3rd quadrant): route via 4th/1st quadrant avoiding z = 0.
    if imag(z) > 0.0 && real(z) <= 0.5
        dy = max(R_asym - imag(z), 12.0)
        if abs(z + 1.0im * dy) < R_asym
            dy += R_asym
        end
        z_inf = z + 1.0im * dy
        H_inf, dH_inf = _coulomb_hankel_asym(l, eta, z_inf)
        return _integrate_coulomb_segment(l, eta, z_inf, z - z_inf, H_inf, dH_inf)
    elseif real(z) > 0.0
        dx = max(R_asym - real(z), 12.0)
        if abs(z + dx) < R_asym
            dx += R_asym
        end
        z_inf = z + dx
        H_inf, dH_inf = _coulomb_hankel_asym(l, eta, z_inf)
        return _integrate_coulomb_segment(l, eta, z_inf, z - z_inf, H_inf, dH_inf)
    else
        # 3rd quadrant: start at z_mid in 4th quadrant (away from origin) or above real axis
        z_mid = ComplexF64(max(2.0, abs(imag(z))), min(-2.0, imag(z)))
        dx = max(R_asym - real(z_mid), 12.0)
        z_inf = z_mid + dx
        H_inf, dH_inf = _coulomb_hankel_asym(l, eta, z_inf)
        H_mid, dH_mid = _integrate_coulomb_segment(l, eta, z_inf, z_mid - z_inf, H_inf, dH_inf)
        return _integrate_coulomb_segment(l, eta, z_mid, z - z_mid, H_mid, dH_mid)
    end
end

outgoing_hankel_plus(l::Integer, eta::Number, z::Number) =
    outgoing_hankel_plus(Int(l), ComplexF64(eta), ComplexF64(z))

# ---------------------------------------------------------------------------
# 2. Woods-Saxon + Spin-Orbit + Coulomb Potential & Regular Radial Solver
# ---------------------------------------------------------------------------

@inline function _ws_f(r::Float64, R0::Float64, a::Float64)::Float64
    arg = (r - R0) / a
    if arg > 60.0
        return 0.0
    elseif arg < -60.0
        return 1.0
    end
    return 1.0 / (1.0 + exp(arg))
end

@inline function _ws_potential_MeV(ws::WoodsSaxonParams, r::Float64)::Float64
    f = _ws_f(r, ws.R0_fm, ws.a_fm)
    V = -ws.V0_MeV * f

    if ws.l > 0 && ws.Vso_MeV != 0.0
        j = 0.5 * ws.j2
        ls = 0.5 * (j * (j + 1.0) - ws.l * (ws.l + 1.0) - 0.75)
        if ls != 0.0
            df_dr = -(1.0 / ws.a_fm) * f * (1.0 - f)
            V += R_PI2_FM2 * ws.Vso_MeV * (2.0 * ls) * (df_dr / r)
        end
    end

    zz = ws.Z_core * ws.Z_p
    if zz != 0
        Rc = ws.R0_fm
        if r <= Rc
            V += (zz * E2_MEV_FM / (2.0 * Rc)) * (3.0 - (r * r) / (Rc * Rc))
        else
            V += (zz * E2_MEV_FM) / r
        end
    end
    return V
end

# Regular Frobenius expansion u(r) = r^(l+1) * (1 + y1*r + y2*r^2 + y3*r^3) near r = 0
function _frobenius_start(ws::WoodsSaxonParams, k2::ComplexF64, r_init::Float64)::Tuple{ComplexF64, ComplexF64}
    ckin = _kinetic_factor(ws)
    l = ws.l

    f0 = _ws_f(0.0, ws.R0_fm, ws.a_fm)
    df0 = -(1.0 / ws.a_fm) * f0 * (1.0 - f0)
    d2f0 = -(1.0 / ws.a_fm) * df0 * (1.0 - 2.0 * f0)

    c_m1 = 0.0
    so_coeff = 0.0
    if l > 0 && ws.Vso_MeV != 0.0
        j = 0.5 * ws.j2
        ls = 0.5 * (j * (j + 1.0) - l * (l + 1.0) - 0.75)
        so_coeff = (R_PI2_FM2 * ws.Vso_MeV * (2.0 * ls)) / ckin
        c_m1 = so_coeff * df0
    end

    V_cent0 = -ws.V0_MeV * f0
    zz = ws.Z_core * ws.Z_p
    V_coul0 = zz != 0 ? (zz * E2_MEV_FM * 1.5 / ws.R0_fm) : 0.0
    c0 = (V_cent0 + V_coul0) / ckin + so_coeff * d2f0

    V_cent1 = -ws.V0_MeV * df0
    d3f0 = -(1.0 / ws.a_fm) * (d2f0 * (1.0 - 2.0 * f0) - 2.0 * df0 * df0)
    c1 = V_cent1 / ckin + 0.5 * so_coeff * d3f0

    y1 = c_m1 / (2.0 * (l + 1))
    y2 = (c0 - k2 + c_m1 * y1) / (4.0 * l + 6.0)
    y3 = (c1 + (c0 - k2) * y1 + c_m1 * y2) / (6.0 * l + 12.0)

    r = r_init
    rl = r^l
    rl1 = rl * r
    y = 1.0 + y1 * r + y2 * r^2 + y3 * r^3
    dy = y1 + 2.0 * y2 * r + 3.0 * y3 * r^2

    u = rl1 * y
    du = (l + 1) * rl * y + rl1 * dy
    return u, du
end

@inline function _eval_num_pot(pot::NumericalPotentialParams, r::Float64)::Float64
    rg = pot.r_grid
    vt = pot.V_tot
    m2 = pot.spline_m2
    n = length(rg)
    if r <= rg[1]
        return vt[1]
    elseif r >= rg[n]
        zz = pot.Z_core * pot.Z_p
        return zz == 0 ? 0.0 : (zz * E2_MEV_FM) / r
    end
    idx = searchsortedlast(rg, r)
    if idx >= n
        return vt[n]
    end
    r1 = rg[idx]
    r2 = rg[idx + 1]
    h = r2 - r1
    a = (r2 - r) / h
    b = (r - r1) / h
    return a * vt[idx] + b * vt[idx + 1] +
           ((a^3 - a) * m2[idx] + (b^3 - b) * m2[idx + 1]) * (h * h / 6.0)
end

function _frobenius_start(pot::NumericalPotentialParams, k2::ComplexF64, r_init::Float64)::Tuple{ComplexF64, ComplexF64}
    ckin = _kinetic_factor(pot)
    l = pot.l
    c0 = pot.V_tot[1] / ckin
    y2 = (c0 - k2) / (4.0 * l + 6.0)
    r = r_init
    rl = r^l
    rl1 = rl * r
    y = 1.0 + y2 * r^2
    dy = 2.0 * y2 * r
    u = rl1 * y
    du = (l + 1) * rl * y + rl1 * dy
    return u, du
end

function _integrate_radial_segment(
    ws::_RadialPotential,
    k2::ComplexF64,
    r0::Float64,
    r1::Float64,
    u0::ComplexF64,
    du0::ComplexF64;
    rtol::Float64 = 1e-13,
    atol::Float64 = 1e-15,
)::Tuple{ComplexF64, ComplexF64}
    if r1 <= r0
        return u0, du0
    end
    ckin = _kinetic_factor(ws)
    ll1 = Float64(ws.l * (ws.l + 1))

    @inline function w_eff(r::Float64)::ComplexF64
        v_r = ws isa WoodsSaxonParams ? _ws_potential_MeV(ws, r) : _eval_num_pot(ws, r)
        return ll1 / (r * r) + v_r / ckin - k2
    end

    r = r0
    y1 = u0
    y2 = du0
    dr_tot = r1 - r0
    h = min(dr_tot, max(1e-4, 0.25 * dr_tot))
    h_min = 1e-12 * max(1.0, dr_tot)

    k1_1 = y2
    k1_2 = w_eff(r) * y1

    for _ in 1:50000
        if r >= r1 - 1e-15 * max(1.0, r1)
            break
        end
        if r + h > r1
            h = r1 - r
        end

        y1_2 = y1 + h * _DP_A21 * k1_1
        y2_2 = y2 + h * _DP_A21 * k1_2
        k2_1 = y2_2
        k2_2 = w_eff(r + _DP_C2 * h) * y1_2

        y1_3 = y1 + h * (_DP_A31 * k1_1 + _DP_A32 * k2_1)
        y2_3 = y2 + h * (_DP_A31 * k1_2 + _DP_A32 * k2_2)
        k3_1 = y2_3
        k3_2 = w_eff(r + _DP_C3 * h) * y1_3

        y1_4 = y1 + h * (_DP_A41 * k1_1 + _DP_A42 * k2_1 + _DP_A43 * k3_1)
        y2_4 = y2 + h * (_DP_A41 * k1_2 + _DP_A42 * k2_2 + _DP_A43 * k3_2)
        k4_1 = y2_4
        k4_2 = w_eff(r + _DP_C4 * h) * y1_4

        y1_5 = y1 + h * (_DP_A51 * k1_1 + _DP_A52 * k2_1 + _DP_A53 * k3_1 + _DP_A54 * k4_1)
        y2_5 = y2 + h * (_DP_A51 * k1_2 + _DP_A52 * k2_2 + _DP_A53 * k3_2 + _DP_A54 * k4_2)
        k5_1 = y2_5
        k5_2 = w_eff(r + _DP_C5 * h) * y1_5

        y1_6 = y1 + h * (_DP_A61 * k1_1 + _DP_A62 * k2_1 + _DP_A63 * k3_1 + _DP_A64 * k4_1 + _DP_A65 * k5_1)
        y2_6 = y2 + h * (_DP_A61 * k1_2 + _DP_A62 * k2_2 + _DP_A63 * k3_2 + _DP_A64 * k4_2 + _DP_A65 * k5_2)
        k6_1 = y2_6
        k6_2 = w_eff(r + h) * y1_6

        y1_new = y1 + h * (_DP_B1 * k1_1 + _DP_B3 * k3_1 + _DP_B4 * k4_1 + _DP_B5 * k5_1 + _DP_B6 * k6_1)
        y2_new = y2 + h * (_DP_B1 * k1_2 + _DP_B3 * k3_2 + _DP_B4 * k4_2 + _DP_B5 * k5_2 + _DP_B6 * k6_2)

        k7_1 = y2_new
        k7_2 = w_eff(r + h) * y1_new

        err1 = h * (_DP_E1 * k1_1 + _DP_E3 * k3_1 + _DP_E4 * k4_1 + _DP_E5 * k5_1 + _DP_E6 * k6_1 + _DP_E7 * k7_1)
        err2 = h * (_DP_E1 * k1_2 + _DP_E3 * k3_2 + _DP_E4 * k4_2 + _DP_E5 * k5_2 + _DP_E6 * k6_2 + _DP_E7 * k7_2)

        sc1 = atol + rtol * max(abs(y1), abs(y1_new))
        sc2 = atol + rtol * max(abs(y2), abs(y2_new))
        err = sqrt(0.5 * ((abs(err1) / sc1)^2 + (abs(err2) / sc2)^2))

        if err <= 1.0 || h <= h_min
            r += h
            y1 = y1_new
            y2 = y2_new
            k1_1 = k7_1
            k1_2 = k7_2
            if err == 0.0
                h = min(dr_tot, 2.0 * h)
            else
                h = min(dr_tot, h * min(3.0, 0.9 * err^(-0.2)))
            end
        else
            h = max(h_min, h * max(0.2, 0.9 * err^(-0.25)))
        end
    end

    return y1, y2
end

"""
    solve_radial_regular(ws::WoodsSaxonParams, k::ComplexF64; R_max::Float64=15.0, n_r::Int=300) -> NamedTuple

Integrate the regular radial Schrödinger equation ``u''(r) = [\\ell(\\ell+1)/r^2 + 2\\mu V(r)/\\hbar^2 - k^2] u(r)``
from ``r = 0`` to ``R_{\\max}`` at complex momentum ``k``, matching at ``R_{\\max}`` to
``\\alpha H_\\ell^-(\\eta, kr) + \\beta H_\\ell^+(\\eta, kr)``.
"""
function solve_radial_regular(
    ws::_RadialPotential,
    k::ComplexF64;
    R_max::Float64 = 15.0,
    n_r::Int = 300,
)
    @assert n_r >= 10 "n_r must be >= 10"
    @assert R_max > 0.0 "R_max must be positive"

    r_grid = collect(range(0.0, R_max; length = n_r))
    u_r = Vector{ComplexF64}(undef, n_r)
    du_r = Vector{ComplexF64}(undef, n_r)

    k2 = k * k
    ckin = _kinetic_factor(ws)
    energy = ckin * k2

    u_r[1] = 0.0 + 0.0im
    du_r[1] = ws.l == 0 ? (1.0 + 0.0im) : (0.0 + 0.0im)

    dr = r_grid[2] - r_grid[1]
    r_init = min(1e-3, 0.05 * dr)
    u_curr, du_curr = _frobenius_start(ws, k2, r_init)
    r_curr = r_init

    has_coul_kink = ws isa WoodsSaxonParams && (ws.Z_core * ws.Z_p != 0) && (0.0 < ws.R0_fm < R_max)
    Rc = ws isa WoodsSaxonParams ? ws.R0_fm : 0.0

    @inbounds for i in 2:n_r
        r_next = r_grid[i]
        if has_coul_kink && r_curr < Rc && r_next > Rc
            u_mid, du_mid = _integrate_radial_segment(ws, k2, r_curr, Rc, u_curr, du_curr)
            u_curr, du_curr = _integrate_radial_segment(ws, k2, Rc, r_next, u_mid, du_mid)
        else
            u_curr, du_curr = _integrate_radial_segment(ws, k2, r_curr, r_next, u_curr, du_curr)
        end
        u_r[i] = u_curr
        du_r[i] = du_curr
        r_curr = r_next

        # Rescale if interior bound/decaying wave grows too large before matching
        m = max(abs(u_curr), abs(du_curr))
        if m > 1e8
            scale = 1.0 / m
            u_r[1:i] .*= scale
            du_r[1:i] .*= scale
            u_curr *= scale
            du_curr *= scale
        end
    end

    u_R = u_r[end]
    du_R = du_r[end]

    eta = _sommerfeld_eta(ws, k)
    z = k * R_max
    Hp, dHp_dz = outgoing_hankel_plus(ws.l, eta, z)
    Hm_conj, dHm_conj_dz = outgoing_hankel_plus(ws.l, conj(eta), conj(z))
    Hm = conj(Hm_conj)
    dHm_dz = conj(dHm_conj_dz)

    dHp_dr = k * dHp_dz
    dHm_dr = k * dHm_dz

    # Wronskian W(u_reg, H^+) = u_R * dHp_dr - du_R * Hp = 2 i k * alpha
    wronskian = u_R * dHp_dr - du_R * Hp
    alpha_in = wronskian / (2.0im * k)
    beta_out = (Hm * du_R - dHm_dr * u_R) / (2.0im * k)
    S_matrix = abs(alpha_in) > 1e-300 ? (-beta_out / alpha_in) : ComplexF64(Inf)
    tail_amp = beta_out

    return (
        r_grid = r_grid,
        u_r = u_r,
        du_r = du_r,
        u_R = u_R,
        du_R = du_R,
        S_matrix = S_matrix,
        wronskian = wronskian,
        tail_amp = tail_amp,
        alpha_in = alpha_in,
        beta_out = beta_out,
        eta = eta,
        k = k,
        energy = energy,
    )
end

solve_radial_regular(ws::_RadialPotential, k::Number; R_max::Real = 15.0, n_r::Integer = 300) =
    solve_radial_regular(ws, ComplexF64(k); R_max = Float64(R_max), n_r = Int(n_r))

# ---------------------------------------------------------------------------
# 3. Bound-State & Gamow Resonance Pole Finder
# ---------------------------------------------------------------------------

function _wronskian_match_func(ws::_RadialPotential, k::ComplexF64, R_max::Float64; n_r::Int = 220)::ComplexF64
    sol = solve_radial_regular(ws, k; R_max = R_max, n_r = n_r)
    eta = sol.eta
    z = k * R_max
    Hp, dHp_dz = outgoing_hankel_plus(ws.l, eta, z)
    # Scale by 1 / Hp so there is no exponential blowup for Im(k) < 0,
    # and normalize by max(|u_R|, |du_R|) to prevent overflow/underflow.
    scale = max(abs(sol.u_R), abs(sol.du_R), 1e-30)
    return (sol.u_R * (k * dHp_dz / Hp) - sol.du_R) / scale
end

function _refine_real_kappa(ws::_RadialPotential, k1::Float64, k2::Float64, R_max::Float64)::Float64
    f(kap) = real(_wronskian_match_func(ws, ComplexF64(0.0, kap), R_max; n_r = 260))
    a, b = k1, k2
    fa, fb = f(a), f(b)
    if abs(fa) < 1e-14
        return a
    elseif abs(fb) < 1e-14
        return b
    end
    for _ in 1:80
        # Secant step safeguarded inside (a, b)
        c = if abs(fb - fa) > 1e-16
            cand = b - fb * (b - a) / (fb - fa)
            (a < cand < b) ? cand : 0.5 * (a + b)
        else
            0.5 * (a + b)
        end
        fc = f(c)
        if abs(fc) < 1e-15 || abs(b - a) < 1e-15
            return c
        end
        if (fa > 0.0 && fc < 0.0) || (fa < 0.0 && fc > 0.0)
            b = c
            fb = fc
        else
            a = c
            fa = fc
        end
    end
    return 0.5 * (a + b)
end

function _refine_complex_muller(
    f::Function,
    k_init::ComplexF64;
    tol::Float64 = 1e-15,
    max_iter::Int = 60,
)::Tuple{ComplexF64, Bool}
    h0 = 1e-4 * max(1.0, abs(k_init))
    z0 = k_init - h0
    z1 = k_init + 0.5im * h0
    z2 = k_init
    f0 = f(z0)
    f1 = f(z1)
    f2 = f(z2)

    for _ in 1:max_iter
        if abs(f2) < tol && abs(z2 - z1) < 1e-13
            return z2, true
        end
        d1 = z1 - z0
        d2 = z2 - z1
        d3 = z2 - z0
        if abs(d1) < 1e-15 || abs(d2) < 1e-15 || abs(d3) < 1e-15
            break
        end
        q1 = (f1 - f0) / d1
        q2 = (f2 - f1) / d2
        a = (q2 - q1) / d3
        b = a * d2 + q2
        c = f2

        disc = sqrt(b * b - 4.0 * a * c)
        den1 = b + disc
        den2 = b - disc
        den = abs(den1) >= abs(den2) ? den1 : den2
        if abs(den) < 1e-30
            break
        end
        dz = -2.0 * c / den
        # Step limiter to prevent jumping far out of basin
        if abs(dz) > 0.15
            dz *= 0.15 / abs(dz)
        end
        z_next = z2 + dz
        if abs(z_next) < 1e-6
            break
        end
        f_next = f(z_next)
        if abs(dz) < 1e-14 && abs(f_next) < 1e-14
            return z_next, true
        end
        z0, z1, z2 = z1, z2, z_next
        f0, f1, f2 = f1, f2, f_next
    end
    return z2, abs(f2) < 1e-10
end

"""
    find_bound_and_gamow_poles(ws::WoodsSaxonParams; k_re_range=(0.05, 1.5), k_im_min=-0.4, R_max=15.0) -> NamedTuple

Locate bound-state poles ``k = i\\kappa_b`` (``\\kappa_b > 0``) on the positive imaginary axis
and Gamow resonance poles ``k_r = \\kappa_r - i\\gamma_r`` inside the 4th-quadrant box
``\\operatorname{Re}(k) \\in [k_{\\mathrm{re,min}}, k_{\\mathrm{re,max}}]``,
``\\operatorname{Im}(k) \\in [k_{\\mathrm{im,min}}, 0)`` as zeros of the outgoing Wronskian.
"""
function find_bound_and_gamow_poles(
    ws::_RadialPotential;
    k_re_range::Tuple{Float64, Float64} = (0.05, 1.5),
    k_im_min::Float64 = -0.4,
    R_max::Float64 = 15.0,
    dk_re::Float64 = 0.02,
    seed_poles = nothing,
)
    ckin = _kinetic_factor(ws)
    bound_ks = ComplexF64[]
    gamow_ks = ComplexF64[]
    re_lo, re_hi = k_re_range
    im_lo = k_im_min
    im_hi = -1e-4

    if seed_poles !== nothing
        # Fast SCF pole-tracking mode: refine bound & Gamow poles from previous iteration seeds
        f_kap(kap) = real(_wronskian_match_func(ws, ComplexF64(0.0, kap), R_max; n_r = 220))
        for kb0 in seed_poles.bound_ks
            k0 = imag(kb0)
            dk = max(0.02, 0.15 * k0)
            a = max(1e-3, k0 - dk)
            b = k0 + dk
            if f_kap(a) * f_kap(b) <= 0.0
                kb = _refine_real_kappa(ws, a, b, R_max)
                if kb > 1e-5 && all(abs(kb - imag(existing)) > 1e-6 for existing in bound_ks)
                    push!(bound_ks, ComplexF64(0.0, kb))
                end
            else
                # Fallback local scan if pole shifted outside bracket
                k_scan = collect(range(max(1e-3, k0 - 0.15), k0 + 0.15; length = 25))
                vals_s = Float64[f_kap(k) for k in k_scan]
                for i in 1:(length(k_scan) - 1)
                    if vals_s[i] * vals_s[i + 1] <= 0.0
                        kb = _refine_real_kappa(ws, k_scan[i], k_scan[i + 1], R_max)
                        if kb > 1e-5 && all(abs(kb - imag(existing)) > 1e-6 for existing in bound_ks)
                            push!(bound_ks, ComplexF64(0.0, kb))
                        end
                    end
                end
            end
        end
        sort!(bound_ks; by = imag, rev = true)
        match_seed(k) = _wronskian_match_func(ws, k, R_max; n_r = 220)
        for kg0 in seed_poles.gamow_ks
            k_root, ok = _refine_complex_muller(match_seed, kg0)
            if ok && (re_lo - 1e-6 <= real(k_root) <= re_hi + 1e-6) && (im_lo - 1e-6 <= imag(k_root) < -1e-7)
                if all(abs(k_root - existing) > 1e-5 for existing in gamow_ks)
                    push!(gamow_ks, k_root)
                end
            end
        end
        sort!(gamow_ks; by = real)
        return (bound_ks = bound_ks, gamow_ks = gamow_ks)
    end

    # 1. Bound states along k = i * kappa
    V0_depth = ws isa WoodsSaxonParams ? ws.V0_MeV : max(0.0, -minimum(ws.V_tot))
    if V0_depth > 0.0
        kappa_max = sqrt(max(V0_depth + 20.0, 1.0) / ckin) + 0.15
        n_scan = 180
        kappas = collect(range(1e-3, kappa_max; length = n_scan))
        vals = Float64[real(_wronskian_match_func(ws, ComplexF64(0.0, kap), R_max; n_r = 200)) for kap in kappas]

        for i in 1:(n_scan - 1)
            v1, v2 = vals[i], vals[i + 1]
            if (v1 > 0.0 && v2 < 0.0) || (v1 < 0.0 && v2 > 0.0) || abs(v1) < 1e-12
                kb = _refine_real_kappa(ws, kappas[i], kappas[i + 1], R_max)
                if kb > 1e-5 && all(abs(kb - imag(existing)) > 1e-6 for existing in bound_ks)
                    push!(bound_ks, ComplexF64(0.0, kb))
                end
            end
        end
        sort!(bound_ks; by = imag, rev = true) # deepest bound (largest kappa) first
    end

    # 2. Gamow resonances in the 4th-quadrant rectangle
    if re_hi > re_lo && im_lo < im_hi
        nx = max(16, Int(ceil((re_hi - re_lo) / dk_re)) + 1)
        xs = collect(range(re_lo, re_hi; length = nx))

        # Cluster imaginary grid levels near the real axis so narrow Gamow poles
        # (|Im k| ~ 1e-4 .. 1e-2) are resolved without sacrificing deeper coverage.
        near_real = Float64[-1e-4, -1e-3, -3e-3, -7e-3, -0.015, -0.030]
        ys_set = Float64[]
        for y in near_real
            if y >= im_lo
                push!(ys_set, y)
            end
        end
        y_start = isempty(ys_set) ? im_hi : minimum(ys_set)
        if y_start > im_lo + 1e-6
            n_deep = max(4, Int(ceil((y_start - im_lo) / 0.025)) + 1)
            for y in range(im_lo, y_start; length = n_deep)
                push!(ys_set, Float64(y))
            end
        elseif isempty(ys_set)
            push!(ys_set, im_lo)
            push!(ys_set, im_hi)
        end
        sort!(ys_set)
        ys = Float64[ys_set[1]]
        for y in ys_set[2:end]
            if y - ys[end] > 1e-6
                push!(ys, y)
            end
        end
        ny = length(ys)

        grid_vals = Matrix{ComplexF64}(undef, nx, ny)
        @inbounds for j in 1:ny, i in 1:nx
            k_pt = ComplexF64(xs[i], ys[j])
            grid_vals[i, j] = _wronskian_match_func(ws, k_pt, R_max; n_r = 150)
        end

        candidates = ComplexF64[]
        # Winding number around each grid cell; subdivide any cell with large edge phase jump
        @inbounds for j in 1:(ny - 1), i in 1:(nx - 1)
            f00 = grid_vals[i, j]
            f10 = grid_vals[i + 1, j]
            f11 = grid_vals[i + 1, j + 1]
            f01 = grid_vals[i, j + 1]
            a1 = angle(f10 / f00)
            a2 = angle(f11 / f10)
            a3 = angle(f01 / f11)
            a4 = angle(f00 / f01)
            darg = a1 + a2 + a3 + a4
            max_edge = max(abs(a1), abs(a2), abs(a3), abs(a4))
            if abs(darg) > 3.0
                push!(candidates, ComplexF64(0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])))
            elseif max_edge > 0.45 * pi
                # Subdivide ambiguous cell (e.g., narrow pole very close to an edge) into 4x4 subcells
                sub_xs = range(xs[i], xs[i + 1]; length = 5)
                sub_ys = range(ys[j], ys[j + 1]; length = 5)
                sub_vals = Matrix{ComplexF64}(undef, 5, 5)
                for sj in 1:5, si in 1:5
                    sub_vals[si, sj] = _wronskian_match_func(ws, ComplexF64(sub_xs[si], sub_ys[sj]), R_max; n_r = 150)
                end
                for sj in 1:4, si in 1:4
                    s00 = sub_vals[si, sj]
                    s10 = sub_vals[si + 1, sj]
                    s11 = sub_vals[si + 1, sj + 1]
                    s01 = sub_vals[si, sj + 1]
                    sdarg = angle(s10 / s00) + angle(s11 / s10) + angle(s01 / s11) + angle(s00 / s01)
                    if abs(sdarg) > 3.0
                        push!(candidates, ComplexF64(0.5 * (sub_xs[si] + sub_xs[si + 1]), 0.5 * (sub_ys[sj] + sub_ys[sj + 1])))
                    end
                end
                # Also seed at minimum of the subgrid
                idx_min = argmin(abs.(sub_vals))
                push!(candidates, ComplexF64(sub_xs[idx_min[1]], sub_ys[idx_min[2]]))
            end
        end

        # 2D local minima (and 1D horizontal minima in near-real rows)
        @inbounds for j in 1:ny, i in 1:nx
            m0 = abs(grid_vals[i, j])
            is_min = true
            for dj in -1:1, di in -1:1
                (di == 0 && dj == 0) && continue
                ii, jj = i + di, j + dj
                if 1 <= ii <= nx && 1 <= jj <= ny
                    if abs(grid_vals[ii, jj]) < m0
                        is_min = false
                        break
                    end
                end
            end
            is_hmin = (1 < i < nx) && (ys[j] >= -0.025) &&
                      (m0 < abs(grid_vals[i - 1, j])) && (m0 < abs(grid_vals[i + 1, j]))
            if (is_min && m0 < 2.0) || (is_hmin && m0 < 2.0)
                push!(candidates, ComplexF64(xs[i], ys[j]))
            end
        end

        match_fine(k) = _wronskian_match_func(ws, k, R_max; n_r = 260)
        for cand in candidates
            k_root, ok = _refine_complex_muller(match_fine, cand)
            if ok &&
               (re_lo - 1e-6 <= real(k_root) <= re_hi + 1e-6) &&
               (im_lo - 1e-6 <= imag(k_root) < -1e-7)
                if all(abs(k_root - existing) > 1e-5 for existing in gamow_ks)
                    push!(gamow_ks, k_root)
                end
            end
        end
        sort!(gamow_ks; by = real)
    end

    return (bound_ks = bound_ks, gamow_ks = gamow_ks)
end

# ---------------------------------------------------------------------------
# 4. Piecewise 4th-Quadrant Complex Contour L^+
# ---------------------------------------------------------------------------

"""
    build_berggren_contour(vertices::Vector{ComplexF64}; n_per_seg::Int=16, theta_ecs::Float64=0.45, R_max::Float64=15.0) -> BerggrenContour

Discretize a piecewise linear contour ``L^+`` defined by `vertices` using `n_per_seg`
Gauss-Legendre quadrature nodes per segment, storing the exterior complex-scaling
angle `theta_ecs` and matching radius `R_max`.
"""
function build_berggren_contour(
    vertices::Vector{ComplexF64};
    n_per_seg::Int = 16,
    theta_ecs::Float64 = 0.45,
    R_max::Float64 = 15.0,
)::BerggrenContour
    @assert length(vertices) >= 2 "Contour needs at least 2 vertices"
    @assert n_per_seg >= 1 "n_per_seg must be >= 1"
    @assert 0.0 < theta_ecs < 0.5 * pi "theta_ecs must lie in (0, pi/2)"

    gl_x, gl_w = _gauss_legendre(n_per_seg)
    n_seg = length(vertices) - 1
    k_nodes = Vector{ComplexF64}(undef, n_seg * n_per_seg)
    k_weights = Vector{ComplexF64}(undef, n_seg * n_per_seg)

    idx = 1
    for s in 1:n_seg
        a = vertices[s]
        b = vertices[s + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        for j in 1:n_per_seg
            k_nodes[idx] = mid + half * gl_x[j]
            k_weights[idx] = half * gl_w[j]
            idx += 1
        end
    end

    return BerggrenContour(ComplexF64.(vertices), k_nodes, k_weights, Float64(theta_ecs), Float64(R_max))
end

function build_berggren_contour(
    vertices::AbstractVector{<:Number};
    n_per_seg::Int = 16,
    theta_ecs::Real = 0.45,
    R_max::Real = 15.0,
)::BerggrenContour
    return build_berggren_contour(
        ComplexF64.(vertices);
        n_per_seg = Int(n_per_seg),
        theta_ecs = Float64(theta_ecs),
        R_max = Float64(R_max),
    )
end

# ---------------------------------------------------------------------------
# 5. Quadrature & Exterior Complex Scaling (ECS) c-Inner Product
# ---------------------------------------------------------------------------

# Composite 8th-order Gregory weights (or Simpson fallback for short grids) on uniform r_grid
function _uniform_quad_weights(r_grid::AbstractVector{Float64})::Vector{Float64}
    n = length(r_grid)
    @assert n >= 2 "r_grid must have >= 2 points"
    if n == 2
        h = r_grid[2] - r_grid[1]
        return [0.5 * h, 0.5 * h]
    end
    diffs = diff(r_grid)
    h = diffs[1]
    is_uniform = maximum(abs.(diffs .- h)) <= 1e-10 * max(1.0, abs(h))

    if !is_uniform
        w = zeros(Float64, n)
        for i in 1:(n - 1)
            dh = r_grid[i + 1] - r_grid[i]
            w[i] += 0.5 * dh
            w[i + 1] += 0.5 * dh
        end
        return w
    end

    w = fill(h, n)
    w[1] = 0.5 * h
    w[end] = 0.5 * h

    if n >= 20
        # 8th-order Gregory endpoint correction (exact up to degree 7, O(h^8)):
        c = (
            1.0 / 12.0,
            -1.0 / 24.0,
            19.0 / 720.0,
            -3.0 / 160.0,
            863.0 / 60480.0,
            -275.0 / 24192.0,
            33953.0 / 3628800.0,
        )
        for m in 1:7
            cm = c[m] * h
            for j in 0:m
                sgn = iseven(m - j) ? 1.0 : -1.0
                coef = cm * sgn * binomial(m, j)
                w[1 + j] += coef
                w[n - j] += coef
            end
        end
        return w
    elseif n >= 5 && isodd(n)
        # Composite Simpson
        fill!(w, 0.0)
        w[1] = h / 3.0
        w[end] = h / 3.0
        for i in 2:(n - 1)
            w[i] = iseven(i) ? (4.0 * h / 3.0) : (2.0 * h / 3.0)
        end
        return w
    end
    return w
end

function _quad_c(w::Vector{Float64}, f::AbstractVector{<:Number})::ComplexF64
    s = 0.0 + 0.0im
    @inbounds for i in eachindex(w)
        s += w[i] * f[i]
    end
    return s
end

"""
    c_inner_ecs(u, v, r_grid, k_u, k_v, tail_u, tail_v, ws, contour) -> ComplexF64

Compute the non-conjugated Berggren c-inner product
``(u, v)_c = \\int_0^{R_{\\max}} u(r) v(r)\\,dr + e^{i\\theta} \\int_0^\\infty u_{\\mathrm{tail}}(R_{\\max} + e^{i\\theta} t)\\, v_{\\mathrm{tail}}(R_{\\max} + e^{i\\theta} t)\\,dt``
using Exterior Complex Scaling (ECS) along ``r = R_{\\max} + e^{i\\theta} t`` with
``\\theta = \\mathrm{contour.theta\\_ecs} > \\max|\\arg k_r|``.
"""
function c_inner_ecs(
    u::AbstractVector{ComplexF64},
    v::AbstractVector{ComplexF64},
    r_grid::AbstractVector{Float64},
    k_u::ComplexF64,
    k_v::ComplexF64,
    tail_u::ComplexF64,
    tail_v::ComplexF64,
    ws::_RadialPotential,
    contour::BerggrenContour,
)::ComplexF64
    @assert length(u) == length(v) == length(r_grid) "u, v, and r_grid must have identical length"

    w_int = _uniform_quad_weights(r_grid)
    interior = 0.0 + 0.0im
    @inbounds for i in eachindex(w_int)
        interior += w_int[i] * u[i] * v[i]
    end

    if abs(tail_u) == 0.0 || abs(tail_v) == 0.0
        return interior
    end

    theta = contour.theta_ecs
    R_max = r_grid[end]
    rot = exp(1.0im * theta)
    eta_u = _sommerfeld_eta(ws, k_u)
    eta_v = _sommerfeld_eta(ws, k_v)

    # Decay exponent of exp(i*(k_u + k_v)*rot*t)
    lambda = imag((k_u + k_v) * rot)
    if lambda <= 1e-8
        error("c_inner_ecs: ECS angle theta_ecs=$(theta) is insufficient for poles k_u=$(k_u), k_v=$(k_v) (Im((k_u+k_v)e^{i theta})=$(lambda) <= 0)")
    end

    T_max = min(1500.0, 44.0 / lambda)
    # Geometric panel subdivision for machine-precision quadrature over [0, T_max]
    cuts = Float64[0.0, 1.5 / lambda, 5.0 / lambda, 14.0 / lambda, 28.0 / lambda, T_max]
    gl_x, gl_w = _gauss_legendre(16)

    tail_integral = 0.0 + 0.0im
    for p in 1:(length(cuts) - 1)
        a, b = cuts[p], cuts[p + 1]
        b <= a && continue
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        for j in 1:16
            t = mid + half * gl_x[j]
            r_c = R_max + rot * t
            Hu, _ = outgoing_hankel_plus(ws.l, eta_u, k_u * r_c)
            Hv, _ = outgoing_hankel_plus(ws.l, eta_v, k_v * r_c)
            tail_integral += half * gl_w[j] * (tail_u * Hu) * (tail_v * Hv)
        end
    end

    return interior + rot * tail_integral
end

# ---------------------------------------------------------------------------
# 6. Berggren Completeness Contour Enclosure & Basis Builder
# ---------------------------------------------------------------------------

function _is_pole_enclosed(k_pole::ComplexF64, vertices::Vector{ComplexF64})::Bool
    # Closed polygon: contour vertices followed by return along the real axis
    poly = copy(vertices)
    if abs(imag(poly[end])) > 1e-12
        push!(poly, ComplexF64(real(poly[end]), 0.0))
    end
    if abs(imag(poly[1])) > 1e-12
        push!(poly, ComplexF64(real(poly[1]), 0.0))
    end
    n = length(poly)
    winding = 0.0
    for i in 1:n
        p1 = poly[i] - k_pole
        p2 = poly[mod1(i + 1, n)] - k_pole
        if abs(p1) < 1e-12 || abs(p2) < 1e-12
            return false
        end
        winding += angle(p2 / p1)
    end
    return abs(winding) > pi
end

"""
    build_berggren_basis(ws::WoodsSaxonParams, contour::BerggrenContour; include_gamow::Bool=true, n_r::Int=300) -> BerggrenBasis

Construct the discretized Berggren single-particle basis ``B \\cup R \\cup C`` for `ws`
on `contour`:
- Bound states ``k = i\\kappa_b`` normalized via `c_inner_ecs`;
- Enclosed 4th-quadrant Gamow resonance states ``k_r = \\kappa_r - i\\gamma_r`` normalized via `c_inner_ecs` (if `include_gamow=true`);
- Continuum scattering states ``\\phi_m(r) = \\sqrt{w_m}\\, u_{\\mathrm{scat}}(r; k_m)`` along ``L^+``.
"""
function build_berggren_basis(
    ws::_RadialPotential,
    contour::BerggrenContour;
    include_gamow::Bool = true,
    n_r::Int = 300,
    poles_override = nothing,
)::BerggrenBasis
    re_min = max(0.02, minimum(real, contour.vertices))
    re_max = max(re_min + 0.1, maximum(real, contour.vertices))
    im_min = min(-0.05, minimum(imag, contour.vertices) - 0.05)

    poles = poles_override === nothing ? find_bound_and_gamow_poles(
        ws;
        k_re_range = (re_min, re_max),
        k_im_min = im_min,
        R_max = contour.R_max,
    ) : poles_override

    ckin = _kinetic_factor(ws)

    # 1. Bound states
    bound_states = BerggrenState[]
    for kb in poles.bound_ks
        sol = solve_radial_regular(ws, kb; R_max = contour.R_max, n_r = n_r)
        raw_norm = c_inner_ecs(sol.u_r, sol.u_r, sol.r_grid, kb, kb, sol.tail_amp, sol.tail_amp, ws, contour)
        scale = 1.0 / sqrt(raw_norm)
        # Canonical positive first-lobe sign
        idx_peak = argmax(abs.(sol.u_r))
        if real(scale * sol.u_r[idx_peak]) < 0.0
            scale = -scale
        end
        push!(bound_states, BerggrenState(
            :bound,
            kb,
            ckin * kb * kb,
            sol.r_grid,
            scale .* sol.u_r,
            scale * sol.tail_amp,
        ))
    end

    # 2. Enclosed Gamow resonance states
    gamow_states = BerggrenState[]
    if include_gamow
        for kr in poles.gamow_ks
            if _is_pole_enclosed(kr, contour.vertices)
                if contour.theta_ecs <= abs(angle(kr))
                    error("build_berggren_basis: theta_ecs=$(contour.theta_ecs) must exceed |arg(k_r)|=$(abs(angle(kr))) for Gamow pole $(kr)")
                end
                sol = solve_radial_regular(ws, kr; R_max = contour.R_max, n_r = n_r)
                raw_norm = c_inner_ecs(sol.u_r, sol.u_r, sol.r_grid, kr, kr, sol.tail_amp, sol.tail_amp, ws, contour)
                scale = 1.0 / sqrt(raw_norm)
                idx_peak = argmax(abs.(sol.u_r))
                if real(scale * sol.u_r[idx_peak]) < 0.0
                    scale = -scale
                end
                push!(gamow_states, BerggrenState(
                    :gamow,
                    kr,
                    ckin * kr * kr,
                    sol.r_grid,
                    scale .* sol.u_r,
                    scale * sol.tail_amp,
                ))
            end
        end
    end

    # 3. Continuum scattering states along L^+
    continuum_states = BerggrenState[]
    r_grid_base = collect(range(0.0, contour.R_max; length = n_r))
    for (km, wm) in zip(contour.k_nodes, contour.k_weights)
        eta_m = _sommerfeld_eta(ws, km)
        if real(eta_m) > 50.0
            # Deep sub-barrier repulsive Coulomb suppression (Gamow factor < 1e-68)
            push!(continuum_states, BerggrenState(
                :continuum,
                km,
                ckin * km * km,
                copy(r_grid_base),
                zeros(ComplexF64, n_r),
                0.0 + 0.0im,
            ))
            continue
        end
        sol = solve_radial_regular(ws, km; R_max = contour.R_max, n_r = n_r)
        sw = sqrt(wm)
        # Physical Berggren scattering state (symmetric in incoming/outgoing amplitudes):
        # u_cont(r; k) = (1 / sqrt(2*pi * alpha_in * beta_out)) * u_reg(r; k)
        denom = 2.0 * pi * sol.alpha_in * sol.beta_out
        if !isfinite(denom) || abs(denom) == 0.0
            push!(continuum_states, BerggrenState(
                :continuum,
                km,
                ckin * km * km,
                sol.r_grid,
                zeros(ComplexF64, n_r),
                0.0 + 0.0im,
            ))
            continue
        end
        pref = sw / sqrt(denom)
        u_cont = pref .* sol.u_r
        tail_cont = pref * sol.tail_amp
        if !all(isfinite, u_cont) || !isfinite(tail_cont)
            fill!(u_cont, 0.0 + 0.0im)
            tail_cont = 0.0 + 0.0im
        end
        push!(continuum_states, BerggrenState(
            :continuum,
            km,
            ckin * km * km,
            sol.r_grid,
            u_cont,
            tail_cont,
        ))
    end

    all_states = vcat(bound_states, gamow_states, continuum_states)
    n_tot = length(all_states)
    n_disc = length(bound_states) + length(gamow_states)

    # Complex-symmetric unperturbed Hamiltonian and ECS-verified discrete metric
    H_mat = Matrix{ComplexF64}(Diagonal([s.energy for s in all_states]))
    metric_c = Matrix{ComplexF64}(I, n_tot, n_tot)

    @inbounds for i in 1:n_disc
        si = all_states[i]
        for j in i:n_disc
            sj = all_states[j]
            val = c_inner_ecs(si.u_r, sj.u_r, si.r_grid, si.k, sj.k, si.tail_amp, sj.tail_amp, ws, contour)
            metric_c[i, j] = val
            metric_c[j, i] = val
        end
    end

    biortho_err = n_tot > 0 ? opnorm(metric_c - I) : 0.0

    ws_out = if ws isa WoodsSaxonParams
        ws
    else
        WoodsSaxonParams(
            V0_MeV = max(1.0, -minimum(ws.V_cent)),
            Vso_MeV = 0.0,
            R0_fm = max(1.0, 0.25 * ws.R_max),
            a_fm = 0.65,
            mu_MeV = ws.mu_MeV,
            Z_core = ws.Z_core,
            Z_p = ws.Z_p,
            l = ws.l,
            j2 = ws.j2,
        )
    end

    return BerggrenBasis(
        ws_out,
        contour,
        bound_states,
        gamow_states,
        continuum_states,
        all_states,
        H_mat,
        metric_c,
        biortho_err,
    )
end

"""
    solve_berggren_on_potential(r_grid, V_cent, V_so, V_coul, l, j2, mu_MeV; ...)

Build a Berggren basis (`bound_states`, `gamow_states`, `continuum_states`) on a
numerical radial potential `(V_cent, V_so, V_coul)` for coupling into self-consistent
Continuum RHB solvers.
"""
function solve_berggren_on_potential(
    r_grid::AbstractVector{<:Real},
    V_cent::AbstractVector{<:Real},
    V_so::AbstractVector{<:Real},
    V_coul::AbstractVector{<:Real},
    l::Integer,
    j2::Integer,
    mu_MeV::Real;
    Z_core::Integer = 0,
    Z_p::Integer = 0,
    R_max::Real = Float64(r_grid[end]),
    k_re_range::Tuple{Float64, Float64} = (0.04, 1.4),
    k_im_min::Float64 = -0.35,
    k_max::Float64 = 2.4,
    n_per_seg::Integer = 10,
    theta_ecs::Real = 0.48,
    n_r::Integer = 220,
    include_gamow::Bool = true,
    dk_re::Float64 = 0.03,
    seed_poles = nothing,
)
    pot = NumericalPotentialParams(
        r_grid, V_cent, V_so, V_coul, mu_MeV,
        Z_core, Z_p, l, j2, Float64(R_max),
    )
    poles = find_bound_and_gamow_poles(
        pot;
        k_re_range = k_re_range,
        k_im_min = k_im_min,
        R_max = Float64(R_max),
        dk_re = dk_re,
        seed_poles = seed_poles,
    )

    th = Float64(theta_ecs)
    im_depth = -0.04
    re_start = 0.12
    re_mid = 0.70
    if include_gamow && !isempty(poles.gamow_ks)
        # Pick narrowest physical Gamow resonance (Re(k) > 2*|Im(k)|, Re(E) > 0)
        phys_g = filter(k -> real(k) > max(0.06, 2.0 * abs(imag(k))) && imag(k) < -1e-4, poles.gamow_ks)
        if !isempty(phys_g)
            k_g = phys_g[argmin([abs(imag(k)) / max(real(k), 1e-6) for k in phys_g])]
            im_depth = clamp(1.4 * imag(k_g) - 0.02, max(k_im_min, -0.14), -0.04)
            re_start = max(0.03, real(k_g) - 0.18)
            re_mid = max(real(k_g) + 0.15, re_start + 0.20)
            th = max(th, min(1.25, abs(angle(k_g)) + 0.12))
        end
    end
    k_end = max(Float64(k_max), re_mid + 0.4)
    verts = ComplexF64[
        0.0 + 0.0im,
        re_start + im_depth * im,
        re_mid + im_depth * im,
        re_mid + 0.15 + 0.0im,
        k_end + 0.0im,
    ]
    contour = build_berggren_contour(
        verts;
        n_per_seg = Int(n_per_seg),
        theta_ecs = th,
        R_max = Float64(R_max),
    )
    basis = build_berggren_basis(pot, contour; include_gamow = include_gamow, n_r = Int(n_r), poles_override = poles)
    return (
        basis = basis,
        bound_states = basis.bound_states,
        gamow_states = basis.gamow_states,
        continuum_states = basis.continuum_states,
        all_states = basis.all_states,
        poles = poles,
        contour = contour,
    )
end

# ---------------------------------------------------------------------------
# 7. Complex-Symmetric Hamiltonian Diagonalization & Completeness Check
# ---------------------------------------------------------------------------

"""
    diagonalize_berggren_hamiltonian(basis::BerggrenBasis, V_pert_r::AbstractVector{<:Number}) -> NamedTuple

Build and diagonalize the complex-symmetric perturbed Hamiltonian
``H_{ij} = E_i \\delta_{ij} + \\int_0^{R_{\\max}} u_i(r) V_{\\mathrm{pert}}(r) u_j(r)\\,dr``
in the Berggren basis, normalizing eigenstates in the non-conjugated c-metric
so that ``L^T R = I`` and ``H = H^T``.
"""
function diagonalize_berggren_hamiltonian(
    basis::BerggrenBasis,
    V_pert_r::AbstractVector{<:Number},
)
    n_tot = length(basis.all_states)
    @assert n_tot >= 1 "BerggrenBasis cannot be empty"
    r_grid = basis.all_states[1].r_grid
    @assert length(V_pert_r) == length(r_grid) "V_pert_r must match basis r_grid length"

    w_r = _uniform_quad_weights(r_grid)
    V_vec = ComplexF64.(V_pert_r)

    # Assemble matrix U (n_r x n_tot) for vectorized symmetric quadrature U^T * diag(w_r .* V_vec) * U
    n_r = length(r_grid)
    U = Matrix{ComplexF64}(undef, n_r, n_tot)
    @inbounds for j in 1:n_tot
        U[:, j] .= basis.all_states[j].u_r
    end
    WU = U .* (w_r .* V_vec)
    V_mat = transpose(U) * WU

    H = basis.H_mat + V_mat
    sym_err = opnorm(H - transpose(H))

    eig = eigen(H)
    perm = sortperm(eig.values; by = z -> (real(z), imag(z)))
    evals = ComplexF64.(eig.values[perm])
    R_vecs = ComplexF64.(eig.vectors[:, perm])

    # Normalize each eigenvector in the non-conjugated c-inner product: r^T r = 1
    @inbounds for j in 1:n_tot
        col = @view R_vecs[:, j]
        cnorm2 = sum(col[k] * col[k] for k in 1:n_tot)
        if abs(cnorm2) > 1e-14
            col ./= sqrt(cnorm2)
        end
    end

    # Complex-symmetric left eigenvectors L = R (or (R^-1)^T fallback if near-degenerate)
    L_vecs = copy(R_vecs)
    biortho_err = opnorm(transpose(L_vecs) * R_vecs - I)
    if biortho_err > 1e-11
        # Complex c-orthogonalize degenerate clusters if any
        for j in 1:n_tot
            for i in 1:(j - 1)
                if abs(evals[i] - evals[j]) < 1e-8
                    dot_ij = transpose(@view R_vecs[:, i]) * (@view R_vecs[:, j])
                    R_vecs[:, j] .-= dot_ij .* (@view R_vecs[:, i])
                end
            end
            cnorm2 = sum(R_vecs[k, j]^2 for k in 1:n_tot)
            if abs(cnorm2) > 1e-14
                R_vecs[:, j] ./= sqrt(cnorm2)
            end
        end
        L_vecs = copy(R_vecs)
        biortho_err = opnorm(transpose(L_vecs) * R_vecs - I)
        if biortho_err > 1e-11
            L_vecs = transpose(inv(R_vecs))
            biortho_err = opnorm(transpose(L_vecs) * R_vecs - I)
        end
    end

    return (
        evals = evals,
        R_vecs = R_vecs,
        L_vecs = L_vecs,
        biortho_err = biortho_err,
        sym_err = sym_err,
    )
end

"""
    verify_berggren_completeness(basis::BerggrenBasis, test_fn::Function) -> NamedTuple

Project a localized radial test function `test_fn(r)` onto the bound (``B``),
Gamow (``R``), and contour-continuum (``C``) sectors of `basis` and evaluate the
resolution-of-identity reconstruction error ``\\|\\tilde{f} - f\\|_{L^2} / \\|f\\|_{L^2}``
together with the partial c-norm sums `norm_sum_B`, `norm_sum_R`, `norm_sum_C`.
"""
function verify_berggren_completeness(
    basis::BerggrenBasis,
    test_fn::Function,
)
    @assert !isempty(basis.all_states) "BerggrenBasis cannot be empty"
    r_grid = basis.all_states[1].r_grid
    w_r = _uniform_quad_weights(r_grid)

    f_r = ComplexF64[ComplexF64(test_fn(r)) for r in r_grid]
    f_rec = zeros(ComplexF64, length(r_grid))

    norm_sum_B = 0.0 + 0.0im
    for st in basis.bound_states
        c = _quad_c(w_r, st.u_r .* f_r)
        norm_sum_B += c * c
        f_rec .+= c .* st.u_r
    end

    norm_sum_R = 0.0 + 0.0im
    for st in basis.gamow_states
        c = _quad_c(w_r, st.u_r .* f_r)
        norm_sum_R += c * c
        f_rec .+= c .* st.u_r
    end

    norm_sum_C = 0.0 + 0.0im
    for st in basis.continuum_states
        c = _quad_c(w_r, st.u_r .* f_r)
        norm_sum_C += c * c
        f_rec .+= c .* st.u_r
    end

    err2 = real(_quad_c(w_r, abs2.(f_rec .- f_r)))
    ref2 = real(_quad_c(w_r, abs2.(f_r)))
    completeness_err = sqrt(max(0.0, err2)) / max(sqrt(max(0.0, ref2)), 1e-15)

    return (
        completeness_err = completeness_err,
        biortho_err = basis.biortho_err,
        norm_sum_B = norm_sum_B,
        norm_sum_R = norm_sum_R,
        norm_sum_C = norm_sum_C,
    )
end

"""
    solve_continuum_berggren_rhb(basis::BerggrenBasis, N_target::Real;
                                 g_pair::Float64=0.35, max_iter::Int=120, tol::Float64=1e-7)

Self-consistent complex-symmetric Continuum RHB (Gamow-HFB) solver on a `BerggrenBasis`,
coupling bound, Gamow resonant, and scattering continuum states via complex-symmetric
zero-range pairing `K_{ij} = ∫ u_i(r)^2 u_j(r)^2 dr` with exact particle-number
conservation `Re(∑ v_k^2) = N_target`.
"""
function solve_continuum_berggren_rhb(
    basis::BerggrenBasis,
    N_target::Real;
    g_pair::Float64=0.35,
    max_iter::Int=120,
    tol::Float64=1e-7,
)
    states = basis.all_states
    M = length(states)
    M >= 1 || throw(ArgumentError("BerggrenBasis must contain at least one state"))
    r_grid = states[1].r_grid
    w_r = _uniform_quad_weights(r_grid)

    # Complex-symmetric pairing overlap kernel K_{ij} = ∫ u_i(r)^2 u_j(r)^2 dr
    U2 = Matrix{ComplexF64}(undef, length(r_grid), M)
    @inbounds for j in 1:M
        u = states[j].u_r
        for k in eachindex(r_grid)
            U2[k, j] = u[k] * u[k]
        end
    end
    W_U2 = w_r .* U2
    K_pair = transpose(U2) * W_U2
    K_pair = 0.5 .* (K_pair .+ transpose(K_pair))

    E_sp = ComplexF64[st.energy for st in states]
    degen = Float64(basis.ws.j2 + 1)
    n_occ_target = Float64(N_target) / degen

    Delta = fill(ComplexF64(0.5, 0.0), M)
    lam = real(E_sp[min(M, max(1, round(Int, n_occ_target)))])
    v2 = zeros(ComplexF64, M)
    kappa = zeros(ComplexF64, M)
    converged = false

    function _eval_bcs(lam_val::Float64, Del::Vector{ComplexF64})
        v2_loc = Vector{ComplexF64}(undef, M)
        kap_loc = Vector{ComplexF64}(undef, M)
        n_sum = 0.0
        @inbounds for i in 1:M
            xi = E_sp[i] - lam_val
            Eqp = sqrt(xi * xi + Del[i] * Del[i])
            if real(Eqp) < 0.0
                Eqp = -Eqp
            end
            if abs(Eqp) < 1e-12
                v2_loc[i] = real(xi) < 0.0 ? (1.0 + 0.0im) : (0.0 + 0.0im)
                kap_loc[i] = 0.0 + 0.0im
            else
                v2_loc[i] = 0.5 * (1.0 - xi / Eqp)
                kap_loc[i] = 0.5 * Del[i] / Eqp
            end
            n_sum += degen * real(v2_loc[i])
        end
        return n_sum, v2_loc, kap_loc
    end

    e_re = real.(E_sp)
    lo_base = minimum(e_re) - 10.0
    hi_base = maximum(e_re) + 10.0

    for it in 1:max_iter
        # Bisection for chemical potential lambda so Re(∑ (2j+1) v_k^2) = N_target
        lo, hi = lo_base, hi_base
        for _ in 1:40
            mid = 0.5 * (lo + hi)
            n_m, _, _ = _eval_bcs(mid, Delta)
            if n_m < Float64(N_target)
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)
        _, v2, kappa = _eval_bcs(lam, Delta)

        Delta_new = g_pair .* (K_pair * kappa)
        err = maximum(abs, Delta_new .- Delta)
        mix = it <= 6 ? 0.5 : 0.7
        @. Delta = (1.0 - mix) * Delta + mix * Delta_new
        if err < tol
            converged = true
            break
        end
    end

    _, v2, kappa = _eval_bcs(lam, Delta)
    E_sp_sum = degen * sum(E_sp .* v2)
    E_pair = -0.5 * degen * sum(Delta .* kappa)
    E_hfb = E_sp_sum + E_pair

    # Halo RMS radius from occupied continuum + bound states (spatial |u|^2 density)
    rho_r = zeros(Float64, length(r_grid))
    @inbounds for j in 1:M
        w_occ = degen * max(0.0, real(v2[j]))
        u = states[j].u_r
        for k in eachindex(r_grid)
            rho_r[k] += w_occ * abs2(u[k])
        end
    end
    norm_r = sum(w_r .* rho_r)
    r2_int = sum(w_r .* (r_grid .^ 2) .* rho_r)
    rms_radius_fm = sqrt(max(0.0, r2_int / max(norm_r, 1e-12)))
    continuum_width_MeV = max(0.0, -2.0 * imag(E_hfb))

    return (
        converged = converged,
        E_hfb = E_hfb,
        E_pair = E_pair,
        lambda = lam,
        Delta = Delta,
        occupations = v2,
        particle_number = degen * real(sum(v2)),
        continuum_width_MeV = continuum_width_MeV,
        rms_radius_fm = rms_radius_fm,
    )
end

"""
    solve_deformed_continuum_berggren_rhb(basis::BerggrenBasis, N_target::Real;
                                          beta2=0.25, K2=1, g_pair=0.35, max_iter=120, tol=1e-7)

Deformed Continuum RHB (Gamow-HFB) solver: adds an axial quadrupole surface
perturbation `V_quad(r) = -beta2 * P_2(K2, j2) * r * dV_ws/dr` to the Berggren basis,
diagonalizes the complex-symmetric deformed Hamiltonian via `diagonalize_berggren_hamiltonian`,
and solves the self-consistent complex-symmetric pairing equations in the deformed Gamow basis.
"""
function solve_deformed_continuum_berggren_rhb(
    basis::BerggrenBasis,
    N_target::Real;
    beta2::Float64=0.25,
    K2::Int=1,
    g_pair::Float64=0.35,
    max_iter::Int=120,
    tol::Float64=1e-7,
)
    states = basis.all_states
    M = length(states)
    M >= 1 || throw(ArgumentError("BerggrenBasis must contain at least one state"))

    ws = basis.ws
    r_grid = states[1].r_grid
    j2 = Float64(ws.j2)
    k2_clamped = clamp(Float64(K2), 1.0, j2)
    j_half = 0.5 * j2
    k_half = 0.5 * k2_clamped
    ang_p2 = (3.0 * k_half^2 - j_half * (j_half + 1.0)) / max(1.0, 2.0 * j_half * (j_half + 1.0))

    V_quad = Vector{ComplexF64}(undef, length(r_grid))
    for i in eachindex(r_grid)
        r = r_grid[i]
        ex = exp((r - ws.R0_fm) / ws.a_fm)
        df = -ex / (ws.a_fm * (1.0 + ex)^2)
        V_quad[i] = ComplexF64(-ws.V0_MeV * beta2 * ang_p2 * r * df, 0.0)
    end

    diag_res = diagonalize_berggren_hamiltonian(basis, V_quad)
    E_def = diag_res.evals
    C_def = diag_res.R_vecs

    def_states = Vector{BerggrenState}(undef, M)
    for mu in 1:M
        u_mu = zeros(ComplexF64, length(r_grid))
        for j in 1:M
            @. u_mu += C_def[j, mu] * states[j].u_r
        end
        k_mu = sqrt(ComplexF64(2.0 * ws.mu_MeV * E_def[mu]) / (HBARC_MEV_FM^2))
        def_states[mu] = BerggrenState(states[mu].kind, k_mu, E_def[mu], r_grid, u_mu, states[mu].tail_amp)
    end
    def_basis = BerggrenBasis(
        ws, basis.contour, BerggrenState[], BerggrenState[], BerggrenState[],
        def_states, diagm(0 => E_def), basis.metric_c, basis.biortho_err,
    )
    res = solve_continuum_berggren_rhb(def_basis, N_target; g_pair=g_pair, max_iter=max_iter, tol=tol)
    return merge(res, (beta2 = beta2, deformed_energies = E_def))
end

"""
    solve_coupled_channel_berggren_rhb(channels::AbstractVector{BerggrenBasis}, N_target::Real;
                                       beta2=0.25, K2=1, g_pair=0.35, max_iter=120, tol=1e-7)

Multi-(l, j) coupled-channel deformed Continuum RHB (Gamow-HFB) solver.
Couples multiple `BerggrenBasis` partial-wave channels of the same parity
(`iseven(l_a + l_b)` and `|j2_a - j2_b| <= 4 <= j2_a + j2_b`) via the axial
quadrupole Woods-Saxon derivative field `V_quad(r) = -V0 * beta2 * r * df/dr`,
diagonalizes the complex-symmetric coupled-channel Hamiltonian, and solves the
self-consistent Gamow-HFB pairing equations across all channels.
"""
function solve_coupled_channel_berggren_rhb(
    channels::AbstractVector{BerggrenBasis},
    N_target::Real;
    beta2::Float64=0.25,
    K2::Int=1,
    g_pair::Float64=0.35,
    max_iter::Int=120,
    tol::Float64=1e-7,
)
    n_ch = length(channels)
    n_ch >= 1 || throw(ArgumentError("channels cannot be empty"))

    offsets = Int[]
    M_tot = 0
    for ch in channels
        push!(offsets, M_tot)
        M_tot += length(ch.all_states)
    end
    M_tot >= 1 || throw(ArgumentError("Total Berggren states across channels must be >= 1"))

    r_grid = channels[1].all_states[1].r_grid
    w_r = _uniform_quad_weights(r_grid)
    n_r = length(r_grid)

    # Assemble complex-symmetric coupled-channel Hamiltonian H_cc
    H_cc = zeros(ComplexF64, M_tot, M_tot)
    for c in 1:n_ch
        ch = channels[c]
        off = offsets[c]
        m_c = length(ch.all_states)
        for i in 1:m_c
            H_cc[off + i, off + i] = ch.all_states[i].energy
        end
    end

    # Quadrupole coupling V_quad between channels satisfying parity & E2 selection rules
    k_half = 0.5 * Float64(K2)
    for ca in 1:n_ch, cb in ca:n_ch
        wsa = channels[ca].ws
        wsb = channels[cb].ws
        iseven(wsa.l + wsb.l) || continue
        abs(wsa.j2 - wsb.j2) <= 4 <= (wsa.j2 + wsb.j2) || continue
        abs(wsa.l - wsb.l) <= 2 || continue
        Float64(min(wsa.j2, wsb.j2)) >= Float64(K2) || continue

        ja = 0.5 * Float64(wsa.j2)
        jb = 0.5 * Float64(wsb.j2)
        ang_ab = if ca == cb
            (3.0 * k_half^2 - ja * (ja + 1.0)) / max(1.0, 2.0 * ja * (ja + 1.0))
        else
            # Reduced off-diagonal E2 coupling strength between Δj ≤ 2 channels
            sqrt(max(0.0, (ja + 1.0)^2 - k_half^2)) / (2.0 * max(ja, jb) + 1.0)
        end
        V0_avg = 0.5 * (wsa.V0_MeV + wsb.V0_MeV)
        R0_avg = 0.5 * (wsa.R0_fm + wsb.R0_fm)
        a_avg = 0.5 * (wsa.a_fm + wsb.a_fm)
        Vq_r = Vector{ComplexF64}(undef, n_r)
        @inbounds for ir in 1:n_r
            ex = exp((r_grid[ir] - R0_avg) / a_avg)
            df = -ex / (a_avg * (1.0 + ex)^2)
            Vq_r[ir] = ComplexF64(-V0_avg * beta2 * ang_ab * r_grid[ir] * df, 0.0)
        end

        sa = channels[ca].all_states
        sb = channels[cb].all_states
        oa, ob = offsets[ca], offsets[cb]
        for i in eachindex(sa), j in eachindex(sb)
            ca == cb && j < i && continue
            ua, ub = sa[i].u_r, sb[j].u_r
            val = zero(ComplexF64)
            @inbounds for ir in 1:n_r
                val += w_r[ir] * ua[ir] * Vq_r[ir] * ub[ir]
            end
            H_cc[oa + i, ob + j] += val
            if !(ca == cb && i == j)
                H_cc[ob + j, oa + i] += val
            end
        end
    end

    H_cc = 0.5 .* (H_cc .+ transpose(H_cc))
    F = eigen(H_cc)
    E_cc = ComplexF64.(F.values)
    C_cc = ComplexF64.(F.vectors)

    # c-normalize eigenvectors (r^T r = 1)
    @inbounds for mu in 1:M_tot
        col = @view C_cc[:, mu]
        cn2 = sum(col[k] * col[k] for k in 1:M_tot)
        abs(cn2) > 1e-14 && (col ./= sqrt(cn2))
    end

    # Multi-channel radial amplitudes U_ch[c][ir, mu] and pairing kernel K_pair[mu, nu]
    K_pair = zeros(ComplexF64, M_tot, M_tot)
    U_ch = [zeros(ComplexF64, n_r, M_tot) for _ in 1:n_ch]
    for c in 1:n_ch
        st_c = channels[c].all_states
        off = offsets[c]
        m_c = length(st_c)
        Uc = U_ch[c]
        for mu in 1:M_tot, j in 1:m_c
            c_jmu = C_cc[off + j, mu]
            uj = st_c[j].u_r
            @inbounds for ir in 1:n_r
                Uc[ir, mu] += c_jmu * uj[ir]
            end
        end
        Uc2 = Uc .* Uc
        K_pair .+= transpose(Uc2) * (w_r .* Uc2)
    end
    K_pair = 0.5 .* (K_pair .+ transpose(K_pair))

    degen = 2.0 # deformed Kramers pair degeneracy (±Ω)
    Delta = fill(ComplexF64(0.5, 0.0), M_tot)
    function _eval_cc_bcs(lam::Float64, Del::Vector{ComplexF64})
        v2 = Vector{ComplexF64}(undef, M_tot)
        kap = Vector{ComplexF64}(undef, M_tot)
        @inbounds for k in 1:M_tot
            dE = E_cc[k] - lam
            Eqp = sqrt(dE * dE + Del[k] * Del[k])
            if real(Eqp) < 0.0
                Eqp = -Eqp
            end
            if abs(Eqp) < 1e-12
                v2[k] = ComplexF64(0.5, 0.0)
                kap[k] = ComplexF64(0.5, 0.0)
            else
                v2[k] = 0.5 * (1.0 - dE / Eqp)
                kap[k] = 0.5 * Del[k] / Eqp
            end
        end
        return v2, kap
    end

    re_E = sort(real.(E_cc))
    lam = isempty(re_E) ? 0.0 : re_E[clamp(round(Int, Float64(N_target) / degen), 1, M_tot)]
    converged = false
    for it in 1:max_iter
        lo, hi = minimum(re_E) - 15.0, maximum(re_E) + 15.0
        for _ in 1:50
            mid = 0.5 * (lo + hi)
            v2_m, _ = _eval_cc_bcs(mid, Delta)
            if degen * real(sum(v2_m)) < N_target
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)
        _, kap = _eval_cc_bcs(lam, Delta)
        Delta_new = g_pair .* (K_pair * kap)
        err = maximum(abs, Delta_new .- Delta)
        mix = it <= 6 ? 0.5 : 0.7
        @. Delta = (1.0 - mix) * Delta + mix * Delta_new
        if err < tol
            converged = true
            break
        end
    end

    v2, kap = _eval_cc_bcs(lam, Delta)
    E_sp_sum = degen * sum(E_cc .* v2)
    E_pair = -0.5 * degen * sum(Delta .* kap)
    E_hfb = E_sp_sum + E_pair

    rho_r = zeros(Float64, n_r)
    channel_weights = zeros(Float64, n_ch)
    for c in 1:n_ch
        Uc = U_ch[c]
        for mu in 1:M_tot
            w_occ = degen * max(0.0, real(v2[mu]))
            @inbounds for ir in 1:n_r
                d = w_occ * abs2(Uc[ir, mu])
                rho_r[ir] += d
                channel_weights[c] += w_r[ir] * d
            end
        end
    end
    norm_r = sum(w_r .* rho_r)
    r2_int = sum(w_r .* (r_grid .^ 2) .* rho_r)
    rms_radius_fm = sqrt(max(0.0, r2_int / max(norm_r, 1e-12)))
    if sum(channel_weights) > 0.0
        channel_weights ./= sum(channel_weights)
    end

    return (
        converged = converged,
        E_hfb = E_hfb,
        E_pair = E_pair,
        lambda = lam,
        Delta = Delta,
        occupations = v2,
        particle_number = degen * real(sum(v2)),
        continuum_width_MeV = max(0.0, -2.0 * imag(E_hfb)),
        rms_radius_fm = rms_radius_fm,
        channel_weights = channel_weights,
        coupled_energies = E_cc,
    )
end

# ---------------------------------------------------------------------------
# Matrix-Contour Berggren / Gamow Continuum Basis (Consolidated from BerggrenGamow)
# ---------------------------------------------------------------------------

struct MatrixBerggrenContour
    vertices_k::Vector{ComplexF64}
    k_quad::Vector{ComplexF64}
    w_quad::Vector{ComplexF64}
    k_max::Float64
end

struct MatrixBerggrenState
    n::Int
    l::Int
    j2::Int
    E::ComplexF64
    k::ComplexF64
    kind::Symbol
    width_gamma::Float64
    u_r::Vector{ComplexF64}
    c_basis::Vector{ComplexF64}
end

struct MatrixBerggrenBasis
    l::Int
    j2::Int
    contour::MatrixBerggrenContour
    bound_states::Vector{MatrixBerggrenState}
    resonant_states::Vector{MatrixBerggrenState}
    scattering_states::Vector{MatrixBerggrenState}
    H_complex::Matrix{ComplexF64}
    eigvals::Vector{ComplexF64}
    U_complex::Matrix{ComplexF64}
    overlap_completeness_err::Float64
end

"""
    gauss_legendre(n::Int, a::Number=-1.0, b::Number=1.0) -> (nodes, weights)

Golub-Welsch Gauss-Legendre quadrature on [a, b] (supports complex endpoints).
"""
function gauss_legendre(n::Int, a::Number=-1.0, b::Number=1.0)
    @assert n >= 1 "Quadrature order n must be >= 1"
    if n == 1
        mid = 0.5 * (a + b)
        return [mid], [b - a]
    end
    beta = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), beta)
    F = eigen(J)
    x = F.values
    w = 2.0 .* (F.vectors[1, :] .^ 2)
    half = 0.5 * (b - a)
    mid  = 0.5 * (a + b)
    return mid .+ half .* x, half .* w
end

function _composite_gl_radial(r_max::Float64; n_panels::Int=12, n_gl::Int=16)
    edges = collect(range(0.0, r_max, length=n_panels + 1))
    r_pts = Float64[]
    w_pts = Float64[]
    for i in 1:n_panels
        rn, wn = gauss_legendre(n_gl, edges[i], edges[i + 1])
        append!(r_pts, rn)
        append!(w_pts, wn)
    end
    return r_pts, w_pts
end

function _gauss_laguerre(n::Int)
    alpha = [2.0 * k - 1.0 for k in 1:n]
    beta  = [Float64(k) for k in 1:(n - 1)]
    J = SymTridiagonal(alpha, beta)
    F = eigen(J)
    return F.values, (F.vectors[1, :] .^ 2)
end

"""
    riccati_bessel_j(l::Int, z::Number) -> ComplexF64

Computes the Riccati-Bessel function j_hat_l(z) = z * j_l(z) for arbitrary complex z
using power series for small |z| and downward Miller recurrence for larger |z|.
"""
function riccati_bessel_j(l::Int, z::Number)::ComplexF64
    zc = ComplexF64(z)
    az = abs(zc)
    if az == 0.0
        return zero(ComplexF64)
    end
    if l == 0
        return sin(zc)
    end
    if az <= max(1.0, 0.5 * l)
        pref = zc^(l + 1)
        for k in 1:l
            pref /= (2 * k + 1)
        end
        term = one(ComplexF64)
        s = term
        z2 = -0.5 * zc * zc
        for m in 1:40
            term *= z2 / (m * (2 * l + 2 * m + 1))
            s += term
            if abs(term) <= 1e-16 * abs(s)
                break
            end
        end
        return pref * s
    end
    l_top = l + max(40, round(Int, 2.0 * az) + 20)
    j_next = zero(ComplexF64)
    j_curr = ComplexF64(1e-150, 0.0)
    j_l_val = zero(ComplexF64)
    j_0_rec = zero(ComplexF64)
    for k in l_top:-1:1
        j_prev = ((2 * k + 1) / zc) * j_curr - j_next
        if k == l + 1
            j_l_val = j_prev
        end
        if k == 1
            j_0_rec = j_prev
        end
        if abs(j_prev) > 1e150
            sc = 1e-150
            j_prev *= sc
            j_curr *= sc
            j_l_val *= sc
        end
        j_next = j_curr
        j_curr = j_prev
    end
    j0_exact = sin(zc)
    return j_l_val * (j0_exact / j_0_rec)
end

function _riccati_hankel_poly(l::Int, z::ComplexF64)
    w0 = ComplexF64(0.0, -1.0)
    if l == 0
        return w0, zero(ComplexF64)
    end
    w1 = -1.0 - 1.0im / z
    if l == 1
        return w1, w0
    end
    w_prev, w_curr = w0, w1
    for k in 1:(l - 1)
        w_next = ((2 * k + 1) / z) * w_curr - w_prev
        w_prev, w_curr = w_curr, w_next
    end
    return w_curr, w_prev
end

"""
    hankel_h1_log_deriv(l::Int, k::Number, R::Float64) -> ComplexF64

Exact reduced-radial Siegert outgoing-wave logarithmic derivative:
    u'(R) / u(R) = 1/R + k * h_l^{(1)'}(kR) / h_l^{(1)}(kR)
Reduces identically to i*k for l = 0.
"""
function hankel_h1_log_deriv(l::Int, k::Number, R::Float64)::ComplexF64
    kc = ComplexF64(k)
    if l == 0
        return 1.0im * kc
    end
    z = kc * R
    w_l, w_lm1 = _riccati_hankel_poly(l, z)
    return kc * (w_lm1 / w_l) - Float64(l) / R
end

"""
    woods_saxon_potential(r, l, j2; V0=-50.0, R0=3.5, a0=0.65, Vso=6.0, Rso=R0, aso=a0)

Standard central + spin-orbit nuclear Woods-Saxon potential (in MeV).
"""
function woods_saxon_potential(r::Float64, l::Int, j2::Int;
                               V0::Float64=-50.0, R0::Float64=3.5, a0::Float64=0.65,
                               Vso::Float64=6.0, Rso::Float64=R0, aso::Float64=a0)::Float64
    exp_c = exp(clamp((r - R0) / a0, -80.0, 80.0))
    f_c = 1.0 / (1.0 + exp_c)
    V_c = V0 * f_c
    if l == 0 || Vso == 0.0
        return V_c
    end
    exp_so = exp(clamp((r - Rso) / aso, -80.0, 80.0))
    df_dr = -exp_so / (aso * (1.0 + exp_so)^2)
    j = 0.5 * j2
    ls = 0.5 * (j * (j + 1.0) - l * (l + 1.0) - 0.75)
    r_eff = max(r, 1e-6)
    V_ls = Vso * (2.0 / r_eff) * df_dr * ls
    return V_c + V_ls
end

@inline function _eval_V(V_r_fn, r::Float64, l::Int, j2::Int)::ComplexF64
    if applicable(V_r_fn, r, l, j2)
        return ComplexF64(V_r_fn(r, l, j2))
    else
        return ComplexF64(V_r_fn(r))
    end
end

"""
    compute_rms_radius(r_grid, w_grid, u_r) -> Float64

Computes sqrt(int r^2 |u(r)|^2 dr / int |u(r)|^2 dr) for a bound reduced radial wavefunction.
"""
function compute_rms_radius(r_grid::AbstractVector{<:Real},
                            w_grid::AbstractVector{<:Real},
                            u_r::AbstractVector{<:Number})::Float64
    num = sum(w_grid[i] * (r_grid[i]^2) * abs2(u_r[i]) for i in eachindex(r_grid))
    den = sum(w_grid[i] * abs2(u_r[i]) for i in eachindex(r_grid))
    return sqrt(real(num / den))
end

"""
    build_berggren_contour(k_peak::ComplexF64, k_mid::ComplexF64, k_max::Float64;
                           n_seg::Tuple{Int,Int,Int}=(12, 12, 16)) -> MatrixBerggrenContour

Builds a 3-segment Gauss-Legendre Berggren contour L+ in the complex-k plane:
  0 -> k_peak -> k_mid -> k_max + 0i.
"""
function build_berggren_contour(k_peak::ComplexF64, k_mid::ComplexF64, k_max::Float64;
                                n_seg::Tuple{Int,Int,Int}=(12, 12, 16))::MatrixBerggrenContour
    @assert k_max > 0.0 "k_max must be positive"
    vertices = ComplexF64[0.0 + 0.0im, k_peak, k_mid, ComplexF64(k_max, 0.0)]
    k_quad = ComplexF64[]
    w_quad = ComplexF64[]
    for seg in 1:3
        kn, wn = gauss_legendre(n_seg[seg], vertices[seg], vertices[seg + 1])
        append!(k_quad, kn)
        append!(w_quad, wn)
    end
    return MatrixBerggrenContour(vertices, k_quad, w_quad, k_max)
end

build_berggren_contour(k_peak::Number, k_mid::Number, k_max::Real;
                       n_seg::Tuple{Int,Int,Int}=(12, 12, 16))::MatrixBerggrenContour =
    build_berggren_contour(ComplexF64(k_peak), ComplexF64(k_mid), Float64(k_max); n_seg=n_seg)

function _integrate_numerov_bidirectional(V_r_fn, l::Int, j2::Int, mu_mass::Float64,
                                          k::ComplexF64, R_match::Float64, dr::Float64)
    hbar2_2mu = (HBARC_MEV_FM^2) / (2.0 * mu_mass)
    inv_h2_2mu = 1.0 / hbar2_2mu
    N_match = round(Int, R_match / dr)
    h = R_match / N_match
    r = [j * h for j in 0:N_match]
    Q = Vector{ComplexF64}(undef, N_match + 1)
    k2 = k * k
    ll1 = Float64(l * (l + 1))

    V0 = _eval_V(V_r_fn, 1e-6, l, j2)
    Q[1] = zero(ComplexF64)
    @inbounds for idx in 2:(N_match + 1)
        ri = r[idx]
        Vi = _eval_V(V_r_fn, ri, l, j2)
        Q[idx] = k2 - ll1 / (ri * ri) - inv_h2_2mu * Vi
    end

    m_idx = clamp(round(Int, 4.0 / h) + 1, 6, N_match - 4)
    h2_12 = (h * h) / 12.0

    u_out = zeros(ComplexF64, m_idx + 2)
    c_lead = (k2 - inv_h2_2mu * V0) / (2.0 * (2 * l + 3))
    u_out[1] = zero(ComplexF64)
    u_out[2] = (h^(l + 1)) * (1.0 - c_lead * h^2)
    u_out[3] = ((2.0 * h)^(l + 1)) * (1.0 - c_lead * (2.0 * h)^2)
    @inbounds for idx in 3:(m_idx + 1)
        num = 2.0 * (1.0 - 5.0 * h2_12 * Q[idx]) * u_out[idx] -
              (1.0 + h2_12 * Q[idx - 1]) * u_out[idx - 1]
        den = 1.0 + h2_12 * Q[idx + 1]
        u_out[idx + 1] = num / den
    end

    u_in = zeros(ComplexF64, N_match + 1)
    w_R, _   = _riccati_hankel_poly(l, k * r[N_match + 1])
    w_Rm1, _ = _riccati_hankel_poly(l, k * r[N_match])
    u_in[N_match + 1] = w_R
    u_in[N_match]     = w_Rm1 * exp(-1.0im * k * h)
    @inbounds for idx in N_match:-1:(m_idx - 1)
        num = 2.0 * (1.0 - 5.0 * h2_12 * Q[idx]) * u_in[idx] -
              (1.0 + h2_12 * Q[idx + 1]) * u_in[idx + 1]
        den = 1.0 + h2_12 * Q[idx - 1]
        u_in[idx - 1] = num / den
        if abs(u_in[idx - 1]) > 1e100
            u_in[(idx - 1):(N_match + 1)] .*= 1e-100
        end
    end

    uo_m  = u_out[m_idx]
    upo_m = (u_out[m_idx - 2] - 8.0 * u_out[m_idx - 1] + 8.0 * u_out[m_idx + 1] - u_out[m_idx + 2]) / (12.0 * h)
    ui_m  = u_in[m_idx]
    upi_m = (u_in[m_idx - 2] - 8.0 * u_in[m_idx - 1] + 8.0 * u_in[m_idx + 1] - u_in[m_idx + 2]) / (12.0 * h)

    wronskian = upo_m * ui_m - uo_m * upi_m
    scale = max(1e-30, (abs(uo_m) + abs(upo_m)) * (abs(ui_m) + abs(upi_m)))

    u_full = Vector{ComplexF64}(undef, N_match + 1)
    u_full[1:m_idx] = u_out[1:m_idx]
    splice_fac = abs(ui_m) > 1e-30 ? (uo_m / ui_m) : (upo_m / upi_m)
    u_full[(m_idx + 1):(N_match + 1)] = splice_fac .* u_in[(m_idx + 1):(N_match + 1)]

    return r, u_full, wronskian, scale
end

function _siegert_mismatch(V_r_fn, l::Int, j2::Int, mu_mass::Float64,
                           k::ComplexF64, R_match::Float64, dr::Float64)
    _, _, wronskian, scale = _integrate_numerov_bidirectional(V_r_fn, l, j2, mu_mass, k, R_match, dr)
    return wronskian, scale
end

function _c_normalize_siegert!(u::Vector{ComplexF64}, r::Vector{Float64},
                               l::Int, k::ComplexF64, R_match::Float64)
    n = length(r)
    h = r[2] - r[1]
    int_in = zero(ComplexF64)
    if isodd(n)
        int_in = u[1]^2 + u[end]^2
        for i in 2:(n - 1)
            w = iseven(i) ? 4.0 : 2.0
            int_in += w * (u[i]^2)
        end
        int_in *= h / 3.0
    else
        for i in 1:(n - 1)
            int_in += 0.5 * h * (u[i]^2 + u[i + 1]^2)
        end
    end

    t_lag, w_lag = _gauss_laguerre(20)
    u_R = u[end]
    z_R = k * R_match
    w_l_R, _ = _riccati_hankel_poly(l, z_R)
    int_out = zero(ComplexF64)
    for m in eachindex(t_lag)
        z_m = z_R + 0.5im * t_lag[m]
        w_l_m, _ = _riccati_hankel_poly(l, z_m)
        ratio = (l == 0) ? one(ComplexF64) : (w_l_m / w_l_R)
        int_out += w_lag[m] * (ratio^2)
    end
    int_out *= (u_R^2) * (1.0im / (2.0 * k))

    norm_sq = int_in + int_out
    u ./= sqrt(norm_sq)
    return u
end

"""
    solve_gamow_siegert_poles(V_r_fn, l::Int, j2::Int, mu_mass::Float64;
                              k_seeds, R_match=15.0, dr=0.02, tol=1e-12, max_iter=60)

Finds bound and Gamow resonant Siegert poles for reduced radial equation u'' + Q u = 0
using bidirectional complex Numerov + Newton-Raphson with exact outgoing-wave Siegert BC.
"""
function solve_gamow_siegert_poles(V_r_fn, l::Int, j2::Int, mu_mass::Float64;
                                   k_seeds::AbstractVector{<:Number}=ComplexF64[0.3im, 0.3 - 0.05im],
                                   R_match::Float64=15.0,
                                   dr::Float64=0.02,
                                   tol::Float64=1e-12,
                                   max_iter::Int=60)::Vector{MatrixBerggrenState}
    hbar2_2mu = (HBARC_MEV_FM^2) / (2.0 * mu_mass)
    poles = MatrixBerggrenState[]
    found_k = ComplexF64[]

    for k_init in k_seeds
        k = ComplexF64(k_init)
        converged = false
        for _ in 1:max_iter
            f0, sc0 = _siegert_mismatch(V_r_fn, l, j2, mu_mass, k, R_match, dr)
            if abs(f0) / sc0 < tol
                converged = true
                break
            end
            dk = max(1e-7, 1e-6 * abs(k))
            fp, _ = _siegert_mismatch(V_r_fn, l, j2, mu_mass, k + dk, R_match, dr)
            fm, _ = _siegert_mismatch(V_r_fn, l, j2, mu_mass, k - dk, R_match, dr)
            df = (fp - fm) / (2.0 * dk)
            if abs(df) < 1e-30 * sc0
                break
            end
            step = f0 / df
            max_step = 0.20 * max(0.2, abs(k))
            if abs(step) > max_step
                step *= max_step / abs(step)
            end
            k = k - step
            if abs(step) < tol * max(1.0, abs(k))
                f_chk, sc_chk = _siegert_mismatch(V_r_fn, l, j2, mu_mass, k, R_match, dr)
                if abs(f_chk) / sc_chk < 1e-10
                    converged = true
                    break
                end
            end
        end

        if !converged || abs(k) < 1e-6
            continue
        end
        if real(k) < -1e-6 || (abs(real(k)) < 1e-6 && imag(k) < 0.0)
            continue
        end
        if any(kp -> abs(k - kp) < 1e-5, found_k)
            continue
        end
        push!(found_k, k)

        r_vec, u_vec, _, _ = _integrate_numerov_bidirectional(V_r_fn, l, j2, mu_mass, k, R_match, dr)
        _c_normalize_siegert!(u_vec, r_vec, l, k, R_match)

        E = hbar2_2mu * k * k
        gamma = -2.0 * imag(E)
        kind = (abs(real(k)) < 1e-6 && imag(k) > 0.0) ? :bound : :resonant
        if kind == :bound
            E = ComplexF64(real(E), 0.0)
            gamma = 0.0
        end
        push!(poles, MatrixBerggrenState(length(poles) + 1, l, j2, E, k, kind, gamma, u_vec, ComplexF64[]))
    end

    sort!(poles, by = s -> (real(s.E), -imag(s.E)))
    return [MatrixBerggrenState(i, p.l, p.j2, p.E, p.k, p.kind, p.width_gamma, p.u_r, p.c_basis)
            for (i, p) in enumerate(poles)]
end

"""
    ho_radial_basis(r_grid::AbstractVector{<:Real}, l::Int, n_states::Int; b::Float64=2.0)

Computes exact orthonormal 3D Harmonic Oscillator reduced radial wavefunctions u_{n,l}(r)
with int_0^inf u_{n,l}(r) u_{m,l}(r) dr = delta_{n,m}.
"""
function ho_radial_basis(r_grid::AbstractVector{<:Real}, l::Int, n_states::Int; b::Float64=2.0)::Matrix{Float64}
    nr = length(r_grid)
    Phi = zeros(Float64, nr, n_states)
    alpha = l + 0.5
    log_gamma_half = 0.5 * log(pi)
    log_gamma_0 = log_gamma_half
    for m in 0:l
        log_gamma_0 += log(m + 0.5)
    end
    for n in 0:(n_states - 1)
        log_fn = n == 0 ? 0.0 : sum(log(k) for k in 1:n)
        log_gn = log_gamma_0 + (n == 0 ? 0.0 : sum(log(k + alpha) for k in 1:n))
        norm_c = sqrt(2.0 / b) * exp(0.5 * (log_fn - log_gn))
        for (i, r) in enumerate(r_grid)
            rho = r / b
            x = rho * rho
            L_prev = 0.0
            L_curr = 1.0
            for k in 1:n
                L_next = ((2 * k - 1 + alpha - x) * L_curr - (k - 1 + alpha) * L_prev) / k
                L_prev, L_curr = L_curr, L_next
            end
            Phi[i, n + 1] = norm_c * (rho^(l + 1)) * exp(-0.5 * x) * L_curr
        end
    end
    return Phi
end

function _biorthogonal_c_normalize!(V::Matrix{ComplexF64}, eigvals::Vector{ComplexF64})
    M = size(V, 2)
    used = falses(M)
    for i in 1:M
        if used[i]
            continue
        end
        cluster = [i]
        for j in (i + 1):M
            if !used[j] && abs(eigvals[j] - eigvals[i]) < 1e-8 * max(1.0, abs(eigvals[i]))
                push!(cluster, j)
            end
        end
        for idx in cluster
            used[idx] = true
            v = V[:, idx]
            for prev in cluster
                prev >= idx && break
                vp = V[:, prev]
                v .-= dot(conj.(vp), v) .* vp
            end
            c_norm = sqrt(sum(v .* v))
            V[:, idx] = v ./ c_norm
        end
    end
    return V
end

function _is_above_contour(k::ComplexF64, contour::MatrixBerggrenContour; margin::Float64=1e-4)::Bool
    kr = real(k)
    ki = imag(k)
    if kr <= 1e-5 || kr >= contour.k_max - 1e-5 || ki >= -1e-6
        return false
    end
    verts = contour.vertices_k
    for seg in 1:(length(verts) - 1)
        z1, z2 = verts[seg], verts[seg + 1]
        x1, x2 = real(z1), real(z2)
        if x1 - 1e-9 <= kr <= x2 + 1e-9 && x2 > x1
            t = (kr - x1) / (x2 - x1)
            k_cont_imag = imag(z1) + t * (imag(z2) - imag(z1))
            if ki > k_cont_imag + margin
                return true
            end
        end
    end
    return false
end

"""
    berggren_completeness_matrix(states, w_grid, Phi_L2) -> Matrix{ComplexF64}

Projects P_Berg = sum_{n} |u_n><u~_n| onto the fixed physical L^2 test subspace Phi_L2
via direct coordinate-space c-integration int phi_mu(r) u_n(r) dr.
"""
function berggren_completeness_matrix(states::AbstractVector{MatrixBerggrenState},
                                      w_grid::AbstractVector{<:Real},
                                      Phi_L2::AbstractMatrix{<:Real})::Matrix{ComplexF64}
    n_test = size(Phi_L2, 2)
    P_proj = zeros(ComplexF64, n_test, n_test)
    for st in states
        ov = Vector{ComplexF64}(undef, n_test)
        for mu in 1:n_test
            s = zero(ComplexF64)
            @inbounds for i in eachindex(w_grid)
                s += w_grid[i] * Phi_L2[i, mu] * st.u_r[i]
            end
            ov[mu] = s
        end
        for mu in 1:n_test, nu in 1:n_test
            P_proj[mu, nu] += ov[mu] * ov[nu]
        end
    end
    return P_proj
end

"""
    build_berggren_basis_matrix(V_r_fn, l::Int, j2::Int, contour::MatrixBerggrenContour;
                                mu_mass=939.0, r_grid=nothing, w_grid=nothing,
                                ho_b=2.0, n_ho_test=4) -> MatrixBerggrenBasis
"""
function build_berggren_basis_matrix(V_r_fn, l::Int, j2::Int, contour::MatrixBerggrenContour;
                                     mu_mass::Float64=939.0,
                                     r_grid=nothing,
                                     w_grid=nothing,
                                     ho_b::Float64=2.0,
                                     n_ho_test::Int=4)::MatrixBerggrenBasis
    if r_grid === nothing
        r_vec, w_vec = _composite_gl_radial(25.0; n_panels=12, n_gl=16)
    else
        r_vec = Float64.(collect(r_grid))
        if w_grid === nothing
            nr = length(r_vec)
            w_vec = zeros(Float64, nr)
            if nr == 1
                w_vec[1] = 1.0
            else
                w_vec[1] = 0.5 * (r_vec[2] - r_vec[1])
                for i in 2:(nr - 1)
                    w_vec[i] = 0.5 * (r_vec[i + 1] - r_vec[i - 1])
                end
                w_vec[nr] = 0.5 * (r_vec[nr] - r_vec[nr - 1])
            end
        else
            w_vec = Float64.(collect(w_grid))
        end
    end

    M = length(contour.k_quad)
    nr = length(r_vec)
    hbar2_2mu = (HBARC_MEV_FM^2) / (2.0 * mu_mass)
    pref_k = sqrt(2.0 / pi)

    J_mat = Matrix{ComplexF64}(undef, nr, M)
    sqrt_w_k = sqrt.(contour.w_quad)
    @inbounds for i in 1:M
        ki = contour.k_quad[i]
        for q in 1:nr
            J_mat[q, i] = pref_k * riccati_bessel_j(l, ki * r_vec[q])
        end
    end

    V_rad = [_eval_V(V_r_fn, r_vec[q], l, j2) * w_vec[q] for q in 1:nr]
    JV = J_mat .* V_rad
    V_mat = transpose(J_mat) * JV

    H_complex = Matrix{ComplexF64}(undef, M, M)
    @inbounds for j in 1:M, i in 1:M
        H_complex[i, j] = sqrt_w_k[i] * V_mat[i, j] * sqrt_w_k[j]
    end
    for i in 1:M
        H_complex[i, i] += hbar2_2mu * (contour.k_quad[i]^2)
    end
    H_complex = 0.5 .* (H_complex .+ transpose(H_complex))

    F = eigen(H_complex)
    eigvals = ComplexF64.(F.values)
    U_complex = ComplexF64.(F.vectors)

    perm = sortperm(eigvals, by = e -> (real(e), -imag(e)))
    eigvals = eigvals[perm]
    U_complex = U_complex[:, perm]
    _biorthogonal_c_normalize!(U_complex, eigvals)

    U_coord = J_mat * (Diagonal(sqrt_w_k) * U_complex)

    bound_states = MatrixBerggrenState[]
    resonant_states = MatrixBerggrenState[]
    scattering_states = MatrixBerggrenState[]

    for n in 1:M
        En = eigvals[n]
        kn = sqrt(En / hbar2_2mu)
        if real(En) < 0.0 && abs(imag(En)) < 1e-5
            kn = 1.0im * abs(sqrt(-En / hbar2_2mu))
            kind = :bound
            gamma = 0.0
            st = MatrixBerggrenState(length(bound_states) + 1, l, j2, ComplexF64(real(En), 0.0),
                                     kn, kind, gamma, U_coord[:, n], U_complex[:, n])
            push!(bound_states, st)
        else
            if real(kn) < 0.0
                kn = -kn
            end
            if _is_above_contour(kn, contour; margin=1e-4) && imag(En) < -1e-6
                kind = :resonant
                gamma = -2.0 * imag(En)
                st = MatrixBerggrenState(length(resonant_states) + 1, l, j2, En, kn, kind,
                                         gamma, U_coord[:, n], U_complex[:, n])
                push!(resonant_states, st)
            else
                kind = :scattering
                gamma = max(0.0, -2.0 * imag(En))
                st = MatrixBerggrenState(length(scattering_states) + 1, l, j2, En, kn, kind,
                                         gamma, U_coord[:, n], U_complex[:, n])
                push!(scattering_states, st)
            end
        end
    end

    Phi_L2 = ho_radial_basis(r_vec, l, n_ho_test; b=ho_b)
    all_states = vcat(bound_states, resonant_states, scattering_states)
    P_proj = berggren_completeness_matrix(all_states, w_vec, Phi_L2)
    completeness_err = norm(P_proj - Matrix{ComplexF64}(I, n_ho_test, n_ho_test))

    return MatrixBerggrenBasis(l, j2, contour, bound_states, resonant_states, scattering_states,
                               H_complex, eigvals, U_complex, completeness_err)
end

end # module BerggrenGamowBasis
