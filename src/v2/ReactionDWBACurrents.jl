# SPDX-License-Identifier: Apache-2.0
# Native Julia DWBA / Optical-Model Reaction Solver & 0νββ Chiral Two-Body Currents + g_ν^NN
# Clean-room original Apache-2.0 implementation using Julia stdlib only.

module ReactionDWBACurrents

using LinearAlgebra

export OpticalPotential,
       BoundStateParams,
       OpticalScatteringResult,
       DWBAReactionResult,
       Chiral0nubbParams,
       Chiral0nubbResult,
       coulomb_sigma,
       koning_delaroche_potential,
       solve_optical_scattering,
       solve_bound_state_radial,
       compute_dwba_cross_section,
       compute_dwba_cross_section_from_frame,
       chiral_2b_axial_form_factor,
       compute_0nubb_chiral_2b_and_contact,
       OpticalPotentialParams,
       ReactionChannel,
       DWBResult,
       MatrixTripotentFrame,
       make_tripotent_frame,
       gradeP2,
       gradeP1,
       grade0,
       gradeM1,
       gradeM2,
       koning_delaroche_omp,
       daehnick_deuteron_omp,
       gdp08_mass3_omp,
       coulomb_FG,
       coulomb_phase_shift,
       transfer_amplitude_from_tripotent,
       solve_bound_radial_state,
       build_2n_coherent_form_factor,
       compute_dwba_differential_cross_section,
       pwba_analytic_cross_section,
       clebsch_gordan

# Physical constants (CODATA)
const HBARC_MEV_FM = 197.3269804
const ALPHA_EM     = 1.0 / 137.035999084
const E2_MEV_FM    = ALPHA_EM * HBARC_MEV_FM
const AMU_MEV      = 931.4941024
const MP_MEV       = 938.27208816
const MN_MEV       = 939.56542052
const MPI_MEV      = 138.039
const FPI_MEV      = 92.4
const LAMBDA_CHI_MEV = 700.0
const LAMBDA_A_MEV = 1086.0
const LAMBDA_V_MEV = 850.0
const MN_AVG_MEV   = 0.5 * (MP_MEV + MN_MEV)
const MD_MEV       = 1875.61294257
const MT_MEV       = 2808.92113298
const MHE3_MEV     = 2808.39160743

# ============================================================================
# 1. Exact Public Data Structures (SPEC.md §2.5)
# ============================================================================

struct OpticalPotential
    V_v::Float64
    r_v::Float64
    a_v::Float64
    W_v::Float64
    W_d::Float64
    r_w::Float64
    a_w::Float64
    V_so::Float64
    r_so::Float64
    a_so::Float64
    r_c::Float64
    Z_proj::Int
    A_proj::Int
    Z_targ::Int
    A_targ::Int
    E_lab_MeV::Float64
end

struct BoundStateParams
    V0_MeV::Float64
    Vso_MeV::Float64
    r0_fm::Float64
    a_fm::Float64
    r_c_fm::Float64
    n_nodes::Int
    l::Int
    j2::Int
    E_bind_MeV::Float64
    Z_core::Int
    A_core::Int
    Z_val::Int
    A_val::Int
end

struct OpticalScatteringResult
    l_max::Int
    k_cm::Float64
    eta::Float64
    S_matrix::Dict{Tuple{Int,Int},ComplexF64}
    theta_deg::Vector{Float64}
    dsigma_domega_mb_sr::Vector{Float64}
    ratio_to_rutherford::Vector{Float64}
    sigma_reaction_mb::Float64
    optical_theorem_err::Float64
end

struct DWBAReactionResult
    grade::Int
    l_tr::Int
    j2_tr::Int
    S_factor::Float64
    amplitude::ComplexF64
    theta_deg::Vector{Float64}
    dsigma_domega_mb_sr::Vector{Float64}
    sigma_integrated_mb::Float64
    scaling_residual::Float64
end

struct Chiral0nubbParams
    g_A::Float64
    g_V::Float64
    c_3::Float64
    c_4::Float64
    c_D::Float64
    rho_eff_fm3::Float64
    g_nu_NN::Float64
    Lambda_MeV::Float64
    E_bar_MeV::Float64
end

function Chiral0nubbParams(;
    g_A::Float64 = 1.27,
    g_V::Float64 = 1.0,
    c_3::Float64 = -3.4,
    c_4::Float64 = 3.4,
    c_D::Float64 = -0.2,
    rho_eff_fm3::Float64 = 0.11,
    g_nu_NN::Float64 = 1.3,
    Lambda_MeV::Float64 = 500.0,
    E_bar_MeV::Float64 = 9.41,
)
    return Chiral0nubbParams(g_A, g_V, c_3, c_4, c_D, rho_eff_fm3, g_nu_NN, Lambda_MeV, E_bar_MeV)
end

struct Chiral0nubbResult
    M0nu_F::Float64
    M0nu_GT::Float64
    M0nu_T::Float64
    M0nu_2b::Float64
    M0nu_cont::Float64
    M0nu_tot::Float64
    quenching_ratio_2b::Float64
    rg_variation_by_Lambda::Dict{Float64,Float64}
end

# ============================================================================
# 2. Pure-Julia Special Functions: Clebsch-Gordan, Legendre, Gauss-Legendre
# ============================================================================

function _cg_coeff(j1::Real, m1::Real, j2::Real, m2::Real, J::Real, M::Real)::Float64
    abs(m1 + m2 - M) > 1e-9 && return 0.0
    a1, a2, aJ = round(Int, 2 * j1), round(Int, 2 * j2), round(Int, 2 * J)
    b1, b2, bM = round(Int, 2 * m1), round(Int, 2 * m2), round(Int, 2 * M)
    (abs(b1) > a1 || abs(b2) > a2 || abs(bM) > aJ) && return 0.0
    (aJ < abs(a1 - a2) || aJ > a1 + a2) && return 0.0
    isodd(a1 + a2 - aJ) && return 0.0
    (isodd(a1 - b1) || isodd(a2 - b2) || isodd(aJ - bM)) && return 0.0

    fac(n::Int) = factorial(big(n))
    t1 = (a1 + a2 - aJ) ÷ 2
    t2 = (a1 - a2 + aJ) ÷ 2
    t3 = (-a1 + a2 + aJ) ÷ 2
    t4 = (a1 + a2 + aJ) ÷ 2 + 1
    pref1 = sqrt(Float64(big(aJ + 1) * fac(t1) * fac(t2) * fac(t3)) / Float64(fac(t4)))

    s1p, s1m = (a1 + b1) ÷ 2, (a1 - b1) ÷ 2
    s2p, s2m = (a2 + b2) ÷ 2, (a2 - b2) ÷ 2
    sJp, sJm = (aJ + bM) ÷ 2, (aJ - bM) ÷ 2
    pref2 = sqrt(Float64(fac(s1p) * fac(s1m) * fac(s2p) * fac(s2m) * fac(sJp) * fac(sJm)))

    c1 = (aJ - a2 + b1) ÷ 2
    c2 = (aJ - a1 - b2) ÷ 2
    kmin = max(0, -c1, -c2)
    kmax = min(t1, s1m, s2p)
    s = 0.0
    for k in kmin:kmax
        denom = fac(k) * fac(t1 - k) * fac(s1m - k) * fac(s2p - k) * fac(c1 + k) * fac(c2 + k)
        s += (isodd(k) ? -1.0 : 1.0) / Float64(denom)
    end
    return pref1 * pref2 * s
end

"""Gauss-Legendre nodes and weights on [-1, 1] via Golub-Welsch."""
function _gauss_legendre(n::Int)
    n == 1 && return [0.0], [2.0]
    b = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(n), b)
    F = eigen(J)
    x = F.values
    w = 2.0 .* (F.vectors[1, :] .^ 2)
    return x, w
end

"""
Associated Legendre P_l^m(x) (without Condon-Shortley phase) for 0 <= m <= l, |x| <= 1,
plus derivative P_l^1(x) helper.
"""
function _assoc_legendre_table(l_max::Int, m_max::Int, x::Float64)
    xc = clamp(x, -1.0, 1.0)
    s = sqrt(max(0.0, 1.0 - xc * xc))
    P = zeros(Float64, l_max + 1, m_max + 1)
    P[1, 1] = 1.0
    for m in 0:min(m_max, l_max)
        if m > 0
            pmm = 1.0
            for k in 1:m
                pmm *= (2 * k - 1) * s
            end
            P[m + 1, m + 1] = pmm
        end
        if m + 1 <= l_max
            P[m + 2, m + 1] = xc * (2 * m + 1) * P[m + 1, m + 1]
        end
        for l in (m + 2):l_max
            P[l + 1, m + 1] = ((2 * l - 1) * xc * P[l, m + 1] - (l + m - 1) * P[l - 1, m + 1]) / (l - m)
        end
    end
    return P
end

"""Spherical harmonic Y_{l,m}(theta, phi=0) with standard Condon-Shortley phase."""
function _sph_harm_phi0(l::Int, m::Int, P::Matrix{Float64})::Float64
    abs(m) > l && return 0.0
    am = abs(m)
    # log-factorial ratio sqrt((l-am)!/(l+am)!)
    ratio = 1.0
    for k in (l - am + 1):(l + am)
        ratio /= Float64(k)
    end
    norm_f = sqrt((2 * l + 1) / (4.0 * pi) * ratio)
    val = norm_f * P[l + 1, am + 1]
    if m > 0 && isodd(m)
        val = -val
    end
    return val
end

function _sph_bessel_j(l::Int, x::Float64)::Float64
    ax = abs(x)
    if ax < 1e-7
        if l == 0
            return 1.0 - x^2 / 6.0 + x^4 / 120.0
        elseif l == 1
            return x / 3.0 - x^3 / 30.0
        elseif l == 2
            return x^2 / 15.0 - x^4 / 210.0
        else
            return 0.0
        end
    end
    if ax < l + 2.0
        # Miller downward recurrence for numerical stability
        m_start = l + max(30, Int(ceil(ax)) + 20)
        j_next = 0.0
        j_curr = 1.0e-100
        j_l = 0.0
        j_0 = 0.0
        for k in m_start:-1:1
            j_prev = ((2 * k + 1) / x) * j_curr - j_next
            if k - 1 == l
                j_l = j_prev
            end
            if k - 1 == 0
                j_0 = j_prev
            end
            j_next, j_curr = j_curr, j_prev
            if abs(j_curr) > 1e100
                j_next *= 1e-100
                j_curr *= 1e-100
                j_l    *= 1e-100
                j_0    *= 1e-100
            end
        end
        scale = (sin(x) / x) / j_0
        return (l == 0 ? 1.0 : j_l / j_0) * (sin(x) / x)
    end
    j0 = sin(x) / x
    l == 0 && return j0
    j1 = sin(x) / x^2 - cos(x) / x
    l == 1 && return j1
    for k in 1:(l - 1)
        j2 = ((2 * k + 1) / x) * j1 - j0
        j0, j1 = j1, j2
    end
    return j1
end

# ============================================================================
# 3. Pure-Julia Coulomb Phase Shift & Wavefunctions (Wronskian < 1e-11)
# ============================================================================

"""
Coulomb phase shift sigma_l(eta) = arg Gamma(l + 1 + i*eta) to machine precision.
"""
function coulomb_sigma(l::Int, eta::Float64)::Float64
    eta == 0.0 && return 0.0
    # Shift up to Re(z) = N + 1 via Gamma(1 + i*eta) = Gamma(N + 1 + i*eta) / prod_{k=1}^N (k + i*eta)
    N = 16
    z = ComplexF64(N + 1, eta)
    # Bernoulli numbers B_2, B_4, B_6, B_8, B_10, B_12
    b2m = (1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0, 5.0 / 66.0, -691.0 / 2730.0)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    asym = (z - 0.5) * log(z) - z + 0.5 * log(2.0 * pi)
    zp = inv_z
    for m in 1:6
        asym += (b2m[m] / (2 * m * (2 * m - 1))) * zp
        zp *= inv_z2
    end
    sig0 = imag(asym)
    for k in 1:N
        sig0 -= atan(eta, Float64(k))
    end
    sig = sig0
    for k in 1:l
        sig += atan(eta, Float64(k))
    end
    return sig
end

"""Miller downward recurrence for unnormalized (F_l, F_l') at arbitrary rho > 0."""
function _coulomb_F_unnorm_miller(l::Int, eta::Float64, rho::Float64)
    k_max = max(l + 50, Int(ceil(rho + 2.0 * abs(eta))) + 50)
    f_next = 0.0
    f_curr = 1.0e-100
    f_l = 0.0
    f_lp1 = 0.0
    for k in k_max:-1:(l + 1)
        Sk = k / rho + eta / k
        Sk1 = (k + 1) / rho + eta / (k + 1)
        Rk = sqrt(1.0 + (eta / k)^2)
        Rk1 = sqrt(1.0 + (eta / (k + 1))^2)
        f_prev = ((Sk + Sk1) * f_curr - Rk1 * f_next) / Rk
        if k == l + 1
            f_lp1 = f_curr
            f_l = f_prev
        end
        f_next, f_curr = f_curr, f_prev
        mabs = max(abs(f_curr), abs(f_next))
        if mabs > 1e100
            sc = 1e-100
            f_curr *= sc
            f_next *= sc
            f_l *= sc
            f_lp1 *= sc
        elseif mabs < 1e-200 && mabs > 0.0
            sc = 1e150
            f_curr *= sc
            f_next *= sc
            f_l *= sc
            f_lp1 *= sc
        end
    end
    Sl1 = (l + 1) / rho + eta / (l + 1)
    Rl1 = sqrt(1.0 + (eta / (l + 1))^2)
    fp_l = Sl1 * f_l - Rl1 * f_lp1
    # Normalize unnormalized pair to unit Euclidean norm while preserving sign
    nrm = hypot(f_l, fp_l)
    return f_l / nrm, fp_l / nrm
end

"""Steed's CF2 for p + i*q = (G_l' + i*F_l') / (G_l + i*F_l) in the outer region."""
function _coulomb_cf2(l::Int, eta::Float64, rho::Float64; max_iter::Int=2000)::ComplexF64
    b0 = ComplexF64(0.0, 1.0 - eta / rho)
    # Modified Lentz's method for CF: b0 + (i/rho) * K_{k=1}^infty a_k / b_k
    tiny = 1.0e-300
    f = tiny + 0.0im
    C = f
    D = 0.0 + 0.0im
    pref = ComplexF64(0.0, 1.0 / rho)
    for k in 1:max_iter
        ak = ComplexF64(k - 1 - l, eta) * ComplexF64(k + l, eta)
        if k == 1
            ak *= pref
        end
        bk = ComplexF64(2.0 * (rho - eta), 2.0 * k)
        D = bk + ak * D
        abs(D) < tiny && (D = tiny + 0.0im)
        D = 1.0 / D
        C = bk + ak / C
        abs(C) < tiny && (C = tiny + 0.0im)
        delta = C * D
        f *= delta
        if k > 2 && abs(delta - 1.0) < 1.0e-15
            break
        end
    end
    return b0 + f
end

"""Integrate l=0 Coulomb ODE u'' + (1 - 2*eta/r)*u = 0 inward via degree-14 local Taylor series."""
function _integrate_G0_inward(eta::Float64, rho_start::Float64, G_start::Float64, Gp_start::Float64, rho_end::Float64)
    r = rho_start
    u = G_start
    up = Gp_start
    c = Vector{Float64}(undef, 17)
    while r > rho_end + 1e-15
        # Adaptive step proportional to distance to origin and oscillation scale
        h_max = min(0.08, 0.25 * r, 0.08 / sqrt(max(1.0, abs(1.0 - 2.0 * eta / r))))
        dr = max(rho_end - r, -h_max)
        # Local Taylor expansion around r: (r + dt)*u'' + (r + dt - 2*eta)*u = 0
        # => r*c_2*2 + (r - 2*eta)*u_0 = 0, etc.
        # Write (r + x) * u''(x) + (r - 2*eta + x) * u(x) = 0 with u(x) = sum c[k+1]*x^k
        c[1] = u
        c[2] = up
        inv_r = 1.0 / r
        a0 = r - 2.0 * eta
        for k in 0:14
            # (k+2)*(k+1)*r*c[k+3] + (k+1)*k*c[k+2] + a0*c[k+1] + (k>=1 ? c[k] : 0) = 0
            rhs = -a0 * c[k + 1] - (k >= 1 ? c[k] : 0.0) - (k + 1) * k * c[k + 2]
            c[k + 3] = rhs * inv_r / Float64((k + 2) * (k + 1))
        end
        u_new = 0.0
        up_new = 0.0
        dtp = 1.0
        for k in 0:16
            u_new += c[k + 1] * dtp
            if k >= 1
                up_new += Float64(k) * c[k + 1] * (dtp / dr)
            end
            dtp *= dr
        end
        r += dr
        u = u_new
        up = up_new
    end
    return u, up
end

"""
    coulomb_FG(l::Int, eta::Float64, rho::Float64) -> (F, Fp, G, Gp)

Pure-Julia regular and irregular Coulomb wavefunctions F_l(eta, rho), G_l(eta, rho)
and their radial derivatives F_l', G_l' with respect to rho, satisfying the
exact Wronskian F_l' * G_l - F_l * G_l' = 1 (< 1e-11 accuracy across eta >= 0).
"""
function coulomb_FG(l::Int, eta::Float64, rho::Float64)
    l >= 0 || throw(ArgumentError("l must be >= 0, got $l"))
    rho > 0.0 || throw(ArgumentError("rho must be > 0, got $rho"))

    if eta == 0.0
        if l == 0
            F = sin(rho)
            Fp = cos(rho)
            G = cos(rho)
            Gp = -sin(rho)
            return F, Fp, G, Gp
        end
        # Regular spherical Riccati-Bessel F_l = rho * j_l(rho)
        F = rho * _sph_bessel_j(l, rho)
        Fm1 = rho * _sph_bessel_j(l - 1, rho)
        Fp = Fm1 - (l / rho) * F
        # Irregular spherical Riccati-Neumann G_l = -rho * y_l(rho)
        g0 = cos(rho)
        g1 = cos(rho) / rho + sin(rho)
        gm1 = g0
        g_curr = g1
        for k in 1:(l - 1)
            g_next = ((2 * k + 1) / rho) * g_curr - gm1
            gm1, g_curr = g_curr, g_next
        end
        G = l == 1 ? g1 : g_curr
        Gm1 = l == 1 ? g0 : gm1
        Gp = Gm1 - (l / rho) * G
        return F, Fp, G, Gp
    end

    rho_tp = eta + sqrt(eta^2 + Float64(l * (l + 1)))
    if rho >= max(rho_tp + 2.0, 2.5)
        ft, fpt = _coulomb_F_unnorm_miller(l, eta, rho)
        pq = _coulomb_cf2(l, eta, rho)
        p = real(pq)
        q = imag(pq)
        d = fpt - p * ft
        alpha = sqrt(q / (d * d + q * q * ft * ft))
        F = alpha * ft
        Fp = alpha * fpt
        G = (alpha * d) / q
        Gp = p * G - q * F
        return F, Fp, G, Gp
    else
        # Inner region: compute (G0, G0') at outer turning radius, integrate inward to rho,
        # recur G upward to l, and normalize F via Wronskian F'*G - F*G' = 1.
        rho_outer = max(2.0 * eta + 14.0, 14.0, rho + 2.0)
        ft0, fpt0 = _coulomb_F_unnorm_miller(0, eta, rho_outer)
        pq0 = _coulomb_cf2(0, eta, rho_outer)
        p0, q0 = real(pq0), imag(pq0)
        d0 = fpt0 - p0 * ft0
        alpha0 = sqrt(q0 / (d0 * d0 + q0 * q0 * ft0 * ft0))
        G0_out = (alpha0 * d0) / q0
        Gp0_out = p0 * G0_out - q0 * (alpha0 * ft0)

        G0, Gp0 = _integrate_G0_inward(eta, rho_outer, G0_out, Gp0_out, rho)

        Gk, Gpk = G0, Gp0
        for k in 1:l
            Sk = k / rho + eta / k
            Rk = sqrt(1.0 + (eta / k)^2)
            Gk_next = (Sk * Gk - Gpk) / Rk
            Gpk_next = Rk * Gk - Sk * Gk_next
            Gk, Gpk = Gk_next, Gpk_next
        end
        G, Gp = Gk, Gpk

        ft, fpt = _coulomb_F_unnorm_miller(l, eta, rho)
        denom = fpt * G - ft * Gp
        alpha = 1.0 / denom
        F = alpha * ft
        Fp = alpha * fpt
        return F, Fp, G, Gp
    end
end

# ============================================================================
# 4. Koning-Delaroche Global Optical Potential & Radial Scattering Solver
# ============================================================================

@inline function _nucleus_mass_mev(Z::Int, A::Int)::Float64
    if A == 1
        return Z == 1 ? MP_MEV : MN_MEV
    elseif Z == 1 && A == 2
        return 1875.61294257
    elseif Z == 1 && A == 3
        return 2808.92113298
    elseif Z == 2 && A == 3
        return 2808.39160743
    elseif Z == 2 && A == 4
        return 3727.3794066
    else
        return Float64(A) * AMU_MEV
    end
end

"""
    koning_delaroche_potential(Z_targ::Int, A_targ::Int, E_lab_MeV::Float64; projectile::Symbol=:p) -> OpticalPotential

Clean-room Koning-Delaroche (2003) global spherical optical model parameterization
for `:p` and `:n`, plus Watanabe/global folding parameters for `:d`, `:t`, `:He3`, `:alpha`.
"""
function koning_delaroche_potential(Z_targ::Int, A_targ::Int, E_lab_MeV::Float64;
                                    projectile::Symbol = :p)::OpticalPotential
    A = Float64(A_targ)
    Z = Float64(Z_targ)
    N = A - Z
    asym = (N - Z) / A
    A13 = A^(1.0 / 3.0)
    E = max(E_lab_MeV, 0.05)

    if projectile == :p || projectile == :n
        is_p = (projectile == :p)
        Z_proj = is_p ? 1 : 0
        A_proj = 1

        r_v = 1.3039 - 0.4054 / A13
        a_v = 0.6778 - 1.487e-4 * A
        r_w = 1.3424 - 0.01585 * A13
        a_w = is_p ? (0.5187 + 5.205e-4 * A) : (0.5446 - 1.656e-4 * A)
        r_so = 1.1854 - 0.647 / A13
        a_so = 0.59
        r_c = is_p ? (1.198 + 0.697 * A^(-2.0 / 3.0) + 12.994 * A^(-5.0 / 3.0)) : 0.0

        Ef = is_p ? (-8.4075 + 0.01378 * A) : (-11.2814 + 0.02646 * A)
        Vc_bar = is_p ? (1.73 * Z / (r_c * A13)) : 0.0
        # KD 2003: f = E - E_F; Coulomb correction enters via Vc_bar * dV/dE below
        f = E - Ef

        v1 = is_p ? (59.30 + 21.0 * asym - 0.024 * A) : (59.30 - 21.0 * asym - 0.024 * A)
        v2 = is_p ? (0.007067 + 4.23e-6 * A) : (0.007228 - 1.48e-6 * A)
        v3 = is_p ? (1.729e-5 + 1.136e-8 * A) : (1.994e-5 - 2.0e-8 * A)
        v4 = 7.0e-9

        V_v = v1 * (1.0 - v2 * f + v3 * f^2 - v4 * f^3)
        if is_p
            V_v += Vc_bar * v1 * (v2 - 2.0 * v3 * f + 3.0 * v4 * f^2)
        end

        w1 = is_p ? (14.667 + 0.009629 * A) : (12.195 + 0.0167 * A)
        w2 = is_p ? (73.55 + 0.0795 * A) : (73.55 + 0.0795 * A)
        W_v = f > 0.0 ? (w1 * f^2 / (f^2 + w2^2)) : 0.0

        d1 = is_p ? (16.0 + 16.0 * asym) : (16.0 - 16.0 * asym)
        d2 = 0.0180 + 0.003802 / (1.0 + exp((A - 156.0) / 8.0))
        d3 = 11.5
        W_d = f > 0.0 ? (d1 * (f^2 / (f^2 + d3^2)) * exp(-d2 * f)) : 0.0

        vso1 = 5.922 + 0.0030 * A
        vso2 = 0.0040
        V_so = vso1 * exp(-vso2 * f)

        return OpticalPotential(V_v, r_v, a_v, W_v, W_d, r_w, a_w, V_so, r_so, a_so, r_c,
                                Z_proj, A_proj, Z_targ, A_targ, E)
    elseif projectile == :d
        # Daehnick, Childs, and Vrcelj, Phys. Rev. C 21, 2253 (1980)
        N_neu = A_targ - Z_targ
        r_v = 1.17; a_v = 0.709 + 0.0017 * E
        r_w = 1.325
        magic_N = (8, 20, 28, 50, 82, 126)
        shell_sum = sum(exp(-((N_neu - Nm) / 2.0)^2) for Nm in magic_N)
        a_w = 0.53 + 0.07 * A13 - 0.04 * shell_sum
        r_so = 1.07; a_so = 0.66
        r_c = 1.30
        V_v = 88.5 - 0.26 * E + 0.88 * Z / A13
        beta_d = exp(-(E / 100.0)^2)
        W_tot = max(0.0, 12.2 + 0.026 * E)
        W_v = W_tot * (1.0 - beta_d)
        W_d = W_tot * beta_d
        V_so = max(0.0, 7.33 - 0.029 * E)
        return OpticalPotential(V_v, r_v, a_v, W_v, W_d, r_w, a_w, V_so, r_so, a_so, r_c,
                                1, 2, Z_targ, A_targ, E)
    elseif projectile == :t || projectile == :He3
        # Pang et al. (GDP08), Phys. Rev. C 79, 024615 (2009)
        is_he3 = projectile == :He3
        Z_proj = is_he3 ? 2 : 1
        s_iso = is_he3 ? 1.0 : -1.0
        r_v = 1.30 - 0.48 / A13; a_v = 0.80
        r_w = 1.31 - 0.13 / A13; a_w = 0.82
        r_so = 1.15; a_so = 0.75
        r_c = 1.30
        V_v = 118.3 - 0.13 * E - 24.4 * s_iso * asym + (is_he3 ? 1.07 * Z / A13 : 0.0)
        W_v = max(0.0, 30.0 * (1.0 - exp(-E / 25.0)))
        W_d = max(0.0, 14.0 * exp(-E / 40.0) - 5.0 * s_iso * asym)
        V_so = 2.5
        return OpticalPotential(V_v, r_v, a_v, W_v, W_d, r_w, a_w, V_so, r_so, a_so, r_c,
                                Z_proj, 3, Z_targ, A_targ, E)
    elseif projectile == :alpha
        r_v = 1.37; a_v = 0.56
        r_w = 1.37; a_w = 0.56
        r_so = 1.20; a_so = 0.56
        r_c = 1.30
        V_v = max(15.0, 185.0 - 0.30 * E)
        W_v = max(2.0, 22.0 + 0.06 * E)
        W_d = 0.0
        V_so = 0.0
        return OpticalPotential(V_v, r_v, a_v, W_v, W_d, r_w, a_w, V_so, r_so, a_so, r_c,
                                2, 4, Z_targ, A_targ, E)
    else
        throw(ArgumentError("Unsupported projectile symbol: $projectile"))
    end
end

@inline function _ws_f(r::Float64, R::Float64, a::Float64)::Float64
    x = (r - R) / a
    x > 60.0 && return 0.0
    x < -60.0 && return 1.0
    return 1.0 / (1.0 + exp(x))
end

@inline function _ws_df_dr_neg4a(r::Float64, R::Float64, a::Float64)::Float64
    # -4 * a * df/dr = 4 * exp((r-R)/a) / (1 + exp((r-R)/a))^2
    x = abs((r - R) / a)
    x > 40.0 && return 0.0
    ex = exp(-x)
    return 4.0 * ex / (1.0 + ex)^2
end

@inline function _ws_thomas_so(r::Float64, R::Float64, a::Float64)::Float64
    # -(1/r) * df/dr = (1 / (r * a)) * exp((r-R)/a) / (1 + exp((r-R)/a))^2
    x = abs((r - R) / a)
    x > 40.0 && return 0.0
    ex = exp(-x)
    return ex / (r * a * (1.0 + ex)^2)
end

@inline function _coulomb_potential(r::Float64, Z1::Int, Z2::Int, Rc::Float64)::Float64
    (Z1 == 0 || Z2 == 0) && return 0.0
    zz = Float64(Z1 * Z2) * E2_MEV_FM
    if r <= Rc && Rc > 0.0
        return zz * (3.0 - (r / Rc)^2) / (2.0 * Rc)
    else
        return zz / r
    end
end

function _eval_optical_potential_complex(r::Float64, l::Int, j2::Int, s2::Int, opt::OpticalPotential)::ComplexF64
    A13 = Float64(opt.A_targ)^(1.0 / 3.0)
    Rv = opt.r_v * A13
    Rw = opt.r_w * A13
    Rso = opt.r_so * A13
    Rc = opt.r_c * A13

    V_real = -opt.V_v * _ws_f(r, Rv, opt.a_v)
    W_imag = -opt.W_v * _ws_f(r, Rw, opt.a_w) - opt.W_d * _ws_df_dr_neg4a(r, Rw, opt.a_w)

    # Spin-orbit coupling: standard nuclear convention with lambda_pi^2 ~ 2.0 fm^2
    # V_so(r) = V_so * 2.0 * (1/r df/dr) * (2 L.s) where 2 L.s = j(j+1) - l(l+1) - s(s+1)
    if opt.V_so != 0.0 && r > 1e-8 && s2 > 0
        j = 0.5 * j2
        s = 0.5 * s2
        two_LdotS = j * (j + 1.0) - Float64(l * (l + 1)) - s * (s + 1.0)
        # Note: _ws_thomas_so = -(1/r) df/dr > 0; attractive spin-orbit has -V_so * 2.0 * (-(1/r)df/dr) * (L.sigma)
        # Wait: standard KD convention: V_so * (hbar/(m_pi c))^2 * (1/r df/dr) * (L.sigma) with df/dr < 0
        # so for j = l + 1/2 (L.sigma = +l > 0), V_so * (+l) * (negative) is ATTRACTIVE (< 0).
        V_real -= opt.V_so * 2.0 * _ws_thomas_so(r, Rso, opt.a_so) * two_LdotS
    end

    Vc = _coulomb_potential(r, opt.Z_proj, opt.Z_targ, Rc)
    return ComplexF64(V_real + Vc, W_imag)
end

"""
Solve radial optical-model ODE u'' + [k^2 - 2*mu/hbar^2 * V(r) - l(l+1)/r^2] u = 0
using 4th-order Numerov integration on a fine grid, matching at r_match to Coulomb H^-, H^+.
Returns (S_lj, r_grid, chi_normalized) where chi ~ (i/2)(H^- - S H^+) * exp(i*sigma_l).
"""
function _solve_optical_partial_wave(l::Int, j2::Int, s2::Int, opt::OpticalPotential,
                                     mu_MeV::Float64, E_cm::Float64, k_cm::Float64, eta::Float64,
                                     r_match::Float64; h::Float64=0.025)
    two_mu_hbar2 = 2.0 * mu_MeV / (HBARC_MEV_FM^2)
    n_steps = max(400, Int(ceil(r_match / h)))
    hr = r_match / Float64(n_steps)
    r_grid = [Float64(i) * hr for i in 0:n_steps]

    # Q(r) = k^2 - (2*mu/hbar^2)*V(r) - l(l+1)/r^2, so u'' + Q(r)*u = 0
    Q = Vector{ComplexF64}(undef, n_steps + 1)
    ll1 = Float64(l * (l + 1))
    @inbounds for i in 2:(n_steps + 1)
        r = r_grid[i]
        V = _eval_optical_potential_complex(r, l, j2, s2, opt)
        Q[i] = ComplexF64(k_cm^2 - ll1 / (r * r), 0.0) - two_mu_hbar2 * V
    end
    Q[1] = Q[2]

    u = Vector{ComplexF64}(undef, n_steps + 1)
    u[1] = 0.0 + 0.0im
    # Regular start u(r) ~ r^{l+1}
    u[2] = ComplexF64(hr^(l + 1), 0.0)
    if l >= 1
        # Use second-step power series u(2h) = (2h)^{l+1} when l >= 2, or l=1 Numerov from u(0)=0
        u[3] = ComplexF64((2.0 * hr)^(l + 1), 0.0)
    else
        # For l=0: u''(0) ~ -Q_eff * u(0) = 0, so u(2h) via Taylor around 0
        V0 = _eval_optical_potential_complex(0.5 * hr, 0, j2, s2, opt)
        k2_0 = ComplexF64(k_cm^2, 0.0) - two_mu_hbar2 * V0
        u[2] = ComplexF64(hr, 0.0) * (1.0 - (k2_0 * hr^2) / 6.0)
        u[3] = ComplexF64(2.0 * hr, 0.0) * (1.0 - (k2_0 * (2.0 * hr)^2) / 6.0)
    end

    h2_12 = (hr * hr) / 12.0
    @inbounds for i in 2:n_steps
        if i == 2 && l == 0
            continue
        elseif i == 2 && l >= 1
            # Improve u[3] using Numerov-compatible step if l == 1
            if l == 1
                c_p = 1.0 + h2_12 * Q[3]
                c_0 = 2.0 * (1.0 - 5.0 * h2_12 * Q[2])
                u[3] = (c_0 * u[2]) / c_p
                continue
            end
            continue
        end
        c_p = 1.0 + h2_12 * Q[i + 1]
        c_0 = 2.0 * (1.0 - 5.0 * h2_12 * Q[i])
        c_m = 1.0 + h2_12 * Q[i - 1]
        u[i + 1] = (c_0 * u[i] - c_m * u[i - 1]) / c_p
        # Prevent overflow for high l at small r
        au = abs(u[i + 1])
        if au > 1e50
            sc = 1e-50
            for j in 1:(i + 1)
                u[j] *= sc
            end
        end
    end

    # Match at r1 = r_grid[end - 1] and r2 = r_grid[end] (two-point Wronskian matching avoids FD derivative error)
    r1 = r_grid[end - 1]
    r2 = r_grid[end]
    F1, _, G1, _ = coulomb_FG(l, eta, k_cm * r1)
    F2, _, G2, _ = coulomb_FG(l, eta, k_cm * r2)
    Hm1 = ComplexF64(G1, -F1); Hp1 = ComplexF64(G1, F1)
    Hm2 = ComplexF64(G2, -F2); Hp2 = ComplexF64(G2, F2)

    u1 = u[end - 1]
    u2 = u[end]
    # u = A * (H^- - S * H^+) => u2*Hm1 - u1*Hm2 = A*S*(u1*Hp2 - u2*Hp1)?
    # Better: u1 / u2 = (Hm1 - S*Hp1) / (Hm2 - S*Hp2)
    # => u1*Hm2 - u2*Hm1 = S * (u1*Hp2 - u2*Hp1)
    S_lj = (u1 * Hm2 - u2 * Hm1) / (u1 * Hp2 - u2 * Hp1)

    # Normalize chi(r) so asymptotically chi ~ (i/2)(H^- - S H^+) * exp(i*sigma_l)
    sig_l = coulomb_sigma(l, eta)
    norm_target = 0.5im * (Hm2 - S_lj * Hp2) * cis(sig_l)
    scale = norm_target / u2
    chi = scale .* u
    return S_lj, r_grid, chi
end

"""
    solve_optical_scattering(opt::OpticalPotential; l_max::Int=16, r_match::Float64=15.0, theta_deg=collect(5.0:5.0:175.0)) -> OpticalScatteringResult

Solve the optical-model partial-wave scattering problem across (l, j2) channels,
computing S_{lj}, elastic dsigma/dOmega (mb/sr), ratio to Rutherford, sigma_reaction (mb),
and the partial-wave optical theorem verification residual.
"""
function solve_optical_scattering(opt::OpticalPotential;
                                  l_max::Int = 16,
                                  r_match::Float64 = 15.0,
                                  theta_deg::AbstractVector{Float64} = collect(5.0:5.0:175.0))::OpticalScatteringResult
    m_proj = _nucleus_mass_mev(opt.Z_proj, opt.A_proj)
    m_targ = _nucleus_mass_mev(opt.Z_targ, opt.A_targ)
    mu = (m_proj * m_targ) / (m_proj + m_targ)
    E_cm = opt.E_lab_MeV * (m_targ / (m_proj + m_targ))
    k_cm = sqrt(2.0 * mu * E_cm) / HBARC_MEV_FM
    eta = (opt.Z_proj * opt.Z_targ * E2_MEV_FM * mu) / (HBARC_MEV_FM^2 * k_cm)

    A13 = Float64(opt.A_targ)^(1.0 / 3.0)
    R_eff = max(r_match, max(opt.r_v, opt.r_w, opt.r_so) * A13 + 10.0 * max(opt.a_v, opt.a_w, opt.a_so))

    s2 = opt.A_proj == 4 ? 0 : (opt.A_proj == 2 ? 2 : 1)
    S_matrix = Dict{Tuple{Int,Int},ComplexF64}()

    # Precompute sigma_l and solve each (l, j2) channel
    sig_0 = coulomb_sigma(0, eta)
    sig_l = [coulomb_sigma(l, eta) for l in 0:l_max]

    # Partial-wave weights and amplitudes
    sigma_reac_fm2 = 0.0
    sigma_el_nuc_fm2 = 0.0
    sigma_tot_nuc_fm2 = 0.0

    for l in 0:l_max
        j2_list = abs(2 * l - s2):2:(2 * l + s2)
        for j2 in j2_list
            S_lj, _, _ = _solve_optical_partial_wave(l, j2, s2, opt, mu, E_cm, k_cm, eta, R_eff)
            S_matrix[(l, j2)] = S_lj
            w_lj = Float64(j2 + 1) / Float64(s2 + 1)
            sigma_reac_fm2 += (pi / k_cm^2) * w_lj * (1.0 - abs2(S_lj))
            sigma_el_nuc_fm2 += (pi / k_cm^2) * w_lj * abs2(1.0 - S_lj)
            sigma_tot_nuc_fm2 += (2.0 * pi / k_cm^2) * w_lj * (1.0 - real(S_lj))
        end
    end

    # Scattering amplitudes at requested theta_deg
    thetas = collect(Float64, theta_deg)
    n_th = length(thetas)
    dsigma_mb = Vector{Float64}(undef, n_th)
    ratio_ruth = Vector{Float64}(undef, n_th)

    # Helper to evaluate nuclear amplitudes (with Coulomb phases) and Rutherford at cos(theta)
    function _eval_amplitudes(ct::Float64, include_coulomb_phases::Bool)
        P = _assoc_legendre_table(l_max, 1, ct)
        A_nuc = 0.0 + 0.0im
        B_nuc = 0.0 + 0.0im
        for l in 0:l_max
            Pl = P[l + 1, 1]
            Pl1 = l >= 1 ? P[l + 1, 2] : 0.0
            ph = include_coulomb_phases ? cis(2.0 * (sig_l[l + 1] - sig_0)) : (1.0 + 0.0im)
            if s2 == 0
                S0 = S_matrix[(l, 2 * l)]
                A_nuc += (2 * l + 1) * ph * (S0 - 1.0) * Pl
            elseif s2 == 1
                if l == 0
                    S_p = S_matrix[(0, 1)]
                    A_nuc += ph * (S_p - 1.0) * Pl
                else
                    S_p = S_matrix[(l, 2 * l + 1)]
                    S_m = S_matrix[(l, 2 * l - 1)]
                    A_nuc += ph * ((l + 1) * (S_p - 1.0) + l * (S_m - 1.0)) * Pl
                    B_nuc += ph * (S_p - S_m) * Pl1
                end
            else
                # Spin-1 average over j2 = 2l-2, 2l, 2l+2
                j2_list = abs(2 * l - s2):2:(2 * l + s2)
                S_avg = sum((j2 + 1) * S_matrix[(l, j2)] for j2 in j2_list) / Float64((2 * l + 1) * (s2 + 1))
                A_nuc += (2 * l + 1) * ph * (S_avg - 1.0) * Pl
            end
        end
        A_nuc /= (2.0im * k_cm)
        B_nuc /= (2.0 * k_cm)
        return A_nuc, B_nuc
    end

    for (idx, th_deg) in enumerate(thetas)
        th = deg2rad(th_deg)
        ct = cos(th)
        A_nuc, B_nuc = _eval_amplitudes(ct, true)
        if eta > 0.0
            s2_half = sin(0.5 * th)^2
            s2_half_safe = max(s2_half, 1e-12)
            f_C = -(eta / (2.0 * k_cm * s2_half_safe)) * cis(-eta * log(s2_half_safe) + 2.0 * sig_0)
            ds_ruth_fm2 = abs2(f_C)
            ds_fm2 = abs2(f_C + A_nuc) + abs2(B_nuc)
            dsigma_mb[idx] = 10.0 * ds_fm2
            ratio_ruth[idx] = ds_fm2 / ds_ruth_fm2
        else
            ds_fm2 = abs2(A_nuc) + abs2(B_nuc)
            dsigma_mb[idx] = 10.0 * ds_fm2
            ratio_ruth[idx] = 0.0
        end
    end

    # Optical theorem check via Gauss-Legendre angular integration of bare nuclear amplitudes
    xg, wg = _gauss_legendre(max(64, 2 * l_max + 16))
    sigma_el_quad_fm2 = 0.0
    for (ct, w) in zip(xg, wg)
        An, Bn = _eval_amplitudes(ct, false)
        sigma_el_quad_fm2 += 2.0 * pi * w * (abs2(An) + abs2(Bn))
    end
    A_fwd, _ = _eval_amplitudes(1.0, false)
    sigma_opt_lhs_fm2 = (4.0 * pi / k_cm) * imag(A_fwd)
    sigma_opt_rhs_fm2 = sigma_el_quad_fm2 + sigma_reac_fm2
    denom_opt = max(1e-12, abs(sigma_opt_lhs_fm2), abs(sigma_tot_nuc_fm2))
    optical_theorem_err = max(
        abs(sigma_opt_lhs_fm2 - sigma_opt_rhs_fm2),
        abs(sigma_opt_lhs_fm2 - sigma_tot_nuc_fm2)
    ) / denom_opt

    return OpticalScatteringResult(
        l_max, k_cm, eta, S_matrix, thetas,
        dsigma_mb, ratio_ruth, 10.0 * sigma_reac_fm2, optical_theorem_err
    )
end

# ============================================================================
# 5. Radial Bound-State Solver & DWBA Reaction Solver + gradeP1/gradeP2 Adapters
# ============================================================================

@inline function _count_nodes(u::AbstractVector{Float64}, i_turn::Int)::Int
    nodes = 0
    # Count strict sign changes inside the interior well up to near the turning point
    i_end = min(length(u) - 2, max(4, i_turn + 5))
    prev = u[2]
    for i in 3:i_end
        cur = u[i]
        if prev * cur < 0.0
            nodes += 1
            prev = cur
        elseif cur != 0.0 && prev == 0.0
            prev = cur
        end
    end
    return nodes
end

function _integrate_bound_state_shoot(V0::Float64, bind::BoundStateParams, l_eff::Int, j2_eff::Int,
                                      mu_MeV::Float64, r_grid::Vector{Float64}, hr::Float64)
    n_pts = length(r_grid)
    two_mu_h2 = 2.0 * mu_MeV / (HBARC_MEV_FM^2)
    R0 = bind.r0_fm * Float64(bind.A_core)^(1.0 / 3.0)
    Rc = bind.r_c_fm * Float64(bind.A_core)^(1.0 / 3.0)
    ll1 = Float64(l_eff * (l_eff + 1))
    s = bind.A_val == 1 ? 0.5 : (bind.A_val == 2 ? 1.0 : 0.0)
    j = 0.5 * j2_eff
    two_LdotS = s > 0.0 ? (j * (j + 1.0) - ll1 - s * (s + 1.0)) : 0.0

    # Potential V(r) at grid points
    V = Vector{Float64}(undef, n_pts)
    Q = Vector{Float64}(undef, n_pts)
    E = -abs(bind.E_bind_MeV)
    i_turn = 2
    for i in 2:n_pts
        r = r_grid[i]
        v_ws = -V0 * _ws_f(r, R0, bind.a_fm)
        v_so = (bind.Vso_MeV != 0.0 && s > 0.0) ? (-bind.Vso_MeV * 2.0 * _ws_thomas_so(r, R0, bind.a_fm) * two_LdotS) : 0.0
        v_c = _coulomb_potential(r, bind.Z_val, bind.Z_core, Rc)
        V[i] = v_ws + v_so + v_c
        Q[i] = two_mu_h2 * (E - V[i]) - ll1 / (r * r)
        if Q[i] > 0.0
            i_turn = i
        end
    end
    Q[1] = Q[2]
    i_match = clamp(i_turn, 10, n_pts - 20)

    h2_12 = (hr * hr) / 12.0
    # Outward integration from r=0 to i_match + 1
    u_out = zeros(Float64, n_pts)
    u_out[1] = 0.0
    u_out[2] = hr^(l_eff + 1)
    u_out[3] = (2.0 * hr)^(l_eff + 1)
    if l_eff == 0
        u_out[2] = hr * (1.0 - Q[2] * hr^2 / 6.0)
        u_out[3] = (2.0 * hr) * (1.0 - Q[2] * (2.0 * hr)^2 / 6.0)
    elseif l_eff == 1
        u_out[3] = 2.0 * (1.0 - 5.0 * h2_12 * Q[2]) * u_out[2] / (1.0 + h2_12 * Q[3])
    end
    for i in 3:i_match
        c_p = 1.0 + h2_12 * Q[i + 1]
        c_0 = 2.0 * (1.0 - 5.0 * h2_12 * Q[i])
        c_m = 1.0 + h2_12 * Q[i - 1]
        u_out[i + 1] = (c_0 * u_out[i] - c_m * u_out[i - 1]) / c_p
        if abs(u_out[i + 1]) > 1e50
            sc = 1e-50
            @views u_out[1:(i + 1)] .*= sc
        end
    end

    # Inward integration from r_max to i_match - 1
    kappa = sqrt(two_mu_h2 * abs(bind.E_bind_MeV))
    u_in = zeros(Float64, n_pts)
    u_in[n_pts] = exp(-kappa * r_grid[n_pts])
    u_in[n_pts - 1] = exp(-kappa * r_grid[n_pts - 1])
    for i in (n_pts - 1):-1:max(3, i_match)
        c_m = 1.0 + h2_12 * Q[i - 1]
        c_0 = 2.0 * (1.0 - 5.0 * h2_12 * Q[i])
        c_p = 1.0 + h2_12 * Q[i + 1]
        u_in[i - 1] = (c_0 * u_in[i] - c_p * u_in[i + 1]) / c_m
        if abs(u_in[i - 1]) > 1e50
            sc = 1e-50
            @views u_in[(i - 1):n_pts] .*= sc
        end
    end

    # Match at i_match so outward and inward agree in value; return log-derivative mismatch
    if abs(u_in[i_match]) < 1e-300
        return 0.0, u_out, 0
    end
    scale = u_out[i_match] / u_in[i_match]
    u = copy(u_out)
    @views u[(i_match + 1):n_pts] .= scale .* u_in[(i_match + 1):n_pts]

    # Log-derivative mismatch (u_out' - u_in') / u at i_match
    dup_out = (u_out[i_match + 1] - u_out[i_match - 1]) / (2.0 * hr * u_out[i_match])
    dup_in = (u_in[i_match + 1] - u_in[i_match - 1]) / (2.0 * hr * u_in[i_match])
    mismatch = dup_out - dup_in
    nodes = _count_nodes(u, i_match)
    return mismatch, u, nodes
end

"""
    solve_bound_state_radial(bind::BoundStateParams; l_override::Int=bind.l, j2_override::Int=bind.j2, r_max::Float64=20.0, h::Float64=0.025)

Solve the radial Woods-Saxon + spin-orbit + Coulomb bound-state Schrödinger equation,
adjusting well depth V0 to bind at `bind.E_bind_MeV` with exact node count `bind.n_nodes`,
returning `(r_grid, u_r, V0_fit)`.
"""
function solve_bound_state_radial(bind::BoundStateParams;
                                  l_override::Int = bind.l,
                                  j2_override::Int = bind.j2,
                                  r_max::Float64 = 20.0,
                                  h::Float64 = 0.025)
    m_core = _nucleus_mass_mev(bind.Z_core, bind.A_core)
    m_val = _nucleus_mass_mev(bind.Z_val, bind.A_val)
    mu = (m_core * m_val) / (m_core + m_val)
    n_steps = max(400, Int(ceil(r_max / h)))
    hr = r_max / Float64(n_steps)
    r_grid = [Float64(i) * hr for i in 0:n_steps]

    # Scan V0 in [5, 250] MeV to find the bracket with target node count
    V_scan = collect(5.0:2.0:250.0)
    prev_V = V_scan[1]
    prev_m, _, prev_n = _integrate_bound_state_shoot(prev_V, bind, l_override, j2_override, mu, r_grid, hr)

    v_lo, v_hi = bind.V0_MeV, bind.V0_MeV
    found_bracket = false
    best_V = bind.V0_MeV
    best_err = Inf
    for V in V_scan[2:end]
        m, _, n = _integrate_bound_state_shoot(V, bind, l_override, j2_override, mu, r_grid, hr)
        if n == bind.n_nodes && abs(m) < best_err
            best_err = abs(m)
            best_V = V
        end
        if (n == bind.n_nodes || prev_n == bind.n_nodes) && prev_m * m <= 0.0 && abs(prev_m - m) < 50.0
            # Verify midpoint doesn't cross pole
            Vm = 0.5 * (prev_V + V)
            mm, _, nm = _integrate_bound_state_shoot(Vm, bind, l_override, j2_override, mu, r_grid, hr)
            if nm == bind.n_nodes || n == bind.n_nodes
                v_lo, v_hi = prev_V, V
                found_bracket = true
                break
            end
        end
        prev_V, prev_m, prev_n = V, m, n
    end

    V_fit = best_V
    if found_bracket
        m_lo, _, _ = _integrate_bound_state_shoot(v_lo, bind, l_override, j2_override, mu, r_grid, hr)
        for _ in 1:60
            v_mid = 0.5 * (v_lo + v_hi)
            m_mid, _, _ = _integrate_bound_state_shoot(v_mid, bind, l_override, j2_override, mu, r_grid, hr)
            if abs(m_mid) < 1e-11 || (v_hi - v_lo) < 1e-10
                V_fit = v_mid
                break
            end
            if m_lo * m_mid <= 0.0
                v_hi = v_mid
            else
                v_lo = v_mid
                m_lo = m_mid
            end
            V_fit = v_mid
        end
    end

    _, u_raw, _ = _integrate_bound_state_shoot(V_fit, bind, l_override, j2_override, mu, r_grid, hr)
    # Normalize int_0^r_max u(r)^2 dr = 1 (trapezoidal)
    norm2 = 0.5 * hr * (u_raw[1]^2 + u_raw[end]^2) + hr * sum(abs2, @view u_raw[2:(end - 1)])
    u_norm = norm2 > 0.0 ? (u_raw ./ sqrt(norm2)) : u_raw
    # Ensure positive first lobe near origin
    for i in 2:length(u_norm)
        if abs(u_norm[i]) > 1e-10
            if u_norm[i] < 0.0
                u_norm .= -u_norm
            end
            break
        end
    end
    return r_grid, u_norm, V_fit
end

"""Linear interpolation of complex vector on uniform radial grid [0, r_max]."""
@inline function _interp_uniform_complex(r_val::Float64, hr::Float64, y::Vector{ComplexF64})::ComplexF64
    r_val <= 0.0 && return y[1]
    pos = r_val / hr + 1.0
    idx = floor(Int, pos)
    if idx >= length(y)
        return y[end]
    end
    t = pos - Float64(idx)
    return (1.0 - t) * y[idx] + t * y[idx + 1]
end

"""
    compute_dwba_cross_section(grade_amp::Union{Float64,ComplexF64}, l_tr::Int, j2_tr::Int,
                               opt_in::OpticalPotential, opt_out::OpticalPotential,
                               bind_params::BoundStateParams; ...) -> DWBAReactionResult

Zero-range / Local-Energy-Approximation DWBA reaction solver coupling `gradeP1` (grade=1, 1N)
or `gradeP2` (grade=2, 2N pair) amplitudes to differential cross section dsigma/dOmega(theta) >= 0.
"""
function compute_dwba_cross_section(
    grade_amp::Union{Float64,ComplexF64},
    l_tr::Int,
    j2_tr::Int,
    opt_in::OpticalPotential,
    opt_out::OpticalPotential,
    bind_params::BoundStateParams;
    theta_deg::AbstractVector{Float64} = collect(5.0:5.0:175.0),
    grade::Int = 1,
    D0_MeV_fm32::Float64 = -122.5,
    L_pair::Int = l_tr,
    J_pair::Int = div(j2_tr, 2),
)::DWBAReactionResult
    amp = ComplexF64(grade_amp)
    S_factor = abs2(amp)

    # Kinematics for entrance and exit channels
    mi_p = _nucleus_mass_mev(opt_in.Z_proj, opt_in.A_proj)
    mi_t = _nucleus_mass_mev(opt_in.Z_targ, opt_in.A_targ)
    mu_i = (mi_p * mi_t) / (mi_p + mi_t)
    Ei_cm = opt_in.E_lab_MeV * (mi_t / (mi_p + mi_t))
    ki = sqrt(2.0 * mu_i * Ei_cm) / HBARC_MEV_FM
    eta_i = (opt_in.Z_proj * opt_in.Z_targ * E2_MEV_FM * mu_i) / (HBARC_MEV_FM^2 * ki)

    mf_p = _nucleus_mass_mev(opt_out.Z_proj, opt_out.A_proj)
    mf_t = _nucleus_mass_mev(opt_out.Z_targ, opt_out.A_targ)
    mu_f = (mf_p * mf_t) / (mf_p + mf_t)
    Ef_cm = opt_out.E_lab_MeV * (mf_t / (mf_p + mf_t))
    kf = sqrt(2.0 * mu_f * Ef_cm) / HBARC_MEV_FM
    eta_f = (opt_out.Z_proj * opt_out.Z_targ * E2_MEV_FM * mu_f) / (HBARC_MEV_FM^2 * kf)

    # Transfer angular momentum and bound-state radial form factor
    L_eff = grade == 2 ? L_pair : l_tr
    j2_eff = grade == 2 ? (2 * J_pair) : j2_tr
    bind_eff = if grade == 2 && bind_params.A_val == 1
        BoundStateParams(
            bind_params.V0_MeV, bind_params.Vso_MeV, bind_params.r0_fm, bind_params.a_fm,
            bind_params.r_c_fm, bind_params.n_nodes, L_eff, j2_eff,
            max(bind_params.E_bind_MeV, 2.0), bind_params.Z_core, bind_params.A_core,
            bind_params.Z_val, 2
        )
    else
        bind_params
    end

    r_max = 18.0
    hr = 0.03
    r_b, u_b, _ = solve_bound_state_radial(bind_eff; l_override=L_eff, j2_override=j2_eff, r_max=r_max, h=hr)

    # Recoil scaling r_out = (A_core / A_final) * r_in
    A_final = max(bind_eff.A_core + bind_eff.A_val, 2)
    recoil_ratio = Float64(bind_eff.A_core) / Float64(A_final)

    # Partial-wave cutoff based on grazing angular momentum
    R_graz = 1.3 * Float64(opt_in.A_targ)^(1.0 / 3.0) + 4.0
    l_max = clamp(max(Int(ceil(max(ki, kf) * R_graz)) + 6, L_eff + 8), 12, 26)

    s2_i = opt_in.A_proj == 4 ? 0 : (opt_in.A_proj == 2 ? 2 : 1)
    s2_f = opt_out.A_proj == 4 ? 0 : (opt_out.A_proj == 2 ? 2 : 1)

    # Compute spin-averaged partial-wave distorted waves chi_l(r) for entrance and exit
    chi_in = Vector{Vector{ComplexF64}}(undef, l_max + 1)
    chi_out = Vector{Vector{ComplexF64}}(undef, l_max + 1)
    r_match_grid = r_max
    hr_out = hr
    for l in 0:l_max
        ji_list = collect(abs(2 * l - s2_i):2:(2 * l + s2_i))
        acc_i = zeros(ComplexF64, length(r_b))
        for j2 in ji_list
            _, r_g, ch = _solve_optical_partial_wave(l, j2, s2_i, opt_in, mu_i, Ei_cm, ki, eta_i, r_match_grid; h=hr)
            acc_i .+= Float64(j2 + 1) .* ch
        end
        chi_in[l + 1] = acc_i ./ Float64((2 * l + 1) * (s2_i + 1))

        jf_list = collect(abs(2 * l - s2_f):2:(2 * l + s2_f))
        acc_f = zeros(ComplexF64, length(r_b))
        for j2 in jf_list
            _, r_g, ch = _solve_optical_partial_wave(l, j2, s2_f, opt_out, mu_f, Ef_cm, kf, eta_f, r_match_grid; h=hr)
            hr_out = r_g[2] - r_g[1]
            acc_f .+= Float64(j2 + 1) .* ch
        end
        chi_out[l + 1] = acc_f ./ Float64((2 * l + 1) * (s2_f + 1))
    end

    # Form factor F_L(r) = u_b(r) / r (regular at r=0 since u_b ~ r^{L+1})
    F_r = zeros(Float64, length(r_b))
    @inbounds for i in 2:length(r_b)
        F_r[i] = u_b[i] / r_b[i]
    end
    F_r[1] = L_eff == 0 ? F_r[2] : 0.0

    # Zero-range radial integrals I_{lf, li}^L = (1 / (ki*kf)) * int chi_f(recoil*r) * F_L(r) * chi_i(r) dr
    # Precompute interpolated chi_out(recoil_ratio * r)
    chi_out_rec = Vector{Vector{ComplexF64}}(undef, l_max + 1)
    for lf in 0:l_max
        v = Vector{ComplexF64}(undef, length(r_b))
        @inbounds for i in eachindex(r_b)
            v[i] = _interp_uniform_complex(recoil_ratio * r_b[i], hr_out, chi_out[lf + 1])
        end
        chi_out_rec[lf + 1] = v
    end

    # Assemble reduced DWBA T-matrix coefficients C_{lf, M} for M in -L_eff:L_eff
    M_vals = collect(-L_eff:L_eff)
    n_M = length(M_vals)
    coeff_lf_M = zeros(ComplexF64, l_max + 1, n_M)

    for lf in 0:l_max
        for li in max(0, lf - L_eff):min(l_max, lf + L_eff)
            iseven(li + lf + L_eff) || continue
            cg0 = _cg_coeff(Float64(li), 0.0, Float64(L_eff), 0.0, Float64(lf), 0.0)
            cg0 == 0.0 && continue

            # Radial integral via trapezoidal rule
            ch_i = chi_in[li + 1]
            ch_f = chi_out_rec[lf + 1]
            rad_int = 0.0 + 0.0im
            @inbounds for i in 2:(length(r_b) - 1)
                rad_int += ch_f[i] * F_r[i] * ch_i[i]
            end
            rad_int += 0.5 * (ch_f[end] * F_r[end] * ch_i[end])
            rad_int *= hr / (ki * kf)

            # i^{li - lf - L_eff} * sqrt((2*li + 1)/(2*lf + 1)) * 4*pi
            phase_pow = mod(li - lf - L_eff, 4)
            i_phase = phase_pow == 0 ? (1.0 + 0.0im) :
                      phase_pow == 1 ? (0.0 + 1.0im) :
                      phase_pow == 2 ? (-1.0 + 0.0im) : (0.0 - 1.0im)
            w_li = sqrt((2 * li + 1) / (2 * lf + 1)) * (4.0 * pi) * cg0

            for (im_idx, M) in enumerate(M_vals)
                abs(M) > lf && continue
                cgM = _cg_coeff(Float64(lf), Float64(-M), Float64(L_eff), Float64(M), Float64(li), 0.0)
                cgM == 0.0 && continue
                coeff_lf_M[lf + 1, im_idx] += i_phase * w_li * cgM * rad_int
            end
        end
    end

    # Kinematic prefactor (in mb/sr, 1 fm^2 = 10 mb)
    D0_eff = grade == 2 ? (D0_MeV_fm32 * 2.5) : D0_MeV_fm32
    spin_factor = Float64(j2_eff + 1) / Float64((s2_i + 1) * (2 * L_eff + 1))
    kin_pref_mb = 10.0 * (mu_i * mu_f / ((2.0 * pi * HBARC_MEV_FM^2)^2)) *
                  (kf / ki) * spin_factor * (D0_eff^2)

    function _eval_dsigma(ct::Float64, amp_factor::ComplexF64)::Float64
        P = _assoc_legendre_table(l_max, L_eff, ct)
        s_m = 0.0
        for (im_idx, M) in enumerate(M_vals)
            amp_M = 0.0 + 0.0im
            for lf in abs(M):l_max
                c = coeff_lf_M[lf + 1, im_idx]
                iszero(c) && continue
                amp_M += c * _sph_harm_phi0(lf, -M, P)
            end
            s_m += abs2(amp_factor * amp_M)
        end
        return kin_pref_mb * s_m
    end

    thetas = collect(Float64, theta_deg)
    dsigma_unit = [_eval_dsigma(cos(deg2rad(th)), 1.0 + 0.0im) for th in thetas]
    dsigma_direct = [_eval_dsigma(cos(deg2rad(th)), amp) for th in thetas]

    max_ds = isempty(dsigma_direct) ? 0.0 : maximum(dsigma_direct)
    scaling_residual = max_ds > 0.0 ?
        maximum(abs.(dsigma_direct .- S_factor .* dsigma_unit)) / max_ds : 0.0

    # Integrated cross section via 64-point Gauss-Legendre quadrature over cos(theta)
    xg, wg = _gauss_legendre(64)
    sigma_int = 0.0
    for (ct, w) in zip(xg, wg)
        sigma_int += 2.0 * pi * w * _eval_dsigma(ct, amp)
    end

    return DWBAReactionResult(
        grade, l_tr, j2_tr, S_factor, amp, thetas,
        dsigma_direct, sigma_int, scaling_residual
    )
end

# Forwarder for non-Float64 Real subtypes (e.g. Int, Float32)
function compute_dwba_cross_section(
    grade_amp::Real,
    l_tr::Int,
    j2_tr::Int,
    opt_in::OpticalPotential,
    opt_out::OpticalPotential,
    bind_params::BoundStateParams;
    kwargs...,
)::DWBAReactionResult
    return compute_dwba_cross_section(Float64(grade_amp), l_tr, j2_tr, opt_in, opt_out, bind_params; kwargs...)
end

# Adapter 1: FiveGradedBohrMottelson scalar NamedTuple (; amplitude, S_factor) or (; amplitude, S_2n)
function compute_dwba_cross_section(
    tr::NamedTuple,
    l_tr::Int,
    j2_tr::Int,
    opt_in::OpticalPotential,
    opt_out::OpticalPotential,
    bind_params::BoundStateParams;
    kwargs...,
)::DWBAReactionResult
    hasproperty(tr, :amplitude) || throw(ArgumentError("Transfer NamedTuple must have :amplitude field"))
    amp = tr.amplitude
    inferred_grade = hasproperty(tr, :S_2n) ? 2 : 1
    kw = Dict{Symbol,Any}(kwargs)
    if !haskey(kw, :grade)
        kw[:grade] = inferred_grade
    end
    if hasproperty(tr, :J_pair) && !haskey(kw, :J_pair)
        kw[:J_pair] = Int(tr.J_pair)
    end
    return compute_dwba_cross_section(amp, l_tr, j2_tr, opt_in, opt_out, bind_params; kw...)
end

# Adapter 2: FiveGradedBMTransfer vector/matrix NamedTuples (; amps, S_fac[, G_str])
function compute_dwba_cross_section(
    tr::NamedTuple,
    state_idx::Union{Int,Tuple{Int,Int}},
    l_tr::Int,
    j2_tr::Int,
    opt_in::OpticalPotential,
    opt_out::OpticalPotential,
    bind_params::BoundStateParams;
    grade::Int = 1,
    kwargs...,
)::DWBAReactionResult
    hasproperty(tr, :amps) || throw(ArgumentError("Transfer NamedTuple must have :amps field"))
    amp = state_idx isa Int ? tr.amps[state_idx] : tr.amps[state_idx...]
    return compute_dwba_cross_section(amp, l_tr, j2_tr, opt_in, opt_out, bind_params; grade=grade, kwargs...)
end

# Adapter 3: MatrixTripotentFrame gradeP1(F, X) or gradeP2(F, X) block adapter
function compute_dwba_cross_section_from_frame(
    grade_block::AbstractMatrix{<:Number},
    row_idx::Int,
    col_idx::Int,
    l_tr::Int,
    j2_tr::Int,
    opt_in::OpticalPotential,
    opt_out::OpticalPotential,
    bind_params::BoundStateParams;
    grade::Int = 1,
    kwargs...,
)::DWBAReactionResult
    val = grade_block[row_idx, col_idx]
    amp = val isa Complex ? ComplexF64(val) : Float64(val)
    return compute_dwba_cross_section(amp, l_tr, j2_tr, opt_in, opt_out, bind_params; grade=grade, kwargs...)
end

# ============================================================================
# 6. Chiral N2LO Two-Body Axial Currents & LO g_nu^NN Contact Counterterm
# ============================================================================

"""
Fermi-sea averaged N2LO pion-exchange loop function I_2(q, k_F, m_pi)
(positive in [0, 1], decreasing smoothly with q).
"""
function _fermi_loop_2b(q_MeV::Float64, kF_MeV::Float64, mpi_MeV::Float64)::Float64
    kF_MeV <= 0.0 && return 0.0
    if abs(q_MeV) < 1e-8
        r = mpi_MeV / kF_MeV
        return 1.0 - 3.0 * r^2 + 3.0 * r^3 * atan(1.0 / r)
    end
    # 12-point Gauss-Legendre radial & angular quadrature over Fermi sphere |k| <= kF
    xk, wk = _gauss_legendre(12)
    xx, wx = _gauss_legendre(10)
    acc = 0.0
    q2_4 = 0.25 * q_MeV^2
    m2 = mpi_MeV^2
    for (rk, w_k) in zip(xk, wk)
        k = 0.5 * kF_MeV * (rk + 1.0)
        jac_k = 0.5 * kF_MeV * w_k * (k^2)
        for (x, w_x) in zip(xx, wx)
            num = k^2 + 0.5 * k * q_MeV * x
            den = k^2 + q2_4 + k * q_MeV * x + m2
            acc += jac_k * w_x * max(0.0, num) / den
        end
    end
    return (1.5 / kF_MeV^3) * acc
end

"""Relative two-body N2LO axial current shift delta_2b(q) = delta_gA_2b(q) / g_A."""
function _delta_2b_axial(q_MeV::Float64, params::Chiral0nubbParams)::Float64
    params.rho_eff_fm3 <= 0.0 && return 0.0
    kF_MeV = (1.5 * pi^2 * params.rho_eff_fm3)^(1.0 / 3.0) * HBARC_MEV_FM
    pref = params.rho_eff_fm3 * (HBARC_MEV_FM^3) / (FPI_MEV^2)
    I_pi = _fermi_loop_2b(q_MeV, kF_MeV, MPI_MEV)
    # c_3, c_4 in GeV^-1 -> MeV^-1 via 1e-3; 1/(2 M_N) in MeV^-1
    c_pi = (2.0 * params.c_4 - params.c_3) * 1.0e-3 + 1.0 / (2.0 * MN_AVG_MEV)
    reg_sr = (1.0 + (q_MeV / max(params.Lambda_MeV, 100.0))^2)^(-2)
    term_cd = (params.c_D / (4.0 * params.g_A * LAMBDA_CHI_MEV)) * reg_sr
    term_pi = (I_pi / 3.0) * c_pi
    return -pref * (term_cd + term_pi)
end

"""
    chiral_2b_axial_form_factor(q_MeV::Float64, params::Chiral0nubbParams) -> Float64

Effective momentum-dependent axial form factor ratio g_A^eff(q^2)/g_A incorporating
N2LO chiral two-body weak axial current quenching (c_3, c_4, c_D) and dipole damping.
"""
function chiral_2b_axial_form_factor(q_MeV::Float64, params::Chiral0nubbParams)::Float64
    f_dipole = (1.0 + (q_MeV / LAMBDA_A_MEV)^2)^(-2)
    delta_2b = _delta_2b_axial(q_MeV, params)
    return (1.0 + delta_2b) * f_dipole
end

"""
Exact J=0 pair angular & spin-tensor weights W_F(u), W_GT(u), and S_12 tensor coefficients
at relative cosine u = cos(theta_12) for a valence pair |(l, 1/2) j; J=0> (independent of phi_2
by axial J_z = 0 invariance).
"""
function _pair_0nubb_angular_weights(l::Int, j2::Int, xu::Vector{Float64})
    j = 0.5 * j2
    nu = length(xu)
    WF_u  = zeros(Float64, nu)
    WGT_u = zeros(Float64, nu)
    WT_xx = zeros(Float64, nu)
    WT_zz = zeros(Float64, nu)
    WT_xz = zeros(Float64, nu)
    WT_0  = zeros(Float64, nu)
    y1_0 = sqrt((2 * l + 1) / (4.0 * pi))

    @inbounds for k in 1:nu
        u = xu[k]
        P = _assoc_legendre_table(l, min(l, 1), u)
        # At hat_r1 = z_hat, only m_l1 = 0 contributes => m = m_s1 in {-1/2, +1/2}.
        psi_uu = 0.0; psi_ud = 0.0; psi_du = 0.0; psi_dd = 0.0
        for ms1 in (0.5, -0.5)
            m = ms1
            abs(m) > j && continue
            c_pair = (isodd(round(Int, j - m)) ? -1.0 : 1.0) / sqrt(2.0 * j + 1.0)
            c1 = _cg_coeff(Float64(l), 0.0, 0.5, ms1, j, m)
            for ms2 in (0.5, -0.5)
                ml2 = round(Int, -m - ms2)
                abs(ml2) > l && continue
                c2 = _cg_coeff(Float64(l), Float64(ml2), 0.5, ms2, j, -m)
                y2 = _sph_harm_phi0(l, ml2, P)
                amp = c_pair * c1 * c2 * y1_0 * y2
                if ms1 > 0.0 && ms2 > 0.0
                    psi_uu += amp
                elseif ms1 > 0.0 && ms2 < 0.0
                    psi_ud += amp
                elseif ms1 < 0.0 && ms2 > 0.0
                    psi_du += amp
                else
                    psi_dd += amp
                end
            end
        end

        dot_1 = psi_uu^2 + psi_ud^2 + psi_du^2 + psi_dd^2
        dot_s1s2 = psi_uu^2 + psi_dd^2 + psi_ud * (2.0 * psi_du - psi_ud) + psi_du * (2.0 * psi_ud - psi_du)
        dot_xx = 3.0 * (2.0 * psi_uu * psi_dd + 2.0 * psi_ud * psi_du)
        dot_zz = 3.0 * (psi_uu^2 - psi_ud^2 - psi_du^2 + psi_dd^2)
        dot_xz = 3.0 * (psi_uu * (psi_du + psi_ud) + psi_ud * (psi_uu - psi_dd) +
                        psi_du * (psi_uu - psi_dd) + psi_dd * (-psi_ud - psi_du))

        fac = 16.0 * pi^2
        WF_u[k]  = fac * dot_1
        WGT_u[k] = -fac * dot_s1s2
        WT_0[k]  = fac * dot_s1s2
        WT_xx[k] = fac * dot_xx
        WT_zz[k] = fac * dot_zz
        WT_xz[k] = fac * dot_xz
    end
    return WF_u, WGT_u, WT_xx, WT_zz, WT_xz, WT_0
end

@inline function _fast_sph_j2(x::Float64)::Float64
    ax = abs(x)
    if ax < 1e-4
        x2 = x * x
        return x2 / 15.0 - x2 * x2 / 210.0
    end
    s, c = sincos(x)
    invx = 1.0 / x
    invx2 = invx * invx
    return (3.0 * invx2 - 1.0) * (s * invx) - 3.0 * c * invx2
end

"""
    compute_0nubb_chiral_2b_and_contact(r_grid, wq, rho_n_tr, rho_p_tr, N_pair, params;
                                       A_mass=76, Lambda_sweep=[450.0, 500.0, 600.0]) -> Chiral0nubbResult

Compute 0nu-beta-beta nuclear matrix elements (M_F, M_GT, M_T), chiral N2LO two-body
axial current quenching M0nu_2b, and LO short-range contact counterterm M0nu_cont with
RG-scale sweep across `Lambda_sweep`, evaluated from the genuine two-body radial
transition density folded with Argonne V18 short-range correlations and spherical
Bessel multipole kernels j_L(q r_1) j_L(q r_2).
"""
function compute_0nubb_chiral_2b_and_contact(
    r_grid::AbstractVector{Float64},
    wq::AbstractVector{Float64},
    rho_n_tr::AbstractVector{Float64},
    rho_p_tr::AbstractVector{Float64},
    N_pair::Float64,
    params::Chiral0nubbParams;
    A_mass::Int = 76,
    Lambda_sweep::AbstractVector{Float64} = [450.0, 500.0, 600.0],
)::Chiral0nubbResult
    length(r_grid) == length(wq) == length(rho_n_tr) == length(rho_p_tr) ||
        throw(ArgumentError("r_grid, wq, rho_n_tr, rho_p_tr must have equal length"))

    # Normalize radial transition densities on r_grid
    nr = length(r_grid)
    rn_abs = abs.(Float64.(rho_n_tr))
    rp_abs = abs.(Float64.(rho_p_tr))
    norm_n = sum(wq[i] * rn_abs[i] for i in 1:nr)
    norm_p = sum(wq[i] * rp_abs[i] for i in 1:nr)
    rn_norm = norm_n > 0.0 ? (rn_abs ./ norm_n) : zeros(Float64, nr)
    rp_norm = norm_p > 0.0 ? (rp_abs ./ norm_p) : zeros(Float64, nr)

    # Bin onto <= 48 radial quadrature nodes preserving exact radial moments for fast 2-body folding
    if nr > 48
        step = cld(nr, 48)
        rc = Float64[]; wc = Float64[]; rnc = Float64[]; rpc = Float64[]
        for s in 1:step:nr
            e = min(nr, s + step - 1)
            w_bin = sum(wq[i] for i in s:e)
            w_bin <= 0.0 && continue
            push!(rc, sum(wq[i] * r_grid[i] for i in s:e) / w_bin)
            push!(wc, w_bin)
            push!(rnc, sum(wq[i] * rn_norm[i] for i in s:e) / w_bin)
            push!(rpc, sum(wq[i] * rp_norm[i] for i in s:e) / w_bin)
        end
    else
        rc = collect(Float64, r_grid); wc = collect(Float64, wq)
        rnc = rn_norm; rpc = rp_norm
    end
    nc = length(rc)
    sn = sum(wc[i] * rnc[i] for i in 1:nc)
    sp = sum(wc[i] * rpc[i] for i in 1:nc)
    sn > 0.0 && (rnc ./= sn)
    sp > 0.0 && (rpc ./= sp)

    # Momentum quadrature grid q in [0, 1200] MeV (in fm^-1 via / HBARC)
    nq = 64
    xq, wq_u = _gauss_legendre(nq)
    q_max_MeV = 1200.0
    q_MeV_grid = (0.5 * q_max_MeV) .* (xq .+ 1.0)
    wq_MeV = (0.5 * q_max_MeV) .* wq_u
    q_fm_grid = q_MeV_grid ./ HBARC_MEV_FM
    wq_fm = wq_MeV ./ HBARC_MEV_FM

    # Valence-shell angular coupling and Legendre multipoles L = 0..L_max
    l_val, j2_val = A_mass <= 40 ? (2, 5) : (A_mass <= 100 ? (3, 7) : (4, 9))
    xu, wu = _gauss_legendre(16)
    WF_u, WGT_u, WT_xx, WT_zz, WT_xz, WT_0 = _pair_0nubb_angular_weights(l_val, j2_val, xu)

    L_max = 2 * l_val + 2
    P_Lu = zeros(Float64, L_max + 1, length(xu))
    @inbounds for k in eachindex(xu)
        u = xu[k]
        P_Lu[1, k] = 1.0
        if L_max >= 1
            P_Lu[2, k] = u
        end
        for L in 1:(L_max - 1)
            P_Lu[L + 2, k] = ((2 * L + 1) * u * P_Lu[L + 1, k] - L * P_Lu[L, k]) / (L + 1)
        end
    end

    # Two-body radial transition density rho_tr_L(r1, r2) folded with Argonne V18 CCM SRC
    # f_SRC(r_12) = 1 - 0.92 * exp(-1.59 * r_12^2) * (1 - 1.45 * r_12^2)
    M_F_L  = [zeros(Float64, nc, nc) for _ in 0:L_max]
    M_GT_L = [zeros(Float64, nc, nc) for _ in 0:L_max]
    PT_q   = zeros(Float64, nq)

    @inbounds for j in 1:nc, i in j:nc
        r1, r2 = rc[i], rc[j]
        w_ij = wc[i] * wc[j] * 0.5 * (rnc[i] * rpc[j] + rpc[i] * rnc[j])
        w_ij <= 0.0 && continue
        for k in eachindex(xu)
            u = xu[k]
            st = sqrt(max(0.0, 1.0 - u * u))
            r12_2 = max(1e-12, r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * u)
            f_src = 1.0 - 0.92 * exp(-1.59 * r12_2) * (1.0 - 1.45 * r12_2)
            wk = 0.5 * wu[k] * w_ij * (f_src * f_src)
            wkF = wk * WF_u[k]
            wkGT = wk * WGT_u[k]
            for L in 0:L_max
                pl = P_Lu[L + 1, k]
                vF = wkF * pl
                vGT = wkGT * pl
                M_F_L[L + 1][i, j] += vF
                M_GT_L[L + 1][i, j] += vGT
                if i != j
                    M_F_L[L + 1][j, i] += vF
                    M_GT_L[L + 1][j, i] += vGT
                end
            end

            if r12_2 > 1e-10
                r12 = sqrt(r12_2)
                dx1 = -r2 * st; dz1 = r1 - r2 * u
                t1 = (WT_xx[k] * dx1 * dx1 + WT_xz[k] * dx1 * dz1 + WT_zz[k] * dz1 * dz1) / r12_2 - WT_0[k]
                if i != j
                    dx2 = -r1 * st; dz2 = r2 - r1 * u
                    t2 = (WT_xx[k] * dx2 * dx2 + WT_xz[k] * dx2 * dz2 + WT_zz[k] * dz2 * dz2) / r12_2 - WT_0[k]
                    wt_ten = wk * (t1 + t2)
                else
                    wt_ten = wk * t1
                end
                for iq in 1:nq
                    PT_q[iq] -= wt_ten * _fast_sph_j2(q_fm_grid[iq] * r12)
                end
            end
        end
    end

    # Contract multipole transition density matrices with spherical Bessel kernels j_L(q r1) j_L(q r2)
    PF_q    = zeros(Float64, nq)
    Pcont_q = zeros(Float64, nq)
    PGT_q   = zeros(Float64, nq)
    F0_r    = zeros(Float64, nq)
    J_L     = zeros(Float64, nq, nc)

    for L in 0:L_max
        @inbounds for i in 1:nc, iq in 1:nq
            J_L[iq, i] = _sph_bessel_j(L, q_fm_grid[iq] * rc[i])
        end
        if L == 0
            mean_rho = 0.5 .* (rnc .+ rpc)
            F0_r .= (J_L * (wc .* mean_rho)) .^ 2
        end
        JF  = J_L * M_F_L[L + 1]
        JGT = J_L * M_GT_L[L + 1]
        wL  = Float64(2 * L + 1)
        @inbounds for iq in 1:nq
            sF = 0.0; sGT = 0.0
            for i in 1:nc
                jval = J_L[iq, i]
                sF  += JF[iq, i] * jval
                sGT += JGT[iq, i] * jval
            end
            Pcont_q[iq] += N_pair * wL * sF
            # For Fermi, subtract L=0 DIAS isospin-monopole F0_r so q=0 analog transition vanishes
            PF_q[iq]    += N_pair * (L == 0 ? wL * max(0.0, sF - F0_r[iq]) : wL * sF)
            PGT_q[iq]   += N_pair * wL * sGT
        end
    end
    PT_q .*= N_pair

    # Nucleon form factors and weak magnetism (mu_p - mu_n = 4.70589)
    R_A = 1.2 * Float64(A_mass)^(1.0 / 3.0)
    E_bar_fm = params.E_bar_MeV / HBARC_MEV_FM
    mu_pmn = 4.70589
    m_pi_fm = MPI_MEV / HBARC_MEV_FM
    m_p_fm = MP_MEV / HBARC_MEV_FM

    function _eval_at_lambda(Lam_MeV::Float64, g_nu_val::Float64)
        reg = [exp(-(q_MeV_grid[iq] / Lam_MeV)^4) for iq in 1:nq]
        M_F = 0.0
        M_GT = 0.0
        M_T = 0.0
        M_2b = 0.0
        I_cont = 0.0
        pref_pot = 2.0 * R_A / pi
        for iq in 1:nq
            q = q_fm_grid[iq]
            qMeV = q_MeV_grid[iq]
            den = q + E_bar_fm
            fV2 = (1.0 + (qMeV / LAMBDA_V_MEV)^2)^(-4)
            fA2 = (1.0 + (qMeV / LAMBDA_A_MEV)^2)^(-4)
            x_pi = q^2 / (q^2 + m_pi_fm^2)

            # Exact 1-body neutrino potentials
            hF = fV2
            hGT_1b = fA2 * (1.0 - (2.0 / 3.0) * x_pi + (1.0 / 3.0) * x_pi^2) +
                     (2.0 / 3.0) * (q^2 / (4.0 * m_p_fm^2)) * (mu_pmn^2) * fV2
            hT = fA2 * ((2.0 / 3.0) * x_pi - (1.0 / 3.0) * x_pi^2) +
                 (1.0 / 3.0) * (q^2 / (4.0 * m_p_fm^2)) * (mu_pmn^2) * fV2

            # Chiral 2-body axial current shift
            d2b = _delta_2b_axial(qMeV, params)
            hGT_2b_shift = ((1.0 + d2b)^2 - 1.0) * fA2 * (1.0 - (2.0 / 3.0) * x_pi + (1.0 / 3.0) * x_pi^2)

            w_int = wq_fm[iq] * pref_pot * (q / den) * reg[iq]
            # Sign convention: M_F < 0, M_GT > 0, M_T < 0
            M_F  -= w_int * hF * PF_q[iq]
            M_GT += w_int * hGT_1b * PGT_q[iq]
            M_T  += w_int * hT * PT_q[iq]
            M_2b += w_int * hGT_2b_shift * PGT_q[iq]

            # LO short-range contact operator integral (Cirigliano et al. PRL 120, 202001 (2018))
            w_cont = wq_fm[iq] * pref_pot * (q^2 / (q^2 + m_pi_fm^2)) * (1.0 / params.g_A^2) * reg[iq]
            I_cont += w_cont * Pcont_q[iq]
        end
        M_1b = M_GT - (params.g_V / params.g_A)^2 * M_F + M_T
        M_cont = g_nu_val * I_cont
        M_tot = M_1b + M_2b + M_cont
        return M_F, M_GT, M_T, M_2b, M_cont, M_tot, I_cont
    end

    Lam0 = params.Lambda_MeV
    M0nu_F, M0nu_GT, M0nu_T, M0nu_2b, M0nu_cont, M0nu_tot, I_cont0 = _eval_at_lambda(Lam0, params.g_nu_NN)

    # Determine LO beta-function slope d(M_1b + M_2b)/d(ln Lambda) around Lam0 for RG running of g_nu^NN(Lambda)
    dLam = 0.02 * Lam0
    f_p, gt_p, t_p, b2_p, _, _, _ = _eval_at_lambda(Lam0 + dLam, 0.0)
    f_m, gt_m, t_m, b2_m, _, _, _ = _eval_at_lambda(Lam0 - dLam, 0.0)
    m12_p = gt_p - (params.g_V / params.g_A)^2 * f_p + t_p + b2_p
    m12_m = gt_m - (params.g_V / params.g_A)^2 * f_m + t_m + b2_m
    dm12_dlnL = (m12_p - m12_m) / log((Lam0 + dLam) / (Lam0 - dLam))
    beta_nu = I_cont0 > 0.0 ? (dm12_dlnL / I_cont0) : 0.0

    rg_variation = Dict{Float64,Float64}()
    for Lam in Lambda_sweep
        if abs(Lam - Lam0) < 1e-12
            rg_variation[Float64(Lam)] = M0nu_tot
        else
            # LO RG running g_nu^NN(Lambda) = g_nu^NN(Lam0) + beta_nu * ln(Lam0 / Lam)
            g_nu_run = params.g_nu_NN + beta_nu * log(Lam0 / Lam)
            _, _, _, _, _, M_tot_L, _ = _eval_at_lambda(Float64(Lam), g_nu_run)
            rg_variation[Float64(Lam)] = M_tot_L
        end
    end

    quenching_ratio_2b = abs(M0nu_GT) > 1e-15 ? (M0nu_GT + M0nu_2b) / M0nu_GT : 1.0

    return Chiral0nubbResult(
        M0nu_F, M0nu_GT, M0nu_T, M0nu_2b, M0nu_cont, M0nu_tot,
        quenching_ratio_2b, rg_variation
    )
end

# ---------------------------------------------------------------------------
# Partial-Wave Zero-Range DWBA & Global OMPs (Consolidated from DWBAOpticalSolver)
# ---------------------------------------------------------------------------

struct OpticalPotentialParams
    V_v::Float64
    r_v::Float64
    a_v::Float64
    W_v::Float64
    r_wv::Float64
    a_wv::Float64
    W_d::Float64
    r_wd::Float64
    a_wd::Float64
    V_so::Float64
    r_so::Float64
    a_so::Float64
    W_so::Float64
    r_c::Float64
end

struct ReactionChannel
    reaction::Symbol
    A_proj::Int
    Z_proj::Int
    A_targ::Int
    Z_targ::Int
    E_lab_MeV::Float64
    l_tr::Int
    j2_tr::Int
    Q_val_MeV::Float64
    S_spec::Float64
end

function ReactionChannel(; reaction::Symbol, A_proj::Int, Z_proj::Int,
                         A_targ::Int, Z_targ::Int, E_lab_MeV::Float64,
                         l_tr::Int, j2_tr::Int, Q_val_MeV::Float64,
                         S_spec::Float64=1.0)
    return ReactionChannel(reaction, A_proj, Z_proj, A_targ, Z_targ,
                           E_lab_MeV, l_tr, j2_tr, Q_val_MeV, S_spec)
end

struct DWBResult
    theta_deg::Vector{Float64}
    dsigma_domega_mb_sr::Vector{Float64}
    sigma_tot_mb::Float64
    phase_shifts_rad::Vector{ComplexF64}
    S_matrix::Vector{ComplexF64}
    dwba_amplitude::Matrix{ComplexF64}
end

struct MatrixTripotentFrame
    d_m::Int
    d_0::Int
    d_p::Int
    Pp::Matrix{Float64}
    Pm::Matrix{Float64}
    P0::Matrix{Float64}
    J::Matrix{Float64}
end

function make_tripotent_frame(d_m::Int, d_0::Int, d_p::Int)::MatrixTripotentFrame
    N = d_m + d_0 + d_p
    Pm = zeros(Float64, N, N)
    P0 = zeros(Float64, N, N)
    Pp = zeros(Float64, N, N)
    for i in 1:d_m
        Pm[i, i] = 1.0
    end
    for i in (d_m + 1):(d_m + d_0)
        P0[i, i] = 1.0
    end
    for i in (d_m + d_0 + 1):N
        Pp[i, i] = 1.0
    end
    J = Pp - Pm
    return MatrixTripotentFrame(d_m, d_0, d_p, Pp, Pm, P0, J)
end

gradeP2(F, X::AbstractMatrix) = F.Pp * X * F.Pm
gradeP1(F, X::AbstractMatrix) = F.Pp * X * F.P0 + F.P0 * X * F.Pm
grade0(F,  X::AbstractMatrix) = F.Pp * X * F.Pp + F.P0 * X * F.P0 + F.Pm * X * F.Pm
gradeM1(F, X::AbstractMatrix) = F.P0 * X * F.Pp + F.Pm * X * F.P0
gradeM2(F, X::AbstractMatrix) = F.Pm * X * F.Pp

function koning_delaroche_omp(E_MeV::Float64, A::Int, Z::Int; is_proton::Bool=true)::OpticalPotentialParams
    N = A - Z
    alpha = (N - Z) / Float64(A)
    A13 = Float64(A)^(1.0 / 3.0)

    r_v  = 1.3039 - 0.4054 / A13
    a_v  = 0.6778 - 1.487e-4 * A
    r_d  = 1.3424 - 0.01585 * A13
    r_so = 1.1854 - 0.647 / A13
    a_so = 0.59

    if is_proton
        Ef = -8.4075 + 0.01378 * A
        dE = E_MeV - Ef
        v1 = 59.30 + 21.0 * alpha - 0.024 * A
        v2 = 0.007067 + 4.23e-6 * A
        v3 = 1.729e-5 + 1.136e-8 * A
        v4 = 7.0e-9
        r_c = 1.198 + 0.697 * Float64(A)^(-2.0 / 3.0) + 12.994 * Float64(A)^(-5.0 / 3.0)
        Vc_bar = 1.73 * Z / (r_c * A13)
        V_v = v1 * (1.0 - v2 * dE + v3 * dE^2 - v4 * dE^3) +
              Vc_bar * v1 * (v2 - 2.0 * v3 * dE + 3.0 * v4 * dE^2)
        w1 = 14.667 + 0.009629 * A
        w2 = 73.55 + 0.0795 * A
        W_v = max(0.0, w1 * (dE^2) / (dE^2 + w2^2))
        d1 = 16.0 + 16.0 * alpha
        d2 = 0.0180 + 0.003802 / (1.0 + exp((A - 156.0) / 8.0))
        d3 = 11.5
        W_d = max(0.0, d1 * (dE^2) / (dE^2 + d3^2) * exp(-d2 * dE))
        a_d = 0.5187 + 5.205e-4 * A
    else
        Ef = -11.2814 + 0.02646 * A
        dE = E_MeV - Ef
        v1 = 59.30 - 21.0 * alpha - 0.024 * A
        v2 = 0.007228 - 1.48e-6 * A
        v3 = 1.994e-5 - 2.0e-8 * A
        v4 = 7.0e-9
        r_c = 0.0
        V_v = v1 * (1.0 - v2 * dE + v3 * dE^2 - v4 * dE^3)
        w1 = 12.195 + 0.0167 * A
        w2 = 73.55 + 0.0795 * A
        W_v = max(0.0, w1 * (dE^2) / (dE^2 + w2^2))
        d1 = 16.0 - 16.0 * alpha
        d2 = 0.0180 + 0.003802 / (1.0 + exp((A - 156.0) / 8.0))
        d3 = 11.5
        W_d = max(0.0, d1 * (dE^2) / (dE^2 + d3^2) * exp(-d2 * dE))
        a_d = 0.5446 - 1.656e-4 * A
    end

    V_so = (5.922 + 0.0030 * A) * exp(-0.0040 * dE)
    W_so = -3.1 * (dE^2) / (dE^2 + 160.0^2)

    return OpticalPotentialParams(V_v, r_v, a_v, W_v, r_v, a_v,
                                W_d, r_d, a_d, V_so, r_so, a_so, W_so, r_c)
end

function daehnick_deuteron_omp(E_MeV::Float64, A::Int, Z::Int)::OpticalPotentialParams
    N = A - Z
    A13 = Float64(A)^(1.0 / 3.0)
    V_v = 88.5 - 0.26 * E_MeV + 0.88 * Z / A13
    r_v = 1.17
    a_v = 0.709 + 0.0017 * E_MeV

    beta = exp(-(E_MeV / 100.0)^2)
    W_tot = max(0.0, 12.2 + 0.026 * E_MeV)
    W_v = W_tot * (1.0 - beta)
    W_d = W_tot * beta
    r_w = 1.325
    magic_N = (8, 20, 28, 50, 82, 126)
    shell_sum = sum(exp(-((N - Nm) / 2.0)^2) for Nm in magic_N)
    a_w = 0.53 + 0.07 * A13 - 0.04 * shell_sum

    V_so = max(0.0, 7.33 - 0.029 * E_MeV)
    r_so = 1.07
    a_so = 0.66
    W_so = 0.0
    r_c = 1.30

    return OpticalPotentialParams(V_v, r_v, a_v, W_v, r_w, a_w,
                                W_d, r_w, a_w, V_so, r_so, a_so, W_so, r_c)
end

function gdp08_mass3_omp(E_MeV::Float64, A::Int, Z::Int; is_he3::Bool=true)::OpticalPotentialParams
    N = A - Z
    alpha = (N - Z) / Float64(A)
    A13 = Float64(A)^(1.0 / 3.0)
    s_iso = is_he3 ? 1.0 : -1.0

    V_v = 118.3 - 0.13 * E_MeV - 24.4 * s_iso * alpha + (is_he3 ? 1.07 * Z / A13 : 0.0)
    r_v = 1.30 - 0.48 / A13
    a_v = 0.80

    W_v = max(0.0, 30.0 * (1.0 - exp(-E_MeV / 25.0)))
    W_d = max(0.0, 14.0 * exp(-E_MeV / 40.0) - 5.0 * s_iso * alpha)
    r_w = 1.31 - 0.13 / A13
    a_w = 0.82

    V_so = 2.5
    r_so = 1.15
    a_so = 0.75
    W_so = 0.0
    r_c = 1.30

    return OpticalPotentialParams(V_v, r_v, a_v, W_v, r_w, a_w,
                                W_d, r_w, a_w, V_so, r_so, a_so, W_so, r_c)
end

function _bessel_FG(ell::Int, x::Float64)
    @assert ell >= 0 && x > 0.0
    l_max = ell + max(45, round(Int, 2.0 * x) + 25)
    j_next = 0.0
    j_curr = 1.0e-150
    j_vals = zeros(Float64, ell + 2)
    for l in l_max:-1:1
        j_prev = ((2.0 * l + 1.0) / x) * j_curr - j_next
        if l - 1 <= ell + 1
            j_vals[l] = j_prev
        end
        if abs(j_prev) > 1e150
            sc = 1e-150
            j_prev *= sc
            j_curr *= sc
            j_vals .*= sc
        end
        j_next = j_curr
        j_curr = j_prev
    end
    j0_exact = sin(x) / x
    scale = j0_exact / j_vals[1]
    j_l   = j_vals[ell + 1] * scale
    j_lp1 = j_vals[ell + 2] * scale

    y0 = -cos(x) / x
    y1 = -cos(x) / (x * x) - sin(x) / x
    if ell == 0
        y_l, y_lp1 = y0, y1
    else
        y_prev, y_curr = y0, y1
        for l in 1:ell
            y_next = ((2.0 * l + 1) / x) * y_curr - y_prev
            y_prev, y_curr = y_curr, y_next
        end
        y_l, y_lp1 = y_prev, y_curr
    end

    F  = x * j_l
    Fp = (ell + 1.0) * j_l - x * j_lp1
    G  = -x * y_l
    Gp = -(ell + 1.0) * y_l + x * y_lp1
    return F, Fp, G, Gp
end

function _coulomb_cf1(ell::Int, eta::Float64, x::Float64; maxiter::Int=3000, eps::Float64=1e-15)
    tiny = 1e-300
    k = ell + 1
    S_prev = k / x + eta / k
    C = abs(S_prev) < tiny ? tiny : S_prev
    D = 0.0
    f = S_prev
    sgn = 1.0
    for _ in 1:maxiter
        k += 1
        S_cur = k / x + eta / k
        R_sq = 1.0 + (eta / (k - 1))^2
        a = -R_sq
        b = S_prev + S_cur
        D = b + a * D
        if abs(D) < tiny; D = tiny; end
        if D < 0.0; sgn = -sgn; end
        C = b + a / C
        if abs(C) < tiny; C = tiny; end
        D = 1.0 / D
        delta = C * D
        f *= delta
        S_prev = S_cur
        if abs(delta - 1.0) < eps
            return f, sgn
        end
    end
    return f, sgn
end

function _dwba_coulomb_cf2(ell::Int, eta::Float64, x::Float64; maxiter::Int=3000, eps::Float64=1e-15)
    pq = ComplexF64(0.0, 1.0 - eta / x)
    a1 = ComplexF64(1 + ell, eta) * ComplexF64(-ell, eta)
    b1 = ComplexF64(2.0 * (x - eta), 2.0)
    if a1 == 0
        return real(pq), imag(pq)
    end
    D = 1.0 / b1
    dH = a1 * D
    H = dH
    for k in 2:maxiter
        ak = ComplexF64(k + ell, eta) * ComplexF64(k - 1 - ell, eta)
        bk = ComplexF64(2.0 * (x - eta), 2.0 * k)
        D = 1.0 / (bk + ak * D)
        dH = dH * (bk * D - 1.0)
        H += dH
        if abs(dH) <= eps * abs(H)
            res = pq + (1.0im / x) * H
            return real(res), imag(res)
        end
    end
    res = pq + (1.0im / x) * H
    return real(res), imag(res)
end

function _coulomb_taylor_step(ell::Int, eta::Float64, r0::Float64, u0::Float64, up0::Float64,
                              h::Float64; order::Int=26)
    L = Float64(ell * (ell + 1))
    v0 = L + 2.0 * eta * r0 - r0 * r0
    v1 = 2.0 * eta - 2.0 * r0
    v2 = -1.0
    inv_r02 = 1.0 / (r0 * r0)
    c = Vector{Float64}(undef, order + 1)
    c[1] = u0
    c[2] = up0
    for n in 0:(order - 2)
        rhs = (v0 - Float64(n * (n - 1))) * c[n + 1]
        if n >= 1
            rhs += v1 * c[n]
        end
        if n >= 2
            rhs += v2 * c[n - 1]
        end
        rhs -= 2.0 * r0 * Float64((n + 1) * n) * c[n + 2]
        c[n + 3] = rhs * inv_r02 / Float64((n + 2) * (n + 1))
    end
    u = c[order + 1]
    up = Float64(order) * c[order + 1]
    for m in (order - 1):-1:1
        u = u * h + c[m + 1]
        up = up * h + Float64(m) * c[m + 1]
    end
    u = u * h + c[1]
    return u, up
end

function _dwba_coulomb_FG(l::Int, eta::Float64, rho::Float64)
    @assert l >= 0 && eta >= 0.0 && rho > 0.0
    if eta == 0.0
        return _bessel_FG(l, rho)
    end
    x_tp = eta + sqrt(eta^2 + Float64(l * (l + 1)))
    x_match = max(x_tp + 2.5, 2.5)
    if rho >= x_match
        f, sgn = _coulomb_cf1(l, eta, rho)
        p, q = _dwba_coulomb_cf2(l, eta, rho)
        gam = (f - p) / q
        F = sgn / sqrt(q * (1.0 + gam^2))
        Fp = f * F
        G = gam * F
        Gp = (p * gam - q) * F
        return F, Fp, G, Gp
    else
        f_m, sgn_m = _coulomb_cf1(l, eta, x_match)
        p_m, q_m = _dwba_coulomb_cf2(l, eta, x_match)
        gam_m = (f_m - p_m) / q_m
        F_m = sgn_m / sqrt(q_m * (1.0 + gam_m^2))
        G = gam_m * F_m
        Gp = (p_m * gam_m - q_m) * F_m
        r = x_match
        while r > rho
            step = min(r - rho, 0.15 * r)
            r_next = r - step
            G, Gp = _coulomb_taylor_step(l, eta, r, G, Gp, -step)
            r = r_next
        end
        f, _ = _coulomb_cf1(l, eta, rho)
        F = 1.0 / (f * G - Gp)
        Fp = f * F
        return F, Fp, G, Gp
    end
end

function coulomb_phase_shift(l::Int, eta::Float64)::Float64
    if eta == 0.0
        return 0.0
    end
    n_shift = 12
    z_re = Float64(n_shift + 1)
    r2 = z_re^2 + eta^2
    theta = atan(eta, z_re)
    sig_top = eta * (0.5 * log(r2) - 1.0) + (z_re - 0.5) * theta -
              eta / (12.0 * r2) + (eta * (3.0 * z_re^2 - eta^2)) / (360.0 * r2^3)
    sig_0 = sig_top
    for k in (n_shift - 1):-1:0
        sig_0 -= atan(eta, Float64(k + 1))
    end
    sig = sig_0
    for k in 1:l
        sig += atan(eta, Float64(k))
    end
    return sig
end

function _eval_omp(omp::OpticalPotentialParams, r::Float64, A_targ::Float64,
                   Z1::Int, Z2::Int; ls_factor::Float64=0.0)::ComplexF64
    A13 = A_targ^(1.0 / 3.0)
    Rv  = omp.r_v  * A13
    Rwv = omp.r_wv * A13
    Rwd = omp.r_wd * A13
    Rso = omp.r_so * A13
    Rc  = omp.r_c  * A13

    fv  = 1.0 / (1.0 + exp(clamp((r - Rv)  / max(omp.a_v, 1e-6),  -80.0, 80.0)))
    fwv = 1.0 / (1.0 + exp(clamp((r - Rwv) / max(omp.a_wv, 1e-6), -80.0, 80.0)))
    ewd = exp(clamp((r - Rwd) / max(omp.a_wd, 1e-6), -80.0, 80.0))
    fwd_deriv = 4.0 * ewd / ((1.0 + ewd)^2)

    V_nuc = -omp.V_v * fv - 1.0im * (omp.W_v * fwv + omp.W_d * fwd_deriv)

    if ls_factor != 0.0 && (omp.V_so != 0.0 || omp.W_so != 0.0)
        eso = exp(clamp((r - Rso) / max(omp.a_so, 1e-6), -80.0, 80.0))
        df_so = -eso / (max(omp.a_so, 1e-6) * (1.0 + eso)^2)
        r_eff = max(r, 1e-5)
        V_nuc += (omp.V_so + 1.0im * omp.W_so) * (2.0 / r_eff) * df_so * ls_factor
    end

    V_coul = 0.0
    if Z1 * Z2 != 0 && Rc > 0.0
        if r <= Rc
            V_coul = Z1 * Z2 * E2_MEV_FM / (2.0 * Rc) * (3.0 - (r / Rc)^2)
        else
            V_coul = Z1 * Z2 * E2_MEV_FM / r
        end
    end
    return V_nuc + ComplexF64(V_coul, 0.0)
end

function _infer_A_targ(mu_MeV::Float64, Z1::Int, Z2::Int)::Float64
    A1 = Z1 == 2 ? 3.0 : (mu_MeV > 2.2 * AMU_MEV ? 3.0 : (mu_MeV > 1.4 * AMU_MEV ? 2.0 : 1.0))
    m1 = A1 * AMU_MEV
    if mu_MeV < 0.995 * m1
        A2 = (A1 * mu_MeV) / (m1 - mu_MeV)
        return max(1.0, round(A2))
    end
    return max(1.0, Float64(2 * Z2))
end

function solve_optical_scattering(omp::OpticalPotentialParams, Z1::Int, Z2::Int,
                                  mu_MeV::Float64, E_cm_MeV::Float64, l_max::Int;
                                  r_max::Float64=20.0, dr::Float64=0.05,
                                  A_targ::Float64=0.0, ls_factor::Float64=0.0)
    @assert E_cm_MeV > 0.0 "E_cm_MeV must be positive"
    @assert l_max >= 0
    A_t = A_targ > 0.0 ? A_targ : _infer_A_targ(mu_MeV, Z1, Z2)
    A13 = A_t^(1.0 / 3.0)
    R_safe = max(r_max, omp.r_v * A13 + 12.0 * omp.a_v, omp.r_wd * A13 + 12.0 * omp.a_wd)

    N_match = round(Int, R_safe / dr)
    h = R_safe / N_match
    N_tot = N_match + 2
    r_full = [j * h for j in 0:N_tot]
    r_grid = r_full[1:(N_match + 1)]

    hbar2_2mu = (HBARC_MEV_FM^2) / (2.0 * mu_MeV)
    inv_h2_2mu = 1.0 / hbar2_2mu
    k = sqrt(E_cm_MeV / hbar2_2mu)
    k2 = k * k
    eta = (Z1 * Z2 == 0) ? 0.0 : Float64(Z1 * Z2) * E2_MEV_FM * mu_MeV / ((HBARC_MEV_FM^2) * k)

    V_arr = [_eval_omp(omp, r_full[idx], A_t, Z1, Z2; ls_factor=(idx == 1 ? 0.0 : ls_factor))
             for idx in 1:(N_tot + 1)]
    V0 = _eval_omp(omp, 1e-5, A_t, Z1, Z2; ls_factor=0.0)

    S_matrix = Vector{ComplexF64}(undef, l_max + 1)
    phase_shifts = Vector{ComplexF64}(undef, l_max + 1)
    chi_l = Matrix{ComplexF64}(undef, N_match + 1, l_max + 1)

    h2_12 = (h * h) / 12.0
    rho_m = k * R_safe
    sigma_R_sum = 0.0

    for l in 0:l_max
        ll1 = Float64(l * (l + 1))
        Q = Vector{ComplexF64}(undef, N_tot + 1)
        Q[1] = zero(ComplexF64)
        @inbounds for idx in 2:(N_tot + 1)
            ri = r_full[idx]
            Q[idx] = k2 - ll1 / (ri * ri) - inv_h2_2mu * V_arr[idx]
        end

        u = zeros(ComplexF64, N_tot + 1)
        c_lead = (k2 - inv_h2_2mu * V0) / (2.0 * (2 * l + 3))
        u[1] = zero(ComplexF64)
        scale_seed = (1.0 / max(h, 0.02))^(min(l, 8))
        u[2] = scale_seed * (h^(l + 1)) * (1.0 - c_lead * h^2)
        u[3] = scale_seed * ((2.0 * h)^(l + 1)) * (1.0 - c_lead * (2.0 * h)^2)

        @inbounds for idx in 3:N_tot
            num = 2.0 * (1.0 - 5.0 * h2_12 * Q[idx]) * u[idx] -
                  (1.0 + h2_12 * Q[idx - 1]) * u[idx - 1]
            den = 1.0 + h2_12 * Q[idx + 1]
            u[idx + 1] = num / den
            if abs(u[idx + 1]) > 1e100
                u[1:(idx + 1)] .*= 1e-100
            end
        end

        im2, im1, i0, ip1, ip2 = N_match - 1, N_match, N_match + 1, N_match + 2, N_match + 3
        u_R  = u[i0]
        up_R = (u[im2] - 8.0 * u[im1] + 8.0 * u[ip1] - u[ip2]) / (12.0 * h)
        L_rho = up_R / (k * u_R)

        F, Fp, G, Gp = _dwba_coulomb_FG(l, eta, rho_m)
        Hm  = ComplexF64(G, -F)
        Hmp = ComplexF64(Gp, -Fp)
        Hp  = ComplexF64(G, F)
        Hpp = ComplexF64(Gp, Fp)

        S_val = (Hmp - L_rho * Hm) / (Hpp - L_rho * Hp)
        S_matrix[l + 1] = S_val
        phase_shifts[l + 1] = (-0.5im) * log(S_val)

        u_target_R = ComplexF64(F, 0.0) + ((S_val - 1.0) / (2.0im)) * Hp
        norm_fac = u_target_R / u_R
        @inbounds for idx in 1:(N_match + 1)
            chi_l[idx, l + 1] = norm_fac * u[idx]
        end

        sigma_R_sum += (2 * l + 1) * (1.0 - abs2(S_val))
    end

    sigma_R_mb = 10.0 * (pi / k2) * max(0.0, sigma_R_sum)
    if abs(sigma_R_sum) < 1e-13
        sigma_R_mb = 0.0
    end

    return (; S_matrix, phase_shifts_rad=phase_shifts, sigma_R_mb,
              k_fm=k, eta, r_grid, chi_l)
end

function transfer_amplitude_from_tripotent(Pp::AbstractMatrix, P0::AbstractMatrix,
                                           Pm::AbstractMatrix, X::AbstractMatrix;
                                           channel::Symbol=:dp)
    @assert channel in (:dp, :pd, :He3d, :tp) "Unsupported channel: $channel"
    if channel == :tp
        T2 = Pp * X * Pm
        p_idx = findall(i -> abs(Pp[i, i]) > 0.5 || norm(Pp[i, :]) > 0.5, 1:size(Pp, 1))
        m_idx = findall(j -> abs(Pm[j, j]) > 0.5 || norm(Pm[:, j]) > 0.5, 1:size(Pm, 2))
        amps = Float64[]
        for i in p_idx, j in m_idx
            val = T2[i, j]
            if abs(val) > 1e-14
                push!(amps, real(val))
            end
        end
        if isempty(amps)
            amps = [0.0]
        end
        return (; channel, grade=:gradeP2, matrix=T2,
                  amplitude=Float64(norm(T2)), amplitudes=amps,
                  strength=Float64(sum(abs2, T2)))
    else
        T1 = Pp * X * P0 + P0 * X * Pm
        amps = Float64[]
        for j in 1:size(T1, 2), i in 1:size(T1, 1)
            val = T1[i, j]
            if abs(val) > 1e-14
                push!(amps, real(val))
            end
        end
        if isempty(amps)
            amps = [0.0]
        end
        return (; channel, grade=:gradeP1, matrix=T1,
                  amplitude=Float64(norm(T1)), amplitudes=amps,
                  strength=Float64(sum(abs2, T1)))
    end
end

function transfer_amplitude_from_tripotent(F, X::AbstractMatrix; channel::Symbol=:dp)
    return transfer_amplitude_from_tripotent(F.Pp, F.P0, F.Pm, X; channel=channel)
end

const _LOG_FACT_CACHE = let v = zeros(Float64, 256)
    for k in 2:256
        v[k] = v[k - 1] + log(Float64(k - 1))
    end
    v
end

@inline _lfact(n::Int) = _LOG_FACT_CACHE[n + 1]

function clebsch_gordan(j1::Real, m1::Real, j2::Real, m2::Real, j3::Real, m3::Real)::Float64
    tj1 = round(Int, 2 * j1); tm1 = round(Int, 2 * m1)
    tj2 = round(Int, 2 * j2); tm2 = round(Int, 2 * m2)
    tj3 = round(Int, 2 * j3); tm3 = round(Int, 2 * m3)

    if tm1 + tm2 != tm3 || abs(tm1) > tj1 || abs(tm2) > tj2 || abs(tm3) > tj3
        return 0.0
    end
    if tj3 < abs(tj1 - tj2) || tj3 > tj1 + tj2 || isodd(tj1 + tj2 + tj3)
        return 0.0
    end

    a = (tj1 + tj2 - tj3) ÷ 2
    b = (tj1 - tj2 + tj3) ÷ 2
    c = (-tj1 + tj2 + tj3) ÷ 2
    d = (tj1 + tj2 + tj3) ÷ 2 + 1

    log_delta = 0.5 * (_lfact(a) + _lfact(b) + _lfact(c) - _lfact(d))
    log_pref = 0.5 * (log(Float64(tj3 + 1)) +
                      _lfact((tj1 + tm1) ÷ 2) + _lfact((tj1 - tm1) ÷ 2) +
                      _lfact((tj2 + tm2) ÷ 2) + _lfact((tj2 - tm2) ÷ 2) +
                      _lfact((tj3 + tm3) ÷ 2) + _lfact((tj3 - tm3) ÷ 2))

    k_min = max(0, (tj2 - tj3 - tm1) ÷ 2, (tj1 - tj3 + tm2) ÷ 2)
    k_max = min(a, (tj1 - tm1) ÷ 2, (tj2 + tm2) ÷ 2)

    s = 0.0
    for k in k_min:k_max
        denom_log = _lfact(k) + _lfact(a - k) + _lfact((tj1 - tm1) ÷ 2 - k) +
                    _lfact((tj2 + tm2) ÷ 2 - k) + _lfact((tj3 - tj2 + tm1) ÷ 2 + k) +
                    _lfact((tj3 - tj1 - tm2) ÷ 2 + k)
        term = exp(log_delta + log_pref - denom_log)
        s += iseven(k) ? term : -term
    end
    return s
end

function _spherical_harmonic_Ylm(l::Int, m::Int, theta_rad::Float64)::Float64
    am = abs(m)
    am > l && return 0.0
    x = clamp(cos(theta_rad), -1.0, 1.0)
    s_th = sqrt(max(0.0, 1.0 - x * x))

    pmm = 1.0
    if am > 0
        fact = 1.0
        for _ in 1:am
            pmm *= fact * s_th
            fact += 2.0
        end
    end
    plm = pmm
    if l > am
        pmmp1 = x * (2 * am + 1) * pmm
        if l == am + 1
            plm = pmmp1
        else
            p_prev, p_curr = pmm, pmmp1
            for ll in (am + 2):l
                p_next = ((2 * ll - 1) * x * p_curr - (ll + am - 1) * p_prev) / (ll - am)
                p_prev, p_curr = p_curr, p_next
            end
            plm = p_curr
        end
    end

    norm_c = sqrt((2 * l + 1) / (4.0 * pi) * exp(_lfact(l - am) - _lfact(l + am)))
    val = norm_c * plm
    if m >= 0 && isodd(m)
        val = -val
    end
    return val
end

function solve_bound_radial_state(n_nodes::Int, l::Int, j2::Int, A_core::Int, mu_MeV::Float64;
                                  E_bind_MeV::Float64=5.0,
                                  r_grid::Vector{Float64}=collect(0.0:0.05:20.0))::Vector{Float64}
    @assert E_bind_MeV > 0.0
    h = r_grid[2] - r_grid[1]
    nr = length(r_grid)
    hbar2_2mu = (HBARC_MEV_FM^2) / (2.0 * mu_MeV)
    inv_h2_2mu = 1.0 / hbar2_2mu
    R0 = 1.25 * (Float64(A_core)^(1.0 / 3.0))
    a0 = 0.65
    kappa2 = E_bind_MeV * inv_h2_2mu
    ll1 = Float64(l * (l + 1))

    function shoot(V0::Float64)
        u = zeros(Float64, nr)
        Q = zeros(Float64, nr)
        for i in 2:nr
            ri = r_grid[i]
            fc = 1.0 / (1.0 + exp(clamp((ri - R0) / a0, -80.0, 80.0)))
            Q[i] = -kappa2 - ll1 / (ri * ri) - inv_h2_2mu * (V0 * fc)
        end
        V_at_0 = V0 / (1.0 + exp(-R0 / a0))
        c_lead = (-kappa2 - inv_h2_2mu * V_at_0) / (2.0 * (2 * l + 3))
        u[1] = 0.0
        u[2] = (h^(l + 1)) * (1.0 - c_lead * h^2)
        u[3] = ((2.0 * h)^(l + 1)) * (1.0 - c_lead * (2.0 * h)^2)
        h2_12 = (h * h) / 12.0
        nodes = 0
        for i in 3:(nr - 1)
            num = 2.0 * (1.0 - 5.0 * h2_12 * Q[i]) * u[i] - (1.0 + h2_12 * Q[i - 1]) * u[i - 1]
            den = 1.0 + h2_12 * Q[i + 1]
            u[i + 1] = num / den
            if u[i + 1] * u[i] < 0.0 && r_grid[i] < R0 + 4.0 * a0
                nodes += 1
            end
            if abs(u[i + 1]) > 1e10
                u[1:(i + 1)] .*= 1e-10
            end
        end
        return nodes, u
    end

    V_scan = collect(-15.0:-1.5:-130.0)
    V_lo, V_hi = -120.0, -15.0
    found_bracket = false
    for idx in 1:(length(V_scan) - 1)
        n1, u1 = shoot(V_scan[idx])
        n2, u2 = shoot(V_scan[idx + 1])
        if n1 == n_nodes && n2 == n_nodes && u1[end] * u2[end] <= 0.0
            V_hi = V_scan[idx]
            V_lo = V_scan[idx + 1]
            found_bracket = true
            break
        elseif n1 <= n_nodes && n2 > n_nodes
            V_hi = V_scan[idx]
            V_lo = V_scan[idx + 1]
            found_bracket = true
            break
        end
    end
    if !found_bracket
        V_lo, V_hi = -90.0, -30.0
    end

    u_sol = zeros(Float64, nr)
    _, u_lo = shoot(V_lo)
    for _ in 1:60
        V_mid = 0.5 * (V_lo + V_hi)
        nm, um = shoot(V_mid)
        u_sol = um
        if nm > n_nodes
            V_lo = V_mid
        elseif nm < n_nodes
            V_hi = V_mid
        else
            if um[end] * u_lo[end] <= 0.0
                V_hi = V_mid
            else
                V_lo = V_mid
                u_lo = um
            end
        end
        if abs(V_hi - V_lo) < 1e-8
            break
        end
    end

    i_peak = argmax(abs.(u_sol))
    for i in (i_peak + 1):(nr - 1)
        if abs(u_sol[i + 1]) > abs(u_sol[i]) && r_grid[i] > R0 + 3.0 * a0
            u_sol[(i + 1):end] .= 0.0
            break
        end
    end

    norm2 = sum(h * (u_sol[i]^2) for i in 1:nr)
    u_sol ./= sqrt(max(norm2, 1e-30))

    phi = zeros(Float64, nr)
    for i in 2:nr
        phi[i] = u_sol[i] / r_grid[i]
    end
    phi[1] = l == 0 ? (u_sol[2] / r_grid[2]) : 0.0
    return phi
end

function build_2n_coherent_form_factor(A_2N::AbstractVector{<:Real}, A_core::Int,
                                       r_grid::Vector{Float64};
                                       orbitals=nothing,
                                       E_bind_MeV::Float64=5.0)::Vector{Float64}
    default_orbs = [
        (1, 1, 3),
        (0, 3, 5),
        (1, 1, 1),
        (0, 4, 9),
        (0, 2, 5),
        (2, 0, 1),
    ]
    mu_n = (MN_MEV * (A_core * AMU_MEV)) / (MN_MEV + A_core * AMU_MEV)
    F_tp = zeros(Float64, length(r_grid))
    for (idx, amp) in enumerate(A_2N)
        orb = orbitals === nothing ? default_orbs[mod1(idx, length(default_orbs))] : orbitals[idx]
        phi1 = solve_bound_radial_state(orb[1], orb[2], orb[3], A_core, mu_n;
                                        E_bind_MeV=E_bind_MeV, r_grid=r_grid)
        phi2 = phi1
        F_tp .+= Float64(amp) .* (phi1 .* phi2)
    end
    return F_tp
end

function _channel_kinematics(chan::ReactionChannel)
    rxn = chan.reaction
    @assert rxn in (:dp, :pd, :He3d, :tp) "Unsupported reaction channel: $rxn"
    m_A = Float64(chan.A_targ) * AMU_MEV
    if rxn == :dp
        m_a, Z_a, A_a = MD_MEV, 1, 2
        m_b, Z_b, A_b = MP_MEV, 1, 1
        D0_sq = (122.5)^2
        s_a_2 = 2
    elseif rxn == :pd
        m_a, Z_a, A_a = MP_MEV, 1, 1
        m_b, Z_b, A_b = MD_MEV, 1, 2
        D0_sq = (122.5)^2
        s_a_2 = 1
    elseif rxn == :He3d
        m_a, Z_a, A_a = MHE3_MEV, 2, 3
        m_b, Z_b, A_b = MD_MEV, 1, 2
        D0_sq = (165.0)^2
        s_a_2 = 1
    else
        m_a, Z_a, A_a = MT_MEV, 1, 3
        m_b, Z_b, A_b = MP_MEV, 1, 1
        D0_sq = (210.0)^2
        s_a_2 = 1
    end
    A_B = A_a + chan.A_targ - A_b
    Z_B = Z_a + chan.Z_targ - Z_b
    m_B = Float64(A_B) * AMU_MEV

    mu_i = (m_a * m_A) / (m_a + m_A)
    mu_f = (m_b * m_B) / (m_b + m_B)
    E_cm_i = chan.E_lab_MeV * (m_A / (m_a + m_A))
    E_cm_f = E_cm_i + chan.Q_val_MeV
    @assert E_cm_f > 0.0 "Exit channel CM energy must be positive (got $E_cm_f MeV)"

    return (; m_a, Z_a, A_a, m_b, Z_b, A_b, A_B, Z_B, mu_i, mu_f,
              E_cm_i, E_cm_f, D0_sq, s_a_2)
end

function _default_omps(chan::ReactionChannel, kin)
    if chan.reaction == :dp
        omp_i = daehnick_deuteron_omp(chan.E_lab_MeV, chan.A_targ, chan.Z_targ)
        E_out_lab = kin.E_cm_f * (kin.m_b + Float64(kin.A_B) * AMU_MEV) / (Float64(kin.A_B) * AMU_MEV)
        omp_f = koning_delaroche_omp(E_out_lab, kin.A_B, kin.Z_B; is_proton=true)
    elseif chan.reaction == :pd
        omp_i = koning_delaroche_omp(chan.E_lab_MeV, chan.A_targ, chan.Z_targ; is_proton=true)
        E_out_lab = kin.E_cm_f * (kin.m_b + Float64(kin.A_B) * AMU_MEV) / (Float64(kin.A_B) * AMU_MEV)
        omp_f = daehnick_deuteron_omp(E_out_lab, kin.A_B, kin.Z_B)
    elseif chan.reaction == :He3d
        omp_i = gdp08_mass3_omp(chan.E_lab_MeV, chan.A_targ, chan.Z_targ; is_he3=true)
        E_out_lab = kin.E_cm_f * (kin.m_b + Float64(kin.A_B) * AMU_MEV) / (Float64(kin.A_B) * AMU_MEV)
        omp_f = daehnick_deuteron_omp(E_out_lab, kin.A_B, kin.Z_B)
    else
        omp_i = gdp08_mass3_omp(chan.E_lab_MeV, chan.A_targ, chan.Z_targ; is_he3=false)
        E_out_lab = kin.E_cm_f * (kin.m_b + Float64(kin.A_B) * AMU_MEV) / (Float64(kin.A_B) * AMU_MEV)
        omp_f = koning_delaroche_omp(E_out_lab, kin.A_B, kin.Z_B; is_proton=true)
    end
    return omp_i, omp_f
end

function pwba_analytic_cross_section(chan::ReactionChannel,
                                     amp_gradeP::Union{Float64, AbstractVector{<:Real}},
                                     theta_deg::AbstractVector{<:Real};
                                     r_max::Float64=20.0, dr::Float64=0.05,
                                     E_bind_MeV::Float64=5.0,
                                     orbitals_2n=nothing)::Vector{Float64}
    kin = _channel_kinematics(chan)
    hbar2 = HBARC_MEV_FM^2
    k_i = sqrt(2.0 * kin.mu_i * kin.E_cm_i) / HBARC_MEV_FM
    k_f = sqrt(2.0 * kin.mu_f * kin.E_cm_f) / HBARC_MEV_FM

    N_r = round(Int, r_max / dr)
    h = r_max / N_r
    r_grid = [j * h for j in 0:N_r]
    A_core = min(chan.A_targ, kin.A_B)

    if chan.reaction == :tp && amp_gradeP isa AbstractVector
        F_tr = build_2n_coherent_form_factor(amp_gradeP, A_core, r_grid;
                                             orbitals=orbitals_2n, E_bind_MeV=E_bind_MeV)
    else
        amp_scalar = amp_gradeP isa AbstractVector ? norm(amp_gradeP) : Float64(amp_gradeP)
        mu_n = (MN_MEV * (A_core * AMU_MEV)) / (MN_MEV + A_core * AMU_MEV)
        phi = solve_bound_radial_state(0, chan.l_tr, chan.j2_tr, A_core, mu_n;
                                       E_bind_MeV=E_bind_MeV, r_grid=r_grid)
        F_tr = amp_scalar .* phi
    end

    pref = 10.0 * (kin.mu_i * kin.mu_f / ((2.0 * pi * hbar2)^2)) * (k_f / k_i) *
           (chan.S_spec * kin.D0_sq / (2 * chan.l_tr + 1))

    dsigma = zeros(Float64, length(theta_deg))
    for (ti, th) in enumerate(theta_deg)
        th_rad = deg2rad(Float64(th))
        q = sqrt(max(1e-16, k_i^2 + k_f^2 - 2.0 * k_i * k_f * cos(th_rad)))
        radial_int = 0.0
        for idx in 2:length(r_grid)
            ri = r_grid[idx]
            F_bes, _, _, _ = _bessel_FG(chan.l_tr, q * ri)
            jl_val = F_bes / (q * ri)
            radial_int += h * (ri^2) * jl_val * F_tr[idx]
        end
        sum_T2 = 4.0 * pi * (2 * chan.l_tr + 1) * (radial_int^2)
        dsigma[ti] = pref * sum_T2
    end
    return dsigma
end

@inline chi_f_val(chi_mat, q::Int, col::Int) = chi_mat[q, col]

function compute_dwba_differential_cross_section(
        chan::ReactionChannel,
        amp_gradeP::Union{Float64, AbstractVector{<:Real}};
        theta_deg::AbstractVector{<:Real}=collect(0.0:2.0:180.0),
        omp_in::Union{Nothing, OpticalPotentialParams}=nothing,
        omp_out::Union{Nothing, OpticalPotentialParams}=nothing,
        pwba::Bool=false,
        l_max::Int=28,
        r_max::Float64=20.0,
        dr::Float64=0.05,
        E_bind_MeV::Float64=5.0,
        orbitals_2n=nothing)::DWBResult

    kin = _channel_kinematics(chan)
    hbar2 = HBARC_MEV_FM^2

    if pwba
        zero_omp = OpticalPotentialParams(0, 1.2, 0.65, 0, 1.2, 0.65, 0, 1.2, 0.65, 0, 1.2, 0.65, 0, 0.0)
        omp_i = zero_omp
        omp_f = zero_omp
        Z1_i, Z2_i = 0, 0
        Z1_f, Z2_f = 0, 0
    else
        def_i, def_f = _default_omps(chan, kin)
        omp_i = omp_in === nothing ? def_i : omp_in
        omp_f = omp_out === nothing ? def_f : omp_out
        Z1_i, Z2_i = kin.Z_a, chan.Z_targ
        Z1_f, Z2_f = kin.Z_b, kin.Z_B
    end

    scat_i = solve_optical_scattering(omp_i, Z1_i, Z2_i, kin.mu_i, kin.E_cm_i, l_max;
                                      r_max=r_max, dr=dr, A_targ=Float64(chan.A_targ))
    scat_f = solve_optical_scattering(omp_f, Z1_f, Z2_f, kin.mu_f, kin.E_cm_f, l_max;
                                      r_max=r_max, dr=dr, A_targ=Float64(kin.A_B))

    r_grid = scat_i.r_grid
    h = r_grid[2] - r_grid[1]
    nr = length(r_grid)
    A_core = min(chan.A_targ, kin.A_B)

    if chan.reaction == :tp && amp_gradeP isa AbstractVector
        F_tr = build_2n_coherent_form_factor(amp_gradeP, A_core, r_grid;
                                             orbitals=orbitals_2n, E_bind_MeV=E_bind_MeV)
    else
        amp_scalar = amp_gradeP isa AbstractVector ? norm(amp_gradeP) : Float64(amp_gradeP)
        mu_n = (MN_MEV * (A_core * AMU_MEV)) / (MN_MEV + A_core * AMU_MEV)
        phi = solve_bound_radial_state(0, chan.l_tr, chan.j2_tr, A_core, mu_n;
                                       E_bind_MeV=E_bind_MeV, r_grid=r_grid)
        F_tr = amp_scalar .* phi
    end

    k_i = scat_i.k_fm
    k_f = scat_f.k_fm
    eta_i = scat_i.eta
    eta_f = scat_f.eta
    l_tr = chan.l_tr
    n_m = 2 * l_tr + 1
    n_th = length(theta_deg)
    T_amp = zeros(ComplexF64, n_th, n_m)

    sig_i = [coulomb_phase_shift(l, eta_i) for l in 0:l_max]
    sig_f = [coulomb_phase_shift(l, eta_f) for l in 0:l_max]

    inv_kikf = 1.0 / (k_i * k_f)
    for l_i in 0:l_max
        chi_i_col = @view scat_i.chi_l[:, l_i + 1]
        for l_f in max(0, l_i - l_tr):min(l_max, l_i + l_tr)
            cg0 = clebsch_gordan(l_i, 0, l_f, 0, l_tr, 0)
            abs(cg0) < 1e-14 && continue

            I_rad = zero(ComplexF64)
            @inbounds for q in 2:nr
                I_rad += h * chi_f_val(scat_f.chi_l, q, l_f + 1) * F_tr[q] * chi_i_col[q]
            end
            I_rad *= inv_kikf

            phase = (1.0im)^(l_i - l_f) * exp(1.0im * (sig_i[l_i + 1] + sig_f[l_f + 1]))
            geom = 4.0 * pi * (2 * l_i + 1) * sqrt((2 * l_f + 1) / (2 * l_tr + 1)) * cg0

            for (mi, m) in enumerate((-l_tr):l_tr)
                abs(m) > l_f && continue
                cgm = clebsch_gordan(l_i, 0, l_f, m, l_tr, m)
                abs(cgm) < 1e-14 && continue
                coeff = geom * cgm * phase * I_rad
                for (ti, th) in enumerate(theta_deg)
                    T_amp[ti, mi] += coeff * _spherical_harmonic_Ylm(l_f, m, deg2rad(Float64(th)))
                end
            end
        end
    end

    pref = 10.0 * (kin.mu_i * kin.mu_f / ((2.0 * pi * hbar2)^2)) * (k_f / k_i) *
           (chan.S_spec * kin.D0_sq / (2 * l_tr + 1))
    dsigma = [pref * sum(abs2, @view T_amp[ti, :]) for ti in 1:n_th]

    sigma_tot = 0.0
    for ti in 1:(n_th - 1)
        th1 = deg2rad(Float64(theta_deg[ti]))
        th2 = deg2rad(Float64(theta_deg[ti + 1]))
        f1 = 2.0 * pi * sin(th1) * dsigma[ti]
        f2 = 2.0 * pi * sin(th2) * dsigma[ti + 1]
        sigma_tot += 0.5 * (th2 - th1) * (f1 + f2)
    end

    return DWBResult(Float64.(collect(theta_deg)), dsigma, sigma_tot,
                     scat_i.phase_shifts_rad, scat_i.S_matrix, T_amp)
end

function compute_dwba_differential_cross_section(chan::ReactionChannel, amp_nt::NamedTuple; kwargs...)
    if chan.reaction == :tp
        return compute_dwba_differential_cross_section(chan, amp_nt.amplitudes; kwargs...)
    else
        return compute_dwba_differential_cross_section(chan, amp_nt.amplitude; kwargs...)
    end
end

end # module ReactionDWBACurrents
