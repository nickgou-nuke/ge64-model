# SPDX-License-Identifier: Apache-2.0
"""
    Stopping

Canonical ZBL (Ziegler–Biersack–Littmark) nuclear + LSS/Bethe electronic stopping power
and DSAM Doppler attenuation factor `F(τ)` utilities.
Includes the full `(Z1^0.23 + Z2^0.23)` ZBL screening factor in the reduced energy `ε`.
"""
module Stopping

export StoppingMaterial,
       zbl_reduced_energy,
       zbl_nuclear_stopping_mev_per_um,
       lss_electronic_stopping_mev_per_um,
       zbl_nuclear_stopping_mev_per_mgcm2,
       zbl_electronic_stopping_mev_per_mgcm2,
       lss_bethe_stopping_mev_per_mgcm2,
       lss_bethe_stopping_mev_per_um,
       default_mean_excitation_eV,
       total_stopping_mev_per_um,
       recoil_speed_um_ps,
       range_and_stop_time,
       integrate_slab,
       blaugrund_stopping_time,
       dsam_attenuation_factor

const _NA_AVOGADRO = 6.02214076e23
const _C_LIGHT_UM_PS = 299.792458
const _AMU_MEV = 931.4941024
const _ALPHA_EM = 1.0 / 137.035999
const _M_E_EV = 510998.95

"""
    StoppingMaterial(Z2, M2, rho, I_eV, mgcm2=0.0)

Target/stopper material descriptor (`Z2`, `M2` [u], `rho` [g/cm^3], mean excitation `I_eV` [eV], areal thickness `mgcm2` [mg/cm^2]).
"""
struct StoppingMaterial
    Z2::Float64
    M2::Float64
    rho::Float64
    I_eV::Float64
    mgcm2::Float64
end
StoppingMaterial(Z2::Real, M2::Real, rho::Real, I_eV::Real, mgcm2::Real=0.0) =
    StoppingMaterial(Float64(Z2), Float64(M2), Float64(rho), Float64(I_eV), Float64(mgcm2))

"""
    default_mean_excitation_eV(Z2::Real) -> Float64

Bloch/Sternheimer mean excitation potential `I = 9.76 * Z2 + 58.8 * Z2^(-0.19)` in eV.
"""
default_mean_excitation_eV(Z2::Real)::Float64 = 9.76 * Float64(Z2) + 58.8 * (Float64(Z2)^(-0.19))

"""
    recoil_speed_um_ps(E_MeV::Real, A1::Real) -> Float64

Recoil speed `v` in `μm/ps` from kinetic energy `E_MeV` and mass number `A1`.
"""
@inline function recoil_speed_um_ps(E_MeV::Real, A1::Real)::Float64
    E = Float64(E_MeV)
    E > 0.0 || return 0.0
    return _C_LIGHT_UM_PS * sqrt(min(0.98, 2.0 * E / (Float64(A1) * _AMU_MEV)))
end

"""
    zbl_reduced_energy(E_MeV::Float64, Z1::Int, A1::Float64, Z2::Int, A2::Float64) -> Float64

Dimensionless ZBL reduced energy `ε = 32.53 * A2 * E_keV / (Z1 * Z2 * (A1 + A2) * (Z1^0.23 + Z2^0.23))`.
"""
function zbl_reduced_energy(E_MeV::Float64, Z1::Int, A1::Float64, Z2::Int, A2::Float64)::Float64
    E_keV = max(0.0, E_MeV) * 1000.0
    z_sum = Float64(Z1)^0.23 + Float64(Z2)^0.23
    return 32.53 * A2 * E_keV / (Float64(Z1) * Float64(Z2) * (A1 + A2) * z_sum)
end

"""
    zbl_nuclear_stopping_mev_per_mgcm2(E_MeV, Z1, M1, Z2, M2) -> Float64

ZBL (1985) universal screened-Coulomb nuclear stopping power in `MeV / (mg/cm^2)`.
"""
function zbl_nuclear_stopping_mev_per_mgcm2(E_MeV::Real, Z1::Real, M1::Real, Z2::Real, M2::Real)::Float64
    E = Float64(E_MeV)
    E > 0.0 || return 0.0
    z1 = Float64(Z1); m1 = Float64(M1)
    z2 = Float64(Z2); m2 = Float64(M2)
    E_keV = max(1.0e-3, 1000.0 * E)
    z_sum = z1^0.23 + z2^0.23
    eps = 32.53 * m2 * E_keV / (z1 * z2 * (m1 + m2) * z_sum)
    sn_red = if eps <= 30.0
        log(1.0 + 1.1383 * eps) / (2.0 * (eps + 0.01321 * eps^0.21226 + 0.19593 * sqrt(eps)))
    else
        log(eps) / (2.0 * eps)
    end
    factor_ev_cm2_e15 = 8.462 * z1 * z2 * m1 / ((m1 + m2) * z_sum)
    s_ev_cm2 = factor_ev_cm2_e15 * 1.0e-15 * sn_red
    atoms_per_mg = 1.0e-3 * _NA_AVOGADRO / m2
    return (s_ev_cm2 * atoms_per_mg) * 1.0e-6
end

"""
    zbl_electronic_stopping_mev_per_mgcm2(E_MeV, Z1, M1, Z2, M2, I_eV) -> Float64

Bethe + Andersen-Ziegler proton bridge + Brandt-Kitagawa effective-charge heavy-ion
electronic stopping power in `MeV / (mg/cm^2)`.
"""
function zbl_electronic_stopping_mev_per_mgcm2(E_MeV::Real, Z1::Real, M1::Real,
                                                Z2::Real, M2::Real, I_eV::Real)::Float64
    E = Float64(E_MeV)
    E > 0.0 || return 0.0
    z1 = Float64(Z1); m1 = Float64(M1)
    z2 = Float64(Z2); m2 = Float64(M2)
    i_ev = Float64(I_eV)

    E_u = max(1.0e-5, E / m1)
    beta2 = min(0.5, 2.0 * E_u / _AMU_MEV)
    v_au = sqrt(beta2) * 137.035999

    T_max_eV = 1.022e6 * beta2 / max(1.0e-6, 1.0 - beta2)
    L_bethe = max(0.35, log(1.0 + T_max_eV / i_ev) - beta2)
    s_p_high = 0.000307075 * (z2 / m2) / max(1.0e-5, beta2) * L_bethe
    E_keV_u = 1000.0 * E_u
    s_p_low = 0.25 * (z2 / m2) * (10.0 / (z2^0.60)) * (E_keV_u^0.45)
    s_p = (s_p_low * s_p_high) / (s_p_low + s_p_high)

    v_r = v_au / (z1^(2.0 / 3.0))
    q_frac = 1.0 - exp(-0.92 * v_r - 0.12 * v_r^2)
    q_eff = max(1.0, z1 * clamp(q_frac, 0.05, 1.0))
    return s_p * (q_eff^2)
end

"""
    lss_bethe_stopping_mev_per_mgcm2(E_MeV, Z1, A1, Z2, A2) -> (S_tot, S_n, S_e)

Canonical ZBL (1985) nuclear stopping + `min(dE_LSS, dE_Bethe)` effective-charge electronic
stopping in `MeV / (mg/cm^2)`.
"""
function lss_bethe_stopping_mev_per_mgcm2(E_MeV::Real, Z1::Real, A1::Real,
                                          Z2::Real, A2::Real)::Tuple{Float64,Float64,Float64}
    E = Float64(E_MeV)
    E > 1.0e-6 || return (0.0, 0.0, 0.0)
    z1 = Float64(Z1); a1 = Float64(A1)
    z2 = Float64(Z2); a2 = Float64(A2)

    E_keV = 1000.0 * E
    zpow = z1^0.23 + z2^0.23
    eps = 32.53 * a2 * E_keV / (z1 * z2 * (a1 + a2) * zpow)
    sn = eps <= 30.0 ?
        log(1.0 + 1.1383 * eps) / (2.0 * (eps + 0.01321 * eps^0.21226 + 0.19593 * sqrt(eps))) :
        log(eps) / (2.0 * eps)
    Sn = 5.0959 * z1 * z2 * a1 / ((a1 + a2) * a2 * zpow) * sn

    beta2 = min(0.98, 2.0 * E / (a1 * _AMU_MEV))
    beta = sqrt(beta2)
    vr = beta / _ALPHA_EM
    Se_LSS_15 = 19.151 * (z1^(7.0 / 6.0) * z2 / (z1^(2.0 / 3.0) + z2^(2.0 / 3.0))^1.5) * vr
    dE_LSS = Se_LSS_15 * 1.0e-21 * (_NA_AVOGADRO * 1.0e-3 / a2)

    gamma_eff = 1.0 - exp(-0.92 * vr / (z1^(2.0 / 3.0)))
    q2 = (gamma_eff * z1)^2
    I_eV = default_mean_excitation_eV(z2)
    ln_term = log(1.0 + 2.0 * _M_E_EV * beta2 / I_eV) - beta2
    dE_Bethe = 0.307075e-3 * q2 * (z2 / a2) / max(1.0e-8, beta2) * max(0.05, ln_term)

    Se = min(dE_LSS, dE_Bethe)
    return (Sn + Se, Sn, Se)
end

"""
    lss_bethe_stopping_mev_per_um(E_MeV, Z1, A1, Z2, A2, rho_g_cm3) -> Float64

Total ZBL nuclear + `min(LSS, Bethe)` electronic stopping power in `MeV / μm`.
"""
function lss_bethe_stopping_mev_per_um(E_MeV::Real, Z1::Real, A1::Real,
                                       Z2::Real, A2::Real, rho_g_cm3::Real)::Float64
    stot, _, _ = lss_bethe_stopping_mev_per_mgcm2(E_MeV, Z1, A1, Z2, A2)
    return stot * (0.1 * Float64(rho_g_cm3))
end

"""
    zbl_nuclear_stopping_mev_per_um(E_MeV, Z1, A1, Z2, A2, rho_g_cm3) -> Float64

ZBL universal nuclear stopping power `-(dE/dx)_n` in `MeV / μm`.
"""
function zbl_nuclear_stopping_mev_per_um(E_MeV::Float64, Z1::Int, A1::Float64,
                                         Z2::Int, A2::Float64, rho_g_cm3::Float64)::Float64
    E_MeV > 0.0 || return 0.0
    eps = zbl_reduced_energy(E_MeV, Z1, A1, Z2, A2)
    sn_red = if eps <= 30.0
        log(1.0 + 1.1383 * eps) / (2.0 * (eps + 0.01321 * eps^0.21226 + 0.19593 * sqrt(eps)))
    else
        log(eps) / (2.0 * eps)
    end
    z_sum = Float64(Z1)^0.23 + Float64(Z2)^0.23
    conv_eV_cm2_1e15 = 8.462 * Float64(Z1) * Float64(Z2) * A1 / ((A1 + A2) * z_sum)
    n_at_cm3 = rho_g_cm3 * _NA_AVOGADRO / A2
    # (eV * 1e-15 cm^2) * (atoms/cm^3) * 1e-10 = MeV / μm
    return sn_red * conv_eV_cm2_1e15 * 1.0e-15 * n_at_cm3 * 1.0e-10
end

"""
    lss_electronic_stopping_mev_per_um(E_MeV, Z1, A1, Z2, A2, rho_g_cm3) -> Float64

Lindhard–Scharff–Schiøtt (LSS) electronic stopping power `-(dE/dx)_e` in `MeV / μm`.
"""
function lss_electronic_stopping_mev_per_um(E_MeV::Float64, Z1::Int, A1::Float64,
                                            Z2::Int, A2::Float64, rho_g_cm3::Float64)::Float64
    E_MeV > 0.0 || return 0.0
    eps = zbl_reduced_energy(E_MeV, Z1, A1, Z2, A2)
    xi_e = Float64(Z1)^(1.0 / 6.0)
    k_lss = 0.0793 * xi_e * sqrt(Float64(Z1) * Float64(Z2)) * ((A1 + A2)^1.5) /
            (((Float64(Z1)^(2.0 / 3.0) + Float64(Z2)^(2.0 / 3.0))^0.75) * (A1^1.5) * sqrt(A2))
    se_red = k_lss * sqrt(eps)
    z_sum = Float64(Z1)^0.23 + Float64(Z2)^0.23
    conv_eV_cm2_1e15 = 8.462 * Float64(Z1) * Float64(Z2) * A1 / ((A1 + A2) * z_sum)
    n_at_cm3 = rho_g_cm3 * _NA_AVOGADRO / A2
    return se_red * conv_eV_cm2_1e15 * 1.0e-15 * n_at_cm3 * 1.0e-10
end

function total_stopping_mev_per_um(E_MeV::Float64, Z1::Int, A1::Float64,
                                   Z2::Int, A2::Float64, rho_g_cm3::Float64)::Float64
    return zbl_nuclear_stopping_mev_per_um(E_MeV, Z1, A1, Z2, A2, rho_g_cm3) +
           lss_electronic_stopping_mev_per_um(E_MeV, Z1, A1, Z2, A2, rho_g_cm3)
end

"""
    total_stopping_mev_per_um(E_MeV::Real, Z1::Real, M1::Real, mat) -> Float64

Total ZBL nuclear + Bethe/Andersen-Ziegler/Brandt-Kitagawa electronic stopping power
in `MeV / μm` dispatched on a material descriptor `mat` with fields `(Z2, M2, rho, I_eV)`.
"""
function total_stopping_mev_per_um(E_MeV::Real, Z1::Real, M1::Real, mat)::Float64
    s_mgcm2 = zbl_nuclear_stopping_mev_per_mgcm2(E_MeV, Z1, M1, mat.Z2, mat.M2) +
              zbl_electronic_stopping_mev_per_mgcm2(E_MeV, Z1, M1, mat.Z2, mat.M2, mat.I_eV)
    return s_mgcm2 * (0.1 * Float64(mat.rho))
end

"""
    range_and_stop_time(E0_MeV, Z1, M1, mat; dt_ps=0.002, E_min_MeV=0.005) -> (range_um, stop_time_ps)

CSDA stopping range [μm] and stopping time [ps] for ion `(Z1, M1)` at initial energy `E0_MeV`
in material `mat` `(Z2, M2, rho, I_eV)`.
"""
function range_and_stop_time(E0_MeV::Real, Z1::Real, M1::Real, mat;
                             dt_ps::Float64=0.002, E_min_MeV::Float64=0.005)
    E = Float64(E0_MeV)
    z = 0.0
    t = 0.0
    m_MeV = Float64(M1) * _AMU_MEV
    while E > E_min_MeV
        v_um_ps = _C_LIGHT_UM_PS * sqrt(2.0 * E / m_MeV)
        ds = v_um_ps * dt_ps
        dE = total_stopping_mev_per_um(E, Z1, M1, mat) * ds
        E = max(0.0, E - dE)
        z += ds
        t += dt_ps
        t > 50.0 && break
    end
    return (range_um = z, stop_time_ps = t)
end

"""
    integrate_slab(E0_MeV, thick_mgcm2, rho_g_cm3, Z1, A1, Z2, A2; dx=0.002) -> (E_out_MeV, range_used_mgcm2, dt_ps, stopped)

Integrate 1D RK2 stopping through a slab of areal thickness `thick_mgcm2` [mg/cm^2]
and density `rho_g_cm3` [g/cm^3] using `lss_bethe_stopping_mev_per_mgcm2`.
"""
function integrate_slab(E0_MeV::Real, thick_mgcm2::Real, rho_g_cm3::Real,
                        Z1::Real, A1::Real, Z2::Real, A2::Real; dx::Float64=0.002)
    E = Float64(E0_MeV)
    thick = Float64(thick_mgcm2)
    x = 0.0
    t_ps = 0.0
    um_per_mgcm2 = 10.0 / Float64(rho_g_cm3)
    while x < thick && E > 0.02
        step = min(dx, thick - x)
        dedx, _, _ = lss_bethe_stopping_mev_per_mgcm2(E, Z1, A1, Z2, A2)
        v = recoil_speed_um_ps(E, A1)
        v > 1.0e-6 || break
        E_mid = max(0.01, E - 0.5 * dedx * step)
        dedx_mid, _, _ = lss_bethe_stopping_mev_per_mgcm2(E_mid, Z1, A1, Z2, A2)
        v_mid = recoil_speed_um_ps(E_mid, A1)
        t_ps += (step * um_per_mgcm2) / max(1.0e-6, v_mid)
        E = max(0.0, E - dedx_mid * step)
        x += step
    end
    return (E, x, t_ps, E <= 0.02)
end

"""
    blaugrund_stopping_time(v1_um_ps, v2_um_ps, mat; Z1=32.0, M1=64.0) -> Float64

Blaugrund-Petkov-Tonev stopping integral
`Δt = ∫_{v2}^{v1} (m_MeV / (c^2 dE/dz)) dv` [ps] via composite 4-point Gauss-Legendre quadrature.
"""
function blaugrund_stopping_time(v1_um_ps::Real, v2_um_ps::Real, mat;
                                 Z1::Real=32.0, M1::Real=64.0)::Float64
    v1 = Float64(v1_um_ps)
    v2 = Float64(v2_um_ps)
    v1 == v2 && return 0.0
    sgn = v1 >= v2 ? 1.0 : -1.0
    lo, hi = minmax(v1, v2)
    m_MeV = Float64(M1) * _AMU_MEV
    gl_x = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
    gl_w = ( 0.3478548451374538,  0.6521451548625461, 0.6521451548625461, 0.3478548451374538)
    n_panels = max(40, ceil(Int, 30.0 * (hi - lo)))
    dv = (hi - lo) / n_panels
    acc = 0.0
    @inbounds for p in 1:n_panels
        a = lo + (p - 1) * dv
        mid = a + 0.5 * dv
        half = 0.5 * dv
        for q in 1:4
            v = mid + half * gl_x[q]
            E = 0.5 * m_MeV * (v / _C_LIGHT_UM_PS)^2
            dEdz = total_stopping_mev_per_um(E, Z1, M1, mat)
            acc += gl_w[q] * half * (m_MeV / (_C_LIGHT_UM_PS^2)) / max(1.0e-6, dEdz)
        end
    end
    return sgn * acc
end

"""
    dsam_attenuation_factor(tau_ps::Float64, E0_MeV::Float64, Z1::Int, A1::Float64,
                            Z2::Int, A2::Float64, rho_g_cm3::Float64; n_steps::Int=400) -> Float64

Computes the DSAM Doppler-shift attenuation factor `F(τ) = (1 / (τ v0)) ∫_0^∞ v(t) exp(-t/τ) dt`
using RK4 slowing-down integration.
"""
function dsam_attenuation_factor(tau_ps::Float64, E0_MeV::Float64, Z1::Int, A1::Float64,
                                 Z2::Int, A2::Float64, rho_g_cm3::Float64;
                                 n_steps::Int=400)::Float64
    tau_ps > 0.0 || return 1.0
    E0_MeV > 0.0 || return 0.0
    mass_MeV = A1 * 931.494
    v0 = _C_LIGHT_UM_PS * sqrt(2.0 * E0_MeV / mass_MeV)
    t_max = 12.0 * tau_ps
    dt = t_max / n_steps

    E = E0_MeV
    t = 0.0
    num = 0.0
    for k in 0:n_steps
        w = (k == 0 || k == n_steps) ? 0.5 : 1.0
        v = E > 0.0 ? _C_LIGHT_UM_PS * sqrt(2.0 * E / mass_MeV) : 0.0
        num += w * dt * v * exp(-t / tau_ps)
        if k < n_steps && E > 1e-6
            dEdt(Ec) = Ec > 0.0 ? -_C_LIGHT_UM_PS * sqrt(2.0 * Ec / mass_MeV) *
                                   total_stopping_mev_per_um(Ec, Z1, A1, Z2, A2, rho_g_cm3) : 0.0
            k1 = dEdt(E)
            k2 = dEdt(max(0.0, E + 0.5 * dt * k1))
            k3 = dEdt(max(0.0, E + 0.5 * dt * k2))
            k4 = dEdt(max(0.0, E + dt * k3))
            E = max(0.0, E + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        end
        t += dt
    end
    return clamp(num / (tau_ps * v0), 0.0, 1.0)
end

end # module Stopping
