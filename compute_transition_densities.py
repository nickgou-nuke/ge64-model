#!/usr/bin/env python3
"""
Computes radial transition densities rho2(r) [0+ -> 2+1] and rho3(r) [0+ -> 3-1]
for 64Ge (alpha - 56Ni - alpha VMI + Coriolis molecule), using the
Center-of-Mass geometry of the bent molecule and the Rayleigh /
Gegenbauer plane-wave expansion of displaced Gaussian cluster densities.

Optionally includes:
  - Souza et al. (2019) local alpha + 60Zn potential parameters
  - G=12 antistretching radius R0(J) from Wildermuth quantum number conservation

Usage:
    from compute_transition_densities import compute_transition_densities
    r = np.linspace(0.1, 6.0, 500)
    rho2, rho3 = compute_transition_densities(r)
"""
import numpy as np
from scipy.special import spherical_in, lpmv


# --- Souza et al. (2019) local alpha + 60Zn potential parameters ---
# (1 + Gaussian) x (W.S. + W.S.^3) nuclear potential
SOUZA_V0 = 220.0      # MeV, potential depth for G=12 positive parity
SOUZA_V0_NEG = 241.0  # MeV, potential depth for G=13 negative parity (+9.5%)
SOUZA_R = 4.647       # fm, fitted radius parameter
SOUZA_A = 0.65        # fm, W.S. diffuseness
SOUZA_b = 0.3         # fm, Gaussian width parameter
SOUZA_lambda_ = 0.14  # dimensionless, Gaussian mixing strength
SOUZA_sigma = 0.278   # fm, Gaussian range

# Wildermuth G=12 antistretching radii (Souza et al. Table 1)
# R0(J) = <r^2>^(1/2) shrinking from 4.354 fm (2+) to 3.921 fm (12+)
ANTISTRETCH_R0 = {
    0: 4.354,   # interpolated at J=0 (from N=6)
    2: 4.354,
    4: 4.279,   # interpolated
    6: 4.181,   # interpolated
    8: 4.065,   # interpolated
    10: 3.998,  # interpolated
    12: 3.921,
}


def souza_potential(R, V0=SOUZA_V0, R0=SOUZA_R, a=SOUZA_A,
                    lam=SOUZA_lambda_, sigma=SOUZA_sigma, b_gauss=SOUZA_b):
    """
    Souza et al. (2019, PRC 104, 064301) local alpha-core nuclear potential:
      V_N(R) = -V0 / f(R)

    with f(R) = 1 + lam * exp(-2*R^2 / sigma^2) + (1 - b) * [1 + exp((R - R0) / (3*a))]^3

    This is the (1 + Gaussian) x (W.S. + W.S.^3) potential shape from Eq. (3)
    of Souza & Miyake, PRC 104, 064301 (2021).

    Parameters
    ----------
    R : float or array
        Intercluster separation in fm.
    V0 : float
        Potential depth (MeV). G=12 positive parity: 220 MeV.
                         G=13 negative parity: 241 MeV (+9.5%).
    R0 : float
        Radius parameter (fm), fitted to 4.647 fm for 64Ge.
    a : float
        Diffuseness (fm), 0.65 fm.
    lam : float
        Gaussian mixing strength, 0.14.
    sigma : float
        Gaussian range (fm), 0.278 fm.
    b_gauss : float
        W.S.^3 weight parameter, 0.3.

    Returns
    -------
    V : float or array
        Nuclear potential in MeV (Coulomb not included).
    """
    # Form factor f(R) = 1 + lambda*exp(-2*R^2/sigma^2) + (1-b)*[1+exp((R-R0)/(3a))]^3
    gaussian = lam * np.exp(-2.0 * R**2 / sigma**2)
    ws3 = (1.0 - b_gauss) * (1.0 + np.exp((R - R0) / (3.0 * a)))**3
    f = 1.0 + gaussian + ws3
    return -V0 / f


def antistretch_radius(J, R0_ref=4.80, use_souza=False):
    """
    G=12 antistretching radius R0(J) from Wildermuth quantum number
    G = 2N + L = 12 conservation.

    As orbital angular momentum L = J increases along the ground band,
    radial nodes N = (12 - J)/2 decrease, pulling the alpha cluster inward.
    R0(J) shrinks from ~4.354 fm (J=2) to ~3.921 fm (J=12).

    Parameters
    ----------
    J : int
        Total angular momentum.
    R0_ref : float
        Reference equilibrium radius (fm) — used if J not in table.
    use_souza : bool
        If True, use Souza et al. Table 1 values; otherwise interpolate
        smoothly between endpoints.

    Returns
    -------
    R0_J : float
        Antistretched equilibrium radius in fm.
    """
    if use_souza and J in ANTISTRETCH_R0:
        return ANTISTRETCH_R0[J]

    # Smooth interpolation: R0(J) = R0(0) - c * J * (J + 1) / [J_max*(J_max+1)]
    # calibrated to match R0(2)=4.354 and R0(12)=3.921
    if J <= 2:
        return R0_ref if R0_ref != 4.80 else 4.354

    # Fit: R0(J) = R0_min + (R0_max - R0_min) * exp(-k * J)
    # with R0(2)=4.354, R0(12)=3.921
    R0_max = 4.354
    R0_min = 3.921
    # Solve for k: R0(12) = R0_min + (R0_max - R0_min) * exp(-12k) = 3.921
    # Since R0(12) = R0_min exactly, we need a different form
    # Use: R0(J) = R0_max - (R0_max - R0_min) * (J - 2) / 10  for J in [2, 12]
    if J >= 12:
        return R0_min
    # Linear interpolation between J=2 and J=12
    R0_J = R0_max - (R0_max - R0_min) * (J - 2) / 10.0
    return R0_J


def compute_transition_densities(r, R0=4.80, dtheta0_deg=22.5,
                                 alpha0=0.695, alpha1=0.719,
                                 beta2_vmi=0.16, O_tun=0.92,
                                 eff_charge=(1.5, 0.5),
                                 J_for_antistretch=None,
                                 use_souza_radius=False):
    """
    Computes radial transition densities rho2(r) [0+ -> 2+1] and rho3(r) [0+ -> 3-1]
    in fm^-3 for 64Ge (alpha - 56Ni - alpha VMI + Coriolis molecule).

    Parameters
    ----------
    r : array-like
        Radial grid in fm.
    R0 : float, default 4.80
        Equilibrium Ni-alpha center-to-center distance (fm).
    dtheta0_deg : float, default 22.5
        Half-bending angle away from linearity (deg).
    alpha0, alpha1 : float
        Coriolis mixing amplitudes (K=0- and K=1- components).
        Normalized: alpha0^2 + alpha1^2 = 1.
    beta2_vmi : float, default 0.16
        VMI core quadrupole deformation at J=2+.
    O_tun : float, default 0.92
        Tunneling overlap factor for the odd-parity splitting.
    eff_charge : tuple, default (1.5, 0.5)
        Effective charges (e_p, e_n) for cluster charge weighting.
        Cluster weights: W_cluster = e_p*Z + e_n*N.
        For 56Ni (Z=N=28): W_Ni = 28*1.5 + 28*0.5 = 56.
        For alpha (Z=N=2): W_alpha = 2*1.5 + 2*0.5 = 4.
    J_for_antistretch : int or None
        If given, applies G=12 antistretching: R0 -> R0(J) from Souza et al.
    use_souza_radius : bool
        If True, use Souza et al. Table 1 values for antistretching.

    Returns
    -------
    rho2 : ndarray
        Quadrupole transition density [0+ -> 2+1] in fm^-3.
    rho3 : ndarray
        Octupole transition density [0+ -> 3-1] in fm^-3.
    """
    r = np.asarray(r, dtype=float)

    # Apply antistretching if requested
    if J_for_antistretch is not None:
        R0 = antistretch_radius(J_for_antistretch, R0_ref=R0,
                                use_souza=use_souza_radius)

    dtheta = np.deg2rad(dtheta0_deg)

    # Effective charge weights for cluster contributions
    e_p, e_n = eff_charge
    W_ni = 28 * e_p + 28 * e_n   # 56Ni: 28p + 28n -> 56.0 for (1.5, 0.5)
    W_alpha = 2 * e_p + 2 * e_n  # alpha: 2p + 2n -> 4.0 for (1.5, 0.5)

    b_ni, b_alpha = 2.98, 1.36  # fm (Gaussian widths)

    # Exact Center-of-Mass radii and polar angle (m_alpha / m_Ni = 1/14)
    r_ni = (1.0 / 8.0) * R0 * np.sin(dtheta)
    r_al = R0 * np.sqrt(1.0 - (15.0 / 64.0) * np.sin(dtheta) ** 2)
    cos_th_al = (7.0 * np.sin(dtheta)) / np.sqrt(64.0 - 15.0 * np.sin(dtheta) ** 2)

    # Helper for radial Gaussian * spherical_in term
    def radial_term(lam, A, b, ri):
        if ri < 1e-10:
            if lam > 0:
                return np.zeros_like(r)
            return (A / (np.pi * b ** 2) ** 1.5) * np.exp(-(r / b) ** 2)
        arg = 2.0 * r * ri / (b ** 2)
        return (A / (np.pi * b ** 2) ** 1.5) * np.exp(-(r ** 2 + ri ** 2) / (b ** 2)) * spherical_in(lam, arg)

    # ---- 1. Quadrupole transition density rho2(r)
    # Cluster contribution: Ni core + alpha clusters, charge-weighted
    P2_al = lpmv(0, 2, cos_th_al)
    rho20_clust = np.sqrt(20.0 * np.pi) * (
        radial_term(2, W_ni, b_ni, r_ni)
        + radial_term(2, W_alpha, b_alpha, r_al) * P2_al
    )
    # VMI core stretching contribution
    rho0_ni = (W_ni / (np.pi * b_ni ** 2) ** 1.5) * np.exp(-(r / b_ni) ** 2)
    rho2_vmi = (2.0 * beta2_vmi / np.sqrt(5.0)) * (r / b_ni) ** 2 * rho0_ni
    rho2 = (rho20_clust + rho2_vmi) / np.sqrt(5.0)

    # ---- 2. Octupole transition density rho3(r) with Coriolis (K=0-, 1-) mixing
    P30_al = lpmv(0, 3, cos_th_al)
    P32_al = lpmv(2, 3, cos_th_al)

    # K=0- component: odd-rank operator, cluster + core terms
    rho30 = np.sqrt(28.0 * np.pi) * (
        -radial_term(3, W_ni, b_ni, r_ni)
        + radial_term(3, W_alpha, b_alpha, r_al) * P30_al
    )

    # K=1- component: P32 term from alpha cluster orientation
    rho32 = 8.0 * np.pi * np.sqrt(7.0 / 30.0) * \
        radial_term(3, W_alpha, b_alpha, r_al) * P32_al

    # Coriolis mixing: project K=0-, K=1- intrinsic states onto lab-frame 3-
    rho3_K0 = 0.25 * np.sqrt(10.0) * rho32
    rho3_K1 = 0.25 * np.sqrt(6.0) * rho30 + 0.25 * rho32

    # Mixed 3-1 state: 50% K=0- + 50% K=1- (alpha0^2 + alpha1^2 = 1)
    rho3 = (O_tun / np.sqrt(7.0)) * (
        alpha0 * rho3_K0 + np.sqrt(2.0) * alpha1 * rho3_K1
    )

    return rho2, rho3


def find_peak_radius(r, rho):
    """
    Find the radius of maximum absolute transition density.
    Uses np.abs() to correctly locate physical peaks regardless of sign.
    """
    return float(r[np.argmax(np.abs(rho))])


if __name__ == "__main__":
    r = np.linspace(0.01, 6.0, 1000)
    rho2, rho3 = compute_transition_densities(r)
    print("rho2 shape:", rho2.shape, " rho3 shape:", rho3.shape)
    print(f"Peak |rho2| at r = {find_peak_radius(r, rho2):.2f} fm")
    print(f"Peak |rho3| at r = {find_peak_radius(r, rho3):.2f} fm")
    print(f"rho2(3.0 fm) = {rho2[np.argmin(np.abs(r - 3.0))]:.4e} fm^-3")
    print(f"rho3(4.7 fm) = {rho3[np.argmin(np.abs(r - 4.7))]:.4e} fm^-3")
    print(f"rho3 sign at 4.7 fm: {np.sign(rho3[np.argmin(np.abs(r - 4.7))])}")

    # Check antistretching
    print("\nAntistretching radii R0(J):")
    for J in [0, 2, 4, 6, 8, 10, 12]:
        print(f"  J={J:2d}: R0 = {antistretch_radius(J):.3f} fm")

    # Check Souza potential
    print("\nSouza et al. potential V(R):")
    for R in [3.0, 4.0, 4.647, 5.0, 6.0]:
        print(f"  R={R:.1f} fm: V = {souza_potential(R):.2f} MeV")
        print(f"    (G=13, V0=241): V = {souza_potential(R, V0=SOUZA_V0_NEG):.2f} MeV")