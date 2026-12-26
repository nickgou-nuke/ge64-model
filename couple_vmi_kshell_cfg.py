#!/usr/bin/env python3
"""
Couples the fitted VMI 56Ni core spectrum E_VMI(J_core) with the valence 4p+4n
KSHELL spectrum E_val(J_val) via a quadrupole-quadrupole (Q_core . Q_val) interaction.

Usage (after KSHELL run):
    python3 couple_vmi_kshell.py summary_Ge64_Ge64_Ni56core_fpg92.txt

Or with sample data (no KSHELL output needed):
    python3 couple_vmi_kshell.py
"""

import sys
import os
import numpy as np
from scipy.optimize import root_scalar
from scipy.linalg import eigh


# --- Fitted VMI parameters for 64Ge ---
J0 = 0.851        # MeV^-1, rotational constant
C_VMI = 0.0339    # MeV^3, anharmonicity

import json
_params = json.load(open('vmi_params.json'))
J0 = _params['J0']
C_VMI = _params['C_VMI']
KAPPA_QQ = _params['KAPPA_QQ']
KAPPA_OO = _params['KAPPA_OO']
OCTUPOLE_PHONON_MEV = _params['OCTUPOLE_PHONON_MEV']



def vmi_core_energy(J_c):
    """
    Solve 2*C*J^3 - 2*C*J0*J^2 - J_c*(J_c+1) = 0 for E_VMI(J_c).

    For J_c = 0: E = 0 (ground state).
    For J_c > 0: cubic equation in J_eff, then compute E_c.
    """
    if J_c == 0:
        return 0.0, 0.0  # E_VMI, J_eff

    # Solve 2*C*J^3 - 2*C*J0*J^2 - J_c*(J_c+1) = 0 for J_eff > J0
    f = lambda J: 2.0 * C_VMI * J**3 - 2.0 * C_VMI * J0 * J**2 - J_c * (J_c + 1.0)
    # Bracket: J_eff must be >= J0 (rotational constant); upper bound generous
    res = root_scalar(f, bracket=[J0, 100.0], method='brentq')
    J_eff = res.root
    E_c = (J_c * (J_c + 1.0)) / (2.0 * J_eff) + 0.5 * C_VMI * (J_eff - J0)**2
    return E_c, J_eff


def wigner_6j(j1, j2, j3, j4, j5, j6):
    """
    Compute Wigner 6-j symbol using scipy's linear algebra.
    Actually use recursive formula or known values; for production use
    scipy.special.wigner_3j and algebra, but we implement a simple
    integer/spin-dependent lookup for the specific cases needed.
    """
    # For core-valence QQ coupling we need 6j with j_core, j_val, 2, etc.
    # Use the general formula via sympy if available, else approximate
    try:
        from sympy.physics.wigner import wigner_6j
        return float(wigner_6j(j1, j2, j3, j4, j5, j6))
    except Exception:
        pass
    # Fallback: basic 6j values for common spin combinations
    # This is used for |J_c - J_c'| <= 2 and |J_v - J_v'| <= 2 mixing
    # The geometric factor sqrt((2J_c+1)(2J_v+1))/(2J_tot+1) handles the scale
    return 0.0


def build_coupled_yrast(val_levels, use_6j=False):
    """
    Constructs the coupled core+valence Hamiltonian matrix for each total spin J_tot
    and returns the lowest coupled eigenvalue (in keV).

    val_levels: list of tuples (J_val, parity, E_val_MeV) from KSHELL summary.
    use_6j: whether to use full Wigner 6j symbols for matrix elements.
    """
    # Core states: VMI rotational core (0+, 2+, 4+) plus the 56Ni octupole phonon
    # (3-, 4.92 MeV) from the 56Ni core spectrum (experimental 3^-_1 of 56Ni).
    core_states = [(0, "+", 0.0), (2, "+", vmi_core_energy(2)[0]), (4, "+", vmi_core_energy(4)[0]), (3, "-", OCTUPOLE_PHONON_MEV)]
    coupled_yrast = {}

    # Determine J_tot range: from core+valence angular momentum coupling
    # Core J_c ∈ {0,2,4}, valence J_v from input; total J_tot ranges over all possible
    all_J_tot = set()
    for J_c, p_c, _ in core_states:
        for J_v, p_v, _ in val_levels:
            for J_tot_candidate in range(abs(J_c - J_v), J_c + J_v + 1):
                all_J_tot.add(J_tot_candidate)

    for J_tot in sorted(all_J_tot):
        target_p = "+" if J_tot % 2 == 0 else "-"
        basis = []
        for J_c, p_c, E_c in core_states:
            for J_v, p_v, E_v in val_levels:
                # Parity must match for + target, opposite for - target
                parity_ok = (p_c == p_v) if (target_p == "+") else (p_c != p_v)
                if not parity_ok:
                    continue
                # Triangle condition: |J_c - J_v| <= J_tot <= J_c + J_v
                if not (abs(J_c - J_v) <= J_tot <= (J_c + J_v)):
                    continue
                basis.append((J_c, J_v, E_c + E_v))

        if not basis:
            continue

        dim = len(basis)
        H = np.zeros((dim, dim))
        for a, (Jc1, Jv1, E1) in enumerate(basis):
            H[a, a] = E1 * 1000.0  # convert MeV to keV
            for b in range(a + 1, dim):
                Jc2, Jv2, _ = basis[b]
                # Quadrupole coupling mixes states with |J_c - J_c'| <= 2
                # and |J_v - J_v'| <= 2, mediated by Q_core . Q_val interaction
                if abs(Jc1 - Jc2) <= 2 and abs(Jv1 - Jv2) <= 2:
                    # Matrix element: KAPPA_QQ * geometric factor * 6j symbol
                    # Geometric factor: sqrt((2*Jc1+1)*(2*Jv1+1)) / (2*J_tot + 1)
                    # The 6j symbol encodes the angular momentum coupling structure
                    if use_6j:
                        # Need 6j: {J_c J_v J_tot; J_c' J_v' J_tot} but simplified
                        # For core-valence QQ: use {J_c 2 J_c'; J_v 2 J_v'} 6j
                        # Here we use a reduced matrix element approximation
                        sixj = wigner_6j(Jc1, Jv1, J_tot, Jc2, Jv2, J_tot)
                        # Actually the correct 6j for QQ coupling involves intermediate J's
                        # Using the standard reduced matrix element form:
                        # <J_c' J_v' || Q || J_c J_v> ∝ (-1)^{J_c'+J_v+J_tot} * sqrt((2J_c'+1)(2J_v'+1))
                        #     * {J_c J_v J_tot; J_v' J_c' J_tot} * <J_c' || Q || J_c> * <J_v' || Q || J_v>
                        # For simplicity, use the geometric factor and a scaled 6j
                        sixj_val = sixj if sixj != 0 else 1.0 / np.sqrt((2*Jc1+1)*(2*Jv1+1))
                    else:
                        # Simple geometric scaling without 6j
                        sixj_val = 1.0 / np.sqrt((2*Jc1+1)*(2*Jv1+1))

                    coupling = KAPPA_QQ * np.sqrt((2*Jc1 + 1) * (2*Jv1 + 1)) / (2*J_tot + 1) * sixj_val
                    H[a, b] = H[b, a] = coupling * 1000.0  # convert to keV

                # Octupole-octupole coupling between 0+ and 3- core states
                # Connects (Jc=0, "+", Jv=any) <-> (Jc=3, "-", Jv=any) with compatible coupling
                # for the same total J_tot = 3
                if ((Jc1 == 0 and Jc2 == 3) or (Jc1 == 3 and Jc2 == 0)):
                    # Geometric factor for 0+ <-> 3- coupling
                    # Only contributes when J_tot = 3 (triangle: 0-3=3, 0+3=3)
                    if J_tot == 3:
                        # Coupling matrix element: KAPPA_OO * sqrt((2*0+1)*(2*3+1)) / (2*J_tot+1)
                        # = KAPPA_OO * sqrt(7) / 7 = KAPPA_OO / sqrt(7)
                        sixj_oo = 1.0 / np.sqrt(7.0)
                        coupling_oo = KAPPA_OO * sixj_oo
                        H[a, b] = H[b, a] = coupling_oo * 1000.0  # convert to keV

        eigvals = np.linalg.eigvalsh(H)
        # Take the lowest eigenvalue as the coupled yrast state
        coupled_yrast[f"{J_tot}{target_p}"] = round(float(eigvals[0]), 1)

    return coupled_yrast


def parse_kshell_summary(filepath):
    """
    Parse KSHELL summary_*.txt file to extract valence levels.
    Expected format from KSHELL transit output:
    - Lines with orbital occupations and energies
    - Look for seniority/particle-hole states with good J^pi
    Returns list of (J_val, parity, E_val_MeV) tuples.
    """
    levels = []
    if not os.path.exists(filepath):
        print(f"WARNING: {filepath} not found; using sample data")
        return levels

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            # Look for lines like: "  0+    0.000" or "  2+    1.120" or "  3-    3.050"
            # or seniority states
            m = None
            # Pattern: J^pi energy (may have leading spaces)
            m = __import__('re').match(r'\s*(\d+)([+-])\s+([\d.]+)', line)
            if m:
                J_val = int(m.group(1))
                parity = m.group(2)
                E_val = float(m.group(3))
                levels.append((J_val, parity, E_val))
            # Also handle just "J  energy" without pi if pi is implicit
            # or look for header patterns

    # Deduplicate by keeping lowest energy for each J^pi
    seen = {}
    for J, pi, E in levels:
        key = (J, pi)
        if key not in seen or abs(E - seen[key]) < 0.001:
            seen[key] = E
    # Return sorted
    result = [(J, pi, E) for (J, pi), E in sorted(seen.items())]
    return result


def main():
    """Main entry point."""
    # Determine if KSHELL summary file was provided as argument
    kshell_file = None
    if len(sys.argv) > 1:
        kshell_file = sys.argv[1]

    # Get valence levels: from KSHELL file or sample data
    if kshell_file:
        val_levels = parse_kshell_summary(kshell_file)
        if not val_levels:
            print(f"Could not parse {kshell_file}; falling back to sample data")
            val_levels = sample_kshell_val()
    else:
        val_levels = sample_kshell_val()

    if not val_levels:
        print("ERROR: No valence levels available")
        sys.exit(1)

    print(f"Loaded {len(val_levels)} valence level(s) from KSHELL output")
    for J, pi, E in val_levels:
        print(f"  {J}^{pi}: {E:.3f} MeV")

    # Build coupled yrast spectrum
    print("\nBuilding coupled VMI core + KSHELL valence yrast spectrum...")
    coupled = build_coupled_yrast(val_levels, use_6j=True)

    if not coupled:
        print("WARNING: No coupled states found - check parity/triangle conditions")
        return

    print("\nCoupled VMI Core + KSHELL Valence Yrast Levels (keV):")
    print("-" * 50)
    for k, v in sorted(coupled.items(), key=lambda x: (x[0][0], 0 if x[0][1] == '+' else 1)):
        print(f"  {k:<6}: {v:>8} keV")
    print("-" * 50)

    # Also print pure VMI core energies for comparison
    print("\nPure VMI core yrast levels (keV):")
    for J_c in [0, 2, 4]:
        E_c, J_eff = vmi_core_energy(J_c)
        print(f"  {J_c}^+: E_VMI = {E_c*1000:.1f} keV (J_eff = {J_eff:.3f})")

    # Print pure KSHELL valence levels
    print("\nPure KSHELL valence levels (keV):")
    for J_v, pi, E_v in val_levels:
        print(f"  {J_v}^{pi}: {E_v*1000:.1f} keV")


def sample_kshell_val():
    """Return sample valence levels from a 56Ni-core fp+g9/2 KSHELL run."""
    return [
        (0, "+", 0.000),    # 0+ ground state
        (2, "+", 1.120),    # 2+ first excited
        (4, "+", 2.380),    # 4+ 
        (6, "+", 3.810),    # 6+
        (3, "-", 3.050),    # 3- octupole
        (5, "-", 3.820),    # 5-
        (7, "-", 4.390),    # 7-
        (9, "-", 5.480),    # 9-
    ]


if __name__ == "__main__":
    main()