#!/usr/bin/env python3
"""Scan KAPPA_QQ to fix 6+/8+ being too low."""
import sys, json
import numpy as np
from scipy.optimize import root_scalar

_params = json.load(open('vmi_params.json'))
J0 = _params['J0']
C_VMI = _params['C_VMI']

def vmi_core_energy(J_c, J0=J0, C_VMI=C_VMI):
    if J_c == 0: return 0.0, 0.0
    f = lambda J: 2.0 * C_VMI * J**3 - 2.0 * C_VMI * J0 * J**2 - J_c * (J_c + 1.0)
    res = root_scalar(f, bracket=[J0, 100.0], method='brentq')
    J_eff = res.root
    E_c = (J_c * (J_c + 1.0)) / (2.0 * J_eff) + 0.5 * C_VMI * (J_eff - J0)**2
    return E_c, J_eff

def build_coupled_yrast(val_levels, KAPPA_QQ, KAPPA_OO, OCTUPOLE):
    core_states = [(0, "+", 0.0), (2, "+", vmi_core_energy(2)[0]), (4, "+", vmi_core_energy(4)[0]), (3, "-", OCTUPOLE)]
    coupled_yrast = {}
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
                parity_ok = (p_c == p_v) if (target_p == "+") else (p_c != p_v)
                if not parity_ok: continue
                if not (abs(J_c - J_v) <= J_tot <= (J_c + J_v)): continue
                basis.append((J_c, J_v, E_c + E_v))
        if not basis: continue
        dim = len(basis)
        H = np.zeros((dim, dim))
        for a, (Jc1, Jv1, E1) in enumerate(basis):
            H[a, a] = E1 * 1000.0
            for b in range(a + 1, dim):
                Jc2, Jv2, _ = basis[b]
                if abs(Jc1 - Jc2) <= 2 and abs(Jv1 - Jv2) <= 2:
                    sixj_val = 1.0 / np.sqrt((2*Jc1+1)*(2*Jv1+1))
                    coupling = KAPPA_QQ * np.sqrt((2*Jc1 + 1) * (2*Jv1 + 1)) / (2*J_tot + 1) * sixj_val
                    H[a, b] = H[b, a] = coupling * 1000.0
                if ((Jc1 == 0 and Jc2 == 3) or (Jc1 == 3 and Jc2 == 0)):
                    if J_tot == 3:
                        sixj_oo = 1.0 / np.sqrt(7.0)
                        coupling_oo = KAPPA_OO * sixj_oo
                        H[a, b] = H[b, a] = coupling_oo * 1000.0
        eigvals = np.linalg.eigvalsh(H)
        coupled_yrast[f"{J_tot}{target_p}"] = round(float(eigvals[0]), 1)
    return coupled_yrast

def sample_kshell_val():
    return [
        (0, "+", 0.000), (2, "+", 1.120), (4, "+", 2.380), (6, "+", 3.810),
        (3, "-", 3.050), (5, "-", 3.820), (7, "-", 4.390), (9, "-", 5.480),
    ]

val_levels = sample_kshell_val()
KAPPA_OO = -0.15
OCTUPOLE = 3.5

print("KAPPA_QQ -> 6+, 8+, 5-, 7-, 3-")
for KAPPA_QQ in [-0.12, -0.09, -0.06, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02]:
    coupled = build_coupled_yrast(val_levels, KAPPA_QQ, KAPPA_OO, OCTUPOLE)
    line = f"QQ={KAPPA_QQ} | "
    for J,p in [(2,'+'),(3,'-'),(4,'+'),(5,'-'),(6,'+'),(7,'-'),(8,'+'),(9,'-')]:
        key = f"{J}{p}"
        if key in coupled:
            line += f"{key}={coupled[key]} "
    print(line)