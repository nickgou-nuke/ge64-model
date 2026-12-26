#!/usr/bin/env python3
"""Parameter scan for coupling constants to match yrast spectrum."""
import sys, json
import numpy as np
from scipy.optimize import root_scalar

# Load params from config
_params = json.load(open('vmi_params.json'))
J0 = _params['J0']
C_VMI = _params['C_VMI']
KAPPA_QQ = _params['KAPPA_QQ']
KAPPA_OO = _params['KAPPA_OO']
OCTUPOLE_PHONON_MEV = _params['OCTUPOLE_PHONON_MEV']

def vmi_core_energy(J_c, J0=J0, C_VMI=C_VMI):
    if J_c == 0:
        return 0.0, 0.0
    f = lambda J: 2.0 * C_VMI * J**3 - 2.0 * C_VMI * J0 * J**2 - J_c * (J_c + 1.0)
    res = root_scalar(f, bracket=[J0, 100.0], method='brentq')
    J_eff = res.root
    E_c = (J_c * (J_c + 1.0)) / (2.0 * J_eff) + 0.5 * C_VMI * (J_eff - J0)**2
    return E_c, J_eff

def build_coupled_yrast(val_levels, KAPPA_QQ, KAPPA_OO, use_6j=False):
    core_states = [(0, "+", 0.0), (2, "+", vmi_core_energy(2)[0]), (4, "+", vmi_core_energy(4)[0]), (3, "-", OCTUPOLE_PHONON_MEV)]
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
                if not parity_ok:
                    continue
                if not (abs(J_c - J_v) <= J_tot <= (J_c + J_v)):
                    continue
                basis.append((J_c, J_v, E_c + E_v))
        if not basis:
            continue
        dim = len(basis)
        H = np.zeros((dim, dim))
        for a, (Jc1, Jv1, E1) in enumerate(basis):
            H[a, a] = E1 * 1000.0
            for b in range(a + 1, dim):
                Jc2, Jv2, _ = basis[b]
                if abs(Jc1 - Jc2) <= 2 and abs(Jv1 - Jv2) <= 2:
                    # Simple geometric scaling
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
        (0, "+", 0.000),
        (2, "+", 1.120),
        (4, "+", 2.380),
        (6, "+", 3.810),
        (3, "-", 3.050),
        (5, "-", 3.820),
        (7, "-", 4.390),
        (9, "-", 5.480),
    ]

target = {2:'+902', 3:'-2970', 4:'+2053', 5:'-3718', 6:'+3466', 7:'-4246', 8:'+5180', 9:'-5373'}

def run_scan(KAPPA_QQ_list, KAPPA_OO_list, OCTUPOLE_list):
    val_levels = sample_kshell_val()
    print("QQ=... OO=... oct=... -> results")
    for KAPPA_QQ in KAPPA_QQ_list:
        for KAPPA_OO in KAPPA_OO_list:
            for oct in OCTUPOLE_list:
                _params['KAPPA_QQ'] = KAPPA_QQ
                _params['KAPPA_OO'] = KAPPA_OO
                _params['OCTUPOLE_PHONON_MEV'] = oct
                # Re-import needed since functions read globals at call time... use globals
                globals()['KAPPA_QQ'] = KAPPA_QQ
                globals()['KAPPA_OO'] = KAPPA_OO
                globals()['OCTUPOLE_PHONON_MEV'] = oct
                coupled = build_coupled_yrast(val_levels, KAPPA_QQ, KAPPA_OO)
                # Extract target states
                line = []
                for J, p in [(2,'+'),(3,'-'),(4,'+'),(5,'-'),(6,'+'),(7,'-'),(8,'+'),(9,'-')]:
                    key = f"{J}{p}"
                    if key in coupled:
                        line.append(f"{key}={coupled[key]}")
                print(f"QQ={KAPPA_QQ} OO={KAPPA_OO} oct={oct} | " + " ".join(line))

if __name__ == '__main__':
    # Test 1: KAPPA_OO=0, various oct
    run_scan([-0.06], [0.0, -0.15], [4.92, 4.0, 3.5])
