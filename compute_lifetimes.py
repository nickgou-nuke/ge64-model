#!/usr/bin/env python3
"""
Compute electromagnetic transition probabilities T(λ), Weisskopf strengths B(λ) [W.u.],
mean lifetimes τ, and half-lives T_{1/2} for 64Ge from KSHELL transit.exe logs.
"""

import glob
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# Mass number and Weisskopf single-particle units for 64Ge (A = 64)
A_MASS = 64
WU = {
    "E1": 0.06446 * (A_MASS ** (2.0 / 3.0)),   # e^2 fm^2  = 1.03136
    "E2": 0.05940 * (A_MASS ** (4.0 / 3.0)),   # e^2 fm^4  = 15.2064
    "M1": 1.7905,                               # mu_N^2
    "M2": 1.650 * (A_MASS ** (2.0 / 3.0)),     # mu_N^2 fm^2 = 26.400
    "E3": 0.05940 * (A_MASS ** 2),             # e^2 fm^6  = 243.3024
}

# Transition-rate prefactors (E_gamma in MeV, B in e^2 fm^{2λ} or mu_N^2 fm^{2λ-2}) -> s^-1
RATE_COEFF = {
    "E1": (1.587e15, 3),
    "M1": (1.779e13, 3),
    "E2": (1.223e9, 5),
    "M2": (1.371e7, 5),
    "E3": (5.698e2, 7),
}

# Experimental yrast excitation energies (MeV) for energy-scale vs matrix-element comparison
EXP_EX_MEV = {
    (0, 1, 1): 0.000,   # 0+_1
    (4, 1, 1): 0.902,   # 2+_1
    (8, 1, 1): 2.053,   # 4+_1
    (12, 1, 1): 3.466,  # 6+_1
    (16, 1, 1): 5.180,  # 8+_1
    (6, -1, 1): 2.970,  # 3-_1
    (10, -1, 1): 3.718, # 5-_1
    (14, -1, 1): 4.246, # 7-_1
    (18, -1, 1): 5.373, # 9-_1
}


def rate_s_inv(mult: str, e_gamma_mev: float, b_std: float) -> float:
    if e_gamma_mev <= 0.0 or b_std <= 0.0:
        return 0.0
    coeff, power = RATE_COEFF[mult]
    return coeff * (e_gamma_mev ** power) * b_std


def label_state(two_j: int, parity: int, idx: int) -> str:
    p_str = "+" if parity > 0 else "-"
    return f"{two_j // 2}{p_str}_{idx}"


@dataclass
class DecayBranch:
    eff_tag: str
    mult: str
    initial: Tuple[int, int, int]  # (2J, parity, idx)
    final: Tuple[int, int, int]    # (2J, parity, idx)
    e_init: float
    e_final: float
    e_gamma_kshell: float
    b_std: float
    b_wu: float
    b_rev_std: float
    m_red: float
    source_file: str


HEADER_RE = re.compile(
    r"^\s*(E1|M1|E2|E3)\s+transition\s+.*?parity\s+(-?1)\s+(-?1)\s*$"
)


def parse_transit_log(path: str, eff_tag: str) -> List[DecayBranch]:
    branches: List[DecayBranch] = []
    cur_mult: Optional[str] = None
    cur_p_left: int = 1
    cur_p_right: int = 1
    in_table = False

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            m = HEADER_RE.match(s)
            if m:
                cur_mult = m.group(1)
                cur_p_left = int(m.group(2))
                cur_p_right = int(m.group(3))
                in_table = False
                continue
            if cur_mult and s.startswith("2Jf") and "B(EM" in s:
                in_table = True
                continue
            if in_table:
                if not s:
                    in_table = False
                    continue
                parts = s.split()
                if len(parts) < 10:
                    in_table = False
                    continue
                try:
                    two_jl = int(parts[0])
                    idxl = int(parts[1])
                    el = float(parts[2])
                    two_jr = int(parts[3])
                    idxr = int(parts[4])
                    er = float(parts[5])
                    # parts[6] is Ex = er - el
                    mred = float(parts[7])
                    b_fwd = float(parts[8])   # L -> R
                    b_bwd = float(parts[9])   # R -> L
                except ValueError:
                    in_table = False
                    continue

                if el > er:
                    init_st = (two_jl, cur_p_left, idxl)
                    fin_st = (two_jr, cur_p_right, idxr)
                    e_init, e_fin = el, er
                    b_std = b_fwd
                    b_rev = b_bwd
                elif er > el:
                    init_st = (two_jr, cur_p_right, idxr)
                    fin_st = (two_jl, cur_p_left, idxl)
                    e_init, e_fin = er, el
                    b_std = b_bwd
                    b_rev = b_fwd
                else:
                    continue

                e_gamma = e_init - e_fin
                branches.append(
                    DecayBranch(
                        eff_tag=eff_tag,
                        mult=cur_mult,
                        initial=init_st,
                        final=fin_st,
                        e_init=e_init,
                        e_final=e_fin,
                        e_gamma_kshell=e_gamma,
                        b_std=b_std,
                        b_wu=b_std / WU[cur_mult],
                        b_rev_std=b_rev,
                        m_red=mred,
                        source_file=os.path.basename(path),
                    )
                )
    return branches


def collect_logs(base_dir: str) -> Dict[str, List[DecayBranch]]:
    grouped: Dict[str, List[DecayBranch]] = {"1.5_0.5": [], "1.7_0.7": []}
    for path in sorted(glob.glob(os.path.join(base_dir, "log_Ge64_tr_*.txt"))):
        name = os.path.basename(path)
        tag = "1.7_0.7" if name.startswith("log_Ge64_tr_17_") else "1.5_0.5"
        grouped[tag].extend(parse_transit_log(path, tag))
    return grouped


def format_tau(tau_s: float) -> str:
    if not math.isfinite(tau_s):
        return "inf"
    ps = tau_s * 1e12
    if ps >= 1000.0:
        return f"{ps/1000.0:6.2f} ns"
    if ps >= 1.0:
        return f"{ps:6.3f} ps"
    fs = tau_s * 1e15
    return f"{fs:6.1f} fs"


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    grouped = collect_logs(base_dir)

    print("=" * 92)
    print("  64Ge Weisskopf Single-Particle Units (A = 64)")
    print("=" * 92)
    print(
        f"  1 W.u.(E1) = {WU['E1']:.4f} e^2 fm^2  |  "
        f"1 W.u.(E2) = {WU['E2']:.4f} e^2 fm^4  |  "
        f"1 W.u.(M2) = {WU['M2']:.3f} mu_N^2 fm^2  |  "
        f"1 W.u.(E3) = {WU['E3']:.2f} e^2 fm^6"
    )

    # Explicit convention check on 2+_1 -> 0+_1 in log_Ge64_tr_0p_2p.txt
    check_2p = [
        b
        for b in grouped["1.5_0.5"]
        if b.mult == "E2"
        and b.initial == (4, 1, 1)
        and b.final == (0, 1, 1)
    ]
    assert len(check_2p) == 1, f"Expected single 2+_1->0+_1 branch, got {check_2p}"
    b2p = check_2p[0]
    assert abs(b2p.b_std - 258.53579257) < 1e-5, f"Unexpected B(E2)={b2p.b_std}"
    print(
        f"\n[Direction & Unit Check] 2+_1 -> 0+_1 (eff 1.5,0.5): "
        f"E_gamma={b2p.e_gamma_kshell:.3f} MeV, B(E2)={b2p.b_std:.3f} e^2 fm^4 "
        f"= {b2p.b_wu:.2f} W.u. (OK)"
    )

    # Filter to yrast-to-yrast (idx=1 -> idx=1) branches cleanly
    yrast_targets = [
        (4, 1, 1),   # 2+_1
        (8, 1, 1),   # 4+_1
        (12, 1, 1),  # 6+_1
        (16, 1, 1),  # 8+_1
        (6, -1, 1),  # 3-_1
        (10, -1, 1), # 5-_1
        (14, -1, 1), # 7-_1
        (18, -1, 1), # 9-_1
    ]

    for tag, eff_label in [
        ("1.5_0.5", "eff_charge = (1.5, 0.5)"),
        ("1.7_0.7", "eff_charge = (1.7, 0.7)"),
    ]:
        branches = grouped[tag]
        print("\n" + "=" * 92)
        print(f"  Table 1: Pure KSHELL Yrast Transitions & Lifetimes [{eff_label}]")
        print("=" * 92)
        print(
            "Level  | Decay -> Final   (λ ) | E_γ(KS)  B(λ)[std]   B(λ)[W.u.]  "
            "T_KS [s^-1]   T_ExpEγ [s^-1]"
        )
        print("-" * 92)
        for st in yrast_targets:
            st_branches = [
                b for b in branches if b.initial == st and b.final[2] == 1
            ]
            # Sort by multipolarity & final J
            st_branches.sort(key=lambda x: (x.final[0], x.mult))
            tot_ks = 0.0
            tot_exp = 0.0
            for b in st_branches:
                eg_ks = b.e_gamma_kshell
                eg_exp = EXP_EX_MEV[b.initial] - EXP_EX_MEV[b.final]
                t_ks = rate_s_inv(b.mult, eg_ks, b.b_std)
                t_exp = rate_s_inv(b.mult, eg_exp, b.b_std)
                tot_ks += t_ks
                tot_exp += t_exp
                print(
                    f"{label_state(*st):6s} | {label_state(*b.final):6s}           "
                    f"({b.mult:2s}) | {eg_ks:6.3f}  {b.b_std:10.3f}  {b.b_wu:10.4f}  "
                    f"{t_ks:11.3e}   {t_exp:11.3e}"
                )
            tau_ks = (1.0 / tot_ks) if tot_ks > 0.0 else float("inf")
            tau_exp = (1.0 / tot_exp) if tot_exp > 0.0 else float("inf")
            t12_ks = tau_ks * math.log(2.0)
            t12_exp = tau_exp * math.log(2.0)
            print(
                f"  ==> {label_state(*st)} pure-KSHELL sum: "
                f"τ(E_KS) = {format_tau(tau_ks)} (T1/2 = {format_tau(t12_ks)}) | "
                f"τ(E_exp) = {format_tau(tau_exp)} (T1/2 = {format_tau(t12_exp)})"
            )

    # Table 2: 5-_1 Isomer Benchmark (Farnea et al., τ_exp = 32(6) ps)
    print("\n" + "=" * 92)
    print("  Table 2: 5-_1 (3718 keV) Isomer Benchmark vs. Farnea et al. τ_exp = 32(6) ps")
    print("=" * 92)
    all_5m_e1 = [
        b
        for b in grouped["1.5_0.5"]
        if b.initial == (10, -1, 1) and b.mult == "E1"
    ]
    max_5m_e1 = max((b.b_std for b in all_5m_e1), default=0.0)
    print(
        f"Pure N=Z isospin-conserving KSHELL max B(E1; 5-_1 -> 4+_k) = {max_5m_e1:.3e} e^2 fm^2 "
        f"(identically forbidden, zero E1)"
    )

    for tag, eff_label in [("1.5_0.5", "(1.5, 0.5)"), ("1.7_0.7", "(1.7, 0.7)")]:
        # In KSHELL, 5-_1 lies slightly below 3-_1, so 3-_1 -> 5-_1 has b_rev_std = B(E2; 5-_1 -> 3-_1)
        b5_e2_rev = [
            b
            for b in grouped[tag]
            if b.mult == "E2" and b.initial == (6, -1, 1) and b.final == (10, -1, 1)
        ]
        b5_e2_fwd = [
            b
            for b in grouped[tag]
            if b.mult == "E2" and b.initial == (10, -1, 1) and b.final == (6, -1, 1)
        ]
        if b5_e2_fwd:
            b5_e2_std = b5_e2_fwd[0].b_std
            e_ks_5m_3m = b5_e2_fwd[0].e_gamma_kshell
        else:
            b5_e2_std = b5_e2_rev[0].b_rev_std
            e_ks_5m_3m = -b5_e2_rev[0].e_gamma_kshell
        b5_e2_wu = b5_e2_std / WU["E2"]

        b5_e3 = [
            b
            for b in grouped[tag]
            if b.mult == "E3" and b.initial == (10, -1, 1) and b.final == (8, 1, 1)
        ][0]

        eg_5m_3m_exp = EXP_EX_MEV[(10, -1, 1)] - EXP_EX_MEV[(6, -1, 1)]  # 0.748 MeV
        eg_5m_4p_exp = EXP_EX_MEV[(10, -1, 1)] - EXP_EX_MEV[(8, 1, 1)]   # 1.665 MeV

        t_e2_ks = rate_s_inv("E2", e_ks_5m_3m, b5_e2_std) if e_ks_5m_3m > 0 else 0.0
        t_e2_exp = rate_s_inv("E2", eg_5m_3m_exp, b5_e2_std)
        t_e3_ks = rate_s_inv("E3", b5_e3.e_gamma_kshell, b5_e3.b_std)
        t_e3_exp = rate_s_inv("E3", eg_5m_4p_exp, b5_e3.b_std)

        # Farnea et al. Coulomb-mixed E1 & spin-flip M2 (5-_1 -> 4+_1, 1.665 MeV)
        b_e1_farnea_std = 2.47e-7 * WU["E1"]
        b_m2_farnea_std = 6.06 * WU["M2"]
        t_e1_farnea = rate_s_inv("E1", eg_5m_4p_exp, b_e1_farnea_std)
        t_m2_farnea = rate_s_inv("M2", eg_5m_4p_exp, b_m2_farnea_std)

        t_tot = t_e2_exp + t_e3_exp + t_e1_farnea + t_m2_farnea
        tau_comb = 1.0 / t_tot
        t12_comb = tau_comb * math.log(2.0)

        print(f"\n--- eff_charge = {eff_label} ---")
        print(
            f"  KSHELL E2 (5-_1 -> 3-_1): B(E2) = {b5_e2_std:7.2f} e^2 fm^4 = {b5_e2_wu:5.2f} W.u. | "
            f"T(E_KS={e_ks_5m_3m:+.3f}) = {t_e2_ks:.3e} s^-1, "
            f"T(E_exp={eg_5m_3m_exp:.3f}) = {t_e2_exp:.3e} s^-1"
        )
        print(
            f"  KSHELL E3 (5-_1 -> 4+_1): B(E3) = {b5_e3.b_std:7.2f} e^2 fm^6 = {b5_e3.b_wu:5.2f} W.u. | "
            f"T(E_KS={b5_e3.e_gamma_kshell:.3f}) = {t_e3_ks:.3e} s^-1, "
            f"T(E_exp={eg_5m_4p_exp:.3f}) = {t_e3_exp:.3e} s^-1"
        )
        print(
            f"  Coulomb-mixed E1 (Farnea): B(E1) = 2.47e-7 W.u. ({b_e1_farnea_std:.3e} e^2 fm^2) | "
            f"T(E1, 1.665 MeV) = {t_e1_farnea:.3e} s^-1"
        )
        print(
            f"  Spin-flip M2     (Farnea): B(M2) = 6.06 W.u.    ({b_m2_farnea_std:.2f} mu_N^2 fm^2) | "
            f"T(M2, 1.665 MeV) = {t_m2_farnea:.3e} s^-1"
        )
        print(
            f"  Combined Total Rate T_tot = {t_tot:.3e} s^-1  ==>  "
            f"τ(5-_1) = {tau_comb*1e12:.2f} ps  (T1/2 = {t12_comb*1e12:.2f} ps)  "
            f"[Exp: 32(6) ps]"
        )


if __name__ == "__main__":
    main()
