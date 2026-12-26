#!/usr/bin/env python3
"""
Extracts pi(1g9/2) and nu(1g9/2) single-particle occupation numbers vs. spin J
from KSHELL summary output files for 64Ge (56Ni core + fp + g9/2).
"""

import glob
import os
import re
import sys

# Orbit mapping matching Ge64_Ni56core_fpg92.snt (indices 4 and 8 are 1g9/2)
ORBIT_LABELS = {
    1: "pi_2p3/2", 2: "pi_1f5/2", 3: "pi_2p1/2", 4: "pi_1g9/2",
    5: "nu_2p3/2", 6: "nu_1f5/2", 7: "nu_2p1/2", 8: "nu_1g9/2",
}

def parse_kshell_summary(filepath):
    """Parses state energies, J^pi, and single-particle occupation numbers."""
    states = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # Pattern 1: Standard KSHELL summary table header:
    #   N    J   prty  N_eigen   E(MeV)    Ex(MeV)   log10(dim) ...
    state_re = re.compile(
        r"^\s*(\d+)\s+(\d+(?:\.\d+)?)\s+([+-])\s+\d+\s+([-\d.]+)\s+([-\d.]+)"
    )
    # Pattern 2: KSHELL occupation block lines (orbit index -> occupation or tabular)
    occ_block_re = re.compile(r"occupation\s+numbers", re.IGNORECASE)

    i = 0
    while i < len(lines):
        m = state_re.match(lines[i])
        if m:
            idx = int(m.group(1))
            j_val = float(m.group(2))
            parity = m.group(3)
            e_abs = float(m.group(4))
            e_ex = float(m.group(5))
            states.append({
                "idx": idx,
                "J": int(j_val) if j_val.is_integer() else j_val,
                "parity": parity,
                "E_abs": e_abs,
                "Ex_keV": round(e_ex * 1000.0, 1),
                "occ": {},
            })
        elif occ_block_re.search(lines[i]):
            # Parse subsequent lines containing orbit occupations
            j = i + 1
            current_state_idx = 0
            while j < len(lines) and lines[j].strip():
                nums = re.findall(r"[-+]?\d*\.\d+|\d+", lines[j])
                # Format A: "state_idx  occ_1  occ_2 ... occ_8"
                if len(nums) >= 9 and current_state_idx < len(states):
                    s_id = int(float(nums[0]))
                    for st in states:
                        if st["idx"] == s_id:
                            for orb_i in range(1, 9):
                                st["occ"][ORBIT_LABELS[orb_i]] = float(nums[orb_i])
                            break
                # Format B: "orb_idx  n  l  2j  tz  <n>"
                elif len(nums) == 6 and int(float(nums[0])) in ORBIT_LABELS:
                    orb_i = int(float(nums[0]))
                    if current_state_idx < len(states):
                        states[current_state_idx]["occ"][ORBIT_LABELS[orb_i]] = float(nums[5])
                        if orb_i == 8:
                            current_state_idx += 1
                j += 1
            i = j
            continue
        i += 1

    return states


def main():
    search_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/goutev/ge64-model"
    summary_files = sorted(glob.glob(os.path.join(search_dir, "*summary*.txt")))

    if not summary_files:
        print(f"No KSHELL summary_*.txt files found in {search_dir}.")
        print("Tip: Run ./kshell_ui.py with 'Is occupation number calculated? -> yes'")
        sys.exit(1)

    all_states = []
    for sf in summary_files:
        all_states.extend(parse_kshell_summary(sf))

    # Sort by excitation energy
    all_states.sort(key=lambda s: s["Ex_keV"])

    print(f"{'J^pi':<6} {'Ex (keV)':>10} {'n(pi g9/2)':>12} {'n(nu g9/2)':>12} {'Total g9/2':>12} {'Cluster Regime'}")
    print("-" * 76)

    for st in all_states:
        j_str = f"{st['J']}{st['parity']}"
        pi_g = st["occ"].get("pi_1g9/2", 0.0)
        nu_g = st["occ"].get("nu_1g9/2", 0.0)
        tot_g = pi_g + nu_g

        # Diagnostic flag for alpha-cluster vs broken-pair regime
        if st["parity"] == "+" and tot_g < 0.6:
            regime = "fp Quartet / alpha-cluster"
        elif st["parity"] == "-" and 0.8 <= tot_g <= 1.4:
            regime = "1p-1h Octupole (collective)"
        elif tot_g >= 1.8:
            regime = "Aligned (g9/2)^2 pair-breaking"
        else:
            regime = "Mixed transitional"

        print(f"{j_str:<6} {st['Ex_keV']:>10.1f} {pi_g:>12.3f} {nu_g:>12.3f} {tot_g:>12.3f}   {regime}")


if __name__ == "__main__":
    main()
