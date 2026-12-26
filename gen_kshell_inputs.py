#!/usr/bin/env python3
"""Generate KSHELL input files for J-projected Ge64 states."""

states = [
    # (spin_2J, parity, n_states, suffix, ptn_suffix)
    # ptn_suffix: 'p' for positive parity, 'n' for negative parity
    (0,  "+", 4, "0p", "p"),
    (4,  "+", 4, "2p", "p"),
    (8,  "+", 4, "4p", "p"),
    (12, "+", 2, "6p", "p"),
    (16, "+", 2, "8p", "p"),
    (6,  "-", 3, "3m", "n"),
    (10, "-", 3, "5m", "n"),
    (14, "-", 2, "7m", "n"),
    (18, "-", 2, "9m", "n"),
]

params = {
    "beta_cm": 0.0,
    "eff_charge": (1.5, 0.5),
    "gl": (1.0, 0.0),
    "gs": (3.910, -2.678),
    "hw_type": 1,
    "max_lanc_vec": 200,
    "maxiter": 300,
    "mode_lv_hdd": 0,
    "n_block": 0,
    "n_restart_vec": 15,
    "fn_int": "Ge64_Ni56core_fpg92.snt",
}

sh_lines = ["#!/bin/sh", "# export OMP_STACKSIZE=1g",
            "export GFORTRAN_UNBUFFERED_PRECONNECTED=y",
            "# ulimit -s unlimited",
            "",
            "# ---------- Ge64 KSHELL J-projected states ----------"]

transit_lines = []

# J-projected state calculations
for spin, parity, n_states, suffix, ptn_suffix in states:
    ptn_file = f"Ge64_Ge64_Ni56core_fpg92_{ptn_suffix}.ptn"
    wav_file = f"Ge64_{suffix}.wav"
    input_file = f"Ge64_{suffix}.input"
    log_file = f"log_Ge64_{suffix}.txt"

    sh_lines.append(f'echo "start running {log_file} ..."')
    sh_lines.append(f"cat > {input_file} <<EOF")
    sh_lines.append("&input")
    sh_lines.append(f"  beta_cm = {params['beta_cm']}")
    ep, en = params["eff_charge"]
    sh_lines.append(f"  eff_charge = {ep}, {en}, ")
    sh_lines.append(f"  fn_int = \"{params['fn_int']}\"")
    sh_lines.append(f"  fn_ptn = \"{ptn_file}\"")
    sh_lines.append(f"  fn_save_wave = \"{wav_file}\"")
    glp, gln = params["gl"]
    sh_lines.append(f"  gl = {glp}, {gln}, ")
    gsp, gsn = params["gs"]
    sh_lines.append(f"  gs = {gsp}, {gsn}, ")
    sh_lines.append(f"  hw_type = {params['hw_type']}")
    sh_lines.append("  is_double_j = .true.")
    sh_lines.append(f"  max_lanc_vec = {params['max_lanc_vec']}")
    sh_lines.append(f"  maxiter = {params['maxiter']}")
    sh_lines.append(f"  mode_lv_hdd = {params['mode_lv_hdd']}")
    sh_lines.append(f"  mtot = {spin}")
    sh_lines.append(f"  n_block = {params['n_block']}")
    sh_lines.append(f"  n_eigen = {n_states}")
    sh_lines.append(f"  n_restart_vec = {params['n_restart_vec']}")
    sh_lines.append("&end")
    sh_lines.append("EOF")
    sh_lines.append(f"nice ./kshell.exe {input_file} > {log_file} 2>&1")
    sh_lines.append("")
    sh_lines.append(f"rm -f tmp_snapshot_{ptn_file}_{spin}_* tmp_lv_{ptn_file}_{spin}_* {input_file}")
    sh_lines.append("")

# E2 transitions within same parity (0+ -> 2+, 2+ -> 4+, etc.)
pairs_same_parity = [
    ("0p", "2p"), ("2p", "4p"), ("4p", "6p"), ("6p", "8p"),
    ("3m", "5m"), ("5m", "7m"), ("7m", "9m"),
]

for s1, s2 in pairs_same_parity:
    wav1 = f"Ge64_{s1}.wav"
    wav2 = f"Ge64_{s2}.wav"
    input_file = f"Ge64_tr_{s1}_{s2}.input"
    log_file = f"log_Ge64_tr_{s1}_{s2}.txt"
    
    # Determine partition files from suffix parity
    ptn_l = f"Ge64_Ge64_Ni56core_fpg92_{'p' if s1[-1] == 'p' else 'n'}.ptn"
    ptn_r = f"Ge64_Ge64_Ni56core_fpg92_{'p' if s2[-1] == 'p' else 'n'}.ptn"
    
    transit_lines.append(f'echo "start running {log_file} ..."')
    transit_lines.append(f"cat > {input_file} <<EOF")
    transit_lines.append("&input")
    transit_lines.append(f'  fn_int   = "Ge64_Ni56core_fpg92.snt"')
    transit_lines.append(f'  fn_ptn_l = "{ptn_l}"')
    transit_lines.append(f'  fn_ptn_r = "{ptn_r}"')
    transit_lines.append(f'  fn_load_wave_l = "{wav1}"')
    transit_lines.append(f'  fn_load_wave_r = "{wav2}"')
    transit_lines.append(f"  hw_type = {params['hw_type']}")
    ep, en = params["eff_charge"]
    transit_lines.append(f"  eff_charge = {ep}, {en}")
    glp, gln = params["gl"]
    transit_lines.append(f"  gl = {glp}, {gln}")
    gsp, gsn = params["gs"]
    transit_lines.append(f"  gs = {gsp}, {gsn}")
    transit_lines.append("&end")
    transit_lines.append("EOF")
    transit_lines.append(f"nice /home/goutev/kshell/bin/transit.exe {input_file} > {log_file} 2>&1")
    transit_lines.append("")
    transit_lines.append(f"rm -f {input_file}")
    transit_lines.append("")

# E1 transitions between opposite parity (e.g., 3- -> 2+)
pairs_diff_parity = [
    ("3m", "2p"), ("5m", "4p"), ("7m", "6p"), ("9m", "8p"),
]

for s1, s2 in pairs_diff_parity:
    wav1 = f"Ge64_{s1}.wav"
    wav2 = f"Ge64_{s2}.wav"
    input_file = f"Ge64_tr_{s1}_{s2}.input"
    log_file = f"log_Ge64_tr_{s1}_{s2}.txt"
    
    ptn_l = f"Ge64_Ge64_Ni56core_fpg92_{'p' if s1[-1] == 'p' else 'n'}.ptn"
    ptn_r = f"Ge64_Ge64_Ni56core_fpg92_{'p' if s2[-1] == 'p' else 'n'}.ptn"
    
    transit_lines.append(f'echo "start running {log_file} ..."')
    transit_lines.append(f"cat > {input_file} <<EOF")
    transit_lines.append("&input")
    transit_lines.append(f'  fn_int   = "Ge64_Ni56core_fpg92.snt"')
    transit_lines.append(f'  fn_ptn_l = "{ptn_l}"')
    transit_lines.append(f'  fn_ptn_r = "{ptn_r}"')
    transit_lines.append(f'  fn_load_wave_l = "{wav1}"')
    transit_lines.append(f'  fn_load_wave_r = "{wav2}"')
    transit_lines.append(f"  hw_type = {params['hw_type']}")
    ep, en = params["eff_charge"]
    transit_lines.append(f"  eff_charge = {ep}, {en}")
    glp, gln = params["gl"]
    transit_lines.append(f"  gl = {glp}, {gln}")
    gsp, gsn = params["gs"]
    transit_lines.append(f"  gs = {gsp}, {gsn}")
    transit_lines.append("&end")
    transit_lines.append("EOF")
    transit_lines.append(f"nice /home/goutev/kshell/bin/transit.exe {input_file} > {log_file} 2>&1")
    transit_lines.append("")
    transit_lines.append(f"rm -f {input_file}")
    transit_lines.append("")

transit_lines.append('echo "Finished computing Ge64"')
transit_lines.append("echo")

sh_lines.extend(transit_lines)

with open("Ge64_run_all.sh", "w") as f:
    f.write("\n".join(sh_lines) + "\n")

print("Generated Ge64_run_all.sh")
print(f"States: {len(states)} J-projected calculations")
print(f"Transitions: {len(pairs_same_parity) + len(pairs_diff_parity)} transit runs")