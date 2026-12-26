#!/usr/bin/env python3
"""Generate KSHELL summary file from wav outputs for couple_vmi_kshell.py."""
import os, struct
import numpy as np

wav_files = [
    'Ge64_0p.wav', 'Ge64_2p.wav', 'Ge64_4p.wav', 'Ge64_6p.wav', 'Ge64_8p.wav',
    'Ge64_3m.wav', 'Ge64_5m.wav', 'Ge64_7m.wav', 'Ge64_9m.wav',
]

j_map = {
    '0p': 0, '2p': 2, '4p': 4, '6p': 6, '8p': 8,
    '3m': 3, '5m': 5, '7m': 7, '9m': 9,
}

def read_wav_energies(wav_fn):
    with open(wav_fn, 'rb') as f:
        neig, mtot = struct.unpack('<ii', f.read(8))
        e_val = np.fromfile(f, dtype='<f8', count=neig)
        jj = np.fromfile(f, dtype='<i4', count=neig)
    # Return all (J, parity, energy_MeV) tuples
    suffix = wav_fn.split("_")[1].split(".")[0]
    parity = '+' if 'p' in suffix else '-'
    spin = j_map[suffix]
    return [(spin, parity, E) for E in e_val]

# Collect all energies
all_entries = []
ground_E = None

for wav_fn in wav_files:
    if not os.path.exists(wav_fn):
        print(f"WARNING: {wav_fn} not found")
        continue
    entries = read_wav_energies(wav_fn)
    for spin, parity, E in entries:
        label = f"{spin}{parity}"
        all_entries.append((label, E))
        if ground_E is None or E < ground_E:
            ground_E = E

print(f"Ground state energy (lowest): {ground_E:.6f} MeV")

# Build summary: lowest energy state for each J^pi, normalized to 0+ at 0 MeV
# Find the lowest energy for each unique J^pi
lowest_per_Jpi = {}
for label, E in all_entries:
    if label not in lowest_per_Jpi or E < lowest_per_Jpi[label]:
        lowest_per_Jpi[label] = E

# Normalize: subtract ground state energy (0+)
summary_data = {}
for label, E in lowest_per_Jpi.items():
    exc = E - ground_E  # excitation energy above ground
    summary_data[label] = exc

# Sort by J value: 0+, 2+, 4+, 6+, 8+, 3-, 5-, 7-, 9-
order = {'0+': 0, '2+': 1, '4+': 2, '6+': 3, '8+': 4, '3-': 5, '5-': 6, '7-': 7, '9-': 8}
sorted_labels = sorted(summary_data.keys(), key=lambda x: order.get(x, 99))

print("\nKSHELL valence summary (excitation energy above 0+ ground, in MeV):")
for label in sorted_labels:
    E_MeV = summary_data[label]
    print(f"  {label:4s}  {E_MeV:.3f}")

with open('Ge64_kshell_summary.txt', 'w') as f:
    for label in sorted_labels:
        E_MeV = summary_data[label]
        f.write(f"{label} {E_MeV:.3f}\n")
print("\nWritten to Ge64_kshell_summary.txt")
