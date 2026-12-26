"""Validate a KSHELL/NuclearToolkit .snt interaction file."""
import sys
import re


def strip_comment(line):
    """Remove '!' comments from a line."""
    idx = line.find('!')
    if idx >= 0:
        line = line[:idx]
    return line


def parse_snt(path):
    with open(path) as f:
        raw = f.readlines()

    # Filter out pure-comment/blank lines but keep data lines
    data_lines = []
    for line in raw:
        s = strip_comment(line).strip()
        if s:
            data_lines.append(s)

    i = 0

    # Model space: n_pro n_nor Z_core N_core
    parts = data_lines[i].split()
    n_pro, n_nor, Zc, Nc = map(int, parts[:4])
    i += 1

    # Orbits: index n l 2j tz
    orbs = []
    for idx in range(n_pro + n_nor):
        parts = data_lines[i].split()
        orbs.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
        i += 1

    # One-body: n_entries method
    parts = data_lines[i].split()
    n_spe, method = int(parts[0]), int(parts[1])
    i += 1

    spe = []
    for _ in range(n_spe):
        parts = data_lines[i].split()
        a, b, v = int(parts[0]), int(parts[1]), float(parts[2])
        spe.append((a, b, v))
        i += 1

    # Two-body: n_entries method A_ref power
    parts = data_lines[i].split()
    n_tbme, method2, A_ref, power = int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3])
    i += 1

    tbme = []
    for _ in range(n_tbme):
        parts = data_lines[i].split()
        ijk = [int(x) for x in parts[:4]]
        J = int(parts[4])
        val = float(parts[5])
        tbme.append((ijk, J, val))
        i += 1

    return {
        'n_pro': n_pro, 'n_nor': n_nor, 'Zc': Zc, 'Nc': Nc,
        'orbs': orbs, 'spe': spe, 'tbme': tbme,
    }


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'Ge64_Ni56core_fpg92.snt'
    d = parse_snt(path)
    print(f"Model space: {d['n_pro']} p-orbits + {d['n_nor']} n-orbits, core Z={d['Zc']}, N={d['Nc']}")
    print(f"SPE entries: {len(d['spe'])}, TBME entries: {len(d['tbme'])}")
    print("\nOrbitals:")
    for (idx, n, l, j2, tz) in d['orbs']:
        name = {3: 'p_3/2', 5: 'f_5/2', 1: 'p_1/2', 9: 'g_9/2'}.get(j2, f'j2={j2}')
        print(f"  {idx}: n={n}, l={l}, 2j={j2}, tz={tz:+d}   ({name})")
    print("\nSPE (MeV):")
    for a, b, v in d['spe']:
        print(f"  ({a},{b}): {v:+.4f}")
    print("\nTBME sample:")
    for ijk, J, v in d['tbme'][:15]:
        print(f"  {ijk} J(2J)={J}: {v:+.5f}")
