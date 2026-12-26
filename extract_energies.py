#!/usr/bin/env python3
"""Extract eigenvalues (energies, 2J) from KSHELL wav files."""
import struct
import sys

def read_wav_header(fn):
    with open(fn, 'rb') as f:
        data = f.read(8)
        neig, mtot = struct.unpack('<ii', data)
        return neig, mtot

def read_wav_vals(fn, neig):
    import numpy as np
    with open(fn, 'rb') as f:
        f.seek(8)
        e_val = np.fromfile(f, dtype='<f8', count=neig)
        jj = np.fromfile(f, dtype='<i4', count=neig)
    return e_val, jj

for fn in sys.argv[1:]:
    neig, mtot = read_wav_header(fn)
    if neig <= 0:
        print(f"{fn}: neig={neig}")
        continue
    e_val, jj = read_wav_vals(fn, neig)
    print(f"{fn}: neig={neig}, mtot={mtot}")
    for i in range(neig):
        print(f"  {i+1:3d}  2J={jj[i]:3d}  E={e_val[i]*1e3:12.2f} keV")
