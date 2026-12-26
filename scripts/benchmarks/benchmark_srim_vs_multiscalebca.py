"""Benchmark: srim_recon (CPU NumPy / GPU CuPy) vs MultiscaleBCA.

Runs both codes on identical ion/target/energy test cases and compares the
recoverable observables: mean projected range (Rp), longitudinal straggling
(dRp), and backscatter fraction.

The two codes implement different levels of physics (srim_recon: ZBL nuclear +
approximate electronic stopping, 1D layered transport; MultiscaleBCA: full BCA
with crystalline channeling, thermal spikes, surface/morphology), so exact
agreement is not expected. The benchmark reports whether they fall in the same
physical ballpark.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from srim_recon.trim_in import parse_trim_in
from srim_recon.data import load_element_table
from srim_recon.model import run_trim
from srim_recon.gpu_model import SRIMGPUModel

MULTISCALE_BCA = "/tmp/kilo/MultiscaleBCA/build/bca_simulator"
SCOEF = "/tmp/kilo/srim/Data/SCOEF03.DAT"

# Test cases: (name, ion_Z, ion_M, energy_kev, target_Z, target_M, target_rho, n_ions)
CASES: List[Tuple[str, int, float, float, int, float, float, int]] = [
    ("Fe->Fe 100 keV amorphous", 26, 55.845, 100.0, 26, 55.845, 7.874, 500),
    ("B->W 200 keV amorphous", 5, 11.010, 200.0, 74, 183.84, 19.3, 500),
    ("H->Si 50 keV amorphous", 1, 1.008, 50.0, 14, 28.085, 2.329, 500),
    ("Ar->Si 2 keV amorphous", 18, 39.948, 2.0, 14, 28.085, 2.329, 500),
]


def write_trim_in(path: Path, name: str, ion_z: int, ion_m: float, e_kev: float,
                  tz: int, tm: float, rho: float, n_ions: int) -> Path:
    """Write a TRIM.in for a single-element amorphous target."""
    lines: List[str] = []
    lines.append(f"==> SRIM-2013 Benchmark {name}")
    lines.append("Ion: Z1 ,  M1,  Energy (keV), Angle,Number,Bragg Corr,AutoSave Number.")
    lines.append(f"    {ion_z:>5} {ion_m:>10} {e_kev:>10}    0   {n_ions}        0    10000")
    lines.append("Cascades(1=No;2=Full;3=Sputt;4-5=Ions;6-7=Neutrons), Random Number Seed, Reminders")
    lines.append("                      2                                   0       0")
    lines.append("Diskfiles (0=no,1=yes): Ranges, Backscatt, Transmit, Sputtered, Collisions(1=Ion;2=Ion+Recoils), Special EXYZ.txt file")
    lines.append("                          0       0           0       0               0                               0")
    lines.append(f'Target material : Number of Elements & Layers\n"{name:42s}"       1               1')
    lines.append("PlotType (0-5); Plot Depths: Xmin, Xmax(Ang.) [=0 0 for Viewing Full Target]")
    lines.append("       1                         0            10000")
    lines.append("Target Elements:    Z   Mass(amu)")
    lines.append(f"Atom 1 = El =      {tz:>5} {tm:>10}")
    lines.append("Layer   Layer Name /               Width Density     El(%d)" % tz)
    lines.append("Numb.   Description                (Ang) (g/cm3)    Stoich")
    lines.append(f' 1      "Target"           20000  {rho:<8}       1')
    lines.append("0  Target layer phases (0=Solid, 1=Gas)")
    lines.append("0 ")
    lines.append("Target Compound Corrections (Bragg)")
    lines.append(" 1 ")
    lines.append("Individual target atom displacement energies (eV)")
    lines.append(f"     40")
    lines.append("Individual target atom lattice binding energies (eV)")
    lines.append("     4.3")
    lines.append("Individual target atom surface binding energies (eV)")
    lines.append("     4.3")
    lines.append("Stopping Power Version (1=2011, 0=2011)")
    lines.append(" 0 ")
    path.write_text("\n".join(lines) + "\n")
    return path


def run_srim_recon(ti_path: Path, mode: str, seed: int = 42, n_ions: int = 500):
    ti = parse_trim_in(ti_path)
    ti.number_ions = n_ions
    tbl = load_element_table(SCOEF)
    if mode == "cpu":
        results = run_trim(ti, tbl, seed=seed)
    elif mode == "gpu":
        results = SRIMGPUModel(ti, element_table=tbl, seed=seed, use_gpu=True).run()
    else:
        raise ValueError(mode)
    return results, ti


def srim_stats(results) -> Dict[str, float]:
    n = len(results)
    implanted = [r for r in results if not r.backscattered and not r.transmitted]
    depths = [r.final_depth_a for r in implanted]
    n_back = sum(1 for r in results if r.backscattered)
    n_trans = sum(1 for r in results if r.transmitted)
    rp = sum(depths) / len(depths) if depths else 0.0
    drp = math.sqrt(sum((d - rp) ** 2 for d in depths) / len(depths)) if depths else 0.0
    return {
        "n": n,
        "implanted": len(implanted),
        "backscattered": n_back,
        "transmitted": n_trans,
        "back_frac": n_back / n if n else 0.0,
        "Rp_A": rp,
        "dRp_A": drp,
        "mean_loss_eV": sum(r.total_energy_loss_ev for r in results) / n if n else 0.0,
    }


def run_multiscale_bca(ion_z: int, ion_m: float, e_kev: float, tz: int, tm: float,
                       rho: float, n_ions: int, seed: int = 42) -> Dict[str, float]:
    """Run MultiscaleBCA in amorphous mode (mode=0), return stats."""
    work = Path("/tmp/kilo/bca_work")
    work.mkdir(parents=True, exist_ok=True)
    # energies in keV positional: energy mode angle num_ions record_traj target_Z target_M target_rho target_a0
    cmd = [
        MULTISCALE_BCA,
        str(e_kev), "0", "0", str(n_ions), "0",
        str(tz), str(tm), str(rho), "2.866",
        "--seed", str(seed),
    ]
    env = dict(os.environ)
    out = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=300, env=env)
    if out.returncode != 0:
        raise RuntimeError(f"MultiscaleBCA failed: {out.stderr[-2000:]}")
    # Parse printed stats
    text = out.stdout
    rp = drp = back_frac = None
    implanted = backscattered = None
    for line in text.splitlines():
        if "Mean Projected Range (Rp):" in line:
            rp = float(line.split(":")[1].strip().split()[0])
        elif "Longitudinal Straggling (dRp):" in line:
            drp = float(line.split(":")[1].strip().split()[0])
        elif "Implanted Ions:" in line:
            # "Implanted Ions: 200 / 200 | Backscattered: 0 (R_N = 0)"
            parts = line.split("|")
            imp_part = parts[0].split(":")[1].strip()
            implanted = int(imp_part.split("/")[0])
            n_ions_ = int(imp_part.split("/")[1])
            back_part = parts[1].split(":")[1].strip().split()[0]
            backscattered = int(back_part)
    # Parse depths.txt if present for independent Rp/dRp
    depths_path = work / "depths.txt"
    depths = []
    if depths_path.exists():
        depths = [float(x) for x in depths_path.read_text().split() if x.strip()]
    if depths:
        rp = sum(depths) / len(depths)
        drp = math.sqrt(sum((d - rp) ** 2 for d in depths) / len(depths))
    n_total = n_ions
    back = backscattered if backscattered is not None else (n_total - (implanted or 0))
    return {
        "n": n_total,
        "implanted": implanted if implanted is not None else len(depths),
        "backscattered": back,
        "transmitted": 0,
        "back_frac": back / n_total if n_total else 0.0,
        "Rp_A": rp if rp is not None else 0.0,
        "dRp_A": drp if drp is not None else 0.0,
    }


def rel_diff(a: float, b: float) -> float:
    if a == 0 and b == 0:
        return 0.0
    if a == 0 or b == 0:
        return float("inf")
    return abs(a - b) / max(abs(a), abs(b)) * 100.0


def main():
    results: List[Dict] = []
    for name, iz, im, e, tz, tm, rho, n in CASES:
        print(f"\n=== {name} ===")
        ti_path = Path("/tmp/kilo/bench_trim.in")
        write_trim_in(ti_path, name, iz, im, e, tz, tm, rho, n)

        cpu_res, ti = run_srim_recon(ti_path, "cpu", seed=42, n_ions=n)
        cpu = srim_stats(cpu_res)

        try:
            gpu_res, _ = run_srim_recon(ti_path, "gpu", seed=42, n_ions=n)
            gpu = srim_stats(gpu_res)
        except Exception as exc:  # pragma: no cover - GPU may be unavailable
            print(f"  GPU unavailable: {exc}")
            gpu = None

        try:
            bca = run_multiscale_bca(iz, im, e, tz, tm, rho, n, seed=42)
        except Exception as exc:
            print(f"  MultiscaleBCA unavailable: {exc}")
            bca = None

        row = {"name": name, "cpu": cpu, "gpu": gpu, "multiscale_bca": bca}
        results.append(row)

        # Print comparison
        def fmt(key, d):
            return f"{d[key]:9.3f}" if d and key in d and d[key] is not None else "   n/a "

        print(f"  observable     |   srim_cpu   |   srim_gpu   | multiscaleBCA | rel.diff cpu/bca")
        print(f"  ---------------|--------------|--------------|---------------|-----------------")
        if bca:
            for key, label in [("Rp_A", "Rp (A)"), ("dRp_A", "dRp (A)"), ("back_frac", "back_frac")]:
                rd = rel_diff(cpu[key], bca[key])
                print(f"  {label:14s}| {fmt(key, cpu)} | {fmt(key, gpu)} | {fmt(key, bca)} | {rd:7.2f}%")
        else:
            for key, label in [("Rp_A", "Rp (A)"), ("dRp_A", "dRp (A)"), ("back_frac", "back_frac")]:
                print(f"  {label:14s}| {fmt(key, cpu)} | {fmt(key, gpu)} |   n/a     | n/a")

    # Summary JSON
    out_path = _REPO_ROOT / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nBenchmark results written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
