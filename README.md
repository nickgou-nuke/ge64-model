# InfoGeometry--Ge64 (`ge64-model`)

**Relativistic NL3+TMR Hartree–Bogoliubov, Dual-Number FAM + Cauchy–FEAST QRPA, Dikin–Schur Primal–Dual PES, and Ozaki-II INT8 Tensor-Core Emulation with Lean 4 Proof Guarantees**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![CI](https://github.com/info-geometry-nuclear/ge64-model/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)

---

## 60-Second CPU Verification (No GPU Required)

Verify the core numerical algorithms—nilpotent dual-number ($\varepsilon^2 = 0$) NL3 rearrangement derivatives, squared Drazin–Schulz center-of-mass Jordan decoupling, 16-point Cauchy–FEAST contour projection, SVD-free algebraic mirror maps, and $4\times 4$ Dikin–Schur primal–dual constraints—using only standard Julia (`>= 1.10`, zero external package downloads):

```bash
git clone https://github.com/info-geometry-nuclear/ge64-model && cd ge64-model
JULIA_SMOKE_CPU_ONLY=1 julia test/smoke.jl
```

On an NVIDIA GB10 (`sm_121`) host with `CUDA.jl` and `libozaki2_crt.so`, use `dmrg_env` without the CPU-only flag to also verify `Ozaki2CRT.crt_dgemm!`:

```bash
julia --project=dmrg_env test/smoke.jl
```

### GB10 Ozaki-II GPU Tensor-Core Verification

The GPU path checks the 15/16-modulus INT8->INT32 Ozaki-II CRT tensor-core DGEMM against IEEE-754 FP64 reference. On some GB10/DGX Spark configurations, the X display server holds the primary CUDA context, causing CUDA.jl's lazy `context()` creation to fail with `OutOfGPUMemoryError`. The smoke test includes a **world-age context initialization fix** (`@eval CuContext(CuDevice(0))` before any CuArray allocation) that resolves this by eagerly creating the primary context up-front.

**Prerequisites:**
- `dmrg_env` project activated (includes `CUDA.jl`, `GPUArraysCore`, `CUDACore`)
- `libozaki2_crt.so` present in `ge64-model/` root
- NVIDIA GB10 with `sm_121` architecture

**What the GPU test checks:**
- 512×512 CRT tensor-core GEMM with 15 moduli: `rel_err < 1e-14`
- Relative error of $\sim 4\times 10^{-16}$ matches the reference documented in `ARCHITECTURE_AND_BENCHMARKS.md`

**Note:** If the GPU test still skips on your host despite the fix, verify that `nvidia-smi` shows the GPU online and that no other process has seized the primary CUDA context.

```bash
# Verify GPU path alone (outputs rel_err or [SKIP])
julia --project=dmrg_env test/smoke.jl
```

---

## Core Nuclear & Linear-Algebra Benchmarks (Verified On Disk)

This repository cleanly separates **core nuclear structure and numerical linear-algebra engines** ([`paper/cpc_manuscript.pdf`](./paper/cpc_manuscript.pdf)) from companion **formal proofs** (`info-geometry-lean`, Lean `v4.36.0`) and exploratory mathematical bridges.

### 1. Nuclear Structure & Spectroscopy Benchmarks (NL3+TMR & $^{40}\mathrm{Ca}$-Core VS-IMSRG)

| Nucleus & Model Space | Observable / Invariant | Measured Value (This Code) | Reference / Experimental Context | Disk Report |
|---|---|---|---|---|
| $^{16}\mathrm{O}$ (3D Cartesian NL3, $N_{\mathrm{sh}}=5$) | Total energy, $r_{\mathrm{ch}}$, $\beta_2$ | `-127.620 MeV`, `2.711 fm`, `0.0000` | NL3 spherical (`D_2h` leak `0.0`) | [`ARCHITECTURE_AND_BENCHMARKS.md`](./ARCHITECTURE_AND_BENCHMARKS.md) |
| $^{64}\mathrm{Ge}$ (3D NL3+TMR, $N_{\mathrm{sh}}=7$) | Triaxial minimum $(\beta_2,\gamma)$, $E_{\mathrm{tot}}$ | `0.2542`, `25.9 deg`, `-532.833 MeV` | Beats prolate (`-531.535`), oblate (`-530.900`) | [`runs/dirac_walecka_triaxial_nl3_tmr_report.txt`](./runs/dirac_walecka_triaxial_nl3_tmr_report.txt) |
| $^{64}\mathrm{Ge}$ ($^{40}\mathrm{Ca}$ NN 3D AMP+GCM) | $E_x(2^+_1)$, $B(E2\downarrow)$ | `0.89239 MeV`, `22.41 W.u.` | Exp. `0.902 MeV`, `20–26 W.u.` | [`runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt`](./runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt) |
| $^{64}\mathrm{Ge}$ ($^{40}\mathrm{Ca}$ NN+2n3n AMP+GCM) | 3N monopole shift on $E_x(3^-_1)$ | `-9.40 MeV` (`22.21 -> 12.81 MeV`) | $0g_{9/2}$ monopole lowering | [`runs/ca40_ge64_2n3n_amp_gcm_report.txt`](./runs/ca40_ge64_2n3n_amp_gcm_report.txt) |
| $^{120}\mathrm{Sn}$ (NL3+TMR, $N_{\mathrm{ho}}=18$) | $\Delta_n(T=0)$, $r_{\mathrm{skin}}$, $\alpha_D$ | `1.060 MeV`, `0.230 fm`, `8.954 fm^3` | Exp. $\alpha_D = 8.93(36)\text{ fm}^3$ | [`runs/dirac_walecka_gdr_pdr_drazin_qpm_report.txt`](./runs/dirac_walecka_gdr_pdr_drazin_qpm_report.txt) |
| $^{208}\mathrm{Pb}$ (NL3+TMR, $N_{\mathrm{ho}}=18$) | $E_{\mathrm{tot}}$, $r_{\mathrm{ch}}$, $r_{\mathrm{skin}}$, $\alpha_D$ | `-1638.17 MeV`, `5.518 fm`, `0.281 fm`, `19.894 fm^3` | DIRHB NL3+TMR (`~ -1638 MeV`), Exp. $\alpha_D \approx 20.1\text{ fm}^3$ | [`runs/radial_rhb_pb208_separable_report.txt`](./runs/radial_rhb_pb208_separable_report.txt) |
| $^{224}\mathrm{Ra}$ (Axial NL3+TMR, $N_{\mathrm{sh}}=12\to 14$) | Octupole shell convergence | `-1721.889 -> -1723.437 MeV`, $\Delta E = -1.548\text{ MeV}$ | $K=0$ octupole `B(E2↓)=92.74`, `B(E3↓)=49.98 W.u.` | [`runs/dirac_walecka_actinide_pu240_ra224_report.txt`](./runs/dirac_walecka_actinide_pu240_ra224_report.txt) |
| $^{240}\mathrm{Pu}$ (Axial NL3+TMR, $N_{\mathrm{sh}}=14$) | GS vs. SD fission-isomer pocket | GS `-1815.577 MeV` ($\beta_2=0.288$), SD `-1805.312 MeV` ($\beta_2=0.844$) | `E_SD - E_GS = +10.264 MeV` | [`runs/dirac_walecka_actinide_pu240_ra224_report.txt`](./runs/dirac_walecka_actinide_pu240_ra224_report.txt) |

### 1B. Companion to the AGATA + EUCLIDES + NEDA + Plunger $^{64}\mathrm{Ge}$ / $^{66}\mathrm{As}$ Proposal (Tonev et al.)

Without external $^{114}\mathrm{Xe}$ $4\times$ rescaling, the verified $^{40}\mathrm{Ca}$-core 3D AMP+GCM, 3D triaxial NL3+TMR ($\beta_2 = 0.2542,\ \gamma = 25.9^\circ$), and cranked Grassmannian drivers predict:

| Experimental Target (Tonev et al.) | Proposal Baseline / Question | Verified `ge64-model` Prediction | Disk Report |
|---|---|---|---|
| $^{64}\mathrm{Ge}$ $3^-_1$ ($2.970\text{ MeV}$) $B(E3)$ & $\tau(3^-_1)$ | Axial D1S `2.26 W.u.` rescaled $\times 4 \to$ `9 W.u.` (`18.7 ps`) | **`10.46 W.u.`** (`std`, $\tau = \mathbf{16.08\text{ ps}}$) to **`15.66 W.u.`** (`LOI`, $\tau = \mathbf{10.74\text{ ps}}$); $\mathrm{OSp}$ QPM **`8.41 W.u.`** (`20.00 ps`) | [`runs/ge64_agata_proposal_observables_report.txt`](./runs/ge64_agata_proposal_observables_report.txt) |
| $^{64}\mathrm{Ge}$ $2.068\text{ MeV}$ ($3^-_1 \to 2^+_1$) $E1+M2$ | Isospin-mixing hinderance (~93% $M2$ in $5^-\to 4^+$) | **`92.4%–92.7%` $M2$** (`|\delta|=3.49–3.57`, GDR-quenched); zero-Coulomb control `B(E1)=2.54e-33` | [`runs/ge64_3minus_lifetime_e1m2_isospin_report.txt`](./runs/ge64_3minus_lifetime_e1m2_isospin_report.txt) |
| $^{64}\mathrm{Ge}$ $2^+_1$ & $2^+_2$ triaxial shape | $\gamma$-soft ($\beta_2\approx 0.22, |\gamma|\approx 27^\circ$); $\tau(2^+_1)\approx 3.2\text{–}3.3\text{ ps}$ | Triaxial NL3 **$\beta_2=0.2542,\ \gamma=25.9^\circ$**; $\tau(2^+_1)=\mathbf{4.012\text{–}2.858\text{ ps}}$; $2^+_2$ square `T2=0.250, T4=0.687` | [`runs/ge64_gogny_cdft_majorana_qgt_benchmark_report.txt`](./runs/ge64_gogny_cdft_majorana_qgt_benchmark_report.txt) |
| $^{66}\mathrm{As}$ $(\pi g_{9/2}\otimes\nu g_{9/2})_{9^+}$ axis flip | Intermediate ($\gamma<0$) $\to$ short ($\gamma>0$) rotation flip | $^{64}\mathrm{Ge}$ `-16.71 deg` $\to$ $^{66}\mathrm{As}$ **`+30.11 deg`** ($\Delta\gamma = \mathbf{+46.82^\circ}$, `B(E2)` ratio `0.5282`) | [`runs/as66_odd_odd_cranked_axis_flip_report.txt`](./runs/as66_odd_odd_cranked_axis_flip_report.txt) |

Full theory addendum and pre-submission audit (`0.7 μb -> 0.7 mb`, `FIG 5` caption, citation swaps): [`runs/ge64_agata_theory_support_note.md`](./runs/ge64_agata_theory_support_note.md).

### 2. NVIDIA GB10 `Ozaki2CRT` INT8 Tensor-Core Emulation vs. `cuBLAS FP64`

On NVIDIA GB10 (`sm_121`), the 15/16-modulus Ozaki-II CRT kernel (`ozaki2_crt_capi.cu`) bypasses compact Blackwell FP64 throttling while matching IEEE-754 FP64 to $\sim 10^{-15}$:

| Benchmark Kernel | Matrix Size ($N$) | `cuBLAS FP64` TFLOPS | `Ozaki2CRT` INT8 TFLOPS | Speedup | Relative Error | Disk Report |
|---|---|---|---|---|---|---|
| Raw `crt_dgemm!` | `4096` | `0.404` | **4.31** | **10.67x** | `2.15e-15` | [`ARCHITECTURE_AND_BENCHMARKS.md`](./ARCHITECTURE_AND_BENCHMARKS.md) |
| 3D AMP+GCM Whitening | `2048` (`4096` DR) | `0.399` | **3.37** | **8.44x** | `1.92e-16` | [`runs/ozaki_whiten_stress_report.txt`](./runs/ozaki_whiten_stress_report.txt) |
| $^{240}\mathrm{Pu}$ Krein Block Scaling | `512` | `0.162` | `0.349` | `2.16x` | `8.03e-16` | [`runs/dirac_walecka_actinide_pu240_ra224_report.txt`](./runs/dirac_walecka_actinide_pu240_ra224_report.txt) |
| $^{240}\mathrm{Pu}$ Krein Block Scaling | `1024` | `0.318` | `1.613` | `5.07x` | `1.09e-15` | [`runs/dirac_walecka_actinide_pu240_ra224_report.txt`](./runs/dirac_walecka_actinide_pu240_ra224_report.txt) |
| $^{240}\mathrm{Pu}$ Krein Block Scaling | `2048` | `0.361` | **3.041** | **8.43x** | `1.53e-15` | [`runs/dirac_walecka_actinide_pu240_ra224_report.txt`](./runs/dirac_walecka_actinide_pu240_ra224_report.txt) |

### 3. Companion Formal Verification (`info-geometry-lean`, Lean `v4.36.0`)

Solver algebraic invariants (zero `sorry`, zero `admit`, zero custom axioms, zero `native_decide`) are machine-checked in Lean `v4.36.0` / Mathlib `v4.36.0` in the companion `info-geometry-lean` repository, including:
- `DualFAMContourCayleyBridge` (nilpotent $\varepsilon^2=0$ NL3 rearrangement, Cauchy–FEAST projectors, Stieltjes EWSR Cauchy–Schwarz)
- `GdrPdrDickeSuperradianceBridge` (Dikin–DIIS fixed points, KMS thermodynamics $\partial F/\partial T = -S(T)$)
- `OzakiIICRTExactness` & `NewtonSchulzClineDrazinBridge` (CRT reconstruction exactness & Drazin–Schulz Jordan annihilation)
- `LogDetSelfConcordantBarrier` & `ParaKahlerMaurerCartanQGT` (self-concordant Dikin safety, Robertson–Schrödinger $\det g_{\mathrm{QGT}} \ge \tfrac{1}{4}|\Omega_{\mathrm{Berry}}|^2$)

*(Exploratory mathematical-physics synthesis modules live in separate companion namespaces and are not mixed into the CPC numerical solver claims.)*

---

## Interaction Provenance & Epistemic Scope

Different drivers intentionally operate under distinct Hamiltonian and model-space scopes (never conflated):

- **Valence Shell-Model & *Ab Initio* Chiral-EFT `.snt` Inputs:**
  - `Ge64_Ni56core_fpg92.snt`: $fp + 0g_{9/2}$ valence space outside a $^{56}\mathrm{Ni}$ core ($N=44$ $m$-orbitals per isospin), used for $^{64}\mathrm{Ge}$ four-pillar HFB/DMRG/`KSHELL` and $\mathrm{OSp}(176|24)$ Soloviev QPM benchmarks.
  - `Ge64_Ca40core_chiEFT.snt` & `Ge64_Ca40core_chiEFT_2n3n.snt`: $^{40}\mathrm{Ca}$-core ($fp + 0g_{9/2}$, $N=60$, $216{,}336$ TBMEs) **NN-only** vs. **chiral NN+2n3n EM500 N3LO VS-IMSRG(2)** interactions. Without 3N monopole shifts, $0g_{9/2}$ lies $\sim 20\text{ MeV}$ above the $pf$ Fermi surface ($\langle n(0g_{9/2})\rangle = 0$ at static HF), yielding $E_x(3^-_1) = 22.21418\text{ MeV}$ (`amp_gcm_ca40_ge64_gb10.jl`). Including 2n3n lowers the $1p_{3/2}\to 0g_{9/2}$ gap by $\sim 9.4\text{ MeV}$ and shifts $E_x(3^-_1)$ down to $12.81169\text{ MeV}$ (`amp_gcm_ca40_ge64_2n3n_gb10.jl`).
  - `Mg24_O16core_chiEFT.snt`: $^{16}\mathrm{O}$-core $sd$-shell control interaction used for $^{20}\mathrm{Ne}$ and cranked $^{24}\mathrm{Mg}$.
- **Phenomenological Relativistic Mean Field (NL3+TMR):**
  - `radial_rhb_walecka_gb10.jl`, `dirac_walecka_axial_rhb_gb10.jl`, `radial_rhb_pb208_separable_gb10.jl`, `dirac_walecka_triaxial_nl3_tmr_gb10.jl`, and `dirac_walecka_actinide_pu240_ra224_gb10.jl` implement **no-sea phenomenological NL3** meson-exchange RHB (Lalazissis, König, Ring, *PRC* **55**, 540 (1997)) with finite-range Tian–Ma–Ring separable pairing ($G_{\mathrm{TMR}} = 728.0\text{ MeV}\cdot\mathrm{fm}^3$, $a = 0.644\text{ fm}$).
- **Clean-Room License Boundary:**
  - Licensed under **Apache License 2.0** (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)). External GPL or third-party non-Apache packages are **not** included.

---

## Full GB10 & Cross-Repo Reproduction Commands

```bash
# 1. Portable 60-second CPU smoke verification (also runs in GitHub Actions)
JULIA_SMOKE_CPU_ONLY=1 julia test/smoke.jl

# 2. Cross-repo epistemic verifier & release manifest check
python3 epistemic_compile_verify.py
./reproduce_cpc_tables.sh --dry-run

# 3. GB10 production GPU suites (requires CUDA.jl + libozaki2_crt.so)
julia --project=dmrg_env dirac_walecka_fam_contour_haydock_gb10.jl
julia --project=dmrg_env dirac_walecka_dikin_kms_hot_rhb_gb10.jl
julia --project=dmrg_env dikin_pdhg_constrained_pes_gb10.jl
julia --project=dmrg_env dirac_walecka_actinide_pu240_ra224_gb10.jl
```

See [`RELEASE_MANIFEST.md`](./RELEASE_MANIFEST.md) and [`ARCHITECTURE_AND_BENCHMARKS.md`](./ARCHITECTURE_AND_BENCHMARKS.md) for full SHA-256 digests and per-suite measurements.
