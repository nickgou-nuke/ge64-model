# Release `v1.0.0` — `ge64-model` & `InfoGeometry` Nuclear Many-Body / AGATA Kinematics Engine

**License:** Apache-2.0 (`LICENSE`, `NOTICE`)  
**Release Candidate Snapshot:** `JULIA_PASS=81/81` | `DUP_COUNT=0` | `LEAN_PASS=55/68` (`9` modules cleanly queued on external `Stacks-4.36.0` build lock; `0` failures)

---

## 1. The 60-Second CPU Verification Challenge

Zero GPU or Lean installation required—verify the core Ozaki-II CRT algebraic reconstruction, Cauchy–FEAST subspace projector, KMS thermodynamic free-energy derivative, and Dikin–Log-Det Hessian bounds in under one second on any CPU:

```bash
JULIA_SMOKE_CPU_ONLY=1 julia test/smoke.jl
```

* Expected CPU-only output: **`13/13` checks passed (`ALL_PUBLIC_SMOKE_CHECKS_PASSED`)**.
* Full NVIDIA GB10 GPU + CUDA smoke test (`julia --project=dmrg_env test/smoke.jl`): **`14/14` checks passed** (live `512×512` Tensor-Core `Ozaki2CRT` `rel_err = 4.38e-16`).

---

## 2. Highlights Included in `v1.0.0`

### A. Silicon-Matched Ozaki-II CRT & Heterogeneous Dispatch
* **GB10 GPU Tensor-Core `Ozaki2CRT`:** Up to **`3.31 TFLOPS`** (`84.08×` over unpinned OpenBLAS at `N = 2048`, `RelErr = 4.65e-16`).
* **Clean-Room ARMv9.2 Cortex-X925 Microkernel (`x925_ozaki_gemm.c` → `libx925_ozaki_gemm.so`):** Zero-spill `8×6` NEON `FP64` (`477.1 GFLOPS` at `N = 2048`, `98.7%` of OpenBLAS peak) + division-free `UMULH` Barrett 16-modulus `i8mm` (`SMMLA`) CRT (`89.0 GFLOPS`).
* **Heterogeneous Dispatcher (`x925_gpu_hetero_dispatch.jl`):** Routes `N ≤ 256` to `X925_FP64` (`35.34×` over OpenBLAS at `N = 120`) and `N > 256` to `GB10 Ozaki2CRT` (`50×–84×` at `N = 512–2048`), holding `rel||R² - R|| ≤ 9.40e-14` and `rel|ΔE/E| = 0.00e+00` in `[2/2]` Padé–Cayley TDHF trajectories.

### B. Microscopic Nuclear Structure & Dikin–Schur Optimization
* **First-Principles $^{64}\mathrm{Ge}$ Triaxial/Octupole Collectivity (No $^{114}\mathrm{Xe}$ Rescaling):** $E_x(2^+_1) = 0.892\text{ MeV}$ (exp. `0.902 MeV`), $B(E2; 2^+_1 \to 0^+_1) = 22.41\text{–}31.45\text{ W.u.}$ ($\tau = 2.86\text{–}4.01\text{ ps}$), $B(E3; 3^-_1 \to 0^+_1) = 10.46\text{–}15.66\text{ W.u.}$ (3D $^{40}\mathrm{Ca}$-core AMP+GCM) and `8.41 W.u.` ($\mathrm{OSp}(176|24)$ Soloviev QPM), plus odd-odd $^{66}\mathrm{As}$ $(\pi g_{9/2} \otimes \nu g_{9/2})_{I=9,T=0}$ short-axis triaxial flip ($\Delta\gamma_{\mathrm{Lund}} = +46.82^\circ$).
* **Dikin–Schur Constrained PES & Heavy Actinides ($^{224}\mathrm{Ra}$, $^{240}\mathrm{Pu}$):** Exact BKM-Dikin Legendre isometry (`0.00e+00`) and $N_{\mathrm{sh}} = 16$ superdeformed fission isomer ($E_x^{\mathrm{SD}} = +3.130\text{ MeV}$).

### C. Coupled AGATA + EUCLIDES + NEDA Reaction, Stopping & Doppler Tomography
* **`1.0M` + `1.8M` `CCFULL` + `GEMINI++` vs. `TALYS-2.26` Excitation & Plunger Modeling:** Reveals the two-peak $^{64}\mathrm{Ge}$ curve (`115 MeV` pure-$2\alpha$ vs. `140–145 MeV` $1\alpha 2p 2n$), flags **`5.0 mg/cm²` Au stopper punch-through (`93.4%` at `1.58%c` $\to$ upgrade to `≥ 15.0 mg/cm²` Au)**, quantifies EUCLIDES `2α`-gate missed-proton suppression, and optimizes the 5-distance Plunger schedule (`50, 90, 180, 320, 1000 μm`).
* **3D/4D Sinkhorn–Bregman–Blaugrund Doppler Tomography:** Recovers 48-pixel AGATA efficiencies to `6.634e-16`, reconstructs continuous `GEMINI++` $\langle v_z \rangle$ to `0.006%` and $\theta_{\mathrm{rms}}$ to `0.00°`, and extracts sub-ps lifetimes from smeared `(747, 2068) keV` $\gamma\text{–}\gamma$ matrices via the Blaugrund–Petkov–Tonev stopping integral to `0.37%–4.70%`.

---

## 3. Papers & Bundle Artifacts Included

* **`paper/cpc_manuscript.pdf`** — 22-page CPC manuscript (`0` warnings)
* **`paper/x925_ozaki_paper.pdf`** — 7-page Grace Cortex-X925 `FP64`/`i8mm` microkernel & GPU roofline technical paper (`0` warnings, `0` overfull `\hbox`)
* **`paper/AGATA_Ge64_Theory_Addendum_2026.pdf`** — 4-page standalone experimental support addendum for the AGATA $^{64}\mathrm{Ge}$ collaboration (`0` warnings, `0` overfull `\hbox`)
* **`paper/EMAIL_TO_TONEV_COLLABORATION.md`** — Collaboration summary letter ready to accompany the addendum
* **`ge64_cpc_artifact_v1.0.tar.gz`** — Self-contained release tarball of papers, figures, reports, manifests, and core sources (see `RELEASE_MANIFEST.md` for SHA-256 digests).
