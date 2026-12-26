# Reproducibility Guide: `cpc_manuscript.pdf` & `Ge64_AGATA_LOI_Revised.pdf`

This directory pairs the formalized Lean 4 operator-algebra / arithmetic modules in `/home/goutev/repos/info-geometry-lean-v4.36.0` (branch `mathlib-v4.36.0`) with the GB10 numerical nuclear-structure drivers in `/home/goutev/ge64-model`.

## Environment
- **Julia environment:** `/home/goutev/ge64-model/dmrg_env` (`julia --project=/home/goutev/ge64-model/dmrg_env`)
- **Python (plotting):** `/home/goutev/miniforge3/envs/sage/bin/python` (`matplotlib`, `numpy`)
- **LaTeX:** `/usr/bin/pdflatex`
- **Lean 4:** Mathlib `v4.36.0` via locked build wrappers (`tools/infra/run_locked_lean.py`, `tools/infra/run_locked_lake_build.py --wait-for-build-lock`) in `/home/goutev/repos/info-geometry-lean-v4.36.0`

## Automated Reproduction
Run the unified driver from `/home/goutev/ge64-model` (executes Step 0 `InfoGeometryGe64.verify_bundle()`, `unified_nuclear_framework.jl`, `ge64_agata_loi_support.jl`, `kr72_exit_channels_support.jl`, `o16_core_benchmarks.jl`, figure rendering, and two-pass `pdflatex` builds):
```bash
./reproduce_cpc_tables.sh
```
For fast self-contained bundle verification only (or non-destructive dry-run validation):
```bash
CHECK_BUNDLE_ONLY=1 ./reproduce_cpc_tables.sh
./reproduce_cpc_tables.sh --dry-run
```
To run the $^{16}\mathrm{O}$-core mirror and cranked benchmarks directly:
```bash
OPENBLAS_NUM_THREADS=4 julia --project=/home/goutev/ge64-model/dmrg_env /home/goutev/ge64-model/o16_core_benchmarks.jl
```

## Artifact & Script Mapping

| Manuscript / LOI Target | Driver / Source | Output / Report |
| :--- | :--- | :--- |
| **CPC Bundle** (`InfoGeometryGe64` module) | `InfoGeometryGe64.jl` (`InfoGeometryGe64.verify_bundle()`) | Self-contained Track 1 API + self-tests |
| **CPC Table 1** (Lean 4 modules) | `tools/infra/run_locked_lake_build.py --wait-for-build-lock ...` | `.lake/build/lib/lean/InfoGeometry/...` |
| **CPC Table 2 & Fig. 1** (GB10 Ozaki-II CRT) | `/home/goutev/ge64-model/sweep_ozaki_threshold.sh` | `libozaki2_crt.so` TFLOPS & RelFrob |
| **CPC Table 2–3 & Fig. 2** ($^{64}\mathrm{Ge}$ four-pillar & Can.-NO DMRG) | `ge64_hfb_grassmann.jl`, `ge64_metriplectic_hfb.jl`, `ge64_dmrg_qn4.jl`, `ge64_dmrg_fiedler.jl`, `ge64_dmrg_canonical_hfb.jl`, `ge64_hfb_ca40_precond.jl`, `check_f72_core_breaking.jl` | `runs/64Ge/` (`ge64_canonical_no_dmrg.txt`), `Ge64_kshell_summary.txt` |
| **CPC Fig. 3 & $E3$ M_p M_n > 0$** | `ge64_dmrg_qn4.jl`, `ge64_loi_octupole_support.jl`, `paper/make_paper_figures.py` | `paper/figures/fig3_dmrg_correlation_anatomy.pdf` |
| **CPC Table 4–5 & Fig. 4** ($A=64\text{--}80$, Kato, $^{80}\mathrm{Br}$ PA) | `unified_nuclear_framework.jl`, `diagnose_ge64_bruhat_quadrupole.jl`, `diagnose_triaxial_and_pnp.jl`, `paper/make_cpc_fig4.py` | `runs/unified_framework_report.md` |
| **$^{16}\mathrm{O}$-Core Mirror & Cranked Tiling** ($^{20}\mathrm{Ne}$, $^{24}\mathrm{Mg}$) | `o16_core_benchmarks.jl` (`Mg24_O16core_chiEFT.snt`) | `runs/o16_benchmarks.jls` |
| **$\mathrm{Cl}(5,5)/\mathrm{Pin}(5,5)$ & Kantor--Tanaka 5-Grading** | `test_pin55_split_clifford.jl` | 32×32 Fock-space algebraic verification |
| **LOI Table 1–3 & $Q_{3,0}$ Doorway** | `compute_lifetimes.py`, `ge64_agata_loi_support.jl`, `ge64_loi_octupole_support.jl`, `ge64_loi_broader_channels.jl` | `Ge64_AGATA_LOI_Revised.pdf` |
| **LOI Fig. 1–2 & $5_1^-$ Bateman RDDS** | `paper/make_loi_rdds_bateman.py`, `fig_loi_plunger_and_tz.pdf` | `paper/fig_loi_rdds_bateman.pdf`, `paper/fig_loi_plunger_and_tz.pdf` |
| **Odd--Odd $^{64}\mathrm{Ga}$ Sublattices** | `ga64_odd_odd_benchmark.jl` | `runs/64Ga/ga64_hfb_blocked.jls` |
| **Symmetry-Blocked $P/Q/G$ v2RDM** | `ge64_v2rdm_sdp.jl` | Lower-bound SDP driver |
| **Document Compilation** | `/usr/bin/pdflatex` (2 passes each) | `paper/cpc_manuscript.pdf`, `paper/Ge64_AGATA_LOI_Revised.pdf` |
