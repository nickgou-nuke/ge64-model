# NuclearV2 (`ge64-model`) — Complete Theory, Lean 4 Formalization & User Guide

**Repository:** `/home/goutev/ge64-model` (`NuclearV2`, Julia `>= 1.10`)  
**Formal Companion:** `/home/goutev/repos/info-geometry-lean-v4.36.0` (Lean `v4.36.0` + Mathlib)

This guide documents every nuclear structure, collective motion, continuum, reaction, decay, and experimental-spectroscopy calculation supported by **`NuclearV2`**, together with the underlying mathematical physics and the **parallel Lean 4 formalizations** that certify the algebraic and analytic invariants.

---

## 1. Architecture: Parallel Lean 4 Spine & Julia Computational Stack

Every core layer of `NuclearV2` pairs a machine-checked Lean 4 module (verified with zero `sorry`, zero `admit`, and standard axioms `[propext, Classical.choice, Quot.sound]`) with an executable Julia module:

| Physics / Algebraic Layer | Lean 4 Canonical Module (`info-geometry-lean-v4.36.0`) | Julia Module (`NuclearV2` / `ge64-model`) |
| :--- | :--- | :--- |
| **1. Core Numerics, Dual AD & CRT** | `Nuclear/DualFAMContourCayleyBridge.lean`, `Canonical/OzakiIICRTExactness.lean` | `CoreNumerics`, `DualNumbers`, `GarnerCRT`, `Ozaki2` (`ext/NuclearV2CUDAExt.jl`) |
| **2. Covariant EDF, HvH & Uehling QED** | `Nuclear/DensityDependentHvHRearrangement.lean`, `Physics/UehlingVacuumPolarizationBridge.lean` | `DensityDependentRMF` (v2), `RelativisticEDF` (v1), `uehling_coulomb_isb_gb10.jl` |
| **3. 4N Nambu–Krein, Cranking & Blocking** | `Nuclear/RelativisticNambuPeirceKreinRHB.lean`, `Nuclear/IsospinNambuFourBlockDoubling.lean` | `TimeOddBlockingPnRHB` (v2), `TimeOddBlocking` (v1), `ProtonNeutronRHB0NuBB` |
| **4. 5DCH Collective & Cayley–IMSRG** | `Nuclear/Collective5DCHMetricPositivity.lean`, `Nuclear/CayleyImsrgDiscreteMetriplecticBridge.lean` | `Collective5DCH` (v2), `FiveDCHPipeline` (v1) |
| **5. Continuum & Rigged Hilbert Space** | `Nuclear/BerggrenKreinCompleteness.lean` | `BerggrenGamowBasis` (v2), `BerggrenGamow` (v1) |
| **6. Chirality, Majorana Stars & QGT** | `Nuclear/MajoranaCelestialHolographyBridge.lean`, `Nuclear/FiveGradedTransferObservables.lean` | `TriaxialPRM2P`, `MajoranaQGTDiagnostics`, `MajoranaCelestialHolography` |
| **7. Reactions, Transfer, EM & Stopping** | `Nuclear/FiveGradedTransferSumRules.lean`, `Nuclear/DoubleBetaGamowTellerTripotentBridge.lean` | `DWBAOpticalSolver`, `ReactionDWBACurrents`, `EMTransitions`, `Stopping`, `ExportAndCLI` |
| **8. Shell Model, AMP+GCM & Audits** | `OperatorAlgebra/ModularTimescaleDuality.lean`, `Nuclear/AndreevKleinHawkingHorizonBridge.lean` | `ShellModel`, `amp_gcm_3d_engine.jl`, `AndreevKleinHawkingHorizon`, `NuclearTDualityAudit`, `AuditCorrectedArchetypes` |

---

## 2. Quick Start, Installation & Testing

### 2.1 Loading the Package (CPU & Optional GPU)
`CUDA` is an optional weak dependency (`[weakdeps]` in `Project.toml`). CPU users can instantiate and run everything without CUDA drivers or CUDA.jl:

```julia
using Pkg
Pkg.activate("/home/goutev/ge64-model")
using NuclearV2
```

If `CUDA` is loaded in your environment, `NuclearV2CUDAExt` activates automatically and `Ozaki2.gpu_available()` returns `true` when `libozaki2_crt.so` and a functional GPU are present.

### 2.2 Running the Unified Test Suites
```bash
# Full package test suite (unit tests, promoted modules, R1-R6, v2 acceptance & Gate-2 probes)
julia --project=. test/runtests.jl

# Fast CPU smoke suite (also run in GitHub CI)
JULIA_SMOKE_CPU_ONLY=1 julia --project=. test/smoke.jl

# Python Racah Clebsch-Gordan & Alaga suite
python3 -m unittest test_alaga_rule.py

# Epistemic manifest & report staleness verifier
python3 epistemic_compile_verify.py
```

---

## 3. Calculation Modules: Theory, Lean 4 Formalization & How to Run

---

### A. Covariant Density Functional Theory (DD-PC1, DD-ME2, PC-PK1, NL3) & 3N Monopoles

#### Theory
In covariant DFT, nucleons obey the stationary Dirac–Hartree–Bogoliubov (RHB) equations with scalar $S(\mathbf{r})$ and vector $V(\mathbf{r})$ self-energies generated either by meson exchange ($\sigma, \omega, \rho$, with nonlinear self-couplings in NL3 or density-dependent vertices $\Gamma_m(\rho_v)$ in DD-ME2) or by contact/derivative point couplings (DD-PC1, PC-PK1). Density-dependent vertices introduce a **rearrangement potential**:
$$\Sigma_R(\rho_v) = \frac{\partial \Gamma_\sigma}{\partial \rho_v}\rho_s \sigma + \frac{\partial \Gamma_\omega}{\partial \rho_v}\rho_v \omega^0 + \frac{\partial \Gamma_\rho}{\partial \rho_v}\rho_{tv}\rho^0$$
which is mandatory for thermodynamic consistency—specifically the **Hugenholtz–Van Hove (HvH) theorem**, equating the nuclear-matter Fermi energy $\varepsilon_F(\rho)$ to the energy per nucleon $E/A(\rho)$ at saturation $\rho_{\mathrm{sat}}$ where $P = 0$.

#### Lean 4 Formalization (`DensityDependentHvHRearrangement.lean` & `UehlingVacuumPolarizationBridge.lean`)
- `DDPointCouplingFunctional`, `DDMesonExchangeFunctional`: Formalize the density-dependent scalar/vector/isovector couplings and energy densities $\mathcal{E}(\rho)$.
- `hasDerivAt_ddpcEnergyDensity` & `hasDerivAt_ddmeEnergyDensity`: Machine-checked `HasDerivAt` proofs that the exact derivative $d\mathcal{E}/d\rho$ equals the single-particle potential **including** `ddpcRearrangement` / `ddmeRearrangement`, proving the HvH rearrangement identity algebraically.
- `UehlingVacuumPolarizationBridge.lean`: Certifies the 1-loop QED Uehling spectral weight positivity (`uehlingWeight_pos`), spatial monotonicity (`uehlingIntegrand_antitone_in_r`), and running fine-structure ODE (`hasDerivAt_alphaRunning`).

#### How to Run in Julia
```julia
using NuclearV2
const RMF = NuclearV2.DensityDependentRMF

# 1. Nuclear-matter Equation of State & Hugenholtz-Van Hove check
p_pc1 = RMF.ddpc1_default()
eos = RMF.nm_eos(p_pc1, 0.152)                 # (E_per_A, P, K_inf, J_sym, L_sym)
hvh = RMF.verify_hvh_consistency(p_pc1)         # checks |E_F - E/A| at P = 0

# 2. Spherical DD-RMF + Separable TMR Pairing (G=728 MeV fm^3, a=0.644 fm)
res = RMF.solve_spherical_dd_rmf(32, 32; functional=:DDPC1, N_ho=12, pairing=:TMR)
println("64Ge E_tot = $(res.E_tot) MeV, r_ch = $(res.r_ch) fm, converged = $(res.converged)")

# 3. Data-driven 3N NO2B monopole shifts from KSHELL .snt files (v1 RelativisticEDF)
const EDF = NuclearV2.RelativisticEDF
shift = EDF.compute_no2b_monopole_shifts("Ge64_Ca40core_chiEFT.snt", "Ge64_Ca40core_chiEFT_2n3n.snt", occ_vec)
```
> **Convention Note:** For NL3 spherical, axial, and 3D RHB (which use exact Talmi–Moshinsky TMR tables rather than the smeared approximation in `DensityDependentRMF`), run the standalone drivers `dirac_walecka_tmr_separable_rhb_gb10.jl`, `dirac_walecka_cylindrical_tmr_rhb_gb10.jl`, or `dirac_walecka_triaxial_3d_nl3_tmr_gb10.jl`. For `compute_no2b_monopole_shifts`, `RelativisticEDF` computes genuine `.snt` differences, whereas `DensityDependentRMF`'s analytical NO2B helper uses empirical isospin/spin-orbit factors.

---

### B. Time-Odd Currents, Cranking, Blocking & 4N Nambu pn-RHB

#### Theory
When time-reversal symmetry is broken by cranking ($\boldsymbol{\omega}\cdot\mathbf{J}$) or odd-$A$/odd-odd quasiparticle blocking, spatial baryon/isospin currents $\mathbf{j}(\mathbf{r})$ and spin densities $\mathbf{S}(\mathbf{r})$ become nonzero and feed back into the vector potential $\mathbf{V}_{\mathrm{odd}}$.  
In the full proton–neutron $4N \times 4N$ Nambu–Gor'kov space, the generalized density $\mathcal{R}$ satisfies:
$$\mathcal{R}^\dagger = \mathcal{R}, \qquad \mathcal{R}^2 = \mathcal{R}, \qquad \mathrm{Tr}\,\mathcal{R} = 2N, \qquad C^\dagger \mathcal{R}^T C = I - \mathcal{R}$$
where $T=1$ ($\Delta_{pp}, \Delta_{nn}, \Delta_{pn}^{T=1}$) and $T=0$ ($\Delta_{pn}^{T=0}$) pairing channels live in the off-diagonal blocks.

#### Lean 4 Formalization (`IsospinNambuFourBlockDoubling.lean` & `RelativisticNambuPeirceKreinRHB.lean`)
- `IsospinNambuFourBlockDoubling.lean`: Formalizes `blockConj4`, `matConj_matConj`, and particle–hole conjugation invariance across the 4-block $(p\uparrow, p\downarrow, n\uparrow, n\downarrow)$ Nambu carrier.
- `RelativisticNambuPeirceKreinRHB.lean`: Defines the Krein–Peirce projectors `pPP, pMP, pPM, pMM`, proving `peirce4_ortho` and `peirce4_complete` ($\sum P_{ab} = I$).

#### How to Run in Julia
```julia
using NuclearV2
const TO = NuclearV2.TimeOddBlockingPnRHB

# 1. Self-consistent cranked time-odd RMF on an active Kramers space
to_res = TO.solve_cranked_time_odd_rmf(h0_p, h0_n, Jx_p, Jx_n, z_act, n_act;
                                       omega_crank=0.20, g_to_ome=0.05, g_to_rho=0.02)

# 2. Odd-A quasiparticle blocking (with number-parity flip)
blk_res = TO.solve_blocked_odd_hfb(h_sp, V_pair, N_target; species=:neutron)

# 3. 4N x 4N T=0 + T=1 pn-HFB
pn_res = TO.solve_pn_4n_hfb(hp, hn, V_T1, V_T0, Z_val, N_val; g_T1=0.90, g_T0=1.15)
chk = TO.pn_nambu_symmetries_check(pn_res.R)   # checks R^2=R, R'=R, PH symmetry
```

---

### C. 5D Collective Hamiltonian (5DCH), Dual-Number FAM & Cayley–IMSRG

#### Theory
Large-amplitude quadrupole collective motion in $(\beta_2, \gamma)$ is governed by the Pauli–Podolsky quantized 5D Bohr Hamiltonian:
$$\hat{H}_{\mathrm{coll}} = -\frac{\hbar^2}{2\sqrt{w\,r^3}}\sum_{\mu\nu}\partial_\mu\left(\sqrt{w\,r^3}\,B_{\mu\nu}^{-1}\partial_\nu\right) + \frac{1}{2}\sum_{\kappa=1}^3 \frac{\hat{I}_\kappa^2}{\mathcal{J}_\kappa(\beta_2,\gamma)} + V_{\mathrm{PES}}(\beta_2,\gamma)$$
with volume element $\sqrt{G} \propto \beta_2^4 |\sin 3\gamma| \sqrt{(B_{\beta\beta}B_{\gamma\gamma}-B_{\beta\gamma}^2)\mathcal{J}_1\mathcal{J}_2\mathcal{J}_3}$.  
Vibrational mass parameters $B_Q = M_{-1}^{-1} M_{-3} M_{-1}^{-1}$ and Thouless–Valatin moments of inertia $\mathcal{J}_\kappa$ are computed via **Dual-number Finite-Amplitude Method (Dual-FAM)** using nilpotent dual numbers $\varepsilon^2 = 0$ (`Dual64`) to obtain exact linear-response derivatives without finite-difference step tuning.

#### Lean 4 Formalization (`Collective5DCHMetricPositivity.lean`, `DualFAMContourCayleyBridge.lean`, `CayleyImsrgDiscreteMetriplecticBridge.lean`)
- `Collective5DCHMetricPositivity.lean`: Proves `bohrInertias_pos_on_sextant` ($\mathcal{J}_\kappa > 0$ on $0 < \gamma < \pi/3$) and `sin_three_mul_eq` / `triple_sin_bohr_product` linking the three Bohr sine factors to $\sin(3\gamma)$.
- `DualFAMContourCayleyBridge.lean`: Formalizes the exact dual-number ring (`dual_eps_sq`) and contour-projector idempotency (`feast_subspace_projector_idem`).
- `CayleyImsrgDiscreteMetriplecticBridge.lean`: Proves `cayley_unitary_star_eq_one`, `cayley_imsrg_flow_preserves_idem`, `discrete_metriplectic_energy_conserved` ($\Delta H = 0$), and `discrete_metriplectic_entropy_nonneg` ($\Delta S \ge 0$).

#### How to Run in Julia
```julia
using NuclearV2
const C5 = NuclearV2.Collective5DCH

# 1. Build an Inglis-Belyaev surface (pass external PES/HFB via build_5dch_surface,
#    or use build_default_5dch_surface for analytic benchmark testing)
b2_grid = collect(range(0.05, 0.45; length=8))
g_grid  = collect(range(5.0, 55.0; length=7))
surf = C5.build_default_5dch_surface(64, b2_grid, g_grid; beta_min=0.25, gamma_min_deg=26.0)

# 2. Solve 2D Q1-FEM + D2-symmetric rotor across spins I = [0, 2, 4]
res5d = C5.solve_5dch_2d(surf, [0, 2, 4]; A_mass=64, n_states=3)
be2   = C5.compute_5dch_be2(res5d, surf, 2, 1, 0, 1)   # B(E2; 2+_1 -> 0+_1) in e^2 fm^4
```
> **Convention Note:** `FiveDCHPipeline` (v1) uses $B = \frac{1}{2} M_{-1}^{-1} M_{-3} M_{-1}^{-1}$ (summing $i > j$), whereas `Collective5DCH` (v2) sums $a \ne b$ without the $1/2$ factor.

---

### D. Weakly Bound & Continuum Nuclei (Berggren–Gamow Basis)

#### Theory
Near the drip lines, bound states ($k = i\kappa$, $\kappa > 0$), decaying Gamow resonances ($k_n = \alpha_n - i\beta_n$, $E_n = \hbar^2 k_n^2/(2\mu) = E_r - i\Gamma/2$ with $\Gamma = -2\,\mathrm{Im}\,E$), and non-resonant continuum states along a complex contour $L^+$ form a **Berggren completeness relation**:
$$\sum_{b \in B} |\psi_b\rangle\langle \tilde{\psi}_b| + \sum_{r \in R(L^+)} |\psi_r\rangle\langle \tilde{\psi}_r| + \int_{L^+} dk\, |\psi(k)\rangle\langle \tilde{\psi}(k)| = \mathbb{I}$$
using the **non-conjugated** c-inner product $(\phi | \psi)_c = \int_0^\infty \phi(r)\psi(r)\,dr$ regularized by Exterior Complex Scaling (ECS, $r \to R_0 + (r - R_0)e^{i\theta}$).

#### Lean 4 Formalization (`BerggrenKreinCompleteness.lean`)
- `BerggrenThreeSectorResolution`: Formalizes the 3-sector $(B, R, C)$ idempotent decomposition ($P_B^2 = P_B$, $P_B P_R = 0$, $P_B + P_R + P_C = I$).
- `berggren_biorthogonal_of_distinct_eigenvalues`, `resolution_mulVec_complete`, `hamiltonian_sector_split`: Prove c-biorthogonality for complex-symmetric $H^T = H$ and exact sector completeness.

#### How to Run in Julia
```julia
using NuclearV2
const BG = NuclearV2.BerggrenGamowBasis

ws = BG.WoodsSaxonParams(52.0, 6.5, 1.25, 0.65, 939.0 * 64/65, 32, 0, 1, 3)
poles = BG.find_bound_and_gamow_poles(ws; k_re_range=(0.05, 1.5), k_im_min=-0.45, R_max=15.0)

verts = ComplexF64[0.0, 0.15 - 0.25im, 0.70 - 0.25im, 0.85 + 0im, 2.2 + 0im]
contour = BG.build_berggren_contour(verts; n_per_seg=12, theta_ecs=0.35, R_max=15.0)
basis = BG.build_berggren_basis(ws, contour; include_gamow=true, n_r=200)
comp = BG.verify_berggren_completeness(basis, r -> r^(ws.l + 1) * exp(-0.18 * r^2) + 0im)
```

---

### E. Shell Model `.snt`, 3D AMP+GCM & Ozaki-II CRT Acceleration

#### Theory & Usage
- **Shell-Model `.snt` → m-scheme (`ShellModel`):** Reads KSHELL J-scheme interactions and converts to antisymmetrized m-scheme 2-body matrix elements $V_{pqrs}$ using exact Racah Clebsch–Gordan recoupling, verifying $V_{pqrs} = -V_{qprs} = V_{rspq}$ and J-scheme round-trip accuracy.
- **Ozaki-II CRT Matrix Multiplication (`Ozaki2`):** Splits `Float64` matrices into `INT8` slices modulo 15/16 coprime moduli `[256, 255, ..., 191]`, multiplies via Tensor Cores (or CPU emulation when `force_ozaki=true`), and reconstructs `Float64` via Garner's Chinese Remainder Theorem (`GarnerCRT`).
- **3D AMP+GCM (`amp_gcm_3d_engine.jl`):** Performs angular-momentum & parity projection using Wigner $d^J_{MK}(\beta)$, Parlett–Reid Pfaffian overlaps, and Hill–Wheeler generalized eigenvalue solves.

```julia
using NuclearV2

# 1. Load KSHELL .snt into m-scheme
snt = ShellModel.load_snt_mscheme("Ge64_Ni56core_fpg92.snt"; A_target=64)

# 2. Exact Ozaki-II CRT GEMM (CPU BLAS fallback by default; force_ozaki=true for CPU CRT)
C = zeros(64, 64)
Ozaki2.ozaki2_gemm!(C, randn(64, 64), randn(64, 64); backend=:auto, force_ozaki=true)
```

---

### F. Nuclear Chirality (PRM), Majorana Constellations & QGT

#### Theory
In odd-odd triaxial nuclei (e.g., $^{134}\mathrm{Pr}$ with $\pi 0h_{11/2} \otimes \nu 0h_{11/2}^{-1}$), mutually perpendicular proton, neutron, and core angular momenta $(\mathbf{j}_p, \mathbf{j}_n, \mathbf{R})$ form left/right-handed triads, producing nearly degenerate $\Delta I = 1$ doublet bands and odd-even staggering in $B(M1)/B(E2)$.  
A spin-$I$ eigenstate $|\Psi_I\rangle = \sum_{K=-I}^I C_K |I, K\rangle$ maps bijectively via the **Majorana polynomial**
$$P_\Psi(z) = \sum_{K=-I}^I (-1)^{I-K} \sqrt{\binom{2I}{I-K}}\, C_K\, z^{I+K}$$
to $2I$ stars on $\mathbb{CP}^1 \cong S^2$. Coplanarity on a great circle (planar rotation) vs. 3D aplanarity $\chi_{\mathrm{Maj}}$ and the Pancharatnam–Berry phase $\gamma_B = \pi \pmod{2\pi}$ distinguish planar from genuine 3D chiral eigenstates.

#### Lean 4 Formalization (`MajoranaCelestialHolographyBridge.lean` & `FiveGradedTransferObservables.lean`)
- `MajoranaCelestialHolographyBridge.lean`: Proves `majoranaPoly_vietaKet_eq_majoranaStarPoly`, logarithmic derivative `majoranaPoly_vietaKet_logDeriv`, and residue theorem `majoranaPoly_vietaKet_circleIntegral`.
- `FiveGradedTransferObservables.lean`: Formalizes `single_transfer_chain_eq_pair_transfer` and `chiral_bm1_be2_staggering_selection` for $\Delta I = 1$ $B(M1)/B(E2)$ staggering.

#### How to Run in Julia
```julia
using NuclearV2

# 1. Solve 2-quasiparticle triaxial Particle-Rotor Model
res_prm = TriaxialPRM2P.solve_triaxial_prm_2p(14; gamma_deg=27.0, J_axes=(12.2, 38.7, 10.7))

# 2. Extract Majorana stars & SO(3)-invariant multipoles (T1..T4)
stars = MajoranaQGTDiagnostics.majorana_stars(2.0, psi_J2).stars_S2
mult  = MajoranaQGTDiagnostics.constellation_multipoles(stars)
```

---

### G. Transfer Reactions (DWBA), EM Rates, ZBL Stopping & RIPL-3 / ENSDF Export

#### Theory & Usage
- **Optical Model & DWBA (`DWBAOpticalSolver`, `ReactionDWBACurrents`):** Computes Koning–Delaroche (nucleon), Daehnick (deuteron), and Pang GDP08 ($^3\mathrm{He}/t$) optical potentials, Coulomb Steed functions $F_\ell, G_\ell$ (Wronskian $|F'G - FG' - 1| < 10^{-12}$), and DWBA differential cross sections $d\sigma/d\Omega$.
- **EM Transitions (`EMTransitions`):** Weisskopf single-particle units $B_W(E\lambda), B_W(M\lambda)$, transition rates $\lambda(E\lambda), \lambda(M\lambda)$, partial lifetimes, exact Racah CG, and Alaga factors.
- **ZBL Stopping & DSAM (`Stopping`):** Universal ZBL nuclear stopping (with full $Z_1^{0.23}+Z_2^{0.23}$ screening) + LSS electronic stopping and RK4 DSAM attenuation factor $F(\tau)$.

```julia
using NuclearV2

# 1. Optical scattering & DWBA transfer
omp_in  = DWBAOpticalSolver.daehnick_deuteron_omp(16.0, 64, 32)
omp_out = DWBAOpticalSolver.koning_delaroche_omp(14.0, 65, 32; is_proton=true)
sc = DWBAOpticalSolver.solve_optical_scattering(omp_out, 14.0, 1, 1, 65, 32)

# 2. EM rates & Alaga factors
bw = EMTransitions.weisskopf_E(2, 64)
rate = EMTransitions.rate_E(2, 0.902, 20.0 * bw)
alaga = EMTransitions.alaga_factor(2, 0, 2, 0, 0)

# 3. ZBL Stopping & DSAM F(tau)
f_tau = Stopping.dsam_attenuation_factor(0.612, 49.0, 32, 64.0, 79, 197.0, 19.32)
```

---

### H. Double-Beta Decay ($0\nu\beta\beta$ / $2\nu\beta\beta$)

#### Theory & Lean 4 (`DoubleBetaGamowTellerTripotentBridge.lean`)
In the 5-graded tripotent Kantor decomposition ($[J, X_q] = q X_q$, $q \in \{-2,-1,0,+1,+2\}$), single $\beta^\pm$ transitions sit in `gradeP1`/`gradeM1`, intermediate $1^+$ states in $^{76}\mathrm{As}$ sit in `grade0`, and $0\nu\beta\beta$/$2\nu\beta\beta$ operators sit in `gradeP2`:
- `twoNuBB_resolvent_eq_gradeP2` & `zeroNuBB_closure_eq_gradeP2`: Prove the exact algebraic closure $T_{+1} P_0 T_{+1} = T_{+2}$.
- `ProtonNeutronRHB0NuBB.compute_0nubb_nme_with_2bc_and_contact` evaluates $M^{0\nu} = M_{\mathrm{GT}} - (g_V/g_A)^2 M_F + M_T + M_{\mathrm{2BC}} + M_{\mathrm{contact}}$ with Menéndez–Gazit–Schwenk 2BC quenching and `rg_evolve_g_nu_nn` contact running. For full multipole $pn$-QRPA on $^{76}\mathrm{Ge} \to {}^{76}\mathrm{Se}$ with Argonne/Jastrow SRC, run `double_beta_76ge_rhb_pnqrpa_gb10.jl`.

---

### I. Horizon Scattering & Audited Archetypes

- **`AndreevKleinHawkingHorizon`:** Genuine 4×4 BTK Andreev reflection (`solve_btk_scattering` with current conservation $|R_N + R_A + T_{\mathrm{qp}} - 1| < 10^{-12}$), Beenakker SNS bound states, Dirac Klein step, and Jackiw–Rebbi lattice zero modes (`Nuclear/AndreevKleinHawkingHorizonBridge.lean`).
- **`NuclearTDualityAudit` & `AuditCorrectedArchetypes`:** Verified CPU benchmarks for Bogoliubov–Krein, rotor–vibrator Hodge duality, Banks–Zaks two-loop windows, and colimit gap counterexamples (`OperatorAlgebra/ModularTimescaleDuality.lean`).

---

## 4. End-to-End TOML CLI (`run_v2_cli.jl` & `ExportAndCLI`)

To run the integrated R1–R6 pipeline from a TOML configuration and export RIPL-3, 80-column ENSDF cards, and CSV tables:

```bash
julia --project=. run_v2_cli.jl examples/ge64_v2_demo.toml
```

Or programmatically:
```julia
using NuclearV2
res = NuclearV2.ExportAndCLI.run_v2_cli("examples/ge64_v2_demo.toml"; output_dir_override="runs/my_run")
```
This executes:
1. **R1** (`solve_spherical_dd_rmf` + HvH diagnostic + NO2B monopole shifts using RMF $v_p^2$),
2. **R2** (`solve_cranked_time_odd_rmf` + `solve_pn_4n_hfb` seeded from R1 RMF active Kramers levels and $\Delta$),
3. **R3** (`solve_5dch_2d` + `compute_5dch_be2`),
4. **R4** (`find_bound_and_gamow_poles` + `build_berggren_basis` + completeness check),
5. **R5a/b** (`compute_dwba_cross_section` + `compute_0nubb_chiral_2b_and_contact` on R1 $\rho_v$),
6. **R6b** (`export_ripl3_levels`, `export_ensdf_cards`, `export_ensdf_csv` with RMF-derived $S_n, S_p$, validated by `validate_ripl3_file` and `validate_ensdf_cards`).

---

## 5. Repository Layout Summary

- `src/` — Canonical `NuclearV2` package (`Core/`, `Algebra/`, `Ozaki2/`, `EDF/`, `Cranking/`, `Collective/`, `Continuum/`, `Reactions/`, `NambuPN/`, `ShellModel/`, `Transitions/`, `v2/`).
- `ext/` — `NuclearV2CUDAExt.jl` (weak-dependency GPU extension).
- `test/` — `Pkg.test()` entry (`test/runtests.jl`, `996/996` passing), `test/smoke.jl`, `test/unit/`.
- `tests/` — Individual R1–R6, v2 acceptance, Gate-2 challenger probes, and audit suites.
- `scripts/demos/` — Standalone algebraic-identity and demo scripts separated from the package root.
- `examples/` — Sample TOML configurations (`ge64_v2_demo.toml`).
- `data/` — AME/ENSDF CSV reference tables.
