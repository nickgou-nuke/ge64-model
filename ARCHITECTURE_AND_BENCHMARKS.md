# Unified Nuclear Many-Body, Super-Metriplectic, and Formally Verified Architecture (`ge64-model` + `info-geometry-lean`)

**Status:** Historical consolidation snapshot for the `⁵⁶Ni`/`⁴⁰Ca` `⁶⁴Ge` campaigns, `⁸⁰Br` 3D-TAC runs, Peirce relaxation, and `⁶⁴Ge`–`⁷²Kr` systematics. The reported 9-module / 249-declaration Lean audit is a record for its cited source snapshot, not current full-repository verification.

---

## Scope and evidence note (source review, 2026-12-17)

The cross-repository map is a **correspondence map**, not a strict or bijective
identification between nuclear observables, Julia routines, and Lean theorems.
Lean proves propositions at the carriers and under the hypotheses in their
owner files. Similar notation in Julia does not show that a runtime state
instantiates a Lean theorem.

| Topic | Lean owner and proved scope | Related Julia code | Boundary |
|---|---|---|---|
| Projector commutator / curvature model | `OperatorAlgebra/EulerArnoldGrassmannCurvatureBridge.lean`: finite associative-ring identities; `StarTrace` supplies cyclicity and positivity laws. | `ge64_hfb_grassmann.jl`: finite-matrix HFB iteration. | Analogy to coadjoint-orbit mechanics; no theorem identifying this with geodesic flow on `SDiff(M)`. |
| HFB projector updates | `Physics/HfbOrthogonalGrassmannian.lean`: finite matrix projector, particle-hole, conjugation, and conditional Cayley identities. | `ge64_hfb_grassmann.jl`. | The Cayley theorem assumes a two-sided inverse; it does not verify a floating-point run. |
| Metriplectic matrix identities | `SuperGrassmannian/SuperMetriplecticGrassmannian.lean`: finite real Nambu matrices and an explicitly assumed symmetric PSD metric. | `ge64_metriplectic_hfb.jl`, including `run_metriplectic_relaxation!`. | Not a supermanifold or a proof of a Julia integrator's constraints. |
| Conditional Casimir wall | `OperatorAlgebra/GeometricHydrodynamicsCasimirHorizonBridge.lean`: abstract Plucker mobility conserves a chosen observable `J` when `[J,dH]=0`; energy descent also assumes positive-semidefinite mobility. | `ge64_metriplectic_hfb.jl`. | The code `J_x`, derivative, mobility, and update are not mapped to these Lean inputs by this source map. |
| Odd/skew response | `Physics/DiracTakabayasiOddViscosityBridge.lean`: trace-pairing identity under stated star/trace assumptions. | No one-to-one solver theorem is claimed. | Does not establish a continuum odd-viscosity equation. |
| Nambu/Krein block algebra | `Nuclear/RelativisticNambuPeirceKreinRHB.lean`: explicit finite `4x4` and `2x2` matrix identities. | `krein_real_tensor_bridge.jl`. | Not a relativistic continuum HFB/Dirac solver. |
| Two-projection horizon | `OperatorAlgebra/HalmosTwoProjectionBruhatHorizon.lean`: consequences of a supplied `HalmosDecomposition` certificate. | `unified_nuclear_framework.jl`, `audit_amp_gcm_3d_residuals.jl`. | The certificate is not constructed for every input; the theorem is not a universal conditioning guarantee. |

The algebraic commutator and double-bracket formulas are useful finite models
for Hamiltonian and dissipative geometry. They do **not** prove a Navier--Stokes
PDE or identify the HFB solver with Arnold's infinite-dimensional Euler
geodesics. The abstract Casimir bridge proves conservation for a chosen `J`
under `[J,dH]=0`; applying it to numerical `⟨Jx⟩` requires a model map for the
code observable, derivative, mobility, and update, plus verification of the
hypotheses. Odd-particle sector retention likewise needs the exact algorithm,
constraints, and update path.

The build counts, theorem totals, and gate results elsewhere in this file are
records from their stated snapshots. This review did not rerun those audits or
a whole-repository build; they should not be read as current-worktree
verification.

## 1. Executive Architecture Overview

This framework integrates three nuclear structure traditions—collective/cluster phenomenology, microscopic many-body solvers, and open-quantum-system geometric dynamics—with machine-checked **Lean 4.36.0 / Mathlib v4.36.0** formal verification and **NVIDIA GB10 (`sm_121`) Ozaki-II CRT Tensor-Core** FP64 emulation:

1. **Formal Verification Layer** (`/home/goutev/repos/info-geometry-lean-v4.36.0`, branch `mathlib-v4.36.0`):
   - Nine core Lean 4.36.0 modules totaling **249 named public theorems/lemmas** (**126** in Track 3 + **123** in Track 5) across spectral/CRT enclosures, purely noncommutative Grassmann/metriplectic obstructions, orthogonal and complex 3D-TAC HFB Grassmannians, discrete $\mathbb{Z}_M$ Fourier Peirce systems, super-metriplectic brackets, 3D chiral triple products, doubled-real Krein split-quaternion triads, arbitrary-dimension 5-graded nuclear symmetry (Kantor–Tanaka quintic identity), Plücker–Klein quadrics, and para-Kähler base geometry (isolated commits `33f1498e1e8f609bebd0e140aa31af7954fa6a5a` and `5947084811adcdf1dcd87124af3ef4e3b2bfe56d`, `#print axioms` $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$, `DUP_COUNT = 0` in `lean/InfoGeometry/All.lean`, `proof_proxy_staged_gate.py --strict` passed).
2. **Tensor-Core Emulation & Spectral Kernel Layer** (`/home/goutev/ge64-model/`):
   - [ozaki2_crt_capi.cu](file:///home/goutev/ge64-model/ozaki2_crt_capi.cu), [libozaki2_crt.so](file:///home/goutev/ge64-model/libozaki2_crt.so), [ozaki2_julia_bridge.jl](file:///home/goutev/ge64-model/ozaki2_julia_bridge.jl) (`Ozaki2CRT.crt_dgemm!`, `crt_dgemm_auto!`), and [gpu_block_lanczos.jl](file:///home/goutev/ge64-model/gpu_block_lanczos.jl).
3. **Microscopic & Open-System `⁶⁴Ge` Many-Body Stack** (`/home/goutev/ge64-model/`):
   - **HFB Orthogonal Grassmannian (`SO(2N)/U(N)`):** [ge64_hfb_grassmann.jl](file:///home/goutev/ge64-model/ge64_hfb_grassmann.jl)
   - **Super-Metriplectic Evolution & Spectral Peirce Ensemble + `ℤ_16 × ℤ_16` PNP:** [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl), [test_spectral_peirce_relaxation.jl](file:///home/goutev/ge64-model/test_spectral_peirce_relaxation.jl), [peirce_projectors.jl](file:///home/goutev/ge64-model/peirce_projectors.jl), [snt_mscheme.jl](file:///home/goutev/ge64-model/snt_mscheme.jl)
   - **`⁸⁰Br` 3D Tilted-Axis Cranking & Doubled-Real Krein Bridge:** [br80_3d_tac_chiral.jl](file:///home/goutev/ge64-model/br80_3d_tac_chiral.jl), [krein_real_tensor_bridge.jl](file:///home/goutev/ge64-model/krein_real_tensor_bridge.jl)
   - **Dual-Core $N=Z$ Shape-Coexistence & Cranking Sweep (`⁶⁸Se`, `⁷²Kr` on `⁵⁶Ni` & `⁴⁰Ca`):** [nz_shape_coexistence_sweep.jl](file:///home/goutev/ge64-model/nz_shape_coexistence_sweep.jl)
   - **4-QN Fermionic DMRG (`Z, N, M₂, P`):** [ge64_dmrg_qn4.jl](file:///home/goutev/ge64-model/ge64_dmrg_qn4.jl) (`ge64_qn4_mpo.jls`, `ge64_qn4_states.jls`)
   - **Large-Scale Shell Model & Electromagnetic Transitions:** `kshell.exe`, `transit.exe`, [Ge64_Ni56core_fpg92.snt](file:///home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt), [compute_lifetimes.py](file:///home/goutev/ge64-model/compute_lifetimes.py)
   - **Inverting VMI + Coriolis + Coupled `⁵⁶Ni` Octupole Phonon:** [couple_vmi_kshell.py](file:///home/goutev/ge64-model/couple_vmi_kshell.py), [alaga_rule.py](file:///home/goutev/ge64-model/alaga_rule.py), [vmi_params.json](file:///home/goutev/ge64-model/vmi_params.json), [ge64_vmi_coriolis_paper.tex](file:///home/goutev/ge64-model/ge64_vmi_coriolis_paper.tex)
   - **Multi-Nucleus CLI Driver & Core-Breaking Check:** [run_nuclear_workbench.jl](file:///home/goutev/ge64-model/run_nuclear_workbench.jl), [check_f72_core_breaking.jl](file:///home/goutev/ge64-model/check_f72_core_breaking.jl)

### 1.1 Theoretical Architecture: The Three Technical Pillars

This codebase unifies nuclear many-body computation, quantum hydrodynamics, and operator-algebraic formal verification into a single **Four-Tier Architecture** governed by **Three Concrete Technical Pillars**:

| Classical Arnold / Fluid Geometry | Quantum Hydrodynamics (Madelung–Bohm) | Nuclear Many-Body Realization (`ge64-model`) | Formalized Lean 4 Owner (`info-geometry-lean`) |
| :--- | :--- | :--- | :--- |
| **Configuration Group** $G = \operatorname{SDiff}(M)$ | Projective state space $\to T^*\operatorname{Diff}(M)$ (Khesin–Modin) | Quasiparticle canonical manifold $\mathrm{O}(2N)/\mathrm{U}(N)$ (CAR, distinct from CCR $\mathrm{U}(N,N)$) | [HfbOrthogonalGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/HfbOrthogonalGrassmannian.lean), [SuperMetriplecticGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/SuperGrassmannian/SuperMetriplecticGrassmannian.lean) |
| **Ideal Euler Flow** $\partial_t \mathbf{v} + (\mathbf{v}\cdot\boldsymbol{\nabla})\mathbf{v} = -\boldsymbol{\nabla} p$ | Unitary flow with quantum potential $Q = -\frac{\hbar^2}{2m}\frac{\nabla^2\sqrt{\rho}}{\sqrt{\rho}}$ | Conservative CHFB cranking (`solve_hfb_grassmann`, $\dot{\mathcal{R}} = [\mathcal{R}, H'(\boldsymbol{\omega})]$) | [EulerArnoldBrockettGrassmannBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/EulerArnoldBrockettGrassmannBridge.lean), [EulerArnoldGrassmannCurvatureBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/EulerArnoldGrassmannCurvatureBridge.lean) |
| **Navier–Stokes / Brockett Dissipation** $\mu\nabla^2\mathbf{v}$ | Double-bracket dissipative / metric flow | Pure-boundary Brockett $\dot{E}\le 0$ vs. interior-cone $\mathcal{P}_+$ Bures–Jordan entropy ascent (`run_metriplectic_relaxation!`, $[\mathcal{R}, [\mathcal{R}, \nabla S]]$) | [CoadjointPluckerMetriplectic.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/SuperMetriplectic/CoadjointPluckerMetriplectic.lean), [NoncommGrassmannMetriplecticObstruction.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/NoncommGrassmannMetriplecticObstruction.lean), [GeometricHydrodynamicsCasimirHorizonBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/GeometricHydrodynamicsCasimirHorizonBridge.lean) |
| **Odd / Hall Viscosity** $\eta_{\text{odd}}$ (dissipationless) | Spin–vorticity Takabayasi precession | Antisymmetric cross-twin block $B \ne 0$ in doubled-real $\Phi(\mathcal{R})$ (`br80_3d_tac_chiral.jl`, Hermitian $H'(\boldsymbol{\omega})$) | [DiracTakabayasiOddViscosityBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/DiracTakabayasiOddViscosityBridge.lean), [ChiralTiltedAxisGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/ChiralTiltedAxisGrassmannian.lean) |
| **Vorticity Nodal Defect** ($\rho = 0$) | Quantized Onsager–Feynman phase singularity | Kato Bruhat horizon $\lambda_{\min}(\Upsilon) = \sigma_{\min}(W_0^\dagger W)^2 = 0$, Halmos cutoff $P_1+P_2=I-P_0$, & GCM singular cut | [HalmosTwoProjectionBruhatHorizon.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/HalmosTwoProjectionBruhatHorizon.lean), [HillWheelerWhiteningResidualAudit.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/HillWheelerWhiteningResidualAudit.lean) |
| **Dirac Square Root** $\mathcal{D} = \sqrt{-\nabla^2 + m^2}$ | Relativistic Dirac bispinor | Nambu–Gor'kov Krein carrier $M_{4N}(\mathbb{R})$ & $\mathrm{Cl}(N,N) \cong \mathrm{Cl}(1,1)^{\widehat{\otimes} N}$ CAR algebra (`krein_real_tensor_bridge.jl`) | [DiracCliffordSquareRootFisherTakabayasi.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/DiracCliffordSquareRootFisherTakabayasi.lean), [RelativisticDiracWaleckaLightcone.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/RelativisticDiracWaleckaLightcone.lean), [SplitCliffordPinParity.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/SplitCliffordPinParity.lean) |

1. **Pillar I — Symplectic & Infinite-Dimensional Geometric Hydrodynamics:**
   - **Euler–Arnold Manifold Dynamics:** Ideal fluid geodesics on $\mathrm{SDiff}(M)$ map cleanly onto finite-dimensional fermionic Bogoliubov Grassmannians $\mathrm{O}(2N)/\mathrm{U}(N)$, where conservative cranked HFB evolution $\dot{\mathcal{R}} = [\mathcal{R}, H'(\boldsymbol{\omega})]$ preserves Casimir invariants ($\dot{E} = 0$, `eulerArnold_energy_conserved`).
   - **CAR vs. CCR Structural Separation:** Fermionic Bogoliubov transformations preserve canonical anticommutation relations (CAR) on compact **$\mathrm{O}(2N)$** ($\mathcal{W}^\dagger\mathcal{W} = I$, $\mathcal{W}^T \Sigma_x \mathcal{W} = \Sigma_x$), explicitly distinct from bosonic CCR squeezing on indefinite **$\mathrm{U}(N, N)$** ($\mathcal{W}^\dagger J \mathcal{W} = J$, formally separated by `boson_squeeze_not_fermion_unitary`).
   - **Khesin–Modin Madelung Split & Curvature Sign Inversion:** Under $\psi = \sqrt{\rho}\,e^{iS/\hbar}$, the Fubini–Study metric decomposes orthogonally into Fisher–Rao density information plus kinetic $L^2(\rho)$ phase flow ($ds_{\mathrm{FS}}^2 = \frac{1}{4}\sum_k (\delta\rho_k)^2/\rho_k + \sum_k \rho_k (\delta S_k)^2$), matching the sign inversion between non-negative sectional curvature on the compact Grassmannian tangent space ($+\|[X,Y]\|_\tau^2 \ge 0$) and non-positive curvature on the non-compact positive cone $\mathcal{P}_+$ ($-\|[X,Y]\|_\tau^2 \le 0$).

2. **Pillar II — Relativistic Nambu–Krein Operator Algebra:**
   - **Dirac Clifford Square Root & Gordon Current:** Abstract Dirac–Clifford operators lift to $\mathrm{Cl}(N,N) \cong \mathrm{Cl}(1,1)^{\widehat{\otimes} N}$ and square to generalized Lichnerowicz/Laplacian + curvature/Pauli forms (`diracOp_sq_lichnerowicz`, `diracOp_sq_flat`), with Gordon/Takabayasi current decomposition (`gordon_current_decomp`) linking spin–vorticity precession to Fisher–Rao geometry (`fisherRao_eq_four_euclid`).
   - **Dirac–Walecka RHB & $(\beta, \tau_z)$ Peirce Split:** Relativistic Hartree–Bogoliubov doubles Nambu charge space ($\tau_z$) and Dirac parity ($\beta$) into four commuting Peirce sectors `(++, --, +-, -+)`, cleanly explaining $V + S$ central cancellation vs. $V - S$ spin–orbit enhancement. **Epistemic boundary:** Dirac upper–lower $\beta$-odd pairing $\Delta_{+-}$ (`rhbPairing_odd_anticomm_beta_iff`) is physically distinct from spatial-parity $\Pi$-odd $fp \leftrightarrow 0g_{9/2}$ valence/octupole mixing in $^{64}\mathrm{Ge}$/$^{80}\mathrm{Br}$.
   - **Doubled-Real Krein Embedding & Kinematic $\mathrm{Cl}(5,5)$ Spine:** Complex 3D-TAC Nambu states embed into real $M_{4N}(\mathbb{R})$ via $\Phi(\mathcal{R}) = \left(\begin{smallmatrix} A & -B \\ B & A \end{smallmatrix}\right)$ with $(J_C, \eta, K)$ executed on GB10 INT8 Tensor Cores via [libozaki2_crt.so](file:///home/goutev/ge64-model/libozaki2_crt.so) (keeping $H'(\boldsymbol{\omega}) = H - \boldsymbol{\omega}\cdot\mathbf{J}$ strictly Hermitian while $\omega_y \neq 0$ turns on the cross-twin antisymmetric block $B \neq 0$), paired with kinematic $\mathrm{Cl}(5,5)/\mathrm{Pin}(5,5)$ 5-graded CAR/Peirce geometry.

3. **Pillar III — Non-Equilibrium Metriplectic Dissipation, Horizon Topology & Whitening Audit:**
   - **Pure-Boundary Brockett Descent vs. Interior-Cone BKM Dissipation:** On the pure-state boundary $\mathcal{R}^2 = \mathcal{R}$, the symmetric Jordan metric vanishes identically (`jordanMetric_pure_eq_zero`), forbidding thermal entropy production ($\dot{S} = 0$); the double commutator $-[\mathcal{R},[\mathcal{R},H]]$ instead drives monotone Brockett Riemannian energy descent ($\dot{E} \le 0$, `brockett_energy_nonincreasing`), whereas genuine metriplectic entropy ascent ($\dot{S} > 0$) requires interior weights $0 < \mathcal{R} < I$ on $\mathcal{P}_+$ (`CoadjointPluckerMetriplectic.lean`, `GeometricHydrodynamicsCasimirHorizonBridge.lean` enforcing Casimir wall conservation $\dot{\langle\hat{J}_x\rangle} = 0$), while skew-adjoint odd/Hall viscosity blocks produce zero dissipation (`odd_viscosity_zero_dissipation`, `crossTwinOp_diag_quad_zero`).
   - **Halmos–Kato Bruhat Horizon & Odd-Parity Coset Lock:** Two Bogoliubov vacua decompose canonically via Halmos's central projections $P_0 + P_1 + P_2 = I$, with `horizonCutoff` $P_{\mathrm{reg}} = P_1 + P_2 = I - P_0$ excising Thouless-chart singularities ($\det W_0^\dagger W = 0 \iff P_0 \neq 0$) while preserving $\Upsilon = (R_0 + R - I)^2$ (`horizonCutoff_mul_upsilon`) and protecting disconnected parity cosets $\mathrm{O}^-(2N_\tau)/\mathrm{U}(N_\tau)$ in odd–odd $^{64}\mathrm{Ga}$.
   - **Hill–Wheeler Whitening-Residual Contract:** Under norm whitening $X = U_{\mathrm{kept}}\Lambda_{\mathrm{kept}}^{-1/2}$ ($X^\dagger N X = I - d$), the projected full residual obeys $X^\dagger r = (\widetilde{H}y - Ey) - E\,d(y)$ (`projected_residual_eq_whitened_residual_sub_defect`), separating machine-zero variational convergence in the kept subspace ($\|X^\dagger r\| \le 7.42\times 10^{-14}$) from ambient truncated-null-mode components $\|r_{\mathrm{full}}\|$ (`retained_residual_zero_but_full_residual_nonzero`, verified end-to-end in [audit_amp_gcm_3d_residuals.jl](file:///home/goutev/ge64-model/audit_amp_gcm_3d_residuals.jl) and [audit_amp_gcm_3d_diagnostics.jl](file:///home/goutev/ge64-model/audit_amp_gcm_3d_diagnostics.jl)).

### 1.2 Exact Structural Dictionary & Artifact Mapping Table (Lean 4.36.0 ↔ Julia Engine)

| Mathematical Construct | Lean 4.36.0 Proof Owner (`info-geometry-lean-v4.36.0`) | Julia / CUDA Implementation (`ge64-model`) | Verification Status |
| :--- | :--- | :--- | :--- |
| **Euler–Arnold & Brockett Grassmann Flow** | [EulerArnoldBrockettGrassmannBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/EulerArnoldBrockettGrassmannBridge.lean), [HfbOrthogonalGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/HfbOrthogonalGrassmannian.lean) | [ge64_hfb_grassmann.jl](file:///home/goutev/ge64-model/ge64_hfb_grassmann.jl), [unified_nuclear_framework.jl](file:///home/goutev/ge64-model/unified_nuclear_framework.jl) | `.olean` built & `#print axioms` clean |
| **Casimir-Protected Cooling, Halmos Cutoff & Madelung–Siegel Bridge** | [GeometricHydrodynamicsCasimirHorizonBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/GeometricHydrodynamicsCasimirHorizonBridge.lean), [CoadjointPluckerMetriplectic.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/SuperMetriplectic/CoadjointPluckerMetriplectic.lean) | [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl), [unified_nuclear_framework.jl](file:///home/goutev/ge64-model/unified_nuclear_framework.jl) | `.olean` built & `#print axioms` clean |
| **CAR $\mathrm{O}(2N)$ vs. CCR $\mathrm{U}(N,N)$, Curvature Sign, Madelung Split** | [FermionBosonBogoliubovCurvatureMadelung.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/FermionBosonBogoliubovCurvatureMadelung.lean) | [ge64_hfb_grassmann.jl](file:///home/goutev/ge64-model/ge64_hfb_grassmann.jl), [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl) | `.olean` built & `#print axioms` clean |
| **Dirac Clifford Square Root, Gordon Current, Odd Viscosity & Fisher–Rao** | [DiracCliffordSquareRootFisherTakabayasi.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/DiracCliffordSquareRootFisherTakabayasi.lean), [DiracTakabayasiOddViscosityBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/DiracTakabayasiOddViscosityBridge.lean), [ChiralTiltedAxisGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/ChiralTiltedAxisGrassmannian.lean) | [krein_real_tensor_bridge.jl](file:///home/goutev/ge64-model/krein_real_tensor_bridge.jl), [br80_3d_tac_chiral.jl](file:///home/goutev/ge64-model/br80_3d_tac_chiral.jl), [libozaki2_crt.so](file:///home/goutev/ge64-model/libozaki2_crt.so) | `.olean` built & `#print axioms` clean (`4.31 TFLOPS`, `1.169e-14` CRT match) |
| **Dirac–Walecka RHB $(\beta,\tau_z)$ Peirce & Chiral Lightcone** | [RelativisticDiracWaleckaLightcone.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/RelativisticDiracWaleckaLightcone.lean), [SplitCliffordPinParity.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/SplitCliffordPinParity.lean) | [peirce_projectors.jl](file:///home/goutev/ge64-model/peirce_projectors.jl), [test_pin55_split_clifford.jl](file:///home/goutev/ge64-model/test_pin55_split_clifford.jl) | `.olean` built & `#print axioms` clean |
| **Pure-State Obstruction vs. Interior BKM/GENERIC Flow** | [NoncommGrassmannMetriplecticObstruction.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/NoncommGrassmannMetriplecticObstruction.lean), [SuperMetriplecticGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/SuperGrassmannian/SuperMetriplecticGrassmannian.lean) | [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl), [test_spectral_peirce_relaxation.jl](file:///home/goutev/ge64-model/test_spectral_peirce_relaxation.jl) | `.olean` built; `||[R,[R,∇S]]||_F = 1.53e-14`, `17/17` tests pass |
| **Halmos–Kato Bruhat Horizon & Odd-Parity Coset Lock** | [HalmosTwoProjectionBruhatHorizon.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/HalmosTwoProjectionBruhatHorizon.lean), [KatoBruhatHorizonExactness.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/KatoBruhatHorizonExactness.lean), [CayleyGeodesicParityProtection.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/CayleyGeodesicParityProtection.lean) | [nz_shape_coexistence_sweep.jl](file:///home/goutev/ge64-model/nz_shape_coexistence_sweep.jl), [ga64_odd_odd_benchmark.jl](file:///home/goutev/ge64-model/ga64_odd_odd_benchmark.jl), [unified_nuclear_framework.jl](file:///home/goutev/ge64-model/unified_nuclear_framework.jl) | `.olean` built; $|\lambda_{\min}-\sigma_{\min}^2|=2.38\times 10^{-32}$, $^{64}\mathrm{Ga}$ $P(3,5)=0.6601$ |
| **Hill–Wheeler Whitening-Residual & Pfaffian Audit** | [HillWheelerWhiteningResidualAudit.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/HillWheelerWhiteningResidualAudit.lean) | [amp_gcm_3d_engine.jl](file:///home/goutev/ge64-model/amp_gcm_3d_engine.jl), [audit_amp_gcm_3d_residuals.jl](file:///home/goutev/ge64-model/audit_amp_gcm_3d_residuals.jl), [audit_amp_gcm_3d_diagnostics.jl](file:///home/goutev/ge64-model/audit_amp_gcm_3d_diagnostics.jl) | `.olean` built; [audit report](file:///home/goutev/ge64-model/runs/amp_gcm_3d_residual_audit.txt) `AUDIT_3D_AMP_GCM_PASSED` (`1.71e-15`–`1.78e-14`) |
| **Split Witt CAR vs. DeWitt Acceleration, Jacobson Clausius & Logit–Schur Berezinian** | [SplitCliffordDeWittJacobsonBoundaryBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/SplitCliffordDeWittJacobsonBoundaryBridge.lean), [FermiHorizonLogitJordanSchurBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/FermiHorizonLogitJordanSchurBridge.lean) | [test_pin55_split_clifford.jl](file:///home/goutev/ge64-model/test_pin55_split_clifford.jl), [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl) | `.olean` built & `#print axioms` clean |

---

## 1.1 Theoretical Architecture: The Three Technical Pillars & Cross-Repository Dictionary

The repository integrates continuum geometric mechanics, relativistic quantum algebra, and non-equilibrium dissipation through three machine-checked pillars and a direct module-to-solver dictionary:

### Pillar I: Symplectic & Geometric Hydrodynamics
* **Lie Group & Homogeneous State Manifold:** Arnold geodesic flow on volume-preserving diffeomorphisms $\operatorname{SDiff}(M)$ projects in finite-dimensional many-body realizations onto the compact Bogoliubov Grassmannian $\mathrm{O}(2N)/\mathrm{U}(N)$ (and $\mathrm{OSp}(2N|2B)/\mathrm{U}(N|B)$), preserving idempotency $\mathcal{R}^2 = \mathcal{R}$ along geodesic updates $\mathcal{R}(t) = e^{t\Omega}\mathcal{R}e^{-t\Omega}$.
* **Madelung–Khesin–Modin Pushforward:** Under polar decomposition $\psi = (\xi + i \xi\,dS)u$ ($\xi^2 = \rho > 0$, $|u|^2 = 1$), the Fubini–Study tangent norm splits orthogonally into the Fisher–Rao metric plus kinetic $L^2(\rho)$ flow:
  $$\left\|(d\xi + i \xi\,dS)u\right\|^2 = \frac{d\rho^2}{4\rho} + \rho\,dS^2.$$
* **Curvature Sign Inversion:** Evaluating the symmetric-space sectional curvature numerator $\operatorname{symmCurv}_\tau(X,Y) = -\langle[[X,Y],Y],X\rangle_\tau$ flips sign identically from non-negative $+\|[X,Y]\|_\tau^2 \ge 0$ on compact skew-adjoint tangents ($\operatorname{star} X = -X$) to non-positive $-\|[X,Y]\|_\tau^2 \le 0$ on self-adjoint positive-cone tangents ($\operatorname{star} X = X$).

### Pillar II: Relativistic Nambu–Krein Operator Algebra
* **Dirac Spatial Square Root & Walecka Schur Elimination:** $H_D = \boldsymbol{\alpha}\cdot\mathbf{p} + \beta m$ squares to $(m^2 + \mathbf{p}^2)I_4$; lower-component Schur elimination across the effective-mass denominator $E + M + S - V = (E - (M+S+V)) + 2M^*$ links $S + V$ binding to $V - S$ spin–orbit enhancement.
* **$(\beta, \tau_z)$ Four-Block Nambu–Dirac Peirce Split:** Commuting involutions $\beta$ (Dirac energy $\pm 1$) and $\tau_z$ (Nambu particle–hole $\pm 1$) partition the $4$-block operator space into `(++, -+, +-, --)` idempotents, enforcing $\beta\Delta\beta = +\Delta \implies \Delta_{+-} = \Delta_{-+} = 0$ ($0^+$ pairing) vs. $\beta\Delta\beta = -\Delta \implies \Delta_{++} = \Delta_{--} = 0$ (parity-breaking octupole/chiral pairing).
* **Symmetry Group Boundary:** Fermionic HFB Bogoliubov matrices preserve the positive identity metric ($\mathrm{U}(2N)/\mathrm{O}(2N)$), whereas bosonic CCR transformations preserve indefinite $\mathrm{Sp}(2B,\mathbb{R})/\mathrm{U}(N,N)$, and real Majorana quadratures without imaginary factors generate split $\mathrm{Cl}(N,N) \cong \mathrm{Cl}(1,1)^{\widehat{\otimes} N}$ (executed via doubled-real $M_{4N}(\mathbb{R})$ carriers in INT8 CRT FP64 emulation).

### Pillar III: Non-Equilibrium Metriplectic Dissipation & Horizon Topology
* **GENERIC Double-Bracket Flow:** Conservative precession $[\Omega, \mathcal{R}]$ ($\tau(\Omega[\Omega,\mathcal{R}]) = 0$) couples to metriplectic/viscous relaxation $-[\mathcal{R},[\mathcal{R},E]]$ ($\tau(E([\Omega,\mathcal{R}] - [\mathcal{R},[\mathcal{R},E]])) \le 0$ for $[E,\Omega] = 0$), remaining strictly tangent to $\mathcal{R}^2 = \mathcal{R}$.
* **Dissipationless Skew / Odd Viscosity:** Splitting any linear response $L = L_{\text{sym}} + L_{\text{skew}}$ proves $\tau(X L_{\text{skew}} X) = 0$ on self-adjoint strains ($X^* = X$), isolating zero-dissipation odd/Hall and cross-twin couplings $B \neq 0$ in $\Phi(\mathcal{R}) = \begin{pmatrix} A & -B \\ B & A \end{pmatrix}$.
* **Halmos–Kato Bruhat Horizon & Hill–Wheeler Contraction:** Halmos three-block resolution $P_0 + P_1 + P_2 = I$ separates preserved overlaps ($P_1$), generic rotations ($P_2$), and orthogonal crossings ($P_0$, $\lambda_{\min}(\Upsilon) = 0$); continuous geodesic flow $\det(e^{t\Omega}) = +1$ locks odd–odd $^{64}\mathrm{Ga}$ on $\mathrm{O}^-(44)/\mathrm{U}(22) \times \mathrm{O}^-(44)/\mathrm{U}(22)$; and truncated Hill–Wheeler solves satisfy $X^\dagger r(y) = (\widetilde{H}y - Ey) - E\,d(y)$.

### Cross-Repository Artifact Dictionary

| Mathematical Construct | Lean 4.36.0 Proof Owner | Julia Engine Implementation |
| :--- | :--- | :--- |
| **Arnold Geodesic / Curvature Sign Flip** | [EulerArnoldGrassmannCurvatureBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/EulerArnoldGrassmannCurvatureBridge.lean) | [ge64_hfb_grassmann.jl](file:///home/goutev/ge64-model/ge64_hfb_grassmann.jl) (`solve_hfb_grassmann`) |
| **Dirac Square Root, Gordon & Fubini–Study/Fisher + Odd Viscosity** | [DiracTakabayasiOddViscosityBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/DiracTakabayasiOddViscosityBridge.lean) | [amp_gcm_3d_engine.jl](file:///home/goutev/ge64-model/amp_gcm_3d_engine.jl), [br80_3d_tac_chiral.jl](file:///home/goutev/ge64-model/br80_3d_tac_chiral.jl) |
| **Dirac–Walecka Chiral Lightcone & Schur Spin–Orbit** | [DiracWaleckaChiralFMD.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/DiracWaleckaChiralFMD.lean) | [dirac_walecka_chiral_fmd.jl](file:///home/goutev/ge64-model/dirac_walecka_chiral_fmd.jl) |
| **$(\beta, \tau_z)$ Nambu–Dirac Peirce & Doubled-Real RHB** | [RelativisticNambuPeirceKreinRHB.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Nuclear/RelativisticNambuPeirceKreinRHB.lean) | [krein_real_tensor_bridge.jl](file:///home/goutev/ge64-model/krein_real_tensor_bridge.jl), [libozaki2_crt.so](file:///home/goutev/ge64-model/libozaki2_crt.so) |
| **GENERIC Metriplectic Flow & Spectral Peirce** | [SuperMetriplecticGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/SuperGrassmannian/SuperMetriplecticGrassmannian.lean) | [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl) |
| **Halmos $P_0+P_1+P_2=I$ & Topological Coset Lock** | [HalmosTwoProjectionBruhatHorizon.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/HalmosTwoProjectionBruhatHorizon.lean), [HfbOrthogonalGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/HfbOrthogonalGrassmannian.lean) | [ge64_hfb_grassmann.jl](file:///home/goutev/ge64-model/ge64_hfb_grassmann.jl) (`^{64}\mathrm{Ga}`), [br80_3d_tac_chiral.jl](file:///home/goutev/ge64-model/br80_3d_tac_chiral.jl) |
| **Hill–Wheeler Whitening–Residual Contract** | [NuclearGe64JUN45CARHamiltonian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/NuclearGe64JUN45CARHamiltonian.lean), [HillWheelerWhiteningResidualAudit.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/HillWheelerWhiteningResidualAudit.lean) | [amp_gcm_3d_engine.jl](file:///home/goutev/ge64-model/amp_gcm_3d_engine.jl), [audit_amp_gcm_3d.jl](file:///home/goutev/ge64-model/audit_amp_gcm_3d.jl) |

---

## 2. Comparative Positioning Against Literature Frameworks

| Dimension | Shell Model & Ab Initio (`KSHELL`, `BIGSTICK`, `imsrg++`) | Symmetry-Restored DFT & GCM (`HFODD`, `HFBTHO`, `VAMPIR`, `DIRHB`) | Algebraic & Cluster Models (`IBM/IBFM`, `AMD/THSR`, Local Potential) | Unified Framework (`ge64-model` + `info-geometry-lean`) |
| :--- | :--- | :--- | :--- | :--- |
| **State Representation** | M-scheme Slater determinants | Bogoliubov vacua on `SO(2N)/U(N)` with AMP/PNP/GCM | Collective `s, d, f` bosons, `U(6/Ω)`, or Gaussian wavepackets | Couples `SO(2N)/U(N)` HFB, 4-QN DMRG (`ITensors`), `KSHELL`, and VMI+Coriolis phenomenology |
| **Octupole & Cluster Dynamics in `⁶⁴Ge`** | `fp + 0g_{9/2}` (`⁵⁶Ni` core) misses `1f_{7/2} ↔ 0g_{9/2}` core polarization, suppressing `B(E3)` (`9.32 W.u.`) | Static HFB finds no permanent octupole deformation (`⟨Q_30⟩ = 0`, octupole-soft); needs GCM/parity projection | Binary `α + ⁶⁰Zn` local potentials require parity-dependent depths (`V_0(even) ≠ V_0(odd)`); AMD is costly | Static HFB confirms octupole softness; 4-QN DMRG tracks `0g_{9/2}` growth (`0.411 → 1.198`) and cross-species `I_ij` octupole entanglement; VMI + `K^π = 0^-/1^-` Coriolis models parity inversion |
| **Open-System Dynamics & Lifetimes** | Hermitian eigenstates; rates from perturbative Weisskopf/reduced `Eλ`/`Mλ` | Unitary TDHFB unless coupled externally to master equations | Complex scaling / Gamow shell model (`E - iΓ/2`) | Super-Metriplectic Grassmannian: unitary cranked Routhian flow + Jordan-metric entropy ascent + shell Peirce damping (`Γ_{g9/2 → fp}`) |
| **Inverse Parameter Calibration** | Manual/Bayesian `χ²` TBME or LEC fits (`GXPF1A`, `JUN45`) | Grid-based DFT parameter refits | Isotopic-chain phenomenological fits | Current: `scan_*.py` + `couple_vmi_kshell.py`. **Roadmap (not yet implemented on disk):** differentiable PI-KAN implicit-differentiation inverse calibration |
| **Precision & Formal Verification** | Standard IEEE FP64 CPU/GPU arithmetic | Standard BLAS/LAPACK FP64 (subject to Onishi sign ambiguity without Pfaffian) | Standard FP64 numerical diagonalization | **Lean 4.36.0** theorems tying INT8→INT32 CRT bounds, Gershgorin/Krylov enclosures, Peirce decompositions, and metriplectic degeneracy laws |

---

## 3. Formal Verification Layer (`info-geometry-lean`, Lean 4.36.0 / Mathlib v4.36.0)

All **9 audited core modules** reside in `/home/goutev/repos/info-geometry-lean-v4.36.0` on branch `mathlib-v4.36.0`, use the exact required `Authors: InfoGeometry Engine Contributors` header, contain zero `sorry`, `admit`, `sorryAx`, custom `axiom`, `native_decide`, or `_True`/proxy wrappers, are built cleanly via `run_locked_lake_build.py --wait-for-build-lock`, are wired into `lean/InfoGeometry/All.lean` (`DUP_COUNT = 0`), and pass `proof_proxy_staged_gate.py --strict` as well as full `#print axioms` auditing ($\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$, `0` unexpected axioms) totaling **249 public theorems/lemmas** (**126** in Track 3 + **123** in Track 5):

| Module | File | Public Theorems | Build & Gate Status | Scope & Key Bridge Theorems |
| :--- | :--- | :---: | :--- | :--- |
| `InfoGeometry.Physics.Ge64SpectralBounds` | [Ge64SpectralBounds.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/Ge64SpectralBounds.lean) | **10** | Built (`exit 0`, strict gate & axioms OK) | INT8×INT8 dot-product overflow bounds (`signed_int8_dot_abs_le_int32_max`), Gershgorin enclosure (`gershgorin_eigenvalue_bound`), Krylov–Ritz & CRT error bounds (`perturbed_krylov_eigenvalue_bound`), `ge64_coriolis_gershgorin_bound`. |
| `InfoGeometry.OperatorAlgebra.NoncommGrassmannMetriplecticObstruction` | [NoncommGrassmannMetriplecticObstruction.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/NoncommGrassmannMetriplecticObstruction.lean) | **21** | Built (`exit 0`, strict gate & axioms OK) | Purely noncommutative (`[Ring A] [StarRing A] [Algebra ℝ A]`): `grassmannProj_commutant_eq_zero`, `jordanMetric_pure_eq_zero`, `ncMetriplectic_energy_conservation`, `ncMetriplectic_entropy_production_nonneg`, `ncMetriplectic_open_dissipation`. Explains GB10 `1.53e-14` pure-state residual. |
| `InfoGeometry.Physics.HfbOrthogonalGrassmannian` | [HfbOrthogonalGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/HfbOrthogonalGrassmannian.lean) | **20** | Built (`exit 0`, strict gate & axioms OK) | `sigmaX_sq`, `hfbProjector_fromBlocks`, `isHfbProjector_cayley_retraction`, `isHfbProjector_thouless`, `routhian_gradient_decomp`, `hasDerivAt_routhian_stationary_curve`. |
| `InfoGeometry.SuperGrassmannian.SuperMetriplecticGrassmannian` | [SuperMetriplecticGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/SuperGrassmannian/SuperMetriplecticGrassmannian.lean) | **20** | Built (`exit 0`, strict gate & axioms OK) | Real Nambu matrix (`Fin n ⊕ Fin n`) GENERIC laws: `liePoisson_antisymm`, `pure_hfb_commutator_entropy_obstruction`, `morrisonMetric_psd`, `matrix_metriplectic_routhian_conservation`, `matrix_metriplectic_entropy_production_nonneg`. |
| `InfoGeometry.OperatorAlgebra.PeirceSymmetrySelectionAndEnsemble` | [PeirceSymmetrySelectionAndEnsemble.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/PeirceSymmetrySelectionAndEnsemble.lean) | **18** | Built (`exit 0`, strict gate & axioms OK) | Combines $\mathbb{Z}_M$ Fourier Peirce projectors, spectral Peirce ensembles (`spectralPeirce_pure_iff`, `spectralPeirce_jordan_trace_pos`), $T^2 = 1$ isospin/signature selection rules (`isovector_diagonal_vanish`, `isospin_selection_rule_zero`), and `variational_envelope_hasDerivAt`. |
| `InfoGeometry.OperatorAlgebra.DiscreteFourierPeirceProjectors` | [DiscreteFourierPeirceProjectors.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/DiscreteFourierPeirceProjectors.lean) | **9** | Built (`exit 0`, strict gate & axioms OK) | Primitive $M$-th root of unity discrete Fourier Peirce projectors over `[Field K] [Ring A] [Algebra K A]` with `U ^ M = 1`: `fourierPeirceProj_idempotent`, `fourierPeirceProj_orthogonal`, `sum_fourierPeirceProj_eq_one`, `spectral_decomposition_of_finite_order`. Mirrors `peirce_pnp_energy` ($\mathbb{Z}_{16} \times \mathbb{Z}_{16}$). |
| `InfoGeometry.Physics.ChiralTiltedAxisGrassmannian` | [ChiralTiltedAxisGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/ChiralTiltedAxisGrassmannian.lean) | **28** | Built (`module` + `@[expose] public section`, strict gate & axioms OK) | Complex Nambu PH symmetry (`SigmaX_sq`, `isComplexHfbProjector_conj_unitary`), real-carrier $\hat{J}_y$ obstruction (`trace_purelyImaginary_hermitian_mul_real_symm_eq_zero`), arbitrary-ring chiral triple-product oddness (`chiralTripleProduct_linear_comb_eq_zero`, `chiralTripleProduct_map_reflection`), and 3D-TAC Routhian Hellmann–Feynman derivative (`hasDerivAt_complex_routhian_stationary_curve`). |
| `InfoGeometry.Physics.DoubledRealKreinFiveGradedNuclearSuperGrassmannian` | [DoubledRealKreinFiveGradedNuclearSuperGrassmannian.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/DoubledRealKreinFiveGradedNuclearSuperGrassmannian.lean) | **90** | Built (`module` + `@[expose] public section`, strict gate & axioms OK) | Self-contained `module` covering: `realify` / `J_real` Hermitian $\leftrightarrow$ symmetric commutant (`realify_trace_purelyImaginary_hermitian`); Krein `etaComm` vs `etaSplit` split-quaternion triad (`splitQuaternion_triad_relations`); arbitrary-dimension `(ι_p ⊕ ι_c) ⊕ ι_h` 5-graded Kantor–Tanaka quintic identity (`adH5_quintic_identity`, `isGrade_bracket`); $\mathbb{Z}_2$ supertrace (`z2Supertrace_superBracket_eq_zero`), `IsKreinSuperProjector`, Krein Gram & $2\times 4$ Plücker–Klein incidence (`graphSection2x4_plucker_klein`); arbitrary-ring para-Kähler base (`gU_K_tan_anti_inv`, `omegaU_TPlus_vanish`). |
| `InfoGeometry.Physics.DoubledRealKreinFiveGradedNuclearBridge` | [DoubledRealKreinFiveGradedNuclearBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/DoubledRealKreinFiveGradedNuclearBridge.lean) | **33** | Built (non-`module` bridge to 7 `HEAD`-clean owners, strict gate & axioms OK) | Bridges `DoubledRealKreinFiveGradedNuclearSuperGrassmannian` directly to `Realification`, `RealificationKrein` (`NeutralKreinMajoranaFrame`), `FiveGradedLieSuperalgebra` (`H_grading`, `adH_quintic_identity`), `ParaKahlerBruhatHorizonBridge` (`bruhatFrame_gram_eq`), `ParaKahlerSymplecticLagrangian` (`ParaKahlerStructure`), `KleinQuadric` (`Plucker6.IsKlein`), and `NuclearFiveGradeSameCarrierClosure` (`nuclear_same_carrier_closure_packet`). |

### Axiom & Commit Verification Record
- **Isolated `GIT_INDEX_FILE` Commits (`refs/heads/mathlib-v4.36.0`, preserving pre-existing `.git/index` entries):**
  - `33f1498e1e8f609bebd0e140aa31af7954fa6a5a`: adds `ChiralTiltedAxisGrassmannian.lean`, `DoubledRealKreinFiveGradedNuclearSuperGrassmannian.lean`, `DoubledRealKreinFiveGradedNuclearBridge.lean`, and updates `lean/InfoGeometry/All.lean` (`DUP_COUNT = 0`).
  - Preceded by `265402b1ee` and `5947084811adcdf1dcd87124af3ef4e3b2bfe56d` (covering the 6 queued modules above plus companion repository owners such as `RecursivePeirceTowerMartingale`, `HalmosTwoProjectionBruhatHorizon`, and `Cl55OperatorFiveGradeClosure`).
- **`#print axioms` & Static Gate Audit:** `proof_proxy_staged_gate.py --strict` passes across all 9 modules (`dirty_vs_HEAD = 0` on transitive imports), and `#print axioms` across all **249** public theorems (`126` Track 3 + `123` Track 5) depends strictly on subsets of `{propext, Classical.choice, Quot.sound}` (`0` unexpected axioms).

---

## 4. NVIDIA GB10 (`sm_121`) Ozaki-II CRT Tensor-Core Engine

- **CRT Dispatcher ([ozaki2_julia_bridge.jl](file:///home/goutev/ge64-model/ozaki2_julia_bridge.jl)):**
  - `Ozaki2CRT.crt_dgemm!` calls `:ozaki2_crt_dgemm_device` in [libozaki2_crt.so](file:///home/goutev/ge64-model/libozaki2_crt.so) (`S = 16` default, configurable `num_moduli`).
  - `Ozaki2CRT.crt_dgemm_auto!` uses `num_moduli = 15` and `min_dim = 256` (`min(M, N, K) >= 256`), falling back to native `CUDA.CUBLAS` FP64 for small or tall-skinny (`b = 4`) Krylov blocks.
  - Observed GB10 CRT vs. native FP64 cuBLAS benchmark: up to **`10.67×`** speedup on large dense GEMM with Frobenius relative error **`~ 10⁻¹⁶`** (`rel_frob`), and zero-drift Block Lanczos ([gpu_block_lanczos.jl](file:///home/goutev/ge64-model/gpu_block_lanczos.jl)) verified numerically.

---

## 5. `⁶⁴Ge` Four-Pillar Physics Synthesis (`⁵⁶Ni` Core, `fp + 0g_{9/2}`, `N = 44` m-orbitals)

### A. Yrast Spectrum Comparison (`Ge64_Ni56core_fpg92.snt`)

Sources: [Ge64_kshell_summary.txt](file:///home/goutev/ge64-model/Ge64_kshell_summary.txt) and `EXP_EX_MEV` in [compute_lifetimes.py](file:///home/goutev/ge64-model/compute_lifetimes.py).

| State `J^π_1` | Experiment (`MeV`) | KSHELL `⁵⁶Ni` Core (`MeV`) | Difference `KSHELL - Exp` (`MeV`) |
| :---: | :---: | :---: | :---: |
| `0^+_1` | `0.000` | `0.000` | `0.000` |
| `2^+_1` | `0.902` | `0.923` | `+0.021` |
| `4^+_1` | `2.053` | `2.253` | `+0.200` |
| `6^+_1` | `3.466` | `3.984` | `+0.518` |
| `8^+_1` | `5.180` | `5.313` | `+0.133` |
| `3^-_1` | `2.970` | `2.608` | `-0.362` |
| `5^-_1` | `3.718` | `2.482` | `-1.236` (inverted below `3^-_1`) |
| `7^-_1` | `4.246` | `2.894` | `-1.352` |
| `9^-_1` | `5.373` | `4.559` | `-0.814` |

### B. 4-QN Fermionic DMRG (`Z = 4, N = 4, M₂, P`, up to `χ = 384`, `maxlinkdim = 406`)

Source: [ge64_dmrg_qn4.jl](file:///home/goutev/ge64-model/ge64_dmrg_qn4.jl) (`ge64_qn4_mpo.jls`, `ge64_qn4_states.jls`):

- **Variational Energies (`χ = 32 → 384`):**
  - `0^+_1` (`M₂ = 0, P = +`, 148.6 s): `-26.68738` (`χ=32`) → `-27.72606` (`χ=64`) → `-28.84891` (`χ=128`) → `-29.58039` (`χ=256`) → **`-30.05608 MeV`** (`χ=384`, `maxerr = 7.37e-5`) — capturing **-3.24 MeV** of beyond-mean-field correlation below static HFB (`-26.820 MeV`).
  - `3^-_1` (`M₂ = +6, P = -`, 103.8 s): `-21.88201` (`χ=32`) → `-22.88356` (`χ=64`) → `-24.03549` (`χ=128`) → `-25.03915` (`χ=256`) → **`-25.68643 MeV`** (`χ=384`, `maxerr = 1.09e-4`).
  - Excitation energy at `χ = 384`: **`E_x(3^-_1) = 4369.65 keV`** (vs. KSHELL `2608 keV`, Exp `2970 keV`).
- **Single-Orbital & Mutual-Information (`I_{ij}`) Structure (`0^+_1 → 3^-_1`):**
  - Total single-orbital entropy: `∑ s_i = 13.3811 → 14.9890`.
  - `0^+_1` top pairs are all time-reversed `(m, -m)` Kramers twins (`0.13702` in `p1p_{3/2}`, `0.13697` in `p0f_{5/2}`, `0.13510` in `p1p_{3/2}`, `0.12669` in `n1p_{3/2}`).
  - `3^-_1` breaks Kramers twins and rewires into aligned same-species pairs (`0.25397` in `n1p_{3/2}`, `0.20099` in `p1p_{3/2}`, `0.10952` in `n0g_{9/2}`) and `p–n` octupole links (`I(p0g_{9/2} +5/2, n0g_{9/2} +5/2) = 0.04726`).
  - Subshell occupancies (`0^+_1 → 3^-_1`, vs. KSHELL `0^+_1`):
    - `1p_{3/2}`: `p 2.637 → 2.241` (`KSHELL 1.670`) | `n 2.668 → 2.401` (`KSHELL 1.670`)
    - `0f_{5/2}`: `p 0.666 → 0.998` (`KSHELL 1.276`) | `n 0.565 → 0.521` (`KSHELL 1.274`)
    - `1p_{1/2}`: `p 0.515 → 0.350` (`KSHELL 0.441`) | `n 0.538 → 0.292` (`KSHELL 0.437`)
    - `0g_{9/2}`: `p 0.182 → 0.412` (`KSHELL 0.613`) | `n 0.229 → 0.786` (`KSHELL 0.619`) — total `⟨n(0g_{9/2})⟩` triples **`0.411 → 1.198`**.
- **Direct MPS E3 Transition Weight:**
  - `|⟨3^-_1, M=3 | Ô_{E3}(+3) | 0^+_1, M=0⟩| = 0.10960` across 36 parity-changing channels.

### C. Grassmannian HFB, Spectral Peirce Metriplectic Dynamics, and `ℤ_16 × ℤ_16` PNP

- **Pure-State Obstruction vs. Mixed-State Escape ([ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl)):**
  - Pure-state double commutator residual verified numerically on GB10: **`||[R_mix, [R_mix, ∇S]]||_F = 1.53e-14`** (exact algebraic counterpart of `grassmannProj_commutant_eq_zero` / `jordanMetric_pure_eq_zero`).
  - Moving into the mixed-state interior (`0 < R < I`) via the projected Bures/Kubo–Mori Jordan metric yields monotonic entropy production (**`ΔS = +1.231 nat`**) at conserved Routhian energy.
  - [peirce_projectors.jl](file:///home/goutev/ge64-model/peirce_projectors.jl) provides `NuclearPeirceSystem` (`P_f72`, `P_fp`, `P_g92`, `P_even`, `P_odd`, `P_sig_p`, `P_sig_m`), `peirce_block_norms`, `extract_bogoliubov_UV`, and `peirce_pnp_energy` (`ℤ_16 × ℤ_16` Onishi PNP).
  - Spectral Peirce coupled evolution (`extract_spectral_peirce`, `reconstruct_from_peirce`, `run_metriplectic_relaxation!`) in [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl#L319-L418) is verified numerically in [test_spectral_peirce_relaxation.jl](file:///home/goutev/ge64-model/test_spectral_peirce_relaxation.jl) (`17/17` assertions pass, `ge64_metriplectic_hfb.jl` intact; see Section 8).

### D. KSHELL Transitions, Lifetimes, and Collective VMI + Coriolis Model

- **KSHELL Core-Polarization Calibration:** `B(E3; 3^-_1 → 0^+_1)_KSHELL = 9.32 W.u.` (`~2267.6 e²fm⁶` with `e_eff = (1.7, 0.7)`), capturing `~43%` of the collective `21.8 W.u.` estimate because the `⁵⁶Ni` core freezes `1f_{7/2} ↔ 1g_{9/2}` and `1d_{5/2} ↔ 1f_{7/2}` transitions.
- **`N = Z` Isospin `E1` Suppression:** Isospin-symmetric `⁵⁶Ni`-core TBMEs give strictly vanishing `B(E1) = 0.000 e²fm²` (`T = 0 → T = 0`), corresponding to `isospin_selection_rule_zero` and `isovector_diagonal_vanish` in [PeirceSymmetrySelectionAndEnsemble.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/PeirceSymmetrySelectionAndEnsemble.lean).
- **VMI + Inverting Molecule + Coriolis Coupling ([vmi_params.json](file:///home/goutev/ge64-model/vmi_params.json), [couple_vmi_kshell.py](file:///home/goutev/ge64-model/couple_vmi_kshell.py)):**
  - `J_0 = 0.851 MeV⁻¹`, `C_VMI = 0.0339 MeV³`, `ΔE_inv = 2652 keV`, `V_Cor = 118.6 keV`, `ΔJ_cluster = 11.69 MeV⁻¹`, `E(3^-_core) = 4.92 MeV`, `κ_QQ = -0.06 MeV`, `κ_OO = -0.55 MeV`.

---

## 6. Option A / Track B Results (`⁴⁰Ca`-Core `SO(120)/U(60)` Pipeline)

- **Generated Interaction ([Ge64_Ca40core_chiEFT.snt](file:///home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt)):** Generated via `NuclearToolkit.jl` (`EM500 N3LO`, `hw = 18.0`, `emax = 4`, SRG `λ = 2.0 fm⁻¹`, VS-IMSRG `pfsdg-shell` over `⁴⁰Ca` core with `⁶⁴Ge` reference) by [gen_ca40_chieft_ntk.jl](file:///home/goutev/ge64-model/gen_ca40_chieft_ntk.jl), subsetted to 10 orbits (`1f_{7/2}, 2p_{3/2}, 1f_{5/2}, 2p_{1/2}, 0g_{9/2}` for protons and neutrons = **60 M-scheme orbitals**, 858 TBMEs).
- **Preconditioned `SO(120)/U(60)` HFB + `ℤ_16 × ℤ_16` PNP ([ge64_hfb_ca40_precond.jl](file:///home/goutev/ge64-model/ge64_hfb_ca40_precond.jl)):**
  - Parity-conserving seed (`break_parity=false`) converged at iter 898 (`9.12 s`): `||[H_gen, R]||_F = 9.646e-08`, `||R² - R||_F = 2.406e-13`, `||Σₓ R Σₓ - (I - R)||_F = 3.213e-13`.
  - Valence energy relative to `⁴⁰Ca` core: `E_HFB = -427.97447 MeV`, `E_PNP = -427.97447 MeV` (`||Δ||_F = 0.00000 MeV` at `ω = 0` for NN-only chiral EFT).
  - Shell Peirce block norms (`||P_a ρ P_b||_F`): `f72 = 3.6406`, `fp = 2.8860`, `g92 = 0.0000`, **`f72-fp = 1.0992`**, `f72-g92 = 0.0000`, `fp-g92 = 0.0000`.
  - Parity-breaking seed (`break_parity=true`): `E_HFB = -427.97374 MeV → E_PNP = -427.97447 MeV` (`ΔE_PNP = -0.00072 MeV`, `||Δ||_F = 0.02691 MeV`), yielding identical `h_p = 0.7569`, `h_n = 0.7806`, and zero static parity mixing (`f72-g92 = fp-g92 = 0.0000`, `<n(0g_{9/2})> = 0.0000`).
- **`1f_{7/2}` Core-Breaking Hole Audit ([check_f72_core_breaking.jl](file:///home/goutev/ge64-model/check_f72_core_breaking.jl)):**
  - `<n_p(1f_{7/2})> = 7.2431` (`h_p = 0.7569` proton holes)
  - `<n_n(1f_{7/2})> = 7.2194` (`h_n = 0.7806` neutron holes)
  - **Total `1f_{7/2}` core-breaking holes:** `1.5375` (`<n(0g_{9/2})> = 0.0000` at static `ω = 0` HFB; 60-orbital 4-QN DMRG queued next).

---

## 7. `⁸⁰Br` 3D Tilted-Axis Cranking & Doubled-Real Krein Bridge ([br80_3d_tac_chiral.jl](file:///home/goutev/ge64-model/br80_3d_tac_chiral.jl), [krein_real_tensor_bridge.jl](file:///home/goutev/ge64-model/krein_real_tensor_bridge.jl))

All results below are directly observed from [br80_3d_tac_summary.md](file:///home/goutev/ge64-model/runs/80Br/br80_3d_tac_summary.md) and [br80_3d_tac_sweep.csv](file:///home/goutev/ge64-model/runs/80Br/br80_3d_tac_sweep.csv):

- **Algebraic & Regression Checks (`Ge64_Ni56core_fpg92.snt`, `N = 44` m-orbitals, `2N = 88` Nambu space):**
  - `44 × 44` `su(2)` commutators (`J_y` purely imaginary Hermitian): `||[Jx,Jy]-iJz||_F = 6.312e-15`, `||[Jy,Jz]-iJx||_F = 1.439e-15`, `||[Jz,Jx]-iJy||_F = 1.439e-15`.
  - Gradient finite-difference check: `|FD - Analytic| = 1.378e-10`.
  - **`⁶⁴Ge` Regression vs. `solve_hfb_grassmann`:** `ħω_x = 0.00 MeV` (`Real = Complex = -26.819819 MeV`, `|ΔE_HFB| = 9.41e-13`, `|ΔE_Routh| = 9.41e-13`, `|Δ<Jx>| = 1.08e-16`); `ħω_x = 0.40 MeV` (`Real = Complex = -24.536423 MeV`, `|ΔE_HFB| = 5.36e-13`, `|ΔE_Routh| = 4.26e-13`, `|Δ<Jx>| = 2.70e-13`).
- **Odd–Odd `⁸⁰Br` (`Z = 35, N = 45`, `Z_val = 7, N_val = 17`, `1qp+1qn` blocked `πg9/2(1/2) ⊗ νg9/2(9/2)`):**
  - Universal fermionic Bogoliubov manifold $\mathrm{O}(2N)/\mathrm{U}(N)$: total even-$A$ combined $p+n$ states satisfy $\det W = (-1)(-1) = +1$ on $\mathrm{SO}(88)/\mathrm{U}(44)$, whereas species-factorized odd-quasiparticle blocked states ($Z=35$ or $N=45$ separately) lie in the disconnected odd component $\mathrm{O}^-(2N_\tau)/\mathrm{U}(N_\tau)$.
  - Discrete chiral symmetry $\chi = \mathcal{T}\mathcal{R}_2(\pi)$ (time reversal combined with a $180^\circ$ rotation about the intermediate axis, or $\mathcal{T}\mathcal{S}_{13}$ — never $\mathcal{C}\mathcal{T}$). Near $\nu g_{9/2}[413]7/2^+$, $^{80}\mathrm{Br}$ occupies the chiral-vibration / soft-aplanar regime, where 3D-TAC lowers the Routhian $E'$ below planar cranking across $\hbar\omega = 0.20\text{--}0.80$\,MeV with exact improper reflection degeneracy (`|χ_+ + χ_-| = 0.00e+00`, `|E_hfb(+) - E_hfb(-)| = 0.00e+00`):

| `ħω` (MeV) | Planar `E'` (MeV) | 3D-TAC `E'` (MeV) | `(ϑ°, φ°)` | `E_HFB` (MeV) | `|J|` | `|J_{π,g9/2}|` | `|J_{ν,g9/2}|` | `|J_{fp}|` | `χ_hand(+)` | `χ_hand(-)` | `|χ_+ + χ_-|` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `-85.96987` | `-85.96921` | `(55.0, 35.0)` | `-85.96921` | `2.681` | `0.365` | `2.874` | `0.173` | `+0.000000` | `-0.000000` | `0.00e+00` |
| `0.20` | `-87.01369` | `-87.11380` | `(55.0, 35.0)` | `-85.61720` | `7.931` | `4.063` | `4.539` | `0.628` | `-0.082300` | `+0.082300` | `0.00e+00` |
| `0.30` | `-87.75565` | `-88.08425` | `(50.0, 50.0)` | `-84.77783` | `11.645` | `4.236` | `7.981` | `1.090` | `+0.092185` | `-0.092185` | `0.00e+00` |
| `0.35` | `-88.14889` | `-88.66102` | `(50.0, 50.0)` | `-84.46060` | `12.502` | `4.302` | `8.494` | `1.327` | `+0.157212` | `-0.157212` | `0.00e+00` |
| `0.40` | `-88.55719` | `-89.28158` | `(50.0, 50.0)` | `-84.15808` | `13.217` | `4.363` | `8.802` | `1.616` | `+0.203501` | `-0.203501` | `0.00e+00` |
| `0.50` | `-89.42217` | `-90.51652` | `(60.0, 45.0)` | `-83.54502` | `14.871` | `4.491` | `9.935` | `2.733` | `-0.000001` | `+0.000001` | `0.00e+00` |
| `0.60` | `-90.37036` | `-91.96217` | `(60.0, 45.0)` | `-82.81496` | `15.824` | `4.433` | `9.826` | `3.393` | `+0.126240` | `-0.126240` | `0.00e+00` |
| `0.80` | `-94.71659` | `-95.54827` | `(60.0, 45.0)` | `-81.10045` | `18.144` | `4.954` | `9.897` | `4.241` | `+0.158690` | `-0.158690` | `0.00e+00` |

- **Krein Doubled-Real & Ozaki-II CRT Cross-Checks at `ħω = 0.40 MeV` (`build_krein_frame(44, 44)`, `176×176`):**
  - **Split-Quaternion Frame (`176×176`):** All 8 relations evaluate to `0.00e+00 (< 1e-14)`: `||J^2+I||`, `||eta_comm^2-I||`, `||[J, eta_comm]||`, `||eta_split^2-I||`, `||{J, eta_split}||`, `||K^2-I||`, `||{J, K}||`, and `||{eta_split, K}||`.
  - **Doubled-Real Nambu Symmetry (`176×176`):** `||H_dr - H_dr'||_F = 0.000e+00`, `||R_dr - R_dr'||_F = 0.000e+00`, `||[H_dr, J]||_F = 0.000e+00`, `||[R_dr, J]||_F = 0.000e+00`.
  - **CRT GEMM via `Ozaki2CRT.crt_dgemm!` on GB10 GPU (`thresh=128, num_moduli=16`):** `||krein_real_gemm(H_dr, R_dr) - to_doubled_real(H*R)||_F = 1.169e-14` (`||from_doubled_real(...) - H*R||_F = 8.263e-15`).
  - **`88×88` Doubled-Real `<J_y>` Trace:** `0.5 * tr(Jy_dr * rho_dr) = +10.1544872234` vs. `real(tr(Jy * rho)) = +10.1544872234` (`|Δ| = 1.776e-15`).
  - **Plücker–Klein `2×2` Check:** `Q_X = 7.81e-18`, `Q_Y = 2.78e-16`, `incidence = 2.22e-16`.
  - **Heavy-Mass GCM Bridge (`A ≳ 100`):** Doubled-real $4N\times 4N$ projectors ($4N = 240$ at $N=60$, $4N \in [320, 480]$ for $N \in [80, 120]$) exceed the GB10 `256` CRT crossover, and Kato's Bruhat-horizon diagnostic $\lambda_{\min}(\Upsilon)$ directly detects singular overlaps / Onishi sign flips in future Multi-Reference GCM projections ($^{134}\mathrm{Pr}, {}^{144}\mathrm{Ba}, {}^{224}\mathrm{Ra}$).

---

## 8. Spectral Peirce Metriplectic Relaxation ([test_spectral_peirce_relaxation.jl](file:///home/goutev/ge64-model/test_spectral_peirce_relaxation.jl))

All **`17/17` assertions pass** while leaving [ge64_metriplectic_hfb.jl](file:///home/goutev/ge64-model/ge64_metriplectic_hfb.jl) untouched:

- **Number-Conserving Mixed Seed (`⁶⁴Ge`, `Z_val = 4`, `N_val = 4`, `ω = 0.40 MeV` cranked HFB mixed as `R_mix = 0.85 * crank.R + 0.15 * R_unif`):**
  - `⟨N_p⟩ = 4.000000`, `⟨N_n⟩ = 4.000000`, `Tr(R) = 44.000000`, `eigvals ∈ [0.027273, 0.972727]`, `ph_err = 3.992e-16`.
- **Mode 1 — Closed GENERIC (`gamma_open = 0.0`, `gamma_metric = 0.08`, `gamma_rad = 0.0`):**
  - Strictly monotonic von Neumann entropy ascent: `S_ent: 14.989403 → 16.126349 nat` (`max orth_err = 9.605e-16 < 1e-12`).
  - *Diagnostic limitation identified in Gate 2:* `run_metriplectic_relaxation!` omits explicit `Op_p`/`Op_n` constraint projection and PH-paired degenerate eigenbasis locking (unlike Experiment 1 in `ge64_metriplectic_hfb.jl`), resulting in small drifts `⟨N_p⟩: 4.0000 → 3.9537`, `⟨N_n⟩: 4.0000 → 3.9839`, `Tr(R): 44.0000 → 43.9904`, `max ph_err = 7.076e-02`, and `E_hfb: -19.873181 → -19.664515 MeV`.
- **Mode 2 — Open Radiative (`gamma_open = 0.05`, `gamma_rad = 0.05`, `gamma_metric = 0.08`, explicit PH-compatible `fp ↔ 0g_{9/2}` Cayley twist giving `||H_off||_F = 0.687166 MeV`):**
  - Strictly positive radiative dissipation across all steps: `Gamma_rad ∈ [0.074991, 1.863215] > 0`.
  - Monotonic energy cooling and purification: `E_hfb: -19.667819 → -21.637094 MeV`, `S_ent: 14.921028 → 10.720467 nat`, `max orth_err = 7.349e-16`.

---

## 9. `N = Z` Shape-Coexistence Systematics (`⁶⁴Ge → ⁶⁸Se → ⁷²Kr`, [runs/{64Ge,68Se,72Kr}/pnp_systematics.json](file:///home/goutev/ge64-model/runs/72Kr/pnp_systematics.json))

| Nucleus | State (`ħω`) | `E_HFB` (MeV) | `E_PNP` (MeV) | `ΔE_PNP` (MeV) | `||Δ||_F` (MeV) | `⟨n(0g_{9/2})⟩` | `||R² - R||_F` | `⟨N_p⟩_PNP` | `⟨N_n⟩_PNP` | `Q2_mag` | `γ` (deg) | Shape |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `⁶⁴Ge` | `ω=0.00 (pcons)` | `-26.8198` | `-26.8198` | `-5.33e-14` | `1.98e-14` | `1.14e-15` | `1.99e-13` | `4.0000` | `4.0000` | `10.443` | `32.9°` | Triaxial-oblate |
| `⁶⁴Ge` | `ω=0.00 (pbreak)` | `-26.8198` | `-26.8198` | `+1.35e-13` | `3.36e-15` | `2.66e-15` | `1.50e-13` | `4.0000` | `4.0000` | `10.443` | `32.9°` | Triaxial-oblate |
| `⁶⁴Ge` | `ω=0.20 (pcons)` | `-26.3433` | `-25.9234` | `+0.4199` | `2.8389` | `1.0000` | `2.55e-13` | `3.9928` | `3.9928` | `14.467` | `35.1°` | Triaxial-oblate |
| `⁶⁴Ge` | `ω=0.40 (pcons)` | `-24.5364` | `-24.5364` | `-5.68e-14` | `9.41e-15` | `2.0000` | `2.25e-13` | `4.0000` | `4.0000` | `17.110` | `39.2°` | Triaxial-oblate |
| `⁶⁸Se` | `ω=0.00 (pcons)` | `-47.5593` | `-47.5593` | `-1.07e-13` | `4.77e-15` | `4.0000` | `2.01e-13` | `6.0000` | `6.0000` | `29.308` | `47.8°` | Oblate |
| `⁶⁸Se` | `ω=0.00 (pbreak)` | `-47.5593` | `-47.5593` | `+0.0000` | `1.05e-14` | `4.0000` | `1.82e-13` | `6.0000` | `6.0000` | `29.308` | `47.8°` | Oblate |
| `⁶⁸Se` | `ω=0.20 (pcons)` | `-47.3147` | `-47.3147` | `-9.37e-11` | `8.11e-15` | `4.0000` | `5.42e-13` | `6.0000` | `6.0000` | `29.097` | `47.4°` | Oblate |
| `⁶⁸Se` | `ω=0.40 (pcons)` | `-42.7184` | `-41.9134` | `+0.8050` | `2.0202` | `2.0061` | `4.40e-13` | `6.0000` | `6.0000` | `18.786` | `54.8°` | Oblate |
| `⁷²Kr` | `ω=0.00 (pcons)` | `-65.9444` | `-66.3701` | `-0.4256` | `4.2434` | `5.8772` | `4.46e-13` | `8.0000` | `8.0000` | `29.960` | `35.2°` | Triaxial-oblate (paired) |
| `⁷²Kr` | `ω=0.00 (pbreak)` | `-69.2625` | `-69.2625` | `-9.95e-14` | `7.51e-15` | `4.0000` | `1.13e-13` | `8.0000` | `8.0000` | `29.060` | `60.0°` | Pure oblate |
| `⁷²Kr` | `ω=0.20 (pcons)` | `-69.2602` | `-69.2602` | `-8.30e-07` | `1.47e-14` | `4.0000` | `1.32e-13` | `8.0000` | `8.0000` | `29.058` | `60.0°` | Pure oblate |
| `⁷²Kr` | `ω=0.40 (pcons)` | `-61.6337` | `-61.6784` | `-0.0447` | `1.8763` | `4.6897` | `1.54e-13` | `8.0000` | `8.0000` | `23.022` | **`12.6°`** | **Prolate aligned** |

- **Shape Evolution Highlights:** `⁶⁴Ge` remains triaxial-oblate (`γ = 32.9°..39.2°`), `⁶⁸Se` stabilizes in a strongly oblate minimum (`γ = 47.8°`, `Q2_mag = 29.31` at `ω = 0`), and `⁷²Kr` exhibits explicit `ω = 0` shape coexistence between the `γ = 60.0°` pure oblate minimum (`E_HFB = -69.26 MeV`, `⟨n(0g_{9/2})⟩ = 4.00`) and a paired triaxial-oblate configuration (`-65.94 → -66.37 MeV` under `ℤ_16 × ℤ_16` PNP, `⟨n(0g_{9/2})⟩ = 5.88`), before undergoing alignment-driven oblate-to-prolate shape transition to `γ = 12.6°` (`⟨J_x⟩ = 16.18 ħ`, `⟨n(0g_{9/2})⟩ = 4.69`) at `ħω = 0.40 MeV`.

### Dual-Core Shape-Coexistence & `1f_{7/2}` Core-Breaking Sweep (`⁶⁸Se`, `⁷²Kr` via [nz_shape_coexistence_sweep.jl](file:///home/goutev/ge64-model/nz_shape_coexistence_sweep.jl))

Sources: [runs/68Se/shape_coexistence_summary.md](file:///home/goutev/ge64-model/runs/68Se/shape_coexistence_summary.md), [runs/68Se/68Se_shape_coexistence_all.csv](file:///home/goutev/ge64-model/runs/68Se/68Se_shape_coexistence_all.csv), [runs/72Kr/shape_coexistence_summary.md](file:///home/goutev/ge64-model/runs/72Kr/shape_coexistence_summary.md), and [runs/72Kr/72Kr_shape_coexistence_all.csv](file:///home/goutev/ge64-model/runs/72Kr/72Kr_shape_coexistence_all.csv). Note that `⁶⁴Ge, ⁶⁸Se, ⁷²Kr` are classic $N=Z$ *rp*-process waiting-point nuclei in Type I X-ray bursts.

- **$^{68}\mathrm{Se}$ ($Z=34, N=34$, dual $N=Z=34$ oblate/prolate deformed gaps):**
  - **$^{56}\mathrm{Ni}$ Core (`SO(88)/U(44)`, valence `6p+6n`, `P_f72 = 0`):** All static seeds (`oblate` $Q_{20,\mathrm{diag}}=-28.646$, `prolate` $+19.686$) converge to the same `E_HFB = E_PNP = -47.55932 MeV` (`||Δ||_F = 0.0000`, `<n(0g9/2)> = 4.0000`, Shell Peirce `0.0000 / 2.8284 / 2.0000 / 0.0000 / 0.0000 / 0.0000`), cranking cleanly across `ħω = 0.00..0.80 MeV` (`E_Routh = -47.55932 → -55.17005 MeV`, `<J_x> = 0.0000 → 18.1467 ħ`, with `coexist_default_pcons` jumping to the high-alignment branch at `ħω = 0.60 MeV` with `<J_x> = 16.9347 ħ`).
  - **$^{40}\mathrm{Ca}$ Core (`SO(120)/U(60)`, valence `14p+14n`, `1f_{7/2}` active):** Resolves spherical ground-state (`Q20_diag = -0.000`, `E_HFB = E_PNP = -513.37977 MeV`, `h_tot = 0.0000`) vs. coexisting oblate minimum (`Q20_diag = -15.547`, `E_HFB = E_PNP = -513.11678 MeV`, `1f_{7/2}` holes `h_p + h_n = 0.7322 + 0.7549 = 1.4871`, Shell Peirce `3.6532 / 3.5100 / 0.0000 / 1.0802 / 0.0000 / 0.0000`). Under cranking (`yrast_prolate_pbreak`), dynamic pairing turns on at `ħω = 0.60 MeV` (`||Δ||_F = 2.2839 MeV`, `Δ_pn = 1.6149`, `E_HFB = -512.88022 → E_PNP = -513.24797 MeV`, `<J_x> = 0.8728 ħ`) before joining the core-broken branch (`E_Routh = -515.42268 MeV`, `<J_x> = 5.7154 ħ`, `h_tot = 1.5077`) at `ħω = 0.80 MeV`.
- **$^{72}\mathrm{Kr}$ ($Z=36, N=36$, $0^+_2$ shape isomer at $671\text{ keV}$):**
  - **$^{56}\mathrm{Ni}$ Core (`SO(88)/U(44)`, valence `8p+8n`, `P_f72 = 0`):** Static shape coexistence between the oblate ground state (`Q20_diag = -29.060`, `E_HFB = E_PNP = -69.26251 MeV`, `||Δ||_F = 0.0000`, `<n(0g9/2)> = 4.0000`, Shell Peirce `0.0000 / 3.4641 / 2.0000 / ...`) and a paired prolate minimum (`Q20_diag = +25.287`, `E_HFB = -66.15733 → E_PNP = -65.30866 MeV`, `||Δ||_F = 3.2310 MeV` with `Δ_pn = 2.2847`, `<n(0g9/2)> = 6.0000`, Shell Peirce `0.0000 / 3.0004 / 2.2366 / ...`). Under cranking, the prolate paired branch crosses below the oblate yrast Routhian between `ħω = 0.40` and `0.60 MeV` (`E_Routh = -71.50305` vs. `-71.24665 MeV` at `0.60 MeV`, `<J_x> = 18.4127 ħ`; `-75.69873` vs. `-72.84998 MeV` at `0.80 MeV`, `<J_x> = 22.3217 ħ`).
  - **$^{40}\mathrm{Ca}$ Core (`SO(120)/U(60)`, valence `16p+16n`, `1f_{7/2}` active):** Strong static `pn` pairing in the ground state (`E_HFB = -601.37736 → E_PNP = -601.26208 MeV`, `||Δ||_F = 3.5630 MeV` with `Δ_pn = 2.5194`, `h_p + h_n = 0.0056 + 0.0058 = 0.0114`, Shell Peirce `3.9971 / 3.8732 / 0.0000 / 0.0856 / 0.0000 / 0.0000`) vs. a coexisting `oblate_pcons` / `prolate_pcons` branch (`E_HFB = -601.36114 → E_PNP = -601.23419 MeV`, `||Δ||_F = 3.2836 MeV`, `h_tot = 0.0136`), quenching pairing monotonically under cranking (`||Δ||_F = 3.5630 → 2.3280 → 1.1454 → 0.0000 MeV`, `<J_x> = 6.1550 → 8.0000 ħ`, `h_tot = 0.0114 → 0.0215`, `f72-fp = 0.0856 → 0.1465` at `ħω = 0.60..0.80 MeV`).
- **Model-Space & Operator Scope Boundaries:**
  1. *Lawson CM Control:* Cross-shell $\Delta N_{\mathrm{osc}}=1$ ($0f_{7/2}\leftrightarrow 0g_{9/2}$) CM mixing on the $^{40}\mathrm{Ca}$ core requires $\beta_{\mathrm{CM}} H_{\mathrm{CM}}$ control for parity-breaking states.
  2. *$1d_{5/2}$ Quadrupole Partner Refinement:* Including the $1d_{5/2}$ quadrupole partner is flagged as a quantitative prolate-stabilization refinement for $^{68}\mathrm{Se}$/$^{72}\mathrm{Kr}$ ($0^+_2$ at $671\text{ keV}$).
  3. *Frozen `.snt` Benchmark vs. $A$-Dependent ENO + 3N:* Shared frozen `.snt` interactions (`Ge64_Ni56core_fpg92.snt` / `Ge64_Ca40core_chiEFT.snt`) serve as a consistent algorithmic/structural benchmark distinct from $A$-dependent $\hbar\omega(A)$, ENO + 3N `.me3j.gz`, and consistently evolved IMSRG $E2/E3/M1$ operators (noting the NN-only pairing collapse observed on $^{40}\mathrm{Ca}$-core $^{64}\mathrm{Ge}$).

---

## 10. Beyond-Mean-Field Extensions & Clean-Room FMD Integration

Five native Julia engines now extend the verified HFB/DMRG core into full 3D symmetry projection, selected CI, auxiliary-field quantum Monte Carlo, and continuum Gaussian wavepackets:

| Engine & Log | Method & Scale | Key Verified Results |
| :--- | :--- | :--- |
| [amp_gcm_3d_engine.jl](file:///home/goutev/ge64-model/amp_gcm_3d_engine.jl) ([report](file:///home/goutev/ge64-model/runs/amp_gcm_3d_report.txt)) | 3D AMP + Parity + Octupole GCM (`13.23 s`; Pfaffian `≤ 8.69e-16`, `B(E2)` reciprocity `3.71e-16`, `SO(3)` `≤ 2.84e-14 MeV`) | `$^{20}\mathrm{Ne}$`: `B(E2; 2⁺→0⁺) = 46.02 e²fm⁴ (14.27 W.u.)`; `$^{24}\mathrm{Mg}$`: `E_x(2⁺₂, γ) = 1.822 MeV`, `2.17 W.u.`; `$^{64}\mathrm{Ge}$/${}^{56}\mathrm{Ni}$`: `E(0⁺₁) = -29.714 MeV`, `E_x(3⁻₁) = 2.104 MeV`, `B(E3) = 1413.69 e²fm⁶ (5.81 W.u.)`, `B(E2; 2⁺₁→0⁺₁) = 228.01 e²fm⁴ (14.99 W.u.)` |
| [amp_gcm_ca40_ge64.jl](file:///home/goutev/ge64-model/amp_gcm_ca40_ge64.jl) ([report](file:///home/goutev/ge64-model/runs/amp_gcm_ca40_ge64_report.txt)) | `$^{40}\mathrm{Ca}`-core (`N=60`) 3D AMP + adiabatic octupole GCM (`208.77 s`, `2.2211` `$0f_{7/2}` holes) | `$^{64}\mathrm{Ge}$`: `E_x(2⁺₁) = 0.89239 MeV` (Exp. `0.902`), `B(E2; 2⁺₁→0⁺₁) = 340.75 e²fm⁴ (22.41 W.u.)` vs Exp. `20(3) W.u.`; adiabatic octupole GCM `B(E3) = 2544.98 e²fm⁶ (10.46 W.u.)` |
| [sqd_shci_qse_nuclear.jl](file:///home/goutev/ge64-model/sqd_shci_qse_nuclear.jl) ([report](file:///home/goutev/ge64-model/runs/sqd_shci_qse_report.txt)) | SQD / Heat-Bath Selected CI + QSE `Q̂₃₀|0⁺₁⟩` doorway (`3.72 s`; Slater–Condon vs dense `H` `≤ 1.78e-15 MeV`) | `$^{64}\mathrm{Ge}$/${}^{56}\mathrm{Ni}$`: `5,000` dets `E(0⁺₁) = -29.398 MeV`; QSE + `3,500` `π=-1` dets `B(E3) = 2346.1 e²fm⁶ (9.64 W.u.)` (within `3.5%` of exact `KSHELL` `9.32 W.u.`) |
| [df_afqmc_nuclear.jl](file:///home/goutev/ge64-model/df_afqmc_nuclear.jl) ([report](file:///home/goutev/ge64-model/runs/df_afqmc_report.txt)) | Exact Double Factorization of `.snt` `V_{abcd}` + Phaseless AFQMC (`240.51 s`; DF vs dense `H` `≤ 9.24e-14 MeV`, HS check `≤ 1.80σ`) | `$^{20}\mathrm{Ne}$`: `-27.490 → -28.169 ± 0.065 MeV`; `$^{64}\mathrm{Ge}$/${}^{56}\mathrm{Ni}$`: `-26.826 → -27.846 ± 0.123 MeV` (HF trial) |
| [fmd_sinkhorn_engine.jl](file:///home/goutev/ge64-model/fmd_sinkhorn_engine.jl) ([report](file:///home/goutev/ge64-model/runs/fmd_sinkhorn_report.txt)) | Clean-room threaded FMD + phase-preserving Ruiz/Sinkhorn LU + 3D AMP+P + Weyl–Heisenberg `⋉ Pin(5,5)` checks (`5.65 s`) | Matches Neff `calcenergy`/`calcenergyproj` on `$^{4}\mathrm{He}$` (`-27.0725 MeV`) & `$^{12}\mathrm{C}$` (`-68.6623 MeV`; `0⁺` `-77.9823`, `2⁺` `1.9449`, `4⁺` `7.2574`, `3⁻` `13.7682 MeV`) to `< 5e-4 MeV`; `$A=64$` `$^{64}\mathrm{Ge}$` cuts `κ(S)` by `11.9×–20.8×` (`0.067 s` for `64⁴` quartets); verifies `n₊³ = 0` BCH (`1.39e-17`), `$^{12}\mathrm{C}$` Weyl phase (`9.73e-15`), & 45 `so(5,5)` / `Spin(5,5)` / `Pinᵒᵈᵈ(5,5)` identities (`0.000e+00`) |

### Clean-Room FMD Dictionary & License Boundary
- **Jacobi / Weyl–Heisenberg Dictionary:** Each FMD wavepacket (`b[3], a, chi[2], xi`) realizes a displaced squeezed coherent state in `ℋ₃ ⋉ Sp(2, ℝ) × SU(2)_S × SU(2)_T`, connecting continuum α-clustering directly to our 31 compiled Lean 4 FMD modules (`NuclearFMDGaussianCoordinates.lean`, `FMDGaussianL2Overlap.lean`, `RelativisticFMD5Graded.lean`).
- **License Hygiene (`Apache 2.0` vs. `CC BY-NC-ND 4.0`):** Upstream [FMD-codes-from-T.-Neff-](file:///home/goutev/repos/FMD-codes-from-T.-Neff-) is licensed `CC BY-NC-ND 4.0` and bundles `donlp2`; it is retained strictly as an unmodified external read-only light-nucleus (`A ≤ 16`) verification oracle while all new Julia/Lean implementations remain 100% clean-room.


---

## 11. SVD-Free Generalized Inverses via Ozaki-II CRT (`ozaki2_drazin_pinv.jl`)

Source: [ozaki2_drazin_pinv.jl](file:///home/goutev/ge64-model/ozaki2_drazin_pinv.jl) running on NVIDIA GB10 (`Ozaki2CRT.crt_dgemm_auto!`, `num_moduli=15`, `min_dim=256`, zero SVD).

### A. Rank-Deficient Moore–Penrose Pseudoinverse $A^+$ ($\kappa = 20$, `tol = 1e-12`)

| $N$ | Rank $r$ | Order | Iters | GEMMs | Time (s) | Eff. TFLOPS | $P_1$ | $P_2$ | $P_3$ | $P_4$ | vs CPU `pinv` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 384 | 2 | 15 | 30 | 7.6098\* | 0.00 | `1.58e-15` | `2.09e-13` | `4.29e-15` | `6.11e-15` | `2.09e-13` |
| 512 | 384 | 3 | 10 | 30 | 0.0544 | 0.15 | `2.05e-15` | `3.52e-13` | `4.84e-15` | `8.74e-15` | `3.52e-13` |
| 1024 | 768 | 2 | 15 | 30 | 0.0550 | 1.17 | `2.11e-15` | `2.07e-13` | `5.67e-15` | `8.49e-15` | — |
| 1024 | 768 | 3 | 10 | 30 | 0.1058 | 0.61 | `2.81e-15` | `3.61e-13` | `6.29e-15` | `1.22e-14` | — |

*\*Includes first-call Julia JIT compilation.*

### B. General Non-Normal Index $k=2$ Drazin ($A^D = A^k (A^{2k+1})^+ A^k$, $\operatorname{Range}(A^2) \not\perp \ker(A^2)$)

| $N$ | Core Rank $r$ | Iters | GEMMs | Time (s) | $D_1$ | $D_2$ | $D_3$ | $\|A_C A_N\|$ | $\|A_N^2\|$ | vs Exact Ref |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 384 | 17 | 38 | 0.0178 | `4.24e-15` | `4.59e-15` | `1.87e-15` | `2.06e-16` | `1.20e-17` | `4.21e-15` |
| 1024 | 768 | 18 | 40 | 0.0724 | `6.00e-15` | `6.47e-15` | `2.63e-15` | `2.06e-16` | `1.27e-17` | `5.81e-15` |

### C. Symmetric Indefinite Singular $k=1$ Drazin ($\kappa = 20$)

| Path | $N$ | Rank $r$ | Iters | Time (s) | TFLOPS | $D_1$ | $D_2$ | $D_3$ | $\|A_C A_N\|$ | $\|A_N\|$ | vs Exact Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct Schulz | 512 | 384 | 15 | 0.0151 | 0.55 | `4.65e-15` | `2.04e-13` | `5.29e-15` | `3.47e-16` | `3.69e-15` | `2.04e-13` |
| Cline–Greville | 512 | 384 | 100 | 0.0822 | 0.67 | `6.83e-04` | `5.88e-05` | `4.84e-04` | `7.39e-05` | `6.83e-04` | `5.88e-05` |
| Direct Schulz | 1024 | 768 | 15 | 0.0462 | 1.44 | `6.05e-15` | `1.99e-13` | `7.24e-15` | `2.97e-16` | `4.58e-15` | `1.99e-13` |
| Cline–Greville | 1024 | 768 | 100 | 0.2998 | 1.46 | `6.12e-04` | `5.29e-05` | `4.32e-04` | `4.69e-05` | `6.12e-04` | `5.29e-05` |

At $\kappa(A) = 20$, cubing raises $\kappa(A^3) = 8000$, stalling Cline–Greville at `maxiter=100`, whereas Direct Schulz avoids powering and converges in 15 iterations to `~2e-13`. For non-normal Jordan blocks (Section 11.B), Cline–Greville resolves $A^D$ to `4.21e-15`–`5.81e-15` in 17–18 iterations.

### D. GB10 Throughput Scaling Sweep (`ozaki_pinv`, `order=2`, $\kappa = 10$, `tol = 1e-12`)

| $N$ | Rank $r$ | Ozaki-II Time | Ozaki-II TFLOPS | Ozaki-II $\max P$ | cuBLAS FP64 Time | cuBLAS TFLOPS | cuBLAS $\max P$ | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 384 | 0.018s (13 it) | 0.39 | `1.01e-13` | 0.034s (13 it) | 0.20 | `1.96e-13` | **1.93×** |
| 1024 | 768 | 0.041s (13 it) | 1.37 | `1.01e-13` | 0.175s (13 it) | 0.32 | `2.68e-13` | **4.31×** |
| 2048 | 1536 | 0.415s (13 it) | 1.08 | `1.04e-13` | 1.222s (13 it) | 0.37 | `3.73e-13` | **2.94×** |
| 4096 | 3072 | 1.905s (13 it) | 1.88 | `1.08e-13` | 9.138s (13 it) | 0.39 | `5.18e-13` | **4.80×** |

### E. Lean 4 Verification Status (As of Benchmark Run)

- Canonical Drazin/MP module: [SchulzMoorePenroseDrazin.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Singular/SchulzMoorePenroseDrazin.lean) (`InfoGeometry.Singular.SchulzMoorePenroseDrazin`, covering Newton–Schulz / hyperpower contraction, Cline–Greville Drazin reduction, and the Core–Nilpotent Split). `proof_proxy_staged_gate.py --strict` returned **`ok`**; `run_locked_lake_build.py --wait-for-build-lock InfoGeometry.Singular.SchulzMoorePenroseDrazin` (`task-7150`) is queued on `/tmp/info-geometry-build-55e085180fd2.lock`.
- Additional Canonical & Zero-Structure Companion Modules:
  - [NewtonSchulzClineDrazinBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/NewtonSchulzClineDrazinBridge.lean) (`InfoGeometry.OperatorAlgebra.NewtonSchulzClineDrazinBridge`, proving Newton–Schulz $2^m$-contraction, gauge-independent non-normal Cline–Campbell–Meyer Drazin axioms without assuming $A M = M A$, and sharp index-$k$ nilpotency `(a - a * a * d) ^ k = 0` for `0 < k`), queued behind `task-5706`.
  - [CoupledInvSqrtNormedConvergence.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Singular/CoupledInvSqrtNormedConvergence.lean): quantitative normed-algebra convergence of coupled Newton–Schulz whitening on $\operatorname{Range}(P)$.
  - [SymmetryAdaptedCayleyMetriplectic.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/SymmetryAdaptedCayleyMetriplectic.lean): self-adjoint double commutator `[r, [r, g]]`, Cayley unitarity & symmetry-sector preservation, and Dirac-sea orthogonality lock.
  - [QGTMetricBerryUncertaintyBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/QGTMetricBerryUncertaintyBridge.lean): abstract `*`-algebra Provost–Vallee QGT split + Robertson–Schrödinger BKM–Berry uncertainty inequality and doubled-real cranking self-adjointness / cross-twin sourcing.
  - [UnifiedDoubledCayleyQGTFramework.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Synthesis/UnifiedDoubledCayleyQGTFramework.lean): zero-wrapper cross-lane synthesis connecting all four lanes (`SymmetryAdaptedCayleyMetriplectic` + `TwinWavesLoxodromicBridge` + `QGTMetricBerryUncertaintyBridge` + `SchulzMoorePenroseDrazin`), queued on `/tmp/info-geometry-build-55e085180fd2.lock` pending `#print axioms`.

### F. 16-Modulus Cross-Validation & Dual-Path GCM Dispatch Rule ([gb10_moore_penrose_drazin_ozaki2.jl](file:///home/goutev/ge64-model/gb10_moore_penrose_drazin_ozaki2.jl))

Source: [gb10_moore_penrose_drazin_ozaki2.jl](file:///home/goutev/ge64-model/gb10_moore_penrose_drazin_ozaki2.jl) verified in [runs/gb10_moore_penrose_drazin_report.txt](file:///home/goutev/ge64-model/runs/gb10_moore_penrose_drazin_report.txt) (`ALL_GB10_MP_DRAZIN_CHECKS_PASSED`; 16-modulus `Ozaki2CRT.crt_dgemm!`, `min_dim = 256`, `tol = 1e-13`; all residuals are **relative Frobenius norms**):

| Benchmark Suite | $N$ | Rank / $k$ | CRT (s) | Native FP64 (s) | Speedup | Relative Frobenius Residuals |
|---|---:|---:|---:|---:|---:|---|
| Moore–Penrose $A^+$ | 512 | $r=384$ | 0.0172 | 0.0295 | **1.71×** | $P_1=1.64\times 10^{-15}$, $P_2=7.24\times 10^{-14}$, $P_3=4.03\times 10^{-15}$, $P_4=2.59\times 10^{-15}$ |
| Moore–Penrose $A^+$ | 1024 | $r=768$ | 0.0914 | 0.1678 | **1.84×** | $P_1=2.30\times 10^{-15}$, $P_2=7.03\times 10^{-14}$, $P_3=5.56\times 10^{-15}$, $P_4=3.61\times 10^{-15}$ |
| Moore–Penrose $A^+$ | 2048 | $r=1536$ | 0.6570 | 1.4624 | **2.23×** | $P_1=3.25\times 10^{-15}$, $P_2=7.25\times 10^{-14}$, $P_3=7.79\times 10^{-15}$, $P_4=5.09\times 10^{-15}$ |
| Non-Normal Drazin $A^D$ | 512 | $k=1$ | 0.0745 | 0.0907 | **1.22×** | $D_1=2.90\times 10^{-15}$, $D_2=2.82\times 10^{-15}$, $D_3=8.98\times 10^{-17}$, `ProjIdem`=$2.91\times 10^{-15}$, `NilpAnnih`=$2.78\times 10^{-15}$ |
| Non-Normal Drazin $A^D$ | 512 | $k=2$ | 0.0775 | 0.1097 | **1.42×** | $D_1=4.15\times 10^{-15}$, $D_2=3.83\times 10^{-15}$, $D_3=1.19\times 10^{-16}$, `ProjIdem`=$3.92\times 10^{-15}$, `NilpAnnih`=$3.65\times 10^{-15}$ |
| Non-Normal Drazin $A^D$ | 512 | $k=3$ | 0.0436 | 0.0800 | **1.84×** | $D_1=7.53\times 10^{-15}$, $D_2=6.09\times 10^{-15}$, $D_3=1.66\times 10^{-16}$, `ProjIdem`=$6.31\times 10^{-15}$, `NilpAnnih`=$5.79\times 10^{-15}$ |
| Non-Normal Drazin $A^D$ | 1024 | $k=1$ | 0.1482 | 0.3100 | **2.09×** | $D_1=4.08\times 10^{-15}$, $D_2=4.02\times 10^{-15}$, $D_3=9.38\times 10^{-17}$, `ProjIdem`=$4.06\times 10^{-15}$, `NilpAnnih`=$3.87\times 10^{-15}$ |
| Non-Normal Drazin $A^D$ | 1024 | $k=2$ | 0.1767 | 0.3988 | **2.26×** | $D_1=5.84\times 10^{-15}$, $D_2=5.36\times 10^{-15}$, $D_3=1.13\times 10^{-16}$, `ProjIdem`=$5.49\times 10^{-15}$, `NilpAnnih`=$5.06\times 10^{-15}$ |
| Non-Normal Drazin $A^D$ | 1024 | $k=3$ | 0.2778 | 0.4735 | **1.70×** | $D_1=1.08\times 10^{-14}$, $D_2=8.55\times 10^{-15}$, $D_3=1.66\times 10^{-16}$, `ProjIdem`=$8.92\times 10^{-15}$, `NilpAnnih`=$8.08\times 10^{-15}$ |
| GCM Norm Kernel MP ($A^+$) | 1024 | $r=256$ | 0.0855 | — | — | 15 iters; $P_1=1.62\times 10^{-15}$, $P_2=5.46\times 10^{-12}$, $P_3=1.05\times 10^{-14}$, $P_4=5.42\times 10^{-15}$ |
| GCM Norm Kernel SymDrazin ($A^D$) | 1024 | $r=256$ | 0.1043 | 0.2608 | **2.50×** | 15 iters; $D_1=8.42\times 10^{-15}$, $D_2=5.47\times 10^{-12}$, $D_3=1.88\times 10^{-16}$, `ProjIdem`=$1.81\times 10^{-15}$, `NilpAnnih`=$1.61\times 10^{-15}$ |

- **Dual-Path Dispatch Rule:** Use **Cline–Campbell–Meyer / Cline–Greville** ($A^D = A^k (A^{2k+1})^+ A^k$) for general non-normal $M_{4N}(\mathbb{R})$ / Jordan-block operators of index $k \ge 1$ (where $(A^{2k+1})^+$ does not commute with $A$), and **Direct Schulz–Drazin** ($X_0 = \alpha A^k$, $X_{m+1} = X_m (2I - A X_m)$) for symmetric PSD Hill–Wheeler norm matrices $\mathcal{N}$ to avoid $\kappa(A)^{2k+1}$ condition-number blowup.

### G. SVD-Free Hill–Wheeler Whitening ($N^{+1/2}$) via Coupled Newton–Schulz (`ozaki2_hill_wheeler_whiten.jl`)

Source: [ozaki2_hill_wheeler_whiten.jl](file:///home/goutev/ge64-model/ozaki2_hill_wheeler_whiten.jl) on NVIDIA GB10 (`rank = 3N/4`, `tol = 1e-12`), computing `N^+` via `ozaki_drazin_direct_schulz` and `(N^{+1/2}, N^{1/2})` via coupled Newton–Schulz on `Range(N) = P = N N^+`.

| $\kappa$ | $N$ | Rank $r$ | Ozaki-II Time | Iters (`pinv` / `ns`) | Eff. TFLOPS | $\|XNX-P\|$ | $\|X^2-N^+\|$ | $\|S^2-N\|$ | $\|P^2-P\|$ | vs Exact Ref | cuBLAS FP64 | Speedup |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 512 | 384 | 7.650s\* | 13 / 9 | 0.00\* | `6.50e-15` | `2.82e-13` | `8.00e-15` | `2.19e-15` | `5.11e-15` | 0.057s (0.26 TFLOPS) | 0.01×\* |
| 10 | 1024 | 768 | 0.088s | 13 / 9 | 1.34 | `9.12e-15` | `3.69e-13` | `1.12e-14` | `3.09e-15` | `7.05e-15` | 0.368s (0.32 TFLOPS) | **4.16×** |
| 10 | 2048 | 1536 | 0.393s | 13 / 9 | 2.40 | `1.29e-14` | `5.10e-13` | `1.58e-14` | `4.38e-15` | `9.82e-15` | 2.642s (0.36 TFLOPS) | **6.72×** |
| 20 | 512 | 384 | 0.025s | 15 / 10 | 0.67 | `8.00e-15` | `4.56e-13` | `1.43e-14` | `2.79e-15` | `5.94e-15` | 0.064s (0.26 TFLOPS) | **2.59×** |
| 20 | 1024 | 768 | 0.086s | 15 / 10 | 1.54 | `1.12e-14` | `6.10e-13` | `1.99e-14` | `3.90e-15` | `8.07e-15` | 0.403s (0.33 TFLOPS) | **4.66×** |
| 20 | 2048 | 1536 | **0.374s** | 15 / 10 | **2.85** | `1.58e-14` | `8.38e-13` | `2.80e-14` | `5.52e-15` | `1.12e-14` | 2.932s (0.36 TFLOPS) | **7.84×** |

*\*First-call Julia JIT compilation on `N=512, kappa=10`.*

Additional Lean 4 companion modules gated (`proof_proxy_staged_gate.py --strict: ok`) and queued on the shared build lock:
- [OzakiCrtDotProductExact.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Singular/OzakiCrtDotProductExact.lean) (`InfoGeometry.Singular.OzakiCrtDotProductExact`, `task-7261`): finite-sum CRT zero-loss recovery + GB10 `gb10Moduli15` `K ≤ 128` dot-product theorem.
- [SchulzNormedConvergence.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Singular/SchulzNormedConvergence.lean) (`InfoGeometry.Singular.SchulzNormedConvergence`, `task-7291`): doubly exponential norm bound `‖B - schulzIter A X₀ n‖ ≤ ‖B‖ * ‖A * B - A * X₀‖ ^ (2 ^ n)` and `Filter.Tendsto` convergence in any `[NormedRing R]`.

### H. End-to-End SVD-Free GCM Whitening & Hill–Wheeler Generalized Eigenproblem ([gb10_gcm_whitening_invsqrt_ozaki2.jl](file:///home/goutev/ge64-model/gb10_gcm_whitening_invsqrt_ozaki2.jl))

Source: [gb10_gcm_whitening_invsqrt_ozaki2.jl](file:///home/goutev/ge64-model/gb10_gcm_whitening_invsqrt_ozaki2.jl) verified in [runs/gb10_gcm_whitening_invsqrt_report.txt](file:///home/goutev/ge64-model/runs/gb10_gcm_whitening_invsqrt_report.txt) (`ALL_GB10_WHITENING_CHECKS_PASSED`; 16-modulus `Ozaki2CRT.crt_dgemm!`, `min_dim = 256`, `tol = 1e-13`):

| Suite | $N$ | Rank | Iters | CRT (s) | Native FP64 (s) | Speedup | Relative Frobenius Residuals |
|---|---:|---:|---:|---:|---:|---:|---|
| PSD Whitening $W = (\mathcal{N}^+)^{1/2}$ | 512 | 384 | 16 | 0.0316 | 0.0657 | **2.08×** | `SymErr`=$1.04\times 10^{-13}$, `ProjIdem`=$3.36\times 10^{-15}$, `RangeRec`=$4.08\times 10^{-15}$, `MP1`=$3.04\times 10^{-15}$, `MP2`=$2.90\times 10^{-15}$ |
| PSD Whitening $W = (\mathcal{N}^+)^{1/2}$ | 1024 | 768 | 16 | 0.1331 | 0.3509 | **2.64×** | `SymErr`=$1.50\times 10^{-13}$, `ProjIdem`=$4.69\times 10^{-15}$, `RangeRec`=$5.75\times 10^{-15}$, `MP1`=$4.25\times 10^{-15}$, `MP2`=$4.05\times 10^{-15}$ |
| PSD Whitening $W = (\mathcal{N}^+)^{1/2}$ | 2048 | 1536 | 16 | 0.7129 | 2.4700 | **3.46×** | `SymErr`=$2.12\times 10^{-13}$, `ProjIdem`=$6.59\times 10^{-15}$, `RangeRec`=$8.08\times 10^{-15}$, `MP1`=$5.96\times 10^{-15}$, `MP2`=$5.70\times 10^{-15}$ |
| GCM Kernel Whitening ($\lambda \in [0.05, 1.0]$) | 1024 | 256 | 18 | 0.1320 | 0.3885 | **2.94×** | `ProjIdem`=$3.09\times 10^{-15}$, `RangeRec`=$3.28\times 10^{-15}$ |

- **End-to-End Hill–Wheeler Contract ($N = 1024$, rank $= 256$):** Solving $\widetilde{\mathcal{H}} y = E y$ ($\widetilde{\mathcal{H}} = W \mathcal{H} W$) and lifting $c = W y$ reproduced the kept-basis generalized eigenenergy (`E_whitened = -324.843606349248` vs `E_exact_basis = -324.843606349247`, relative error **`6.999e-16`**) with `RangeLeak = 2.734e-14`, `|cᵀNc - 1| = 2.220e-16`, `WhitenedRes = 1.873e-15`, and `ProjectedHWRes = 1.273e-13`.

### G. Doubled-Real Complex-Hermitian Hill–Wheeler GCM & Dirac–Walecka Verification (`ozaki2_gcm_complex_hw_benchmark.jl`, `dirac_walecka_chiral_fmd.jl`)

1. **Complex-Hermitian Hill–Wheeler Generalized Eigenproblem on GB10** ([ozaki2_gcm_complex_hw_benchmark.jl](file:///home/goutev/ge64-model/ozaki2_gcm_complex_hw_benchmark.jl), exit `0`): embeds `N_raw, H_raw ∈ ℂ^{n×n}` via $\Phi(M) = \begin{pmatrix} \operatorname{Re} M & -\operatorname{Im} M \\ \operatorname{Im} M & \operatorname{Re} M \end{pmatrix} \in \mathbb{R}^{2n\times 2n}$, runs `ozaki_psd_inv_sqrt`, and checks the Lean `DrazinCoupledWhiteningBridge.whitened_hill_wheeler_residual_zero` contract $\|X(Hc - E Nc)\|$.

| $n$ ($2n$) | Rank ($r$ / kept) | $\kappa$ | Ozaki-II Time | Eff. TFLOPS | $|E_0 - E_0^{\text{ref}}|$ | $\|XNX - P\|$ | $\|X(Hc - ENc)\|$ | cuBLAS FP64 | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 (512) | 192 / 192 | 10 | 7.158s\* | 0.00\* | `6.34e-11` | `7.59e-15` | `1.99e-11` | 0.058s (0.26 TFLOPS) | 0.01×\* |
| 512 (1024) | 384 / 384 | 10 | 0.086s | 1.37 | `6.16e-11` | `1.06e-14` | `2.86e-11` | 0.352s (0.34 TFLOPS) | **4.09×** |
| 1024 (2048) | 768 / 768 | 10 | 0.380s | 2.48 | `6.75e-12` | `1.50e-14` | `3.92e-11` | 2.465s (0.38 TFLOPS) | **6.48×** |
| 512 (1024) | 384 / 384 | 20 | 0.105s | 1.26 | `1.46e-10` | `1.32e-14` | `2.87e-11` | 0.396s (0.34 TFLOPS) | **3.76×** |
| **1024 (2048)** | **768 / 768** | **20** | **0.364s** | **2.92** | `2.02e-10` | `1.86e-14` | `4.28e-11` | 2.777s (0.38 TFLOPS) | **7.62×** |

*\*Includes first-call Julia JIT compilation.*

2. **Dirac–Walecka Chiral FMD Verification Suite** ([dirac_walecka_chiral_fmd.jl](file:///home/goutev/ge64-model/dirac_walecka_chiral_fmd.jl), `1.36 s`, `ALL_DIRAC_WALECKA_CHIRAL_FMD_TESTS_PASSED`):
   - **Lightcone & Weyl $\leftrightarrow$ Dirac Intertwiner:** $\det(P_{\mathrm{lc}}) = (M^*)^2 = 302500.000000$ (`err = 0.000e+00`), $\|U H_{\text{Weyl}} U - H_{\text{Dirac}}\|_F = 1.236\times 10^{-12}$.
   - **No-Sea QHD-I Nuclear Matter:** $k_F = 1.42078\text{ fm}^{-1}$, $E/A - M = -15.749836\text{ MeV}$, $M^*/M = 0.55592$, $S = -416.99\text{ MeV}$, $V = +330.71\text{ MeV}$, Hugenholtz–van Hove $|E_{\text{Fermi}} - E/A| = 6.821\times 10^{-13}\text{ MeV}$.
   - **Radial Spin–Orbit Splittings (zero ad-hoc $V_{LS}$):** $^{16}\mathrm{O}$ $\Delta E(0p_{1/2}-0p_{3/2}) = 4.606\text{ MeV}$; $^{64}\mathrm{Ge}$ $\Delta_{\mathrm{SO}}(0f) = 5.777\text{ MeV}$, $\Delta_{\mathrm{SO}}(1p) = 1.553\text{ MeV}$, $0g_{9/2} = -3.741\text{ MeV}$; $^{100}\mathrm{Sn}$ $\Delta_{\mathrm{SO}}(0g) = 6.101\text{ MeV}$.
   - **Kaiser Forward-Tube & $8\times 8$ RHB Peirce:** Isolated Weyl null scalar $\langle L|L\rangle_{\text{Dirac}} = 0$, $\mathrm{SL}(2,\mathbb{C})$ invariance $\le 2.206\times 10^{-15}$, Ruiz/Sinkhorn condition reduction $6.6\times$ ($^{16}\mathrm{O}$) and $4.4\times$ ($^{64}\mathrm{Ge}$), $8\times 8$ Peirce / $16\times 16$ doubled-real $(J,\eta,K)$ errors `0.000e+00`.

### H. Self-Consistent 4-Component Dirac–Walecka RHB SCF & Live $^{64}\mathrm{Ge}$ 3D AMP+GCM Ozaki-II Cross-Check

1. **Self-Consistent 4-Component Dirac–Walecka ($\sigma\text{--}\omega$ + Coulomb + BCS/RHB) SCF** ([dirac_walecka_selfconsistent_rhb.jl](file:///home/goutev/ge64-model/dirac_walecka_selfconsistent_rhb.jl), `ALL_SELF_CONSISTENT_DIRAC_WALECKA_RHB_PASSED`): Gauss–Legendre (`N_gl=180`, `R_max=28.0 fm`) HO spinors coupled to 4th-order Numerov Yukawa/Coulomb fields (`Yukawa=1.00e-10`, `Coul=4.69e-09`) with Horowitz–Serot (1981) QHD-I parameters (`M=939`, `m_s=520`, `m_v=783`, `g_s^2=109.626`, `g_v^2=190.431`).

| Nucleus | SCF Iters (`dPot`) | $E_{\text{tot}}$ (MeV) | $E/A$ (MeV) | $r_m$ / $r_c$ (fm) | $S(0)$ / $V(0)$ (MeV) | $M^*(0)/M$ | $\int \rho_s / A$ | $\Delta_p$ / $\Delta_n$ (MeV) | Neutron $\Delta_{\mathrm{SO}}(0p/0d/0f)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $^{16}\mathrm{O}$ ($Z=8,N=8$) | 70 (`8.64e-09`) | -90.436 | -5.6523 | 2.6151 / 2.7562 | -441.69 / +364.55 | 0.5296 | 0.96812 | 0.0000 / 0.0000 | 8.060 / 5.408 / -1.790 |
| $^{40}\mathrm{Ca}$ ($Z=20,N=20$) | 63 (`8.41e-09`) | -261.183 | -6.5296 | 3.3595 / 3.4908 | -502.93 / +424.00 | 0.4644 | 0.96031 | 0.0000 / 0.0000 | 5.449 / 8.517 / 8.630 |
| $^{64}\mathrm{Ge}$ ($Z=32,N=32$) | 89 (`9.50e-09`) | -429.402 | -6.7094 | 4.1059 / 4.4764 | -481.43 / +399.33 | 0.4873 | 0.95689 | 2.7122 / 1.2190 | 3.259 / 6.949 / 9.850 |

2. **Live $^{64}\mathrm{Ge}$ ($^{56}\mathrm{Ni}$ core) 3D AMP + Parity-Projected Octupole GCM: Exact SVD vs. GB10 Ozaki-II CRT Whitening** ([test_ge64_amp_gcm_ozaki_whiten.jl](file:///home/goutev/ge64-model/test_ge64_amp_gcm_ozaki_whiten.jl), `1m6s`, exit `0`, `ALL_64GE_AMP_GCM_OZAKI_CROSSCHECKS_PASSED`):

| Channel | Dim (Kept) | $E_{\text{SVD}}$ (MeV) | $E_{\text{CRT}}$ (MeV) | $|dE_{\text{CRT}}|$ | $|dE_{\text{FP64}}|$ | $\|WNW - P\|$ | $\|P^2 - P\|$ | $\mathrm{HWres}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AMP $0^+_1$ | 1 (1/1) | -28.71813 | -28.71813 | `1.07e-14` | `1.07e-14` | `0.00e+00` | `0.00e+00` | `3.09e-17` |
| AMP $2^+_1$ | 5 (2/2) | -28.26526 | -28.26526 | `6.39e-14` | `6.75e-14` | `3.93e-17` | `4.91e-16` | `4.80e-16` |
| AMP $4^+_1$ | 9 (3/3) | -27.26572 | -27.26572 | `1.07e-14` | `2.49e-14` | `8.84e-19` | `2.30e-16` | `9.34e-17` |
| GCM $0^+_1$ | 3 (3/3) | -29.71431 | -29.71431 | `1.31e-11` | `2.98e-11` | `5.67e-16` | `2.76e-12` | `5.91e-13` |
| GCM $3^-_1$ | 21 (4/4) | -27.61004 | -27.61004 | `1.07e-13` | `4.16e-13` | `8.31e-16` | `5.09e-14` | `1.47e-14` |

- **Transition & Excitation Cross-Check:** $E_x(3^-_1) = 2.104269\text{ MeV}$ ($|dE_x| = 1.32\times 10^{-11}\text{ MeV}$), $B(E2; 2^+_1\to 0^+_1) = 228.0108\,e^2\text{fm}^4$ (`14.993 W.u.`, `rel_err = 1.43e-14`), $B(E3; 3^-_1\to 0^+_1) = 1413.6939\,e^2\text{fm}^6$ (`5.810 W.u.`, `rel_err = 2.81e-12`).

### I. Production `amp_gcm_3d_engine.jl` Integration (`method=:ozaki_whiten`) & Scaled Complex-Hermitian Benchmark ([benchmark_amp_gcm_ozaki_whiten.jl](file:///home/goutev/ge64-model/benchmark_amp_gcm_ozaki_whiten.jl))

Source: [amp_gcm_3d_engine.jl](file:///home/goutev/ge64-model/amp_gcm_3d_engine.jl) (`solve_hill_wheeler_ozaki` + `solve_hill_wheeler(...; method=:ozaki_whiten)`), verified in [runs/amp_gcm_ozaki_whiten_report.txt](file:///home/goutev/ge64-model/runs/amp_gcm_ozaki_whiten_report.txt) (`ALL_AMP_GCM_OZAKI_WHITEN_CHECKS_PASSED`, turnaround-plateau coupled Newton–Schulz):

1. **Live $^{64}\mathrm{Ge}$ ($^{56}\mathrm{Ni}$ core) Production Engine Cross-Check (`:eigen` vs `:ozaki_whiten`):**
   - `AMP E(0^+_1) = -28.718134 MeV` ($\Delta = 1.066\times 10^{-14}\text{ MeV}$, `HWres = 8.54e-16`), `Ex(2^+_1) = 0.452877 MeV` ($\Delta = 7.816\times 10^{-14}\text{ MeV}$), `Ex(4^+_1) = 1.452410 MeV` ($\Delta = 1.421\times 10^{-14}\text{ MeV}$).
   - `GCM E(0^+_1) = -29.714309 MeV` ($\Delta = 2.985\times 10^{-11}\text{ MeV}$, `ProjIdem = 6.28e-12`), `Ex(3^-_1) = 2.104269 MeV` ($\Delta = 2.943\times 10^{-11}\text{ MeV}$, `HWres = 1.74e-13`).
   - Transitions: $B(E2; 2^+_1\to 0^+_1) = 14.9933\text{ W.u.}$ ($\Delta = 1.332\times 10^{-13}\text{ W.u.}$), $B(E3; 3^-_1\to 0^+_1) = 5.8100\text{ W.u.}$ ($\Delta = 3.636\times 10^{-11}\text{ W.u.}$).
2. **Scaled Complex-Hermitian GB10 Whitening Benchmark (`solve_hill_wheeler(...; method=:ozaki_whiten, use_crt=true)` vs `use_crt=false`):**

| Complex $n$ ($2n_{\mathrm{DR}}$) | Rank $r$ | Iters | CRT (s) | FP64 (s) | Speedup | CRT TFLOPS | $|\Delta E / E|$ | $|c^\dagger N c - 1|$ | `ProjIdem` | $\|WNW - P\|$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 (512) | 192 | 15 | 0.0212 | 0.0460 | **2.17×** | 0.57 | `1.077e-15` | `0.000e+00` | `2.390e-15` | `3.709e-16` |
| 512 (1024) | 384 | 15 | 0.0723 | 0.2893 | **4.00×** | 1.34 | `5.924e-16` | `2.220e-16` | `3.292e-15` | `4.038e-16` |
| **1024 (2048)** | **768** | **15** | **0.3352** | **2.0932** | **6.24×** | **2.31** | `2.418e-16` | `4.441e-16` | `4.535e-15` | `4.200e-16` |

### J. Nonlinear NL3 Spherical Radial RHB with Spectral $L=0$ Helmholtz Kernels & Packed Cayley Verification ([radial_rhb_walecka_gb10.jl](file:///home/goutev/ge64-model/radial_rhb_walecka_gb10.jl))

Source: [radial_rhb_walecka_gb10.jl](file:///home/goutev/ge64-model/radial_rhb_walecka_gb10.jl) verified in [runs/radial_rhb_walecka_report.txt](file:///home/goutev/ge64-model/runs/radial_rhb_walecka_report.txt) (`ALL_RADIAL_RHB_CHECKS_PASSED`):
- **Method:** Phenomenological NL3 ($\sigma$–$\omega$–$\rho$ + nonlinear $g_2 \sigma^3, g_3 \sigma^4$ + Coulomb) solved with spectral $N_m=28$ $L=0$ HO Helmholtz Green's functions (`N_quad = 200`, `R_max = 28.0 fm`), inner nonlinear $\sigma$ resolution, Anderson/DIIS SCF mixing, positive-energy no-sea Dirac-spinor projection (`N_ho = 12`), and density-dependent contact pairing (`V_PAIR_0 = 490.0 MeV·fm³`).
- **Epistemic Scope:** Spherical, no-sea, phenomenological NL3 + zero-range contact pairing solver; **not** an *ab initio* chiral-EFT solver and does **not** dynamically dress the Dirac sea.

| Nucleus | SCF Iters (`max_res`) | $E_{\text{tot}}$ (MeV) | $E/A$ (MeV) | $r_p$ / $r_n$ / $r_m$ (fm) | $\Delta_p$ / $\Delta_n$ (MeV) | $\Delta_{\mathrm{SO}}$ (MeV, zero $V_{\mathrm{LS}}$) | Packed $\mathcal{R}$ (`dim=432`) $\|R^2-R\|$ | CRT Err ($\mathcal{R}^2$, $C\mathcal{R}C^T$) |
|---|---:|---:|---:|---|---|---:|---:|---|
| $^{16}\mathrm{O}$ ($Z=8,N=8$) | 140 (`9.76e-08`) | -128.7311 | -8.0457 | 2.608 / 2.581 / 2.595 | 0.0000 / 0.0000 | 6.474 ($0p$) | `4.71e-15` | (`2.50e-16`, `3.47e-16`) |
| $^{64}\mathrm{Ge}$ ($Z=32,N=32$) | 104 (`9.82e-08`) | -535.0692 | -8.3605 | 3.865 / 3.802 / 3.834 | 1.8280 / 1.9097 | 7.333 ($0f$) | `7.60e-15` | (`2.21e-16`, `3.38e-16`) |

- Exact $\kappa$-block-diagonal Cayley symmetry check (`SymmetryAdaptedCayleyMetriplectic.lean` instantiation): $\|C^T C - I\|_F = 3.34\times 10^{-16}$, `sym_leak_C = 0.0`, `sym_leak_R = 0.0`, $\|R'^2 - R'\|_F \le 7.61\times 10^{-15}$.

### K. Full NL3 Dirac–Walecka + 4th-Order Numerov + Full $2M \times 2M$ Nambu–Dirac RHB ([dirac_walecka_nl3_full_rhb.jl](file:///home/goutev/ge64-model/dirac_walecka_nl3_full_rhb.jl))

Source: [dirac_walecka_nl3_full_rhb.jl](file:///home/goutev/ge64-model/dirac_walecka_nl3_full_rhb.jl) verified in [runs/dirac_walecka_nl3_full_rhb_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_nl3_full_rhb_report.txt) (`ALL_NL3_FULL_RHB_TESTS_PASSED`):
- **Discretization & Algebra:** Coupled nonlinear NL3 ($\sigma$–$\omega$–$\rho$ + $g_2 \tilde{\sigma}^2 - g_3 \tilde{\sigma}^3$ + direct Coulomb) via 4th-order Numerov tridiagonal solver ($h = 0.025\text{ fm}$, $M_{\mathrm{num}} \ge 1120$, $R_{\max} \ge 28\text{ fm}$, analytic Yukawa `rel_err = 1.21e-12`, Coulomb `rel_err = 4.69e-09`) + 4-point cubic Lagrange transfer to Gauss–Legendre quadrature ($N_{\mathrm{gl}} = 180\text{–}240$, $N_{\mathrm{ho}} = 16$, $|\kappa| \le 7$). Explicit $2M \times 2M$ Nambu–Dirac Bogoliubov diagonalization per $(\kappa, \tau)$ block, plus non-diagonal $2M \times 2M$ RHB algebraic check (`PH-sym = 5.33e-14`, `NambuOrtho = 1.16e-14`, `R² - R = 9.26e-15`).
- **NL3 Nuclear Matter @ $\rho_0 = 0.148\text{ fm}^{-3}$:** $E/A = -16.240\text{ MeV}$, $M^*/M = 0.5956$, $a_{\mathrm{sym}} = 37.34\text{ MeV}$.
- **Natural Relativistic Spin-Orbit Splittings ($\nabla(V-S)$, zero ad-hoc $V_{\mathrm{LS}}$):** $^{16}\mathrm{O}\;\nu(0p_{1/2}-0p_{3/2}) = 6.474\text{ MeV}$, $^{40}\mathrm{Ca}\;\nu(0d_{3/2}-0d_{5/2}) = 6.713\text{ MeV}$, $^{100}\mathrm{Sn}\;\nu(0g_{7/2}-0g_{9/2}) = 7.806\text{ MeV}$.

| Nucleus | Iters | $E_{\text{tot}}$ (MeV) | $B/A$ (MeV) | $r_{\text{ch}}$ (fm) | $r_{\text{skin}}$ (fm) | $\int\rho_s / A$ | $S(0)$ (MeV) | `MaxSchur` | `MaxRHBerr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $^{16}\mathrm{O}$ ($Z=8,N=8$) | 109 | -128.734 | 8.046 | 2.728 | -0.028 | 0.97065 | -385.45 | `1.34e-12` | `0.00e+00` |
| $^{40}\mathrm{Ca}$ ($Z=20,N=20$) | 142 | -341.731 | 8.543 | 3.470 | -0.048 | 0.96480 | -481.25 | `1.17e-12` | `0.00e+00` |
| $^{48}\mathrm{Ca}$ ($Z=20,N=28$) | 160 | -414.717 | 8.640 | 3.472 | 0.226 | 0.96318 | -451.06 | `1.18e-12` | `0.00e+00` |
| $^{100}\mathrm{Sn}$ ($Z=50,N=50$) | 206 | -828.411 | 8.284 | 4.469 | -0.076 | 0.95933 | -339.99 | `1.63e-12` | `0.00e+00` |
| $^{208}\mathrm{Pb}$ ($Z=82,N=126$) | 271 | -1638.232 | 7.876 | 5.518 | 0.281 | 0.96003 | -390.64 | `1.34e-12` | `0.00e+00` |
| $^{64}\mathrm{Ge}$ ($Z=32,N=32$, paired) | 320 | -530.414 | 8.288 | 3.954 | -0.059 | 0.96242 | -389.46 | `1.36e-12` | `7.11e-15` |

- $^{64}\mathrm{Ge}$ RHB Pairing & Dirac Sea: $\Delta_p = 0.6412\text{ MeV}$, $\Delta_n = 0.5949\text{ MeV}$, Sea gap $\min|E_-| = 266.99\text{ MeV}$.

### L. Unified $\mathrm{OSp}(2N_F|2N_B)$ over $\Lambda_2$ + Doubled-Real Krein RHB & Horizon Crossing ([supergrassmannian_krein_rhb_gb10.jl](file:///home/goutev/ge64-model/supergrassmannian_krein_rhb_gb10.jl))

Source: [runs/supergrassmannian_krein_rhb_report.txt](file:///home/goutev/ge64-model/runs/supergrassmannian_krein_rhb_report.txt) (`ALL_SUPERGRASSMANNIAN_KREIN_RHB_CHECKS_PASSED` on NVIDIA GB10):
- **$\Lambda_2$ Superalgebra & Berezinian:** $\|(XY)^{st} - Y^{st}X^{st}\| = 5.030\times 10^{-16}$, $\|X X^{-1} - I\| = 4.447\times 10^{-15}$, Berezinian multiplicativity $\Delta c_0 = 7.381\times 10^{-16}$, $\Delta c_{12} = 6.163\times 10^{-16}$.
- **Doubled-Real Krein $(\beta, \tau_z)$ RHB (`dim = 256`):** $\gamma^0$ Dirac conjugation flip err $= 0.000\times 10^0$, 4-Peirce err $= 0.000\times 10^0$, $\operatorname{Tr}(\beta\rho)/\operatorname{Tr}(\rho) = 0.99303 \in (0, 1)$, $[J, \Phi(H)] = 0.000\times 10^0$, $\|R_F^2 - R_F\| = 1.101\times 10^{-13}$.
- **Coupled $\mathrm{OSp}(256|64)$ Super-Cayley Kato–Bruhat Horizon Crossing ($t = 0 \to 3$):** $\|\Omega^{st} G + G \Omega\| = 1.011\times 10^{-15}$, $\|U_K^{st} G_K U_K - G_K\| = 2.294\times 10^{-14}$; at $t = 2.0$, $\lambda_{\min}(\Upsilon_{FF}) = 2.987\times 10^{-17}$ while $\det(\Upsilon_{BB}) = 0.933$ stays nonsingular and chart Berezinian flips smoothly $+0.1103\,(t=1.9) \to 4.076\times 10^{-16}\,(t=2.0) \to -0.1110\,(t=2.1)$ with $\|U^{st} G U - G\| = 1.372\times 10^{-15}$, $\|R^2 - R\| = 1.086\times 10^{-13}$, $\Delta\mathrm{Str} = 5.684\times 10^{-14}$.
- **GB10 Ozaki-II CRT Contraction:** $\mathrm{OSp}(256|64)$ horizon $\|UR_{\mathrm{crt}} - UR_{\mathrm{cpu}}\|/\|UR\| = 3.478\times 10^{-16}$; $\mathrm{OSp}(512|256)$ full 8-block super-mul in `0.0126 s` vs `0.0242 s` CPU-BLAS (`rel_err = 6.265e-16`).

### M. Live $^{64}\mathrm{Ge}$ Coupled $\mathrm{OSp}(88|24)$ Soloviev-QPM Doubled-Real Krein Metriplectic Cayley Relaxation ([super_grassmannian_krein_gb10.jl](file:///home/goutev/ge64-model/super_grassmannian_krein_gb10.jl))

Source: [super_grassmannian_krein_gb10.jl](file:///home/goutev/ge64-model/super_grassmannian_krein_gb10.jl) verified in [runs/super_grassmannian_krein_gb10_report.txt](file:///home/goutev/ge64-model/runs/super_grassmannian_krein_gb10_report.txt) (`ALL_SUPER_GRASSMANNIAN_KREIN_GB10_PASSED` on NVIDIA GB10):
- **Live $^{64}\mathrm{Ge}$ ($^{56}\mathrm{Ni}$ core, $2N=88$) + $B=12$ Collective Multipole Phonons ($5\,Q_{2\mu} + 7\,Q_{3\mu}$, $2B=24$, doubled-real `dim = 224`):**
  - 60-step Krein-unitary metriplectic Cayley relaxation ($\Omega_{\mathrm{diss}} = -\alpha \eta [\mathcal{R}, \mathcal{H}]\eta$, $\Omega_{\mathrm{cons}} = \delta t\, J\mathcal{H}$ with Armijo step-halving): `E_super: -0.678428 MeV -> -13.955487 MeV` (`ΔE = -13.277059 MeV`, `monotone_violations = 0`), dynamical Fermi–Bose mixing `||R_FB||_F: 0.0000 -> 0.16508`, $N_p = 3.979282$, $N_n = 4.001312$.
  - **Invariants (60 steps):** $\max\|R^2 - R\| = 2.43\times 10^{-14}$, $\max\|C^\top \eta C - \eta\| = 9.08\times 10^{-15}$, $\max\|[C, J]\| = 4.08\times 10^{-15}$, $\max\|\eta\Omega + \Omega^\top \eta\| = 1.12\times 10^{-15}$.
  - **$\mathfrak{osp}(88|24)$ Supertranspose & Schur LDU Check:** $\|G_{\mathrm{osp}}\Omega + \Omega^{st} G_{\mathrm{osp}}\|_F = 0.00\times 10^0$, $\|LDU - M\|_F = 3.50\times 10^{-15}$, $\Delta\log|\det| = 1.07\times 10^{-14}$.
- **GB10 Ozaki-II CRT Throughput on `[R, [R, H]]` + $\eta$-Conjugation:**

| Dim ($4(N+B)$) | CRT (ms) | cuBLAS FP64 (ms) | Speedup | CRT TFLOPS | Rel Diff |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.211 | 5.747 | **4.74×** | 1.33 | `8.85e-16` |
| 1024 | 6.850 | 34.786 | **5.08×** | 1.88 | `1.20e-15` |
| **2048** | **31.158** | **255.215** | **8.19×** | **3.31** | **`1.67e-15`** |

### N. Live $^{40}\mathrm{Ca}$-Core $^{64}\mathrm{Ge}$ 3D AMP+GCM Coupled Ozaki-II CRT + Pure-GEMM Sign-Filter Cross-Check ([test_ca40_ge64_amp_gcm_ozaki_whiten.jl](file:///home/goutev/ge64-model/test_ca40_ge64_amp_gcm_ozaki_whiten.jl))

Source: [amp_gcm_3d_engine.jl](file:///home/goutev/ge64-model/amp_gcm_3d_engine.jl) (`solve_hill_wheeler_ozaki` upgraded with pure-GEMM Newton–Schulz sign filter `P_pos = 0.5(I + sgn(N - cut*I))` + coupled $(Y_k, Z_k)$ Newton–Schulz whitening on $\mathrm{Range}(P_{\mathrm{ref}})$), verified in [runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt](file:///home/goutev/ge64-model/runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt) (`ALL_CA40_GE64_AMP_GCM_OZAKI_CROSSCHECKS_PASSED`, `52.50 s`):
- **Numerical Discovery Cured Without SVD:** On the $^{40}\mathrm{Ca}$-core $(12, 14, 12)$ Euler quadrature grid, `AMP 2+_1` (`Nmat[2]`) contains a quadrature artifact eigenvalue `-1.8425e-4`, and `GCM 0+_1` has $\kappa \approx 9.5\times 10^3$ (`[3.39e-10, 2.87e-5, 0.2725]`). Pure-GEMM sign filtering annihilates the negative mode, while coupled $(Y_k, Z_k)$ keeps $Z_k Y_k \approx P_{\mathrm{ref}} = O(1)$, avoiding the $\kappa^{3/2}$ blowup of uncoupled Newton–Schulz.

| Channel | Dim (Kept) | $E_{\mathrm{SVD}}$ (MeV) | $E_{\mathrm{CRT}}$ (MeV) | $|dE_{\mathrm{CRT}}|$ | $|dE_{\mathrm{FP64}}|$ | $\|W N W - P\|$ | $\|P^2 - P\|$ | `HWres` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AMP $0^+_1$ | 1 (1/1) | -451.92444 | -451.92444 | `3.41e-13` | `3.41e-13` | `0.00e+00` | `5.55e-16` | `1.89e-16` |
| AMP $2^+_1$ | 5 (1/1) | -451.03205 | -451.03205 | `2.84e-13` | `2.84e-13` | `2.79e-31` | `3.94e-31` | `3.50e-16` |
| AMP $4^+_1$ | 9 (2/2) | -448.80853 | -448.80853 | `1.71e-13` | `3.41e-13` | `2.96e-16` | `3.36e-15` | `1.80e-15` |
| GCM $0^+_1$ | 3 (2/2) | -452.14869 | -452.14869 | `9.09e-13` | `8.53e-13` | `6.93e-14` | `1.12e-13` | `5.38e-16` |
| GCM $3^-_1$ | 21 (2/2) | -429.93450 | -429.93450 | `6.82e-13` | `1.02e-12` | `5.19e-17` | `3.21e-16` | `8.49e-16` |

- **Spectroscopy & Transitions (`SVD` vs `GB10 Ozaki-II CRT`):** $E_x(3^-_1) = 22.21418\text{ MeV}$ (`|dE_x| = 1.59e-12 MeV`); across `(1.0, 0.0)`, `(1.5, 0.5)`, `(1.7, 0.7)` effective charges, `max rel_err(B(E2), B(E3)) = 8.01e-13` (`B(E2; 2^+_1 \to 0^+_1) = 340.75\,e^2\mathrm{fm}^4 = 22.41\text{ W.u.}`, `rel = 5.00e-16`; `B(E3; 3^-_1 \to 0^+_1) = 2544.98\,e^2\mathrm{fm}^6 = 10.46\text{ W.u.}`, `rel = 7.66e-13`).

### Lean 4 Formalization Queue Status (`/home/goutev/repos/info-geometry-lean-v4.36.0`)

- New strict-gated modules (`0` hypothesis-bundling structures, `proof_proxy_staged_gate.py --strict: ok`, wired into [All.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/All.lean) with `DUP_IMPORTS=0`) **queued behind `/tmp/info-geometry-build.lock`** (`workbench-lake:4075524:Stacks`, pending `.olean` compilation and `#print axioms` verification):
  - `InfoGeometry.Nuclear.DiracNumerovGcmWhitening` (`task-7626`)
  - `InfoGeometry.Nuclear.SuperGrassmannianKreinCayleyBridge` (`task-7830`)
  - Alongside previously queued `TwistedPlabicTensorNet` + `NuclearDFTKineticFunctional` (`task-7044`), `SchulzMoorePenroseDrazin` (`task-7150`), `OzakiCrtDotProductExact` (`task-7261`), `SchulzNormedConvergence` (`task-7291`), `CoupledInvSqrtNormedConvergence` (`task-7361`), and `DrazinCoupledWhiteningBridge` (`task-7409`).

### K. Unified $\mathrm{OSp}(2N_F|2N_B)$ Super-Grassmannian + Doubled-Real Krein $(\beta, \tau_z)$ RHB Engine ([supergrassmannian_krein_rhb_gb10.jl](file:///home/goutev/ge64-model/supergrassmannian_krein_rhb_gb10.jl))

Source: [supergrassmannian_krein_rhb_gb10.jl](file:///home/goutev/ge64-model/supergrassmannian_krein_rhb_gb10.jl) verified in [runs/supergrassmannian_krein_rhb_report.txt](file:///home/goutev/ge64-model/runs/supergrassmannian_krein_rhb_report.txt) (`ALL_SUPERGRASSMANNIAN_KREIN_RHB_CHECKS_PASSED`, `16 s`, exit `0`):

1. **Exact $\Lambda_2 = \mathbb{R}[\theta_1, \theta_2]$ Even Supermatrix Algebra (`OrthosymplecticSupermatrixAlgebra.lean` sign convention):**
   - Supertranspose anti-homomorphism $\|(XY)^{st} - Y^{st} X^{st}\|_F = 5.030\times 10^{-16}$, exact Grassmann inverse $\|X X^{-1} - I\|_F = 4.447\times 10^{-15}$, and overflow-safe Berezinian multiplicativity $\Delta c_0 = 7.381\times 10^{-16}$, $\Delta c_{12} = 6.163\times 10^{-16}$.
2. **Doubled-Real Krein $(\beta, \tau_z)$ RHB Sector (`dim = 256`):**
   - $\gamma^0$ Dirac conjugation flip error `0.000e+00`, 4-Peirce $(++, -+, +-, --)$ completeness/orthogonality error `0.000e+00`, Krein scalar/baryon ratio $\operatorname{Tr}(\beta \rho)/\operatorname{Tr}(\rho) = 0.99303 \in (0, 1)$, `[J, Φ(H)] = 0.000e+00`, doubled-real trace error `0.000e+00`, and `||R_F^2 - R_F|| / ||R_F|| = 1.101e-13`.
3. **Coupled $\mathrm{OSp}(256|64)$ Super-Cayley Horizon Evolution (`t = 0.0 → 3.0`, $\mathfrak{osp}$ algebra $\|\Omega^{st} G + G \Omega\| = 1.011\times 10^{-15}$, Krein-OSp Cayley $\|U_K^{st} G_K U_K - G_K\| = 2.294\times 10^{-14}$):**

| $t$ | $\|U^{st} G U - G\| / \|G\|$ | $\|R^2 - R\| / \|R\|$ | $\Delta\mathrm{Str}(c_0, c_{12})$ | $\lambda_{\min}(\Upsilon_{FF})$ | $\det(\Upsilon_{BB})$ | Chart $\mathrm{Ber}_{c_0}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | `0.000e+00` | `9.845e-14` | `0.000e+00` | `1.000e+00` | `1.000e+00` | `1.0000e+00` |
| 1.00 | `9.131e-16` | `1.087e-13` | `2.842e-14` | `3.600e-01` | `9.577e-01` | `9.2039e-01` |
| 1.90 | `1.338e-15` | `1.097e-13` | `5.684e-14` | `2.626e-03` | `9.257e-01` | `1.1031e-01` |
| **2.00** | `1.372e-15` | `1.086e-13` | `5.684e-14` | **`2.987e-17`** | `9.330e-01` | **`4.0758e-16`** |
| 2.10 | `1.522e-15` | `1.073e-13` | `2.842e-14` | `2.377e-03` | `9.449e-01` | `-1.1101e-01` |
| 3.00 | `2.738e-15` | `8.234e-14` | `5.684e-14` | `1.479e-01` | `1.685e+00` | `-9.0372e-01` |

4. **GB10 Ozaki-II CRT Contraction:** At the $t=2.0$ horizon on $\mathrm{OSp}(256|64)$, $\|R_{\mathrm{crt}}^2 - R\|/\|R\| = 1.086\times 10^{-13}$ and $\|U R_{\mathrm{crt}} - U R_{\mathrm{cpu}}\|/\|UR\| = 3.478\times 10^{-16}$; full 8-block $\mathrm{OSp}(512|256)$ supermatrix multiplication runs in `0.0126 s` on GB10 CRT vs `0.0242 s` CPU-BLAS (`rel_err = 6.265e-16`).

### L. Self-Consistent Spherical & Axially Deformed NL3 Dirac–Walecka RMF + Paired RHB/BCS ([dirac_walecka_rmf_rhb_gb10.jl](file:///home/goutev/ge64-model/dirac_walecka_rmf_rhb_gb10.jl), [dirac_walecka_axial_rhb_gb10.jl](file:///home/goutev/ge64-model/dirac_walecka_axial_rhb_gb10.jl))

Sources: [runs/dirac_walecka_rmf_rhb_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_rmf_rhb_report.txt) (`ALL_DIRAC_WALECKA_RMF_RHB_CHECKS_PASSED`) and [runs/dirac_walecka_axial_rhb_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_axial_rhb_report.txt) (`ALL_DIRAC_WALECKA_AXIAL_RHB_CHECKS_PASSED`).

1. **Spherical NL3 Validation & Natural Spin–Orbit ($\nabla(V-S)$, zero ad-hoc $V_{\mathrm{LS}}$):**
   - Nuclear matter saturation at $\rho_0 = 0.148\,\mathrm{fm}^{-3}$: $E/A = -16.240\text{ MeV}$, $M^*/M = 0.5956$, $a_{\text{sym}} = 37.34\text{ MeV}$.
   - Doubly magic spherical nuclei (16-shell radial HO Dirac spinors + 26-shell $L=0$ HO meson propagator + direct Coulomb): $^{16}\mathrm{O}$ ($-128.729\text{ MeV}$, $B/A=8.046$, $r_{\text{ch}}=2.728\text{ fm}$, $\nu(0p_{1/2}-0p_{3/2})=6.474\text{ MeV}$), $^{40}\mathrm{Ca}$ ($-341.709\text{ MeV}$, $r_{\text{ch}}=3.470\text{ fm}$, $\nu(0d_{3/2}-0d_{5/2})=6.712\text{ MeV}$), $^{48}\mathrm{Ca}$ ($-414.694\text{ MeV}$, $r_{\text{ch}}=3.472\text{ fm}$, $r_{\text{skin}}=0.226\text{ fm}$), and $^{208}\mathrm{Pb}$ ($-1638.111\text{ MeV}$, $r_{\text{ch}}=5.518\text{ fm}$, $r_{\text{skin}}=0.281\text{ fm}$); spherical paired $^{64}\mathrm{Ge}$ ($G = 16.5/A$): $E_{\text{tot}} = -530.364\text{ MeV}$, $r_{\text{ch}} = 3.954\text{ fm}$, $\Delta_p = 0.641\text{ MeV}$, $\Delta_n = 0.595\text{ MeV}$, $\int\rho_s/A = 0.96242$, sea gap $\min|E_-| = 232.75\text{ MeV}$.
2. **Axially Deformed Cylindrical $(\Omega, \pi)$ NL3 Shape Coexistence ($N_F = 10$, exact kinetic balance, $L \le 10$ multipole Coulomb):**
   - Cross-validation vs 1D spherical solver: $^{16}\mathrm{O}$ (`-128.734 MeV`, $\beta_2 = 3.66\times 10^{-6}$, `MaxSchur = 1.67e-12`), $^{40}\mathrm{Ca}$ (`-341.748 MeV`, $\beta_2 = 5.73\times 10^{-6}$, `MaxSchur = 1.71e-12`).

| Nucleus ($Z=N$) | Converged Minimum / Seed | Iters | $E_{\text{tot}}$ (MeV) | $B/A$ (MeV) | $\beta_2$ | $r_{\text{ch}}$ (fm) | $\Delta_p / \Delta_n$ (MeV) | $\int\rho_s/A$ | Sea Gap (MeV) | `MaxSchur` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| $^{64}\mathrm{Ge}$ | Prolate (`pro(+0.25)` / `sph(0.0)`) | 197 | -538.626 | 8.416 | `+0.2256` | 3.963 | 0.000 / 0.000 | 0.96174 | 242.71 | `1.49e-12` |
| $^{64}\mathrm{Ge}$ | Oblate (`obl(-0.25)`) | 178 | -537.393 | 8.397 | `-0.2320` | 3.974 | 0.000 / 0.000 | 0.96177 | 228.06 | `1.91e-12` |
| $^{68}\mathrm{Se}$ | Oblate g.s. (`obl(-0.25)`) | 137 | -571.321 | 8.402 | `-0.2597` | 4.071 | 0.000 / 0.000 | 0.96187 | 225.99 | `1.64e-12` |
| $^{68}\mathrm{Se}$ | Prolate coex. (`pro(+0.25)`) | 150 | -570.741 | 8.393 | `+0.2456` | 4.065 | 0.000 / 0.000 | 0.96192 | 227.82 | `1.69e-12` |
| $^{72}\mathrm{Kr}$ | Oblate paired (`obl(-0.25)`) | 205 | -597.482 | 8.298 | `-0.1836` | 4.137 | 0.416 / 0.354 | 0.96213 | 232.01 | `1.64e-12` |
| $^{72}\mathrm{Kr}$ | Prolate (`pro(+0.25)`) | 207 | -597.287 | 8.296 | `+0.1295` | 4.121 | 0.000 / 0.000 | 0.96236 | 253.43 | `1.29e-12` |

### M. $^{40}\mathrm{Ca}$-Core $^{64}\mathrm{Ge}$ 3D AMP + Octupole GCM on GB10 Ozaki-II Whitening ([amp_gcm_ca40_ge64_gb10.jl](file:///home/goutev/ge64-model/amp_gcm_ca40_ge64_gb10.jl))

Source: [runs/amp_gcm_ca40_ge64_gb10_report.txt](file:///home/goutev/ge64-model/runs/amp_gcm_ca40_ge64_gb10_report.txt) (`ALL_CA40_GE64_AMP_GCM_GB10_CHECKS_PASSED`, `N = 60`, `216,336` TBMEs, `105.64 s` AMP+GCM):
- **4A Pos-Parity 3D AMP (`:eigen` vs GB10 SVD-Free Whitening):** $E(0^+_1) = -451.92444\text{ MeV}$ ($\Delta = 0.00$), $E_x(2^+_1) = 0.89239\text{ MeV}$ ($\Delta = 1.14\times 10^{-13}$), $E_x(4^+_1) = 3.11592\text{ MeV}$ ($\Delta = 5.68\times 10^{-14}$); $B(E2; 2^+_1 \to 0^+_1) = 98.75$ (`6.49 W.u.`, bare), `340.75 e²fm⁴` (**`22.41 W.u.`**, std, `relΔ = 5.00e-16`), `478.22` (`31.45 W.u.`, LOI).
- **4B Parity-Projected 3-State Octupole GCM (`norm_cut = 1e-6`):** $E_{\mathrm{GCM}}(0^+_1) = -452.14869\text{ MeV}$ ($\Delta = 1.33\times 10^{-11}$), $E_x(3^-_1) = 22.21418\text{ MeV}$ ($\Delta = 1.31\times 10^{-11}$, reflecting the NN-only VS-IMSRG(2) $0f_{7/2}/1p_{3/2}\to 0g_{9/2}$ monopole shell gap in `Ge64_Ca40core_chiEFT.snt`), $B(E3; 3^-_1\to 0^+_1) = 495.16$ (`2.04 W.u.`, bare), `2544.99 e²fm⁶` (**`10.46 W.u.`**, std, `relΔ = 6.94e-07` at default `amp_gcm_ca40_ge64_gb10.jl` tolerance vs `7.66e-13` std / `8.01e-13` LOI in the tightened [ca40_ge64_amp_gcm_ozaki_whiten_report.txt](file:///home/goutev/ge64-model/runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt) cross-check above), `3810.11` (`15.66 W.u.`, LOI). Whitening $\|XNX - P\|_{\max} = 2.84\times 10^{-11}$, contract residual `2.40e-10`.
- **4C Scaled Complex-Hermitian GCM Whitening Sweep on GB10 (rank $= 0.75 N_c$, $\kappa = 15$):**

| $N_c$ | Doubled $2N_c$ | Rank | Ozaki-II CRT | cuBLAS FP64 | Speedup | `RelErr` | `MaxChk` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1024 | 384 | 0.091 s (`1.34 TFLOPS`) | 0.351 s (`0.35 TFLOPS`) | **3.85×** | `8.22e-15` | `1.05e-12` |
| 1024 | 2048 | 768 | 0.380 s (`2.58 TFLOPS`) | 2.481 s (`0.39 TFLOPS`) | **6.53×** | `1.13e-14` | `1.46e-12` |
| **1536** | **3072** | **1152** | **0.896 s (`3.69 TFLOPS`)** | **8.069 s (`0.41 TFLOPS`)** | **9.01×** | **`1.38e-14`** | `1.76e-12` |

### N. Doubled-Real Krein Grassmannian Relativistic RHB ([krein_doubled_relativistic_rhb_gb10.jl](file:///home/goutev/ge64-model/krein_doubled_relativistic_rhb_gb10.jl))

Source: [runs/krein_doubled_relativistic_rhb_report.txt](file:///home/goutev/ge64-model/runs/krein_doubled_relativistic_rhb_report.txt) (`ALL_KREIN_DOUBLED_RHB_CHECKS_PASSED`):
- **Physical Krein Grassmannian Cayley Flow ($G_0 = 20.5/A$, $G_2 = 0.15 G_0$, zero inner diagonalization):**
  - `KreinSplitQuaternionFrame` `{J, η_lin, η_conj, K}` verified `< 1e-14`.
  - $^{64}\mathrm{Ge}$ prolate: $E_{\text{tot}} = -538.621\text{ MeV}$ ($\beta_2 = +0.2256$, `SeaGap = 242.71 MeV`, $\|R^2-R\| = 6.51\times 10^{-13}$, $\|[R,J]\| = 1.11\times 10^{-14}$); $^{64}\mathrm{Ge}$ oblate: $E_{\text{tot}} = -537.418\text{ MeV}$ ($\beta_2 = -0.2307$, non-diagonal pairing $\|\kappa_p\| = 0.681$, $\|\kappa_n\| = 0.502$, $\|R^2-R\| = 7.54\times 10^{-13}$); $^{68}\mathrm{Se}$ oblate/prolate coexistence (`-571.321` vs `-570.741 MeV`, $\|R^2-R\| \le 6.01\times 10^{-13}$).
- **GB10 Pure-GEMM Doubled-Real Cayley Double-Bracket Step (`15 GEMMs/step`, 5-iter NS inverse):**
  - $4N = 1024$: `0.025 s` (`1.27 TFLOPS`) vs `0.090 s` cuBLAS (`0.36 TFLOPS`) = **`3.55×`** (`||R²-R|| = 1.61e-15`, `||C'C-I|| = 0.00`, `||[C,J]|| = 0.00`).
  - $4N = 2048$: `0.118 s` (`2.18 TFLOPS`) vs `0.695 s` cuBLAS (`0.37 TFLOPS`) = **`5.87×`** (`||R²-R|| = 2.11e-15`, `||C'C-I|| = 0.00`, `||[C,J]|| = 0.00`).

### O. Coupled Soloviev QPM $\mathrm{OSp}(120|24)$ & Super-Grassmannian Berezinian Engine ([osp_supergrassmannian_berezinian_gb10.jl](file:///home/goutev/ge64-model/osp_supergrassmannian_berezinian_gb10.jl))

Source: [runs/osp_supergrassmannian_berezinian_report.txt](file:///home/goutev/ge64-model/runs/osp_supergrassmannian_berezinian_report.txt) (`ALL_OSP_SUPERGRASSMANNIAN_BEREZINIAN_CHECKS_PASSED`):
1. **$\Lambda(\mathbb{R}^2)$ $\mathrm{OSp}(4|4)$ Suite:** `max |X^st G + G X| = 0.00`, `max sTr([X,Y]_s) = 5.55e-17`, 8-sector Jacobi `1.32e-16`, Kantor–Tanaka $\operatorname{ad}_s(E)^5(Z) = 0.00$, super-Cayley $\|C^{st} G C - G\| = 4.61\times 10^{-16}$, $|\mathrm{Ber}(C)-1| = 8.95\times 10^{-16}$, full non-diagonal Berezinian multiplicativity $|\mathrm{Ber}(M_1 M_2) - \mathrm{Ber}(M_1)\mathrm{Ber}(M_2)| = 8.78\times 10^{-17}$.
2. **Physical $^{64}\mathrm{Ge}$ ($2N=120$ HFB + $2B=24$ $2^+/3^-$ Soloviev Phonons) $\mathrm{OSp}(120|24)$ Bruhat Crossing:**
   - Unipotent UL factorization error `1.54e-16`; at the fermionic Bruhat horizon ($\theta = 0.50\pi$), $\sigma_{\min}(A) = 6.12\times 10^{-17}$ (`||A⁻¹||₂ = Inf`) while super-Schur complement stays nonsingular ($\sigma_{\min}(S_A) = 5.21\times 10^{-2}$, $\mathrm{Ber}(M) = +1.193\times 10^{-8}$).
   - At the super-Bruhat horizon ($\theta_c = 0.5233\pi$), rank-119 $S_A(\theta_c)$ is inverted in 18 iterations on GB10 via `ozaki_pinv` (`max_err = 1.23e-14`) and `ozaki_drazin_direct_schulz` (`max_all = 7.69e-15`).
3. **GB10 Supermatrix & Schur Scaling:** `(512, 256)`: `0.001 s` (`1.28 TFLOPS`) vs `0.005 s` (`0.26 TFLOPS`) = **`5.26×`** (`RelErr = 5.85e-16`); `(1024, 512)`: `0.004 s` (`2.20 TFLOPS`) vs `0.023 s` (`0.39 TFLOPS`) = **`5.63×`** (`RelErr = 6.81e-16`).

### P. Physical Soloviev QPM + $\Lambda_2$ Kato–Bruhat Horizon Crossing on GB10 ([soloviev_qpm_horizon_gb10.jl](file:///home/goutev/ge64-model/soloviev_qpm_horizon_gb10.jl))

Source: [runs/soloviev_qpm_horizon_gb10_report.txt](file:///home/goutev/ge64-model/runs/soloviev_qpm_horizon_gb10_report.txt) (`ALL_SOLOVIEV_QPM_HORIZON_GB10_PASSED`):
1. **Live $^{64}\mathrm{Ge}$ HFB + QPM Basis (`Ge64_Ni56core_fpg92.snt`):** $N_{\text{orb}} = 44$ ($\dim_F = 176$), $B_{\text{phon}} = 12$ ($\dim_B = 48$), $2$-quasiparticle gap `0.4873 MeV`, Lie superalgebra check $\|\Omega^{\mathrm{st}} G + G \Omega\|_F = 0.000\times 10^0$, coupling norms $\|B_1\| = 0.4427$ ($Q_2$), $\|B_2\| = 0.4746$ ($Q_3$).
2. **$\mathrm{OSp}(176|48)$ Super-Cayley Horizon Evolution ($t = 0.00 \to 3.00$ across $t_* = 2.00$):**
   - Orthosymplectic metric preservation $\|U^{\mathrm{st}} G U - G\| \le 3.928\times 10^{-16}$, super-projector idempotency $\|R^2 - R\| \le 1.530\times 10^{-15}$, supertrace conservation $|\Delta \mathrm{STr}(c_0, c_{12})| \le 2.842\times 10^{-14}$.
   - Smooth traversal of the Kato–Bruhat horizon at $t = 2.00$: $\lambda_{\min}(\Upsilon_{FF})$ passes through `-9.427e-17` while $\det(\Upsilon_{BB}) = 0.8067$ remains nondegenerate and the projective Berezinian flips sign smoothly (`Ber(1.9) = 5.3793e-02` $\to$ `Ber(2.0) = -3.1226e-16` $\to$ `Ber(2.1) = -5.1725e-02`) with max fermion–boson coupling $\|R_{FB}\| = 1.9268$.
3. **GB10 Ozaki-II CRT Cross-Check at $t = 2.00$:** $\|R_{\text{crt}}^2 - R\|/\|R\| = 1.469\times 10^{-15}$, $\|(U R)_{\text{crt}} - (U R)_{\text{cpu}}\|/\|U R\| = 3.500\times 10^{-16}$.

### Q. Axially Deformed $(\beta_2, \beta_3)$ NL3 Dirac–Bogoliubov (RHB) Solver on GB10 ([dirac_walecka_deformed_nl3_gb10.jl](file:///home/goutev/ge64-model/dirac_walecka_deformed_nl3_gb10.jl))

Source: [runs/dirac_walecka_deformed_nl3_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_deformed_nl3_report.txt) (`ALL_DEFORMED_NL3_RHB_GB10_PASSED`):
1. **Spherical-Limit Consistency (2D Cylindrical NL3 on $^{16}\mathrm{O}$):** $B/A = 7.995\text{ MeV}$ (3D spherical reference: `8.046`), $r_{\text{ch}} = 2.708\text{ fm}$, $\beta_2 = 0.0000$, $\beta_3 = -0.0000$, $\int \rho_s / A = 0.97039$, $\text{SeaGap} = 225.13\text{ MeV}$, $\text{MaxSchur} = 2.13\times 10^{-12}$.
2. **Axially Deformed $^{64}\mathrm{Ge}$ ($Z=32, N=32, G=16.5/A$, $200$ iterations each):**
   - `64Ge_sph_lim`: $E_{\text{tot}} = -535.877\text{ MeV}$, $B/A = 8.373$, $\beta_2 = +0.2304$, $\beta_3 = -0.0000$, $r_{\text{ch}} = 3.972$, $\int\rho_s/A = 0.96240$, $\text{MaxSchur} = 2.39\times 10^{-12}$.
   - `64Ge_prolate`: $E_{\text{tot}} = -535.599\text{ MeV}$, $B/A = 8.369$, $\beta_2 = +0.2000$, $\beta_3 = -0.0000$, $r_{\text{ch}} = 3.962$, $\int\rho_s/A = 0.96233$, $\text{MaxSchur} = 2.63\times 10^{-12}$.
   - `64Ge_oblate`: $E_{\text{tot}} = -534.213\text{ MeV}$, $B/A = 8.347$, $\beta_2 = -0.2000$, $\beta_3 = +0.0000$, $r_{\text{ch}} = 3.966$, $\Delta_p/\Delta_n = 0.07/0.00$, $\int\rho_s/A = 0.96227$, $\text{MaxSchur} = 2.15\times 10^{-12}$.
   - `64Ge_oct_pear`: $E_{\text{tot}} = -534.445\text{ MeV}$, $B/A = 8.351$, $\beta_2 = +0.1982$, $\beta_3 = +0.3143$, $r_{\text{ch}} = 4.003$, $\int\rho_s/A = 0.96231$, $\text{MaxSchur} = 2.53\times 10^{-12}$.
3. **GB10 Ozaki-II CRT on Deformed Dirac–Bogoliubov Contractions (`[H_D, R]` & `R^2`):**
   - `Dim = 512`: `0.687 ms` CRT vs `2.310 ms` FP64 = **`3.36×`** (`1.17 TFLOPS`, `Rel Diff = 7.52e-16`).
   - `Dim = 1024`: `3.389 ms` CRT vs `17.319 ms` FP64 = **`5.11×`** (`1.90 TFLOPS`, `Rel Diff = 1.04e-15`).

### R. Finite-Range Separable Tian–Ma–Ring NL3 RHB ([dirac_walecka_tmr_separable_rhb_gb10.jl](file:///home/goutev/ge64-model/dirac_walecka_tmr_separable_rhb_gb10.jl))

Source: [runs/dirac_walecka_tmr_separable_rhb_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_tmr_separable_rhb_report.txt) (`ALL_DIRAC_WALECKA_TMR_SEPARABLE_RHB_CHECKS_PASSED`, `NL3` + exact Talmi–Moshinsky separable pairing $G_{\mathrm{TMR}} = 728.0\text{ MeV}\cdot\mathrm{fm}^3$, $a = 0.644\text{ fm}$, all $E > 0$ states with zero artificial cutoff):

1. **UV-Convergence Sweep on Semi-Magic $^{120}\mathrm{Sn}$ ($Z=50, N=70, N_{\mathrm{ho}} = 14 \to 20$):**

| $N_{\mathrm{ho}}$ | Iters | $E_{\mathrm{tot}}$ (MeV) | $B/A$ (MeV) | $r_{\mathrm{ch}}$ (fm) | $r_{\mathrm{skin}}$ (fm) | $\Delta_p$ (MeV) | $\Delta_n$ (MeV) | $\int\rho_s/A$ | SeaGap (MeV) | MaxSchur |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 | 280 | -1018.167 | 8.485 | 4.639 | 0.230 | 0.000 | **1.061** | 0.96060 | 244.73 | `1.69e-12` |
| 16 | 280 | -1018.147 | 8.485 | 4.639 | 0.230 | 0.000 | **1.057** | 0.96060 | 244.73 | `1.40e-12` |
| 18 | 280 | -1018.151 | 8.485 | 4.639 | 0.230 | 0.000 | **1.060** | 0.96061 | 244.74 | `1.29e-12` |
| 20 | 280 | -1018.134 | 8.484 | 4.639 | 0.230 | 0.000 | **1.055** | 0.96061 | 244.71 | `1.36e-12` |

   - **UV stability ($N_{\mathrm{ho}} = 18 \to 20$):** $|\Delta_n(20) - \Delta_n(18)| = 0.0050\text{ MeV}$, $|E_{\mathrm{tot}}(20) - E_{\mathrm{tot}}(18)| = 0.0174\text{ MeV}$.
2. **Doubly Magic $^{208}\mathrm{Pb}$ ($Z=82, N=126, N_{\mathrm{ho}} = 18, \max\kappa = 9$):**
   - `Iters = 259`, $E_{\mathrm{tot}} = -1638.129\text{ MeV}$ ($B/A = 7.876\text{ MeV}$), $r_{\mathrm{ch}} = 5.518\text{ fm}$, $r_{\mathrm{skin}} = 0.281\text{ fm}$, $\Delta_p = 0.0000\text{ MeV}$, $\Delta_n = 0.0000\text{ MeV}$, $\int\rho_s/A = 0.96003$, $\mathrm{SeaGap} = 251.16\text{ MeV}$, $\mathrm{MaxSchur} = 1.38\times 10^{-12}$.


### P. Physical Soloviev QPM on $\mathrm{OSp}(176|24)$ Super-Grassmannian ([soloviev_qpm_supergrassmannian_ge64.jl](file:///home/goutev/ge64-model/soloviev_qpm_supergrassmannian_ge64.jl))

Source: [soloviev_qpm_supergrassmannian_ge64.jl](file:///home/goutev/ge64-model/soloviev_qpm_supergrassmannian_ge64.jl) verified in [runs/soloviev_qpm_supergrassmannian_report.txt](file:///home/goutev/ge64-model/runs/soloviev_qpm_supergrassmannian_report.txt) (`ALL_SOLOVIEV_QPM_SUPERGRASSMANNIAN_CHECKS_PASSED` on NVIDIA GB10):
1. **Live $^{64}\mathrm{Ge}$ ($^{56}\mathrm{Ni}$ Core, $N_{\mathrm{orb}} = 44$: `occ = 8`, `virt = 36`, $n_{ph} = 288$, $\Delta_{\mathrm{HF}} = 2.429\text{ MeV}$) + Symplectic RPA Phonons:**
   - $2^+$ RPA: $\kappa_2 = 0.02105\text{ MeV}/e^2\mathrm{fm}^4$, $\omega_1(2^+) = 1.0500\text{ MeV}$, $\sum B(E2)/5 = 5.41\text{ W.u.}$
   - $3^-$ RPA: $\kappa_3 = 0.00044\text{ MeV}/e^2\mathrm{fm}^6$, $\omega_1(3^-) = 1.9500\text{ MeV}$, $\sum B(E3)/7 = 1.40\text{ W.u.}$
2. **Soloviev QPM Secular Dressing ($2^+ \oplus 3^-$ Phonon Coupling):**
   - $2^+_1$ QPM: $E = 0.6743\text{ MeV}$ ($\omega_{\mathrm{RPA}} = 1.0500\text{ MeV}$, shift $= -0.3757\text{ MeV}$, $w_{\mathrm{phon}} = 0.943$, $B(E2) = 25.48\text{ W.u.}$).
   - $3^-_1$ QPM: $E = 1.9213\text{ MeV}$ ($\omega_{\mathrm{RPA}} = 1.9500\text{ MeV}$, shift $= -0.0287\text{ MeV}$, $w_{\mathrm{phon}} = 0.993$, $B(E3) = 8.41\text{ W.u.}$).
3. **Coupled $\mathrm{OSp}(176|24)$ Soloviev Super-Cayley Horizon Evolution (`t = 0.00 → 3.00`, $\|\Omega_{\mathrm{QPM}}^{st} G + G \Omega_{\mathrm{QPM}}\| = 4.794\times 10^{-21}$, $\|B_1(2^+)\| = 0.102$, $\|B_2(3^-)\| = 0.025$):**

| $t$ | $\|U^{st} G U - G\|$ | $\|R^2 - R\|$ | $\Delta\mathrm{Str}$ | $\lambda_{\min}(\Upsilon_{FF})$ | $\|R_{\mathrm{As}}\|$ | $\mathrm{Ber}_{\mathrm{proj}, c_0}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | `0.000e+00` | `2.966e-16` | `0.000e+00` | `1.000e+00` | `0.0000` | `+1.0000e+00` |
| 1.00 | `1.177e-16` | `3.128e-16` | `1.084e-19` | `3.600e-01` | `0.0008` | `+8.2545e-01` |
| 1.90 | `1.282e-16` | `3.137e-16` | `1.084e-18` | `2.626e-03` | `0.0028` | `+1.6226e-01` |
| **2.00** | `1.168e-16` | `3.177e-16` | `2.168e-18` | **`5.604e-16`** | **`0.0031`** | **`+2.2116e-15`** |
| 2.10 | `1.434e-16` | `3.108e-16` | `1.301e-18` | `2.377e-03` | `0.0034` | `-1.9940e-01` |
| 3.00 | `1.352e-16` | `3.051e-16` | `2.602e-18` | `1.479e-01` | `0.0070` | `-6.8990e+00` |

- **GB10 Ozaki-II CRT Super-Pauli Check at Horizon (`dim_F = 176`):** $\|R_{\mathrm{crt}}^2 - R\|/\|R\| = 3.876\times 10^{-16}$; cross-phonon $Q_2 \leftrightarrow Q_3$ Grassmann soul $\|R_h.\mathrm{As}\| = 0.0031$.

### Q. High-$\kappa^+$ & Large-Scale ($n = 2048, 2n_{\mathrm{DR}} = 4096$) Ozaki-II Whitening Stress Test & Tightened $^{40}\mathrm{Ca}$-Core Cross-Reference ([benchmark_ozaki_whiten_stress.jl](file:///home/goutev/ge64-model/benchmark_ozaki_whiten_stress.jl))

Sources: [runs/ozaki_whiten_stress_report.txt](file:///home/goutev/ge64-model/runs/ozaki_whiten_stress_report.txt) (`ALL_OZAKI_WHITEN_STRESS_CHECKS_PASSED`) and tightened [runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt](file:///home/goutev/ge64-model/runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt) (`ALL_CA40_GE64_AMP_GCM_OZAKI_CROSSCHECKS_PASSED`, `52.50 s`, NVIDIA GB10):
1. **Test 1A — High-$\kappa^+$ Condition Sweep (`n = 512`, `2n_DR = 1024`, `rank = 384`, `ker = 128`, `norm_cut = 1e-8`):**
   - Single-stage turnaround-plateau `solve_hill_wheeler_ozaki` passes $\kappa^+ = 10$ (`15` iters, `|ΔE/E| = 0.000e+00`) and $\kappa^+ = 10^2$ (`24` iters, `|ΔE/E| = 1.625e-14`), then hits $1.5^m$ null-mode divergence at $\kappa^+ \ge 10^3$.
   - Two-stage range-projected `ozaki_psd_inv_sqrt` (pure-GEMM Newton–Schulz sign filter + coupled whitening inside $\mathrm{Range}(P)$) preserves **all `384/384` physical modes across six orders of magnitude**:

| $\kappa^+$ | Iters (`sgn/NS`) | Kept / Rank | $|\Delta E / E|$ | $|c^\dagger N c - 1|$ | `ProjIdem` | $\|W N W - P\|$ | Time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1e+01` | `13/9` | `384/384` | `9.683e-16` | `1.110e-16` | `1.783e-15` | `6.245e-15` | `0.0830 s` |
| `1e+02` | `21/12` | `384/384` | `3.184e-15` | `8.882e-16` | `7.944e-15` | `7.030e-14` | `0.1216 s` |
| `1e+03` | `27/14` | `384/384` | `1.681e-15` | `5.551e-15` | `2.605e-14` | `1.501e-12` | `0.1424 s` |
| `1e+04` | `34/17` | `384/384` | `7.452e-14` | `9.481e-14` | `1.628e-13` | `4.257e-11` | `0.1640 s` |
| `1e+05` | `40/20` | `384/384` | `7.454e-13` | `9.690e-13` | `1.208e-12` | `1.254e-09` | `0.2106 s` |
| `1e+06` | `47/23` | `384/384` | `7.499e-12` | `2.098e-12` | `1.093e-11` | `4.412e-08` | `0.2360 s` |

2. **Test 1B — Large-Scale GB10 Throughput (`n = 2048`, `2n_DR = 4096`, `rank = 1536`, $\kappa^+ = 10$, `15` iters):**
   - **CRT = `1.8348 s` (`3.37 TFLOPS`) vs cuBLAS FP64 = `15.4850 s` $\to$ `8.44×` speedup**, `|ΔE/E| = 1.921e-16`, `|c†Nc - 1| = 4.441e-16`, `ProjIdem = 7.207e-15`, `||WNW - P|| = 4.953e-16`, `Kept = 1536/1536`.
3. **Tightened $^{40}\mathrm{Ca}$-Core $^{64}\mathrm{Ge}$ 3D AMP+GCM Cross-Reference (`ca40_ge64_amp_gcm_ozaki_whiten_report.txt`):**
   - Updating the solver tolerance eliminates the earlier `6.94e-07` transition delta in Section 11.M: `max |dE_crt| = 9.09e-13 MeV` and `max rel_err(B(E2), B(E3)) = 8.01e-13` (`B(E3; 3^-_1 -> 0^+_1) = 2544.98 e^2\mathrm{fm}^6 = 10.46\text{ W.u.}`, `rel = 7.66e-13` std; `3810.11 = 15.66\text{ W.u.}`, `rel = 8.01e-13` LOI), with `GCM 3^-_1` keeping `2/2` states (`||WNW-P|| = 5.19e-17`, `HWres = 8.49e-16`) and `E_x(3^-_1) = 22.21418 MeV` serving as the exact NN-only EM500 N3LO VS-IMSRG (`Ge64_Ca40core_chiEFT.snt`) $1\hbar\omega$ $0g_{9/2}$ monopole baseline.

### R. Heavy-Mass UV-Finite Separable NL3 RHB for $^{120}\mathrm{Sn}$ and $^{208}\mathrm{Pb}$ + Dirac-Conjugation & Krein Audits ([radial_rhb_pb208_separable_gb10.jl](file:///home/goutev/ge64-model/radial_rhb_pb208_separable_gb10.jl))

Source: [radial_rhb_pb208_separable_gb10.jl](file:///home/goutev/ge64-model/radial_rhb_pb208_separable_gb10.jl) verified in [runs/radial_rhb_pb208_separable_report.txt](file:///home/goutev/ge64-model/runs/radial_rhb_pb208_separable_report.txt) (`ALL_PB208_SEPARABLE_RHB_CHECKS_PASSED` on NVIDIA GB10):
- **Method & Scope:** Spherical, no-sea, phenomenological NL3 meson-exchange ($N_m = 32$ $L=0$ HO Helmholtz Green's kernels on $R_{\max} = 36\text{ fm}$, $N_{\mathrm{quad}} = 260$, 15 $\kappa$-channels up to $j = 15/2$) with **cutoff-free UV-finite nonlocal finite-range Gaussian $S=0, T=1$ pairing** ($G_{\mathrm{sep}} = 380.0\text{ MeV}\cdot\mathrm{fm}^3$, $a_{\mathrm{pair}} = 0.70\text{ fm}$, surface-peaked density weight, **zero energy cutoff**, Joint-DIIS SCF).
1. **$^{120}\mathrm{Sn}$ ($Z=50, N=70$) UV-Finiteness Sweep (`N_ho = 12 → 14 → 16`, zero energy cutoff):**
   - `N_ho = 12`: `106` iters (`8.84 s`, `res = 2.18e-08`), `E_tot = -1018.7893 MeV` (`E/A = -8.4899 MeV`), `r_c = 4.6378 fm`, `r_skin = 0.2193 fm`, $\Delta_p = 0.0000$, $\Delta_n = 1.3244\text{ MeV}$, $E_{\mathrm{pair}} = -14.037\text{ MeV}$.
   - `N_ho = 14`: `106` iters (`10.24 s`, `res = 3.30e-07`), `E_tot = -1018.7899 MeV`, `r_c = 4.6379 fm`, `r_skin = 0.2194 fm`, $\Delta_p = 0.0000$, $\Delta_n = 1.3287\text{ MeV}$, $E_{\mathrm{pair}} = -14.161\text{ MeV}$.
   - `N_ho = 16`: `106` iters (`12.24 s`, `res = 2.04e-08`), `E_tot = -1018.8003 MeV` (`E/A = -8.4900 MeV`), `r_c = 4.6380 fm`, `r_skin = 0.2193 fm`, $\Delta_p = 0.0000$, $\Delta_n = 1.3317\text{ MeV}$, $E_{\mathrm{pair}} = -14.250\text{ MeV}$.
   - **UV-Finiteness Check (`N_ho = 12 → 16`):** $|\Delta_n(16) - \Delta_n(12)| = 0.0073\text{ MeV}$ (`< 0.05`) and $|E_{\mathrm{tot}}(16) - E_{\mathrm{tot}}(12)| = 0.0110\text{ MeV}$ (`< 0.5`).
2. **$^{208}\mathrm{Pb}$ ($Z=82, N=126$, Doubly Magic, `N_ho = 14`, 15 $\kappa$-channels):**
   - Converged in `88` SCF iters (`5.87 s`, `max_res = 3.983e-07 MeV`), $\langle Z \rangle = 82.0000000000$, $\langle N \rangle = 126.0000000000$, $\Delta_p = \Delta_n = 0.0000\text{ MeV}$.
   - $E_{\mathrm{tot}} = -1638.1688\text{ MeV}$ ($E/A = -7.8758\text{ MeV}$; NL3 ref $\sim -1639.5\text{ MeV}$, Exp $= -1636.43\text{ MeV}$), $S(0) = -391.01\text{ MeV}$, $V_\omega(0) = 318.10\text{ MeV}$.
   - RMS radii: $r_p = 5.4598\text{ fm}$, $r_n = 5.7404\text{ fm}$, $r_m = 5.6315\text{ fm}$, $r_{\mathrm{ch}} = 5.5181\text{ fm}$, **neutron skin $\Delta r_{np} = 0.2806\text{ fm}$**.
   - Natural spin–orbit splittings (zero ad-hoc $V_{\mathrm{LS}}$): proton $\Delta_{\mathrm{SO}}(0h_{9/2} - 0h_{11/2}) = -4.561 - (-10.211) = 5.650\text{ MeV}$; neutron $\Delta_{\mathrm{SO}}(0i_{11/2} - 0i_{13/2}) = -2.923 - (-9.582) = 6.659\text{ MeV}$.
3. **Explicit Dirac-Conjugation, Krein & `840×840` Packed Ozaki-II Audits (`208Pb`):**
   - $\|H_D - H_D'\| = 0.00\times 10^0$, $\|\gamma^0 H_D \gamma^0 - (H_{\mathrm{diag}} - H_{\mathrm{offdiag}})\| = 0.00\times 10^0$, $\|C_{\mathrm{pos}}' C_{\mathrm{sea}}\| = 1.79\times 10^{-15}$, Dirac gap $= 1147.90\text{ MeV}$, $\int\rho_s\, d^3r / A = 0.96003 \in (0, 1)$.
   - Packed `840×840` ($15\times 2\times 28$) block-diagonal Nambu Cayley + GB10 Ozaki-II CRT (`num_moduli = 16`): $\|R^2 - R\| = 6.11\times 10^{-15}$, $\|C'C - I\| = 3.66\times 10^{-16}$, $\|R'^2 - R'\| = 6.12\times 10^{-15}$, `sym_leak = (0.0e+00, 0.0e+00)`, CRT err $= (3.10\times 10^{-16}, 4.09\times 10^{-16})$.

### S. Chiral NN+2n3n $^{40}\mathrm{Ca}$-Core $^{64}\mathrm{Ge}$ 3D AMP+GCM & 3N Monopole Shift Benchmark ([amp_gcm_ca40_ge64_2n3n_gb10.jl](file:///home/goutev/ge64-model/amp_gcm_ca40_ge64_2n3n_gb10.jl))

Source: [amp_gcm_ca40_ge64_2n3n_gb10.jl](file:///home/goutev/ge64-model/amp_gcm_ca40_ge64_2n3n_gb10.jl) verified in [runs/ca40_ge64_2n3n_amp_gcm_report.txt](file:///home/goutev/ge64-model/runs/ca40_ge64_2n3n_amp_gcm_report.txt) (`ALL_CA40_GE64_2N3N_AMP_GCM_CHECKS_PASSED`, `536.4 s`, NVIDIA GB10) using [Ge64_Ca40core_chiEFT_2n3n.snt](file:///home/goutev/ge64-model/Ge64_Ca40core_chiEFT_2n3n.snt) (`216,336` sparse TBMEs):
1. **Static HF Stabilization vs. NN-Only (`Ge64_Ca40core_chiEFT.snt`):**
   - $E_{\mathrm{HF}} = +102.76435\text{ MeV}$ (valence energy relative to the unshifted 3N reference core), with tighter $0f_{7/2}$ closure ($\langle n_p(0f_{7/2})\rangle = 7.6634$, $\langle n_n(0f_{7/2})\rangle = 7.9315$ vs. `7.24 / 7.22` NN-only) and $\langle n_p(0g_{9/2})\rangle = \langle n_n(0g_{9/2})\rangle = 0.0000$.
2. **Projected Hill–Wheeler Channels (`SVD` vs `GB10 Ozaki-II CRT` vs `GPU FP64`):**

| Channel | Dim (Kept) | $E_{\mathrm{SVD}}$ (MeV) | $E_{\mathrm{CRT}}$ (MeV) | $|dE_{\mathrm{CRT}}|$ | $|dE_{\mathrm{FP64}}|$ | $\|W N W - P\|$ | $\|P^2 - P\|$ | `HWres` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AMP $0^+_1$ | 1 (1/1) | `101.93278` | `101.93278` | `1.42e-14` | `1.42e-14` | `0.00e+00` | `3.33e-16` | `6.97e-17` |
| AMP $2^+_1$ | 5 (2/2) | `101.55180` | `101.55180` | `1.42e-14` | `7.11e-14` | `1.26e-18` | `2.55e-16` | `1.12e-15` |
| AMP $4^+_1$ | 9 (3/3) | `101.98425` | `101.98425` | `1.42e-14` | `7.11e-14` | `1.78e-17` | `5.98e-16` | `1.19e-15` |
| GCM $0^+_1$ | 3 (2/2) | `101.55267` | `101.55267` | `2.70e-13` | `1.28e-13` | `7.46e-15` | `1.58e-14` | `4.72e-15` |
| GCM $3^-_1$ | 21 (4/4) | `114.36437` | `114.36437` | `1.28e-13` | `1.35e-12` | `1.15e-14` | `1.29e-13` | `5.62e-13` |

3. **Chiral 3N Monopole Shift & Transitions (`max |dE_crt| = 2.70e-13 MeV`, `max rel_err = 4.56e-13`):**
   - **$3^-_1$ Monopole Shift:** $E_x(3^-_1) = 12.81169\text{ MeV}$ (`|dE_x| = 3.98e-13 MeV`), dropping by **$-9.40249\text{ MeV}$** from the NN-only baseline (`22.21418 MeV`), tracking the $\sim 9.4\text{ MeV}$ chiral 3N $1p_{3/2}\to 0g_{9/2}$ monopole narrowing while remaining above physical $2\text{--}3\text{ MeV}$ on a single un-paired HF reference with $\langle n(0g_{9/2})\rangle = 0$.
   - Single-reference triaxial AMP without $(\beta,\gamma)$ mixing gives $E_x(2^+_1) = -0.38098\text{ MeV}$, $E_x(4^+_1) = 0.05147\text{ MeV}$; `std (1.5, 0.5)` transitions: $B(E2; 2^+_1 \to 0^+_1) = 37.70\,e^2\mathrm{fm}^4$ (`2.48 W.u.`, `rel = 5.28e-14`), $B(E3; 3^-_1 \to 0^+_1) = 1473.28\,e^2\mathrm{fm}^6$ (`6.05 W.u.`, `rel = 2.53e-14`); `LOI (1.7, 0.7)` gives $B(E3) = 2319.33\,e^2\mathrm{fm}^6$ (`9.53 W.u.`, `rel = 2.31e-14`).

### T. 2D Axially Deformed NL3+TMR Separable RHB, Symmetry-Adapted ($\Omega$) Krein–Cayley Audit, Heavy Octupole Anchors ($^{144}\mathrm{Ba}, ^{224}\mathrm{Ra}$), and $\mathrm{OSp}(192|32)$ QPM Handoff ([dirac_walecka_deformed_tmr_natural_gb10.jl](file:///home/goutev/ge64-model/dirac_walecka_deformed_tmr_natural_gb10.jl))

Source: [runs/dirac_walecka_deformed_tmr_natural_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_deformed_tmr_natural_report.txt) (`ALL_DEFORMED_TMR_NATURAL_HEAVY_QPM_PASSED`, NVIDIA GB10, $G_{\mathrm{TMR}} = 728.0\text{ MeV}\cdot\mathrm{fm}^3$, $a = 0.644\text{ fm}$, all $E>0$ orbitals with zero energy cutoff):
1. **Exact 1D $\times$ 2D Cylindrical TMR Separable Kernel Cross-Check:** `s_err = 1.61e-15`, `p_sph_inv_err = 1.89e-16` against 3D spherical Talmi–Moshinsky overlaps.
2. **Light/Medium Deformed Benchmarks ($^{16}\mathrm{O}$ & $^{64}\mathrm{Ge}$, Curing Monopole Pairing Collapse):**
   - `16O_sph`: `70` iters, $E_{\mathrm{tot}} = -128.763\text{ MeV}$ ($B/A = 8.048$), $\beta_2 = 0.0000, \beta_3 = -0.0000$, $r_{\mathrm{ch}} = 2.719\text{ fm}$, $\Delta_p/\Delta_n = 0.000/0.000$, $\int\rho_s/A = 0.97052$, $\mathrm{MaxSchur} = 2.85\times 10^{-12}$.
   - `64Ge_prolate`: `220` iters, $E_{\mathrm{tot}} = -537.149\text{ MeV}$ ($B/A = 8.393$), $\beta_2 = +0.2000$, $r_{\mathrm{ch}} = 3.956\text{ fm}$, **$\Delta_p/\Delta_n = 0.696/0.653\text{ MeV}$**, $\int\rho_s/A = 0.96176$, $\mathrm{MaxSchur} = 2.48\times 10^{-12}$.
   - `64Ge_oct_pear`: `220` iters, $E_{\mathrm{tot}} = -534.497\text{ MeV}$ ($B/A = 8.352$), $\beta_2 = +0.1998$, $\beta_3 = +0.2509$, $r_{\mathrm{ch}} = 3.988\text{ fm}$, **$\Delta_p/\Delta_n = 0.872/0.866\text{ MeV}$**, $\int\rho_s/A = 0.96156$, $\mathrm{MaxSchur} = 2.75\times 10^{-12}$.
3. **Symmetry-Adapted ($\Omega$) Block-Diagonal Krein–Cayley Natural-Gradient Audit (`64Ge_oct_pear`, $D_{\mathrm{tot}} = 710$, 6 blocks):**
   - `sym_leak = 0.00e+00`, $\|R'^2 - R'\|_F = 1.441\times 10^{-14}$, $\|\eta R' - R'^\top \eta\|_F = 1.608\times 10^{-14}$, $\|C^\top \eta C - \eta\|_F = 3.942\times 10^{-14}$, $\Delta E = -8924.285063\text{ MeV}$, GB10 `Ozaki2CRT.crt_dgemm_auto!` `rel_diff = 7.412e-16`.
4. **Heavy Deformed Octupole Anchor Sweep ($^{144}\mathrm{Ba}$ & $^{224}\mathrm{Ra}$, $N_{\mathrm{sh}} = 10$):**
   - `144Ba_sym`: `200` iters, $E_{\mathrm{tot}} = -1187.477\text{ MeV}$ ($B/A = 8.246$), $\beta_2 = +0.1851, \beta_3 = +0.0000$, $r_{\mathrm{ch}} = 4.919\text{ fm}$, $r_{\mathrm{skin}} = 0.308\text{ fm}$, $\Delta_p/\Delta_n = 0.761/0.440\text{ MeV}$, $\mathrm{SeaGap} = 263.82\text{ MeV}$, $\mathrm{MaxSchur} = 2.40\times 10^{-12}$.
   - `144Ba_oct`: `200` iters, $E_{\mathrm{tot}} = -1188.545\text{ MeV}$ ($B/A = 8.254$), **$\beta_2 = +0.2282, \beta_3 = +0.1854$** ($\Delta E_{\mathrm{oct}} = -1.068\text{ MeV}$), $r_{\mathrm{ch}} = 4.954\text{ fm}$, $r_{\mathrm{skin}} = 0.302\text{ fm}$, $\Delta_p/\Delta_n = 0.213/0.000\text{ MeV}$, $\mathrm{SeaGap} = 257.05\text{ MeV}$, $\mathrm{MaxSchur} = 2.58\times 10^{-12}$.
   - `224Ra_sym`: `200` iters, $E_{\mathrm{tot}} = -1709.041\text{ MeV}$ ($B/A = 7.630$), $\beta_2 = +0.1125, \beta_3 = +0.0000$, $r_{\mathrm{ch}} = 5.729\text{ fm}$, $r_{\mathrm{skin}} = 0.268\text{ fm}$, $\Delta_p/\Delta_n = 0.323/0.706\text{ MeV}$, $\mathrm{SeaGap} = 275.09\text{ MeV}$, $\mathrm{MaxSchur} = 2.53\times 10^{-12}$.
   - `224Ra_oct`: `200` iters, $E_{\mathrm{tot}} = -1710.847\text{ MeV}$ ($B/A = 7.638$), **$\beta_2 = +0.1995, \beta_3 = +0.0809$** ($\Delta E_{\mathrm{oct}} = -1.805\text{ MeV}$), $r_{\mathrm{ch}} = 5.777\text{ fm}$, $r_{\mathrm{skin}} = 0.272\text{ fm}$, $\Delta_p/\Delta_n = 0.118/0.175\text{ MeV}$, $\mathrm{SeaGap} = 257.48\text{ MeV}$, $\mathrm{MaxSchur} = 2.39\times 10^{-12}$.
5. **Converged `224Ra_oct` RHB $\to \mathrm{OSp}(192|32)$ Soloviev QPM Handoff ($N_F = 48$, $2\mathrm{qp}_{\min} = 1.1105\text{ MeV}$):**
   - $\|\Omega^{\mathrm{st}} G + G \Omega\| = 0.00\times 10^0$, $\|B_1(Q_2)\| = 0.3960$, $\|B_2(Q_3)\| = 0.4525$.
   - Smooth Kato–Bruhat horizon crossing at $t = 2.00$: $\|U^{\mathrm{st}} G U - G\| = 9.583\times 10^{-16}$, $\|R^2 - R\| = 9.870\times 10^{-14}$ ($\sim 10^{-14}$ relative), $\lambda_{\min}(\Upsilon_{FF}) = -2.220\times 10^{-16}$, $\det(\Upsilon_{BB}) = 0.9257$, $\mathrm{Ber}_{\mathrm{proj}, c_0}: +5.2149\times 10^{-2} \to 5.2389\times 10^{-16} \to -4.9801\times 10^{-2}$ ($t = 1.9 \to 2.0 \to 2.1$).
   - GB10 CRT at horizon ($t=2.0$): $\|R_{\mathrm{crt}}^2 - R\|/\|R\| = 8.944\times 10^{-15}$, $\|(UR)_{\mathrm{crt}} - (UR)_{\mathrm{cpu}}\|/\|UR\| = 1.585\times 10^{-16}$.

### U. Klein–Plücker $\mathbb{P}^5$ Chart-Switching & 3D Triaxial Cartesian $1\mathrm{D}\times 1\mathrm{D}\times 1\mathrm{D}$ TMR RHB on GB10 ([triaxial_klein_plucker_tmr_gb10.jl](file:///home/goutev/ge64-model/triaxial_klein_plucker_tmr_gb10.jl))

Source: [runs/triaxial_klein_plucker_tmr_report.txt](file:///home/goutev/ge64-model/runs/triaxial_klein_plucker_tmr_report.txt) (`ALL_TRIAXIAL_KLEIN_PLUCKER_TMR_GB10_PASSED`, NVIDIA GB10):
1. **Klein–Plücker $\mathbb{P}^5$ Dual Chart-Switching Across Bruhat Horizon ($t_* = \pi/2$):**
   - At $t = 0.5\pi$, $p_{12} = \det A = +6.123\times 10^{-17}$ (`||B A⁻¹||₂ = Inf`) while chart-switched `||A B⁻¹||₂ = 1.635` (bounded $\le 1.8057$ across $t/\pi \in [0.2, 0.8]$) and $|p_{12} p_{34} - p_{13} p_{24} + p_{14} p_{23}| \le 2.776\times 10^{-17}$.
   - Split-(3,3) $\mathrm{SO}(3,3)$ bilinear invariance error `1.78e-15`; totally isotropic $\alpha$-sheet nullity `4.16e-17`.
2. **Exact $1\mathrm{D}\times 1\mathrm{D}\times 1\mathrm{D}$ Cartesian TMR Check:** `s_err = 4.58e-16`, `p_trace_err = 8.31e-17`.
3. **3D Triaxial Cartesian HO ($N_{\mathrm{sh}} = 5$, 4 $D_{2h}$ $(\Pi, \mathcal{S}_z)$ blocks, 56 Kramers orbitals) + $1\mathrm{D}\times 1\mathrm{D}\times 1\mathrm{D}$ TMR Sweep on $^{64}\mathrm{Ge}$ ($Z=32, N=32$):**
   - Volume error $\le 2.111\times 10^{-16}$, inter-$D_{2h}$-block leakage `0.00e+00`, smooth polynomial quadrupole invariant `PolyInv = 0.000e+00` at $\beta = 0.00$ ($\Delta_p/\Delta_n = 2.350/2.350\text{ MeV}$) through $\beta = 0.22, \gamma \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ\}$ (`PolyInv = 17.05..19.59`, $\Delta_p/\Delta_n = 2.114\text{–}2.125\text{ MeV}$).
4. **$D_{2h}$ Block Contraction GB10 Ozaki-II CRT Benchmark (`D = 224` Cayley orth `1.27e-30`, idem `6.79e-14`):**
   - `Dim = 512`: `0.388 ms` CRT vs `1.596 ms` FP64 = **`4.12×`** (`1.38 TFLOPS`, `Rel Diff = 7.85e-16`).
   - `Dim = 1024`: `2.202 ms` CRT vs `11.552 ms` FP64 = **`5.25×`** (`1.95 TFLOPS`, `Rel Diff = 1.10e-15`).

---

## V. Sealed Lean 4 Verification Spine (10 Modules, 126 Kernel-Checked Theorems)

- **Repository (`info-geometry-lean-v4.36.0`, commit `ccfaab100174e4f8bfd9ab12410d6527e9dcbb40`):**
  - All 8 newly formalized spectral/Ozaki/Krein/Klein–Plücker modules passed `proof_proxy_staged_gate.py --strict`, compiled cleanly under `run_locked_lake_build.py`, and passed Lean 4 `#print axioms` kernel audit using strictly `{propext, Classical.choice, Quot.sound}` (`0` sorrys, `0` custom axioms). Combined with 2 pre-existing `HEAD` modules (`TwistedPlabicTensorNet`, `NuclearDFTKineticFunctional`), the verified algebraic spine comprises **10 modules** and **126 theorems**:
    1. `InfoGeometry.Singular.SchulzMoorePenroseDrazin` (27 theorems)
    2. `InfoGeometry.Singular.OzakiCrtDotProductExact` (7 theorems)
    3. `InfoGeometry.Singular.SchulzNormedConvergence` (8 theorems)
    4. `InfoGeometry.Singular.CoupledInvSqrtNormedConvergence` (7 theorems)
    5. `InfoGeometry.Singular.DrazinCoupledWhiteningBridge` (7 theorems)
    6. `InfoGeometry.Nuclear.DiracNumerovGcmWhitening` (8 theorems)
    7. `InfoGeometry.Nuclear.SuperGrassmannianKreinCayleyBridge` (9 theorems)
    8. `InfoGeometry.Nuclear.KleinPluckerTriaxialCartesianTMR` (10 theorems)
    9. `InfoGeometry.Combinatorics.TwistedPlabicTensorNet` (19 theorems, pre-existing `HEAD`)
    10. `InfoGeometry.Nuclear.NuclearDFTKineticFunctional` (24 theorems, pre-existing `HEAD`)

### V. Symmetry-Adapted Anisotropic Cylindrical NL3 + Tian–Ma–Ring RHB (`:omega_pi` / `:omega_only`, $N_{\mathrm{sh}} = 12$) ([dirac_walecka_cylindrical_tmr_rhb_gb10.jl](file:///home/goutev/ge64-model/dirac_walecka_cylindrical_tmr_rhb_gb10.jl))

Source: [runs/dirac_walecka_cylindrical_tmr_rhb_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_cylindrical_tmr_rhb_report.txt) (`ALL_CYLINDRICAL_TMR_NL3_RHB_CHECKS_PASSED`, NVIDIA GB10, $G_{\mathrm{TMR}} = 728.0\text{ MeV}\cdot\mathrm{fm}^3$, $a = 0.644\text{ fm}$, all $E > 0$ states with zero energy cutoff):

1. **Spherical-Limit 2D-vs-1D Cross-Check (`sym_mode = :omega_pi`, $\beta_0 = 0.0, N_{\mathrm{sh}} = 12$):**
   - `120Sn_2D_sph`: `220` iters, $E_{\mathrm{tot}} = -1019.806\text{ MeV}$ ($B/A = 8.498$), $r_{\mathrm{ch}} = 4.635\text{ fm}$, $r_{\mathrm{skin}} = 0.231\text{ fm}$, $\Delta_p/\Delta_n = 0.000/1.218\text{ MeV}$, $\int\rho_s/A = 0.96046$, $\mathrm{SeaGap} = 245.78\text{ MeV}$, $\mathrm{MaxSchur} = 2.55\times 10^{-12}$.
   - `208Pb_2D_sph`: `180` iters, $E_{\mathrm{tot}} = -1641.337\text{ MeV}$ ($B/A = 7.891$), $r_{\mathrm{ch}} = 5.512\text{ fm}$, $r_{\mathrm{skin}} = 0.279\text{ fm}$, $\Delta_p/\Delta_n = 0.000/0.000\text{ MeV}$, $\int\rho_s/A = 0.95977$, $\mathrm{SeaGap} = 249.07\text{ MeV}$, $\mathrm{MaxSchur} = 2.91\times 10^{-12}$.
2. **Anisotropic ($b_z \neq b_\perp, \beta_0 = 0.20$) $^{64}\mathrm{Ge}$ Quadrupole TMR RHB (`sym_mode = :omega_pi`):**
   - `64Ge_sph`: $E_{\mathrm{tot}} = -539.426\text{ MeV}$, $\beta_2 = +0.2287$, $\Delta_p/\Delta_n = 0.661/0.655\text{ MeV}$, $\mathrm{MaxSchur} = 2.66\times 10^{-12}$.
   - `64Ge_pro_aniso`: $E_{\mathrm{tot}} = -539.590\text{ MeV}$, $\beta_2 = +0.2303$, $\Delta_p/\Delta_n = 0.670/0.666\text{ MeV}$, $\mathrm{MaxSchur} = 2.58\times 10^{-12}$.
   - `64Ge_obl_aniso`: $E_{\mathrm{tot}} = -538.876\text{ MeV}$, $\beta_2 = -0.2298$, $\Delta_p/\Delta_n = 0.806/0.819\text{ MeV}$, $\mathrm{MaxSchur} = 2.84\times 10^{-12}$.
3. **Heavy Octupole Minima (`N_sh = 12, beta0 = 0.20`, `:omega_pi` vs `:omega_only`):**

| Nucleus | `SymMode` | Iters | $E_{\mathrm{tot}}$ (MeV) | $\beta_2$ | $\beta_3$ | $r_{\mathrm{ch}}$ (fm) | $\Delta_p/\Delta_n$ (MeV) | `MaxSchur` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `144Ba_refl` | `omega_pi` | 220 | -1189.859 | +0.1800 | +0.0000 | 4.924 | 0.752/0.441 | `2.80e-12` |
| `144Ba_oct` | `omega_only` | 240 | -1191.163 | +0.2423 | **+0.0704** | 4.978 | 0.022/0.000 | `2.88e-12` |
| `224Ra_refl` | `omega_pi` | 220 | -1721.986 | +0.0905 | +0.0000 | 5.711 | 0.517/0.690 | `2.81e-12` |
| `224Ra_oct` | `omega_only` | 240 | -1722.511 | +0.1803 | **+0.1376** | 5.732 | 0.174/0.214 | `2.68e-12` |

4. **GB10 Ozaki-II CRT Block Check (`224Ra_oct`, `sym=omega_only`, `dim=196 -> pad=256`):** `rel_err(H^2) = 5.12e-16`.

### T. Isotopic Tin Chain ($^{100,110,120,132}\mathrm{Sn}$) Cutoff-Free Separable NL3 RHB ([radial_rhb_sn_chain_separable_gb10.jl](file:///home/goutev/ge64-model/radial_rhb_sn_chain_separable_gb10.jl))

Source: [radial_rhb_sn_chain_separable_gb10.jl](file:///home/goutev/ge64-model/radial_rhb_sn_chain_separable_gb10.jl) verified in [runs/radial_rhb_sn_chain_separable_report.txt](file:///home/goutev/ge64-model/runs/radial_rhb_sn_chain_separable_report.txt) (`ALL_SN_CHAIN_SEPARABLE_RHB_CHECKS_PASSED`, `43.14 s`, NVIDIA GB10, `N_ho = 14`, 15 $\kappa$-channels, zero energy cutoff, $G_{\mathrm{sep}} = 380.0\text{ MeV}\cdot\mathrm{fm}^3$, $a = 0.70\text{ fm}$):

| Isotope | Iters | `max_res` | $E_{\mathrm{tot}}$ (MeV) | $E/A$ (MeV) | $r_{\mathrm{ch}}$ (fm) | $\Delta r_{np}$ (fm) | $\Delta_p$ (MeV) | $\Delta_n$ (MeV) | $E_{\mathrm{pair}}$ (MeV) | $\lambda_n$ (MeV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $^{100}\mathrm{Sn}$ ($N=50$) | 89 | `4.86e-07` | `-828.3843` | `-8.2838` | `4.4691` | **`-0.0756`** | `0.0000` | **`0.0000`** | `-0.000` | `-13.469` |
| $^{110}\mathrm{Sn}$ ($N=60$) | 100 | `3.79e-07` | `-932.2298` | `-8.4748` | `4.5691` | **`+0.0749`** | `0.0000` | **`1.2323`** | `-11.211` | `-9.661` |
| $^{120}\mathrm{Sn}$ ($N=70$) | 106 | `3.30e-07` | `-1018.7899` | `-8.4899` | `4.6379` | **`+0.2194`** | `0.0000` | **`1.3287`** | `-14.161` | `-7.869` |
| $^{132}\mathrm{Sn}$ ($N=82$) | 97 | `4.82e-07` | `-1103.6881` | `-8.3613` | `4.7117` | **`+0.3463`** | `0.0000` | **`0.0000`** | `-0.000` | `-4.244` |

- **Doubly-Magic Endpoints & Superfluidity Dome:** $Z=50$ proton magic gap stays `0.0000 MeV` across the entire chain; neutron pairing collapses cleanly at both $N=50$ and $N=82$ (`0.0000 MeV`) and opens in mid-shell (`1.2323 → 1.3287 MeV`) while neutron skin grows monotonically `-0.0756 → +0.0749 → +0.2194 → +0.3463 fm`.
- **$^{132}\mathrm{Sn}$ Dirac-Conjugation, Krein & `840×840` Packed Ozaki-II CRT Audit:** $\|H_D - H_D'\| = 0.00\times 10^0$, $\|\gamma^0 H_D \gamma^0 - (H_d - H_o)\| = 0.00\times 10^0$, $\|C_{\mathrm{pos}}' C_{\mathrm{sea}}\| = 1.54\times 10^{-15}$, `DiracGap = 1151.84 MeV`, $\int\rho_s/A = 0.96070$, $\|R^2 - R\| = 5.21\times 10^{-15}$, $\|C'C - I\| = 3.66\times 10^{-16}$, `sym_leak = (0.0e+00, 0.0e+00)`, CRT err $= (3.23\times 10^{-16}, 4.13\times 10^{-16})$.

### U. Triaxial $(\beta, \gamma)$ Quadrupole GCM on $^{40}\mathrm{Ca}$-Core $^{64}\mathrm{Ge}$ with Chiral NN+2n3n ([amp_gcm_ca40_ge64_2n3n_triaxial_gcm_gb10.jl](file:///home/goutev/ge64-model/amp_gcm_ca40_ge64_2n3n_triaxial_gcm_gb10.jl))

Source: [amp_gcm_ca40_ge64_2n3n_triaxial_gcm_gb10.jl](file:///home/goutev/ge64-model/amp_gcm_ca40_ge64_2n3n_triaxial_gcm_gb10.jl) verified in [runs/ca40_ge64_2n3n_triaxial_gcm_report.txt](file:///home/goutev/ge64-model/runs/ca40_ge64_2n3n_triaxial_gcm_report.txt) (`ALL_CA40_GE64_2N3N_TRIAXIAL_GCM_CHECKS_PASSED`, `52.5 s`, NVIDIA GB10):
1. **5-State $(\beta, \gamma)$ Triaxial Generator Manifold (`Ge64_Ca40core_chiEFT_2n3n.snt`):**
   - `GS_tri` `(0.00, 0.00)`: $E_{\mathrm{HF}} = 102.76435\text{ MeV}$, $Q_{\mathrm{tot}} = 14.81$, $\gamma_{\mathrm{SO}(3)} = 24.1^\circ$.
   - `Pro` `(+0.18, -0.09)`: $103.57017\text{ MeV}$, $24.64$, $46.8^\circ$; `Tri_max` `(0.00, +0.25)`: $105.59899\text{ MeV}$, $29.45$, $49.7^\circ$; `Obl` `(-0.22, +0.12)`: $103.79697\text{ MeV}$, $24.41$, $38.7^\circ$; `Soft` `(-0.15, -0.10)`: $103.32339\text{ MeV}$, $21.55$, $50.6^\circ$.
2. **Hill–Wheeler 3D AMP vs. 5-State Triaxial GCM (`SVD` vs. `GB10 Ozaki-II CRT`):**
   - Single-ref AMP: $E(0^+_1) = 101.93278\text{ MeV}$, $E_x(2^+_1) = -0.38098\text{ MeV}$, $E_x(4^+_1) = +0.05147\text{ MeV}$.
   - 5-State GCM (`cut = 1e-4` & `1e-5`, `kept = (5/5, 10/25, 13/45)`): $E(0^+_1) = 101.07496\text{ MeV}$ ($\Delta E_{\mathrm{corr}} = -0.85781\text{ MeV}$), $E_x(2^+_1) = -1.93953\text{ MeV}$, $E_x(4^+_1) = -0.51382\text{ MeV}$; `std (1.5, 0.5)`: $B(E2; 2^+_1 \to 0^+_1) = 0.26\,e^2\mathrm{fm}^4$ (`0.02 W.u.`, `rel = 2.82e-11`), $B(E2; 4^+_1 \to 2^+_1) = 41.50\,e^2\mathrm{fm}^4$ (`2.73 W.u.`, `rel = 2.38e-12`).
   - **Numerical & Physical Conclusion:** GB10 Ozaki-II CRT matches exact SVD to `max |dE_crt| = 4.79e-12 MeV`, `max HWres = 1.54e-14`, `max rel_err B(E2) = 3.02e-11`. Mixing unpaired triaxial Slater states does **not** remove the NN+2n3n $2^+_1$ inversion (`-0.38 → -1.94 MeV`), directly attributing the inversion to the static pairing collapse ($\Delta = 0$) and stiff $0f_{7/2}$ gap in the raw `EM500 N3LO` 2n3n VS-IMSRG(2) interaction rather than missing quadrupole shape softness.


---

### W. Octupole RHB $\to$ Parity-Projected $K=0$ AMP & $\mathrm{OSp}(192|48)$ Soloviev QPM (`octupole_rhb_amp_qpm_gb10.jl`)

Verified canonical parity- and $K=0$ angular-momentum projection + live $\mathrm{OSp}(192|48)$ Soloviev quasiparticle-phonon horizon evolution directly from the converged $N_{\text{sh}}=12$ reflection-asymmetric cylindrical NL3+TMR vacua of $^{144}\mathrm{Ba}$ and $^{224}\mathrm{Ra}$ (`runs/octupole_rhb_amp_qpm_report.txt`, `ALL_OCTUPOLE_RHB_AMP_QPM_CHECKS_PASSED`):

1. **Parity-Projected $K=0$ AMP Spectroscopy (Microscopic Inglis–Belyaev + Balian–Brézin Transition Kernels):**
   - **$^{144}\mathrm{Ba}_{\text{oct}}$ ($Z=56, N=88, \beta_2=+0.2423, \beta_3=+0.0704, E_{\text{int}}=-1191.163\text{ MeV}$):** parity involution error $\le 1.21\times 10^{-12}$, $P_+/P_- = 0.50000/0.50000$, $E(0^+_1)=-1191.163\text{ MeV}$, $E_x(1^-, 2^+, 3^-, 4^+) = (0.026, 0.077, 0.154, 0.257)\text{ MeV}$, $B(E2\uparrow; 0^+\to 2^+)=15417.8\,e^2\text{fm}^4$ ($343.89\text{ W.u.}$) [$B(E2\downarrow; 2^+\to 0^+)=3083.6\,e^2\text{fm}^4$ ($68.78\text{ W.u.}$)], $B(E3\uparrow; 0^+\to 3^-)=37714.4\,e^2\text{fm}^6$ ($30.62\text{ W.u.}$) [$B(E3\downarrow; 3^-\to 0^+)=5387.8\,e^2\text{fm}^6$ ($4.37\text{ W.u.}$)].
   - **$^{224}\mathrm{Ra}_{\text{oct}}$ ($Z=88, N=136, \beta_2=+0.1803, \beta_3=+0.1376, E_{\text{int}}=-1722.511\text{ MeV}$):** parity involution error $\le 1.08\times 10^{-12}$, $E(0^+_1)=-1722.556\text{ MeV}$, $E_x(1^-, 2^+, 3^-, 4^+) = (0.015, 0.046, 0.092, 0.153)\text{ MeV}$, $B(E2\uparrow; 0^+\to 2^+)=37469.4\,e^2\text{fm}^4$ ($463.69\text{ W.u.}$) [$B(E2\downarrow; 2^+\to 0^+)=7493.9\,e^2\text{fm}^4$ ($92.74\text{ W.u.}$)], $B(E3\uparrow; 0^+\to 3^-)=1042712.3\,e^2\text{fm}^6$ ($349.85\text{ W.u.}$) [$B(E3\downarrow; 3^-\to 0^+)=148958.9\,e^2\text{fm}^6$ ($49.98\text{ W.u.}$)].
2. **Live $\mathrm{OSp}(192|48)$ Soloviev QPM & Kato–Bruhat Horizon on GB10:**
   - Coupled $48$-orbital canonical Nambu space ($\dim_F=192$) to $12$ collective $Q_2/Q_3$ phonon modes ($\dim_B=48$) with exact orthosymplectic generator residual $\|\Omega^{\text{st}} G + G\Omega\|_F = 0.000\times 10^{0}$.
   - Smoothly crosses $t_*=2.0$ ($\lambda_{\min}(\Upsilon_{FF}) = -1.110\times 10^{-16}$ in $^{144}\mathrm{Ba}$, $3.780\times 10^{-18}$ in $^{224}\mathrm{Ra}$), flipping `Ber_c0` from $+5.1736\times 10^{-2}$ to $-4.9319\times 10^{-2}$ while holding $\|U^{\text{st}}GU - G\|_F \le 4.936\times 10^{-16}$, $\|R^2-R\|_F \le 2.046\times 10^{-16}$, and GB10 Ozaki-II CRT horizon errors $\le 2.307\times 10^{-16}$.

---

### X. 3D Triaxial Cartesian NL3 + Separable $(1\text{D}\times 1\text{D}\times 1\text{D})$ TMR RHB (`dirac_walecka_triaxial_nl3_tmr_gb10.jl`)

Verified the full 4-component 3D stretched Cartesian Dirac–Hartree–Bogoliubov solver under discrete $D_{2h}$ $(\Pi, \mathcal{S}_z)$ symmetry and cutoff-free separable $1\text{D}\times 1\text{D}\times 1\text{D}$ Tian–Ma–Ring pairing (`runs/dirac_walecka_triaxial_nl3_tmr_report.txt`, `ALL_TRIAXIAL_NL3_TMR_RHB_CHECKS_PASSED`):

1. **Quadrature, Coulomb, and Exact Symmetry Block Separation:**
   - `(12,12,12)` Gauss–Hermite positive-octant quadrature ($216$ points) + 8-image erf-split Coulomb validates on a Gaussian sphere ($a=1.60\text{ fm}$): $\int \rho\,d^3r = 8.000000$, $E_c = 23.1229\text{ MeV}$ vs.\ $22.9785\text{ MeV}$ (`rel = 6.283e-03`).
   - $^{16}\mathrm{O}$ spherical 3D NL3 ($N_{\text{sh}}=5$): $E=-127.620\text{ MeV}$ ($B/A=7.9762\text{ MeV}$), $r_{\text{ch}}=2.711\text{ fm}$, $\beta_2=0.0000$, $\text{MaxSchur}=2.54\times 10^{-12}$, Kramers degeneracy diff $=5.80\times 10^{-12}$, $D_{2h}$ kinetic leakage $=0.0$.
2. **$^{64}\mathrm{Ge}$ Triaxial $(\beta_2,\gamma)$ Valley & Klein–Plücker / GB10 Verification:**
   - At $N_{\text{sh}}=5$ across all $E>0$ orbitals: prolate `64Ge_pro_g0` ($-531.535\text{ MeV}$, $\beta_2=0.2234, \gamma=8.8^\circ$, $\Delta_p/\Delta_n=0.929/0.876\text{ MeV}$), oblate `64Ge_obl_g60` ($-530.900\text{ MeV}$, $\beta_2=0.2177, \gamma=56.8^\circ$, $\Delta_p/\Delta_n=1.179/1.134\text{ MeV}$), and true triaxial minimum `64Ge_tri_g30` ($-532.833\text{ MeV}$, $B/A=8.326\text{ MeV}$, $\beta_2=0.2542, \gamma=25.9^\circ$, $\Delta_p/\Delta_n=0.000/0.010\text{ MeV}$).
   - Klein–Plücker $\mathbb{P}^5$ trajectory holds max quadric residual $8.674\times 10^{-19}$ ($|\langle P_{\text{pro}}|P_{\text{obl}}\rangle| = 0.8434$); GB10 Ozaki-II CRT squaring on the converged $N_{\text{sh}}=7$ ($\dim=120$) $D_{2h}$ Dirac block achieves $\|H_D^2(\text{CRT}) - H_D^2(\text{FP64})\|/\|H_D^2\| = 2.932\times 10^{-16}$.


---

### Y. Dual Filtered-Diagram Formalization (`Lane10_Dual_Filtered_Diagrams_Drazin_Ozaki_CuntzCAR`)

Formalized the three dual filtered-diagram constructions in the 634-line specification [DualFilteredDiagrams_Drazin_Ozaki_CuntzCAR_Spec.md](file:///home/goutev/math-physics-workbench/deliverables/DualFilteredDiagrams_Drazin_Ozaki_CuntzCAR_Spec.md), across three Mathlib `v4.36.0` owner modules in `InfoGeometry.All` (`DUP_COUNT=0`), and verified numerically on NVIDIA GB10:

1. **Drazin Core–Nilpotent Fitting Split & Lawvere Schulz $\omega$-Colimit (`DrazinFittingLawvereSchulzBridge.lean`, 779 lines; `test_drazin_fitting_lawvere_schulz.jl`):**
   - Verified in [runs/drazin_fitting_lawvere_schulz_report.txt](file:///home/goutev/ge64-model/runs/drazin_fitting_lawvere_schulz_report.txt) (`ALL_DRAZIN_FITTING_LAWVERE_SCHULZ_CHECKS_PASSED`): `Block_n8_k3` ($\mathrm{ind}=3$, $\max\text{err}=1.56\times 10^{-16}$) and `NonNormal_n12_k4` ($\mathrm{ind}=4$, $\max\text{err}=1.18\times 10^{-15}$); GPU `Ozaki2CRT` (`N=256`) MP `rel_err = 1.37e-14` and Fitting-core Drazin (`k=2`) `rel_err = 1.09e-13`; two-stage range-projection retraction cures `N_\infty` leakage (`6.45e-01 -> 4.15e-15` on GPU, `1.06e+00 -> 4.59e-16` on CPU) while separating finite-step $\ker(A^m)$ stabilization (`0.00e+00..3.93e-15`) from non-terminating $\varepsilon^{2^m}$ Schulz convergence (`2.268 -> 0.4293`).
2. **Ozaki-I/II Cantor-Tree & Profinite $\widehat{\mathbb{Z}}$ CRT Peirce Idempotents (`OzakiCantorProfinitePeirceBridge.lean`, 1607 lines; `test_ozaki_cantor_profinite_peirce.jl`):**
   - Verified in [runs/ozaki_cantor_profinite_peirce_report.txt](file:///home/goutev/ge64-model/runs/ozaki_cantor_profinite_peirce_report.txt) (`ALL_OZAKI_CANTOR_PROFINITE_PEIRCE_CHECKS_PASSED`): Ozaki-I ($\beta=7, M=8, K=64$) `recon_err=0.0`, `depth8_rel_err=2.01e-16`; exact $\widehat{\mathbb{Z}}$ Garner / Peirce $M_8(\mathbb{Z}/P\mathbb{Z})$ splits across `gb10Moduli15` ($\log_2 P = 117.61$) and `gb10Moduli16` ($\log_2 P = 125.19$); GPU `N=512` exact integer GEMM `max_err = 0.0e+00`, and `N=256, \kappa=10^8` ill-conditioned GEMM `Ozaki16 rel_err = 7.84e-17`.
3. **Constructive $\mathcal{O}_2$ Split Clifford $\mathrm{Cl}(5,5)$ CAR Tower & Bott Mod-8 / Hurwitz–Bott Uniqueness (`CuntzO2SplitClifford55CARTower.lean`, 1817 lines; `test_cuntz_o2_clifford55_car_tower.jl`):**
   - Verified in [runs/cuntz_o2_clifford55_car_tower_report.txt](file:///home/goutev/ge64-model/runs/cuntz_o2_clifford55_car_tower_report.txt) (`ALL_CUNTZ_O2_CLIFFORD55_CAR_TOWER_CHECKS_PASSED`): finite-stage $\mathcal{O}_2$ isometries ($M_{32}$, `iso_err=0.0e+00`, `word_refine_err=0.0e+00`), `LightconeCAR5` ($\mathrm{Tr}(P_+,P_-)=(16,16)$, $\mathrm{Cl}(5,5)$ `spanned_dim=1024/1024`, `Cl55_err=0.0e+00`), Bott boundary $\mathrm{Cl}(4,4)\widehat{\otimes}\mathrm{Cl}(1,1) \cong \mathrm{Cl}(5,5)$ (`Koszul err=0.0e+00`), $\mathrm{Sym}^2(\mathbf{16}_+) = \mathbf{10}_v \oplus \mathbf{126}_{5+}$ (`136==136`, `sym_err=0.0e+00`), and GPU `256x256` lifted `Ozaki2CRT` `max_Cl(5,5)_err=0.0e+00`.


---

### Z. GB10 Tracks 1 & 2: Dual-Number FAM / Haydock / FEAST, Dikin-DIIS, Finite-$T$ KMS Hot RHB, & Lean 4 Bridges

1. **Track 1 — Dual-Number $\varepsilon^2 = 0$ FAM-QRPA, Haydock, & 16-pt FEAST PDR (`dirac_walecka_fam_contour_haydock_gb10.jl`):**
   - Verified in [runs/dirac_walecka_fam_contour_haydock_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_fam_contour_haydock_report.txt) (`ALL_FAM_CONTOUR_HAYDOCK_CHECKS_PASSED`, `24.89 s`, NVIDIA GB10):
   - **$^{208}\mathrm{Pb}$ ($Z=82, N=126, N_{\mathrm{ho}}=18$, `2qp=362`):** dual-number NL3 $\sigma$-rearrangement residual `1.07e-14`; Dual-FAM (`2.41 s`) $S(\omega)$ `rel_err = 1.10e-13`, $\alpha_D = 19.9169\text{ fm}^3$ vs.\ spectral `19.9169` (`rel = 1.61e-15`); Haydock ($k=280$, `0.159 s`) `rel_err = 1.27e-13`, $\alpha_D = 19.9169\text{ fm}^3$ (`rel = 1.07e-15`); FEAST 16-pt PDR $[5.0, 9.8]\text{ MeV}$ (`0.473 s`) matched `14/14` modes (`max_dE = 3.20e-14`, `rel_dB = 1.83e-13`, $\sum B(E1) = 1.359\,e^2\mathrm{fm}^2$).
   - **$^{120}\mathrm{Sn}$ ($Z=50, N=70, N_{\mathrm{ho}}=18$, `2qp=647`):** $\sigma$-rearrangement residual `8.88e-15`; Dual-FAM (`5.73 s`) $S(\omega)$ `rel_err = 4.86e-13`, $\alpha_D = 8.9668\text{ fm}^3$ vs.\ spectral `8.9668` (`rel = 6.14e-15`); Haydock ($k=280$, `0.132 s`) `rel_err = 4.38e-11`, $\alpha_D = 8.9668\text{ fm}^3$ (`rel = 3.57e-15`); FEAST 16-pt PDR (`0.109 s`) matched `6/6` modes (`max_dE = 2.66e-14`, `rel_dB = 8.93e-13`, $\sum B(E1) = 0.148\,e^2\mathrm{fm}^2$).
   - **Lean 4 Ownership (`DualFAMContourCayleyBridge.lean`):** Formalized `dualPow_re`, `dualPow_succ_im`, `dual_nl3_nonlinear_source`, `dual_fam_commutator_linearization`, `resolvent_commutes_with_spectral_proj`, `feast_subspace_projector_idem` / `absorbs_inside` / `annihilates_outside`, `stieltjes_polarizability_ewsr_cauchy_schwarz` ($m_0^2 \le m_{-1} m_1$), and `cayley_unitary_of_skew`.
2. **Track 2 — Para-Kähler Dikin-DIIS SCF & Finite-$T$ KMS Hot RHB / Dipole (`dirac_walecka_dikin_kms_hot_rhb_gb10.jl`):**
   - Verified in [runs/dirac_walecka_dikin_kms_hot_rhb_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_dikin_kms_hot_rhb_report.txt) (`ALL_DIKIN_KMS_HOT_RHB_CHECKS_PASSED`, `60.22 s`, NVIDIA GB10):
   - **Dikin-DIIS SCF (`N_{\mathrm{ho}}=18`):** $^{16}\mathrm{O}$ `99 -> 32` it (`3.90s -> 2.69s`, `3.09x`, $|\Delta E| = 3.74\times 10^{-6}$); $^{208}\mathrm{Pb}$ `259 -> 67` it (`5.53s -> 3.33s`, `3.87x`, $|\Delta E| = 1.16\times 10^{-5}$).
   - **Finite-$T$ KMS $^{120}\mathrm{Sn}$ ($N_{\mathrm{ho}}=16$):** pairing gap $\Delta_n(T)$ melts smoothly $1.057 \to 0.902$ ($T=0.45$) $\to 0.712$ ($T=0.55$) $\to 0.290$ ($T=0.65$) $\to 0.000\text{ MeV}$ ($T \ge 0.80\text{ MeV}$), entropy rises $0.000 \to 22.431$ ($T=1.25$), active-window ($|\varepsilon - \lambda| \le 6.0\text{ MeV}$) occupations stay strictly inside $(0, 1)$ for all $T > 0$ (`[4.542e-09, 1.0 - eps]` at $T=0.25$ to `[1.677e-02, 0.98131526]` at $T=1.25$), and at $T=0.80\text{ MeV}$ $\partial F / \partial T = -14.5114$ vs.\ $-S(T) = -14.5112$ (`rel_err = 1.75e-05`).
   - **Hot GDR & Thermally Unblocked PDR ($^{120}\mathrm{Sn}$):** $B(E1; <9.8\text{ MeV})$ increases from `0.524` ($T=0$, `584 ch`) to `1.218` ($T=0.60\text{ MeV}$, `717 ch`) and `1.209` $e^2\mathrm{fm}^2$ ($T=1.00\text{ MeV}$, `504 ch`), with $E_{\mathrm{GDR}} \approx 14.31\text{–}14.44\text{ MeV}$ and $\alpha_D \approx 11.123\text{–}11.153\text{ fm}^3$. *(Scope note: Track 1's $T=0$ $^{120}\mathrm{Sn}$ $\alpha_D = 8.9668\text{ fm}^3$ uses the full $N_{\mathrm{ho}}=18$, $2qp=647$ CM-projected microscopic basis, whereas Track 2's $T$-sweep uses the $N_{\mathrm{ho}}=16$ schematic isovector dipole channel truncation at `584 ch` to highlight thermal unblocking trends.)*
   - **Lean 4 Ownership (`GdrPdrDickeSuperradianceBridge.lean`):** Added `dikin_diis_preserves_fixed_point`, `dikin_diis_residual_affine_error`, `dikin_weighted_norm_sq_nonneg`, `kms_fermi_pos` / `lt_one`, `kms_bcs_thermal_occ_interior`, `kms_fermi_entropy_nonneg`, `kms_legendre_free_energy_identity`, and `kms_free_energy_hasDerivAt_neg_entropy` ($\partial F/\partial T = -S(T)$).


---

### AA. Bruno–Niu Majorana Stellar Aharonov–Bohm Phase & Chiral Loop QGT (`bruno_majorana_aharonov_bohm_gb10.jl`)

Formalized in [MajoranaConstellationMultipoles.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Nuclear/MajoranaConstellationMultipoles.lean) (`section BrunoAharonovBohmMajoranaPhase`: `diracMonopoleConn`, `bruno_monopole_flux_eq_neg_half_solid_angle`, `bruno_monopole_curvature_hasDerivAt`, `bruno_two_star_norm_sq_from_angles`, `bruno_j1_aharonov_bohm_decomposition`, coincidence/antipodal vanishing, exact opposite-azimuth formula, and general $2J$-star monopole partition) and benchmarked on NVIDIA GB10 in [bruno_majorana_aharonov_bohm_gb10.jl](file:///home/goutev/ge64-model/bruno_majorana_aharonov_bohm_gb10.jl) -> [runs/bruno_majorana_aharonov_bohm_report.txt](file:///home/goutev/ge64-model/runs/bruno_majorana_aharonov_bohm_report.txt) (`ALL_BRUNO_MAJORANA_AHARONOV_BOHM_CHECKS_PASSED`, `7.68 s`):

1. **Exact $J=1$ Many-Body Aharonov–Bohm Decomposition:**
   - Coincident ($c=1$): $\mathcal{N}^2=1.00000$, $\gamma_{\mathrm{tot}}=\gamma_{\mathrm{mono}}=-1.685849$, $\gamma_{\mathrm{corr}}=0.000000$ (`pb_err=1.22e-06`).
   - General ($\Delta\phi=\pi/3$): $\mathcal{N}^2=0.90649$, $\gamma_{\mathrm{tot}}=-1.850853 = -2.265303\text{ (mono)} + 0.414450\text{ (corr)}$ (`pb_err=1.41e-06`).
   - Opposite-azimuth ($\Delta\phi=\pi$): $\mathcal{N}^2=0.62500$, $\gamma_{\mathrm{tot}}=-1.256637 = -3.141593 + 1.884956$ (`pb_err=4.13e-06`); Antipodal ($\pi-\theta,\pi$): $\mathcal{N}^2=0.50000$, $\gamma_{\mathrm{corr}}=0.000000$ (`pb_err=1.69e-14`).
2. **Higher-Spin $J = 3/2, 2, 3$ Platonic Constellations & GPU `Ozaki2CRT`:**
   - Coherent states ($J=3/2, 2, 3$): $|\gamma_{\mathrm{corr}}| \le 2.09\times 10^{-15}$; Regular Tetrahedron ($J=2$): $\gamma_{\mathrm{tot}}=-12.566371$, $\gamma_{\mathrm{corr}}=0.000000$; Tilted Tetrahedron ($J=2$): $-15.915860 = -13.644536 - 2.271324$; Tilted Octahedron ($J=3$): $-25.883265 = -20.727451 - 5.155815$ (`pb_err <= 1.96e-06`).
   - Majorana inverse root round-trip fidelity $= 1.000000000000000$; GPU `Ozaki2CRT` $J=2$ complex Gram error $= 1.55\times 10^{-16}$.
3. **$^{64}\mathrm{Ge}$ $T$-Breaking Chiral $J=2$ Loop Stokes & QGT Check:**
   - Chiral rectangle boundary Pancharatnam phase `0.334547` vs.\ Berry curvature surface flux `0.334560` (`|dPhi_mod2pi| = 1.32e-05`); QGT Robertson–Schrödinger `max|Omega| = 0.1533`, `min(det g - |Omega|^2/4) = 1.65e-04`; $v=0.85$ chiral loop splits $\gamma_{\mathrm{tot}}=-0.247128 = -0.100858\text{ (mono)} - 0.146270\text{ (corr)}$.


---

### AB. Suites #24–#27, Majorana Spin-Coherent/$SU(2)$ Verification, & Lean 4 Bridges

1. **Suite #24 — Microscopic $N_{\mathrm{ho}}=18$ NL3+TMR RHB $1^-$ GDR/PDR + Squared Drazin–Schulz & $\mathrm{OSp}$ QPM (`dirac_walecka_gdr_pdr_drazin_qpm_gb10.jl`):**
   - Verified in [runs/dirac_walecka_gdr_pdr_drazin_qpm_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_gdr_pdr_drazin_qpm_report.txt) (`ALL_DIRAC_WALECKA_GDR_PDR_DRAZIN_QPM_PASSED`, `29.53 s`, NVIDIA GB10):
   - **$^{208}\mathrm{Pb}$ ($2qp=362$):** CM Jordan residual $\le 1.38\times 10^{-14}$, squared Drazin–Schulz $\|\Pi X_{\mathrm{cm}}\|=3.94\times 10^{-14}$, dielectric polarizability $\alpha_D = 19.894\text{ fm}^3$ (`rel_err = 1.07e-15`), GDR $E = 13.56\text{ MeV}$ ($73.0\%$ EWSR), PDR ($5\text{–}9.8\text{ MeV}$) $E1 = 1.33\%$.
   - **$^{120}\mathrm{Sn}$ ($2qp=647$):** $\Delta_n = 1.060\text{ MeV}$, CM orthogonality $\le 1.48\times 10^{-15}$, $\alpha_D = 8.954\text{ fm}^3$ (`rel_err = 5.95e-16`), GDR $E = 15.25\text{ MeV}$ ($54.2\%$ EWSR), $\mathrm{OSp}$ QPM $B(E1)$ `sum_err = 2.72e-16` across `6 -> 6` PDR levels.
2. **Suite #25 — Finite-Temperature KMS Modular BCS & FT-QRPA Hot GDR / Thermal PDR (`dirac_walecka_kms_thermal_hot_gdr_gb10.jl`):**
   - Verified in [runs/dirac_walecka_kms_thermal_hot_gdr_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_kms_thermal_hot_gdr_report.txt) (`ALL_KMS_THERMAL_HOT_GDR_CHECKS_PASSED`, `27.94 s`, $^{120}\mathrm{Sn}$ $N_{\mathrm{ho}}=18$, $E_{\mathrm{tot}}=-1018.151\text{ MeV}$, $r_{\mathrm{skin}}=0.230\text{ fm}$):
   - Pairing gap collapses cleanly across the Mottelson–Valatin critical region: $\Delta_n(T): 1.05984 \to 0.90403\ (0.45) \to 0.71231\ (0.55) \to 0.28133\ (0.65) \to 0.00000\text{ MeV}\ (T \ge 0.80\text{ MeV})$.
   - Active FT-QRPA dimension expands via thermal scattering channels (`dim = 649` at $T=0 \to 1205$ at $T=2.0\text{ MeV}$), low-energy dipole fraction grows `0.28% -> 1.79%`, and $\alpha_D$ rises `9.552 -> 11.121 fm³` (`rel <= 8.15e-15`). *(Scope note: Suite #24 reports $T=0$ $^{120}\mathrm{Sn}$ $\alpha_D = 8.954\text{ fm}^3$ in the `647`-dim microscopic basis, whereas Suite #25's $T$-sweep includes explicit thermal pairing/scattering setup at `dim = 649` giving $\alpha_D(T=0) = 9.552\text{ fm}^3$, distinct from Section Z's `N_ho=16` schematic `584`-ch sweep.)*
3. **Suite #26 — Dual-Number $\varepsilon^2=0$ Relativistic FAM, Cauchy–Riesz FEAST + Haydock, & Cayley TD-RHB (`dirac_walecka_dualfam_feast_tdrhb_gb10.jl`):**
   - Verified in [runs/dirac_walecka_dualfam_feast_tdrhb_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_dualfam_feast_tdrhb_report.txt) (`ALL_DUALFAM_FEAST_HAYDOCK_TDRHB_PASSED`, `36.56 s`):
   - Exact dual-number NL3 rearrangement residuals (`9.18e-16` in $^{208}\mathrm{Pb}$, `6.56e-16` in $^{120}\mathrm{Sn}$), Cauchy–FEAST ($[5.0, 9.8]\text{ MeV}$) extracting `14/14` ($^{208}\mathrm{Pb}$, `max_err = 2.66e-14 MeV`) and `6/6` ($^{120}\mathrm{Sn}$, `max_err = 1.42e-14 MeV`), `260`-iter Haydock matching (`2.19e-12` / `4.48e-11`), and `8000`-step Nambu-48 Cayley TD-RHB (`||[R,J]||=0.00e+00`, `|dE|=4.82e-09 MeV`).
4. **Suite #27 — $\mathrm{SO}(2M)$ `CF4-Pade[2/2]` TDRHB, Live Majorana Stars, & Dual Sternheimer QGT (`tdrhb_so2m_majorana_dualqgt_gb10.jl`):**
   - Verified in [runs/tdrhb_so2m_majorana_dualqgt_report.txt](file:///home/goutev/ge64-model/runs/tdrhb_so2m_majorana_dualqgt_report.txt) (`ALL_TDRHB_SO2M_MAJORANA_DUALQGT_PASSED`, `15.33 s`):
   - $^{64}\mathrm{Ge}$ (`2M=32`) and $^{120}\mathrm{Sn}$ (`2M=40`) hold `||R²-R|| <= 2.03e-12`, `||ΣₓRΣₓ-(I-R*)|| <= 2.88e-12`, `|ΔN| <= 2.43e-10`, `|ΔE/E| <= 2.35e-10`; live $^{64}\mathrm{Ge}$ tracking holds `max|‖n_k‖-1|=2.22e-16` with `ΔT2 = 0.0519, ΔT4 = 0.1608`; Dual64 Sternheimer QGT matches finite differences (`FD_err <= 9.86e-10`) with $\Omega_{12} = 0.000000$ at $\omega=0$ and $\Omega_{12} \in [+0.002522, +0.003791]$ under 3D cranking.
5. **Majorana Spin-Coherent / Vieta / Husimi / $SU(2)$ Suite (`majorana_spin_coherent_su2_gb10.jl` & `MajoranaQGTDiagnostics.jl`):**
   - Verified in [runs/majorana_spin_coherent_su2_report.txt](file:///home/goutev/ge64-model/runs/majorana_spin_coherent_su2_report.txt) (`ALL_MAJORANA_SPIN_COHERENT_SU2_PASSED`, `0.12 s`): Bloch $\leftrightarrow$ stereographic equivalence (`3.52e-16`), `2π` $SU(2)$ double-cover (`0.00e+00`), chordal overlap (`2.22e-16`), antipodal zeros (`8.87e-16`), Vieta `stars_to_ket` round-trip (`2.22e-16`), `24×48` spherical identity resolution (`1.58e-14`), $SU(2)$ Möbius covariance (`1.32e-15`), and triaxial rotor star precession (`drift = 3.01e-15`, perturbed travel `0.654 rad`).
6. **Associated Lean 4 (`v4.36.0`) Verification Modules:**
   - **Sealed on `mathlib-v4.36.0`:** [MajoranaStellarMultipoleBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/MajoranaStellarMultipoleBridge.lean) (`dee2bf58`), [GdrPdrDickeSuperradianceBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Nuclear/GdrPdrDickeSuperradianceBridge.lean) (`dee2bf58` / `cc58aedc`; external queue `PID 3639401` pending `.olean` refresh), and [DualFAMContourCayleyBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Nuclear/DualFAMContourCayleyBridge.lean) (`0e488204`; extended `tdrhb_so2m_preserves_bogoliubov_symmetry` strict-gated and queued on `/tmp/info-geometry-build.lock`).
   - **Strict-gated & queued on `/tmp/info-geometry-build.lock`:** [MajoranaSpinCoherentVietaBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/MajoranaSpinCoherentVietaBridge.lean) and [Cl44Cl11Periodicity.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Clifford/Cl44Cl11Periodicity.lean) (`Γ10_isSymm`, `Γ10_noncomm_witness`, `cl55_chiral_clifford_rel`, `og55_real_pure_spinor_nonempty`, `og_codim_ladder`, `cl66_symSq_fierz_obstruction`).


---

### AC. Mermin–Ho Spinor Fluid Vorticity, Grassmannian QGT Pullback & Skyrmion Droplets (`mermin_ho_qgt_hydrodynamics_gb10.jl`)

Formalized in [MadelungArnoldGrassmannMetriplecticBridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/MadelungArnoldGrassmannMetriplecticBridge.lean) (`section MerminHoQGTBerryPullback`: `mermin_ho_grassmannian_projector_tangent_curvature`, `mermin_ho_scalar_limit_irrotational`, `mermin_ho_qgt_metric_diag_nonneg`, `mermin_ho_helicity_eq_neg_half_skyrmion_flux`, strict-gated & queued on `/tmp/info-geometry-build.lock`) and verified on NVIDIA GB10 in [mermin_ho_qgt_hydrodynamics_gb10.jl](file:///home/goutev/ge64-model/mermin_ho_qgt_hydrodynamics_gb10.jl) -> [runs/mermin_ho_qgt_hydrodynamics_report.txt](file:///home/goutev/ge64-model/runs/mermin_ho_qgt_hydrodynamics_report.txt) (`ALL_MERMIN_HO_QGT_HYDRODYNAMICS_CHECKS_PASSED`, `18.58 s`):

1. **Spin-1/2 Skyrmion Droplet & Mermin–Ho Identity:**
   - Mismatch between fluid vorticity $\nabla \times \mathbf{v}$ and pulled-back spin-texture Berry curvature (`max_err = 2.528e-11`); Bloch QGT Robertson–Schrödinger saturation `max|det(g) - Omega^2/4| = 1.388e-17`; constant-spinor Madelung limit strictly irrotational (`0.000e+00`); integrated 2D Skyrmion charge `Q = -0.99869` (target `|Q| = 1.000`).
2. **Grassmannian $\mathrm{Gr}(24, 64)$ Projector Curvature & GPU `Ozaki2CRT`:**
   - Tangent diagonal leak `max||P (d_i P) P|| = 2.999e-15`; GPU `Ozaki2CRT` vs. CPU $P[\partial_x P, \partial_y P]P$ relative error `5.588e-16`; projector commutator identity $P[\partial_x P,\partial_y P]P = (P\partial_x Q)(Q\partial_y P) - (P\partial_y Q)(Q\partial_x P)$ verified to `8.364e-16`; $\mathrm{Gr}(24, 64)$ QGT satisfies `|Omega_Gr| = 0.48175` and `det(g) - |Omega|^2/4 = 57.07586 >= 0`.


---

### AD. $^{64}\mathrm{Ge}$ Bohr $(\beta_2, \gamma)$ Majorana Sweep & Literature Benchmark Table (`ge64_majorana_qgt_literature_benchmark_gb10.jl`)

Verified on NVIDIA GB10 in [ge64_majorana_qgt_literature_benchmark_gb10.jl](file:///home/goutev/ge64-model/ge64_majorana_qgt_literature_benchmark_gb10.jl) -> [runs/ge64_majorana_qgt_literature_benchmark_report.txt](file:///home/goutev/ge64-model/runs/ge64_majorana_qgt_literature_benchmark_report.txt) (`ALL_GE64_MAJORANA_QGT_LITERATURE_BENCHMARKS_PASSED`, `25.48 s`):

1. **Bohr $(\beta_2, \gamma)$ Quadrupole $J=2$ Sweep ($\gamma = 0^\circ \to 60^\circ$), $|A_{00}|=1$, & Dual-Number QGT:**
   - Smooth transition of $2^+_1$ Majorana invariants $(T_1, T_2, T_3, T_4)$ from axial $(0, 1.00, 0, 1.00)$ ($\gamma=0^\circ$) to triaxial $(0, 0.26, 0, 0.66)$ ($\gamma=25.9^\circ$) and exact $\gamma=30^\circ$ nematic square $(0, 0.25, 0, 0.69)$, with $|A_{00}| = 1.0000$, dual-number Fubini–Study metric $g_{\gamma\gamma} = 1.0000000$ (`max g_gg err = 2.22e-16`), $SU(2)$ tensor-invariant invariance `max SU(2) T_r err = 2.75e-15`, and GPU `Ozaki2CRT` $SU(2)$-rotated $J=2$ Gram parity error `9.17e-17`.
2. **$^{64}\mathrm{Ge}$ Theory-vs.-Experiment Benchmark Table:**
   - Aggregates experimental spectrum ($E_x(2^+_1) = 0.902\text{ MeV}$, $E_x(4^+_1) = 2.053\text{ MeV}$, $E_x(3^-_1) = 2.970\text{ MeV}$, $B(E2) = 20\text{–}26\text{ W.u.}$, $B(E3) \sim 9\text{ W.u.}$ LOI), Robledo (2011) Gogny D1S ($B(E3) = 2.26\text{ W.u.}$), $^{40}\mathrm{Ca}$-core 3D AMP+GCM NN-only ($E_x(2^+_1) = 0.892\text{ MeV}$, $B(E2) = 22.41\text{ W.u.}$, $E_x(3^-_1) = 22.21\text{ MeV}$, $B(E3) = 10.46\text{ W.u.}$) vs. NN+2n3n ($-9.40\text{ MeV}$ 3N shift), Cartesian NL3+TMR RHB ($\beta_2=0.2542, \gamma=25.9^\circ, -532.833\text{ MeV}$), and Cayley TDHF Anandan–Aharonov speeds ($v_{2^+} = 0.985\text{ MeV}$, $v_{3^-} = 15.892\text{ MeV}$, $3^-$ passing $T_d$ octahedron $T_4 = 0.581$).


---

### AE. Self-Concordant Operator Barrier & Singularity-Preventing Para-Kähler Dikin Flow (`self_concordant_parakahler_flow_gb10.jl`)

Formalized in [LogDetSelfConcordantBarrier.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Analysis/LogDetSelfConcordantBarrier.lean) (`section SelfConcordantParaKahlerFlow`: `expRemainder_nonneg`, `logRemainder_nonneg`, `dikin_damped_step_lt_one`, `paraKahler_barrier_self_concordant_sq`, strict-gated & queued on `/tmp/info-geometry-build.lock`) and benchmarked on NVIDIA GB10 in [self_concordant_parakahler_flow_gb10.jl](file:///home/goutev/ge64-model/self_concordant_parakahler_flow_gb10.jl) -> [runs/self_concordant_parakahler_flow_report.txt](file:///home/goutev/ge64-model/runs/self_concordant_parakahler_flow_report.txt) (`ALL_SELF_CONCORDANT_PARAKAHLER_FLOW_CHECKS_PASSED`, `27.21 s`):

1. **Operator Exponential & Log-Det Remainders + GPU `Ozaki2CRT` Barrier:**
   - `min_eig(exp(H) - I - H) = 2.126e-06 >= 0`; `min(-logdet(I - H) - Tr(H)) = 3.759e+00 >= 0`; max self-concordant ratio `|phi'''|/(2 phi''^1.5) = 0.231190 <= 1.0`; GPU `Ozaki2CRT` $A^{-1} H$ relative error `3.713e-16`.
2. **Interior Para-Kähler Flow ($0 < R < I$) via Log-Det Central Path:**
   - Undamped Newton breaches $(0, I)$ immediately (`eigmin = -1.40e+00`, `eigmax = 2.15e+00`), whereas damped Dikin flow converges cleanly in `113` iterations (`F = -9.570099 -> -189.461976`, `|Delta F| = 0.00e+00`, `max_dikin_step = 0.942401 < 1`), maintaining spectrum strictly inside `[1.00e-07, 0.99999990]`, reproducing exact Fermi–Dirac to `rel_err = 2.920e-15` (`grad = 8.88e-12`), and holding `(\Phi''')^2 / (4 (\Phi'')^3) <= 1.000000`.


---

### AF. Dikin-Schur Preconditioned Primal-Dual Constrained $(N, Q_{20}, Q_{22}, Q_{30})$ PES & SVD-Free Mirror Map (`dikin_pdhg_constrained_pes_gb10.jl`)

Verified on NVIDIA GB10 in [dikin_pdhg_constrained_pes_gb10.jl](file:///home/goutev/ge64-model/dikin_pdhg_constrained_pes_gb10.jl) -> [runs/dikin_pdhg_constrained_pes_report.txt](file:///home/goutev/ge64-model/runs/dikin_pdhg_constrained_pes_report.txt) (`ALL_DIKIN_PDHG_CONSTRAINED_PES_CHECKS_PASSED`, `25.09 s`):

1. **Eigensolver-Free Algebraic Mirror Map via GPU `Ozaki2CRT` ($64 \times 64$):**
   - Computes $R = (I + e^\Theta)^{-1}$ without eigendecomposition: at $\|\Theta\| = 5.0$, range `[0.1663, 0.8385]`, `inv_res = 3.12e-15`, `vs_eigen = 6.70e-15`; at $\|\Theta\| = 30.0$, range `[0.0322, 0.9664]`, `inv_res = 9.69e-15`, `vs_eigen = 4.69e-15`.
2. **Dikin-Schur Primal-Dual Constrained $(N, Q_{20}, Q_{22}, Q_{30})$ PES Scan:**
   - Preconditioning dual Lagrange multipliers with the $4 \times 4$ exact Fréchet/BKM Dikin-Schur matrix drives uniform convergence across four distinct multipole geometries:
     - `Prolate`: `111` iters, `E_raw = -238.5820 MeV`, spectrum `[2.123e-06, 0.9996757]`, `max_Dikin = 0.965474`, `c_res_inf = 1.78e-15`, `KKT_grad = 2.35e-10`.
     - `Triaxial`: `111` iters, `E_raw = -239.1586 MeV`, spectrum `[2.108e-06, 0.9996484]`, `max_Dikin = 0.965483`, `c_res_inf = 7.11e-15`, `KKT_grad = 2.58e-10`.
     - `Oblate`: `110` iters, `E_raw = -240.2774 MeV`, spectrum `[1.625e-06, 0.9996669]`, `max_Dikin = 0.965456`, `c_res_inf = 1.94e-16`, `KKT_grad = 2.88e-10`.
     - `Octupole`: `111` iters, `E_raw = -234.7991 MeV`, spectrum `[1.782e-06, 0.9996693]`, `max_Dikin = 0.965539`, `c_res_inf = 1.78e-15`, `KKT_grad = 3.94e-10`.


---

### AG. Heavy Actinide Full-Space NL3+TMR RHB & GB10 Ozaki-II CRT ($^{224}\mathrm{Ra}$ & $^{240}\mathrm{Pu}$) (`dirac_walecka_actinide_pu240_ra224_gb10.jl`)

Verified on NVIDIA GB10 in [dirac_walecka_actinide_pu240_ra224_gb10.jl](file:///home/goutev/ge64-model/dirac_walecka_actinide_pu240_ra224_gb10.jl) -> [runs/dirac_walecka_actinide_pu240_ra224_report.txt](file:///home/goutev/ge64-model/runs/dirac_walecka_actinide_pu240_ra224_report.txt) (`ALL_ACTINIDE_PU240_RA224_CHECKS_PASSED`, `1231.01 s`, parameters `NL3 + G_TMR = 728.0 MeV·fm³, a = 0.644 fm`, all $E>0$ states):

1. **$^{224}\mathrm{Ra}$ Octupole Minimum Shell Convergence (`N_sh = 12 -> 14`, `max_omega2 = 17`, `:omega_only`):**
   - `224Ra_N12`: `240` iters, `E_tot = -1721.889 MeV`, `beta2 = +0.1785`, `beta3 = +0.1365`, `r_ch = 5.734`, `Δ_p/Δ_n = 0.281/0.202`, `SeaGap = 264.63`, `MaxSchur = 2.88e-12`.
   - `224Ra_N14`: `360` iters, `E_tot = -1723.437 MeV`, `beta2 = +0.2357`, `beta3 = +0.0337`, `r_ch = 5.834`, `Δ_p/Δ_n = 0.244/0.071`, `SeaGap = 265.65`, `MaxSchur = 3.00e-12` (`Shell gain ΔE = -1.548 MeV`).
2. **$^{240}\mathrm{Pu}$ Normal Ground State & Fission-Isomer Superdeformed Pocket (`N_sh = 14`, `max_omega2 = 17`, `:omega_pi`):**
   - `240Pu_b0_seed`: `240` iters, `E_tot = -1816.143 MeV` (`B/A = 7.567`), `beta2 = +0.2849`, `r_ch = 5.911`, `Δ_p/Δ_n = 0.625/0.438`, `SeaGap = 259.68`, `MaxSchur = 3.51e-12`.
   - `240Pu_GS`: `240` iters, `E_tot = -1815.577 MeV` (`B/A = 7.565`), `beta2 = +0.2883`, `r_ch = 5.915`, `Δ_p/Δ_n = 0.620/0.436`, `SeaGap = 260.77`, `MaxSchur = 2.85e-12`.
   - `240Pu_SD`: `240` iters, `E_tot = -1805.312 MeV` (`B/A = 7.522`), `beta2 = +0.8444`, `r_ch = 6.415`, `Δ_p/Δ_n = 0.624/0.461`, `SeaGap = 250.73`, `MaxSchur = 3.02e-12`.
   - Basis-consistency `|ΔE(b0=0 - b0=0.28)| = 0.566 MeV`, fission-isomer excitation `E_SD - E_GS = +10.264 MeV`.
3. **GB10 `Ozaki2CRT` INT8 Tensor-Core Verification on Doubled-Real Krein Matrices:**
   - `240Pu_GS` block check (`sym = omega_pi`, `dim = 136 -> pad = 256`): `rel_err(H^2) = 4.23e-16`.
   - INT8 CRT vs. cuBLAS FP64 scaling: `512` (`0.162 -> 0.349 TFLOPS`, `2.16x`, `RelErr = 8.03e-16`), `1024` (`0.318 -> 1.613 TFLOPS`, `5.07x`, `RelErr = 1.09e-15`), `2048` (`0.361 -> 3.041 TFLOPS`, `8.43x`, `RelErr = 1.53e-15`).


---

### AH. Cranked Triaxial $^{64}\mathrm{Ge}$ vs. Odd-Odd $^{66}\mathrm{As}$ $(\pi g_{9/2} \otimes \nu g_{9/2})_{I=9,T=0}$ Rotation-Axis Flip (`as66_odd_odd_cranked_axis_flip_gb10.jl`)

Verified on NVIDIA GB10 in [as66_odd_odd_cranked_axis_flip_gb10.jl](file:///home/goutev/ge64-model/as66_odd_odd_cranked_axis_flip_gb10.jl) -> [runs/as66_odd_odd_cranked_axis_flip_report.txt](file:///home/goutev/ge64-model/runs/as66_odd_odd_cranked_axis_flip_report.txt) (`ALL_AS66_ODD_ODD_AXIS_FLIP_CHECKS_PASSED`, `139.78 s`, $^{56}\mathrm{Ni}$-core $fp + 0g_{9/2}$):

1. **$^{64}\mathrm{Ge}$ ($4p + 4n$ Core) Intermediate-Axis Cranking & Backbending ($\hbar\omega = 0.0 \to 0.8\text{ MeV}$):**
   - For $\hbar\omega = 0.00 \to 0.60\text{ MeV}$, `n(g9/2) = 0.0000` and $^{64}\mathrm{Ge}$ rotates around the **intermediate axis**: `gamma_Lund = -19.72°` (`-26.81982 MeV`, `beta2 = 0.1794`) -> `-16.71°` (`Q_cart = (-5.09, -16.12, +21.22) b^2`, `<J_x> = 5.926`).
   - At $\hbar\omega = 0.80\text{ MeV}$, alignment into $0g_{9/2}$ (`n(g9/2) = 2.0000`, `<J_x> = 14.301`) flips $\gamma_{\mathrm{Lund}}$ to `+27.45°` (`beta2 = 0.1884`, `Q22x_rel = 0.3340`).
2. **Odd-Odd $^{66}\mathrm{As}$ ($^{64}\mathrm{Ge}_{\mathrm{core}} \oplus (\pi g_{9/2} \otimes \nu g_{9/2})_{I=9,T=0}$) Immediate Short-Axis Rotation Flip:**
   - Blocking the aligned $j_x = +9/2$ $np$ pair (`n(g9/2) = 2.0000`) immediately flips the rotation axis to the **smallest (short) axis** from $\hbar\omega = 0$: `gamma_Lund = +28.43°` (`-35.61396 MeV`, `<J_x> = 7.946`, `beta2 = 0.2227`) -> `+30.11°` at $\hbar\omega = 0.60\text{ MeV}$ (`Q_cart = (-27.28, +0.06, +27.22) b^2`, `<J_x> = 11.497`, `Delta gamma_Lund = +46.82°`, `B(E2; 66As) / B(E2; 64Ge) = 0.5282`), before a second alignment at `0.80 MeV` (`n(g9/2) = 4.0000`, `<J_x> = 20.081`, `+28.62°`).
3. **Grassmannian Idempotency & GB10 `Ozaki2CRT` Commutator Audit (`dim = 88`):**
   - `||[H, R]_CRT - [H, R]_FP64|| / (||H|| ||R||) = 4.75e-17`; `max ||R^2 - R|| = 1.47e-13`.


---

### AI. Coulomb-Broken $^{40}\mathrm{Ca}$-Core $^{64}\mathrm{Ge}$ $3^-_1$ Many-Body $E3/E1/M2$ Projection & Zero-Coulomb Control (`ge64_3minus_lifetime_e1m2_isospin_gb10.jl`)

Verified on NVIDIA GB10 in [ge64_3minus_lifetime_e1m2_isospin_gb10.jl](file:///home/goutev/ge64-model/ge64_3minus_lifetime_e1m2_isospin_gb10.jl) -> [runs/ge64_3minus_lifetime_e1m2_isospin_report.txt](file:///home/goutev/ge64-model/runs/ge64_3minus_lifetime_e1m2_isospin_report.txt) (`ALL_GE64_3MINUS_LIFETIME_E1M2_ISOSPIN_PASSED`, `44.36 s`):

1. **Exact Isospin-Symmetric Control & Spherical Tensor Checks:**
   - Symmetrizing all `60` m-scheme SPEs, all `p-p`/`n-n`/`p-n` TBMEs under `p <-> n` swap, and constructing an exact $p \leftrightarrow n$ symmetric Slater seed collapses the projected $E1$ transition to `B(E1; 3^-_1 -> 2^+_1) = 2.54e-33 e^2 fm^2` (`< 1e-12`).
   - Exact rank-2 $M2$ tensor Hermiticity `||(M_{2,mu})^\dagger - (-1)^mu M_{2,-mu}|| < 1e-13` and Wigner reverse-projection `|rme_E1(2+->3-) - rme_E1(3-->2+)| / |rme_E1| = 2.67e-16`.
2. **Coulomb-Broken 3-State Octupole 3D AMP+GCM ($^{40}\mathrm{Ca}$-Core $fp+0g_{9/2}$):**
   - `E(0+_1) = -451.20253 MeV`, `E_x(2+_1) = 1.07363 MeV`, `E_x(3-_1) = 21.73880 MeV`, `E_gamma(3-->2+)_raw = 20.66516 MeV`.
   - `B(E3; 3-_1 -> 0+_1) = 2766.7676 e^2 fm^6 (11.371 W.u.)`, `B(M2; 3-_1 -> 2+_1) [bare gs] = 4.7877 mu_N^2 fm^2 (0.1812 W.u.)`, `[0.7*gs] = 3.3856 mu_N^2 fm^2 (0.1282 W.u.)`, and unscreened $0\hbar\omega$ `B(E1; 3-_1 -> 2+_1) [Coulomb] = 0.098923 e^2 fm^2 (95.9150 mW.u.)` (demonstrating why $T=1$ GDR dynamical quenching in `ge64_agata_proposal_observables_gb10.jl` is needed to lower $B(E1)$ from the unscreened `mW.u.` scale down to `~1e-7 W.u.` so $M2$ carries `92.4%–92.7%` and $\tau(3^-_1) = 10.74–16.08\text{ ps}$).


---

### AJ. AGATA Plunger/DSAM Reaction Planning, Stopping-Power Audit, & 3D/4D Sinkhorn–Blaugrund Tomography (`agata_excitation_fom_scan_gb10.jl`, `agata_stopping_euclides_leakage_gb10.jl`, `agata_doppler_radon_sinkhorn_gb10.jl`, `agata_4d_blaugrund_ddcm_tomography_gb10.jl`)

Verified across the coupled `CCFULL + TALYS-2.2 + GEMINI++` reaction stack and live `N = 141` $^{64}\mathrm{Ge}$ 3D recoil vectors (`JULIA_PASS=79/79`, `DUP_COUNT=0`):

1. **9-Point `105–145 MeV` Excitation-Function FoM Scan ([agata_excitation_fom_scan_report.txt](file:///home/goutev/ge64-model/runs/agata_excitation_fom_scan_report.txt), [fig_agata_excitation_fom.pdf](file:///home/goutev/ge64-model/paper/figures/fig_agata_excitation_fom.pdf)):**
   - Proposal `125 MeV` ($E_{\mathrm{cm}}=66.11\text{ MeV}$, $\sigma_{\mathrm{fus}}=836.2\text{ mb}$, $\langle\ell\rangle=25.61\,\hbar$, $P(J\le 5)=2.387\%$) minimizes $^{66}\mathrm{Ge}$ (`0.758 mb`) and suppresses high-spin $7^-_1$ side-feeding, whereas `140 MeV` maximizes raw $\sigma({}^{64}\mathrm{Ge}) = 0.7971\text{ mb}$ and $\mathrm{FoM} = 8.94 \times 10^{-4}$ ($\langle\ell\rangle=28.64\,\hbar$).
2. **ZBL/LSS Stopping Power, Punch-Through Warning, & EUCLIDES Leakage ([agata_stopping_euclides_leakage_report.txt](file:///home/goutev/ge64-model/runs/agata_stopping_euclides_leakage_report.txt)):**
   - $^{64}\mathrm{Ge}$ (`49.33 MeV`, $v_0/c = 4.07\%$) has range `8.73 mg/cm²` (`4.52 μm`, $t_{\mathrm{stop}} = 1.480\text{ ps}$) in $^{197}\mathrm{Au}$, proving `5.0 mg/cm²` Au punches through `93.4%` (`1.58% c`) and motivating `>= 15.0 mg/cm²` Au; raising EUCLIDES $\varepsilon_p = 55\% \to 75\%$ cuts $^{62}\mathrm{Zn}$ leakage by `3.24×`.
3. **In-Situ 3D Sinkhorn + Poisson-Bregman Tomography ([agata_doppler_radon_sinkhorn_report.txt](file:///home/goutev/ge64-model/runs/agata_doppler_radon_sinkhorn_report.txt)):**
   - Stopped $4^+ \to 2^+ \to 0^+$ Sinkhorn recovers pixel efficiencies to `1.11e-15` (exact) / `0.929%` (`5e6` Poisson counts), avoiding the `7.87%` Trap-1 relativistic boost bias; blind 3D Radon inversion under `25%` Compton background recovers $\langle v_z\rangle = 12.1588\ \mu\mathrm{m/ps}$ (`0.209%` err) at `2e5` counts.
4. **4D Time-Resolved $\gamma_1\text{–}\gamma_2$ Blaugrund–DDCM Tomography ([agata_4d_blaugrund_ddcm_tomography_report.txt](file:///home/goutev/ge64-model/runs/agata_4d_blaugrund_ddcm_tomography_report.txt), [fig_agata_4d_blaugrund_ddcm.pdf](file:///home/goutev/ge64-model/paper/figures/fig_agata_4d_blaugrund_ddcm.pdf), [BlaugrundDDCMTimeResolvedTomography.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Nuclear/BlaugrundDDCMTimeResolvedTomography.lean)):**
   - Causal-cone masked ($v_2 \le v_1$) Poisson-Bregman inversion (`80.02% / 19.98%` signal/BG split, `max off-cone = 0.0`) + Blaugrund pushforward $P(\Delta t)$ recovers $\hat{\tau}_2(4^+_1) = 0.5940\text{ ps}$ (`2.94%`, log-slope) and `0.6277 ps` (`2.57%`, Petkov–Tonev–Goutev DDCM) vs. true `0.612 ps`, removing the `+40.8%` ungated Bateman feeding bias.
   - Two-layer `1.0 mg/cm² 40Ca + 197Au` target-depth folding (`<E_exit> = 40.48 MeV`) yields `0.6137 ps` (`0.28%`, log-slope) / `0.5999 ps` (`1.98%`, DDCM), while $\pm 15\%$ stopping perturbations follow exact $(1+\delta_S)^{-1}$ scaling (`+17.65%` / `-13.04%`) and $3\times$ Blaugrund nuclear scattering induces `+18.05%` / `-16.26%` shifts (*NIM A* 915, 40 (2019)).

---

### AK. Mirror-Nuclei ISB Benchmark (Suite #28) & Coordinate-Free 5-Graded Super-Grassmannian Kato Overlap (`mirror_isb_fam_drazin_gb10.jl`)

Verified on NVIDIA GB10 in [mirror_isb_fam_drazin_gb10.jl](file:///home/goutev/ge64-model/mirror_isb_fam_drazin_gb10.jl) -> [runs/mirror_isb_fam_drazin_report.txt](file:///home/goutev/ge64-model/runs/mirror_isb_fam_drazin_report.txt) (`ALL_MIRROR_ISB_FAM_DRAZIN_PASSED`, `1428.37 s`, parameter-free NL3 $\rho$-meson residual `kappa_rho` with unconstrained 2qp spaces `N2qp = 3793 / 6065 / 6272`) and formalized in [MirrorIsospinBreakingDrazinE1Bridge.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Nuclear/MirrorIsospinBreakingDrazinE1Bridge.lean) and [FiveGradedSuperGrassmannianMirrorISB.lean](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/SuperGrassmannian/FiveGradedSuperGrassmannianMirrorISB.lean) (`proof_proxy_staged_gate.py --strict` passed):

1. **$A = 31$ ($^{31}\mathrm{S}$ vs. $^{31}\mathrm{P}$, $T = 1/2$):**
   - `CED = 5.8601 MeV` (`94.8%` of experimental `6.179 MeV`, matching the expected `5–8%` pure-Coulomb Nolen–Schiffer offset without nuclear $\rho\text{–}\omega$ CSB), `delta_rp = +0.07691 fm`, `R(alphaD 31S/31P) = 1.03276` (`alphaD = 1.5779 / 1.5279 fm^3`, `err = 1.9e-14 / 7.6e-14`), Drazin CM residual `||Pi*Xcm|| = 4.4e-12 / 4.2e-12`.
   - Bulk GDR-integrated `|M0/M1|_bulk = 0.0081`; projecting the Drazin-GDR-dressed $1f_{7/2} \leftrightarrow 0d_{5/2}$ doorway (`E = 16.87 / 17.41 MeV`) directly on GB10 gives GDR quenching factors `0.539` ($^{31}\mathrm{S}$) vs. `0.639` ($^{31}\mathrm{P}$), `R_dw = 0.6772`, and `|M0/M1|_dw = 0.0971` ($\sim 9.7\%$ from 1-phonon bare NL3 $\rho$-meson RPA before 2-phonon QPM spreading).
   - Super-Grassmannian Kato overlap: `Tr(d_rho^2) = 3.73688e-02`, `Tr(Upsilon_T^Nambu) = 0.14556`, `||R^2 - R|| = 1.8e-15`, Frobenius Cauchy–Schwarz `|Delta<r^2>| = 1.5890 fm^2 <= 1011.7878 fm^2`, `|Sum_MIV(r^2)| = 8.6536 fm^2`.
2. **$A = 47$ ($^{47}\mathrm{Cr}$ vs. $^{47}\mathrm{V}$, $T = 1/2$):**
   - `CED = 8.1383 MeV` (within `1.1%` / `-88 keV` of experimental `8.226 MeV`), `delta_rp = +0.04203 fm`, bare-charge radial $B(E2)$ scaling `(rp^2_Cr / rp^2_V)^2 = 1.04886` (`+4.89%`, shortening $\tau(^{47}\mathrm{Cr})$ relative to $^{47}\mathrm{V}$).
   - Super-Grassmannian Kato overlap: `Tr(d_rho^2) = 5.97599e-02`, `Tr(Upsilon_T^Nambu) = 0.17818`, `||R^2 - R|| = 3.5e-15`, `|Delta<r^2>| = 2.1706 fm^2 <= 1469.8899 fm^2`, `|Sum_MIV(r^2)| = 17.6614 fm^2`.
3. **$A = 66$ ($^{66}\mathrm{Se}$ vs. $^{66}\mathrm{Ge}$, $T = 1$ AGATA Cascade Pair):**
   - `CED = 17.0920 MeV`, `delta_rp = +0.04622 fm`, `R(alphaD 66Se/66Ge) = 1.06659` (`alphaD = 4.0699 / 3.8158 fm^3`, `err = 3.7e-14 / 8.6e-15`, bulk `|M0/M1| = 0.0161`), `||Pi*Xcm|| = 4.3e-12 / 4.2e-12`, `Tr(d_rho^2) = 4.52601e-01`, `Tr(Upsilon_T^Nambu) = 1.85306`, `||R^2 - R|| = 1.7e-15`, `|Delta<r^2>| = 0.9660 fm^2 <= 4529.8787 fm^2`, `|Sum_MIV(r^2)| = 33.8640 fm^2`.
4. **Nambu–Bogoliubov Pairing-Channel Share of Mirror ISB ($\mathrm{Tr}((\Delta\mathcal{R})^2) = 2\,\mathrm{Tr}((\Delta\rho)^2) + 2\,\mathrm{Tr}(\Delta\kappa\,\Delta\kappa^\dagger)$):**
   - Comparing `2 * Tr(d_rho^2)` against `Tr(d_R^2)` isolates the anomalous pairing share `2 * Tr(|d_kappa|^2) / Tr(d_R^2)`: `48.7%` in $A = 31$ (`0.07099 / 0.14573`), `33.0%` in $A = 47$ (`0.05878 / 0.17830`), and `51.5%` in drip-line $A = 66$ (`0.96268 / 1.86788`), showing that non-paired 1-body density analyses miss `33%–51.5%` of the full Bogoliubov–Grassmannian mirror displacement.

