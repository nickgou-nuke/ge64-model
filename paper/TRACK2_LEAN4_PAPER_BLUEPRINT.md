# Track 2 Blueprint: Formalized Noncommutative Peirce Towers, Krein/BKM Geometry, and Truthful Obstructions in Lean 4

**Target Venues:** *Computer Physics Communications* / *Interactive Theorem Proving (ITP)* / *Journal of Automated Reasoning* / *Journal of Geometry and Physics*  
**Formalization Root:** [`/home/goutev/repos/info-geometry-lean-v4.36.0`](file:///home/goutev/repos/info-geometry-lean-v4.36.0) (Lean 4 / Mathlib `v4.36.0`, permitted foundational axioms `{propext, Classical.choice, Quot.sound}`, zero `sorry`, `admit`, `native_decide`, or custom axioms).

---

## 1. Core Thesis & Architectural Spine

This standalone mathematical-physics paper presents a unified, representation-free formalization in Lean 4 linking five operator-algebraic layers—each built from minimal associative/involutive hypotheses (`[Ring A]`, `[StarRing A]`, `[NormedRing A]`, `[LieAlgebra ℝ L]`) and paired with constructive finite-matrix witnesses and explicit impossibility / scope boundaries:

1. **Recursive Peirce Partitions, 5-Graded Kantor–Tanaka Algebras, and Conditional-Expectation Martingales**
2. **Halmos Two-Projection Horizons, $\mathbb{Z}_2$ Involution Order Parameters, and Chart-Free Cayley Geodesics**
3. **$\mathrm{Cl}(1,1)$ Atoms, Chiral-Sheet Krein Isotropy vs. Krein-Self-Adjoint Slices, and Split-Octonion / Zorn Boundaries**
4. **Unnormalized Cone $\mathcal{P}_+$, Weyl Gauge, Iwasawa $KAN$, and Fréchet / Tomita–Takesaki BKM + Uhlmann Curvature**
5. **Bottom-Level Arithmetic & Spectral Certification (`INT8` $\to$ `INT32` CRT, Gershgorin/Krylov, Full-HO Invariants)**

*(Scope separation from Track 1 / Track 3 nuclear papers: this paper focuses purely on machine-checked operator geometry, mathematical physics, and numerical invariance certificates—nuclear many-body spectroscopy benchmarks live in the separate Track 1 CPC and Track 3 PRC manuscripts.)*

---

## 2. Section-by-Section Theorem Inventory & Verification Status

> **Status Legend (observed directly in `/home/goutev/repos/info-geometry-lean-v4.36.0`):**
> - **`OLEAN_OK`** = Compiled `.olean` artifact verified on disk under `.lake/build/lib/lean/`.
> - **`LOCKED_LEAN_OK`** = Passed `run_locked_lean.py` elaboration check (`.olean` build pending).
> - **`QUEUED`** = Authored, passed `proof_proxy_staged_gate.py`, and queued on `run_locked_lean.py` / active Teamwork subagent.

### Section 2 — Recursive Peirce Towers & 5-Graded Bratteli Martingales
* **Core Owner (`OLEAN_OK`):** [`RecursivePeirceTowerMartingale.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/RecursivePeirceTowerMartingale.lean)
  * `PeircePartition`, product refinement `PeircePartition.refine`, marginal recovery `refine_sum_left` / `refine_sum_right`, unital idempotent conditional expectation `pinch` (`pinch_idem`, `pinch_eq_self_iff_comm`), Bratteli tower martingale laws (`pinch_comp_of_refines_left`, `_right`), cyclic trace invariance, and 3-part $\to$ 5-grading (`grade5`, `grade5_zero_eq_pinch`, `sum_grade5_eq_self`).
* **Symmetry Selection & Spectral Peirce Escape (`OLEAN_OK`):** [`PeirceSymmetrySelectionAndEnsemble.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/PeirceSymmetrySelectionAndEnsemble.lean)
  * Pure-state obstruction (`[R, G] = 0`, `R^2 = R \implies \mathcal{M}_R = 0`) vs. mixed spectral Peirce ensemble escape (`spectralPeirce_jordan_trace_pos`), discrete Fourier Peirce idempotents (`OLEAN_OK`: [`DiscreteFourierPeirceProjectors`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/DiscreteFourierPeirceProjectors.lean) / [`PeirceSymmetrySelectionAndEnsemble.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/PeirceSymmetrySelectionAndEnsemble.lean)), and exact $E1$ selection vanishing on self-conjugate blocks.
* **Complementary Refinement & Core-Decoupling Towers (`QUEUED` / in active Team repairs):** `PeirceRefinementTowerAndFiveGrading.lean` (Kantor–Tanaka quintic $\operatorname{ad}_{H_5}^5 - 5\operatorname{ad}_{H_5}^3 + 4\operatorname{ad}_{H_5} = 0$) and `PeirceCoreDecouplingFlow.lean`.

### Section 3 — Halmos Two-Projection Geometry, $\mathbb{Z}_2$ Order Parameters, & Cayley Transport
* **Orthogonal Grassmannian & Cranking Base (`OLEAN_OK`):** [`HfbOrthogonalGrassmannian.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/HfbOrthogonalGrassmannian.lean) and [`ChiralTiltedAxisCranking.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/ChiralTiltedAxisCranking.lean) (alongside [`FiniteSpinAlgebra.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/FiniteSpinAlgebra.lean), `OLEAN_OK`).
* **Unified $\mathbb{Z}_2$ Involution Kato Order Parameter (`QUEUED`):** [`InvolutionKatoOrderParameter.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/InvolutionKatoOrderParameter.lean) (`task-4786`)
  * `katoInvolutionUpsilon` ($\Upsilon_\varphi(R) = 1 - (R - \varphi R)^2$), unbroken symmetry ($\Upsilon = 1$) vs. orthogonal horizon ($\Upsilon = 0$), conjugation specialization `conjInvolution`, and nuclear $fp + 0g_{9/2}$ parity–chirality lock.
* **Chart-Free Geodesic vs. Linear Mixing (`QUEUED`):** [`GeodesicVsLinearMixingHfb.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Physics/GeodesicVsLinearMixingHfb.lean)
  * Exact linear-mixing defect $-\alpha(1-\alpha)(1 - \Upsilon)$, Cayley/unitary idempotency preservation, $\det = 1$ parity lock, and singular Thouless overlap $\det U_r = 0 \implies \neg\mathrm{IsUnit}(U_r)$.
* **Halmos Two-Projection Trace Split & Doubled-Real Chiral Criterion (in Team closure):** `HalmosTwoProjectionBruhatHorizon.lean` ($\Phi(\Upsilon_\chi) = \mathrm{diag}((2A-I)^2) = \mathrm{diag}(I - 4B^\top B)$, central trace split $\mathrm{Tr}(R_0 - R)^2 = \mathrm{Tr}(P_0) + \mathrm{Tr}(P_2(I - \Upsilon))$).

### Section 4 — $\mathrm{Cl}(1,1)$ Atoms, Chiral Krein Isotropy, & Bott / Clock Boundaries
* **Clifford & Majorana Spine (`OLEAN_OK`):**
  * [`Cl11Fermions.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/Cl11Fermions.lean) & [`IsotropicWittLightconeCAR.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebraic/IsotropicWittLightconeCAR.lean) ($\mathrm{Cl}(1,1)$ CAR generators & Witt null planes),
  * [`MajoranaSignatureObstruction.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/MajoranaSignatureObstruction.lean) (positive inner product vs. $A^2 = -I$),
  * [`MajoranaClockReencoding.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/MajoranaClockReencoding.lean) and [`BerezinianPfaffianBott.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/BerezinianPfaffianBott.lean).
* **Chiral-Sheet Krein Isotropy vs. Peirce Slices (`QUEUED`):** [`ChiralKreinIsotropyObstruction.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/ChiralKreinIsotropyObstruction.lean) (`task-4894`)
  * Real Lorentzian $I^2 = -1$ chirality defect (`lorentzian_pseudoscalar_not_idempotent`), Weyl-basis chiral isotropy (`chiral_left_sheet_isotropic`: $\bar{\psi}_L\psi_L = 0$, cross-sheet-only pairing vs. `peirce_krein_pairing_block_diagonal`), constructive $4\times 4$ Weyl $\gamma^0$ witness, `cl11_chirality_sq`, and `clock_three_ne_majorana_sq` ($M=2$ Majorana vs. $\mathbb{Z}_3$ clock guardrail).

### Section 5 — Unnormalized Cones, Iwasawa $KAN$, BKM Fréchet, Dual-Flat & Uhlmann Curvature
* **Unnormalized Log Fréchet Calculus & Trace Hessian (`OLEAN_OK`):** [`NoncommBanachLogFrechetHessian.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Analysis/NoncommBanachLogFrechetHessian.lean) (arbitrary Banach `[NormedRing A]`: $D(\mathrm{Ring.inverse})$, $D(\log)$, Duhamel $D(\exp)$ bridge [`NoncommutativeDuhamelDerivative.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/NoncommutativeDuhamelDerivative.lean), $D(\tau\circ\log)$, $D^2(\tau\circ\log)$, plus [`BKMResolventIntegral.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Analysis/BKMResolventIntegral.lean), [`BurgBKMLogSecondDeriv.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Analysis/BurgBKMLogSecondDeriv.lean), [`BregmanAnalyticBound.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Analysis/BregmanAnalyticBound.lean)).
* **BKM Metric, Petz Hierarchy, & Metriplectic Trajectory Second Law (`OLEAN_OK`):**
  * [`KuboMoriBogoliubovMetric.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/KuboMoriBogoliubovMetric.lean), [`BKMMetricModularBridge.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/InformationGeometry/BKMMetricModularBridge.lean), [`NoncommutativeGibbsBKMHessianBridge.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/NoncommutativeGibbsBKMHessianBridge.lean), [`BKMMetriplecticTrajectorySecondLaw.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/BKMMetriplecticTrajectorySecondLaw.lean), [`BKMOnsagerMobilityBridge.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/BKMOnsagerMobilityBridge.lean), [`BKMCommutatorDikin.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/BKMCommutatorDikin.lean), [`BKMDriftMetric.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/BKMDriftMetric.lean).
  * [`GNSRepresentationAndPetzMonotoneMetrics.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/GNSRepresentationAndPetzMonotoneMetrics.lean), [`CsiszarAlphaDivergenceAndChentsovMonotonicity.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/InformationGeometry/CsiszarAlphaDivergenceAndChentsovMonotonicity.lean), [`ArakiPetzEntropyMonotonicity.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/QuantumContext/ArakiPetzEntropyMonotonicity.lean), [`PetzDataProcessingMonotonicity.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/QuantumContext/PetzDataProcessingMonotonicity.lean).
* **Dual-Flat Midpoint Curvature & Uhlmann Purification Submersion (`OLEAN_OK`):**
  * [`EguchiMetricsAndDualFlatCurvature.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/InformationGeometry/EguchiMetricsAndDualFlatCurvature.lean) (`dualManifold_leviCivita_curvature_of_flat`: $R^0(X, Y) = -[K_X, K_Y]$) & [`CoherenceJKOFlowAndEguchiBridge.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/InformationGeometry/CoherenceJKOFlowAndEguchiBridge.lean).
  * [`NoncommutativeUhlmannSLDLaxClosure.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/NCG/NoncommutativeUhlmannSLDLaxClosure.lean) & [`RieffelVanDaeleSpectralTomitaBridge.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Analysis/RieffelVanDaeleSpectralTomitaBridge.lean).
  * **New Bridge (`QUEUED`):** [`UhlmannModularCurvatureBridge.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OperatorAlgebra/UhlmannModularCurvatureBridge.lean) (`task-4920`: `bkmModularKernel` $\int_0^1 \Delta^s ds = \frac{\Delta-1}{\log \Delta}$, Petz inversion symmetry, `uhlmann_horizontal_comm_skewAdjoint`, `curvature2Form_conj_covariant`, $2\times 2$ witness).
* **5-Graded Iwasawa Nilpotency, Weyl Gauge, & `KAN` (`OLEAN_OK` + active Teamwork):**
  * [`FiveGradedIwasawaNilpotency.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/FiveGradedIwasawaNilpotency.lean), [`FiveGradedWeylTrace.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/FiveGradedWeylTrace.lean), [`IwasawaRealKAN.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/IwasawaRealKAN.lean), [`NoncommutativeWeylCartanKANPolarEquivariance.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/NoncommutativeWeylCartanKANPolarEquivariance.lean), [`Krein/State.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Krein/State.lean), [`LogDetBarrier.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/OptimalTransport/LogDetBarrier.lean).
  * **Active Teamwork ([`e3dac289`](conversation://e3dac289-ee50-41a9-a7e9-4f88ff8de0c6)):** `PeirceTowerBKMPetzContraction.lean` (Pythagorean Peirce–BKM Petz contraction, pure-state $\varepsilon^{-1} / \log(1/\varepsilon)$ resolvent-pole scaling, unnormalized $\mathcal{P}_+$ Weyl weights $+1/0$ + horizontal projection, and global $AN$ Cholesky invariance).

---

## 3. Honest Obstructions & Scope Boundaries (Dedicated Paper Section)

To uphold strict mathematical honesty for *ITP / JAR / JGP* referees:
1. **Noncommutative Zorn & Jordan Obstructions (`OLEAN_OK`):** [`H3ZornJordanTruthfulObstruction.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Algebra/H3ZornJordanTruthfulObstruction.lean), [`FiniteAmbitwistorPairing.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/FiniteAmbitwistorPairing.lean), and [`CompactZornObstructionAndKleinBridge.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Lie/CompactZornObstructionAndKleinBridge.lean) explicitly separate finite $\mathrm{Gr}(2,4)$ Plücker–Klein incidence, $2\times 2$ Zorn non-associativity, and finite Legendre slices ([`BiQuaternionKahlerLegendreFinite.lean`](file:///home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Canonical/BiQuaternionKahlerLegendreFinite.lean)) from continuum spacetime or infinite-dimensional claims.
2. **Boundary-Scope Distinctions (`O(2N)/U(N)` vs. `P_+` vs. General CPTP):**
   - General CPTP quantum data-processing monotonicity for arbitrary non-commuting channels and unbounded infinite-dimensional $D_\rho\log$ bounds remain open beyond the commuting-Peirce / finite-dimensional / normed-ball owners.
   - Information, Tomita–Takesaki modular, and Uhlmann frame-dragging curvatures are proved strictly as operator-geometric theorems; deriving dynamical 4D Einstein gravitational curvature from them remains an open theoretical frontier.

---

## 4. Target Publication Timeline
1. Clear remaining build lock checks (`task-4786`, `task-4894`, `task-4920`, updated `GeodesicVsLinearMixingHfb.lean`, and `e3dac289`'s `PeirceTowerBKMPetzContraction.lean`).
2. Run `#print axioms` audit across every Section 2–5 theorem, build target `.olean`s cleanly via `tools/infra/run_locked_lake_build.py --wait-for-build-lock`, and checkpoint via isolated `GIT_INDEX_FILE` commit.
3. Convert Section 2–3 inventory above into LaTeX (`\begin{theorem}` blocks linked to exact Lean declaration names and commit SHA).
