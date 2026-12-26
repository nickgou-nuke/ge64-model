Dear Editors of *Computer Physics Communications*,

Please find enclosed our manuscript entitled **"Formally Verified Ozaki-II CRT Tensor-Core Emulation and Spectral Peirce Metriplectic Dynamics for Nuclear Many-Body Structure"** (`InfoGeometry--Ge64`) for consideration for publication in *Computer Physics Communications*.

In ab initio valence-space nuclear structure and cranked Hartree--Fock--Bogoliubov (CHFB) calculations, standard iterative solvers rely on linear or Broyden/DIIS density mixing and fixed-reference Thouless coordinates ($Z = V_r U_r^{-1}$). These schemes routinely violate generalized density idempotency ($\mathcal{R}^2 = \mathcal{R}$), encounter coordinate singularities at Thouless-chart boundaries (Bruhat horizons, $\det U_r \to 0$) during sharp rotational band crossings, and require fragile blocking heuristics to prevent number-parity leakage in odd-mass and odd--odd nuclei.

In this paper, we present an open-source Julia solver and formally verified operator-algebraic framework that replaces flat-space mixing and local charts with intrinsic geodesic evolution on a Krein super-Grassmannian, integrated with exact shell-model (`KSHELL`) diagonalization, 4-QN Fiedler-ordered fermionic DMRG, and $P/Q/G$ v2RDM SDP lower bounds on chiral-EFT VS-IMSRG and `JUN45` `.snt` Hamiltonians. Key highlights include:

- **Chart-free, structure-preserving integration:** Exponential geodesic updates preserve generalized projector idempotency ($\|\mathcal{R}^2 - \mathcal{R}\|_F \sim 10^{-14}\text{--}10^{-13}$) across sharp rotational crossings ($^{64}\mathrm{Ge}$ up to exact $24^+$ band termination, $^{68}\mathrm{Se}$, $^{72}\mathrm{Kr}$ at $\hbar\omega = 0.60\text{ MeV}$), topologically lock odd--odd number parity on $\mathrm{O}^-(44)/\mathrm{U}(22)\times \mathrm{O}^-(44)/\mathrm{U}(22)$ ($^{64}\mathrm{Ga}$ blocked $P(3,5) = 0.6661$, whereas unconstrained $\mathrm{SO}(88)/\mathrm{U}(44)$ collapses to $P(3,5) = 0.0000$), and introduce an $\mathrm{SO}(3)$-invariant principal-axis Halmos--Kato diagnostic for both rotational crossings and 3D chirality.
- **Formal Lean 4 verification and IEEE-754 FP64 tensor-core precision:** All underlying 5-graded Kantor--Tanaka Peirce, Halmos two-projection, and `INT8 -> INT32` accumulation overflow theorems are machine-checked in Lean 4 (`InfoGeometry`, zero `sorry` or custom axioms), while doubled-real Ozaki-II CRT tensor-core kernels deliver IEEE-754 FP64 fidelity across Fourier particle-number projection sum rules ($|\sum PE - E_{\mathrm{HFB}}| \le 10^{-12}$) and horizon crossings.
- **Direct experimental relevance:** Within the same `.snt` pipeline, exact `KSHELL` diagonalization predicts $B(E3; 3_1^- \to 0_1^+) = 2267.6\,e^2\mathrm{fm}^6$ ($9.32\text{ W.u.}$, implied $\tau(3_1^-) \approx 18\text{ ps}$) for $^{64}\mathrm{Ge}$, aligning within $3.7\%$ of the $9\text{ W.u.}$ ($2187\,e^2\mathrm{fm}^6$) target estimate of the upcoming AGATA+EUCLIDES+SAURON+Plunger RDDS lifetime proposal while directly quantifying $0f_{7/2}$ core-breaking and proton--neutron pair condensation missed by axial mean-field models.

We believe this integration of differential-geometric many-body algorithms, machine-checked Lean 4 verification, and IEEE-754-faithful GPU tensor-core emulation fits squarely within the scope of *Computer Physics Communications*. All authors have approved the manuscript, and it is not under consideration elsewhere.

Sincerely,

[Authors]
[Affiliations]
