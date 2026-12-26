# Complementary Theory-Support Note for the AGATA@LNL $^{64}\mathrm{Ge}$ Letter of Intent

**Reference Proposal:** F.F. Zeng, G. de Angelis, T.R. Rodríguez, D. Tonev *et al.*, *"Coherent contributions of protons and neutrons to octupole collectivity: lifetime measurement of the $3^-$ octupole state in $^{64}\mathrm{Ge}$"*, AGATA@LNL LOI (June 20, 2026) — [Ge64-LOI-AGATA-ZD (4).pdf](file:///home/goutev/Downloads/collection_for_formalization/Ge64-LOI-AGATA-ZD%20(4).pdf)  
**Supporting Pipeline Script & Outputs:** [ge64_agata_loi_support.jl](file:///home/goutev/ge64-model/ge64_agata_loi_support.jl), [task-3496.log](file:///home/goutev/.gemini/antigravity-cli/brain/4ff50e7f-8a24-4798-84e4-80c51f3f7608/.system_generated/tasks/task-3496.log), [task-3511.log](file:///home/goutev/.gemini/antigravity-cli/brain/4ff50e7f-8a24-4798-84e4-80c51f3f7608/.system_generated/tasks/task-3511.log), [unified_framework_report.md](file:///home/goutev/ge64-model/runs/unified_framework_report.md)

---

## Executive Summary

The June 2026 AGATA + EUCLIDES + SAURON + Plunger proposal identifies a central open problem in $N = Z$ octupole collectivity: axial Gogny D1S symmetry-conserving configuration mixing (SCCM) puts $E_x(3_1^-) = 4.3\text{ MeV}$ (vs. $2.970\text{ MeV}$ exp.) and $B(E3; 3_1^- \to 0_1^+) = 551\ e^2\text{fm}^6$ ($\approx 2.26\text{ W.u.}$), leaving any $\sim 4\times$ enhancement toward $9\text{ W.u.}$ ($2187\ e^2\text{fm}^6$) as *"presently unexplained by nuclear theories"*.

Our multi-tier $^{64}\mathrm{Ge}$ calculation pipeline—combining large-scale shell-model diagonalization (`KSHELL`), 4-quantum-number $(Z, N, M_2, P)$ fermionic DMRG ($\chi = 384$), coupled $\mathrm{SO}(2N)/\mathrm{U}(N)$ Grassmannian HFB + $\mathbb{Z}_{16}\times\mathbb{Z}_{16}$ particle-number projection (with $N=44$ $^{56}\mathrm{Ni}$ core and $N=60$ $^{40}\mathrm{Ca}$-core VS-IMSRG chiral EFT), and a parity-coupled VMI+Coriolis collective model—quantitatively illuminates the two missing ingredients in axial SCCM:

1. **Coherent $N=Z$ proton–neutron octupole & $pn$-pair correlation:** 4-QN DMRG shows a **`5.73×`** jump in cross-shell $p\text{--}n$ mutual information $I_{ij}(fp \leftrightarrow 0g_{9/2})$ from $0_1^+$ to $3_1^-$ and a **pure constructive $M_p M_n > 0$ interference factor of `2.000×`** (`1.983×` for $e_{\text{eff}} = (1.7, 0.7)$) over an incoherent sum $(e_p M_p)^2 + (e_n M_n)^2$, while coupled $\mathrm{SO}(88)/\mathrm{U}(44)$ HFB directly condenses into a `100.00%` $Z'=N'$ proton–neutron pair state in the negative-parity $0g_{9/2}^1$ band.
2. **Triaxiality and $0f_{7/2}$ core polarization:** `KSHELL` and full harmonic-oscillator $r^2 Y_{2\mu}$ HFB confirm strong triaxial softness ($\gamma_{\text{full}} = 19.72^\circ$, $Q(2_1^+) = -24.81\ e\text{ fm}^2$, $Q(2_2^+) = +23.84\ e\text{ fm}^2$), while opening the $^{40}\mathrm{Ca}$ core ($\mathrm{SO}(120)/\mathrm{U}(60)$) induces **`1.5375` $0f_{7/2}$ core-breaking holes** and a $5.67\times$ jump in full-HO $Q_{\text{tot}}$ relative to the intra-subshell estimate.

---

## 1. Primary Target: $B(E3; 3_1^- \to 0_1^+)$, $\tau(3_1^-)$, and Plunger Flight Lengths

Evaluated at the LOI reaction kinematics ($E_\gamma(E3) = 2.970\text{ MeV}$, branching ratio $5 : 100$ giving $b(E3) = 4.7619\%$, recoil velocity $\beta = 0.0407 \Rightarrow v = 12.2016\ \mu\text{m/ps}$, and $1\text{ W.u.}(E3, A=64) = 243.3024\ e^2\text{fm}^6$):

| Model / Scenario | $B(E3)$ ($e^2\text{fm}^6$) | $B(E3)$ (W.u.) | $T(E3)$ ($\text{s}^{-1}$) | $\tau(3_1^-)$ (ps) | Mean flight $v\tau$ ($\mu\text{m}$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Gogny D1S axial SCCM (LOI Ref. [10]) | `551.0` | `2.26` | `6.411e+08` | `74.28` | `906.3` |
| LOI rescaled $\times 4$ upper limit | `2187.0` | `8.99` | `2.545e+09` | `18.71` | `228.3` |
| **`KSHELL` ($^{56}\mathrm{Ni}$ core, JUN45 $e_{\text{eff}} = 1.7/0.7$)** | **`2267.6`** | **`9.32`** | **`2.638e+09`** | **`18.05`** | **`220.2`** |
| Core-polarized benchmark ($15\text{ W.u.}$, $0f_{7/2}$ unlocked) | `3649.5` | `15.00` | `4.246e+09` | `11.21` | `136.8` |
| Collective VMI + $K^\pi = 0^-/1^-$ Coriolis | `5304.0` | `21.80` | `6.171e+09` | `7.72` | `94.1` |

**Experimental Implications for Plunger Distances:**
- Our $^{56}\mathrm{Ni}$-core `KSHELL` result (`2267.6 e²fm⁶ = 9.32 W.u.`, $E_x(3_1^-) = 2608\text{ keV}$) lands within **3.7%** of the LOI's heuristic $\times 4$ upper-limit estimate (`2187 e²fm⁶`), placing $\tau(3_1^-)$ right at **`18.05 ps`** ($v\tau \approx 220\ \mu\text{m}$).
- However, because the $^{56}\mathrm{Ni}$-core valence space freezes cross-shell $\Delta l = 1$ ($0f_{7/2} \leftrightarrow 0g_{9/2}$) and $1d_{5/2} \leftrightarrow 0f_{7/2}$ core-polarization channels, any coherent core-breaking enhancement toward $15\text{–}22\text{ W.u.}$ pulls the lifetime down to **`7.7–11.2 ps`** ($v\tau \approx 94\text{–}137\ \mu\text{m}$). Including tight short target-to-degrader distances around **$50\text{–}150\ \mu\text{m}$** (in addition to long distances covering $20\text{–}110\text{ ps}$) prevents blind spots if the coherent $pn$ boost exceeds `9 W.u.`.

---

## 2. Secondary Target: Positive-Parity $E2$ Lifetimes, Isospin-Suppressed $M1$, & Triaxiality

Parsed directly from [kshell_transit_output.txt](file:///home/goutev/ge64-model/kshell_transit_output.txt) ($e_p = 1.5, e_n = 0.5$, $1\text{ W.u.}(E2, A=64) = 15.2064\ e^2\text{fm}^4$), evaluating $\tau$ at both `KSHELL` transition energies and experimental energies ($2_1^+ = 0.902$, $2_2^+ = 1.579$, $4_1^+ = 2.053\text{ MeV}$):

| Transition | $E_\gamma^{\text{KSH}}$ (MeV) | $E_\gamma^{\text{Exp}}$ (MeV) | $B(E2\downarrow)$ ($e^2\text{fm}^4$) | $B(E2\downarrow)$ (W.u.) | $\tau_{\text{KSH}}$ (ps) | $\tau_{\text{Exp}}$ (ps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $2_1^+ \to 0_1^+$ | `0.791` | `0.902` | `225.755` | `14.85` | `11.68` | **`6.07`** |
| $2_2^+ \to 0_1^+$ | `1.176` | `1.579` | `14.619` | `0.96` | — | — |
| $2_2^+ \to 2_1^+$ ($E2+M1$) | `0.385` | `0.677` | `141.554` | `9.31` | `23.95` *(tot $2_2^+$)* | **`4.99`** *(tot $2_2^+$)* |
| $4_1^+ \to 2_1^+$ | `1.251` | `1.151` | `296.385` | `19.49` | `0.90` | **`1.36`** |

Key triaxial and isospin observables from `KSHELL` and Grassmannian HFB ([unified_framework_report.md](file:///home/goutev/ge64-model/runs/unified_framework_report.md)):
- **Spectroscopic Quadrupole Moments (`KSHELL`):** $Q(2_1^+) = \mathbf{-24.81\ e\text{ fm}^2}$, $Q(2_2^+) = \mathbf{+23.84\ e\text{ fm}^2}$, $Q(4_1^+) = -13.87\ e\text{ fm}^2$ — equal-and-opposite $2_1^+/2_2^+$ signs together with strong $2_2^+ \to 2_1^+$ (`9.31 W.u.`) and weak $2_2^+ \to 0_1^+$ (`0.96 W.u.`) rates are the classic Davydov–Filippov triaxial signature.
- **Isospin Selection Rule on $2_2^+ \to 2_1^+$:** `KSHELL` gives $B(M1; 2_2^+ \to 2_1^+) = \mathbf{7.530 \times 10^{-6}\ \mu_N^2}$, leaving the $677\text{ keV}$ $2_2^+ \to 2_1^+$ branch essentially pure $E2$ ($\Delta T = 0$ $M1$ is strongly quenched in $N=Z$ $^{64}\mathrm{Ge}$), directly testable via AGATA angular-distribution / polarization analysis.
- **Full-HO $r^2 Y_{2\mu}$ HFB Triaxiality (`56Ni` core):** $Q_{\text{full}} = \mathbf{24.7457}$, $\gamma_{\text{full}} = \mathbf{19.72^\circ}$ ($Q_{\text{intra}} = 10.4434$, $\gamma_{\text{intra}} = 32.85^\circ$), confirming genuine triaxiality missed by axial $(\beta_2, \beta_3)$ SCCM.

---

## 3. Microscopic Anatomy of Coherent Proton–Neutron Octupole Collectivity

Three independent calculations inside our pipeline isolate why proton and neutron octupole modes interfere coherently in $N = Z$ $^{64}\mathrm{Ge}$:

1. **4-QN Fermionic DMRG ($\chi = 384$) Orbital Entanglement & $M_p/M_n$ Interference:**
   - **$0_1^+$ ($E = -30.05608\text{ MeV}$, $\sum s_i = 13.3811$, $\langle n(0g_{9/2}) \rangle = 0.4108$):** Dominated by time-reversed $(m, -m)$ Kramers pairing ($\sum_{\text{Kramers}} I_{ij} = 1.6501$), with small cross-shell $p\text{--}n$ $fp \leftrightarrow 0g_{9/2}$ mutual information ($\sum I_{pn:\,fp\leftrightarrow g9} = 0.0488$, peak `0.00118`).
   - **$3_1^-$ ($E = -25.68643\text{ MeV}$, $\sum s_i = 14.9890$, $\langle n(0g_{9/2}) \rangle = 1.1981$):** Kramers pairing collapses by `3.41×` ($\sum_{\text{Kramers}} I_{ij} = 0.4844$), while cross-shell $p\text{--}n$ octupole entanglement surges by **`5.73×`** ($\sum I_{pn:\,fp\leftrightarrow g9} = \mathbf{0.2793}$), led by a **`23.3×`** jump in the single $n(0f_{5/2}, m=-\tfrac{3}{2}) \leftrightarrow p(0g_{9/2}, m=+\tfrac{5}{2})$ link (`I = 0.02751`).
   - **Direct Constructive $M_p M_n > 0$ Doubling ([task-3511.log](file:///home/goutev/.gemini/antigravity-cli/brain/4ff50e7f-8a24-4798-84e4-80c51f3f7608/.system_generated/tasks/task-3511.log)):** Evaluating the proton and neutron $E3$ transition operators separately between the exact cached 4-QN DMRG states $|\psi_{3_1^-}\rangle$ and $|\psi_{0_1^+}\rangle$ yields same-sign amplitudes (unit-$R^3$ angular MPO normalization, 36 terms each):
     $$M_p = +0.037019, \qquad M_n = +0.108136 \qquad (M_p M_n = +0.004003 > 0).$$
     For $e_{\text{eff}} = (1.5, 0.5)$, the proton and neutron weighted terms are nearly matched ($e_p M_p \approx 0.0555$, $e_n M_n \approx 0.0541$), so coherent interference **$2 e_p e_n M_p M_n = 0.006005$** produces an exact **`2.000×` enhancement** over the incoherent sum (`1.983×` for $e_{\text{eff}} = (1.7, 0.7)$).
2. **Spontaneous Pure $Z'=N'$ $pn$-Pair Condensation in Negative-Parity $^{64}\mathrm{Ge}$:**
   - Coupled $\mathrm{SO}(88)/\mathrm{U}(44)$ HFB in the aligned negative-parity $0g_{9/2}^1$ band ($\hbar\omega = 0.20\text{ MeV}$, $\|\Delta\|_F = 2.8389\text{ MeV}$) exhibits **`100.00%` weight along the $Z'=N'$ diagonal** under $\mathbb{Z}_{16}\times\mathbb{Z}_{16}$ Onishi PNP ($|\sum P E - E_{\text{HFB}}| = 9.24\times 10^{-14}$)—a $T = 0$ / $Z'=N'$ pairing channel excluded by factorized ($pp + nn$) Gogny HFB.
3. **$^{40}\mathrm{Ca}$-Core $0f_{7/2}$ Core Breaking ($\mathrm{SO}(120)/\mathrm{U}(60)$):**
   - Opening the $Z, N = 28$ closure with VS-IMSRG EM500 N3LO produces **`1.5375` $0f_{7/2}$ holes** ($h_p = 0.7569, h_n = 0.7806$), strong grade-$\pm 1$ Peirce cross-shell density coherence ($\|P_{0f_{7/2}}\rho P_{fp}\|_F = 1.0992$), and a $5.67\times$ jump in $Q_{\text{full}}$ (`5.3240 → 30.1729`), directly motivating why $^{56}\mathrm{Ni}$-core $B(E3)$ values require core-polarization renormalization.

---

## 4. Technical Errata Checklist for [Ge64-LOI-AGATA-ZD (4).pdf](file:///home/goutev/Downloads/collection_for_formalization/Ge64-LOI-AGATA-ZD%20(4).pdf)

Five concrete corrections recommended before PAC submission:
1. **Cu degrader thickness contradiction (p. 6):** Prose states **`5 mg/cm²`**, whereas the bulleted summary states **`1.2 mg/cm²`**.
2. **Transposed $\gamma$ energy (p. 5 vs. pp. 3, 6):** Written **`2.086 MeV`** three times on p. 5; exact $3_1^- \to 2_1^+$ energy ($2970 - 902\text{ keV}$) is **`2.068 MeV`** (`2068 keV`).
3. **Unit & symbol slips:** p. 5 `1.665 keV` $\to$ **`1.665 MeV`** (`1665 keV`); p. 4 `γ = -270`, `γ = -30` $\to$ **`γ = -27°`**, **`γ = -30°`**; p. 5 `640±70  b` $\to$ **`640±70 μb`**.
4. **Selectivity & gate-from-above statistics (p. 6):** Rate uses `20%` *single*-$\alpha$ EUCLIDES efficiency (which admits $1\alpha 2p$ $^{66}\mathrm{Ge}$ and $1\alpha pn$ $^{66}\mathrm{As}$ contaminants vs. $2\alpha$ coincidence), and `75 counts/day` on the $0.747\text{ MeV}$ gate splits to $\sim 35\text{ counts/peak/distance}$.
5. **Minor editorial fixes:** p. 4 `Ref. [12]` $\to$ `Ref. [6]` for $\chi_{03} = 0.275\text{ MeV}$; p. 1 comma after `C. Lakenbrink`; p. 4 `⊗expectation`; p. 6 `backwardsand`, `pronunced`, truncated `with the gate from above which.`; Refs. [11]/[13] (`A. Petrovici`, `et al.`).
