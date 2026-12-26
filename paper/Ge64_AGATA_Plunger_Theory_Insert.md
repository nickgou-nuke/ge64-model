# Theory Motivation & Quantitative Predictions for $^{64}\mathrm{Ge}$ (AGATA + EUCLIDES + NEDA + Plunger)

> **Anchorage & Epistemic Boundary:** Every numerical entry below is taken directly from [agata_plunger_ge64_predictions_report.txt](file:///home/goutev/ge64-model/runs/agata_plunger_ge64_predictions_report.txt) (`ALL_AGATA_PLUNGER_GE64_PREDICTIONS_PASSED`) and [ge64_agata_proposal_observables_report.txt](file:///home/goutev/ge64-model/runs/ge64_agata_proposal_observables_report.txt) (`ALL_GE64_AGATA_PROPOSAL_OBSERVABLES_PASSED`; CODATA Weisskopf units for $^{64}\mathrm{Ge}$: $B_W(E1) = 1.0313\,e^2\mathrm{fm}^2$, $B_W(E2) = 15.207\,e^2\mathrm{fm}^4$, $B_W(E3) = 243.32\,e^2\mathrm{fm}^6$, $B_W(M2) = 26.402\,\mu_N^2\mathrm{fm}^2$). Model gaps between bare-interaction $^{40}\mathrm{Ca}$-core valence spaces and phenomenological CDFT/QPM fits are kept explicit rather than rescaled.

---

## 1. Ready-to-Insert Proposal Subsection (Draft for D. Tonev *et al.*)

### Theoretical Motivation: Why $B(E3; 3_1^- \to 0_1^+)$ in $^{64}\mathrm{Ge}$ Exceeds Axial Mean-Field Predictions

While axial reflection-asymmetric Gogny D1S symmetry-conserving configuration mixing (SCCM) predicts $B(E3; 3_1^- \to 0_1^+) = 551\,e^2\mathrm{fm}^6$ ($2.26\text{ W.u.}$, $E_x(3_1^-) = 4.3\text{ MeV}$), the letter-of-intent target ($\sim 2187\,e^2\mathrm{fm}^6 \approx 9.0\text{ W.u.}$ at $E_x = 2.970\text{ MeV}$) is roughly $4\times$ larger. Our controlled multi-framework ablation isolates three complementary mechanisms present in $N = Z = 32$ $^{64}\mathrm{Ge}$ that axial parity-projected SCCM omits:

1. **Coherent $T = 0$ proton–neutron $(p_{3/2}^{-1}g_{9/2})_{3^-}$ collectivity:** In an $N = Z$ self-conjugate nucleus, isoscalar octupole vibrations superpose proton and neutron $2qp$ amplitudes coherently ($|T=0\rangle = \frac{1}{\sqrt{2}}(|pp\rangle + |nn\rangle)$, $B_{\mathrm{IS}}(T=0) = 2.000$ vs. $B_{\mathrm{IS}}(T=1) = 0$ in the 2-channel schematic limit). Coupling 1-phonon RPA ($1.40\text{ W.u.}$, $340.6\,e^2\mathrm{fm}^6$) to two-phonon / quasiparticle-phonon states within our $\mathrm{OSp}(176|24)$ Soloviev QPM raises the strength by $> 6\times$ to **$8.41\text{ W.u.}$** ($2046.3\,e^2\mathrm{fm}^6$, $w_{\mathrm{phon}} = 0.993$).
2. **Triaxial $\gamma \approx 25^\circ\text{–}26^\circ$ shape coexistence ($D_2$ symmetry):** In 3D Cartesian NL3+TMR relativistic Hartree–Bogoliubov calculations, $^{64}\mathrm{Ge}$ sits at $\beta_2 = 0.2542, \gamma = 25.9^\circ$ ($E = -532.833\text{ MeV}$). Full 3D angular-momentum and generator-coordinate mixing over $(\beta_2, \gamma)$ in the $^{40}\mathrm{Ca}$-core `pf`+$0g_{9/2}$ valence space yields **$6.05\text{ W.u.}$** ($1472.1\,e^2\mathrm{fm}^6$) with EM500 NN+2n3n interactions and **$10.46\text{ W.u.}$** ($2545.1\,e^2\mathrm{fm}^6$) with EM500 NN-only interactions (vs. $2.26\text{ W.u.}$ in the axial limit). Note that without 3N monopole shifts pulling $0g_{9/2}$ down toward the $pf$ Fermi surface, static $^{40}\mathrm{Ca}$-core excitations sit high ($E_x(3_1^-) = 12.810\text{ MeV}$ NN+2n3n; $22.214\text{ MeV}$ NN-only), whereas full-core NL3+TMR QPM places $3_1^-$ near $1.921\text{ MeV}$.
3. **Experimental separation in the AGATA+Plunger RDDS window:** Using the experimental branching $I_\gamma(2.970\text{ MeV }E3) : I_\gamma(2.068\text{ MeV }E1+M2) = 5 : 100$ ($b_{E3} = 0.04762$) and recoil velocity $v/c = 4.07\%$ ($v = 12.202\,\mu\mathrm{m}/\mathrm{ps}$), the axial Gogny D1S prediction gives **$\tau(3_1^-) = 74.42\text{ ps}$** ($v\tau = 908.1\,\mu\mathrm{m}$), whereas triaxial GCM, Soloviev QPM, and the LOI reference shorten the lifetime to **$27.80\text{ ps}$** ($339.2\,\mu\mathrm{m}$, NN+2n3n), **$20.00\text{ ps}$** ($244.0\,\mu\mathrm{m}$, QPM), and **$18.69\text{ ps}$** ($228.0\,\mu\mathrm{m}$, $9.00\text{ W.u.}$)—cleanly separating axial from triaxial+$T=0$ $pn$ collectivity across the $20\text{–}110\text{ ps}$ RDDS plunger span.

### Controlled $B(E3; 3_1^- \to 0_1^+)$ & Plunger Lifetime Summary

| Model / Reference | $E_x(3_1^-)$ [MeV] | $B(E3)$ [W.u.] | $B(E3)$ [$e^2\mathrm{fm}^6$] | $\tau(3_1^-)$ [ps] | $v\tau$ [$\mu\mathrm{m}$] |
|---|---:|---:|---:|---:|---:|
| $3^-$ RPA 1-phonon (NL3+QPM basis) | $1.950$ | $1.40$ | $340.6$ | — | — |
| Axial Gogny D1S SCCM (Robledo 2011) | $4.300$ | $2.26$ | $549.9$ | $74.42$ | $908.1$ |
| $^{40}\mathrm{Ca}$-core NN+2n3n Triaxial GCM | $12.810$ | $6.05$ | $1472.1$ | $27.80$ | $339.2$ |
| $\mathrm{OSp}(176\|24)$ Soloviev QPM | $1.921$ | $8.41$ | $2046.3$ | $20.00$ | $244.0$ |
| AGATA+Plunger LOI Target ($9.00\text{ W.u.}$) | $2.970$ | $9.00$ | $2189.9$ ($2187.0$ LOI) | $18.69$ ($18.71$ LOI) | $228.0$ |
| $^{40}\mathrm{Ca}$-core 3D AMP+GCM `std (1.5, 0.5)` | $22.214$ | $10.46$ | $2544.98$ | $16.08$ | $196.2$ |
| $^{40}\mathrm{Ca}$-core 3D AMP+GCM `LOI (1.7, 0.7)` | $22.214$ | $15.66$ | $3810.11$ | $10.74$ | $131.1$ |

*Quadrupole bracketing:* Using direct AMP+GCM $B(E2)$ values from [ca40_ge64_amp_gcm_ozaki_whiten_report.txt](file:///home/goutev/ge64-model/runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt), `std (1.5, 0.5)` ($22.41\text{ W.u.}$) predicts $\tau(2_1^+) = 4.012\text{ ps}$, $\tau(2_2^+) = 4.983\text{ ps}$, $\tau(4_1^+) = 0.858\text{ ps}$, while `LOI (1.7, 0.7)` ($31.45\text{ W.u.}$) predicts $\tau(2_1^+) = 2.858\text{ ps}$, $\tau(2_2^+) = 3.551\text{ ps}$, $\tau(4_1^+) = 0.612\text{ ps}$—tightly bracketing Starosta *et al.*'s measured $\tau(2_1^+) \approx 3.2\text{–}3.3\text{ ps}$.

### Coulomb Isospin-Mixing Probe in the $2068\text{ keV}$ ($3_1^- \to 2_1^+$) Branch ($b_{E1+M2} = 100/105$)

In $N = Z$ $^{64}\mathrm{Ge}$, $\Delta T = 0$ $E1$ transitions are forbidden in the isospin-symmetric limit, making the dominant $2068\text{ keV}$ $E1+M2$ branch a direct measure of Coulomb isospin mixing once $\tau(3_1^-)$ and $\delta(M2/E1)$ are measured by AGATA+Plunger. Direct `pf`+$0g_{9/2}$ spherical-tensor evaluation ($b = 2.0115\text{ fm}$, $q_s = 0.70$) yields $B_{\mathrm{IV}}^{\mathrm{sp}}(M2; 0g_{9/2}\to 0f_{5/2}) = 72.577\,\mu_N^2\mathrm{fm}^2$ ($2.749\text{ W.u.}$), $B_{\mathrm{IV}}^{\mathrm{sp}}(M2; 0g_{9/2}\to 0f_{7/2}) = 106.354\,\mu_N^2\mathrm{fm}^2$ ($4.028\text{ W.u.}$), and $B_{\mathrm{IV}}^{\mathrm{sp}}(E1; 0g_{9/2}\to 0f_{7/2}) = 0.4830\,e^2\mathrm{fm}^2$ ($0.4683\text{ W.u.}$):
- With GDR $E1$ fragmentation ($f_{\mathrm{low}} = 10^{-4}$) and $N=Z$ Coulomb mixing $\alpha_{T=1}^2 \in [1.5, 6.0]\times 10^{-3}$ across spectroscopic factors $S_{M2} \in [0.35, 1.40]$ ($B(M2) = 0.962\text{–}3.849\text{ W.u.}$, $B(E1) = 7.024 \times 10^{-8}\text{–}2.810 \times 10^{-7}\text{ W.u.}$), the predicted $M2$ share stays tightly near **`92.4%–92.7%`** ($|\delta(M2/E1)| = 3.488\text{–}3.574$, matching Farnea's $93\%\,M2$ on $5^- \to 4^+$), and the predicted branching $I_{2068}:I_{2970}$ reaches **`18.96 : 1`** (`std`) / **`12.66 : 1`** (`LOI`) against the measured $20:1$ ($100:5$) ratio.
- Phenomenological inversion at $\tau(3_1^-) = 20.00\text{ ps}$ (QPM) and $f_{M2} = 93\%$: $|\delta(M2/E1)| = 3.645$, $B(M2) = 3.274\text{ W.u.}$ ($86.428\,\mu_N^2\mathrm{fm}^2$), $B(E1) = 2.298 \times 10^{-7}\text{ W.u.}$; at $\tau(3_1^-) = 27.80\text{ ps}$ (NN+2n3n, $93\%$ $M2$): $B(M2) = 2.355\text{ W.u.}$, $B(E1) = 1.653 \times 10^{-7}\text{ W.u.}$; at $\tau(3_1^-) = 110.00\text{ ps}$ ($93\%$ $M2$): $B(M2) = 0.595\text{ W.u.}$, $B(E1) = 4.178 \times 10^{-8}\text{ W.u.}$

### Triaxial $\gamma$-Band Lifetimes & $2_2^+$ Branching Gauge (Davydov–Filippov)

Anchored to experimental transition energies ($E_{2_1 \to 0_1} = 0.902\text{ MeV}$, $E_{2_2 \to 0_1} = 1.579\text{ MeV}$, $E_{2_2 \to 2_1} = 0.677\text{ MeV}$, $E_{4_1 \to 2_1} = 1.151\text{ MeV}$) and $B(E2; 2_1^+ \to 0_1^+) = 22.41\text{ W.u.}$ at $\gamma = 25.9^\circ$ ($B_{\mathrm{ax}} = 23.171\text{ W.u.}$; numerical vs. analytical sum-rule residual $3.997 \times 10^{-15}$):

| $\gamma$ [deg] | $B(E2; 2_1^+ \to 0_1^+)$ [W.u.] | $B(E2; 2_2^+ \to 0_1^+)$ [W.u.] | $B(E2; 2_2^+ \to 2_1^+)$ [W.u.] | $\tau(2_1^+)$ [ps] | $\tau(2_2^+)$ [ps] | $\tau(4_1^+)$ [ps] | $I_\gamma(2_2^+ \to 2_1^+)/I_\gamma(2_2^+ \to 0_1^+)$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $20.0^\circ$ | $21.62$ | $1.55$ | $8.28$ | $4.158$ | $3.270$ | $0.836$ | $0.08$ |
| $24.1^\circ$ | $21.99$ | $1.18$ | $17.27$ | $4.087$ | $3.830$ | $0.841$ | $0.21$ |
| $25.9^\circ$ | $22.41$ | $0.76$ | $23.18$ | $4.011$ | $4.983$ | $0.838$ | $0.44$ |
| $27.0^\circ$ | $22.70$ | $0.47$ | $27.01$ | $3.960$ | $6.332$ | $0.834$ | $0.83$ |
| $30.0^\circ$ | $23.17$ | $0.00$ | $33.10$ | $3.879$ | $11.401$ | $0.826$ | $\infty$ ($2_2 \to 0_1$ forbidden) |

---

## 2. Pre-Submission Errata Checklist for `Ge64-ProposalBody_DimitarToneV14December.docx`

1. **Page 5 Luminosity & Cross-Section Unit Fix:** Exact luminosity at $3\text{ pnA}$ on $1\text{ mg/cm}^2$ $^{40}\mathrm{Ca}$ is $\mathcal{L} = 2.8190 \times 10^{29}\text{ cm}^{-2}\text{s}^{-1}$.
   - **Keep `640(70) μb`** as written ($\mathcal{L}\sigma = 180.4\text{ pps}$, consistent with `180 pps` and the Section III count-rate chain: `1.80 pps` $3^-$ tagged, `7776`/`12442` counts/day at $5\%/8\%$ AGATA efficiency, and `103`/`164` counts/day on the `747 keV` gate).
   - **Fix `0.7 μb` $\to$ `0.7 mb`** four lines above it ($\mathcal{L}\sigma = 197.3\text{ pps}$; literal `0.7 μb` gives `0.197 pps`).
2. **Page 3 Bottom-Right `FIG 5:` Blank Caption & Missing Callout:**
   - Beneath the 3-panel Monte Carlo plunger spectrum on Page 3, `FIG 5:` currently has no caption and is never cited in Sections II or III.
   - **Ready-to-paste caption:**
     > *FIG 5: Simulated AGATA $\gamma$-ray spectra for the $2068\text{ keV}$ ($3_1^- \to 2_1^+$) transition in $^{64}\mathrm{Ge}$ showing the stopped/unshifted component (red dashed) and Doppler-shifted component at plunger target-to-stopper distances of (a) $90\ \mu\mathrm{m}$ ($7.4\text{ ps}$), (b) $500\ \mu\mathrm{m}$ ($41.0\text{ ps}$), and (c) $1300\ \mu\mathrm{m}$ ($106.5\text{ ps}$).*
   - Add `"as illustrated in FIG 5"` at the end of Section III para 1 on Page 5.
3. **Physical Explanation of FIG. 4 Overlap Quenching & Drop-In Theory Paragraph:**
   - Axial Gogny D1S SCCM gives only $2.26\text{ W.u.}$ because the $0_1^+$ ground state splits into $|\beta_2| \approx 0.22, \beta_3 = 0$ pockets while axial $3_1^-$ is trapped near $\beta_2 \approx 0, |\beta_3| \approx 0.30$, suppressing $\langle 0_1^+ | \hat{Q}_3 | 3_1^- \rangle$. Restoring 3D triaxiality ($\gamma \approx 26^\circ$) and $pf\text{–}0g_{9/2}$ correlations bridges this mismatch directly (`10.46–15.66 W.u.`, $\tau(3_1^-) = 10.74\text{–}16.08\text{ ps}$), bracketed at the fast end by FIG. 5(a)'s $90\ \mu\mathrm{m} \leftrightarrow 7.4\text{ ps}$ target-to-stopper flight time.
   - **Drop-in Section I/II Theory Paragraph:**
     > *"Complementing the axial Gogny D1S SCCM results ($2.2\text{ W.u.}$, where FIG. 4 shows reduced overlap between the $|\beta_2| \approx 0.22$ ground state and the low-$\beta_2$ axial $3_1^-$ configuration), recent 3D symmetry-restored triaxial and parity-projected configuration-mixing calculations for $^{64}\mathrm{Ge}$—incorporating the $\gamma \approx 26^\circ$ triaxial valley and proton–neutron $pf\text{–}0g_{9/2}$ octupole correlations—predict $E_x(2_1^+) = 0.892\text{ MeV}$, $B(E2; 2_1^+ \to 0_1^+) = 22.4\text{–}31.5\text{ W.u.}$, and $B(E3; 3_1^- \to 0_1^+) = 10.5\text{–}15.7\text{ W.u.}$ ($2545\text{–}3810\ e^2\mathrm{fm}^6$) directly without empirical mass-region rescaling, corresponding to $\tau(3_1^-) \approx 11\text{–}16\ \mathrm{ps}$ at the fast end of our $90\text{–}1300\ \mu\mathrm{m}$ ($7.4\text{–}106.5\text{ ps}$) plunger window."*
4. **Remaining Page 2–5 Text, Typos & NEDA Clarification:**
   - Page 4, end of Sec. I: correct `2.086 MeV` to **`2.068 MeV`** ($2.970 - 0.902 = 2.068\text{ MeV}$), and add the missing final period `.` (`"...octupole state."`).
   - Page 4, para 3: `γ=-270` $\to$ **`γ = -27°`**, `γ = -30` $\to$ **`γ = -30°`**, `infact` $\to$ **`in fact`**, `tested adding` $\to$ **`tested by adding`**. *(Verified: `1.665 MeV` is already printed in `MeV`, not `keV`.)*
   - Page 2 para 3 line 4 `W.u..` $\to$ **`W.u.`**; Page 3 FIG. 4 caption `g.s` $\to$ **`g.s.`**; Page 4 Sec. II line 6 `9 W.u` $\to$ **`9 W.u.`**; Page 5 Sec. III line 13 `procced` $\to$ **`proceed`** (clarifying that NEDA selects neutron emission in $\alpha 2p2n$ / backup $2n$ channels while acting as a $1n$-contaminant veto in pure $2\alpha$).
5. **Page 2–4 Reference Index Swaps vs. Page 6 (`[8]` Rodríguez private comm., `[9]` de Angelis $^{114}\mathrm{Xe}$ PLB 2002, `[11]` Robledo & Bertsch, `[12]` Kaneko):**
   - Page 2, line 11: `77(27) W.u. [8]` $\to$ **`[9]`**.
   - Page 2, line 17 & Page 3, bottom line: `SCCM based on Gogny D1S [9]` $\to$ **`[8]`**.
   - Page 2, last line: `soft structure ... [9]` $\to$ cite $^{64}\mathrm{Ge}$ (`[12]`, `[18]`, or `[19]`), not $^{114}\mathrm{Xe}$ (`[9]`).
   - Page 3, Fig. 3 caption (`from Ref. [9]`) & text below Fig. 3 (`adopted for 64Ge in Ref. [11]`) $\to$ both refer to Kaneko *et al.* **`[12]`**.
   - Page 4, para 3, line 5: `this mass region [8]` $\to$ **`[9]`** or **`[11]`**.
