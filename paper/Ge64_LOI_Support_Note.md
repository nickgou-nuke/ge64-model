# Computational Support Note for the AGATA + Plunger + EUCLIDES + SAURON $^{64}\mathrm{Ge}$ $3^-_1$ Lifetime LOI

**Target Proposal:** *Coherent contributions of protons and neutrons to octupole collectivity: lifetime measurement of the $3^-$ octupole state in $^{64}\mathrm{Ge}$* (INFN-LNL LOI, June 20, 2026)
**Supporting Pipeline:** `/home/goutev/ge64-model/` (`ge64_loi_octupole_support.jl`, `unified_nuclear_framework.jl`)
**Reference Outputs:** `runs/64Ge/ge64_loi_support_output.txt`, `runs/unified_framework_report.md`

---

## 1. Ground-State Triaxiality, $0f_{7/2}$ Core Breaking & $pn$-Pair Condensation

The LOI emphasizes that axial Gogny D1S SCCM calculations place the $3^-_1$ state at $4.3\text{ MeV}$ with $B(E3) = 551\,e^2\text{fm}^6$ ($2.2\text{ W.u.}$), while showing prolate–oblate competition indicative of triaxiality. Our full-HO ($r^2 Y_{2\mu}$) Grassmannian HFB + continuous-phase $Z_{16}\times Z_{16}$ Onishi PNP pipeline on $^{64}\mathrm{Ge}$ quantifies both missing degrees of freedom directly:

- **Valence $^{56}\mathrm{Ni}$-core ($fp + 0g_{9/2}$, $N=44$) static g.s.:**
  - $E_{\mathrm{HFB}} = E_{\mathrm{PNP}} = -26.81982\text{ MeV}$ ($|\sum P E - E_{\mathrm{HFB}}| = 2.13\times 10^{-14}$),
  - Triaxial full-HO quadrupole invariants: $Q_{\text{full}} = 24.7457$, $\gamma_{\text{full}} = 19.72^\circ$ (vs. intra-subshell $Q_{\text{intra}} = 10.4434$, $\gamma_{\text{intra}} = 32.85^\circ$), confirming strong triaxial softness driven by inter-subshell $1p_{3/2,1/2} \leftrightarrow 0f_{5/2}$ coherence,
  - Exact $Z' = N'$ $pn$-pair condensate weight: $P(Z' = N') = 1.0000$.
- **Full $^{40}\mathrm{Ca}$-core ($\chi\text{EFT}$, $N=60$) core-broken minimum:**
  - $E_{\mathrm{HFB}} = E_{\mathrm{PNP}} = -427.97447\text{ MeV}$ ($|\sum P E - E_{\mathrm{HFB}}| = 1.76\times 10^{-12}$),
  - $0f_{7/2}$ core-breaking hole count $h(0f_{7/2}) = 1.5375$ and cross-shell Peirce norm $\|P_{0f_{7/2}}\rho P_{fp}\|_F = 1.0992$, boosting $Q_{\text{intra}} = 5.3240 \to Q_{\text{full}} = 30.1729$ ($5.67\times$, $\gamma = 60.00^\circ$) with $P(Z' = N') = 1.0000$.

---

## 2. Microscopic $E3$ ($r^3 Y_{3\mu}$) Sum Rule & Coherent $p\text{--}n$ Doorway Splitting

Using exact harmonic-oscillator $r^3 Y_{3\mu}$ matrix elements verified against Hermiticity (`0.00e+00`), $\mathrm{SU}(2)$ rank-3 commutators ($\le 1.18\times 10^{-14}$), and $\mathrm{SO}(3)$ invariance ($\le 3.42\times 10^{-15}$) at $b^2 = 4.0460\text{ fm}^2$ ($\hbar\omega = 41 A^{-1/3} = 10.250\text{ MeV}$, $B_W(E3) = 243.302\,e^2\text{fm}^6$):

| Model Space & State | Bare Proton ($e_p=1,e_n=0$) | Std. Eff. ($e_p=1.5,e_n=0.5$) | Dominant $E3$ Channels ($e_p=1,e_n=0$ / Eff.) |
| :--- | ---: | ---: | :--- |
| **$^{64}\mathrm{Ge}/^{56}\mathrm{Ni}$** ($N=44$) | `5347.1` (`21.98 W.u.`) | `13367.8` (`54.94 W.u.`) | $1p_{3/2}\!\leftrightarrow\!0g_{9/2}$: `20.75` / `51.87 W.u.` (`94.4%`); $0f_{5/2}\!\leftrightarrow\!0g_{9/2}$: `1.23` / `3.07 W.u.` |
| **$^{64}\mathrm{Ge}/^{40}\mathrm{Ca}$** ($N=60$) | `14460.8` (`59.44 W.u.`) | `36138.9` (`148.53 W.u.`) | $1p_{3/2}\!\leftrightarrow\!0g_{9/2}$: `29.89` / `74.69 W.u.`; $0f_{7/2}\!\leftrightarrow\!0g_{9/2}$: `29.13` / `72.79 W.u.` |

*(Blomqvist–Molinari $\hbar\omega = 9.688\text{ MeV}$ raises $b^6$ by $+18.5\%$, giving `65.08 W.u.` on $^{56}\mathrm{Ni}$ and `175.94 W.u.` on $^{40}\mathrm{Ca}$.)*

Diagonalizing the bare `.snt` particle-hole Hamiltonian in the $2\times 2$ $\{|p\text{-}Q_{3,0}\rangle, |n\text{-}Q_{3,0}\rangle\}$ doorway subspace on `64Ge/56Ni` directly exhibits the coherent $p\text{--}n$ mechanism proposed in the LOI:

$$H_{Q_3} = \begin{pmatrix} 3.780 & -0.747 \\ -0.747 & 3.586 \end{pmatrix}\text{ MeV} \quad\Longrightarrow\quad E_- = \mathbf{2.930\text{ MeV}}\;\big(v_- = [-0.660, -0.751]\big), \qquad E_+ = 4.437\text{ MeV}.$$

- The constructive isoscalar $p+n$ coupling ($V_{pn} = -0.747\text{ MeV}$) lowers the coherent $3^-$ doorway energy from $3.6\text{--}3.8\text{ MeV}$ down to **$2.930\text{ MeV}$** (within $40\text{ keV}$ of the experimental $3^-_1 = 2.970\text{ MeV}$ level) while pushing the antisymmetric isovector state to $4.437\text{ MeV}$.
- The $E_-$ doorway concentrates a bare-charge $B(E3)$ capacity of **`2329.9 e^2 fm^6` (`9.58 W.u.`)** — closely matching the LOI's $^{114}\mathrm{Xe}$-rescaled `2187 e^2 fm^6` (`9 W.u.`) benchmark — and up to **`9973.6 e^2 fm^6` (`40.99 W.u.`)** under standard polarization charges $(e_p, e_n) = (1.5, 0.5)$.
- Opening the $0f_{7/2}$ core orbit ($^{40}\mathrm{Ca}$ space) adds a second high-lying ($\sim 25\text{ MeV}$) $0f_{7/2}\!\leftrightarrow\!0g_{9/2}$ doorway carrying nearly half (`29.13 W.u.` bare) of the total $E3$ capacity, explaining both core polarization ($e_{\mathrm{eff}}$) and why the low-lying $2.970\text{ MeV}$ strength is governed by $1p_{3/2}\!\leftrightarrow\!0g_{9/2}$.

---

## 3. RDDS Plunger Sensitivity, $E1/M2$ Isospin Mixing & Distance Choice

For the $3^-_1$ state at $2970\text{ keV}$ with $I_\gamma(2068):I_\gamma(2970) = 100:5$ ($\mathrm{BR}_{E3} = 5/105$) and recoil velocity $v/c = 4.07\%$ ($v = 12.20\;\mu\text{m/ps}$):

| $B(E3)$ (W.u.) | $B(E3)$ ($e^2\text{fm}^6$) | $\tau(3^-_1)$ (ps) | $v\tau$ ($\mu\text{m}$) | $B(M2)$ if $93\%$ $M2$ (W.u.) | $B(E1)$ if $7\%$ $E1$ (W.u.) | $B(E1)$ if $100\%$ $E1$ (W.u.) |
|---:|---:|---:|---:|---:|---:|---:|
| 2.2 | 535.3 | 76.46 | 932.9 | 0.856 | $6.01\times 10^{-8}$ | $8.59\times 10^{-7}$ |
| 5.0 | 1216.5 | 33.64 | 410.5 | 1.945 | $1.37\times 10^{-7}$ | $1.95\times 10^{-6}$ |
| 9.0 | 2189.7 | 18.69 | 228.1 | 3.501 | $2.46\times 10^{-7}$ | $3.51\times 10^{-6}$ |
| 15.0 | 3649.5 | 11.21 | 136.8 | 5.835 | $4.10\times 10^{-7}$ | $5.86\times 10^{-6}$ |
| 25.0 | 6082.6 | 6.73 | 82.1 | 9.725 | $6.83\times 10^{-7}$ | $9.76\times 10^{-6}$ |
| 40.0 | 9732.1 | 4.21 | 51.3 | 15.560 | $1.09\times 10^{-6}$ | $1.56\times 10^{-5}$ |

**Experimental implications for the AGATA + Plunger run:**
1. **Recommended distance span:** If coherent $p\text{--}n$ collectivity enhances $B(E3)$ to $15\text{--}40\text{ W.u.}$, $\tau(3^-_1)$ drops to $4.2\text{--}11.2\text{ ps}$ ($v\tau = 51\text{--}137\;\mu\text{m}$), shorter than the LOI's $20\text{--}110\text{ ps}$ range. Spacing the 5 Plunger distances from **$\sim 25\text{--}30\;\mu\text{m}$ up to $\sim 800\;\mu\text{m}$** (plus the 1-day short-distance run) covers both the $4\text{--}15\text{ ps}$ enhanced-$B(E3)$ window and the $20\text{--}80\text{ ps}$ conservative window.
2. **Upper-limit $B(M2)$ constraint on $E1$ isospin mixing:** At $B(E3) \ge 9\text{ W.u.}$, assuming $93\%$ $M2$ requires $B(M2) \ge 3.5\text{ W.u.}$ (and $5.8\text{--}15.6\text{ W.u.}$ for $15\text{--}40\text{ W.u.}$), well above typical $B(M2) \lesssim 1\text{ W.u.}$. Hence any observation of $\tau(3^-_1) < 20\text{ ps}$ directly implies a substantial $E1$ admixture ($> 7\%$) in the $2068\text{ keV}$ transition, amplifying the sensitivity of AGATA's linear-polarization measurement of isospin mixing.

---

## 4. Quick Pre-Submission Verification & PAC Checklist for the LOI Manuscript

- **Rate checks confirmed:** $^{64}\mathrm{Ge}$ production rate ($180\text{ pps}$) and $1\alpha$-gated $2068\text{ keV}$ yield ($4406\text{ counts/day/distance}$) are arithmetically consistent.
- **PAC point to clarify:** Quantify SAURON's gain in $2\alpha$ coincidence efficiency vs. the $1\alpha$-gated rate (at $\epsilon_{1\alpha} = 20\%$, requiring $2\alpha$ drops $\epsilon_{2\alpha}$ by $5\times$ to $\sim 15\text{ counts/day}$ in the $747\text{ keV}$ gate-from-above, whereas $1\alpha$ faces stronger $\alpha 2p$/$\alpha pn$ $^{66}\mathrm{Ge}/^{66}\mathrm{As}$ channels).
- **Text corrections to apply before submission:**
  1. Unify `2.086 MeV` (pp. 4–5) $\to$ **`2.068 MeV`** (matching `2068 keV` on p. 6 and $2970 - 902$).
  2. Resolve Cu degrader thickness contradiction on p. 6: **`5 mg/cm²`** (text) vs. **`1.2 mg/cm²`** (summary bullets).
  3. Correct units/symbols: `1.665 keV` $\to$ **`1.665 MeV`** (p. 5), `γ = -270` / `-30` $\to$ **`-27°`** / **`-30°`** (p. 4), missing `-` superscript in `3 → 0+` (p. 3), `Ref. [12]` $\to$ `Ref. [6]` for $\chi_{03}=0.275\text{ MeV}$ (p. 4), and truncated lines on p. 6 (*"backwardsand."*, *"gate from above which."*).
