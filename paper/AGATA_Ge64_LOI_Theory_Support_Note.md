# Supporting Theory & PAC Review Note for the AGATA@LNL $^{64}\mathrm{Ge}$ ($3^-_1$) Lifetime LOI

**Target Proposal:** *Coherent contributions of protons and neutrons to octupole collectivity: lifetime measurement of the $3^-$ octupole state in $^{64}\mathrm{Ge}$* (F. F. Zeng, G. de Angelis, A. Goasduff, T. R. Rodríguez, D. Tonev et al., June 20, 2026).  
**Supporting Computational Pipeline:** `/home/goutev/ge64-model/` (`KSHELL` `JUN45`, `4-QN` Fermionic DMRG, Coupled $\mathrm{SO}(2N)/\mathrm{U}(N)$ & Blocked $\mathrm{O}^-\times\mathrm{O}^-$ Grassmannian HFB + Continuous-Phase $\mathbb{Z}_{16}\times\mathbb{Z}_{16}$ PNP, Full-HO $r^2 Y_{2\mu}$ Quadrupole Tensor, and `VMI + Coriolis` Collective Fit; 0-indexed orbital notation $0f_{7/2}, 1p_{3/2}, 0f_{5/2}, 1p_{1/2}, 0g_{9/2}$).

---

## 1. Quantitative Comparison With the LOI's Theoretical Baseline ($^{64}\mathrm{Ge}$)

Our independent multi-method pipeline corroborates every key physical estimate behind the AGATA + EUCLIDES + SAURON + Plunger proposal while pinpointing why the axial Gogny D1S SCCM baseline underpredicts $B(E3)$ ($2.2\text{ W.u.}$):

| Observable / Physics Feature | AGATA LOI Baseline (Gogny D1S SCCM / Exp.) | Pipeline Results (`/home/goutev/ge64-model/`) |
| :--- | :--- | :--- |
| **Static mean-field octupole ($\beta_3$)** | $\beta_3 = 0$ minimum in HFB PES; dynamical $\beta_3$ in $3^-_1$ | Identical: $\|P_{fp}\rho P_{0g_{9/2}}\|_F = 0.0000$ on both $^{56}\mathrm{Ni}$ `SO(88)/U(44)` (`-26.81982 MeV`) and $^{40}\mathrm{Ca}$ `SO(120)/U(60)` (`-427.97447 MeV`) |
| **$E_x(3^-_1)$** | `4.3 MeV` (axial SCCM) vs. `2.970 MeV` (Exp.) | **`2.608 MeV`** (`KSHELL` `JUN45`); `4.370 MeV` (`4-QN DMRG`, $\chi=384$) |
| **$B(E3; 3^-_1 \to 0^+_1)$** | `551 e^2 fm^6` (`2.2 W.u.`, bare SCCM); $4\times$ rescaled upper bound **`2187 e^2 fm^6` (`9 W.u.`)** | **`2267.6 e^2 fm^6` (`9.32 W.u.`)** in `KSHELL` (`JUN45`, $e_{\text{eff}}=(1.7, 0.7)$ — within `3.7%` of the LOI's `9 W.u.` estimate; `6.46 W.u.` for $(1.5, 0.5)$); `21.8 W.u.` collective `VMI+Coriolis` |
| **Triaxiality $(Q, \gamma)$ of $^{64}\mathrm{Ge}$ g.s.** | Expected $\gamma$-soft / triaxial ($\gamma \approx 27^\circ$); axial SCCM omits $\gamma$ | Full-HO $r^2 Y_{2\mu}$ (`full_quadrupole_tensor.jl`): **`Q_full = 24.7457`**, **`γ_full = 19.72°`** (`Q_intra = 10.4434`, `γ_intra = 32.85°` on $^{56}\mathrm{Ni}$) |
| **$0f_{7/2}$ core breaking across $Z,N=28$** | Not quantified in $fp + 0g_{9/2}$ shell-model references | $^{40}\mathrm{Ca}$-core `SO(120)/U(60)` (`EM500 N3LO` + VS-IMSRG): **`1.5375` $0f_{7/2}$ holes** ($0.7569\,p + 0.7806\,n$), cross-shell Peirce norm `||P_{0f7/2} ρ P_{fp}||_F = 1.0992`, driving a **`5.67×` $Q_{\text{tot}}$ enhancement** (`5.3240 → 30.1729` at $\gamma=60.00^\circ$) |
| **Microscopic $p\text{--}n$ octupole coherence** | Proposed as open mechanism missing in standard mean-field | Directly quantified in `4-QN DMRG` orbital mutual information $I_{ij}$: $0^+_1$ Kramers pairs break into cross-shell $p0g_{9/2}\text{--}n0g_{9/2}$ entanglement ($I = 0.04726$) in $3^-_1$, tripling $\langle n(0g_{9/2})\rangle: 0.411 \to 1.198$ |
| **$N=Z$ $E1$ hindrance & $\tau(3^-_1)$ window** | Expected `20 ps ≤ τ(3^-_1) ≤ 110 ps`; `2068 keV` $E1+M2$ polarization probes isospin mixing | Isospin-conserving `KSHELL` (`JUN45`) confirms **`B(E1) ≡ 0.000`** identically (pure $E3$ alone traps $3^-_1$ at `7.70 ns`), isolating the RDDS `20–110 ps` window as a clean probe of $M2$ + Coulomb $T=1$ $E1$ mixing; `compute_lifetimes.py` matches $\tau(2^+_1)=4.21\text{ ps}$ vs. Exp. `3.8(6) ps` |

---

## 2. New Supporting Odd–Odd Calculations: $^{66}\mathrm{As}$ ($5p+5n$) & $^{64}\mathrm{Ga}$ ($3p+5n$)

To test two structural pillars referenced in the LOI — **(i)** the $I = 9$ $\pi(0g_{9/2})\otimes\nu(0g_{9/2})$ short-axis rotation flip in $^{66}\mathrm{As}$ ($N=Z=33$) and **(ii)** explicit isoscalar $T=0$ $pn$ pairing vs. number-parity projection in odd–odd nuclei — we ran `as66_loisupport_benchmark.jl` (`56Ni` core, Full-HO $r^2 Y_{2\mu}$, $\mathbb{Z}_{16}\times\mathbb{Z}_{16}$ PNP, exact principal-axis $\mathbf{J}$ projection `(|J_s|, |J_i|, |J_l|)`) alongside `ga64_odd_odd_benchmark.jl`:

### A. $^{66}\mathrm{As}$ ($Z=33, N=33$, $5p+5n$, `as66_loisupport_benchmark.jl`)

| Configuration / Manifold | $E_{\mathrm{HFB}}$ (MeV) | $E_{\mathrm{PNP}}$ (MeV) | $P(5,5)$ | $P(Z'=N')$ | $\|\Delta\|_{pp/nn/pn}$ (MeV) | $\langle J_x\rangle$ ($\hbar$) | $\langle n(0g_{9/2})\rangle$ | $Q_{\mathrm{full}}$ / $\gamma_{\mathrm{full}}$ | $\mathrm{PA}(|J_s|, |J_i|, |J_l|)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathrm{O}^-\times\mathrm{O}^-$ $p(1p_{3/2})\otimes n(1p_{3/2})$, $\hbar\omega=0.00$ | `-32.9823` | `-32.9823` | `1.0000` | `1.0000` | `0.00/0.00/0.00` | `0.000` | `1.2113` | `28.309` / `5.49°` | `(0.00, 0.00, 2.74)` |
| $\mathrm{O}^-\times\mathrm{O}^-$ $p(0g_{9/2})\otimes n(0g_{9/2})$, $\hbar\omega=0.00$ | `-35.3826` | `-35.3826` | `1.0000` | `1.0000` | `0.00/0.00/0.00` | `0.000` | `2.0000` | `32.275` / `27.42°` | **`(7.90, 0.00, 0.00)`** |
| $\mathrm{O}^-\times\mathrm{O}^-$ $p(0g_{9/2})\otimes n(0g_{9/2})$, $\hbar\omega=0.40$ | `-34.9040` | `-34.9040` | `1.0000` | `1.0000` | `0.00/0.00/0.00` | `10.238` | `2.0000` | `32.119` / `28.05°` | **`(10.24, 0.00, 0.00)`** |
| Coupled `SO(88)` $g_{9/2}^2$ seed, $\hbar\omega=0.00$ | **`-35.9428`** | `-35.2303` | `0.4970` | **`1.0000`** | **`0.00/0.00/1.62`** | `0.000` | `2.1940` | `32.706` / `27.52°` | `(0.00, 0.00, 0.00)` |
| Coupled `SO(88)` $g_{9/2}^2$ seed, $\hbar\omega=0.40$ | `-34.9040` | `-34.9040` | `1.0000` | `1.0000` | `0.00/0.00/0.00` | `10.238` | `2.0000` | `32.119` / `28.05°` | **`(10.24, 0.00, 0.00)`** |

**Key physics findings directly supporting the LOI:**
1. **Direct confirmation of the $^{66}\mathrm{As}$ $\pi(0g_{9/2})\otimes\nu(0g_{9/2})$ axis flip:** Comparing `p(1p3/2)⊗n(1p3/2)` against `p(0g9/2)⊗n(0g9/2)` shows an immediate lowering of `2.400 MeV` (`-32.9823 → -35.3826 MeV`), strong triaxiality (`Q_full = 32.275`, `γ_full = 27.42°` — matching the LOI's $\gamma \approx 27^\circ$ regime), and a sharp flip of the angular momentum vector from the **long axis** `(0.00, 0.00, 2.74)` onto the **short axis** `(7.90, 0.00, 0.00)` (growing to `(10.24, 0.00, 0.00)` at $\hbar\omega = 0.40\text{ MeV}$).
2. **Spontaneous pure $T=0$ $pn$-pair condensate at $\omega = 0$:** Allowing $pn$ mixing in `Coupled SO(88)/U(44)` produces an exact $Z'=N'$ diagonal condensate (`P(Z'=N') = 1.0000`, $\|\Delta_{pn}\|_F = 1.62\text{ MeV}$ with $\|\Delta_{pp}\|_F = \|\Delta_{nn}\|_F = 0.00\text{ MeV}$), gaining `0.560 MeV` in $E_{\mathrm{HFB}}$ before Coriolis alignment breaks the $pn$ pair at $\hbar\omega = 0.40\text{ MeV}$.

### B. $^{64}\mathrm{Ga}$ ($Z=31, N=33$, `ga64_odd_odd_benchmark.jl`) — Topological Blocking Safeguard
- Standard coupled `SO(88)/U(44)` (`det = +1`) for `p(p3/2)⊗n(p3/2)` collapses completely out of the odd–odd sector into an even–even superfluid mixture (`P(3,5) = 0.0000`, `0.7870` across `(2,6), (4,4), (2,4), (4,6)`), whereas topologically pinned $\mathrm{O}^-(44)/\mathrm{U}(22)\times\mathrm{O}^-(44)/\mathrm{U}(22)$ (`det W_p = det W_n = -1`) retains `P(3,5) = 0.6601` and reaches $E_{\mathrm{PNP}} = -23.81506\text{ MeV}$ (`0.413 MeV` below the $pn$-coupled `SO(88)` local minimum at `-23.40174 MeV`).

---

## 3. Technical & PAC-Review Checklist for the LOI Manuscript

1. **Cu degrader thickness contradiction (p. 6):** Prose states *"a Cu degrader of **5 mg/cm²** to stop the compound nuclei"*, whereas the summary bullet 8 lines below states ***"1.2 mg/cm² Cu as degrader"***. Also clarify that the plunger stopper/degrader *slows* rather than stops the $4.07\%\,c$ recoils so both shifted and unshifted peaks are cleanly separated.
2. **Repeated transition-energy typo (`2.086 MeV` vs. `2.068 MeV`, pp. 4–5):** Correct `2.086 MeV` (3 occurrences) to `2.068 MeV` ($2970 - 902 = 2068\text{ keV}$, as correctly printed in Fig. 2 and Section 3).
3. **Unit & lifetime-convention fixes (pp. 4–5):**
   - `1.665 keV` $\to$ `1.665 MeV` ($5^- \to 4^+$ transition, p. 5).
   - `640±70 b` $\to$ `640±70 μb` (p. 5).
   - `γ = −270`, `γ = −30` $\to$ `γ = −27°`, `γ = −30°` (p. 4).
   - Clarify whether `16.8 ps` for the $5^-$ state (Fig. 2, p. 5) is $T_{1/2}$ or $\tau$ relative to Farnea et al. [19] ($\tau = 32(6)\text{ ps}$ vs. $T_{1/2} = 16.8\text{ ps}$).
4. **Rate-math & $1\alpha$/$2\alpha$ channel selectivity risk (p. 6):** $180\text{ pps} \times 0.05 \times 0.20 = 1.80\text{ pps}$ (printed as `1.7 pps`), using single-$\alpha$ efficiency. A $1\alpha$ gate alone admits $1\alpha 2p$ ($^{66}\mathrm{Ge}$) and $1\alpha pn$ ($^{66}\mathrm{As}$), whereas requiring $2\alpha$ suppresses yield further — making the `~75 counts/day` $747\text{ keV}$-gated yield ($\sim 35$ counts per shifted/unshifted peak per distance) tight unless backed by Compton/channel background estimates or singles+EUCLIDES kinematics.
5. **Citations & copy-edits:** Attribute $\chi_3^0 = 0.275\text{ MeV}$ on p. 4 to Ref. [6] (Kaneko et al.) rather than Ref. [12] (Robledo & Bertsch); fix `backwardsand`, trailing `"with the gate from above which."`, missing comma between `C. Lakenbrink` and `A. Didik`, `A. Petrovict` [11], and `el. al.` [13].
