# Analytical Derivations, Lean 4 Correspondence, and Boundary Documentation

**Scope:** Unification of the three numerical solvers in `/home/goutev/ge64-model/` with the machine-checked Lean 4 formalization in `/home/goutev/math-physics-workbench/stable-consumer/UnifiedKreinHFB/` (Lean `v4.36.0`, Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`).

This document closes the conceptual and formal split between the numerical physics implementations and the Lean 4 kernel-verified library by providing:
1. First-principles analytical derivations for all repaired solvers (**R2**, **R3**, **R4**).
2. A complete **Lean 4 $\leftrightarrow$ Julia/Python Correspondence Matrix** mapping every numerical model, parameterization, and conserved invariant to its exact theorem in `UnifiedKreinHFB/`.
3. An explicit accounting of **all remaining analytical, discretization, and cross-file test-harness boundaries** so no gap is left unstated.

---

## 1. Analytical Derivations — R2: Horizon Scattering (`andreev_klein_hawking_horizon_gb10.jl`)

### 1.1 BdG Coherence & BTK $4\times 4$ N/S Boundary Conditions

For a uniform $s$-wave superconductor with pairing gap $\Delta > 0$ and normal-state kinetic energy $\xi = \sqrt{E^2 - \Delta^2}$ at quasiparticle excitation energy $E > \Delta$, the $2\times 2$ Bogoliubov–de Gennes (BdG) Hamiltonian is
$$
H_{\mathrm{BdG}}(\xi, \Delta) = \begin{pmatrix} \xi & \Delta \\ \Delta & -\xi \end{pmatrix}, \qquad H_{\mathrm{BdG}}(\xi,\Delta)^2 = (\xi^2 + \Delta^2) I_2 = E^2 I_2.
$$
For any normalized eigenvector $\chi = (u_0, v_0)^T$ with $H_{\mathrm{BdG}}\chi = E\chi$ ($E \neq 0$) and $u_0^2 + v_0^2 = 1$:
- Multiplying the two rows $\xi u_0 + \Delta v_0 = E u_0$ and $\Delta u_0 - \xi v_0 = E v_0$ by $v_0$ and $u_0$ respectively and summing gives $2E\, u_0 v_0 = \Delta(u_0^2 + v_0^2) = \Delta$, hence
  $$
  u_0 v_0 = \frac{\Delta}{2E}.
  $$
- Subtracting $v_0 \cdot (\text{row } 2)$ from $u_0 \cdot (\text{row } 1)$ gives $E(u_0^2 - v_0^2) = \xi(u_0^2 + v_0^2) = \xi$, hence
  $$
  u_0^2 - v_0^2 = \frac{\xi}{E}, \qquad (u_0^2 - v_0^2)^2 + 4 u_0^2 v_0^2 = (u_0^2 + v_0^2)^2 = 1.
  $$

In the Blonder–Tinkham–Klapwijk (BTK) $N/S$ scattering problem at $x = 0$ with dimensionless $\delta$-barrier strength $Z = m H_B / (\hbar^2 k_F) \ge 0$, the normal-side ($x < 0$) and superconducting-side ($x > 0$) wavefunctions in Andreev approximation ($k_e \approx k_h \approx k_F$) are
$$
\psi_N(x) = \begin{pmatrix} 1 \\ 0 \end{pmatrix} e^{ik_F x} + r_N \begin{pmatrix} 1 \\ 0 \end{pmatrix} e^{-ik_F x} + r_A \begin{pmatrix} 0 \\ 1 \end{pmatrix} e^{ik_F x}, \qquad
\psi_S(x) = t_e \begin{pmatrix} u_S \\ v_S \end{pmatrix} e^{ik_F x} + t_h \begin{pmatrix} v_S \\ u_S \end{pmatrix} e^{-ik_F x},
$$
where for $E > \Delta$, $(u_S, v_S) = (u_0, v_0)$ from $H_{\mathrm{BdG}}$, while in the sub-gap evanescent regime $0 < E < \Delta$,
$$
\gamma(E) = \frac{E - i\sqrt{\Delta^2 - E^2}}{\Delta}, \qquad |\gamma(E)|^2 = \frac{E^2 + (\Delta^2 - E^2)}{\Delta^2} = 1, \qquad u_S = \frac{1}{\sqrt{2}}, \quad v_S = \frac{\gamma(E)}{\sqrt{2}}.
$$
Continuity $\psi_N(0^-) = \psi_S(0^+)$ and the $\delta$-barrier derivative jump $\partial_x\psi_S(0^+) - \partial_x\psi_N(0^-) = 2 Z k_F \sigma_3 \psi(0)$ yield the $4\times 4$ complex linear system for $(r_N, r_A, t_e, t_h)^T$:
$$
\begin{pmatrix}
-1 & 0 & u_S & v_S \\
0 & -1 & v_S & u_S \\
1 + 2iZ & 0 & u_S & -v_S \\
0 & -(1 - 2iZ) & v_S & -u_S
\end{pmatrix}
\begin{pmatrix} r_N \\ r_A \\ t_e \\ t_h \end{pmatrix}
= \begin{pmatrix} 1 \\ 0 \\ 1 - 2iZ \\ 0 \end{pmatrix}.
$$
Conservation of the Bogoliubov quasiparticle probability current gives:
- **Sub-gap ($0 < E < \Delta$)**: $|r_A|^2 + |r_N|^2 = 1$ (zero quasiparticle transmission; $|r_A(Z=0)|^2 = 1$).
- **Above-gap ($E > \Delta$)**: $|r_A|^2 + |r_N|^2 + (|t_e|^2 + |t_h|^2)(u_0^2 - v_0^2) = 1$.

---

### 1.2 Beenakker SNS Andreev Bound State (ABS) Secular Determinant & Spurious-Root Removal

Consider a short SNS junction of normal transparency $\tau \in (0, 1]$ and superconducting phase difference $\varphi$. Let $S_N(\tau) = \begin{pmatrix} \sqrt{1-\tau} & \sqrt{\tau} \\ \sqrt{\tau} & -\sqrt{1-\tau} \end{pmatrix}$ and $\alpha(E) = \arccos(E/\Delta)$ for $|E| \le \Delta$. The Beenakker round-trip unitary scattering matrix and secular matrix are:
$$
U_\varphi = S_N^* \,\mathrm{diag}\!\left(e^{-i\varphi/2}, e^{i\varphi/2}\right) S_N \,\mathrm{diag}\!\left(e^{i\varphi/2}, e^{-i\varphi/2}\right), \qquad M_{\mathrm{ABS}}(E,\varphi) = I_2 - e^{-2i\alpha(E)} U_\varphi.
$$
Direct matrix multiplication using $S_N^* = S_N$ and $\det S_N = -1$ gives
$$
\det U_\varphi = 1, \qquad \mathrm{Tr}\, U_\varphi = 2(1-\tau)\big(\cos^2(\tfrac{\varphi}{2}) + \sin^2(\tfrac{\varphi}{2})\big) + 2\tau\big(\cos^2(\tfrac{\varphi}{2}) - \sin^2(\tfrac{\varphi}{2})\big) = 2 - 4\tau \sin^2\!\left(\frac{\varphi}{2}\right).
$$
Factoring out $e^{-i\alpha}$ from each row of $M_{\mathrm{ABS}}$ isolates the phase factor:
$$
\det M_{\mathrm{ABS}}(E, \varphi) = e^{-2i\alpha} \det\!\left(e^{i\alpha} I_2 - e^{-i\alpha} U_\varphi\right).
$$
Expanding the $2\times 2$ determinant using $\det U_\varphi = 1$ and $e^{2i\alpha} + e^{-2i\alpha} = 2\cos(2\alpha) = 4\cos^2\alpha - 2$:
$$
\det\!\left(e^{i\alpha} I_2 - e^{-i\alpha} U_\varphi\right) = e^{2i\alpha} + e^{-2i\alpha}\det U_\varphi - \mathrm{Tr}\,U_\varphi = 4\left[\cos^2\alpha - \left(1 - \tau\sin^2\frac{\varphi}{2}\right)\right] \in \mathbb{R}.
$$
**Why naive root-finding on $\mathrm{Re}\det M_{\mathrm{ABS}}$ fails:** Because $\det M_{\mathrm{ABS}} = e^{-2i\alpha} f_{\mathrm{ABS}}$, taking the real part yields $\mathrm{Re}\det M_{\mathrm{ABS}} = \cos(2\alpha)\, f_{\mathrm{ABS}}$, which vanishes spuriously whenever $\cos(2\alpha) = 0 \iff E = \pm \Delta/\sqrt{2}$ regardless of $(\tau, \varphi)$! Evaluating the phase-removed real secular function
$$
f_{\mathrm{ABS}}(E,\varphi) := \mathrm{Re}\det\!\left(e^{i\alpha(E)} I_2 - e^{-i\alpha(E)} U_\varphi\right) = 4\left[\frac{E^2}{\Delta^2} - \left(1 - \tau\sin^2\frac{\varphi}{2}\right)\right]
$$
eliminates the spurious root completely and yields exact ABS roots $E_\pm(\varphi) = \pm \Delta \sqrt{1 - \tau\sin^2(\varphi/2)}$, giving the $4\pi$-periodic gapless crossing $E = \pm \Delta\cos(\varphi/2)$ at $\tau = 1$ and avoided gap $2\Delta\sqrt{1-\tau}$ at $\varphi = \pi$ for $\tau < 1$.

---

### 1.3 1D Dirac Step Klein Tunneling: $+M^*$ Sign Fix & Causal vs. Superradiant Krein Branches

In natural relativistic units ($\hbar = c = 1$, energies and masses in $\mathrm{MeV}$), the stationary 1D Dirac equation in representation $(\alpha_x, \beta) = (\sigma_1, \sigma_3)$ for potential step $V(x) = V_0 \Theta(x)$ is
$$
\big[-i\sigma_1 \partial_x + M^* \sigma_3 + V(x)\big]\psi(x) = E_{\mathrm{inc}} \psi(x) \quad\Longleftrightarrow\quad
\begin{pmatrix} E_{\mathrm{inc}} - V - M^* & -p \\ -p & E_{\mathrm{inc}} - V + M^* \end{pmatrix} \begin{pmatrix} \psi_1 \\ \psi_2 \end{pmatrix} = 0.
$$
From the **second row**, the lower-to-upper spinor ratio is universally
$$
\frac{\psi_2}{\psi_1} = \frac{p}{E_{\mathrm{inc}} - V + M^*}.
$$
- **Left ($x < 0$, $V = 0$, $E_{\mathrm{inc}} > M^* > 0$)**: $k_{\mathrm{in}} = \sqrt{E_{\mathrm{inc}}^2 - M^{*2}}$, $\alpha_L = \frac{k_{\mathrm{in}}}{E_{\mathrm{inc}} + M^*}$, incident $\psi_{\mathrm{inc}} = \begin{pmatrix} 1 \\ \alpha_L \end{pmatrix}$, reflected $\psi_{\mathrm{refl}} = r \begin{pmatrix} 1 \\ -\alpha_L \end{pmatrix}$.
- **Right ($x > 0$, $V = V_0$)**: In the supercritical Klein regime $V_0 > E_{\mathrm{inc}} + M^*$, $E_{\mathrm{inc}} - V_0 + M^* < 0$ (**fixing the legacy sign bug** `E_inc - V_super - M_star` $\to$ `E_inc - V_0 + M_star`) and $q_{\mathrm{sea}} = \sqrt{(E_{\mathrm{inc}} - V_0)^2 - M^{*2}}$.
  - **Causal right-moving Dirac-sea branch**: Group velocity $v_g = \frac{\partial E}{\partial p} = \frac{p}{E_{\mathrm{inc}} - V_0} > 0$ with $E_{\mathrm{inc}} - V_0 < 0$ forces momentum **$p_{\mathrm{trans}} = -q_{\mathrm{sea}}$**. Hence $\chi_R = \frac{-q_{\mathrm{sea}}}{E_{\mathrm{inc}} - V_0 + M^*} > 0$ and the exact impedance ratio is
    $$
    \kappa_K := \frac{k_{\mathrm{in}}(E_{\mathrm{inc}} - V_0 + M^*)}{q_{\mathrm{sea}}(E_{\mathrm{inc}} + M^*)} < 0, \qquad \chi_R = -\frac{\alpha_L}{\kappa_K}.
    $$
    Solving spinor continuity $\psi_{\mathrm{inc}}(0) + \psi_{\mathrm{refl}}(0) = \psi_{\mathrm{trans}}(0)$, i.e. $\begin{pmatrix} -1 & 1 \\ \alpha_L & \chi_R \end{pmatrix} \begin{pmatrix} r \\ t \end{pmatrix} = \begin{pmatrix} 1 \\ \alpha_L \end{pmatrix}$, yields
    $$
    r = \frac{\kappa_K + 1}{\kappa_K - 1}, \qquad t = \frac{2\kappa_K}{\kappa_K - 1}.
    $$
    Evaluating the Dirac current $j(\psi) = \psi^\dagger \sigma_1 \psi = 2\,\mathrm{Re}(\psi_1^* \psi_2)$ independently on each wave gives $j_{\mathrm{inc}} = 2\alpha_L$, $j_{\mathrm{refl}} = -2\alpha_L |r|^2$, $j_{\mathrm{trans}} = 2|t|^2 \chi_R$, satisfying exact current continuity $j_{\mathrm{inc}} + j_{\mathrm{refl}} = j_{\mathrm{trans}}$ and
    $$
    |r|^2 + T_{\mathrm{Klein}} = 1, \qquad T_{\mathrm{Klein}} := \frac{j_{\mathrm{trans}}}{j_{\mathrm{inc}}} = \frac{-4\kappa_K}{(\kappa_K - 1)^2} \in (0, 1].
    $$
    At defaults ($M^* = 563.4,\ E_{\mathrm{inc}} = 580.0,\ V_0 = 1250.0\text{ MeV}$): $\kappa_K \approx -0.03542$, $|r|^2 \approx 0.86784$, and $T_{\mathrm{Klein}} \approx 0.13216$ (eliminating the buggy `-M_star` value `0.8248`).
  - **Negative-Krein superradiant branch** ($p_{\mathrm{sr}} = +q_{\mathrm{sea}}$, $\kappa_K \neq -1$): $\chi_{\mathrm{sr}} = \frac{\alpha_L}{\kappa_K} < 0$ reverses the transmitted Dirac current ($T_{\mathrm{sr}} = \frac{4\kappa_K}{(\kappa_K + 1)^2} < 0$), giving $r_{\mathrm{sr}} = \frac{\kappa_K - 1}{\kappa_K + 1}$ and the indefinite-metric superradiant flux relation
    $$
    |r_{\mathrm{sr}}|^2 - |T_{\mathrm{sr}}| = 1 \qquad (|r_{\mathrm{sr}}|^2 > 1).
    $$

---

### 1.4 $\mathrm{SU}(1,1)$ Transfer Matrix & 1D Klein–Gordon Superradiant Step

With Krein indefinite metric $J_{\mathrm{Krein}} = \mathrm{diag}(1, -1)$ on $\mathbb{C}^2$, any generator $G = \begin{pmatrix} i\delta & \kappa \\ \kappa^* & -i\delta \end{pmatrix}$ ($\delta \in \mathbb{R}, \kappa \in \mathbb{C}$) satisfies
$$
G^\dagger J_{\mathrm{Krein}} + J_{\mathrm{Krein}} G = 0, \qquad \mathrm{Tr}(G) = 0,
$$
so $G \in \mathfrak{su}(1,1)$. Consequently, any ordered product of matrix exponentials $M = \prod_k \exp(\Delta z_k G_k)$ lies in $\mathrm{SU}(1,1)$, taking the canonical form $M = \begin{pmatrix} \alpha & \beta \\ \beta^* & \alpha^* \end{pmatrix}$ with
$$
M^\dagger J_{\mathrm{Krein}} M = J_{\mathrm{Krein}} \;\Longleftrightarrow\; |\alpha|^2 - |\beta|^2 = 1 \;\Longleftrightarrow\; \det M = 1.
$$
Unlike the fermionic Dirac step (whose causal group-velocity selection yields $|r|^2 + T = 1$), the bosonic 1D Klein–Gordon step $(\omega - V(x))^2 \phi = (-\partial_x^2 + m^2)\phi$ ($\omega > m > 0$, $V_0 > \omega + m$) with $k = \sqrt{\omega^2 - m^2}$, $q = \sqrt{(\omega - V_0)^2 - m^2}$, and causal right-moving $p = -q$ matches $\phi(0), \phi'(0)$ via $\begin{pmatrix} -1 & 1 \\ -ik & iq \end{pmatrix} \begin{pmatrix} r_{\mathrm{KG}} \\ t_{\mathrm{KG}} \end{pmatrix} = \begin{pmatrix} 1 \\ -ik \end{pmatrix}$, yielding $r_{\mathrm{KG}} = \frac{k+q}{k-q}$, $t_{\mathrm{KG}} = \frac{2k}{k-q}$ ($k \neq q$) and genuine bosonic superradiance:
$$
|r_{\mathrm{KG}}|^2 - \frac{q}{k}|t_{\mathrm{KG}}|^2 = 1 \qquad (|r_{\mathrm{KG}}|^2 > 1).
$$

---

### 1.5 Jackiw–Rebbi Index-1 Lattice Dirac Operator in Explicit $(\mathrm{MeV}, \mathrm{fm}, \hbar c)$ Units

Using $\hbar c = 197.3269804\text{ MeV}\cdot\mathrm{fm}$, spatial grid $x_n \in [-L, L]$ ($\mathrm{fm}$) with spacing $\Delta x = 2L/(N_{\mathrm{lat}}-1)$, and kink mass $M(x) = M_0 \tanh(x/\xi)$ ($\mathrm{MeV}$), the link-midpoint rectangular finite-difference Dirac operator $D \in \mathbb{R}^{(N_{\mathrm{lat}}-1)\times N_{\mathrm{lat}}}$ (in $\mathrm{MeV}$) is defined at $x_{n+1/2} = \frac{1}{2}(x_n + x_{n+1})$ by
$$
D_{n,n} = -\frac{\hbar c}{\Delta x} + \frac{1}{2}M(x_{n+1/2}), \qquad D_{n,n+1} = +\frac{\hbar c}{\Delta x} + \frac{1}{2}M(x_{n+1/2}),
$$
with supersymmetric Hamiltonian $H_{\mathrm{lat}} = \begin{pmatrix} 0 & D \\ D^T & 0 \end{pmatrix} \in \mathbb{R}^{(2N_{\mathrm{lat}}-1)\times (2N_{\mathrm{lat}}-1)}$ and chiral grading $\Gamma_5 = \mathrm{diag}(+I_{N_{\mathrm{lat}}-1}, -I_{N_{\mathrm{lat}}})$. Because $D$ has one more column than row and full row rank, $\mathrm{ind}(D) = \dim\ker D - \dim\ker D^T = 1$, eliminating the fermion-doubling boundary partner at $+L$ and guaranteeing a unique exact zero mode $\Psi_0 = (0, v_0)^T$ ($D v_0 = 0$) with:
$$
\{H_{\mathrm{lat}}, \Gamma_5\} = 0, \qquad \Gamma_5^2 = I, \qquad H_{\mathrm{lat}}^2 = \mathrm{diag}(D D^T, D^T D), \qquad \langle \Psi_0 | \Gamma_5 | \Psi_0 \rangle = -1.
$$
In the continuum limit ($\Delta x \to 0$, $L \to \infty$), $(\hbar c\,\partial_x + M(x))v_0(x) = 0$ integrates to
$$
v_0(x) \propto \exp\!\left(-\frac{1}{\hbar c}\int_0^x M_0 \tanh\!\left(\frac{y}{\xi}\right) dy\right) = \operatorname{sech}^{M_0\xi/(\hbar c)}\!\left(\frac{x}{\xi}\right),
$$
and the first nonzero spectral gap converges $E_{\mathrm{gap}} \to M_0 = 100\text{ MeV}$.

---

### 1.6 Weyl-Pivot / Bruhat Atlas Crossing Across $R(\pi) \in \mathrm{SO}(2N)$

The standard Cayley transform $X = (I - R)(I + R)^{-1}$ maps the open Bruhat cell $\{R \in \mathrm{SO}(2N) \mid \det(I+R) \neq 0\}$ bijectively onto $\mathfrak{so}(2N, \mathbb{R})$, failing on the **Bruhat wall** $\det(I+R) = 0 \iff -1 \in \mathrm{spec}(R)$. On any path $R(\theta) \in \mathrm{SO}(2N)$ crossing $\theta = \pi$, the $-1$ eigenspace $V_{-1}$ of $R(\pi)$ has even dimension (since $\det R(\pi) = +1$). Defining the orthogonal Weyl pivot involution
$$
W_p = I_{2N} - 2 V_{-1} V_{-1}^T, \qquad W_p^2 = I_{2N}, \quad W_p^T W_p = I_{2N}, \quad \det W_p = (-1)^{\dim V_{-1}} = +1,
$$
maps every $-1$ eigenvector of $R(\pi)$ to $+1$ under $W_p R(\pi)$, eliminating all $-1$ eigenvalues and moving $W_p R(\theta)$ into the open Bruhat cell ($\kappa_{\mathrm{cond}}(I + W_p R(\pi)) = 1$). On the overlap $\theta \neq \pi$ where both $R$ and $W_p R$ lie in the open Bruhat cell, the pivoted coordinate $X_p = (I - W_p R)(I + W_p R)^{-1} \in \mathfrak{so}(2N,\mathbb{R})$ obeys the exact chart-transition identity
$$
W_p (I - X_p)(I + X_p)^{-1} = W_p (W_p R) = R = (I - X)(I + X)^{-1}.
$$

---

## 2. Analytical Derivations — R3: General Alaga Rule & Coriolis Mixing (`alaga_rule.py`)

### 2.1 Wigner–Eckart Theorem, Racah Clebsch–Gordan Formula, and Sum Rules

By the Wigner–Eckart theorem in an axially symmetric deformed rotor $|J M K\rangle$, the reduced electric/magnetic multipole transition matrix element between $|J_i K_i\rangle$ and $|J_f K_f\rangle$ factorizes into an intrinsic transition element $M(K_i, K_f)$ and a geometric $\mathrm{SU}(2)$ Clebsch–Gordan coefficient $\langle J_i K_i; L, \Delta K \mid J_f K_f \rangle$ with $\Delta K = K_f - K_i$. For arbitrary integer or half-integer $(j_1, m_1, j_2, m_2, j_3, m_3)$ satisfying $j_a \ge 0$, $|m_a| \le j_a$, $m_1 + m_2 = m_3$, and the triangle inequality $|j_1 - j_2| \le j_3 \le j_1 + j_2$, the Racah formula expresses the exact coefficient in terms of a finite alternating sum:
$$
\langle j_1 m_1; j_2 m_2 \mid j_3 m_3 \rangle = \sqrt{\mathcal{P}(j_1,m_1,j_2,m_2,j_3,m_3)} \sum_{k=k_{\min}}^{k_{\max}} \frac{(-1)^k}{k!\,(j_1+j_2-j_3-k)!\,(j_1-m_1-k)!\,(j_2+m_2-k)!\,(j_3-j_2+m_1+k)!\,(j_3-j_1-m_2+k)!},
$$
where $\mathcal{P} \in \mathbb{Q}_{>0}$ is the rational factorial prefactor. Thus $\langle j_1 m_1; j_2 m_2 \mid j_3 m_3 \rangle^2 \in \mathbb{Q}$ is **strictly rational** (`fractions.Fraction` in Python; closed-form `ℚ` rational expressions for $L=1$ in `AlagaWignerEckart.lean`). Unitarity of $\mathrm{SU}(2)$ coupling enforces the exact sum rule for any $J_i \ge L$, $|K_i| \le J_i$, $|q| \le L$:
$$
\sum_{J_f = |J_i - L|}^{J_i + L} \langle J_i K_i; L, q \mid J_f, K_i + q \rangle^2 = 1.
$$

### 2.2 Bohr–Mottelson $K = 0$ XOR Symmetrization & Legacy Coriolis-Ladder Bug

In an axially symmetric nucleus with signature/$\mathcal{R}$-invariance, normalized rotor states are
$$
|J M K\rangle_{\mathrm{BM}} = \sqrt{\frac{2J+1}{16\pi^2(1 + \delta_{K,0})}}\left(D^J_{MK} + (-1)^{J+K} r_i D^J_{M,-K}\right).
$$
When **exactly one** of $K_i, K_f$ is zero (`(K_i == 0) XOR (K_f == 0)`), the cross-term between $+K$ and $-K$ doubles the squared geometric weight relative to the bare $\mathrm{CG}^2$, giving the Bohr–Mottelson Alaga geometric factor
$$
g_{\mathrm{Alaga}}(J_i, K_i, L, J_f, K_f) = \langle J_i K_i; L, K_f - K_i \mid J_f K_f \rangle^2 \times
\begin{cases}
2 & \text{if } (K_i = 0) \neq (K_f = 0),\\
1 & \text{if } (K_i = K_f = 0) \text{ or } (K_i \neq 0 \land K_f \neq 0),
\end{cases}
$$
while vanishing whenever $|J_i - L| > J_f$, $J_f > J_i + L$, $|K_i| > J_i$, $|K_f| > J_f$, or $|K_f - K_i| > L$. When $K_i > 0$, $K_f > 0$, and $K_i + K_f \le L$, signature reflection induces an additional $\Delta K' = K_i + K_f$ interference amplitude proportional to $\langle J_i, -K_i; L, K_i + K_f \mid J_f K_f \rangle$ (`alaga_signature_cross_term`).

**Comparison with the legacy bug (`1.50` vs. `3.00` / `6.00`):**
The legacy `alaga_rule.py` contained the dead placeholder `factor1 = (J_i * (J_i + 1) and 0)` and used an erroneous Coriolis-ladder ratio $[J_f(J_f+1) - K_f(K_f-1)]/(2J_i+1)$, yielding $6/7$ for $3^-\to 2_1^+$ ($K_f=1$) and $4/7$ for $3^-\to 2_2^+$ ($K_f=2$), whose ratio was $1.50$. The exact Racah Clebsch–Gordan values are
$$
\langle 3,0; 1,1 \mid 2,1 \rangle^2 = \frac{1}{7} \quad \left(\frac{2}{7}\text{ with }K_i=0\text{ BM factor }2\right), \qquad \langle 3,1; 1,1 \mid 2,2 \rangle^2 = \frac{1}{21},
$$
so the exact Alaga ratio is $\mathbf{3.00}$ (bare $\mathrm{CG}^2$) and $\mathbf{6.00}$ (Bohr–Mottelson $K=0$ symmetrized).

### 2.3 Multi-Band Coriolis Diagonalization, First-Principles $^{64}\mathrm{Ge}$ Rotor Derivation, and $E_\gamma^{2L+1}$ Phase Space

For $N_K$ rotational bands $\{K_a\}$ of common spin $J$ and unperturbed energies $E_{K_a}$, the first-principles Coriolis coupling matrix couples $|\Delta K| = 1$ neighbors with matrix elements
$$
(H_{\mathrm{Cor}})_{ab} = E_{K_a}\delta_{ab} + V_{\mathrm{Cor}}\sqrt{J(J+1) - K_< (K_< + 1)}\,\delta_{|K_a - K_b|, 1}, \qquad K_< = \min(K_a, K_b).
$$
In the two-band $(K=0, K=1)$ case with $b = V_{\mathrm{Cor}}\sqrt{J(J+1)}$ and $\delta = (E_0 - E_1)/2$, exact diagonalization yields $\lambda_\pm = \frac{E_0 + E_1}{2} \pm \sqrt{\delta^2 + b^2}$, normalized lower-branch amplitudes $c_0^2 + c_1^2 = 1$, and imbalance $(c_0^2 - c_1^2)^2 = \delta^2 / (\delta^2 + b^2)$ (recovering pure $K$-bands at $V_{\mathrm{Cor}} = 0$ and the asymptotic strong-coupling/degenerate limit $c_0^2 = c_1^2 = 1/2$ when $\delta = 0$ or $|b| \gg |\delta|$). Between arbitrary mixed states $|J_i\rangle = \sum_{K_i} c_i(K_i)|J_i K_i\rangle$ and $|J_f\rangle = \sum_{K_f} c_f(K_f)|J_f K_f\rangle$, coherent multi-$K$ transition strength and general multipole branching intensities follow
$$
B(L; J_i \to J_f) = \left|\sum_{K_i, K_f} c_f^*(K_f)\, c_i(K_i)\, \sqrt{g_{\mathrm{Alaga}}}\, M(K_i, K_f)\right|^2, \qquad I_\gamma \propto E_\gamma^{2L+1} B(L),
$$
with normalized branching fractions $f_r = I_r / \sum_s I_s$ satisfying $\sum_r f_r = 1$.

**First-Principles $^{64}\mathrm{Ge}$ Rotor & Coriolis Parameterization (`ge64_default_config`):**
1. From the yrast $2_1^+$ level energy $E(2_1^+) = 901.5\text{ keV}$, `derive_rotational_inertia_A` computes the rotational inertial parameter
   $$
   A_{\mathrm{rot}} = \frac{\hbar^2}{2\mathcal{I}} = \frac{E(2_1^+)}{2(2+1)} = \frac{901.5}{6} = 150.25\text{ keV}.
   $$
2. From a common octupole bandhead $E^{\mathrm{head}} = 1768.0\text{ keV}$ at $J = 3$, `derive_rotational_band_energies` evaluates $E_K(J) = E_K^{\mathrm{head}} + A_{\mathrm{rot}}[J(J+1) - K^2]$, yielding $E_{K=0}(3) = 3571.0\text{ keV}$ and $E_{K=1}(3) = 3420.75\text{ keV}$ (splitting $E_0 - E_1 = A_{\mathrm{rot}} = 150.25\text{ keV}$).
3. With intrinsic recoil matrix element $j_+ = 1.0$, `derive_coriolis_coupling` yields $V_{\mathrm{Cor}} = A_{\mathrm{rot}} j_+ = 150.25\text{ keV}$, so $b = V_{\mathrm{Cor}}\sqrt{3\cdot 4} = \sqrt{12}\,A_{\mathrm{rot}}$ and $r = \sqrt{\delta^2 + b^2} = \sqrt{\frac{1}{4} + 12}\,A_{\mathrm{rot}} = \frac{7}{2}A_{\mathrm{rot}}$. Exact diagonalization gives eigenvalues $\lambda_- = 2970.0\text{ keV}$, $\lambda_+ = 4021.75\text{ keV}$ and **exact rational mixing weights**
   $$
   |c_0|^2 = \frac{r - \delta}{2r} = \frac{3}{7} \approx 0.4286, \qquad |c_1|^2 = \frac{r + \delta}{2r} = \frac{4}{7} \approx 0.5714.
   $$
4. Transition energies $E_\gamma = E_{\mathrm{init}} - E_{\mathrm{final}}$ are computed directly from final nuclear level energies ($901.5,\ 1579.2,\ 2053.0,\ 0.0\text{ keV}$), giving $E1$ branching ratios $\mathrm{BR}(3_1^-\to 2_1^+) = 93.67\%$, $\mathrm{BR}(3_1^-\to 2_2^+) = 6.33\%$ and $E3$ reduced strength $B_{\mathrm{eff}}(E3; 3_1^-\to 0_1^+) = \frac{3}{7}\cdot\frac{1}{7} = \frac{3}{49} \approx 0.061224$.

---

## 3. Analytical Derivations — R4: Metriplectic HFB on $\mathfrak{so}(2N,\mathbb{R}) \cong \mathfrak{k}_{\mathrm{PH}}$ (`ge64_metriplectic_hfb.jl`)

### 3.1 Majorana-to-Nambu Lie-Algebra Isomorphism $\mathfrak{so}(2N,\mathbb{R}) \cong \mathfrak{k}_{\mathrm{PH}}$

Define the unitary Majorana-to-Nambu transformation and particle-hole swap matrix on $\mathbb{C}^{2N}$:
$$
\Omega_M = \frac{1}{\sqrt{2}}\begin{pmatrix} I_N & i I_N \\ I_N & -i I_N \end{pmatrix}, \qquad \Sigma_x = \begin{pmatrix} 0 & I_N \\ I_N & 0 \end{pmatrix}, \qquad \Omega_M^\dagger \Omega_M = I_{2N}, \quad \Sigma_x \overline{\Omega_M} = \Omega_M.
$$
Let $\mathfrak{k}_{\mathrm{PH}} := \{ X \in M_{2N}(\mathbb{C}) \mid X^\dagger = X,\ \Sigma_x \overline{X}\Sigma_x = -X \}$ be the real vector space of Hermitian, particle-hole-odd Nambu operators. The linear map
$$
\Phi_{\mathrm{Maj}}(B) := \Omega_M (i B)\Omega_M^\dagger, \qquad \Phi_{\mathrm{Maj}}^{-1}(X) = -i\,\Omega_M^\dagger X \Omega_M
$$
is a **Lie-algebra isomorphism** $(\mathfrak{so}(2N,\mathbb{R}), [\cdot,\cdot]) \xrightarrow{\sim} (\mathfrak{k}_{\mathrm{PH}}, -i[\cdot,\cdot])$:
1. $B^T = -B \implies (iB)^\dagger = iB \implies \Phi_{\mathrm{Maj}}(B)^\dagger = \Phi_{\mathrm{Maj}}(B)$.
2. Using $\Sigma_x \overline{\Omega_M} = \Omega_M$ and $\overline{iB} = -iB$, $\Sigma_x \overline{\Phi_{\mathrm{Maj}}(B)} \Sigma_x = \Omega_M (-iB)\Omega_M^\dagger = -\Phi_{\mathrm{Maj}}(B)$.
3. $-i[\Phi_{\mathrm{Maj}}(B_1), \Phi_{\mathrm{Maj}}(B_2)] = -i\,\Omega_M (i B_1)(i B_2) - (iB_2)(iB_1)\Omega_M^\dagger = \Omega_M i [B_1, B_2]\Omega_M^\dagger = \Phi_{\mathrm{Maj}}([B_1, B_2])$.
4. For any $Q \in \mathrm{O}(2N, \mathbb{R})$ ($Q Q^T = I_{2N}$), $U := \Omega_M Q \Omega_M^\dagger \in \mathrm{U}(2N)$ is PH-even ($\Sigma_x \overline{U}\Sigma_x = U$) and satisfies $U \Phi_{\mathrm{Maj}}(B) U^\dagger = \Phi_{\mathrm{Maj}}(Q B Q^T)$.

### 3.2 Fermi–Dirac / Logit Cone Parameterization $R(K)$ and Real-Schur $\tanh(K/2)$

Any strictly interior mixed Nambu density matrix $R \in \mathcal{M}_{2N}^{\mathrm{PH}}$ ($0 < R < I_{2N}$, $R^\dagger = R$, $\Sigma_x \overline{R}\Sigma_x = I_{2N} - R$) is parameterized without constraints by a real skew-symmetric natural parameter $K \in \mathfrak{so}(2N, \mathbb{R})$:
$$
A(K) = \Phi_{\mathrm{Maj}}(K) \in \mathfrak{k}_{\mathrm{PH}}, \qquad E(K) := e^{-A(K)}, \qquad R(K) := (I_{2N} + e^{-A(K)})^{-1}.
$$
Because $A(K) \in \mathfrak{k}_{\mathrm{PH}}$, $E^\dagger = E$ and $(\Sigma_x \overline{E}\Sigma_x)E = e^{+A(K)} e^{-A(K)} = I_{2N}$, which algebraically forces:
- **Hermiticity**: $R(K)^\dagger = (I + E^\dagger)^{-1} = R(K)$;
- **Particle-hole complementarity**: $\Sigma_x \overline{R}\Sigma_x = (I + \Sigma_x \overline{E}\Sigma_x)^{-1} = (I + E^{-1})^{-1} = E(I + E)^{-1} = I - R$;
- **Trace & spectrum**: Using the scalar identity $\sigma(\alpha) := (1 + e^{-\alpha})^{-1} = \frac{1}{2}(1 + \tanh(\alpha/2)) \in (0, 1)$, if $K = Q\,\mathrm{blockdiag}\begin{pmatrix} 0 & \theta_m \\ -\theta_m & 0 \end{pmatrix}Q^T$ ($Q \in \mathrm{O}(2N,\mathbb{R})$) is the real Schur decomposition of $K$, then $G(K) := \tanh(K/2) = Q\,\mathrm{blockdiag}\begin{pmatrix} 0 & \tanh(\theta_m/2) \\ -\tanh(\theta_m/2) & 0 \end{pmatrix}Q^T \in \mathfrak{so}(2N,\mathbb{R})$ has $\|G(K)\|_2 < 1$, and
  $$
  R(K) = \frac{1}{2}\big(I_{2N} + \Omega_M (i G(K))\Omega_M^\dagger\big) = \mathcal{R}_{\mathrm{Maj}}(G(K)), \qquad \mathrm{Tr}(R(K)) = N, \qquad 0 < R(K) < I_{2N}
  $$
  **by construction** for every finite $K \in \mathfrak{so}(2N, \mathbb{R})$, eliminating all ad-hoc Hermiticity/PH projections, `qr(U).Q` re-orthogonalizations, eigenvalue clamping, and early-break guardrails.

### 3.3 Exact Real-Schur BKM Mobility $\mathcal{J}_K$, Gram-Projected GENERIC Laws, & Dual-BKM Bregman/Newton Pullback

For the Nambu von Neumann entropy $S(R) = -\mathrm{Tr}\big(R \ln R + (I - R)\ln(I - R)\big)$, the gradient at $R(K) = (I + e^{-A(K)})^{-1}$ is simply $\nabla_R S(R) = -A(K)$. Differentiating $R(K)$ along $\dot{K} \in \mathfrak{so}(2N,\mathbb{R})$ gives $\dot{R} = \Omega_M (i\,\mathcal{J}_K[\dot{K}])\Omega_M^\dagger$ (since `bkm_mobility_schur` evaluates $\mathcal{J}_K = D_K \sigma(K) = \frac{1}{2} D_K \tanh(K/2)$).

In the real Schur basis $Q$ where $K$ is block-diagonal with $2\times 2$ skew blocks $K_a = \begin{pmatrix} 0 & \theta_a \\ -\theta_a & 0 \end{pmatrix}$, each $2\times 2$ block $B = (Q^T X Q)_{ab}$ decomposes into complex-commuting ($B_+$) and anticommuting ($B_-$) components:
$$
B_+ = \frac{1}{2}\begin{pmatrix} b_{11}+b_{22} & b_{12}-b_{21} \\ -(b_{12}-b_{21}) & b_{11}+b_{22} \end{pmatrix}, \qquad B_- = \frac{1}{2}\begin{pmatrix} b_{11}-b_{22} & b_{12}+b_{21} \\ b_{12}+b_{21} & -(b_{11}-b_{22}) \end{pmatrix},
$$
on which the Bogoliubov–Kubo–Mori (BKM) Fréchet operator acts purely in $\mathbb{R}^{2N\times 2N}$ via divided differences $\phi(x, y) = \frac{\sigma(x) - \sigma(y)}{x - y} > 0$:
$$
(\mathcal{J}_K[X])_{ab}^{\mathrm{Schur}} = \phi(\theta_a, \theta_b)\, B_+ + \phi(\theta_a, -\theta_b)\, B_-
$$
(with Taylor-regularized diagonal limit $\phi(x, x) = \sigma(x)(1-\sigma(x)) > 0$). Thus $\mathcal{J}_K : \mathfrak{so}(2N,\mathbb{R}) \to \mathfrak{so}(2N,\mathbb{R})$ is strictly positive-definite and self-adjoint with respect to the Frobenius inner product $\langle X, Y\rangle_{\mathrm{F}} = \mathrm{Tr}(X^T Y)$.

Given constraint operators $\{B_\mu\}_{\mu=1}^m \subset \mathfrak{so}(2N,\mathbb{R})$ (e.g., $B_{\mathrm{bare}}(K), B_p, B_n$), solving the symmetric positive-definite $m\times m$ Gram system
$$
G_{\mu\nu} = \langle B_\mu, \mathcal{J}_K[B_\nu] \rangle_{\mathrm{F}}, \qquad \sum_{\nu=1}^m G_{\mu\nu} \lambda_\nu = \langle B_\mu, \mathcal{J}_K[K] \rangle_{\mathrm{F}},
$$
defines $K_\perp := K - \sum_{\nu=1}^m \lambda_\nu B_\nu$ and the dissipative vector field $\dot{K}_{\mathrm{diss}} = -\gamma_{\mathrm{metric}} K_\perp \in \mathfrak{so}(2N,\mathbb{R})$, yielding:
- **First Law (Exact Constraint Conservation)**: $\dot{C}_\mu = \langle B_\mu, \mathcal{J}_K[\dot{K}_{\mathrm{diss}}] \rangle_{\mathrm{F}} = 0$ for all $\mu = 1,\dots,m$;
- **Second Law (Non-Negative Entropy Production)**: $\dot{S}_{\mathrm{diss}} = \langle -K, \mathcal{J}_K[\dot{K}_{\mathrm{diss}}] \rangle_{\mathrm{F}} = \gamma_{\mathrm{metric}} \langle K_\perp, \mathcal{J}_K[K_\perp] \rangle_{\mathrm{F}} \ge 0$.

**Dual-BKM Legendre Duality & Bregman/Newton Constraint-Manifold Pullback (`bkm_newton_manifold_project`):**
Under the strictly convex cumulant potential (dual free-entropy Legendre potential) on $\mathfrak{so}(2N,\mathbb{R})$,
$$
\psi(K) = \frac{1}{2}\mathrm{Tr}\,\ln\!\big(I_{2N} + e^{A(K)}\big) = \sum_{m=1}^N \ln\!\left(2\cosh\frac{\theta_m}{2}\right) + \text{const},
$$
the expectation parameter $R(K) = (I_{2N} + e^{-A(K)})^{-1}$ is the Legendre-dual variable to the natural parameter $K$ (since $\psi^*(R) = -S(R)$), and the Jacobian of the linear constraint functionals $c_\mu(K) := \mathrm{Re}\,\mathrm{Tr}(C_\mu R(K))$ along $K \mapsto K - \sum_\nu \lambda_\nu B_\nu$ is **exactly** the negative BKM Gram matrix:
$$
\frac{\partial c_\mu}{\partial \lambda_\nu}\Big|_{K} = -\mathrm{Re}\,\mathrm{Tr}\!\left(\Phi_{\mathrm{Maj}}(B_\mu)\,\Omega_M(i\,\mathcal{J}_K[B_\nu])\Omega_M^\dagger\right) = -\langle B_\mu, \mathcal{J}_K[B_\nu]\rangle_{\mathrm{F}} = -G_{\mu\nu}(K).
$$
`bkm_newton_manifold_project` iterates Newton steps $\lambda^{(k+1)} = \lambda^{(k)} + G(K^{(k)})^{-1}\big(c(K^{(k)}) - c_{\mathrm{target}}\big)$ along $\mathrm{span}(B_\nu) \subset \mathfrak{so}(2N,\mathbb{R})$, computing the exact Bregman / relative-entropy projection onto the discrete constraint manifold $\{K \in \mathfrak{so}(2N,\mathbb{R}) \mid \mathrm{Re}\,\mathrm{Tr}(C_\mu R(K)) = c_{\mu,\mathrm{target}}\}$ to machine tolerance ($\le 10^{-14}$), eliminating finite-$\Delta t$ drift of curved expectation invariants during dissipative integration.

**Grand-Canonical Fermi–Dirac Thermal Initial State (Experiment 1):**
Rather than ad-hoc state interpolation, Experiment 1 in `run_metriplectic_suite` initializes the mixed interior Nambu state directly as the grand-canonical Fermi–Dirac thermal HFB equilibrium at temperature $T_{\mathrm{init}} = 0.65\text{ MeV}$ generated by the cranked generalized Hamiltonian `st_crank.H_gen`:
$$
K_{\mathrm{thermal}} = -\frac{1}{T_{\mathrm{init}}}\,\Phi_{\mathrm{Maj}}^{-1}(H_{\mathrm{gen}}^{\mathrm{crank}}) \in \mathfrak{so}(2N,\mathbb{R}),
$$
pulled back onto the exact particle-number constraint manifold via `bkm_newton_manifold_project` for $[B_p, B_n]$ with trace targets derived from the particle-hole number operator identity $O_q = \mathrm{diag}(P_q, -P_q)$:
$$
\mathrm{Tr}(O_q R) = \sum_{i \in I_q} \big(\rho_{ii} - (1 - \rho_{ii})\big) = 2\langle N_q\rangle - |I_q| = 2 N_q^{\mathrm{target}} - |I_q| \qquad (q \in \{p, n\}).
$$
Across 60 symmetric Strang + implicit midpoint steps in $^{64}\mathrm{Ge}$ ($N=44$), this achieves $E_{\mathrm{HFB}}(0) = -23.223266\text{ MeV}$, $\max|\Delta E_{\mathrm{HFB}}| = 4.215\times 10^{-5}\text{ MeV}$, $\max|\Delta N_p| = 6.09\times 10^{-10}$, $\max|\Delta N_n| = 2.79\times 10^{-10}$, $\max\mathrm{ph\_err} = 3.33\times 10^{-16}$, $\max\mathrm{herm\_err} = 8.31\times 10^{-16}$, and strictly monotone entropy growth $S_{\mathrm{ent}}: 8.567590 \to 9.025703\text{ nat}$ ($\Delta S = +0.458112\text{ nat}$).

### 3.4 Pure-State $\mathrm{SO}(2N)/\mathrm{U}(N)$ Cayley Retraction (Exp 2) & 2nd-Order Strang + Implicit Midpoint `run_metriplectic_relaxation!`

On the pure-state boundary ($G^T = -G$, $G^2 = -I_{2N} \iff R^2 = R$), $G$ evolves directly on the compact symmetric space $\mathrm{SO}(2N)/\mathrm{U}(N)$ by orthogonal congruence $G \leftarrow Q_{\mathrm{tot}} G Q_{\mathrm{tot}}^T$, using $Q_{\mathrm{rev}} = \exp(\Delta t B_{\mathrm{gen}})$ and the Cayley gradient retraction
$$
A_{\mathrm{cay}} = \frac{1}{4}\Delta t\,\gamma_{\mathrm{open}} [B_{\mathrm{gen}}, G] \in \mathfrak{so}(2N,\mathbb{R}), \qquad Q_{\mathrm{cay}} = (I - A_{\mathrm{cay}})^{-1}(I + A_{\mathrm{cay}}) \in \mathrm{SO}(2N,\mathbb{R}),
$$
since $[H_{\mathrm{gen}}, R] = -\frac{1}{2}\Omega_M [B_{\mathrm{gen}}, G]\Omega_M^\dagger$.

`run_metriplectic_relaxation!` is unified onto the exact same $K \in \mathfrak{so}(2N,\mathbb{R})$ Lie-algebraic engine using a **2nd-order symmetric Strang + implicit midpoint integrator** (`rot_step(dt/2) ∘ diss_midpoint(dt) ∘ rot_step(dt/2)`):
- Each half-step `rot_step(K, dt/2)` evaluates a 2nd-order midpoint Lie-group congruence $K \leftarrow Q_{\mathrm{full}} K Q_{\mathrm{full}}^T$ with $Q_{\mathrm{full}} = \exp\!\big(\frac{\Delta t}{2} B_{\mathrm{rot}}(K_{\mathrm{mid}})\big)$, where $B_{\mathrm{rot}} = B' + \frac{1}{2}\gamma_{\mathrm{rad}}[B_{\mathrm{off}}, G(K)]$ (with zero persistent `U` accumulation and no `qr(U).Q`).
- The full dissipative step evolves $\dot{K}_{\mathrm{diss}} = \dot{K}_{\mathrm{GENERIC}} - \gamma_{\mathrm{open}}\Pi_K[B']$ (projected onto `[B'; B_constraints]` and Schur-basis centralizer $\Pi_K[B']$) via 2nd-order implicit midpoint in $\mathfrak{so}(2N,\mathbb{R})$.
- In the closed conservative regime ($\gamma_{\mathrm{open}} = \gamma_{\mathrm{rad}} = 0$), every midpoint and step evaluation of the dissipative update is pulled back onto the exact constraint manifold via `bkm_newton_manifold_project` for `[H_prime; constraints]`, preserving Hermiticity, PH complementarity, $\mathrm{Tr}(R)=N$, and linear/expectation constraints to machine precision without clamping or early-break guardrails.

---

## 4. Complete Lean 4 $\leftrightarrow$ Julia/Python Correspondence Matrix

All Lean 4 theorems below are wired through `UnifiedKreinHFB.lean`, verified by `UnifiedKreinHFBAcceptanceCheck.lean` (`lake env lean -D warningAsError=true`), contain zero `sorry`/`admit`, and depend exclusively on standard axioms `[propext, Classical.choice, Quot.sound]`.

### 4.1 R2: Horizon Scattering (`andreev_klein_hawking_horizon_gb10.jl` $\leftrightarrow$ `HorizonScatteringProofs.lean` + Core)

| Numerical Component (`andreev_klein_hawking_horizon_gb10.jl`) | Formal Lean 4 Counterpart (`UnifiedKreinHFB/`) | Verified Mathematical Content |
|---|---|---|
| `solve_bdg_eigenvector(E, Delta)` | `HorizonScatteringProofs.bdgMatrix_sq`, `bdg_coherence_eigenvector_unitarity` | $H_{\mathrm{BdG}}^2 = (\xi^2+\Delta^2)I_2$, $u v = \Delta/(2E)$, $u^2-v^2 = \xi/E$, $(u^2-v^2)^2+4u^2v^2 = 1$ |
| `solve_btk_scattering(E, Delta, Z)` (sub-gap $\gamma(E)$) | `HorizonScatteringProofs.andreev_subgap_reflection_unitary` | Sub-gap coherence $|\gamma(E)|^2 = 1$ for $E^2 \le \Delta^2$ |
| `beenakker_abs_matrix`, `sns_secular_function`, `solve_sns_abs` | `HorizonScatteringProofs.sns_beenakker_abs_dispersion` | $\det M_{\mathrm{ABS}} = e^{-2i\alpha}\det(e^{i\alpha}I_2 - e^{-i\alpha}U_\varphi)$, real phase-removed determinant $4(\cos^2\alpha - (1-\tau\sin^2(\varphi/2)))$, dispersion $E^2 = \Delta^2(1-\tau\sin^2(\varphi/2))$ |
| `solve_dirac_step_klein(E_inc, M_star, V_0)` | `HorizonScatteringProofs.kleinKappa`, `diracCurrent1D_eq`, `dirac_step_klein_continuity_and_current`; `DiracNuclearMatter.dirac_block_schur_upper_lower` | Exact $+M^*$ denominator in $\kappa_K$, $\psi_{\mathrm{inc}}+\psi_{\mathrm{refl}}=\psi_{\mathrm{trans}}$, $j_{\mathrm{inc}}+j_{\mathrm{refl}}=j_{\mathrm{trans}}$, causal $|r|^2+T_{\mathrm{Klein}}=1$, negative-Krein superradiant $|r_{\mathrm{sr}}|^2-|T_{\mathrm{sr}}|=1$ |
| `solve_su11_superradiance`, `solve_su11_multistep`, `solve_kg_superradiant_step` | `HorizonScatteringProofs.su11_generator_krein_skew`, `su11_transfer_flux_identity` | $G^\dagger J + J G = 0$, $\mathrm{Tr}(G)=0$, and $M^\dagger J M = J \iff |\alpha|^2 - |\beta|^2 = 1 \iff \det M = 1$ |
| `solve_jackiw_rebbi_lattice(...)` | `HorizonScatteringProofs.susyDiracHam`, `susyGamma5`, `susyDirac_chiral_anticomm`, `susyDirac_zero_mode_chiral` | Rectangular $(m\times n)$ SUSY Dirac $\{H,\Gamma_5\}=0$, $\Gamma_5^2=I$, $H^2=\mathrm{diag}(DD^\dagger, D^\dagger D)$, zero-mode chirality $\langle\Psi_0|\Gamma_5|\Psi_0\rangle = -1$ |
| `verify_weyl_pivot_bruhat_crossing(...)` | `HorizonScatteringProofs.weyl_pivot_escapes_bruhat_wall`, `so2_bruhat_crossing_pivot`; `UnifiedHorizonFusion.bruhat_wall_iff_neg_one_eigenvalue`; `ParaKahlerCayleyTwistor.cayley_preserves_form`, `bruhat_neg_one_unreachable_so2` | Involution pivot $W_p$ escapes `BruhatWall` into `OpenBruhatCell`, chart-transition identity $W_p(1-X_p)(1+X_p)^{-1}=(1-X)(1+X)^{-1}$, and $\mathrm{SO}(2)$ crossing at $R(\pi)=-I_2$ |

### 4.2 R3: Alaga Rule & Coriolis Mixing (`alaga_rule.py` $\leftrightarrow$ `AlagaWignerEckart.lean`)

| Numerical Component (`alaga_rule.py`) | Formal Lean 4 Counterpart (`UnifiedKreinHFB/AlagaWignerEckart.lean`) | Verified Mathematical Content |
|---|---|---|
| `alaga_geometric_factor_exact(..., L=1, include_K0_symmetrization=False)` | `AlagaWignerEckart.alagaE1Sq` | Exact rational $E1$ squared CG coefficients $\langle J_i K_i; 1, K_f-K_i \mid J_f K_f\rangle^2 \in \mathbb{Q}$ |
| `alaga_geometric_factor_exact(..., L=1, include_K0_symmetrization=True)` | `AlagaWignerEckart.alagaE1SymmSq` | Exact Bohr–Mottelson $K=0$ XOR factor $2$ when $(K_i = 0) \neq (K_f = 0)$ |
| `test_cg_sum_rules_integer_and_half_integer` ($L=1$) | `AlagaWignerEckart.alagaE1_sum_rule_dK0`, `alagaE1_sum_rule_dK_pm1` | $\sum_{J_f \in \{J_i-1, J_i, J_i+1\}} \langle J_i K_i; 1, q \mid J_f, K_i+q\rangle^2 = 1$ for all $J_i \ge 1, |K_i|\le J_i, q \in \{0,\pm 1\}$ |
| Selection rules ($|J_i-L|\le J_f \le J_i+L$, $|K|\le J$, $|\Delta K|\le L$) | `AlagaWignerEckart.alaga_selection_rule_zero` | Vanishing outside selection rules |
| $^{64}\mathrm{Ge}$ $3_1^-$ benchmark (`3.00` bare / `6.00` BM vs. `1.50` legacy bug) | `AlagaWignerEckart.alagaE1_ge64_values` | Exact rational checks: $1/7$, $1/21$, ratio $3$ and $6$, $3/7$, $4/7$, $2/7$, $3/14$, $5/12$, $15/28$, $5/14$, and $E1$ zeroes |
| `derive_rotational_inertia_A`, `derive_rotational_band_energies`, `derive_coriolis_coupling`, `coriolis_two_band_mixing`, `compute_branching_ratios` | `AlagaWignerEckart.coriolis_two_band_mixing_laws`, `coriolisMatrix_eigen_eq`, `branchingFractions` | $\lambda_-+\lambda_+ = E_0+E_1$, $\lambda_-\lambda_+ = E_0 E_1 - b^2$, $H v = \lambda_- v$, $c_0^2+c_1^2=1$, degenerate/strong-coupling $1/2$ limit, $\sum_i f_i = 1$ |

### 4.3 R4: Metriplectic HFB (`ge64_metriplectic_hfb.jl` $\leftrightarrow$ `MetriplecticLieKuboMori.lean` + Core)

| Numerical Component (`ge64_metriplectic_hfb.jl`) | Formal Lean 4 Counterpart (`UnifiedKreinHFB/`) | Verified Mathematical Content |
|---|---|---|
| `majorana_to_nambu_matrix`, `majorana_skew_to_nambu`, `nambu_to_majorana_skew` | `DissipativeMajoranaKrein.{sigmaX, majoranaToNambu}`, `MetriplecticLieKuboMori.{IsPHOddHerm, phOddOfMajoranaSkew, majoranaSkewOfPHOdd, phOddOfMajoranaSkew_isPHOddHerm, majoranaSkewOfPHOdd_bijection}` | Exact bijection $\mathfrak{so}(2N,\mathbb{R}) \cong \mathfrak{k}_{\mathrm{PH}}$ |
| `nambu_of_majorana_cov`, `majorana_cov_of_nambu` | `DissipativeMajoranaKrein.{nambuOfMajorana, majorana_covariance_nambu_equiv}`, `FourLevelHFBKrein.nambu_of_majorana_pure_iff`, `MetriplecticLieKuboMori.nambuOfMajorana_eq_phOdd` | Hermiticity, PH complementarity $\Sigma_x\overline{R}\Sigma_x = I-R$, and pure-state idempotence $R^2=R \iff G^2=-I$ |
| Reversible step `Q_rev * K * Q_rev'` & Lie bracket | `MetriplecticLieKuboMori.{phOdd_lie_bracket_iso, phOdd_unitary_orbit}` | $-i[H, A] \leftrightarrow [B, K]$ and $U \Phi_{\mathrm{Maj}}(K) U^\dagger = \Phi_{\mathrm{Maj}}(Q K Q^T)$ |
| `nambu_from_majorana_log(K)` ($R(K) = (I + e^{-A(K)})^{-1}$, $G(K) = \tanh(K/2)$) | `MetriplecticLieKuboMori.{fermiDirac_preserves_herm_and_ph, fermiDirac_scalar_interior, fermiDirac_scalar_ph, fermiDirac_scalar_tanh}` | $R^\dagger = R$, $\Sigma_x\overline{R}\Sigma_x = I-R$, $R(1-R)=R E R$, $(1+e^{-\alpha})^{-1} = \frac{1}{2}(1+\tanh(\alpha/2)) \in (0,1)$ |
| `bkm_gram_project_flow`, `bkm_newton_manifold_project` & Exp 1 / `run_metriplectic_relaxation!` | `MetriplecticLieKuboMori.{bkm_projected_flow_laws, bkm_schur_metriplecticSystem, bkm_schur_metriplecticSystem_laws}`, `FourLevelHFBKrein.morrison_first_and_second_law`, `AlignmentBridge.{metriplectic_entropy_via_onsager, complexNambu_pure_metriplectic_obstruction}` | Exact First Law $\langle B_\mu, \mathcal{J}_K[\dot{K}_{\mathrm{diss}}]\rangle_{\mathrm{F}} = 0$, Second Law $\dot{S} = \gamma\langle K_\perp, \mathcal{J}_K[K_\perp]\rangle_{\mathrm{F}} \ge 0$, dual-BKM Bregman/Newton constraint pullback, and spectral commutator obstruction $[R,[R,\nabla S]]=0$ for pure $R^2=R$ |
| Exp 2 Cayley retraction $Q_{\mathrm{cay}} = (I-A_{\mathrm{cay}})^{-1}(I+A_{\mathrm{cay}})$ | `DissipativeMajoranaKrein.{krein_cayley_conjugation_laws, cayley_differential_identity}`, `AlignmentBridge.sec7_kreinCayley_unitary` | Orthogonality $Q_{\mathrm{cay}}^T Q_{\mathrm{cay}} = I$, pure-orbit preservation, and differential identity |

---

## 5. Explicitly Documented Analytical, Discretization, & Verification Boundaries

To leave **zero unstated gaps** between the formal Lean 4 proofs and the numerical implementations:

1. **Finite-Dimensional Algebraic Core vs. Continuum / Infinite-Volume Limits (R2)**:
   - `HorizonScatteringProofs.susyDirac_chiral_anticomm` and `susyDirac_zero_mode_chiral` prove exact chiral anticommutation $\{H, \Gamma_5\} = 0$ and zero-mode chirality for **any** finite rectangular $(m\times n)$ operator $D$.
   - Convergence of the bulk gap $E_{\mathrm{gap}} \to M_0$ as $L \to \infty$ and $\Delta x \to 0$, and $L^2$-convergence of the lattice zero mode $v_0$ to $\mathrm{sech}^{M_0\xi/(\hbar c)}(x/\xi)$, are continuum/asymptotic discretization limits verified numerically in `solve_jackiw_rebbi_lattice` ($N_{\mathrm{lat}} = 81 \to 161$, $L = 10 \to 20\text{ fm}$), not continuum PDE theorems in Lean.
   - Similarly, `su11_generator_krein_skew` and `su11_transfer_flux_identity` prove the Lie-algebraic and group-manifold invariants; the continuous ODE $\frac{d}{dz}M(z) = G M(z)$ is solved in Julia via `Base.exp` / ordered step products `solve_su11_multistep`.

2. **General-$L$ Racah Sum vs. Closed-Form $L=1$ Dipole Proofs (R3)**:
   - `alaga_rule.py` computes exact rational (`Fraction`) squared Clebsch–Gordan coefficients for **all** multipolarities $L \ge 0$ and **all** integer and half-integer spins via Racah's factorial sum, plus $N_K \times N_K$ Coriolis `np.linalg.eigh` diagonalization and $E_\gamma^{2L+1}$ phase space.
   - `AlagaWignerEckart.lean` formalizes the closed-form $L=1$ ($E1$) rational formulas, selection rules, sum rules over $J_f \in \{J_i-1, J_i, J_i+1\}$, $^{64}\mathrm{Ge}$ numerical benchmarks, and exact $2\times 2$ Coriolis diagonalization (`coriolis_two_band_mixing_laws`). Arbitrary-$L$ factorial combinatorics and $N_K \ge 3$ numerical eigensolvers remain outside the Lean kernel proof.

3. **Continuous-Time Lie-Algebraic Conservation vs. Discrete Floating-Point Time Stepping & Non-Commuting Hamiltonians (R4)**:
   - `MetriplecticLieKuboMori.lean` proves **exact continuous-time** tangent-space conservation (`bkm_projected_flow_laws`) for any symmetric PSD metric $M$, **exact algebraic** Hermiticity and PH complementarity of $R(K) = (I + e^{-A(K)})^{-1}$, and scalar Fermi–Dirac/$\tanh$ spectrum bounds.
   - In `ge64_metriplectic_hfb.jl`:
     - **Structural invariants** ($R^\dagger = R$, $\Sigma_x\overline{R}\Sigma_x = I - R$, $\mathrm{Tr}(R) = N$, $0 < R < I$, and $R^2=R$ in Exp 2) hold to IEEE-754 machine precision ($\sim 10^{-14}$) at every discrete step by construction via $K \mapsto G(K) \mapsto R(K)$.
     - **Discrete constraint-manifold preservation**: `run_metriplectic_relaxation!` uses 2nd-order symmetric Strang splitting (`rot_step(dt/2) ∘ diss_midpoint(dt) ∘ rot_step(dt/2)`) with implicit midpoint + dual-BKM Bregman/Newton pullback (`bkm_newton_manifold_project`) in the closed conservative regime, keeping dissipative constraint drift $\le 10^{-14}$ and state-dependent HFB energy drift at $O(\Delta t^2)$ ($\sim 10^{-5}\text{ MeV}$ in Exp 1).
     - **Reversible non-commuting observables**: Gram projection and `bkm_newton_manifold_project` enforce exact conservation along the **dissipative** flow; along the **reversible** unitary step $Q_{\mathrm{rev}} = \exp(\Delta t B_H)$, an observable $C_\mu$ is conserved if and only if $[H, C_\mu] = 0$ (e.g., $\langle N_p\rangle, \langle N_n\rangle$ are conserved when $\Delta = 0$ and $h$ is number-conserving, whereas a paired HFB Hamiltonian with $\Delta \neq 0$ rotates particle numbers via Bogoliubov quasiparticle mixing).
     - **Boundary limitation**: `majorana_log_of_cov(G)` requires $\|G\|_2 < 1$ (strict interior cone); pure boundary states ($G^2 = -I_{2N}$) are handled seamlessly by the $\mathrm{SO}(2N)/\mathrm{U}(N)$ congruence solver (Exp 2).

4. **Domain Side-Conditions**:
   - `weyl_pivot_escapes_bruhat_wall` requires `(2 : K) ≠ 0` (characteristic $\neq 2$).
   - `dirac_step_klein_continuity_and_current` requires `κ_K ≠ -1` for the negative-Krein superradiant branch (where $r_{\mathrm{sr}} = (\kappa_K - 1)/(\kappa_K + 1)$ has a pole); `solve_dirac_step_klein` requires $|E_{\mathrm{inc}} - V_0 + M^*| > 10^{-14}$.
   - `solve_kg_superradiant_step` requires $k \neq q$ ($V_0 \neq 2\omega$).

5. **End-to-End Verification Status**:
   - **Lean 4 (`stable-consumer/`)**: `lake build -q --log-level=info` and `lake env lean -D warningAsError=true UnifiedKreinHFBAcceptanceCheck.lean` pass with zero errors, zero warnings, zero `sorry`, and strictly standard axioms `[propext, Classical.choice, Quot.sound]` across all 13 `UnifiedKreinHFB.*` modules.
   - **R2 (`ge64-model/`)**: `julia andreev_klein_hawking_horizon_gb10.jl` (`ALL_HORIZON_SCATTERING_CHECKS_PASSED`) and `julia test_andreev_klein_horizon.jl` (`212/212` pass) both pass cleanly.
   - **R3 (`ge64-model/`)**: `python3 alaga_rule.py` and `python3 -m unittest test_alaga_rule.py -v` (`10/10` pass) both pass cleanly.
   - **R4 (`ge64-model/`)**: `julia ge64_metriplectic_hfb.jl`, `julia test_metriplectic_structure_preserving.jl` (`215/215` pass), and `julia test_spectral_peirce_relaxation.jl` (`17/17` pass) all pass cleanly.
