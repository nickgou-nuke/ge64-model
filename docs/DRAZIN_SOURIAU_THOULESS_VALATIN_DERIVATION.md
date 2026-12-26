# Symplectic Index-2 Drazin Radical, Souriau 2-Cocycle, and Thouless–Valatin Inertia over an Arbitrary Field

## Scope and Characteristic-Separation Convention

This document derives the algebraic bridge connecting the **index-2 symplectic Drazin radical** $N_{\text{rad}} = M Q_{\text{rad}}$, **Souriau's symplectic 2-cocycle** $\Theta$ and affine coadjoint 1-cocycle $\theta$, the **Thouless–Valatin inertia tensor** $\mathcal{I}_{ab} = \omega(N_{\text{rad}} u_a, u_b)$, **hyperpower subspace invariance**, and **Dikin ellipsoid flatness** over an **arbitrary field** $\Bbbk$ (and, for purely ring-theoretic hyperpower and projector identities, over an arbitrary commutative ring $\Bbbk$ or associative ring $R$).

Throughout, we explicitly separate **characteristic-free results** from statements requiring $\operatorname{char}(\Bbbk) \neq 2$:

| Hypothesis / Formula | Characteristic Regime | Reason |
|---|---|---|
| Alternating $\omega(x,x)=0$ ($\forall x \in V$) $\implies$ skew-symmetric $\omega(x,y) = -\omega(y,x)$ | **Arbitrary $\Bbbk$** (including $\operatorname{char}(\Bbbk)=2$) | Expanding $\omega(x+y, x+y) = 0$ gives $\omega(x,y)+\omega(y,x)=0$ without dividing by $2$. |
| Index-2 Drazin splitting, $N_{\text{rad}}^2 = 0$, $\mathcal{I}_{ab} = \mathcal{I}_{ba}$, contamination invariance, parabolic flow $\Phi(t) = I + t N_{\text{rad}}$, Souriau 2-cocycle identity, group 1-cocycle law, hyperpower invariance | **Arbitrary $\Bbbk$** | Only ring operations, bilinearity, alternating $\omega$, and the Lie/group action identities are used. |
| Reciprocity $\mathcal{I}\cdot \operatorname{diag}(\mu_a) = I$ (for $\mu_a \neq 0$) | **Arbitrary field $\Bbbk$** | Uses multiplicative inverses $\mu_a^{-1} \in \Bbbk^\times$. |
| Matrix transpose converse $J^T = -J \implies \omega_J(x,x) := x^T J x = 0$ | **$\operatorname{char}(\Bbbk) \neq 2$** | $x^T J x = - x^T J x \implies 2(x^T J x) = 0$; in $\operatorname{char}(\Bbbk)=2$, $J^T = -J = J$ allows nonzero diagonal entries unless alternating ($\operatorname{diag}(J)=0$) is assumed directly. |
| Quadratic moment map $\mu_\xi(x) = \frac{1}{2}\omega(\xi \cdot x, x)$ | **$\operatorname{char}(\Bbbk) \neq 2$** | Requires $\frac{1}{2} \in \Bbbk$. The algebraic Souriau cocycle laws do **not** require $\frac{1}{2}$; only the quadratic Hamiltonian representation of linear symplectic actions does. |

We also distinguish **abstract carrier theorems** (proved for an endomorphism $M \in \operatorname{End}_\Bbbk(V)$ on a symplectic space $(V,\omega)$) from **physical realizations** such as finite-dimensional nuclear Hartree–Fock–Bogoliubov / QRPA stability matrices ($M_{\text{RPA}}$ on $^{64}\text{Ge}$), which require explicit matrix construction and certificate verification.

---

## 1. Index-2 Symplectic Drazin Splitting over an Arbitrary Field $\Bbbk$

### 1.1 Symplectic Space and Infinitesimally Symplectic Index-2 Operator

Let $\Bbbk$ be a field (or commutative ring for the module-level axioms) and $V$ a $\Bbbk$-vector space equipped with a bilinear form $\omega : V \times V \to \Bbbk$ satisfying:

1. **Alternating:** $\omega(x,x) = 0$ for all $x \in V$.
2. **Nondegenerate:** if $\omega(x,y) = 0$ for all $y \in V$, then $x = 0$.

**Lemma 1.1 (Characteristic-free skew-symmetry).** *For every $x, y \in V$, $\omega(x,y) = -\omega(y,x)$.*

*Proof.* By bilinearity and the alternating axiom,
$$0 = \omega(x+y, x+y) = \omega(x,x) + \omega(x,y) + \omega(y,x) + \omega(y,y) = \omega(x,y) + \omega(y,x),$$
hence $\omega(x,y) = -\omega(y,x)$ over every field, including $\operatorname{char}(\Bbbk)=2$. $\square$

Let $M \in \operatorname{End}_\Bbbk(V)$ be:
- **Infinitesimally symplectic** ($\omega$-Hamiltonian):
  $$\omega(Mx, y) + \omega(x, My) = 0 \qquad (\forall x, y \in V),$$
  equivalently $\omega(Mx, y) = -\omega(x, My)$ and $\omega(M^2 x, y) = \omega(x, M^2 y)$;
- **Index-at-most-2 Drazin invertible**, witnessed by $M^D \in \operatorname{End}_\Bbbk(V)$ (`IsDrazinInverse M MD 2`):
  $$M M^D = M^D M, \qquad M^D M M^D = M^D, \qquad M^3 M^D = M^2.$$

By uniqueness of the Drazin inverse (`Index2Drazin.drazin_inverse_unique`), $M^D$ is uniquely determined by $M$. Define the canonical projectors and split operators:
$$P_{\text{core}} := M M^D, \qquad Q_{\text{rad}} := I - P_{\text{core}}, \qquad M_{\text{core}} := M P_{\text{core}}, \qquad N_{\text{rad}} := M Q_{\text{rad}}.$$

### 1.2 Core–Radical Projectors and Fitting Decomposition

**Theorem 1.2 (Index-2 Drazin Projector & Fitting Properties, characteristic-free).**
1. *Idempotence and complementarity:* $P_{\text{core}}^2 = P_{\text{core}}$, $Q_{\text{rad}}^2 = Q_{\text{rad}}$, $P_{\text{core}} + Q_{\text{rad}} = I$, and $P_{\text{core}} Q_{\text{rad}} = Q_{\text{rad}} P_{\text{core}} = 0$.
2. *Commutation and absorption:* $P_{\text{core}} M = M P_{\text{core}}$, $Q_{\text{rad}} M = M Q_{\text{rad}}$, $P_{\text{core}} M^D = M^D P_{\text{core}} = M^D$, and $P_{\text{core}} = M^2 (M^D)^2 = (M^D)^2 M^2$.
3. *Direct-sum split and decoupling:* $M = M_{\text{core}} + N_{\text{rad}}$ with
   $$M_{\text{core}} N_{\text{rad}} = N_{\text{rad}} M_{\text{core}} = 0, \qquad N_{\text{rad}}^2 = 0.$$
4. *Fitting decomposition:*
   $$\operatorname{im}(P_{\text{core}}) = \operatorname{im}(M^2), \qquad \operatorname{im}(Q_{\text{rad}}) = \ker(M^2) = \ker(P_{\text{core}}), \qquad V = \operatorname{im}(M^2) \oplus \ker(M^2),$$
   with $M|_{\operatorname{im}(M^2)}$ invertible with inverse $M^D|_{\operatorname{im}(M^2)}$, $M^D|_{\ker(M^2)} = 0$, and $N_{\text{rad}}|_{\ker(M^2)} = M|_{\ker(M^2)}$ square-zero.

*Proof.*
- $P_{\text{core}}^2 = (M M^D)(M M^D) = M (M^D M M^D) = M M^D = P_{\text{core}}$, whence $Q_{\text{rad}}^2 = I - 2P_{\text{core}} + P_{\text{core}}^2 = I - P_{\text{core}} = Q_{\text{rad}}$ and $P_{\text{core}} Q_{\text{rad}} = P_{\text{core}} - P_{\text{core}}^2 = 0$.
- $P_{\text{core}} M = (M M^D) M = M (M^D M) = M (M M^D) = M P_{\text{core}}$, so $Q_{\text{rad}} M = M Q_{\text{rad}}$. Also $P_{\text{core}} = M (M^D M M^D) = M^2 (M^D)^2 = (M^D)^2 M^2$.
- Since $M^3 M^D = M^2$ and $M M^D = M^D M$, $M^2 Q_{\text{rad}} = M^2 - M^3 M^D = 0$. Thus
  $$N_{\text{rad}}^2 = (M Q_{\text{rad}})(M Q_{\text{rad}}) = M^2 Q_{\text{rad}}^2 = M^2 Q_{\text{rad}} = 0,$$
  and $M_{\text{core}} N_{\text{rad}} = M^2 P_{\text{core}} Q_{\text{rad}} = 0 = N_{\text{rad}} M_{\text{core}}$.
- For every $x \in V$, $x = P_{\text{core}} x + Q_{\text{rad}} x = M^2((M^D)^2 x) + Q_{\text{rad}} x$ with $M^2(Q_{\text{rad}} x) = 0$. Conversely, if $x = M^2 y + z$ with $M^2 z = 0$, then $Q_{\text{rad}}(M^2 y) = M^2 Q_{\text{rad}} y = 0$ and $P_{\text{core}} z = (M^D)^2 M^2 z = 0$, forcing $P_{\text{core}} x = M^2 y$ and $Q_{\text{rad}} x = z$. Hence $\operatorname{im}(M^2) \cap \ker(M^2) = \{0\}$ and $V = \operatorname{im}(M^2) \oplus \ker(M^2)$. On $\operatorname{im}(M^2)$, $M(M^D(M^2 y)) = P_{\text{core}}(M^2 y) = M^2 y$ and $M^D(M(M^2 y)) = M^2 y$. On $\ker(M^2)$, $M^D z = M^D P_{\text{core}} z = 0$. $\square$

### 1.3 Symplectic Orthogonality and Decoupling of the Stability Hessian

Define the **stability Hessian** $\operatorname{stab} : V \times V \to \Bbbk$ by
$$\operatorname{stab}(x, y) := \omega(M x, y).$$

**Theorem 1.3 (Symplectic Core–Radical Orthogonality, characteristic-free).**
*For all $x, y \in V$:*
1. $\omega(P_{\text{core}} x, Q_{\text{rad}} y) = 0$ and $\omega(Q_{\text{rad}} x, P_{\text{core}} y) = 0$.
2. $P_{\text{core}}$ and $Q_{\text{rad}}$ are $\omega$-self-adjoint: $\omega(P_{\text{core}} x, y) = \omega(x, P_{\text{core}} y)$ and $\omega(Q_{\text{rad}} x, y) = \omega(x, Q_{\text{rad}} y)$.
3. Both $M^D$ and $N_{\text{rad}}$ are infinitesimally symplectic:
   $$\omega(M^D x, y) + \omega(x, M^D y) = 0, \qquad \omega(N_{\text{rad}} x, y) + \omega(x, N_{\text{rad}} y) = 0.$$
4. $\operatorname{im}(N_{\text{rad}})$ is $\omega$-isotropic: $\omega(N_{\text{rad}} x, N_{\text{rad}} y) = 0$.
5. $\operatorname{stab}$ is symmetric and decouples orthogonally:
   $$\operatorname{stab}(x,y) = \operatorname{stab}(y,x) = \omega(M_{\text{core}} x, P_{\text{core}} y) + \omega(N_{\text{rad}} x, Q_{\text{rad}} y).$$

*Proof.*
1. Using $P_{\text{core}} = M^2 (M^D)^2$ and $\omega(M^2 a, b) = \omega(a, M^2 b)$,
   $$\omega(P_{\text{core}} x, Q_{\text{rad}} y) = \omega\bigl(M^2 (M^D)^2 x, Q_{\text{rad}} y\bigr) = \omega\bigl((M^D)^2 x, M^2 Q_{\text{rad}} y\bigr) = \omega\bigl((M^D)^2 x, 0\bigr) = 0.$$
   Skew-symmetry gives $\omega(Q_{\text{rad}} x, P_{\text{core}} y) = -\omega(P_{\text{core}} y, Q_{\text{rad}} x) = 0$.
2. Writing $y = P_{\text{core}} y + Q_{\text{rad}} y$ and $x = P_{\text{core}} x + Q_{\text{rad}} x$,
   $$\omega(P_{\text{core}} x, y) = \omega(P_{\text{core}} x, P_{\text{core}} y) = \omega(x, P_{\text{core}} y),$$
   and subtracting from $\omega(x,y)$ yields $\omega(Q_{\text{rad}} x, y) = \omega(x, Q_{\text{rad}} y)$.
3. Since $M^D = P_{\text{core}} M^D$ and $M M^D = P_{\text{core}}$,
   $$\omega(M^D x, y) = \omega(P_{\text{core}} M^D x, y) = \omega(M^D x, M M^D y) = -\omega(M M^D x, M^D y) = -\omega(x, P_{\text{core}} M^D y) = -\omega(x, M^D y).$$
   For $N_{\text{rad}} = M Q_{\text{rad}} = Q_{\text{rad}} M$, $\omega(N_{\text{rad}} x, y) = \omega(M Q_{\text{rad}} x, Q_{\text{rad}} y) = -\omega(Q_{\text{rad}} x, M Q_{\text{rad}} y) = -\omega(x, N_{\text{rad}} y)$ because $\omega(N_{\text{rad}} x, P_{\text{core}} y) = \omega(Q_{\text{rad}} M x, P_{\text{core}} y) = 0$.
4. Setting $y \mapsto N_{\text{rad}} y$ in (3) and using $N_{\text{rad}}^2 = 0$ gives $\omega(N_{\text{rad}} x, N_{\text{rad}} y) = -\omega(x, N_{\text{rad}}^2 y) = 0$.
5. Symmetry: $\operatorname{stab}(x,y) = \omega(Mx, y) = -\omega(x, My) = \omega(My, x) = \operatorname{stab}(y,x)$. Decoupling: expand $Mx = M_{\text{core}} x + N_{\text{rad}} x$ and $y = P_{\text{core}} y + Q_{\text{rad}} y$, noting $\omega(M_{\text{core}} x, Q_{\text{rad}} y) = \omega(P_{\text{core}} Mx, Q_{\text{rad}} y) = 0$ and $\omega(N_{\text{rad}} x, P_{\text{core}} y) = 0$. $\square$

### 1.4 Matrix Realization ($\operatorname{char}(\Bbbk) \neq 2$ Converse)

On $V = \Bbbk^n$ with matrix $J \in \Bbbk^{n \times n}$, define $\omega_J(x,y) := x^T J y$. The Hamiltonian relation $\omega_J(Ax, y) + \omega_J(x, Ay) = 0$ holds for all $x,y$ if and only if $J A + A^T J = 0$.

- If $J^T = -J$, then $\omega_J(x,x) = x^T J x = x^T J^T x = -x^T J x$, so $2\,\omega_J(x,x) = 0$.
- When $\operatorname{char}(\Bbbk) \neq 2$, $2 \neq 0$ implies $\omega_J(x,x) = 0$, giving the `matrixSymplecticIndex2Drazin` witness (`GoldstoneThoulessValatinDrazin.lean`).
- **Why $\operatorname{char}(\Bbbk) \neq 2$ is strictly required for the transpose converse:** over $\mathbb{F}_2$, $J = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$ satisfies $J^T = J = -J$, yet $\omega_J(e_1, e_1) = 1 \neq 0$. Thus over an arbitrary field $\Bbbk$ of characteristic $2$, one must assume $\omega$ is alternating ($J^T = -J$ *and* $J_{ii} = 0$), whereas $J^T = -J$ alone suffices whenever $2 \neq 0$.

---

## 2. Jordan–Goldstone Chains, Thouless–Valatin Inertia, and Failure of Moore–Penrose

### 2.1 Type-A vs. Type-B Goldstone Modes and Radical Localization

A vector $q \in \ker M$ is a **Goldstone zero mode**. By Theorem 1.2(4), every $q \in \ker M \subseteq \ker(M^2)$ satisfies
$$Q_{\text{rad}} q = q, \qquad P_{\text{core}} q = 0, \qquad N_{\text{rad}} q = 0 \qquad (\text{`kernel\_mode\_is\_radical`}).$$

- **Type-A Goldstone chain:** $q_a \in \ker M$ admits a **cranking partner** $u_a \in V$ satisfying
  $$M u_a = q_a, \qquad M^2 u_a = M q_a = 0.$$
  When $q_a \neq 0$, $\{q_a, u_a\}$ spans a length-2 Jordan block and forces the Drazin index to be **exactly 2** (`goldstone_chain_minimal_drazin_index_eq_two`). By Theorem 1.2(4), $u_a \in \ker(M^2) = \operatorname{im}(Q_{\text{rad}})$, hence:
  $$Q_{\text{rad}} u_a = u_a, \qquad P_{\text{core}} u_a = 0, \qquad N_{\text{rad}} u_a = M Q_{\text{rad}} u_a = M u_a = q_a.$$
- **Type-B obstruction (characteristic-free):** if $q_1, q_2 \in \ker M$ satisfy $\omega(q_1, q_2) \neq 0$ (e.g. non-abelian ferromagnetic spin waves $(J_x, J_y)$ with $\langle [J_x, J_y] \rangle \neq 0$), then $q_1$ admits **no** cranking partner $u$ with $Mu = q_1$ (`typeB_goldstone_no_cranking_partner`), because $Mu = q_1$ would force $\omega(q_1, q_2) = \omega(Mu, q_2) = -\omega(u, Mq_2) = 0$.

### 2.2 The Thouless–Valatin Inertia Tensor, Symmetry, and Reciprocity

**Definition 2.1 (Thouless–Valatin Inertia Tensor).** *Given a family of Type-A Goldstone generators $\{q_a\}_{a \in \mathcal{A}} \subset \ker M$ with cranking partners $\{u_a\}_{a \in \mathcal{A}}$ ($M u_a = q_a$), the Thouless–Valatin inertia tensor is*
$$\mathcal{I}_{ab} := \omega(N_{\text{rad}} u_a, u_b) = \omega(q_a, u_b).$$

**Theorem 2.2 (Well-Definedness, Symmetry, and Quadratic Positivity, characteristic-free).**
1. *Partner independence (`thoulessValatin_wellDefined`):* if $M u_a = M u'_a = q_a$, then $\omega(q_a, u_b) = \omega(q_a, u'_b)$ and $\omega(N_{\text{rad}} u_a, u_b) = \omega(N_{\text{rad}} u'_a, u_b)$.
2. *Exact symmetry (`thoulessValatin_symm`):* $\mathcal{I}_{ab} = \mathcal{I}_{ba}$ for all $a, b \in \mathcal{A}$.
3. *Hessian quadratic form (`thoulessValatin_quadForm`):* for finite $s \subseteq \mathcal{A}$ and collective velocities $c : s \to \Bbbk$,
   $$\sum_{a, b \in s} c_a c_b \mathcal{I}_{ab} = \operatorname{stab}\!\Bigl(\sum_{a \in s} c_a u_a,\, \sum_{b \in s} c_b u_b\Bigr).$$
   Over an ordered field (e.g. $\Bbbk = \mathbb{R}$), if $\operatorname{stab}(x,x) \ge 0$ and $\operatorname{stab}(x,x) = 0 \implies Mx = 0$, and $\{q_a\}_{a \in s}$ are linearly independent, then $\mathcal{I}$ is strictly symmetric positive definite (`thoulessValatin_posDef`).

*Proof.*
1. $M(u_b - u'_b) = 0 \implies \omega(q_a, u_b - u'_b) = \omega(M u_a, u_b - u'_b) = -\omega(u_a, M(u_b - u'_b)) = 0$.
2. $\mathcal{I}_{ab} = \omega(q_a, u_b) = \omega(M u_a, u_b) = -\omega(u_a, M u_b) = -\omega(u_a, q_b) = \omega(q_b, u_a) = \mathcal{I}_{ba}$ (characteristic-free by Lemma 1.1).
3. By bilinearity and $M(\sum_a c_a u_a) = \sum_a c_a q_a$, $\operatorname{stab}(\sum_a c_a u_a, \sum_b c_b u_b) = \omega(\sum_a c_a q_a, \sum_b c_b u_b) = \sum_{a,b} c_a c_b \mathcal{I}_{ab}$. $\square$

**Theorem 2.3 (Exact Reciprocity $\mathcal{I} \cdot \operatorname{diag}(\mu_a) = I$ over an Arbitrary Field $\Bbbk$).**
*Suppose $(q_a, p_a)_{a \in \{1,\dots,r\}}$ are canonical Goldstone–momentum pairs satisfying*
$$M q_a = 0, \qquad M p_a = \mu_a q_a \quad (\mu_a \in \Bbbk^\times), \qquad \omega(q_a, p_b) = \delta_{ab}.$$
*Then $q_a, p_a \in \operatorname{im}(Q_{\text{rad}})$, the inverse inertia readout $I_{\text{TV}, a}^{-1} := \omega(N_{\text{rad}} p_a, p_a) = \operatorname{stab}(p_a, p_a)$ equals $\mu_a$, the unique radical cranking partner of $q_a$ is $u_a = \mu_a^{-1} p_a$, and the inertia matrix is diagonal and exact-reciprocal to $\operatorname{diag}(\mu_a)$:*
$$\mathcal{I}_{ab} = \omega(N_{\text{rad}} u_a, u_b) = \mu_a^{-1} \delta_{ab}, \qquad \mathcal{I} \cdot \operatorname{diag}(\mu_1, \dots, \mu_r) = I_r.$$
*(Single-mode case: `goldstone_partner_extraction`, `thoulessValatin_mul_invInertia`.)*

*Proof.* Since $M^2 p_a = \mu_a M q_a = 0$, $p_a \in \operatorname{im}(Q_{\text{rad}})$ and $N_{\text{rad}} p_a = M p_a = \mu_a q_a$. Hence $\omega(N_{\text{rad}} p_a, p_b) = \mu_a \omega(q_a, p_b) = \mu_a \delta_{ab}$. Setting $u_a := \mu_a^{-1} p_a$ gives $M u_a = \mu_a^{-1} \mu_a q_a = q_a$, and
$$\mathcal{I}_{ab} = \omega(q_a, \mu_b^{-1} p_b) = \mu_b^{-1} \omega(q_a, p_b) = \mu_a^{-1} \delta_{ab},$$
so $(\mathcal{I} \cdot \operatorname{diag}(\mu_a))_{ab} = \mu_a^{-1} \delta_{ab} \mu_b = \delta_{ab}$. $\square$

### 2.3 Explicit Failure Mechanism of Moore–Penrose $M^+$ on $J_2(\mu)$

Consider the canonical $2 \times 2$ index-2 Goldstone Jordan block over $\mathbb{R}$ (or any field with $\mu \neq 0$) with canonical symplectic form $J = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$:
$$M = J_2(\mu) = \begin{pmatrix} 0 & \mu \\ 0 & 0 \end{pmatrix}, \qquad J M + M^T J = \begin{pmatrix} 0 & 0 \\ 0 & 0 \end{pmatrix}.$$
Here $q = e_1 \in \ker M$, $p = e_2$ satisfies $M p = \mu q$ and $\omega_J(q, p) = 1$, and $u = \mu^{-1} e_2$ gives $\mathcal{I} = \omega_J(q, u) = \mu^{-1}$. Because $M^2 = 0$:
- **Drazin splitting:** $M^D = 0$, $P_{\text{core}} = 0$, $Q_{\text{rad}} = I_2$, $N_{\text{rad}} = M$. The entire 2D Goldstone–cranking Jordan block remains intact inside $\operatorname{im}(Q_{\text{rad}})$, and $\omega_J(N_{\text{rad}} p, p) = \mu$, $\omega_J(N_{\text{rad}} u, u) = \mu^{-1}$.
- **Moore–Penrose failure (`jordan2_moorePenrose_vs_drazin`, `matrix_gInv_projectors_not_commute`):** the unique Moore–Penrose pseudoinverse of $J_2(\mu)$ is
  $$M^+ = J_2(\mu)^+ = \begin{pmatrix} 0 & 0 \\ \mu^{-1} & 0 \end{pmatrix}.$$
  Although $M^+$ satisfies all four Penrose axioms ($M M^+ M = M$, $M^+ M M^+ = M^+$, $(M M^+)^T = M M^+$, $(M^+ M)^T = M^+ M$), its orthogonal projectors are
  $$P_{\text{range}} = M M^+ = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}, \qquad P_{\text{row}} = M^+ M = \begin{pmatrix} 0 & 0 \\ 0 & 1 \end{pmatrix}.$$
  Neither projector commutes with $M$:
  $$M (M M^+) = \begin{pmatrix} 0 & 0 \\ 0 & 0 \end{pmatrix} \neq \begin{pmatrix} 0 & \mu \\ 0 & 0 \end{pmatrix} = (M M^+) M, \qquad M (M^+ M) = \begin{pmatrix} 0 & \mu \\ 0 & 0 \end{pmatrix} \neq \begin{pmatrix} 0 & 0 \\ 0 & 0 \end{pmatrix} = (M^+ M) M.$$
  More generally, by `Index2Drazin.projector_range_not_commute_of_ker_inter_range_ne_bot` and `matrix_gInv_projectors_not_commute`:
  > **Obstruction Theorem.** *Whenever $\ker M \cap \operatorname{im} M \neq \{0\}$ (the exact signature of a Type-A Goldstone chain $0 \neq q = M u \in \ker M$), NO $\{1\}$-inverse projector $M X$ or $X M$—and in particular neither Moore–Penrose projector $M M^+$ nor $M^+ M$—can commute with $M$.*

  Consequently, $M^+$ slices across the 2D Jordan block: it assigns the Goldstone vector $q = e_1$ to the "core" range $M M^+$, assigns the cranking partner $u$ to the row space $M^+ M$, **annihilates** $q$ under $M^+$ only on the wrong side ($M^+ q = \mu^{-1} u$ instead of $0$!), and injects $\mathcal{O}(\varepsilon^{-1})$ blow-up or $\mathcal{O}(1)$ core/zero-mode cross-contamination if one replaces $M^D$ by `pinv(M)` or Tikhonov-regularized `pinv(M + 1e-8 * I)` (which treats the zero eigenvalue of $J_2(\mu)$ as a shifted core mode and destroys the Jordan nilpotent block).

---

## 3. Parabolic Souriau Flow and Symplectic 2-Cocycle Condition over an Arbitrary Field $\Bbbk$

### 3.1 Parabolic Souriau Flow $\Phi(t) = I + t N_{\text{rad}}$

Because $N_{\text{rad}}^2 = 0$, the exponential series $\exp(t N_{\text{rad}}) = \sum_{k=0}^\infty \frac{t^k}{k!} N_{\text{rad}}^k$ truncates **exactly at degree 1 over any commutative ring or arbitrary field $\Bbbk$**, requiring no factorial denominators ($k!$) and no topology:
$$\Phi(t) := I + t N_{\text{rad}} \in \operatorname{End}_\Bbbk(V) \qquad (t \in \Bbbk).$$

**Theorem 3.1 (Parabolic Souriau Flow Laws, characteristic-free).**
*For all $t, t_1, t_2 \in \Bbbk$ and $x, y \in V$:*
1. **Exact one-parameter group law (`parabolicFlow_zero`, `parabolicFlow_add`, `parabolicFlow_comp_neg`):**
   $$\Phi(0) = I, \qquad \Phi(t_1)\Phi(t_2) = (I + t_1 N_{\text{rad}})(I + t_2 N_{\text{rad}}) = I + (t_1 + t_2) N_{\text{rad}} + t_1 t_2 N_{\text{rad}}^2 = \Phi(t_1 + t_2),$$
   so $\Phi(t)^{-1} = \Phi(-t)$.
2. **Jordan–Goldstone parabolic shear (`goldstone_chain_radical_flow_shear`):** for $M q = 0$ and $M u = q$,
   $$\Phi(t)(a q + b u) = (a + t b) q + b u,$$
   a symplectic transvection / Galilean-type shear along the Goldstone generator $q$ with velocity $b$.
3. **Symplectomorphism (`parabolicFlow_preserves_symp`):**
   $$\omega\bigl(\Phi(t) x, \Phi(t) y\bigr) = \omega(x, y) + t\bigl[\omega(N_{\text{rad}} x, y) + \omega(x, N_{\text{rad}} y)\bigr] + t^2 \omega(N_{\text{rad}} x, N_{\text{rad}} y) = \omega(x, y)$$
   by Theorem 1.3(3)–(4).
4. **Invariance of $N_{\text{rad}}$, inertia, and stability Hessian:**
   $$N_{\text{rad}} \Phi(t) = N_{\text{rad}}, \qquad \omega\bigl(N_{\text{rad}} \Phi(t) x, \Phi(t) y\bigr) = \omega(N_{\text{rad}} x, y), \qquad \operatorname{stab}\bigl(\Phi(t) x, \Phi(t) y\bigr) = \operatorname{stab}(x, y).$$

### 3.2 Souriau Lie-Algebraic Symplectic 2-Cocycle over an Arbitrary Field $\Bbbk$

Let $\mathfrak{g}$ be a Lie algebra over an arbitrary field $\Bbbk$ (with alternating bracket $[\xi, \xi] = 0$, hence $[\xi, \eta] = -[\eta, \xi]$, and Jacobi identity $[[\xi, \eta], \zeta] + [[\eta, \zeta], \xi] + [[\zeta, \xi], \eta] = 0$) acting on $(V, \omega)$ by **affine symplectic transformations**
$$X_\xi(x) = A_\xi x + c_\xi \qquad \bigl(A_\xi \in \mathfrak{sp}(V, \omega),\; c_\xi \in V\bigr),$$
meaning $\omega(A_\xi x, y) + \omega(x, A_\xi y) = 0$ for all $x, y \in V$ and the vector-field commutator law holds:
$$A_{[\xi, \eta]} = [A_\xi, A_\eta] = A_\xi A_\eta - A_\eta A_\xi, \qquad c_{[\xi, \eta]} = A_\xi c_\eta - A_\eta c_\xi \qquad (\forall \xi, \eta \in \mathfrak{g}).$$
(For a purely linear action anchored at a basepoint $x_0 \in V$, this is realized with $c_\xi := A_\xi x_0$; for an affine translation / cranking shift along Goldstone and cranking directions, $A_\xi = 0$ and $c_\xi \in V$ is constant.) Define the **Souriau symplectic 2-form** $\Theta : \mathfrak{g} \times \mathfrak{g} \to \Bbbk$ by
$$\Theta(\xi, \eta) := \omega(c_\xi, c_\eta).$$

*(When $\operatorname{char}(\Bbbk) \neq 2$, the affine symplectic vector field $X_\xi(x) = A_\xi x + c_\xi$ is generated by the quadratic-plus-linear Hamiltonian $h_\xi(x) = \frac{1}{2}\omega(A_\xi x, x) + \omega(c_\xi, x)$, i.e. $\langle \mu(x), \xi \rangle = h_\xi(x)$ satisfies $\langle \tilde{\theta}(\xi), \eta \rangle = \{h_\xi, h_\eta\}(0) - h_{[\xi,\eta]}(0) = \omega(c_\xi, c_\eta) = \Theta(\xi, \eta)$; see Remark 3.3. The algebraic proof below uses **only** alternating bilinearity of $\omega$, infinitesimal symplecticity of $A_\xi$, and $c_{[\xi,\eta]} = A_\xi c_\eta - A_\eta c_\xi$, so it holds over **every** field $\Bbbk$ including $\operatorname{char}(\Bbbk) = 2$.)*

**Theorem 3.2 (Souriau Symplectic 2-Cocycle Condition over an Arbitrary Field $\Bbbk$).**
*Over any field $\Bbbk$ (including $\operatorname{char}(\Bbbk) = 2$), $\Theta(\xi, \eta) = \omega(c_\xi, c_\eta)$ is a Chevalley–Eilenberg 2-cocycle on $\mathfrak{g}$ with trivial coefficients in $\Bbbk$:*
1. **Alternating and skew-symmetric:** $\Theta(\xi, \xi) = 0$ and $\Theta(\xi, \eta) = -\Theta(\eta, \xi)$ for all $\xi, \eta \in \mathfrak{g}$.
2. **Souriau / Chevalley–Eilenberg 2-cocycle identity:**
   $$\Theta([\xi, \eta], \zeta) + \Theta([\eta, \zeta], \xi) + \Theta([\zeta, \xi], \eta) = 0 \qquad (\forall \xi, \eta, \zeta \in \mathfrak{g}).$$

*Proof.*
1. $\Theta(\xi, \xi) = \omega(c_\xi, c_\xi) = 0$ because $\omega$ is alternating. By Lemma 1.1, $\Theta(\xi, \eta) = \omega(c_\xi, c_\eta) = -\omega(c_\eta, c_\xi) = -\Theta(\eta, \xi)$.
2. Substitute $c_{[\xi, \eta]} = A_\xi c_\eta - A_\eta c_\xi$ into the cyclic sum and expand:
   $$\begin{aligned}
   \Theta([\xi, \eta], \zeta) + \Theta([\eta, \zeta], \xi) + \Theta([\zeta, \xi], \eta)
   &= \omega(A_\xi c_\eta, c_\zeta) - \omega(A_\eta c_\xi, c_\zeta) \\
   &\quad + \omega(A_\eta c_\zeta, c_\xi) - \omega(A_\zeta c_\eta, c_\xi) \\
   &\quad + \omega(A_\zeta c_\xi, c_\eta) - \omega(A_\xi c_\zeta, c_\eta).
   \end{aligned}$$
   Group the six terms into three pairs by operator ($A_\xi$, $A_\eta$, $A_\zeta$). For the $A_\xi$-pair, infinitesimal symplecticity $\omega(A_\xi c_\eta, c_\zeta) = -\omega(c_\eta, A_\xi c_\zeta)$ and Lemma 1.1 ($\omega(u,v) + \omega(v,u) = 0$) give
   $$\omega(A_\xi c_\eta, c_\zeta) - \omega(A_\xi c_\zeta, c_\eta) = -\omega(c_\eta, A_\xi c_\zeta) - \omega(A_\xi c_\zeta, c_\eta) = 0.$$
   Likewise, $\omega(A_\eta c_\zeta, c_\xi) - \omega(A_\eta c_\xi, c_\zeta) = 0$ and $\omega(A_\zeta c_\xi, c_\eta) - \omega(A_\zeta c_\eta, c_\xi) = 0$. Every pair cancels identically without dividing by $2$.

   *Dual 1-cocycle formulation:* Equivalently, if $\tilde{\theta} : \mathfrak{g} \to \mathfrak{g}^*$ is defined by $\langle \tilde{\theta}(\xi), \eta \rangle := \Theta(\xi, \eta)$ and satisfies the Lie-algebra 1-cocycle law $\tilde{\theta}([\xi, \eta]) = \operatorname{ad}^*_\xi \tilde{\theta}(\eta) - \operatorname{ad}^*_\eta \tilde{\theta}(\xi)$ (where $\langle \operatorname{ad}^*_\xi \alpha, \zeta \rangle := -\langle \alpha, [\xi, \zeta] \rangle$), then skew-symmetry of $\Theta$ immediately gives
   $$\Theta([\xi, \eta], \zeta) = -\Theta(\eta, [\xi, \zeta]) + \Theta(\xi, [\eta, \zeta]) = -\Theta([\zeta, \xi], \eta) - \Theta([\eta, \zeta], \xi),$$
   which rearranges directly to $\Theta([\xi, \eta], \zeta) + \Theta([\eta, \zeta], \xi) + \Theta([\zeta, \xi], \eta) = 0$ over every field $\Bbbk$. $\square$

**Remark 3.3 (Where $\operatorname{char}(\Bbbk) \neq 2$ Enters for the Quadratic Moment Map).**
When $\operatorname{char}(\Bbbk) \neq 2$, a linear symplectic action $\xi \cdot x = A_\xi x$ admits the equivariant quadratic moment map $\mu_\xi(x) = \frac{1}{2}\omega(A_\xi x, x)$ satisfying $\langle d\mu_\xi(x), v \rangle = \omega(A_\xi x, v)$. When $x \mapsto A_\xi x + c_\xi$ is an *affine* symplectic action (for instance, translations on cotangent bundles or Galilean boosts / cranking shifts on a Goldstone–Thouless–Valatin manifold), $\mu$ becomes affine-equivariant: $\langle \mu(\xi \cdot x), \eta \rangle - \langle \operatorname{ad}^*_\xi \mu(x), \eta \rangle = \Theta(\xi, \eta)$, whose obstruction is the exact Souriau 2-cocycle $\Theta$ above.

### 3.3 Placement of Symmetric $\mathcal{I}_{ab}$ inside the Skew-Symmetric Souriau 2-Cocycle $\Theta$

Crucial structural fact: the Thouless–Valatin inertia matrix $\mathcal{I}_{ab} = \mathcal{I}_{ba}$ is **symmetric** (Theorem 2.2), whereas a symplectic 2-cocycle $\Theta(\xi, \eta) = -\Theta(\eta, \xi)$ is **skew-symmetric**. Therefore $\mathcal{I}_{ab}$ cannot be the $(\xi_a, \xi_b)$ block of $\Theta$ on a single generator family.

Instead, just as in Souriau's classification of the Galilei group where the total mass $m \delta_{ab}$ appears as the **off-diagonal cross-cocycle** between spatial translations $P_a$ and Galilei boosts $K_b$ (with $[P_a, P_b] = 0$, $[K_a, K_b] = 0$, and $\Theta(P_a, K_b) = m \delta_{ab} = -\Theta(K_b, P_a)$), the Thouless–Valatin inertia tensor $\mathcal{I}_{ab}$ sits in the **off-diagonal $(Q_a, K_b)$ pairing block** of the Souriau 2-cocycle on the **Goldstone–cranking pair algebra**.

**Theorem 3.4 (Goldstone–Cranking Pair Algebra & Block Structure of $\Theta$, characteristic-free).**
*Let $\{q_a\}_{a \in \mathcal{A}} \subset \ker M$ be Type-A Goldstone generators with cranking partners $\{u_a\}_{a \in \mathcal{A}}$ ($M u_a = q_a$). Define the abelian translation/shift pair algebra*
$$\mathfrak{g}_{\text{pair}} := \mathfrak{g}_{\text{Gold}} \oplus \mathfrak{g}_{\text{crank}} \cong \Bbbk^{\mathcal{A}} \oplus \Bbbk^{\mathcal{A}},$$
*with basis $\{Q_a\}_{a \in \mathcal{A}}$ for $\mathfrak{g}_{\text{Gold}}$ and $\{K_b\}_{b \in \mathcal{A}}$ for $\mathfrak{g}_{\text{crank}}$, acting on $(V, \omega)$ by affine translations along $q_a$ and $u_b$:*
$$c_{(Q_a, 0)} = q_a, \qquad c_{(0, K_b)} = u_b, \qquad A_\xi = 0 \quad (\text{abelian } [\mathfrak{g}_{\text{pair}}, \mathfrak{g}_{\text{pair}}] = 0).$$
*(Equivalently, $\Phi_a(t) = I + t N_{\text{rad}}$ shears $u_b$ along $q_a = N_{\text{rad}} u_a$, shifting the momentum map by $t\,\mathcal{I}_{ab}$.)*
*Then the Souriau symplectic 2-cocycle $\Theta(\xi, \eta) := \omega(c_\xi, c_\eta)$ has the exact block form:*
$$\Theta_{\text{block}} = \begin{pmatrix} \Theta(Q_a, Q_b) & \Theta(Q_a, K_b) \\ \Theta(K_a, Q_b) & \Theta(K_a, K_b) \end{pmatrix} = \begin{pmatrix} 0 & \mathcal{I} \\ -\mathcal{I}^T & \Omega_{uu} \end{pmatrix},$$
*where:*
1. **Type-A isotropy kills the Goldstone block:** $\Theta(Q_a, Q_b) = \omega(q_a, q_b) = \omega(M u_a, q_b) = -\omega(u_a, M q_b) = 0$.
2. **Off-diagonal $(Q_a, K_b)$ block IS the symmetric Thouless–Valatin inertia tensor:**
   $$\Theta(Q_a, K_b) = \omega(q_a, u_b) = \omega(N_{\text{rad}} u_a, u_b) = \mathcal{I}_{ab} = -\Theta(K_b, Q_a),$$
   *so $\mathcal{I} = \mathcal{I}^T$ is symmetric even though $\Theta_{\text{block}}^T = -\Theta_{\text{block}}$ is skew-symmetric and alternating ($\Theta(\xi,\xi)=0$).*
3. **2-Cocycle condition:** Since $\mathfrak{g}_{\text{pair}}$ is abelian (or more generally when extended by the symmetry algebra $\mathfrak{h}$ preserving $M$ and $\omega$, with $[h, Q_a] = \sum_c \rho_{ca}(h) Q_c$, $[h, K_b] = \sum_c \rho_{cb}(h) K_c$), $\Theta$ satisfies $\Theta([\xi,\eta],\zeta) + \Theta([\eta,\zeta],\xi) + \Theta([\zeta,\xi],\eta) = 0$ over arbitrary $\Bbbk$ by Theorem 3.2.

Moreover, under the parabolic Souriau flow $\Phi(t) = I + t N_{\text{rad}}$ evaluated on cranking vectors $u_b$, the shift $\Phi(t) u_b - u_b = t N_{\text{rad}} u_b = t q_b$ generates the affine momentum shift along the Goldstone–cranking pairing whose slope with respect to $u_a$ is precisely
$$\frac{\partial}{\partial t}\Big|_{t=0} \omega\bigl(\Phi(t) u_a, u_b\bigr) = \omega(N_{\text{rad}} u_a, u_b) = \mathcal{I}_{ab}.$$

### 3.4 Group-Level Affine Coadjoint 1-Cocycle Law over an Arbitrary Field $\Bbbk$

Let $G$ be a group acting on $(V, \omega)$ by symplectomorphisms $\rho : G \to \operatorname{Sp}(V, \omega)$ (or affine symplectomorphisms $x \mapsto \rho(g)x + b(g)$) with a Lie algebra / dual space $\mathfrak{g}^*$ carrying a linear left action $\operatorname{Ad}^*_g \in \operatorname{GL}(\mathfrak{g}^*)$ satisfying $\operatorname{Ad}^*_1 = I$ and $\operatorname{Ad}^*_{gh} = \operatorname{Ad}^*_g \operatorname{Ad}^*_h$. Suppose a moment map $\mu : V \to \mathfrak{g}^*$ satisfies the affine equivariance law
$$\mu(g \cdot x) = \operatorname{Ad}^*_g \mu(x) + \theta(g) \qquad (\forall g \in G,\; x \in V)$$
for a map $\theta : G \to \mathfrak{g}^*$ (which is independent of $x$ whenever $V$ is connected or $\mu(g \cdot x) - \operatorname{Ad}^*_g \mu(x)$ is constant in $x$, as for affine actions on $(V, \omega)$).

**Theorem 3.5 (Group-Level Symplectic 1-Cocycle Laws, characteristic-free).**
*Over an arbitrary field $\Bbbk$, $\theta : G \to \mathfrak{g}^*$ satisfies:*
1. **1-cocycle composition law:** $\theta(gh) = \theta(g) + \operatorname{Ad}^*_g \theta(h)$ for all $g, h \in G$.
2. **Identity normalization:** $\theta(1) = 0$.
3. **Inverse law:** $\theta(g^{-1}) = -\operatorname{Ad}^*_{g^{-1}} \theta(g)$ for all $g \in G$.

*Proof.*
1. Evaluate $\mu((gh) \cdot x)$ in two ways using associativity $(gh)\cdot x = g \cdot (h \cdot x)$:
   $$\operatorname{Ad}^*_{gh} \mu(x) + \theta(gh) = \mu\bigl(g \cdot (h \cdot x)\bigr) = \operatorname{Ad}^*_g \mu(h \cdot x) + \theta(g) = \operatorname{Ad}^*_g\bigl(\operatorname{Ad}^*_h \mu(x) + \theta(h)\bigr) + \theta(g) = \operatorname{Ad}^*_{gh} \mu(x) + \theta(g) + \operatorname{Ad}^*_g \theta(h).$$
   Subtracting $\operatorname{Ad}^*_{gh} \mu(x)$ gives $\theta(gh) = \theta(g) + \operatorname{Ad}^*_g \theta(h)$.
2. Setting $g = h = 1$ gives $\theta(1) = \theta(1) + \operatorname{Ad}^*_1 \theta(1) = \theta(1) + \theta(1)$, hence $\theta(1) = 0$.
3. Setting $h = g^{-1}$ in (1) and reversing $g \leftrightarrow g^{-1}$:
   $$0 = \theta(1) = \theta(g^{-1} g) = \theta(g^{-1}) + \operatorname{Ad}^*_{g^{-1}} \theta(g) \implies \theta(g^{-1}) = -\operatorname{Ad}^*_{g^{-1}} \theta(g). \qquad \square$$

**Example 3.6 (Additive Parabolic Group $G = (\Bbbk, +)$ Acting via $\Phi(t) = I + t N_{\text{rad}}$).**
For $G = (\Bbbk, +)$ acting via $\Phi(t) = I + t N_{\text{rad}}$, define the $\mathfrak{g}_{\text{crank}}^*$-valued cocycle $\theta(t) \in \mathfrak{g}_{\text{crank}}^*$ on cranking partners $\{u_b\}$ by $\langle \theta(t), K_b \rangle := t\, \omega(N_{\text{rad}} u_a, u_b) = t\,\mathcal{I}_{ab}$ (for fixed collective mode $a$, or as a matrix-valued cocycle $\theta_a(t)_b = t\,\mathcal{I}_{ab}$ with trivial coadjoint action on the abelian radical shift). By Theorem 3.1(1) and (4), $\operatorname{Ad}^*_{\Phi(t)}$ fixes $\theta$, and $\theta(t_1 + t_2) = \theta(t_1) + \theta(t_2)$ recovers the exact linear momentum drift with slope $\mathcal{I}_{ab}$.

---

## 4. Gauge, Contamination, Hyperpower Subspace, and Dikin Flatness Invariance

### 4.1 Cranking / Zero-Mode and Core-Noise Gauge Invariance

In numerical and physical realizations (e.g., triaxial $^{64}\text{Ge}$ cranked RHB/QRPA), cranking partners $u_a$ solving $M u_a = q_a$ are only defined modulo zero modes $k_a \in \ker M$, and finite-precision or variational approximations contaminate $u_a$ with arbitrary active-core excitations $P_{\text{core}} v_a \in \operatorname{im}(M^2)$.

**Theorem 4.1 (Gauge & Core-Contamination Invariance, characteristic-free).**
*Let $\{q_a\}_{a \in \mathcal{A}} \subset \ker M$ and $\{u_a\}_{a \in \mathcal{A}} \subset V$ satisfy $M u_a = q_a$. For any zero modes $k_a \in \ker M$ ($M k_a = 0$) and any arbitrary core-noise vectors $v_a \in V$, set*
$$\tilde{u}_a := u_a + k_a + P_{\text{core}} v_a.$$
*Then (`thoulessValatin_contaminated`, `invInertia_contaminated`):*
$$N_{\text{rad}} \tilde{u}_a = q_a, \qquad \omega(N_{\text{rad}} \tilde{u}_a, \tilde{u}_b) = \omega(q_a, u_b) = \mathcal{I}_{ab} \qquad (\forall a, b \in \mathcal{A}).$$

*Proof.*
1. By Theorem 1.2(1), $Q_{\text{rad}} P_{\text{core}} = 0$, while $M^2 u_a = M q_a = 0$ and $M^2 k_a = 0$ imply $Q_{\text{rad}} u_a = u_a$ and $Q_{\text{rad}} k_a = k_a$. Hence
   $$Q_{\text{rad}} \tilde{u}_a = Q_{\text{rad}} u_a + Q_{\text{rad}} k_a + Q_{\text{rad}} P_{\text{core}} v_a = u_a + k_a,$$
   and therefore
   $$N_{\text{rad}} \tilde{u}_a = M Q_{\text{rad}} \tilde{u}_a = M(u_a + k_a) = M u_a + M k_a = q_a + 0 = q_a.$$
2. Now evaluate the Souriau/Thouless–Valatin pairing:
   $$\omega(N_{\text{rad}} \tilde{u}_a, \tilde{u}_b) = \omega(q_a, u_b + k_b + P_{\text{core}} v_b) = \omega(q_a, u_b) + \omega(q_a, k_b) + \omega(q_a, P_{\text{core}} v_b).$$
   Here $\omega(q_a, k_b) = \omega(M u_a, k_b) = -\omega(u_a, M k_b) = 0$ (since $k_b \in \ker M$), and $\omega(q_a, P_{\text{core}} v_b) = \omega(Q_{\text{rad}} q_a, P_{\text{core}} v_b) = 0$ by Theorem 1.3(1). Thus $\omega(N_{\text{rad}} \tilde{u}_a, \tilde{u}_b) = \omega(q_a, u_b) = \mathcal{I}_{ab}$ identically. $\square$

### 4.2 Moment-Map Shift 1-Coboundary Invariance

Under a gauge shift of the moment map $\mu'(x) := \mu(x) - \mu_0$ by an arbitrary constant $\mu_0 \in \mathfrak{g}^*$ (equivalently $\mu \mapsto \mu + \nu_0$ with $\nu_0 = -\mu_0$):

**Theorem 4.2 (1-Coboundary Gauge Invariance, characteristic-free).**
*Replacing $\mu \mapsto \mu - \mu_0$ shifts the group 1-cocycle and Lie-algebra 2-cocycle by exact coboundaries:*
$$\theta'(g) = \theta(g) + \bigl(\operatorname{Ad}^*_g \mu_0 - \mu_0\bigr), \qquad \tilde{\theta}'(\xi) = \tilde{\theta}(\xi) + \operatorname{ad}^*_\xi \mu_0, \qquad \Theta'(\xi, \eta) = \Theta(\xi, \eta) - \langle \mu_0, [\xi, \eta] \rangle.$$
*Consequently:*
1. *The group cohomology class $[\theta] \in H^1(G, \mathfrak{g}^*)$ and Lie-algebra cohomology class $[\Theta] \in H^2(\mathfrak{g}, \Bbbk)$ are strictly invariant.*
2. *On any pair of commuting generators $[\xi, \eta] = 0$—in particular on the Goldstone–cranking pair algebra $\mathfrak{g}_{\text{pair}}$ where $[Q_a, K_b] = 0$—the pairing $\Theta'(Q_a, K_b) = \Theta(Q_a, K_b) = \mathcal{I}_{ab}$ is strictly invariant under all moment-map shifts $\mu_0 \in \mathfrak{g}^*$.*

*Proof.* Computing $\theta'(g)$ directly from $\mu'(g \cdot x) = \operatorname{Ad}^*_g \mu'(x) + \theta'(g)$ gives
$$\mu'(g \cdot x) = \mu(g \cdot x) - \mu_0 = \operatorname{Ad}^*_g \mu(x) + \theta(g) - \mu_0 = \operatorname{Ad}^*_g\bigl(\mu'(x) + \mu_0\bigr) + \theta(g) - \mu_0 = \operatorname{Ad}^*_g \mu'(x) + \theta(g) + \bigl(\operatorname{Ad}^*_g \mu_0 - \mu_0\bigr).$$
Thus $\theta' - \theta = \delta(\mu_0)$ is the exact group 1-coboundary $g \mapsto \operatorname{Ad}^*_g \mu_0 - \mu_0$. At the Lie-algebra level, $\tilde{\theta}'(\xi) = \tilde{\theta}(\xi) + \operatorname{ad}^*_\xi \mu_0$, and since $\langle \operatorname{ad}^*_\xi \mu_0, \eta \rangle = -\langle \mu_0, [\xi, \eta] \rangle$, we obtain $\Theta'(\xi, \eta) = \Theta(\xi, \eta) - \langle \mu_0, [\xi, \eta] \rangle$. The shift $(\xi, \eta) \mapsto -\langle \mu_0, [\xi, \eta] \rangle$ is an exact Chevalley–Eilenberg 2-coboundary (its cyclic sum vanishes by the Jacobi identity), and vanishes identically whenever $[\xi, \eta] = 0$, leaving $\Theta(Q_a, K_b) = \mathcal{I}_{ab}$ invariant. $\square$

### 4.3 Hyperpower Subspace Invariance and Oblique-$Q_{\text{rad}}$ Fitting-Basis Lifting

In any associative ring $R$ (in particular $R = \operatorname{End}_\Bbbk(V)$ or $R = \Bbbk^{n \times n}$), the order-$p$ ($p \ge 2$) **hyperpower iteration** for $A \in R$ starting from seed $X_0 \in R$ is defined recursively by
$$X_{m+1} := \mathcal{H}_p(A, X_m) := X_m \sum_{j=0}^{p-1} (1 - A X_m)^j \qquad (m \ge 0).$$
For $p = 2$, $\mathcal{H}_2(A, X) = X(2 - A X)$ (`nsStep`); for $p = 3$, $\mathcal{H}_3(A, X) = X(3 - 3 AX + (AX)^2) = X(1 + R + R^2)$ where $R = 1 - AX$ (`hyperpower3Step`).

**Theorem 4.3 (Hyperpower Residual, Annihilator, and $P_{\text{core}}$-Preservation Laws).**
1. **Exact polynomial residual contraction (`hyperpowerStep_residual_pow`, `hyperpowerIter_residual_pow`):**
   $$1 - A X_m = (1 - A X_0)^{p^m}, \qquad 1 - X_m A = (1 - X_0 A)^{p^m} \qquad (\forall m \ge 0).$$
2. **One-sided & two-sided radical annihilation (`hyperpowerStep_mul_eq_zero`, `hyperpowerIter_right_annihilator`, `hyperpowerIter_left_annihilator`):**
   Since $X_m \sum_{j=0}^{p-1} (1 - A X_m)^j = \bigl(\sum_{j=0}^{p-1} (1 - X_m A)^j\bigr) X_m$,
   $$X_0 Q = 0 \implies X_m Q = 0 \quad (\forall m \ge 0), \qquad Q X_0 = 0 \implies Q X_m = 0 \quad (\forall m \ge 0),$$
   *even without requiring $A X_0 = X_0 A$ or two-sided annihilation!*
3. **Core-projector preservation (`hyperpowerIter_comp_Pcore_eq_self`, `hyperpowerIter_core_residual_pow`):**
   On an index-2 Drazin package $(M, M^D)$ with $P_{\text{core}} + Q_{\text{rad}} = I$:
   - If $X_0 Q_{\text{rad}} = 0$, then $X_m Q_{\text{rad}} = 0$ and $X_m P_{\text{core}} = X_m$ for all $m \ge 0$.
   - If $Q_{\text{rad}} X_0 = 0$, then $Q_{\text{rad}} X_m = 0$ and $P_{\text{core}} X_m = X_m$ for all $m \ge 0$.
   - If both $X_0 Q_{\text{rad}} = 0$ and $Q_{\text{rad}} X_0 = 0$ (and $1 \le p$), then
     $$P_{\text{core}} - A X_m = (P_{\text{core}} - A X_0)^{p^m} \qquad (\forall m \ge 0).$$
4. **Admissible index-2 seeds:** Both $X_0 = \alpha M^2$ (`seedM2`) and $X_0 = \alpha (M^2)^T M^2$ (`matrixSeedM2TM2`, or $\alpha (M^2)^* M^2$ in a $*$-ring) satisfy $X_0 Q_{\text{rad}} = 0$ at step $0$ because $M^2 Q_{\text{rad}} = 0$, hence $X_m Q_{\text{rad}} = 0$ for every iterate $m \ge 0$!

**Theorem 4.4 (Oblique-$Q_{\text{rad}}$ Fitting-Basis Lifting for $X_0 = \alpha (M^2)^T M^2$).**
*In a Fitting basis $M = S \begin{pmatrix} C & 0 \\ 0 & N \end{pmatrix} S^{-1}$ ($C$ invertible, $N^2 = 0$), we have $P_{\text{core}} = S \begin{pmatrix} I & 0 \\ 0 & 0 \end{pmatrix} S^{-1}$ and $Q_{\text{rad}} = S \begin{pmatrix} 0 & 0 \\ 0 & I \end{pmatrix} S^{-1}$. When $S$ is non-orthogonal (so $Q_{\text{rad}}$ is an **oblique** projector), the seed $X_0 = \alpha (M^2)^T M^2$ satisfies $X_0 Q_{\text{rad}} = 0$ **exactly**, while in general $Q_{\text{rad}} X_0 \neq 0$, giving the block triangular form*
$$X_m = S \begin{pmatrix} X_{11}^{(m)} & 0 \\ X_{21}^{(m)} & 0 \end{pmatrix} S^{-1} \qquad (\text{with } X_{21}^{(m)} \neq 0).$$
*Then:*
1. **In `:squared` mode ($A = M^2$, iterate $Y_m$):** $(1 - M^2 Y_m)_{11} = (I - C^2 Y_{11}^{(0)})^{p^m} \to 0$, so $Y_{11}^{(m)} \to C^{-2}$. Although $M Y_m$ retains a nonzero radical $(2,1)$-block $N Y_{21}^{(m)} \neq 0$, multiplying by $M^2$ kills $N$ ($N^2 = 0$):
   $$P_{\text{core}} = \lim_{m\to\infty} M^2 Y_m = S \begin{pmatrix} I & 0 \\ 0 & 0 \end{pmatrix} S^{-1}, \qquad M^D = \lim_{m\to\infty} P_{\text{core}}(M Y_m) = (M^2 Y_\infty)(M Y_\infty) = S \begin{pmatrix} C^{-1} & 0 \\ 0 & 0 \end{pmatrix} S^{-1}.$$
2. **In `:direct` mode ($A = M$, iterate $X_m$):** $(1 - M X_m)_{11} = (I - C X_{11}^{(0)})^{p^m} \to 0$, so $X_{11}^{(m)} \to C^{-1}$, and left-projection gives
   $$P_{\text{core}} = \lim_{m\to\infty} (M^2 X_m) X_m = S \begin{pmatrix} I & 0 \\ 0 & 0 \end{pmatrix} S^{-1}, \qquad M^D = \lim_{m\to\infty} P_{\text{core}} X_m.$$
*(When $Q_{\text{rad}} X_0 = 0$, as for $X_0 = \alpha M^2$, $X_{21}^{(m)} = 0$ identically, so $P_{\text{core}} (M Y_m) = M Y_m$ and $(M^2 X_m) X_m = M X_m$ coincide with the unlifted formulas.)*

*Proof.* In the Fitting basis, $M^2 = S \begin{pmatrix} C^2 & 0 \\ 0 & 0 \end{pmatrix} S^{-1}$ because $N^2 = 0$. Since $X_m Q_{\text{rad}} = 0$, the second block column of $S^{-1} X_m S$ is zero, so $X_m = S \begin{pmatrix} X_{11}^{(m)} & 0 \\ X_{21}^{(m)} & 0 \end{pmatrix} S^{-1}$.
For `:squared`: $M^2 Y_m = S \begin{pmatrix} C^2 Y_{11}^{(m)} & 0 \\ 0 & 0 \end{pmatrix} S^{-1}$, which converges to $P_{\text{core}}$ as $Y_{11}^{(m)} \to C^{-2}$; then $P_{\text{core}}(M Y_m) = S \begin{pmatrix} I & 0 \\ 0 & 0 \end{pmatrix} \begin{pmatrix} C Y_{11}^{(m)} & 0 \\ N Y_{21}^{(m)} & 0 \end{pmatrix} S^{-1} = S \begin{pmatrix} C Y_{11}^{(m)} & 0 \\ 0 & 0 \end{pmatrix} S^{-1} \to S \begin{pmatrix} C^{-1} & 0 \\ 0 & 0 \end{pmatrix} S^{-1} = M^D$.
For `:direct`: $(M^2 X_m) X_m = S \begin{pmatrix} C^2 X_{11}^{(m)} & 0 \\ 0 & 0 \end{pmatrix} \begin{pmatrix} X_{11}^{(m)} & 0 \\ X_{21}^{(m)} & 0 \end{pmatrix} S^{-1} = S \begin{pmatrix} (C X_{11}^{(m)})^2 & 0 \\ 0 & 0 \end{pmatrix} S^{-1} \to P_{\text{core}}$, and $P_{\text{core}} X_m = S \begin{pmatrix} X_{11}^{(m)} & 0 \\ 0 & 0 \end{pmatrix} S^{-1} \to M^D$. $\square$

### 4.4 Dikin Ellipsoid Flatness Along $\ker M$

Over $\Bbbk = \mathbb{R}$, define the **Dikin ellipsoid** of radius $r \in \mathbb{R}$ centered at $x_0 \in V$ associated with the stability Hessian $\operatorname{stab}(x,y) = \omega(Mx, y)$:
$$\mathcal{D}(x_0, r) := \{ y \in V \mid \operatorname{stab}(y - x_0, y - x_0) \le r^2 \} \qquad (\text{`SymplecticIndex2Drazin.dikinEllipsoid`}).$$

**Theorem 4.5 (Dikin Ellipsoid Cylindrical Flatness Along $\ker M$ and $\operatorname{im}(N_{\text{rad}})$).**
*For any $q \in \ker M$ ($M q = 0$) and any scalar $c$:*
1. *Bilinear invariance (`stab_add_ker_left`, `stab_add_ker_right`, `stab_add_ker`):*
   $$\operatorname{stab}(x + c q, y) = \operatorname{stab}(x, y), \qquad \operatorname{stab}(x, y + c q) = \operatorname{stab}(x, y), \qquad \operatorname{stab}(x + c q, x + c q) = \operatorname{stab}(x, x).$$
2. *Flatness along $\ker M$ (`dikin_flat_along_radical`, `dikin_flat_along_radical_zero`):*
   $$x \in \mathcal{D}(x_0, r) \iff x + c q \in \mathcal{D}(x_0, r) \qquad (\forall x, x_0 \in V,\; c, r \in \mathbb{R}).$$
   *In particular, for any $z \in V$, $M(N_{\text{rad}} z) = M^2 Q_{\text{rad}} z = 0$, so the Dikin ellipsoid is flat along every radical image vector $N_{\text{rad}} z$ (`dikin_flat_along_Nrad`):*
   $$x \in \mathcal{D}(x_0, r) \implies x + c N_{\text{rad}} z \in \mathcal{D}(x_0, r).$$

*Proof.* By linearity of $M$, $M(x + cq) = Mx + cMq = Mx$. By infinitesimal symplecticity, $\omega(Mx, q) = -\omega(x, Mq) = 0$. Hence $\operatorname{stab}(x + cq, y) = \operatorname{stab}(x, y)$ and $\operatorname{stab}(x, y + cq) = \operatorname{stab}(x, y)$. Replacing $x$ by $x - x_0$ shows $\operatorname{stab}((x + cq) - x_0, (x + cq) - x_0) = \operatorname{stab}(x - x_0, x - x_0) \le r^2$, and reversing $c \mapsto -c$ gives the equivalence. Finally, $M(N_{\text{rad}} z) = M^2 Q_{\text{rad}} z = 0$ by Theorem 1.2(3). $\square$

---

## 5. Codebase Cross-Reference Table

| Mathematical Result | `GoldstoneThoulessValatinDrazin.lean` | `OzakiHyperpowerDrazin.lean` | `GoldstoneThoulessValatin.jl` / `OzakiIterativeDrazin.jl` |
|---|---|---|---|
| Index-2 Drazin package & uniqueness ($P_{\text{core}}, Q_{\text{rad}}, M_{\text{core}}, N_{\text{rad}}$) | `Index2Drazin`, `unique`, `Pcore`, `Qrad`, `Mcore`, `Nrad`, `Nrad_sq_eq_zero` | Reuses `Index2Drazin` | `DrazinCoreRadical`, `drazin_core_radical_split`, `ozaki_iterative_drazin` |
| Fitting decomposition $V = \operatorname{im}(M^2) \oplus \ker(M^2)$ | `indexTwo_fitting_decomposition`, `isCompl_range_M_sq_ker_M_sq` | Reuses `Index2Drazin` | `ozaki_iterative_drazin` (oblique Fitting lift) |
| Symplectic orthogonality & Hessian decoupling | `SymplecticIndex2Drazin`, `ω_Pcore_Qrad`, `MD_ham`, `stab_symm`, `stab_decouple` | Reuses `SymplecticIndex2Drazin` | `verify_drazin_symplectic_certificates` (`core_rad_orth`, `MD_hamiltonian`, `core_rad_comm`) |
| Type-A Jordan chain, Type-B obstruction, $\mathcal{I}_{ab}$ symmetry & reciprocity | `goldstone_partner_extraction`, `thoulessValatin_symm`, `thoulessValatin_mul_invInertia`, `typeB_goldstone_no_cranking_partner`, `thoulessValatin_posDef` | — | `extract_thouless_valatin_tensor`, `extract_inverse_inertia`, `extract_souriau_cocycle_inertia`, `extract_souriau_inverse_inertia`, `solve_cranking_partner`, `solve_radical_cranking_ozaki` |
| Moore–Penrose failure on $J_2(\mu)$ & $\ker M \cap \operatorname{im} M \neq 0$ | `jordan2_moorePenrose_vs_drazin`, `Index2Drazin.projector_range_not_commute_of_ker_inter_range_ne_bot`, `matrix_gInv_projectors_not_commute` | — | Unit tests contrasting `ozaki_iterative_drazin` vs `pinv(M)` and `pinv(M + 1e-8 * I)` |
| Parabolic Souriau flow $\Phi(t) = I + t N_{\text{rad}}$ | `ParabolicSouriauFlow.parabolicFlow`, `parabolicFlow_add`, `parabolicFlow_preserves_symp`, `parabolicFlow_preserves_inertia`, `parabolicFlow_preserves_stab` | — | `verify_parabolic_souriau_flow`, `extract_souriau_cocycle_inertia` |
| Cranking / zero-mode + core-noise invariance | `thoulessValatin_contaminated`, `invInertia_contaminated`, `matrix_thoulessValatin_contaminated` | — | `extract_souriau_cocycle_inertia` (verified on noisy triaxial $^{64}\text{Ge}$ & synthetic systems) |
| Hyperpower $p=2,3$ steps & residual polynomial $1 - A X_m = (1 - A X_0)^{p^m}$ | `hyperpowerStep`, `hyperpowerIter`, `hyperpowerStep_residual_pow` | `hyperpowerStep_two_eq_nsStep`, `hyperpowerStep_three_eq_hyperpower3Step`, `hyperpowerStep_left_residual_pow`, `hyperpowerIter_residual_pow`, `hyperpowerIter_left_residual_pow` | `ozaki_hyperpower_step`, `ozaki_matmul` (via `Ozaki2`) |
| Hyperpower annihilator induction $X_m Q_{\text{rad}} = 0$ ($X_0 = \alpha M^2$ & $\alpha (M^2)^T M^2$) & $P_{\text{core}}$ preservation | `hyperpowerStep_mul_eq_zero`, `mul_hyperpowerStep_eq_zero`, `hyperpowerIter_invariance`, `Index2Drazin.hyperpowerIter_rad_invariance` | `hyperpowerIter_right_annihilator`, `hyperpowerIter_left_annihilator`, `hyperpowerIter_core_residual_pow`, `seedM2`, `seedM2_comp_Qrad_eq_zero`, `hyperpowerIter_comp_Qrad_eq_zero`, `hyperpowerIter_comp_Pcore_eq_self`, `Pcore_comp_hyperpowerIter_eq_self`, `hyperpowerIter_seedM2_preserves_Pcore`, `hyperpowerIter_index2_core_residual_pow`, `matrixSeedM2`, `matrixSeedM2TM2`, `matrixSeedM2TM2_mul_Qrad_eq_zero`, `matrix_hyperpowerIter_seedM2TM2_mul_Qrad_eq_zero`, `matrix_hyperpowerIter_seedM2TM2_mul_Pcore_eq_self`, `starRing_seedM2StarM2_mul_Q_eq_zero` | `ozaki_hyperpower_init` (`:m2`, `:m2tm2`), `ozaki_iterative_drazin` (`:direct`, `:squared`, `:cline_greville`, `:auto`) |
| Dikin ellipsoid flatness along $\ker M$ & $N_{\text{rad}}$ | `SymplecticIndex2Drazin.dikinEllipsoid`, `SymplecticIndex2Drazin.stab_add_ker`, `SymplecticIndex2Drazin.dikin_flat_along_radical` | `stab_add_ker_left`, `stab_add_ker_right`, `dikin_flat_along_radical_zero`, `dikin_flat_along_Nrad` | Verified via `verify_drazin_symplectic_certificates` (`index2_nilpotent`) |
