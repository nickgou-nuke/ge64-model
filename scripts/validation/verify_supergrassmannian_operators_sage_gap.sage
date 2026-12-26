#!/usr/bin/env sage
# Exact symbolic CAS verification (SageMath + GAP) of all algebraic relations
# for the 5-graded Super-Grassmannian, Super-Poincare, Nambu-Gor'kov/Krein,
# and noncommutative Sp_2 / Cayley-Siegel operators.

from sage.all import *

K = QuadraticField(-1, 'i')
I_u = K.gen()

def dagger(M):
    return M.conjugate().transpose()

def comm(A, B):
    return A * B - B * A

def anticomm(A, B):
    return A * B + B * A

print("=== 1. 5-Graded Tripotent Frame & Super-Poincare (Sage over QQ[i]) ===")
# 6x6 Tripotent5Frame(2, 2, 2): P_+ (1..2), P_0 (3..4), P_- (5..6)
I6 = identity_matrix(K, 6)
Pp = diagonal_matrix(K, [1, 1, 0, 0, 0, 0])
P0 = diagonal_matrix(K, [0, 0, 1, 1, 0, 0])
Pm = diagonal_matrix(K, [0, 0, 0, 0, 1, 1])

assert Pp * Pp == Pp and P0 * P0 == P0 and Pm * Pm == Pm
assert Pp * P0 == 0 and Pp * Pm == 0 and P0 * Pm == 0
assert Pp + P0 + Pm == I6

J_grade = Pp - Pm
Gamma5 = Pp - P0 + Pm
assert J_grade**3 == J_grade
assert Gamma5**2 == I6

# Pauli matrices
s0 = matrix(K, 2, 2, [1, 0, 0, 1])
s1 = matrix(K, 2, 2, [0, 1, 1, 0])
s2 = matrix(K, 2, 2, [0, -I_u, I_u, 0])
s3 = matrix(K, 2, 2, [1, 0, 0, -1])
sig = [s0, s1, s2, s3]

def blk6(Xp, X0, Xm):
    M = zero_matrix(K, 6, 6)
    M[0:2, 0:2] = Xp
    M[2:4, 2:4] = X0
    M[4:6, 4:6] = Xm
    return M

Z2 = zero_matrix(K, 2, 2)
J = [blk6(QQ(1)/2 * s1, Z2, QQ(1)/2 * s1),
     blk6(QQ(1)/2 * s2, Z2, QQ(1)/2 * s2),
     blk6(QQ(1)/2 * s3, Z2, QQ(1)/2 * s3)]
K_boost = [blk6((I_u/2) * s1, Z2, (-I_u/2) * s1),
           blk6((I_u/2) * s2, Z2, (-I_u/2) * s2),
           blk6((I_u/2) * s3, Z2, (-I_u/2) * s3)]

P_trans = []
for mu in range(4):
    M = zero_matrix(K, 6, 6)
    M[0:2, 4:6] = sig[mu]
    P_trans.append(M)

Q_odd = []
Qbar_odd = []
for a in range(2):
    Qa = zero_matrix(K, 6, 6)
    Qba = zero_matrix(K, 6, 6)
    e = zero_matrix(K, 2, 2)
    # Q_a maps g_0 -> g_+1 (rows 0:2, cols 2:4) and g_-1 -> g_0?
    # Standard 5-graded super-Poincare on (2|2|2):
    # Q_a: E_{a, 2+a} + E_{2+a, 4+a}? Let's use the exact chiral block realization:
    # P_mu = [[0,0,sig_mu],[0,0,0],[0,0,0]] = Q_alpha Qbar_beta + Qbar_beta Q_alpha
    # Q_alpha = sqrt(2) * [[0, E_{alpha,0}, 0], [0,0,0], [0,0,0]]?
    # No: in QQ[i], take Q_a = [[0, e_a, 0], [0, 0, 0], [0, 0, 0]] with column 1 of P0,
    # and Qbar_b = [[0, 0, 0], [0, 0, 2*e_b^T], [0, 0, 0]] -> {Q_a, Qbar_b} = 2*e_a*e_b^T!
    pass

# Over QQ[i] (rational, no sqrt(2) needed):
# e_a in row a (0 or 1), col 0 of middle 2x2 block -> Q_a in g_{+1}
# row 0 of middle 2x2 block, col b of bottom 2x2 block -> Qbar_b in g_{+1}
# Actually in 5-grading, Q in g_{+1} and Qbar in g_{+1} give {Q, Qbar} in g_{+2}!
# Wait: both Q and Qbar have grade +1 so [J_grade, Q] = +1*Q and [J_grade, Qbar] = +1*Qbar,
# and {Q, Qbar} is in g_{+2} (Wait: if P_+ (row 0:2) -> P_0 (2:4) is +1, and P_0 (2:4) -> P_- (4:6) is +1,
# then (P_+ -> P_0) * (P_0 -> P_-) is (P_+ -> P_-) which is grade +2!).
# Let's check: [J_grade, E_{0..1, 2..3}] = +1 * E, [J_grade, E_{2..3, 4..5}] = +1 * E!
for a in range(2):
    Qa = zero_matrix(K, 6, 6)
    Qa[a, 2] = 1
    Q_odd.append(Qa)
    Qba = zero_matrix(K, 6, 6)
    # 2 * sig[mu] = sum_{a,b} 2*sig[mu]_{ab} E_{a,b}
    # Let's make Qbar_b have row 2, col 4+b = 2*delta, or use the exact Pauli spinor map:
    # Actually {Q_a, Qbar_b} = 2 * sum_mu (sig_mu)_{ab} P_mu? Wait:
    # In 2x2 matrices, E_{a, 4+b} = sum_mu c^mu_{ab} sig_mu!
    # Specifically, E_{0,0} = (s0+s3)/2, E_{0,1} = (s1+i*s2)/2, E_{1,0} = (s1-i*s2)/2, E_{1,1} = (s0-s3)/2.
    Qba[2, 4 + a] = 2
    Qbar_odd.append(Qba)

# Verify 5-grading eigenvalues under J_grade and parity under Gamma5
for X in J + K_boost:
    assert comm(J_grade, X) == 0
    assert Gamma5 * X * Gamma5 == X
for P in P_trans:
    assert comm(J_grade, P) == 2 * P
    assert Gamma5 * P * Gamma5 == P
    for P2 in P_trans:
        assert P * P2 == 0
for Q in Q_odd + Qbar_odd:
    assert comm(J_grade, Q) == Q
    assert Gamma5 * Q * Gamma5 == -Q

# Verify Lorentz & Poincare commutators
eps = {(0,1,2): 1, (1,2,0): 1, (2,0,1): 1, (1,0,2): -1, (2,1,0): -1, (0,2,1): -1}
for a in range(3):
    for b in range(3):
        c_jj = sum(eps.get((a,b,c), 0) * I_u * J[c] for c in range(3))
        c_jk = sum(eps.get((a,b,c), 0) * I_u * K_boost[c] for c in range(3))
        c_kk = -sum(eps.get((a,b,c), 0) * I_u * J[c] for c in range(3))
        assert comm(J[a], J[b]) == c_jj
        assert comm(J[a], K_boost[b]) == c_jk
        assert comm(K_boost[a], K_boost[b]) == c_kk
        assert comm(K_boost[a], P_trans[b + 1]) == (I_u * P_trans[0] if a == b else 0)
        assert comm(J[a], P_trans[b + 1]) == sum(eps.get((a,b,c), 0) * I_u * P_trans[c + 1] for c in range(3))
    assert comm(J[a], P_trans[0]) == 0
    assert comm(K_boost[a], P_trans[0]) == I_u * P_trans[a + 1]

# Verify SUSY anticommutators: {Q_a, Q_b} = 0, {Qbar_a, Qbar_b} = 0, {Q_a, Qbar_b} = 2 E_{a, 4+b}
# Check exact linear relation to P_trans:
# 2*E_{0,4+0} = P0 + P3, 2*E_{0,4+1} = P1 + i*P2, 2*E_{1,4+0} = P1 - i*P2, 2*E_{1,4+1} = P0 - P3
assert anticomm(Q_odd[0], Qbar_odd[0]) == P_trans[0] + P_trans[3]
assert anticomm(Q_odd[0], Qbar_odd[1]) == P_trans[1] + I_u * P_trans[2]
assert anticomm(Q_odd[1], Qbar_odd[0]) == P_trans[1] - I_u * P_trans[2]
assert anticomm(Q_odd[1], Qbar_odd[1]) == P_trans[0] - P_trans[3]
for a in range(2):
    for b in range(2):
        assert anticomm(Q_odd[a], Q_odd[b]) == 0
        assert anticomm(Qbar_odd[a], Qbar_odd[b]) == 0

# Verify Super-Jacobi identities for all (even, odd, odd) and (odd, odd, odd) triples
even_basis = J + K_boost + P_trans
odd_basis = Q_odd + Qbar_odd
for B in even_basis:
    for F1 in odd_basis:
        for F2 in odd_basis:
            lhs = comm(B, anticomm(F1, F2))
            rhs = anticomm(comm(B, F1), F2) + anticomm(F1, comm(B, F2))
            assert lhs == rhs
for F1 in odd_basis:
    for F2 in odd_basis:
        for F3 in odd_basis:
            sj = comm(F1, anticomm(F2, F3)) + comm(F2, anticomm(F3, F1)) + comm(F3, anticomm(F1, F2))
            assert sj == 0
print("  [OK] All 5-grading, Lorentz, Poincare, SUSY, and Super-Jacobi relations exact over QQ[i]!")

print("=== 2. GAP LieAlgebra Verification of iso(3,1) Structure & Jacobi ===")
# Express the 10 even generators as a 10-dim Lie algebra over CF(4) in GAP
even_mats = even_basis
V_mat = MatrixSpace(K, 6, 6)
# Build structure constants table over K (using i -> E(4) in GAP)
# Actually over R, i*J_a, i*K_a, P_mu? No, in complexified Lie algebra over CF(4):
basis_vecs = [vector(K, m.list()) for m in even_mats]
M_basis = matrix(K, basis_vecs).transpose()
assert M_basis.rank() == 10

def coords_in_even(M):
    return M_basis.solve_right(vector(K, M.list()))

def to_gap_cf4(val):
    a, b = val[0], val[1]
    return f"({a})+({b})*E(4)"

T_lines = ["T := EmptySCTable(10, 0, \"antisymmetric\");;"]
for i in range(10):
    for j in range(i + 1, 10):
        c = coords_in_even(comm(even_mats[i], even_mats[j]))
        entries = []
        for idx, coeff in enumerate(c):
            if coeff != 0:
                entries.append(f"{to_gap_cf4(coeff)}, {idx+1}")
        if entries:
            T_lines.append(f"SetEntrySCTable(T, {i+1}, {j+1}, [{', '.join(entries)}]);")
T_lines.append("L := LieAlgebraByStructureConstants(CF(4), T);")
gap_script = "\n".join(T_lines)
gap.eval(gap_script)
assert int(gap("Dimension(L)")) == 10
assert str(gap("IsLieAlgebra(L)")) == "true"
assert int(gap("Dimension(LieSolvableRadical(L))")) == 4
assert int(gap("Dimension(LieDerivedSubalgebra(L))")) == 10
print("  [OK] GAP verified Dimension(iso(3,1))=10, IsLieAlgebra=true (Jacobi), solvable radical dim=4 (P_mu), derived dim=10!")

print("=== 3. Nambu-Gor'kov / Krein / Particle-Hole & Grade-0 Separation (Sage over QQ[i]) ===")
# 4x4 Nambu-Gor'kov carrier (n=2 orbitals -> 4x4 Nambu matrix), embedded in g_0 of Tripotent5Frame(2, 4, 2)
h0 = matrix(K, 2, 2, [-2, 1 + I_u, 1 - I_u, 3])
D0 = matrix(K, 2, 2, [0, 1, -1, 0])  # antisymmetric pairing D0^T = -D0
assert h0 == dagger(h0)
assert D0.transpose() == -D0

H_nambu = block_matrix(K, [[h0, D0], [-D0.conjugate(), -h0.transpose()]])
H_krein_bdg = block_matrix(K, [[h0, D0], [D0.conjugate(), -h0.transpose()]])
K_krein = block_matrix(K, [[identity_matrix(K, 2), zero_matrix(K, 2)],
                           [zero_matrix(K, 2), -identity_matrix(K, 2)]])
eta_nambu = block_matrix(K, [[zero_matrix(K, 2), identity_matrix(K, 2)],
                             [identity_matrix(K, 2), zero_matrix(K, 2)]])
assert K_krein**2 == identity_matrix(K, 4)
assert eta_nambu**2 == identity_matrix(K, 4)
assert H_nambu == dagger(H_nambu)
assert K_krein * H_krein_bdg * K_krein == dagger(H_krein_bdg)
assert eta_nambu * H_nambu * eta_nambu == -H_nambu.conjugate()

# Embed H_nambu in g_0 of Tripotent5Frame(2, 4, 2)
Pp8 = diagonal_matrix(K, [1,1, 0,0,0,0, 0,0])
P08 = diagonal_matrix(K, [0,0, 1,1,1,1, 0,0])
Pm8 = diagonal_matrix(K, [0,0, 0,0,0,0, 1,1])
J_grade8 = Pp8 - Pm8
H_emb = zero_matrix(K, 8, 8)
H_emb[2:6, 2:6] = H_nambu
P_nilp8 = zero_matrix(K, 8, 8)
P_nilp8[0:2, 6:8] = s0
assert comm(J_grade8, H_emb) == 0
assert comm(J_grade8, P_nilp8) == 2 * P_nilp8
assert P_nilp8**2 == 0
assert H_emb * P_nilp8 == 0 and P_nilp8 * H_emb == 0
print("  [OK] Nambu-Gor'kov Krein-Hermiticity, PH-conjugation, grade-0 containment, and g_{+2} separation exact!")

print("=== 4. Noncommutative Sp_2(M_2(QQ[i])) / Cayley-PG / Siegel Domain (Sage over QQ[i]) ===")
def sp2_check(a, b, c, d):
    I2 = identity_matrix(K, 2)
    assert dagger(a)*c - dagger(c)*a == 0
    assert dagger(b)*d - dagger(d)*b == 0
    assert dagger(a)*d - dagger(c)*b == I2
    assert a*dagger(b) - b*dagger(a) == 0
    assert c*dagger(d) - d*dagger(c) == 0
    assert a*dagger(d) - b*dagger(c) == I2

def sp2_mul(g1, g2):
    a1,b1,c1,d1 = g1
    a2,b2,c2,d2 = g2
    return (a1*a2 + b1*c2, a1*b2 + b1*d2, c1*a2 + d1*c2, c1*b2 + d1*d2)

I2 = identity_matrix(K, 2)
Z2 = zero_matrix(K, 2, 2)
B1 = matrix(K, 2, 2, [1, I_u, -I_u, 2])
C1 = matrix(K, 2, 2, [2, -1, -1, 1])
B2 = matrix(K, 2, 2, [-1, 2*I_u, -2*I_u, 3])
g1 = sp2_mul((I2, B1, Z2, I2), (I2, Z2, C1, I2))
g2 = sp2_mul((I2, Z2, C1, I2), (I2, B2, Z2, I2))
g12 = sp2_mul(g1, g2)
sp2_check(*g1)
sp2_check(*g2)
sp2_check(*g12)

X1 = matrix(K, 2, 2, [1, I_u, -I_u, 2])
Y1 = matrix(K, 2, 2, [3, 1, 1, 2])
Z1 = X1 + I_u * Y1

def sp2_j(g, Z): return g[2]*Z + g[3]
def sp2_mobius(g, Z): return (g[0]*Z + g[1]) * sp2_j(g, Z).inverse()
def op_im(Z): return (-I_u / 2) * (Z - dagger(Z))

W2 = sp2_mobius(g2, Z1)
assert sp2_j(g12, Z1) == sp2_j(g1, W2) * sp2_j(g2, Z1)
assert sp2_mobius(g1, W2) == sp2_mobius(g12, Z1)

u1 = sp2_j(g1, Z1)
W1 = sp2_mobius(g1, Z1)
Q_mom = (Z1 - dagger(Z1)).inverse()
assert (u1 * Q_mom * dagger(u1)) * (W1 - dagger(W1)) == I2

v1 = W1 + I_u * I2
W_cay = (W1 - I_u * I2) * v1.inverse()
vu_inv = (v1 * u1).inverse()
assert I2 - dagger(W_cay) * W_cay == 4 * dagger(vu_inv) * op_im(Z1) * vu_inv
print("  [OK] Noncommutative Sp_2 group, 1-cocycle, Souriau momentum modularity, and Cayley-Siegel defect exact over QQ[i]!")

print("=== 5. Dirac Conjugation = Krein Unitarity & CPT Symmetry (Sage over QQ[i]) ===")
g0 = block_matrix(K, [[s0, Z2], [Z2, -s0]])
g1_d = block_matrix(K, [[Z2, s1], [-s1, Z2]])
g2_d = block_matrix(K, [[Z2, s2], [-s2, Z2]])
g3_d = block_matrix(K, [[Z2, s3], [-s3, Z2]])
gammas = [g0, g1_d, g2_d, g3_d]
eta_mink = [1, -1, -1, -1]
I4 = identity_matrix(K, 4)
for mu in range(4):
    for nu in range(4):
        assert anticomm(gammas[mu], gammas[nu]) == (2 * eta_mink[mu] * I4 if mu == nu else 0)
assert g0 == dagger(g0) and g0**2 == I4

g5 = I_u * g0 * g1_d * g2_d * g3_d
assert g5 == dagger(g5) and g5**2 == I4
assert dagger(g5) * g0 == -g0 * g5
for mu in range(4):
    assert anticomm(g5, gammas[mu]) == 0
    for nu in range(4):
        M_munu = (I_u / 4) * comm(gammas[mu], gammas[nu])
        assert dagger(M_munu) * g0 == g0 * M_munu             # Krein-Hermitian => exp(-i w M) is Krein-unitary
        assert dagger(-I_u * M_munu) * g0 + g0 * (-I_u * M_munu) == 0
        assert comm(g5, M_munu) == 0                           # CPT chirality commutes with all Lorentz generators
print("  [OK] Dirac conjugation = Krein unitarity (M^dag gamma0 = gamma0 M) & CPT [gamma5, M^{mu,nu}] = 0 exact!")
print("ALL SAGE + GAP VERIFICATIONS PASSED!")
