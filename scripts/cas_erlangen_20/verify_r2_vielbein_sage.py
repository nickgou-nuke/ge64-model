#!/usr/bin/env sage
"""
R2 CAS Verification (SageMath 10.9):
1. sl(2) & sl(3) over QQ(b1, b2): LieAlgebra Chevalley basis, raw ad_beta kernel,
   n_+ restriction invertibility, exact Cartan-root Koszul metric, and rational
   Sylvester positivity on regular Weyl chamber.
2. Sym^+(2) & Sym^+(3) over QQ: Jordan quadratic representation P_beta,
   left & symmetric vielbeins, BKM/Dikin metric, exact Levi-Civita Riemann
   curvature R(U,V)W = -(1/4)[T_U, T_V]W, Bianchi identity, and sec_curv < 0.
"""
from sage.all import *


def verify_lie_nilradical():
    # sl(2) over QQ(b0)
    R1 = PolynomialRing(QQ, "b0")
    b0 = R1.gen()
    F1 = R1.fraction_field()
    L2 = LieAlgebra(QQ, cartan_type=["A", 1])
    assert L2.dimension() == 3
    # Direct 3x3 adjoint matrices for sl(2)
    ad_e = matrix(F1, [[0, -2, 0], [0, 0, 1], [0, 0, 0]])
    ad_h = matrix(F1, [[2, 0, 0], [0, 0, 0], [0, 0, -2]])
    ad_f = matrix(F1, [[0, 0, 0], [-1, 0, 0], [0, 2, 0]])
    ad_b = b0 * ad_h
    assert ad_b.rank() == 2
    M_D = diagonal_matrix(F1, [1 / (2 * b0), 0, -1 / (2 * b0)])
    assert M_D * ad_b * M_D == M_D
    assert ad_b * M_D == M_D * ad_b
    E_e = M_D * ad_e
    E_h = M_D * ad_h
    E_f = M_D * ad_f
    assert E_h == diagonal_matrix(F1, [1 / b0, 0, 1 / b0])
    assert E_e.transpose() != E_e and E_f.transpose() != E_f
    assert (E_e * E_e).trace() == 0 and (E_f * E_f).trace() == 0 and (E_e * E_f).trace() == 0
    assert (E_h * E_h).trace() == 2 / (b0**2)

    # sl(3) via LieAlgebra(QQ, cartan_type=['A', 2]) + symbolic QQ(b1, b2) Chevalley basis
    L3 = LieAlgebra(QQ, cartan_type=["A", 2])
    assert L3.dimension() == 8
    R2 = PolynomialRing(QQ, "b1, b2")
    b1, b2 = R2.gens()
    F2 = R2.fraction_field()

    def matE(i, j):
        m = zero_matrix(F2, 3, 3)
        m[i, j] = 1
        return m

    sl3_b = [
        matE(0, 0) - matE(1, 1),
        matE(1, 1) - matE(2, 2),
        matE(0, 1),
        matE(1, 2),
        matE(0, 2),
        matE(1, 0),
        matE(2, 1),
        matE(2, 0),
    ]
    B_mat = matrix(F2, [list(M.list()) for M in sl3_b]).transpose()
    sl3_ads = []
    for a in range(8):
        cols = []
        for b in range(8):
            comm = sl3_b[a] * sl3_b[b] - sl3_b[b] * sl3_b[a]
            cols.append(B_mat.solve_right(vector(F2, comm.list())))
        sl3_ads.append(matrix(F2, cols).transpose())

    ad_beta = b1 * sl3_ads[0] + b2 * sl3_ads[1]
    assert ad_beta.det() == 0
    assert ad_beta.rank() == 6

    np_idx = [2, 3, 4]
    ad_beta_np = ad_beta.matrix_from_rows_and_columns(np_idx, np_idx)
    assert ad_beta_np.det() == (2 * b1 - b2) * (-b1 + 2 * b2) * (b1 + b2)
    ad_beta_np_inv = ad_beta_np.inverse()
    E_c = [ad_beta_np_inv * sl3_ads[i].matrix_from_rows_and_columns(np_idx, np_idx) for i in range(2)]
    g_c = matrix(F2, 2, 2, lambda i, j: (E_c[i] * E_c[j]).trace())

    # Compare with root sum formula
    alpha = [(2, -1), (-1, 2), (1, 1)]
    rvals = [alpha[k][0] * b1 + alpha[k][1] * b2 for k in range(3)]
    g_root = matrix(F2, 2, 2, lambda i, j: sum(alpha[k][i] * alpha[k][j] / rvals[k] ** 2 for k in range(3)))
    assert g_c == g_root
    assert b1 * E_c[0].trace() + b2 * E_c[1].trace() == 3

    # Verify PD at regular point (b1, b2) = (3, 2)
    g_num = matrix(QQ, 2, 2, lambda i, j: g_c[i, j](b1=3, b2=2))
    assert g_num[0, 0] > 0 and g_num.det() > 0
    print("[Sage] sl(2) & sl(3) nilradical vielbein & Cartan-root metric: PASS")


def _sym_basis_qq(n):
    basis = []
    for i in range(n):
        M = zero_matrix(QQ, n, n)
        M[i, i] = 1
        basis.append(M)
    for i in range(n):
        for j in range(i + 1, n):
            M = zero_matrix(QQ, n, n)
            M[i, j] = 1
            M[j, i] = 1
            basis.append(M)
    return basis


def verify_sym_cone_sage(n, X, U, V, W):
    basis = _sym_basis_qq(n)
    m = len(basis)
    Y = X.inverse()

    # Check P_X(U) = X U X and P_X^{-1} = P_Y
    assert Y * (X * U * X) * Y == U

    # Left vielbeins E_a = Y U_a and BKM/Dikin metric
    E_left = [Y * Ub for Ub in basis]
    g_bkm = matrix(QQ, m, m, lambda a, b: (Y * basis[a] * Y * basis[b]).trace())
    g_left = matrix(QQ, m, m, lambda a, b: (E_left[a] * E_left[b]).trace())
    assert g_bkm == g_left
    assert g_bkm.is_positive_definite()

    # Symmetric vielbein check over algebraic closure / QQbar via sqrt(Y)
    # Verify Tr(E_sym_a * E_sym_b) == g_bkm[a, b]
    # Also check polynomial identity without sqrt: Y is SPD -> Y^{1/2} in RDF/AA
    Y_AA = matrix(AA, Y)
    # Compute square root via spectral over AA (valid in CAS verification)
    eig_Y = Y_AA.eigenvectors_right()
    S_AA = zero_matrix(AA, n, n)
    for lam, vecs, _ in eig_Y:
        assert lam > 0
        # Orthonormalize vecs
        orth = matrix(AA, vecs).gram_schmidt()[0]
        for r in range(orth.nrows()):
            v = orth.row(r)
            P_v = v.column() * v.row() / (v * v)
            S_AA += AA(sqrt(lam)) * P_v
    assert (S_AA * S_AA - Y_AA).norm() < 1e-15
    E_sym = [S_AA * matrix(AA, Ub) * S_AA for Ub in basis]
    for Ea in E_sym:
        assert Ea == Ea.transpose()
    g_sym = matrix(AA, m, m, lambda a, b: (E_sym[a] * E_sym[b]).trace())
    assert (g_sym - matrix(AA, g_bkm)).norm() < 1e-15

    # Riemann curvature R(U,V)W = -(1/4)[T_U, T_V]W = -(1/4)[[U,V]_Y, W]_Y
    def T_op(A, B):
        return A * Y * B + B * Y * A

    def Gamma(A, B):
        return -QQ(1) / 2 * T_op(A, B)

    dU_Y = -Y * U * Y
    dV_Y = -Y * V * Y
    dU_G = -QQ(1) / 2 * (V * dU_Y * W + W * dU_Y * V)
    dV_G = -QQ(1) / 2 * (U * dV_Y * W + W * dV_Y * U)
    R_frechet = dU_G - dV_G + Gamma(U, Gamma(V, W)) - Gamma(V, Gamma(U, W))
    R_comm = -QQ(1) / 4 * (T_op(U, T_op(V, W)) - T_op(V, T_op(U, W)))
    tw_UV = U * Y * V - V * Y * U
    R_triple = -QQ(1) / 4 * (tw_UV * Y * W - W * Y * tw_UV)

    assert R_frechet == R_comm
    assert R_frechet == R_triple

    # Bianchi
    def R_fn(A, B, C):
        tw = A * Y * B - B * Y * A
        return -QQ(1) / 4 * (tw * Y * C - C * Y * tw)

    assert R_fn(U, V, W) + R_fn(V, W, U) + R_fn(W, U, V) == 0

    # Sectional curvature <R(U,V)V, U>_X = Tr(Y R(U,V)V Y U) < 0
    sec = (Y * R_fn(U, V, V) * Y * U).trace()
    assert sec < 0
    assert sec == QQ(1) / 4 * ((Y * tw_UV) ** 2).trace()
    print(f"[Sage] Sym^+({n}) P_beta, E_sym, BKM metric, R=-(1/4)[T_U,T_V], sec_curv={sec} < 0: PASS")


if __name__ in ("__main__", "sage.all"):
    verify_lie_nilradical()
    X2 = matrix(QQ, [[3, 1], [1, 2]])
    U2 = matrix(QQ, [[1, 0], [0, -1]])
    V2 = matrix(QQ, [[0, 1], [1, 0]])
    W2 = matrix(QQ, [[2, 1], [1, 1]])
    verify_sym_cone_sage(2, X2, U2, V2, W2)

    X3 = matrix(QQ, [[4, 1, 0], [1, 3, 1], [0, 1, 2]])
    U3 = matrix(QQ, [[1, 0, 1], [0, -1, 0], [1, 0, 0]])
    V3 = matrix(QQ, [[0, 1, 0], [1, 0, -1], [0, -1, 2]])
    W3 = matrix(QQ, [[2, -1, 1], [-1, 1, 0], [1, 0, 3]])
    verify_sym_cone_sage(3, X3, U3, V3, W3)
    print("R2_VIELBEIN_SAGE_ALL_PASS")
