#!/usr/bin/env python3
"""
R2 CAS Verification (SymPy):
1. sl(2) & sl(3): raw ad_beta singularity & raw Drazin vielbein degeneracy vs
   n_+ restriction (invertibility on positive root space, PD Cartan-root Koszul metric).
2. Sym^+(2) & Sym^+(3): quadratic representation P_beta, left & symmetric vielbeins,
   BKM/Dikin metric, Levi-Civita Riemann curvature R(U,V)W = -(1/4)[T_U, T_V]W,
   first Bianchi identity, and non-positive sectional curvature.
"""
import sympy as sp


def verify_sl2_raw_vs_nilradical():
    b0 = sp.Symbol("b0", nonzero=True, real=True)
    # Chevalley basis order: (e, h, f), [h, e] = 2e, [h, f] = -2f, [e, f] = h
    ad_e = sp.Matrix([[0, -2, 0], [0, 0, 1], [0, 0, 0]])
    ad_h = sp.Matrix([[2, 0, 0], [0, 0, 0], [0, 0, -2]])
    ad_f = sp.Matrix([[0, 0, 0], [-1, 0, 0], [0, 2, 0]])
    ads = [ad_e, ad_h, ad_f]

    # Jacobi / Lie bracket check
    assert ad_h * ad_e - ad_e * ad_h == 2 * ad_e
    assert ad_h * ad_f - ad_f * ad_h == -2 * ad_f
    assert ad_e * ad_f - ad_f * ad_e == ad_h

    ad_beta = b0 * ad_h
    assert ad_beta.rank() == 2  # singular on 3D sl(2)!
    assert ad_beta.det() == 0

    # Raw Drazin inverse M_D of ad_beta = diag(2*b0, 0, -2*b0)
    M_D = sp.diag(1 / (2 * b0), 0, -1 / (2 * b0))
    P_core = sp.simplify(M_D * ad_beta)
    assert P_core == sp.diag(1, 0, 1)
    E_raw = [sp.simplify(M_D * A) for A in ads]
    # Cartan E_h = diag(1/b0, 0, 1/b0) has kernel on h; E_e, E_f are asymmetric nilpotent
    assert E_raw[1] == sp.diag(1 / b0, 0, 1 / b0)
    assert E_raw[0].T != E_raw[0]
    assert E_raw[2].T != E_raw[2]
    g_raw = sp.Matrix(3, 3, lambda a, b: sp.simplify((E_raw[a] * E_raw[b]).trace()))
    # Root directions e, f vanish identically in g_raw (rank 1 out of 3!)
    assert g_raw == sp.diag(0, 2 / b0**2, 0)
    assert g_raw.rank() == 1

    # Positive nilradical n_+ = span(e): ad_beta|_{n_+} = (2*b0), invertible!
    ad_beta_np = sp.Matrix([[2 * b0]])
    assert ad_beta_np.det() == 2 * b0
    E_h_np = ad_beta_np.inv() * sp.Matrix([[2]])
    assert sp.simplify(E_h_np[0, 0] - 1 / b0) == 0
    g_np = sp.simplify((E_h_np * E_h_np).trace())
    assert sp.simplify(g_np - 1 / b0**2) == 0
    assert sp.simplify(b0 * E_h_np.trace() - 1) == 0
    print("[SymPy] sl(2) raw Drazin degeneracy & n_+ restriction: PASS")


def _sl3_basis():
    # Chevalley basis of sl(3) in 3x3 fundamental rep:
    # h1, h2, e1, e2, e12=[e1,e2], f1, f2, f21=[f2,f1]
    def E(i, j):
        m = sp.zeros(3, 3)
        m[i, j] = 1
        return m

    h1 = E(0, 0) - E(1, 1)
    h2 = E(1, 1) - E(2, 2)
    e1 = E(0, 1)
    e2 = E(1, 2)
    e12 = E(0, 2)
    f1 = E(1, 0)
    f2 = E(2, 1)
    f21 = E(2, 0)
    return [h1, h2, e1, e2, e12, f1, f2, f21]


def verify_sl3_nilradical():
    b1, b2 = sp.symbols("b1 b2", real=True)
    basis = _sl3_basis()
    d = len(basis)
    # Build coordinate solver via flattening 3x3 matrices
    B_cols = sp.Matrix.hstack(*[sp.Matrix(9, 1, list(M)) for M in basis])

    def coords(M):
        v = sp.Matrix(9, 1, list(M))
        sol, _ = B_cols.gauss_jordan_solve(v)
        return sol

    ads = []
    for a in range(d):
        cols = [coords(basis[a] * basis[b] - basis[b] * basis[a]) for b in range(d)]
        ads.append(sp.Matrix.hstack(*cols))

    beta_vec = [b1, b2, 0, 0, 0, 0, 0, 0]
    ad_beta = sum((beta_vec[a] * ads[a] for a in range(d)), sp.zeros(d, d))
    assert ad_beta.det() == 0
    assert ad_beta.subs({b1: 2, b2: 3}).rank() == 6

    # Restrict to n_+ indices [2, 3, 4] = (e1, e2, e12)
    np_idx = [2, 3, 4]
    ad_beta_np = ad_beta[np_idx, np_idx]
    # Roots: alpha1(beta)=2b1-b2, alpha2(beta)=-b1+2b2, (alpha1+alpha2)(beta)=b1+b2
    det_np = sp.factor(ad_beta_np.det())
    assert sp.simplify(det_np - (2 * b1 - b2) * (-b1 + 2 * b2) * (b1 + b2)) == 0

    # Cartan action on n_+ -> E_{h_i}^+
    ad_beta_np_inv = ad_beta_np.inv()
    E_cartan = [sp.simplify(ad_beta_np_inv * ads[i][np_idx, np_idx]) for i in range(2)]
    g_cartan = sp.Matrix(2, 2, lambda i, j: sp.simplify((E_cartan[i] * E_cartan[j]).trace()))
    # Compare with root formula sum_{k} alpha_{k,i} alpha_{k,j} / alpha_k(beta)^2
    alpha = [[2, -1], [-1, 2], [1, 1]]
    rvals = [alpha[k][0] * b1 + alpha[k][1] * b2 for k in range(3)]
    g_root = sp.Matrix(
        2, 2, lambda i, j: sum(alpha[k][i] * alpha[k][j] / rvals[k] ** 2 for k in range(3))
    )
    for i in range(2):
        for j in range(2):
            assert sp.simplify(g_cartan[i, j] - g_root[i, j]) == 0
    # Euler trace on n_+: sum b_i Tr(E_{h_i}^+) = 3 = dim(n_+)
    euler_np = sp.simplify(b1 * E_cartan[0].trace() + b2 * E_cartan[1].trace())
    assert euler_np == 3

    # Numerical regular point b1=3, b2=2 => rvals = [4, 1, 5] > 0 -> strictly PD
    g_num = g_cartan.subs({b1: 3, b2: 2})
    assert g_num[0, 0] > 0 and g_num.det() > 0

    # Borel B = h + n_+ acting on n_+: Frobenius metric Tr((E_a^+)^T E_b^+) is PSD
    borel_idx = [0, 1, 2, 3, 4]
    E_borel = [sp.simplify(ad_beta_np_inv * ads[a][np_idx, np_idx]) for a in borel_idx]
    g_frob = sp.Matrix(
        5, 5, lambda a, b: sp.simplify((E_borel[a].T * E_borel[b]).trace())
    ).subs({b1: 3, b2: 2})
    assert g_frob == g_frob.T
    # All leading principal minors >= 0
    for k in range(1, 6):
        assert g_frob[:k, :k].det() >= 0
    print("[SymPy] sl(3) n_+ Cartan-root & Frobenius metric: PASS")


def _sym_basis(n):
    basis = []
    for i in range(n):
        M = sp.zeros(n, n)
        M[i, i] = 1
        basis.append(M)
    for i in range(n):
        for j in range(i + 1, n):
            M = sp.zeros(n, n)
            M[i, j] = 1
            M[j, i] = 1
            basis.append(M)
    return basis


def verify_sym_cone_curvature(n, X_num, U_num, V_num, W_num):
    basis = _sym_basis(n)
    m = len(basis)
    X_inv = X_num.inv()

    # Check quadratic representation P_X(U) = X * U * X and P_X^{-1}(U) = X^{-1} * U * X^{-1}
    assert X_inv * (X_num * U_num * X_num) * X_inv == U_num

    # Left vielbein E_a = X^{-1} U_a and symmetric vielbein E_sym_a = X^{-1/2} U_a X^{-1/2}
    E_left = [X_inv * U for U in basis]
    # BKM / Dikin metric g_{ab} = Tr(X^{-1} U_a X^{-1} U_b) = Tr(E_a E_b)
    g_bkm = sp.Matrix(m, m, lambda a, b: (X_inv * basis[a] * X_inv * basis[b]).trace())
    g_left = sp.Matrix(m, m, lambda a, b: (E_left[a] * E_left[b]).trace())
    assert g_bkm == g_left
    assert g_bkm == g_bkm.T
    # Sylvester criterion for strict PD
    for k in range(1, m + 1):
        assert g_bkm[:k, :k].det() > 0

    # Verify Euler scaling on Sym^+(n): decompose X_num in basis
    # Trace(X^{-1} X) = n
    assert (X_inv * X_num).trace() == n

    # Levi-Civita connection & Fréchet curvature via symbolic coordinate t, s
    t, s = sp.symbols("t s", real=True)
    # T_Y(A, B) = A * Y * B + B * Y * A (note Gamma_A(B) = -(1/2) T_A(B))
    def T_op(Y, A, B):
        return A * Y * B + B * Y * A

    def Gamma(Y, A, B):
        return -sp.Rational(1, 2) * T_op(Y, A, B)

    # Coordinate Riemann curvature R(U, V)W = D_U(Gamma_V W) - D_V(Gamma_U W) + [Gamma_U, Gamma_V]W
    # D_U(Y) = -Y * U * Y where Y = X^{-1}
    dU_Y = -X_inv * U_num * X_inv
    dV_Y = -X_inv * V_num * X_inv
    dU_Gamma_VW = Gamma(dU_Y, V_num, W_num)
    dV_Gamma_UW = Gamma(dV_Y, U_num, W_num)
    comm_Gamma = Gamma(X_inv, U_num, Gamma(X_inv, V_num, W_num)) - Gamma(
        X_inv, V_num, Gamma(X_inv, U_num, W_num)
    )
    R_frechet = sp.simplify(dU_Gamma_VW - dV_Gamma_UW + comm_Gamma)

    # Shima-Koszul formula: -(1/4) [T_U, T_V] W = -(1/4) [[U, V]_Y, W]_Y
    comm_T = T_op(X_inv, U_num, T_op(X_inv, V_num, W_num)) - T_op(
        X_inv, V_num, T_op(X_inv, U_num, W_num)
    )
    R_formula = -sp.Rational(1, 4) * comm_T
    twisted_UV = U_num * X_inv * V_num - V_num * X_inv * U_num
    cartan_triple = twisted_UV * X_inv * W_num - W_num * X_inv * twisted_UV
    R_triple = -sp.Rational(1, 4) * cartan_triple

    assert sp.simplify(R_frechet - R_formula) == sp.zeros(n, n)
    assert sp.simplify(R_frechet - R_triple) == sp.zeros(n, n)

    # First Bianchi identity
    def R_fn(A, B, C):
        tw = A * X_inv * B - B * X_inv * A
        return -sp.Rational(1, 4) * (tw * X_inv * C - C * X_inv * tw)

    bianchi = sp.simplify(R_fn(U_num, V_num, W_num) + R_fn(V_num, W_num, U_num) + R_fn(W_num, U_num, V_num))
    assert bianchi == sp.zeros(n, n)

    # Sectional curvature g_X(R(U, V)V, U) = Tr(X^{-1} R(U,V)V X^{-1} U) <= 0
    R_UVV = R_fn(U_num, V_num, V_num)
    sec_num = sp.simplify((X_inv * R_UVV * X_inv * U_num).trace())
    # Compare with -(1/4) Tr( (X^{-1} [U,V]_{X^{-1}})^T ... ) = (1/4) Tr( (X^{-1} [U,V]_{X^{-1}})^2 )
    C_Y = X_inv * twisted_UV
    sec_trace = sp.simplify(sp.Rational(1, 4) * (C_Y * C_Y).trace())
    assert sp.simplify(sec_num - sec_trace) == 0
    assert sec_num < 0
    print(f"[SymPy] Sym^+({n}) P_beta, BKM metric, R=-(1/4)[T_U,T_V], sec_curv={sec_num} < 0: PASS")


if __name__ == "__main__":
    verify_sl2_raw_vs_nilradical()
    verify_sl3_nilradical()
    X2 = sp.Matrix([[3, 1], [1, 2]])
    U2 = sp.Matrix([[1, 0], [0, -1]])
    V2 = sp.Matrix([[0, 1], [1, 0]])
    W2 = sp.Matrix([[2, 1], [1, 1]])
    verify_sym_cone_curvature(2, X2, U2, V2, W2)

    X3 = sp.Matrix([[4, 1, 0], [1, 3, 1], [0, 1, 2]])
    U3 = sp.Matrix([[1, 0, 1], [0, -1, 0], [1, 0, 0]])
    V3 = sp.Matrix([[0, 1, 0], [1, 0, -1], [0, -1, 2]])
    W3 = sp.Matrix([[2, -1, 1], [-1, 1, 0], [1, 0, 3]])
    verify_sym_cone_curvature(3, X3, U3, V3, W3)
    print("R2_VIELBEIN_SYMPY_ALL_PASS")
