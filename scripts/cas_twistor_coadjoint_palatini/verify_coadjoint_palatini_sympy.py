#!/usr/bin/env python3
"""
Exact SymPy 1.14.0 symbolic verification of:
1. Twistor metric J, dual row Zbar = Z^H J, helicity pairing s(Z) = Zbar Z (real).
2. 1-twistor coadjoint moment map A1(Z) = Z Zbar - (s/4) I_4 (traceless, J-Hermitian,
   rank-1 massless momentum block -I * pi * pi^H, exact Souriau pairing).
3. 2-twistor (bitwistor) coadjoint moment map A2(Z1, Z2) = A1(Z1) + A1(Z2)
   (exact massive det(I * A2[2:4, 0:2]) == |<pi1, pi2>|^2 and internal SU(2) invariance).
4. Palatini-Cartan connection A = [[omega_L, I*e], [I*f, omega_R]] in su(2,2) iff
   omega_R == -omega_L^H, e^H == e, f^H == f, plus exact curvature/torsion commutator split
   and flat Bruhat Maurer-Cartan form g_+(X)^(-1) d(g_+(X)) = P(dX).
"""
import sympy as sp

I = sp.I


def mat_dagger(M):
    return M.H


def main():
    # Twistor metric J = [[0, I*I2], [-I*I2, 0]]
    J = sp.Matrix([
        [0, 0, I, 0],
        [0, 0, 0, I],
        [-I, 0, 0, 0],
        [0, -I, 0, 0],
    ])
    assert mat_dagger(J) == J, "J must be Hermitian"
    assert J * J == sp.eye(4), "J^2 must equal I_4"

    # Generic complex twistor Z1 = (w0, w1, p0, p1)
    w0, w1, p0, p1 = sp.symbols("w0 w1 p0 p1", complex=True)
    Z1 = sp.Matrix([w0, w1, p0, p1])
    Z1bar = mat_dagger(Z1) * J
    s1 = sp.expand((Z1bar * Z1)[0, 0])
    s1_expected = sp.expand(I * (sp.conjugate(w0) * p0 + sp.conjugate(w1) * p1
                                 - sp.conjugate(p0) * w0 - sp.conjugate(p1) * w1))
    assert sp.simplify(s1 - s1_expected) == 0, "helicity pairing mismatch"
    assert sp.simplify(sp.conjugate(s1) - s1) == 0, "helicity pairing must be real"

    # 1-twistor coadjoint moment map A1(Z1)
    A1 = Z1 * Z1bar - (s1 / 4) * sp.eye(4)
    assert sp.simplify(A1.trace()) == 0, "tr(A1) must vanish"
    assert (mat_dagger(A1) * J - J * A1).applyfunc(sp.expand) == sp.zeros(4, 4), \
        "A1 must be J-Hermitian"

    # (2,1) momentum block of A1(Z1)
    pi1 = sp.Matrix([p0, p1])
    mom1 = A1[2:4, 0:2]
    mom1_expected = -I * pi1 * mat_dagger(pi1)
    assert (mom1 - mom1_expected).applyfunc(sp.expand) == sp.zeros(2, 2), \
        "A1 momentum block mismatch"
    assert sp.simplify(mom1.det()) == 0, "A1 momentum block must be massless (det = 0)"

    # Souriau pairing with translation P(X) = [[0, X], [0, 0]]
    x00, x01, x10, x11 = sp.symbols("x00 x01 x10 x11", complex=True)
    X = sp.Matrix([[x00, x01], [x10, x11]])
    PX = sp.BlockMatrix([[sp.zeros(2, 2), X], [sp.zeros(2, 2), sp.zeros(2, 2)]]).as_explicit()
    pair = sp.expand((PX * A1).trace())
    pair_expected = sp.expand((-I * (mat_dagger(pi1) * X * pi1))[0, 0])
    assert sp.simplify(pair - pair_expected) == 0, "Souriau translation pairing mismatch"

    # 2-twistor (bitwistor) coadjoint moment map A2(Z1, Z2)
    u0, u1, q0, q1 = sp.symbols("u0 u1 q0 q1", complex=True)
    Z2 = sp.Matrix([u0, u1, q0, q1])
    Z2bar = mat_dagger(Z2) * J
    s2 = sp.expand((Z2bar * Z2)[0, 0])
    A2_raw = Z2 * Z2bar - (s2 / 4) * sp.eye(4)
    A2 = A1 + A2_raw
    assert sp.simplify(A2.trace()) == 0, "tr(A2) must vanish"
    assert (mat_dagger(A2) * J - J * A2).applyfunc(sp.expand) == sp.zeros(4, 4), \
        "A2 must be J-Hermitian"

    mom2_I = I * A2[2:4, 0:2]
    bracket = p0 * q1 - p1 * q0
    det_diff = sp.expand(mom2_I.det() - bracket * sp.conjugate(bracket))
    assert det_diff == 0, f"bitwistor det mismatch: {det_diff}"

    # Internal SU(2) Wigner invariance: |a|^2 + |b|^2 = 1
    ar, ai, br, bi = sp.symbols("ar ai br bi", real=True)
    a = ar + I * ai
    b = br + I * bi
    # Test on unit-circle relation via substitution |b|^2 = 1 - |a|^2 after expanding
    Z1p = a * Z1 + b * Z2
    Z2p = -sp.conjugate(b) * Z1 + sp.conjugate(a) * Z2
    A1p = Z1p * (mat_dagger(Z1p) * J) - ((mat_dagger(Z1p) * J * Z1p)[0, 0] / 4) * sp.eye(4)
    A2p = Z2p * (mat_dagger(Z2p) * J) - ((mat_dagger(Z2p) * J * Z2p)[0, 0] / 4) * sp.eye(4)
    norm_rel = ar**2 + ai**2 + br**2 + bi**2 - 1
    su2_diff = (A1p + A2p - A2).applyfunc(lambda expr: sp.rem(sp.expand(expr), norm_rel, bi))
    # Replace ar^2+ai^2+br^2+bi^2 -> 1 explicitly with exact polynomial substitution
    for r in range(4):
        for c in range(4):
            expr = sp.expand((A1p + A2p - A2)[r, c])
            reduced = sp.expand(expr.subs(bi**2, 1 - ar**2 - ai**2 - br**2))
            assert reduced == 0, f"SU(2) invariance failed at ({r},{c}): {reduced}"

    # Palatini-Cartan connection A = [[wL, e], [f, wR]] (matches bruhatUpper4 / PauliSoldering)
    def sym_mat2(name):
        return sp.Matrix([[sp.Symbol(f"{name}00", complex=True), sp.Symbol(f"{name}01", complex=True)],
                          [sp.Symbol(f"{name}10", complex=True), sp.Symbol(f"{name}11", complex=True)]])

    wL1, e1, f1, wR1 = sym_mat2("wL1"), sym_mat2("e1"), sym_mat2("f1"), sym_mat2("wR1")
    wL2, e2, f2, wR2 = sym_mat2("wL2"), sym_mat2("e2"), sym_mat2("f2"), sym_mat2("wR2")

    def cartan(wL, e, f, wR):
        return sp.BlockMatrix([[wL, e], [f, wR]]).as_explicit()

    C1 = cartan(wL1, e1, f1, wR1)
    C2 = cartan(wL2, e2, f2, wR2)
    skew = (mat_dagger(C1) * J + J * C1).applyfunc(sp.expand)
    expected_skew = sp.BlockMatrix([
        [I * (f1 - mat_dagger(f1)), I * (wR1 + mat_dagger(wL1))],
        [-I * (wL1 + mat_dagger(wR1)), -I * (e1 - mat_dagger(e1))],
    ]).as_explicit().applyfunc(sp.expand)
    assert skew == expected_skew, "Palatini-Cartan J-skew condition mismatch"

    # Curvature commutator split [C1, C2]
    comm = (C1 * C2 - C2 * C1).applyfunc(sp.expand)
    comm_expected = sp.BlockMatrix([
        [(wL1 * wL2 - wL2 * wL1) + (e1 * f2 - e2 * f1),
         (wL1 * e2 - e2 * wR1) - (wL2 * e1 - e1 * wR2)],
        [(f1 * wL2 - wR2 * f1) - (f2 * wL1 - wR1 * f2),
         (wR1 * wR2 - wR2 * wR1) + (f1 * e2 - f2 * e1)],
    ]).as_explicit().applyfunc(sp.expand)
    assert comm == comm_expected, "Palatini-Cartan curvature split mismatch"

    # Flat Bruhat Maurer-Cartan form: g_+(X)^(-1) * d(g_+(X)) == P(dX)
    dX = sym_mat2("dX")
    g_inv = sp.BlockMatrix([[sp.eye(2), -X], [sp.zeros(2, 2), sp.eye(2)]]).as_explicit()
    dg = sp.BlockMatrix([[sp.zeros(2, 2), dX], [sp.zeros(2, 2), sp.zeros(2, 2)]]).as_explicit()
    PdX = dg
    assert (g_inv * dg - PdX).applyfunc(sp.expand) == sp.zeros(4, 4), \
        "flat Bruhat Maurer-Cartan mismatch"

    # Check ambitwistor op M = Z * W with W * Z = 0
    W0, W1, W2, W3 = sp.symbols("W0 W1 W2 W3", complex=True)
    W_row = sp.Matrix([[W0, W1, W2, W3]])
    M = Z1 * W_row
    # M^2 = (W * Z) * M
    assert (M * M - (W_row * Z1)[0, 0] * M).applyfunc(sp.expand) == sp.zeros(4, 4), \
        "ambitwistor square mismatch"

    print("SYMPY_COADJOINT_PALATINI_PASS")


if __name__ == "__main__":
    main()
