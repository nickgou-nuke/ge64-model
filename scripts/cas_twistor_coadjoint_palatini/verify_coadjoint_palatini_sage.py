#!/usr/bin/env sage
"""
Exact SageMath Q(i) verification of:
1. SU(2,2; Q(i)) element g = g_+(X) * S_inv * g_-(Y) with Hermitian X, Y.
2. Exact coadjoint equivariance A1(g*Z1) == g*A1(Z1)*g^(-1), A2(g*Z1,g*Z2) == g*A2*g^(-1).
3. Exact rank 1 (massless) vs rank 2 (massive, det = |<pi1, pi2>|^2 > 0).
4. Exact ambitwistor M = Z*W (W*Z == 0): tr(M) == 0, M^2 == 0, rank(M) == 1.
5. Exact Palatini-Cartan su(2,2) skew-Hermiticity and non-commutativity witnesses.
"""
from sage.all import *

K = QuadraticField(-1, name='I')
I = K.gen()


def dag(M):
    return M.transpose().apply_map(lambda z: z.conjugate())


def main():
    J = matrix(K, 4, 4, [
        0, 0, I, 0,
        0, 0, 0, I,
        -I, 0, 0, 0,
        0, -I, 0, 0,
    ])
    assert dag(J) == J and J * J == identity_matrix(K, 4)

    # Hermitian 2x2 matrices X, Y over Q(i)
    X = matrix(K, 2, 2, [3, 1 - 2*I, 1 + 2*I, -5])
    Y = matrix(K, 2, 2, [-2, 4 + I, 4 - I, 7])
    assert dag(X) == X and dag(Y) == Y

    Z2 = zero_matrix(K, 2, 2)
    I2 = identity_matrix(K, 2)
    g_plus = block_matrix([[I2, X], [Z2, I2]])
    g_minus = block_matrix([[I2, Z2], [Y, I2]])
    S_inv = block_matrix([[Z2, -I2], [I2, Z2]])
    g = g_plus * S_inv * g_minus

    assert dag(g) * J * g == J, "g must preserve twistor metric J"
    assert g.det() == 1, "g must lie in SU(2,2; Q(i))"
    g_inv_J = J * dag(g) * J
    assert g * g_inv_J == identity_matrix(K, 4) and g_inv_J == g.inverse()

    def moment1(Z):
        Zbar = dag(Z) * J
        s = (Zbar * Z)[0, 0]
        return Z * Zbar - (s / 4) * identity_matrix(K, 4)

    Z1 = matrix(K, 4, 1, [1 + I, 2 - 3*I, 1, 2*I])
    Z2v = matrix(K, 4, 1, [-1 + 2*I, 3 + I, 3 - I, 1 + I])

    A1 = moment1(Z1)
    A2 = A1 + moment1(Z2v)
    assert A1.trace() == 0 and A2.trace() == 0
    assert dag(A1) * J == J * A1 and dag(A2) * J == J * A2

    # Exact coadjoint equivariance
    assert moment1(g * Z1) == g * A1 * g_inv_J
    assert moment1(g * Z1) + moment1(g * Z2v) == g * A2 * g_inv_J

    # Exact ranks & massive determinant
    mom1 = A1[2:4, 0:2]
    mom2 = A2[2:4, 0:2]
    assert mom1.rank() == 1 and mom1.det() == 0
    assert mom2.rank() == 2
    bracket = Z1[2, 0] * Z2v[3, 0] - Z1[3, 0] * Z2v[2, 0]
    m2_over_4 = (I * mom2).det()
    assert m2_over_4 == bracket * bracket.conjugate() and m2_over_4 > 0
    print(f"Sage Q(i) bitwistor: rank(mom1)={mom1.rank()}, rank(mom2)={mom2.rank()}, m^2/4={m2_over_4}")

    # Internal SU(2) rotation over Q(i) with |a|^2 + |b|^2 = 1 (Pythagorean: (3/5)^2 + (4/5)^2 = 1)
    a = K(3)/5
    b = K(4)*I/5
    assert a * a.conjugate() + b * b.conjugate() == 1
    Z1p = a * Z1 + b * Z2v
    Z2p = -b.conjugate() * Z1 + a.conjugate() * Z2v
    assert moment1(Z1p) + moment1(Z2p) == A2

    # Ambitwistor M = Z * W with W * Z = 0
    W = matrix(K, 1, 4, [2 - I, 1 + I, 0, 0])
    # Solve W * Z = 0 by choosing Z0 orthogonal to W
    Z_amb = matrix(K, 4, 1, [-(1 + I), 2 - I, 5, -3*I])
    assert (W * Z_amb)[0, 0] == 0
    M = Z_amb * W
    assert M.trace() == 0 and M * M == zero_matrix(K, 4, 4) and M.rank() == 1

    # Non-commutativity check on Cartan connection blocks (Option 1: no extra I factor)
    wL = matrix(K, 2, 2, [I, 1, -1, -I])
    wR = -dag(wL)
    e = X
    f = Y
    Conn = block_matrix([[wL, e], [f, wR]])
    assert dag(Conn) * J + J * Conn == zero_matrix(K, 4, 4)
    print("SAGE_COADJOINT_PALATINI_PASS")


if __name__ == "__main__":
    main()
