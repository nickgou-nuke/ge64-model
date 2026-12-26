import numpy as np

J0_fit = 0.85078
C_fit = 0.033945

def solve_vmi_J(J, J0, C):
    """Solve 2C*J(J)^3 - 2C*J0*J(J)^2 - J(J+1) = 0 for the effective moment of inertia J(J) > 0.
    This is a cubic in x = J(J): 2C x^3 - 2C*J0 x^2 - J(J+1) = 0
    => x^2 (2C x - 2C*J0) = J(J+1), or: 2C x^3 - 2C*J0 x^2 - J(J+1) = 0
    Rewrite: x^2 (2C x - 2C J0) = J(J+1)
    """
    # coeffs: [2C, -2C*J0, 0, -J(J+1)] as in original code
    coeffs = [2*C, -2*C*J0, 0.0, -J*(J+1)]
    roots = np.roots(coeffs)
    real_roots = [r.real for r in roots if abs(r.imag) < 1e-8 and r.real > 0]
    return real_roots[0]

def E_pos(J, J0, C):
    """Positive-parity yrast core energy E(J+) = J(J+1)/(2 J(J)) + (C/2)[J(J)-J0]^2"""
    JJ = solve_vmi_J(J, J0, C)
    E = J*(J+1)/(2*JJ) + 0.5*C*(JJ - J0)**2
    return E, JJ

# Scan J to find band crossing / degeneracy flips in J(J) and E(J)
print("J scan: effective moment of inertia J(J) and energy E(J)")
print()
Jvals = np.arange(0, 20, 1.0)
prev = None
print(f"{'J':>3} {'J(J)':>10} {'E(J)':>12}")
for J in Jvals:
    if J < 0:
        continue
    E, JJ = E_pos(J, J0_fit, C_fit)
    print(f"{J:3.0f} {JJ:10.4f} {E*1000:12.1f}")

# Check for degeneracy: where E(J) has local extrema (band crossing)
print()
print("Energy vs J (meV):")
for J in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
    E, JJ = E_pos(J, J0_fit, C_fit)
    print(f"J={J}: E={E*1000:.1f} keV, J(J)={JJ:.3f} MeV^-1")
