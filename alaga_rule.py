"""General Clebsch-Gordan / Alaga-rule multipole transition & Coriolis K-mixing solver.

Implements from first principles (pure Python stdlib + NumPy):
1. Exact Racah Clebsch-Gordan coefficients for arbitrary integer and half-integer spins:
   - `clebsch_gordan_sq_exact(j1, m1, j2, m2, j3, m3) -> fractions.Fraction`
   - `clebsch_gordan(j1, m1, j2, m2, j3, m3) -> float`
2. General Bohr-Mottelson Alaga geometric factors for arbitrary multipolarity L:
   - `alaga_geometric_factor_exact(J_i, K_i, L, J_f, K_f, include_K0_symmetrization=True) -> Fraction`
   - `alaga_geometric_factor(J_i, K_i, L, J_f, K_f, include_K0_symmetrization=True) -> float`
   - `alaga_signature_cross_term(J_i, K_i, L, J_f, K_f) -> float`
3. Multi-K Coriolis band-mixing diagonalizers (`coriolis_two_band_mixing`,
   `coriolis_multiband_mixing`) and structured state/transition dataclasses
   (`BandComponent`, `MixedState`, `TransitionChannel`).
4. Coherent multi-K reduced transition strengths `compute_reduced_transition_B` and
   general E_gamma^(2L+1) phase-space branching ratios `compute_branching_ratios`.
5. Cleanly separated `ge64_default_config()` preset and configurable CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
from typing import Any, Mapping, Sequence, Union

import numpy as np

SpinLike = Union[int, float, Fraction]


def _to_twice_int(value: SpinLike, name: str = "spin") -> int:
    """Convert an integer or half-integer spin/projection to exact doubled integer 2*j."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real integer or half-integer, got bool")
    if isinstance(value, int):
        return 2 * value
    if isinstance(value, Fraction):
        if 2 % value.denominator != 0:
            raise ValueError(f"{name} must be an integer or half-integer, got {value}")
        return (2 * value.numerator) // value.denominator
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"{name} must be finite, got {value}")
        twice = round(2.0 * fval)
        if abs(2.0 * fval - twice) > 1e-10:
            raise ValueError(f"{name} must be an integer or half-integer, got {value}")
        return int(twice)
    raise ValueError(f"Unsupported type for {name}: {type(value).__name__}")


def _to_float_spin(value: SpinLike, name: str = "spin") -> float:
    """Validate integer/half-integer spin and return float value."""
    return _to_twice_int(value, name) / 2.0


def _cg_selection_valid(
    tj1: int, tm1: int, tj2: int, tm2: int, tj3: int, tm3: int
) -> bool:
    """Check exact angular-momentum coupling selection rules in doubled-integer form."""
    if tj1 < 0 or tj2 < 0 or tj3 < 0:
        return False
    if tm1 + tm2 != tm3:
        return False
    if abs(tm1) > tj1 or abs(tm2) > tj2 or abs(tm3) > tj3:
        return False
    if (tj1 - tm1) % 2 != 0 or (tj2 - tm2) % 2 != 0 or (tj3 - tm3) % 2 != 0:
        return False
    if (tj1 + tj2 + tj3) % 2 != 0:
        return False
    if tj3 < abs(tj1 - tj2) or tj3 > tj1 + tj2:
        return False
    return True


def _racah_cg_parts(
    j1: SpinLike,
    m1: SpinLike,
    j2: SpinLike,
    m2: SpinLike,
    j3: SpinLike,
    m3: SpinLike,
) -> tuple[Fraction, Fraction]:
    """Return exact (prefactor_sq, racah_sum) for <j1 m1; j2 m2 | j3 m3>.

    The signed Clebsch-Gordan coefficient is sign(racah_sum) * sqrt(prefactor_sq * racah_sum^2).
    """
    tj1 = _to_twice_int(j1, "j1")
    tm1 = _to_twice_int(m1, "m1")
    tj2 = _to_twice_int(j2, "j2")
    tm2 = _to_twice_int(m2, "m2")
    tj3 = _to_twice_int(j3, "j3")
    tm3 = _to_twice_int(m3, "m3")

    if not _cg_selection_valid(tj1, tm1, tj2, tm2, tj3, tm3):
        return Fraction(0), Fraction(0)

    a1 = (tj1 + tj2 - tj3) // 2
    a2 = (tj1 - tj2 + tj3) // 2
    a3 = (-tj1 + tj2 + tj3) // 2
    a4 = (tj1 + tj2 + tj3) // 2 + 1

    p1 = (tj1 + tm1) // 2
    n1 = (tj1 - tm1) // 2
    p2 = (tj2 + tm2) // 2
    n2 = (tj2 - tm2) // 2
    p3 = (tj3 + tm3) // 2
    n3 = (tj3 - tm3) // 2

    c1 = (tj3 - tj2 + tm1) // 2
    c2 = (tj3 - tj1 - tm2) // 2

    k_min = max(0, -c1, -c2)
    k_max = min(a1, n1, p2)

    if k_min > k_max:
        return Fraction(0), Fraction(0)

    racah_sum = Fraction(0)
    for k in range(k_min, k_max + 1):
        denom = (
            math.factorial(k)
            * math.factorial(a1 - k)
            * math.factorial(n1 - k)
            * math.factorial(p2 - k)
            * math.factorial(c1 + k)
            * math.factorial(c2 + k)
        )
        term = Fraction(-1 if (k % 2) else 1, denom)
        racah_sum += term

    if racah_sum == 0:
        return Fraction(0), Fraction(0)

    prefactor_num = (
        (tj3 + 1)
        * math.factorial(a1)
        * math.factorial(a2)
        * math.factorial(a3)
        * math.factorial(p1)
        * math.factorial(n1)
        * math.factorial(p2)
        * math.factorial(n2)
        * math.factorial(p3)
        * math.factorial(n3)
    )
    prefactor_den = math.factorial(a4)
    return Fraction(prefactor_num, prefactor_den), racah_sum


def clebsch_gordan_sq_exact(
    j1: SpinLike,
    m1: SpinLike,
    j2: SpinLike,
    m2: SpinLike,
    j3: SpinLike,
    m3: SpinLike,
) -> Fraction:
    """Exact rational squared Clebsch-Gordan coefficient <j1 m1; j2 m2 | j3 m3>^2."""
    prefactor_sq, racah_sum = _racah_cg_parts(j1, m1, j2, m2, j3, m3)
    if racah_sum == 0:
        return Fraction(0)
    return prefactor_sq * racah_sum * racah_sum


def clebsch_gordan(
    j1: SpinLike,
    m1: SpinLike,
    j2: SpinLike,
    m2: SpinLike,
    j3: SpinLike,
    m3: SpinLike,
) -> float:
    """Exact-sum floating-point Clebsch-Gordan coefficient <j1 m1; j2 m2 | j3 m3> (Condon-Shortley)."""
    prefactor_sq, racah_sum = _racah_cg_parts(j1, m1, j2, m2, j3, m3)
    if racah_sum == 0:
        return 0.0
    sq = prefactor_sq * racah_sum * racah_sum
    if sq.numerator.bit_length() < 900 and sq.denominator.bit_length() < 900:
        mag = math.sqrt(sq.numerator / sq.denominator)
    else:
        mag = math.exp(0.5 * (math.log(sq.numerator) - math.log(sq.denominator)))
    return mag if racah_sum > 0 else -mag


def alaga_geometric_factor_exact(
    J_i: SpinLike,
    K_i: SpinLike,
    L: int,
    J_f: SpinLike,
    K_f: SpinLike,
    include_K0_symmetrization: bool = True,
) -> Fraction:
    """Exact rational Alaga geometric factor for |J_i, K_i> -> |J_f, K_f> of multipolarity L.

    Enforces:
      - Triangle rule |J_i - L| <= J_f <= J_i + L (with integer L >= 0),
      - Band projections |K_i| <= J_i, |K_f| <= J_f,
      - K-selection rule |Delta K| = |K_f - K_i| <= L.

    Bohr-Mottelson K=0 symmetrization (when `include_K0_symmetrization=True`):
      - Applies a factor of `2` strictly under the XOR condition `(K_i == 0) != (K_f == 0)`.
      - Applies `1` when `K_i == K_f == 0` or when `K_i != 0` and `K_f != 0`.

    Single-Delta-K vs. signature-reflected cross-terms:
      - This returns the single-Delta-K geometric weight `<J_i K_i; L (K_f - K_i) | J_f K_f>^2`
        (times the K=0 XOR symmetrization factor when enabled).
      - When `K_i > 0`, `K_f > 0`, and `K_i + K_f <= L`, Bohr-Mottelson axial signature
        symmetrization introduces an additional `Delta K' = K_i + K_f` interference term
        proportional to `<J_i, -K_i; L (K_i + K_f) | J_f K_f>` governed by an independent
        intrinsic cross-matrix element; inspect it via `alaga_signature_cross_term`.
    """
    tJi = _to_twice_int(J_i, "J_i")
    tKi = _to_twice_int(K_i, "K_i")
    tL = _to_twice_int(L, "L")
    tJf = _to_twice_int(J_f, "J_f")
    tKf = _to_twice_int(K_f, "K_f")

    if tL < 0 or (tL % 2) != 0:
        raise ValueError(f"Multipolarity L must be a non-negative integer, got {L}")

    tdK = tKf - tKi
    if abs(tdK) > tL:
        return Fraction(0)

    bare_sq = clebsch_gordan_sq_exact(
        Fraction(tJi, 2),
        Fraction(tKi, 2),
        tL // 2,
        Fraction(tdK, 2),
        Fraction(tJf, 2),
        Fraction(tKf, 2),
    )
    if bare_sq == 0:
        return Fraction(0)

    if include_K0_symmetrization and ((tKi == 0) != (tKf == 0)):
        return 2 * bare_sq
    return bare_sq


def alaga_geometric_factor(
    J_i: SpinLike,
    K_i: SpinLike,
    L: int,
    J_f: SpinLike,
    K_f: SpinLike,
    include_K0_symmetrization: bool = True,
) -> float:
    """Floating-point Bohr-Mottelson Alaga geometric factor for |J_i, K_i> -> |J_f, K_f>."""
    return float(
        alaga_geometric_factor_exact(
            J_i, K_i, L, J_f, K_f, include_K0_symmetrization=include_K0_symmetrization
        )
    )


def alaga_signature_cross_term(
    J_i: SpinLike,
    K_i: SpinLike,
    L: int,
    J_f: SpinLike,
    K_f: SpinLike,
) -> float:
    """Signature-reflected CG coefficient <J_i, -K_i; L, (K_i + K_f) | J_f, K_f>.

    Nonzero only when K_i > 0, K_f > 0, and K_i + K_f <= L (plus triangle rules).
    """
    tJi = _to_twice_int(J_i, "J_i")
    tKi = _to_twice_int(K_i, "K_i")
    tL = _to_twice_int(L, "L")
    tJf = _to_twice_int(J_f, "J_f")
    tKf = _to_twice_int(K_f, "K_f")
    if tL < 0 or (tL % 2) != 0:
        raise ValueError(f"Multipolarity L must be a non-negative integer, got {L}")
    if tKi <= 0 or tKf <= 0 or (tKi + tKf) > tL:
        return 0.0
    return clebsch_gordan(
        Fraction(tJi, 2),
        Fraction(-tKi, 2),
        tL // 2,
        Fraction(tKi + tKf, 2),
        Fraction(tJf, 2),
        Fraction(tKf, 2),
    )


@dataclass(frozen=True)
class BandComponent:
    """Single rotational K-band basis component."""

    K: SpinLike
    parity: int
    energy_keV: float = 0.0

    def __post_init__(self) -> None:
        _to_twice_int(self.K, "K")
        if self.parity not in (-1, 1):
            raise ValueError(f"parity must be +1 or -1, got {self.parity}")


@dataclass
class MixedState:
    """Nuclear state as a normalized superposition of rotational K-band components."""

    J: SpinLike
    parity: int
    components: list[BandComponent]
    amplitudes: list[Union[float, complex]]

    def __post_init__(self) -> None:
        tJ = _to_twice_int(self.J, "J")
        if tJ < 0:
            raise ValueError(f"J must be non-negative, got {self.J}")
        if self.parity not in (-1, 1):
            raise ValueError(f"parity must be +1 or -1, got {self.parity}")
        if len(self.components) == 0:
            raise ValueError("MixedState requires at least one BandComponent")
        if len(self.components) != len(self.amplitudes):
            raise ValueError(
                f"components ({len(self.components)}) and amplitudes ({len(self.amplitudes)}) length mismatch"
            )
        for comp in self.components:
            tK = _to_twice_int(comp.K, "component.K")
            if abs(tK) > tJ:
                raise ValueError(f"Component |K|={abs(tK)/2} exceeds J={tJ/2}")
            if (tJ - tK) % 2 != 0:
                raise ValueError(
                    f"Component K={comp.K} incompatible with J={self.J} (integer/half-integer mismatch)"
                )
            if comp.parity != self.parity:
                raise ValueError(
                    f"Component parity {comp.parity} does not match MixedState parity {self.parity}"
                )
        norm_sq = sum(abs(a) ** 2 for a in self.amplitudes)
        if not math.isclose(norm_sq, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"MixedState amplitudes must be normalized (sum |c_K|^2 = 1), got {norm_sq:.12g}"
            )


@dataclass
class TransitionChannel:
    """Electromagnetic transition channel from an initial state to a final MixedState."""

    label: str
    final_state: MixedState
    multipolarity_L: int
    E_gamma_keV: float
    intrinsic_matrix_elements: Union[Mapping[tuple[SpinLike, SpinLike], Union[float, complex]], float, complex] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not isinstance(self.multipolarity_L, int) or isinstance(self.multipolarity_L, bool):
            raise ValueError(f"multipolarity_L must be an int, got {self.multipolarity_L}")
        if self.multipolarity_L < 0:
            raise ValueError(f"multipolarity_L must be >= 0, got {self.multipolarity_L}")
        if not math.isfinite(self.E_gamma_keV) or self.E_gamma_keV < 0.0:
            raise ValueError(f"E_gamma_keV must be finite and >= 0, got {self.E_gamma_keV}")


def _canonicalize_eigh(evals: np.ndarray, evecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ensure deterministic eigenvector signs (largest-magnitude entry positive)."""
    evecs_out = evecs.copy()
    for col in range(evecs_out.shape[1]):
        vec = evecs_out[:, col]
        idx = int(np.argmax(np.abs(vec)))
        if vec[idx] < 0:
            evecs_out[:, col] = -vec
    return evals, evecs_out


def coriolis_multiband_mixing(
    J: SpinLike,
    band_energies_keV: Sequence[float],
    K_values: Sequence[SpinLike] | None = None,
    V_cor_keV: float = 0.0,
    coupling_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize an N_K x N_K Coriolis-coupled rotational Hamiltonian.

    Parameters
    ----------
    J : int | float | Fraction
        Total angular momentum J >= 0.
    band_energies_keV : sequence of float
        Unperturbed diagonal energies E_K in keV for each K-band component.
    K_values : sequence of spin-like, optional
        K quantum numbers corresponding to `band_energies_keV` (default `[0, 1, ..., N_K-1]`).
    V_cor_keV : float
        Coriolis coupling parameter (keV) applied to |Delta K| = 1 pairs via
        `V_cor * sqrt(J(J+1) - K_< (K_< + 1))` when `coupling_matrix` is not supplied.
    coupling_matrix : np.ndarray, optional
        Explicit N_K x N_K symmetric off-diagonal coupling matrix (keV) added to diag(E_K).

    Returns
    -------
    eigenvalues : np.ndarray, shape (N_K,)
        Sorted eigenvalues (ascending in keV).
    eigenvectors : np.ndarray, shape (N_K, N_K)
        Orthonormal eigenvectors; column `n` gives mixing amplitudes `(c_K)` of eigenstate `n`.
    """
    J_val = _to_float_spin(J, "J")
    if J_val < 0:
        raise ValueError(f"J must be non-negative, got {J}")

    energies = np.asarray(band_energies_keV, dtype=float)
    if energies.ndim != 1 or energies.size == 0:
        raise ValueError("band_energies_keV must be a non-empty 1D sequence")
    n_bands = energies.size
    H = np.diag(energies)

    if coupling_matrix is not None:
        C = np.asarray(coupling_matrix, dtype=float)
        if C.shape != (n_bands, n_bands):
            raise ValueError(f"coupling_matrix must have shape {(n_bands, n_bands)}, got {C.shape}")
        if not np.allclose(C, C.T, atol=1e-12):
            raise ValueError("coupling_matrix must be symmetric")
        H = H + C
    else:
        if K_values is None:
            K_list: list[int] = [2 * k for k in range(n_bands)]
        else:
            if len(K_values) != n_bands:
                raise ValueError("K_values length must match band_energies_keV")
            K_list = [_to_twice_int(k, "K") for k in K_values]
        tJ = _to_twice_int(J, "J")
        for tK in K_list:
            if abs(tK) > tJ:
                raise ValueError(f"K={tK/2} exceeds J={tJ/2}")
            if (tJ - tK) % 2 != 0:
                raise ValueError(f"K={tK/2} incompatible with J={tJ/2}")
        for i in range(n_bands):
            for j in range(i + 1, n_bands):
                if abs(K_list[i] - K_list[j]) == 2:
                    k_low = min(K_list[i], K_list[j]) / 2.0
                    rad = max(0.0, J_val * (J_val + 1.0) - k_low * (k_low + 1.0))
                    off = float(V_cor_keV) * math.sqrt(rad)
                    H[i, j] = off
                    H[j, i] = off

    evals, evecs = np.linalg.eigh(H)
    return _canonicalize_eigh(evals, evecs)


def coriolis_two_band_mixing(
    J: SpinLike,
    E_K0_keV: float,
    E_K1_keV: float,
    V_cor_keV: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize the 2x2 Coriolis Hamiltonian between K=0 and K=1 bands.

    H_Cor = [[E_K0, V_cor * sqrt(J(J+1))], [V_cor * sqrt(J(J+1)), E_K1]].
    Returns `(eigenvalues, eigenvectors)` where `eigenvectors[:, 0]` is the lower
    eigenstate `[c_0, c_1]` and `eigenvectors[:, 1]` is the upper eigenstate.
    """
    return coriolis_multiband_mixing(
        J=J,
        band_energies_keV=[E_K0_keV, E_K1_keV],
        K_values=[0, 1],
        V_cor_keV=V_cor_keV,
    )


def _lookup_intrinsic_element(
    intrinsic_M: Union[Mapping[tuple[SpinLike, SpinLike], Union[float, complex]], float, complex],
    K_i: SpinLike,
    K_f: SpinLike,
) -> Union[float, complex]:
    """Retrieve intrinsic matrix element M(K_i, K_f) from mapping or scalar."""
    if isinstance(intrinsic_M, (int, float, complex, np.number)):
        return complex(intrinsic_M) if isinstance(intrinsic_M, complex) else float(intrinsic_M)
    key_exact = (K_i, K_f)
    if key_exact in intrinsic_M:
        return intrinsic_M[key_exact]
    fKi = _to_float_spin(K_i, "K_i")
    fKf = _to_float_spin(K_f, "K_f")
    key_float = (fKi, fKf)
    if key_float in intrinsic_M:
        return intrinsic_M[key_float]
    for (mk_i, mk_f), val in intrinsic_M.items():
        if _to_twice_int(mk_i) == _to_twice_int(K_i) and _to_twice_int(mk_f) == _to_twice_int(K_f):
            return val
    return 0.0


def compute_reduced_transition_B(
    initial_state: MixedState,
    final_state: MixedState,
    L: int,
    intrinsic_M: Union[Mapping[tuple[SpinLike, SpinLike], Union[float, complex]], float, complex] = 1.0,
    include_K0_symmetrization: bool = True,
    signed_cg: bool = False,
) -> float:
    """Compute reduced transition probability B(L; initial_state -> final_state).

    Evaluates coherent multi-K interference:
        B = | sum_{K_i, K_f} conj(c_f) * c_i * sqrt(g_Alaga) * M(K_i, K_f) |^2
    where `g_Alaga = alaga_geometric_factor(J_i, K_i, L, J_f, K_f, include_K0_symmetrization)`.
    If `signed_cg=True`, replaces `sqrt(g_Alaga)` with the signed Condon-Shortley
    Clebsch-Gordan coefficient times `sqrt(2)` under the K=0 XOR condition.
    """
    if not isinstance(L, int) or isinstance(L, bool) or L < 0:
        raise ValueError(f"Multipolarity L must be a non-negative integer, got {L}")

    amp_sum: complex = 0.0j
    for comp_i, c_i in zip(initial_state.components, initial_state.amplitudes):
        for comp_f, c_f in zip(final_state.components, final_state.amplitudes):
            g_alaga = alaga_geometric_factor(
                initial_state.J,
                comp_i.K,
                L,
                final_state.J,
                comp_f.K,
                include_K0_symmetrization=include_K0_symmetrization,
            )
            if g_alaga == 0.0:
                continue
            m_val = _lookup_intrinsic_element(intrinsic_M, comp_i.K, comp_f.K)
            if m_val == 0:
                continue
            if signed_cg:
                dK = _to_float_spin(comp_f.K) - _to_float_spin(comp_i.K)
                cg = clebsch_gordan(
                    initial_state.J, comp_i.K, L, dK, final_state.J, comp_f.K
                )
                k0_xor = (_to_twice_int(comp_i.K) == 0) != (_to_twice_int(comp_f.K) == 0)
                sym = math.sqrt(2.0) if (include_K0_symmetrization and k0_xor) else 1.0
                geom_amp = cg * sym
            else:
                geom_amp = math.sqrt(g_alaga)
            amp_sum += complex(c_f).conjugate() * complex(c_i) * geom_amp * m_val

    return float(abs(amp_sum) ** 2)


def compute_branching_ratios(
    initial_state: MixedState,
    channels: Sequence[TransitionChannel],
    include_K0_symmetrization: bool = True,
    signed_cg: bool = False,
) -> dict[str, dict[str, float]]:
    """Compute B(L), E_gamma^(2L+1) phase space, intensities, and branching ratios.

    Returns an ordered dictionary keyed by `channel.label` with keys:
      `L`, `E_gamma_keV`, `phase_space`, `B`, `intensity`, `branching_ratio`, `branching_percent`.
    """
    seen_labels: set[str] = set()
    rows: list[tuple[str, dict[str, float]]] = []
    total_intensity = 0.0

    for ch in channels:
        if ch.label in seen_labels:
            raise ValueError(f"Duplicate TransitionChannel label: {ch.label!r}")
        seen_labels.add(ch.label)
        b_val = compute_reduced_transition_B(
            initial_state=initial_state,
            final_state=ch.final_state,
            L=ch.multipolarity_L,
            intrinsic_M=ch.intrinsic_matrix_elements,
            include_K0_symmetrization=include_K0_symmetrization,
            signed_cg=signed_cg,
        )
        phase_space = float(ch.E_gamma_keV) ** (2 * ch.multipolarity_L + 1)
        intensity = b_val * phase_space
        total_intensity += intensity
        rows.append(
            (
                ch.label,
                {
                    "L": float(ch.multipolarity_L),
                    "E_gamma_keV": float(ch.E_gamma_keV),
                    "phase_space": phase_space,
                    "B": b_val,
                    "intensity": intensity,
                    "branching_ratio": 0.0,
                    "branching_percent": 0.0,
                },
            )
        )

    out: dict[str, dict[str, float]] = {}
    for label, rec in rows:
        br = (rec["intensity"] / total_intensity) if total_intensity > 0.0 else 0.0
        rec["branching_ratio"] = br
        rec["branching_percent"] = 100.0 * br
        out[label] = rec
    return out


def derive_rotational_inertia_A(E_2plus_keV: float) -> float:
    """Derive rotational inertial parameter A_rot = hbar^2/(2I) = E(2+_1) / (2*(2+1))."""
    if E_2plus_keV <= 0.0:
        raise ValueError(f"E_2plus_keV must be positive, got {E_2plus_keV}")
    return float(E_2plus_keV) / 6.0


def derive_rotational_band_energies(
    J: SpinLike,
    bandheads_keV: Sequence[float],
    A_rot_keV: float,
    K_values: Sequence[SpinLike] | None = None,
) -> list[float]:
    """Compute axial-rotor diagonal energies E_K(J) = E_K^head + A_rot * [J(J+1) - K^2]."""
    J_val = _to_float_spin(J, "J")
    if K_values is None:
        K_vals = [float(k) for k in range(len(bandheads_keV))]
    else:
        if len(K_values) != len(bandheads_keV):
            raise ValueError("K_values length must match bandheads_keV")
        K_vals = [_to_float_spin(k, "K") for k in K_values]
    return [
        float(e_head) + float(A_rot_keV) * (J_val * (J_val + 1.0) - k * k)
        for e_head, k in zip(bandheads_keV, K_vals)
    ]


def derive_coriolis_coupling(A_rot_keV: float, j_plus_intrinsic: float = 1.0) -> float:
    """Derive Coriolis coupling parameter V_Cor = A_rot * <K+1 | j_+ | K>."""
    return float(A_rot_keV) * float(j_plus_intrinsic)


def ge64_default_config() -> dict[str, Any]:
    """Return the first-principles 64Ge 3-_1 -> {2+_1, 2+_2, 4+_1, 0+_1} configuration.

    Derives the rotational inertial parameter A_rot = E(2+_1)/6 = 150.25 keV from
    the yrast 2+_1 level (901.5 keV), the Coriolis coupling V_Cor = A_rot * j_+
    (with intrinsic j_+ = 1.0), and the unperturbed J=3 rotational energies
    E_K(J) = E_head + A_rot * [J(J+1) - K^2] from common octupole bandhead 1768.0 keV.
    Diagonalizing H_Cor yields E(3-_1) = 2970.0 keV, from which transition energies
    E_gamma = E_initial - E_final are computed directly from final level energies.
    """
    J_i = 3
    K_values = [0, 1]
    E_2plus_keV = 901.5
    A_rot_keV = derive_rotational_inertia_A(E_2plus_keV)
    j_plus_intrinsic = 1.0
    V_cor_keV = derive_coriolis_coupling(A_rot_keV, j_plus_intrinsic)
    bandheads_keV = [1768.0, 1768.0]
    E_K_vals = derive_rotational_band_energies(J_i, bandheads_keV, A_rot_keV, K_values)
    return {
        "nucleus": "64Ge",
        "J_i": J_i,
        "parity_i": -1,
        "K_values": K_values,
        "E_2plus_keV": E_2plus_keV,
        "A_rot_keV": A_rot_keV,
        "j_plus_intrinsic": j_plus_intrinsic,
        "bandheads_keV": bandheads_keV,
        "E_K0_keV": E_K_vals[0],
        "E_K1_keV": E_K_vals[1],
        "V_cor_keV": V_cor_keV,
        "L": 1,
        "mixing_weights": None,
        "channels": [
            {
                "label": "3- -> 2+_1",
                "J_f": 2,
                "K_f": 1,
                "parity_f": 1,
                "L": 1,
                "E_final_keV": 901.5,
                "intrinsic_M": {"0,1": 1.0},
            },
            {
                "label": "3- -> 2+_2",
                "J_f": 2,
                "K_f": 2,
                "parity_f": 1,
                "L": 1,
                "E_final_keV": 1579.2,
                "intrinsic_M": {"1,2": 1.0},
            },
            {
                "label": "3- -> 4+_1",
                "J_f": 4,
                "K_f": 3,
                "parity_f": 1,
                "L": 1,
                "E_final_keV": 2053.0,
                "intrinsic_M": {"0,3": 1.0, "1,3": 1.0},
            },
            {
                "label": "3- -> 0+_1",
                "J_f": 0,
                "K_f": 0,
                "parity_f": 1,
                "L": 1,
                "E_final_keV": 0.0,
                "intrinsic_M": {"0,0": 1.0, "1,0": 1.0},
            },
        ],
    }


def _parse_intrinsic_map(raw: Mapping[str, float]) -> dict[tuple[float, float], float]:
    parsed: dict[tuple[float, float], float] = {}
    for key, val in raw.items():
        if isinstance(key, tuple):
            parsed[(float(key[0]), float(key[1]))] = float(val)
        else:
            parts = str(key).split(",")
            if len(parts) != 2:
                raise ValueError(f"Intrinsic matrix element key must be 'Ki,Kf', got {key!r}")
            parsed[(float(parts[0]), float(parts[1]))] = float(val)
    return parsed


def _parse_weights(raw_tokens: Sequence[str]) -> list[float]:
    vals: list[float] = []
    for tok in raw_tokens:
        for item in tok.split(","):
            item_s = item.strip()
            if item_s:
                vals.append(float(item_s))
    if not vals:
        raise ValueError("Empty --mixing-weights")
    if any(v < 0.0 for v in vals):
        raise ValueError(f"Mixing weights must be non-negative, got {vals}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError("Sum of mixing weights must be positive")
    return [v / total for v in vals]


def _resolve_rotor_params(cfg: Mapping[str, Any]) -> tuple[float, float]:
    """Resolve (A_rot_keV, V_cor_keV) from cfg, deriving missing/None values."""
    raw_a = cfg.get("A_rot_keV")
    if raw_a is None:
        if cfg.get("E_2plus_keV") is not None:
            a_rot = derive_rotational_inertia_A(float(cfg["E_2plus_keV"]))
        else:
            a_rot = 0.0
    else:
        a_rot = float(raw_a)

    raw_j = cfg.get("j_plus_intrinsic")
    j_plus = 1.0 if raw_j is None else float(raw_j)

    raw_v = cfg.get("V_cor_keV")
    if raw_v is None:
        v_cor = derive_coriolis_coupling(a_rot, j_plus)
    else:
        v_cor = float(raw_v)
    return a_rot, v_cor


def merge_config(base_cfg: Mapping[str, Any], user_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Merge user config overrides onto base_cfg and recompute dependent derived fields."""
    cfg = dict(base_cfg)
    cfg.update(user_cfg)

    if cfg.get("E_2plus_keV") is not None and (
        ("E_2plus_keV" in user_cfg and user_cfg.get("A_rot_keV") is None)
        or cfg.get("A_rot_keV") is None
    ):
        cfg["A_rot_keV"] = derive_rotational_inertia_A(float(cfg["E_2plus_keV"]))

    if (
        any(k in user_cfg for k in ("E_2plus_keV", "A_rot_keV", "j_plus_intrinsic"))
        and user_cfg.get("V_cor_keV") is None
    ) or cfg.get("V_cor_keV") is None:
        a_rot, _ = _resolve_rotor_params(cfg)
        raw_j = cfg.get("j_plus_intrinsic")
        j_plus = 1.0 if raw_j is None else float(raw_j)
        cfg["V_cor_keV"] = derive_coriolis_coupling(a_rot, j_plus)

    explicit_ek = (
        user_cfg.get("E_K0_keV") is not None or user_cfg.get("E_K1_keV") is not None
    ) and user_cfg.get("bandheads_keV") is None
    if explicit_ek:
        cfg["_explicit_band_energies"] = True
    elif any(
        k in user_cfg for k in ("E_2plus_keV", "A_rot_keV", "bandheads_keV", "J_i", "K_values")
    ):
        a_rot, _ = _resolve_rotor_params(cfg)
        if cfg.get("bandheads_keV") is not None:
            band_energies = derive_rotational_band_energies(
                cfg["J_i"], cfg["bandheads_keV"], a_rot, cfg["K_values"]
            )
            if len(band_energies) >= 1:
                cfg["E_K0_keV"] = band_energies[0]
            if len(band_energies) >= 2:
                cfg["E_K1_keV"] = band_energies[1]
            if user_cfg.get("band_energies_keV") is None:
                cfg.pop("band_energies_keV", None)

    return cfg


def _build_state_and_channels(
    cfg: dict[str, Any],
) -> tuple[MixedState, list[TransitionChannel], np.ndarray | None]:
    J_i = cfg["J_i"]
    parity_i = int(cfg["parity_i"])
    K_values = cfg["K_values"]
    a_rot, v_cor = _resolve_rotor_params(cfg)

    band_energies = cfg.get("band_energies_keV")
    if band_energies is None:
        if (
            cfg.get("bandheads_keV") is not None
            and cfg.get("A_rot_keV") is not None
            and not cfg.get("_explicit_band_energies", False)
        ):
            band_energies = derive_rotational_band_energies(
                J_i, cfg["bandheads_keV"], a_rot, K_values
            )
        else:
            E_K0 = float(cfg["E_K0_keV"])
            E_K1 = float(cfg["E_K1_keV"])
            if len(K_values) != 2:
                band_energies = [E_K0] * len(K_values)
            else:
                band_energies = [E_K0, E_K1]

    components = [
        BandComponent(K=K, parity=parity_i, energy_keV=float(E_K))
        for K, E_K in zip(K_values, band_energies)
    ]

    coriolis_evals: np.ndarray | None = None
    weights = cfg.get("mixing_weights")
    if weights is not None:
        total = sum(weights)
        amplitudes = [math.sqrt(w / total) for w in weights]
        E_initial_keV = sum(
            (w / total) * float(E_K) for w, E_K in zip(weights, band_energies)
        )
    else:
        if len(K_values) == 2 and K_values == [0, 1]:
            evals, evecs = coriolis_two_band_mixing(
                J_i, float(band_energies[0]), float(band_energies[1]), v_cor
            )
        else:
            evals, evecs = coriolis_multiband_mixing(
                J_i, band_energies, K_values=K_values, V_cor_keV=v_cor
            )
        coriolis_evals = evals
        amplitudes = [float(x) for x in evecs[:, 0]]
        E_initial_keV = float(evals[0])

    initial_state = MixedState(
        J=J_i, parity=parity_i, components=components, amplitudes=amplitudes
    )

    channels: list[TransitionChannel] = []
    for ch_cfg in cfg["channels"]:
        final_state = MixedState(
            J=ch_cfg["J_f"],
            parity=int(ch_cfg["parity_f"]),
            components=[BandComponent(K=ch_cfg["K_f"], parity=int(ch_cfg["parity_f"]))],
            amplitudes=[1.0],
        )
        raw_m = ch_cfg.get("intrinsic_M", 1.0)
        intrinsic_m = (
            _parse_intrinsic_map(raw_m) if isinstance(raw_m, Mapping) else float(raw_m)
        )
        if "E_gamma_keV" in ch_cfg and ch_cfg["E_gamma_keV"] is not None:
            e_gamma_keV = float(ch_cfg["E_gamma_keV"])
        elif "E_final_keV" in ch_cfg:
            e_gamma_keV = max(0.0, E_initial_keV - float(ch_cfg["E_final_keV"]))
        else:
            raise ValueError(
                f"Channel {ch_cfg.get('label')!r} requires 'E_gamma_keV' or 'E_final_keV'"
            )
        channels.append(
            TransitionChannel(
                label=str(ch_cfg["label"]),
                final_state=final_state,
                multipolarity_L=int(ch_cfg["L"]),
                E_gamma_keV=e_gamma_keV,
                intrinsic_matrix_elements=intrinsic_m,
            )
        )
    return initial_state, channels, coriolis_evals


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="General Clebsch-Gordan / Alaga-rule branching & Coriolis K-mixing calculator."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to JSON configuration file.")
    parser.add_argument("--J-i", type=float, default=None, help="Initial state spin J_i.")
    parser.add_argument("--V-cor", type=float, default=None, help="Coriolis coupling V_cor (keV).")
    parser.add_argument(
        "--dE-K",
        type=float,
        default=None,
        help="Band energy splitting E_K1 - E_K0 (keV).",
    )
    parser.add_argument(
        "--mixing-weights",
        nargs="+",
        default=None,
        help="Explicit probability weights |c_K|^2 (e.g. '0.5,0.5' or '0.5 0.5').",
    )
    parser.add_argument(
        "--E-gamma",
        nargs="+",
        default=None,
        help="Override transition energies in keV (ordered floats or label=value pairs).",
    )
    parser.add_argument(
        "--L",
        type=int,
        default=None,
        help="Override multipolarity L across channels.",
    )
    parser.add_argument(
        "--no-K0-symmetrization",
        action="store_true",
        help="Disable Bohr-Mottelson K=0 XOR factor of 2 (use bare CG^2).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = ge64_default_config()

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as fh:
            user_cfg = json.load(fh)
        cfg = merge_config(cfg, user_cfg)

    if args.J_i is not None:
        cfg["J_i"] = int(args.J_i) if float(args.J_i).is_integer() else float(args.J_i)
    if args.V_cor is not None:
        cfg["V_cor_keV"] = float(args.V_cor)
    if args.dE_K is not None:
        if (
            cfg.get("bandheads_keV") is not None
            and cfg.get("A_rot_keV") is not None
            and not cfg.get("_explicit_band_energies", False)
        ):
            a_rot_tmp, _ = _resolve_rotor_params(cfg)
            base_energies = derive_rotational_band_energies(
                cfg["J_i"], cfg["bandheads_keV"], a_rot_tmp, cfg["K_values"]
            )
            cfg["E_K0_keV"] = base_energies[0]
        cfg["E_K1_keV"] = float(cfg["E_K0_keV"]) + float(args.dE_K)
        cfg.pop("band_energies_keV", None)
        cfg["_explicit_band_energies"] = True
    if args.mixing_weights is not None:
        cfg["mixing_weights"] = _parse_weights(args.mixing_weights)
    if args.L is not None:
        cfg["L"] = int(args.L)
        for ch_cfg in cfg["channels"]:
            ch_cfg["L"] = int(args.L)
    if args.E_gamma is not None:
        tokens: list[str] = []
        for tok in args.E_gamma:
            tokens.extend([p.strip() for p in tok.split(",") if p.strip()])
        if all("=" in t for t in tokens):
            by_label = {k.strip(): float(v) for k, v in (t.split("=", 1) for t in tokens)}
            for ch_cfg in cfg["channels"]:
                if ch_cfg["label"] in by_label:
                    ch_cfg["E_gamma_keV"] = by_label[ch_cfg["label"]]
        else:
            vals = [float(t) for t in tokens]
            for ch_cfg, val in zip(cfg["channels"], vals):
                ch_cfg["E_gamma_keV"] = val

    include_sym = not args.no_K0_symmetrization
    initial_state, channels, coriolis_evals = _build_state_and_channels(cfg)
    results = compute_branching_ratios(
        initial_state, channels, include_K0_symmetrization=include_sym
    )

    print("=== General Clebsch-Gordan Alaga Rule & Multi-K Coriolis Mixing ===")
    print(
        f"Initial state: J_i={initial_state.J}, parity={initial_state.parity:+d}, "
        f"components={[c.K for c in initial_state.components]}"
    )
    if coriolis_evals is not None:
        a_rot_val, v_cor_val = _resolve_rotor_params(cfg)
        dE_actual = (
            initial_state.components[1].energy_keV - initial_state.components[0].energy_keV
            if len(initial_state.components) >= 2
            else 0.0
        )
        print(
            f"Rotor / Coriolis (A_rot={a_rot_val:.2f} keV, "
            f"V_cor={v_cor_val:.2f} keV, dE_K={dE_actual:.2f} keV): "
            f"evals={np.round(coriolis_evals, 3).tolist()}"
        )
    weights_str = [f"{abs(a)**2:.4f}" for a in initial_state.amplitudes]
    amps_str = [f"{a:+.4f}" for a in initial_state.amplitudes]
    print(f"Mixing amplitudes c_K = {amps_str}, weights |c_K|^2 = {weights_str}")
    print(f"Bohr-Mottelson K=0 XOR symmetrization: {include_sym}")
    print()

    # Exact CG vs legacy Coriolis-ladder comparison for J_i=3, L=1
    cg_30_21_bare = alaga_geometric_factor_exact(3, 0, 1, 2, 1, include_K0_symmetrization=False)
    cg_31_22_bare = alaga_geometric_factor_exact(3, 1, 1, 2, 2, include_K0_symmetrization=False)
    cg_30_21_sym = alaga_geometric_factor_exact(3, 0, 1, 2, 1, include_K0_symmetrization=True)
    cg_31_22_sym = alaga_geometric_factor_exact(3, 1, 1, 2, 2, include_K0_symmetrization=True)
    print("Exact Racah CG Alaga comparison vs. legacy Coriolis-ladder bug (for 3- -> 2+_1 / 2+_2):")
    print(
        f"  <3,0;1,1|2,1>^2 = {cg_30_21_bare} (bare), {cg_30_21_sym} (K_i=0 BM factor 2); "
        f"<3,1;1,1|2,2>^2 = {cg_31_22_bare}"
    )
    print(
        f"  Exact CG ratio: {float(cg_30_21_bare / cg_31_22_bare):.2f} (bare) / "
        f"{float(cg_30_21_sym / cg_31_22_sym):.2f} (BM K=0 symmetrized) "
        f"vs. legacy buggy ladder ratio 1.50 (6/7 divided by 4/7)"
    )
    print()

    print("Transition channels (general E_gamma^(2L+1) phase space):")
    for label, rec in results.items():
        print(
            f"  {label:12s} | L={int(rec['L'])} | E_gamma={rec['E_gamma_keV']:7.1f} keV | "
            f"E^(2L+1)={rec['phase_space']:.3e} | B={rec['B']:.6f} | "
            f"I={rec['intensity']:.3e} | BR={rec['branching_percent']:6.2f}%"
        )

    # E3 check for 3- -> 0+_1
    e3_gamma_keV = (
        results["3- -> 0+_1"]["E_gamma_keV"]
        if "3- -> 0+_1" in results
        else (float(coriolis_evals[0]) if coriolis_evals is not None else 0.0)
    )
    e3_channel = TransitionChannel(
        label="3- -> 0+_1 (E3)",
        final_state=MixedState(
            J=0, parity=1, components=[BandComponent(K=0, parity=1)], amplitudes=[1.0]
        ),
        multipolarity_L=3,
        E_gamma_keV=e3_gamma_keV,
        intrinsic_matrix_elements={(0, 0): 1.0},
    )
    b_e3 = compute_reduced_transition_B(
        initial_state, e3_channel.final_state, 3, e3_channel.intrinsic_matrix_elements,
        include_K0_symmetrization=include_sym,
    )
    print()
    print(
        f"Selection-rule verification: 3- -> 0+_1 is E1-forbidden (triangle |3-1|>0), "
        f"but E3-allowed (L=3, <3,0;3,0|0,0>^2 = {clebsch_gordan_sq_exact(3,0,3,0,0,0)}, "
        f"B_eff(E3)={b_e3:.6f}, E_gamma^7={e3_gamma_keV**7:.3e} keV^7)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
