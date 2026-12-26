#!/usr/bin/env python3
"""
Black-box acceptance & regression test suite for R3: alaga_rule.py.
Uses pure Python stdlib (unittest, fractions.Fraction, json, subprocess) + numpy.
"""

from fractions import Fraction
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alaga_rule


def _extract_coriolis_amplitudes(res):
    """Extract normalized mixing amplitude vector (or lowest-eigenstate amplitudes) from return value."""
    if isinstance(res, dict):
        if "amplitudes" in res:
            return np.asarray(res["amplitudes"], dtype=float)
        if "eigvecs" in res:
            return np.asarray(res["eigvecs"], dtype=float)[:, 0]
        if "states" in res and len(res["states"]) > 0:
            st0 = res["states"][0]
            if hasattr(st0, "amplitudes"):
                return np.asarray(st0.amplitudes, dtype=float)
    if hasattr(res, "amplitudes"):
        return np.asarray(res.amplitudes, dtype=float)
    if isinstance(res, (tuple, list)):
        # Handle (energies, eigvecs) or (amplitudes, energies) or (MixedState, ...)
        if len(res) >= 2:
            a0 = np.asarray(res[0], dtype=float) if not hasattr(res[0], "amplitudes") else None
            a1 = np.asarray(res[1], dtype=float) if not hasattr(res[1], "amplitudes") else None
            if hasattr(res[0], "amplitudes"):
                return np.asarray(res[0].amplitudes, dtype=float)
            if a1 is not None and a1.ndim == 2:
                return a1[:, 0]
            if a0 is not None and a0.ndim == 1 and abs(np.sum(a0**2) - 1.0) < 1e-8:
                return a0
            if a1 is not None and a1.ndim == 1 and abs(np.sum(a1**2) - 1.0) < 1e-8:
                return a1
    raise AssertionError(f"Unrecognized Coriolis mixing return format: {type(res)} -> {res!r}")


def _extract_branching_map(res):
    """Extract {label: {B, intensity, branching_ratio/fraction}} mapping from compute_branching_ratios."""
    out = {}
    if isinstance(res, dict):
        # Could be {"channels": [...], ...} or {label: {...}}
        if "channels" in res and isinstance(res["channels"], (list, tuple)):
            items = res["channels"]
        else:
            for k, v in res.items():
                if isinstance(v, dict):
                    out[k] = v
            if out:
                return out
            items = []
    elif isinstance(res, (list, tuple)):
        items = res
    else:
        raise AssertionError(f"Unrecognized branching ratios return format: {type(res)}")

    for item in items:
        if isinstance(item, dict):
            lbl = item["label"]
            out[lbl] = item
        elif hasattr(item, "label"):
            out[item.label] = {
                k: getattr(item, k)
                for k in ("B", "B_EL", "intensity", "gamma_rate", "branching_ratio", "fraction", "percent")
                if hasattr(item, k)
            }
    if not out:
        raise AssertionError(f"Could not parse branching ratio entries from {res!r}")
    return out


def _pick_metric(entry, keys):
    for k in keys:
        if k in entry:
            return float(entry[k])
    raise AssertionError(f"None of {keys} found in entry {entry!r}")


class TestClebschGordanAndAlaga(unittest.TestCase):
    def test_exact_cg_values_and_types(self):
        v1 = alaga_rule.clebsch_gordan_sq_exact(3, 0, 1, 1, 2, 1)
        v2 = alaga_rule.clebsch_gordan_sq_exact(3, 1, 1, 1, 2, 2)
        self.assertIsInstance(v1, Fraction)
        self.assertIsInstance(v2, Fraction)
        self.assertEqual(v1, Fraction(1, 7))
        self.assertEqual(v2, Fraction(1, 21))
        self.assertEqual(v1 / v2, Fraction(3, 1))

        # Additional exact values from SPEC (64Ge E1 & E2)
        self.assertEqual(alaga_rule.clebsch_gordan_sq_exact(3, 0, 1, 0, 2, 0), Fraction(3, 7))
        self.assertEqual(alaga_rule.clebsch_gordan_sq_exact(3, 0, 1, 0, 4, 0), Fraction(4, 7))
        self.assertEqual(alaga_rule.clebsch_gordan_sq_exact(3, 0, 1, 1, 4, 1), Fraction(5, 14))
        self.assertEqual(alaga_rule.clebsch_gordan_sq_exact(3, 1, 1, 1, 3, 2), Fraction(5, 12))
        self.assertEqual(alaga_rule.clebsch_gordan_sq_exact(3, 1, 1, 1, 4, 2), Fraction(15, 28))

        # Half-integer spin exact CG^2
        self.assertEqual(
            alaga_rule.clebsch_gordan_sq_exact(Fraction(1, 2), Fraction(1, 2), 1, 0, Fraction(3, 2), Fraction(1, 2)),
            Fraction(2, 3),
        )
        self.assertEqual(
            alaga_rule.clebsch_gordan_sq_exact(Fraction(1, 2), Fraction(1, 2), 1, 0, Fraction(1, 2), Fraction(1, 2)),
            Fraction(1, 3),
        )

    def test_cg_sum_rules_integer_and_half_integer(self):
        cases = [
            (3, 0, 1, 1),
            (3, 1, 1, 1),
            (3, 0, 1, 0),
            (2, 0, 2, 0),
            (4, 2, 2, -1),
            (3, 2, 3, -1),
            (Fraction(3, 2), Fraction(1, 2), 1, 0),
            (Fraction(5, 2), Fraction(3, 2), 2, -1),
            (Fraction(7, 2), Fraction(-1, 2), 3, 2),
        ]
        for Ji, Ki, L, q in cases:
            Kf = Ki + q
            Jmin = abs(Ji - L)
            Jmax = Ji + L
            total = Fraction(0, 1)
            Jf = Jmin
            while Jf <= Jmax:
                if abs(Kf) <= Jf:
                    sq = alaga_rule.clebsch_gordan_sq_exact(Ji, Ki, L, q, Jf, Kf)
                    cg = alaga_rule.clebsch_gordan(Ji, Ki, L, q, Jf, Kf)
                    self.assertAlmostEqual(cg * cg, float(sq), places=13)
                    total += sq
                Jf += 1
            self.assertEqual(total, Fraction(1, 1), msg=f"Sum rule failed for {(Ji, Ki, L, q)}")

    def test_cg_orthogonality_and_vanishing_rules(self):
        # Orthogonality across m1+m2=m3 for (j1=2, j2=1, m3=1) and (j1=3/2, j2=1, m3=1/2)
        for j1, j2, m3 in [(2, 1, 1), (Fraction(3, 2), 1, Fraction(1, 2))]:
            j3_vals = []
            j = max(abs(j1 - j2), abs(m3))
            while j <= j1 + j2:
                j3_vals.append(j)
                j += 1
            for j3a in j3_vals:
                for j3b in j3_vals:
                    dot = 0.0
                    m1 = -j1
                    while m1 <= j1:
                        m2 = m3 - m1
                        if -j2 <= m2 <= j2:
                            c1 = alaga_rule.clebsch_gordan(j1, m1, j2, m2, j3a, m3)
                            c2 = alaga_rule.clebsch_gordan(j1, m1, j2, m2, j3b, m3)
                            dot += c1 * c2
                        m1 += 1
                    expected = 1.0 if j3a == j3b else 0.0
                    self.assertAlmostEqual(dot, expected, places=12)

        # Selection violations -> 0
        self.assertEqual(alaga_rule.clebsch_gordan_sq_exact(3, 0, 1, 1, 3, 0), Fraction(0, 1))
        self.assertEqual(alaga_rule.clebsch_gordan_sq_exact(3, 0, 1, 0, 5, 0), Fraction(0, 1))
        self.assertEqual(alaga_rule.clebsch_gordan(3, 0, 1, 0, 0, 0), 0.0)

    def test_alaga_selection_rules_and_K0_xor(self):
        # 3- -> 4+ (K_f=3) E1 forbidden for both K_i=0 and K_i=1
        self.assertEqual(float(alaga_rule.alaga_geometric_factor(3, 0, 1, 4, 3)), 0.0)
        self.assertEqual(float(alaga_rule.alaga_geometric_factor(3, 1, 1, 4, 3)), 0.0)
        # 3- -> 0+ E1 forbidden (triangle), E3 allowed
        self.assertEqual(float(alaga_rule.alaga_geometric_factor(3, 0, 1, 0, 0)), 0.0)
        self.assertAlmostEqual(float(alaga_rule.alaga_geometric_factor(3, 0, 3, 0, 0)), 1.0 / 7.0, places=13)

        # Bohr-Mottelson K=0 XOR factor: 2 iff (K_i == 0) != (K_f == 0)
        g_sym = float(alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 1, include_K0_symmetrization=True))
        g_bare = float(alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 1, include_K0_symmetrization=False))
        self.assertAlmostEqual(g_bare, 1.0 / 7.0, places=13)
        self.assertAlmostEqual(g_sym, 2.0 / 7.0, places=13)

        # K_i = K_f = 0 gives factor 1
        self.assertAlmostEqual(
            float(alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 0, include_K0_symmetrization=True)),
            float(alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 0, include_K0_symmetrization=False)),
            places=13,
        )
        # K_i != 0 and K_f != 0 gives factor 1
        self.assertAlmostEqual(
            float(alaga_rule.alaga_geometric_factor(3, 1, 1, 2, 2, include_K0_symmetrization=True)),
            float(alaga_rule.alaga_geometric_factor(3, 1, 1, 2, 2, include_K0_symmetrization=False)),
            places=13,
        )

    def test_classic_alaga_branching_ratios(self):
        # K_i=0 -> K_f=0, E1: (1->2)/(1->0) = 2.0, (3->2)/(3->4) = 3/4
        r_e1_1 = float(alaga_rule.alaga_geometric_factor(1, 0, 1, 2, 0)) / float(
            alaga_rule.alaga_geometric_factor(1, 0, 1, 0, 0)
        )
        self.assertAlmostEqual(r_e1_1, 2.0, places=13)

        r_e1_3 = float(alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 0)) / float(
            alaga_rule.alaga_geometric_factor(3, 0, 1, 4, 0)
        )
        self.assertAlmostEqual(r_e1_3, 0.75, places=13)

        # K_i=0 -> K_f=0, E2: 2->0 : 2->2 : 2->4 = 7 : 10 : 18
        b20 = float(alaga_rule.alaga_geometric_factor(2, 0, 2, 0, 0))
        b22 = float(alaga_rule.alaga_geometric_factor(2, 0, 2, 2, 0))
        b24 = float(alaga_rule.alaga_geometric_factor(2, 0, 2, 4, 0))
        self.assertAlmostEqual(b20 / b22, 7.0 / 10.0, places=13)
        self.assertAlmostEqual(b24 / b22, 18.0 / 10.0, places=13)

        # K_i=0 -> K_f=1, E1: (3->2)/(3->4) = 2/5
        r_0_to_1 = float(alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 1)) / float(
            alaga_rule.alaga_geometric_factor(3, 0, 1, 4, 1)
        )
        self.assertAlmostEqual(r_0_to_1, 2.0 / 5.0, places=13)

        # K_i=1 -> K_f=2, E1: 3->2 : 3->3 : 3->4 = 4 : 35 : 45
        c32 = float(alaga_rule.alaga_geometric_factor(3, 1, 1, 2, 2))
        c33 = float(alaga_rule.alaga_geometric_factor(3, 1, 1, 3, 2))
        c34 = float(alaga_rule.alaga_geometric_factor(3, 1, 1, 4, 2))
        self.assertAlmostEqual(c32 / c33, 4.0 / 35.0, places=13)
        self.assertAlmostEqual(c34 / c33, 45.0 / 35.0, places=13)

        # 64Ge ratio: bare 3.00 vs Bohr-Mottelson 6.00 (rejects buggy 1.50)
        bare_ratio = float(
            alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 1, include_K0_symmetrization=False)
        ) / float(alaga_rule.alaga_geometric_factor(3, 1, 1, 2, 2, include_K0_symmetrization=False))
        sym_ratio = float(
            alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 1, include_K0_symmetrization=True)
        ) / float(alaga_rule.alaga_geometric_factor(3, 1, 1, 2, 2, include_K0_symmetrization=True))
        self.assertAlmostEqual(bare_ratio, 3.0, places=13)
        self.assertAlmostEqual(sym_ratio, 6.0, places=13)
        self.assertGreater(abs(bare_ratio - 1.5), 1.0)


class TestCoriolisAndBranching(unittest.TestCase):
    def test_coriolis_two_band_limits(self):
        # V_cor = 0: pure unmixed band
        res_pure = alaga_rule.coriolis_two_band_mixing(3, 2000.0, 2600.0, 0.0)
        amps_pure = _extract_coriolis_amplitudes(res_pure)
        self.assertAlmostEqual(float(np.sum(amps_pure**2)), 1.0, places=12)
        self.assertAlmostEqual(abs(amps_pure[0]), 1.0, places=12)
        self.assertAlmostEqual(abs(amps_pure[1]), 0.0, places=12)

        # V_cor >> dE: 50/50 mixing
        res_strong = alaga_rule.coriolis_two_band_mixing(3, 2000.0, 2001.0, 5000.0)
        amps_strong = _extract_coriolis_amplitudes(res_strong)
        self.assertAlmostEqual(float(np.sum(amps_strong**2)), 1.0, places=12)
        self.assertAlmostEqual(amps_strong[0] ** 2, 0.5, places=4)
        self.assertAlmostEqual(amps_strong[1] ** 2, 0.5, places=4)

        # Intermediate V_cor: exact 2x2 diagonalization match
        J, E0, E1, V = 3, 2100.0, 2500.0, 80.0
        res_mid = alaga_rule.coriolis_two_band_mixing(J, E0, E1, V)
        amps_mid = _extract_coriolis_amplitudes(res_mid)
        H_ref = np.array([[E0, V * math.sqrt(J * (J + 1))], [V * math.sqrt(J * (J + 1)), E1]])
        _, vecs_ref = np.linalg.eigh(H_ref)
        self.assertAlmostEqual(abs(float(np.dot(amps_mid, vecs_ref[:, 0]))), 1.0, places=11)

    def test_coriolis_multiband_mixing(self):
        self.assertTrue(hasattr(alaga_rule, "coriolis_multiband_mixing"))
        evals0, evecs0 = alaga_rule.coriolis_multiband_mixing(
            3, [1000.0, 1200.0, 1500.0], K_values=[0, 1, 2], V_cor_keV=0.0
        )
        amps0 = evecs0[:, 0]
        self.assertAlmostEqual(float(np.sum(amps0**2)), 1.0, places=12)
        self.assertAlmostEqual(abs(amps0[0]), 1.0, places=12)
        np.testing.assert_allclose(evals0, [1000.0, 1200.0, 1500.0], atol=1e-12)

        evals1, evecs1 = alaga_rule.coriolis_multiband_mixing(
            3, [1000.0, 1200.0, 1500.0], K_values=[0, 1, 2], V_cor_keV=30.0
        )
        self.assertAlmostEqual(float(np.sum(evecs1[:, 0] ** 2)), 1.0, places=12)
        np.testing.assert_allclose(evecs1.T @ evecs1, np.eye(3), atol=1e-12)
        self.assertLess(evals1[0], 1000.0)

        # Explicit coupling_matrix path
        C3 = np.array([[0.0, 40.0, 0.0], [40.0, 0.0, 35.0], [0.0, 35.0, 0.0]])
        _, evecs_c = alaga_rule.coriolis_multiband_mixing(
            3, [1000.0, 1200.0, 1500.0], coupling_matrix=C3
        )
        self.assertAlmostEqual(float(np.sum(evecs_c[:, 0] ** 2)), 1.0, places=12)

    def test_mixed_state_validation_and_coherent_interference(self):
        c0 = alaga_rule.BandComponent(0, -1, 2000.0)
        c1 = alaga_rule.BandComponent(1, -1, 2400.0)
        with self.assertRaises(ValueError):
            alaga_rule.MixedState(3, -1, [c0, c1], [0.8, 0.8])

        s_plus = alaga_rule.MixedState(3, -1, [c0, c1], [1.0 / math.sqrt(2), 1.0 / math.sqrt(2)])
        s_minus = alaga_rule.MixedState(3, -1, [c0, c1], [1.0 / math.sqrt(2), -1.0 / math.sqrt(2)])

        # Final K=1 state receives both K_i=0 (dK=+1) and K_i=1 (dK=0) amplitudes -> interference!
        f_k1 = alaga_rule.MixedState(2, +1, [alaga_rule.BandComponent(1, +1, 800.0)], [1.0])
        intrinsic_M = {(0, 1): 1.0, (1, 1): 1.0}
        b_plus = float(alaga_rule.compute_reduced_transition_B(s_plus, f_k1, 1, intrinsic_M))
        b_minus = float(alaga_rule.compute_reduced_transition_B(s_minus, f_k1, 1, intrinsic_M))

        g01 = math.sqrt(float(alaga_rule.alaga_geometric_factor(3, 0, 1, 2, 1)))
        g11 = math.sqrt(float(alaga_rule.alaga_geometric_factor(3, 1, 1, 2, 1)))
        self.assertAlmostEqual(b_plus, 0.5 * (g01 + g11) ** 2, places=12)
        self.assertAlmostEqual(b_minus, 0.5 * (g01 - g11) ** 2, places=12)
        self.assertGreater(b_plus, b_minus)

    def test_branching_ratios_phase_space_scaling(self):
        init_st = alaga_rule.MixedState(
            3, -1, [alaga_rule.BandComponent(0, -1, 2500.0)], [1.0]
        )
        f2 = alaga_rule.MixedState(2, +1, [alaga_rule.BandComponent(1, +1, 1000.0)], [1.0])
        f4 = alaga_rule.MixedState(4, +1, [alaga_rule.BandComponent(1, +1, 1500.0)], [1.0])

        # Equal E_gamma for E1 channels -> ratio matches Alaga ratio 2/5 = 0.4
        ch_eq = [
            alaga_rule.TransitionChannel("to_2", f2, 1, 1000.0, {(0, 1): 1.0}),
            alaga_rule.TransitionChannel("to_4", f4, 1, 1000.0, {(0, 1): 1.0}),
        ]
        br_eq = _extract_branching_map(alaga_rule.compute_branching_ratios(init_st, ch_eq))
        i2_eq = _pick_metric(br_eq["to_2"], ("intensity", "gamma_rate", "branching_ratio", "fraction", "percent"))
        i4_eq = _pick_metric(br_eq["to_4"], ("intensity", "gamma_rate", "branching_ratio", "fraction", "percent"))
        self.assertAlmostEqual(i2_eq / i4_eq, 2.0 / 5.0, places=11)

        # Doubling E_gamma for to_2 scales E1 intensity by 2^(2*1+1) = 8
        ch_2x = [
            alaga_rule.TransitionChannel("to_2", f2, 1, 2000.0, {(0, 1): 1.0}),
            alaga_rule.TransitionChannel("to_4", f4, 1, 1000.0, {(0, 1): 1.0}),
        ]
        br_2x = _extract_branching_map(alaga_rule.compute_branching_ratios(init_st, ch_2x))
        i2_2x = _pick_metric(br_2x["to_2"], ("intensity", "gamma_rate", "branching_ratio", "fraction", "percent"))
        i4_2x = _pick_metric(br_2x["to_4"], ("intensity", "gamma_rate", "branching_ratio", "fraction", "percent"))
        self.assertAlmostEqual(i2_2x / i4_2x, 8.0 * (2.0 / 5.0), places=11)

        # E2 scaling check: doubling E_gamma scales E2 intensity by 2^5 = 32
        f0 = alaga_rule.MixedState(0, +1, [alaga_rule.BandComponent(0, +1, 0.0)], [1.0])
        init_2 = alaga_rule.MixedState(2, +1, [alaga_rule.BandComponent(0, +1, 2000.0)], [1.0])
        f2_0 = alaga_rule.MixedState(2, +1, [alaga_rule.BandComponent(0, +1, 1000.0)], [1.0])
        ch_e2 = [
            alaga_rule.TransitionChannel("g20", f0, 2, 2000.0, {(0, 0): 1.0}),
            alaga_rule.TransitionChannel("g22", f2_0, 2, 1000.0, {(0, 0): 1.0}),
        ]
        br_e2 = _extract_branching_map(alaga_rule.compute_branching_ratios(init_2, ch_e2))
        i20 = _pick_metric(br_e2["g20"], ("intensity", "gamma_rate", "branching_ratio", "fraction", "percent"))
        i22 = _pick_metric(br_e2["g22"], ("intensity", "gamma_rate", "branching_ratio", "fraction", "percent"))
        self.assertAlmostEqual(i20 / i22, 32.0 * (7.0 / 10.0), places=11)

    def test_default_preset_cli_configurability_and_no_placeholder(self):
        self.assertTrue(hasattr(alaga_rule, "ge64_default_config"))
        cfg = alaga_rule.ge64_default_config()
        self.assertIsNotNone(cfg)

        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alaga_rule.py")
        with open(script_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("and 0", src)

        p_def = subprocess.run([sys.executable, script_path], capture_output=True, text=True, check=True)
        # Custom V-cor=0 and strong V-cor=5000 runs must produce distinct outputs
        p_pure = subprocess.run(
            [sys.executable, script_path, "--V-cor", "0.0"],
            capture_output=True,
            text=True,
            check=True,
        )
        p_strong = subprocess.run(
            [sys.executable, script_path, "--V-cor", "5000.0"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertNotEqual(p_def.stdout, p_pure.stdout)
        self.assertNotEqual(p_pure.stdout, p_strong.stdout)

        # Custom --mixing-weights & --E-gamma run must not use hardcoded 0.25 / 8.85e9
        p_cust = subprocess.run(
            [
                sys.executable,
                script_path,
                "--mixing-weights",
                "0.8,0.2",
                "--E-gamma",
                "1000,1000,1000",
            ],
            capture_output=True,
            text=True,
        )
        if p_cust.returncode == 2:
            p_cust = subprocess.run(
                [
                    sys.executable,
                    script_path,
                    "--mixing-weights",
                    "0.8",
                    "0.2",
                    "--E-gamma",
                    "1000",
                    "1000",
                    "1000",
                ],
                capture_output=True,
                text=True,
            )
        self.assertEqual(p_cust.returncode, 0, msg=p_cust.stderr)
        self.assertNotEqual(p_def.stdout, p_cust.stdout)

    def test_config_json_rotor_derivation_and_null_handling(self):
        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alaga_rule.py")
        cases = [
            (
                {"V_cor_keV": None, "A_rot_keV": 120.0, "j_plus_intrinsic": 0.75},
                "A_rot=120.00 keV, V_cor=90.00 keV",
            ),
            (
                {"E_2plus_keV": 600.0},
                "A_rot=100.00 keV, V_cor=100.00 keV",
            ),
            (
                {"A_rot_keV": 100.0, "j_plus_intrinsic": 0.5},
                "A_rot=100.00 keV, V_cor=50.00 keV",
            ),
            (
                {"A_rot_keV": None, "E_2plus_keV": None, "E_K0_keV": 2000.0, "E_K1_keV": 2200.0},
                "A_rot=0.00 keV, V_cor=0.00 keV, dE_K=200.00 keV",
            ),
        ]
        for payload, expected_str in cases:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(payload, tf)
                cfg_path = tf.name
            try:
                res = subprocess.run(
                    [sys.executable, script_path, "--config", cfg_path],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, msg=f"Failed for {payload}: {res.stderr}")
                self.assertIn(expected_str, res.stdout)
                self.assertNotIn("150.25", res.stdout)
            finally:
                os.unlink(cfg_path)


if __name__ == "__main__":
    unittest.main()
