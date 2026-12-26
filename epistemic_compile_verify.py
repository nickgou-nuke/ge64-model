#!/usr/bin/env python3
"""Machine-checked 7-Lane Epistemic Compiler & Deduplication Verifier.

Inspects live artifacts on disk across /home/goutev/repos/info-geometry-lean-v4.36.0
and /home/goutev/ge64-model:
  1. 7-Lane Lean 4.36.0 registry: source purity (comment-stripped), .olean freshness,
     All.lean membership & duplicate check, and git HEAD SHA.
  2. Deduplication audit flagging overlapping worktree / namespace / script pairs.
  3. All 5 Julia empirical audit and benchmark reports (exact PASS tokens + timings).
  4. LaTeX manuscript (cpc_manuscript.pdf/log) and architecture documentation.
Writes /home/goutev/ge64-model/runs/epistemic_compile_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

LEAN_REPO = Path("/home/goutev/repos/info-geometry-lean-v4.36.0")
GE64_DIR = Path("/home/goutev/ge64-model")

# Each entry: (module_name, require_in_all, queued_for_build)
UNIFIED_LANES: dict[str, list[tuple[str, bool, bool]]] = {
    "Lane1_Hydrodynamics_Grassmannian_Metriplectic": [
        ("InfoGeometry.OperatorAlgebra.EulerArnoldGrassmannCurvatureBridge", True, False),
        ("InfoGeometry.Physics.DiracTakabayasiOddViscosityBridge", True, False),
        ("InfoGeometry.OperatorAlgebra.PeirceTangentTraceForm", True, False),
        ("InfoGeometry.SuperGrassmannian.SuperMetriplecticGrassmannian", True, False),
        ("InfoGeometry.OperatorAlgebra.SymmetryAdaptedCayleyMetriplectic", True, False),
        ("InfoGeometry.Physics.MadelungArnoldGrassmannMetriplecticBridge", True, True),
        ("InfoGeometry.Synthesis.MerminHoSpinorFluidSuperGrassmannianBridge", True, True),
        ("InfoGeometry.Synthesis.SelfConcordantParaKahlerExpRemainderFlow", True, True),
    ],
    "Lane2_Relativistic_Dirac_Krein_FMD": [
        ("InfoGeometry.Physics.DiracWaleckaChiralFMD", True, False),
        ("InfoGeometry.Nuclear.RelativisticNambuPeirceKreinRHB", True, False),
        ("InfoGeometry.Physics.NuclearGe64JUN45CARHamiltonian", False, False),
        ("InfoGeometry.Canonical.GeometroMagnetoGravityCrankingDirac", True, False),
        ("InfoGeometry.OperatorAlgebra.PeirceSpine.GravitoElectromagneticBridge", True, False),
        ("InfoGeometry.OperatorAlgebra.RealDoubledChiralKreinGravity", False, False),
    ],
    "Lane3_Nuclear_KS_DFT_Kinetic": [
        ("InfoGeometry.Nuclear.NuclearDFTKineticFunctional", True, False),
        ("InfoGeometry.Nuclear.RelativisticKineticGeometry", True, False),
        ("InfoGeometry.Nuclear.GeneralNOrbitalPauliLagrange", False, False),
    ],
    "Lane4_AMP_GCM_Plabic_Berezinian": [
        ("InfoGeometry.OperatorAlgebra.HillWheelerWhiteningResidualAudit", True, False),
        ("InfoGeometry.Nuclear.DiracNumerovGcmWhitening", True, False),
        ("InfoGeometry.SuperGrassmannian.OrthosymplecticSupermatrixBerezinian", True, False),
        ("InfoGeometry.Topology.TwistedPlabicTensorNet", True, False),
        ("InfoGeometry.Canonical.FiniteDetLineCocycleBridge", False, False),
        ("InfoGeometry.Physics.NuclearTriaxialRotor", False, False),
        ("InfoGeometry.Nuclear.AlphaClusterPointGroupCarriers", False, False),
    ],
    "Lane5_QGT_BKM_Uhlmann_Schwarzian": [
        ("InfoGeometry.Canonical.ParaKahlerMaurerCartanQGT", False, False),
        ("InfoGeometry.Canonical.BogoliubovBerryMaurerCartanBridge", False, False),
        ("InfoGeometry.Canonical.NoncommutativeGibbsBKMHessianBridge", False, False),
        ("InfoGeometry.OperatorAlgebra.DuallyFlatBKMCurvatureUhlmann", True, False),
        ("InfoGeometry.OperatorAlgebra.IwasawaKANPositiveConeDeWitt", True, False),
        ("InfoGeometry.Analysis.NoncommBanachLogFrechetHessian", True, False),
        ("InfoGeometry.OperatorAlgebra.NoncommOperatorSchwarzian", True, False),
        ("InfoGeometry.OperatorAlgebra.ShiftPressleySegalCocycleNontriviality", True, False),
        ("InfoGeometry.OperatorAlgebra.ModularLogitBerezinianHorizon", True, False),
    ],
    "Lane6_Einstein_Cartan_Information_Geometry": [
        ("InfoGeometry.Canonical.FisherKreinVielbeinEinsteinBridge", False, False),
        ("InfoGeometry.Canonical.EinsteinHilbertPalatiniActionBridge", False, False),
        ("InfoGeometry.Canonical.RicciLogDetBekensteinGeometryCapstone", False, False),
        ("InfoGeometry.OperatorAlgebra.EmergentSpacetimeSixBridgeClosure", True, False),
    ],
    "Lane7_GB10_Ozaki_CRT_Roofline_MP_Drazin": [
        ("InfoGeometry.Canonical.OzakiIICRTExactness", False, False),
        ("InfoGeometry.Canonical.OzakiFiniteArithmeticBounds", False, False),
        ("InfoGeometry.OperatorAlgebra.NewtonSchulzClineDrazinBridge", True, False),
        ("InfoGeometry.Singular.DrazinCoupledWhiteningBridge", True, False),
        ("InfoGeometry.Canonical.OzakiRooflineSymmetryBlockBounds", False, False),
    ],
    "Lane8_MaxEnt_MaxCal_Eikonal_Variational": [
        ("InfoGeometry.MaxEnt.IProjection", False, False),
        ("InfoGeometry.Canonical.MaximumCaliberKLSplit", False, False),
        ("InfoGeometry.Canonical.MaximumCaliberPath", False, False),
        ("InfoGeometry.Optimization.FiniteMaxCalExistence", False, False),
        ("InfoGeometry.Physics.JaynesMaxEntKMSBridge", False, False),
        ("InfoGeometry.Physics.PenroseEikonalTwistorRay", False, False),
        ("InfoGeometry.Topological.ChiralAnomalyEikonalBirefringence", False, False),
    ],
    "Lane9_Unified_Causal_Poset": [
        ("InfoGeometry.Algebraic.CoadjointBivectorMetriplectic", True, False),
        ("InfoGeometry.Algebraic.QLambdaTwistorZornBridge", True, False),
        ("InfoGeometry.OperatorAlgebra.KreinAnalyticUniformAndLivsic", True, False),
        ("InfoGeometry.Canonical.HestenesKreinHopfLoxodromicTube", True, False),
        ("InfoGeometry.Canonical.UnifiedCausalPosetSynthesis", True, False),
        ("InfoGeometry.SuperGrassmannian.FierzSuperPoincareQuillenBundle", True, False),
        ("InfoGeometry.Nuclear.MajoranaConstellationMultipoles", True, False),
        ("InfoGeometry.Nuclear.TetrahedralDoubleGroupMultipoles", True, False),
        ("InfoGeometry.Nuclear.GdrPdrDickeSuperradianceBridge", True, False),
        ("InfoGeometry.Nuclear.DualFAMContourCayleyBridge", True, False),
        ("InfoGeometry.Canonical.MajoranaStellarMultipoleBridge", True, False),
        ("InfoGeometry.Canonical.FierzQuillenBerezinianBundleBridge", True, False),
        ("InfoGeometry.Canonical.MajoranaSpinCoherentVietaBridge", True, False),
        ("InfoGeometry.Canonical.KillingKostantCayleySiegelBridge", True, True),
        ("InfoGeometry.Synthesis.KreinCantorCRTShilovStack", True, True),
        ("InfoGeometry.Canonical.PuncturedCelestialDeRhamPeirceHolographyBridge", True, False),
        ("InfoGeometry.Nuclear.CayleyImsrgDiscreteMetriplecticBridge", True, False),
        ("InfoGeometry.Canonical.MetriplecticCausalPlabicKreinYangianBridge", True, False),
        ("InfoGeometry.Algebraic.SaidiSuperNarainOddReflectionBridge", True, True),
        ("InfoGeometry.Topology.GlideKleinPlabicHodgeBridge", True, False),
        ("InfoGeometry.Algebraic.OrthosymplecticSuperOscillatorBridge", False, True),
    ],
    "Lane10_Dual_Filtered_Diagrams_Drazin_Ozaki_CuntzCAR": [
        ("InfoGeometry.Singular.DrazinFittingLawvereSchulzBridge", True, False),
        ("InfoGeometry.Canonical.OzakiCantorProfinitePeirceBridge", True, False),
        ("InfoGeometry.Canonical.CuntzO2SplitClifford55CARTower", True, False),
        ("InfoGeometry.Clifford.Cl44Cl11Periodicity", True, True),
        ("InfoGeometry.Nuclear.TDRHBSplitKreinOzakiBridge", True, False),
        ("InfoGeometry.Nuclear.BlaugrundPetkovTonevDopplerTomography", True, True),
        ("InfoGeometry.Nuclear.PlungerRDDSAndEuclidesGateBounds", True, True),
        ("InfoGeometry.Nuclear.RelativisticDopplerSinkhornRLTomography", True, True),
        ("InfoGeometry.Nuclear.BlaugrundDDCMTimeResolvedTomography", True, True),
        ("InfoGeometry.Inference.PoissonBregmanRichardsonLucyDescent", True, True),
        ("InfoGeometry.Nuclear.FusionEvaporationWongKinematics", True, True),
        ("InfoGeometry.Canonical.HeterogeneousRooflineNeonSpillBounds", True, True),
        ("InfoGeometry.Nuclear.DavydovFilippovCrankedAxisFlip", True, True),
        ("InfoGeometry.Nuclear.NuclearEOSIncompressibilitySymmetry", True, True),
        ("InfoGeometry.Nuclear.DiracBitwistorFierzSpacetimeBridge", True, True),
        ("InfoGeometry.OperatorAlgebra.NoncommMassOperatorLogPotentialAdditivity", True, True),
        ("InfoGeometry.Nuclear.MirrorIsospinBreakingDrazinE1Bridge", True, True),
        ("InfoGeometry.SuperGrassmannian.FiveGradedSuperGrassmannianMirrorISB", True, True),
        ("InfoGeometry.Nuclear.CoreOrbitingClusterSymmetries", True, True),
        ("InfoGeometry.Nuclear.CoreClusterPatchMultiplet", True, True),
        ("InfoGeometry.Nuclear.WignerSU4PatchExteriorBridge", True, True),
        ("InfoGeometry.Nuclear.TriaxialParticleRotorModel", True, False),
        ("InfoGeometry.Nuclear.TriaxialPRMRealD2Bridge", True, False),
        ("InfoGeometry.Nuclear.Pr134ChiralTriadMajoranaBridge", True, False),
        ("InfoGeometry.SuperGrassmannian.TripotentTransferSelectionBridge", True, True),
        ("InfoGeometry.Nuclear.FeshbachSchurTripotentBridge", True, True),
        ("InfoGeometry.Krein.HorizonScatteringKreinModesBridge", True, True),
        ("InfoGeometry.Synthesis.PlatonicMissingLinkBridge", True, True),
        ("InfoGeometry.Nuclear.DoubleBetaGamowTellerTripotentBridge", True, False),
        ("InfoGeometry.Nuclear.ThermalBCSGapCollapseBridge", True, True),
        ("InfoGeometry.Nuclear.BohrWheelerFissilityAndHillWheelerBarrier", True, True),
        ("InfoGeometry.Nuclear.IsobaricMultipletIMMEAndGarveyKelson", True, True),
        ("InfoGeometry.Nuclear.MirrorIsospinTransitionAsymmetry", True, True),
        ("InfoGeometry.SuperGrassmannian.SuperMetriplecticMirrorInvolutionBridge", True, True),
        ("InfoGeometry.SuperGrassmannian.SuperMetriplecticMirrorM1AndMEDBridge", True, True),
        ("InfoGeometry.Nuclear.CoreOrbitingClusterSymmetries", True, True),
        ("InfoGeometry.Nuclear.CoreClusterPatchFiveGradedLattice", True, True),
        ("InfoGeometry.Nuclear.FiveGradedTransferSumRules", True, False),
        ("InfoGeometry.Nuclear.FeshbachSchurBruhatHorizon", True, True),
        ("InfoGeometry.Nuclear.AndreevKleinHawkingHorizonBridge", True, True),
        ("InfoGeometry.Nuclear.UniversalPhenomenologyGenesis", True, True),
        ("InfoGeometry.Physics.MajoranaPillarsSynthesis", True, True),
        ("InfoGeometry.Nuclear.TripotentTransferSelectionBridge", True, True),
        ("InfoGeometry.Nuclear.FeshbachTripotentUnifiedTheory", True, True),
        ("InfoGeometry.Synthesis.PlatonicMissingLinkBridge", True, True),
        ("InfoGeometry.Nuclear.NonVacuousCertificates", True, True),
        ("InfoGeometry.Physics.UehlingVacuumPolarizationBridge", True, False),
        ("InfoGeometry.Canonical.SouriauItakuraClosureBridge", True, False),
        ("InfoGeometry.Canonical.YangMillsRunningGapBridge", True, False),
        ("InfoGeometry.OperatorAlgebra.ModularTimescaleDuality", True, True),
        ("InfoGeometry.Canonical.ColimitGapDerivation", True, True),
    ],
}

DEDUP_CANDIDATES: list[dict[str, str | list[str]]] = [
    {
        "topic": "Moore-Penrose & Cline/Schulz Drazin Lean Bridge",
        "canonical_owner": "lean/InfoGeometry/OperatorAlgebra/NewtonSchulzClineDrazinBridge.lean",
        "overlap_candidates": [
            "lean/InfoGeometry/Singular/SchulzMoorePenroseDrazin.lean",
        ],
        "note": "NewtonSchulzClineDrazinBridge.lean is zero-struct canonical owner; SchulzMoorePenroseDrazin.lean is retained on disk as a live dependency of SchulzNormedConvergence, DrazinCoupledWhiteningBridge, and UnifiedDoubledCayleyQGTFramework.",
    },
    {
        "topic": "Twisted Plabic Tensor Network Lean Module",
        "canonical_owner": "lean/InfoGeometry/Topology/TwistedPlabicTensorNet.lean",
        "overlap_candidates": [
            "lean/InfoGeometry/Combinatorics/TwistedPlabicTensorNet.lean",
        ],
        "note": "Canonical zero-struct Topology/TwistedPlabicTensorNet.lean compiled; stale Combinatorics/TwistedPlabicTensorNet.lean duplicate removed from All.lean and disk.",
    },
    {
        "topic": "GB10 Ozaki-II Moore-Penrose & Drazin Julia Engine",
        "canonical_owner": "gb10_moore_penrose_drazin_ozaki2.jl",
        "overlap_candidates": [
            "ozaki2_drazin_pinv.jl",
        ],
        "note": "Complementary runs on disk: gb10_moore_penrose_drazin_ozaki2.jl (k=1,2,3 + rank-256 PSD GCM); ozaki2_drazin_pinv.jl (N=512..4096 scaling sweep).",
    },
]


def strip_lean_comments(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    block_depth = 0
    in_line = False
    while i < n:
        if in_line:
            if src[i] == "\n":
                in_line = False
                out.append("\n")
            i += 1
        elif block_depth > 0:
            if src[i : i + 2] == "/-":
                block_depth += 1
                i += 2
            elif src[i : i + 2] == "-/":
                block_depth -= 1
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        else:
            if src[i : i + 2] == "/-":
                block_depth = 1
                i += 2
            elif src[i : i + 2] == "--":
                in_line = True
                i += 2
            else:
                out.append(src[i])
                i += 1
    return "".join(out)


def check_lean_module(
    mod: str,
    require_in_all: bool,
    all_imports: set[str],
    queued: bool = False,
    lane: str = "",
) -> dict:
    rel = Path(*mod.split("."))
    lean_path = LEAN_REPO / "lean" / rel.with_suffix(".lean")
    olean_path = LEAN_REPO / ".lake/build/lib/lean" / rel.with_suffix(".olean")
    if not lean_path.exists():
        return {"module": mod, "lane": lane, "status": "FAIL_MISSING_SOURCE", "lean_path": str(lean_path)}

    raw = lean_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)
    bad_tokens = []
    for pat in (r"\bsorry\b", r"\badmit\b", r"\bnative_decide\b", r"\bunsafe\b", r"\bpartial\b", r"^\s*axiom\b"):
        if re.search(pat, code, flags=re.MULTILINE):
            bad_tokens.append(pat)

    head_lines = [l.strip() for l in code.splitlines()[:25]]
    is_module = "module" in head_lines
    has_olean = olean_path.exists()
    fresh = has_olean and (olean_path.stat().st_mtime >= lean_path.stat().st_mtime)
    in_all = mod in all_imports
    sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    if bad_tokens:
        status = "FAIL_FORBIDDEN_TOKEN"
    elif queued and (not has_olean or not fresh):
        status = "QUEUED_BUILD"
    elif not has_olean or not fresh:
        status = "FAIL_STALE_OR_MISSING_OLEAN"
    elif require_in_all and not in_all:
        status = "FAIL_MISSING_ALL_IMPORT"
    else:
        status = "PASS"

    return {
        "module": mod,
        "lane": lane,
        "status": status,
        "lines": len(raw.splitlines()),
        "is_module": is_module,
        "bad_tokens": bad_tokens,
        "olean_exists": has_olean,
        "olean_bytes": olean_path.stat().st_size if has_olean else 0,
        "olean_fresh": fresh,
        "in_All_lean": in_all,
        "sha256_prefix": sha256,
    }


def check_deduplication(all_duplicates: list[str]) -> dict:
    candidate_reports = []
    for entry in DEDUP_CANDIDATES:
        canon = entry["canonical_owner"]
        assert isinstance(canon, str)
        canon_path = (LEAN_REPO / canon) if canon.startswith("lean/") else (GE64_DIR / canon)
        overlaps_present = []
        for cand in entry["overlap_candidates"]:
            p = (LEAN_REPO / cand) if cand.startswith("lean/") else (GE64_DIR / cand)
            if p.exists():
                overlaps_present.append(cand)
        candidate_reports.append({
            "topic": entry["topic"],
            "canonical_owner": canon,
            "canonical_exists": canon_path.exists(),
            "active_overlaps_on_disk": overlaps_present,
            "note": entry["note"],
        })
    return {
        "all_lean_duplicates": all_duplicates,
        "all_lean_dup_count": len(all_duplicates),
        "worktree_overlap_candidates": candidate_reports,
    }


def check_julia_reports() -> list[dict]:
    specs = [
        ("audit_amp_gcm_3d", GE64_DIR / "runs/amp_gcm_3d_audit_report.txt", "ALL_AMP_GCM_AUDIT_CHECKS_PASSED"),
        ("ge64_quadrupole_gcm", GE64_DIR / "runs/ge64_quadrupole_gcm_report.txt", "GE64_QUADRUPOLE_GCM_COMPLETED"),
        ("dirac_walecka_chiral_fmd", GE64_DIR / "runs/dirac_walecka_chiral_fmd_report.txt", "ALL_DIRAC_WALECKA_CHIRAL_FMD_TESTS_PASSED"),
        ("dirac_walecka_rmf_rhb", GE64_DIR / "runs/dirac_walecka_rmf_rhb_report.txt", "ALL_DIRAC_WALECKA_RMF_RHB_CHECKS_PASSED"),
        ("fmd_sinkhorn", GE64_DIR / "runs/fmd_sinkhorn_report.txt", "ALL_FMD_SINKHORN_TESTS_PASSED"),
        ("gb10_moore_penrose_drazin", GE64_DIR / "runs/gb10_moore_penrose_drazin_report.txt", "ALL_GB10_MP_DRAZIN_CHECKS_PASSED"),
        ("amp_gcm_3d_gb10_whiten", GE64_DIR / "runs/amp_gcm_3d_gb10_whiten_report.txt", "ALL_AMP_GCM_GB10_WHITEN_CHECKS_PASSED"),
        ("dirac_walecka_axial_rhb", GE64_DIR / "runs/dirac_walecka_axial_rhb_report.txt", "ALL_DIRAC_WALECKA_AXIAL_RHB_CHECKS_PASSED"),
        ("amp_gcm_ca40_ge64_gb10", GE64_DIR / "runs/amp_gcm_ca40_ge64_gb10_report.txt", "ALL_CA40_GE64_AMP_GCM_GB10_CHECKS_PASSED"),
        ("krein_doubled_relativistic_rhb", GE64_DIR / "runs/krein_doubled_relativistic_rhb_report.txt", "ALL_KREIN_DOUBLED_RHB_CHECKS_PASSED"),
        ("osp_supergrassmannian_berezinian", GE64_DIR / "runs/osp_supergrassmannian_berezinian_report.txt", "ALL_OSP_SUPERGRASSMANNIAN_BEREZINIAN_CHECKS_PASSED"),
        ("dirac_walecka_tmr_separable_rhb", GE64_DIR / "runs/dirac_walecka_tmr_separable_rhb_report.txt", "ALL_DIRAC_WALECKA_TMR_SEPARABLE_RHB_CHECKS_PASSED"),
        ("soloviev_qpm_supergrassmannian", GE64_DIR / "runs/soloviev_qpm_supergrassmannian_report.txt", "ALL_SOLOVIEV_QPM_SUPERGRASSMANNIAN_CHECKS_PASSED"),
        ("ozaki_whiten_stress", GE64_DIR / "runs/ozaki_whiten_stress_report.txt", "ALL_OZAKI_WHITEN_STRESS_CHECKS_PASSED"),
        ("ca40_ge64_amp_gcm_ozaki_whiten", GE64_DIR / "runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt", "ALL_CA40_GE64_AMP_GCM_OZAKI_CROSSCHECKS_PASSED"),
        ("radial_rhb_pb208_separable", GE64_DIR / "runs/radial_rhb_pb208_separable_report.txt", "ALL_PB208_SEPARABLE_RHB_CHECKS_PASSED"),
        ("ca40_ge64_2n3n_amp_gcm", GE64_DIR / "runs/ca40_ge64_2n3n_amp_gcm_report.txt", "ALL_CA40_GE64_2N3N_AMP_GCM_CHECKS_PASSED"),
        ("dirac_walecka_cylindrical_tmr_rhb", GE64_DIR / "runs/dirac_walecka_cylindrical_tmr_rhb_report.txt", "ALL_CYLINDRICAL_TMR_NL3_RHB_CHECKS_PASSED"),
        ("triaxial_klein_plucker_tmr", GE64_DIR / "runs/triaxial_klein_plucker_tmr_report.txt", "ALL_TRIAXIAL_KLEIN_PLUCKER_TMR_GB10_PASSED"),
        ("radial_rhb_sn_chain_separable", GE64_DIR / "runs/radial_rhb_sn_chain_separable_report.txt", "ALL_SN_CHAIN_SEPARABLE_RHB_CHECKS_PASSED"),
        ("ca40_ge64_2n3n_triaxial_gcm", GE64_DIR / "runs/ca40_ge64_2n3n_triaxial_gcm_report.txt", "ALL_CA40_GE64_2N3N_TRIAXIAL_GCM_CHECKS_PASSED"),
        ("octupole_rhb_amp_qpm", GE64_DIR / "runs/octupole_rhb_amp_qpm_report.txt", "ALL_OCTUPOLE_RHB_AMP_QPM_CHECKS_PASSED"),
        ("dirac_walecka_triaxial_nl3_tmr", GE64_DIR / "runs/dirac_walecka_triaxial_nl3_tmr_report.txt", "ALL_TRIAXIAL_NL3_TMR_RHB_CHECKS_PASSED"),
        ("causal_poset_archetypes", GE64_DIR / "runs/causal_poset_archetypes_report.txt", "ALL_CAUSAL_POSET_ARCHETYPES_PASSED"),
        ("ge64_qgt_berry_rmt", GE64_DIR / "runs/ge64_qgt_berry_rmt_report.txt", "ALL_GE64_QGT_BERRY_RMT_CHECKS_PASSED"),
        ("ge64_qgt_berry_rmt_crossover", GE64_DIR / "runs/ge64_qgt_berry_rmt_crossover_report.txt", "ALL_GE64_QGT_BERRY_RMT_CHECKS_PASSED"),
        ("ge64_majorana_constellation", GE64_DIR / "runs/ge64_majorana_constellation_report.txt", "ALL_GE64_MAJORANA_CONSTELLATION_CHECKS_PASSED"),
        ("dirac_walecka_tetrahedral_td_nl3_tmr", GE64_DIR / "runs/dirac_walecka_tetrahedral_td_nl3_tmr_report.txt", "ALL_TETRAHEDRAL_TD_NL3_TMR_CHECKS_PASSED"),
        ("tetrahedral_td_double_group", GE64_DIR / "runs/tetrahedral_td_double_group_report.txt", "ALL_TETRAHEDRAL_TD_DOUBLE_GROUP_CHECKS_PASSED"),
        ("gdr_pdr_dicke_soloviev_qpm", GE64_DIR / "runs/gdr_pdr_dicke_soloviev_qpm_report.txt", "ALL_GDR_PDR_DICKE_QPM_CHECKS_PASSED"),
        ("dirac_walecka_gdr_pdr_drazin_qpm", GE64_DIR / "runs/dirac_walecka_gdr_pdr_drazin_qpm_report.txt", "ALL_DIRAC_WALECKA_GDR_PDR_DRAZIN_QPM_PASSED"),
        ("gdr_pdr_drazin_polarizability_open_qpm", GE64_DIR / "runs/gdr_pdr_drazin_polarizability_open_qpm_report.txt", "ALL_GDR_PDR_DRAZIN_OPEN_QPM_PASSED"),
        ("dirac_walecka_kms_thermal_hot_gdr", GE64_DIR / "runs/dirac_walecka_kms_thermal_hot_gdr_report.txt", "ALL_KMS_THERMAL_HOT_GDR_CHECKS_PASSED"),
        ("dirac_walecka_dual_fam_haydock_feast", GE64_DIR / "runs/dirac_walecka_dual_fam_haydock_feast_report.txt", "ALL_DUAL_FAM_HAYDOCK_FEAST_CHECKS_PASSED"),
        ("dirac_walecka_dikin_cayley_tdrhb", GE64_DIR / "runs/dirac_walecka_dikin_cayley_tdrhb_report.txt", "ALL_DIKIN_CAYLEY_TDRHB_CHECKS_PASSED"),
        ("drazin_fitting_lawvere_schulz", GE64_DIR / "runs/drazin_fitting_lawvere_schulz_report.txt", "ALL_DRAZIN_FITTING_LAWVERE_SCHULZ_CHECKS_PASSED"),
        ("ozaki_cantor_profinite_peirce", GE64_DIR / "runs/ozaki_cantor_profinite_peirce_report.txt", "ALL_OZAKI_CANTOR_PROFINITE_PEIRCE_CHECKS_PASSED"),
        ("cuntz_o2_clifford55_car_tower", GE64_DIR / "runs/cuntz_o2_clifford55_car_tower_report.txt", "ALL_CUNTZ_O2_CLIFFORD55_CAR_TOWER_CHECKS_PASSED"),
        ("dirac_walecka_fam_contour_haydock", GE64_DIR / "runs/dirac_walecka_fam_contour_haydock_report.txt", "ALL_FAM_CONTOUR_HAYDOCK_CHECKS_PASSED"),
        ("dirac_walecka_dikin_kms_hot_rhb", GE64_DIR / "runs/dirac_walecka_dikin_kms_hot_rhb_report.txt", "ALL_DIKIN_KMS_HOT_RHB_CHECKS_PASSED"),
        ("dirac_walecka_tetrahedral_td_majorana", GE64_DIR / "runs/dirac_walecka_tetrahedral_td_majorana_report.txt", "ALL_TETRAHEDRAL_TD_MAJORANA_CHECKS_PASSED"),
        ("dirac_walecka_dualfam_feast_tdrhb", GE64_DIR / "runs/dirac_walecka_dualfam_feast_tdrhb_report.txt", "ALL_DUALFAM_FEAST_HAYDOCK_TDRHB_PASSED"),
        ("tdrhb_so2m_majorana_dualqgt", GE64_DIR / "runs/tdrhb_so2m_majorana_dualqgt_report.txt", "ALL_TDRHB_SO2M_MAJORANA_DUALQGT_PASSED"),
        ("tdrhb_so2m_ozaki2", GE64_DIR / "runs/tdrhb_so2m_ozaki2_report.txt", "ALL_TDRHB_SO2M_OZAKI2_CHECKS_PASSED"),
        ("majorana_spin_coherent_su2", GE64_DIR / "runs/majorana_spin_coherent_su2_report.txt", "ALL_MAJORANA_SPIN_COHERENT_SU2_PASSED"),
        ("bruno_majorana_aharonov_bohm", GE64_DIR / "runs/bruno_majorana_aharonov_bohm_report.txt", "ALL_BRUNO_MAJORANA_AHARONOV_BOHM_CHECKS_PASSED"),
        ("killing_kostant_cayley_siegel", GE64_DIR / "runs/killing_kostant_cayley_siegel_report.txt", "ALL_KILLING_KOSTANT_CAYLEY_SIEGEL_PASSED"),
        ("krein_cantor_crt_shilov_stack", GE64_DIR / "runs/krein_cantor_crt_shilov_stack_report.txt", "ALL_KREIN_CANTOR_CRT_SHILOV_STACK_CHECKS_PASSED"),
        ("mermin_ho_qgt_hydrodynamics", GE64_DIR / "runs/mermin_ho_qgt_hydrodynamics_report.txt", "ALL_MERMIN_HO_QGT_HYDRODYNAMICS_CHECKS_PASSED"),
        ("mermin_ho_spinor_fluid_supergrassmannian", GE64_DIR / "runs/mermin_ho_spinor_fluid_supergrassmannian_report.txt", "ALL_MERMIN_HO_SPINOR_FLUID_SUPERGRASSMANNIAN_PASSED"),
        ("ge64_majorana_qgt_literature_benchmark", GE64_DIR / "runs/ge64_majorana_qgt_literature_benchmark_report.txt", "ALL_GE64_MAJORANA_QGT_LITERATURE_BENCHMARKS_PASSED"),
        ("self_concordant_parakahler_dikin_flow", GE64_DIR / "runs/self_concordant_parakahler_dikin_flow_report.txt", "ALL_SELF_CONCORDANT_PARAKAHLER_DIKIN_FLOW_PASSED"),
        ("self_concordant_parakahler_flow", GE64_DIR / "runs/self_concordant_parakahler_flow_report.txt", "ALL_SELF_CONCORDANT_PARAKAHLER_FLOW_CHECKS_PASSED"),
        ("dikin_pdhg_constrained_pes", GE64_DIR / "runs/dikin_pdhg_constrained_pes_report.txt", "ALL_DIKIN_PDHG_CONSTRAINED_PES_CHECKS_PASSED"),
        ("dirac_walecka_actinide_pu240_ra224", GE64_DIR / "runs/dirac_walecka_actinide_pu240_ra224_report.txt", "ALL_ACTINIDE_PU240_RA224_CHECKS_PASSED"),
        ("ge64_tdhf_majorana_stars_audit", GE64_DIR / "runs/ge64_tdhf_majorana_stars_audit_report.txt", "ALL_GE64_TDHF_MAJORANA_STARS_AUDIT_PASSED"),
        ("krein_boost_to_rotor_cayley", GE64_DIR / "runs/krein_boost_to_rotor_cayley_report.txt", "ALL_KREIN_BOOST_TO_ROTOR_CAYLEY_CHECKS_PASSED"),
        ("mermin_ho_qgt_berry_droplet", GE64_DIR / "runs/mermin_ho_qgt_berry_droplet_report.txt", "ALL_MERMIN_HO_QGT_BERRY_DROPLET_CHECKS_PASSED"),
        ("self_concordant_dikin_parakahler_flow", GE64_DIR / "runs/self_concordant_dikin_parakahler_flow_report.txt", "ALL_SELF_CONCORDANT_DIKIN_PARAKAHLER_FLOW_PASSED"),
        ("ge64_live_dikin_pdhg_pes", GE64_DIR / "runs/ge64_live_dikin_pdhg_pes_report.txt", "ALL_GE64_LIVE_DIKIN_PDHG_PES_CHECKS_PASSED"),
        ("ge64_gogny_cdft_majorana_qgt_benchmark", GE64_DIR / "runs/ge64_gogny_cdft_majorana_qgt_benchmark_report.txt", "ALL_GE64_GOGNY_CDFT_MAJORANA_QGT_BENCHMARK_PASSED"),
        ("agata_plunger_ge64_predictions", GE64_DIR / "runs/agata_plunger_ge64_predictions_report.txt", "ALL_AGATA_PLUNGER_GE64_PREDICTIONS_PASSED"),
        ("ge64_agata_proposal_observables", GE64_DIR / "runs/ge64_agata_proposal_observables_report.txt", "ALL_GE64_AGATA_PROPOSAL_OBSERVABLES_PASSED"),
        ("as66_odd_odd_cranked_axis_flip", GE64_DIR / "runs/as66_odd_odd_cranked_axis_flip_report.txt", "ALL_AS66_ODD_ODD_AXIS_FLIP_CHECKS_PASSED"),
        ("agata_cascade_ge64_zn64_ge66_as66", GE64_DIR / "runs/agata_cascade_ge64_zn64_ge66_as66_report.txt", "ALL_AGATA_CASCADE_TIER1_PASSED"),
        ("kr72_cascade_testbed", GE64_DIR / "runs/kr72_cascade_testbed_report.txt", "ALL_KR72_CASCADE_TESTBED_PASSED"),
        ("ge64_3minus_lifetime_e1m2_isospin", GE64_DIR / "runs/ge64_3minus_lifetime_e1m2_isospin_report.txt", "ALL_GE64_3MINUS_LIFETIME_E1M2_ISOSPIN_PASSED"),
        ("agata_cascade_master", GE64_DIR / "runs/agata_cascade_master_report.txt", "ALL_AGATA_CASCADE_MASTER_PASSED"),
        ("x925_ozaki_cpu_gpu", GE64_DIR / "runs/x925_ozaki_cpu_gpu_report.txt", "ALL_X925_OZAKI_CPU_GPU_CHECKS_PASSED"),
        ("agata_excitation_fom_scan", GE64_DIR / "runs/agata_excitation_fom_scan_report.txt", "ALL_AGATA_EXCITATION_FOM_SCAN_PASSED"),
        ("agata_stopping_euclides_leakage", GE64_DIR / "runs/agata_stopping_euclides_leakage_report.txt", "ALL_AGATA_STOPPING_EUCLIDES_LEAKAGE_PASSED"),
        ("agata_doppler_radon_sinkhorn", GE64_DIR / "runs/agata_doppler_radon_sinkhorn_report.txt", "ALL_AGATA_DOPPLER_RADON_SINKHORN_PASSED"),
        ("ge64_beam_energy_excitation_scan", GE64_DIR / "runs/ge64_beam_energy_excitation_scan_report.txt", "ALL_GE64_BEAM_ENERGY_EXCITATION_SCAN_PASSED"),
        ("agata_srim_dsam_euclides", GE64_DIR / "runs/agata_srim_dsam_euclides_report.txt", "ALL_AGATA_SRIM_DSAM_EUCLIDES_CHECKS_PASSED"),
        ("agata_srim_euclides_dsam", GE64_DIR / "runs/agata_srim_euclides_dsam_report.txt", "ALL_AGATA_SRIM_EUCLIDES_DSAM_PASSED"),
        ("hetero_dikin_tdhf", GE64_DIR / "runs/hetero_dikin_tdhf_report.txt", "ALL_HETERO_DIKIN_TDHF_CHECKS_PASSED"),
        ("ge64_gemini_exfn_105_145", GE64_DIR / "runs/ge64_gemini_exfn_105_145_report.txt", "ALL_GE64_GEMINI_EXFN_105_145_PASSED"),
        ("agata_doppler_sinkhorn_tomography", GE64_DIR / "runs/agata_doppler_sinkhorn_tomography_report.txt", "ALL_AGATA_DOPPLER_SINKHORN_TOMOGRAPHY_PASSED"),
        ("agata_4d_blaugrund_ddcm_tomography", GE64_DIR / "runs/agata_4d_blaugrund_ddcm_tomography_report.txt", "ALL_AGATA_4D_BLAUGRUND_DDCM_TOMOGRAPHY_PASSED"),
        ("agata_blaugrund_time_resolved_tomography", GE64_DIR / "runs/agata_blaugrund_time_resolved_tomography_report.txt", "ALL_AGATA_BLAUGRUND_TIME_RESOLVED_TOMOGRAPHY_PASSED"),
        ("agata_blaugrund_4d_tomography", GE64_DIR / "runs/agata_blaugrund_4d_tomography_report.txt", "ALL_AGATA_BLAUGRUND_4D_TOMOGRAPHY_PASSED"),
        ("mirror_isb_fam_drazin", GE64_DIR / "runs/mirror_isb_fam_drazin_report.txt", "ALL_MIRROR_ISB_FAM_DRAZIN_PASSED"),
        ("core_cluster_3x3_patch", GE64_DIR / "runs/core_cluster_3x3_patch_report.txt", "ALL_CORE_CLUSTER_3X3_PATCH_PASSED"),
        ("five_graded_bohr_mottelson", GE64_DIR / "runs/five_graded_bohr_mottelson_report.txt", "ALL_FIVE_GRADED_BOHR_MOTTELSON_CHECKS_PASSED"),
    ("five_graded_bm_transfer", GE64_DIR / "runs/five_graded_bm_transfer_report.txt", "ALL_FIVE_GRADED_BM_TRANSFER_CHECKS_PASSED"),
    ("feshbach_schur_bruhat_horizon", GE64_DIR / "runs/feshbach_schur_bruhat_horizon_report.txt", "ALL_FESHBACH_SCHUR_BRUHAT_CHECKS_PASSED"),
    ("andreev_klein_hawking_horizon", GE64_DIR / "runs/andreev_klein_hawking_horizon_report.txt", "ALL_HORIZON_SCATTERING_CHECKS_PASSED"),
        ("feshbach_tripotent_unified", GE64_DIR / "runs/feshbach_tripotent_unified_report.txt", "ALL_FESHBACH_TRIPOTENT_UNIFIED_CHECKS_PASSED"),
        ("ge76_double_beta_decay_gmt", GE64_DIR / "runs/ge76_double_beta_decay_gmt_report.txt", "ALL_GE76_DOUBLE_BETA_CHECKS_PASSED"),
        ("pr134_chiral_doublet", GE64_DIR / "runs/pr134_chiral_doublet_report.txt", "ALL_134PR_CHIRAL_DOUBLET_CHECKS_PASSED"),
        ("pr134_triaxial_3d_nl3_tmr", GE64_DIR / "runs/pr134_triaxial_3d_nl3_tmr_report.txt", "PR134_TRIAXIAL_3D_NL3_TMR_GB10_COMPLETED"),
        ("majorana_qgt_diagnostics", GE64_DIR / "runs/majorana_qgt_diagnostics_report.txt", "ALL_MAJORANA_QGT_DIAGNOSTICS_PASSED"),
        ("gb10_gcm_whitening_invsqrt", GE64_DIR / "runs/gb10_gcm_whitening_invsqrt_report.txt", "ALL_GB10_WHITENING_CHECKS_PASSED"),
        ("pr134_stage3_amp_gcm", GE64_DIR / "runs/pr134_stage3_amp_gcm_report.txt", "ALL_PR134_STAGE3_AMP_GCM_CHECKS_PASSED"),
        ("pr134_full_analysis", GE64_DIR / "runs/pr134_full_analysis_report.txt", "PR134_FULL_ANALYSIS_COMPLETED"),
        ("uehling_coulomb_isb", GE64_DIR / "runs/uehling_coulomb_isb_report.txt", "ALL_UEHLING_VACUUM_POLARIZATION_CHECKS_PASSED"),
        ("yang_mills_running_gap", GE64_DIR / "runs/yang_mills_running_gap_report.txt", "ALL_YANG_MILLS_RUNNING_GAP_CHECKS_PASSED"),
        ("colimit_gap_derivation", GE64_DIR / "runs/colimit_gap_derivation_report.txt", "ALL_COLIMIT_GAP_DERIVATION_CHECKS_PASSED"),
        ("modular_timescale_duality", GE64_DIR / "runs/modular_timescale_duality_report.txt", "ALL_MODULAR_TIMESCALE_DUALITY_CHECKS_PASSED"),
        ("punctured_celestial_peirce_holography", GE64_DIR / "runs/punctured_celestial_peirce_holography_report.txt", "ALL_PUNCTURED_CELESTIAL_PEIRCE_HOLOGRAPHY_CHECKS_PASSED"),
        ("cayley_imsrg_discrete_metriplectic", GE64_DIR / "runs/cayley_imsrg_discrete_metriplectic_report.txt", "ALL_CAYLEY_IMSRG_DISCRETE_METRIPLECTIC_NARAIN_PASSED"),
        ("twisted_narain_klein_bottle", GE64_DIR / "runs/twisted_narain_klein_bottle_report.txt", "ALL_TWISTED_NARAIN_KLEIN_BOTTLE_PASSED"),
        ("drissi_saidi_2023_osp_supermatter", GE64_DIR / "runs/drissi_saidi_2023_osp_supermatter_report.txt", "ALL_DRISSI_SAIDI_2023_OSP_SUPERMATTER_CHECKS_PASSED"),
    ]
    out = []
    for name, path, token in specs:
        if not path.exists():
            out.append({"name": name, "path": str(path), "status": "FAIL_MISSING", "runtime_s": None})
            continue
        txt = path.read_text(encoding="utf-8", errors="replace")
        passed = token in txt
        # Check whether the corresponding .jl driver is newer than the report
        script_cands = [
            p for base in (
                GE64_DIR,
                GE64_DIR / "scripts" / "demos",
                GE64_DIR / "scripts" / "experiments",
                GE64_DIR / "scripts" / "benchmarks",
            ) if base.exists()
            for p in base.glob("*.jl")
            if p.stem in (name, f"{name}_gb10", f"test_{name}") or p.stem.replace("_gb10", "") == name
        ]
        stale = False
        if script_cands:
            newest_script = max(script_cands, key=lambda p: p.stat().st_mtime)
            if path.stat().st_mtime < newest_script.stat().st_mtime:
                stale = True
        runtime_m = re.search(r"Runtime[^:]*:\s*([0-9.]+)\s*s|runtime:\s*([0-9.]+)\s*s", txt, re.IGNORECASE)
        rt = next((g for g in runtime_m.groups() if g is not None), None) if runtime_m else None
        status = "FAIL_STALE" if stale else ("PASS" if passed else "FAIL_TOKEN")
        out.append({
            "name": name,
            "path": str(path),
            "status": status,
            "stale": stale,
            "token": token,
            "runtime_s": float(rt) if rt else None,
        })
    return out


def check_docs_and_pdf() -> dict:
    tex = GE64_DIR / "paper/cpc_manuscript.tex"
    pdf = GE64_DIR / "paper/cpc_manuscript.pdf"
    log = GE64_DIR / "paper/cpc_manuscript.log"
    arch = GE64_DIR / "ARCHITECTURE_AND_BENCHMARKS.md"
    lean_doc = LEAN_REPO / "docs/GEOMETRIC_HYDRODYNAMICS.md"
    punctured_doc = LEAN_REPO / "docs/PUNCTURED_CELESTIAL_PEIRCE_HOLOGRAPHY.md"

    log_txt = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    warnings = [l for l in log_txt.splitlines() if re.search(r"Warning|Undefined|^\!", l)]
    pages_m = re.search(r"Output written on cpc_manuscript\.pdf \((\d+) pages, (\d+) bytes\)", log_txt)

    return {
        "cpc_pdf_exists": pdf.exists(),
        "cpc_pdf_pages": int(pages_m.group(1)) if pages_m else None,
        "cpc_pdf_bytes": int(pages_m.group(2)) if pages_m else (pdf.stat().st_size if pdf.exists() else 0),
        "cpc_log_warnings_count": len(warnings),
        "cpc_tex_has_arnold_anchor": tex.exists() and "viscous quantum Arnold fluid" in tex.read_text(encoding="utf-8"),
        "arch_has_section_1_1": arch.exists() and "## 1.1 Theoretical Architecture" in arch.read_text(encoding="utf-8"),
        "arch_has_section_11_f": arch.exists() and "gb10_moore_penrose_drazin_ozaki2.jl" in arch.read_text(encoding="utf-8"),
        "lean_doc_exists": lean_doc.exists(),
        "lean_doc_lines": len(lean_doc.read_text(encoding="utf-8").splitlines()) if lean_doc.exists() else 0,
        "punctured_doc_exists": punctured_doc.exists(),
        "punctured_doc_lines": len(punctured_doc.read_text(encoding="utf-8").splitlines()) if punctured_doc.exists() else 0,
    }


def main() -> int:
    all_path = LEAN_REPO / "lean/InfoGeometry/All.lean"
    all_lines = [l.strip() for l in all_path.read_text(encoding="utf-8").splitlines() if l.strip().startswith("import ")]
    imports_list = [l.split()[1] for l in all_lines]
    seen_imports: set[str] = set()
    all_duplicates: list[str] = []
    for imp in imports_list:
        if imp in seen_imports:
            all_duplicates.append(imp)
        seen_imports.add(imp)
    dup_count = len(all_duplicates)
    all_imports = seen_imports

    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LEAN_REPO, text=True).strip()

    lanes_manifest: dict[str, list[dict]] = {}
    committed_checks: list[dict] = []
    queued_checks: list[dict] = []

    for lane_name, entries in UNIFIED_LANES.items():
        lane_rows = []
        for mod, req_in_all, is_queued in entries:
            row = check_lean_module(mod, req_in_all, all_imports, queued=is_queued, lane=lane_name)
            lane_rows.append(row)
            if is_queued:
                queued_checks.append(row)
            else:
                committed_checks.append(row)
        lanes_manifest[lane_name] = lane_rows

    dedup_audit = check_deduplication(all_duplicates)
    julia_checks = check_julia_reports()
    docs_check = check_docs_and_pdf()

    hard_failures = (
        [c for c in committed_checks if c["status"] != "PASS"]
        + [c for c in queued_checks if c["status"] not in ("PASS", "QUEUED_BUILD")]
        + [j for j in julia_checks if j["status"] != "PASS"]
    )
    if (
        dup_count != 0
        or not docs_check["cpc_pdf_exists"]
        or docs_check["cpc_log_warnings_count"] != 0
        or not docs_check["punctured_doc_exists"]
    ):
        hard_failures.append({"gate": "all_or_pdf", "dup_count": dup_count, **docs_check})

    all_rows = committed_checks + queued_checks
    pass_count = sum(1 for r in all_rows if r["status"] == "PASS")
    queued_count = sum(1 for r in all_rows if r["status"] == "QUEUED_BUILD")
    julia_pass_count = sum(1 for j in julia_checks if j["status"] == "PASS")

    manifest = {
        "lean_head_sha": head_sha,
        "all_lean_import_count": len(imports_list),
        "all_lean_dup_count": dup_count,
        "lanes": lanes_manifest,
        "committed_lean_modules": committed_checks,
        "queued_lean_modules": queued_checks,
        "dedup_audit": dedup_audit,
        "julia_reports": julia_checks,
        "docs_and_pdf": docs_check,
        "overall_status": "PASS" if not hard_failures else "FAIL",
        "hard_failures": hard_failures,
    }

    out_path = GE64_DIR / "runs/epistemic_compile_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"LEAN_HEAD={head_sha} ALL_IMPORTS={len(imports_list)} DUP_COUNT={dup_count}")
    for lane_name, lane_rows in lanes_manifest.items():
        print(f"--- {lane_name} ---")
        for c in lane_rows:
            print(
                f"  [{c['status']:12s}] {c['module']} (lines={c.get('lines', 0)}, "
                f"olean={c.get('olean_bytes', 0)}B, fresh={c.get('olean_fresh', False)}, "
                f"in_All={c.get('in_All_lean', False)})"
            )
    print("--- Deduplication Audit ---")
    for d in dedup_audit["worktree_overlap_candidates"]:
        print(f"  {d['topic']}: owner={d['canonical_owner']} overlaps={d['active_overlaps_on_disk']}")
    print("--- Julia Hardware Reports ---")
    for j in julia_checks:
        rt_val = j.get("runtime_s")
        rt_str = f"{rt_val}s" if rt_val is not None else "n/a"
        print(f"  [{j['status']:12s}] julia:{j['name']} (runtime={rt_str})")
    print(
        f"  PDF: pages={docs_check['cpc_pdf_pages']} bytes={docs_check['cpc_pdf_bytes']} "
        f"warnings={docs_check['cpc_log_warnings_count']} arch_1_1={docs_check['arch_has_section_1_1']} "
        f"arch_11_f={docs_check['arch_has_section_11_f']} lean_doc={docs_check['lean_doc_exists']} ({docs_check['lean_doc_lines']} lines) "
        f"punctured_doc={docs_check['punctured_doc_exists']} ({docs_check['punctured_doc_lines']} lines)"
    )
    print(f"SUMMARY: LEAN_PASS={pass_count}/{len(all_rows)} QUEUED_BUILD={queued_count} JULIA_PASS={julia_pass_count}/{len(julia_checks)} DUP_COUNT={dup_count}")
    print(f"EPISTEMIC_COMPILE_STATUS={manifest['overall_status']} -> {out_path}")
    return 0 if not hard_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
