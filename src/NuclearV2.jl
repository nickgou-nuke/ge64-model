module NuclearV2

using LinearAlgebra
using Printf

# ---- canonical core numerics ----
include("Core/CoreNumerics.jl")

# ---- new algebraic kernels (extracted from test/smoke.jl) ----
include("Algebra/DualNumbers.jl")
include("Algebra/GarnerCRT.jl")
include("Algebra/GoldstoneThoulessValatin.jl")

# ---- optional Ozaki-II CRT bridge (CPU always; GPU when CUDA.jl loaded) ----
include("Ozaki2/Ozaki2.jl")
include("Algebra/OzakiIterativeDrazin.jl")
include("Algebra/Ozaki2SMMLA.jl")
include("Algebra/Ozaki2LowPrecision.jl")
include("Algebra/CantorBitwordLattice.jl")
include("Algebra/NarainBitwordLattice.jl")
include("Algebra/LeechGolayNarain.jl")
include("Algebra/OzakiIICRT_LeechNarain.jl")
include("Algebra/OzakiSolovievQPNM.jl")

# ---- Drissi–Saidi (2023) super-topological matter (additive topological layer) ----
include("SuperTopologicalMatter/SuperTopologicalMatter.jl")

# ---- existing stdlib-only nuclear/linear-algebra modules ----
include("v2/InfoGeometryV2.jl")
include("Collective/FiveDCHPipeline.jl")
include("Continuum/BerggrenGamow.jl")
include("Cranking/TimeOddBlocking.jl")
include("NambuPN/ProtonNeutronRHB0NuBB.jl")
include("Reactions/DWBAOpticalSolver.jl")
include("Transitions/EMTransitions.jl")
include("Reactions/Stopping.jl")
include("Reactions/SRIMTables.jl")
include("Reactions/DopplerTomography.jl")
include("ShellModel/ShellModel.jl")
include("NL3RHB/SphericalNL3RHB.jl")
include("NL3RHB/CylindricalNL3RHB.jl")
include("NL3RHB/TriaxialNL3RHB.jl")
include("AMPGCM/AMPGCM3D.jl")
include("DoubleBeta/DoubleBetaPNQRPA.jl")
include(joinpath(@__DIR__, "..", "scripts", "experiments", "andreev_klein_hawking_horizon_gb10.jl"))
include(joinpath(@__DIR__, "..", "MajoranaQGTDiagnostics.jl"))
include(joinpath(@__DIR__, "..", "MajoranaCelestialHolography.jl"))
include(joinpath(@__DIR__, "..", "solve_triaxial_prm_2p.jl"))
include(joinpath(@__DIR__, "..", "NuclearTDualityAudit.jl"))
include(joinpath(@__DIR__, "..", "AuditCorrectedArchetypes.jl"))

using .CoreNumerics
using .DualNumbers
using .GarnerCRT
using .Ozaki2
using .SuperTopologicalMatter
using .ShellModel
using .ShellModel: CayleyIMSRG2
using .EMTransitions
using .SphericalNL3RHB
using .CylindricalNL3RHB
using .TriaxialNL3RHB
using .AMPGCM3D
using .DoubleBetaPNQRPA
using .Stopping
using .SRIMTables
using .DopplerTomography
using .InfoGeometryV2
using .AndreevKleinHawkingHorizon
using .MajoranaQGTDiagnostics
using .MajoranaCelestialHolography
using .TriaxialPRM2P
using .NuclearTDualityAudit
using .AuditCorrectedArchetypes

# ---- Algebraic, Metriplectic, Hydrodynamic & Celestial Modules (topological leaf-first order) ----
# Intentionally NOT brought into NuclearV2 via `using` so colliding submodule exports
# (e.g. `critical_scale`, `turnover_scale`, `kelvin_simplex_prob`, `coupling_to_prob`,
# `nonparalyzable_rate`, `krein_adjoint`, `run_closed_loop_metriplectic`,
# `drazin_schur_newton_schulz`, `sylvester_clock_shift`, `sl3_cartan_split`, `frob_inner`,
# `so3_euler_arnold_rhs`, `so3_kinetic_energy`, `so3_casimir`, `so3_metriplectic_rhs`)
# do not create ambiguous bindings in NuclearV2.

# Leaves
include("Algebra/RealKreinCPT.jl")
include("Algebra/ClosedLoopMetriplectic.jl")
include("Algebra/SpinorBilinearInvariants.jl")
include("Algebra/PalevGreenSuperalgebra.jl")
include("Algebra/PalevGreenPreoscillator.jl")
include("Algebra/GunaydinPavlykQuasiconformalMinUR.jl")
include("Algebra/GunaydinSacliogluJordanTriple.jl")
include("Algebra/GunaydinVolinSU224UnitaryDual.jl")
include("Algebra/ArnoldSDiffNuclearDroplet.jl")
include("Algebra/NavierMadelungBohmClosure.jl")
include("Algebra/ConformalScaleAnomalyDropletRG.jl")
include("Algebra/SuperPoincareObservables.jl")

# Level 1 dependents
include("Algebra/DrazinCoreNilpotentSchur.jl")
include("Algebra/FierzPauliKofink.jl")
include("Algebra/QDeformedGreenGenerators.jl")
include("Metriplectic/ClosedLoopMetriplecticEngine.jl")
include("Algebra/NuclearCelestialAtlas.jl")

# Level 2 dependents
include("Algebra/IterativeProjectorSplit.jl")
include("Algebra/ArnoldSDiff.jl")
include("Metriplectic/TwinSheetCelestialEvolution.jl")

# Level 3 dependents
include("Algebra/CoupledCoreWhiteningAndSpinorEvolution.jl")
include("Hydrodynamics/MadelungBohmClosure.jl")
include("Hydrodynamics/ConformalScaleDropletRG.jl")
include("Algebra/SouriauLieGroupThermodynamics.jl")
include("Algebra/SouriauNuclearThermodynamics.jl")
include("Algebra/CoordinateFreeMetriplecticSouriau.jl")
include("Algebra/CovariantSouriauBakamjianThomas.jl")
include("Algebra/DrazinSchurQRPA.jl")
include("Algebra/OzakiSolovievMultiPhononQPM.jl")
include("Algebra/NuclearPhylogenyMatrix.jl")
include("Algebra/NuclearPhylogenyBridge.jl")

# Promoted R2 lanes
include("PromotedLanes.jl")

# Unified Cone, Dikin, ATDHF, Landauer, Yang-Mills Bootstrap & 4-Stroke Cycle (R4)
include("Algebra/UnifiedConeAndDikinBootstrap.jl")

# Drazin-Core-Cartan-Noether, Kahler-Gaussian-Parastatistics, Narain-Spacetime-Drazin & Weyl-Dikin-Anomaly-Clock
include("Algebra/DrazinCoreCartanNoether.jl")
include("Algebra/KahlerGaussianParastatistics.jl")
include("Algebra/NarainSpacetimeDrazin.jl")
include("Algebra/WeylDikinAnomalyClock.jl")

# Kleinian Erlangen Program from Operator Logarithm Generating Potential (Orders 0-3 & Drazin Boundary)
include("Algebra/ErlangenLogPotentialGeometry.jl")

# Operator Quasi-Modular Derivations, Rankin-Cohen Star Product, Hopf Algebra H1, & Lattice Sums
include("Algebra/OperatorQuasiModularDerivations.jl")

# Operator Modular Forms, Siegel Upper Half-Space, Curvature & Narain-Siegel Theta
include("Algebra/OperatorModularFormsGeometry.jl")

# G_{2(2)} Contact 5-Grading, Split-Octonion Norm Orbits & Harvey-Lawson Associative Sub-Planes
include("Algebra/G22HorizonStabilizer.jl")
include("Algebra/SplitOctonionWignerOrbits.jl")
include("Algebra/QuaternionicSubspaceOrbits.jl")
include("Algebra/SplitG22DerivationsCAS.jl")

# Twistor / Soldering & Two-Level G/H Nuclear Spacetime + HFB Grassmannian (no top-level `using`)
include("Algebra/TwistorPluckerSolderingChart.jl")
include("Algebra/TwistorCoadjointPalatiniSoldering.jl")
include("Algebra/TwistorConformalMajoranaTwinSpheres.jl")
include("Algebra/TwoLevelNuclearCCWZ.jl")
include("Algebra/TwoLevelSpacetimeHfbGrassmannian.jl")

# Corrected Emergent Spacetime: Hessian / Amari-Chentsov / Para-Kahler / Cartan & Parabolic Audit
include("Algebra/EmergentSpacetimeHessianCartanAudit.jl")

# Dual64 / value / epsilon live in DualNumbers (accessible as
# NuclearV2.DualNumbers.Dual64). They are intentionally NOT re-exported at the
# top level so that the original test/smoke.jl can define its own local
# `struct Dual64` without a name conflict when run under `using NuclearV2`.
export GB10_MODULI_15, GB10_MODULI_16,
       GarnerTable, precompute_garner_tables,
       garner_reconstruct, garner_reconstruct_u128,
       sym_mod
export Ozaki2CRT, Backend, CPUBackend, GPUBackend,
       crt_dgemm!, crt_dgemm_auto!, crt_dgemm_cpu!, ozaki2_gemm!,
       has_gb10_ozaki2, gpu_available,
       ozaki1_cantor_slice, doubled_real_embed, doubled_real_extract,
       ozaki2_complex_gemm!
export SuperTopologicalMatter
export DensityDependentRMF, TimeOddBlockingPnRHB, Collective5DCH,
       BerggrenGamowBasis, ReactionDWBACurrents, ExportAndCLI
export FiveDCHPipeline, BerggrenGamow, TimeOddBlocking,
       ProtonNeutronRHB0NuBB, DWBAOpticalSolver
export CoreNumerics
export ShellModel, CayleyIMSRG2, EMTransitions,
       SphericalNL3RHB, CylindricalNL3RHB, TriaxialNL3RHB,
       AMPGCM3D, DoubleBetaPNQRPA,
       Stopping, SRIMTables, DopplerTomography,
       AndreevKleinHawkingHorizon, MajoranaQGTDiagnostics, MajoranaCelestialHolography,
       TriaxialPRM2P, NuclearTDualityAudit, AuditCorrectedArchetypes
export NavierMadelungBohmClosure,
       ConformalScaleAnomalyDropletRG,
       MadelungBohmClosure,
       ConformalScaleDropletRG,
       SouriauLieGroupThermodynamics,
       SouriauNuclearThermodynamics,
       CoordinateFreeMetriplecticSouriau,
       CovariantSouriauBakamjianThomas,
       DrazinSchurQRPA,
       OzakiSolovievMultiPhononQPM
export ClosedLoopMetriplectic,
       ClosedLoopMetriplecticEngine,
       TwinSheetCelestialEvolution,
       DrazinCoreNilpotentSchur,
       GoldstoneThoulessValatin,
       OzakiIterativeDrazin,
       Ozaki2SMMLA,
       Ozaki2LowPrecision,
       CantorBitwordLattice,
       NarainBitwordLattice,
       LeechGolayNarain,
       OzakiIICRT_LeechNarain,
       OzakiSolovievQPNM,
       IterativeProjectorSplit,
       CoupledCoreWhiteningAndSpinorEvolution,
       RealKreinCPT,
       FierzPauliKofink,
       SpinorBilinearInvariants,
       ArnoldSDiff,
       ArnoldSDiffNuclearDroplet,
       GunaydinPavlykQuasiconformalMinUR,
       GunaydinSacliogluJordanTriple,
       GunaydinVolinSU224UnitaryDual,
       PalevGreenSuperalgebra,
       PalevGreenPreoscillator,
       QDeformedGreenGenerators,
       SuperPoincareObservables,
       NuclearCelestialAtlas,
       NuclearPhylogenyMatrix,
       NuclearPhylogenyBridge
export ParaKahlerDikinFlow,
       SuperGrassmannianKreinRHB,
       TwistedOrbitsFiveGradedConnection,
       CovariantMajoranaZornBdG,
       ChiralDropletLaxGrassmannianBridge,
       CovariantMajoranaZornRHB,
       CovariantDiracBdGZornBridge,
       ChiralBirefringentLaxBridge,
       OSpSuperGrassmannianBerezinian,
       KreinGrassmannClifford,
       OSpSuperTopologicalMatter,
       SpectralCantorSynthesis,
       NuclearTDualityArchetypes,
       CausalArchetypes,
       UnifiedConeAndDikinBootstrap,
       DrazinCoreCartanNoether,
       KahlerGaussianParastatistics,
       NarainSpacetimeDrazin,
       WeylDikinAnomalyClock,
       ErlangenLogPotentialGeometry,
       OperatorQuasiModularDerivations,
       OperatorModularFormsGeometry,
       G22HorizonStabilizer,
       SplitOctonionWignerOrbits,
       QuaternionicSubspaceOrbits,
       SplitG22DerivationsCAS,
       TwoLevelNuclearCCWZ,
       TwoLevelSpacetimeHfbGrassmannian,
       EmergentSpacetimeHessianCartanAudit

# Unified canonical domain aliases (consolidating src/ and src/v2/ trees)
const EDF = DensityDependentRMF
const Collective = Collective5DCH
const Continuum = BerggrenGamowBasis
const Cranking = TimeOddBlockingPnRHB
const Reactions = ReactionDWBACurrents
export EDF, Collective, Continuum, Cranking, Reactions

end # module NuclearV2
