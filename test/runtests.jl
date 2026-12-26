using Test
using LinearAlgebra
using NuclearV2

# Include each standalone test file in its own module so top-level constants
# (e.g. `const ROOT_DIR`, `const V2_DIR`, `const DDRMF`) cannot collide across
# suites, while still aggregating into this @testset / Pkg.test run.
function include_suite(file::String)
    m = Module(Symbol(basename(file)))
    Core.eval(m, :(using Test, LinearAlgebra, NuclearV2, Base))
    Core.eval(m, :(include(x) = Base.include($m, x)))
    Base.include(m, file)
end

function _count_test_results(ts::Test.AbstractTestSet)
    pass = hasproperty(ts, :n_passed) ? Int(ts.n_passed) : 0
    fail = 0
    err = 0
    broken = 0
    skipped = 0
    for r in ts.results
        if r isa Test.Pass
            pass += 1
        elseif r isa Test.Fail
            fail += 1
        elseif r isa Test.Error
            err += 1
        elseif r isa Test.Broken
            if hasproperty(r, :test_type) && r.test_type === :skipped
                skipped += 1
            else
                broken += 1
            end
        elseif r isa Test.AbstractTestSet
            sub = _count_test_results(r)
            pass += sub.pass
            fail += sub.fail
            err += sub.err
            broken += sub.broken
            skipped += sub.skipped
        end
    end
    return (; pass, fail, err, broken, skipped)
end

const TEST_GROUP = lowercase(get(ENV, "GROUP", any(==("unit"), ARGS) ? "unit" : "full"))

const _PKG_TEST_TS = @testset "NuclearV2 package tests (GROUP=$(TEST_GROUP))" begin
    # Fast unit tier (< 20s; always runs in both GROUP=unit and GROUP=full)
    include("unit/algebra_tests.jl")
    include("unit/ozaki_tests.jl")
    include_suite("unit/ozaki2_smmla_tests.jl")
    include_suite("unit/ozaki2_lowprec_tests.jl")
    include_suite("unit/bitword_lattice_tests.jl")
    include_suite("unit/bridges_abc_synthesis_tests.jl")
    include_suite("unit/ozaki_soloviev_qpnm_tests.jl")
    include_suite("unit/ozaki_soloviev_multiphonon_qpm_tests.jl")
    include("unit/super_topological_matter_tests.jl")
    include("unit/promoted_modules_tests.jl")
    include("unit/q_deformed_green_generators_tests.jl")
    include("unit/navier_madelung_bohm_closure_tests.jl")
    include("unit/conformal_scale_anomaly_droplet_rg_tests.jl")
    include("unit/spinor_bilinear_invariants_tests.jl")
    include("unit/fierz_pauli_kofink_tests.jl")
    include("unit/madelung_bohm_conformal_rg_tests.jl")
    include("unit/test_madelung_bohm_conformal_rg.jl")
    include("unit/super_poincare_observables_tests.jl")
    include_suite("unit/souriau_lie_group_thermodynamics_tests.jl")
    include_suite("unit/souriau_nuclear_thermodynamics_tests.jl")
    include_suite("unit/coordinate_free_metriplectic_souriau_tests.jl")
    include_suite("unit/covariant_souriau_bakamjian_thomas_tests.jl")
    include_suite("unit/nuclear_celestial_atlas_tests.jl")
    include_suite("unit/nuclear_phylogeny_matrix_tests.jl")
    include_suite("unit/nuclear_phylogeny_bridge_tests.jl")
    include_suite("unit/palev_green_superalgebra_tests.jl")
    include_suite("unit/palev_green_preoscillator_tests.jl")
    include_suite("unit/gunaydin_pavlyk_quasiconformal_tests.jl")
    include_suite("unit/gunaydin_saclioglu_tests.jl")
    include_suite("unit/gunaydin_volin_unitary_dual_tests.jl")
    include_suite("unit/arnold_sdiff_tests.jl")
    include_suite("unit/arnold_sdiff_nuclear_droplet_tests.jl")
    include_suite("unit/closed_loop_metriplectic_engine_tests.jl")
    include_suite("unit/closed_loop_metriplectic_tests.jl")
    include_suite("unit/coupled_core_whitening_tests.jl")
    include_suite("unit/cpt_antipodal_duality_tests.jl")
    include_suite("unit/drazin_core_nilpotent_tests.jl")
    include_suite("unit/drazin_vs_mp_time_evolution_test.jl")
    include_suite("unit/goldstone_thouless_valatin_tests.jl")
    include_suite("unit/ozaki_iterative_drazin_tests.jl")
    include_suite("unit/drazin_schur_qrpa_tests.jl")
    include_suite("unit/iterative_projector_split_tests.jl")
    include_suite("unit/real_krein_cpt_tests.jl")
    include_suite("unit/srim_tomography_tests.jl")
    include_suite("unit/twin_sheet_celestial_evolution_tests.jl")
    include_suite("unit/r2_promoted_lanes_tests.jl")
    include_suite("unit/r3_eigen_free_audit_tests.jl")
    include_suite("unit/mixed_hessian_pauli_weil_tests.jl")
    include_suite("unit/unified_cone_dikin_ym_atdhf_tests.jl")
    include_suite("unit/math_archetypes_tests.jl")
    include_suite("unit/drazin_cartan_kahler_parastatistics_tests.jl")
    include_suite("unit/narain_spacetime_weyl_dikin_tests.jl")
    include_suite("unit/erlangen_log_potential_geometry_tests.jl")
    include_suite("unit/operator_modular_forms_simulation_tests.jl")
    include_suite("unit/operator_modular_forms_tests.jl")
    include_suite("unit/operator_quasi_modular_derivations_tests.jl")
    include_suite("unit/g22_wigner_orbits_tests.jl")
    include_suite("unit/split_g22_derivations_cas_tests.jl")
    include_suite("unit/twistor_coadjoint_palatini_soldering_tests.jl")

    if TEST_GROUP != "unit"
        include_suite(joinpath(@__DIR__, "integration", "souriau_rhb_catalogue_integration_tests.jl"))
        include_suite(joinpath(@__DIR__, "integration", "coordinate_free_metriplectic_souriau_integration_tests.jl"))
        include_suite(joinpath(@__DIR__, "integration", "rhb_qrpa_goldstone_drazin_tests.jl"))
        include_suite(joinpath(@__DIR__, "integration", "rhb_qrpa_drazin_challenger_tests.jl"))
        @testset "R5 & R6 Physics Suites via NuclearV2" begin
            include_suite(joinpath(@__DIR__, "..", "tests", "test_r5_dwba_optical.jl"))
            include_suite(joinpath(@__DIR__, "..", "tests", "test_r6_pn_rhb_0nubb.jl"))
        end

        @testset "R1-R4, Audit Archetypes & v2 Acceptance / Gate-2 Probes" begin
            @test AuditCorrectedArchetypes.run_all_checks(; verbose=false) === true
            include_suite(joinpath(@__DIR__, "..", "tests", "test_r1_edf_3n.jl"))
            include_suite(joinpath(@__DIR__, "..", "tests", "test_r2_timeodd_blocking.jl"))
            include_suite(joinpath(@__DIR__, "..", "tests", "test_r3_5dch_pipeline.jl"))
            include_suite(joinpath(@__DIR__, "..", "tests", "test_r4_berggren_gamow.jl"))
            include_suite(joinpath(@__DIR__, "..", "tests", "test_v2_nuclear_engine.jl"))
            include_suite(joinpath(@__DIR__, "..", "tests", "test_v2_challenger_probes.jl"))
            include_suite(joinpath(@__DIR__, "..", "tests", "test_audit_corrected_archetypes.jl"))
        end
    end
end

const _PKG_TEST_COUNTS = _count_test_results(_PKG_TEST_TS)
println("NuclearV2 CPU Pkg.test counts: ", _PKG_TEST_COUNTS)
if _PKG_TEST_COUNTS.pass == 0 ||
   _PKG_TEST_COUNTS.fail > 0 ||
   _PKG_TEST_COUNTS.err > 0 ||
   _PKG_TEST_COUNTS.broken > 0 ||
   _PKG_TEST_COUNTS.skipped > 0
    error("Strict CPU test gate failed (require zero fail/error/broken/skipped): $(_PKG_TEST_COUNTS)")
end
