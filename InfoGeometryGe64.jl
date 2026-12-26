"""
    InfoGeometryGe64

Self-contained Track 1 computational bundle for the CPC submission
("Formally Verified Ozaki-II CRT Tensor-Core Emulation and Spectral Peirce
Metriplectic Dynamics for Nuclear Many-Body Structure").

Wraps the core Track 1 nuclear-structure and operator-algebra modules without
modifying or interfering with any standalone driver scripts.
"""
module InfoGeometryGe64

using LinearAlgebra
using Printf
using Serialization
using Dates

include(joinpath(@__DIR__, "unified_nuclear_framework.jl"))
include(joinpath(@__DIR__, "AuditCorrectedArchetypes.jl"))
using .AuditCorrectedArchetypes

# Guarantee Ozaki2CRT is safely exposed inside InfoGeometryGe64 even when CUDA
# is absent or unavailable on the host.
module _FallbackOzaki2CRT
const LIB_OZAKI2 = joinpath(@__DIR__, "libozaki2_crt.so")
function crt_dgemm!(args...; kwargs...)
    error("Ozaki2CRT GPU backend is unavailable (CUDA not loaded or functional).")
end
function crt_dgemm_auto!(args...; kwargs...)
    error("Ozaki2CRT GPU backend is unavailable (CUDA not loaded or functional).")
end
export crt_dgemm!, crt_dgemm_auto!
end

if !@isdefined(Ozaki2CRT)
    @eval const Ozaki2CRT = _FallbackOzaki2CRT
end

"""
    verify_bundle() -> Bool

Verifies that required Track 1 `.snt` Hamiltonian inputs exist, executes the
full-HO quadrupole and SU(2) self-tests (`run_self_tests()`), and validates
the N=44 Krein split-quaternion frame (`build_krein_frame(44, 0)`) and
Gr(2,4) Plucker-Klein quadric incidence checks (`plucker_klein_check`).
Returns `true` if all checks pass.
"""
function verify_bundle()::Bool
    snt56 = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    snt40 = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")
    isfile(snt56) || error("Missing required SNT input: $snt56")
    isfile(snt40) || error("Missing required SNT input: $snt40")

    run_self_tests()

    frame = build_krein_frame(44, 0)
    @assert frame.N == 44 "Unexpected Krein frame dimension: $(frame.N)"

    X = ComplexF64[0.35 + 0.12im -0.21 + 0.07im;
                   0.19 - 0.05im  0.62 - 0.14im]
    Y = ComplexF64[-0.18 + 0.22im  0.41 - 0.09im;
                    0.08 + 0.16im -0.44 + 0.11im]
    pk = plucker_klein_check(X, Y)
    @assert pk.quadric_X_err < 1e-13 "Plucker-Klein quadric_X_err too large: $(pk.quadric_X_err)"
    @assert pk.quadric_Y_err < 1e-13 "Plucker-Klein quadric_Y_err too large: $(pk.quadric_Y_err)"
    @assert pk.incidence_err < 1e-13 "Plucker-Klein incidence_err too large: $(pk.incidence_err)"

    PhiX = to_doubled_real(X)
    @assert norm(from_doubled_real(PhiX) .- X) < 1e-14 "Doubled-real round-trip mismatch"
    @assert norm(krein_real_gemm(PhiX, PhiX; thresh=512) .- (PhiX * PhiX)) < 1e-14 "krein_real_gemm CPU fallback mismatch"

    @printf("  [PASS] InfoGeometryGe64.verify_bundle(): SNTs, Full-HO self-tests, Krein(44,0), and Plucker-Klein checks passed (Q_K=%.2e, B_K=%.2e).\n",
            max(pk.quadric_X_err, pk.quadric_Y_err), pk.incidence_err)
    return true
end

"""
    verify_audit_archetypes(; verbose::Bool=true) -> Bool

Executes all Area 1, Area 2, and Area 3 counterexample and corrected positive
theorem checks from `AuditCorrectedArchetypes.run_all_checks(; verbose=verbose)`.
Returns `true` if all checks pass.
"""
function verify_audit_archetypes(; verbose::Bool=true)::Bool
    return AuditCorrectedArchetypes.run_all_checks(; verbose=verbose)
end

# SNT / model space
export SntOrbit, MOrbital, load_snt_mscheme, SpaceContext, build_space_context

# HFB Grassmannian
export pack_R, build_Jx_matrix, eval_hfb, solve_hfb_grassmann, run_cranking_sweep

# Full-HO Quadrupole
export ho_r2_radial, build_J_operators, build_full_quadrupole_tensors,
       quadrupole_tensor_invariants, run_self_tests

# Peirce & Onishi PNP
export NuclearPeirceSystem, build_nuclear_peirce_system, peirce_block_norms,
       extract_bogoliubov_UV, peirce_pnp_energy, fast_pnp_sum_rules

# Kato Bruhat & Chiral PA
export occupied_nambu_basis, kato_projection_pair, realified_chiral_conjugate_pair,
       chiral_twin_kato_pa, test_chiral_pa_single_rotation_covariance

# Krein & Plucker-Klein
export KreinSplitQuaternionFrame, build_krein_frame, to_doubled_real,
       from_doubled_real, krein_real_gemm, plucker_klein_check, verify_krein_and_plucker

# Drivers, GPU bridge & Verification
export Ozaki2CRT, load_or_solve_state, run_unified_framework, verify_bundle,
       AuditCorrectedArchetypes, verify_audit_archetypes

end # module InfoGeometryGe64
