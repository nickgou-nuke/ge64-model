# SPDX-License-Identifier: Apache-2.0
#=
Thin compatibility alias module for the DWBA / Optical-Model Reaction Solver (R5).
Canonical implementation lives in `src/v2/ReactionDWBACurrents.jl`.
=#

module DWBAOpticalSolver

function _find_module_up(sym::Symbol)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        if isdefined(pm, sym)
            return getfield(pm, sym)
        end
        if isdefined(pm, :InfoGeometryV2)
            ig = getfield(pm, :InfoGeometryV2)
            isdefined(ig, sym) && return getfield(ig, sym)
        end
        if isdefined(pm, :NuclearV2)
            nv = getfield(pm, :NuclearV2)
            isdefined(nv, sym) && return getfield(nv, sym)
        end
        pm === cur && return nothing
        cur = pm
    end
end

if _find_module_up(:ReactionDWBACurrents) === nothing
    include(joinpath(@__DIR__, "..", "v2", "ReactionDWBACurrents.jl"))
end

const _RDC = let m = _find_module_up(:ReactionDWBACurrents)
    m !== nothing ? m : getfield(@__MODULE__, :ReactionDWBACurrents)
end

const ALPHA_EM = _RDC.ALPHA_EM
const OpticalPotentialParams = _RDC.OpticalPotentialParams
const ReactionChannel = _RDC.ReactionChannel
const DWBResult = _RDC.DWBResult
const MatrixTripotentFrame = _RDC.MatrixTripotentFrame
const make_tripotent_frame = _RDC.make_tripotent_frame
const gradeP2 = _RDC.gradeP2
const gradeP1 = _RDC.gradeP1
const grade0 = _RDC.grade0
const gradeM1 = _RDC.gradeM1
const gradeM2 = _RDC.gradeM2
const koning_delaroche_omp = _RDC.koning_delaroche_omp
const daehnick_deuteron_omp = _RDC.daehnick_deuteron_omp
const gdp08_mass3_omp = _RDC.gdp08_mass3_omp
const coulomb_FG = _RDC.coulomb_FG
const coulomb_phase_shift = _RDC.coulomb_phase_shift
const solve_optical_scattering = _RDC.solve_optical_scattering
const transfer_amplitude_from_tripotent = _RDC.transfer_amplitude_from_tripotent
const solve_bound_radial_state = _RDC.solve_bound_radial_state
const build_2n_coherent_form_factor = _RDC.build_2n_coherent_form_factor
const compute_dwba_differential_cross_section = _RDC.compute_dwba_differential_cross_section
const pwba_analytic_cross_section = _RDC.pwba_analytic_cross_section
const clebsch_gordan = _RDC.clebsch_gordan

export ALPHA_EM,
       OpticalPotentialParams,
       ReactionChannel,
       DWBResult,
       MatrixTripotentFrame,
       make_tripotent_frame,
       gradeP2,
       gradeP1,
       grade0,
       gradeM1,
       gradeM2,
       koning_delaroche_omp,
       daehnick_deuteron_omp,
       gdp08_mass3_omp,
       coulomb_FG,
       coulomb_phase_shift,
       solve_optical_scattering,
       transfer_amplitude_from_tripotent,
       solve_bound_radial_state,
       build_2n_coherent_form_factor,
       compute_dwba_differential_cross_section,
       pwba_analytic_cross_section,
       clebsch_gordan

end # module DWBAOpticalSolver
