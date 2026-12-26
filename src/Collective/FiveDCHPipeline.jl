# SPDX-License-Identifier: Apache-2.0
#=
Thin compatibility alias module for the 5D Collective Hamiltonian Pipeline (R3).
Canonical implementation lives in `src/v2/Collective5DCH.jl`.
=#

module FiveDCHPipeline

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

if _find_module_up(:Collective5DCH) === nothing
    include(joinpath(@__DIR__, "..", "v2", "Collective5DCH.jl"))
end

const _C5D = let m = _find_module_up(:Collective5DCH)
    m !== nothing ? m : getfield(@__MODULE__, :Collective5DCH)
end

const QuadrupoleMesh2D = _C5D.QuadrupoleMesh2D
const FiveDCHGridPoint = _C5D.FiveDCHGridPoint
const FiveDCHSolution = _C5D.FiveDCHSolution
const DualFreq = _C5D.DualFreq
const default_5dch_hamiltonian_context = _C5D.default_5dch_hamiltonian_context
const dikin_schur_pes_point = _C5D.dikin_schur_pes_point
const dual_fam_mass_and_inertia = _C5D.dual_fam_mass_and_inertia
const solve_5dch_bohr_hamiltonian = _C5D.solve_5dch_bohr_hamiltonian

export QuadrupoleMesh2D,
       FiveDCHGridPoint,
       FiveDCHSolution,
       DualFreq,
       default_5dch_hamiltonian_context,
       dikin_schur_pes_point,
       dual_fam_mass_and_inertia,
       solve_5dch_bohr_hamiltonian

end # module FiveDCHPipeline
