# SPDX-License-Identifier: Apache-2.0
#=
Thin compatibility alias module for Time-Odd Fields & Cranked/Blocked HFB (R2).
Canonical implementation lives in `src/v2/TimeOddBlockingPnRHB.jl`.
=#

module TimeOddBlocking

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

if _find_module_up(:TimeOddBlockingPnRHB) === nothing
    include(joinpath(@__DIR__, "..", "v2", "TimeOddBlockingPnRHB.jl"))
end

const _TOB = let m = _find_module_up(:TimeOddBlockingPnRHB)
    m !== nothing ? m : getfield(@__MODULE__, :TimeOddBlockingPnRHB)
end

const TimeOddFields = _TOB.TimeOddFields
const BlockingConfig = _TOB.BlockingConfig
const CrankedHFBContext = _TOB.CrankedHFBContext
const default_cranked_hfb_context = _TOB.default_cranked_hfb_context
const build_cranked_dirac_hamiltonian = _TOB.build_cranked_dirac_hamiltonian
const compute_time_odd_currents = _TOB.compute_time_odd_currents
const block_quasiparticle_nambu! = _TOB.block_quasiparticle_nambu!
const nambu_density = _TOB.nambu_density
const bogoliubov_number_parity = _TOB.bogoliubov_number_parity
const solve_self_consistent_cranked_blocked_hfb = _TOB.solve_self_consistent_cranked_blocked_hfb

export TimeOddFields,
       BlockingConfig,
       CrankedHFBContext,
       default_cranked_hfb_context,
       build_cranked_dirac_hamiltonian,
       compute_time_odd_currents,
       block_quasiparticle_nambu!,
       nambu_density,
       bogoliubov_number_parity,
       solve_self_consistent_cranked_blocked_hfb

end # module TimeOddBlocking
