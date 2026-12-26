# SPDX-License-Identifier: Apache-2.0
#=
Thin compatibility alias module for Berggren / Gamow Complex-Momentum Continuum Basis (R4).
Canonical implementation lives in `src/v2/BerggrenGamowBasis.jl`.
=#

module BerggrenGamow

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

if _find_module_up(:BerggrenGamowBasis) === nothing
    include(joinpath(@__DIR__, "..", "v2", "BerggrenGamowBasis.jl"))
end

const _BGB = let m = _find_module_up(:BerggrenGamowBasis)
    m !== nothing ? m : getfield(@__MODULE__, :BerggrenGamowBasis)
end

const HBARC_MEV_FM = _BGB.HBARC_MEV_FM
const BerggrenContour = _BGB.MatrixBerggrenContour
const BerggrenState = _BGB.MatrixBerggrenState
const BerggrenBasis = _BGB.MatrixBerggrenBasis
const _composite_gl_radial = _BGB._composite_gl_radial
const build_berggren_contour = _BGB.build_berggren_contour
const solve_gamow_siegert_poles = _BGB.solve_gamow_siegert_poles
const build_berggren_basis_matrix = _BGB.build_berggren_basis_matrix
const berggren_completeness_matrix = _BGB.berggren_completeness_matrix
const ho_radial_basis = _BGB.ho_radial_basis
const compute_rms_radius = _BGB.compute_rms_radius
const woods_saxon_potential = _BGB.woods_saxon_potential
const gauss_legendre = _BGB.gauss_legendre
const riccati_bessel_j = _BGB.riccati_bessel_j
const hankel_h1_log_deriv = _BGB.hankel_h1_log_deriv

export BerggrenContour,
       BerggrenState,
       BerggrenBasis,
       build_berggren_contour,
       solve_gamow_siegert_poles,
       build_berggren_basis_matrix,
       berggren_completeness_matrix,
       ho_radial_basis,
       compute_rms_radius,
       woods_saxon_potential,
       gauss_legendre,
       riccati_bessel_j,
       hankel_h1_log_deriv

end # module BerggrenGamow
