# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 InfoGeometry Engine Contributors
# Umbrella module for the v2.0 chart-wide nuclear physics engine (R1-R6).

"""
    InfoGeometryV2

Stdlib-only umbrella module for the v2.0 chart-wide nuclear physics engine,
integrating and re-exporting:
- `DensityDependentRMF` (R1: DD-PC1 / DD-ME2, HvH rearrangement, NO2B 3N shifts)
- `TimeOddBlockingPnRHB` (R2: time-odd currents, odd-A blocking, 4N pn-Nambu T=0/T=1)
- `Collective5DCH` (R3: 5D collective Hamiltonian, Inglis-Belyaev inertias, B(E2))
- `BerggrenGamowBasis` (R4: complex-momentum Gamow poles, L+ contour, ECS c-product)
- `ReactionDWBACurrents` (R5: optical scattering, DWBA gradeP1/P2, chiral 2b 0nubb)
- `ExportAndCLI` (R6: declarative input.toml CLI, RIPL-3 & 80-col ENSDF export)
"""
module InfoGeometryV2

include(joinpath(@__DIR__, "DensityDependentRMF.jl"))
include(joinpath(@__DIR__, "TimeOddBlockingPnRHB.jl"))
include(joinpath(@__DIR__, "Collective5DCH.jl"))
include(joinpath(@__DIR__, "BerggrenGamowBasis.jl"))
include(joinpath(@__DIR__, "ReactionDWBACurrents.jl"))
include(joinpath(@__DIR__, "ExportAndCLI.jl"))

using .DensityDependentRMF
using .TimeOddBlockingPnRHB
using .Collective5DCH
using .BerggrenGamowBasis
using .ReactionDWBACurrents
using .ExportAndCLI

export DensityDependentRMF,
       TimeOddBlockingPnRHB,
       Collective5DCH,
       BerggrenGamowBasis,
       ReactionDWBACurrents,
       ExportAndCLI

for m in (
    DensityDependentRMF,
    TimeOddBlockingPnRHB,
    Collective5DCH,
    BerggrenGamowBasis,
    ReactionDWBACurrents,
    ExportAndCLI,
)
    mname = nameof(m)
    for sym in names(m; all=false, imported=false)
        sym == mname && continue
        @eval export $sym
    end
end

end # module InfoGeometryV2
