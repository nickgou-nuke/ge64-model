# SPDX-License-Identifier: Apache-2.0
# Flat include aggregator for M2 promoted R2 lanes.
# Not a nested module: all 8 promoted modules live directly under NuclearV2.
# OSpSuperTopologicalMatter is loaded BEFORE KreinGrassmannClifford so
# KreinGrassmannClifford resolves the single canonical sibling instance.

include("Metriplectic/ParaKahlerDikinFlow.jl")
include("SuperGrassmannian/SuperGrassmannianKreinRHB.jl")
include("SuperGrassmannian/TwistedOrbitsFiveGradedConnection.jl")
include("SuperGrassmannian/CovariantMajoranaZornBdG.jl")
include("SuperGrassmannian/ChiralDropletLaxGrassmannianBridge.jl")
include("SuperGrassmannian/CovariantMajoranaZornRHB.jl")
include("SuperGrassmannian/CovariantDiracBdGZornBridge.jl")
include("SuperGrassmannian/ChiralBirefringentLaxBridge.jl")
include("SuperGrassmannian/OSpSuperGrassmannianBerezinian.jl")
include("Archetypes/OSpSuperTopologicalMatter.jl")
include("Archetypes/KreinGrassmannClifford.jl")
include("Archetypes/SpectralCantorSynthesis.jl")
include("Archetypes/NuclearTDualityArchetypes.jl")
include("Archetypes/CausalArchetypes.jl")
