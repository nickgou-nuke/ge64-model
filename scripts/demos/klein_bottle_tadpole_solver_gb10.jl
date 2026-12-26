#!/usr/bin/env julia
module KleinBottleTadpoleSolver

using LinearAlgebra
using Printf

export klein_bottle_amplitude,
       tadpole_cancellation_residual,
       solve_orientifold_gauge_rank

"""
    klein_bottle_amplitude(L_vecs, R_vecs, δL, δR, t; tol=1e-12)

Computes the Klein bottle (crosscap) lattice trace Tr(Ω_glide * exp(-2π t (L² + R²)))
at imaginary modulus τ = 2it over glide-symmetric states.
"""
function klein_bottle_amplitude(L_vecs::Matrix{Float64},
                                R_vecs::Matrix{Float64},
                                δL::Vector{Float64},
                                δR::Vector{Float64},
                                t::Float64;
                                tol::Float64 = 1e-12)::Float64
    K_sum = 0.0
    for k in 1:size(L_vecs, 2)
        L = @view L_vecs[:, k]
        R = @view R_vecs[:, k]
        if norm(R .- 0.5 .* δR) < tol
            Ls = L .+ δL
            mass_sq = dot(Ls, Ls) + dot(R, R)
            phase = cos(2π * dot(L, δL))
            K_sum += phase * exp(-2π * t * mass_sq)
        end
    end
    return K_sum
end

"""
    tadpole_cancellation_residual(N_chan::Int; d_perp::Int=0, sign_O::Int=1)

Evaluates the massless UV tadpole sum K + M + A for an orientifold / Klein-bottle
compactification on T^{d_perp}:
  K_tad = 2^(10 - d_perp)   (Klein bottle crosscap-crosscap overlap)
  M_tad = -2 * sign_O * 2^(5 - d_perp/2) * N_chan   (Möbius strip crosscap-D-brane)
  A_tad = N_chan^2          (Cylinder / Annulus D-brane-D-brane)
"""
function tadpole_cancellation_residual(N_chan::Int; d_perp::Int=0, sign_O::Int=1)::Float64
    K_tad = 2.0^(10 - d_perp)
    M_tad = -2.0 * sign_O * (2.0^(5 - 0.5 * d_perp)) * N_chan
    A_tad = Float64(N_chan)^2
    return K_tad + M_tad + A_tad
end

"""
    solve_orientifold_gauge_rank(; d_perp_list=[0, 2, 4], sign_O=1)

Scans integer Chan-Paton multiplicities N_chan and identifies exact tadpole-free
gauge groups (SO(N) for sign_O = +1, USp(N) for sign_O = -1), plus Z2-twisted
Wilson-line splittings SO(N/2) × SO(N/2) for δ² = 2.
"""
function solve_orientifold_gauge_rank(; d_perp_list::Vector{Int}=[0, 2, 4], sign_O::Int=1)
    println("==========================================================================")
    println(" Klein Bottle + Möbius + Annulus Tadpole Cancellation (K + M + A = 0)")
    println("==========================================================================")
    @printf(" %-8s | %-10s | %-18s | %-22s\n",
            "d_perp", "N_chan", "Untwisted Group", "Z2-Twisted (δ²=2)")
    println("--------------------------------------------------------------------------")

    solutions = []
    for d in d_perp_list
        for N in 1:64
            res = tadpole_cancellation_residual(N; d_perp=d, sign_O=sign_O)
            if abs(res) < 1e-10
                grp_untwisted = sign_O == 1 ? "SO($N)" : "USp($N)"
                half_N = div(N, 2)
                grp_twisted = sign_O == 1 ? "SO($half_N) × SO($half_N)" : "USp($half_N) × USp($half_N)"
                @printf(" %-8d | %-10d | %-18s | %-22s\n", d, N, grp_untwisted, grp_twisted)
                push!(solutions, (; d_perp=d, N_chan=N, grp_untwisted, grp_twisted))
            end
        end
    end
    println("--------------------------------------------------------------------------")
    return solutions
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using .KleinBottleTadpoleSolver
    sols = solve_orientifold_gauge_rank()
    @assert length(sols) == 3
    @assert sols[1].N_chan == 32 && sols[2].N_chan == 16 && sols[3].N_chan == 8
    println("ALL_KLEIN_BOTTLE_TADPOLE_SOLVER_CHECKS_PASSED")
end
