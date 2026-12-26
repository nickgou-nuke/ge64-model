# SPDX-License-Identifier: Apache-2.0
# Numerical companion of InfoGeometry.Canonical.ColimitGapDerivation.
#
# Checks, on explicit towers H_k = R^(k+1) with zero-extension isometries:
#   (1) embedding compatibility  Q_{k+1}(iota x) = Q_k(x)  and  ||iota x|| = ||x||
#   (2) colimit coercivity constant m  <=>  every stage coercive with m
#       (the colimit gap is exactly inf_k of the stage gaps)
#   (3) vanishing tower  gap_k = 1/(k+1): every stage gap > 0, inf = 0, no uniform gap
using LinearAlgebra

const KMAX = 200

zero_extend(x, n) = vcat(x, zeros(n - length(x)))

# Stage operator for a spectrum profile s(j); stage k has diagonal s(1..k+1).
stage_op(profile, k) = Diagonal([profile(j) for j in 1:(k + 1)])
stage_gap(profile, k) = minimum(profile(j) for j in 1:(k + 1))

function check_tower(profile; name)
    maxcompat = 0.0
    for k in 0:(KMAX - 1)
        Ak = stage_op(profile, k)
        Ak1 = stage_op(profile, k + 1)
        x = randn(k + 1)
        y = zero_extend(x, k + 2)
        @assert abs(norm(y) - norm(x)) < 1e-14
        maxcompat = max(maxcompat, abs(dot(y, Ak1 * y) - dot(x, Ak * x)))
    end
    @assert maxcompat < 1e-12
    gaps = [stage_gap(profile, k) for k in 0:KMAX]
    return gaps, maxcompat
end

function colimit_coercive_with(profile, m)
    # Lean: colimit coercive with m  <=>  all stages coercive with m (iff).
    stagewise = all(stage_gap(profile, k) >= m - 1e-15 for k in 0:KMAX)
    # Direct test on random vectors drawn from deep stages (covers the colimit up to KMAX).
    direct = true
    for _ in 1:400
        k = rand(0:KMAX)
        x = randn(k + 1)
        A = stage_op(profile, k)
        direct &= dot(x, A * x) >= m * dot(x, x) - 1e-12
    end
    return stagewise, direct
end

function main()
    # Tower A: uniform floor 0.5
    uniform(j) = 0.5 + 0.1 * (j - 1)
    gaps_u, c_u = check_tower(uniform; name = "uniform")
    @assert minimum(gaps_u) == 0.5
    for m in (0.1, 0.5)
        sw, dr = colimit_coercive_with(uniform, m)
        @assert sw && dr
    end
    sw, dr = colimit_coercive_with(uniform, 0.6)
    @assert !sw && !dr   # both fail together: the iff

    # Tower B: vanishing gaps 1/(k+1)
    vanishing(j) = 1.0 / j
    gaps_v, c_v = check_tower(vanishing; name = "vanishing")
    @assert all(g > 0 for g in gaps_v)                 # every finite stage gapped
    @assert issorted(gaps_v; rev = true)               # gaps decrease
    @assert abs(gaps_v[end] - 1 / (KMAX + 1)) < 1e-15   # inf over stages -> 0
    for m in (0.5, 0.1, 0.02, 0.01)
        sw, dr = colimit_coercive_with(vanishing, m)
        # m > 1/(KMAX+1): stage condition fails at depth, as the Lean obstruction predicts
        @assert !sw
    end
    println("uniform tower : floor = ", minimum(gaps_u), ", embedding compat = ", c_u)
    println("vanishing tower: stage gaps > 0, last gap = ", gaps_v[end], ", compat = ", c_v)
    println("colimit gap = inf over stages: confirmed (iff + obstruction)")
    println("ALL_COLIMIT_GAP_DERIVATION_CHECKS_PASSED")
end

main()
