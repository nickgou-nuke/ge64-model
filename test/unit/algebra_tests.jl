# SPDX-License-Identifier: Apache-2.0
# Unit tests for the Dual64 nilpotent-dual-number AD primitive and Garner CRT.
# Extracted from test/smoke.jl check 1 (Dual64 NL3 rearrangement) and
# ozaki2_julia_bridge.jl (Garner CRT tables).
#
# Dual64/value/epsilon are NOT imported into Main because test/smoke.jl
# (included later by runtests.jl) defines its own local `struct Dual64`;
# importing them here would cause "cannot assign a value to imported variable".
# We access them qualified via NuclearV2.DualNumbers instead.
using Test
using NuclearV2
using Random
using LinearAlgebra

const DN = NuclearV2.DualNumbers

@testset "Dual64 nilpotent dual numbers (eps^2 = 0)" begin
    @testset "constructors and accessors" begin
        d = DN.Dual64(3.0, 2.0)
        @test DN.value(d) == 3.0
        @test DN.epsilon(d) == 2.0
        @test DN.zero(DN.Dual64) == DN.Dual64(0.0, 0.0)
        @test DN.one(DN.Dual64) == DN.Dual64(1.0, 0.0)
    end

    @testset "arithmetic" begin
        a = DN.Dual64(2.0, 3.0)
        b = DN.Dual64(5.0, 7.0)
        @test DN.value(a + b) == 7.0
        @test DN.epsilon(a + b) == 10.0
        @test DN.value(a * b) == 10.0
        @test DN.epsilon(a * b) == 2.0 * 7.0 + 3.0 * 5.0  # 14 + 15 = 29
        @test DN.value(2.0 * a) == 4.0
        @test DN.epsilon(2.0 * a) == 6.0
        @test DN.value(a / b) == 2.0 / 5.0
        @test DN.iszero(DN.Dual64(0.0, 0.0))
    end

    @testset "nilpotence (eps^2 = 0)" begin
        eps = DN.Dual64(0.0, 1.0)
        @test eps * eps == DN.Dual64(0.0, 0.0)
        d = DN.Dual64(1.0, 1.0)
        @test d * d == DN.Dual64(1.0, 2.0)  # (1+eps)^2 = 1 + 2eps
    end

    @testset "NL3 scalar rearrangement derivative (mirrors smoke check 1)" begin
        g2, g3 = -10.431, -28.885
        U(s) = g2 * s^2 + g3 * s^3
        sigma0 = 0.045
        res = U(DN.Dual64(sigma0, 1.0))
        exact = 2 * g2 * sigma0 + 3 * g3 * sigma0^2
        h = 1e-6
        fd = (U(sigma0 + h) - U(sigma0 - h)) / (2h)
        @test abs(DN.epsilon(res) - exact) < 1e-15
        @test abs(DN.epsilon(res) - fd) < 1e-10
    end

    @testset "elementary functions" begin
        d = DN.Dual64(1.0, 1.0)
        @test abs(DN.value(exp(d)) - exp(1.0)) < 1e-15
        @test abs(DN.epsilon(exp(d)) - exp(1.0)) < 1e-15   # d/dx e^x = e^x
        @test abs(DN.value(sin(d)) - sin(1.0)) < 1e-15
        @test abs(DN.epsilon(sin(d)) - cos(1.0)) < 1e-15   # d/dx sin x = cos x
        @test abs(DN.value(cos(d)) - cos(1.0)) < 1e-15
        @test abs(DN.epsilon(cos(d)) + sin(1.0)) < 1e-15  # d/dx cos x = -sin x
        @test abs(DN.value(log(d)) - log(1.0)) < 1e-15
        @test abs(DN.epsilon(log(d)) - 1.0) < 1e-15        # d/dx log x = 1/x
    end

    @testset "promotion and conversion with Real" begin
        d = DN.Dual64(2.0, 3.0)
        r = DN.convert(DN.Dual64, 5)
        @test r == DN.Dual64(5.0, 0.0)
        @test DN.promote_rule(DN.Dual64, Float64) == DN.Dual64  # Dual64 absorbs any Real
        @test DN.Dual64(4.0, 0.0) == 4.0
    end
end

@testset "Garner CRT reconstruction" begin
    @testset "precompute_garner_tables shape" begin
        t = precompute_garner_tables(Int[3, 5, 7])
        @test length(t.ms) == 3
        @test t.P_tot == UInt128(105)
        @test t.half_P == UInt128(52)
        @test t.invP[1] == invmod(1, 3)  # P_vec[1] = 1
    end

    @testset "round-trip matches brute-force big-int CRT" begin
        rng = Random.MersenneTwister(20260401)
        moduli = Int[3, 5, 7, 11, 13]
        P = big(1)
        for m in moduli
            P *= m
        end
        table = precompute_garner_tables(moduli)
        for _ in 1:50
            xs = [rand(rng, 0:m-1) for m in moduli]
            # brute force: find x in [0,P) with x % m == xs[i]
            x = big(0)
            found = false
            for candidate in 0:Int(P)-1
                if all(candidate % m == r for (m, r) in zip(moduli, xs))
                    x = big(candidate)
                    found = true
                    break
                end
            end
            @test found
            # Garner gives symmetric-centered value in [-P/2, P/2]
            g = Int128(garner_reconstruct(table, xs))
            x128 = Int128(x)
            # center x into the same symmetric range
            half = Int128(P) >> 1
            xc = x > half ? x - P : x
            @test g == Int128(xc)
        end
    end

    @testset "GB10 15- and 16-modulus sets match the bridge exactly" begin
        @test GB10_MODULI_15 == Int[256, 255, 253, 251, 247, 241, 239, 233,
                                  229, 227, 223, 211, 199, 197, 193]
        @test GB10_MODULI_16 == vcat(GB10_MODULI_15, [191])
        # all pairwise coprime
        for ms in (GB10_MODULI_15, GB10_MODULI_16)
            for i in eachindex(ms), j in (i+1):length(ms)
                @test gcd(ms[i], ms[j]) == 1
            end
        end
        t15 = precompute_garner_tables(Int.(GB10_MODULI_15))
        t16 = precompute_garner_tables(Int.(GB10_MODULI_16))
        @test length(t15.ms) == 15
        @test length(t16.ms) == 16
    end

    @testset "sym_mod symmetric centering" begin
        @test sym_mod(2, 7) == 2
        @test sym_mod(5, 7) == -2   # 5 > 7/2 => 5-7 = -2
        @test sym_mod(0, 7) == 0
        @test sym_mod(6, 8) == -2   # even tie r == m/2 => r - m
        @test sym_mod(3, 8) == 3
    end
end
