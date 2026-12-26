# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random
using Printf
using NuclearV2
using NuclearV2.Ozaki2

@testset "Ozaki-II 124-Bit CRT Compensated Double64 (C_hi, C_lo) Accuracy" begin
    rng = MersenneTwister(20261227)

    setprecision(BigFloat, 256) do
        # 1. Random 64x64 GEMM vs BigFloat(256)
        N = 64
        A = randn(rng, N, N)
        B = randn(rng, N, N)
        C_hi = Matrix{Float64}(undef, N, N)
        C_lo = Matrix{Float64}(undef, N, N)
        crt_dgemm_double64_cpu!(C_hi, C_lo, A, B; num_moduli=16)

        C_big = BigFloat.(A) * BigFloat.(B)
        C_d64 = BigFloat.(C_hi) .+ BigFloat.(C_lo)
        C_f64 = BigFloat.(A * B)
        rel_d64 = Float64(norm(C_d64 - C_big) / norm(C_big))
        rel_f64 = Float64(norm(C_f64 - C_big) / norm(C_big))
        @printf("Random 64x64 GEMM       | FP64 rel_err=%.3e | Double64 CRT rel_err=%.3e\n", rel_f64, rel_d64)
        @test rel_d64 < rel_f64
        @test rel_d64 < 1e-15

        # 1b. Same-exponent 64x64 GEMM (exact 53-bit inputs -> zero row-quantization loss -> < 1e-30!)
        A_ex = [1.0 + ldexp(Float64(rand(rng, -2^20:2^20)), -52) for _ in 1:N, _ in 1:N]
        B_ex = [1.0 + ldexp(Float64(rand(rng, -2^20:2^20)), -52) for _ in 1:N, _ in 1:N]
        E_hi = Matrix{Float64}(undef, N, N)
        E_lo = Matrix{Float64}(undef, N, N)
        crt_dgemm_double64_cpu!(E_hi, E_lo, A_ex, B_ex; num_moduli=16)
        E_big = BigFloat.(A_ex) * BigFloat.(B_ex)
        E_d64 = BigFloat.(E_hi) .+ BigFloat.(E_lo)
        E_f64 = BigFloat.(A_ex * B_ex)
        rel_e_d64 = Float64(norm(E_d64 - E_big) / norm(E_big))
        rel_e_f64 = Float64(norm(E_f64 - E_big) / norm(E_big))
        @printf("Exact-exp 64x64 GEMM    | FP64 rel_err=%.3e | Double64 CRT rel_err=%.3e\n", rel_e_f64, rel_e_d64)
        @test rel_e_d64 < 1e-30
        @test rel_e_d64 < 1e-14 * rel_e_f64

        # 2. Catastrophic cancellation (exact Float64 inputs canceling to 2^-54 < eps64)
        eps_half = ldexp(1.0, -27)
        A_c = [1.0 + eps_half  -(1.0 + 2.0 * eps_half);
               1.0 + eps_half  -(1.0 + 2.0 * eps_half)]
        B_c = [1.0 + eps_half  1.0 + eps_half;
               1.0             1.0]
        C_hi_c = Matrix{Float64}(undef, 2, 2)
        C_lo_c = Matrix{Float64}(undef, 2, 2)
        crt_dgemm_double64_cpu!(C_hi_c, C_lo_c, A_c, B_c; num_moduli=16)

        C_big_c = BigFloat.(A_c) * BigFloat.(B_c)
        C_d64_c = BigFloat.(C_hi_c) .+ BigFloat.(C_lo_c)
        C_f64_c = BigFloat.(A_c * B_c)
        rel_d64_c = Float64(norm(C_d64_c - C_big_c) / norm(C_big_c))
        rel_f64_c = Float64(norm(C_f64_c - C_big_c) / norm(C_big_c))
        @printf("Exact 2^-54 cancellation| FP64 rel_err=%.3e | Double64 CRT rel_err=%.3e\n", rel_f64_c, rel_d64_c)
        @test rel_f64_c >= 0.99
        @test rel_d64_c < 1e-15

        # 3. Perturbed index-4 nilpotent Jordan/Drazin block (N^4 = 0 + 2^-28 perturbation)
        J4 = zeros(Float64, 4, 4)
        for i in 1:3
            J4[i, i + 1] = 1.0
        end
        J4[4, 1] = ldexp(1.0, -28)
        P2_hi = Matrix{Float64}(undef, 4, 4)
        P2_lo = Matrix{Float64}(undef, 4, 4)
        crt_dgemm_double64_cpu!(P2_hi, P2_lo, J4, J4; num_moduli=16)
        P2_d64 = BigFloat.(P2_hi) .+ BigFloat.(P2_lo)
        P2_big = BigFloat.(J4) * BigFloat.(J4)
        rel_j4 = Float64(norm(P2_d64 - P2_big) / norm(P2_big))
        @printf("Jordan-4 + 2^-28 perturb| Double64 CRT rel_err=%.3e\n", rel_j4)
        @test rel_j4 < 1e-28
    end
end

@testset "Ozaki-II 239-Bit 32-Modulus True Double64 × Double64 CRT" begin
    rng = MersenneTwister(20261228)

    # Helper: split BigFloat matrix into exact non-overlapping Double64 (hi, lo) limbs
    function split_dd(X::Matrix{BigFloat})
        hi = Float64.(X)
        lo = Float64.(X .- BigFloat.(hi))
        return hi, lo
    end

    # Helper: Double64 matrix add / sub / scale using BigFloat-free TwoSum / exact rounding
    @inline function two_sum(a::Float64, b::Float64)
        s = a + b
        v = s - a
        e = (a - (s - v)) + (b - v)
        return s, e
    end

    function dd_add(Ah::Matrix{Float64}, Al::Matrix{Float64},
                    Bh::Matrix{Float64}, Bl::Matrix{Float64})
        M, N = size(Ah)
        Sh = Matrix{Float64}(undef, M, N)
        Sl = Matrix{Float64}(undef, M, N)
        @inbounds for j in 1:N, i in 1:M
            s, e = two_sum(Ah[i, j], Bh[i, j])
            t = e + (Al[i, j] + Bl[i, j])
            h, l = two_sum(s, t)
            Sh[i, j] = h
            Sl[i, j] = l
        end
        return Sh, Sl
    end

    function dd_sub(Ah::Matrix{Float64}, Al::Matrix{Float64},
                    Bh::Matrix{Float64}, Bl::Matrix{Float64})
        return dd_add(Ah, Al, -Bh, -Bl)
    end

    function dd_mul(Ah::Matrix{Float64}, Al::Matrix{Float64},
                    Bh::Matrix{Float64}, Bl::Matrix{Float64})
        Ch = Matrix{Float64}(undef, size(Ah, 1), size(Bh, 2))
        Cl = Matrix{Float64}(undef, size(Ah, 1), size(Bh, 2))
        crt_dgemm_dd_cpu!(Ch, Cl, Ah, Al, Bh, Bl; num_moduli=32)
        return Ch, Cl
    end

    @test length(GB10_MODULI_32) == 32

    setprecision(BigFloat, 256) do
        # 1. General random 32×32 Double64 × Double64 (full 106-bit mantissas)
        N = 32
        A_big = [BigFloat(randn(rng)) + ldexp(BigFloat(randn(rng)), -53) for _ in 1:N, _ in 1:N]
        B_big = [BigFloat(randn(rng)) + ldexp(BigFloat(randn(rng)), -53) for _ in 1:N, _ in 1:N]
        A_hi, A_lo = split_dd(A_big)
        B_hi, B_lo = split_dd(B_big)

        C_hi, C_lo = dd_mul(A_hi, A_lo, B_hi, B_lo)
        C_ref = (BigFloat.(A_hi) .+ BigFloat.(A_lo)) * (BigFloat.(B_hi) .+ BigFloat.(B_lo))
        C_got = BigFloat.(C_hi) .+ BigFloat.(C_lo)
        C_f64 = BigFloat.(A_hi * B_hi)
        rel_dd = Float64(norm(C_got - C_ref) / norm(C_ref))
        rel_f64 = Float64(norm(C_f64 - C_ref) / norm(C_ref))
        @printf("Random 32x32 DDxDD      | FP64 rel_err=%.3e | 32-mod DD CRT rel_err=%.3e\n", rel_f64, rel_dd)
        @test rel_dd < 1e-30
        @test rel_dd < 1e-14 * rel_f64

        # 2. Exact 2^-80 catastrophic cancellation (FP64 loses 100% of digits)
        eps_40 = ldexp(BigFloat(1.0), -40)
        A_c_big = [BigFloat(1.0) + eps_40  -(BigFloat(1.0) + 2 * eps_40);
                   BigFloat(1.0) + eps_40  -(BigFloat(1.0) + 2 * eps_40)]
        B_c_big = [BigFloat(1.0) + eps_40  BigFloat(1.0) + eps_40;
                   BigFloat(1.0)           BigFloat(1.0)]
        Ac_hi, Ac_lo = split_dd(A_c_big)
        Bc_hi, Bc_lo = split_dd(B_c_big)

        Cc_hi, Cc_lo = dd_mul(Ac_hi, Ac_lo, Bc_hi, Bc_lo)
        Cc_ref = (BigFloat.(Ac_hi) .+ BigFloat.(Ac_lo)) * (BigFloat.(Bc_hi) .+ BigFloat.(Bc_lo))
        Cc_got = BigFloat.(Cc_hi) .+ BigFloat.(Cc_lo)
        Cc_f64 = BigFloat.(Ac_hi * Bc_hi)
        rel_c_dd = Float64(norm(Cc_got - Cc_ref) / norm(Cc_ref))
        rel_c_f64 = Float64(norm(Cc_f64 - Cc_ref) / norm(Cc_ref))
        @printf("Exact 2^-80 cancellation| FP64 rel_err=%.3e | 32-mod DD CRT rel_err=%.3e\n", rel_c_f64, rel_c_dd)
        @test rel_c_f64 >= 0.99
        @test rel_c_dd < 1e-25

        # 3. Multi-step Double64 McWeeny purification (P ↦ 3P² - 2P³, 2 passes)
        #    Start from a symmetric rank-8 projector in dim 16 perturbed by ~1e-12.
        n = 16
        Q = Matrix(qr(randn(rng, n, 8)).Q)
        P0_f64 = Q * Q'
        E = randn(rng, n, n)
        E = 0.5 .* (E + E')
        P_hi, P_lo = split_dd(BigFloat.(P0_f64) .+ BigFloat(1e-12) .* BigFloat.(E))

        for _ in 1:2
            P2h, P2l = dd_mul(P_hi, P_lo, P_hi, P_lo)
            P3h, P3l = dd_mul(P2h, P2l, P_hi, P_lo)
            # Exact Double64 3*P2 = (2*P2) + P2 (multiplication by 2 is exact exponent shift)
            threeP2h, threeP2l = dd_add(2.0 .* P2h, 2.0 .* P2l, P2h, P2l)
            P_hi, P_lo = dd_sub(threeP2h, threeP2l, 2.0 .* P3h, 2.0 .* P3l)
        end

        P_bf = BigFloat.(P_hi) .+ BigFloat.(P_lo)
        idem_dd = Float64(norm(P_bf * P_bf - P_bf))
        @printf("McWeeny 2-pass (16x16)  | 32-mod DD ‖P² - P‖=%.3e\n", idem_dd)
        @test idem_dd < 1e-29
    end
end
