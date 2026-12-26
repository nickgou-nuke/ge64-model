# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using Random
using Printf
using Statistics
using CUDA
using NuclearV2
using NuclearV2.Ozaki2

include(joinpath(@__DIR__, "..", "..", "src", "Ozaki2", "Ozaki2Double64GPU.jl"))
using .Ozaki2Double64GPU

@inline function two_sum(a::Float64, b::Float64)
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e
end

function split_dd(X::Matrix{BigFloat})
    hi = Float64.(X)
    lo = Float64.(X .- BigFloat.(hi))
    return hi, lo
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

dd_sub(Ah, Al, Bh, Bl) = dd_add(Ah, Al, -Bh, -Bl)
dd_scale_pow2(Ah, Al, p::Int) = (ldexp.(Ah, p), ldexp.(Al, p))
dd_scale_exact(Ah, Al, k::Float64) = (k .* Ah, k .* Al)

function _gpu_dd_mul!(ws, dCh, dCl, dAh, dAl, dBh, dBl, Ah, Al, Bh, Bl)
    copyto!(dAh, Ah); copyto!(dAl, Al)
    copyto!(dBh, Bh); copyto!(dBl, Bl)
    crt_dgemm_dd_gpu!(ws, dCh, dCl, dAh, dAl, dBh, dBl; synchronize=true)
    return Array(dCh), Array(dCl)
end

@testset "Part 1: GB10 INT8 Tensor Core 32-Modulus Double64 × Double64" begin
    @test CUDA.functional()
    rng = MersenneTwister(20261229)

    setprecision(BigFloat, 256) do
        # 1. Exactness check on N = 64 vs BigFloat(256) and CPU 32-mod reference
        N = 64
        A_big = [BigFloat(randn(rng)) + ldexp(BigFloat(randn(rng)), -53) for _ in 1:N, _ in 1:N]
        B_big = [BigFloat(randn(rng)) + ldexp(BigFloat(randn(rng)), -53) for _ in 1:N, _ in 1:N]
        A_hi, A_lo = split_dd(A_big)
        B_hi, B_lo = split_dd(B_big)

        ws64 = Ozaki2DDGPUWorkspace(N, N, N)
        dAh = CuMatrix{Float64}(A_hi); dAl = CuMatrix{Float64}(A_lo)
        dBh = CuMatrix{Float64}(B_hi); dBl = CuMatrix{Float64}(B_lo)
        dCh = CUDA.zeros(Float64, N, N); dCl = CUDA.zeros(Float64, N, N)
        crt_dgemm_dd_gpu!(ws64, dCh, dCl, dAh, dAl, dBh, dBl; synchronize=true)

        Cg_hi, Cg_lo = Array(dCh), Array(dCl)
        Cc_hi = Matrix{Float64}(undef, N, N); Cc_lo = Matrix{Float64}(undef, N, N)
        crt_dgemm_dd_cpu!(Cc_hi, Cc_lo, A_hi, A_lo, B_hi, B_lo; num_moduli=32)

        C_ref = (BigFloat.(A_hi) .+ BigFloat.(A_lo)) * (BigFloat.(B_hi) .+ BigFloat.(B_lo))
        C_gpu = BigFloat.(Cg_hi) .+ BigFloat.(Cg_lo)
        C_cpu = BigFloat.(Cc_hi) .+ BigFloat.(Cc_lo)
        rel_gpu = Float64(norm(C_gpu - C_ref) / norm(C_ref))
        rel_gpu_cpu = Float64(norm(C_gpu - C_cpu) / norm(C_ref))
        @printf("\nN=64 DDxDD GB10-TC      | vs BigFloat(256)=%.3e | vs CPU-32mod=%.3e\n", rel_gpu, rel_gpu_cpu)
        @test rel_gpu < 1e-30
        @test rel_gpu_cpu < 1e-31

        # 2. Exact 2^-80 cancellation on GB10 GPU (embedded in 4×4 for cuBLAS INT8 alignment)
        eps_40 = ldexp(BigFloat(1.0), -40)
        Ac_big = zeros(BigFloat, 4, 4)
        Bc_big = zeros(BigFloat, 4, 4)
        Ac_big[1:2, 1:2] = [BigFloat(1.0) + eps_40  -(BigFloat(1.0) + 2 * eps_40);
                            BigFloat(1.0) + eps_40  -(BigFloat(1.0) + 2 * eps_40)]
        Bc_big[1:2, 1:2] = [BigFloat(1.0) + eps_40  BigFloat(1.0) + eps_40;
                            BigFloat(1.0)           BigFloat(1.0)]
        Ac_hi, Ac_lo = split_dd(Ac_big)
        Bc_hi, Bc_lo = split_dd(Bc_big)
        ws4 = Ozaki2DDGPUWorkspace(4, 4, 4)
        dC4h = CUDA.zeros(Float64, 4, 4); dC4l = CUDA.zeros(Float64, 4, 4)
        crt_dgemm_dd_gpu!(ws4, dC4h, dC4l,
                          CuMatrix{Float64}(Ac_hi), CuMatrix{Float64}(Ac_lo),
                          CuMatrix{Float64}(Bc_hi), CuMatrix{Float64}(Bc_lo);
                          synchronize=true)
        C4_ref = (BigFloat.(Ac_hi) .+ BigFloat.(Ac_lo)) * (BigFloat.(Bc_hi) .+ BigFloat.(Bc_lo))
        C4_gpu = BigFloat.(Array(dC4h)) .+ BigFloat.(Array(dC4l))
        C4_f64 = BigFloat.(Ac_hi * Bc_hi)
        rel_c_gpu = Float64(norm(C4_gpu - C4_ref) / norm(C4_ref))
        rel_c_f64 = Float64(norm(C4_f64 - C4_ref) / norm(C4_ref))
        @printf("2^-80 cancel GB10-TC    | FP64=%.3e | GB10-TC 32-mod=%.3e\n", rel_c_f64, rel_c_gpu)
        @test rel_c_f64 >= 0.99
        @test rel_c_gpu < 1e-25

        # 3. Throughput & Accuracy Benchmark: N = 256, 512, 1024
        println("\n=== GB10 INT8 TENSOR CORE 32-MODULUS TRUE DOUBLE64 × DOUBLE64 BENCHMARK ===")
        println("   N | Total(ms) | GemmOnly(ms) | Eff. DD GFLOP/s | Sample rel_err (BigFloat256)")
        println("--------------------------------------------------------------------------------")
        for Nb in (256, 512, 1024)
            Ah = randn(rng, Nb, Nb)
            Al = ldexp.(randn(rng, Nb, Nb), -53)
            Bh = randn(rng, Nb, Nb)
            Bl = ldexp.(randn(rng, Nb, Nb), -53)

            ws = Ozaki2DDGPUWorkspace(Nb, Nb, Nb)
            dAhb = CuMatrix{Float64}(Ah); dAlb = CuMatrix{Float64}(Al)
            dBhb = CuMatrix{Float64}(Bh); dBlb = CuMatrix{Float64}(Bl)
            dChb = CUDA.zeros(Float64, Nb, Nb); dClb = CUDA.zeros(Float64, Nb, Nb)

            # Warmup
            crt_dgemm_dd_gpu!(ws, dChb, dClb, dAhb, dAlb, dBhb, dBlb; synchronize=true)

            nruns = Nb <= 512 ? 20 : 10
            times_total = Float64[]
            times_gemm = Float64[]
            for _ in 1:nruns
                CUDA.synchronize()
                t0 = time_ns()
                crt_dgemm_dd_gpu!(ws, dChb, dClb, dAhb, dAlb, dBhb, dBlb; synchronize=true)
                push!(times_total, (time_ns() - t0) / 1e6)

                t1 = time_ns()
                CUDA.CUBLAS.cublasGemmStridedBatchedEx(
                    CUDA.CUBLAS.handle(),
                    CUDA.CUBLAS.CUBLAS_OP_N, CUDA.CUBLAS.CUBLAS_OP_N,
                    Nb, Nb, Nb,
                    Ref(Int32(1)),
                    ws.dA_i8, Int8, Nb, Int64(Nb * Nb),
                    ws.dB_i8, Int8, Nb, Int64(Nb * Nb),
                    Ref(Int32(0)),
                    ws.dC_i32, Int32, Nb, Int64(Nb * Nb),
                    32,
                    CUDA.CUBLAS.CUBLAS_COMPUTE_32I,
                    CUDA.CUBLAS.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
                CUDA.synchronize()
                push!(times_gemm, (time_ns() - t1) / 1e6)
            end

            t_tot_med = median(times_total)
            t_gem_med = median(times_gemm)
            dd_gflops = (2.0 * Nb^3) / (t_tot_med * 1e6)

            # Verify 8 sampled rows against exact BigFloat(256)
            Ch_g = Array(dChb); Cl_g = Array(dClb)
            rows = 1:8
            C_samp_ref = (BigFloat.(Ah[rows, :]) .+ BigFloat.(Al[rows, :])) *
                         (BigFloat.(Bh) .+ BigFloat.(Bl))
            C_samp_got = BigFloat.(Ch_g[rows, :]) .+ BigFloat.(Cl_g[rows, :])
            rel_samp = Float64(norm(C_samp_got - C_samp_ref) / norm(C_samp_ref))

            @printf("%4d | %9.3f | %12.3f | %15.1f | %.3e\n",
                    Nb, t_tot_med, t_gem_med, dd_gflops, rel_samp)
            @test rel_samp < 1e-30
        end
    end
end

@testset "Part 2: Ultra-Stiff Avoided-Crossing BCH-2 + McWeeny (FP64 vs GB10 32-Mod DD)" begin
    rng = MersenneTwister(20261230)
    n = 16
    ws16 = Ozaki2DDGPUWorkspace(n, n, n)
    dAh = CUDA.zeros(Float64, n, n); dAl = CUDA.zeros(Float64, n, n)
    dBh = CUDA.zeros(Float64, n, n); dBl = CUDA.zeros(Float64, n, n)
    dCh = CUDA.zeros(Float64, n, n); dCl = CUDA.zeros(Float64, n, n)

    dd_mul(Ah, Al, Bh, Bl) = _gpu_dd_mul!(ws16, dCh, dCl, dAh, dAl, dBh, dBl, Ah, Al, Bh, Bl)

    function dd_comm(Ah, Al, Bh, Bl)
        ABh, ABl = dd_mul(Ah, Al, Bh, Bl)
        BAh, BAl = dd_mul(Bh, Bl, Ah, Al)
        return dd_sub(ABh, ABl, BAh, BAl)
    end

    function run_bch2_mcw_dd(P0h, P0l, Hh, Hl; gamma_pow2::Int=0, n_steps::Int=5, passes::Int=2)
        Ph, Pl = copy(P0h), copy(P0l)
        # Step size γ = 2^gamma_pow2 so scalar scaling is 100% exact in Double64
        for _ in 1:n_steps
            Oh, Ol = dd_comm(Ph, Pl, Hh, Hl)
            c1h, c1l = dd_comm(Oh, Ol, Ph, Pl)
            c2h, c2l = dd_comm(Oh, Ol, c1h, c1l)
            t1h, t1l = dd_scale_pow2(c1h, c1l, gamma_pow2)
            t2h, t2l = dd_scale_pow2(c2h, c2l, 2 * gamma_pow2 - 1)
            Ph, Pl = dd_add(Ph, Pl, t1h, t1l)
            Ph, Pl = dd_add(Ph, Pl, t2h, t2l)
            for _ in 1:passes
                P2h, P2l = dd_mul(Ph, Pl, Ph, Pl)
                P3h, P3l = dd_mul(P2h, P2l, Ph, Pl)
                threeP2h, threeP2l = dd_add(ldexp.(P2h, 1), ldexp.(P2l, 1), P2h, P2l)
                Ph, Pl = dd_sub(threeP2h, threeP2l, ldexp.(P3h, 1), ldexp.(P3l, 1))
            end
        end
        return Ph, Pl
    end

    function run_bch2_mcw_f64(P0, H; gamma::Float64, n_steps::Int=5, passes::Int=2)
        P = copy(P0)
        for _ in 1:n_steps
            O = P * H - H * P
            c1 = O * P - P * O
            c2 = O * c1 - c1 * O
            P = P + gamma * c1 + (0.5 * gamma^2) * c2
            for _ in 1:passes
                P2 = P * P
                P = 3.0 * P2 - 2.0 * (P2 * P)
            end
        end
        return P
    end

    function run_bch2_mcw_big(P0, H; gamma::BigFloat, n_steps::Int=5, passes::Int=2)
        P = copy(P0)
        for _ in 1:n_steps
            O = P * H - H * P
            c1 = O * P - P * O
            c2 = O * c1 - c1 * O
            P = P + gamma * c1 + (BigFloat(0.5) * gamma^2) * c2
            for _ in 1:passes
                P2 = P * P
                P = BigFloat(3) * P2 - BigFloat(2) * (P2 * P)
            end
        end
        return P
    end

    setprecision(BigFloat, 256) do
        # Case A: Outer eigenvalues ±1.0, Fermi-surface avoided-crossing doublet ±δ with δ = 1e-10
        #         Unscaled γ = 0.5 produces exact tunneling energy drop ΔE ≈ -O(1e-20) on top of E0 = -7.0!
        # Case B: Ultra-stiff κ = 10^20 (δ = 1e-20) verifying exact commutator ‖[P, H]‖ ~ 1e-20!
        # Orthogonalize Q strictly in BigFloat(256) (avoid FP64 qr ~1e-16 orthogonality floor!)
        function gs_bigfloat(M::Matrix{BigFloat})
            m, n_cols = size(M)
            Q_out = copy(M)
            for j in 1:n_cols
                for _ in 1:2  # re-orthogonalize for full 256-bit precision
                    for i in 1:(j - 1)
                        r = dot(view(Q_out, :, i), view(Q_out, :, j))
                        @views Q_out[:, j] .-= r .* Q_out[:, i]
                    end
                end
                nrm = norm(view(Q_out, :, j))
                @views Q_out[:, j] ./= nrm
            end
            return Q_out
        end
        Q_bf = gs_bigfloat(BigFloat.(randn(rng, n, n)))

        for (label, delta_str, check_energy) in (("Avoided-crossing Δ=1e-10 (ΔE ~ -1e-20)", "1e-10", true),
                                                  ("Ultra-stiff κ=1e20 (Δ=1e-20)", "1e-20", false))
            δ = parse(BigFloat, delta_str)
            evals = vcat(fill(BigFloat(-1), 7), [-δ, +δ], fill(BigFloat(1), 7))
            H_bf = Q_bf * Diagonal(evals) * Q_bf'
            H_bf = BigFloat(0.5) * (H_bf + H_bf')

            # Rotate only inside the 2×2 avoided-crossing doublet (θ = 0.4 rad)
            θ = BigFloat(0.4)
            D_loc = [BigFloat(0.5) * (BigFloat(1) + cos(2θ))  BigFloat(0.5) * sin(2θ);
                     BigFloat(0.5) * sin(2θ)                  BigFloat(0.5) * (BigFloat(1) - cos(2θ))]
            # Flip upper/lower occupation so initial state is excited above ground state of doublet
            P_diag = zeros(BigFloat, n, n)
            for i in 1:7
                P_diag[i, i] = BigFloat(1)
            end
            P_diag[8, 8] = D_loc[2, 2]
            P_diag[9, 9] = D_loc[1, 1]
            P_diag[8, 9] = D_loc[2, 1]
            P_diag[9, 8] = D_loc[1, 2]
            P0_bf = Q_bf * P_diag * Q_bf'
            P0_bf = BigFloat(0.5) * (P0_bf + P0_bf')

            Hh, Hl = split_dd(H_bf)
            P0h, P0l = split_dd(P0_bf)

            # Exact initial commutator [P0, H]
            O_ref = P0_bf * H_bf - H_bf * P0_bf
            Oh_g, Ol_g = dd_comm(P0h, P0l, Hh, Hl)
            O_gpu = BigFloat.(Oh_g) .+ BigFloat.(Ol_g)
            O_f64 = BigFloat.(P0h * Hh - Hh * P0h)
            comm_ref = Float64(norm(O_ref))
            rel_comm_gpu = Float64(norm(O_gpu - O_ref) / norm(O_ref))
            rel_comm_f64 = Float64(norm(O_f64 - O_ref) / norm(O_ref))

            @printf("\n[%s]\n", label)
            @printf("  ‖[P0, H]‖_ref=%.3e | rel_err FP64=%.3e | rel_err GB10-32mod-DD=%.3e\n",
                    comm_ref, rel_comm_f64, rel_comm_gpu)
            @test rel_comm_gpu < 1e-10

            if check_energy
                E0_bf = real(tr(P0_bf * H_bf))
                P_ref = run_bch2_mcw_big(P0_bf, H_bf; gamma=BigFloat(0.5), n_steps=5, passes=2)
                P_f64 = run_bch2_mcw_f64(P0h, Hh; gamma=0.5, n_steps=5, passes=2)
                Ph_g, Pl_g = run_bch2_mcw_dd(P0h, P0l, Hh, Hl; gamma_pow2=-1, n_steps=5, passes=2)
                P_gpu = BigFloat.(Ph_g) .+ BigFloat.(Pl_g)

                dE_ref = real(tr(P_ref * H_bf)) - E0_bf
                dE_f64 = BigFloat(real(tr(P_f64 * Hh))) - BigFloat(real(tr(P0h * Hh)))
                dE_gpu = real(tr(P_gpu * H_bf)) - E0_bf
                idem_gpu = Float64(norm(P_gpu * P_gpu - P_gpu))
                tr_err_gpu = Float64(abs(tr(P_gpu) - tr(P0_bf)))
                rel_dE_gpu = Float64(abs(dE_gpu - dE_ref) / abs(dE_ref))
                rel_dE_f64 = Float64(abs(dE_f64 - dE_ref) / abs(dE_ref))

                @printf("  ΔE_ref=%.6e | ΔE_f64=%.3e (rel=%.3e) | ΔE_gpu=%.6e (rel=%.3e)\n",
                        Float64(dE_ref), Float64(dE_f64), rel_dE_f64, Float64(dE_gpu), rel_dE_gpu)
                @printf("  GB10-32mod-DD ‖P² - P‖=%.3e | |tr(P) - tr(P0)|=%.3e\n", idem_gpu, tr_err_gpu)

                @test dE_ref < 0
                @test rel_dE_f64 >= 0.99
                @test rel_dE_gpu < 1e-8
                @test idem_gpu < 1e-29
                @test tr_err_gpu < 1e-29
            else
                # For κ = 1e20, verify GB10-32mod resolves [P0, H] down to ~1e-20 while FP64 is pure noise
                @test rel_comm_f64 > 1e3
                @test rel_comm_gpu < 1e-10
            end
        end
    end
end

@testset "Part 3: Zero-Copy GPU-Resident 106-Bit Double64 BCH-2 + McWeeny (N = 128, 256, 512)" begin
    rng = MersenneTwister(20261231)

    function _gpu_dd_comm!(ws, Oh, Ol, Ah, Al, Bh, Bl, Th, Tl)
        crt_dgemm_dd_gpu!(ws, Oh, Ol, Ah, Al, Bh, Bl)
        crt_dgemm_dd_gpu!(ws, Th, Tl, Bh, Bl, Ah, Al)
        dd_add_gpu!(Oh, Ol, Oh, Ol, Th, Tl; sign_b=-1.0)
        return (Oh, Ol)
    end

    println("\n=== ZERO-COPY GPU-RESIDENT 106-BIT DOUBLE64 BCH-2 + McWEENY (10 steps, γ=2^-3, passes=3) ===")
    println("   N | 10-step(ms) |  ms/step |           ΔE |   ‖P² - P‖ | |tr - N/2|")
    println("----------------------------------------------------------------------------")

    setprecision(BigFloat, 256) do
        for N in (128, 256, 512)
            # Dense symmetric H normalized so ‖H‖_op <= 1
            M_h = randn(rng, N, N)
            H_cpu = 0.5 .* (M_h + M_h')
            H_cpu ./= (opnorm(H_cpu, 1) + 1.0)
            Hh_cpu = H_cpu
            Hl_cpu = zeros(Float64, N, N)

            # Exact rank-(N/2) projector P0 built via O(N) BigFloat(256) 2×2 Givens rotations
            half = N ÷ 2
            P0_bf = zeros(BigFloat, N, N)
            for k in 1:half
                θ = BigFloat(0.35) + BigFloat(0.15) * BigFloat(sin(0.17 * k))
                c = cos(θ)
                s = sin(θ)
                j = k + half
                P0_bf[k, k] = c * c
                P0_bf[j, j] = s * s
                P0_bf[k, j] = c * s
                P0_bf[j, k] = c * s
            end
            P0h_cpu, P0l_cpu = split_dd(P0_bf)
            E0_bf = real(tr(P0_bf * BigFloat.(H_cpu)))

            ws = Ozaki2DDGPUWorkspace(N, N, N)
            z() = CUDA.zeros(Float64, N, N)
            Ph = CuMatrix{Float64}(P0h_cpu); Pl = CuMatrix{Float64}(P0l_cpu)
            Hh = CuMatrix{Float64}(Hh_cpu);  Hl = CuMatrix{Float64}(Hl_cpu)
            Oh, Ol = z(), z()
            c1h, c1l = z(), z()
            c2h, c2l = z(), z()
            P2h, P2l = z(), z()
            P3h, P3l = z(), z()
            Th, Tl = z(), z()

            function step!(gamma_pow2::Int=-3, passes::Int=3)
                _gpu_dd_comm!(ws, Oh, Ol, Ph, Pl, Hh, Hl, Th, Tl)
                _gpu_dd_comm!(ws, c1h, c1l, Oh, Ol, Ph, Pl, Th, Tl)
                _gpu_dd_comm!(ws, c2h, c2l, Oh, Ol, c1h, c1l, Th, Tl)
                dd_add_gpu!(Ph, Pl, Ph, Pl, c1h, c1l; pow2_b=gamma_pow2)
                dd_add_gpu!(Ph, Pl, Ph, Pl, c2h, c2l; pow2_b=2 * gamma_pow2 - 1)
                for _ in 1:passes
                    crt_dgemm_dd_gpu!(ws, P2h, P2l, Ph, Pl, Ph, Pl)
                    crt_dgemm_dd_gpu!(ws, P3h, P3l, P2h, P2l, Ph, Pl)
                    dd_mcweeny_combine_gpu!(Ph, Pl, P2h, P2l, P3h, P3l)
                end
            end

            # Warmup step + reset to P0
            step!(-3, 3)
            CUDA.synchronize()
            copyto!(Ph, P0h_cpu); copyto!(Pl, P0l_cpu)
            CUDA.synchronize()

            # Timed 10-step zero-copy GPU-resident propagation (zero host transfers!)
            n_steps = 10
            t0 = time_ns()
            for _ in 1:n_steps
                step!(-3, 3)
            end
            CUDA.synchronize()
            wall_ms = (time_ns() - t0) / 1e6

            # Single copy back to host for BigFloat(256) verification
            Pf_h, Pf_l = Array(Ph), Array(Pl)
            P_bf = BigFloat.(Pf_h) .+ BigFloat.(Pf_l)
            tr_err = Float64(abs(tr(P_bf) - BigFloat(half)))

            if N <= 256
                E_f = real(tr(P_bf * BigFloat.(H_cpu)))
                idem_err = Float64(norm(P_bf * P_bf - P_bf))
            else
                # Full energy + 16-row exact idempotency residual at N=512
                E_f = real(tr(P_bf * BigFloat.(H_cpu)))
                rows = 1:16
                idem_err = Float64(norm(P_bf[rows, :] * P_bf - P_bf[rows, :])) * sqrt(N / 16.0)
            end
            dE = Float64(E_f - E0_bf)

            @printf("%4d | %11.2f | %8.2f | %12.4e | %10.3e | %10.3e\n",
                    N, wall_ms, wall_ms / n_steps, dE, idem_err, tr_err)

            @test dE < 0.0
            @test idem_err < 1e-29
            @test tr_err < 1e-28
        end
    end
end
