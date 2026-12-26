#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_pr134_chirality_invariants.jl
========================================
Deterministic CPU/small-matrix adversarial regression suite for the 134Pr 5-stage
3D nuclear chirality pipeline:
  1. Robledo Pfaffian edge cases (`krein_real_tensor_bridge.jl`)
  2. Stage 2 real-symmetric 2-QP PRM D2 & Hodge invariants (`solve_triaxial_prm_2p.jl`)
  3. Stage 3 SVD-free whitening on ill-conditioned kappa=1e4 + spurious-eigenvalue PSD matrices
  4. Stage 4 S_{2I}-invariant Majorana aplanarity & U(1)-gauge-invariant Berry holonomy
=#

using Test
using LinearAlgebra
using Random
using Printf

const ROOT_DIR = dirname(@__DIR__)

include(joinpath(ROOT_DIR, "krein_real_tensor_bridge.jl"))
include(joinpath(ROOT_DIR, "solve_triaxial_prm_2p.jl"))
using .TriaxialPRM2P
include(joinpath(ROOT_DIR, "MajoranaQGTDiagnostics.jl"))
using .MajoranaQGTDiagnostics

@testset "134Pr Chirality Invariants Regression Suite" begin

    @testset "1. Robledo Pfaffian Edge-Case Probe" begin
        rng = MersenneTwister(13401)

        # 1a. Unpaired HF (V = 0) with random unitary U_a, U_b, R
        for n in (2, 4, 6)
            Ua = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
            Ub = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
            R  = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
            Va = zeros(ComplexF64, n, n)
            Vb = zeros(ComplexF64, n, n)
            ov = robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=R)
            onishi = abs(det(Ua' * conj.(R) * Ub + Va' * R * Vb))
            @test abs(abs2(ov) - onishi) < 1e-12
        end

        # 1b. Singular-U 1-pair blocked (u = 0, v = 1)
        U_blk1 = zeros(ComplexF64, 2, 2)
        V_blk1 = ComplexF64[0 1; -1 0]
        ov_blk1 = robledo_pfaffian_overlap(U_blk1, V_blk1, U_blk1, V_blk1)
        @test abs(ov_blk1 - 1.0) < 1e-14

        # 1c. Mixed singular-U blocked + BCS + empty (rotated)
        n6 = 6
        Ua0 = Matrix(Diagonal(ComplexF64[0.0, 0.0, 0.6, 0.6, 1.0, 1.0]))
        Va0 = zeros(ComplexF64, n6, n6)
        Va0[1, 2] = 1.0; Va0[2, 1] = -1.0
        Va0[3, 4] = 0.8 * exp(0.4im); Va0[4, 3] = -0.8 * exp(0.4im)
        Ub0 = Matrix(Diagonal(ComplexF64[0.0, 0.0, 0.5, 0.5, 1.0, 1.0]))
        Vb0 = zeros(ComplexF64, n6, n6)
        Vb0[1, 2] = 1.0; Vb0[2, 1] = -1.0
        Vb0[3, 4] = sqrt(0.75) * exp(-0.7im); Vb0[4, 3] = -sqrt(0.75) * exp(-0.7im)
        Qa = Matrix(qr(randn(rng, ComplexF64, n6, n6)).Q)
        Qb = Matrix(qr(randn(rng, ComplexF64, n6, n6)).Q)
        R6 = Matrix(qr(randn(rng, ComplexF64, n6, n6)).Q)
        Ua = conj.(Qa) * Ua0; Va = Qa * Va0
        Ub = conj.(Qb) * Ub0; Vb = Qb * Vb0
        ov_mix = robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=R6)
        onishi_mix = abs(det(Ua' * conj.(R6) * Ub + Va' * R6 * Vb))
        @test abs(abs2(ov_mix) - onishi_mix) < 1e-12

        # 1d. Regression: 2-pair HF singular-U + 1 empty pair + QP unitary scramble Ca, Cb
        # (Zero eigenvalues of V'*V have O(1e-16) FP64 roundoff; tol^2 = 1e-20 must NOT misclassify empty modes as occupied)
        Ua_hf0 = Matrix(Diagonal(ComplexF64[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]))
        Va_hf0 = zeros(ComplexF64, n6, n6)
        Va_hf0[1, 2] = 1.0; Va_hf0[2, 1] = -1.0
        Va_hf0[3, 4] = 1.0; Va_hf0[4, 3] = -1.0
        Ca = Matrix(qr(randn(rng, ComplexF64, n6, n6)).Q)
        Cb = Matrix(qr(randn(rng, ComplexF64, n6, n6)).Q)
        Ua_scr = conj.(Qa) * Ua_hf0 * Ca; Va_scr = Qa * Va_hf0 * Ca
        Ub_scr = conj.(Qb) * Ua_hf0 * Cb; Vb_scr = Qb * Va_hf0 * Cb
        ov_scr = robledo_pfaffian_overlap(Ua_scr, Va_scr, Ub_scr, Vb_scr; R=R6)
        onishi_scr = abs(det(Ua_scr' * conj.(R6) * Ub_scr + Va_scr' * R6 * Vb_scr))
        @test abs(abs2(ov_scr) - onishi_scr) < 1e-12

        # 1e. 1-pair BCS level crossing sign continuity
        u0, v0 = cos(0.3), sin(0.3)
        U0 = ComplexF64[u0 0; 0 u0]
        V0 = ComplexF64[0 v0; -v0 0]
        for th in range(0.0, 2.0 * pi; length=100)
            u, v = cos(th), sin(th)
            U = ComplexF64[u 0; 0 u]
            V = ComplexF64[0 v; -v 0]
            ov_r = abs(v) > 1e-12 ?
                robledo_pfaffian_overlap(U0, V0, U, V; method=:robledo, v_pairs_a=[v0], v_pairs_b=[v]) :
                robledo_pfaffian_overlap(U0, V0, U, V; u_pairs_a=[u0], u_pairs_b=[u])
            @test abs(ov_r - (u0 * u + v0 * v)) < 1e-14
        end

        # 1f. Random complex rotated Bogoliubov states vs Onishi determinant
        for npairs in (1, 2, 3, 5)
            n = 2 * npairs
            for _ in 1:5
                th_a = rand(rng, npairs) .* (pi / 2)
                ph_a = rand(rng, npairs) .* (2 * pi)
                th_b = rand(rng, npairs) .* (pi / 2)
                ph_b = rand(rng, npairs) .* (2 * pi)
                Ua_r0 = zeros(ComplexF64, n, n); Va_r0 = zeros(ComplexF64, n, n)
                Ub_r0 = zeros(ComplexF64, n, n); Vb_r0 = zeros(ComplexF64, n, n)
                for k in 1:npairs
                    i, j = 2k - 1, 2k
                    Ua_r0[i, i] = cos(th_a[k]); Ua_r0[j, j] = cos(th_a[k])
                    Va_r0[i, j] = sin(th_a[k]) * exp(1im * ph_a[k]); Va_r0[j, i] = -Va_r0[i, j]
                    Ub_r0[i, i] = cos(th_b[k]); Ub_r0[j, j] = cos(th_b[k])
                    Vb_r0[i, j] = sin(th_b[k]) * exp(1im * ph_b[k]); Vb_r0[j, i] = -Vb_r0[i, j]
                end
                Q1 = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
                Q2 = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
                C1 = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
                C2 = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
                Rr = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
                Ua_r = conj.(Q1) * Ua_r0 * C1; Va_r = Q1 * Va_r0 * C1
                Ub_r = conj.(Q2) * Ub_r0 * C2; Vb_r = Q2 * Vb_r0 * C2
                ov = robledo_pfaffian_overlap(Ua_r, Va_r, Ub_r, Vb_r; R=Rr)
                onishi = abs(det(Ua_r' * conj.(Rr) * Ub_r + Va_r' * Rr * Vb_r))
                @test abs(abs2(ov) - onishi) < 1e-12
            end
        end
    end

    @testset "2. Stage 2 Real-Symmetric PRM Algebraic Probe" begin
        beta2 = 0.200020
        gamma_deg = 27.0140
        hw0 = 41.0 * 134.0^(-1.0 / 3.0)
        kappa = 0.25 * sqrt(5.0 / (4.0 * pi)) * beta2 * hw0
        g_np = 0.0206
        g_rad = deg2rad(gamma_deg)
        w_hydro = [sin(g_rad - 2.0 * pi * k / 3.0)^2 for k in 1:3]
        J_i_tv = 38.697273
        J_base = Tuple(J_i_tv .* (w_hydro ./ w_hydro[1]))
        A_vec = ntuple(k -> 1.0 / (2.0 * J_base[k]), 3)
        A1, A2, A3 = A_vec

        for I_tot in (9, 13, 15, 22)
            sys = build_prm_2p_d2_system(I_tot, A_vec, gamma_deg, kappa, -kappa, g_np; check_full=false)
            @test eltype(sys.H_D2) == Float64
            @test eltype(sys.U_phys) == Float64
            @test eltype(sys.H_val) == Float64

            Iop, Jp, Jn = sys.Iop, sys.Jp, sys.Jn
            NI, NV, Np, Nn = sys.NI, sys.NV, sys.Np, sys.Nn
            II = Matrix{Float64}(I, NI, NI)
            IV = Matrix{Float64}(I, NV, NV)
            I1sq = Iop.Jx * Iop.Jx; I2sq = -(Iop.Jy_im * Iop.Jy_im); I3sq = Iop.Jz * Iop.Jz
            J1sq = sys.Jx_v * sys.Jx_v; J2sq = -(sys.Jyim_v * sys.Jyim_v); J3sq = sys.Jz_v * sys.Jz_v

            H_full = A1 .* (kron(I1sq, IV) .+ kron(II, J1sq) .- 2.0 .* kron(Iop.Jx, sys.Jx_v)) .+
                     A2 .* (kron(I2sq, IV) .+ kron(II, J2sq) .+ 2.0 .* kron(Iop.Jy_im, sys.Jyim_v)) .+
                     A3 .* (kron(I3sq, IV) .+ kron(II, J3sq) .- 2.0 .* kron(Iop.Jz, sys.Jz_v)) .+
                     kron(II, sys.H_val)
            H_full = 0.5 .* (H_full .+ transpose(H_full))

            omega_v = Float64[Jp.ms[ip] + Jn.ms[in_] for ip in 1:Np for in_ in 1:Nn]
            r3_diag = Float64[iseven(round(Int, Iop.ms[iK] - omega_v[iV])) ? 1.0 : -1.0 for iK in 1:NI for iV in 1:NV]
            R3_op = Diagonal(r3_diag)
            sgn_R1 = isodd(I_tot - round(Int, sys.j_p + sys.j_n)) ? -1.0 : 1.0
            R1_op = sgn_R1 .* kron(Iop.Pflip, kron(Jp.Pflip, Jn.Pflip))
            I_full = Matrix{Float64}(I, NI * NV, NI * NV)
            P_D2 = 0.25 .* (I_full .+ Matrix(R3_op)) * (I_full .+ R1_op)

            @test norm(P_D2 * P_D2 - P_D2, Inf) < 1e-14
            @test norm(H_full * P_D2 - P_D2 * H_full, Inf) < 1e-12

            U_full = zeros(Float64, NI * NV, sys.n_d2)
            U_full[sys.keep, :] .= sys.U_phys
            @test norm(U_full * transpose(U_full) - P_D2, Inf) < 1e-14
            @test norm(transpose(U_full) * H_full * U_full - sys.H_D2, Inf) < 1e-12

            # Hodge duality: E(gamma, +kp, -kn) == E(60 - gamma, -kp, +kn) with A2 <-> A3
            sys_dual = build_prm_2p_d2_system(I_tot, (A1, A3, A2), 60.0 - gamma_deg, -kappa, +kappa, g_np)
            ev_orig = eigvals(Symmetric(sys.H_D2))
            ev_dual = eigvals(Symmetric(sys_dual.H_D2))
            @test maximum(abs.(ev_orig .- ev_dual)) < 1e-12

            # Exact +1 eigen-sector equality against full 144*(2I+1) Hamiltonian at I = 9
            if I_tot == 9
                shift = max(50.0, 2.0 * norm(H_full, Inf))
                H_shifted = 0.5 .* (P_D2 * H_full * P_D2 + (P_D2 * H_full * P_D2)') + shift * (I_full - P_D2)
                ev_full_plus = eigvals(Symmetric(H_shifted))[1:sys.n_d2]
                @test maximum(abs.(ev_full_plus .- ev_orig)) < 1e-11
            end
        end
    end

    @testset "3. Stage 3 SVD-Free Whitening Ill-Conditioned & Boundary Probe" begin
        for fname in ("gb10_gcm_whitening_invsqrt_ozaki2.jl", "ozaki2_drazin_pinv.jl")
            txt = read(joinpath(ROOT_DIR, fname), String)
            @test !occursin(r"\bdgesdd\b|\bsvd\s*\(|\bsvdvals\s*\(", txt)
        end
        let txt = read(joinpath(ROOT_DIR, "MajoranaQGTDiagnostics.jl"), String)
            wh_block = join(split(txt, '\n')[67:405], '\n')
            @test !occursin(r"\bdgesdd\b|\bsvd\s*\(|\bsvdvals\s*\(|\beigen\s*\(", wh_block)
        end

        rng = MersenneTwister(13403)

        # 3a. Physical GCM condition number kappa = 20 -> ComplexF64 machine-precision floor (<= 2e-15)
        n20, r20 = 16, 12
        Q20 = Matrix(qr(randn(rng, ComplexF64, n20, n20)).Q)
        lams20 = vcat(exp.(range(log(1.0), log(1.0 / 20.0); length=r20)), [1e-13, 0.0, 0.0, 0.0])
        N20 = 0.5 .* (Q20 * Diagonal(lams20) * Q20' .+ (Q20 * Diagonal(lams20) * Q20')')
        Qk20 = Q20[:, 1:r20]
        Pref20 = 0.5 .* (Qk20 * Qk20' .+ (Qk20 * Qk20')')
        wops20 = svd_free_whitening_operators(N20; norm_cut=1e-10, tol=1e-15, use_gpu=false)
        @test norm(wops20.P_kept - Pref20) / norm(Pref20) < 1e-13
        @test norm(wops20.W * wops20.N_kept * wops20.W - wops20.P_kept) / norm(wops20.P_kept) <= 2e-15

        # 3b. Ill-conditioned kappa = 1e4 + spurious {1e-12, 1e-13, 0} -> bounded by IEEE-754 kappa*eps floor (<= 1e-12)
        n = 16
        lams_kept = vcat([1.0, 0.25, 0.05, 1e-2, 1e-3, 5e-4, 1e-4], collect(range(0.5, 0.01; length=5)))
        lams_spur = [1e-12, 1e-13, 0.0, 0.0]
        lams_all = vcat(lams_kept, lams_spur)
        Q = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
        N = 0.5 .* (Q * Diagonal(lams_all) * Q' .+ (Q * Diagonal(lams_all) * Q')')
        Q_kept = Q[:, 1:length(lams_kept)]
        P_ref = 0.5 .* (Q_kept * Q_kept' .+ (Q_kept * Q_kept')')

        wops = svd_free_whitening_operators(N; norm_cut=1e-8, tol=1e-15, use_gpu=false)
        @test norm(wops.P_kept - P_ref) / norm(P_ref) < 1e-12
        @test norm(wops.W * wops.N_kept * wops.W - wops.P_kept) / norm(wops.P_kept) <= 1e-12

        # 3c. Boundary norm_cut = 1e-12 with spurious eigenvalue == 1e-12 -> must reject spurious mode (tr(P_kept) == 4.0)
        lams_b = vcat([1.0, 1e-2, 1e-3, 1e-4], [1e-12, 0.0, 0.0, 0.0])
        Qb = Matrix(qr(randn(rng, ComplexF64, 8, 8)).Q)
        Nb = 0.5 .* (Qb * Diagonal(lams_b) * Qb' .+ (Qb * Diagonal(lams_b) * Qb')')
        Qkb = Qb[:, 1:4]
        Pref_b = 0.5 .* (Qkb * Qkb' .+ (Qkb * Qkb')')
        wops_b = svd_free_whitening_operators(Nb; norm_cut=1e-12, tol=1e-15, use_gpu=false)
        @test abs(real(tr(wops_b.P_kept)) - 4.0) < 1e-10
        @test norm(wops_b.P_kept - Pref_b) / norm(Pref_b) < 1e-12
        @test norm(wops_b.W * wops_b.N_kept * wops_b.W - wops_b.P_kept) / norm(wops_b.P_kept) <= 1e-12

        # 3d. Bug 2 regression: gb10_singular_invsqrt across kappa = 10, 100, 1000, 10000 (+ spurious 1e-12)
        GC.gc()
        cuda_functional = false
        has_gpu = if get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1"
            false
        else
            try
                include(joinpath(ROOT_DIR, "gb10_gcm_whitening_invsqrt_ozaki2.jl"))
                if CUDA.functional()
                    cuda_functional = true
                    try
                        CUDA.CuContext(CUDA.CuDevice(0))
                    catch
                    end
                    CUDA.zeros(Float64, 2, 2)
                    true
                else
                    false
                end
            catch e
                cuda_functional && rethrow(e)
                false
            end
        end
        if cuda_functional
            @test has_gpu
        end
        if has_gpu
            n32 = 32
            Q32 = Matrix(qr(randn(rng, n32, n32)).Q)
            Qk32 = Q32[:, 1:20]
            P32_ref = 0.5 .* (Qk32 * Qk32' .+ (Qk32 * Qk32')')
            for (kap, err_tol) in ((10.0, 2e-15), (100.0, 5e-14), (1000.0, 5e-13), (10000.0, 1e-12))
                lams_g = vcat([1.0, 1.0 / kap], collect(range(0.8, max(0.02, 1.0 / kap); length=18)))
                Nk_g = 0.5 .* (Qk32 * Diagonal(lams_g) * Qk32' .+ (Qk32 * Diagonal(lams_g) * Qk32')')
                res_g = Base.invokelatest(
                    gb10_singular_invsqrt,
                    Base.invokelatest(CUDA.CuMatrix{Float64}, Nk_g);
                    use_crt=false, tol=1e-15,
                    P_ref=Base.invokelatest(CUDA.CuMatrix{Float64}, P32_ref),
                )
                @test res_g.converged
                @test !isnan(res_g.ref_rel_err) && !isinf(res_g.ref_rel_err)
                @test res_g.ref_rel_err <= err_tol
                @test res_g.proj_idem <= err_tol
            end
            lams_gsp = vcat([1.0, 1e-4], collect(range(0.8, 0.02; length=18)), [1e-12, 0.0])
            Qk_gsp = Q32[:, 1:22]
            N_gsp = 0.5 .* (Qk_gsp * Diagonal(lams_gsp) * Qk_gsp' .+ (Qk_gsp * Diagonal(lams_gsp) * Qk_gsp')')
            res_gsp = Base.invokelatest(
                gb10_singular_invsqrt,
                Base.invokelatest(CUDA.CuMatrix{Float64}, N_gsp);
                use_crt=false, tol=1e-15,
                P_ref=Base.invokelatest(CUDA.CuMatrix{Float64}, P32_ref),
            )
            @test res_gsp.converged
            @test !isnan(res_gsp.ref_rel_err) && res_gsp.ref_rel_err <= 1e-12
        end
    end

    @testset "4. Stage 4 Majorana Aplanarity & Berry Phase Probe" begin
        rng = MersenneTwister(13404)

        # 4a. 50 random permutations of 2I = 30 stars (I = 15)
        I_spin = 15
        cK = ComplexF64[
            exp(-(m / 5.0)^2) * exp(0.35im * m) + 0.4 * (isodd(m + I_spin) ? 1.0im : -1.0) * exp(-((m - 5) / 3.5)^2)
            for m in -I_spin:I_spin
        ]
        cK ./= norm(cK)
        stars30 = majorana_stars(I_spin, cK).stars_S2
        @test length(stars30) == 30
        ap0 = majorana_aplanarity(stars30)
        @test ap0.chi_Maj > 1e-3 && !ap0.is_planar
        for _ in 1:50
            ap_p = majorana_aplanarity(stars30[randperm(rng, 30)])
            @test abs(ap_p.chi_Maj - ap0.chi_Maj) < 1e-14
            @test abs(ap_p.signed_ordered_sum - ap0.signed_ordered_sum) < 1e-14
        end

        # 4b. Degenerate & antipodal coplanar stars
        deg_stars = vcat(
            fill((0.0, 0.0, 1.0), 10),
            fill((0.0, 0.0, -1.0), 10),
            fill((1.0, 0.0, 0.0), 5),
            fill((-1.0, 0.0, 0.0), 5),
        )
        ap_deg = majorana_aplanarity(deg_stars)
        @test ap_deg.chi_Maj < 1e-26 && ap_deg.is_planar

        # 4c. Rotated great-circle stars in 10 arbitrary 3D planes
        for trial in 1:10
            R3 = Matrix(qr(randn(rng, 3, 3)).Q)
            gc_stars = NTuple{3,Float64}[]
            for k in 1:30
                ph = 2.0 * pi * (k - 0.17 * trial) / 30.0
                v = R3 * [cos(ph), sin(ph), 0.0]
                push!(gc_stars, (v[1], v[2], v[3]))
            end
            ap_gc = majorana_aplanarity(gc_stars)
            @test ap_gc.chi_Maj < 1e-26 && ap_gc.is_planar
        end

        # 4d. Random U(1) local gauge phases on 2-band planar-barrier loop
        berry_base = chiral_berry_holonomy(n_theta=128)
        @test abs(berry_base.gamma_berry - pi) < 1e-13
        for _ in 1:20
            phases = exp.(1.0im .* (2.0 * pi .* rand(rng, length(berry_base.states))))
            gauged = [phases[i] .* berry_base.states[i] for i in eachindex(phases)]
            b_g = chiral_berry_holonomy(gauged)
            @test abs(b_g.gamma_berry - pi) < 1e-13
        end
    end

end
