#!/usr/bin/env julia
"""
Test Suite for Drissi & Saidi (2023) OSp(2N|2N) Super Topological Matter
=========================================================================

Standalone stdlib-only Test.@testset verification of all 4 mathematical
structures, machine-precision residuals (< 1e-12), Chern numbers, Kato-Bruhat
horizons, and 2 P_{(N)} partition invariants.

Run:
  julia /home/goutev/ge64-model/test_drissi_saidi_osp_super_topological_matter.jl
"""

using LinearAlgebra
using Printf
using Statistics
using Test

include(joinpath(@__DIR__, "drissi_saidi_osp_super_topological_matter.jl"))
using .DrissiSaidiOSpSuperTopologicalMatter

@testset "Drissi & Saidi (2023) OSp(2N|2N) Super Topological Matter" begin
    @testset "Structure 1: OSp(2N|2N) ⊃ SO(2N)×Sp(2N), Berezinian, SHA, ORTIC vs SUSY, Kantor 5-Grading, Majorana" begin
        for N in 1:3
            r = verify_osp_generators(N)
            @test r.dim_so == N * (2N - 1)
            @test r.dim_sp == N * (2N + 1)
            @test r.dim_even == 4 * N^2
            @test r.dim_odd == 4 * N^2
            @test r.max_so_res < 1e-12
            @test r.max_sp_res < 1e-12
            @test r.max_even_str < 1e-12
            @test r.max_even_closure_res < 1e-12
            @test r.max_odd_st_res < 1e-12
            @test r.max_odd_closure_res < 1e-12
        end

        for N in 1:2
            ber = verify_berezinian_suite(N)
            @test ber.osp_inv_res < 1e-12
            @test ber.ber_mul_res < 1e-12
            @test ber.ber_sq_res < 1e-12
            @test ber.real_ber_res < 1e-12
            @test ber.real_schur_det_res < 1e-12
            @test ber.super_jacobi_res < 1e-12
        end

        sha = verify_sha_ortic_susy_kantor_majorana(; N=2, n_max=4)
        @test sha.sha_ccr_res < 1e-12
        @test sha.sha_car_res < 1e-12
        @test sha.sha_maj_car_res < 1e-12
        @test sha.maj_unitary_res < 1e-12
        @test sha.maj_herm_res < 1e-12
        @test sha.maj_split_res < 1e-12

        # Eq. (4.16) ORTIC non-nilpotency & non-commutation vs Eq. (4.17) SUSY
        @test sha.ortic_Z_norm > 0.1
        @test sha.ortic_Z_match_res < 1e-12
        @test sha.ortic_H_comm_norm > 0.1
        @test sha.susy_sq_res < 1e-12
        @test sha.susy_H_comm_res < 1e-12

        # Kantor 5-grading
        @test sha.fock_5grade_res < 1e-12
        @test sha.kantor_eig_res < 1e-12
        @test sha.kantor_quintic_res < 1e-12
    end

    @testset "Structure 2: Algebraic Triplet (Ω, G, J), U(N) Two-of-Three, Cayley, Para-Kähler, QGT" begin
        for N in 1:3
            t_canon = build_triplet(N)
            @test verify_triplet_identities(t_canon).max_res < 1e-12

            # Deterministic non-orthogonal congruence P ∈ GL(2N, ℝ)
            P = Matrix{Float64}(I, 2N, 2N)
            for i in 1:(2N), j in 1:(2N)
                P[i, j] += 0.17 * sin(1.3 * i + 0.7 * j) + (i == j ? 0.4 : 0.0)
            end
            t_noncanon = build_triplet(N; P=P)
            @test verify_triplet_identities(t_noncanon).max_res < 1e-12

            un_c = verify_un_two_of_three_and_cayley(N)
            un_nc = verify_un_two_of_three_and_cayley(N; P=P)
            for u in (un_c, un_nc)
                @test u.un_res < 1e-12
                @test u.cayley_gen_res < 1e-12
                @test u.cayley_triple_res < 1e-12
                @test u.two_of_three_12_res < 1e-12
                @test u.squeeze_ω_res < 1e-12
                @test u.squeeze_g_violation > 0.1
                @test u.squeeze_J_violation > 0.1
            end

            pk = verify_parakahler_and_qgt_bound(N)
            @test pk.pk_sq_res < 1e-12
            @test pk.pk_anticompat_res < 1e-12
            @test pk.pk_skew_res < 1e-12
            @test pk.pk_det_res < 1e-12
            @test pk.min_qgt_margin >= -1e-12
            @test pk.max_qgt_curvature > 0.1
        end
    end

    @testset "Structure 3: Trilinear Supercharge Q_k, Mixed Cancellation, Feshbach Doorway & Zero Modes" begin
        tril = verify_trilinear_mixed_cancellation_fock(; n_max=4)
        @test tril.ccr_res < 1e-12
        @test tril.car_res < 1e-12
        @test tril.mixed_cancel_res < 1e-12
        @test tril.quad_reduction_res < 1e-12
        @test tril.sing_min_eval_b < 1e-12
        @test tril.sing_min_eval_f < 1e-12

        for N in 1:3
            fesh = verify_feshbach_doorway_and_zero_modes(N)
            @test fesh.det_hb_res < 1e-12
            @test fesh.det_hf_res < 1e-12
            @test fesh.det_htot_res < 1e-12
            @test fesh.fesh_b_factor_res < 1e-12
            @test fesh.fesh_b_det_res < 1e-12
            @test fesh.fesh_f_factor_res < 1e-12
            @test fesh.fesh_f_det_res < 1e-12
            @test fesh.null_q_res < 1e-12
            @test fesh.null_hb_res < 1e-12
            @test fesh.null_hf_res < 1e-12
        end
    end

    @testset "Structure 4: Polar Decomposition, 2D Super-TBM, TPC, Kato-Bruhat, Berezinian, & 2 P_{(N)}" begin
        stbm = verify_polar_decomposition_and_2d_supertbm(; L=24)
        @test stbm.max_det_q_res < 1e-12
        @test stbm.max_hb_res < 1e-12
        @test stbm.max_hf_res < 1e-12
        @test stbm.max_polar_recon_res < 1e-12
        @test stbm.max_polar_unitary_res < 1e-12
        @test stbm.max_polar_hb_res < 1e-12
        @test stbm.max_polar_hf_res < 1e-12
        @test stbm.max_n2_polar_hb_res < 1e-12
        @test stbm.max_n2_polar_hf_res < 1e-12
        @test stbm.boson_chern.C_int == 0
        @test stbm.boson_chern.quant_err < 1e-12

        by_M = Dict(s.M => s for s in stbm.sweep)
        @test by_M[-3.0].gapped && by_M[-3.0].C_f == 0
        @test !by_M[-2.0].gapped && by_M[-2.0].min_gap < 1e-12
        @test by_M[-1.0].gapped && abs(by_M[-1.0].C_f) == 1
        @test !by_M[0.0].gapped && by_M[0.0].min_gap < 1e-12
        @test by_M[1.0].gapped && abs(by_M[1.0].C_f) == 1
        @test by_M[1.0].C_f == -by_M[-1.0].C_f
        @test !by_M[2.0].gapped && by_M[2.0].min_gap < 1e-12
        @test by_M[3.0].gapped && by_M[3.0].C_f == 0
        for s in stbm.sweep
            if s.gapped
                @test s.quant_err < 1e-12
            end
        end

        tpc = verify_tpc_symmetries()
        @test tpc.ph_2d_q_res < 1e-12
        @test tpc.ph_2d_hf_res < 1e-12
        @test tpc.tpc_full_q_res < 1e-12
        @test tpc.tpc_full_hf_res < 1e-12

        kato = verify_kato_bruhat_and_berezinian_horizons()
        @test kato.kato_ident_res < 1e-12
        @test kato.kato_overlap_res < 1e-12
        @test [h.inverted_trims for h in kato.horizon_table] == [0, 1, 3, 0]
        for h in kato.horizon_table
            @test h.max_trim_err < 1e-12
        end
        @test kato.max_ber_const_res < 1e-12
        @test kato.ber_zero_at_fermi < 1e-12
        @test kato.ber_pole_inv_at_bose < 1e-7
        @test kato.trim_det_at_M2 < 1e-12

        part = verify_2p_n_partitions_and_subgroups(; N_max=8)
        @test part.counts_2pn == [2, 4, 6, 10, 14, 22, 30, 44]
        @test part.macmahon_match
        @test part.max_embed_unitary_res < 1e-12
        @test part.max_embed_proj_comm_res < 1e-12

        # Report generation verification
        out = run_all_checks(; write_report=true)
        @test isfile(DrissiSaidiOSpSuperTopologicalMatter.REPORT_PATH)
        txt = read(DrissiSaidiOSpSuperTopologicalMatter.REPORT_PATH, String)
        @test endswith(strip(txt), "ALL_DRISSI_SAIDI_OSP_SUPER_TOPOLOGICAL_MATTER_CHECKS_PASSED")
    end
end
