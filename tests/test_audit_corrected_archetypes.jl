#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_audit_corrected_archetypes.jl
========================================
Black-box acceptance and regression test suite for the audited and corrected
mathematical archetypes in Areas 1, 2, and 3 (`AuditCorrectedArchetypes.jl`).

Verifies both:
  1. The `AuditCorrectedArchetypes` module entrypoints and `run_all_checks()`
  2. Independent numerical and algebraic checks (< 1e-12) for every
     counterexample, obstruction, and corrected positive theorem in SPEC.md.

Run:
  /home/goutev/.local/bin/julia /home/goutev/ge64-model/tests/test_audit_corrected_archetypes.jl
=#

using Test
using LinearAlgebra
using Random
using Statistics
using Printf

const ROOT_DIR = dirname(@__DIR__)

include(joinpath(ROOT_DIR, "AuditCorrectedArchetypes.jl"))
using .AuditCorrectedArchetypes

# Helper to assert a module check entrypoint succeeds whether it returns Bool or a NamedTuple
function assert_check_ok(res)
    if res isa Bool
        @test res
    elseif res isa NamedTuple
        @test !isempty(res)
        for (k, v) in pairs(res)
            if v isa Bool
                @test v
            end
        end
    else
        @test res !== nothing
    end
end

# Independent helpers for black-box verification
comm(A, B) = A * B - B * A
anticomm(A, B) = A * B + B * A

function stereo_s2(z::ComplexF64)
    r2 = abs2(z)
    denom = 1.0 + r2
    return (2.0 * real(z) / denom, 2.0 * imag(z) / denom, (r2 - 1.0) / denom)
end

function count_partitions(n::Int)
    n < 0 && return 0
    dp = zeros(Int, n + 1)
    dp[1] = 1
    for k in 1:n
        for s in k:n
            dp[s + 1] += dp[s - k + 1]
        end
    end
    return dp[n + 1]
end

@testset "Audit-Corrected Mathematical Archetypes Suite" begin

    # -----------------------------------------------------------------------
    # Module Top-Level Contract (SPEC Section 5)
    # -----------------------------------------------------------------------
    @testset "0. AuditCorrectedArchetypes Module API Contract" begin
        @test AuditCorrectedArchetypes.run_all_checks(; verbose=false) === true

        a1_kill = AuditCorrectedArchetypes.verify_surprisal_killing_obstructions()
        assert_check_ok(a1_kill)
        @test a1_kill.nilpotent_lie_self_err < 1e-12
        @test a1_kill.shear_sym_noncentral_norm > 1.0
        @test a1_kill.shear_killing_metric_violation > 0.5
        @test a1_kill.scalar_killing_res < 1e-12
        @test a1_kill.scalar_sym_norm > 1.0
        @test a1_kill.singular_det == 0.0
        @test a1_kill.singular_nonfaithful_tr < 1e-12
        @test a1_kill.rho_eq_D_neg1_err < 1e-12
        @test a1_kill.kms_max_err < 1e-12
        @test a1_kill.killing_cent_res < 1e-12
        @test a1_kill.killing_skew_res < 1e-12
        @test a1_kill.diag_noncent_metric_violation > 0.5

        a1_dsz = AuditCorrectedArchetypes.verify_dsz_and_two_sheet_capacitor()
        assert_check_ok(a1_dsz)
        @test abs(a1_dsz.omega_frac - 0.5) < 1e-12
        @test a1_dsz.frac_holonomy_plus1_err < 1e-12
        @test a1_dsz.holonomy_int_err < 1e-12
        @test a1_dsz.witten_max_err < 1e-12
        @test a1_dsz.antipodal_err < 1e-12
        @test a1_dsz.net_charge_err < 1e-12
        @test a1_dsz.cp1_residue_err < 1e-12
        @test a1_dsz.sheet_antisym_err < 1e-12
        @test a1_dsz.kl_deficit > 0.05
        @test a1_dsz.kl_self_err < 1e-12

        a2_ym = AuditCorrectedArchetypes.verify_ym_banks_zaks_and_landau()
        assert_check_ok(a2_ym)
        @test a2_ym.b0_su3_nf17 < 0.0
        @test a2_ym.b0_su3_nf12 > 0.0 && a2_ym.b1_su3_nf12 < 0.0
        @test a2_ym.beta_at_star_err < 1e-12
        @test a2_ym.beta_below_star < 0.0 && a2_ym.beta_above_star > 0.0
        @test a2_ym.domain_match
        @test a2_ym.landau_denom_err < 1e-12

        a2_col = AuditCorrectedArchetypes.verify_colimit_gap_obstructions()
        assert_check_ok(a2_col)
        @test a2_col.collapse_all_pos && a2_col.collapse_final < 1e-12
        @test a2_col.iota_iso_err < 1e-12
        @test a2_col.rayleigh_range_err < 1e-12
        @test a2_col.perp_zero_mode_rq < 1e-12
        @test a2_col.fullspace_min_rq >= 0.7 - 1e-12
        @test a2_col.max_trans_at_small_g < 1e-12
        @test a2_col.min_uniform_delta >= a2_col.delta0 - 1e-12
        @test a2_col.mellin_det_err < 1e-12
        @test a2_col.mellin_mul_err < 1e-12
        @test a2_col.mellin_shear_comm_norm > 1.0

        a3_pol = AuditCorrectedArchetypes.verify_rectangular_polar_and_sylvester()
        assert_check_ok(a3_pol)
        @test a3_pol.nonherm_sq_err < 1e-12 && a3_pol.nonherm_hb_diff > 2.0
        @test a3_pol.partial_iso_err < 1e-12 && a3_pol.partial_hb_diff > 0.5
        @test a3_pol.rect_iso_err < 1e-12 && a3_pol.rect_hb_err < 1e-12
        @test a3_pol.rect_hf_det_abs < 1e-12 && a3_pol.rect_hb_det > 0.5
        @test a3_pol.sylvester_charpoly_err < 1e-12
        @test a3_pol.sylvester_eig_err < 1e-12
        @test a3_pol.spec_diff > 1.0

        a3_part = AuditCorrectedArchetypes.verify_osp_mn_partitions_and_stabilizer()
        assert_check_ok(a3_part)
        @test a3_part.m1_disagrees_all && a3_part.m2_agrees_all && a3_part.m3_disagrees_all
        @test a3_part.sigma_x_unitary_err < 1e-12
        @test a3_part.distinct_comm_violation > 1.0
        @test a3_part.degenerate_comm_err < 1e-12

        a3_ort = AuditCorrectedArchetypes.verify_ortic_central_vs_noncentral()
        assert_check_ok(a3_ort)
        @test a3_ort.central_Z_eq_I_err < 1e-12
        @test a3_ort.central_comm_err < 1e-12
        @test a3_ort.noncentral_Z_norm > 1.0 && a3_ort.noncentral_comm_norm > 1.0
        @test a3_ort.noncentral_exact_id_err < 1e-12
        @test a3_ort.comm_identity_err < 1e-12
        @test a3_ort.susy_majorana_Z_err < 1e-12
        @test a3_ort.susy_majorana_H_err < 1e-12
        @test a3_ort.majorana_split_err < 1e-12
        @test a3_ort.majorana_3x3_split_err < 1e-12

        # Cross-check exported pure algebraic helpers
        @test abs(AuditCorrectedArchetypes.dsz_bracket((1.0, 0.0), (0.0, 0.5)) - 0.5) < 1e-15
        @test abs(AuditCorrectedArchetypes.dsz_bracket(
            AuditCorrectedArchetypes.witten_shift((2.0, 1.0), 0.4),
            AuditCorrectedArchetypes.witten_shift((1.0, 3.0), 0.4)) - 5.0) < 1e-12
        @test norm(collect(AuditCorrectedArchetypes.stereo_s2(0.3 + 0.4im)) .+
                   collect(AuditCorrectedArchetypes.stereo_s2(-1.0 / conj(0.3 + 0.4im)))) < 1e-12
        @test norm(AuditCorrectedArchetypes.mellin_scale_mat(2.5) *
                   AuditCorrectedArchetypes.mellin_scale_mat(0.4) - I) < 1e-12
        @test [AuditCorrectedArchetypes.integer_partition_count(k) for k in 0:5] == [1, 1, 2, 3, 5, 7]
    end

    # -----------------------------------------------------------------------
    # Area 1: Surprisal / Killing / KMS & DSZ / Two-Sheet Capacitor
    # -----------------------------------------------------------------------
    @testset "1. Area 1: Surprisal, Killing Field, KMS & DSZ/Two-Sheet Capacitor" begin

        @testset "A1.1 Surprisal-Killing Obstructions & Exact KMS Identity" begin
            rng = MersenneTwister(202611)

            # Counterexample 1: Nilpotent shear satisfies [N, N] = 0 tautologically
            # yet fails skew-adjointness and centrality of N' + N
            N = [0.0 1.0; 0.0 0.0]
            Z_diag = [1.0 0.0; 0.0 -1.0]
            @test norm(comm(N, N)) < 1e-15
            @test norm(N' + N) > 0.5
            @test norm(comm(N' + N, Z_diag)) > 0.5
            @test norm(comm(N, Z_diag)) > 0.5

            # Counterexample 2: Scalar K = c*I gives ad_K = 0 (IsOperatorialKillingField)
            # yet K' + K = 2c*I != 0
            c_scal = 1.75
            K_scal = c_scal * Matrix{Float64}(I, 2, 2)
            rho_sample = [0.7 0.0; 0.0 0.3]
            for _ in 1:5
                X = randn(rng, 2, 2)
                Y = randn(rng, 2, 2)
                ad_X = comm(K_scal, X)
                ad_Y = comm(K_scal, Y)
                @test norm(ad_X) < 1e-15
                @test abs(tr(rho_sample * ad_X)) < 1e-15
                @test abs(tr(ad_X' * Y) + tr(X' * ad_Y)) < 1e-15
            end
            @test norm(K_scal' + K_scal) > 1.0
            @test abs(tr(K_scal)) > 1.0

            # Counterexample 3: Singular rank-1 density has det = 0, is non-faithful,
            # and has no matrix logarithm exp(-K) = rho0
            rho0 = [1.0 0.0; 0.0 0.0]
            @test abs(det(rho0)) < 1e-15
            A_null = [0.0 1.0; 0.0 0.0]
            @test norm(A_null) > 0.5
            @test abs(tr(rho0 * (A_null' * A_null))) < 1e-15
            for _ in 1:10
                K_test = randn(rng, 2, 2)
                E_test = exp(-K_test)
                @test abs(det(E_test) - exp(-tr(K_test))) < 1e-12
                @test det(E_test) > 0.0
                @test norm(E_test - rho0) > 1e-6
            end

            # Counterexample 4: General metric G != I: K'*G + G*K = 0 does NOT imply B_G-skewness of ad_K
            G = Diagonal([1.0, 2.0])
            K_g = [0.0 2.0; -1.0 0.0]
            @test norm(K_g' * G + G * K_g) < 1e-15
            X_g = [1.0 0.5; -0.3 0.2]
            Y_g = [0.4 -1.2; 0.7 -0.8]
            bg_skew = tr((comm(K_g, X_g))' * G * Y_g) + tr(X_g' * G * comm(K_g, Y_g))
            @test abs(bg_skew) > 0.1

            # Positive Theorem 1: Exact IsOperatorialKillingField iff on M_2(R)
            # IsOperatorialKillingField(omega_rho, B_1, ad_K) <-> [K, rho] = 0 && K'+K = c*I
            K_good = [1.5 1.0; -1.0 1.5]   # K' + K = 3*I (central), trace != 0
            rho_comm = [0.6 0.2; -0.2 0.4] # commutes with K_good? Check:
            # Build rho explicitly in commutant of K_good: a*I + b*K_good
            rho_good = 0.5 * Matrix{Float64}(I, 2, 2) + 0.1 * (K_good - 1.5 * I)
            @test norm(comm(K_good, rho_good)) < 1e-14
            @test norm((K_good' + K_good) - 3.0 * I) < 1e-14
            for _ in 1:10
                X = randn(rng, 2, 2)
                Y = randn(rng, 2, 2)
                ad_X = comm(K_good, X)
                ad_Y = comm(K_good, Y)
                @test abs(tr(rho_good * ad_X)) < 1e-12
                @test abs(tr(ad_X' * Y) + tr(X' * ad_Y)) < 1e-12
            end
            # Adding tr(K) == 0 enforces K' + K == 0
            K_traceless = K_good - 0.5 * tr(K_good) * I
            @test abs(tr(K_traceless)) < 1e-14
            @test norm(K_traceless' + K_traceless) < 1e-14

            # Positive Theorem 2: Exact finite-dimensional KMS trace cyclicity
            for m in (0, 1, 3)
                n = m + 2
                p = rand(rng, n) .+ 0.2
                p ./= sum(p)
                rho = Diagonal(p)
                K_diag = Diagonal(-log.(p))
                D(t) = Diagonal(exp.(t .* diag(K_diag)))
                @test norm(D(-1.0) - rho) < 1e-12
                for t in (-0.7, 0.0, 0.45, 1.3)
                    A = randn(rng, n, n)
                    B = randn(rng, n, n)
                    lhs = tr(rho * A * (D(t) * B * D(-t)))
                    rhs = tr(rho * (D(t + 1.0) * B * D(-(t + 1.0))) * A)
                    @test abs(lhs - rhs) < 1e-12
                end
            end
        end

        @testset "A1.2 DSZ Dyons on CP^1 & Balanced Two-Sheet Capacitor" begin
            dsz(q1, g1, q2, g2) = q1 * g2 - q2 * g1

            # Counterexample 1: Fractional DSZ pairing breaks U(1) holonomy single-valuedness
            omega_frac = dsz(1.0, 0.0, 0.0, 0.5)
            @test abs(omega_frac - 0.5) < 1e-15
            holo_frac = exp(2.0 * pi * im * omega_frac)
            @test abs(holo_frac - (-1.0 + 0.0im)) < 1e-12
            @test abs(holo_frac - 1.0) > 1.5

            # Positive Theorem 1: Integer DSZ pairing <=> exp(2π i Ω) = 1 + Witten θ-shift invariance
            for n_int in (-3, -1, 0, 1, 2, 5)
                omega_int = dsz(Float64(n_int), 1.0, 0.0, 1.0)
                @test abs(exp(2.0 * pi * im * omega_int) - 1.0) < 1e-12
            end
            for theta in (0.0, 0.37, -1.25, pi)
                q1, g1 = 3.0, 2.0
                q2, g2 = -1.0, 5.0
                q1_s = q1 + (theta / (2 * pi)) * g1
                q2_s = q2 + (theta / (2 * pi)) * g2
                @test abs(dsz(q1_s, g1, q2_s, g2) - dsz(q1, g1, q2, g2)) < 1e-12
            end

            # Counterexample 2: Uncompensated monopole sum on CP^1 obstructs residue=0 at infinity
            unbal_charges = [1.0, 0.5, -0.25]
            @test abs(sum(unbal_charges)) > 0.5

            # Positive Theorem 2: Balanced antipodal twin-sheet punctures on S^2 / CP^1
            stars_plus = ComplexF64[0.4 + 0.3im, -0.7 + 0.2im, 0.1 - 0.85im]
            stars_minus = [-1.0 / conj(z) for z in stars_plus]
            m_charges = Float64[1.0, -0.5, 2.25]
            q_plus = copy(m_charges)
            q_minus = -m_charges

            # Antipodal S^2 inversion under z -> -1/conj(z)
            for (zp, zm) in zip(stars_plus, stars_minus)
                sp = stereo_s2(zp)
                sm = stereo_s2(zm)
                @test abs(norm(collect(sp)) - 1.0) < 1e-12
                @test abs(norm(collect(sm)) - 1.0) < 1e-12
                @test norm(collect(sp) .+ collect(sm)) < 1e-12
            end

            # Net residue sum is zero & large circle contour integral of Majorana log-form vanishes
            @test abs(sum(q_plus) + sum(q_minus)) < 1e-14
            R_big = 20.0
            N_q = 256
            contour_val = 0.0 + 0.0im
            for j in 1:N_q
                phi = 2.0 * pi * (j - 0.5) / N_q
                z = R_big * exp(im * phi)
                dz = (2.0 * pi * im / N_q) * z
                f = sum(q_plus[k] / (z - stars_plus[k]) + q_minus[k] / (z - stars_minus[k])
                        for k in eachindex(stars_plus))
                contour_val += f * dz
            end
            @test abs(contour_val) < 1e-12

            # Sheet-swap antisymmetry of capacitor charge asymmetry C(q+, q-) = sum(q+) - sum(q-)
            C_cap(qp, qm) = sum(qp) - sum(qm)
            @test abs(C_cap(q_minus, q_plus) + C_cap(q_plus, q_minus)) < 1e-14

            # Positive two-sheet KL entropy deficit (Gibbs inequality)
            p_dist = [0.5, 0.3, 0.2]
            q_dist = [0.25, 0.45, 0.3]
            kl_pq = sum(p_dist[i] * log(p_dist[i] / q_dist[i]) for i in eachindex(p_dist))
            kl_pp = sum(p_dist[i] * log(p_dist[i] / p_dist[i]) for i in eachindex(p_dist))
            @test kl_pq > 1e-3
            @test abs(kl_pp) < 1e-15
        end
    end

    # -----------------------------------------------------------------------
    # Area 2: Yang-Mills 2-Loop Banks-Zaks, Balaban RG, & Mellin SL(2,R)
    # -----------------------------------------------------------------------
    @testset "2. Area 2: Yang-Mills 2-Loop, Balaban Colimit & Mellin SL(2,R)" begin

        @testset "A2.1 2-Loop SU(Nc) Beta Function, Banks-Zaks & Landau Pole" begin
            # Verify module Caswell-Jones beta coefficients match exact formulas
            for Nc in 2:5, Nf in 0:20
                b0_ref = (11.0 * Nc - 2.0 * Nf) / (3.0 * (4.0 * pi)^2)
                b1_ref = (34.0 * Nc^3 - (10.0 * Nc^2 + 3.0 * (Nc^2 - 1)) * Nf) / (3.0 * Nc * (4.0 * pi)^4)
                @test abs(AuditCorrectedArchetypes.b0_ym_nf(Nc, Nf) - b0_ref) < 1e-14
                @test abs(AuditCorrectedArchetypes.b1_ym_nf(Nc, Nf) - b1_ref) < 1e-14
                for gSq in (0.1, 1.0, 4.5)
                    beta_ref = -2.0 * b0_ref * gSq^2 - 2.0 * b1_ref * gSq^3
                    @test abs(AuditCorrectedArchetypes.beta_2loop_ym(gSq, b0_ref, b1_ref) - beta_ref) < 1e-14
                end
            end

            # Counterexample 1: SU(3), Nf = 17 loses asymptotic freedom (b0 < 0)
            b0_17 = AuditCorrectedArchetypes.b0_ym_nf(3, 17)
            b1_17 = AuditCorrectedArchetypes.b1_ym_nf(3, 17)
            @test b0_17 < 0.0
            @test AuditCorrectedArchetypes.beta_2loop_ym(0.05, b0_17, b1_17) > 0.0

            # Counterexample 2: Banks-Zaks window SU(3), Nf = 12 (b0 > 0, b1 < 0)
            b0_bz = AuditCorrectedArchetypes.b0_ym_nf(3, 12)
            b1_bz = AuditCorrectedArchetypes.b1_ym_nf(3, 12)
            @test b0_bz > 0.0
            @test b1_bz < 0.0
            g_star_sq = -b0_bz / b1_bz
            @test g_star_sq > 0.0
            @test abs(AuditCorrectedArchetypes.beta_2loop_ym(g_star_sq, b0_bz, b1_bz)) < 1e-12
            @test AuditCorrectedArchetypes.beta_2loop_ym(0.5 * g_star_sq, b0_bz, b1_bz) < 0.0
            @test AuditCorrectedArchetypes.beta_2loop_ym(1.5 * g_star_sq, b0_bz, b1_bz) > 0.0

            # Exact domain characterization across Nc, Nf
            for Nc in 2:5, Nf in 0:25
                b0 = AuditCorrectedArchetypes.b0_ym_nf(Nc, Nf)
                b1 = AuditCorrectedArchetypes.b1_ym_nf(Nc, Nf)
                @test (b0 > 1e-15) == (2 * Nf < 11 * Nc)
                @test (b1 >= -1e-15) == (Nf * (13 * Nc^2 - 3) <= 34 * Nc^3)
            end

            # Counterexample 3: IR Landau pole at t = -1 / (2 * b0 * g0Sq)
            b0_su3 = AuditCorrectedArchetypes.b0_ym_nf(3, 0)
            g0_sq = 1.2
            t_pole = -1.0 / (2.0 * b0_su3 * g0_sq)
            @test abs(1.0 + 2.0 * b0_su3 * g0_sq * t_pole) < 1e-14
            g_near_pole = g0_sq / (1.0 + 2.0 * b0_su3 * g0_sq * (t_pole + 1e-6))
            @test g_near_pole > 1e4
        end

        @testset "A2.2 Balaban Collapse, Rayleigh Complement, Flatness & Mellin SL(2,R)" begin
            rng = MersenneTwister(202622)

            # Counterexample 1: Geometric decay c_k = 1/2 gives Δ_n > 0 for every n yet inf_n Δ_n = 0
            c_seq(k) = 0.5
            Delta0 = 1.0
            Delta(n) = (0.5)^n
            for n in 0:30
                prod_c = n == 0 ? 1.0 : prod(c_seq(k) for k in 0:(n - 1))
                @test Delta(n) > 0.0
                @test prod_c * Delta0 <= Delta(n) + 1e-15
            end
            for eps in (1e-2, 1e-5, 1e-10)
                n_small = ceil(Int, -log2(eps)) + 1
                @test Delta(n_small) < eps
            end

            # Counterexample 2: Isometric Rayleigh transport bounds range(ι) only; orthogonal complement can be massless
            iota = reshape([1.0, 0.0], 2, 1)
            @test norm(iota' * iota - [1.0;;]) < 1e-15
            Op1 = [1.0;;]
            Op2 = Diagonal([1.0, 0.0])
            for x in (-2.0, -0.5, 1.3)
                v_sub = iota * [x]
                @test abs(dot([x], Op1 * [x]) - dot(v_sub, Op2 * v_sub)) < 1e-14
                @test dot(v_sub, Op2 * v_sub) >= 1.0 * norm(v_sub)^2 - 1e-14
            end
            v_perp = [0.0, 1.0]
            @test norm(iota' * v_perp) < 1e-15
            @test abs(dot(v_perp, Op2 * v_perp)) < 1e-15

            # Counterexample 3: Non-perturbative flatness of exp(-c / g^2) beyond all orders in g^2
            c_dt = 0.5
            for p in 0:6
                vals = [gSq^(-p) * exp(-c_dt / gSq) for gSq in (1e-1, 1e-2, 1e-3, 1e-4)]
                @test issorted(reverse(vals))
                @test vals[end] < 1e-12
            end

            # Positive Theorem 1: Uniform colimit gap when c_k >= 1 or summable deficit sum(1 - c_k) < 1
            c_summable(k) = 1.0 - 0.25 * 0.5^k  # sum(1 - c_k) = 0.5 < 1
            delta_inf = 0.0
            let prod_val = 1.0
                for k in 0:60
                    prod_val *= c_summable(k)
                end
                delta_inf = prod_val * Delta0
            end
            @test delta_inf > 0.3
            let prod_k = 1.0
                for n in 0:40
                    @test prod_k * Delta0 >= delta_inf - 1e-14
                    prod_k *= c_summable(n)
                end
            end

            # Positive Theorem 2: Full-space orthogonal decomposition gap
            Delta1 = 0.8
            Delta_perp = 0.5
            Op2_full = Diagonal([Delta1, Delta_perp])
            for _ in 1:10
                v = randn(rng, 2)
                @test dot(v, Op2_full * v) >= min(Delta1, Delta_perp) * dot(v, v) - 1e-14
            end

            # Positive Theorem 3: SL(2, R) Mellin scaling matrix subgroup
            mellin(u) = [u 0.0; 0.0 1.0 / u]
            shear = [1.0 1.0; 0.0 1.0]
            for (u, v) in ((0.5, 3.0), (2.25, 0.4), (7.0, 1.0 / 7.0))
                Du = mellin(u)
                Dv = mellin(v)
                @test abs(det(Du) - 1.0) < 1e-12
                @test norm(Du * Dv - mellin(u * v)) < 1e-12
            end
            @test norm(comm(mellin(2.0), shear)) > 1.0
        end
    end

    # -----------------------------------------------------------------------
    # Area 3: Drissi-Saidi (2023) OSp(2M|2N) Super-TBM Audits
    # -----------------------------------------------------------------------
    @testset "3. Area 3: Drissi-Saidi Polar/Sylvester, P(M)*P(N) & Central ORTIC" begin

        @testset "A3.1 Rectangular Polar Factorization, Sylvester Shift & Non-Isospectrality" begin
            rng = MersenneTwister(202631)
            hb_rect(q) = q' * q
            hf_rect(q, Z) = q * Z * q'

            # Counterexample 1: Non-Hermitian square root R^2 = -I gives hb(R) = R'*R = +I != R^2
            R_skew = ComplexF64[0.0 1.0; -1.0 0.0]
            @test norm(R_skew * R_skew + I) < 1e-14
            @test norm(hb_rect(R_skew) - Matrix{ComplexF64}(I, 2, 2)) < 1e-14
            @test norm(hb_rect(R_skew) - R_skew * R_skew) > 1.5

            # Counterexample 2: Partial isometry V (V*V'*V = V) with V'*V != I fails hb(V) = I
            V_part = ComplexF64[1.0 0.0; 0.0 0.0]
            @test norm(V_part * V_part' * V_part - V_part) < 1e-14
            @test norm(V_part' * V_part - I) > 0.5
            @test norm(hb_rect(V_part * Matrix{ComplexF64}(I, 2, 2)) - I) > 0.5

            # Counterexample 3: Rectangular 3x2 isometry V'*V = I_2 -> hb(V*R) = D, yet V*V' != I_3 and det(hf) = 0
            V_rect = ComplexF64[1.0 0.0; 0.0 1.0; 0.0 0.0]
            @test norm(V_rect' * V_rect - Matrix{ComplexF64}(I, 2, 2)) < 1e-14
            P_proj = V_rect * V_rect'
            @test norm(P_proj * P_proj - P_proj) < 1e-14
            @test norm(P_proj - Matrix{ComplexF64}(I, 3, 3)) > 0.5

            R_herm = ComplexF64[2.0 0.5im; -0.5im 1.5]
            D_psd = R_herm * R_herm
            Z2 = Diagonal(ComplexF64[1.0, -1.0])
            q_rect = V_rect * R_herm
            @test norm(hb_rect(q_rect) - D_psd) < 1e-12
            @test abs(det(hf_rect(q_rect, Z2))) < 1e-12

            # Counterexample 4: hf(q, Z) and hb(q) are NOT isospectral
            q_id = Matrix{ComplexF64}(I, 2, 2)
            hb_id = hb_rect(q_id)
            hf_id = hf_rect(q_id, Z2)
            @test abs(det(hb_id) - 1.0) < 1e-14
            @test abs(det(hf_id) - (-1.0)) < 1e-14
            @test norm(sort(real.(eigvals(Hermitian(hb_id)))) - [1.0, 1.0]) < 1e-12
            @test norm(sort(real.(eigvals(Hermitian(hf_id)))) - [-1.0, 1.0]) < 1e-12

            # Positive Theorem 1: General rectangular polar theorem
            for (K, M) in ((3, 2), (5, 3), (4, 4))
                Q_full = Matrix(qr(randn(rng, ComplexF64, K, K)).Q)
                V_iso = Q_full[:, 1:M]
                @test norm(V_iso' * V_iso - Matrix{ComplexF64}(I, M, M)) < 1e-12
                A_rand = randn(rng, ComplexF64, M, M)
                R_h = 0.5 * (A_rand + A_rand')
                D_h = R_h * R_h
                @test norm(hb_rect(V_iso * R_h) - D_h) < 1e-12
            end

            # Positive Theorem 2: Rectangular Sylvester characteristic polynomial shift
            # charpoly(hfRect(q, Z)) = λ^(K - M) * charpoly(Z * hbRect(q))
            for (K, M) in ((3, 2), (5, 2), (6, 4), (4, 4))
                q_r = randn(rng, ComplexF64, K, M)
                Z_m = randn(rng, ComplexF64, M, M)
                Hf = hf_rect(q_r, Z_m)
                ZHb = Z_m * hb_rect(q_r)
                for lam in (-2.3 + 0.4im, 0.75 - 1.1im, 3.1 + 0.0im)
                    lhs = det(lam * Matrix{ComplexF64}(I, K, K) - Hf)
                    rhs = lam^(K - M) * det(lam * Matrix{ComplexF64}(I, M, M) - ZHb)
                    @test abs(lhs - rhs) < 1e-10 * max(1.0, abs(lhs))
                end
                # Positivity of hb vs indefiniteness of hf for Z = diag(+1, ..., -1)
                v_test = randn(rng, ComplexF64, M)
                @test real(dot(v_test, hb_rect(q_r) * v_test)) >= -1e-12
            end
        end

        @testset "A3.2 OSp(2M|2N) Partition Counts P(M)*P(N) vs 2*P(N) & Stabilizer" begin
            @test [count_partitions(n) for n in 0:6] == [1, 1, 2, 3, 5, 7, 11]

            # Counterexample: 2 * P(N) fails whenever M != 2
            for N in 1:6
                pN = count_partitions(N)
                @test count_partitions(1) * pN == pN && count_partitions(1) * pN != 2 * pN
                @test count_partitions(2) * pN == 2 * pN
                @test count_partitions(3) * pN == 3 * pN && count_partitions(3) * pN != 2 * pN
                @test count_partitions(4) * pN == 5 * pN && count_partitions(4) * pN != 2 * pN
            end

            # Degenerate-eigenvalue stabilizer enhancement: U(1)xU(1) ⊊ U(2) and U(2)xU(2) ⊊ U(4)
            lam = 2.75
            H_deg2 = lam * Matrix{ComplexF64}(I, 2, 2)
            sigma_x = ComplexF64[0.0 1.0; 1.0 0.0]
            @test norm(sigma_x' * sigma_x - I) < 1e-14
            @test norm(comm(sigma_x, H_deg2)) < 1e-14
            # Not block-diagonal in U(1)xU(1)
            @test abs(sigma_x[1, 2]) > 0.5 && abs(sigma_x[2, 1]) > 0.5

            H_deg4 = lam * Matrix{ComplexF64}(I, 4, 4)
            swap_22 = kron(sigma_x, Matrix{ComplexF64}(I, 2, 2))
            @test norm(swap_22' * swap_22 - I) < 1e-14
            @test norm(comm(swap_22, H_deg4)) < 1e-14
            @test norm(swap_22[1:2, 3:4]) > 0.5
        end

        @testset "A3.3 Central Clifford ORTIC vs SUSY & Majorana Degeneracy" begin
            rng = MersenneTwister(202633)
            ortic_ham(Qp, Qm) = Qp * Qm + Qm * Qp

            # Counterexample: Central Clifford Qp = sigma_x has Qp^2 = I != 0 YET [H_ortic, Qp] = 0!
            sigma_x = ComplexF64[0.0 1.0; 1.0 0.0]
            Z_central = sigma_x * sigma_x
            H_central = ortic_ham(sigma_x, sigma_x)
            @test norm(Z_central - Matrix{ComplexF64}(I, 2, 2)) < 1e-14
            @test norm(Z_central) > 0.5
            @test norm(H_central - 2.0 * Matrix{ComplexF64}(I, 2, 2)) < 1e-14
            @test norm(comm(H_central, sigma_x)) < 1e-14

            # Non-central 3x3 witness where Q^2 != 0 AND [H_ortic, Q] != 0
            Qp3 = ComplexF64[0.0 1.0 0.0; 0.0 0.0 2.0; 0.0 0.0 0.0]
            Qm3 = Qp3'
            H3 = ortic_ham(Qp3, Qm3)
            Z3 = Qp3 * Qp3
            @test norm(Z3) > 0.5
            @test norm(comm(H3, Qp3)) > 0.5
            @test norm(comm(H3, Qp3) - comm(Qm3, Z3)) < 1e-12

            # Positive Theorem 1: Exact commutator identity [H_ortic, Qp] = [Qm, Qp^2] for arbitrary matrices
            for n in (2, 3, 4)
                for _ in 1:5
                    Qp = randn(rng, ComplexF64, n, n)
                    Qm = randn(rng, ComplexF64, n, n)
                    H = ortic_ham(Qp, Qm)
                    Z = Qp * Qp
                    @test norm(comm(H, Qp) - comm(Qm, Z)) < 1e-12
                end
            end

            # Positive Theorem 2: Majorana degeneracy Q = eta1 + i*eta2 (eta_k Hermitian)
            # SUSY case: eta1^2 = eta2^2, {eta1, eta2} = 0 => Q^2 = 0 and H = 2*(eta1^2 + eta2^2) = 4*eta1^2
            eta1_susy = ComplexF64[0.0 1.0; 1.0 0.0]   # sigma_x
            eta2_susy = ComplexF64[0.0 -im; im 0.0]   # sigma_y
            Q_susy = eta1_susy + im * eta2_susy
            H_susy = ortic_ham(Q_susy, Q_susy')
            @test norm(eta1_susy' - eta1_susy) < 1e-14
            @test norm(eta2_susy' - eta2_susy) < 1e-14
            @test norm(eta1_susy^2 - eta2_susy^2) < 1e-14
            @test norm(anticomm(eta1_susy, eta2_susy)) < 1e-14
            @test norm(Q_susy * Q_susy) < 1e-14
            @test norm(H_susy - 2.0 * (eta1_susy^2 + eta2_susy^2)) < 1e-12
            @test norm(H_susy - 4.0 * eta1_susy^2) < 1e-12
            @test norm(comm(H_susy, Q_susy)) < 1e-12

            # Broken degeneracy (ORTIC): Q^2 = (eta1^2 - eta2^2) + i*{eta1, eta2}
            for _ in 1:5
                A1 = randn(rng, ComplexF64, 3, 3); eta1 = 0.5 * (A1 + A1')
                A2 = randn(rng, ComplexF64, 3, 3); eta2 = 0.5 * (A2 + A2')
                Q_m = eta1 + im * eta2
                Z_expected = (eta1^2 - eta2^2) + im * anticomm(eta1, eta2)
                @test norm(Q_m * Q_m - Z_expected) < 1e-12
                H_m = ortic_ham(Q_m, Q_m')
                @test norm(H_m - 2.0 * (eta1^2 + eta2^2)) < 1e-12
            end
        end
    end

end
