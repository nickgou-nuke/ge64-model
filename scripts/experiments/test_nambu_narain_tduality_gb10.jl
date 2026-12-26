#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
Black-Box Acceptance & Regression Test Suite for Nambu-Narain T-Duality &
Five Corrected Nuclear/CFT Archetypes (GB10)

Tests observable behavior of `NambuNarainTDualityGB10` against SPEC.md and
ORIGINAL_REQUEST.md, covering both positive theorems/identities and negative
counterexamples/obstructions across Archetypes 1-5.

Run:
  julia /home/goutev/ge64-model/test_nambu_narain_tduality_gb10.jl
=#

using Test
using LinearAlgebra

include("nambu_narain_tduality_gb10.jl")
using .NambuNarainTDualityGB10

@testset "Nambu-Narain T-Duality & Five Corrected Archetypes" begin

    # ==========================================================================
    # ARCHETYPE 1: Particle-Hole Duality as Narain O(d,d;Z) Reflection,
    #              HFB Density Audit, 5-Graded Core Patch, & MTV Hodge
    # ==========================================================================
    @testset "Archetype 1: Narain O(d,d;Z), HFB Audit, 5-Grade Patch & MTV Hodge" begin
        @testset "1.1 eta_nambu involution, det (-1)^d, bilinear pairing & J_K intertwiner" begin
            for T in (Int, Rational{BigInt}, Float64)
                eta = eta_nambu(T)
                @test eta == T[0 1; 1 0]
                @test eta * eta == Matrix{T}(I, 2, 2)
                @test transpose(eta) == eta
                @test det(Float64.(eta)) ≈ -1.0 atol=1e-15
            end

            for d in 1:4
                eta_d = eta_nambu_block(d, Int)
                Id = Matrix{Int}(I, d, d)
                @test size(eta_d) == (2d, 2d)
                @test eta_d * eta_d == Matrix{Int}(I, 2d, 2d)
                @test transpose(eta_d) == eta_d
                # O(d,d;Z) membership: eta_d^T * eta_d * eta_d == eta_d
                @test transpose(eta_d) * eta_d * eta_d == eta_d
                @test round(Int, det(Float64.(eta_d))) == (-1)^d
            end

            # (k, w) <-> (w, k) bilinear pairing preservation
            k1, w1 = [3, -2, 5], [-1, 4, 2]
            k2, w2 = [7, 1, -3], [2, -5, 6]
            k1_sw, w1_sw = narain_charge_swap(k1, w1)
            k2_sw, w2_sw = narain_charge_swap(k2, w2)
            @test k1_sw == w1 && w1_sw == k1
            @test narain_bilinear_pairing(k1, w1, k2, w2) ==
                  narain_bilinear_pairing(k1_sw, w1_sw, k2_sw, w2_sw)
            @test narain_bilinear_pairing(k1, w1, k1, w1) == 2 * dot(k1, w1)

            # J_K intertwiner at self-dual radius R = 1
            inter = narain_swap_intertwine(Float64.(k1), Float64.(w1))
            @test inter.intertwine_err < 1e-14
            @test inter.lorentz_norm_diff < 1e-14

            # Negative check: R != 1 breaks the J_K <-> (k, w) <-> (w, k) intertwiner
            L_r, Lt_r = split_charge_to_chiral([2.0, 1.0], [1.0, -3.0]; R=1.7, normalized=true)
            L_sw_r, Lt_sw_r = split_charge_to_chiral([1.0, -3.0], [2.0, 1.0]; R=1.7, normalized=true)
            @test norm(L_sw_r - L_r) > 0.5
            @test norm(Lt_sw_r + Lt_r) > 0.5
        end

        @testset "1.2 Generalized HFB R(rho, kappa) audit & symmetric-kappa counterexample" begin
            # Valid complex HFB projector (Hermitian rho, skew-symmetric kappa, idempotent)
            theta = 0.42
            rho_ok = ComplexF64[sin(theta)^2 0.0; 0.0 sin(theta)^2]
            kap_ok = ComplexF64[0.0 (sin(theta) * cos(theta) * im);
                                -(sin(theta) * cos(theta) * im) 0.0]
            audit_ok = verify_hfb_density_audit(rho_ok, kap_ok)
            @test audit_ok.ph_star_err < 1e-14
            @test audit_ok.ph_transpose_diff < 1e-14
            @test audit_ok.herm_err < 1e-14
            @test audit_ok.rho_herm_err < 1e-14
            @test audit_ok.kappa_skew_err < 1e-14
            @test audit_ok.idem_err < 1e-14
            @test audit_ok.block1_idem_err < 1e-14
            @test audit_ok.block2_idem_err < 1e-14

            # Explicit symmetric-kappa counterexample:
            # eta*R*eta == I - conj(R) STILL holds, while eta*R*eta != I - transpose(R) and R' != R
            bad_sym = hfb_non_skew_counterexample()
            @test bad_sym.ph_star_err < 1e-14
            @test bad_sym.rho_herm_err < 1e-14
            @test bad_sym.kappa_skew_err > 0.5
            @test bad_sym.ph_transpose_diff > 0.5
            @test bad_sym.herm_err > 0.5

            # Non-Hermitian rho with skew-symmetric kappa:
            # eta*R*eta == I - conj(R) holds unconditionally, while R' != R and eta*R*eta != I - R^T
            rho_nonherm = ComplexF64[0.3 + 0.25im 0.1; 0.4 0.7 - 0.1im]
            kap_skew = ComplexF64[0.0 0.2 - 0.15im; -0.2 + 0.15im 0.0]
            bad_rho = verify_hfb_density_audit(rho_nonherm, kap_skew)
            @test bad_rho.ph_star_err < 1e-14
            @test bad_rho.kappa_skew_err < 1e-14
            @test bad_rho.rho_herm_err > 0.2
            @test bad_rho.herm_err > 0.2
            @test bad_rho.ph_transpose_diff > 0.2

            # Non-idempotent Hermitian HFB state: violates rho^2 - kappa*conj(kappa) == rho
            rho_nonidem = ComplexF64[0.4 0.05im; -0.05im 0.4]
            bad_idem = verify_hfb_density_audit(rho_nonidem, kap_skew)
            @test bad_idem.ph_star_err < 1e-14
            @test bad_idem.herm_err < 1e-14
            @test bad_idem.ph_transpose_diff < 1e-14
            @test bad_idem.idem_err > 0.1
            @test bad_idem.block1_idem_err > 0.1 || bad_idem.block2_idem_err > 0.1

            # Real orthogonal Bogoliubov invariance
            rho_r = [sin(0.35)^2 0.0; 0.0 sin(0.35)^2]
            kap_r = [0.0 sin(0.35)*cos(0.35); -sin(0.35)*cos(0.35) 0.0]
            R_r = nambu_hfb_density(rho_r, kap_r)
            O1 = [cos(0.5) -sin(0.5); sin(0.5) cos(0.5)]
            O2 = [cos(0.9) sin(0.9); -sin(0.9) cos(0.9)]
            W_orth = orthogonal_bogoliubov_matrix(O1, O2)
            eta4 = eta_nambu_block(2, Float64)
            @test norm(W_orth' * W_orth - I) < 1e-14
            @test norm(W_orth * eta4 - eta4 * W_orth) < 1e-14
            R_orth = W_orth * R_r * W_orth'
            @test norm(R_orth^2 - R_orth) < 1e-14
            @test norm(R_orth' - R_orth) < 1e-14
            @test norm(eta4 * R_orth * eta4 - (I - R_orth)) < 1e-14

            # Complex unitary Bogoliubov invariance: W = [U conj(V); V conj(U)]
            # With diagonal U = diag(cos a e^{i phi1}, cos a e^{i phi2}),
            # V = [0 sin a e^{i psi}; -sin a e^{i psi} 0] satisfies U'U + V'V = I and U^T V + V^T U = 0
            a = 0.37
            U_bog = Diagonal([cos(a) * exp(0.2im), cos(a) * exp(-0.4im)]) |> Matrix
            V_bog = ComplexF64[0.0 (sin(a) * exp(0.3im)); -(sin(a) * exp(0.3im)) 0.0]
            # For U^T V + V^T U == 0, diagonal entries of U must have opposite or symmetric relation:
            # Actually U^T V = [0, u1*v12; -u2*v12, 0], so (U^T V) + (U^T V)^T = [0, (u1 - u2)*v12; (u1-u2)*v12, 0] == 0 iff u1 == u2!
            u0 = cos(a) * exp(0.25im)
            U_bog = ComplexF64[u0 0.0; 0.0 u0]
            W_cx = complex_bogoliubov_matrix(U_bog, V_bog)
            @test norm(W_cx' * W_cx - I) < 1e-14
            @test norm(W_cx * ComplexF64.(eta4) * transpose(W_cx) - ComplexF64.(eta4)) < 1e-14
            @test norm(ComplexF64.(eta4) * conj.(W_cx) * ComplexF64.(eta4) - W_cx) < 1e-14
            R_ok = nambu_hfb_density(rho_ok, kap_ok)
            R_cx = W_cx * R_ok * W_cx'
            @test norm(R_cx' - R_cx) < 1e-14
            @test norm(R_cx^2 - R_cx) < 1e-14
            @test norm(ComplexF64.(eta4) * R_cx * ComplexF64.(eta4) - (I - conj.(R_cx))) < 1e-14
            @test norm(ComplexF64.(eta4) * R_cx * ComplexF64.(eta4) - (I - transpose(R_cx))) < 1e-14
        end

        @testset "1.3 5-graded core patch P_+ <-> P_- swap" begin
            # Non-diagonal rotated tripotent frame in M_4(R) with nontrivial P_0
            Q = qr([1.0 2.0 -1.0 0.5;
                    0.3 -1.2 2.1 1.0;
                    -0.7 0.8 1.5 -1.1;
                    1.2 0.4 -0.6 2.3]).Q |> Matrix
            P_p = Q * Diagonal([1.0, 0.0, 0.0, 0.0]) * Q'
            P_m = Q * Diagonal([0.0, 1.0, 0.0, 0.0]) * Q'
            X4 = [1.2 -0.5 2.1 0.3;
                  0.8 3.4 -1.1 0.9;
                  -2.0 0.6 1.7 -0.4;
                  0.5 1.3 -0.9 2.8]
            g5 = tripotent_eta_swap_grades(P_p, P_m, X4)
            @test g5.J_flip_err < 1e-14
            @test g5.recon_err < 1e-14
            @test g5.swap_P1_M1_err < 1e-14
            @test g5.swap_P2_M2_err < 1e-14
            @test g5.fix_0_err < 1e-14
            @test g5.eig_P2_err < 1e-14
            @test g5.eig_P1_err < 1e-14
            @test g5.eig_0_err < 1e-14
            @test g5.eig_M1_err < 1e-14
            @test g5.eig_M2_err < 1e-14
        end

        @testset "1.4 Meyer-ter-Vehn PRM Hodge isospectrality & double sign-flip failure" begin
            for (I_s, j_s, gam, kap) in (
                (3.5, 2.5, 22.0, 0.45),
                (2.5, 3.5, 17.5, 0.72),
                (1.5, 4.5, 41.0, 0.31),
            )
                mtv = verify_meyer_ter_vehn_hodge(; I_spin=I_s, j_spin=j_s,
                                                  gamma_deg=gam, kappa_abs=kap)
                @test mtv.unitary_err < 1e-13
                @test mtv.conj_err < 1e-12
                @test mtv.spec_err < 1e-12
                @test mtv.inertia_swap_err < 1e-14
                # Naive double sign-flip (q=-1, -kappa, pi/3 - gamma) cancels out (-1)*(-kappa)=+kappa
                # and MUST fail to match (q=+1, +kappa, gamma) when gamma != 30 deg
                @test mtv.double_flip_diff > 1e-1
            end

            # High-spin (I=5.5, j=3.5, dim=96, ||H|| ~ 10^2): relative spectral & conjugation error < 1e-13
            mtv_hi = verify_meyer_ter_vehn_hodge(; I_spin=5.5, j_spin=3.5,
                                                 gamma_deg=17.5, kappa_abs=0.72)
            H_hi_norm = norm(build_prm_hamiltonian(5.5, 3.5, deg2rad(17.5), 0.72; q=1).H)
            @test mtv_hi.unitary_err < 1e-13
            @test mtv_hi.conj_err / H_hi_norm < 1e-13
            @test mtv_hi.spec_err / H_hi_norm < 1e-13
            @test mtv_hi.inertia_swap_err < 1e-14
            @test mtv_hi.double_flip_diff > 1e-1

            # Self-dual triaxial point gamma = 30 deg: (+kappa, 30 deg) <-> (-kappa, 30 deg)
            mtv30 = verify_meyer_ter_vehn_hodge(; I_spin=3.5, j_spin=2.5,
                                                gamma_deg=30.0, kappa_abs=0.45)
            @test mtv30.spec_err < 1e-12
            @test mtv30.inertia_swap_err < 1e-14
        end
    end

    # ==========================================================================
    # ARCHETYPE 2: Bohr-Mottelson Minimization, Virial Equipartition & R <-> 1/R
    # ==========================================================================
    @testset "Archetype 2: Bohr-Mottelson Rotor-Vibrator Duality" begin
        bm = verify_bohr_mottelson_duality(; spins=[2, 4, 6, 8, 12], hbar=1.0, B=1.5, C=2.2)
        @test bm.max_grad_err < 1e-14
        @test bm.max_hess_err < 1e-14
        @test bm.max_emin_err < 1e-14
        @test bm.max_virial_err < 1e-14
        @test bm.max_r_dual_err < 1e-13
        @test bm.max_r_dual_rel_err < 1e-14
        @test bm.max_cosh_form_err < 1e-14
        @test bm.zero_spin_err < 1e-15

        # Independent parameter check, strict convexity & global minimality
        hbar, B, C = 1.3, 0.8, 3.1
        for I_s in (1, 2, 5, 10)
            bmin = bm_beta_min(I_s; hbar=hbar, B=B, C=C)
            emin = bm_energy_min(I_s; hbar=hbar, B=B, C=C)
            @test bmin > 0.0
            @test bm_d2E_dbeta2(I_s, bmin; hbar=hbar, B=B, C=C) ≈ 4.0 * C atol=1e-13
            @test bm_d2E_dbeta2(I_s, bmin; hbar=hbar, B=B, C=C) > 0.0
            for R in (0.25, 0.5, 0.8, 1.25, 2.0, 4.0)
                beta = R * bmin
                @test bm_d2E_dbeta2(I_s, beta; hbar=hbar, B=B, C=C) > 0.0
                E_R = bm_rot_vib_energy(I_s, beta; hbar=hbar, B=B, C=C)
                E_inv = bm_rot_vib_energy(I_s, bmin / R; hbar=hbar, B=B, C=C)
                @test abs(E_R - E_inv) < 1e-13
                @test E_R > emin # strictly greater away from R = 1
            end
        end

        # I = 0 degeneracy: purely harmonic, no 1/beta^2 barrier, R <-> 1/R breaks
        @test bm_beta_min(0; hbar=hbar, B=B, C=C) == 0.0
        @test bm_energy_min(0; hbar=hbar, B=B, C=C) == 0.0
        E0_a = bm_rot_vib_energy(0, 0.5; hbar=hbar, B=B, C=C)
        E0_b = bm_rot_vib_energy(0, 2.0; hbar=hbar, B=B, C=C)
        @test E0_a ≈ 0.5 * C * 0.5^2 atol=1e-15
        @test abs(E0_a - E0_b) > 1.0 # 1/R scaling does NOT hold at I = 0
    end

    # ==========================================================================
    # ARCHETYPE 3: Elliott SU(3) / Bayman-Bohr Cluster-Shell Duality & Wildermuth
    # ==========================================================================
    @testset "Archetype 3: Wildermuth Thresholds, Elliott SU(3) & Bayman-Bohr" begin
        @test wildermuth_threshold(4, 0) == 4   # 8Be  = alpha + alpha
        @test wildermuth_threshold(4, 1) == 8   # 20Ne = alpha + 16O
        @test wildermuth_threshold(4, 2) == 12  # 44Ti = alpha + 40Ca

        @test elliott_su3_casimir(4, 0) == 28
        @test elliott_su3_casimir(8, 0) == 88
        @test elliott_su3_casimir(12, 0) == 180
        @test elliott_symmetric_band_L(4) == [0, 2, 4]
        @test elliott_symmetric_band_L(8) == [0, 2, 4, 6, 8]
        @test elliott_symmetric_band_L(5) == [1, 3, 5]

        wbb = verify_wildermuth_bayman_bohr()
        @test wbb.thresholds == (4, 8, 12)
        @test wbb.casimirs == (28, 88, 180)
        # Pauli-forbidden modes (2n+L < Q_0) have zero norm at b_cluster == b_core
        @test wbb.max_forbidden_eq_b_1d < 1e-13
        @test wbb.max_forbidden_eq_b_3d < 1e-13
        # Pure 0 hbar omega shell at Q_rel == Q_0 when b_cluster == b_core
        @test wbb.max_leakage_eq_b_1d < 1e-13
        @test wbb.max_leakage_eq_b_3d < 1e-13
        @test wbb.min_allowed_eq_b_1d > 1e-4
        @test wbb.min_allowed_eq_b_3d > 1e-4
        # Mismatch b_cluster != b_core causes nonzero shell-mixing leakage & forbidden leakage
        @test wbb.min_forbidden_leak_neq_b_1d > 1e-4
        @test wbb.min_forbidden_leak_neq_b_3d > 1e-4
        @test wbb.min_shell_mix_neq_b_1d > 1e-2
        @test wbb.min_shell_mix_neq_b_3d > 1e-2

        # Direct check on 20Ne (N_core=1, Q0=8): forbidden Q_rel=6 vs allowed Q_rel=8
        ne_forb_eq = cluster_3d_pauli_norms(1, 6; b_core=1.0, b_cl=1.0, N_cut=20)
        ne_allow_eq = cluster_3d_pauli_norms(1, 8; b_core=1.0, b_cl=1.0, N_cut=20)
        ne_allow_ne = cluster_3d_pauli_norms(1, 8; b_core=1.0, b_cl=1.25, N_cut=22)
        @test ne_forb_eq.pauli_norm < 1e-14
        @test ne_allow_eq.pauli_norm > 0.01
        @test ne_allow_eq.lowest_shell_weight ≈ ne_allow_eq.pauli_norm atol=1e-13
        @test ne_allow_eq.higher_shell_leakage < 1e-14
        @test ne_allow_ne.higher_shell_leakage > 0.05
    end

    # ==========================================================================
    # ARCHETYPE 4: Pairing Gauge Circle Obstructions & Skyrmion Baryon Winding
    # ==========================================================================
    @testset "Archetype 4: Pairing Gauge Circle & Skyrmion Baryon Winding" begin
        @testset "4.1 Pairing gauge circle obstructions & Z_M clock" begin
            for M in (3, 5, 8, 12)
                pco = verify_pairing_circle_obstructions(; M=M)
                @test pco.trace_err < 1e-13
                @test pco.eigen_exp_err < 1e-13
                @test pco.lower_bound_v0_err == 0.0
                @test pco.sg_vacuum_defect_err < 1e-13
                @test pco.sg_comm_p_err < 1e-13
                @test pco.sg_comm_m_err < 1e-13
                @test pco.pb_weyl_err < 1e-13
                @test pco.pb_pow_err < 1e-12
                @test pco.pb_noncomm_norm > 0.5
            end

            # Independent explicit checks on M = 4:
            # 1) Even for non-Hermitian Phi, Tr([N, Phi]) == 0 != -4i
            M = 4
            sg = susskind_glogower_ops(M)
            Phi_nh = [1.0 + 2im  -0.3  0.7im  1.1;
                      0.2  -1.0im  0.5  -0.8;
                      0.9   1.4   0.3  0.2im;
                      -0.6  0.1im  1.2  0.5]
            comm = sg.N * Phi_nh - Phi_nh * sg.N
            @test abs(tr(comm)) < 1e-14
            @test abs(tr(comm) - (-im * M)) > 3.9
            for k in 1:M
                ek = zeros(ComplexF64, M); ek[k] = 1.0
                @test abs(dot(ek, comm * ek)) < 1e-14
            end

            # 2) Lower-bounded Fock obstruction: [N, U] = -U forces (N_j - N_i - 1) U_{i,j} = 0
            #    so U_{i, 1} = 0 for all i (no non-zero shift of vacuum v0 = e_1)
            # 3) Truncated Susskind-Glogower right-inverse defect at top state |M-1><M-1|
            IM = Matrix{ComplexF64}(I, M, M)
            P_top = zeros(ComplexF64, M, M); P_top[M, M] = 1.0 + 0.0im
            @test norm((IM - sg.Em * sg.Ep) - P_top) < 1e-14
            @test norm(sg.Ep * sg.Em - sg.Em * sg.Ep) > 1.0

            # 4) Pegg-Barnett Z_2 case (Pauli Z and X)
            pb2 = pegg_barnett_clock_ops(2)
            @test pb2.zeta ≈ -1.0 + 0.0im atol=1e-14
            @test norm(pb2.V * pb2.U + pb2.U * pb2.V) < 1e-14
            @test norm(pb2.U^2 - I) < 1e-14 && norm(pb2.V^2 - I) < 1e-14
        end

        @testset "4.2 Skyrmion hedgehog baryon winding B(n) & orientation reversal" begin
            sky = verify_skyrmion_winding(; N_grid=96, L_box=3.5)
            @test sky.mc_trace_err < 1e-14
            @test sky.bc_err < 1e-7
            @test abs(sky.B1 - 1.0) < 1e-4
            @test abs(sky.B2 - 2.0) < 1e-4

            # Orientation reversal n -> -n flips baryon winding B -> -B
            r_neg1 = skyrmion_baryon_winding_3d(-1; N_grid=96, L_box=3.5)
            r_neg2 = skyrmion_baryon_winding_3d(-2; N_grid=96, L_box=3.5)
            @test abs(r_neg1.B + 1.0) < 1e-4
            @test abs(r_neg2.B + 2.0) < 1e-4
            @test abs(r_neg1.B + sky.B1) < 1e-12
            @test abs(r_neg2.B + sky.B2) < 1e-12
        end
    end

    # ==========================================================================
    # ARCHETYPE 5: Klein-Bottle Crosscap, Glide, SO(p,q), Poisson & Tadpoles
    # ==========================================================================
    @testset "Archetype 5: Klein-Bottle Crosscap, Glide, SO(p,q), Poisson & Tadpoles" begin
        k5 = verify_klein_uvir_tadpole()
        @test k5.jk_inv_err < 1e-14
        @test k5.jk_odd_err < 1e-14
        @test k5.jk_det ≈ 1.0 atol=1e-14 # d = 2 => (-1)^2 = +1
        @test k5.intertwine_err < 1e-14
        @test k5.twist_norm_diff == 2.0
        @test k5.max_glide_err < 1e-14
        @test k5.min_mass_sq >= 0.0
        @test k5.boost_sym_err < 1e-12
        @test k5.boost_deriv0_err < 1e-10
        @test k5.s_orth_err < 1e-13
        @test k5.max_poisson_err < 1e-13
        @test k5.tadpole_ranks == [32, 16, 8]

        # Odd dimension d = 1, 3: det(J_K) == -1; even d = 2, 4: det(J_K) == +1
        for d in 1:4
            JK = klein_flip_matrix(d, Float64)
            @test norm(JK * JK - I) < 1e-15
            @test norm(JK' * JK * JK - JK) < 1e-15
            @test round(Int, det(JK)) == (-1)^d
        end

        # Negative check: chiral swap (L, L~) |-> (L~, L) negates L^2 - L~^2 and is NOT in O(d,d)
        d_ch = 2
        eta_LR = klein_flip_matrix(d_ch, Float64)
        chiral_swap = eta_nambu_block(d_ch, Float64)
        @test norm(chiral_swap' * eta_LR * chiral_swap + eta_LR) < 1e-15
        @test norm(chiral_swap' * eta_LR * chiral_swap - eta_LR) > 1.9

        # Glide g^2 = T_{2 delta_L} on general (L, R, delta_L, delta_R) with delta_R != 0
        L_v = [1.5, -0.5]; R_v = [0.25, 2.0]
        dL = [1.0, 1.0]; dR = [0.5, -0.5]
        L1, R1 = glide_reflect(L_v, R_v, dL, dR)
        L2, R2 = glide_reflect(L1, R1, dL, dR)
        @test L2 ≈ L_v .+ 2.0 .* dL atol=1e-15
        @test R2 ≈ R_v atol=1e-15 # (-(-R + dR) + dR) == R

        # Poisson summation UV/IR duality across dense range
        for t in (0.04, 0.08, 0.15, 0.33, 0.75, 1.0, 1.5, 3.0, 8.0, 16.0)
            lhs = poisson_theta(t)
            rhs = (t^(-0.5)) * poisson_theta(1.0 / t)
            @test abs(lhs - rhs) < 1e-13
        end

        # Orientifold tadpole cancellation uniqueness & USp sign flip
        @test solve_orientifold_gauge_rank(; d_perp_list=[0, 2, 4], sign_O=1) == [
            (d_perp=0, N_chan=32, group="SO(32)", residual=0.0),
            (d_perp=2, N_chan=16, group="SO(16)", residual=0.0),
            (d_perp=4, N_chan=8,  group="SO(8)",  residual=0.0),
        ]
        # Negative check: any N != 2^(5 - d_perp/2) leaves strictly positive residual
        for (d_perp, N_exact) in ((0, 32), (2, 16), (4, 8))
            for N in 1:64
                res = tadpole_cancellation_residual(N; d_perp=d_perp, sign_O=1)
                if N == N_exact
                    @test res == 0.0
                else
                    @test res >= 1.0
                end
            end
            # Anti-orientifold (sign_O = -1) cannot cancel with positive N_chan
            @test tadpole_cancellation_residual(N_exact; d_perp=d_perp, sign_O=-1) > 0.0
        end
    end

end
