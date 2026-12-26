# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2
using .NuclearV2.SuperPoincareObservables

@testset "Super-Poincare Subalgebra & Nuclear Observable Extraction" begin
    @testset "5-Graded Super-Poincare Algebra Closure in Super-Grassmannian" begin
        res = verify_superpoincare_algebra()
        @test res.ok
        @test res.grade_err < 1e-14
        @test res.lorentz_err < 1e-14
        @test res.trans_err < 1e-14
        @test res.jp_err < 1e-14
        @test res.kp_err < 1e-14
        @test res.spinor_err < 1e-14
        @test res.mixed_err < 1e-14
        @test res.same_chirality_err < 1e-14
        @test res.conjugate_chirality_err < 1e-14
        @test res.translation_supercharge_err < 1e-14
        @test res.susy_err < 1e-14
    end

    @testset "Pauli-Lubanski Orthogonality & Casimir Spin Extraction" begin
        # Rest-frame spin-2 nucleus (e.g. 64Ge 2_1^+ state at E = 1.0 MeV, J = [0, 0, sqrt(6)])
        P_rest = [59600.0, 0.0, 0.0, 0.0]
        J_spin2 = [0.0, 0.0, sqrt(6.0)]
        K_cm = [0.1, -0.2, 0.05]
        W = pauli_lubanski_vector(J_spin2, K_cm, P_rest)
        cas = superpoincare_casimirs(P_rest, W)

        @test abs(cas.W_dot_P) < 1e-10
        @test cas.M_inv ≈ 59600.0 atol=1e-10
        @test cas.J_eff ≈ 2.0 atol=1e-12

        # Boosted frame preserves W·P = 0
        P_boost = [59610.0, 300.0, -400.0, 1000.0]
        W_boost = pauli_lubanski_vector(J_spin2, K_cm, P_boost)
        cas_boost = superpoincare_casimirs(P_boost, W_boost)
        @test abs(cas_boost.W_dot_P) < 1e-9
    end

    @testset "Supertrace Pairings on the Finite 2|1|2 Representation" begin
        sp = superpoincare_5graded_generators()
        @test size(sp.F.Pp) == (5, 5)
        @test length(sp.Q) == 2 && length(sp.Qbar) == 2
        @test length(sp.P) == 4

        R = Matrix{ComplexF64}(I, 5, 5)
        R .+= 0.25 .* (sp.Q[1] + sp.Q[1]' + sp.Qbar[2] + sp.Qbar[2]')
        R .+= 0.25 .* (sp.P[1] + sp.P[1]')
        moments = superpoincare_generator_pairings(R)
        @test length(moments.P) == 4
        @test length(moments.J) == 3
        @test length(moments.K) == 3
        @test length(moments.Q) == 2
        @test length(moments.Qbar) == 2
        @test abs(moments.Q[1]) > 0.0
        @test abs(moments.Qbar[2]) > 0.0
        @test moments.P[1] ≈ 0.5 + 0.0im atol=1e-12
        @test_throws DimensionMismatch superpoincare_generator_pairings(zeros(ComplexF64, 8, 8))
    end

    @testset "Live TriaxialNL3RHB Super-Poincare Extraction (Zero Bethe-Weizsacker)" begin
        s16 = NuclearV2.TriaxialNL3RHB.solve_triaxial_3d_nl3_tmr(
            "16O", 8, 8; N_sh=4, N_B=8, N_1d=12, max_iter=200, tol=1e-3, run_krein_cooling=false
        )
        c16 = NuclearV2.TriaxialNL3RHB.solve_cranked_triaxial_3d_nl3_tmr(
            s16; omega_vec=(0.0, 0.0, 0.25), use_time_odd_omega=false, max_iter=200, tol=1e-3
        )
        obs = extract_rhb_superpoincare_observables(s16, c16)
        @test obs.A == 16 && obs.Z == 8 && obs.N == 8
        @test obs.casimirs.M_inv > 0.0
        @test obs.casimirs.J_eff >= 0.0
        @test abs(obs.casimirs.W_dot_P) < 1e-10
    end

    @testset "R2 Finite-Dim Non-Compact SL(2,C)/ISO+(3,1) No-Go Diagnostic" begin
        for eta in (0.5, 1.1)
            diag = verify_finite_dim_iso31_no_go(; eta=eta)
            @test diag.lorentz_err < 1e-13
            @test diag.J_hermiticity_err < 1e-13
            @test diag.K_antihermiticity_err < 1e-13
            @test diag.K_hermiticity_violation > 0.5
            @test diag.boost_nonunitarity > 0.0
            @test diag.max_P_trace == 0.0 || diag.max_P_trace < 1e-14
            @test diag.max_P_sq_norm == 0.0 || diag.max_P_sq_norm < 1e-14
            @test diag.no_go_confirmed == true
        end

        diag0 = verify_finite_dim_iso31_no_go(; eta=0.0)
        @test diag0.boost_nonunitarity ≈ 0.0 atol=1e-14
        @test diag0.no_go_confirmed == true
    end

    @testset "R2 Dirac Gamma Clifford Algebra, Factorization & Polar Sheet Split" begin
        g = dirac_gamma_matrices()
        gammas = (g.gamma0, g.gamma1, g.gamma2, g.gamma3)
        eta = (1.0, -1.0, -1.0, -1.0)
        I4 = Matrix{ComplexF64}(I, 4, 4)

        for mu in 1:4, nu in 1:4
            anticomm = gammas[mu] * gammas[nu] + gammas[nu] * gammas[mu]
            expected = (mu == nu ? 2.0 * eta[mu] : 0.0) .* I4
            @test norm(anticomm - expected) < 1e-14
        end
        @test norm(g.gamma5 * g.gamma5 - I4) < 1e-14
        for mu in 1:4
            @test norm(g.gamma5 * gammas[mu] + gammas[mu] * g.gamma5) < 1e-14
        end

        # Square-root factorization across timelike, spacelike, and null 4-momenta
        for (P_four, m) in (
            ([5.0, 1.2, -0.8, 2.1], 1.75),      # timelike
            ([1.0, 2.5, -1.3, 0.9], 0.8),       # spacelike
            ([3.0, 1.0, 2.0, 2.0], 1.25),       # null (9 - 1 - 4 - 4 = 0)
            ([2.5, 0.0, 0.0, 2.5], 0.0),        # massless null
        )
            chk = dirac_square_root_factorization_check(P_four, m)
            @test chk.residual < 1e-13
        end

        # Polar sheet split on free and perturbed Dirac Hamiltonians
        p_vec = [2.4, -1.3, 0.9]
        m_mass = 1.85
        H_free = dirac_hamiltonian(p_vec, m_mass)
        V_herm = ComplexF64[
             0.35  0.10-0.05im  0.02       -0.03im;
             0.10+0.05im -0.25  0.04im      0.01;
             0.02 -0.04im       0.15        0.08+0.02im;
             0.03im 0.01        0.08-0.02im -0.20
        ]
        H_pert = dirac_hamiltonian(p_vec, m_mass; V=V_herm)

        for H_D in (H_free, H_pert)
            sig = dirac_matrix_sign_ns(H_D)
            @test sig.converged
            @test sig.sign_sq_err < 1e-12
            @test sig.comm_err < 1e-12

            split = dirac_polar_sheet_projectors(H_D)
            @test split.sign_sq_err < 1e-12
            @test split.idem_err < 1e-12
            @test split.orth_err < 1e-12
            @test split.completeness_err < 1e-12
            @test split.particle_pos_min_rayleigh > 0.0
            @test split.sea_neg_max_rayleigh < 0.0
            @test split.particle_trace > 0.0
            @test split.sea_trace < 0.0
            @test norm(split.H_plus + split.H_minus - H_D) < 1e-12
        end
    end

    @testset "R2 Bakamjian-Thomas Poincare Algebra & Casimirs on L^2(R^3_P) x H_RHB" begin
        Np = 41
        L_max = 1000.0
        sigma_p = 125.0
        p0 = [40.0, -30.0, 20.0]
        @test L_max - norm(p0) >= 7.5 * sigma_p

        for J in (0.0, 0.5, 2.0, 4.5)
            J_int = spin_j_generators(J)
            bt = bakamjian_thomas_system(59600.0, J_int; Np=Np, L_max=L_max)
            d = Int(round(2 * J + 1))
            chi = ComplexF64[(k + 0.3im * (k - 1)) for k in 1:d]
            psi = bakamjian_thomas_gaussian_wavepacket(bt, p0, sigma_p, chi)

            res = verify_bakamjian_thomas_algebra(bt, psi; J_spin=J)
            @test res.ok == true
            @test res.pp_err < 1e-10
            @test res.jj_err < 1e-10
            @test res.jp_err < 1e-10
            @test res.jk_err < 1e-10
            @test res.kp0_err < 1e-10
            @test res.kp_err < 1e-10
            @test res.kk_err < 1e-10
            @test res.casimir_P2_err < 1e-12
            @test res.casimir_W2_err < 1e-12
            @test res.casimir_W2_spin_err < 1e-12
            @test res.w_dot_p_err < 1e-12
        end

        # Non-scalar commuting Hermitian M_inv: rotated direct sum of J=1/2 (mass m1) and J=3/2 (mass m2)
        J_half = spin_j_generators(0.5)   # dim 2
        J_three_half = spin_j_generators(1.5) # dim 4
        m1, m2 = 938.0, 945.5
        Z24 = zeros(ComplexF64, 2, 4)
        Z42 = zeros(ComplexF64, 4, 2)
        M_blk = [m1 .* Matrix{ComplexF64}(I, 2, 2) Z24;
                 Z42 m2 .* Matrix{ComplexF64}(I, 4, 4)]
        J_blk = ntuple(k -> [J_half[k] Z24; Z42 J_three_half[k]], 3)

        # Apply a non-diagonal unitary basis change U so M_inv is genuinely non-diagonal & non-scalar
        th = 0.41
        U_rot = Matrix{ComplexF64}(I, 6, 6)
        U_rot[1, 1] = cos(th); U_rot[1, 3] = -sin(th) * im
        U_rot[3, 1] = -sin(th) * im; U_rot[3, 3] = cos(th)
        U_rot[2, 2] = cos(0.27); U_rot[2, 5] = sin(0.27)
        U_rot[5, 2] = -sin(0.27); U_rot[5, 5] = cos(0.27)

        M_nonscalar = 0.5 .* (U_rot * M_blk * U_rot' .+ (U_rot * M_blk * U_rot')')
        J_nonscalar = ntuple(k -> 0.5 .* (U_rot * J_blk[k] * U_rot' .+ (U_rot * J_blk[k] * U_rot')'), 3)

        for k in 1:3
            @test norm(M_nonscalar * J_nonscalar[k] - J_nonscalar[k] * M_nonscalar) < 1e-12
        end

        bt_ns = bakamjian_thomas_system(M_nonscalar, J_nonscalar; Np=Np, L_max=L_max)
        @test !bt_ns.is_scalar_mass
        chi_ns = ComplexF64[1.0, 0.4im, -0.5, 0.3, 0.2 - 0.1im, 0.7]
        psi_ns = bakamjian_thomas_gaussian_wavepacket(bt_ns, p0, sigma_p, chi_ns)

        res_ns = verify_bakamjian_thomas_algebra(bt_ns, psi_ns)
        @test res_ns.ok == true
        @test res_ns.pp_err < 1e-10
        @test res_ns.jj_err < 1e-10
        @test res_ns.jp_err < 1e-10
        @test res_ns.jk_err < 1e-10
        @test res_ns.kp0_err < 1e-10
        @test res_ns.kp_err < 1e-10
        @test res_ns.kk_err < 1e-10
        @test res_ns.casimir_P2_err < 1e-12
        @test res_ns.casimir_W2_err < 1e-12
        @test res_ns.w_dot_p_err < 1e-12
    end

    @testset "Dirac Conjugation = Krein Unitarity & CPT Symmetry" begin
        dk = verify_dirac_krein_cpt_unitarity(; eta=0.6, theta=0.4)
        @test dk.krein_herm_err < 1e-14
        @test dk.cpt_comm_err < 1e-14
        @test dk.krein_unitary_boost_err < 1e-13
        @test dk.krein_unitary_tot_err < 1e-13
        @test dk.hilbert_nonunitarity > 0.5
        @test dk.cpt_spinor_comm_err < 1e-13
        @test dk.dirac_inv_err < 1e-13
    end
end
