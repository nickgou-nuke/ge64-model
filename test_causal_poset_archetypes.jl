#!/usr/bin/env julia
"""
Black-Box Acceptance & Regression Test Suite for Causal Poset Operator Engine
=============================================================================

Covers all 7 causal tiers (Tier 0 through Tier 6) and all 12 mathematical/Lean
error corrections (E1-E12), plus strict DAG acyclicity and connectivity checks.

Writes `/home/goutev/ge64-model/runs/causal_poset_archetypes_report.txt` ending
with `ALL_CAUSAL_POSET_ARCHETYPES_PASSED` iff every test passes.
"""

using Test
using LinearAlgebra
using Printf
using Dates

include(joinpath(@__DIR__, "causal_poset_operator_engine.jl"))
using .CausalPosetOperatorEngine

const TOL = 1e-12
const REPORT_PATH = joinpath(@__DIR__, "runs", "causal_poset_archetypes_report.txt")

function directed_reachable(adj::Dict{String, Vector{String}}, start::String)
    seen = Set{String}([start])
    q = String[start]
    while !isempty(q)
        u = popfirst!(q)
        for v in adj[u]
            if !(v in seen)
                push!(seen, v)
                push!(q, v)
            end
        end
    end
    return seen
end

function run_causal_poset_suite()
    tier_results = Any[]
    suite_passed = false
    suite_error = nothing

    try
    @testset "Causal Poset Archetypes (Tiers 0-6, E1-E12)" begin
        # --------------------------------------------------------------------
        # DAG Structure, Acyclicity & Connectivity
        # --------------------------------------------------------------------
        ts_dag = @testset "Causal Poset DAG (P0.0 -> P6.2)" begin
            dag = causal_poset_verify_dag()
            @test dag.is_acyclic === true
            @test dag.node_count == 21
            @test dag.edge_count == 30

            tiers_present = Set(n[2] for n in CAUSAL_POSET_NODES)
            @test tiers_present == Set(0:6)

            node_ids = Set(n[1] for n in CAUSAL_POSET_NODES)
            fwd = Dict(id => String[] for id in node_ids)
            rev = Dict(id => String[] for id in node_ids)
            for (u, v) in CAUSAL_POSET_EDGES
                push!(fwd[u], v)
                push!(rev[v], u)
            end
            @test directed_reachable(fwd, "P0.0") == node_ids
            @test directed_reachable(rev, "P6.2") == node_ids
        end
        push!(tier_results, ("DAG", ts_dag))

        # --------------------------------------------------------------------
        # Tier 0 (P0.0-P0.2): Quon Falling Factorial (E5), Coadjoint A* (E1),
        #                     Plucker-Bivector 4-Bracket vs Rank-1 Freeze (E4)
        # --------------------------------------------------------------------
        ts_t0 = @testset "Tier 0: Peirce, Stratified (q, lam_i)-Quon & Plucker 4-Bracket [E1, E4, E5]" begin
            # E5: q = 0 (Cuntz-Toeplitz on bulk subspace P_bulk and 1-mode invertible)
            lam_cuntz = [1.25, -0.75, 2.0]
            ct = quon_cuntz_toeplitz_model(3, lam_cuntz; depth=3)
            P_bulk = ct.P_bulk
            E_ct = [ct.b_list[i] * ct.a_list[i] for i in 1:3]
            for i in 1:3, j in 1:3
                rel = (ct.a_list[i] * ct.b_list[j]) * P_bulk
                exp_rel = (i == j) ? (lam_cuntz[i] * P_bulk) : zeros(size(P_bulk))
                @test norm(rel - exp_rel) < TOL
                if i != j
                    @test norm(E_ct[i] * E_ct[j]) < TOL
                end
            end
            for i in 1:3
                @test norm(E_ct[i]^2 - lam_cuntz[i] * E_ct[i]) < TOL
                for k in 1:3
                    L = quon_falling_factorial_lhs(ct.a_list[i], ct.b_list[i], 0.0, k)
                    R = quon_falling_factorial_rhs(E_ct[i], lam_cuntz[i], 0.0, k)
                    @test norm(L - R) < TOL
                end
            end
            # 1-mode exact invertible q=0 check
            a_1m = [[0.5 0.0; 0.0 -2.0]]
            b_1m = [[3.0 0.0; 0.0 -0.75]]
            res_1m = verify_quon_falling_factorial(a_1m, b_1m, 0.0, [1.5]; k_max=4)
            @test res_1m.max_rel_err < TOL
            @test res_1m.max_defect_err < TOL
            @test res_1m.max_falling_err < TOL

            # E5: q = -1 (CAR fermion model with mode-indexed lam_i)
            lam_car = [1.5, -2.25, 0.75]
            car = quon_car_fermion_model(3, lam_car)
            res_car = verify_quon_falling_factorial(car.a_list, car.b_list, -1.0, lam_car; k_max=4)
            @test res_car.max_rel_err < TOL
            @test res_car.max_defect_err < TOL
            @test res_car.max_offdiag_err < TOL
            @test res_car.max_falling_err < TOL
            for i in 1:3
                @test norm(car.a_list[i]^2) < TOL
                @test norm(car.b_list[i]^2) < TOL
                @test norm(res_car.E_list[i]^2 - lam_car[i] * res_car.E_list[i]) < TOL
            end

            # E5: q = +1 (Palatial Krein boson with SU(2,2) scales (+hbar, +hbar, -hbar, -hbar))
            hbar = 0.6
            lam_krein = [hbar, hbar, -hbar, -hbar]
            kb = quon_krein_boson_model(4, lam_krein)
            for i in 1:4, j in 1:4
                comm = (kb.a_list[i] * kb.b_list[j] - kb.b_list[j] * kb.a_list[i]) * kb.P_bulk
                exp_c = (i == j) ? (lam_krein[i] * kb.P_bulk) : zeros(size(kb.P_bulk))
                @test norm(comm - exp_c) < TOL
            end
            # Check exact falling factorial on 1-mode bulk projections (k=1,2)
            kb1 = quon_krein_boson_model(6, [hbar])
            P1_k2 = Diagonal([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
            E1 = kb1.b_list[1] * kb1.a_list[1]
            for k in 1:2
                L = quon_falling_factorial_lhs(kb1.a_list[1], kb1.b_list[1], 1.0, k) * P1_k2
                R = quon_falling_factorial_rhs(E1, hbar, 1.0, k) * P1_k2
                @test norm(L - R) < TOL
            end

            # E5: Primitive root of unity parafermions q^p = 1 (p = 3, 4)
            for p in (3, 4)
                pf = quon_parafermion_model(p, 1.35)
                res_pf = verify_quon_falling_factorial([pf.a], [pf.b], pf.q, [pf.lam]; k_max=p)
                @test res_pf.max_rel_err < TOL
                @test res_pf.max_defect_err < TOL
                @test res_pf.max_falling_err < TOL
                @test norm(pf.a^p) < TOL
                @test norm(pf.b^p) < TOL
                @test norm(quon_falling_factorial_rhs(pf.b * pf.a, pf.lam, pf.q, p)) < TOL
            end

            # E5: Explicit CAR counterexample without a^2 = b^2 = 0
            e5w = car_failure_witness_e5()
            @test e5w.rel_err == 0.0
            @test e5w.E_sq == 1.0
            @test e5w.lam_E == 2.0
            @test abs(e5w.defect - e5w.rhs_defect) < TOL
            @test e5w.defect == -1.0

            # E1: Non-tracial double-commutator counterexample & Souriau-Peirce centralizer
            e1w = nontracial_double_commutator_counterexample()
            @test e1w.comm_sym_norm > 1.0
            @test abs(e1w.tr_sym + 2.0) < TOL
            @test abs(e1w.tr_skew - 2.0) < TOL
            @test abs(e1w.lie_poisson_nt - 1.0) < TOL

            basis2 = [[1.0 0.0; 0.0 0.0], [0.0 1.0; 0.0 0.0], [0.0 0.0; 1.0 0.0], [0.0 0.0; 0.0 1.0]]
            @test souriau_peirce_centralizer_residual(phi_nontracial, [1.0 0.0; 0.0 1.0], basis2) < TOL
            @test souriau_peirce_centralizer_residual(phi_nontracial, [1.0 0.0; 0.0 0.0], basis2) >= 1.0 - TOL
            # Jacobi identity for trace-free Lie-Poisson bracket
            X1 = [0.2 1.1; -0.4 0.3]; X2 = [-0.5 0.7; 1.2 0.1]; X3 = [0.9 -0.3; 0.6 -0.8]
            jac = lie_poisson_bracket(phi_nontracial, X1, X2 * X3 - X3 * X2) +
                  lie_poisson_bracket(phi_nontracial, X2, X3 * X1 - X1 * X3) +
                  lie_poisson_bracket(phi_nontracial, X3, X1 * X2 - X2 * X1)
            @test abs(jac) < TOL

            # E4: Rank-1 Morrison freeze vs Plucker-bivector Kaufman-Morrison 4-bracket
            frz = rank1_morrison_freeze_witness()
            @test frz.hGh == 0.0
            @test frz.morrison_norm < TOL
            nf = plucker_non_freezing_witness()
            @test nf.morrison_freeze_norm < TOL
            @test abs(nf.b4_active - 4.0) < TOL
            @test abs(nf.b4_isoenergetic) < TOL
            @test norm(plucker_wedge_bivector(X1, X2) + plucker_wedge_bivector(X2, X1)) < TOL
            pk = plucker_klein_check([1.2 -0.4; 0.7 0.9], [0.3 0.8; -0.5 1.1])
            @test pk.quadric_X_err < TOL
            @test pk.quadric_Y_err < TOL
            @test pk.incidence_err < TOL
        end
        push!(tier_results, ("Tier 0", ts_t0))

        # --------------------------------------------------------------------
        # Tier 1 (P1.0-P1.2): Hestenes-Krein sl2(R), Zorn (3,3), Twistor (E6)
        # --------------------------------------------------------------------
        ts_t1 = @testset "Tier 1: Hestenes-Krein sl2(R), Split-Octonion Zorn & Twistor [E6]" begin
            for N in (1, 3)
                trd = hestenes_krein_triad(N)
                Id = Matrix{Float64}(I, 2N, 2N)
                J, G, I_hk = trd.J, trd.G, trd.I_hk
                @test norm(J * J + Id) < TOL
                @test norm(G * G - Id) < TOL
                @test norm(I_hk * I_hk - Id) < TOL
                @test norm(J * G + G * J) < TOL
                @test norm(J * I_hk + I_hk * J) < TOL
                @test norm(G * I_hk + I_hk * G) < TOL
                @test norm((J * G - G * J) - 2.0 * I_hk) < TOL
                @test norm((I_hk * J - J * I_hk) - 2.0 * G) < TOL
                @test norm((G * I_hk - I_hk * G) + 2.0 * J) < TOL
                @test norm((G + J)^2) < TOL
                @test norm((G - J)^2) < TOL
                @test norm((I_hk + J)^2) < TOL
                @test norm((I_hk - J)^2) < TOL

                # Elliptic, hyperbolic, parabolic sl_2(R) flows preserve symplectic form J
                R_ell = sl2_orbit_flow(J, 0.73)
                B_hyp = sl2_orbit_flow(G, 0.55)
                N_par = sl2_orbit_flow(G + J, 0.9)
                @test norm(R_ell' * R_ell - Id) < TOL
                @test norm(B_hyp' * I_hk * B_hyp - I_hk) < TOL
                @test norm(N_par - (Id + 0.9 * (G + J))) < TOL
                for M in (R_ell, B_hyp, N_par)
                    @test norm(M' * J * M - J) < TOL
                    @test abs(det(M) - 1.0) < TOL
                end
            end

            # Krein doubled-real frame & embedding round-trip
            kf = build_krein_frame(2, 1)
            @test kf.N == 3
            @test norm(kf.eta_lin - kf.eta_comm) < TOL
            @test norm(kf.eta_conj - kf.eta_split) < TOL
            Zc = [1.2 + 0.3im -0.4 + 0.8im 0.1 - 0.2im;
                  0.5 - 0.1im 2.0 + 0.0im 0.7 + 0.4im;
                  -0.3 + 0.6im 0.2 - 0.9im 1.1 + 0.5im]
            @test norm(from_doubled_real(to_doubled_real(Zc)) - Zc) < TOL

            # Split-octonion Zorn (3,3) norm multiplicativity, non-associativity & E6 X_Lambda
            p = ZornCoord(1.2, -0.5, [0.4, -0.3, 0.7], [0.2, 0.9, -0.1])
            q = ZornCoord(-0.8, 1.4, [0.6, 0.1, -0.5], [-0.4, 0.3, 0.8])
            r = ZornCoord(0.5, 0.7, [-0.2, 0.8, 0.3], [0.5, -0.6, 0.2])
            @test abs(zorn_norm(zorn_mul(p, q)) - zorn_norm(p) * zorn_norm(q)) < TOL
            @test zorn_norm(zorn_mul(p, zorn_conj(p)) - zorn_scalar(zorn_norm(p))) < TOL
            @test abs(zorn_trace(p + q) - (zorn_trace(p) + zorn_trace(q))) < TOL
            @test norm(zorn_mul(zorn_mul(p, q), r).x - zorn_mul(p, zorn_mul(q, r)).x) > 1e-3

            for Lam in (-6.0, 0.0, 3.6, 12.0)
                zt = zorn_infinity_twistor(Lam)
                @test zt.sq_err < TOL
                if Lam == 0.0
                    @test norm(zt.X.x) == 1.0 # X_0 != 0 while X_0^2 == 0
                end
                hp = hodge_plucker_infinity_pencil(Lam)
                @test hp.sq_err < TOL
                @test hp.rank_at_0 == 2
                @test norm(hp.I_lower) > 1.0
            end

            # E6 commutator sign ordering & SU(2,2) scales
            e6c = twistor_commutator_e6_check(1.25)
            @test e6c.correct_sign_err < TOL
            @test e6c.wrong_sign_err < TOL
            @test norm(e6c.su22_scales - [1.25, 1.25, -1.25, -1.25]) < TOL
        end
        push!(tier_results, ("Tier 1", ts_t1))

        # --------------------------------------------------------------------
        # Tier 2 (P2.0-P2.2): Potapov-Ginzburg, Unilateral Shift, Livsic, Julia (E7)
        # --------------------------------------------------------------------
        ts_t2 = @testset "Tier 2: Potapov-Ginzburg, Shift Guard, Livsic Theta(z) & Julia Colligation [E7]" begin
            P2 = Diagonal([1.0, 1.0, 0.0, 0.0]) |> Matrix
            for (phi, theta) in ((0.4, 0.9), (-0.8, 1.3), (1.1, -0.5))
                lox = loxodromic_pg_compactification(phi, theta)
                @test lox.z_isom_err < TOL
                @test lox.unitary_err < TOL
                @test lox.invol_err < TOL
                @test norm(potapov_ginzburg_complement(P2, lox.g) - potapov_ginzburg(P2, inv(lox.g))) < TOL
            end

            # E7: Unilateral shift one-sided PG obstruction
            sh = shift_truncation_defect(8)
            @test abs(sh.denom_det) < TOL
            @test sh.denom_rank_defect == 1
            @test sh.left_quad_interior >= -TOL
            @test sh.right_quad_e1 < -0.5
            @test sh.trunc_defect_err < TOL

            # E7: Sign-oriented Livsic-Potapov characteristic operator Theta(z)
            A0 = [1.0 0.2; 0.2 -0.5]
            C = [0.8 -0.3; 0.4 0.7]
            J2 = [1.0 0.0; 0.0 -1.0]
            liv_pos = livsic_characteristic(A0, C, J2, 0.3 + 0.6im)
            @test liv_pos.energy_balance_err < TOL
            @test liv_pos.dual_balance_err < TOL
            @test liv_pos.pgP_norm >= 1.0 - TOL
            @test liv_pos.pgQ_norm < 1.0

            liv_real = livsic_characteristic(A0, C, J2, 0.3 + 0.0im)
            @test liv_real.energy_balance_err < TOL
            @test liv_real.dual_balance_err < TOL
            @test abs(liv_real.pgP_norm - 1.0) < TOL
            @test abs(liv_real.pgQ_norm - 1.0) < TOL

            # Julia unitary colligation PG(V_X) == [sL X'; -X sR]
            X_contr = [0.35 0.15im; -0.2 0.45]
            @test opnorm(X_contr, 2) < 1.0
            juc = julia_unitary_colligation(X_contr)
            @test juc.j_unitary_err < TOL
            @test juc.unitary_err < TOL
            @test juc.pg_match_err < TOL
        end
        push!(tier_results, ("Tier 2", ts_t2))

        # --------------------------------------------------------------------
        # Tier 3 (P3.0-P3.2): Twisted Split Hopf (E11) & Hestenes Tube Cayley
        # --------------------------------------------------------------------
        ts_t3 = @testset "Tier 3: Twisted Split Hopf (Krein SA) & Hestenes Tube Cayley [E11]" begin
            # E11: 2x2 Krein self-adjoint vs non-Hilbert self-adjoint witness
            e11 = non_hilbert_self_adjoint_witness_e11(0.7)
            @test e11.sq_err < TOL
            @test e11.krein_sa_err < TOL
            @test e11.fiber_inv_err < TOL
            @test e11.hilbert_sa_diff > 1.0

            # 4x4 U(2,2) / O(2,2) split Hopf fibration with compact stabilizer
            lox = loxodromic_pg_compactification(0.65, 0.85)
            k_stab = [cos(0.4) -sin(0.4) 0.0 0.0;
                      sin(0.4)  cos(0.4) 0.0 0.0;
                      0.0 0.0 cos(1.1) -sin(1.1);
                      0.0 0.0 sin(1.1)  cos(1.1)]
            sh4 = verify_split_hopf(lox.Z_P, lox.g, k_stab)
            @test sh4.sq_err < TOL
            @test sh4.krein_sa_err < TOL
            @test sh4.fiber_inv_err < TOL
            @test sh4.hilbert_sa_diff > 1.0

            # Real Hestenes tube-domain Cayley map (CPU small + Ozaki-II CRT thresholded N=64)
            X4 = [0.2 -0.1 0.0 0.3; -0.1 0.5 0.2 0.0; 0.0 0.2 -0.4 0.1; 0.3 0.0 0.1 0.6]
            Y4 = [1.8 0.2 -0.1 0.0; 0.2 2.1 0.3 -0.2; -0.1 0.3 1.6 0.1; 0.0 -0.2 0.1 2.4]
            tc4 = hestenes_tube_cayley(X4, Y4; ozaki_thresh=128)
            @test tc4.min_eig_Y > 0.0
            @test tc4.cayley_id_err < TOL
            @test tc4.c_norm < 1.0

            # Exercise krein_real_gemm at 2N = 128 >= ozaki_thresh=128
            N64 = 64
            D64 = [cos((i + j) * 0.1) * 0.05 for i in 1:N64, j in 1:N64]
            X64 = 0.5 * (D64 + D64')
            Y64 = 2.0 * Matrix{Float64}(I, N64, N64) + 0.2 * (D64 * D64')
            tc64 = hestenes_tube_cayley(X64, Y64; ozaki_thresh=128, num_moduli=16)
            @test tc64.min_eig_Y > 1.0
            @test tc64.cayley_id_err < TOL
            @test tc64.c_norm < 1.0

            gemm_check = krein_real_gemm(X64, Y64; thresh=128, num_moduli=16)
            @test norm(gemm_check - X64 * Y64) < TOL
        end
        push!(tier_results, ("Tier 3", ts_t3))

        # --------------------------------------------------------------------
        # Tier 4 (P4.0-P4.2): Coadjoint A* + Plucker Metriplectic ODE (E3, E4)
        # --------------------------------------------------------------------
        ts_t4 = @testset "Tier 4: Coadjoint A* + Plucker Metriplectic Flow [E3, E4]" begin
            # E4: Primal Lax energy drift off-centralizer
            lax = nontracial_lax_energy_drift_witness()
            @test abs(lax.lax_energy_drift) > 0.5
            @test abs(lax.lax_energy_drift - lax.comm_drift) < TOL

            W0 = [1.2 0.4; 0.3 0.8]
            H = [1.0 0.2; 0.2 2.0]
            S_mat = [0.5 -0.3; -0.3 1.4]
            B6_psd = Matrix{Float64}(I, 6, 6)

            # Passive PSD regime: isoenergetic dH/dt = 0 and dS/dt >= 0
            ode_pas = integrate_metriplectic_plucker_ode(W0, H, S_mat, B6_psd; dt=0.01, steps=80, C_mat=H)
            @test ode_pas.max_dH_rate < TOL
            @test abs(ode_pas.H_vals[end] - ode_pas.H_vals[1]) < 1e-11
            @test minimum(ode_pas.dS_rates) >= -TOL
            @test ode_pas.S_vals[end] > ode_pas.S_vals[1]

            # E3: Indefinite Krein EP regime (gain/loss entropy rate while energy conserved)
            B6_krein = Diagonal([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]) |> Matrix
            ode_ep = integrate_metriplectic_plucker_ode(W0, H, S_mat, B6_krein; dt=0.01, steps=80, C_mat=H)
            @test ode_ep.max_dH_rate < TOL
            # Construct a second observable S_neg aligned with negative Krein sector to verify sign flip
            S_neg = [0.0 1.0; 0.0 0.0]
            ode_ep_neg = integrate_metriplectic_plucker_ode(W0, H, S_neg, B6_krein; dt=0.01, steps=40, C_mat=H)
            @test ode_ep_neg.max_dH_rate < TOL
            @test (minimum(ode_ep.dS_rates) < 0.0 || minimum(ode_ep_neg.dS_rates) < 0.0)
            @test maximum(ode_ep.dS_rates) > 0.0 || maximum(ode_ep_neg.dS_rates) > 0.0

            # Grand-canonical channel: dZ/dt = B4(I, H; S, H) != 0 while B4(H, H; S, H) == 0
            Id2 = Matrix{Float64}(I, 2, 2)
            @test abs(plucker_kaufman_morrison_4bracket(B6_psd, Id2, H, S_mat, H)) > 1e-2
            @test abs(plucker_kaufman_morrison_4bracket(B6_psd, H, H, S_mat, H)) < TOL
            gc_rate = grand_canonical_1flow_rate(phi_nontracial, Matrix{Float64}(I, 4, 4), 1.5, 0.4, Id2, H, S_mat)
            @test abs(gc_rate) > 1e-2
        end
        push!(tier_results, ("Tier 4", ts_t4))

        # --------------------------------------------------------------------
        # Tier 5 (P5.0-P5.2): Kato-Longo, Spectral Gap (E9), Tomita (E2),
        #                     dS_d Scarf / Cocycle (E8), Accretive/ASS (E10)
        # --------------------------------------------------------------------
        ts_t5 = @testset "Tier 5: Kato-Longo, Tomita Unboundedness & dS_d Scarf [E2, E8, E9, E10]" begin
            # Kato-Longo modular cutting Pi_L = P Upsilon^{-1} Q = E_L (1+Delta)(1-Delta)^{-1}
            th = 0.6
            I2 = Matrix{Float64}(I, 2, 2); Z2 = zeros(2, 2)
            U_rot = [cos(th) * I2 -sin(th) * I2; sin(th) * I2 cos(th) * I2]
            P4 = [I2 Z2; Z2 Z2]
            Q4 = U_rot * P4 * U_rot'
            kl = kato_longo_cutting(P4, Q4)
            @test kl.db_anticomm_err < TOL
            @test kl.pythag_err < TOL
            @test kl.idem_err < TOL
            @test kl.pi_P_err < TOL
            @test kl.pi_1mQ_err < TOL
            @test kl.cayley_err < TOL
            @test kl.longo_delta_err < TOL

            # E9: Spectral-gap separation (bounded Delta with Upsilon->0 vs unbounded Delta with Upsilon>=tanh^2(1/2))
            sg = spectral_gap_separation_witnesses(30)
            @test sg.bounded_Delta_max <= exp(1.0) + TOL
            @test sg.bounded_Delta_inv_max <= exp(1.0) + TOL
            @test sg.bounded_Upsilon_min < 1e-3
            @test sg.unbounded_Delta_max > 1e12
            @test sg.unbounded_Upsilon_min >= sg.tanh_half_sq - TOL

            # E9: Shale Hilbert-Schmidt norm divergence sum_{n=1}^N 1/n
            shale_hs(N) = sum(1.0 / n for n in 1:N)
            @test shale_hs(200) > 2.0 * shale_hs(10)

            # E2: Tomita analytic continuation ||Delta^{-t}||_2 > 1 vs dissipative contraction exp(t*L)
            Delta_rec = Diagonal([2.0, 0.5, 3.0, 1.0 / 3.0]) |> Matrix
            for t in (0.5, 1.5)
                tom = tomita_analytic_continuation_unbounded(Delta_rec, t)
                @test tom.norm_Delta_neg_t > 1.0
                @test abs(tom.norm_Delta_neg_t - (tom.max_eig_Delta)^t) < TOL
            end
            # Contrast with one-sided dissipative generator (-L >= 0 => ||exp(tL)|| <= 1)
            L_diss = -[0.5 0.0; 0.0 2.0]
            @test opnorm(exp(1.5 * L_diss), 2) < 1.0

            # E8: dS_d Scarf parity reflection (odd d strongly special non-Hadamard vs even d Hadamard)
            for l in 0:3
                for d in (3, 5)
                    ds_odd = desitter_scarf_parity(d, l; nu=1.0)
                    @test ds_odd.is_odd_d === true
                    @test abs(ds_odd.cos_pi_alpha) < TOL
                    @test ds_odd.antipodal_alpha_as > 0.0
                end
                for d in (2, 4)
                    ds_even = desitter_scarf_parity(d, l; nu=1.0)
                    @test ds_even.is_odd_d === false
                    @test abs(abs(ds_even.cos_pi_alpha) - 1.0) < TOL
                    @test ds_even.antipodal_alpha_as == 0.0
                end
            end

            # Darboux-Crum (4th-order finite difference with h=1e-4 => truncation+roundoff ~5e-8)
            for N in 1:3
                dc = darboux_crum_check(N, 0.35)
                @test dc.err_left < 1e-7
                @test dc.err_right < 1e-7
            end

            # E8: Propagator cocycle d/ds R(t,s) = +i R(t,s) B(s) and (-Box + Y - i*eps)^{-1}
            pc = propagator_cocycle_e8_check(0.7, 0.3, 0.1)
            @test pc.cocycle_err < TOL
            @test pc.sign_err < 1e-8 # finite-diff eps_fd = 1e-6
            @test pc.wrong_err > 1.0
            @test pc.im_GF_min_eig > 0.0

            # Avron-Seiler-Simon Fredholm index Tr((P-Q)^{2m+1}) independent of m
            P_ass = Diagonal([1.0, 1.0, 1.0, 0.0]) |> Matrix
            v_q2 = [0.0, cos(0.5), 0.0, sin(0.5)]
            Q_ass = Diagonal([1.0, 0.0, 0.0, 0.0]) + v_q2 * v_q2'
            ass = avron_seiler_simon_index(P_ass, Q_ass; m_values=0:3)
            @test ass.index == 1
            @test ass.n_plus == 1 && ass.n_minus == 0
            @test ass.max_err < TOL

            # E10: Non-self-adjoint accretive Lax-Milgram invertibility & uniform strict Cayley contraction
            M_acc = [2.0 0.7 -0.2; -0.4 1.5 0.5; 0.3 -0.6 2.5] # non-Hermitian, Re(M) >= c I
            @test norm(M_acc - M_acc') > 0.5
            min_sym_eig = minimum(eigvals(Hermitian(0.5 * (M_acc + M_acc'))))
            @test min_sym_eig > 0.5
            @test abs(det(M_acc)) > 1.0
            C_acc = (M_acc - I) / (M_acc + I)
            @test opnorm(C_acc, 2) < 1.0 - 1e-2
        end
        push!(tier_results, ("Tier 5", ts_t5))

        # --------------------------------------------------------------------
        # Tier 6 (P6.0-P6.2): Atiyah (E12), Narain II_{5,5}, OG(5,10)^+ BRST,
        #                     Talmi-Moshinsky, Index-3 BCH & Range-Projected NS
        # --------------------------------------------------------------------
        ts_t6 = @testset "Tier 6: Atiyah (1987), Narain II_{5,5}, OG(5,10)^+ BRST & NS [E12]" begin
            # E12: Atiyah (1987) exact rational coincidence
            at = verify_atiyah_e12_coincidence()
            @test at.phi_I == 0 // 1
            @test at.phi_T == -1 // 3
            @test at.phi_S == 0 // 1
            @test at.phi_E3 == -2 // 3
            @test at.psi_E3 == 2 // 1
            @test at.E3_cube_eq_I === true
            @test at.phi_wA == -1 // 3
            @test at.phi_wB == 1 // 3
            @test at.mod5_congruent === true
            @test at.shimizu_coincides === true
            @test at.cocycles_integer === true
            @test at.meyer_S_left_err == 0 // 1
            @test at.shimizu_inv_err == 0
            @test dedekind_sum_exact(1, 5) == 1 // 5
            @test atiyah_sawtooth(BigInt(3) // BigInt(1)) == 0 // 1

            # Narain II_{5,5} T-duality cocycle & c = 5 uniqueness
            nr = narain_ii55_check([1, 0, -1, 2, 1], [0, 1, 1, -1, 2],
                                   [2, -1, 0, 1, -1], [1, 1, -2, 0, 1])
            @test nr.pair_err == 0
            @test nr.norm_err == 0
            @test nr.cocycle_comm_err == 0
            @test nr.central_charge_roots == [5]

            # OG(5,10)^+ SL(5) 16-spinor Pfaffian, Cl(5,5) chiral Clifford & BRST Q^2 = 0
            lam10_int = [1, -2, 3, 0, 1, 2, -1, 4, -3, 2]
            ps_int = open_bruhat_pure_spinor(lam10_int .// 1; lam_plus=1 // 1)
            @test all(r == 0 // 1 for r in og510_pure_spinor_residuals(ps_int))

            cl55 = build_cl55_chiral_int()
            I16 = Matrix{Int}(I, 16, 16)
            Z16 = zeros(Int, 16, 16)
            for a in 1:5, b in 1:5
                exp_ab = (a == b) ? I16 : Z16
                # Graded chiral Clifford {W_a, C_b} = delta_{ab} I_32 on even & odd blocks:
                @test cl55.W_oe[a] * cl55.C_eo[b] + cl55.C_oe[b] * cl55.W_eo[a] == exp_ab
                @test cl55.W_eo[a] * cl55.C_oe[b] + cl55.C_eo[b] * cl55.W_oe[a] == exp_ab
                @test cl55.W_oe[a] * cl55.W_eo[b] + cl55.W_oe[b] * cl55.W_eo[a] == Z16
                @test cl55.C_oe[a] * cl55.C_eo[b] + cl55.C_oe[b] * cl55.C_eo[a] == Z16
            end

            p10 = [0.5, -1.2, 0.3, 0.8, -0.4, 1.1, -0.7, 0.2, 0.9, -0.6]
            ps_flt = open_bruhat_pure_spinor(Float64.(lam10_int); lam_plus=2.5)
            brst_pure = og510_brst_operator(ps_flt, p10)
            @test maximum(abs.(brst_pure.pure_residuals)) < TOL
            @test brst_pure.q_sq_norm < TOL

            non_pure = Spinor16SL5(2.5, Float64.(lam10_int), ps_flt.lam_vec .+ [1.0, 0.0, 0.0, 0.0, 0.0])
            brst_non = og510_brst_operator(non_pure, p10)
            @test brst_non.q_sq_norm > 0.1

            # Talmi-Moshinsky 2-body HO separation
            tm = verify_talmi_moshinsky_separation(6)
            @test tm.max_ortho_err < TOL
            @test tm.max_energy_err < TOL

            # Index-3 nilpotent BCH / IMSRG conjugation
            N_nilp = [0.0 1.2 -0.5 0.3;
                      0.0 0.0  0.8 -0.4;
                      0.0 0.0  0.0  0.0;
                      0.0 0.0  0.0  0.0]
            @test norm(N_nilp^2) > 0.1
            A_test = [1.0 -0.3 0.5 0.2; 0.4 2.0 -0.1 0.7; -0.6 0.2 0.8 -0.5; 0.1 0.9 -0.4 1.3]
            bch = index3_nilpotent_bch(N_nilp, A_test)
            @test bch.nilp3_err == 0.0
            @test bch.inv_err < TOL
            @test bch.bch_err < TOL
            @test bch.ad5_norm < TOL

            # Range-projected Newton-Schulz hyperpower with oblique projectors P_L, P_R
            S_L = [1.0 0.2 0.0 0.1 0.0 -0.1;
                   -0.1 1.1 0.2 0.0 0.1 0.0;
                   0.0 -0.2 1.0 0.3 -0.1 0.2;
                   0.2 0.0 -0.1 1.2 0.0 -0.1;
                   0.1 -0.1 0.2 0.0 1.0 0.1;
                   -0.2 0.1 0.0 0.2 -0.1 1.1]
            S_R = [1.1 -0.1 0.2 0.0 0.1 0.0;
                   0.2 1.0 -0.1 0.2 0.0 -0.1;
                   -0.1 0.3 1.0 0.0 0.2 0.1;
                   0.0 0.1 -0.2 1.1 -0.1 0.2;
                   0.1 0.0 0.1 -0.2 1.0 0.1;
                   -0.1 0.2 0.0 0.1 -0.1 1.0]
            E4 = Diagonal([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]) |> Matrix
            P_L = S_L * E4 / S_L
            P_R = S_R * E4 / S_R
            @test norm(P_L - P_L') > 0.1
            @test norm(P_R - P_R') > 0.1
            M_core = [2.0 0.3 0.0 0.1; 0.0 1.5 -0.2 0.0; 0.1 0.0 1.2 0.4; -0.2 0.1 0.0 0.9]
            M6 = zeros(6, 6); M6[1:4, 1:4] .= M_core
            A_obl = S_L * M6 / S_R
            X0_core = 0.65 * inv(M_core)
            X0_6 = zeros(6, 6); X0_6[1:4, 1:4] .= X0_core
            X0_obl = S_R * X0_6 / S_L
            ns = range_projected_newton_schulz(A_obl, P_L, P_R, X0_obl; max_iter=20, tol=1e-13)
            @test ns.max_subspace_err < TOL
            @test ns.max_quad_law_err < TOL
            @test ns.penrose1_err < TOL
            @test ns.penrose2_err < TOL
            @test ns.residuals[end] < 1e-12

            # Cline-Campbell-Meyer Drazin inverse on index-2 non-normal matrix
            A_drz = [2.0 0.5 0.0 0.0;
                     -0.3 1.4 0.0 0.0;
                     0.4 -0.2 0.0 1.0;
                     0.1 0.3 0.0 0.0]
            drz = cline_campbell_meyer_drazin(A_drz, 2)
            @test drz.ax1_err < TOL
            @test drz.ax2_err < TOL
            @test drz.ax3_err < TOL
        end
        push!(tier_results, ("Tier 6", ts_t6))
    end
    suite_passed = true
catch e
    suite_error = e
end

mkpath(dirname(REPORT_PATH))
open(REPORT_PATH, "w") do io
    println(io, "Causal Poset Archetypes Acceptance Report")
    println(io, "Generated: $(Dates.format(now(UTC), "yyyy-mm-ddTHH:MM:SSZ"))")
    println(io, "Tolerance: float < 1e-12 (FD/RK4 scaled where noted), exact equality for rational/integer")
    println(io, "Errors covered: E1, E2, E3, E4, E5, E6, E7, E8, E9, E10, E11, E12")
    println(io, "-" ^ 72)
    total_pass = 0
    total_fail = 0
    total_err = 0
    for (label, ts) in tier_results
        p, f, e, b, cp, cf, ce, cb, dur = Test.get_test_counts(ts)
        tp = p + cp
        tf = f + cf
        te = e + ce
        total_pass += tp
        total_fail += tf
        total_err += te
        status = (tf == 0 && te == 0) ? "PASS" : "FAIL"
        @printf(io, "%-8s | %-4s | pass=%-4d fail=%-2d error=%-2d | %s | %s\n",
                label, status, tp, tf, te, dur, ts.description)
    end
    println(io, "-" ^ 72)
    @printf(io, "TOTAL    | pass=%d fail=%d error=%d\n", total_pass, total_fail, total_err)
    if suite_passed && total_fail == 0 && total_err == 0
        println(io, "ALL_CAUSAL_POSET_ARCHETYPES_PASSED")
    else
        println(io, "CAUSAL_POSET_ARCHETYPES_FAILED")
    end
end

    if suite_error !== nothing
        rethrow(suite_error)
    end
end

run_causal_poset_suite()
