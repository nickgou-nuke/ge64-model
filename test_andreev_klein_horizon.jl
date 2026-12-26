#!/usr/bin/env julia
# Black-box acceptance & regression tests for R2:
#   andreev_klein_hawking_horizon_gb10.jl (Module AndreevKleinHawkingHorizon)
#
# Verifies non-tautological mathematics, corrected +M_star sign in Klein tunneling,
# consistent MeV / fm units in Jackiw-Rebbi, BTK/ABS scattering, SU(1,1)/KG
# superradiance, Weyl-pivot Bruhat crossing, and report sentinel output.

using Test
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "scripts", "experiments", "andreev_klein_hawking_horizon_gb10.jl"))
using .AndreevKleinHawkingHorizon

const HBAR_C_MEV_FM = 197.3269804

function _get_field(nt::NamedTuple, names::Tuple{Vararg{Symbol}})
    for nm in names
        if hasproperty(nt, nm)
            return getproperty(nt, nm)
        end
    end
    error("Expected one of fields $(names) in NamedTuple with keys $(keys(nt))")
end

function _has_any_field(nt::NamedTuple, names::Tuple{Vararg{Symbol}})
    return any(nm -> hasproperty(nt, nm), names)
end

function _call_kw_or_pos(f, kwargs::NamedTuple, pos_args...)
    if applicable(f; kwargs...)
        return f(; kwargs...)
    elseif applicable(f, pos_args...)
        return f(pos_args...)
    else
        return f()
    end
end

function _sns_abs_matrix(E::Real, Delta::Real, tau::Real, phi::Real)
    alpha = acos(clamp(E / Delta, -1.0, 1.0))
    r_n = sqrt(1.0 - tau)
    t_n = sqrt(tau)
    S_N = ComplexF64[r_n t_n; t_n -r_n]
    D_plus = Diagonal(ComplexF64[exp(0.5im * phi), exp(-0.5im * phi)])
    D_minus = Diagonal(ComplexF64[exp(-0.5im * phi), exp(0.5im * phi)])
    U_phi = conj(S_N) * D_minus * S_N * D_plus
    M_abs = Matrix{ComplexF64}(I, 2, 2) - exp(-2.0im * alpha) * U_phi
    f_abs = real(exp(2.0im * alpha) * det(M_abs))
    return (M_abs=M_abs, f_abs=f_abs, alpha=alpha, U_phi=U_phi)
end

function _extract_abs_energy(res)
    if res isa Real
        return Float64(res)
    elseif res isa NamedTuple
        return Float64(_get_field(res, (:E, :E_abs, :E_pos, :E_plus, :E_branch)))
    else
        error("Unexpected return type $(typeof(res)) from solve_sns_abs")
    end
end

function main()
    @testset "R2: Andreev, Klein, SU(1,1), Jackiw-Rebbi, & Weyl-Pivot Horizon Suite" begin
        @testset "1. BTK / BdG Andreev Scattering" begin
            @test isdefined(AndreevKleinHawkingHorizon, :solve_btk_scattering)
            solve_btk = AndreevKleinHawkingHorizon.solve_btk_scattering

            Delta = 1.18 # MeV

            # 1a. Subgap regime (0 < E < Delta): |r_A|^2 + |r_N|^2 == 1, Z=0 -> |r_A|^2 == 1
            for E in (0.15, 0.59, 0.95, 1.12)
                res0 = solve_btk(E, Delta, 0.0)
                rA0 = ComplexF64(_get_field(res0, (:r_A, :rA)))
                rN0 = ComplexF64(_get_field(res0, (:r_N, :rN)))
                @test abs(abs2(rA0) - 1.0) < 1e-12
                @test abs2(rN0) < 1e-24

                for Z in (0.25, 0.8, 2.5, 10.0)
                    res = solve_btk(E, Delta, Z)
                    rA = ComplexF64(_get_field(res, (:r_A, :rA)))
                    rN = ComplexF64(_get_field(res, (:r_N, :rN)))
                    RA_exact = Delta^2 / (E^2 + (Delta^2 - E^2) * (1.0 + 2.0 * Z^2)^2)
                    @test abs(abs2(rA) + abs2(rN) - 1.0) < 1e-12
                    @test abs(abs2(rA) - RA_exact) < 1e-11
                    @test abs(abs2(rN) - (1.0 - RA_exact)) < 1e-11
                end
            end

            # 1b. Above-gap regime (E > Delta): independent BdG eigensolver + probability current
            for E in (1.25, 1.80, 3.50, 12.0)
                xi = sqrt(E^2 - Delta^2)
                H_bdg = Symmetric([xi Delta; Delta -xi])
                F_bdg = eigen(H_bdg)
                idx_pos = argmax(F_bdg.values)
                @test abs(F_bdg.values[idx_pos] - E) < 1e-12
                chi = F_bdg.vectors[:, idx_pos]
                @test norm(H_bdg * chi - E * chi) < 1e-13
                u0, v0 = abs(chi[1]), abs(chi[2])
                if u0 < v0
                    u0, v0 = v0, u0
                end
                @test abs(u0^2 + v0^2 - 1.0) < 1e-13
                @test abs(u0 * v0 - Delta / (2.0 * E)) < 1e-13
                curr_factor = u0^2 - v0^2

                for Z in (0.0, 0.4, 1.5, 6.0)
                    res = solve_btk(E, Delta, Z)
                    rA = ComplexF64(_get_field(res, (:r_A, :rA)))
                    rN = ComplexF64(_get_field(res, (:r_N, :rN)))
                    te = ComplexF64(_get_field(res, (:t_e, :te)))
                    th = ComplexF64(_get_field(res, (:t_h, :th)))
                    total_curr = abs2(rA) + abs2(rN) + (abs2(te) + abs2(th)) * curr_factor
                    @test abs(total_curr - 1.0) < 1e-12
                    if Z == 0.0
                        @test abs2(rN) < 1e-24
                        @test abs2(th) < 1e-24
                    end
                end
            end

            # 1c. Normal-metal limits: Z -> infinity and Delta -> 0+
            res_highZ = solve_btk(1.80, Delta, 200.0)
            @test abs2(ComplexF64(_get_field(res_highZ, (:r_N, :rN)))) > 0.999
            @test abs2(ComplexF64(_get_field(res_highZ, (:r_A, :rA)))) < 1e-6

            Z_test = 0.7
            res_normal = solve_btk(2.0, 1e-7, Z_test)
            rN_norm = abs2(ComplexF64(_get_field(res_normal, (:r_N, :rN))))
            rA_norm = abs2(ComplexF64(_get_field(res_normal, (:r_A, :rA))))
            te_norm = abs2(ComplexF64(_get_field(res_normal, (:t_e, :te))))
            @test rA_norm < 1e-12
            @test abs(rN_norm - Z_test^2 / (1.0 + Z_test^2)) < 1e-10
            @test abs(te_norm - 1.0 / (1.0 + Z_test^2)) < 1e-10
        end

        @testset "2. SNS Andreev Bound State Secular Solver" begin
            @test isdefined(AndreevKleinHawkingHorizon, :solve_sns_abs)
            solve_sns = AndreevKleinHawkingHorizon.solve_sns_abs
            Delta = 1.18

            # 2a. Transparent junction (tau = 1): 4pi-periodic crossings E = +/- Delta*cos(phi/2)
            res_0 = solve_sns(Delta, 1.0, 0.0)
            res_pi = solve_sns(Delta, 1.0, Float64(pi))
            res_2pi = solve_sns(Delta, 1.0, 2.0 * Float64(pi))
            res_4pi = solve_sns(Delta, 1.0, 4.0 * Float64(pi))

            E0 = _extract_abs_energy(res_0)
            Epi = _extract_abs_energy(res_pi)
            E2pi = _extract_abs_energy(res_2pi)
            E4pi = _extract_abs_energy(res_4pi)

            @test abs(abs(E0) - Delta) < 1e-10
            @test abs(Epi) < 1e-10
            @test abs(abs(E2pi) - Delta) < 1e-10
            @test abs(abs(E4pi) - Delta) < 1e-10

            # If the returned energy tracks the single 4pi-periodic signed branch, verify exact signs
            if sign(E0) != sign(E2pi)
                @test abs(E0 - Delta) < 1e-10
                @test abs(E2pi + Delta) < 1e-10
                @test abs(E4pi - Delta) < 1e-10
            end

            # Verify no spurious Delta/sqrt(2) root in f_ABS while Re(det M_ABS) vanishes spuriously
            for phi in (0.3, 1.1, 2.2)
                tau_nt = 0.6
                spurious_E = Delta / sqrt(2.0)
                chk_spur = _sns_abs_matrix(spurious_E, Delta, tau_nt, phi)
                @test abs(real(det(chk_spur.M_abs))) < 1e-13
                @test abs(chk_spur.f_abs) > 0.05

                res_nt = solve_sns(Delta, tau_nt, phi)
                E_nt = _extract_abs_energy(res_nt)
                E_exact = Delta * sqrt(1.0 - tau_nt * sin(0.5 * phi)^2)
                @test abs(abs(E_nt) - E_exact) < 1e-10

                chk_root = _sns_abs_matrix(E_nt, Delta, tau_nt, phi)
                @test abs(chk_root.f_abs) < 1e-10
                @test minimum(svdvals(chk_root.M_abs)) < 1e-10
                if res_nt isa NamedTuple && _has_any_field(res_nt, (:f_ABS, :f_abs))
                    @test abs(_get_field(res_nt, (:f_ABS, :f_abs))) < 1e-10
                end
            end

            # 2b. Avoided crossing gap 2 * Delta * sqrt(1 - tau) at phi = pi for tau < 1
            for tau in (0.95, 0.75, 0.40)
                res_gap = solve_sns(Delta, tau, Float64(pi))
                E_gap_half = abs(_extract_abs_energy(res_gap))
                @test abs(2.0 * E_gap_half - 2.0 * Delta * sqrt(1.0 - tau)) < 1e-10
            end
        end

        @testset "3. 1D Dirac Step Klein Tunneling & Spinor Continuity" begin
            @test isdefined(AndreevKleinHawkingHorizon, :solve_dirac_step_klein)
            solve_klein = AndreevKleinHawkingHorizon.solve_dirac_step_klein

            M_star = 563.4
            E_inc = 580.0
            V_super = 1250.0

            res_k = solve_klein(E_inc, M_star, V_super)
            r = ComplexF64(_get_field(res_k, (:r, :r_klein)))
            t = ComplexF64(_get_field(res_k, (:t, :t_klein)))
            T_K = Float64(_get_field(res_k, (:T_Klein, :T_klein, :T)))
            kappa_K = Float64(_get_field(res_k, (:kappa_K, :kappa)))

            # Verify +M_star sign fix (exact T_Klein ~ 0.132162 vs buggy -M_star value ~ 0.8248)
            k_in = sqrt(E_inc^2 - M_star^2)
            q_sea = sqrt((E_inc - V_super)^2 - M_star^2)
            kappa_expected = (k_in * (E_inc - V_super + M_star)) / (q_sea * (E_inc + M_star))
            r_expected = (kappa_expected + 1.0) / (kappa_expected - 1.0)
            T_expected = 1.0 - abs2(r_expected)
            @test abs(real(kappa_K) - kappa_expected) < 1e-12
            @test abs(imag(kappa_K)) < 1e-14
            @test abs(abs2(r) + T_K - 1.0) < 1e-12
            @test abs(T_K - T_expected) < 1e-12
            @test abs(T_K - 0.132162) < 1e-5
            @test abs(T_K - 0.8248) > 0.5

            # Independent spinor continuity & Dirac current j = psi' * sigma_1 * psi
            sigma1 = ComplexF64[0 1; 1 0]
            psi_inc = ComplexF64[1.0, k_in / (E_inc + M_star)]
            psi_refl = r * ComplexF64[1.0, -k_in / (E_inc + M_star)]
            p_trans = -q_sea
            psi_trans = t * ComplexF64[1.0, p_trans / (E_inc - V_super + M_star)]
            @test norm((psi_inc + psi_refl) - psi_trans) < 1e-12

            j_inc = real(dot(psi_inc, sigma1 * psi_inc))
            j_refl = real(dot(psi_refl, sigma1 * psi_refl))
            j_trans = real(dot(psi_trans, sigma1 * psi_trans))
            @test abs((j_inc + j_refl) - j_trans) < 1e-12
            @test abs(j_trans / j_inc - T_K) < 1e-12
            @test abs(-j_refl / j_inc - abs2(r)) < 1e-12

            # Superradiant negative-Krein branch (p_trans = +q_sea): |r_sr|^2 - |T_sr| == 1
            if res_k isa NamedTuple && _has_any_field(res_k, (:r_sr, :T_sr))
                r_sr = ComplexF64(_get_field(res_k, (:r_sr,)))
                T_sr = Float64(_get_field(res_k, (:T_sr,)))
                @test abs(abs2(r_sr) - abs(T_sr) - 1.0) < 1e-12
                @test abs2(r_sr) > 1.0
            else
                # Independently verify the 2x2 negative-Krein branch gives |r_sr|^2 - |T_sr| == 1
                A_sr = ComplexF64[-1.0 1.0; k_in / (E_inc + M_star) q_sea / (E_inc - V_super + M_star)]
                b_sr = ComplexF64[1.0, k_in / (E_inc + M_star)]
                sol_sr = A_sr \ b_sr
                r_sr_chk, t_sr_chk = sol_sr[1], sol_sr[2]
                psi_tr_sr = t_sr_chk * ComplexF64[1.0, q_sea / (E_inc - V_super + M_star)]
                T_sr_chk = real(dot(psi_tr_sr, sigma1 * psi_tr_sr)) / j_inc
                @test T_sr_chk < 0.0
                @test abs(abs2(r_sr_chk) - abs(T_sr_chk) - 1.0) < 1e-12
            end

            # Sub-threshold propagating regime (V_0 < E_inc - M_star)
            res_sub = solve_klein(E_inc, M_star, 5.0)
            r_sub = ComplexF64(_get_field(res_sub, (:r, :r_klein)))
            T_sub = Float64(_get_field(res_sub, (:T_Klein, :T_klein, :T)))
            @test abs(abs2(r_sub) + T_sub - 1.0) < 1e-12
            @test 0.0 < T_sub <= 1.0

            res_free = solve_klein(E_inc, M_star, 0.0)
            @test abs2(ComplexF64(_get_field(res_free, (:r, :r_klein)))) < 1e-24
            @test abs(Float64(_get_field(res_free, (:T_Klein, :T_klein, :T))) - 1.0) < 1e-12

            # Evanescent gap regime (|E_inc - V_0| < M_star)
            res_ev = solve_klein(E_inc, M_star, 500.0)
            r_ev = ComplexF64(_get_field(res_ev, (:r, :r_klein)))
            T_ev = Float64(_get_field(res_ev, (:T_Klein, :T_klein, :T)))
            @test abs(abs2(r_ev) - 1.0) < 1e-12
            @test abs(T_ev) < 1e-12
        end

        @testset "4. SU(1,1) Transfer Matrix & Klein-Gordon Step Superradiance" begin
            @test isdefined(AndreevKleinHawkingHorizon, :solve_su11_superradiance)
            @test isdefined(AndreevKleinHawkingHorizon, :solve_su11_multistep)
            @test isdefined(AndreevKleinHawkingHorizon, :solve_kg_superradiant_step)
            solve_su11 = AndreevKleinHawkingHorizon.solve_su11_superradiance
            solve_multi = AndreevKleinHawkingHorizon.solve_su11_multistep
            solve_kg = AndreevKleinHawkingHorizon.solve_kg_superradiant_step

            J_krein = ComplexF64[1 0; 0 -1]

            for (delta, kappa, L) in ((0.15, 0.72 * exp(0.3im), 0.95),
                                      (0.0, 1.10 * exp(-0.4im), 0.80))
                res_su11 = solve_su11(delta, kappa, L)
                M_mat = Matrix{ComplexF64}(res_su11.M)
                @test size(M_mat) == (2, 2)
                @test norm(M_mat' * J_krein * M_mat - J_krein) < 1e-12
                @test abs(det(M_mat) - 1.0) < 1e-12
                alpha = M_mat[1, 1]
                beta = M_mat[1, 2]
                @test abs(abs2(alpha) - abs2(beta) - 1.0) < 1e-12
                @test abs2(alpha) > 1.0
            end

            res_multi = solve_multi([0.3, 0.4, 0.25], [0.1, -0.2, 0.15],
                                    [0.6, 0.8 * exp(0.5im), 0.5])
            M_multi = Matrix{ComplexF64}(res_multi.M)
            @test norm(M_multi' * J_krein * M_multi - J_krein) < 1e-12
            @test abs(det(M_multi) - 1.0) < 1e-12
            @test abs(abs2(M_multi[1, 1]) - abs2(M_multi[1, 2]) - 1.0) < 1e-12
            @test abs2(M_multi[1, 1]) > 1.0

            # 1D Klein-Gordon step Krein flux: |r_KG|^2 - (q/k)|t_KG|^2 == 1 with |r_KG|^2 > 1
            for (omega, m, V_0) in ((2.5, 1.0, 6.0), (3.0, 1.2, 8.5))
                res_kg = solve_kg(omega, m, V_0)
                @test abs2(res_kg.r_KG) > 1.0
                @test abs(abs2(res_kg.r_KG) - (res_kg.q / res_kg.k) * abs2(res_kg.t_KG) - 1.0) < 1e-12
                @test res_kg.bc_err < 1e-13
            end
            # Resonance V_0 == 2*omega throws ArgumentError
            @test_throws ArgumentError solve_kg(2.5, 1.0, 5.0)
        end

        @testset "5. Jackiw-Rebbi Lattice Operator & Consistent MeV/fm Units" begin
            @test isdefined(AndreevKleinHawkingHorizon, :solve_jackiw_rebbi_lattice)
            solve_jr = AndreevKleinHawkingHorizon.solve_jackiw_rebbi_lattice

            res81 = solve_jr(; L_fm=10.0, N_lat=81, M0_MeV=100.0, xi_fm=1.5)
            D81 = Matrix{Float64}(res81.D)
            H81 = Matrix{Float64}(res81.H_lat)
            N_lat = size(D81, 2)
            @test size(D81) == (N_lat - 1, N_lat)
            @test size(H81) == (2 * N_lat - 1, 2 * N_lat - 1)

            # Chiral anticommutation {H_lat, Gamma_5} = 0
            Gamma5 = Diagonal(vcat(ones(N_lat - 1), -ones(N_lat)))
            @test norm(H81 * Gamma5 + Gamma5 * H81) < 1e-12

            # Zero mode & chirality
            @test abs(res81.E_0) < 1e-12
            v0_norm = res81.v_0 / norm(res81.v_0)
            @test norm(D81 * v0_norm) / opnorm(D81) < 1e-14
            @test norm(D81 * v0_norm) < 1e-11
            psi0 = vcat(zeros(N_lat - 1), v0_norm)
            chirality = dot(psi0, Gamma5 * psi0)
            @test abs(abs(chirality) - 1.0) < 1e-12

            # Localization > 1e3 and continuum profile comparison
            mid_idx = cld(N_lat, 2)
            loc_ratio = abs2(v0_norm[mid_idx]) / max(abs2(v0_norm[1]), abs2(v0_norm[end]))
            @test loc_ratio > 1e3
            xs81 = collect(range(-10.0, 10.0; length=N_lat))
            exponent = 100.0 * 1.5 / HBAR_C_MEV_FM
            v0_cont = sech.(xs81 ./ 1.5) .^ exponent
            v0_cont ./= norm(v0_cont)
            @test abs(abs(dot(v0_norm, v0_cont)) - 1.0) < 1e-2

            # Grid refinement N_lat = 81 -> 161 gives ~4x 2nd-order profile convergence
            res161 = solve_jr(; L_fm=10.0, N_lat=161, M0_MeV=100.0, xi_fm=1.5)
            @test norm(res161.D * res161.v_0) / opnorm(res161.D) < 1e-14
            @test res161.profile_l2_err < 0.35 * res81.profile_l2_err

            # Box-size refinement L_fm = 10 -> 20 converges bulk gap E_gap toward M0 = 100 MeV
            res_L20 = solve_jr(; L_fm=20.0, N_lat=161, M0_MeV=100.0, xi_fm=1.5)
            @test abs(res_L20.E_gap - 100.0) < abs(res161.E_gap - 100.0)
            @test abs(res_L20.E_gap - 100.0) < 5.0

            # Explicit physical unit scaling:
            # 1) Scaling M0 -> 2*M0 and xi -> xi/2 keeps dimensionless nu = M0*xi/(hbar*c) fixed,
            #    so continuum & box-shifted threshold E_gap scales by 2x.
            res_scaled = solve_jr(; L_fm=20.0, N_lat=161, M0_MeV=200.0, xi_fm=0.75)
            @test abs(res_scaled.E_gap / res_L20.E_gap - 2.0) < 0.05
            # 2) Increasing M0 at fixed xi=1.5 enters nu > 1 (excited bound state < M0) and sharpens localization
            res_2M0 = solve_jr(; L_fm=10.0, N_lat=161, M0_MeV=200.0, xi_fm=1.5)
            @test res_2M0.E_gap < 200.0
            @test res_2M0.loc_ratio > res161.loc_ratio
        end

        @testset "6. Weyl-Pivot / Bruhat Atlas Crossing" begin
            @test isdefined(AndreevKleinHawkingHorizon, :verify_weyl_pivot_bruhat_crossing)
            verify_bruhat = AndreevKleinHawkingHorizon.verify_weyl_pivot_bruhat_crossing

            for N_so in (2, 3)
                res_b = verify_bruhat(; N=N_so)
                W_p = Matrix{Float64}(res_b.W_p)
                dim_b = 2 * N_so
                I_b = Matrix{Float64}(I, dim_b, dim_b)

                # Standard chart I + R(pi) is singular; pivoted chart I + W_p R(pi) is well-conditioned
                @test res_b.sv_wall < 1e-14
                @test iseven(res_b.neg_eigenspace_dim) && res_b.neg_eigenspace_dim >= 2
                @test norm(W_p * W_p - I_b) < 1e-14
                @test norm(W_p' * W_p - I_b) < 1e-14
                @test abs(abs(det(W_p)) - 1.0) < 1e-14
                @test res_b.cond_pi < 1.0 + 1e-12
                @test res_b.max_cond_near_pi < 10.0
                @test res_b.max_skew_err < 1e-12
                @test res_b.max_recon_err < 1e-13
                @test res_b.max_transition_err < 1e-13
                # 23 of 25 grid points lie on pivoted chart (endpoints 0, 2pi sit on unpivoted chart)
                @test res_b.n_pivoted_eval >= 23
                @test res_b.n_overlap_eval >= 20
            end
        end

        @testset "7. End-to-End Suite & Sentinel Report" begin
            AndreevKleinHawkingHorizon.run_horizon_suite()
            @test isfile(AndreevKleinHawkingHorizon.REPORT_PATH)
            report_txt = read(AndreevKleinHawkingHorizon.REPORT_PATH, String)
            @test occursin("ALL_HORIZON_SCATTERING_CHECKS_PASSED", report_txt)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
