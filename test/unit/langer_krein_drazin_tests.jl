using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "LangerKreinDrazinCertifier.jl"))
using .LangerKreinDrazinCertifier

@testset "Langer Definitizable Krein & Drazin Certifier" begin
    @testset "Cayley–Hestenes Krein-Unitary Rotor" begin
        η = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix
        # Krein-skew generator B^[†] = -B
        B_raw = [0.0  0.2  0.4 -0.1;
                -0.2  0.0  0.1  0.3;
                 0.4  0.1  0.0  0.25;
                -0.1  0.3 -0.25 0.0]
        B = 0.5 * (B_raw - krein_adjoint(η, B_raw))
        res = cayley_krein_rotor(η, B)
        @test res.skew_err < 1e-14
        @test res.unitary_err < 1e-14
    end

    @testset "Langer Index-2 QRPA with Goldstone Jordan Block" begin
        # 4x4 Krein space η = diag(1, 1, -1, -1)
        η = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix{ComplexF64}
        # Construct R so S = R' * R has a Krein-null vector q = [1, 0, 1, 0]/sqrt(2) in ker(S)
        # while remaining positive semidefinite and coupling active modes
        R = ComplexF64[
            1.0  0.2 -1.0  0.1;
            0.0  1.5  0.0 -0.4;
            0.3 -0.2 -0.3  1.2
        ]
        # Verify q = [1, 0, 1, 0] is in ker(R) and is Krein-null
        q = ComplexF64[1, 0, 1, 0]
        @test norm(R * q) < 1e-14
        @test abs(krein_inner(η, q, q)) < 1e-14

        audit = langer_definitizable_qrpa_audit(η, R; algorithm=:schur_sylvester)
        @test audit.passed
        @test audit.drazin_index == 2
        @test audit.nrad2_err < 1e-12
        @test audit.pcore_krein_err < 1e-12
        @test audit.pq_krein_orth_err < 1e-12
        @test audit.goldstone_null_err < 1e-12
        @test audit.max_nonzero_imag < 1e-12
        @test audit.min_nonzero_krein_norm > 0.1
        @test audit.sq_match_err < 1e-14
    end

    @testset "Langer Ozaki-NS + Dikin Backend Agreement (Doubled Real Krein-Skew)" begin
        η = Diagonal([1.0, 1.0, 1.0, -1.0, -1.0, -1.0]) |> Matrix{Float64}
        # Row 1 = η*q ensures q = [1,0,0,1,0,0] ∈ ker(M) ∩ im(M), forcing index-2 Jordan block
        R = [
            1.0  0.0  0.0 -1.0  0.0  0.0;
            0.0  1.8 -0.2  0.0 -0.5  0.4;
            0.2  0.1  2.1 -0.2  0.3 -0.7;
            0.0  0.0  0.0  0.0  0.0  0.0
        ]
        a_schur = langer_definitizable_qrpa_audit(η, R; algorithm=:schur_sylvester)
        @test a_schur.passed
        @test a_schur.drazin_index == 2

        # Doubled real Krein-skew dynamical generator A_dyn_R = [0 -M; M 0] (oscillatory ±iω)
        M = η * (R' * R)
        Z = zeros(6, 6)
        A_dyn_R = [Z -M; M Z]
        s_schur = LangerKreinDrazinCertifier.DTC.drazin_split(A_dyn_R; algorithm=:schur_sylvester)
        s_ozaki = LangerKreinDrazinCertifier.DTC.drazin_split(
            A_dyn_R; algorithm=:ozaki_newton_schulz, dikin_renorm=true, spectrum_hint=:imaginary_qrpa
        )
        @test s_schur.k == 2
        @test s_ozaki.k == 2
        @test norm(s_schur.A_D - s_ozaki.A_D) < 1e-10
        @test norm(s_ozaki.N_rad * s_ozaki.N_rad) < 1e-10
    end

    @testset "Hackl–Bianchi Relative Complex Structure Δ = -J1 J2" begin
        J1 = [0.0 -1.0; 1.0 0.0]
        # Boosted/squeezed complex structure J2 = S J1 S^-1
        S = Diagonal([exp(0.7), exp(-0.7)]) |> Matrix
        J2 = S * J1 * inv(S)
        rel = relative_complex_structure_invariants(J1, J2)
        @test abs(rel.complexity - 0.7) < 1e-12
    end

    @testset "Metriplectic Bicomplex Loxodromic Laws" begin
        eta4 = [0.0 0 1 0; 0 0 0 1; 1 0 0 0; 0 1 0 0]
        J_para = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix
        I_osc = [0.0 -1 0 0; 1 0 0 0; 0 0 0 -1; 0 0 1 0]
        K_mix = J_para * I_osc
        γ, ω = 0.37, 1.42
        A_lox = γ * J_para + ω * I_osc
        z = [1.3, -0.8, 2.1, 0.5]

        @test norm(J_para * I_osc - I_osc * J_para) < 1e-15
        @test norm(K_mix * K_mix + I) < 1e-15
        @test abs(dot(eta4 * z, A_lox * z)) < 1e-14
        @test abs(dot(J_para * z, (ω * I_osc) * z)) < 1e-14
        @test abs(dot(J_para * z, A_lox * z) - γ * sum(abs2, z)) < 1e-14
    end

    @testset "PSL(2, C) Tr² Classification & Langer Quartet Factorization" begin
        @test classify_mobius_tr_sq(im) == :loxodromic
        @test classify_mobius_tr_sq(2.0 + 0im) == :parabolic
        @test classify_mobius_tr_sq(1.0 + 0im) == :elliptic
        @test classify_mobius_tr_sq(3.0 + 0im) == :hyperbolic

        errs = langer_quartet_factorization_check(1.25 - 0.7im, 1.4, 0.35)
        @test errs.hyp_err < 1e-14
        @test errs.quartet_err < 1e-14
    end

    @testset "Rieffel–Van Daele Halmos ↔ Bogoliubov ↔ Squared Drazin" begin
        θ = 0.84
        P = [1.0 0.0; 0.0 0.0]
        Q = [cos(θ)^2 cos(θ)*sin(θ); cos(θ)*sin(θ) sin(θ)^2]
        T = 0.5 * (P + Q)
        @test norm(T * (I - T) - 0.25 * (P - Q)^2) < 1e-15
        @test norm((P - Q)^2 - (sin(θ)^2) * I) < 1e-15

        u, v = cos(θ / 2), sin(θ / 2)
        ε = 2 * log(u / v)
        @test abs(log(1 + exp(-ε)) - (-log(1 - v^2))) < 1e-14

        eta4 = [0.0 0 1 0; 0 0 0 1; 1 0 0 0; 0 1 0 0]
        J_para = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix
        ch, sh = cosh(0.65), sinh(0.65)
        @test norm(eta4 * (ch * I + sh * J_para) * eta4 - (ch * I - sh * J_para)) < 1e-15
    end

    @testset "Cubic Dirac-Sea Langer & Massieu Subtlety A/B Audits" begin
        # 2x2 Goldstone Jordan block + 1 valence mode (0.8 <= Ω_gap=1.5) + 1 Dirac-sea mode (2.4 >= 1.5)
        η = Diagonal([1.0, -1.0, 1.0, -1.0]) |> Matrix
        N2 = [0.5 -0.5; 0.5 -0.5]  # N2^2 = 0
        M = zeros(4, 4)
        M[1:2, 1:2] = N2
        M[3, 3] = 0.8
        M[4, 4] = 2.4
        res = cubic_dirac_sea_langer_audit(η, M, 1.5)
        @test res.min_re_quad >= -1e-12
        @test res.index2_err < 1e-12
        @test res.comm_err < 1e-12

        # Subtlety A & B
        m1 = massieu_first_law_and_overlap_audit([1.0, 2.0, 3.0], 0.75, 0.84)
        m2 = massieu_first_law_and_overlap_audit([1.5, 2.5, 3.5], 0.75, 0.0)
        @test m1.legendre_err < 1e-13
        @test m1.energy_readout > 0.0
        @test m1.dphi_dgap < 0.0
        @test m2.phi_thermal < m1.phi_thermal
        @test abs(m2.phi_overlap) < 1e-15
        @test m1.phi_overlap > 0.0

        # Mostafazadeh (2006) core metric C = M_core (B_core^D)^{1/2}, η_+ = H_core (B_core^D)^{1/2}
        η_m = Diagonal([1.0, 1.0, -1.0, -1.0]) |> Matrix
        R_m = [1.2 0.3 0.0 0.0;
               0.0 0.9 0.0 0.0;
               0.0 0.0 1.4 0.1;
               0.0 0.0 0.0 1.1]
        mos = mostafazadeh_core_metric_audit(η_m, R_m)
        @test mos.ok
        @test mos.c_inv_err < 1e-10
        @test mos.intertwine_err < 1e-10
        @test mos.eta_c_err < 1e-10
        @test mos.q_ann_err < 1e-10
        @test mos.bog_unitary_err < 1e-10
        @test mos.bog_cong_err < 1e-10
    end
end
