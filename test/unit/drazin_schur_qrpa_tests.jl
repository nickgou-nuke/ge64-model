# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2
using NuclearV2.DrazinSchurQRPA
using NuclearV2.GoldstoneThoulessValatin: verify_drazin_symplectic_certificates
using NuclearV2.CovariantSouriauBakamjianThomas: minkowski_dot,
                                                  lorentz_boost_matrix,
                                                  lorentz_transform_souriau_element,
                                                  lorentz_transform_poincare_charges,
                                                  covariant_souriau_pairing

function _j2_canonical(::Type{T}=Float64) where {T<:Number}
    return T[0 1; -1 0]
end

function _block_j(::Type{T}, k::Int) where {T<:Number}
    J = zeros(T, 2k, 2k)
    J2 = _j2_canonical(T)
    for i in 1:k
        idx = (2i - 1):(2i)
        J[idx, idx] .= J2
    end
    return J
end

function _build_coupled_qrpa(H_core::AbstractMatrix{T}, M_rad::AbstractMatrix{T}, S::AbstractMatrix{T}) where {T<:Number}
    nc = size(H_core, 1)
    nr = size(M_rad, 1)
    Jc = _block_j(T, nc ÷ 2)
    Jr = _block_j(T, nr ÷ 2)
    n = nc + nr
    M0 = zeros(T, n, n)
    M0[1:nc, 1:nc] .= -Jc * H_core
    M0[(nc + 1):n, (nc + 1):n] .= M_rad
    J0 = zeros(T, n, n)
    J0[1:nc, 1:nc] .= Jc
    J0[(nc + 1):n, (nc + 1):n] .= Jr
    S_inv = inv(S)
    return S * M0 * S_inv, transpose(S_inv) * J0 * S_inv, S_inv
end

@testset "DrazinSchurQRPA, Rotational Band & Twistor Bakamjian-Thomas Lift" begin
    @testset "1. Δ → 0 deformation across {1.0, 1e-2, 1e-6, 1e-12, 1e-16, 0.0} without SingularException" begin
        κ = 2.0
        p_trial = [0.0, 1.0]
        tol = 1e-7

        for Δ in (1.0, 1e-2, 1e-6, 1e-12, 1e-16, 0.0)
            M, J = lambda_delta_deformation_matrix(κ, Δ)
            split = drazin_schur_qrpa(M, J; tol=tol)
            @test split isa DrazinSchurQRPASplit{ComplexF64}

            # Constructor form on DrazinSchurQRPASplit matches drazin_schur_qrpa
            split_ctor = DrazinSchurQRPASplit(M, J; tol=tol)
            @test norm(split_ctor.M_D - split.M_D) < 1e-14

            # Total stability pairing (M p)^T J p == κ for ALL Δ
            μ_stab = extract_qrpa_stability_pairing(split, p_trial)
            @test isapprox(real(μ_stab), κ; atol=1e-12)
            @test abs(imag(μ_stab)) < 1e-12
            @test split.symplectic_residual < 1e-12

            # Eigenvalues are ±√(κ Δ)
            lam = sqrt(κ * Δ)
            μ_rad = extract_qrpa_inverse_inertia(split, p_trial)
            if lam > tol
                # Δ ∈ {1.0, 1e-2, 1e-6, 1e-12} at tol = 1e-7: invertible core regime
                @test split.core_dim == 2
                @test split.rad_dim == 0
                @test norm(split.N_rad) == 0.0
                @test !split.is_nilpotent_limit
                @test isapprox(real(μ_rad), 0.0; atol=1e-12)
                @test split.drazin_residual / max(1.0, norm(split.M_D)) < 1e-11
            else
                # Δ ∈ {1e-16, 0.0} at tol = 1e-7: eigenvalues fall in the radical
                @test split.core_dim == 0
                @test split.rad_dim == 2
                @test split.is_nilpotent_limit
                @test isapprox(real(μ_rad), κ; atol=1e-12)
                @test split.drazin_residual < 1e-12
            end

            # Read-only bridge to GoldstoneThoulessValatin certificates
            if Δ == 0.0 || lam > tol
                certs = verify_drazin_symplectic_certificates(to_drazin_core_radical(split), split.J)
                @test maximum(values(certs)) / max(1.0, norm(split.M_D)) < 1e-11
            end
        end

        # At tol = 1e-5, Δ = 1e-12 has |λ| ≈ 1.414e-6 ≤ tol and falls in the radical
        M_12, J_12 = lambda_delta_deformation_matrix(κ, 1e-12)
        split_12_rad = drazin_schur_qrpa(M_12, J_12; tol=1e-5)
        @test split_12_rad.core_dim == 0
        @test split_12_rad.rad_dim == 2
        @test split_12_rad.is_nilpotent_limit
        @test isapprox(real(extract_qrpa_inverse_inertia(split_12_rad, p_trial)), κ; atol=1e-12)
        @test isapprox(real(extract_qrpa_stability_pairing(split_12_rad, p_trial)), κ; atol=1e-12)

        # lambda_delta_transition_check helper across both regimes
        tr_core = lambda_delta_transition_check(κ, 1e-2; tol=1e-6)
        @test !tr_core.is_nilpotent_limit
        @test isapprox(tr_core.mu_radical, 0.0; atol=1e-12)
        @test isapprox(tr_core.mu_total, κ; atol=1e-12)
        @test isapprox(tr_core.casimir_delta, κ * 1e-2; atol=1e-14)

        tr_nil = lambda_delta_transition_check(κ, 0.0; tol=1e-6)
        @test tr_nil.is_nilpotent_limit
        @test isapprox(tr_nil.mu_radical, κ; atol=1e-12)
        @test isapprox(tr_nil.mu_total, κ; atol=1e-12)
        @test tr_nil.casimir_delta == 0.0
    end

    @testset "2. Infinity twistor O_Lambda paired with J_twistor across Λ ∈ {1.2, 1e-6, 0.0}" begin
        J_twistor = twistor_symplectic_form()
        @test size(J_twistor) == (4, 4)
        @test transpose(J_twistor) == -J_twistor
        @test J_twistor * J_twistor == -Matrix{Float64}(I, 4, 4)

        for Λ in (1.2, 1e-6, 0.0)
            O_Lambda = infinity_twistor_matrix(; Lambda=Λ)
            @test norm(O_Lambda * O_Lambda + (Λ / 6.0) * Matrix{Float64}(I, 4, 4)) < 1e-14

            split = drazin_schur_qrpa(O_Lambda, J_twistor; tol=1e-6)
            @test split.symplectic_residual < 1e-12
            if Λ == 0.0
                @test split.core_dim == 0
                @test split.rad_dim == 4
                @test split.is_nilpotent_limit
                @test split.nilpotent_residual < 1e-12
                @test split.drazin_residual < 1e-12
            else
                @test split.core_dim == 4
                @test split.rad_dim == 0
                @test !split.is_nilpotent_limit
                @test split.drazin_residual / max(1.0, norm(split.M_D)) < 1e-11
            end
        end
    end

    @testset "3. solve_cranking_response on T22 Schur-Sylvester block, rad_dim == 0 fallback & -X sign test" begin
        # 3a. rad_dim == 0 fallback uses u = M_D * q
        M_inv, J_inv = lambda_delta_deformation_matrix(2.0, 0.5)
        split_inv = drazin_schur_qrpa(M_inv, J_inv; tol=1e-7)
        @test split_inv.rad_dim == 0
        q_inv = [1.3, -0.7]
        resp_inv = solve_cranking_response(split_inv, q_inv)
        @test !resp_inv.in_radical
        @test resp_inv.radical_leakage == 0.0
        @test resp_inv.residual < 1e-11
        @test norm(resp_inv.u - split_inv.M_D * ComplexF64.(q_inv)) < 1e-12

        # 3b. Upper-triangular coupled [core | rad] system with X ≠ 0 proving -X (not +X) is required
        μ_tri = 2.5
        M_tri = Float64[
            2.0  0.5  1.5 -0.8;
            0.0  3.0  0.6  1.2;
            0.0  0.0  0.0  μ_tri;
            0.0  0.0  0.0  0.0
        ]
        J_dummy = _block_j(Float64, 2)
        split_tri = drazin_schur_qrpa(M_tri, J_dummy; tol=1e-8)
        @test split_tri.core_dim == 2
        @test split_tri.rad_dim == 2
        @test norm(split_tri.X) > 0.1

        # Canonical Goldstone zero-mode vector q ∈ ker(M) ⊆ im(Q_rad):
        # Q_schur = [I 0; 0 0] complemented => Q_schur = [0 -X; 0 I], so col 1 of Q_rad is [-X[:,1]; 1; 0]
        # Wait: (M_tri * [-X[:,1]; 1; 0]) = [-T11 * X[:,1] + T12[:,1]; 0; 0] = 0!
        q_tri = split_tri.Z * vcat(-split_tri.X[:, 1], ComplexF64[1.0, 0.0])
        @test norm(split_tri.M * q_tri) < 1e-12
        @test norm(split_tri.M_D * q_tri) < 1e-12

        resp_tri = solve_cranking_response(split_tri, q_tri)
        @test resp_tri.in_radical
        @test resp_tri.residual < 1e-11
        @test resp_tri.radical_leakage < 1e-11
        @test norm(split_tri.M * resp_tri.u - q_tri) < 1e-11

        # Verify +X fails both M u = q and Q_rad invariance
        r = split_tri.core_dim
        q2 = (split_tri.Z' * q_tri)[(r + 1):end]
        w2 = pinv(split_tri.T22; rtol=1e-12) * q2
        u_wrong_sign = split_tri.Z * vcat(+split_tri.X * w2, w2)
        @test norm(split_tri.M * u_wrong_sign - q_tri) > 0.1
        @test norm(split_tri.P_core * u_wrong_sign) > 0.1

        # 3c. Non-orthogonally conjugated upper-triangular coupled system (dense Z, T11, T12, T22, X != 0)
        U_rot = Matrix(qr(Float64[1.2 -0.4 0.3 0.7; 0.5 1.1 -0.2 0.4; -0.3 0.6 1.3 -0.5; 0.2 -0.3 0.4 0.9]).Q)
        M_rot = U_rot * M_tri * transpose(U_rot)
        split_rot = drazin_schur_qrpa(M_rot, J_dummy; tol=1e-6)
        @test split_rot.core_dim == 2 && split_rot.rad_dim == 2
        q_rot = U_rot * vcat(-split_tri.X[:, 1], Float64[1.0, 0.0])
        @test norm(split_rot.M_D * q_rot) < 1e-12
        resp_rot = solve_cranking_response(split_rot, q_rot)
        @test resp_rot.in_radical
        @test resp_rot.residual < 1e-11
        @test resp_rot.radical_leakage < 1e-11

        # 3d. Coupled 6x6 symplectic QRPA matrix with index-2 Goldstone mode
        H_core = [2.0 0.3 -0.1 0.2; 0.3 1.7 0.2 -0.1; -0.1 0.2 2.2 0.4; 0.2 -0.1 0.4 1.9]
        μ_q = 1.65
        S = [
            1.1  0.2  0.0  0.1  0.35 -0.2;
           -0.1  1.05 0.2  0.0 -0.25  0.4;
            0.15 -0.1 1.1  0.2  0.3   0.1;
            0.05 0.25 -0.15 0.95 -0.3  0.45;
            0.25 -0.15 0.1  0.15 1.1  -0.2;
           -0.15 0.3  -0.2  0.1  0.15  1.0
        ]
        M6, J6, _ = _build_coupled_qrpa(H_core, [0.0 μ_q; 0.0 0.0], S)
        split6 = drazin_schur_qrpa(M6, J6; tol=1e-6)
        q6 = S * [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        @test norm(split6.M_D * q6) < 1e-12
        resp6 = solve_cranking_response(split6, q6)
        @test resp6.in_radical
        @test resp6.residual < 1e-11
        @test resp6.radical_leakage < 1e-11
        I_from_crank = extract_qrpa_inertia_tensor(split6, hcat(resp6.u))
        @test isapprox(real(I_from_crank[1, 1]), 1.0 / μ_q; atol=1e-11)

        # 3e. Empty system edge case
        split0 = drazin_schur_qrpa(zeros(0, 0), zeros(0, 0))
        resp0 = solve_cranking_response(split0, Float64[])
        @test isempty(resp0.u) && resp0.residual == 0.0 && !resp0.in_radical
    end

    @testset "4. Block-partitioned drazin_schur_qrpa(A0, B, C, D, J)" begin
        # 4a. Singular index-2 A0 (4x4: 2x2 core + 2x2 index-2 nilpotent) coupled to 2x2 D
        A0 = Float64[
            2.0 0.4 0.3 -0.2;
            0.4 1.6 -0.1 0.5;
            0.0 0.0 0.0 1.8;
            0.0 0.0 0.0 0.0
        ]
        B = Float64[
            0.2 -0.1;
            0.15 0.3;
            0.0 0.0;
            0.0 0.0
        ]
        C = Float64[
            0.3 -0.2 0.0 0.5;
           -0.1 0.25 0.0 -0.3
        ]
        D = Float64[1.9 0.3; 0.3 2.4]
        J_blk = _block_j(Float64, 3)

        split_blk = drazin_schur_qrpa(A0, B, C, D, J_blk; tol=1e-7)
        @test split_blk.core_dim == 4
        @test split_blk.rad_dim == 2
        @test split_blk.ldu_residual < 1e-11
        @test split_blk.drazin_residual / max(1.0, norm(split_blk.M_D)) < 1e-11
        @test split_blk.nilpotent_residual < 1e-11

        # Verify S_schur == D - C * A0_D * B independently using A0's own Drazin inverse
        split_A0 = drazin_schur_qrpa(A0, _block_j(Float64, 2); tol=1e-7)
        @test norm(split_blk.S_schur - (D - C * split_A0.M_D * B)) < 1e-11

        # 4b. Coupled 6x6 symplectic QRPA matrix split into 4x4 A0 and 2x2 D
        H_core = [2.1 0.35 -0.15 0.1; 0.35 1.8 0.25 -0.2; -0.15 0.25 2.3 0.3; 0.1 -0.2 0.3 1.7]
        S = [
            1.05  0.15 -0.1  0.2   0.3  -0.25;
           -0.15  1.1   0.2 -0.05 -0.2   0.35;
            0.2  -0.15  1.0  0.15  0.25  0.15;
            0.05  0.2  -0.1  0.95 -0.25  0.3;
            0.2  -0.1   0.15 0.1   1.05 -0.15;
           -0.1   0.25 -0.15 0.15  0.2   1.0
        ]
        M_q6, J_q6, _ = _build_coupled_qrpa(H_core, [0.0 2.2; 0.0 0.0], S)
        A0_q = M_q6[1:4, 1:4]
        B_q  = M_q6[1:4, 5:6]
        C_q  = M_q6[5:6, 1:4]
        D_q  = M_q6[5:6, 5:6]

        split_qblk = DrazinSchurQRPASplit(A0_q, B_q, C_q, D_q, J_q6; tol=1e-6)
        @test split_qblk.core_dim == 4
        @test split_qblk.rad_dim == 2
        @test split_qblk.symplectic_residual < 1e-11
        @test split_qblk.drazin_residual / max(1.0, norm(split_qblk.M_D)) < 1e-11
        @test split_qblk.nilpotent_residual < 1e-11
        @test split_qblk.ldu_residual < 1e-11
    end

    @testset "5. All 3 methods of compute_rotational_band (μ > 0, μ = 0, and Casimir W²)" begin
        J_spins = [0.0, 2.0, 4.0, 6.0]
        E0 = -120.5
        hbar = 1.05
        M0_inv = 938.9
        P3 = [12.0, -5.0, 8.0]

        # Method 1a: μ > 0 via inv_inertia_mode=true and via I_TV
        μ = 0.04
        I_TV = inv(μ)
        band_mu = compute_rotational_band(μ, J_spins; E0=E0, hbar=hbar, M_inv=M0_inv, P3=P3, inv_inertia_mode=true)
        band_itv = compute_rotational_band(I_TV, J_spins; E0=E0, hbar=hbar, M_inv=M0_inv, P3=P3, inv_inertia_mode=false)

        expected_rot = (0.5 * hbar^2 * μ) .* (J_spins .* (J_spins .+ 1.0))
        expected_E = E0 .+ expected_rot
        expected_Minv = M0_inv .+ expected_rot
        expected_W2 = .-(expected_Minv .^ 2) .* J_spins .* (J_spins .+ 1.0)

        @test isapprox(band_mu.I_TV, I_TV; rtol=1e-13)
        @test norm(band_mu.energies - expected_E) < 1e-12
        @test norm(band_mu.transition_energies - diff(expected_E)) < 1e-12
        @test norm(band_mu.M_inv_band - expected_Minv) < 1e-12
        @test norm(band_mu.bt_energies - sqrt.(expected_Minv .^ 2 .+ dot(P3, P3))) < 1e-12
        @test norm(band_mu.casimir_W2 - expected_W2) < 1e-9
        @test norm(band_itv.energies - band_mu.energies) < 1e-12
        @test norm(band_itv.casimir_W2 - band_mu.casimir_W2) < 1e-10

        # Method 1b: μ = 0 returns I_TV = Inf cleanly without error
        band_zero = compute_rotational_band(0.0, J_spins; E0=E0, M_inv=M0_inv, inv_inertia_mode=true)
        @test band_zero.I_TV == Inf
        @test band_zero.mu == 0.0
        @test all(band_zero.energies .== E0)
        @test all(band_zero.casimir_W2 .== .-(M0_inv^2) .* J_spins .* (J_spins .+ 1.0))

        # Method 2: (split, p_trial, J_spins) including contamination invariance & zero-radical case
        H_core = [2.2 0.3; 0.3 1.7]
        μ_qrpa = 0.08
        S = [1.1 0.2 0.3 -0.2; -0.1 1.0 -0.2 0.35; 0.25 -0.15 1.15 -0.2; -0.15 0.25 0.1 0.95]
        M_q, J_q, _ = _build_coupled_qrpa(H_core, [0.0 μ_qrpa; 0.0 0.0], S)
        split_q = drazin_schur_qrpa(M_q, J_q; tol=1e-6)
        q_q = S * [0.0, 0.0, 1.0, 0.0]
        p_q = S * [0.0, 0.0, 0.0, 1.0]
        p_contam = p_q + 3.5 * q_q + split_q.P_core * [1.0, -0.5, 0.8, -1.2]

        band_p = compute_rotational_band(split_q, p_q, J_spins; E0=E0, M_inv=M0_inv, P3=P3)
        band_p_contam = compute_rotational_band(split_q, p_contam, J_spins; E0=E0, M_inv=M0_inv, P3=P3)
        @test isapprox(band_p.mu, μ_qrpa; atol=1e-11)
        @test isapprox(band_p.I_TV, inv(μ_qrpa); rtol=1e-11)
        @test norm(band_p.energies - band_p_contam.energies) < 1e-11
        @test norm(band_p.casimir_W2 - .-(band_p.M_inv_band .^ 2) .* J_spins .* (J_spins .+ 1.0)) < 1e-9

        # Pure core (rad_dim == 0) via Method 2 gives μ = 0, I_TV = Inf without error
        M_core_only, J_core_only = lambda_delta_deformation_matrix(2.0, 0.5)
        split_core_only = drazin_schur_qrpa(M_core_only, J_core_only; tol=1e-7)
        band_core_only = compute_rotational_band(split_core_only, [0.0, 1.0], J_spins; E0=E0)
        @test band_core_only.I_TV == Inf
        @test band_core_only.mu == 0.0

        # Method 3: (split, U, J_spins)
        u_q = p_q ./ μ_qrpa
        U1 = hcat(u_q + 2.0 * q_q)
        band_U1 = compute_rotational_band(split_q, U1, J_spins; E0=E0, M_inv=M0_inv, P3=P3)
        @test isapprox(band_U1.I_TV, inv(μ_qrpa); rtol=1e-11)
        @test norm(band_U1.energies - band_p.energies) < 1e-11
        @test norm(band_U1.casimir_W2 - band_p.casimir_W2) < 1e-9

        U2 = hcat(u_q, 2.0 * u_q)
        band_U2_ax1 = compute_rotational_band(split_q, U2, J_spins; E0=E0, axis=1)
        band_U2_ax2 = compute_rotational_band(split_q, U2, J_spins; E0=E0, axis=2)
        band_U2_avg = compute_rotational_band(split_q, U2, J_spins; E0=E0)
        @test isapprox(band_U2_ax1.I_TV, inv(μ_qrpa); rtol=1e-11)
        @test isapprox(band_U2_ax2.I_TV, 4.0 * inv(μ_qrpa); rtol=1e-11)
        @test isapprox(band_U2_avg.I_TV, 2.5 * inv(μ_qrpa); rtol=1e-11)
    end

    @testset "6. twistor_infinity_pairing & twistor_bakamjian_thomas_lift (Casimirs + SO+(3,1) Souriau invariance)" begin
        Z1 = ComplexF64[1.2 + 0.3im, -0.5 + 0.7im, 1.4 + 0.2im, -0.3 + 0.6im]
        Z2 = ComplexF64[-0.8 + 0.4im, 1.1 - 0.2im, 0.5 - 0.9im, 1.6 + 0.4im]

        pair = twistor_infinity_pairing(Z1, Z2)
        I_expected = Z1[3] * Z2[4] - Z1[4] * Z2[3]
        @test isapprox(pair.I_Z, I_expected; atol=1e-14)
        @test isapprox(pair.M_inv, abs(I_expected); atol=1e-14)
        @test isapprox(pair.paper_mass_sq, 2.0 * abs2(I_expected); atol=1e-14)
        @test isapprox(pair.P2, pair.M_inv_sq; atol=1e-12)
        @test isapprox(real(pair.det_H), pair.M_inv_sq; atol=1e-12)
        @test pair.P4[1] > 0.0

        # Parallel twistors -> zero rest mass / null 4-momentum
        pair_null = twistor_infinity_pairing(Z1, (1.5 - 0.5im) * Z1)
        @test abs(pair_null.I_Z) < 1e-14
        @test pair_null.M_inv < 1e-14
        @test abs(pair_null.P2) < 1e-14

        # Bakamjian-Thomas lift across Λ ∈ {1.2, 1e-6, 0.0}
        J_spin = (0.3, -0.4, 1.2)
        X_cm = (0.15, -0.25, 0.4)
        omega = (0.05, -0.08, 0.12)
        accel = (0.02, 0.01, -0.03)

        for Λ in (1.2, 1e-6, 0.0)
            lift = twistor_bakamjian_thomas_lift(
                Z1, Z2;
                J_spin=J_spin, X_cm=X_cm,
                T_MeV=1.4, omega=omega, accel=accel, Lambda=Λ,
            )
            @test lift.ok
            @test lift.casimir_P2_err < 1e-11
            @test lift.pauli_orth_err < 1e-11
            @test lift.casimir_W2_err < 1e-11
            @test lift.boost_invariance_err < 1e-11
            @test isapprox(minkowski_dot(lift.P4, lift.P4), lift.M_inv^2; atol=1e-11)
            @test abs(minkowski_dot(lift.W4, lift.P4)) < 1e-11
            @test isapprox(minkowski_dot(lift.W4, lift.W4), -(lift.M_inv^2) * sum(abs2, J_spin); atol=1e-11)
            @test lift.twistor_split.symplectic_residual < 1e-12
            @test lift.twistor_split.is_nilpotent_limit == (Λ == 0.0)

            # Independent SO+(3,1) boost invariance check with a distinct velocity/direction
            L_ext = lorentz_boost_matrix([-0.6, 0.2, 0.4], 0.55)
            zeta_ext = lorentz_transform_souriau_element(L_ext, lift.zeta)
            Q_ext = lorentz_transform_poincare_charges(L_ext, lift.P4, lift.M_bivector)
            pairing_ext = covariant_souriau_pairing(zeta_ext, Q_ext.P, Q_ext.M)
            @test abs(pairing_ext - lift.souriau_pairing) < 1e-11
        end
    end

    @testset "7. Regression: rotated Type-B zero-block pinv(T22) stability & index-3 Drazin reference" begin
        # 7a. Rotated 4x4 (2x2 core + 2x2 zero Type-B radical): Schur noise ~1e-16 in T22
        # must NOT be inverted by pinv(T22; rtol=reg_tol) without an M-scaled atol.
        M4_raw = Float64[
            2.0  0.3  1.0 -0.5;
           -0.3  2.0  0.4  0.8;
            0.0  0.0  0.0  0.0;
            0.0  0.0  0.0  0.0
        ]
        Q4 = Matrix(qr(Float64[
            1.1 -0.3 0.2 0.4;
            0.2  1.2 -0.4 0.1;
           -0.3  0.1 0.9 0.5;
            0.4 -0.2 0.3 1.0
        ]).Q)
        M4_rot = Q4 * M4_raw * transpose(Q4)
        split4 = drazin_schur_qrpa(M4_rot, zeros(4, 4); tol=1e-6)
        @test split4.core_dim == 2
        @test split4.rad_dim == 2

        q_typeB = split4.Q_rad * (Q4 * Float64[0.0, 0.0, 1.0, 0.0])
        resp_typeB = solve_cranking_response(split4, q_typeB)
        @test norm(resp_typeB.u) < 1e-10
        @test resp_typeB.residual <= norm(q_typeB) + 1e-10

        q_core_only = split4.P_core * Float64[1.0, 2.0, -1.0, 0.5]
        resp_core_only = solve_cranking_response(split4, q_core_only)
        @test norm(resp_core_only.u) < 1e-10

        # 7b. 6x6 complex non-Hermitian (3x3 non-normal core + 3x3 index-3 nilpotent block)
        # compared against exact Jordan-similarity analytical Drazin inverse.
        λ1 = 1.0 + 1.0im
        J_can6 = ComplexF64[
            λ1     1.0   0.0   0.0 0.0 0.0;
            0.0    λ1    0.0   0.0 0.0 0.0;
            0.0    0.0  -2.0   0.0 0.0 0.0;
            0.0    0.0   0.0   0.0 1.0 0.0;
            0.0    0.0   0.0   0.0 0.0 1.0;
            0.0    0.0   0.0   0.0 0.0 0.0
        ]
        J_can6_D = ComplexF64[
            1/λ1  -1/(λ1^2)  0.0  0.0 0.0 0.0;
            0.0    1/λ1      0.0  0.0 0.0 0.0;
            0.0    0.0      -0.5  0.0 0.0 0.0;
            0.0    0.0       0.0  0.0 0.0 0.0;
            0.0    0.0       0.0  0.0 0.0 0.0;
            0.0    0.0       0.0  0.0 0.0 0.0
        ]
        S6 = ComplexF64[
            1.1+0.2im  0.3       -0.2+0.1im  0.4       0.1im     -0.3;
           -0.2        1.0-0.1im  0.3        0.1-0.2im 0.4        0.2;
            0.1im      0.2        1.2        0.3      -0.2        0.1+0.3im;
            0.3       -0.1        0.2im      0.9+0.2im 0.3       -0.2;
           -0.1        0.4im     -0.2        0.2       1.1        0.3;
            0.2       -0.2        0.3        0.1im    -0.1        1.0-0.3im
        ]
        S6_inv = inv(S6)
        M6_ref = S6 * J_can6 * S6_inv
        MD6_exact = S6 * J_can6_D * S6_inv
        P6_exact = S6 * Diagonal(ComplexF64[1, 1, 1, 0, 0, 0]) * S6_inv

        split6_idx3 = drazin_schur_qrpa(M6_ref, zeros(ComplexF64, 6, 6); index_k=3)
        @test split6_idx3.core_dim == 3
        @test split6_idx3.rad_dim == 3
        @test split6_idx3.is_nilpotent_limit
        @test norm(split6_idx3.M_D - MD6_exact) < 1e-10
        @test norm(split6_idx3.P_core - P6_exact) < 1e-10
    end
end
