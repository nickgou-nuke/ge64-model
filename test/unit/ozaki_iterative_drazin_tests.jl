# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2
using NuclearV2.GoldstoneThoulessValatin

if isdefined(NuclearV2, :OzakiIterativeDrazin)
    using NuclearV2.OzakiIterativeDrazin
else
    if !isdefined(@__MODULE__, :Ozaki2)
        const Ozaki2 = NuclearV2.Ozaki2
    end
    include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "OzakiIterativeDrazin.jl"))
    using .OzakiIterativeDrazin
end

# ---------------------------------------------------------------------------
# Helpers (independent of OzakiIterativeDrazin internals)
# ---------------------------------------------------------------------------

function _j2(::Type{T}=Float64) where {T<:Number}
    return T[0 1; -1 0]
end

function _block_j(k::Int, ::Type{T}=Float64) where {T<:Number}
    J = zeros(T, 2k, 2k)
    J2 = _j2(T)
    for i in 1:k
        idx = (2i - 1):(2i)
        J[idx, idx] .= J2
    end
    return J
end

function _build_coupled_symplectic(
    H_core::AbstractMatrix{T},
    M_rad::AbstractMatrix{T},
    S::AbstractMatrix{T},
) where {T<:Number}
    nc = size(H_core, 1)
    nr = size(M_rad, 1)
    @assert iseven(nc) && iseven(nr)
    Jc = _block_j(nc ÷ 2, T)
    Jr = _block_j(nr ÷ 2, T)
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

function _assert_all_10_certs(
    split::DrazinCoreRadical,
    J::AbstractMatrix;
    tol::Real=1e-10,
    norm_M::Real=1.0,
    norm_M2::Real=1.0,
)
    certs = verify_drazin_symplectic_certificates(split, J)
    s1 = max(1.0, Float64(norm_M))
    s2 = max(1.0, Float64(norm_M2))
    @test length(certs) == 10
    @test certs.drazin_comm < tol
    @test certs.drazin_reflexive < tol
    @test certs.drazin_power / s2 < tol
    @test certs.projector_idempotent < tol
    @test certs.projector_comm < tol
    @test certs.split_reconstruction / s1 < tol
    @test certs.index2_nilpotent / s2 < tol
    @test certs.core_rad_orth < tol
    @test certs.MD_hamiltonian < tol
    @test certs.core_rad_comm / s2 < tol
    return certs
end

function _get_field_any(x, names::Tuple{Vararg{Symbol}})
    for nm in names
        hasproperty(x, nm) && return getproperty(x, nm)
    end
    error("None of fields $(names) found in $(typeof(x)) with properties $(propertynames(x))")
end

function _extract_cocycle_parts(res)
    if res isa AbstractMatrix
        return (I_TV = res, certs = nothing, flow = nothing)
    end
    I_TV = _get_field_any(res, (:I_TV, :I_ab, :inertia, :inertia_tensor, :tensor))
    certs = hasproperty(res, :certs) ? res.certs :
            (hasproperty(res, :certificates) ? res.certificates : nothing)
    flow = hasproperty(res, :flow) ? res.flow :
           (hasproperty(res, :parabolic_flow) ? res.parabolic_flow :
            (hasproperty(res, :souriau_flow) ? res.souriau_flow : nothing))
    return (I_TV = I_TV, certs = certs, flow = flow)
end

function _extract_inverse_parts(res)
    if res isa Number
        return (I_inv = res, certs = nothing, flow = nothing)
    end
    I_inv = _get_field_any(res, (:I_TV_inv, :I_inv, :inverse_inertia, :inertia_inv))
    certs = hasproperty(res, :certs) ? res.certs :
            (hasproperty(res, :certificates) ? res.certificates : nothing)
    flow = hasproperty(res, :flow) ? res.flow :
           (hasproperty(res, :parabolic_flow) ? res.parabolic_flow :
            (hasproperty(res, :souriau_flow) ? res.souriau_flow : nothing))
    return (I_inv = I_inv, certs = certs, flow = flow)
end

# ---------------------------------------------------------------------------
# Acceptance & Regression Test Suite
# ---------------------------------------------------------------------------

@testset "OzakiIterativeDrazin Acceptance & Regression Suite" begin
    @testset "1. ozaki_matmul Promotion, num_moduli Guards & Hyperpower Step Identities" begin
        A_int = [1 -2 3 0; 4 5 -1 2; 0 1 2 -3]
        B_int = [2 1; -1 3; 0 4; 5 -2]
        for nm in (15, 16)
            C_int = ozaki_matmul(A_int, B_int; num_moduli=nm, backend=:cpu_ozaki2)
            @test C_int isa Matrix{Float64}
            @test norm(C_int - Float64.(A_int) * Float64.(B_int)) < 1e-12
        end

        A_f32 = Float32[1.25 -0.5 0.75; 0.5 2.0 -1.25]
        B_f32 = Float32[0.5 1.5; -1.0 0.25; 2.0 -0.75]
        C_f32 = ozaki_matmul(A_f32, B_f32; num_moduli=16, backend=:cpu_ozaki2)
        @test C_f32 isa Matrix{Float64}
        @test norm(C_f32 - Float64.(A_f32) * Float64.(B_f32)) < 1e-13

        A_c32 = ComplexF32[1.0+0.5im -0.25im; 0.5-1.0im 1.5+0.25im]
        B_c = ComplexF64[0.75-0.25im 1.25; -0.5+0.5im 0.5-1.0im]
        C_c = ozaki_matmul(A_c32, B_c; num_moduli=15, backend=:cpu_ozaki2)
        @test C_c isa Matrix{ComplexF64}
        @test norm(C_c - ComplexF64.(A_c32) * B_c) < 1e-12

        # Mixed real + complex promotes to ComplexF64
        C_mix = ozaki_matmul(A_f32[1:2, 1:2], B_c; num_moduli=16, backend=:cpu_ozaki2)
        @test C_mix isa Matrix{ComplexF64}
        @test norm(C_mix - ComplexF64.(A_f32[1:2, 1:2]) * B_c) < 1e-12

        # Invalid num_moduli rejected on CPU Ozaki-II
        @test_throws ArgumentError ozaki_matmul(Float64.(A_int), Float64.(B_int); num_moduli=14, backend=:cpu_ozaki2)
        @test_throws ArgumentError ozaki_matmul(Float64.(A_int), Float64.(B_int); num_moduli=17, backend=:cpu_ozaki2)

        # Single-step residual polynomial identity & right-annihilation
        S4 = [
            1.0  0.15  0.30 -0.20;
           -0.10 1.05 -0.15  0.25;
            0.20 -0.10 1.10  0.10;
           -0.15 0.25  0.15  0.95
        ]
        M0_pos = [2.2 0.3 0.0 0.0; 0.1 1.7 0.0 0.0; 0.0 0.0 0.0 1.4; 0.0 0.0 0.0 0.0]
        M_pos = S4 * M0_pos * inv(S4)
        Q_rad_ex = S4 * Diagonal([0.0, 0.0, 1.0, 1.0]) * inv(S4)
        Id4 = Matrix{Float64}(I, 4, 4)

        for init_sym in (:m2, :m2tm2)
            X0, alpha, X0_base = ozaki_hyperpower_init(M_pos; init=init_sym, num_moduli=16, backend=:cpu_ozaki2)
            @test alpha != 0
            @test norm(X0 - alpha * X0_base) < 1e-12
            @test norm(X0 * Q_rad_ex) < 1e-12
            for p_ord in (2, 3, 4)
                X1 = ozaki_hyperpower_step(M_pos, X0; order=p_ord, num_moduli=16, backend=:cpu_ozaki2)
                R0 = Id4 - M_pos * X0
                R1 = Id4 - M_pos * X1
                @test norm(R1 - R0^p_ord) < 1e-11
                @test norm(X1 * Q_rad_ex) < 1e-12
            end
        end
    end

    @testset "2. Hyperpower p=2,3 & :m2 / :m2tm2 across :direct and :squared (num_moduli=15,16)" begin
        # 2a. :direct mode (positive-core + index-2 Goldstone block)
        C_pos = [
            2.4  0.3 -0.1  0.2;
            0.2  1.9  0.15 -0.1;
           -0.1  0.1  3.1  0.25;
            0.15 -0.2 0.2  2.7
        ]
        M_rad = [0.0 1.65; 0.0 0.0]
        M0_dir = zeros(6, 6)
        M0_dir[1:4, 1:4] .= C_pos
        M0_dir[5:6, 5:6] .= M_rad

        S_orth = Matrix{Float64}(I, 6, 6)
        S_oblique = [
            1.05  0.12 -0.05  0.08  0.32 -0.24;
           -0.10  1.08  0.15 -0.06 -0.18  0.35;
            0.12 -0.08  1.04  0.14  0.22  0.12;
            0.06  0.16 -0.12  0.98 -0.25  0.30;
            0.22 -0.14  0.10  0.15  1.06 -0.18;
           -0.14  0.25 -0.18  0.10  0.14  1.02
        ]
        Id6 = Matrix{Float64}(I, 6, 6)

        for (label, S) in (("orthogonal", S_orth), ("oblique", S_oblique))
            S_inv = inv(S)
            M_dir = S * M0_dir * S_inv
            P_exact = S * Diagonal([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]) * S_inv
            Q_exact = Id6 - P_exact
            MD_exact = S * vcat(
                hcat(inv(C_pos), zeros(4, 2)),
                zeros(2, 6),
            ) * S_inv

            for p_ord in (2, 3), init_sym in (:m2, :m2tm2), nm in (15, 16)
                res = ozaki_iterative_drazin(
                    M_dir;
                    order=p_ord, init=init_sym, mode=:direct,
                    tol=1e-11, maxiter=120, num_moduli=nm, backend=:cpu_ozaki2,
                )
                @test res.converged
                @test res.mode_used == :direct
                @test res.split isa DrazinCoreRadical
                @test res.drazin_err < 1e-10
                @test res.nilpotent_err < 1e-10

                # X0 Q_rad == 0 at step 0
                @test norm(res.X0 * Q_exact) < 1e-11
                @test norm(res.X0 * res.Q_rad) < 1e-11

                # Step-by-step X_m Q_rad == 0 & residual polynomial identity (1 - A X_m) == (1 - A X_0)^(p^m)
                Xm = copy(res.X0)
                Rpow = Id6 - M_dir * Xm
                for _ in 1:6
                    Xm = ozaki_hyperpower_step(M_dir, Xm; order=p_ord, num_moduli=nm, backend=:cpu_ozaki2)
                    Rm = Id6 - M_dir * Xm
                    Rpow = Rpow^p_ord
                    @test norm(Xm * Q_exact) < 1e-11
                    @test norm(Rm - Rpow) < 1e-10
                end

                # P_core preservation & Drazin recovery
                @test norm(res.P_core - P_exact) < 1e-10
                @test norm(res.M_D - MD_exact) < 1e-10
                @test norm(res.P_core^2 - res.P_core) < 1e-11
                @test norm(M_dir * res.P_core - res.P_core * M_dir) < 1e-11
                @test norm(res.N_rad^2) < 1e-11
            end
        end

        # 2b. :squared mode (symplectic QRPA/Hamiltonian core + index-2 Goldstone block)
        H_imag = [
            2.1  0.3 -0.15  0.10;
            0.3  1.6  0.10 -0.15;
           -0.15 0.10 2.4   0.25;
            0.10 -0.15 0.25 1.8
        ]
        H_real = [
            1.8  0.25  0.1 -0.1;
            0.25 -1.4  0.1  0.15;
            0.1  0.1  2.1 -0.3;
           -0.1  0.15 -0.3 -1.6
        ]
        H_mix = [
            1.8  0.25  0.1 -0.12;
            0.25 -1.4  0.1  0.15;
            0.1  0.1  2.2  0.3;
           -0.12 0.15 0.3  1.7
        ]

        M_imag, J_imag, S_imag_inv = _build_coupled_symplectic(H_imag, M_rad, S_oblique)
        P_imag_ex = S_oblique * Diagonal([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]) * S_imag_inv
        Q_imag_ex = Id6 - P_imag_ex
        split_imag_ref = drazin_core_radical_split(M_imag; tol=1e-6)

        for p_ord in (2, 3), init_sym in (:m2, :m2tm2), nm in (15, 16)
            res = ozaki_iterative_drazin(
                M_imag;
                order=p_ord, init=init_sym, mode=:squared,
                tol=1e-11, maxiter=120, num_moduli=nm, backend=:cpu_ozaki2,
            )
            @test res.converged
            @test res.mode_used == :squared
            @test res.drazin_err < 1e-10
            @test res.nilpotent_err < 1e-10
            @test norm(res.X0 * Q_imag_ex) < 1e-11
            @test norm(res.P_core - split_imag_ref.P_core) < 1e-10
            @test norm(res.M_D - split_imag_ref.M_D) < 1e-10
            @test norm(res.N_rad - split_imag_ref.N_rad) < 1e-10

            # Step-by-step Y_m Q_rad == 0 and A = M^2 residual polynomial identity
            A2 = M_imag * M_imag
            Ym = copy(res.X0)
            Rpow = Id6 - A2 * Ym
            for _ in 1:6
                Ym = ozaki_hyperpower_step(A2, Ym; order=p_ord, num_moduli=nm, backend=:cpu_ozaki2)
                Rm = Id6 - A2 * Ym
                Rpow = Rpow^p_ord
                @test norm(Ym * Q_imag_ex) < 1e-10
                @test norm(Rm - Rpow) < 1e-10
            end

            _assert_all_10_certs(res.split, J_imag; tol=1e-10)
        end

        # Unconditional :m2 + :squared on real (±ω) and mixed (±ω + ±iω) QRPA cores
        for H_case in (H_real, H_mix)
            M_c, J_c, _ = _build_coupled_symplectic(H_case, M_rad, S_oblique)
            split_ref = drazin_core_radical_split(M_c; tol=1e-6)
            for p_ord in (2, 3)
                res = ozaki_iterative_drazin(
                    M_c; order=p_ord, init=:m2, mode=:auto,
                    tol=1e-11, maxiter=120, num_moduli=16, backend=:cpu_ozaki2,
                )
                @test res.converged
                @test res.mode_used == :squared
                @test norm(res.M_D - split_ref.M_D) < 1e-10
                @test norm(res.P_core - split_ref.P_core) < 1e-10
                _assert_all_10_certs(res.split, J_c; tol=1e-10)
            end
        end
    end

    @testset "3. Bounded 64Ge (Z=32, N=32, β2=0.22, γ=30°) Triaxial + Pairing QRPA Inertia & Souriau Flow" begin
        # 2qp/QRPA system with n = 10 modes (2n = 20):
        # 4 Goldstone modes: 3 triaxial rotational axes (Jx, Jy, Jz) + 1 pairing gauge (N̂)
        # 6 active 2qp excitations with 2E_qp ~ 2.2 - 11.5 MeV
        n = 10
        n_gold = 4

        # Physical parameters encoding 64Ge (Z=32, N=32, β2=0.22, γ=30°):
        # Distinct triaxial principal moments of inertia I_x != I_y != I_z and pairing inertia I_Δ
        beta2 = 0.22
        gamma_rad = deg2rad(30.0)
        I_scale = 18.0 * (1.0 + 1.5 * beta2)
        I_rot_exact = [
            I_scale * (0.62 + 0.18 * cos(gamma_rad)),  # J_x
            I_scale * (0.24 + 0.09 * sin(gamma_rad)),  # J_y
            I_scale * (0.48 + 0.11 * sin(2 * gamma_rad)), # J_z
        ]
        @test length(unique(round.(I_rot_exact; digits=6))) == 3
        I_pair_exact = 4.65
        I_exact_diag = vcat(I_rot_exact, [I_pair_exact])

        # Build QRPA S_- = A - B (zero on the 4D Goldstone kernel) and S_+ = A + B (positive definite)
        # coupled across Goldstone and 2qp sectors via dense orthogonal rotation O_mix.
        theta = 0.37
        O_mix = Matrix{Float64}(I, n, n)
        for i in 1:(n - 1)
            c, s = cos(theta / i), sin(theta / i)
            G = Matrix{Float64}(I, n, n)
            G[i, i] = c; G[i, i + 1] = -s
            G[i + 1, i] = s; G[i + 1, i + 1] = c
            O_mix = G * O_mix
        end

        # In unrotated basis: first 4 modes have S_- = 0 (Goldstone), next 6 have positive stiffness
        s_m_active = [2.2, 3.4, 4.9, 6.8, 8.9, 11.4]
        S_m0 = zeros(n, n)
        for idx in 1:(n - n_gold)
            S_m0[n_gold + idx, n_gold + idx] = s_m_active[idx]
        end
        # Include cross-couplings inside active 2qp block
        for i in (n_gold + 1):(n - 1)
            S_m0[i, i + 1] = 0.35
            S_m0[i + 1, i] = 0.35
        end

        # S_+ block: positive definite with Goldstone inverse weights 2 / I_a and Goldstone-2qp couplings
        S_p0 = zeros(n, n)
        for a in 1:n_gold
            S_p0[a, a] = 2.0 / I_exact_diag[a]
        end
        s_p_active = [2.6, 3.8, 5.4, 7.2, 9.3, 11.8]
        for idx in 1:(n - n_gold)
            S_p0[n_gold + idx, n_gold + idx] = s_p_active[idx]
        end
        # Couple Goldstone and active 2qp modes in S_+ (preserving Schur complement -> exact inertia)
        # Keep Goldstone block decoupled from 2qp in S_+? Better: add active-active off-diagonals
        # and let O_mix couple Goldstone & 2qp across ALL coordinates in A, B, AND add
        # Goldstone-2qp cross-coupling C in S_+ and adjust S_+^{GG} = diag(2/I_a) + C * S_+^{AA}^{-1} * C^T
        # so the true Schur-complement cranking inertia remains EXACTLY I_exact_diag!
        C_ga = [
            0.12 -0.08  0.05  0.04 -0.03  0.02;
           -0.06  0.14 -0.04  0.06  0.02 -0.03;
            0.08  0.04 -0.11  0.05 -0.04  0.03;
            0.03 -0.05  0.09 -0.07  0.05 -0.02
        ]
        S_p_AA = S_p0[(n_gold + 1):n, (n_gold + 1):n]
        for i in 1:(n - n_gold - 1)
            S_p_AA[i, i + 1] = 0.28
            S_p_AA[i + 1, i] = 0.28
        end
        S_p0[(n_gold + 1):n, (n_gold + 1):n] .= S_p_AA
        S_p0[1:n_gold, (n_gold + 1):n] .= C_ga
        S_p0[(n_gold + 1):n, 1:n_gold] .= transpose(C_ga)
        S_p0[1:n_gold, 1:n_gold] .= Diagonal(2.0 ./ I_exact_diag) + C_ga * (S_p_AA \ transpose(C_ga))

        S_m = O_mix * S_m0 * transpose(O_mix)
        S_p = O_mix * S_p0 * transpose(O_mix)
        A_ge = 0.5 .* (S_p .+ S_m)
        B_ge = 0.5 .* (S_p .- S_m)

        M_ge = qrpa_stability_generator(A_ge, B_ge)
        J_ge = rpa_symplectic_form(n)
        @test norm(transpose(J_ge) + J_ge) < 1e-13
        @test norm(J_ge * M_ge + transpose(M_ge) * J_ge) < 1e-13

        # Exact Goldstone generators q_a and cranking vectors u_a (M_ge * u_a = q_a)
        Q_gold = zeros(2n, n_gold)
        U_crank = zeros(2n, n_gold)
        for a in 1:n_gold
            v_a = O_mix[:, a]
            q_a = vcat(v_a, -v_a)
            w_a = S_p \ v_a
            u_a = vcat(w_a, w_a)
            Q_gold[:, a] .= q_a
            U_crank[:, a] .= u_a
            @test norm(M_ge * q_a) < 1e-12
            @test norm(M_ge * u_a - q_a) < 1e-12
        end
        I_direct_exact = transpose(Q_gold) * J_ge * U_crank
        @test norm(I_direct_exact - Diagonal(I_exact_diag)) < 1e-11

        split_gtv = drazin_core_radical_split(M_ge; tol=1e-6)
        @test split_gtv.core_dim == 2 * (n - n_gold)
        @test split_gtv.rad_dim == 2 * n_gold
        I_gtv = extract_thouless_valatin_tensor(split_gtv, J_ge, U_crank)
        @test norm(I_gtv - Diagonal(I_exact_diag)) < 1e-10

        for p_ord in (2, 3), init_sym in (:m2, :m2tm2)
            res = ozaki_iterative_drazin(
                M_ge; order=p_ord, init=init_sym, mode=:squared,
                tol=1e-11, maxiter=140, num_moduli=16, backend=:cpu_ozaki2,
            )
            @test res.converged
            @test norm(res.P_core - split_gtv.P_core) < 1e-10
            @test norm(res.M_D - split_gtv.M_D) < 1e-10
            @test norm(res.N_rad - split_gtv.N_rad) < 1e-10

            # Inertia extraction via extract_souriau_cocycle_inertia & GTV match < 1e-10
            cocycle_res = extract_souriau_cocycle_inertia(res.split, J_ge, U_crank)
            parts = _extract_cocycle_parts(cocycle_res)
            @test norm(parts.I_TV - I_gtv) < 1e-10
            @test norm(parts.I_TV - Diagonal(I_exact_diag)) < 1e-10
            @test norm(parts.I_TV - transpose(parts.I_TV)) < 1e-10
            if parts.certs !== nothing
                @test maximum(values(parts.certs)) < 1e-10
            end
            if parts.flow !== nothing
                @test maximum(values(parts.flow)) < 1e-10
            end

            # Inverse inertia on canonical pairing momentum p_pair = u_pair / I_pair_exact
            p_pair = U_crank[:, 4] ./ I_pair_exact
            inv_res = extract_souriau_inverse_inertia(res.split, J_ge, p_pair)
            inv_parts = _extract_inverse_parts(inv_res)
            I_inv_gtv = extract_inverse_inertia(split_gtv, J_ge, p_pair)
            @test abs(inv_parts.I_inv - I_inv_gtv) < 1e-10
            @test abs(inv_parts.I_inv - 1.0 / I_pair_exact) < 1e-10

            _assert_all_10_certs(res.split, J_ge; tol=1e-10)
            pf = verify_parabolic_souriau_flow(res.split, J_ge, 0.35, -0.2)
            @test maximum(values(pf)) < 1e-10
        end

        # Verify solve_radical_cranking_ozaki solves N_rad * u = Q_rad * q inside im(Q_rad)
        res_ge = ozaki_iterative_drazin(M_ge; order=3, init=:m2, mode=:squared, tol=1e-11, maxiter=140)
        q_rot1 = Q_gold[:, 1]
        crank = solve_radical_cranking_ozaki(res_ge.split, J_ge, q_rot1; order=3, tol=1e-11)
        @test crank.residual < 1e-10
        @test crank.radical_leakage < 1e-10
        I_from_crank = extract_thouless_valatin_tensor(res_ge.split, J_ge, hcat(crank.u))
        @test abs(I_from_crank[1, 1] - I_rot_exact[1]) < 1e-10
    end

    @testset "4. Synthetic Triaxial Gauge-Broken Noisy System: Moore-Penrose Collapses vs Ozaki Drazin" begin
        # 6x6 massive active core (eigenvalues ~ 40..90, κ(M) ≈ 90 >> 16 so :cline_greville fails)
        # + 8x8 triaxial+pairing Goldstone block
        H_core_massive = Diagonal([45.0, 38.0, 62.0, 54.0, 88.0, 76.0]) +
                         [0.0  3.0 0.0  0.0 0.0 0.0;
                          3.0  0.0 0.0  0.0 0.0 0.0;
                          0.0  0.0 0.0 -4.0 0.0 0.0;
                          0.0  0.0 -4.0 0.0 0.0 0.0;
                          0.0  0.0 0.0  0.0 0.0 5.0;
                          0.0  0.0 0.0  0.0 5.0 0.0]

        μ_gold = [1.25, 2.40, 1.75, 0.95]  # 3 triaxial axes + 1 pairing mode
        k_gold = length(μ_gold)
        M_rad = zeros(2 * k_gold, 2 * k_gold)
        for a in 1:k_gold
            M_rad[2a - 1, 2a] = μ_gold[a]
        end

        n_tot = 6 + 2 * k_gold  # 14x14
        # Dense non-orthogonal similarity mixing massive core and Goldstone modes
        S = Matrix{Float64}(I, n_tot, n_tot)
        for i in 1:n_tot, j in 1:n_tot
            if i != j
                S[i, j] = 0.075 * sin(1.3 * i + 2.1 * j)
            else
                S[i, j] = 1.0 + 0.06 * cos(Float64(i))
            end
        end

        M, J, S_inv = _build_coupled_symplectic(H_core_massive, M_rad, S)
        @test norm(transpose(J) + J) < 1e-12
        @test norm(J * M + transpose(M) * J) < 1e-11

        P_exact = S * Diagonal(vcat(ones(6), zeros(2 * k_gold))) * S_inv
        Q_exact = Matrix{Float64}(I, n_tot, n_tot) - P_exact

        # Construct exact cranking basis U_exact and non-orthogonal gauge-transformed U_coupled = U_exact * C
        Q_basis = zeros(n_tot, k_gold)
        U_exact = zeros(n_tot, k_gold)
        for a in 1:k_gold
            eq = zeros(n_tot); eq[6 + 2a - 1] = 1.0
            ep = zeros(n_tot); ep[6 + 2a] = 1.0
            q_a = S * eq
            u_a = (S * ep) ./ μ_gold[a]
            Q_basis[:, a] .= q_a
            U_exact[:, a] .= u_a
            @test norm(M * q_a) < 1e-12
            @test norm(M * u_a - q_a) < 1e-12
        end
        C_mix = [
            1.15 -0.30  0.25 -0.15;
            0.35  1.05 -0.20  0.30;
           -0.25  0.40  1.20 -0.35;
            0.20 -0.15  0.30  1.10
        ]
        U_coupled = U_exact * C_mix
        I_exact = transpose(C_mix) * Diagonal(1.0 ./ μ_gold) * C_mix
        @test norm(I_exact - transpose(I_exact)) < 1e-14

        # Inject massive core + zero-mode cranking contamination (||noise|| ~ 10^2 - 10^3 vs ||U_coupled|| ~ 2)
        K_zero = [
            110.0  -80.0  150.0  -95.0;
            -85.0  170.0  -70.0  130.0;
            145.0 -105.0   90.0 -165.0;
            -80.0  120.0 -160.0  190.0
        ]
        V_core = [120.0 * sin(0.7 * i + 1.1 * j) for i in 1:n_tot, j in 1:k_gold]
        U_noisy = U_coupled + Q_basis * K_zero + P_exact * V_core

        # Contrast: Moore-Penrose pinv(M) and Tikhonov pinv(M + 1e-8 * I) collapse!
        M_mp = pinv(M)
        M_tik = pinv(M + 1e-8 * Matrix{Float64}(I, n_tot, n_tot))
        @test norm(M * M_mp - M_mp * M) > 0.5
        @test norm(M * M_tik - M_tik * M) > 0.5
        @test norm(Q_exact * (M * M_mp)) > 0.5
        @test norm(Q_exact * (M * M_tik)) > 0.5

        N_mp = M * (Matrix{Float64}(I, n_tot, n_tot) - M * M_mp)
        N_tik = M * (Matrix{Float64}(I, n_tot, n_tot) - M * M_tik)
        I_mp = transpose(N_mp * U_noisy) * J * U_noisy
        I_tik = transpose(N_tik * U_noisy) * J * U_noisy
        @test norm(I_mp - I_exact) > 10.0
        @test norm(I_tik - I_exact) > 10.0

        # OzakiIterativeDrazin (:squared, p=2,3) recovers exact symmetric I_ab < 1e-10
        norm_M_val = norm(M)
        norm_M2_val = norm(M * M)
        for p_ord in (2, 3)
            res = ozaki_iterative_drazin(
                M; order=p_ord, init=:m2, mode=:squared,
                tol=1e-11, maxiter=140, num_moduli=16, backend=:cpu_ozaki2,
            )
            @test res.converged
            @test res.mode_used == :squared
            @test norm(res.P_core - P_exact) < 1e-10

            cocycle_res = extract_souriau_cocycle_inertia(res.split, J, U_noisy)
            parts = _extract_cocycle_parts(cocycle_res)
            @test norm(parts.I_TV - transpose(parts.I_TV)) < 1e-10
            @test norm(parts.I_TV - I_exact) < 1e-10

            _assert_all_10_certs(res.split, J; tol=1e-10, norm_M=norm_M_val, norm_M2=norm_M2_val)
        end
    end

    @testset "5. Zero pinv(M + 1e-8 * I) Tikhonov Usage in OzakiIterativeDrazin.jl" begin
        src_path = joinpath(@__DIR__, "..", "..", "src", "Algebra", "OzakiIterativeDrazin.jl")
        @test isfile(src_path)
        raw_src = read(src_path, String)
        no_docstrings = replace(raw_src, r"\"\"\"[\s\S]*?\"\"\"" => "")
        no_block_comments = replace(no_docstrings, r"#=[\s\S]*?=#" => "")
        code_lines = filter(split(no_block_comments, '\n')) do ln
            s = strip(ln)
            !isempty(s) && !startswith(s, "#")
        end
        code_body = join(code_lines, "\n")
        @test !occursin(r"pinv\s*\([^)]*\+\s*1e-[0-9]+", code_body)
        @test !occursin("pinv(M + 1e-8", code_body)
    end

    @testset "6. Gate-2 Regression: solve_radical_cranking_ozaki (||H_core||=210..480 + 1e7 Core Noise)" begin
        H_core_hi = Diagonal([240.0, 210.0, 360.0, 290.0, 480.0, 410.0]) +
                    [0.0  12.0  0.0   0.0  0.0  0.0;
                     12.0  0.0  0.0   0.0  0.0  0.0;
                     0.0   0.0  0.0 -18.0  0.0  0.0;
                     0.0   0.0 -18.0  0.0  0.0  0.0;
                     0.0   0.0  0.0   0.0  0.0 25.0;
                     0.0   0.0  0.0   0.0 25.0  0.0]
        μ_gold = [1.25, 2.40, 1.75, 0.95]
        k_gold = length(μ_gold)
        M_rad = zeros(2 * k_gold, 2 * k_gold)
        for a in 1:k_gold
            M_rad[2a - 1, 2a] = μ_gold[a]
        end

        n_tot = 6 + 2 * k_gold  # 14x14
        S = Matrix{Float64}(I, n_tot, n_tot)
        for i in 1:n_tot, j in 1:n_tot
            if i != j
                S[i, j] = 0.075 * sin(1.3 * i + 2.1 * j)
            else
                S[i, j] = 1.0 + 0.06 * cos(Float64(i))
            end
        end

        M, J, _ = _build_coupled_symplectic(H_core_hi, M_rad, S)
        q_true = zeros(n_tot)
        for a in 1:k_gold
            eq = zeros(n_tot)
            eq[6 + 2a - 1] = 1.0
            q_true .+= (0.5 * a - 0.8) .* (S * eq)
        end
        @test norm(M * q_true) < 1e-11
        v_noise = [cos(0.9 * i + 0.3) for i in 1:n_tot]

        for p_ord in (2, 3)
            res = ozaki_iterative_drazin(
                M; order=p_ord, init=:m2, mode=:squared,
                tol=1e-11, maxiter=140, num_moduli=16, backend=:cpu_ozaki2,
            )
            @test res.converged
            @test res.mode_used == :squared

            cr_clean = solve_radical_cranking_ozaki(
                res.split, J, q_true;
                order=p_ord, tol=1e-11, num_moduli=16, backend=:cpu_ozaki2,
            )
            @test cr_clean.residual < 1e-10
            @test cr_clean.radical_leakage < 1e-10

            q_massive = q_true + 1e7 .* (res.P_core * v_noise)
            cr_massive = solve_radical_cranking_ozaki(
                res.split, J, q_massive;
                order=p_ord, tol=1e-11, num_moduli=16, backend=:cpu_ozaki2,
            )
            @test cr_massive.residual < 1e-8
            @test cr_massive.radical_leakage < 1e-8
            @test norm(cr_massive.u - cr_clean.u) < 1e-6
        end

        @testset "6b. zero-N_rad boundary (oblique index-1 & invertible all-core)" begin
            S4 = [
                1.05  0.12 -0.05  0.08;
               -0.10  1.08  0.15 -0.06;
                0.12 -0.08  1.04  0.14;
                0.06  0.16 -0.12  0.98
            ]
            M_diag0 = S4 * Diagonal([3.1, 2.5, 0.0, 0.0]) * inv(S4)
            q4 = [1.0, 2.0, 3.0, 4.0]
            J4 = rpa_symplectic_form(2)

            r0 = ozaki_iterative_drazin(M_diag0; mode=:direct, tol=1e-11, num_moduli=16, backend=:cpu_ozaki2)
            @test r0.converged
            @test r0.split.core_dim == 2
            @test r0.split.rad_dim == 2
            cr0 = solve_radical_cranking_ozaki(r0.split, J4, q4; tol=1e-11, num_moduli=16, backend=:cpu_ozaki2)
            @test norm(cr0.u) < 1e-12
            @test cr0.radical_leakage < 1e-12
            @test isapprox(cr0.residual, norm(r0.Q_rad * q4); atol=1e-12)

            M_inv = [
                3.1  0.4 -0.2  0.1;
               -0.3  2.5  0.3 -0.2;
                0.1 -0.2  4.0  0.5;
                0.2  0.1 -0.3  1.8
            ]
            ri = ozaki_iterative_drazin(M_inv; mode=:direct, tol=1e-11, num_moduli=16, backend=:cpu_ozaki2)
            @test ri.converged
            @test ri.split.core_dim == 4
            @test ri.split.rad_dim == 0
            cr_inv = solve_radical_cranking_ozaki(ri.split, J4, q4; tol=1e-11, num_moduli=16, backend=:cpu_ozaki2)
            @test norm(cr_inv.u) < 1e-12
            @test cr_inv.radical_leakage < 1e-12
            @test cr_inv.residual <= 1e-12
        end
    end
end
