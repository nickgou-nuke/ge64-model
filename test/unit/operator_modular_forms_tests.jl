using Test
using LinearAlgebra
using NuclearV2

const SNT_OMF = NuclearV2.SouriauNuclearThermodynamics

@testset "OperatorModularForms (Sp2, Cayley-PG, FiniteWeilSL2Z)" begin
    # Helper: construct a noncommutative Sp2(M_n(C)) element via upper/lower triangular
    # unipotent & diagonal symplectic blocks
    function sp2_unipotent_upper(B::Matrix{ComplexF64})
        @assert norm(B - B') < 1e-13
        n = size(B, 1)
        I_n = Matrix{ComplexF64}(I, n, n)
        Z_n = zeros(ComplexF64, n, n)
        return (a=I_n, b=B, c=Z_n, d=I_n)
    end

    function sp2_unipotent_lower(C::Matrix{ComplexF64})
        @assert norm(C - C') < 1e-13
        n = size(C, 1)
        I_n = Matrix{ComplexF64}(I, n, n)
        Z_n = zeros(ComplexF64, n, n)
        return (a=I_n, b=Z_n, c=C, d=I_n)
    end

    function sp2_mul(g1, g2)
        return (
            a = g1.a * g2.a + g1.b * g2.c,
            b = g1.a * g2.b + g1.b * g2.d,
            c = g1.c * g2.a + g1.d * g2.c,
            d = g1.c * g2.b + g1.d * g2.d,
        )
    end

    function sp2_inv(g)
        return (a = g.d', b = -g.b', c = -g.c', d = g.a')
    end

    function check_sp2(g)
        n = size(g.a, 1)
        I_n = Matrix{ComplexF64}(I, n, n)
        return maximum([
            norm(g.a' * g.c - g.c' * g.a),
            norm(g.b' * g.d - g.d' * g.b),
            norm(g.a' * g.d - g.c' * g.b - I_n),
            norm(g.a * g.b' - g.b * g.a'),
            norm(g.c * g.d' - g.d * g.c'),
            norm(g.a * g.d' - g.b * g.c' - I_n),
        ])
    end

    sp2_j(g, Z) = g.c * Z + g.d
    sp2_mobius(g, Z) = (g.a * Z + g.b) * inv(sp2_j(g, Z))
    op_kernel(Z1, Z2) = -(im / 2) * (Z1 - Z2')
    op_im(Z) = op_kernel(Z, Z)

    @testset "Noncommutative Sp2 Group, Cocycle, Polarized Kernel & Souriau Momentum" begin
        B1 = ComplexF64[1.2 0.3+0.4im 0.1im; 0.3-0.4im -0.7 0.2; -0.1im 0.2 0.9]
        C1 = ComplexF64[0.5 -0.2im 0.1; 0.2im 0.8 -0.3im; 0.1 0.3im -0.4]
        B2 = ComplexF64[-0.6 0.15im 0.25; -0.15im 1.1 0.1; 0.25 0.1 0.3]
        g1 = sp2_mul(sp2_unipotent_upper(B1), sp2_unipotent_lower(C1))
        g2 = sp2_mul(sp2_unipotent_lower(C1), sp2_unipotent_upper(B2))
        g12 = sp2_mul(g1, g2)
        @test check_sp2(g1) < 1e-13
        @test check_sp2(g2) < 1e-13
        @test check_sp2(g12) < 1e-13

        g1_inv = sp2_inv(g1)
        @test check_sp2(g1_inv) < 1e-13
        id_chk = sp2_mul(g1_inv, g1)
        I3 = Matrix{ComplexF64}(I, 3, 3)
        @test norm(id_chk.a - I3) < 1e-13
        @test norm(id_chk.b) < 1e-13
        @test norm(id_chk.c) < 1e-13
        @test norm(id_chk.d - I3) < 1e-13

        # Non-commuting Siegel half-plane points Z1, Z2 (Im Z > 0)
        X1 = ComplexF64[0.4 0.2im -0.1; -0.2im 0.7 0.3; -0.1 0.3 -0.5]
        Y1 = ComplexF64[1.5 0.2 -0.1im; 0.2 1.8 0.1; 0.1im 0.1 1.3]
        Z1 = X1 + im * Y1
        X2 = ComplexF64[-0.3 0.1 0.2im; 0.1 0.5 -0.2; -0.2im -0.2 0.8]
        Y2 = ComplexF64[1.2 -0.1 0.2; -0.1 1.6 0.15im; 0.2 -0.15im 1.4]
        Z2 = X2 + im * Y2

        # 1-cocycle & Möbius associativity
        W2 = sp2_mobius(g2, Z1)
        @test norm(sp2_j(g12, Z1) - sp2_j(g1, W2) * sp2_j(g2, Z1)) < 1e-12
        @test norm(sp2_mobius(g1, W2) - sp2_mobius(g12, Z1)) < 1e-12

        # Polarized two-point kernel automorphy
        u1 = sp2_j(g1, Z1)
        u2 = sp2_j(g1, Z2)
        lhs_k = op_kernel(sp2_mobius(g1, Z1), sp2_mobius(g1, Z2))
        rhs_k = inv(u2)' * op_kernel(Z1, Z2) * inv(u1)
        @test norm(lhs_k - rhs_k) < 1e-12

        # Souriau momentum modularity: (j Q j') * (W - W') == I
        Q = inv(Z1 - Z1')
        W1 = sp2_mobius(g1, Z1)
        Q_mod = u1 * Q * u1'
        @test norm(Q_mod * (W1 - W1') - I3) < 1e-12
        @test norm((W1 - W1') * Q_mod - I3) < 1e-12

        # Combined Cayley-Siegel contraction equivariance (cayley_mobius_defect_eq)
        v = W1 + im * I3
        W_cay = (W1 - im * I3) * inv(v)
        lhs_c = I3 - W_cay' * W_cay
        vu_inv = inv(v * u1)
        rhs_c = 4.0 * (vu_inv' * op_im(Z1) * vu_inv)
        @test norm(lhs_c - rhs_c) < 1e-12
    end

    @testset "Peirce-Potapov-Ginzburg Defect Identity (pgTransform_defect_eq)" begin
        # Non-diagonal rank-2 star projection P in M_4(C)
        U = qr(ComplexF64[1 im 0.3 -0.2; 0.2 1 -im 0.4; -0.3 0.1 1 0.5im; 0.1im -0.3 0.2 1]).Q |> Matrix
        P = U * Diagonal(ComplexF64[1, 1, 0, 0]) * U'
        I4 = Matrix{ComplexF64}(I, 4, 4)
        Q_comp = I4 - P
        Z_P = P - Q_comp
        g = ComplexF64[1.1 0.2im -0.3 0.1; 0.1 0.9 0.4im -0.2; -0.2 0.3 1.2 0.15im; 0.05im -0.1 0.2 0.85]
        u = Q_comp * g + P
        PG = (P * g + Q_comp) * inv(u)
        lhs = I4 - PG' * PG
        rhs = inv(u)' * (Z_P - g' * Z_P * g) * inv(u)
        @test norm(lhs - rhs) < 1e-12
    end

    @testset "Finite Weil SL(2, Z) on ZMod (2k + 1)" begin
        for N in (3, 5, 7)
            k = div(N - 1, 2)
            inv2 = k + 1
            χ(x, y) = exp(2π * im * mod(x * y, N) / N)
            q(x) = χ(mod(inv2 * x, N), x)

            function weilS(f)
                out = zeros(ComplexF64, N)
                scale = 1.0 / sqrt(N)
                for x in 0:(N - 1)
                    out[x + 1] = scale * sum(f[y + 1] * conj(χ(x, y)) for y in 0:(N - 1))
                end
                return out
            end

            weilP(f) = [f[mod(-x, N) + 1] for x in 0:(N - 1)]
            weilT(f) = [q(x) * f[x + 1] for x in 0:(N - 1)]

            γ = (1.0 / sqrt(N)) * sum(q(w) for w in 0:(N - 1))
            @test abs(abs(γ) - 1.0) < 1e-12

            f = ComplexF64[sin(1.3 * x + 0.4) + im * cos(0.7 * x - 0.2) for x in 0:(N - 1)]
            h = ComplexF64[cos(0.9 * x + 0.1) + im * sin(1.1 * x + 0.3) for x in 0:(N - 1)]

            # S² = P, S⁴ = I, unitarity of S and T
            @test norm(weilS(weilS(f)) - weilP(f)) < 1e-12
            @test norm(weilS(weilS(weilS(weilS(f)))) - f) < 1e-12
            @test abs(dot(weilS(f), weilS(h)) - dot(f, h)) < 1e-12
            @test abs(dot(weilT(f), weilT(h)) - dot(f, h)) < 1e-12

            # Projective SL(2, Z) relation: (S T_q)^3 f == γ(q) * P f
            ST = x -> weilS(weilT(x))
            @test norm(ST(ST(ST(f))) - γ * weilP(f)) < 1e-12
        end
    end

    @testset "RHB Nambu-Gor'kov -> Sp2 / Siegel / PG Intertwiner" begin
        # 4-orbital RHB single-particle Hamiltonian h = h', pairing B = B', inverse temp β > 0
        h_raw = ComplexF64[
            -42.0  0.5+0.2im  0.0      -0.3im;
             0.5-0.2im -38.5  0.4       0.1;
             0.0   0.4       -12.0      0.2im;
             0.3im 0.1       -0.2im    -4.5
        ]
        h = (h_raw + h_raw') / 2
        B_raw = ComplexF64[
            1.4  0.3im  0.1  0.0;
           -0.3im 1.1   0.2  0.1im;
            0.1   0.2   0.9 -0.1;
            0.0  -0.1im -0.1 1.2
        ]
        B = (B_raw + B_raw') / 2
        β = 1.0 / 1.2
        I4 = Matrix{ComplexF64}(I, 4, 4)

        Z_rhb = h + im * β * I4
        @test norm(op_im(Z_rhb) - β * I4) < 1e-13

        # Pairing shear + Bogoliubov unitary rotation in Sp2(M_4(C))
        g_pair = sp2_unipotent_upper(B)
        U_bogo = qr(ComplexF64[1 im 0.2 0.1; -0.1 1 0.3im 0.2; 0.2 -0.1 1 0.4; 0.1im 0.2 -0.3 1]).Q |> Matrix
        g_bogo = (a=U_bogo, b=zeros(ComplexF64, 4, 4), c=zeros(ComplexF64, 4, 4), d=U_bogo)
        g_tot = sp2_mul(g_bogo, sp2_mul(sp2_unipotent_lower(0.25 * B), g_pair))
        @test check_sp2(g_tot) < 1e-12

        # RHB Souriau momentum Q_rhb = -(i / (2β)) I4 and modular law
        Q_rhb = -(im / (2 * β)) * I4
        @test norm(Q_rhb * (Z_rhb - Z_rhb') - I4) < 1e-13
        u = sp2_j(g_tot, Z_rhb)
        W = sp2_mobius(g_tot, Z_rhb)
        @test norm((u * Q_rhb * u') * (W - W') - I4) < 1e-12

        # RHB Cayley-Siegel defect equivariance: 1 - C(W)' C(W) = 4 β ((v*u)^-1)' (v*u)^-1
        v = W + im * I4
        W_cay = (W - im * I4) * inv(v)
        vu_inv = inv(v * u)
        @test norm((I4 - W_cay' * W_cay) - 4.0 * β * (vu_inv' * vu_inv)) < 1e-12
    end

    @testset "Live TriaxialNL3RHB -> Sp2 / Siegel / Cayley Diagnostics (Zero Presets)" begin
        for (name, Z, N) in (("16O", 8, 8), ("12C", 6, 6))
            sol = NuclearV2.TriaxialNL3RHB.solve_triaxial_3d_nl3_tmr(
                name, Z, N; N_sh=4, N_B=6, N_1d=10, max_iter=15, tol=1e-4, run_krein_cooling=false
            )
            sys = SNT_OMF.build_souriau_system_from_triaxial_rhb(sol; on_tripotent=true)
            diag = SNT_OMF.sp2_siegel_diagnostics(sys; β=1.0 / 1.2, shear=0.05)
            @test diag.n > 0
            @test diag.sp2_defect < 1e-12
            @test diag.im_Z_err < 1e-12
            @test diag.momentum_modular_err < 1e-10
            @test diag.cayley_defect_err < 1e-10
        end
    end
end
