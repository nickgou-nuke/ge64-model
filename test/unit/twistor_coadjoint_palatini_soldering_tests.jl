using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "TwistorCoadjointPalatiniSoldering.jl"))
using .TwistorCoadjointPalatiniSoldering

det2(M) = M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]

@testset "TwistorCoadjointPalatiniSoldering" begin
    @testset "Exact Complex{Rational{Int}} 1-twistor & bitwistor moment maps" begin
        Qi = Complex{Rational{Int}}
        J = twistor_metric4_exact(Qi)
        @test adjoint(J) == J
        @test J * J == Matrix{Qi}(I, 4, 4)

        Z1 = Qi[1 + im, 2 - 3im, 1, 2im]
        Z2 = Qi[-1 + 2im, 3 + im, 3 - im, 1 + im]

        s1 = twistor_helicity_pairing(Z1)
        @test conj(s1) == s1

        A1 = coadjoint_moment1(Z1)
        A2 = coadjoint_moment2(Z1, Z2)
        @test tr(A1) == 0
        @test tr(A2) == 0
        @test adjoint(A1) * J == J * A1
        @test adjoint(A2) * J == J * A2

        π1 = Z1[3:4]
        π2 = Z2[3:4]
        @test A1[3:4, 1:2] == Qi(0, -1) .* (π1 * adjoint(π1))
        @test det2(A1[3:4, 1:2]) == 0

        # Souriau pairing with translation P(X)
        X = Qi[3 1 - 2im; 1 + 2im -5]
        @test souriau_translation_pairing(X, Z1) == Qi(0, -1) * (adjoint(π1) * X * π1)[1]

        # Exact Cauchy–Binet massive bitwistor determinant (matches SageMath Q(i): m^2/4 = 26)
        bracket = π1[1] * π2[2] - π1[2] * π2[1]
        m2_over_4 = det2(Qi(0, 1) .* A2[3:4, 1:2])
        @test m2_over_4 == bracket * conj(bracket)
        @test m2_over_4 == Qi(26, 0)

        # Exact SU(2,2; Q(i)) coadjoint equivariance
        Y = Qi[-2 4 + im; 4 - im 7]
        Z2m = zeros(Qi, 2, 2)
        I2 = Matrix{Qi}(I, 2, 2)
        g = [I2 X; Z2m I2] * [Z2m -I2; I2 Z2m] * [I2 Z2m; Y I2]
        @test adjoint(g) * J * g == J
        g_inv = J * adjoint(g) * J
        @test g * g_inv == Matrix{Qi}(I, 4, 4)
        @test coadjoint_moment1(g * Z1) == g * A1 * g_inv
        @test coadjoint_moment2(g * Z1, g * Z2) == g * A2 * g_inv

        # Exact internal SU(2) Wigner invariance (|3/5|^2 + |4i/5|^2 = 1)
        a = Qi(3 // 5, 0)
        b = Qi(0, 4 // 5)
        @test a * conj(a) + b * conj(b) == 1
        @test coadjoint_moment2(a .* Z1 .+ b .* Z2, (-conj(b)) .* Z1 .+ conj(a) .* Z2) == A2
    end

    @testset "Palatini–Cartan connection (Option 1) & curvature/torsion split" begin
        Qi = Complex{Rational{Int}}
        J = twistor_metric4_exact(Qi)
        wL1 = Qi[im 1; -1 -im]
        wR1 = -adjoint(wL1)
        e1 = Qi[3 1 - 2im; 1 + 2im -5]
        f1 = Qi[-2 4 + im; 4 - im 7]
        C1 = palatini_cartan_conn(wL1, e1, f1, wR1)
        @test adjoint(C1) * J + J * C1 == zeros(Qi, 4, 4)

        # Breaking Hermiticity of e breaks su(2,2) membership
        e_bad = Qi[1 2 + im; 0 3]
        C_bad = palatini_cartan_conn(wL1, e_bad, f1, wR1)
        @test adjoint(C_bad) * J + J * C_bad != zeros(Qi, 4, 4)

        wL2 = Qi[2 1 + im; 3 -im]
        wR2 = Qi[-1 im; 2 4]
        e2 = Qi[1 3; 2 -1]
        f2 = Qi[0 1 - im; 2 5]
        C2 = palatini_cartan_conn(wL2, e2, f2, wR2)
        F = palatini_curvature_bracket(C1, C2)
        @test F[1:2, 1:2] == (wL1 * wL2 - wL2 * wL1) + (e1 * f2 - e2 * f1)
        @test F[1:2, 3:4] == (wL1 * e2 - e2 * wR1) - (wL2 * e1 - e1 * wR2)
        @test F[3:4, 1:2] == (f1 * wL2 - wR2 * f1) - (f2 * wL1 - wR1 * f2)
        @test F[3:4, 3:4] == (wR1 * wR2 - wR2 * wR1) + (f1 * e2 - f2 * e1)

        # Flat Bruhat Maurer–Cartan form
        Z2m = zeros(Qi, 2, 2)
        I2 = Matrix{Qi}(I, 2, 2)
        g_inv = [I2 -e1; Z2m I2]
        dg = [Z2m e2; Z2m Z2m]
        @test g_inv * dg == palatini_cartan_conn(Z2m, e2, Z2m, Z2m)

        # Non-commutativity witnesses
        E1 = palatini_cartan_conn(Z2m, I2, Z2m, Z2m)
        F1 = palatini_cartan_conn(Z2m, Z2m, I2, Z2m)
        @test E1 * F1 != F1 * E1
    end

    @testset "Ambitwistor nilpotence" begin
        Qi = Complex{Rational{Int}}
        W = Qi[2 - im, 1 + im, 0, 0]
        Z = Qi[-(1 + im), 2 - im, 5, -3im]
        @test (transpose(W) * Z)[1] == 0
        M = ambitwistor_op(Z, W)
        @test tr(M) == 0
        @test M * M == zeros(Qi, 4, 4)
        @test rank(ComplexF64.(M)) == 1
    end
end
