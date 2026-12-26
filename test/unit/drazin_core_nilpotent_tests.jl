using Test
using LinearAlgebra

include("../../src/Algebra/DrazinCoreNilpotentSchur.jl")
using .DrazinCoreNilpotentSchur

@testset "Drazin & Moore-Penrose Core-Nilpotent & Schur" begin
    # 1. Moore-Penrose rank-deficient split (P_range vs P_ker)
    A = ComplexF64[2.0 0.0 0.0; 0.0 0.5 0.0; 0.0 0.0 0.0]
    mp = ns_pinv(A; tol=1e-13, maxiter=80)
    @test mp.converged
    @test mp.penrose_err < 1e-12
    @test norm(mp.P_range * A - A) < 1e-12
    @test norm(A * mp.P_ker) < 1e-12
    @test norm(mp.P_range * mp.P_range - mp.P_range) < 1e-12

    # 2. Drazin core-nilpotent split on singular index-2 Jordan block (det = 0)
    A_j = ComplexF64[
        3.0 0.0 0.0 0.0;
        0.0 0.5 0.0 0.0;
        0.0 0.0 0.0 1.0;
        0.0 0.0 0.0 0.0
    ]
    dr = ns_drazin(A_j, 2; tol=1e-13, maxiter=100)
    @test dr.converged
    @test dr.drazin_err < 1e-12
    @test dr.radical_pow_err < 1e-12
    @test norm(dr.P_D * dr.P_D - dr.P_D) < 1e-12
    @test norm(dr.P_D * dr.Q_D) < 1e-12
    @test norm(A_j - (dr.core + dr.radical)) < 1e-12
    @test norm(dr.core * dr.A_D - dr.P_D) < 1e-12

    # 3. Drazin Schur complement block-LDU across singular A0 (det A0 = 0)
    B = ComplexF64[1.0 0.0; 0.0 2.0; 0.0 0.0; 0.0 0.0]
    C = ComplexF64[0.5 0.0 0.0 0.0; 0.0 1.0 0.0 0.0]
    D = ComplexF64[2.0 0.3; 0.3 1.5]
    sch = drazin_schur_newton_schulz(A_j, B, C, D, 2; tol=1e-13)
    @test sch.converged
    @test sch.drazin_err < 1e-12
    @test sch.ldu_err < 1e-12
    S_exact = D - C * dr.A_D * B
    @test norm(sch.S_A - S_exact) < 1e-12

    # If B has a component outside range(A0), the displayed LDU is not exact.
    B_bad = copy(B)
    B_bad[3, 1] = 1.0
    sch_bad = drazin_schur_newton_schulz(A_j, B_bad, C, D, 2; tol=1e-13)
    @test !sch_bad.converged
    @test sch_bad.ldu_err > 1e-8
end
