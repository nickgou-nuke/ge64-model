using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "DrazinTensorCores.jl"))
using .DrazinTensorCores

@testset "DrazinTensorCores Package Verification" begin
    @testset "1. Nonsingular Matrix (k = 0)" begin
        A_inv = [2.0 1.0; 0.0 3.0]
        s_inv = drazin_split(A_inv)
        @test s_inv.k == 0
        @test s_inv.A_D ≈ inv(A_inv)
        @test s_inv.P_core ≈ I(2)
        @test s_inv.Q_rad ≈ zeros(2, 2)
    end

    @testset "2. Nilpotent Matrix (k = 2, r = 0)" begin
        N = [0.0 1.0; 0.0 0.0]
        for alg in (:schur_sylvester, :newton_schulz, :ozaki_newton_schulz)
            s_nil = drazin_split(N; algorithm=alg)
            @test s_nil.k == 2
            @test s_nil.A_D ≈ zeros(2, 2)
            @test s_nil.P_core ≈ zeros(2, 2)
            @test s_nil.Q_rad ≈ I(2)
            @test s_nil.N_rad ≈ N
        end
    end

    @testset "3. Defective Non-Normal Matrix (Imaginary Core ⊕ J2)" begin
        T = [1.0 0.5 0.0 0.2;
             0.0 1.0 0.3 0.0;
             0.2 0.0 1.0 0.5;
             0.1 0.0 0.0 1.0]
        M_block = [0.0 2.0 0.0 0.0;
                  -2.0 0.0 0.0 0.0;
                   0.0 0.0 0.0 1.0;
                   0.0 0.0 0.0 0.0]
        M = T * M_block * inv(T)

        for alg in (:schur_sylvester, :newton_schulz, :ozaki_newton_schulz)
            s_def = drazin_split(M; algorithm=alg)
            @test s_def.k == 2
            @test norm(s_def.A * s_def.A_D - s_def.A_D * s_def.A) < 1e-11
            @test norm(s_def.A_D * s_def.A * s_def.A_D - s_def.A_D) < 1e-11
            @test norm(s_def.A^3 * s_def.A_D - s_def.A^2) < 1e-11
            @test norm(s_def.N_rad * s_def.N_rad) < 1e-11

            # Time evolution intertwining: Drazin commutes, Moore-Penrose leaks
            exp_tM = exp(1.5 * M)
            @test norm(exp_tM * s_def.P_core - s_def.P_core * exp_tM) < 1e-11
            P_MP = M * pinv(M)
            @test norm(exp_tM * P_MP - P_MP * exp_tM) > 0.1
        end
    end

    @testset "4. Positive Real Defective Matrix via Newton-Schulz & Ozaki-II" begin
        T = [1.0 0.4 0.1; 0.0 1.0 0.2; 0.3 0.0 1.0]
        M_block = [3.0 0.0 0.0; 0.0 0.0 1.0; 0.0 0.0 0.0]
        M = T * M_block * inv(T)
        s_ss = drazin_split(M; algorithm=:schur_sylvester)
        for alg in (:newton_schulz, :ozaki_newton_schulz)
            s_ns = drazin_split(M; algorithm=alg)
            @test s_ns.k == 2
            @test norm(s_ns.A_D - s_ss.A_D) < 1e-11
            @test norm(s_ns.P_core - s_ss.P_core) < 1e-11
        end
    end

    @testset "5. Dikin Renormalization on Wide-Scale (1e4) Defective Matrix" begin
        T = [1.0 0.5 0.0 0.2;
             0.0 1.0 0.3 0.0;
             0.2 0.0 1.0 0.5;
             0.1 0.0 0.0 1.0]
        M_block = 1.0e4 .* [0.0 2.0 0.0 0.0;
                           -2.0 0.0 0.0 0.0;
                            0.0 0.0 0.0 1.0;
                            0.0 0.0 0.0 0.0]
        M = T * M_block * inv(T)
        s_ss = drazin_split(M; algorithm=:schur_sylvester)
        s_oz = drazin_split(M; algorithm=:ozaki_newton_schulz, dikin_renorm=true)
        @test norm(s_oz.A_D - s_ss.A_D) < 1e-12
        @test norm(s_oz.P_core - s_ss.P_core) < 1e-11
    end
end
