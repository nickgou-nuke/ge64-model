# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra
using NuclearV2
using .NuclearV2.NuclearCelestialAtlas

@testset "Majorana and finite descriptor diagnostics" begin
    @testset "Platonic Tetrahedral (J=2) & Octahedral (J=3) Designs" begin
        # J = 2 tetrahedral state: 4 stars on S^2, T1 = T2 = 0, nonzero chiral volume
        c_tet = zeros(ComplexF64, 5)
        c_tet[1] = sqrt(1.0 / 3.0)
        c_tet[4] = sqrt(2.0 / 3.0)
        stars_tet = majorana_stars_from_spin_state(2, c_tet)
        @test length(stars_tet) == 4
        @test all(n -> abs(norm(n) - 1.0) < 1e-12, stars_tet)
        d_tet = platonic_design_tensors(stars_tet)
        @test d_tet.T1 < 1e-12
        @test d_tet.T2 < 1e-12
        @test abs(majorana_chiral_volume(stars_tet)) > 0.1

        # J = 3 octahedral state: 6 stars on S^2, T1 = T2 = 0
        c_oct = zeros(ComplexF64, 7)
        c_oct[2] = 1.0 / sqrt(2.0)
        c_oct[6] = -1.0 / sqrt(2.0)
        stars_oct = majorana_stars_from_spin_state(3, c_oct)
        @test length(stars_oct) == 6
        @test all(n -> abs(norm(n) - 1.0) < 1e-12, stars_oct)
        d_oct = platonic_design_tensors(stars_oct)
        @test d_oct.T1 < 1e-12
        @test d_oct.T2 < 1e-12
    end

    @testset "Live TriaxialNL3RHB-Backed Celestial Atlas (Zero Presets)" begin
        s16 = NuclearV2.TriaxialNL3RHB.solve_triaxial_3d_nl3_tmr(
            "16O", 8, 8; N_sh=4, N_B=8, N_1d=12, max_iter=200, tol=1e-3, run_krein_cooling=false
        )
        c16_a = NuclearV2.TriaxialNL3RHB.solve_cranked_triaxial_3d_nl3_tmr(
            s16; omega_vec=(0.0, 0.0, 0.15), use_time_odd_omega=false, max_iter=200, tol=1e-3
        )
        c16_b = NuclearV2.TriaxialNL3RHB.solve_cranked_triaxial_3d_nl3_tmr(
            s16; omega_vec=(0.0, 0.0, 0.30), use_time_odd_omega=false, max_iter=200, tol=1e-3
        )
        atlas = run_rhb_backed_celestial_atlas([(s16, c16_a), (s16, c16_b)])
        @test length(atlas) == 2
        for row in atlas
            @test abs(row.W_dot_P) < 1e-9
            @test row.J_eff >= 0.0
            @test row.r_ch > 0.0
            @test row.krein_ratio > 0.0
        end
    end
end
