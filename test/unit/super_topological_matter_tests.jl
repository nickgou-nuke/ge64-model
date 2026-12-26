# SPDX-License-Identifier: Apache-2.0
# Unit tests for the additive Drissi–Saidi (2023) super-topological layer.
using Test
using LinearAlgebra
using Random
using NuclearV2

@testset "SuperTopologicalMatter (Drissi–Saidi 2023 topological layer)" begin
    STM = NuclearV2.SuperTopologicalMatter

    @testset "2-band super-TBM algebra" begin
        s0, sx, sy, sz = STM.pauli_matrices()
        @test sx * sx ≈ s0
        @test sy * sy ≈ s0
        @test sz * sz ≈ s0
        @test sx * sy ≈ im * sz
        @test sy * sz ≈ im * sx
        @test sz * sx ≈ im * sy

        for (kx, ky, M) in ((0.37, -0.81, 1.0), (-1.2, 0.4, -1.0), (2.1, 1.7, 2.5))
            dx, dy, dz = STM.two_band_ph_d(kx, ky, M)
            eps = hypot(hypot(dx, dy), dz)
            hf = STM.two_band_hf(dx, dy, dz)
            hb = STM.two_band_hb(dx, dy, dz)
            q = STM.two_band_q(dx, dy, dz)
            Z = ComplexF64[1 0; 0 -1]
            @test norm(q * Z * q' - hf) < 1e-12
            @test norm(q' * q - eps * I) < 1e-12
            @test norm(hb - eps * I) < 1e-12
            @test abs(det(q) + eps) < 1e-12
        end

        # TR model Eq. (6.51)–(6.55)
        for (kx, ky, M) in ((0.4, 0.7, 2.0), (-1.1, 0.3, 2.0))
            dx, dy, dz = STM.two_band_tr_d(kx, ky, M)
            @test dz == 0.0
            eps = hypot(dx, dy)
            hf = STM.two_band_hf(dx, dy, dz)
            q = STM.two_band_tr_q(dx, dy)
            V = STM.two_band_tr_V(dx, dy)
            Z = ComplexF64[1 0; 0 -1]
            @test norm(V' * V - I) < 1e-12
            @test norm(q * Z * q' - hf) < 1e-12
            @test norm(q' * q - eps * I) < 1e-12
            @test abs(det(q) + eps) < 1e-12
        end
    end

    @testset "gauge-invariant FHS Chern numbers" begin
        ph_model(M) = (kx, ky) -> STM.two_band_ph_d(kx, ky, M)
        c_plus = STM.two_band_fhs_chern(ph_model(1.0), 24)
        c_minus = STM.two_band_fhs_chern(ph_model(-1.0), 24)
        c_trivial = STM.two_band_fhs_chern(ph_model(2.5), 24)
        @test c_plus.C_int == 1
        @test c_minus.C_int == -1
        @test c_trivial.C_int == 0
        @test c_plus.quant_err < 1e-10
        @test c_minus.quant_err < 1e-10
        @test c_trivial.quant_err < 1e-10

        # Grid refinement keeps the same quantized value.
        conv = STM.two_band_chern_convergence(ph_model(1.0), (12, 18, 24))
        @test all(r -> r.C_int == 1, conv)
        @test maximum(r -> r.quant_err, conv) < 1e-10

        # Exact gauge invariance under a smooth position-dependent U(1) phase.
        state_fn = function (kx, ky)
            dx, dy, dz = STM.two_band_ph_d(kx, ky, 1.0)
            H = Hermitian(STM.two_band_hf(dx, dy, dz))
            F = eigen(H)
            u = Vector{ComplexF64}(F.vectors[:, argmin(F.values)])
            phase = exp(im * (1.7 * sin(2kx) + 2.3 * cos(3ky)))
            return phase * u
        end
        c_gauged = STM.fhs_chern_number(state_fn, 24)
        @test c_gauged.C_int == 1
        @test abs(c_gauged.C_float - c_plus.C_float) < 1e-12
    end

    @testset "projector Berry curvature and 2-band degree" begin
        P_fn(M) = (kx, ky) -> STM.occupied_projector(
            STM.two_band_hf(STM.two_band_ph_d(kx, ky, M)...)
        )
        r_proj = STM.projector_chern_number(P_fn(1.0), 24)
        @test abs(r_proj.C_float - 1.0) < 2e-2
        @test r_proj.max_imag < 1e-12
        @test r_proj.min_gap_proxy < 1e-12

        deg_plus = STM.two_band_degree_chern((kx, ky) -> STM.two_band_ph_d(kx, ky, 1.0), 24)
        deg_minus = STM.two_band_degree_chern((kx, ky) -> STM.two_band_ph_d(kx, ky, -1.0), 24)
        deg_triv = STM.two_band_degree_chern((kx, ky) -> STM.two_band_ph_d(kx, ky, 2.5), 24)
        @test deg_plus.C_int == 1
        @test deg_minus.C_int == -1
        @test deg_triv.C_int == 0
        @test deg_plus.quant_err < 1e-12
        @test deg_minus.quant_err < 1e-12
    end

    @testset "time-reversal diagnostics" begin
        tr_d(kx, ky) = STM.two_band_tr_d(kx, ky, 2.0)
        @test STM.tr_symmetry_residual(tr_d, 24) < 1e-12
        c_tr = STM.two_band_fhs_chern(tr_d, 24)
        @test c_tr.C_int == 0
        @test c_tr.quant_err < 1e-10

        P_tr = (kx, ky) -> STM.occupied_projector(
            STM.two_band_hf(STM.two_band_tr_d(kx, ky, 2.0)...)
        )
        @test STM.tr_curvature_oddness(P_tr, 24) < 1e-10
    end

    @testset "exact partitions and MacMahon 2P(N) counts" begin
        @test length(STM.integer_partitions(0)) == 1
        @test length(STM.integer_partitions(1)) == 1
        @test length(STM.integer_partitions(2)) == 2
        @test length(STM.integer_partitions(3)) == 3
        @test length(STM.integer_partitions(4)) == 5
        @test STM.macmahon_2pn_counts(8) == [2, 4, 6, 10, 14, 22, 30, 44]
    end
end
