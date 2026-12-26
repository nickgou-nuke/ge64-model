using Test
using NuclearV2
using NuclearV2.CantorBitwordLattice
using NuclearV2.NarainBitwordLattice
using NuclearV2.LeechGolayNarain
using NuclearV2.OzakiIICRT_LeechNarain

@testset "CantorBitwordLattice & NarainBitwordLattice unit tests" begin
    @testset "CantorBitwordLattice Morton dilated hopping" begin
        spec = make_morton_spec(4, 4)
        coords = [3, 15, 0, 7]
        w = pack_morton(spec, coords)
        @test unpack_morton(spec, w) == coords
        @test unpack_morton(spec, hop_plus(spec, w, 1)) == [4, 15, 0, 7]
        @test unpack_morton(spec, hop_plus(spec, w, 2)) == [3, 0, 0, 7]
        @test unpack_morton(spec, hop_minus(spec, w, 3)) == [3, 15, 15, 7]
        @test unpack_morton(spec, sheet_swap(spec, w)) == [15, 3, 7, 0]

        # 2D small Laplacian test
        spec2 = make_morton_spec(2, 2)
        x = ones(Float64, 16)
        y = similar(x)
        lattice_laplacian_apply!(y, spec2, x)
        @test all(iszero, y)

        # SWAR simultaneous torus add: 4 lanes x 8 bits = 32 bits
        w_swar = (UInt64(250) << 0) | (UInt64(10) << 8) | (UInt64(255) << 16) | (UInt64(0) << 24)
        v_swar = (UInt64(10)  << 0) | (UInt64(5)  << 8) | (UInt64(1)   << 16) | (UInt64(255) << 24)
        sum_swar = swar_torus_add(4, 8, w_swar, v_swar)
        @test ((sum_swar >> 0)  & 0xff) == 4
        @test ((sum_swar >> 8)  & 0xff) == 15
        @test ((sum_swar >> 16) & 0xff) == 0
        @test ((sum_swar >> 24) & 0xff) == 255
    end

    @testset "NarainBitwordLattice Gamma^{5,5} in UInt64 & UInt128" begin
        spec64 = make_narain_spec(UInt64, 5, 6)
        n = [3, -5, 0, 12, -1]
        w = [-2, 4, 7, -3, 1]
        res = verify_narain_bitword_invariants(spec64, n, w)
        @test all(values(res))

        spec128 = make_narain_spec(UInt128, 5, 8)
        n128 = [100, -50, 0, 42, -17]
        w128 = [-3, 19, -8, 5, 11]
        res128 = verify_narain_bitword_invariants(spec128, n128, w128)
        @test all(values(res128))

        # 64-bit signed lane edge case (UInt128, d=1, b=64)
        spec_b64 = make_narain_spec(UInt128, 1, 64)
        w_b64 = pack_narain(spec_b64, [-123456789012345], [42])
        @test unpack_narain(spec_b64, w_b64) == ([-123456789012345], [42])
    end

    @testset "LeechGolayNarain Construction B & Conway null shear" begin
        @test test_leech_conway_roundtrip()
    end

    @testset "OzakiIICRT_LeechNarain CRT shear & nilpotency" begin
        @test test_ozaki2_leech_crt()
    end
end
