using Test

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "HypercomplexKreinAndSMHypercharge.jl"))
using .HypercomplexKreinAndSMHypercharge

@testset "Hypercomplex Krein Involutions & {0,1}^5 SM Anomalies" begin
    @testset "1. 8x8 Split-Octonion Hypercomplex & Krein Associator Involutions" begin
        res = verify_hypercomplex_associator_involutions()
        @test res.para_kahler_ok
        @test res.para_hyper_ok
        @test res.compact_hyper_ok

        cl = verify_cl43_spinor_gamma7()
        @test cl.clifford_ok
        @test cl.gamma7_ok
        @test cl.nonassoc_ok
        @test cl.comp_ok
    end

    @testset "2. {0,1}^5 Even-Parity Spin(10) Hypercharge & 5 Anomaly Cancellations" begin
        res = verify_sm_anomaly_cancellations()
        @test res.dim_16
        @test res.grav_Y_zero
        @test res.u1_cubic_zero
        @test res.su3_sq_u1_zero
        @test res.su2_sq_u1_zero
        @test res.su3_cubic_zero
    end

    @testset "3. W = W_c ⊕ W_w Pure-Spinor 6-Multiplet & Cartan Pfaffian Contraction" begin
        br = verify_cl55_pure_spinor_color_weak_branching()
        @test br.multiplet_dims_ok
        @test br.hypercharges_ok
        @test br.casimir_counts_ok
        @test br.contraction_ok
    end
end
