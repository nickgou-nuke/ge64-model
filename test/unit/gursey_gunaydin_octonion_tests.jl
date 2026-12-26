using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "GurseyGunaydinOctonionCertifier.jl"))
using .GurseyGunaydinOctonionCertifier

@testset "Günaydin–Gürsey (1973) & Gürsey (1974) Octonion Quarks" begin
    res = verify_gursey_1974_and_1973(0.73)
    @test res.idem_err < 1e-14
    @test res.cross_err < 1e-14
    @test res.car_err < 1e-14
    @test res.gammaH_err < 1e-14
    @test res.UdU_err < 1e-14
    @test res.UUd_01_err < 1e-14
    @test res.u1_lepton_err < 1e-14
    @test res.u1_quark_err < 1e-14
    @test res.q3_norm > 1.0
    @test res.q4_norm < 1e-14
end
