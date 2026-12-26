# SPDX-License-Identifier: Apache-2.0
using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "ClosedLoopMetriplectic.jl"))
using .ClosedLoopMetriplectic

if !isdefined(Main, :MajoranaQGTDiagnostics)
    include(joinpath(@__DIR__, "..", "..", "MajoranaQGTDiagnostics.jl"))
end
using .MajoranaQGTDiagnostics: majorana_stars

@testset "CPT Residual & Antipodal Majorana Star Duality" begin
    d = 2
    T_id = Matrix{ComplexF64}(I, d, d)
    H_plus = ComplexF64[1.2 0.3im; -0.3im -0.5]
    H_minus = -T_id * conj(H_plus) * T_id'
    M = ComplexF64[0.0 0.4; -0.4 0.0]
    H_twin = [H_plus M; M' H_minus]
    chk = cpt_hamiltonian_check(H_twin, T_id)
    @test chk.total_err < 1e-14

    H_bad = [H_plus ComplexF64[0.0 0.4; 0.4 0.0]; ComplexF64[0.0 0.4; 0.4 0.0]' H_minus]
    @test cpt_hamiltonian_check(H_bad, T_id).m_antisym_err > 0.5

    K_sheet = Diagonal(ComplexF64[1.0, 1.0, -1.0, -1.0]) |> Matrix{ComplexF64}
    T_full = Matrix{ComplexF64}(I, 4, 4)
    R_real_sym = 0.5 .* Matrix{ComplexF64}(I, 4, 4)
    @test cpt_residual(R_real_sym, K_sheet, T_full) < 1e-14

    J = 1.0
    psi_plus = ComplexF64[0.5 + 0.2im, -0.4 + 0.1im, 0.3 - 0.5im]
    psi_plus ./= norm(psi_plus)
    psi_minus_T = ComplexF64[conj(psi_plus[3]), -conj(psi_plus[2]), conj(psi_plus[1])]
    sp = majorana_stars(J, psi_plus)
    sm_T = majorana_stars(J, psi_minus_T)
    @test antipodal_star_duality_residual(sp, sm_T) < 1e-12

    psi_minus_broken = ComplexF64[0.8, 0.1im, -0.2]
    psi_minus_broken ./= norm(psi_minus_broken)
    sm_broken = majorana_stars(J, psi_minus_broken)
    @test antipodal_star_duality_residual(sp, sm_broken) > 0.1
end
