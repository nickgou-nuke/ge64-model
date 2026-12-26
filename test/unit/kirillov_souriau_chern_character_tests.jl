using Test

include(joinpath(@__DIR__, "..", "..", "src", "Algebra", "KirillovSouriauChernCharacter.jl"))
using .KirillovSouriauChernCharacter

@testset "KirillovSouriauChernCharacter (Weyl, Kirillov, HRR, Souriau)" begin
    # 1. Weyl character formula & evenness
    for n in 0:6, β in (-2.0, -0.7, -1e-4, 0.0, 1e-4, 0.5, 1.3, 2.1)
        @test abs(su2_character(n, β) - su2_character_weyl(n, β)) < 1e-11
        @test abs(su2_character(n, -β) - su2_character(n, β)) < 1e-13
        @test su2_character(n, β) > 0.0
    end

    # 2. Exact ρ-shifted Kirillov orbit integral vs. unshifted mismatch
    for n in 0:6, β in (-1.5, -0.4, 0.3, 1.2, 2.0)
        r_shifted = (n + 1) / 2.0
        lhs = weyl_jacobian_sqrt(β) * su2_character(n, β)
        rhs = kirillov_orbit_integral(r_shifted, β)
        @test abs(lhs - rhs) <= 1e-13 * max(1.0, abs(lhs))
    end
    # Mandatory ρ-shift check for n = 0
    @test abs(weyl_jacobian_sqrt(1.0) * su2_character(0, 1.0) - kirillov_orbit_integral(0.0, 1.0)) > 1.0

    # 3. Truncated cohomology ring ℝ[h]/(h²) & HRR Chern–Todd dimension pairing
    for n in 0:10
        @test hrr_dim_cp1(n) == su2_character(n, 0.0)
    end
    for n1 in 0:5, n2 in 0:5
        @test cohom_mul(chern_character_line(n1), chern_character_line(n2)) ==
              chern_character_line(n1 + n2)
    end

    # 4. Souriau character-decomposed partition function, Fisher variance, and Legendre duality
    mults = [1.0, 3.0, 2.0, 5.0]
    weights = [0, 2, 3, 5]
    @test souriau_partition_Z(mults, weights, 0.0) ==
          sum(mults[i] * hrr_dim_cp1(weights[i]) for i in eachindex(mults))

    h = 1e-6
    h2 = 1e-4
    for β in (-1.2, -0.5, 0.0, 0.4, 0.9, 1.5)
        @test abs(souriau_partition_Z(mults, weights, -β) -
                  souriau_partition_Z(mults, weights, β)) < 1e-12
        E_an = souriau_energy(mults, weights, β)
        E_fd = -(massieu_potential(mults, weights, β + h) -
                 massieu_potential(mults, weights, β - h)) / (2h)
        @test abs(E_an - E_fd) < 1e-8

        C_an = souriau_heat_capacity(mults, weights, β)
        C_fd = (massieu_potential(mults, weights, β + h2) -
                2.0 * massieu_potential(mults, weights, β) +
                massieu_potential(mults, weights, β - h2)) / (h2^2)
        @test C_an >= 0.0
        @test abs(C_an - C_fd) < 1e-6

        Φ = massieu_potential(mults, weights, β)
        S = souriau_entropy(mults, weights, β)
        @test abs(Φ + β * E_an - S) < 1e-14
    end
end
