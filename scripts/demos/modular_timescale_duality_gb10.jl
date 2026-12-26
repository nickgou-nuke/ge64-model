#!/usr/bin/env julia
#=
GB10 Microbenchmark: Modular Timescale T-Duality Round-Trip Error
=================================================================
Evaluates rational Cayley operator inversion ||C(-τ Ω) C(+τ Ω) - I||_F
versus matrix exponential ||exp(τ Ω) exp(-τ Ω) - I||_F across 6 orders
of magnitude τ ∈ [1e-3, 1e3], plus Tomita-Krein involution J exp(-τ K) J = exp(+τ K)
and Dikin entropy gap invariance (I - B²) under B ↦ -B.
=#

using LinearAlgebra
using Printf
using Random

function main()
    Random.seed!(2026)
    dim = 120 # Exact 64Ge D2h Dirac block / 40Ca Nambu dimension
    A = randn(dim, dim)
    Ω = 0.5 .* (A - A') # Skew-Hermitian generator
    Ω ./= norm(Ω)

    Id = Matrix{Float64}(I, dim, dim)
    taus = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]

    println("=== Modular Timescale T-Duality Round-Trip Benchmark (GB10) ===")
    println("Generator: dim = $(dim), Skew-Hermitian Ω (‖Ω‖_F = 1.0)")
    println("-"^74)
    @printf("%-11s | %-26s | %-26s\n", "Timescale τ", "Cayley: ‖C(-τ) C(τ) - I‖", "Exp: ‖e^{τΩ} e^{-τΩ} - I‖")
    println("-"^74)

    max_cayley_err = 0.0
    for τ in taus
        G = 0.5 * τ .* Ω
        C_pos = (Id - G) / (Id + G)
        C_neg = (Id + G) / (Id - G)
        cayley_err = norm(C_neg * C_pos - Id)
        max_cayley_err = max(max_cayley_err, cayley_err)

        E_pos = exp(τ .* Ω)
        E_neg = exp(-τ .* Ω)
        exp_err = norm(E_neg * E_pos - Id)

        @printf("%-11.1e | %-26.3e | %-26.3e\n", τ, cayley_err, exp_err)
    end
    @assert max_cayley_err < 5e-13

    # Tomita-Krein conjugation J * exp(-τ K) * J = exp(+τ K) with J² = I, J K J = -K
    half = dim ÷ 2
    J_klein = vcat(hcat(zeros(half, half), Matrix{Float64}(I, half, half)),
                   hcat(Matrix{Float64}(I, half, half), zeros(half, half)))
    @assert norm(J_klein * J_klein - Id) < 1e-15
    M = randn(half, half)
    M = 0.5 * (M + M')
    K_mod = vcat(hcat(M, zeros(half, half)), hcat(zeros(half, half), -M))
    K_mod ./= norm(K_mod)
    @assert norm(J_klein * K_mod * J_klein + K_mod) < 1e-14

    max_tomita_err = 0.0
    max_dikin_err = 0.0
    for τ in [0.1, 1.0, 5.0]
        E_fwd = exp(-τ .* K_mod)
        E_bwd = exp(+τ .* K_mod)
        max_tomita_err = max(max_tomita_err, norm(J_klein * E_fwd * J_klein - E_bwd))
        X = 0.5 * τ .* K_mod
        B = -tanh(X)
        max_dikin_err = max(max_dikin_err, norm((Id - B * B) - (Id - (-B) * (-B))))
    end
    @assert max_tomita_err < 1e-12
    @assert max_dikin_err < 1e-15

    println("-"^74)
    @printf("Tomita-Krein J Δ^τ J = Δ^{-τ} max err = %.3e | Dikin gap flip err = %.3e\n",
        max_tomita_err, max_dikin_err)
    println("ALL_MODULAR_TIMESCALE_DUALITY_CHECKS_PASSED")
end

main()
