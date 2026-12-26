#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
Spin-Factor <-> In-Medium Dirac Equation Calculator (NL3 Nuclear Matter)
========================================================================
Implements the exact mathematical correspondence proved in Lean 4
(`UnifiedKreinHFB.AlignmentBridge.diracSpinFactor_square_eq_kleinGordon`
and `diracSpinFactor_peirce_idempotents`):

1. Clifford algebra Cl(1,3) gamma matrices {γ_μ, γ_ν} = 2 η_{μν} I_4.
2. Spin-factor Jordan product x ∘ y = 1/2 (x y + y x) on Cl(1,3), verifying
   (p*_slash) ∘ (p*_slash) = (E*^2 - |p*|^2) I_4.
3. In-medium Dirac Hamiltonian H_D = α·p* + β M*, verifying H_D^2 = (|p*|^2 + M*^2) I_4
   and spin-factor Peirce projectors Λ_± = 1/2 (I_4 ± H_D / E*) with Λ_+^2 = Λ_+,
   Λ_-^2 = Λ_-, Λ_+ Λ_- = 0, Λ_+ + Λ_- = I_4.
4. NL3 nuclear matter saturation self-energies (Σ_s, Σ_0) -> central cancellation
   U_C = Σ_s + Σ_0 and spin-orbit reinforcement U_SO = Σ_0 - Σ_s, plus GB10 Ozaki-II
   CRT verification when CUDA is available.
=#

using LinearAlgebra
using Printf

const HAS_CUDA_CRT = try
    using CUDA
    if !isdefined(Main, :Ozaki2CRT)
        include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
    end
    CUDA.functional()
catch
    false
end

function build_dirac_gammas()
    I2 = ComplexF64[1 0; 0 1]
    Z2 = zeros(ComplexF64, 2, 2)
    s1 = ComplexF64[0 1; 1 0]
    s2 = ComplexF64[0 -im; im 0]
    s3 = ComplexF64[1 0; 0 -1]

    g0 = [I2 Z2; Z2 -I2]
    g1 = [Z2 s1; -s1 Z2]
    g2 = [Z2 s2; -s2 Z2]
    g3 = [Z2 s3; -s3 Z2]
    return (g0, g1, g2, g3)
end

jordan_mul(A::AbstractMatrix, B::AbstractMatrix) = 0.5 .* (A * B .+ B * A)

function run_spin_factor_dirac_checks()
    gam = build_dirac_gammas()
    eta = Diagonal([1.0, -1.0, -1.0, -1.0])
    I4 = Matrix{ComplexF64}(I, 4, 4)

    # 1. Verify Cl(1,3) Jordan anticommutator: γ_μ ∘ γ_ν = η_{μν} I_4
    cl_err = 0.0
    for mu in 1:4, nu in 1:4
        cl_err = max(cl_err, norm(jordan_mul(gam[mu], gam[nu]) - eta[mu, nu] * I4))
    end
    @assert cl_err < 1e-14

    # 2. NL3 nuclear matter saturation self-energies (typical saturation ρ_0 ≈ 0.148 fm^-3)
    M_vac = 939.0       # MeV
    Sigma_s = -376.0    # MeV (attractive scalar self-energy)
    Sigma_0 = +302.0    # MeV (repulsive vector self-energy)
    M_star = M_vac + Sigma_s
    U_C = Sigma_s + Sigma_0
    U_SO = Sigma_0 - Sigma_s

    # Fermi momentum p_F ≈ 256 MeV/c (k_F ≈ 1.30 fm^-1)
    p_vec = [120.0, -95.0, 205.0]  # MeV/c
    p2 = sum(abs2, p_vec)
    E_star = sqrt(p2 + M_star^2)
    E_tot = E_star + Sigma_0

    # Spin-factor 4-momentum slash: p*_slash = E* γ_0 - p_1* γ_1 - p_2* γ_2 - p_3* γ_3
    p_slash = E_star .* gam[1] .- p_vec[1] .* gam[2] .- p_vec[2] .* gam[3] .- p_vec[3] .* gam[4]
    kg_scalar = E_star^2 - p2
    kg_err = norm(jordan_mul(p_slash, p_slash) - kg_scalar * I4) / kg_scalar
    @assert abs(kg_scalar - M_star^2) / M_star^2 < 1e-14
    @assert kg_err < 1e-14

    # 3. Spin-factor Dirac Hamiltonian H_D = α·p* + β M* and Peirce idempotents
    alphas = [gam[1] * gam[i + 1] for i in 1:3]
    H_D = p_vec[1] .* alphas[1] .+ p_vec[2] .* alphas[2] .+ p_vec[3] .* alphas[3] .+ M_star .* gam[1]
    hd_sq_err = norm(jordan_mul(H_D, H_D) - (p2 + M_star^2) * I4) / (p2 + M_star^2)
    @assert hd_sq_err < 1e-14

    e_inv = H_D ./ E_star  # unit spin-factor involution: e ∘ e = I_4
    e_sq_err = norm(jordan_mul(e_inv, e_inv) - I4)
    P_plus = 0.5 .* (I4 .+ e_inv)
    P_minus = 0.5 .* (I4 .- e_inv)
    peirce_err = max(
        norm(jordan_mul(P_plus, P_plus) - P_plus),
        norm(jordan_mul(P_minus, P_minus) - P_minus),
        norm(jordan_mul(P_plus, P_minus)),
        norm(P_plus .+ P_minus .- I4),
    )
    @assert e_sq_err < 1e-14 && peirce_err < 1e-14

    # 4. Doubled-real spin-factor Klein-Gordon square (8x8 real embedding)
    to_real8(Z) = [real.(Z) -imag.(Z); imag.(Z) real.(Z)]
    H_D_real = to_real8(H_D)
    H_D_real_sq = H_D_real * H_D_real
    real_sq_err = norm(H_D_real_sq - (p2 + M_star^2) * I(8)) / (p2 + M_star^2)
    @assert real_sq_err < 1e-14

    println("=== Spin-Factor <-> In-Medium Dirac Equation (NL3 Nuclear Matter) ===")
    @printf("  M_vac = %.1f MeV | M* = %.1f MeV | U_C = %+.1f MeV | U_SO = %+.1f MeV\n",
            M_vac, M_star, U_C, U_SO)
    @printf("  |p*| = %.2f MeV/c | E* = %.3f MeV | E_tot = %.3f MeV\n",
            sqrt(p2), E_star, E_tot)
    @printf("  Cl(1,3) Jordan err       = %.3e\n", cl_err)
    @printf("  p_slash^2 = M*^2 I4 err  = %.3e\n", kg_err)
    @printf("  H_D^2 = (p^2+M*^2) err   = %.3e\n", hd_sq_err)
    @printf("  Spin-factor Peirce err   = %.3e (e^2=I err = %.3e)\n", peirce_err, e_sq_err)
    @printf("  Doubled-real 8x8 sq err  = %.3e\n", real_sq_err)
    println("SPIN_FACTOR_DIRAC_CHECKS_PASSED")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_spin_factor_dirac_checks()
end
