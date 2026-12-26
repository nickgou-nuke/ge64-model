#!/usr/bin/env julia
"""
Cl(1,1)^{⊗̂ 5} ≅ Cl(5,5) ≅ M_{32}(ℝ) Active-Wedge Verification, Dirac Krein Chiral
Sheet Inseparability Check, and Live 32-Dim Pin(5,5) Exact Diagonalization on 64Ge.

Matches:
  - InfoGeometry.Clifford.ActiveWedgeCliffordFactorization
  - InfoGeometry.Clifford.ChiralSheetInseparability
"""

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "snt_mscheme.jl"))

function build_cl11_atom_matrices()
    # Cl(1,1) on ℝ^2: x = σ_z (x^2 = +I), y = i σ_y = [[0, 1], [-1, 0]] (y^2 = -I), xy = -yx
    # Graded sign operator: z = y * x = [[0, -1], [-1, 0]] (z^2 = +I, anticommutes with x, y)
    I2 = Matrix{Float64}(I, 2, 2)
    x1 = [1.0 0.0; 0.0 -1.0]
    y1 = [0.0 1.0; -1.0 0.0]
    z1 = y1 * x1
    return I2, x1, y1, z1
end

function build_cl55_generators()
    I2, x1, y1, z1 = build_cl11_atom_matrices()
    N = 5
    X = Vector{Matrix{Float64}}(undef, N)
    Y = Vector{Matrix{Float64}}(undef, N)
    # Jordan-Wigner graded tensor product Cl(1,1)^{⊗̂ 5}:
    # x_k = z_1 ⊗ ... ⊗ z_{k-1} ⊗ x_k ⊗ I ... ⊗ I
    for k in 1:N
        ops_x = [j < k ? z1 : (j == k ? x1 : I2) for j in 1:N]
        ops_y = [j < k ? z1 : (j == k ? y1 : I2) for j in 1:N]
        mx = foldl(kron, ops_x)
        my = foldl(kron, ops_y)
        X[k] = mx
        Y[k] = my
    end
    return X, Y
end

function test1_cl55_split_clifford()
    println("====================================================================================")
    println("  TEST 1: Cl(1,1)^{⊗̂ 5} ≅ Cl(5,5) ≅ M_{32}(ℝ) Quadratures & 16₊ ⊕ 16₋ Parity Split")
    println("====================================================================================")
    X, Y = build_cl55_generators()
    I32 = Matrix{Float64}(I, 32, 32)

    max_xsq_err = 0.0
    max_ysq_err = 0.0
    max_xx_err = 0.0
    max_yy_err = 0.0
    max_xy_err = 0.0

    for i in 1:5
        max_xsq_err = max(max_xsq_err, norm(X[i] * X[i] - I32))
        max_ysq_err = max(max_ysq_err, norm(Y[i] * Y[i] + I32))
        for j in 1:5
            max_xy_err = max(max_xy_err, norm(X[i] * Y[j] + Y[j] * X[i]))
            if i != j
                max_xx_err = max(max_xx_err, norm(X[i] * X[j] + X[j] * X[i]))
                max_yy_err = max(max_yy_err, norm(Y[i] * Y[j] + Y[j] * Y[i]))
            end
        end
    end

    # Mode parities p_i = y_i * x_i and active-wedge chirality Γ = ∏_{i=1}^5 (y_i * x_i)
    p = [Y[i] * X[i] for i in 1:5]
    Gamma = reduce(*, p)
    gamma_sq_err = norm(Gamma * Gamma - I32)
    P_even = 0.5 .* (I32 .+ Gamma)
    P_odd  = 0.5 .* (I32 .- Gamma)
    proj_orth_err = norm(P_even * P_odd)
    tr_even = tr(P_even)
    tr_odd  = tr(P_odd)

    @printf("  Cl(5,5) matrix size         : %dx%d (real)\n", size(Gamma, 1), size(Gamma, 2))
    @printf("  max ||x_i^2 - I||_F         : %.3e\n", max_xsq_err)
    @printf("  max ||y_i^2 + I||_F         : %.3e\n", max_ysq_err)
    @printf("  max ||{x_i, x_j}||_F (i≠j)  : %.3e\n", max_xx_err)
    @printf("  max ||{y_i, y_j}||_F (i≠j)  : %.3e\n", max_yy_err)
    @printf("  max ||{x_i, y_j}||_F        : %.3e\n", max_xy_err)
    @printf("  ||Γ^2 - I||_F               : %.3e\n", gamma_sq_err)
    @printf("  ||P_+ * P_-||_F             : %.3e\n", proj_orth_err)
    @printf("  Tr(P_+) / Tr(P_-)           : %.1f / %.1f (16₊ ⊕ 16₋ Weyl spinors)\n", tr_even, tr_odd)

    @assert max(max_xsq_err, max_ysq_err, max_xx_err, max_yy_err, max_xy_err, gamma_sq_err, proj_orth_err) < 1e-13
    @assert abs(tr_even - 16.0) < 1e-12 && abs(tr_odd - 16.0) < 1e-12
    return X, Y, Gamma, P_even, P_odd
end

function test2_dirac_krein_inseparability()
    println("\n====================================================================================")
    println("  TEST 2: Dirac Krein Chiral Sheet Swap & Strict Isotropy (M_4(ℝ))")
    println("====================================================================================")
    I2 = Matrix{Float64}(I, 2, 2)
    Z2 = zeros(Float64, 2, 2)
    gamma0 = [Z2 I2; I2 Z2]
    P_L = [I2 Z2; Z2 Z2]
    P_R = [Z2 Z2; Z2 I2]

    err_swap_L = norm(gamma0 * P_L' * gamma0 - P_R)
    err_swap_R = norm(gamma0 * P_R' * gamma0 - P_L)
    err_iso_L  = norm(P_L' * gamma0 * P_L)
    err_iso_R  = norm(P_R' * gamma0 * P_R)
    err_cross  = norm(gamma0 - (P_L' * gamma0 * P_R + P_R' * gamma0 * P_L))

    @printf("  ||P_L^# - P_R||_F                     : %.3e\n", err_swap_L)
    @printf("  ||P_R^# - P_L||_F                     : %.3e\n", err_swap_R)
    @printf("  ||P_L^T γ^0 P_L||_F (sheet L isotropy): %.3e\n", err_iso_L)
    @printf("  ||P_R^T γ^0 P_R||_F (sheet R isotropy): %.3e\n", err_iso_R)
    @printf("  ||γ^0 - cross-sheet pairing||_F       : %.3e\n", err_cross)

    @assert max(err_swap_L, err_swap_R, err_iso_L, err_iso_R, err_cross) < 1e-14
end

function test3_live_ge64_pin55_active_wedge(X, Y, Gamma, P_even, P_odd)
    println("\n====================================================================================")
    println("  TEST 3: Live 32-Dim Pin(5,5) Active-Wedge Exact Diag on 64Ge (Kramers-Paired 5-Mode Wedge)")
    println("====================================================================================")
    snt_path = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    data = load_snt_mscheme(snt_path; A_target=64)

    # Select 5 active modes enabling pair scattering inside 16₊:
    # p 1p3/2 (m=+3/2, -3/2), p 0f5/2 (m=+3/2, -3/2), and n 1p3/2 (m=+3/2)
    p_p32 = [m.idx for m in data.morbs if m.tz < 0 && data.orbits[m.orbit].l == 1 && m.j2 == 3 && abs(m.m2) == 3]
    p_f52 = [m.idx for m in data.morbs if m.tz < 0 && data.orbits[m.orbit].l == 3 && m.j2 == 5 && abs(m.m2) == 3]
    n_p32 = [m.idx for m in data.morbs if m.tz > 0 && data.orbits[m.orbit].l == 1 && m.j2 == 3]
    active_morbs = vcat(p_p32, p_f52, [n_p32[1]])
    @assert length(active_morbs) == 5

    # Fermionic CAR operators c_i = 0.5 (x_i + y_i), c_i^\dagger = 0.5 (x_i - y_i)
    c  = [0.5 .* (X[i] .+ Y[i]) for i in 1:5]
    cd = [0.5 .* (X[i] .- Y[i]) for i in 1:5]
    car_err = 0.0
    for i in 1:5, j in 1:5
        car_err = max(car_err, norm(c[i]*c[j] + c[j]*c[i]), norm(cd[i]*cd[j] + cd[j]*cd[i]))
        car_err = max(car_err, norm(c[i]*cd[j] + cd[j]*c[i] - (i == j ? Matrix{Float64}(I, 32, 32) : zeros(32, 32))))
    end

    # Assemble 32x32 active-wedge Hamiltonian H = ∑ ε_i c_i† c_i + (1/4) ∑ V_{pqrs} c_p† c_q† c_s c_r
    H_wedge = zeros(Float64, 32, 32)
    for a in 1:5
        pa = active_morbs[a]
        H_wedge .+= data.spe[pa] .* (cd[a] * c[a])
    end
    for p in 1:5, q in 1:5, r in 1:5, s in 1:5
        v = data.V[active_morbs[p], active_morbs[q], active_morbs[r], active_morbs[s]]
        abs(v) < 1e-12 && continue
        H_wedge .+= 0.25 * v .* (cd[p] * cd[q] * c[s] * c[r])
    end
    H_wedge = 0.5 .* (H_wedge .+ H_wedge')

    parity_comm_err = norm(H_wedge * Gamma - Gamma * H_wedge)

    # Diagonalize 16_+ and 16_- spinor Weyl sectors separately in < 1 ms
    t0 = time()
    F_G = eigen(Symmetric(Gamma))
    idx_plus  = findall(v -> v > 0.0, F_G.values)
    idx_minus = findall(v -> v < 0.0, F_G.values)
    @assert length(idx_plus) == 16 && length(idx_minus) == 16
    U_plus  = F_G.vectors[:, idx_plus]
    U_minus = F_G.vectors[:, idx_minus]

    H_16p = Symmetric(U_plus' * H_wedge * U_plus)
    H_16m = Symmetric(U_minus' * H_wedge * U_minus)
    E_16p = eigvals(H_16p)
    E_16m = eigvals(H_16m)
    E_full = sort(eigvals(Symmetric(H_wedge)))
    dt_ms = (time() - t0) * 1e3

    E_split_err = maximum(abs.(sort(vcat(E_16p, E_16m)) .- E_full))

    # Compare 4-particle (even, 16_+) ground state against lowest HF occupation state (n=4)
    # 5 modes -> lowest 4-particle product energy among 5 states of occupation 4
    hf_4p_energies = Float64[]
    N_op = sum(cd[a] * c[a] for a in 1:5)
    for drop in 1:5
        occ = [a for a in 1:5 if a != drop]
        e_hf = sum(data.spe[active_morbs[a]] for a in occ)
        for p in occ, q in occ
            p < q || continue
            e_hf += data.V[active_morbs[p], active_morbs[q], active_morbs[p], active_morbs[q]]
        end
        push!(hf_4p_energies, e_hf)
    end
    E_hf_best_4p = minimum(hf_4p_energies)

    # Extract 4-particle ground energy in H_wedge restricted to A_wedge = 4 inside 16_+
    P_4p = zeros(Float64, 32, 32)
    # Check particle numbers of each eigenstate in 16_+
    V_16p = U_plus * eigen(H_16p).vectors
    E_exact_4p = Inf
    for k in 1:16
        ψ = V_16p[:, k]
        n_exp = real(dot(ψ, N_op * ψ))
        if abs(n_exp - 4.0) < 1e-6
            E_exact_4p = min(E_exact_4p, E_16p[k])
        end
    end

    @printf("  CAR verification max err       : %.3e\n", car_err)
    @printf("  ||[H_wedge, Γ]||_F             : %.3e (exact parity superselection)\n", parity_comm_err)
    @printf("  16₊ ⊕ 16₋ spectral match err   : %.3e (diag time = %.2f ms)\n", E_split_err, dt_ms)
    @printf("  Lowest 16₊ (even) energy       : %10.5f MeV\n", E_16p[1])
    @printf("  Lowest 16₋ (odd) energy        : %10.5f MeV\n", E_16m[1])
    @printf("  Best 4-particle HF product E   : %10.5f MeV\n", E_hf_best_4p)
    @printf("  Exact 4-particle wedge E (16₊) : %10.5f MeV (ΔE_corr = %.5f MeV)\n",
            E_exact_4p, E_exact_4p - E_hf_best_4p)

    @assert car_err < 1e-13
    @assert parity_comm_err < 1e-12
    @assert E_split_err < 1e-12
    @assert E_exact_4p <= E_hf_best_4p + 1e-12
end

if abspath(PROGRAM_FILE) == @__FILE__
    X, Y, Gamma, P_even, P_odd = test1_cl55_split_clifford()
    test2_dirac_krein_inseparability()
    test3_live_ge64_pin55_active_wedge(X, Y, Gamma, P_even, P_odd)
    println("\nALL_CL55_WEDGE_AND_CHIRAL_TESTS_PASSED")
end
