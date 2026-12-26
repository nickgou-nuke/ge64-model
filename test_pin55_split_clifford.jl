#!/usr/bin/env julia
"""
Exact Finite-Matrix Verification of the Cl(5,5) / Pin(5,5) / 16_+ + 16_- /
Para-Kahler / Kantor-Tanaka 5-Grading Algebraic Spine (N = 5 Fermionic Modes,
32x32 Jordan-Wigner Fock Representation on Lambda^*(R^5)).

Mirrors the Lean 4.36.0 owners in info-geometry-lean-v4.36.0:
  - Cl55OperatorFiveGradeClosure.lean
  - SplitClifford55ExteriorSpinor.lean
  - Cl55SpinGroupChiralSectorBridge.lean
  - Cl55RealSplitPinReflectionBridge.lean
  - Pin55OrthogonalCover.lean
  - Cl55SuperTKKKreinRepresentation.lean
"""

using LinearAlgebra
using Printf

function build_jw_modes(N::Int=5)
    I2 = [1.0 0.0; 0.0 1.0]
    Z2 = [1.0 0.0; 0.0 -1.0]
    c_op  = [0.0 1.0; 0.0 0.0]   # annihilates |1> -> |0>
    cd_op = [0.0 0.0; 1.0 0.0]   # creates |0> -> |1>

    c_list  = Vector{Matrix{Float64}}(undef, N)
    cd_list = Vector{Matrix{Float64}}(undef, N)
    for i in 1:N
        ops_c  = [k < i ? Z2 : (k == i ? c_op  : I2) for k in 1:N]
        ops_cd = [k < i ? Z2 : (k == i ? cd_op : I2) for k in 1:N]
        c_list[i]  = reduce(kron, ops_c)
        cd_list[i] = reduce(kron, ops_cd)
    end
    return c_list, cd_list
end

function main()
    N = 5
    dim = 1 << N # 32
    I32 = Matrix{Float64}(I, dim, dim)
    c, cd = build_jw_modes(N)

    # 1. Real split-signature quadratures x_i^2 = +1/2, y_i^2 = -1/2 -> Cl(5,5)
    inv_sqrt2 = 1.0 / sqrt(2.0)
    x = [inv_sqrt2 .* (c[i] .+ cd[i]) for i in 1:N]
    y = [inv_sqrt2 .* (c[i] .- cd[i]) for i in 1:N]

    err_xx = 0.0
    err_yy = 0.0
    err_xy = 0.0
    for i in 1:N, j in 1:N
        dij = (i == j ? 1.0 : 0.0) .* I32
        err_xx = max(err_xx, norm(x[i] * x[j] .+ x[j] * x[i] .- dij))
        err_yy = max(err_yy, norm(y[i] * y[j] .+ y[j] * y[i] .+ dij))
        err_xy = max(err_xy, norm(x[i] * y[j] .+ y[j] * x[i]))
    end
    @assert err_xx < 1e-14 && err_yy < 1e-14 && err_xy < 1e-14

    # 2. Majorana-Weyl parity operator Pi -> 16_+ (+) 16_- split
    Pi_num  = prod(I32 .- 2.0 .* (cd[i] * c[i]) for i in 1:N)
    Pi_quad = prod(-2.0 .* (x[i] * y[i]) for i in 1:N)
    err_pi_match = norm(Pi_num .- Pi_quad)
    err_pi_sq    = norm(Pi_num * Pi_num .- I32)
    P_plus  = 0.5 .* (I32 .+ Pi_num)
    P_minus = 0.5 .* (I32 .- Pi_num)
    dim_plus  = round(Int, tr(P_plus))
    dim_minus = round(Int, tr(P_minus))
    @assert err_pi_match < 1e-14 && err_pi_sq < 1e-14
    @assert dim_plus == 16 && dim_minus == 16

    # 3. 45 quadratic so(5,5) Spin(5,5) generators vs. 10 odd Pin^-(5,5) reflections
    gens = Matrix{Float64}[]
    for i in 1:N, j in (i + 1):N
        push!(gens, 0.5 .* (x[i] * x[j] .- x[j] * x[i]))
        push!(gens, 0.5 .* (y[i] * y[j] .- y[j] * y[i]))
    end
    for i in 1:N, j in 1:N
        push!(gens, x[i] * y[j])
    end
    @assert length(gens) == 45
    gen_mat = hcat([vec(G) for G in gens]...)
    so55_rank = rank(gen_mat; atol=1e-12)
    err_spin_comm = maximum(norm(G * Pi_num .- Pi_num * G) for G in gens)
    err_pin_anti  = max(
        maximum(norm(v * Pi_num .+ Pi_num * v) for v in x),
        maximum(norm(v * Pi_num .+ Pi_num * v) for v in y),
    )
    @assert so55_rank == 45 && err_spin_comm < 1e-14 && err_pin_anti < 1e-14

    # 4. Para-Kahler O(5,5)/GL(5,R) isotropic subspaces L_+, L_-
    I5 = Matrix{Float64}(I, N, N)
    Z5 = zeros(Float64, N, N)
    eta = [I5 Z5; Z5 -I5]
    J_para = [Z5 -I5; -I5 Z5] # sends c^dag = (x-y)/sqrt(2) -> +c^dag, c = (x+y)/sqrt(2) -> -c
    err_j_sq   = norm(J_para * J_para .- Matrix{Float64}(I, 2N, 2N))
    err_j_anti = norm(transpose(J_para) * eta * J_para .+ eta)
    L_plus  = inv_sqrt2 .* [I5; -I5] # ker(J_para - I) = creation modes
    L_minus = inv_sqrt2 .* [I5;  I5] # ker(J_para + I) = annihilation modes
    err_iso_p = norm(transpose(L_plus) * eta * L_plus)
    err_iso_m = norm(transpose(L_minus) * eta * L_minus)
    err_pair  = norm(transpose(L_plus) * eta * L_minus .- I5)
    @assert err_j_sq < 1e-14 && err_j_anti < 1e-14
    @assert err_iso_p < 1e-15 && err_iso_m < 1e-15 && err_pair < 1e-14

    # 5. Kantor-Tanaka 5-grading quintic identity ad_{H_5}^5 - 5 ad_{H_5}^3 + 4 ad_{H_5} = 0
    #    3-part Fock-number Peirce partition: low (n <= 1), mid (n in {2,3}), high (n >= 4)
    N_num = sum(cd[i] * c[i] for i in 1:N)
    diag_n = round.(Int, diag(N_num))
    P_low  = Diagonal(Float64[n <= 1 ? 1.0 : 0.0 for n in diag_n]) |> Matrix
    P_mid  = Diagonal(Float64[(2 <= n <= 3) ? 1.0 : 0.0 for n in diag_n]) |> Matrix
    P_high = Diagonal(Float64[n >= 4 ? 1.0 : 0.0 for n in diag_n]) |> Matrix
    @assert norm(P_low + P_mid + P_high - I32) < 1e-14
    H5 = P_high .- P_low
    ad(X) = H5 * X .- X * H5
    X_test = reshape([sin(0.37 * k) + 0.41 * cos(0.73 * k) for k in 1:(dim * dim)], dim, dim)
    ad1 = ad(X_test)
    ad3 = ad(ad(ad1))
    ad5 = ad(ad(ad3))
    err_kt5 = norm(ad5 .- 5.0 .* ad3 .+ 4.0 .* ad1)
    @assert err_kt5 < 1e-13

    println("=================================================================================================")
    println("  Cl(5,5) / Pin(5,5) / 16_+ (+) 16_- / PARA-KAHLER / KANTOR-TANAKA 5-GRADING VERIFICATION (N=5)")
    println("=================================================================================================")
    @printf("  1. Split Cl(5,5) errors      : max||{{x,x}}-d||=%.2e, max||{{y,y}}+d||=%.2e, max||{{x,y}}||=%.2e\n",
            err_xx, err_yy, err_xy)
    @printf("  2. Majorana-Weyl 16_+ (+) 16_-: ||Pi_num - Pi_quad||=%.2e, ||Pi^2-I||=%.2e, Tr(P+,P-)=(%d,%d)\n",
            err_pi_match, err_pi_sq, dim_plus, dim_minus)
    @printf("  3. Spin(5,5) vs Pin^-(5,5)   : dim so(5,5)=%d, max||[so,Pi]||=%.2e, max||{{Pin^-,Pi}}||=%.2e\n",
            so55_rank, err_spin_comm, err_pin_anti)
    @printf("  4. Para-Kahler O(5,5)/GL(5)  : ||J^2-I||=%.2e, ||J'etaJ+eta||=%.2e, iso=(%.2e,%.2e), pair=%.2e\n",
            err_j_sq, err_j_anti, err_iso_p, err_iso_m, err_pair)
    @printf("  5. Kantor-Tanaka quintic id. : ||ad^5 - 5 ad^3 + 4 ad||(X) = %.2e (peirce dims %d/%d/%d)\n",
            err_kt5, round(Int, tr(P_low)), round(Int, tr(P_mid)), round(Int, tr(P_high)))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
