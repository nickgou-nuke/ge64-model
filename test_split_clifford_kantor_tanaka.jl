#!/usr/bin/env julia
"""
Split-Krein Clifford Cl(5, 5), Pin(5,5)/Spin(5,5) Fock Parity, & Kantor–Tanaka
5-Grading Verification Suite.

Cross-checks every theorem proved in
`InfoGeometry/OperatorAlgebra/SplitCliffordPinParity.lean` on:
  1. Exact 5-mode (32-dim) Jordan-Wigner fermionic Fock space Lambda*(R^5) = 16_+ + 16_-:
     split quadratures x_i = c_i + c_i^dag, y_i = c_i - c_i^dag -> Cl(5, 5),
     Spin(5, 5) vs Pin^-(5, 5) total parity Gamma, and geodesic conjugation idempotency.
  2. Real 64Ge / 40Ca (N=60) 3-part Peirce partition {0f7/2, fp, 0g9/2} mean-field
     Hamiltonian: exact Kantor-Tanaka quintic identity
       ||(ad_{H5})^5(X) - 5 (ad_{H5})^3(X) + 4 ad_{H5}(X)||_F < 1e-13.
"""

using Dates
using LinearAlgebra
using Printf
using Random
using Serialization

include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

function build_jordan_wigner_modes(Nmodes::Int)
    Z2 = [1.0 0.0; 0.0 -1.0]
    I2 = [1.0 0.0; 0.0 1.0]
    c_op = [0.0 1.0; 0.0 0.0]     # |0><1|
    cd_op = [0.0 0.0; 1.0 0.0]    # |1><0|

    cs = Matrix{Float64}[]
    cds = Matrix{Float64}[]
    for k in 1:Nmodes
        mats_c = [i < k ? Z2 : (i == k ? c_op : I2) for i in 1:Nmodes]
        mats_cd = [i < k ? Z2 : (i == k ? cd_op : I2) for i in 1:Nmodes]
        push!(cs, reduce(kron, mats_c))
        push!(cds, reduce(kron, mats_cd))
    end
    return cs, cds
end

function ad_action(H::AbstractMatrix, X::AbstractMatrix)
    return H * X - X * H
end

function main()
    Random.seed!(42)
    out_path = "/home/goutev/ge64-model/runs/split_clifford_kantor_tanaka_test.txt"
    mkpath(dirname(out_path))
    buf = IOBuffer()
    function both(s::AbstractString)
        print(stdout, s)
        print(buf, s)
    end

    both(@sprintf("=== Split Clifford Cl(5,5) / Pin(5,5) & Kantor-Tanaka Verification (%s) ===\n\n",
                  Dates.format(now(), "yyyy-mm-dd HH:MM:SS")))

    Nmodes = 5
    D = 2^Nmodes
    ID = Matrix{Float64}(I, D, D)
    cs, cds = build_jordan_wigner_modes(Nmodes)

    xs = [cs[i] + cds[i] for i in 1:Nmodes]
    ys = [cs[i] - cds[i] for i in 1:Nmodes]
    gammas = [xs[i] * ys[i] for i in 1:Nmodes]
    Gamma = reduce(*, gammas)

    max_xx_err = 0.0
    max_yy_err = 0.0
    max_xy_err = 0.0
    max_car_err = 0.0
    for i in 1:Nmodes
        max_car_err = max(max_car_err, norm(cs[i]^2), norm(cds[i]^2), norm(cs[i]*cds[i] + cds[i]*cs[i] - ID))
        max_xx_err = max(max_xx_err, norm(xs[i]*xs[i] - ID))
        max_yy_err = max(max_yy_err, norm(ys[i]*ys[i] + ID))
        for j in 1:Nmodes
            max_xy_err = max(max_xy_err, norm(xs[i]*ys[j] + ys[j]*xs[i]))
            if i != j
                max_xx_err = max(max_xx_err, norm(xs[i]*xs[j] + xs[j]*xs[i]))
                max_yy_err = max(max_yy_err, norm(ys[i]*ys[j] + ys[j]*ys[i]))
            end
        end
    end

    dim_16p = count(v -> v > 0.5, eigvals(Symmetric(Gamma)))
    dim_16m = count(v -> v < -0.5, eigvals(Symmetric(Gamma)))
    gamma_sq_err = norm(Gamma^2 - ID)
    pin_odd_err = maximum(norm(Gamma * xs[i] + xs[i] * Gamma) for i in 1:Nmodes)

    # Even Spin(5,5) geodesic element U_spin = exp(0.37 * x1 * x2 + 0.21 * y3 * y5)
    Omega_spin = 0.37 .* (xs[1] * xs[2]) .+ 0.21 .* (ys[3] * ys[5])
    U_spin = exp(Omega_spin)
    spin_comm_err = norm(Gamma * U_spin - U_spin * Gamma)

    # Projector idempotency under geodesic conjugation vs linear mixing
    P_vac = reduce(*, [cs[i] * cds[i] for i in 1:Nmodes])  # |00000><00000| in even 16_+ sector
    R_geo = U_spin * P_vac * inv(U_spin)
    geo_idem_err = norm(R_geo^2 - R_geo)
    geo_par_err = norm(Gamma * R_geo - R_geo * Gamma)
    R_lin = 0.6 .* P_vac .+ 0.4 .* R_geo
    lin_idem_err = norm(R_lin^2 - R_lin)

    @assert max_car_err < 1e-13
    @assert max_xx_err < 1e-13 && max_yy_err < 1e-13 && max_xy_err < 1e-13
    @assert dim_16p == 16 && dim_16m == 16 && gamma_sq_err < 1e-13 && pin_odd_err < 1e-13
    @assert spin_comm_err < 1e-13 && geo_idem_err < 1e-13 && geo_par_err < 1e-13 && lin_idem_err > 1e-3

    both("1. N=5 Fock Space Lambda*(R^5) = 16_+ + 16_- & Cl(5,5) / Pin(5,5):\n")
    both(@sprintf("   max CAR err          = %.3e\n", max_car_err))
    both(@sprintf("   Cl(5,5) x^2=+I err   = %.3e, y^2=-I err = %.3e, {x,y}=0 err = %.3e\n",
                  max_xx_err, max_yy_err, max_xy_err))
    both(@sprintf("   Weyl split dim       = %d_+ + %d_- (Gamma^2-I = %.3e)\n", dim_16p, dim_16m, gamma_sq_err))
    both(@sprintf("   Pin^-(5,5) {Gamma,x} = %.3e | Spin(5,5) [Gamma,U] = %.3e\n", pin_odd_err, spin_comm_err))
    both(@sprintf("   Geodesic R^2-R err   = %.3e ([Gamma,R]=%.3e) vs linear mix R^2-R = %.5f\n\n",
                  geo_idem_err, geo_par_err, lin_idem_err))

    # 2. Kantor-Tanaka quintic identity on 64Ge/40Ca (N=60) 3-part Peirce partition
    data40 = load_snt_mscheme("/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"; A_target=64)
    PS = build_nuclear_peirce_system(data40, build_Jx_matrix(data40))
    H5 = PS.P_g92 - PS.P_f72

    N60 = length(data40.morbs)
    rho40 = deserialize("/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls")
    V_hf_mat = reshape(permutedims(data40.V, (1, 3, 4, 2)), N60 * N60, N60 * N60)
    H_mf = Matrix{Float64}(Diagonal(data40.spe)) .+ reshape(V_hf_mat * vec(rho40), N60, N60)
    H_mf = 0.5 .* (H_mf .+ transpose(H_mf))

    X_rand = randn(N60, N60)
    for (lbl, op) in [("64Ge/40Ca H_MF", H_mf), ("64Ge/40Ca rho_HF", rho40), ("Random 60x60", X_rand)]
        d1 = ad_action(H5, op)
        d2 = ad_action(H5, d1)
        d3 = ad_action(H5, d2)
        d4 = ad_action(H5, d3)
        d5 = ad_action(H5, d4)
        q_err = norm(d5 .- 5.0 .* d3 .+ 4.0 .* d1) / max(1.0, norm(op))
        @assert q_err < 1e-13 "Kantor-Tanaka quintic failed on $lbl: $q_err"
        both(@sprintf("2. Kantor-Tanaka quintic [%-18s]: rel ||ad^5 - 5 ad^3 + 4 ad||_F = %.3e\n", lbl, q_err))
    end

    both("\nALL SPLIT-CLIFFORD & KANTOR-TANAKA SELF-TESTS PASSED.\n")
    write(out_path, String(take!(buf)))
    println("Saved report to ", out_path)
end

main()
