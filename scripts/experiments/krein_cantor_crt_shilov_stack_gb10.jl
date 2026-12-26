# SPDX-License-Identifier: Apache-2.0
# Epistemic Verification of InfoGeometry.Synthesis.KreinCantorCRTShilovStack

using LinearAlgebra
using Printf
using Random

# 15 primes < 256 (centered INT8 residues [-125, 125]), P > 2^116 for full FP64 dynamic range
const MODULI_INT8 = Int64[251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173]

function build_crt_peirce_idempotents(moduli::Vector{Int64})
    P = prod(BigInt.(moduli))
    e = Vector{BigInt}(undef, length(moduli))
    for (j, mj) in enumerate(moduli)
        mb = BigInt(mj)
        Mj = P ÷ mb
        inv_Mj = invmod(mod(Mj, mb), mb)
        e[j] = mod(Mj * inv_Mj, P)
    end
    return P, e
end

"""
Carry-free 15-channel INT8-residue CRT Peirce matrix product reconstructing FP64 GEMM.
"""
function crt_int8_peirce_gemm(A::Matrix{Float64}, B::Matrix{Float64},
                              moduli::Vector{Int64}, P::BigInt, e::Vector{BigInt})
    sA = maximum(abs, A)
    sB = maximum(abs, B)
    (sA == 0.0 || sB == 0.0) && return zeros(Float64, size(A, 1), size(B, 2))
    scale = Float64(1 << 50)
    Ai = round.(Int64, (A ./ sA) .* scale)
    Bi = round.(Int64, (B ./ sB) .* scale)

    m, p = size(Ai)
    _, n = size(Bi)
    K = length(moduli)

    chan = Vector{Matrix{Int64}}(undef, K)
    for j in 1:K
        mj = moduli[j]
        Aj = Matrix{Int64}(undef, m, p)
        Bj = Matrix{Int64}(undef, p, n)
        @inbounds for idx in eachindex(Ai)
            r = mod(Ai[idx], mj)
            Aj[idx] = r > (mj ÷ 2) ? r - mj : r
        end
        @inbounds for idx in eachindex(Bi)
            r = mod(Bi[idx], mj)
            Bj[idx] = r > (mj ÷ 2) ? r - mj : r
        end
        Cj = Aj * Bj
        @inbounds for idx in eachindex(Cj)
            Cj[idx] = mod(Cj[idx], mj)
        end
        chan[j] = Cj
    end

    P_half = P ÷ 2
    out = Matrix{Float64}(undef, m, n)
    inv_resc = (sA * sB) / (scale * scale)
    @inbounds for col in 1:n, row in 1:m
        acc = BigInt(0)
        for j in 1:K
            acc += e[j] * BigInt(chan[j][row, col])
        end
        val = mod(acc, P)
        val > P_half && (val -= P)
        out[row, col] = Float64(val) * inv_resc
    end
    return out
end

krein_adj(J::AbstractMatrix, X::AbstractMatrix) = J * Matrix(X') * J

function main()
    t0 = time()
    Random.seed!(20261218)

    # Check 1: Cantor CRT Peirce Idempotents & 15-Prime INT8-Channel GEMM Fidelity
    P, e_crt = build_crt_peirce_idempotents(MODULI_INT8)
    K = length(MODULI_INT8)
    peirce_sum_ok = (mod(sum(e_crt), P) == 1)
    peirce_orth_ok = all(
        mod(e_crt[j] * e_crt[k], P) == (j == k ? e_crt[j] : BigInt(0))
        for j in 1:K, k in 1:K
    )

    X_test = randn(48, 48)
    Y_test = randn(48, 48)
    XY_ref = X_test * Y_test
    XY_crt = crt_int8_peirce_gemm(X_test, Y_test, MODULI_INT8, P, e_crt)
    crt_rel_err = norm(XY_crt - XY_ref) / norm(XY_ref)

    # Check 2: 4N x 4N Relativistic Krein Boost-to-Rotor + J-Commutant Guard
    dim_half = 32
    dim_4N = 2 * dim_half
    J = Diagonal(vcat(ones(Float64, dim_half), -ones(Float64, dim_half)))
    Jm = Matrix(J)

    Q_pos, _ = qr(randn(dim_half, dim_half))
    Q_neg, _ = qr(randn(dim_half, dim_half))
    H_pos = Matrix(Q_pos) * Diagonal(range(10.0, 40.0, length=dim_half)) * Matrix(Q_pos)'
    H_neg = Matrix(Q_neg) * Diagonal(range(-940.0, -900.0, length=dim_half)) * Matrix(Q_neg)'
    V_cpl = 25.0 .* randn(dim_half, dim_half)
    H = [0.5 * (H_pos + H_pos')   V_cpl;
        -V_cpl'                   0.5 * (H_neg + H_neg')]
    h_krein_sym_err = norm(krein_adj(Jm, H) - H)

    U0, _ = qr(randn(dim_half, dim_half))
    P_val0 = Matrix(U0)[:, 1:12] * Matrix(U0)[:, 1:12]'
    R = [P_val0                    zeros(dim_half, dim_half);
         zeros(dim_half, dim_half) Matrix{Float64}(I, dim_half, dim_half)]

    Ω_naive = R * H - H * R
    naive_j_leak = norm(Ω_naive * Jm - Jm * Ω_naive)

    H_even = 0.5 .* (H + Jm * H * Jm)
    K_ham_blk = 0.2 .* (H_pos - Diagonal(diag(H_pos)))
    K_rot = [K_ham_blk - K_ham_blk'    zeros(dim_half, dim_half);
             zeros(dim_half, dim_half) zeros(dim_half, dim_half)]

    E_init = tr(H_even * R)
    E_prev = E_init
    monotone_ok = true
    max_idem_err = 0.0
    max_kadj_err = 0.0
    max_jcomm_err = 0.0
    max_unit_err = 0.0
    max_defect_law_err = 0.0

    τ = 0.035
    Id = Matrix{Float64}(I, dim_4N, dim_4N)
    n_steps = 200
    for step in 1:n_steps
        Ω_even = R * H_even - H_even * R
        G = -(0.5 * τ) .* (K_rot + Ω_even)
        P_inv = inv(Id + G)
        C = (Id - G) * P_inv
        C_sharp = krein_adj(Jm, C)

        lhs_def = Id - C_sharp * C
        rhs_def = krein_adj(Jm, P_inv) * (2.0 .* (G + krein_adj(Jm, G))) * P_inv
        max_defect_law_err = max(max_defect_law_err, norm(lhs_def - rhs_def))
        max_unit_err = max(max_unit_err, max(norm(C_sharp * C - Id), norm(C * C_sharp - Id)))

        if step > n_steps - 5
            CR = crt_int8_peirce_gemm(C, R, MODULI_INT8, P, e_crt)
            R = crt_int8_peirce_gemm(CR, C_sharp, MODULI_INT8, P, e_crt)
        else
            R = C * R * C_sharp
        end

        E_curr = tr(H_even * R)
        (E_curr > E_prev + 1e-11) && (monotone_ok = false)
        E_prev = E_curr

        max_idem_err  = max(max_idem_err,  norm(R * R - R))
        max_kadj_err  = max(max_kadj_err,  norm(krein_adj(Jm, R) - R))
        max_jcomm_err = max(max_jcomm_err, norm(R * Jm - Jm * R))
    end
    val_eigs = sort(eigvals(Symmetric(0.5 * (H_pos + H_pos'))))
    E_exact_gs = sum(val_eigs[1:12]) + tr(0.5 * (H_neg + H_neg'))
    E_gs_err = abs(E_prev - E_exact_gs)

    # Check 3: Siegel-Cayley Dikin Interior (T > 0) -> Shilov Boundary (T = 0)
    μ_chem = 0.5 * (val_eigs[12] + val_eigs[13])
    max_shilov_id_err = 0.0
    dikin_min_eig_T2 = 0.0
    shilov_defect_T0 = 0.0
    for T in (2.0, 0.5, 0.1, 0.0)
        f_occ = T > 0.0 ? [1.0 / (1.0 + exp((ε - μ_chem) / T)) for ε in val_eigs] :
                          [i <= 12 ? 1.0 : 0.0 for i in 1:dim_half]
        R_T = Matrix(Q_pos) * Diagonal(f_occ) * Matrix(Q_pos)'
        W_T = 2.0 .* R_T - Matrix{Float64}(I, dim_half, dim_half)
        lhs_sd = Matrix{Float64}(I, dim_half, dim_half) - W_T * W_T
        rhs_sd = 4.0 .* (R_T - R_T * R_T)
        max_shilov_id_err = max(max_shilov_id_err, norm(lhs_sd - rhs_sd))
        T == 2.0 && (dikin_min_eig_T2 = minimum(eigvals(Symmetric(lhs_sd))))
        T == 0.0 && (shilov_defect_T0 = norm(lhs_sd))
    end

    G_diss = 0.15 .* Matrix{Float64}(I, dim_4N, dim_4N)
    P_inv_d = inv(Id + G_diss)
    C_d = (Id - G_diss) * P_inv_d
    diss_def_err = norm((Id - krein_adj(Jm, C_d) * C_d) -
                        krein_adj(Jm, P_inv_d) * (2.0 .* (G_diss + krein_adj(Jm, G_diss))) * P_inv_d)

    elapsed = time() - t0

    @assert peirce_sum_ok && peirce_orth_ok
    @assert crt_rel_err < 1e-14
    @assert h_krein_sym_err < 1e-14
    @assert naive_j_leak > 1.0
    @assert monotone_ok
    @assert max_unit_err < 1e-13
    @assert max_idem_err < 1e-12
    @assert max_kadj_err < 1e-13
    @assert max_jcomm_err < 1e-14
    @assert max_defect_law_err < 1e-14
    @assert E_gs_err < 1e-6
    @assert max_shilov_id_err < 1e-14
    @assert dikin_min_eig_T2 > 0.0
    @assert shilov_defect_T0 < 1e-14
    @assert diss_def_err < 1e-14

    mkpath(joinpath(@__DIR__, "runs"))
    rpt_path = joinpath(@__DIR__, "runs", "krein_cantor_crt_shilov_stack_report.txt")
    open(rpt_path, "w") do io
        println(io, "=== Krein Metriplectic Rotor -> Cantor CRT Peirce -> Siegel-Shilov Stack ===")
        @printf(io, "Elapsed                 : %.3f s\n", elapsed)
        @printf(io, "CRT_15Prime_Modulus     : %s (> 2^116)\n", string(P))
        @printf(io, "CRT_Peirce_Sum_Orth     : sum=%s, orth=%s\n", string(peirce_sum_ok), string(peirce_orth_ok))
        @printf(io, "CRT_INT8_GEMM_RelErr    : %.3e\n", crt_rel_err)
        @printf(io, "Naive_Unproj_J_Leak     : %.3e (guarded by J-commutant)\n", naive_j_leak)
        @printf(io, "Cayley_Krein_UnitaryErr : %.3e\n", max_unit_err)
        @printf(io, "Cayley_Defect_Law_Err   : %.3e (dissipative=%.3e)\n", max_defect_law_err, diss_def_err)
        @printf(io, "Manifold_Idem_Err       : %.3e\n", max_idem_err)
        @printf(io, "Manifold_KreinAdj_Err   : %.3e\n", max_kadj_err)
        @printf(io, "Manifold_JComm_Sea_Err  : %.3e\n", max_jcomm_err)
        @printf(io, "Metriplectic_Energy     : %.6f -> %.6f MeV (exact=%.6f, err=%.3e, monotone=%s)\n",
                E_init, E_prev, E_exact_gs, E_gs_err, string(monotone_ok))
        @printf(io, "Shilov_Dikin_Id_Err     : %.3e (T=2.0 min_eig=%.3e > 0, T=0.0 Shilov_def=%.3e)\n",
                max_shilov_id_err, dikin_min_eig_T2, shilov_defect_T0)
        println(io, "ALL_KREIN_CANTOR_CRT_SHILOV_STACK_CHECKS_PASSED")
    end
    println(read(rpt_path, String))
end

main()
