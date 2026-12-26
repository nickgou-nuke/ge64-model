#!/usr/bin/env julia
"""
Construction 3 Verification Suite:
O_2 Isometries & Shifts (Phi, Psi), Inductive CAR Tower up to M_32,
LightconeCAR5 & Cl(5,5) Realization, UHF Tower Compatibility,
Bott Mod-8 Cl(5,5) ~= Cl(4,4) otimes_hat Cl(1,1), Sym^2(16_+) = 10_v + 126_{5+},
Hurwitz-Bott 8+2=10, and GPU Ozaki2CRT Clifford / Spinor-Bilinear Checks.

Matches Lean 4.36.0 module:
  InfoGeometry.Canonical.CuntzO2SplitClifford55CARTower
Uses Ozaki2CRT (libozaki2_crt.so) on GPU alongside exact CPU checks.
"""

using LinearAlgebra
BLAS.set_num_threads(2)

using CUDA
CUDA.allowscalar(false)

using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const REPORT_PATH = joinpath(@__DIR__, "runs", "cuntz_o2_clifford55_car_tower_report.txt")

const I2 = [1.0 0.0; 0.0 1.0]
const Z2 = [1.0 0.0; 0.0 -1.0]
const E01 = [0.0 1.0; 0.0 0.0] # |0><1|
const E10 = [0.0 0.0; 1.0 0.0] # |1><0|
const KET0 = [1.0; 0.0;;]
const KET1 = [0.0; 1.0;;]

# ---------------------------------------------------------------------------
# O_2 Stage-n Isometries, Shifts Phi / Psi, and UHF Embeddings
# ---------------------------------------------------------------------------

function stage_isometries(n::Int)
    In = Matrix{Float64}(I, 1 << n, 1 << n)
    S0 = kron(KET0, In)
    S1 = kron(KET1, In)
    return S0, S1
end

function phi_shift(S0::Matrix{Float64}, S1::Matrix{Float64}, X::Matrix{Float64})
    return S0 * X * transpose(S0) + S1 * X * transpose(S1)
end

function psi_shift(S0::Matrix{Float64}, S1::Matrix{Float64}, X::Matrix{Float64})
    return S0 * X * transpose(S0) - S1 * X * transpose(S1)
end

function uhf_embed_to_stage(X::Matrix{Float64}, target_n::Int)
    cur_dim = size(X, 1)
    cur_n = round(Int, log2(cur_dim))
    @assert (1 << cur_n) == cur_dim && cur_n <= target_n
    cur_n == target_n && return copy(X)
    rem_dim = 1 << (target_n - cur_n)
    return kron(X, Matrix{Float64}(I, rem_dim, rem_dim))
end

function build_cuntz_car_tower(N::Int=5)
    S0_0, S1_0 = stage_isometries(0)
    e0_p = S0_0 * transpose(S1_0) # |0><1| in M_2
    e0_m = transpose(e0_p) |> Matrix

    ep_stage = Vector{Matrix{Float64}}(undef, N)
    em_stage = Vector{Matrix{Float64}}(undef, N)
    ep_stage[1] = e0_p
    em_stage[1] = e0_m
    for k in 2:N
        S0_km1, S1_km1 = stage_isometries(k - 1)
        ep_stage[k] = psi_shift(S0_km1, S1_km1, ep_stage[k - 1])
        em_stage[k] = psi_shift(S0_km1, S1_km1, em_stage[k - 1])
    end

    ep_N = [uhf_embed_to_stage(ep_stage[k], N) for k in 1:N]
    em_N = [uhf_embed_to_stage(em_stage[k], N) for k in 1:N]
    return ep_N, em_N, ep_stage, em_stage
end

function algebra_closure_rank(gens::Vector{Matrix{Float64}})
    dim = size(gens[1], 1)
    n_gens = length(gens)
    # Enumerate all square-free products sum of subsets of generators
    # (for n_gens <= 10, 2^10 = 1024 basis elements!)
    prods = Vector{Vector{Float64}}(undef, 1 << n_gens)
    Id = Matrix{Float64}(I, dim, dim)
    for mask in 0:((1 << n_gens) - 1)
        M = copy(Id)
        for bit in 0:(n_gens - 1)
            if ((mask >> bit) & 1) == 1
                M = M * gens[bit + 1]
            end
        end
        prods[mask + 1] = vec(M)
    end
    mat = hcat(prods...)
    return rank(mat; atol=1e-10)
end

function run_tests()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Construction 3: Cuntz O_2, Split Clifford Cl(5,5) CAR Tower & Bott Mod-8 Suite ===")
    @assert CUDA.functional() "CUDA must be functional on host"
    logline("CUDA device: $(CUDA.name(CUDA.device()))")

    # -----------------------------------------------------------------------
    # 1. Finite-Stage O_2 Isometries & Shifts Phi, Psi up to Stage n=5 (M_32)
    # -----------------------------------------------------------------------
    logline("\n--- 1. Finite-Stage O_2 Isometries S_0, S_1 & Shifts Phi, Psi (n=0..4 -> M_32) ---")
    rng = MersenneTwister(202603)
    max_iso_err = 0.0
    max_psi_phi_err = 0.0
    for n in 0:4
        S0, S1 = stage_isometries(n)
        dim_n = 1 << n
        dim_np1 = 1 << (n + 1)
        In = Matrix{Float64}(I, dim_n, dim_n)
        Inp1 = Matrix{Float64}(I, dim_np1, dim_np1)

        max_iso_err = max(
            max_iso_err,
            norm(transpose(S0) * S0 - In),
            norm(transpose(S1) * S1 - In),
            norm(transpose(S0) * S1),
            norm(S0 * transpose(S0) + S1 * transpose(S1) - Inp1),
        )

        X = randn(rng, dim_n, dim_n)
        Y = randn(rng, dim_n, dim_n)
        lhs = psi_shift(S0, S1, X) * psi_shift(S0, S1, Y)
        rhs = phi_shift(S0, S1, X * Y)
        max_psi_phi_err = max(max_psi_phi_err, norm(lhs - rhs))
    end
    @assert max_iso_err == 0.0 && max_psi_phi_err < 1e-13

    # Truncated binary Fock word-pair matrix units S_u S_v^* inside M_32
    # Check equal-length multiplication and refinement S_u S_v^* = S_{u0} S_{v0}^* + S_{u1} S_{v1}^*
    function word_unit_32(u::Int, v::Int, len::Int)
        d = 1 << len
        Euv = zeros(Float64, d, d)
        Euv[u + 1, v + 1] = 1.0
        return uhf_embed_to_stage(Euv, 5)
    end
    max_wp_err = 0.0
    for len in 1:4, u in 0:((1 << len) - 1), v in 0:((1 << len) - 1)
        P_uv = word_unit_32(u, v, len)
        P_ref = word_unit_32(2 * u, 2 * v, len + 1) + word_unit_32(2 * u + 1, 2 * v + 1, len + 1)
        max_wp_err = max(max_wp_err, norm(P_uv - P_ref))
    end
    @assert max_wp_err == 0.0
    logline(@sprintf("  O_2 Isometries & Shifts (n=0..4 -> M_32): iso_err=%.1e | ||Psi(X)Psi(Y)-Phi(XY)||=%.2e | word_refine_err=%.1e",
                     max_iso_err, max_psi_phi_err, max_wp_err))

    # -----------------------------------------------------------------------
    # 2. Inductive CAR Tower (k=0..4), LightconeCAR5, TripotentFrame & Cl(5,5)
    # -----------------------------------------------------------------------
    logline("\n--- 2. Inductive CAR Tower (k=0..4), LightconeCAR5, TripotentFrame & Cl(5,5) ---")
    ep, em, _, _ = build_cuntz_car_tower(5)
    I32 = Matrix{Float64}(I, 32, 32)

    max_car_err = 0.0
    for j in 1:5
        max_car_err = max(max_car_err, norm(ep[j] * ep[j]), norm(em[j] * em[j]))
        max_car_err = max(max_car_err, norm(ep[j] * em[j] + em[j] * ep[j] - I32))
        for k in (j + 1):5
            max_car_err = max(
                max_car_err,
                norm(ep[j] * ep[k] + ep[k] * ep[j]),
                norm(em[j] * em[k] + em[k] * em[j]),
                norm(ep[j] * em[k] + em[k] * ep[j]),
                norm(em[j] * ep[k] + ep[k] * em[j]),
            )
        end
    end
    @assert max_car_err == 0.0

    # LightconeCAR5 Spin(5,5) chirality Gamma_{5,5} and depth-2 TripotentFrame
    for (sig_name, signs) in (("unit_signs", [1.0, 1.0, 1.0, 1.0, 1.0]),
                              ("split_signs", [1.0, -1.0, 1.0, -1.0, 1.0]))
        plus_gen = ep
        minus_gen = [signs[mu] * em[mu] for mu in 1:5]
        for mu in 1:5, nu in 1:5
            expected_ac = (mu == nu ? signs[mu] : 0.0) * I32
            @assert norm(plus_gen[mu] * minus_gen[nu] + minus_gen[nu] * plus_gen[mu] - expected_ac) == 0.0
        end
        num_projs = [signs[mu] * (plus_gen[mu] * minus_gen[mu]) for mu in 1:5]
        mode_Z = [2.0 * num_projs[mu] - I32 for mu in 1:5]
        Gamma55 = prod(mode_Z)
        @assert norm(Gamma55 * Gamma55 - I32) == 0.0
        for mu in 1:5
            @assert norm(Gamma55 * ep[mu] + ep[mu] * Gamma55) == 0.0
            @assert norm(Gamma55 * em[mu] + em[mu] * Gamma55) == 0.0
        end
        P_plus = 0.5 * (I32 + Gamma55)
        P_minus = 0.5 * (I32 - Gamma55)
        @assert round(Int, tr(P_plus)) == 16 && round(Int, tr(P_minus)) == 16

        # Depth-2 TripotentFrame on modes (1, 2)
        Pp = num_projs[1] * (I32 - num_projs[2])
        Pm = (I32 - num_projs[1]) * num_projs[2]
        P0 = I32 - Pp - Pm
        J_tri = Pp - Pm
        @assert norm(Pp * Pp - Pp) == 0.0 && norm(Pm * Pm - Pm) == 0.0
        @assert norm(Pp * Pm) == 0.0 && norm(Pm * Pp) == 0.0
        @assert norm(J_tri^3 - J_tri) == 0.0
        X_rand = randn(rng, 32, 32)
        adJ(M) = J_tri * M - M * J_tri
        ad1 = adJ(X_rand)
        ad3 = adJ(adJ(ad1))
        ad5 = adJ(adJ(ad3))
        @assert norm(ad5 - 5.0 * ad3 + 4.0 * ad1) < 1e-12
        logline("  LightconeCAR5 ($sig_name): Gamma_{5,5}^2=I, Tr(P+,P-)=(16,16), depth-2 TripotentFrame & 5-grading OK")
    end

    # Real split generators gamma_k^+ = e_k^+ + e_k^-, gamma_k^- = e_k^+ - e_k^-
    gamma_p = [ep[k] + em[k] for k in 1:5]
    gamma_m = [ep[k] - em[k] for k in 1:5]
    all_gammas = vcat(gamma_p, gamma_m)

    max_cl55_err = 0.0
    for i in 1:5, j in 1:5
        dij = (i == j ? 2.0 : 0.0) * I32
        max_cl55_err = max(max_cl55_err, norm(gamma_p[i] * gamma_p[j] + gamma_p[j] * gamma_p[i] - dij))
        max_cl55_err = max(max_cl55_err, norm(gamma_m[i] * gamma_m[j] + gamma_m[j] * gamma_m[i] + dij))
        max_cl55_err = max(max_cl55_err, norm(gamma_p[i] * gamma_m[j] + gamma_m[j] * gamma_p[i]))
    end
    @assert max_cl55_err == 0.0
    cl55_dim = algebra_closure_rank(all_gammas)
    @assert cl55_dim == 1024 "Cl(5,5) must span M_32(R) (dim=1024), got $cl55_dim"
    logline(@sprintf("  CAR & Cl(5,5) in M_32(R): CAR_err=%.1e | Cl55_err=%.1e | spanned_dim=%d/1024",
                     max_car_err, max_cl55_err, cl55_dim))

    # -----------------------------------------------------------------------
    # 3. UHF Tower Compatibility & Bott Mod-8 / Hurwitz-Bott Checks
    # -----------------------------------------------------------------------
    logline("\n--- 3. UHF Tower, Bott Mod-8 Cl(5,5) ~= Cl(4,4) otimes_hat Cl(1,1) & Sym^2(16_+) ---")
    # UHF compatibility M_{2^n} -> M_{2^{n+1}}
    for n in 1:4
        d = 1 << n
        A_u = randn(rng, d, d)
        B_u = randn(rng, d, d)
        iota(X) = kron(X, I2)
        @assert norm(iota(A_u * B_u) - iota(A_u) * iota(B_u)) < 1e-13
        @assert norm(iota(transpose(A_u)) - transpose(iota(A_u))) == 0.0
    end

    # Bitstream boundary k=0..3 (Cycle 1: Cl(4,4) ~= M_16) vs k=4 (Cycle 2: Cl(5,5) ~= M_32)
    ep4, em4, _, _ = build_cuntz_car_tower(4)
    gp4 = [ep4[k] + em4[k] for k in 1:4]
    gm4 = [ep4[k] - em4[k] for k in 1:4]
    cl44_dim = algebra_closure_rank(vcat(gp4, gm4))
    @assert cl44_dim == 256 "Cl(4,4) must span M_16(R) (dim=256), got $cl44_dim"
    Gamma44 = prod(2.0 * (ep4[k] * em4[k]) - Matrix{Float64}(I, 16, 16) for k in 1:4)
    @assert norm(Gamma44 * Gamma44 - Matrix{Float64}(I, 16, 16)) == 0.0

    # Cl(1,1) in M_2(R) with grading Gamma11 = Z2
    g11_p = E01 + E10 # sigma_x, (+1)
    g11_m = E01 - E10 # (-1)
    Gamma11 = Z2
    @assert norm(g11_p^2 - I2) == 0.0 && norm(g11_m^2 + I2) == 0.0
    @assert norm(g11_p * g11_m + g11_m * g11_p) == 0.0
    @assert norm(Gamma11 * g11_p + g11_p * Gamma11) == 0.0
    @assert norm(Gamma11 * g11_m + g11_m * Gamma11) == 0.0

    # Graded Koszul tensor isomorphism Cl(4,4) otimes_hat Cl(1,1) -> Cl(5,5) in M_32(R)
    koszul_gp = vcat([kron(gp4[k], I2) for k in 1:4], [kron(Gamma44, g11_p)])
    koszul_gm = vcat([kron(gm4[k], I2) for k in 1:4], [kron(Gamma44, g11_m)])
    max_koszul_err = 0.0
    for i in 1:5, j in 1:5
        dij = (i == j ? 2.0 : 0.0) * I32
        max_koszul_err = max(max_koszul_err, norm(koszul_gp[i] * koszul_gp[j] + koszul_gp[j] * koszul_gp[i] - dij))
        max_koszul_err = max(max_koszul_err, norm(koszul_gm[i] * koszul_gm[j] + koszul_gm[j] * koszul_gm[i] + dij))
        max_koszul_err = max(max_koszul_err, norm(koszul_gp[i] * koszul_gm[j] + koszul_gm[j] * koszul_gp[i]))
    end
    @assert max_koszul_err == 0.0
    Gamma55_koszul = kron(Gamma44, Gamma11)
    Gamma55_car = prod(2.0 * (ep[k] * em[k]) - I32 for k in 1:5)
    @assert norm(Gamma55_koszul - Gamma55_car) == 0.0
    koszul_rank = algebra_closure_rank(vcat(koszul_gp, koszul_gm))
    @assert koszul_rank == 1024

    # Explicit non-vanishing symmetric spinor-to-vector map Sym^2(16_+) -> 10_v
    # Charge-conjugation / real bilinear form B = gamma_1^- gamma_2^- gamma_3^- gamma_4^- gamma_5^-
    B_cc = prod(gamma_m)
    @assert norm(B_cc + transpose(B_cc)) == 0.0 "B must be skew-symmetric (B^T = -B)"
    @assert norm(B_cc * Gamma55_car + Gamma55_car * B_cc) == 0.0 "B maps 16_- <-> 16_+"

    # Orthonormal basis V_+ (32 x 16) for 16_+ = ker(Gamma55 - I)
    pos_indices = [i for i in 1:32 if Gamma55_car[i, i] > 0.5]
    @assert length(pos_indices) == 16
    V_plus = I32[:, pos_indices]

    # 10_v symmetric bilinear matrices M_mu = V_+^T (B * Gamma_mu) V_+
    M_vec10 = Matrix{Float64}[]
    max_sym_err = 0.0
    min_vec_norm = Inf
    for mu in 1:10
        M_mu = transpose(V_plus) * (B_cc * all_gammas[mu]) * V_plus
        max_sym_err = max(max_sym_err, norm(M_mu - transpose(M_mu)))
        min_vec_norm = min(min_vec_norm, norm(M_mu))
        push!(M_vec10, M_mu)
    end
    @assert max_sym_err == 0.0 && min_vec_norm > 0.5
    rank_10v = rank(hcat([vec(M) for M in M_vec10]...); atol=1e-10)
    @assert rank_10v == 10

    # Complementary 126_{5+} self-dual 5-form matrices in Sym^2(16_+)
    M_5form = Vector{Float64}[]
    for a in 1:10, b in (a+1):10, c in (b+1):10, d in (c+1):10, e in (d+1):10
        G5 = all_gammas[a] * all_gammas[b] * all_gammas[c] * all_gammas[d] * all_gammas[e]
        M5 = transpose(V_plus) * (B_cc * G5) * V_plus
        @assert norm(M5 - transpose(M5)) == 0.0
        push!(M_5form, vec(M5))
    end
    @assert length(M_5form) == 252
    rank_126 = rank(hcat(M_5form...); atol=1e-10)
    rank_sym2 = rank(hcat(vcat([vec(M) for M in M_vec10], M_5form)...); atol=1e-10)
    @assert rank_126 == 126 && rank_sym2 == 136
    @assert binomial(16 + 1, 2) == 136 && 10 + 126 == 136

    # Hurwitz-Bott 8 + 2 = 10 & anomaly checks
    hurwitz_dims = [1, 2, 4, 8]
    @assert filter(d -> d + 2 == 10, hurwitz_dims) == [8]
    @assert filter(D -> 3 * D - 30 == 0, 1:20) == [10]
    @assert filter(n -> 2 * n - (1 << n) + 2 + n * (n - 1) == 0, 1:20) == [5]

    logline(@sprintf("  Bott Boundary: k=0..3 Cl(4,4) dim=%d (16-dim spinor) | k=4 Cl(5,5) dim=%d (32-dim) | Koszul err=%.1e",
                     cl44_dim, koszul_rank, max_koszul_err))
    logline(@sprintf("  Para-Kahler Sym^2(16_+): rank(10_v)=%d, rank(126_{5+})=%d, total_rank=%d==136 | sym_err=%.1e",
                     rank_10v, rank_126, rank_sym2, max_sym_err))
    logline("  Hurwitz-Bott Uniqueness: d_H+2=10 <=> d_H=8 | 3D-30=0 <=> D=10 | pure-spinor c=0 <=> n=5")

    # -----------------------------------------------------------------------
    # 4. GPU Ozaki2CRT Verification of Clifford & Spinor-Bilinear Contractions
    # -----------------------------------------------------------------------
    logline("\n--- 4. GPU Ozaki2CRT Verification of Cl(5,5) & Spinor-Bilinear Contractions ---")
    # Lift Cl(5,5) generators into M_256 = M_8 otimes M_32 (exact block-diagonal embedding)
    # and run all Cl(5,5) anticommutators + Chirality + Sym^2(16_+) bilinear contractions on Tensor Cores!
    I8 = Matrix{Float64}(I, 8, 8)
    I256 = Matrix{Float64}(I, 256, 256)
    gammas_256_gpu = [CuMatrix{Float64}(kron(I8, G)) for G in all_gammas]
    G1G2 = CUDA.zeros(Float64, 256, 256)
    G2G1 = CUDA.zeros(Float64, 256, 256)

    max_gpu_cl_err = 0.0
    for i in 1:10, j in i:10
        Ozaki2CRT.crt_dgemm!(G1G2, gammas_256_gpu[i], gammas_256_gpu[j]; num_moduli=16)
        Ozaki2CRT.crt_dgemm!(G2G1, gammas_256_gpu[j], gammas_256_gpu[i]; num_moduli=16)
        CUDA.synchronize()
        anticomm = Array(G1G2) + Array(G2G1)
        expected = if i == j
            (i <= 5 ? 2.0 : -2.0) * I256
        else
            zeros(Float64, 256, 256)
        end
        max_gpu_cl_err = max(max_gpu_cl_err, maximum(abs.(anticomm - expected)))
    end
    @assert max_gpu_cl_err == 0.0

    # GPU Ozaki2CRT.crt_dgemm_auto! check on Spinor-Bilinear Sym^2(16_+) contraction
    # Embed (V_+^T B) and (Gamma_mu V_+) in 256x256 blocks
    V_plus_256 = kron(I8, V_plus) # 256 x 128 -> pad to 256 x 256
    Vp_pad = zeros(Float64, 256, 256)
    Vp_pad[:, 1:128] .= V_plus_256
    B_256 = kron(I8, B_cc)
    Bg_256 = CuMatrix{Float64}(B_256)
    Vpg_256 = CuMatrix{Float64}(Vp_pad)
    Vpt_256 = CuMatrix{Float64}(Matrix(transpose(Vp_pad)))
    T_gpu = CUDA.zeros(Float64, 256, 256)
    T2_gpu = CUDA.zeros(Float64, 256, 256)
    M_gpu = CUDA.zeros(Float64, 256, 256)

    max_gpu_bilin_err = 0.0
    for mu in 1:10
        Ozaki2CRT.crt_dgemm_auto!(T_gpu, Bg_256, gammas_256_gpu[mu]; num_moduli=15, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(T2_gpu, T_gpu, Vpg_256; num_moduli=15, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(M_gpu, Vpt_256, T2_gpu; num_moduli=15, min_dim=256)
        CUDA.synchronize()
        M_host = Array(M_gpu)
        # First 16x16 block equals M_vec10[mu]
        err_mu = maximum(abs.(M_host[1:16, 1:16] - M_vec10[mu]))
        max_gpu_bilin_err = max(max_gpu_bilin_err, err_mu)
    end
    @assert max_gpu_bilin_err == 0.0
    logline(@sprintf("  GPU Ozaki2CRT (256x256 lifted): max_Cl(5,5)_err=%.1e | max_Sym2(16_+)_contraction_err=%.1e",
                     max_gpu_cl_err, max_gpu_bilin_err))

    logline("\nALL_CUNTZ_O2_CLIFFORD55_CAR_TOWER_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    logline("Report written to: $REPORT_PATH")
end

run_tests()
