#!/usr/bin/env julia
"""
Construction 2 Verification Suite:
Ozaki-I Non-Overlapping Bit-Slicing, Cantor Cylinder Partitions,
Profinite Z_hat Coherent Projections, CRT Peirce Idempotents (gb10Moduli15/16),
and GPU Ozaki2CRT High-Dynamic-Range / Ill-Conditioned Verification.

Matches Lean 4.36.0 module:
  InfoGeometry.Canonical.OzakiCantorProfinitePeirceBridge
Uses Ozaki2CRT (libozaki2_crt.so) on GPU alongside exact BigInt/BigFloat checks.
"""

using LinearAlgebra
BLAS.set_num_threads(2)

const _HAS_CUDA = try
    using CUDA
    CUDA.allowscalar(false)
    true
catch
    false
end

using Printf
using Random

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

const REPORT_PATH = joinpath(@__DIR__, "runs", "ozaki_cantor_profinite_peirce_report.txt")

# ---------------------------------------------------------------------------
# Ozaki-I Non-Overlapping beta-Bit Mantissa Slicing
# ---------------------------------------------------------------------------

function ozaki1_slice_matrix(A::Matrix{Float64}, beta::Int, M::Int)
    m, n = size(A)
    R = copy(A)
    slices = Vector{Matrix{Float64}}(undef, M)
    q_slices = Vector{Matrix{Int64}}(undef, M)
    scales = Vector{Float64}(undef, M)
    B_limit = (1 << beta) - 1

    for s in 1:M
        max_abs = maximum(abs.(R))
        if max_abs == 0.0
            slices[s] = zeros(Float64, m, n)
            q_slices[s] = zeros(Int64, m, n)
            scales[s] = 0.0
            continue
        end
        e = floor(Int, log2(max_abs))
        delta = ldexp(1.0, e - (beta - 1))
        Q = trunc.(Int64, R ./ delta)
        @assert maximum(abs.(Q)) <= B_limit "Slice $s exceeded beta=$beta bound"
        S = Float64.(Q) .* delta
        slices[s] = S
        q_slices[s] = Q
        scales[s] = delta
        R .-= S
    end
    return (slices=slices, q_slices=q_slices, scales=scales, remainder=R)
end

# ---------------------------------------------------------------------------
# Profinite & Garner CRT Helpers (BigInt exact)
# ---------------------------------------------------------------------------

function garner_reconstruct(ms::Vector{Int}, rs::Vector{BigInt})
    P = BigInt(1)
    acc = BigInt(0)
    for (m_int, r_in) in zip(ms, rs)
        m = BigInt(m_int)
        r = mod(r_in, m)
        invP = invmod(P, m)
        u = mod((r - acc) * invP, m)
        acc = acc + u * P
        P *= m
    end
    return acc
end

function symmetric_center(P::BigInt, x::BigInt)
    xm = mod(x, P)
    return 2 * xm > P ? xm - P : xm
end

function crt_peirce_idempotents(ms::Vector{Int})
    P = prod(BigInt.(ms))
    es = Vector{BigInt}(undef, length(ms))
    for (j, m_int) in enumerate(ms)
        m = BigInt(m_int)
        Mj = div(P, m)
        invMj = invmod(Mj, m)
        es[j] = mod(Mj * invMj, P)
    end
    return P, es
end

function matmul_mod(A::Matrix{BigInt}, B::Matrix{BigInt}, m::BigInt)
    return mod.(A * B, m)
end

function run_tests()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Construction 2: Ozaki-I Cantor-Profinite & CRT Peirce Idempotents Suite ===")
    use_gpu = Ozaki2CRT.has_gb10_ozaki2()
    if use_gpu
        logline("CUDA device: $(CUDA.name(CUDA.device())) (GB10 Ozaki2CRT GPU + CPU emulation enabled)")
    else
        logline("GB10 Ozaki2CRT GPU unavailable; running CPU Ozaki-II INT8-channel emulation path.")
    end

    # -----------------------------------------------------------------------
    # 1. Ozaki-I Non-Overlapping beta-Bit Slicing & Error Bounds
    # -----------------------------------------------------------------------
    logline("\n--- 1. Ozaki-I Non-Overlapping beta-Bit Mantissa Slicing & Refinement ---")
    rng = MersenneTwister(202607)
    K_oz = 64
    # Signed entries in [1, 2) U (-2, -1]: exact 53-bit mantissas at uniform exponent -> 8 slices of 7 bits
    signs_A = rand(rng, (-1.0, 1.0), 16, K_oz)
    signs_B = rand(rng, (-1.0, 1.0), K_oz, 16)
    A_oz = signs_A .* (1.0 .+ rand(rng, 16, K_oz))
    B_oz = signs_B .* (1.0 .+ rand(rng, K_oz, 16))
    C_bf = Float64.(BigFloat.(A_oz) * BigFloat.(B_oz))

    # beta=7, M=8 slices -> 8*7 = 56 > 53 bits -> exact Float64 reconstruction!
    beta = 7
    M_full = 8
    decA = ozaki1_slice_matrix(A_oz, beta, M_full)
    decB = ozaki1_slice_matrix(B_oz, beta, M_full)
    @assert maximum(abs.(decA.remainder)) == 0.0 "Remainder A should vanish after 8 7-bit slices"
    @assert maximum(abs.(decB.remainder)) == 0.0 "Remainder B should vanish after 8 7-bit slices"
    recA = foldr(.+, decA.slices)
    recB = foldr(.+, decB.slices)
    @assert maximum(abs.(recA - A_oz)) == 0.0 "Exact Ozaki-I reconstruction failed for A"
    @assert maximum(abs.(recB - B_oz)) == 0.0 "Exact Ozaki-I reconstruction failed for B"

    # Also verify Ozaki2CRT.ozaki1_cantor_slice directly matches exact Float64 reconstruction
    decA_bridge = Ozaki2CRT.ozaki1_cantor_slice(A_oz, beta, M_full)
    decB_bridge = Ozaki2CRT.ozaki1_cantor_slice(B_oz, beta, M_full)
    @assert maximum(abs.(decA_bridge.remainder)) == 0.0 && maximum(abs.(decB_bridge.remainder)) == 0.0
    @assert maximum(abs.(foldr(.+, decA_bridge.slices) - A_oz)) == 0.0
    @assert maximum(abs.(foldr(.+, decB_bridge.slices) - B_oz)) == 0.0
    @assert all(s -> decA_bridge.q_slices[s] == decA.q_slices[s], 1:M_full)
    @assert all(s -> decB_bridge.q_slices[s] == decB.q_slices[s], 1:M_full)

    # Verify exact integer dot-product accumulation bound: |qA * qB| <= K * (2^beta)^2 <= 2^p_acc
    # Here K = 64 = 2^6, b = 7 -> 2*7 + 6 = 20 < 31 (INT32 exact) and < 24 (FP32 exact)
    B_bound = 1 << beta
    max_int_dot = Int64(0)
    for p in 1:M_full, q in 1:M_full
        dot_pq = decA.q_slices[p] * decB.q_slices[q]
        max_int_dot = max(max_int_dot, maximum(abs.(dot_pq)))
        @assert maximum(abs.(dot_pq)) <= K_oz * B_bound^2
        @assert maximum(abs.(dot_pq)) <= (1 << 20)
    end

    # Triangular pair count S*(S+1)/2: 36 for S=8, 45 for S=9
    count_S8 = count(pq -> pq[1] + pq[2] < 8, [(p, q) for p in 0:7 for q in 0:7])
    count_S9 = count(pq -> pq[1] + pq[2] < 9, [(p, q) for p in 0:8 for q in 0:8])
    @assert count_S8 == 36 && count_S9 == 45

    # Cylinder-partition refinement across depths M -> M+1 for Ozaki-I partial sums
    # and exact Cantor word projectors in M_{B^D}
    prev_err = Inf
    depth_errs = Float64[]
    for depth in 2:M_full
        C_partial = zeros(Float64, 16, 16)
        for p in 1:depth, q in 1:depth
            if (p - 1) + (q - 1) < depth
                C_partial .+= decA.slices[p] * decB.slices[q]
            end
        end
        err_d = norm(C_partial - C_bf) / norm(C_bf)
        push!(depth_errs, err_d)
        @assert err_d <= prev_err + 1e-16
        prev_err = err_d
    end
    @assert depth_errs[end] < 1e-14

    # Triangular truncation bound check on integer-aligned slices:
    # |tail| <= S^2 * K * B^2 * 2^(-(b * S)) * scaleA * scaleB
    S_trunc = 5
    tail_mat = zeros(Float64, 16, 16)
    for p in 1:M_full, q in 1:M_full
        if (p - 1) + (q - 1) >= S_trunc
            tail_mat .+= decA.slices[p] * decB.slices[q]
        end
    end
    # Since scales decay by <= 2^(-beta*(p-1)), max tail term is bounded by scale1_A*scale1_B * 2^(-beta*S_trunc) * ...
    # Explicit scaled bound using exact scales[1]:
    s1A = decA.scales[1] * (1 << (beta - 1))
    s1B = decB.scales[1] * (1 << (beta - 1))
    tail_bound = (M_full^2) * K_oz * (Float64(B_bound)^2) * ldexp(1.0, -(beta * S_trunc)) * decA.scales[1] * decB.scales[1] * (Float64(B_bound)^2)
    @assert maximum(abs.(tail_mat)) <= tail_bound
    logline(@sprintf("  Ozaki-I (beta=%d, M=%d, K=%d): recon_err=0.0 | max_int_dot=%d <= 2^20 | tri(8,9)=(%d,%d) | depth8_rel_err=%.2e",
                     beta, M_full, K_oz, max_int_dot, count_S8, count_S9, depth_errs[end]))

    # Cantor space Sigma_B cylinder partition & Cuntz word projectors at depths M -> M+1
    B_cantor = 4 # 2^2
    D_stage = 3  # 4^3 = 64
    I_cantor = Matrix{Float64}(I, B_cantor^D_stage, B_cantor^D_stage)
    function word_projector(w::Vector{Int})
        m = length(w)
        idx = 0
        for d in w
            idx = idx * B_cantor + d
        end
        blk = B_cantor^(D_stage - m)
        P = zeros(Float64, B_cantor^D_stage, B_cantor^D_stage)
        for offset in 1:blk
            pos = idx * blk + offset
            P[pos, pos] = 1.0
        end
        return P
    end

    # Depth 1 -> Depth 2 -> Depth 3 refinement
    for depth in 1:(D_stage - 1)
        words = collect(Iterators.product(ntuple(_ -> 0:(B_cantor - 1), depth)...))
        Ps = [word_projector(collect(w)) for w in words]
        @assert norm(sum(Ps) - I_cantor) == 0.0
        for i in eachindex(Ps), j in eachindex(Ps)
            if i == j
                @assert norm(Ps[i] * Ps[i] - Ps[i]) == 0.0
            else
                @assert norm(Ps[i] * Ps[j]) == 0.0
            end
        end
        # Branching refinement Cyl(depth, w) = bigsqcup_d Cyl(depth+1, w*d)
        for w in words
            P_parent = word_projector(collect(w))
            P_children = sum(word_projector(vcat(collect(w), [d])) for d in 0:(B_cantor - 1))
            @assert norm(P_parent - P_children) == 0.0
        end
    end
    logline("  Cantor Sigma_4 cylinder partitions & Cuntz word projectors: exact orthogonality & M -> M+1 refinement verified.")

    # -----------------------------------------------------------------------
    # 2. Profinite Z_hat Coherent Projections & CRT Peirce Idempotents
    # -----------------------------------------------------------------------
    logline("\n--- 2. Profinite Z_hat Coherent Projections & CRT Peirce Idempotents ---")
    for (name, ms, max_bits) in (("gb10Moduli15", GB10_MODULI_15, 113), ("gb10Moduli16", GB10_MODULI_16, 117))
        @assert all(m -> m > 0, ms)
        for i in eachindex(ms), j in (i + 1):length(ms)
            @assert gcd(ms[i], ms[j]) == 1 "Moduli $(ms[i]) and $(ms[j]) not coprime"
        end
        P, es = crt_peirce_idempotents(ms)
        if name == "gb10Moduli15"
            @assert P > (BigInt(1) << 114)
        else
            @assert P > (BigInt(1) << 125) && P < (BigInt(1) << 128)
        end

        # Verify CRT Peirce idempotent identities mod P and mod m_k
        @assert mod(sum(es), P) == 1
        for j in eachindex(ms)
            @assert mod(es[j] * es[j], P) == es[j]
            @assert mod(es[j], BigInt(ms[j])) == 1
            for k in eachindex(ms)
                if j != k
                    @assert mod(es[j] * es[k], P) == 0
                    @assert mod(es[j], BigInt(ms[k])) == 0
                end
            end
        end

        # Profinite Z_hat coherent projection across dividing moduli chain:
        # 2^2 | 2^4 | 2^8 (=256) | 256*255 | P
        chain = BigInt[4, 16, 256, BigInt(256) * BigInt(255), BigInt(256) * BigInt(255) * BigInt(253), P]
        for idx in 1:(length(chain) - 1)
            @assert mod(chain[idx + 1], chain[idx]) == 0
        end
        C_test = (BigInt(1) << max_bits) - BigInt(12345678901234567)
        if isodd(max_bits)
            C_test = -C_test
        end
        proj_chain = [mod(C_test, M) for M in chain]
        for idx in 1:(length(chain) - 1)
            @assert mod(proj_chain[idx + 1], chain[idx]) == proj_chain[idx]
        end

        # Garner mixed-radix exact recovery (BigInt + Ozaki2CRT.garner_reconstruct_u128)
        residues = [mod(C_test, BigInt(m)) for m in ms]
        raw_rec = garner_reconstruct(ms, residues)
        sym_rec = symmetric_center(P, raw_rec)
        @assert sym_rec == C_test
        rs_int = Int64.(residues)
        @assert Int128(C_test) == Ozaki2CRT.garner_reconstruct_u128(ms, rs_int)
        for c_probe in (BigInt(0), BigInt(1), BigInt(-1), BigInt(1) << max_bits, -(BigInt(1) << max_bits))
            r_probe = Int64[Int64(mod(c_probe, BigInt(m))) for m in ms]
            @assert Int128(c_probe) == Ozaki2CRT.garner_reconstruct_u128(ms, r_probe)
        end
        # Custom moduli fallback path check in garner_reconstruct_u128
        ms_custom = Int[256, 255, 253, 251]
        P_custom = prod(BigInt.(ms_custom))
        c_custom = BigInt(-123456789)
        @assert Int128(c_custom) == Ozaki2CRT.garner_reconstruct_u128(ms_custom, Int64[Int64(mod(c_custom, BigInt(m))) for m in ms_custom])
        @assert symmetric_center(P_custom, garner_reconstruct(ms_custom, [mod(c_custom, BigInt(m)) for m in ms_custom])) == c_custom

        # Matrix algebra splitting M_n(Z/PZ) ~= prod_j M_n(Z/m_j Z)
        n_mat = 8
        A_int = BigInt[mod(7 * i + 13 * j - 5, 1000) - 500 for i in 1:n_mat, j in 1:n_mat]
        B_int = BigInt[mod(11 * i - 3 * j + 9, 1000) - 500 for i in 1:n_mat, j in 1:n_mat]
        C_P = matmul_mod(A_int, B_int, P)
        C_BA = matmul_mod(B_int, A_int, P)
        @assert C_P != C_BA "Non-commutativity witness failed on M_n(Z/PZ)"

        C_rebuilt = zeros(BigInt, n_mat, n_mat)
        for j in eachindex(ms)
            mj = BigInt(ms[j])
            Aj = mod.(A_int, mj)
            Bj = mod.(B_int, mj)
            Cj = matmul_mod(Aj, Bj, mj)
            @assert Cj == mod.(C_P, mj)
            C_rebuilt .= mod.(C_rebuilt .+ es[j] .* Cj, P)
        end
        @assert C_rebuilt == C_P

        logline(@sprintf("  %-12s | L=%2d | log2(P)=%.2f | Peirce idempotents OK | Z_hat chain & Garner exact | M_8(Z/PZ) split OK",
                         name, length(ms), log2(Float64(P))))
    end

    # -----------------------------------------------------------------------
    # 3. CPU & GPU Ozaki2CRT Exact & Ill-Conditioned / Wide-Dynamic-Range GEMM
    # -----------------------------------------------------------------------
    logline("\n--- 3. CPU & GPU Ozaki2CRT Exact Integer & Wide-Dynamic-Range / Ill-Conditioned GEMM ---")
    # 3a. Exact integer matrix multiplication at N=512 (CPU & GPU, num_moduli=15, 16)
    N_exact = 512
    A_ex_int = BigInt[mod(3 * i + 5 * j, 31) - 15 for i in 1:N_exact, j in 1:N_exact]
    B_ex_int = BigInt[mod(7 * i - 2 * j, 29) - 14 for i in 1:N_exact, j in 1:N_exact]
    C_ex_ref = Float64.(A_ex_int * B_ex_int)
    A_ex_f64 = Float64.(A_ex_int)
    B_ex_f64 = Float64.(B_ex_int)

    C_cpu_ex15 = zeros(Float64, N_exact, N_exact)
    C_cpu_ex16 = zeros(Float64, N_exact, N_exact)
    Ozaki2CRT.crt_dgemm_cpu!(C_cpu_ex15, A_ex_f64, B_ex_f64; num_moduli=15)
    Ozaki2CRT.crt_dgemm_cpu!(C_cpu_ex16, A_ex_f64, B_ex_f64; num_moduli=16)
    err_cpu_ex15 = maximum(abs.(C_cpu_ex15 - C_ex_ref))
    err_cpu_ex16 = maximum(abs.(C_cpu_ex16 - C_ex_ref))
    @assert err_cpu_ex15 == 0.0 && err_cpu_ex16 == 0.0
    logline(@sprintf("  CPU Exact Integer GEMM (N=%d): max_err(mod15)=%.1e | max_err(mod16)=%.1e",
                     N_exact, err_cpu_ex15, err_cpu_ex16))

    # Alpha/beta scaling & zero-row/zero-col edge case check for crt_dgemm_cpu!
    A_edge = randn(MersenneTwister(202608), 32, 32)
    B_edge = randn(MersenneTwister(202608), 32, 32)
    A_edge[1, :] .= 0.0
    B_edge[:, end] .= 0.0
    C_edge0 = fill(2.5, 32, 32)
    C_edge_15 = copy(C_edge0)
    C_edge_16 = copy(C_edge0)
    Ozaki2CRT.crt_dgemm_cpu!(C_edge_15, A_edge, B_edge; alpha=1.75, beta=-0.5, num_moduli=15)
    Ozaki2CRT.crt_dgemm_cpu!(C_edge_16, A_edge, B_edge; alpha=1.75, beta=-0.5, num_moduli=16)
    setprecision(BigFloat, 256) do
        C_edge_bf = Float64.(BigFloat(1.75) .* (BigFloat.(A_edge) * BigFloat.(B_edge)) .+ BigFloat(-0.5) .* BigFloat.(C_edge0))
        rel_edge15 = norm(C_edge_15 - C_edge_bf) / norm(C_edge_bf)
        rel_edge16 = norm(C_edge_16 - C_edge_bf) / norm(C_edge_bf)
        @assert rel_edge15 < 1e-14 && rel_edge16 < 1e-14
        @assert all(x -> abs(x - (-0.5 * 2.5)) == 0.0, C_edge_16[1, :])
        @assert all(x -> abs(x - (-0.5 * 2.5)) == 0.0, C_edge_16[:, end])
    end

    if use_gpu
        Ag_ex = CuMatrix{Float64}(A_ex_f64)
        Bg_ex = CuMatrix{Float64}(B_ex_f64)
        Cg_ex15 = CUDA.zeros(Float64, N_exact, N_exact)
        Cg_ex16 = CUDA.zeros(Float64, N_exact, N_exact)
        Cg_auto = CUDA.zeros(Float64, N_exact, N_exact)

        Ozaki2CRT.crt_dgemm!(Cg_ex15, Ag_ex, Bg_ex; num_moduli=15)
        Ozaki2CRT.crt_dgemm!(Cg_ex16, Ag_ex, Bg_ex; num_moduli=16)
        Ozaki2CRT.crt_dgemm_auto!(Cg_auto, Ag_ex, Bg_ex; num_moduli=15, min_dim=256)
        CUDA.synchronize()

        err_ex15 = maximum(abs.(Array(Cg_ex15) - C_ex_ref))
        err_ex16 = maximum(abs.(Array(Cg_ex16) - C_ex_ref))
        err_auto = maximum(abs.(Array(Cg_auto) - C_ex_ref))
        @assert err_ex15 == 0.0 && err_ex16 == 0.0 && err_auto == 0.0
        @assert Array(Cg_ex15) == C_cpu_ex15 && Array(Cg_ex16) == C_cpu_ex16
        logline(@sprintf("  GPU Exact Integer GEMM (N=%d): max_err(mod15)=%.1e | max_err(mod16)=%.1e | max_err(auto)=%.1e | CPU/GPU parity=0.0",
                         N_exact, err_ex15, err_ex16, err_auto))
    end

    # 3b. Wide-dynamic-range & ill-conditioned matrix multiplication (N=256)
    rng_w = MersenneTwister(202609)
    N_w = 256
    # Row/col dynamic scaling spanning 1e-4 .. 1e4 (ratio 1e8 across entries) + kappa=1e4
    row_scale = exp.(range(log(1e-4), log(1e4); length=N_w))
    col_scale = exp.(range(log(1e4), log(1e-4); length=N_w))
    U_w = Matrix(qr(randn(rng_w, N_w, N_w)).Q)
    V_w = Matrix(qr(randn(rng_w, N_w, N_w)).Q)
    sig_w = exp.(range(log(1.0), log(1e-4); length=N_w))
    A_w = Diagonal(row_scale) * (U_w .* sig_w') * V_w'
    B_w = V_w * (Diagonal(1.0 ./ sig_w) * U_w') * Diagonal(col_scale)

    # Also test high-condition-number ill-conditioned pair without extreme cancellation (kappa=1e8)
    sig_ill = exp.(range(log(1.0), log(1e-8); length=N_w))
    A_ill = (U_w .* sig_ill') * V_w'
    B_ill = V_w * (U_w .* sig_ill')'

    setprecision(BigFloat, 256) do
        C_bf_w = Float64.(BigFloat.(A_w) * BigFloat.(B_w))
        C_cpu_w15 = zeros(Float64, N_w, N_w)
        C_cpu_w16 = zeros(Float64, N_w, N_w)
        Ozaki2CRT.crt_dgemm_cpu!(C_cpu_w15, A_w, B_w; num_moduli=15)
        Ozaki2CRT.crt_dgemm_cpu!(C_cpu_w16, A_w, B_w; num_moduli=16)

        bwd_cpu_w15 = norm(C_cpu_w15 - C_bf_w) / (norm(A_w) * norm(B_w))
        bwd_cpu_w16 = norm(C_cpu_w16 - C_bf_w) / (norm(A_w) * norm(B_w))
        rel_cpu_w16 = norm(C_cpu_w16 - C_bf_w) / norm(C_bf_w)
        @assert bwd_cpu_w15 < 1e-14 && bwd_cpu_w16 < 1e-14
        @assert rel_cpu_w16 < 1e-5
        logline(@sprintf("  CPU Wide-Dynamic-Range GEMM (N=%d, scale=1e8, kappa=1e4): mod15 bwd=%.2e | mod16 rel_err=%.2e (bwd=%.2e)",
                         N_w, bwd_cpu_w15, rel_cpu_w16, bwd_cpu_w16))

        C_bf_ill = Float64.(BigFloat.(A_ill) * BigFloat.(B_ill))
        C_cpu_i15 = zeros(Float64, N_w, N_w)
        C_cpu_i16 = zeros(Float64, N_w, N_w)
        Ozaki2CRT.crt_dgemm_cpu!(C_cpu_i15, A_ill, B_ill; num_moduli=15)
        Ozaki2CRT.crt_dgemm_cpu!(C_cpu_i16, A_ill, B_ill; num_moduli=16)
        rel_cpu_i15 = norm(C_cpu_i15 - C_bf_ill) / norm(C_bf_ill)
        rel_cpu_i16 = norm(C_cpu_i16 - C_bf_ill) / norm(C_bf_ill)
        @assert rel_cpu_i15 < 1e-12 && rel_cpu_i16 < 1e-12
        logline(@sprintf("  CPU Ill-Conditioned GEMM (N=%d, kappa=1e8): mod15 rel_err=%.2e | mod16 rel_err=%.2e",
                         N_w, rel_cpu_i15, rel_cpu_i16))

        if use_gpu
            Ag_w = CuMatrix{Float64}(A_w)
            Bg_w = CuMatrix{Float64}(B_w)
            Cg_w16 = CUDA.zeros(Float64, N_w, N_w)
            Cg_fp64 = CUDA.zeros(Float64, N_w, N_w)
            Ozaki2CRT.crt_dgemm!(Cg_w16, Ag_w, Bg_w; num_moduli=16)
            mul!(Cg_fp64, Ag_w, Bg_w)
            CUDA.synchronize()

            C_w16_h = Array(Cg_w16)
            C_fp_h = Array(Cg_fp64)
            rel_frob_oz = norm(C_w16_h - C_bf_w) / norm(C_bf_w)
            rel_frob_fp = norm(C_fp_h - C_bf_w) / norm(C_bf_w)
            bwd_oz = norm(C_w16_h - C_bf_w) / (norm(A_w) * norm(B_w))
            diff_w_cpu_gpu = norm(C_w16_h - C_cpu_w16) / (norm(A_w) * norm(B_w))
            @assert bwd_oz < 1e-14 "Backward error exceeded 1e-14: $bwd_oz"
            @assert rel_frob_oz < 1e-5
            @assert diff_w_cpu_gpu < 1e-14
            logline(@sprintf("  GPU Wide-Dynamic-Range GEMM (N=%d, scale=1e8, kappa=1e4): Ozaki16 rel_err=%.2e (bwd=%.2e) | cuBLAS FP64 rel_err=%.2e | CPU/GPU diff=%.2e",
                             N_w, rel_frob_oz, bwd_oz, rel_frob_fp, diff_w_cpu_gpu))

            Ag_i = CuMatrix{Float64}(A_ill)
            Bg_i = CuMatrix{Float64}(B_ill)
            Cg_i16 = CUDA.zeros(Float64, N_w, N_w)
            Ozaki2CRT.crt_dgemm!(Cg_i16, Ag_i, Bg_i; num_moduli=16)
            CUDA.synchronize()
            C_i16_h = Array(Cg_i16)
            rel_ill_oz = norm(C_i16_h - C_bf_ill) / norm(C_bf_ill)
            diff_i_cpu_gpu = norm(C_i16_h - C_cpu_i16) / norm(C_bf_ill)
            @assert rel_ill_oz < 1e-12 "Ill-conditioned kappa=1e8 rel_err exceeded 1e-12: $rel_ill_oz"
            @assert diff_i_cpu_gpu < 1e-14
            logline(@sprintf("  GPU Ill-Conditioned GEMM (N=%d, kappa=1e8): Ozaki16 rel_err=%.2e | CPU/GPU diff=%.2e",
                             N_w, rel_ill_oz, diff_i_cpu_gpu))
        end
    end

    # 3c. Complex doubled-real ozaki2_complex_gemm! (CPU & GPU vs BigFloat) and ozaki2_gemm! dispatch
    N_c = 128 # 2*N_c = 256 -> hits GPU Ozaki-II path when use_gpu=true and min_dim=256
    Zc_A = randn(rng_w, ComplexF64, N_c, N_c)
    Zc_B = randn(rng_w, ComplexF64, N_c, N_c)
    Cc_cpu15 = zeros(ComplexF64, N_c, N_c)
    Cc_cpu16 = zeros(ComplexF64, N_c, N_c)
    Ozaki2CRT.ozaki2_complex_gemm!(Cc_cpu15, Zc_A, Zc_B; num_moduli=15, backend=:cpu_ozaki2)
    Ozaki2CRT.ozaki2_complex_gemm!(Cc_cpu16, Zc_A, Zc_B; num_moduli=16, backend=:cpu_ozaki2)
    setprecision(BigFloat, 256) do
        Z_bf_A = Complex{BigFloat}.(BigFloat.(real.(Zc_A)), BigFloat.(imag.(Zc_A)))
        Z_bf_B = Complex{BigFloat}.(BigFloat.(real.(Zc_B)), BigFloat.(imag.(Zc_B)))
        C_bf_c = Z_bf_A * Z_bf_B
        Cc_ref = ComplexF64.(Float64.(real.(C_bf_c)), Float64.(imag.(C_bf_c)))
        rel_c_cpu15 = norm(Cc_cpu15 - Cc_ref) / norm(Cc_ref)
        rel_c_cpu16 = norm(Cc_cpu16 - Cc_ref) / norm(Cc_ref)
        @assert rel_c_cpu15 < 1e-14 && rel_c_cpu16 < 1e-14
        if use_gpu
            Cc_gpu16 = zeros(ComplexF64, N_c, N_c)
            Ozaki2CRT.ozaki2_complex_gemm!(Cc_gpu16, Zc_A, Zc_B; num_moduli=16, min_dim=256, backend=:gpu_ozaki2)
            rel_c_gpu16 = norm(Cc_gpu16 - Cc_ref) / norm(Cc_ref)
            diff_c_cg = norm(Cc_gpu16 - Cc_cpu16) / norm(Cc_ref)
            @assert rel_c_gpu16 < 1e-14 && diff_c_cg < 1e-14
            logline(@sprintf("  Complex Doubled-Real GEMM (N=%d -> 2N=%d): CPU15=%.2e | CPU16=%.2e | GPU16=%.2e | CPU/GPU=%.2e",
                             N_c, 2 * N_c, rel_c_cpu15, rel_c_cpu16, rel_c_gpu16, diff_c_cg))
        else
            logline(@sprintf("  Complex Doubled-Real GEMM (N=%d -> 2N=%d): CPU15=%.2e | CPU16=%.2e",
                             N_c, 2 * N_c, rel_c_cpu15, rel_c_cpu16))
        end
    end

    # Unified ozaki2_gemm! dispatcher (:auto with force_ozaki=true, :cpu_ozaki2, :blas) and GPU crt_dgemm_auto! fallback at N=128
    A_sm = randn(rng_w, 128, 128)
    B_sm = randn(rng_w, 128, 128)
    C_auto_cpu = zeros(Float64, 128, 128)
    C_blas = zeros(Float64, 128, 128)
    Ozaki2CRT.ozaki2_gemm!(C_auto_cpu, A_sm, B_sm; num_moduli=15, min_dim=256, backend=:auto, force_ozaki=true)
    Ozaki2CRT.ozaki2_gemm!(C_blas, A_sm, B_sm; backend=:blas)
    @assert norm(C_auto_cpu - C_blas) / norm(C_blas) < 1e-14
    if use_gpu
        Cg_sm = CUDA.zeros(Float64, 128, 128)
        Ozaki2CRT.crt_dgemm_auto!(Cg_sm, CuMatrix{Float64}(A_sm), CuMatrix{Float64}(B_sm); num_moduli=15, min_dim=256)
        CUDA.synchronize()
        @assert norm(Array(Cg_sm) - A_sm * B_sm) / norm(A_sm * B_sm) < 1e-13
    end

    logline("\nALL_OZAKI_CANTOR_PROFINITE_PEIRCE_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    logline("Report written to: $REPORT_PATH")
end

run_tests()
