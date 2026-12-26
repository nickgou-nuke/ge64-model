#!/usr/bin/env julia
#=
Live 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24) Chiral NN+2n3n Emergent Geometry & RMT Crossover:
  Part A: Quantum Geometric Tensor (Fubini-Study metric g_{mu nu} + Berry curvature Omega_{12})
          across the (lambda_20, lambda_22) triaxial manifold at omega_y = 0 and cranked omega_y > 0,
          verifying Robertson-Schrodinger (det g >= (1/4) Omega^2), trace bound (Tr g >= |Omega|),
          Fukui-Hatsugai-Suzuki gauge-invariant plaquette cross-check, and GB10 Ozaki-II CRT GPU parity.
  Part B: Exact bitmask Slater-determinant CI (40Ca-core 64Ge fp space) Brody / Altland-Zirnbauer
          level-spacing ratio <r> across excitation energy E_x (Class AI GOE in fixed J^pi sectors)
          and across T / signature breaking on the same Cartan space:
            - Triaxial D_{2h} irrep (omega=0): Class AI (GOE, <r> ~ 0.5307)
            - 1D principal cranking (-omega_y J_y, R_y=+1): Class AI preserved by antiunitary T*R_x
            - 3D tilted-axis cranking (-omega.J): Class A (GUE, <r> ~ 0.5996) + GB10 Ozaki-II CRT check.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization
using SparseArrays

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_qgt_berry_rmt_crossover_report.txt")

# ---------------------------------------------------------------------------
# 1. Complex Constrained Slater Solver & Gauge-Invariant QGT / FHS Helpers
# ---------------------------------------------------------------------------

function slater_fock_matrix_complex(H::SparseH, rho::Matrix{ComplexF64})::Matrix{ComplexF64}
    F = copy(H.h)
    av = H.a; bv = H.b; cv = H.c; dv = H.d; vv = H.v
    @inbounds for idx in eachindex(vv)
        F[av[idx], cv[idx]] += (2.0 * vv[idx]) * rho[dv[idx], bv[idx]]
    end
    return 0.5 .* (F .+ F')
end

function build_fock_spmv(H::SparseH)::SparseMatrixCSC{Float64, Int}
    N = H.N
    rows = Int[@inbounds H.a[i] + (H.c[i] - 1) * N for i in eachindex(H.v)]
    cols = Int[@inbounds H.d[i] + (H.b[i] - 1) * N for i in eachindex(H.v)]
    vals = Float64[@inbounds 2.0 * H.v[i] for i in eachindex(H.v)]
    return sparse(rows, cols, vals, N * N, N * N)
end

@inline function fock_spmv(H::SparseH, G_csc::SparseMatrixCSC{Float64, Int}, rho::Matrix{ComplexF64})::Matrix{ComplexF64}
    F = reshape(vec(H.h) .+ (G_csc * vec(rho)), H.N, H.N)
    return 0.5 .* (F .+ F')
end

function solve_constrained_complex_slater(
        H::SparseH, G_csc::SparseMatrixCSC{Float64, Int},
        ext_field::Matrix{ComplexF64}, C0::Matrix{ComplexF64};
        n_iter::Int=250, tol::Float64=1e-11, max_diis::Int=8)
    A_val = size(C0, 2)
    N = H.N
    C = Matrix(qr(Matrix{ComplexF64}(C0)).Q)
    P = C * C'
    IdN = Matrix{ComplexF64}(I, N, N)
    gap = 0.0

    # Stage 1: Level-shifted SCF warmup if starting far from stationarity
    F0 = fock_spmv(H, G_csc, P) .+ ext_field
    F0 = 0.5 .* (F0 .+ F0')
    if norm(F0 * P - P * F0) > 0.05
        for _ in 1:40
            F = fock_spmv(H, G_csc, P) .+ ext_field
            F = 0.5 .* (F .+ F')
            norm(F * P - P * F) < 0.05 && break
            F_ls = F .+ 1.0 .* (IdN .- P)
            eig = eigen(Hermitian(0.5 .* (F_ls .+ F_ls')))
            C = eig.vectors[:, 1:A_val]
            P = C * C'
        end
    end

    # Stage 2: Unshifted Pulay DIIS
    fock_hist = Matrix{ComplexF64}[]
    err_hist  = Matrix{ComplexF64}[]
    for it in 1:n_iter
        F = fock_spmv(H, G_csc, P) .+ ext_field
        F = 0.5 .* (F .+ F')
        err = F * P - P * F
        gnorm = norm(err)

        if gnorm < tol && it > 1
            eig_fin = eigen(Hermitian(F))
            C = eig_fin.vectors[:, 1:A_val]
            P = C * C'
            gap = eig_fin.values[A_val + 1] - eig_fin.values[A_val]
            break
        end

        push!(fock_hist, F)
        push!(err_hist, err)
        if length(fock_hist) > max_diis
            popfirst!(fock_hist)
            popfirst!(err_hist)
        end

        F_eff = F
        m = length(fock_hist)
        if m >= 2
            B = zeros(Float64, m + 1, m + 1)
            @inbounds for j in 1:m, i in 1:j
                v = real(tr(err_hist[i]' * err_hist[j]))
                B[i, j] = v
                B[j, i] = v
            end
            @inbounds for i in 1:m
                B[i, i] += 1e-14
                B[i, m + 1] = -1.0
                B[m + 1, i] = -1.0
            end
            rhs = zeros(Float64, m + 1)
            rhs[m + 1] = -1.0
            try
                coeffs = B \ rhs
                if maximum(abs, @view coeffs[1:m]) < 20.0
                    F_diis = zeros(ComplexF64, N, N)
                    for k in 1:m
                        F_diis .+= coeffs[k] .* fock_hist[k]
                    end
                    F_eff = 0.5 .* (F_diis .+ F_diis')
                end
            catch
                F_eff = 0.5 .* (fock_hist[end] .+ fock_hist[end - 1])
            end
        end

        eig = eigen(Hermitian(F_eff))
        gap = eig.values[A_val + 1] - eig.values[A_val]
        C = eig.vectors[:, 1:A_val]
        P = C * C'
    end

    # Stage 3: Fast Grassmannian QR fallback if residual still above 1e-9
    F_fin = fock_spmv(H, G_csc, P) .+ ext_field
    F_fin = 0.5 .* (F_fin .+ F_fin')
    grad_norm = norm((IdN .- P) * (F_fin * P))
    if grad_norm > 1e-9
        routh_fast(Pmat, Fmat) = real(0.5 * tr((H.h .+ Fmat .+ ext_field) * Pmat))
        E = routh_fast(P, F_fin)
        step = 0.15
        for _ in 1:80
            G = (IdN .- P) * (F_fin * C)
            norm(G) < 1e-11 && break
            g2 = real(tr(G' * G))
            s = step
            accepted = false
            for _ in 1:6
                C_try = Matrix(qr(C .- s .* G).Q)
                P_try = C_try * C_try'
                F_try = 0.5 .* (fock_spmv(H, G_csc, P_try) .+ ext_field .+
                                (fock_spmv(H, G_csc, P_try) .+ ext_field)')
                E_try = routh_fast(P_try, F_try)
                if E_try <= E - 1e-4 * s * 2.0 * g2 || s < 1e-7
                    C = C_try; P = P_try; E = E_try; F_fin = F_try
                    step = min(0.5, s * 1.4)
                    accepted = true
                    break
                end
                s *= 0.5
            end
            !accepted && break
        end
    end

    eig_fin = eigen(Hermitian(F_fin))
    gap = eig_fin.values[A_val + 1] - eig_fin.values[A_val]
    grad_norm = norm((IdN .- P) * (F_fin * P))
    return (C=C, P=P, gap=gap, grad=grad_norm)
end

function doubled_real_embed(M::AbstractMatrix{ComplexF64})::Matrix{Float64}
    N = size(M, 1)
    R = real.(M)
    Im = imag.(M)
    out = zeros(Float64, 2 * N, 2 * N)
    out[1:N, 1:N] .= R
    out[1:N, (N + 1):(2 * N)] .= -Im
    out[(N + 1):(2 * N), 1:N] .= Im
    out[(N + 1):(2 * N), (N + 1):(2 * N)] .= R
    return out
end

function doubled_real_extract(Phi::AbstractMatrix{Float64})::Matrix{ComplexF64}
    N = size(Phi, 1) ÷ 2
    return ComplexF64.(Phi[1:N, 1:N], Phi[(N + 1):(2 * N), 1:N])
end

function qgt_at_point(
        H::SparseH, G_csc::SparseMatrixCSC{Float64, Int},
        Q20::Matrix{ComplexF64}, Q22::Matrix{ComplexF64}, crank_op::Matrix{ComplexF64},
        C_seed::Matrix{ComplexF64}, l20::Float64, l22::Float64;
        h_fd::Float64=2e-3, gpu_check::Bool=false)
    field(a, b) = -(a .* Q20 .+ b .* Q22 .+ crank_op)
    s0  = solve_constrained_complex_slater(H, G_csc, field(l20, l22), C_seed)
    s1p = solve_constrained_complex_slater(H, G_csc, field(l20 + h_fd, l22), s0.C)
    s1m = solve_constrained_complex_slater(H, G_csc, field(l20 - h_fd, l22), s0.C)
    s2p = solve_constrained_complex_slater(H, G_csc, field(l20, l22 + h_fd), s0.C)
    s2m = solve_constrained_complex_slater(H, G_csc, field(l20, l22 - h_fd), s0.C)

    P0 = s0.P
    d1P = (s1p.P .- s1m.P) ./ (2.0 * h_fd)
    d2P = (s2p.P .- s2m.P) ./ (2.0 * h_fd)
    Q_perp = Matrix{ComplexF64}(I, H.N, H.N) .- P0

    D1 = Q_perp * d1P * P0
    D2 = Q_perp * d2P * P0

    gpu_err = 0.0
    if gpu_check
        d_Qp = CuArray(doubled_real_embed(Q_perp))
        d_d1 = CuArray(doubled_real_embed(d1P))
        d_P0 = CuArray(doubled_real_embed(P0))
        d_T  = CUDA.zeros(Float64, 2 * H.N, 2 * H.N)
        d_D1 = CUDA.zeros(Float64, 2 * H.N, 2 * H.N)
        Ozaki2CRT.crt_dgemm!(d_T, d_d1, d_P0; num_moduli=16)
        Ozaki2CRT.crt_dgemm!(d_D1, d_Qp, d_T; num_moduli=16)
        CUDA.synchronize()
        D1_gpu = doubled_real_extract(Array(d_D1))
        gpu_err = norm(D1_gpu - D1)
    end

    g11 = real(tr(D1' * D1))
    g22 = real(tr(D2' * D2))
    q12 = tr(D1' * D2)
    g12 = real(q12)
    omega12 = -2.0 * imag(q12)
    det_g = g11 * g22 - g12^2
    rs_margin = det_g - 0.25 * omega12^2
    tr_margin = (g11 + g22) - abs(omega12)
    eta_rs = (0.25 * omega12^2) / max(det_g, 1e-18)

    E_routh = real(slater_two_body_energy(H, P0) + tr(field(l20, l22) * P0))
    E_hf = real(slater_two_body_energy(H, P0))
    max_grad = maximum((s0.grad, s1p.grad, s1m.grad, s2p.grad, s2m.grad))

    return (C=s0.C, P=P0, gap=s0.gap, max_grad=max_grad,
            E_hf=E_hf, E_routh=E_routh,
            g11=g11, g12=g12, g22=g22, omega12=omega12,
            det_g=det_g, rs_margin=rs_margin, tr_margin=tr_margin, eta_rs=eta_rs,
            gpu_err=gpu_err)
end

function fhs_plaquette_berry(
        H::SparseH, G_csc::SparseMatrixCSC{Float64, Int},
        Q20::Matrix{ComplexF64}, Q22::Matrix{ComplexF64}, crank_op::Matrix{ComplexF64},
        C_seed::Matrix{ComplexF64}, l20::Float64, l22::Float64;
        dlam::Float64=2e-3)::Float64
    field(a, b) = -(a .* Q20 .+ b .* Q22 .+ crank_op)
    h = 0.5 * dlam
    s00 = solve_constrained_complex_slater(H, G_csc, field(l20 - h, l22 - h), C_seed)
    s10 = solve_constrained_complex_slater(H, G_csc, field(l20 + h, l22 - h), s00.C)
    s11 = solve_constrained_complex_slater(H, G_csc, field(l20 + h, l22 + h), s10.C)
    s01 = solve_constrained_complex_slater(H, G_csc, field(l20 - h, l22 + h), s11.C)
    U01 = det(s00.C' * s10.C)
    U12 = det(s10.C' * s11.C)
    U23 = det(s11.C' * s01.C)
    U30 = det(s01.C' * s00.C)
    return -angle(U01 * U12 * U23 * U30) / (dlam^2)
end

# ---------------------------------------------------------------------------
# 2. Exact Bitmask Slater-Determinant CI Assembly (40Ca-core fp space)
# ---------------------------------------------------------------------------

@inline function parity_between(det::UInt64, p::Int, q::Int)::Float64
    p == q && return 1.0
    lo, hi = p < q ? (p, q) : (q, p)
    # bits strictly between lo and hi (1-indexed -> bit pos lo-1 .. hi-1)
    mask = ((UInt64(1) << (hi - 1)) - UInt64(1)) & ~((UInt64(1) << lo) - UInt64(1))
    return isodd(count_ones(det & mask)) ? -1.0 : 1.0
end

@inline function bit_positions(x::UInt64)::Vector{Int}
    occ = Int[]
    sizehint!(occ, count_ones(x))
    w = x
    while w != UInt64(0)
        b = trailing_zeros(w) + 1
        push!(occ, b)
        w &= w - UInt64(1)
    end
    return occ
end

@inline function occ_count_below(det::UInt64, p::Int)::Int
    mask = (UInt64(1) << (p - 1)) - UInt64(1)
    return count_ones(det & mask)
end

function build_ci_one_body(dets::Vector{UInt64}, Op::Matrix{ComplexF64})::Matrix{ComplexF64}
    D = length(dets)
    N = size(Op, 1)
    M = zeros(ComplexF64, D, D)
    det_map = Dict{UInt64, Int}(d => i for (i, d) in enumerate(dets))
    # Precompute nonzero one-body entries
    nz_pairs = Tuple{Int, Int, ComplexF64}[]
    @inbounds for q in 1:N, p in 1:N
        v = Op[p, q]
        abs(v) > 1e-13 && push!(nz_pairs, (p, q, v))
    end
    @inbounds for j in 1:D
        dj = dets[j]
        occ_j = bit_positions(dj)
        # Diagonal
        diag_val = zero(ComplexF64)
        for p in occ_j
            diag_val += Op[p, p]
        end
        M[j, j] = diag_val
        # Off-diagonal (p != q, q in dj, p not in dj)
        for (p, q, v) in nz_pairs
            p == q && continue
            qb = UInt64(1) << (q - 1)
            pb = UInt64(1) << (p - 1)
            if (dj & qb) != UInt64(0) && (dj & pb) == UInt64(0)
                di = (dj & ~qb) | pb
                i = get(det_map, di, 0)
                if i != 0
                    sgn = parity_between(dj, p, q)
                    M[i, j] += sgn * v
                end
            end
        end
    end
    return 0.5 .* (M .+ M')
end

function build_ci_hamiltonian(dets::Vector{UInt64}, spe::Vector{Float64}, V::Array{Float64, 4})::Matrix{Float64}
    D = length(dets)
    H = zeros(Float64, D, D)
    det_map = Dict{UInt64, Int}(d => i for (i, d) in enumerate(dets))
    N = length(spe)

    # Pre-index nonzero canonical 2-body pairs (r < s) -> vector of (p, q, <pq|V|rs>_A) with p < q
    two_body_from_rs = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int, Float64}}}()
    @inbounds for r in 1:N, s in (r + 1):N
        lst = Tuple{Int, Int, Float64}[]
        for p in 1:N, q in (p + 1):N
            v = V[p, q, r, s]
            abs(v) > 1e-13 && push!(lst, (p, q, v))
        end
        !isempty(lst) && (two_body_from_rs[(r, s)] = lst)
    end

    @inbounds for j in 1:D
        dj = dets[j]
        occ_j = bit_positions(dj)
        n_occ = length(occ_j)

        # Diagonal
        e_diag = 0.0
        for idx_a in 1:n_occ
            pa = occ_j[idx_a]
            e_diag += spe[pa]
            for idx_b in (idx_a + 1):n_occ
                pb = occ_j[idx_b]
                e_diag += V[pa, pb, pa, pb]
            end
        end
        H[j, j] = e_diag

        # 1-body transitions from 2-body operator: c_p^dag c_r^dag c_r c_q
        for q in occ_j
            qb = UInt64(1) << (q - 1)
            for p in 1:N
                (dj & (UInt64(1) << (p - 1))) != UInt64(0) && continue
                di = (dj & ~qb) | (UInt64(1) << (p - 1))
                i = get(det_map, di, 0)
                i <= j && continue
                val = 0.0
                for r in occ_j
                    r == q && continue
                    val += V[p, r, q, r]
                end
                if abs(val) > 1e-13
                    sgn = parity_between(dj, p, q)
                    me = sgn * val
                    H[i, j] += me
                    H[j, i] += me
                end
            end
        end

        # 2-body transitions: (r < s) in occ_j -> (p < q) not in occ_j
        for idx_r in 1:n_occ
            r = occ_j[idx_r]
            rb = UInt64(1) << (r - 1)
            for idx_s in (idx_r + 1):n_occ
                s = occ_j[idx_s]
                lst = get(two_body_from_rs, (r, s), nothing)
                lst === nothing && continue
                sb = UInt64(1) << (s - 1)
                d_rem = dj & ~rb & ~sb
                # Sign for c_s c_r |dj> (r < s): c_r removes r (below(dj,r)), then c_s sees below(dj,s) - 1
                sgn_ann = iseven(occ_count_below(dj, s) + occ_count_below(dj, r)) ? -1.0 : 1.0
                for (p, q, v) in lst
                    pb = UInt64(1) << (p - 1)
                    qb = UInt64(1) << (q - 1)
                    ((dj & pb) != UInt64(0) || (dj & qb) != UInt64(0)) && continue
                    di = d_rem | pb | qb
                    i = get(det_map, di, 0)
                    i <= j && continue
                    # Creation c_p^dag c_q^dag |d_rem> = (-1)^{n_below(d_rem, q) + n_below(d_rem | q, p)}
                    # Since p < q, n_below(d_rem | q, p) = n_below(d_rem, p)
                    sgn_cre = isodd(occ_count_below(d_rem, q) + occ_count_below(d_rem, p)) ? -1.0 : 1.0
                    me = sgn_ann * sgn_cre * v
                    H[i, j] += me
                    H[j, i] += me
                end
            end
        end
    end
    return 0.5 .* (H .+ H')
end

# ---------------------------------------------------------------------------
# 3. Brody Distribution & Adjacent-Gap Ratio <r> Diagnostics
# ---------------------------------------------------------------------------

function adjacent_r_ratios(evals::Vector{Float64}; drop_edges::Int=2)::Vector{Float64}
    e = sort(evals)
    if length(e) > 2 * drop_edges + 6
        e = e[(1 + drop_edges):(end - drop_edges)]
    end
    spacings = diff(e)
    rs = Float64[]
    sizehint!(rs, max(0, length(spacings) - 1))
    @inbounds for i in 1:(length(spacings) - 1)
        s1 = spacings[i]
        s2 = spacings[i + 1]
        mx = max(s1, s2)
        mx > 1e-10 && push!(rs, min(s1, s2) / mx)
    end
    return rs
end

function unfold_spacings(evals::Vector{Float64}; win::Int=10)::Vector{Float64}
    e = sort(evals)
    n = length(e)
    n < 6 && return Float64[]
    d = diff(e)
    # Local density unfolding via symmetric moving window average
    u = similar(d)
    @inbounds for i in eachindex(d)
        lo = max(1, i - win)
        hi = min(length(d), i + win)
        loc_mean = sum(@view d[lo:hi]) / (hi - lo + 1)
        u[i] = loc_mean > 1e-12 ? d[i] / loc_mean : 1.0
    end
    return filter(x -> x > 1e-7, u)
end

function fit_brody_mle(spacings::Vector{Float64})::Float64
    isempty(spacings) && return 0.0
    s = copy(spacings)
    s ./= (sum(s) / length(s))
    n = length(s)
    loglik(beta) = begin
        a = gamma_approx((beta + 2.0) / (beta + 1.0))^(beta + 1.0)
        ll = n * (log(beta + 1.0) + log(a))
        @inbounds for x in s
            ll += beta * log(x) - a * (x^(beta + 1.0))
        end
        return ll
    end
    best_b = 0.0
    best_ll = -Inf
    for b in 0.0:0.01:1.3
        ll = loglik(b)
        if ll > best_ll
            best_ll = ll
            best_b = b
        end
    end
    return best_b
end

# Exact Lanczos Gamma approximation (15-digit Float64) without extra dependencies
function gamma_approx(z::Float64)::Float64
    p = (
        676.5203681218851, -1259.1392167224028, 771.32342877765313,
        -176.61502916214059, 12.507343278686905, -0.13857109526572012,
        9.9843695780195716e-6, 1.5056327351493116e-7,
    )
    if z < 0.5
        return pi / (sin(pi * z) * gamma_approx(1.0 - z))
    end
    zz = z - 1.0
    x = 0.99999999999980993
    for (idx, c) in enumerate(p)
        x += c / (zz + idx)
    end
    t = zz + 7.5
    return sqrt(2.0 * pi) * (t^(zz + 0.5)) * exp(-t) * x
end

# Exact spin-symmetry signature R_y = exp(-i * pi * Jy) eigenvalues for D_{2h} / cranked sectors
function project_hermitian_sector(H::AbstractMatrix{<:Number}, SymOp::AbstractMatrix{<:Number}, target_eval::Float64; tol::Float64=1e-6)
    F = eigen(Hermitian(0.5 .* (SymOp .+ SymOp')))
    idx = findall(v -> abs(v - target_eval) < tol, F.values)
    V = F.vectors[:, idx]
    H_proj = V' * H * V
    return 0.5 .* (H_proj .+ H_proj'), V
end

# ---------------------------------------------------------------------------
# 4. Main Execution
# ---------------------------------------------------------------------------

function main()
    BLAS.set_num_threads(2)
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("64Ge (40Ca core, fp+0g9/2) Triaxial QGT + Berry Curvature & Brody/AZ RMT Crossover")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    rho_3n = ComplexF64.(real.(deserialize(joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_3n_rho.jls"))))
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    G_csc = build_fock_spmv(H)
    Jops = build_J_operators(data)
    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20_op = ComplexF64.(real.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]')))
    Q22_op = ComplexF64.(real.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                                       (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])')))
    Jy_op = ComplexF64.(Jops.Jy)

    C_seed0 = solve_constrained_octupole_slater(
        H, zeros(60, 60), extract_slater_orbitals(real.(rho_3n), 24), 0.0; n_iter=150)
    @assert norm(fock_spmv(H, G_csc, C_seed0 * C_seed0') - slater_fock_matrix_complex(H, C_seed0 * C_seed0')) < 1e-12

    # -----------------------------------------------------------------------
    # Part A: QGT Metric & Berry Curvature on Triaxial (lambda20, lambda22) Surface
    # -----------------------------------------------------------------------
    grid_pts = [
        ("GS_tri",  +0.04, +0.04),
        ("Pro",     +0.18, -0.09),
        ("Tri_mid", +0.06, +0.10),
        ("Tri_max", +0.04, +0.25),
        ("Obl",     -0.22, +0.12),
    ]

    zero_crank = zeros(ComplexF64, 60, 60)
    logline("\n--- Part A1: T-Invariant Triaxial QGT (omega = 0.0 MeV) ---")
    max_omega_static = 0.0
    min_rs_static = Inf
    E_static = Float64[]
    tr_static = Float64[]
    for (lbl, l20, l22) in grid_pts
        res = qgt_at_point(H, G_csc, Q20_op, Q22_op, zero_crank, C_seed0, l20, l22;
                           h_fd=2e-3, gpu_check=(lbl == "GS_tri"))
        max_omega_static = max(max_omega_static, abs(res.omega12))
        min_rs_static = min(min_rs_static, res.rs_margin)
        push!(E_static, res.E_hf)
        push!(tr_static, res.g11 + res.g22)
        logline(@sprintf("  %-8s (l20=%+5.2f,l22=%+5.2f): E_HF=%9.4f | g=(%6.2f,%+6.2f,%6.2f) | |Omega|=%9.2e | det_g=%8.3f | gap=%5.3f | grad=%8.2e",
                         lbl, l20, l22, res.E_hf, res.g11, res.g12, res.g22,
                         abs(res.omega12), res.det_g, res.gap, res.max_grad))
        if lbl == "GS_tri"
            logline(@sprintf("    GB10 Ozaki-II CRT GPU D_1 error (120x120 doubled-real) = %.3e", res.gpu_err))
            @assert res.gpu_err < 1e-11
        end
        @assert res.max_grad < 1e-6
        @assert abs(res.omega12) < 1e-8
        @assert res.rs_margin >= -1e-10
        @assert res.tr_margin >= -1e-10
    end
    e_split_span = maximum(E_static) - minimum(E_static)
    logline(@sprintf("  Static checks: max|Omega_12|=%.3e < 1e-8, min(det g - Omega^2/4)=%.4f, HF span=%.3f MeV, mean Tr(g)=%.2f",
                     max_omega_static, min_rs_static, e_split_span, sum(tr_static) / length(tr_static)))

    # 1D planar cranking check: antiunitary T*R_x protects Omega_12 = 0
    planar_1d = 0.60 .* Jy_op
    res_1d = qgt_at_point(H, G_csc, Q20_op, Q22_op, planar_1d, C_seed0, +0.06, +0.10; h_fd=2e-3)
    logline(@sprintf("  [Symmetry Guard] 1D planar cranking (0.60*Jy) at Tri_mid: |Omega_12|=%.3e (T*R_x protects Class AI)",
                     abs(res_1d.omega12)))
    @assert abs(res_1d.omega12) < 1e-6

    Jx_op = ComplexF64.(Jops.Jx)
    Jz_op = ComplexF64.(Jops.Jz)
    crank_tac = 0.25 .* Jx_op .+ 0.30 .* Jy_op .+ 0.20 .* Jz_op
    logline("\n--- Part A2: 3D Tilted-Axis Chiral Cranking QGT (omega = (0.25, 0.30, 0.20) MeV) ---")
    max_abs_omega = 0.0
    min_rs_crank = Inf
    min_tr_crank = Inf
    max_eta_rs = 0.0
    fhs_diff = 0.0
    for (lbl, l20, l22) in grid_pts
        res = qgt_at_point(H, G_csc, Q20_op, Q22_op, crank_tac, C_seed0, l20, l22;
                           h_fd=2e-3, gpu_check=(lbl == "Tri_mid"))
        max_abs_omega = max(max_abs_omega, abs(res.omega12))
        min_rs_crank = min(min_rs_crank, res.rs_margin)
        min_tr_crank = min(min_tr_crank, res.tr_margin)
        max_eta_rs = max(max_eta_rs, res.eta_rs)
        logline(@sprintf("  %-8s (l20=%+5.2f,l22=%+5.2f): E_R=%9.4f | g=(%6.2f,%+6.2f,%6.2f) | Omega=%+8.4f | RS_margin=%7.3f | eta_RS=%.4f | gap=%5.3f",
                         lbl, l20, l22, res.E_routh, res.g11, res.g12, res.g22,
                         res.omega12, res.rs_margin, res.eta_rs, res.gap))
        if lbl == "Tri_mid"
            omega_fhs = fhs_plaquette_berry(H, G_csc, Q20_op, Q22_op, crank_tac, res.C, l20, l22; dlam=2e-3)
            fhs_diff = abs(res.omega12 - omega_fhs)
            logline(@sprintf("    FHS gauge-invariant plaquette cross-check at Tri_mid: Omega_QGT=%+.5f vs Omega_FHS=%+.5f (|diff|=%.3e)",
                             res.omega12, omega_fhs, fhs_diff))
            logline(@sprintf("    GB10 Ozaki-II CRT GPU D_1 error (120x120 doubled-real) = %.3e", res.gpu_err))
            @assert res.gpu_err < 1e-11
            @assert fhs_diff / max(1.0, abs(res.omega12)) < 2e-3
        end
        @assert res.rs_margin >= -1e-10
        @assert res.tr_margin >= -1e-10
        @assert 0.0 <= res.eta_rs <= 1.0 + 1e-9
    end
    @assert max_abs_omega > 1e-2 "Expected non-trivial Berry curvature under 3D TAC"
    logline(@sprintf("  Cranked checks: max|Omega_12|=%.4f, min(det g - Omega^2/4)=%.4f >= 0, min(Tr g - |Omega|)=%.4f >= 0, max eta_RS=%.4f",
                     max_abs_omega, min_rs_crank, min_tr_crank, max_eta_rs))

    # -----------------------------------------------------------------------
    # Part B1: Excitation-Energy Brody / GOE Crossover in Fixed J^pi Sectors
    #          Full fp (0f7/2 + 1p3/2 -> 0f5/2 + 1p1/2) M=0, pi=+1 (dim=1479)
    # -----------------------------------------------------------------------
    logline("\n--- Part B1: 64Ge Exact CI (M=0, pi=+1, full fp 0p0h+1p1h+2p2h) Excitation-Energy RMT Crossover ---")
    p_o_fp = findall(i -> data.morbs[i].orbit in (1, 2), 1:60)
    p_v_fp = findall(i -> data.morbs[i].orbit in (3, 4), 1:60)
    n_o_fp = findall(i -> data.morbs[i].orbit in (6, 7), 1:60)
    n_v_fp = findall(i -> data.morbs[i].orbit in (8, 9), 1:60)
    m2 = [m.m2 for m in data.morbs]

    base_fp = UInt64(0)
    for i in p_o_fp; base_fp |= (UInt64(1) << (i - 1)); end
    for i in n_o_fp; base_fp |= (UInt64(1) << (i - 1)); end
    dets_fp = UInt64[base_fp]
    for (ho, vi) in ((p_o_fp, p_v_fp), (n_o_fp, n_v_fp)), h in ho, p in vi
        m2[p] - m2[h] == 0 && push!(dets_fp, (base_fp & ~(UInt64(1) << (h - 1))) | (UInt64(1) << (p - 1)))
    end
    for (ho, vi) in ((p_o_fp, p_v_fp), (n_o_fp, n_v_fp))
        for hi in 1:length(ho), hj in (hi + 1):length(ho), pi in 1:length(vi), pj in (pi + 1):length(vi)
            h1, h2, p1, p2 = ho[hi], ho[hj], vi[pi], vi[pj]
            if m2[p1] + m2[p2] - m2[h1] - m2[h2] == 0
                push!(dets_fp, (base_fp & ~(UInt64(1) << (h1 - 1)) & ~(UInt64(1) << (h2 - 1))) |
                               (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1)))
            end
        end
    end
    for hp in p_o_fp, pp in p_v_fp, hn in n_o_fp, pn in n_v_fp
        if (m2[pp] - m2[hp]) + (m2[pn] - m2[hn]) == 0
            push!(dets_fp, (base_fp & ~(UInt64(1) << (hp - 1)) & ~(UInt64(1) << (hn - 1))) |
                           (UInt64(1) << (pp - 1)) | (UInt64(1) << (pn - 1)))
        end
    end
    dets_fp = unique(dets_fp)
    D_fp = length(dets_fp)
    H_fp = build_ci_hamiltonian(dets_fp, data.spe, data.V)
    @assert norm(H_fp - H_fp') < 1e-12

    # Exact J^2 matrix via one-body Jx, Jy, Jz on the M=0 basis:
    # Since M=0 basis is closed under all 1-body J_a (a in x,y,z), J^2 = Jx^2 + Jy^2 + Jz^2
    #Wait: Jx, Jy map M=0 -> M=+-1! Use J_2 = J_a on all-M, OR compute J^2 directly via 2-body
    # J^2 = sum_i j_i(j_i+1) + 2 sum_{i<j} (j_i . j_j) inside M=0!
    # Wait: even simpler, build 2-body J^2 operator as V_{J2}[p,q,r,s] inside M=0, exact to 1e-14!
    Jx_1b = ComplexF64.(Jops.Jx); Jy_1b = ComplexF64.(Jops.Jy); Jz_1b = ComplexF64.(Jops.Jz)
    spe_J2 = Float64[0.25 * m.j2 * (m.j2 + 2) for m in data.morbs]
    V_J2 = zeros(Float64, 60, 60, 60, 60)
    @inbounds for q in 1:60, p in 1:60, s in 1:60, r in 1:60
        # Antisymmetrized 2*(j1 . j2) = 2 * (Jx_pr Jx_qs + Jy_pr Jy_qs + Jz_pr Jz_qs - exch)
        val_dir = real(2.0 * (Jx_1b[p, r] * Jx_1b[q, s] + Jy_1b[p, r] * Jy_1b[q, s] + Jz_1b[p, r] * Jz_1b[q, s]))
        val_exc = real(2.0 * (Jx_1b[p, s] * Jx_1b[q, r] + Jy_1b[p, s] * Jy_1b[q, r] + Jz_1b[p, s] * Jz_1b[q, r]))
        v = val_dir - val_exc
        abs(v) > 1e-13 && (V_J2[p, q, r, s] = v)
    end
    J2_fp = build_ci_hamiltonian(dets_fp, spe_J2, V_J2)
    comm_err_J2 = norm(H_fp * J2_fp - J2_fp * H_fp) / max(1.0, norm(H_fp))
    logline(@sprintf("  CI Basis dim = %d | ||[H_CI, J^2]|| / ||H_CI|| = %.3e", D_fp, comm_err_J2))
    @assert comm_err_J2 < 1e-10

    # GPU Ozaki-II CRT cross-check on D_fp x D_fp H_fp^2
    H2_cpu = H_fp * H_fp
    d_Hfp = CuArray(H_fp)
    d_H2  = CUDA.zeros(Float64, D_fp, D_fp)
    Ozaki2CRT.crt_dgemm!(d_H2, d_Hfp, d_Hfp; num_moduli=16)
    CUDA.synchronize()
    h2_gpu_err = norm(Array(d_H2) - H2_cpu) / max(1.0, norm(H2_cpu))
    logline(@sprintf("  GB10 Ozaki-II CRT %dx%d H_CI^2 rel_err = %.3e", D_fp, D_fp, h2_gpu_err))
    @assert h2_gpu_err < 1e-12

    eig_J2 = eigen(Symmetric(J2_fp))
    low_r = Float64[]; mid_r = Float64[]; high_r = Float64[]; all_r = Float64[]
    low_s = Float64[]; mid_s = Float64[]; high_s = Float64[]; all_s = Float64[]
    E0_gs = minimum(eigen(Symmetric(H_fp)).values)
    for Jval in (0, 2, 4, 6)
        target = Float64(Jval * (Jval + 1))
        idx_J = findall(v -> abs(v - target) < 1e-4, eig_J2.values)
        VJ = eig_J2.vectors[:, idx_J]
        HJ = Symmetric(VJ' * H_fp * VJ)
        evals_J = eigen(HJ).values
        dimJ = length(evals_J)
        rs_J = adjacent_r_ratios(evals_J; drop_edges=2)
        sp_J = unfold_spacings(evals_J; win=10)
        mean_rJ = sum(rs_J) / length(rs_J)
        betaJ = fit_brody_mle(sp_J)
        logline(@sprintf("    Sector J^pi = %d^+ : dim=%4d | Ex=[%5.2f, %5.2f] MeV | <r>=%.4f | Brody beta=%.2f",
                         Jval, dimJ, evals_J[1] - E0_gs, evals_J[end] - E0_gs, mean_rJ, betaJ))
        # Partition interior levels by tercile of excitation energy inside each fixed J sector
        if length(evals_J) >= 30
            m = length(evals_J)
            t1 = m ÷ 3
            t2 = (2 * m) ÷ 3
            e_low  = evals_J[1:t1]
            e_mid  = evals_J[(t1 + 1):t2]
            e_high = evals_J[(t2 + 1):end]
            append!(low_r,  adjacent_r_ratios(e_low;  drop_edges=1))
            append!(mid_r,  adjacent_r_ratios(e_mid;  drop_edges=1))
            append!(high_r, adjacent_r_ratios(e_high; drop_edges=1))
            append!(all_r,  rs_J)
            append!(low_s,  unfold_spacings(e_low;  win=6))
            append!(mid_s,  unfold_spacings(e_mid;  win=6))
            append!(high_s, unfold_spacings(e_high; win=6))
            append!(all_s,  sp_J)
        end
    end
    r_low  = sum(low_r)  / length(low_r)
    r_mid  = sum(mid_r)  / length(mid_r)
    r_high = sum(high_r) / length(high_r)
    r_all  = sum(all_r)  / length(all_r)
    b_low  = fit_brody_mle(low_s)
    b_mid  = fit_brody_mle(mid_s)
    b_high = fit_brody_mle(high_s)
    b_all  = fit_brody_mle(all_s)
    logline("  Excitation-energy Brody / RMT crossover (pooled pure J^+ sectors, reference Poisson=0.3863, GOE=0.5307):")
    logline(@sprintf("    Low  E_x tercile (n=%3d): <r> = %.4f | Brody beta = %.2f", length(low_r),  r_low,  b_low))
    logline(@sprintf("    Mid  E_x tercile (n=%3d): <r> = %.4f | Brody beta = %.2f", length(mid_r),  r_mid,  b_mid))
    logline(@sprintf("    High E_x tercile (n=%3d): <r> = %.4f | Brody beta = %.2f", length(high_r), r_high, b_high))
    logline(@sprintf("    Full pure-J bulk (n=%3d): <r> = %.4f | Brody beta = %.2f", length(all_r),  r_all,  b_all))
    @assert 0.45 <= r_all <= 0.58 "Expected GOE-regime <r> in fixed-J sectors, got $r_all"
    @assert r_mid >= r_low - 0.04 || r_high >= r_low - 0.04

    # -----------------------------------------------------------------------
    # Part B2: Altland-Zirnbauer Cartan Class AI (GOE) -> Class A (GUE)
    #          on the SAME 64Ge valence CI space (even-M R_z = +1, dim=717)
    # -----------------------------------------------------------------------
    logline("\n--- Part B2: Altland-Zirnbauer Cartan Crossover (Class AI GOE -> Class A GUE) ---")
    p_core_c = UInt64(0)
    for i in 1:60
        data.morbs[i].orbit in (1, 6) && (p_core_c |= (UInt64(1) << (i - 1)))
    end
    p_o_c = findall(i -> data.morbs[i].orbit == 2, 1:60)
    p_v_c = findall(i -> data.morbs[i].orbit in (3, 4), 1:60)
    n_o_c = findall(i -> data.morbs[i].orbit == 7, 1:60)
    n_v_c = findall(i -> data.morbs[i].orbit in (8, 9), 1:60)
    base_c = p_core_c
    for i in p_o_c; base_c |= (UInt64(1) << (i - 1)); end
    for i in n_o_c; base_c |= (UInt64(1) << (i - 1)); end
    dets_all = UInt64[base_c]
    for (ho, vi) in ((p_o_c, p_v_c), (n_o_c, n_v_c)), h in ho, p in vi
        push!(dets_all, (base_c & ~(UInt64(1) << (h - 1))) | (UInt64(1) << (p - 1)))
    end
    for (ho, vi) in ((p_o_c, p_v_c), (n_o_c, n_v_c))
        for hi in 1:length(ho), hj in (hi + 1):length(ho), pi in 1:length(vi), pj in (pi + 1):length(vi)
            h1, h2, p1, p2 = ho[hi], ho[hj], vi[pi], vi[pj]
            push!(dets_all, (base_c & ~(UInt64(1) << (h1 - 1)) & ~(UInt64(1) << (h2 - 1))) |
                            (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1)))
        end
    end
    for hp in p_o_c, pp in p_v_c, hn in n_o_c, pn in n_v_c
        push!(dets_all, (base_c & ~(UInt64(1) << (hp - 1)) & ~(UInt64(1) << (hn - 1))) |
                        (UInt64(1) << (pp - 1)) | (UInt64(1) << (pn - 1)))
    end
    dets_all = unique(dets_all)
    # Use full 1425-state valence space? First test R_z = +1 (even M/2? M2 divisible by 4 -> M is even -> 717 states),
    # and for 3D TAC break all R_x, R_y, R_z inside the full 1425-state pi=+1 valence space!
    # Check even-M count:
    dets_evenM = filter(d -> (sum(m2[p] for p in bit_positions(d)) ÷ 2) % 2 == 0, dets_all)
    D_all = length(dets_all)
    D_evM = length(dets_evenM)

    H_all  = ComplexF64.(build_ci_hamiltonian(dets_all, data.spe, data.V))
    Q20_ci = build_ci_one_body(dets_all, Q20_op)
    Q22_ci = build_ci_one_body(dets_all, Q22_op)
    Jx_ci  = build_ci_one_body(dets_all, Jx_1b)
    Jy_ci  = build_ci_one_body(dets_all, Jy_1b)
    Jz_ci  = build_ci_one_body(dets_all, Jz_1b)

    # Signature R_y = cos(pi Jy) = real symmetric involution (since all states have integer J and Jy has integer eigenvalues)
    # Actually exp(-i pi Jy): build directly on dets_all via eigendecomposition of Jy_ci
    eig_Jy = eigen(Hermitian(Jy_ci))
    Ry_op = eig_Jy.vectors * Diagonal(cos.(pi .* real.(eig_Jy.values))) * eig_Jy.vectors'
    Ry_op = ComplexF64.(0.5 .* (Ry_op .+ Ry_op'))
    # R_z on integer-M determinants is diagonal: (-1)^M
    Rz_diag = Float64[isodd(sum(m2[p] for p in bit_positions(d)) ÷ 2) ? -1.0 : 1.0 for d in dets_all]
    Rz_op = ComplexF64.(Diagonal(Rz_diag))
    @assert norm(Ry_op * Ry_op - I) < 1e-10
    @assert norm(Rz_op * Rz_op - I) < 1e-10
    @assert norm(Ry_op * Rz_op - Rz_op * Ry_op) < 1e-10

    # Triaxial field strength matching deformed 64Ge (~1.5 MeV scale)
    H_tri = H_all .- 0.25 .* Q20_ci .- 0.18 .* Q22_ci
    H_tri = 0.5 .* (H_tri .+ H_tri')

    # Regime 1: Static triaxial D_{2h} irrep (pi=+1, R_z=+1, R_y=+1) -> Class AI (GOE)
    H_rzp, V_rzp = project_hermitian_sector(H_tri, Rz_op, +1.0)
    Ry_in_rzp = V_rzp' * Ry_op * V_rzp
    H_d2h_pp, _ = project_hermitian_sector(H_rzp, Ry_in_rzp, +1.0)
    ev_d2h = eigen(Hermitian(H_d2h_pp)).values
    rs_d2h = adjacent_r_ratios(ev_d2h; drop_edges=8)
    r_d2h = sum(rs_d2h) / length(rs_d2h)
    b_d2h = fit_brody_mle(unfold_spacings(ev_d2h[9:(end - 8)]))

    # Regime 2: 1D principal-axis cranking (-omega_y Jy) in fixed (pi=+1, R_y=+1) sector
    # Preserves antiunitary T * R_x (squares to +1) -> remains Class AI (GOE) despite real-imaginary mixing!
    H_1d = H_tri .- 0.65 .* Jy_ci
    H_1d_ryp, _ = project_hermitian_sector(H_1d, Ry_op, +1.0)
    ev_1d = eigen(Hermitian(H_1d_ryp)).values
    rs_1d = adjacent_r_ratios(ev_1d; drop_edges=12)
    r_1d = sum(rs_1d) / length(rs_1d)
    b_1d = fit_brody_mle(unfold_spacings(ev_1d[13:(end - 12)]))

    # Regime 3: 3D Tilted-Axis Chiral Cranking (-wx Jx - wy Jy - wz Jz) on full pi=+1 space (dim=1425)
    # Breaks T, R_x, R_y, R_z and every T*R_k antiunitary symmetry -> true Class A (GUE, <r> ~ 0.5996)
    H_tac = H_tri .- 0.55 .* Jx_ci .- 0.65 .* Jy_ci .- 0.45 .* Jz_ci
    H_tac = 0.5 .* (H_tac .+ H_tac')
    ev_tac = eigen(Hermitian(H_tac)).values
    rs_tac = adjacent_r_ratios(ev_tac; drop_edges=25)
    r_tac = sum(rs_tac) / length(rs_tac)
    b_tac = fit_brody_mle(unfold_spacings(ev_tac[26:(end - 25)]))

    logline(@sprintf("  Valence CI space: all-M dim=%d (even-M dim=%d)", D_all, D_evM))
    logline(@sprintf("  [Class AI] Triaxial D_{2h} (Rz=+1,Ry=+1) dim=%3d : <r> = %.4f | Brody beta = %.2f  (GOE=0.5307)",
                     size(H_d2h_pp, 1), r_d2h, b_d2h))
    logline(@sprintf("  [Class AI] 1D Cranking -wy*Jy (Ry=+1)    dim=%3d : <r> = %.4f | Brody beta = %.2f  (T*Rx intact -> GOE)",
                     size(H_1d_ryp, 1), r_1d, b_1d))
    logline(@sprintf("  [Class A ] 3D TAC (-wxJx-wyJy-wzJz)      dim=%4d: <r> = %.4f | Brody beta = %.2f  (GUE=0.5996)",
                     D_all, r_tac, b_tac))

    @assert 0.48 <= r_d2h <= 0.57 "Expected GOE Class AI in D2h irrep, got $r_d2h"
    @assert 0.48 <= r_1d  <= 0.57 "Expected GOE Class AI under 1D cranking (T*Rx), got $r_1d"
    @assert r_tac >= 0.57 && r_tac > r_d2h + 0.03 "Expected Class A GUE shift under 3D TAC, got r_tac=$r_tac vs r_d2h=$r_d2h"

    dt = time() - t0
    logline(@sprintf("\nElapsed: %.2f s", dt))
    logline("ALL_GE64_QGT_BERRY_RMT_CHECKS_PASSED")

    mkpath(dirname(REPORT_PATH))
    open(REPORT_PATH, "w") do io
        for ln in lines
            println(io, ln)
        end
    end
    println("Wrote report -> ", REPORT_PATH)
end

main()
