#!/usr/bin/env julia
#=
Wigner SU(4) Exterior Algebra, Klein Quadric, Dikin-BKM Warm-Start & Triaxial D2 PRM
Unified Verification Suite on NVIDIA GB10
======================================================================================

Verifies Contracts A, B, C, and D across 3 integrated suites:
  Suite 1: Lambda^k(R^4) Exterior Algebra (1,4,6,4,1), 16x16 Hodge Star,
           Klein Quadric 6 = 3_{T=1} (+) 3_{T=0}, and SU(4) Casimir (0, 15/4, 5, 9).
  Suite 2: GPU Ozaki2CRT Algebraic Mirror Map, Fermi-Dirac Bregman-Legendre Duality,
           and Warm-Started Dikin-DIIS NL3+TMR 3x3 Patches (16O, 40Ca, 64Ge = 27 nuclei).
  Suite 3: Real-Symmetric D2 Triaxial PRM Verification (k = 0, 1, 2), Complex-to-Real
           Isomorphism, Hodge -kappa Duality, 66As I1_sq -> I2_sq Flip, and 68Se Grade +2.
=#

using CUDA
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "dirac_walecka_tmr_separable_rhb_gb10.jl"))
include(joinpath(@__DIR__, "prm_3x3_patch_ge64_gb10.jl"))
include(joinpath(@__DIR__, "five_graded_bohr_mottelson_simulator.jl"))

const VERIFY_REPORT_PATH = joinpath(@__DIR__, "runs", "wigner_su4_klein_dikin_prm_verify_report.txt")

# ======================================================================================
# Suite 1: Lambda^k(R^4) Exterior Algebra, Hodge Star, Klein Quadric & SU(4) Casimir
# ======================================================================================

function build_ext4_basis()
    blades = NTuple{N, Int} where N
    basis = Vector{Vector{Int}}()
    grades = Int[]
    # Ordered by grade k = 0..4, lexicographically within each grade:
    # k=2 matches (01, 02, 03, 12, 13, 23) <-> (12, 13, 14, 23, 24, 34)
    for k in 0:4
        if k == 0
            push!(basis, Int[])
            push!(grades, 0)
        elseif k == 1
            for a in 1:4
                push!(basis, [a]); push!(grades, 1)
            end
        elseif k == 2
            for a in 1:4, b in (a + 1):4
                push!(basis, [a, b]); push!(grades, 2)
            end
        elseif k == 3
            for a in 1:4, b in (a + 1):4, c in (b + 1):4
                push!(basis, [a, b, c]); push!(grades, 3)
            end
        else
            push!(basis, [1, 2, 3, 4]); push!(grades, 4)
        end
    end
    idx_map = Dict{Vector{Int}, Int}(b => i for (i, b) in enumerate(basis))
    return (; basis, grades, idx_map)
end

function inversion_parity(a::Vector{Int}, b::Vector{Int})::Float64
    inv = 0
    for x in a, y in b
        if x > y
            inv += 1
        end
    end
    return iseven(inv) ? 1.0 : -1.0
end

function wedge_ext4(ext, u::AbstractVector{Float64}, v::AbstractVector{Float64})::Vector{Float64}
    out = zeros(Float64, 16)
    @inbounds for i in 1:16
        ui = u[i]
        abs(ui) == 0.0 && continue
        bi = ext.basis[i]
        for j in 1:16
            vj = v[j]
            abs(vj) == 0.0 && continue
            bj = ext.basis[j]
            any(x -> x in bj, bi) && continue
            sgn = inversion_parity(bi, bj)
            merged = sort(vcat(bi, bj))
            idx = ext.idx_map[merged]
            out[idx] += sgn * ui * vj
        end
    end
    return out
end

function build_hodge_star4(ext)::Matrix{Float64}
    S = zeros(Float64, 16, 16)
    for j in 1:16
        bj = ext.basis[j]
        bc = [x for x in 1:4 if !(x in bj)]
        i = ext.idx_map[bc]
        S[i, j] = inversion_parity(bj, bc)
    end
    return S
end

const HODGE_EUCLIDEAN_6 = [
    0.0  0.0  0.0  0.0  0.0  1.0;
    0.0  0.0  0.0  0.0 -1.0  0.0;
    0.0  0.0  0.0  1.0  0.0  0.0;
    0.0  0.0  1.0  0.0  0.0  0.0;
    0.0 -1.0  0.0  0.0  0.0  0.0;
    1.0  0.0  0.0  0.0  0.0  0.0;
]

plucker_line(x::AbstractVector{Float64}, y::AbstractVector{Float64}) = Float64[
    x[1] * y[2] - x[2] * y[1],
    x[1] * y[3] - x[3] * y[1],
    x[1] * y[4] - x[4] * y[1],
    x[2] * y[3] - x[3] * y[2],
    x[2] * y[4] - x[4] * y[2],
    x[3] * y[4] - x[4] * y[3],
]

klein_Q(p::AbstractVector{Float64}) = p[1] * p[6] - p[2] * p[5] + p[3] * p[4]
self_dual3(p::AbstractVector{Float64}) = Float64[p[1] + p[6], p[2] - p[5], p[3] + p[4]]
anti_self_dual3(p::AbstractVector{Float64}) = Float64[p[1] - p[6], p[2] + p[5], p[3] - p[4]]

wigner_casimir_formula(P::Real, Pp::Real, Ppp::Real) =
    Float64(P) * (Float64(P) + 4.0) + Float64(Pp) * (Float64(Pp) + 2.0) + Float64(Ppp)^2

function run_suite1(logline::Function, rng::AbstractRNG)
    logline("\n==========================================================================================")
    logline("[Suite 1] Lambda^k(R^4) Exterior Algebra, Hodge Star, Klein Quadric & SU(4) Casimir")
    logline("==========================================================================================")

    ext = build_ext4_basis()
    counts = [count(==(k), ext.grades) for k in 0:4]
    @assert counts == [1, 4, 6, 4, 1] "Expected (1,4,6,4,1) exterior dimensions, got $counts"
    @assert sum(counts) == 16

    star = build_hodge_star4(ext)
    star2 = star * star
    max_star2_err = 0.0
    for k in 0:4
        idx = findall(==(k), ext.grades)
        expected = ((-1.0)^(k * (4 - k))) .* Matrix{Float64}(I, length(idx), length(idx))
        err_k = norm(star2[idx, idx] - expected)
        max_star2_err = max(max_star2_err, err_k)
    end
    idx2 = findall(==(2), ext.grades)
    star2_diff = norm(star[idx2, idx2] - HODGE_EUCLIDEAN_6)

    # Wedge-Hodge inner product: e_S ^ (*e_T) = delta_{S,T} e_{1234}
    max_inner_err = 0.0
    for k in 0:4
        idx = findall(==(k), ext.grades)
        for a in idx, b in idx
            ea = zeros(16); ea[a] = 1.0
            eb = zeros(16); eb[b] = 1.0
            w = wedge_ext4(ext, ea, star * eb)
            expected_vol = (a == b) ? 1.0 : 0.0
            max_inner_err = max(max_inner_err, abs(w[16] - expected_vol), norm(w[1:15]))
        end
    end
    @assert max_star2_err < 1e-14 && star2_diff < 1e-14 && max_inner_err < 1e-14

    # 6 = 3_{T=1} (+) 3_{T=0} orthogonal projectors
    I6 = Matrix{Float64}(I, 6, 6)
    P_T1 = 0.5 .* (I6 .+ HODGE_EUCLIDEAN_6)
    P_T0 = 0.5 .* (I6 .- HODGE_EUCLIDEAN_6)
    proj_err = max(
        norm(P_T1 - P_T1'),
        norm(P_T0 - P_T0'),
        norm(P_T1 * P_T1 - P_T1),
        norm(P_T0 * P_T0 - P_T0),
        norm(P_T1 * P_T0),
        norm(P_T1 + P_T0 - I6),
        abs(tr(P_T1) - 3.0),
        abs(tr(P_T0) - 3.0),
        norm(HODGE_EUCLIDEAN_6 * P_T1 - P_T1),
        norm(HODGE_EUCLIDEAN_6 * P_T0 + P_T0),
    )
    @assert proj_err < 1e-14

    logline(@sprintf("  Exterior dims=%s (sum=16) | star^2 err=%.2e | star|_2 err=%.2e | wedge-Hodge err=%.2e | P_{T=1}/P_{T=0} proj_err=%.2e",
                     string(Tuple(counts)), max_star2_err, star2_diff, max_inner_err, proj_err))

    # Klein quadric & Plucker relations across 20 random vectors
    max_klein_line = 0.0
    max_wedge_sq_line = 0.0
    max_wedge_klein = 0.0
    max_sd_split = 0.0
    for _ in 1:20
        x = randn(rng, 4)
        y = randn(rng, 4)
        vx = zeros(16); vx[2:5] .= x
        vy = zeros(16); vy[2:5] .= y
        xy = wedge_ext4(ext, vx, vy)
        pl = plucker_line(x, y)
        @assert norm(xy[idx2] - pl) < 1e-14
        max_klein_line = max(max_klein_line, abs(klein_Q(pl)))
        max_wedge_sq_line = max(max_wedge_sq_line, norm(wedge_ext4(ext, xy, xy)))

        p = randn(rng, 6)
        vp = zeros(16); vp[idx2] .= p
        wpp = wedge_ext4(ext, vp, vp)
        max_wedge_klein = max(max_wedge_klein, abs(wpp[16] - 2.0 * klein_Q(p)), norm(wpp[1:15]))
        sd_diff = abs(4.0 * klein_Q(p) - (sum(abs2, self_dual3(p)) - sum(abs2, anti_self_dual3(p))))
        max_sd_split = max(max_sd_split, sd_diff)
    end
    @assert max_klein_line < 1e-14 && max_wedge_sq_line < 1e-14
    @assert max_wedge_klein < 1e-14 && max_sd_split < 1e-13
    logline(@sprintf("  Klein Quadric: max|Q(x^y)|=%.2e | max||(x^y)^(x^y)||=%.2e | max|p^p - 2Q|=%.2e | max|4Q-(||p+||^2-||p-||^2)|=%.2e",
                     max_klein_line, max_wedge_sq_line, max_wedge_klein, max_sd_split))

    # Explicit SU(4) Casimir C2 on C^4 (spin x isospin) and C^4 (x) C^4 = 6_A (+) 10_S
    I2 = Matrix{ComplexF64}(I, 2, 2)
    paulis = Matrix{ComplexF64}[
        [0.0 1.0; 1.0 0.0],
        [0.0 -1.0im; 1.0im 0.0],
        [1.0 0.0; 0.0 -1.0],
    ]
    gens1 = Matrix{ComplexF64}[]
    for a in 1:3
        push!(gens1, 0.5 .* kron(paulis[a], I2))
        push!(gens1, 0.5 .* kron(I2, paulis[a]))
    end
    for a in 1:3, b in 1:3
        push!(gens1, 0.5 .* kron(paulis[a], paulis[b]))
    end
    @assert length(gens1) == 15

    I4 = Matrix{ComplexF64}(I, 4, 4)
    C2_1 = sum(G * G for G in gens1)
    C2_1bar = sum((-conj(G)) * (-conj(G)) for G in gens1)
    err_c1 = norm(C2_1 - (15.0 / 4.0) .* I4)
    err_c3 = norm(C2_1bar - (15.0 / 4.0) .* I4)

    # Two-nucleon space C^4 x C^4 = 16D
    gens2 = [kron(G, I4) + kron(I4, G) for G in gens1]
    C2_2 = sum(G * G for G in gens2)
    SWAP = zeros(ComplexF64, 16, 16)
    for i in 1:4, j in 1:4
        SWAP[(i - 1) * 4 + j, (j - 1) * 4 + i] = 1.0
    end
    I16 = Matrix{ComplexF64}(I, 16, 16)
    P_6A = 0.5 .* (I16 .- SWAP)
    P_10S = 0.5 .* (I16 .+ SWAP)
    err_6A = norm(C2_2 * P_6A - 5.0 .* P_6A)
    err_10S = norm(C2_2 * P_10S - 9.0 .* P_10S)

    # Verify 6_A = 3_{S=0,T=1} (+) 3_{S=1,T=0} projector split
    # Tensor order is (s1, t1, s2, t2) -> swap spin vs swap isospin
    SWAP_S = zeros(ComplexF64, 16, 16)
    SWAP_T = zeros(ComplexF64, 16, 16)
    for s1 in 1:2, t1 in 1:2, s2 in 1:2, t2 in 1:2
        row = ((s1 - 1) * 2 + t1 - 1) * 4 + ((s2 - 1) * 2 + t2)
        col_S = ((s2 - 1) * 2 + t1 - 1) * 4 + ((s1 - 1) * 2 + t2)
        col_T = ((s1 - 1) * 2 + t2 - 1) * 4 + ((s2 - 1) * 2 + t1)
        SWAP_S[row, col_S] = 1.0
        SWAP_T[row, col_T] = 1.0
    end
    P_3_T1 = 0.25 .* (I16 .- SWAP_S) * (I16 .+ SWAP_T)  # S=0, T=1
    P_3_T0 = 0.25 .* (I16 .+ SWAP_S) * (I16 .- SWAP_T)  # S=1, T=0
    err_6A_split = max(
        norm(P_3_T1 + P_3_T0 - P_6A),
        norm(P_3_T1 * P_3_T0),
        abs(real(tr(P_3_T1)) - 3.0),
        abs(real(tr(P_3_T0)) - 3.0),
        norm(C2_2 * P_3_T1 - 5.0 .* P_3_T1),
        norm(C2_2 * P_3_T0 - 5.0 .* P_3_T0),
    )

    c2_formula_errs = max(
        abs(wigner_casimir_formula(0, 0, 0) - 0.0),
        abs(wigner_casimir_formula(0.5, 0.5, 0.5) - 15.0 / 4.0),
        abs(wigner_casimir_formula(1, 0, 0) - 5.0),
        abs(wigner_casimir_formula(1, 1, 1) - 9.0),
    )
    @assert max(err_c1, err_c3, err_6A, err_10S, err_6A_split, c2_formula_errs) < 1e-13

    logline(@sprintf("  SU(4) Casimir (0, 15/4, 5, 9): err_4=%.2e, err_4bar=%.2e, err_6A=%.2e, err_10S=%.2e, 6A=3_T1(+)3_T0 err=%.2e",
                     err_c1, err_c3, err_6A, err_10S, err_6A_split))
    logline("  [PASS] Suite 1 verified.")
end

# ======================================================================================
# Suite 2: GPU Ozaki2CRT Mirror Map, Bregman-Legendre Duality & Warm-Start 3x3 Patches
# ======================================================================================

function gpu_crt_mul_64(A::Matrix{Float64}, B::Matrix{Float64})
    d = size(A, 1)
    p = max(64, d)
    Ap = zeros(Float64, p, p); Bp = zeros(Float64, p, p)
    Ap[1:d, 1:d] .= A; Bp[1:d, 1:d] .= B
    dA = CuMatrix{Float64}(Ap); dB = CuMatrix{Float64}(Bp); dC = CUDA.zeros(Float64, p, p)
    Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=15)
    CUDA.synchronize()
    return Array(dC)[1:d, 1:d]
end

function algebraic_mirror_map_ozaki_gpu(theta::Matrix{Float64})
    n = size(theta, 1)
    Id = Matrix{Float64}(I, n, n)
    A = 4.0 .* Id .+ gpu_crt_mul_64(theta, theta)
    A = 0.5 .* (A .+ A')
    c = max(4.0, opnorm(A, Inf))
    Y = A ./ c
    Z = copy(Id)
    for _ in 1:18
        ZY = gpu_crt_mul_64(Z, Y)
        T = 0.5 .* (3.0 .* Id .- ZY)
        Y = gpu_crt_mul_64(Y, T)
        Z = gpu_crt_mul_64(T, Z)
        Y = 0.5 .* (Y .+ Y')
        Z = 0.5 .* (Z .+ Z')
        norm(gpu_crt_mul_64(Y, Y) .- A ./ c) < 1e-13 && break
    end
    M = 2.0 .* Id .+ sqrt(c) .* Y
    cm = opnorm(M, Inf)
    X = M ./ (cm * cm)
    for _ in 1:24
        MX = gpu_crt_mul_64(M, X)
        X = gpu_crt_mul_64(X, 2.0 .* Id .- MX)
        X = 0.5 .* (X .+ X')
        norm(MX - Id) < 1e-13 && break
    end
    W = gpu_crt_mul_64(theta, X)
    W = 0.5 .* (W .+ W')
    R = 0.5 .* (Id .+ W)
    return 0.5 .* (R .+ R')
end

@inline fermi_occ(th::Float64) = th >= 0.0 ? 1.0 / (1.0 + exp(-th)) : exp(th) / (1.0 + exp(th))
@inline fermi_dual_scalar(th::Float64) = th > 0.0 ? th + log1p(exp(-th)) : log1p(exp(th))
@inline fermi_entropy_scalar(n::Float64) = n * log(n) + (1.0 - n) * log(1.0 - n)
@inline alg_mirror_scalar(th::Float64) = 0.5 * (1.0 + th / (2.0 + sqrt(4.0 + th * th)))

function bregman_phi(n1::AbstractVector{Float64}, n2::AbstractVector{Float64}, w::AbstractVector{Float64})
    s = 0.0
    @inbounds for i in eachindex(n1)
        a = n1[i]; b = n2[i]
        s += w[i] * (fermi_entropy_scalar(a) - fermi_entropy_scalar(b) - log(b / (1.0 - b)) * (a - b))
    end
    return s
end

function bregman_omega(th1::AbstractVector{Float64}, th2::AbstractVector{Float64}, w::AbstractVector{Float64})
    s = 0.0
    @inbounds for i in eachindex(th1)
        a = th1[i]; b = th2[i]
        s += w[i] * (fermi_dual_scalar(a) - fermi_dual_scalar(b) - fermi_occ(b) * (a - b))
    end
    return max(0.0, s)
end

function interp_1d_linear(x_src::Vector{Float64}, y_src::Vector{Float64}, x_dst::Vector{Float64})
    n_src = length(x_src)
    out = zeros(Float64, length(x_dst))
    @inbounds for k in eachindex(x_dst)
        x = x_dst[k]
        if x <= x_src[1]
            out[k] = y_src[1]
        elseif x >= x_src[n_src]
            out[k] = 0.0
        else
            hi = searchsortedfirst(x_src, x)
            lo = hi - 1
            t = (x - x_src[lo]) / (x_src[hi] - x_src[lo])
            out[k] = (1.0 - t) * y_src[lo] + t * y_src[hi]
        end
    end
    return out
end

"""
Non-mutating warm-startable spherical NL3+TMR RHB solver reusing `NL3`,
`build_channel_bases`, `build_tmr_moshinsky_tables`, `build_ho_meson_basis`,
`build_yukawa_kernel`, `build_coulomb_kernel`, and `solve_tmr_gap_equations`
from `dirac_walecka_tmr_separable_rhb_gb10.jl`.
"""
function solve_spherical_nl3_tmr_warm(Z::Int, N::Int;
                                      init_fields=nothing,
                                      N_ho::Int=14, N_quad::Int=140, NB::Int=24,
                                      max_kap::Int=6, tol::Float64=1e-7, max_iter::Int=240,
                                      use_dikin_diis::Bool=true, diis_m::Int=8)
    A = Z + N
    b = HBC / sqrt(NL3.M * 41.0 * A^(-1.0 / 3.0))
    rmax_use = max(24.0, 13.5 * b)
    xg, wg = gauss_legendre_unit(N_quad)
    rq = 0.5 * rmax_use .* (xg .+ 1.0)
    wq = 0.5 * rmax_use .* wg

    channels = build_channel_bases(rq, wq, b, N_ho, max_kap)
    max_l = maximum(ch.l for ch in channels)
    W_tables = build_tmr_moshinsky_tables(N_ho, max_l, b; a=A_TMR)
    Ncm = size(W_tables[1], 1)
    bos = build_ho_meson_basis(rq, wq, b / sqrt(2.0), NB)
    G_sig = build_yukawa_kernel(NL3.msig, bos, rq, wq)
    G_ome = build_yukawa_kernel(NL3.mome, bos, rq, wq)
    G_rho = build_yukawa_kernel(NL3.mrho, bos, rq, wq)
    G_cou = build_coulomb_kernel(rq, wq)

    R_ws = 1.24 * A^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))

    if init_fields === nothing
        sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
        ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
        rho_0 = zeros(Float64, N_quad)
        V_C   = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws
    else
        sig_t = interp_1d_linear(init_fields.rq, init_fields.sig_t, rq)
        ome_0 = interp_1d_linear(init_fields.rq, init_fields.ome_0, rq)
        rho_0 = interp_1d_linear(init_fields.rq, init_fields.rho_0, rq)
        scale_c = init_fields.Z > 0 ? (Float64(Z) / Float64(init_fields.Z)) : 1.0
        V_C   = scale_c .* interp_1d_linear(init_fields.rq, init_fields.V_C, rq)
    end

    dikin_w = sqrt.(wq .* (max.(ws, 0.05) .* (rq .^ 2) .+ 1.0))
    X_hist = Vector{Vector{Float64}}()
    R_hist = Vector{Vector{Float64}}()

    e_prev = 0.0
    etot = 0.0
    iters = 0
    rho_s_line = zeros(Float64, N_quad)
    rho_v_line = zeros(Float64, N_quad)
    rho_p_line = zeros(Float64, N_quad)
    rho_n_line = zeros(Float64, N_quad)
    gap_p = 0.0; gap_n = 0.0
    lambda_p = 0.0; lambda_n = 0.0
    max_schur = 0.0
    e_sp_p_init = Float64[]; e_sp_n_init = Float64[]
    e_sp_p_fin = Float64[]; om_p_fin = Float64[]
    e_sp_n_fin = Float64[]; om_n_fin = Float64[]

    min_iter_check = init_fields === nothing ? 10 : 2

    for it in 1:max_iter
        iters = it
        Sr     = -NL3.gsig * HBC .* sig_t
        Vome   =  NL3.gome * HBC .* ome_0
        Vrho_p =  NL3.grho * HBC .* rho_0
        Vrho_n = -Vrho_p
        Vp_tot = Vome .+ Vrho_p .+ V_C
        Vn_tot = Vome .+ Vrho_n

        function solve_species(V_r::Vector{Float64}, target_num::Int)
            all_e = Float64[]
            all_om = Float64[]
            all_l = Int[]
            cu_cols = Vector{Vector{Float64}}()
            u_cols = Vector{Vector{Float64}}()
            v_cols = Vector{Vector{Float64}}()
            sp_schur = 0.0

            for ch in channels
                M_eff_p =  (NL3.M .+ Sr .+ V_r)
                M_eff_m = -(NL3.M .+ Sr) .+ V_r
                H_uu = ch.UG' * ((wq .* M_eff_p) .* ch.UG)
                H_ll = ch.UF' * ((wq .* M_eff_m) .* ch.UF)
                H = 0.5 .* ([H_uu ch.T_ul'; ch.T_ul H_ll] .+ [H_uu ch.T_ul'; ch.T_ul H_ll]')
                F = eigen(Symmetric(H))
                om_ch = 0.5 * (ch.j2 + 1)
                for idx in findall(>(0.0), F.values)
                    ev = F.values[idx]
                    vec = F.vectors[:, idx]
                    cu = vec[1:ch.N_ho]
                    cl = vec[(ch.N_ho + 1):end]
                    sp_schur = max(sp_schur, norm(ch.T_ul * cu + (H_ll - ev * I) * cl))
                    push!(all_e, ev - NL3.M)
                    push!(all_om, om_ch)
                    push!(all_l, ch.l)
                    push!(cu_cols, cu)
                    push!(u_cols, ch.UG * cu)
                    push!(v_cols, ch.UF * cl)
                end
            end

            n_orb = length(all_e)
            U_mat = reduce(hcat, u_cols)
            V_mat = reduce(hcat, v_cols)
            W_mat = zeros(Float64, Ncm, n_orb)
            @inbounds for i in 1:n_orb
                Wl = W_tables[all_l[i] + 1]
                cu = cu_cols[i]
                tmp = reshape(reshape(Wl, Ncm * N_ho, N_ho) * cu, Ncm, N_ho)
                W_mat[:, i] .= tmp * cu
            end

            bcs = solve_tmr_gap_equations(all_e, all_om, W_mat, target_num)
            occ_weights = (2.0 .* all_om) .* bcs.occs
            line_s = zeros(Float64, N_quad)
            line_v = zeros(Float64, N_quad)
            e_sp_sum = 0.0
            @inbounds for i in 1:n_orb
                nw = occ_weights[i]
                nw <= 1e-14 && continue
                e_sp_sum += nw * all_e[i]
                for q in 1:N_quad
                    u2 = U_mat[q, i]^2
                    v2 = V_mat[q, i]^2
                    line_s[q] += nw * (u2 - v2)
                    line_v[q] += nw * (u2 + v2)
                end
            end
            return (line_s=line_s, line_v=line_v, e_sp=e_sp_sum, e_pair=bcs.e_pair,
                    avg_gap=bcs.avg_gap, lambda=bcs.lambda, max_schur=sp_schur,
                    all_e=all_e, all_om=all_om)
        end

        sp_p = solve_species(Vp_tot, Z)
        sp_n = solve_species(Vn_tot, N)
        if it == 1
            e_sp_p_init = copy(sp_p.all_e)
            e_sp_n_init = copy(sp_n.all_e)
        end
        e_sp_p_fin = sp_p.all_e; om_p_fin = sp_p.all_om
        e_sp_n_fin = sp_n.all_e; om_n_fin = sp_n.all_om
        gap_p = sp_p.avg_gap; gap_n = sp_n.avg_gap
        lambda_p = sp_p.lambda; lambda_n = sp_n.lambda
        max_schur = max(sp_p.max_schur, sp_n.max_schur)

        rho_s_line .= sp_p.line_s .+ sp_n.line_s
        rho_p_line .= sp_p.line_v
        rho_n_line .= sp_n.line_v
        rho_v_line .= rho_p_line .+ rho_n_line

        src_sig = NL3.gsig .* rho_s_line .+ (4.0 * pi .* (rq .^ 2)) .* (NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3))
        sig_new = G_sig * src_sig
        ome_new = G_ome * (NL3.gome .* rho_v_line)
        rho_new = G_rho * (NL3.grho .* (rho_p_line .- rho_n_line))
        VC_new  = G_cou * rho_p_line

        e_fields = -0.5 * sum(wq .* (Sr .* rho_s_line .+ Vome .* rho_v_line .+
                                     Vrho_p .* rho_p_line .+ Vrho_n .* rho_n_line .+
                                     V_C .* rho_p_line))
        e_nonlin = HBC * sum(wq .* (4.0 * pi .* (rq .^ 2)) .*
                             ((1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .- 0.25 * NL3.g3 .* (sig_t .^ 4)))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        field_diff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf),
                         norm(rho_new .- rho_0, Inf), norm(VC_new .- V_C, Inf) / 100.0)
        ediff = abs(etot - e_prev)

        if it >= min_iter_check && ediff < tol && field_diff < 1e-5
            break
        end
        e_prev = etot

        if use_dikin_diis
            x_cur = vcat(sig_t, ome_0, rho_0, V_C ./ 100.0)
            x_new = vcat(sig_new, ome_new, rho_new, VC_new ./ 100.0)
            f_raw = x_new .- x_cur
            dw4 = vcat(dikin_w, dikin_w, dikin_w, dikin_w)
            r_cur = dw4 .* f_raw
            push!(X_hist, x_cur)
            push!(R_hist, r_cur)
            if length(X_hist) > diis_m
                popfirst!(X_hist); popfirst!(R_hist)
            end
            k_hist = length(X_hist) - 1
            if k_hist >= 1
                dR = hcat([R_hist[end] .- R_hist[i] for i in 1:k_hist]...)
                dX = hcat([X_hist[end] .- X_hist[i] for i in 1:k_hist]...)
                G_and = dR' * dR
                sc = max(1e-18, tr(G_and) / k_hist)
                gamma = (G_and + (1e-4 * sc) .* I(k_hist)) \ (dR' * R_hist[end])
                f_bar = f_raw .- (dR ./ dw4) * gamma
                x_bar = X_hist[end] .- dX * gamma
                x_ext = x_bar .+ 0.35 .* f_bar
            else
                x_ext = x_cur .+ 0.35 .* f_raw
            end
            nq = N_quad
            sig_t .= x_ext[1:nq]
            ome_0 .= x_ext[(nq + 1):(2 * nq)]
            rho_0 .= x_ext[(2 * nq + 1):(3 * nq)]
            V_C   .= 100.0 .* x_ext[(3 * nq + 1):(4 * nq)]
        else
            mix = it <= 6 ? 0.25 : 0.35
            @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
            @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
            @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
            @. V_C   = (1.0 - mix) * V_C   + mix * VC_new
        end
    end

    int_rhop = sum(wq .* rho_p_line)
    int_rhon = sum(wq .* rho_n_line)
    int_rhos = sum(wq .* rho_s_line)
    rp_sq = sum(wq .* (rq .^ 2) .* rho_p_line) / int_rhop
    rn_sq = sum(wq .* (rq .^ 2) .* rho_n_line) / int_rhon
    r_ch = sqrt(rp_sq + 0.64)

    return (;
        Z, N, A, N_ho, iters, E_tot=etot, B_per_A=-etot / A,
        r_ch, r_skin=sqrt(rn_sq) - sqrt(rp_sq),
        gap_p, gap_n, lambda_p, lambda_n,
        int_rhos, int_rhop, int_rhon, max_schur,
        rq, sig_t, ome_0, rho_0, V_C,
        e_sp_p=e_sp_p_fin, om_p=om_p_fin,
        e_sp_n=e_sp_n_fin, om_n=om_n_fin,
        e_sp_p_init, e_sp_n_init,
    )
end

function solve_mu_target(energies::Vector{Float64}, omegas::Vector{Float64}, target::Int, T::Float64)
    lo = minimum(energies) - 40.0
    hi = maximum(energies) + 40.0
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        num = sum(2.0 * omegas[i] * fermi_occ(-(energies[i] - mid) / T) for i in eachindex(energies))
        if num < target
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

function run_suite2(logline::Function, rng::AbstractRNG)
    logline("\n==========================================================================================")
    logline("[Suite 2] GPU Ozaki2CRT Mirror Map, Bregman-Legendre Duality & Warm-Start 3x3 Patches")
    logline("==========================================================================================")

    # 2.1 Algebraic mirror map via GPU Ozaki2CRT
    has_gpu = Ozaki2CRT.has_gb10_ozaki2()
    @assert has_gpu "Expected functional GB10 CUDA + libozaki2_crt.so"
    logline("  CUDA device: $(CUDA.name(CUDA.device())) | Ozaki2CRT GPU active = $has_gpu")

    n_mat = 64
    Id = Matrix{Float64}(I, n_mat, n_mat)
    for theta_norm in (5.0, 25.0)
        M0 = randn(rng, Float64, n_mat, n_mat)
        th = 0.5 .* (M0 .+ M0')
        th .*= (theta_norm / opnorm(th, 2))
        R_gpu = algebraic_mirror_map_ozaki_gpu(th)
        inv_res = norm((inv(Id - R_gpu) - inv(R_gpu)) - th) / norm(th)
        F_th = eigen(Symmetric(th))
        w_ref = F_th.values ./ (2.0 .+ sqrt.(4.0 .+ F_th.values .^ 2))
        R_ref = F_th.vectors * Diagonal(0.5 .* (1.0 .+ w_ref)) * F_th.vectors'
        spec_err = norm(R_gpu - R_ref) / norm(R_ref)
        lmin, lmax = eigmin(Symmetric(R_gpu)), eigmax(Symmetric(R_gpu))
        logline(@sprintf("  Ozaki2CRT Mirror Map ||theta||=%4.1f: spec=[%.4f, %.4f], inv_res=%.2e, vs_eigen=%.2e",
                         theta_norm, lmin, lmax, inv_res, spec_err))
        @assert 0.0 < lmin && lmax < 1.0
        @assert inv_res < 1e-11 && spec_err < 1e-12
    end

    # 2.2 Fermi-Dirac Fenchel-Young, Bregman-Legendre duality, and 1/8 bound
    max_fy_err = 0.0
    max_breg_dual_err = 0.0
    max_quad_excess = 0.0
    max_alg_scalar_err = 0.0
    w_unit = ones(Float64, 32)
    for _ in 1:25
        th1 = 1.5 .* randn(rng, 32)
        th2 = 1.5 .* randn(rng, 32)
        n1 = fermi_occ.(th1)
        n2 = fermi_occ.(th2)
        fy = abs(sum(fermi_entropy_scalar.(n1) .+ fermi_dual_scalar.(th1) .- th1 .* n1))
        max_fy_err = max(max_fy_err, fy)
        dphi = bregman_phi(n1, n2, w_unit)
        domg = bregman_omega(th2, th1, w_unit)
        max_breg_dual_err = max(max_breg_dual_err, abs(dphi - domg))
        domg_fwd = bregman_omega(th1, th2, w_unit)
        quad_rhs = 0.125 * sum(abs2, th1 .- th2)
        max_quad_excess = max(max_quad_excess, domg_fwd - quad_rhs)
        for th in th1
            m = alg_mirror_scalar(th)
            @assert 0.0 < m < 1.0
            max_alg_scalar_err = max(max_alg_scalar_err, abs((1.0 / (1.0 - m) - 1.0 / m) - th))
        end
    end
    logline(@sprintf("  Legendre-Bregman: Fenchel-Young=%.2e | D_Phi-D_Omega=%.2e | max(D_Omega - 1/8||dth||^2)=%.2e | alg_scalar=%.2e",
                     max_fy_err, max_breg_dual_err, max_quad_excess, max_alg_scalar_err))
    @assert max_fy_err < 1e-13 && max_breg_dual_err < 1e-12
    @assert max_quad_excess <= 1e-14 && max_alg_scalar_err < 1e-13

    # 2.3 Warm-started 3x3 patches across 16O, 40Ca, 64Ge (27 nuclei total)
    patches = [
        ("16O",  8,  8),
        ("40Ca", 20, 20),
        ("64Ge", 32, 32),
    ]
    T_bkm = 1.0
    total_cold_iters = 0
    total_warm_iters = 0
    total_cold_time = 0.0
    total_warm_time = 0.0

    for (pname, Z0, N0) in patches
        logline(@sprintf("\n  --- 3x3 Patch %s (Z0=%d, N0=%d, dZ,dN in {0,1,2}) ---", pname, Z0, N0))
        t_c0 = time()
        core_cold = solve_spherical_nl3_tmr_warm(Z0, N0; init_fields=nothing, N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-7, max_iter=240)
        dt_c0 = time() - t_c0
        core_fields = (rq=core_cold.rq, sig_t=core_cold.sig_t, ome_0=core_cold.ome_0, rho_0=core_cold.rho_0, V_C=core_cold.V_C, Z=Z0, N=N0)

        E_mat = zeros(Float64, 3, 3)
        for dz in 0:2, dn in 0:2
            Z = Z0 + dz; N = N0 + dn
            t_c = time()
            rc = (dz == 0 && dn == 0) ? core_cold : solve_spherical_nl3_tmr_warm(Z, N; init_fields=nothing, N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-7, max_iter=240)
            dt_c = (dz == 0 && dn == 0) ? dt_c0 : (time() - t_c)

            t_w = time()
            rw = solve_spherical_nl3_tmr_warm(Z, N; init_fields=core_fields, N_ho=14, N_quad=140, NB=24, max_kap=6, tol=1e-7, max_iter=240)
            dt_w = time() - t_w

            total_cold_iters += rc.iters
            total_warm_iters += rw.iters
            total_cold_time += dt_c
            total_warm_time += dt_w
            E_mat[dz + 1, dn + 1] = rw.E_tot

            dE = abs(rw.E_tot - rc.E_tot)
            @assert dE < 1e-5 "Energy mismatch on ($Z,$N): |E_warm - E_cold| = $dE"
            @assert abs(rw.int_rhop - Z) < 1e-6 "Proton number error on ($Z,$N): $(rw.int_rhop)"
            @assert abs(rw.int_rhon - N) < 1e-6 "Neutron number error on ($Z,$N): $(rw.int_rhon)"

            # (mu_p, mu_n) monotonicity check on converged spectrum
            mu_grid_p = collect((rw.lambda_p - 6.0):0.5:(rw.lambda_p + 6.0))
            mu_grid_n = collect((rw.lambda_n - 6.0):0.5:(rw.lambda_n + 6.0))
            Np_vals = [sum(2.0 * rw.om_p[i] * fermi_occ(-(rw.e_sp_p[i] - mp) / T_bkm) for i in eachindex(rw.e_sp_p)) for mp in mu_grid_p]
            Nn_vals = [sum(2.0 * rw.om_n[i] * fermi_occ(-(rw.e_sp_n[i] - mn) / T_bkm) for i in eachindex(rw.e_sp_n)) for mn in mu_grid_n]
            @assert all(diff(Np_vals) .> 0.0) "N_p(mu_p) failed strict monotonicity on ($Z,$N)"
            @assert all(diff(Nn_vals) .> 0.0) "N_n(mu_n) failed strict monotonicity on ($Z,$N)"

            # D_warm < D_cold initial Bregman divergence check (T = 1.0 MeV)
            mu_p_star = solve_mu_target(rw.e_sp_p, rw.om_p, Z, T_bkm)
            mu_n_star = solve_mu_target(rw.e_sp_n, rw.om_n, N, T_bkm)
            th_star = vcat(-(rw.e_sp_p .- mu_p_star) ./ T_bkm, -(rw.e_sp_n .- mu_n_star) ./ T_bkm)
            th_cold = vcat(-(rc.e_sp_p_init .- mu_p_star) ./ T_bkm, -(rc.e_sp_n_init .- mu_n_star) ./ T_bkm)
            th_warm = vcat(-(rw.e_sp_p_init .- mu_p_star) ./ T_bkm, -(rw.e_sp_n_init .- mu_n_star) ./ T_bkm)
            w_deg = vcat(2.0 .* rw.om_p, 2.0 .* rw.om_n)

            D_cold = bregman_omega(th_star, th_cold, w_deg)
            D_warm = bregman_omega(th_star, th_warm, w_deg)
            quad_w = 0.125 * sum(w_deg[i] * (th_star[i] - th_warm[i])^2 for i in eachindex(w_deg))
            @assert D_warm < D_cold "Expected D_warm < D_cold on ($Z,$N): $D_warm vs $D_cold"
            @assert D_warm <= quad_w + 1e-12

            logline(@sprintf("    (Z=%2d,N=%2d): E=%9.4f MeV | |dE|=%.2e | iters %3d->%2d | D_BKM: %.3e -> %.3e",
                             Z, N, rw.E_tot, dE, rc.iters, rw.iters, D_cold, D_warm))
        end

        dv(i, j) = (E_mat[i + 2, j + 2] - E_mat[i + 2, j + 1]) - (E_mat[i + 1, j + 2] - E_mat[i + 1, j + 1])
        dv_sum = dv(0, 0) + dv(1, 0) + dv(0, 1) + dv(1, 1)
        alpha_q = E_mat[3, 3] - E_mat[3, 1] - E_mat[1, 3] + E_mat[1, 1]
        tel_err = abs(alpha_q - dv_sum)
        @assert tel_err < 1e-11 "4-tile deltaV_pn telescope error too large on $pname: $tel_err"
        logline(@sprintf("    %s 4-tile deltaV_pn sum = %+8.4f MeV | alphaQuartet = %+8.4f MeV | telescope_err = %.2e",
                         pname, dv_sum, alpha_q, tel_err))
    end

    logline(@sprintf("\n  27-Nucleus Warm-Start Summary: total iters %d -> %d (%.2fx), SCF time %.2fs -> %.2fs (%.2fx)",
                     total_cold_iters, total_warm_iters, total_cold_iters / total_warm_iters,
                     total_cold_time, total_warm_time, total_cold_time / total_warm_time))
    @assert total_warm_iters < total_cold_iters "Expected overall warm-start iteration reduction!"
    @assert total_warm_time < total_cold_time "Expected overall warm-start walltime speedup!"
    logline("  [PASS] Suite 2 verified.")
end

# ======================================================================================
# Suite 3: Real-Symmetric D2 Triaxial PRM Verification (k=0,1,2, Hodge -kappa, 68Se)
# ======================================================================================

function spin_ops_complex_explicit(j::Real)
    op = spin_ops_real(j)
    Jx = ComplexF64.(op.Jx)
    Jy = ComplexF64.(1.0im .* op.Jy_im)
    Jz = ComplexF64.(op.Jz)
    Jp = ComplexF64.(op.Jp)
    Pflip = ComplexF64.(op.Pflip)
    return (; Jx, Jy, Jz, Jp, Pflip, ms=op.ms, N=op.N)
end

function build_prm_1p_real_and_complex(I_tot::Real, j::Real;
                                       J0_inv::Float64=0.22, gamma_deg::Float64=27.6, kappa_def::Float64=0.12)
    γ = deg2rad(gamma_deg)
    A = [J0_inv / max(sin(γ - 2π * k / 3)^2, 1e-6) for k in 1:3]
    Iop = spin_ops_real(I_tot)
    Jop = spin_ops_real(j)
    II = Matrix{Float64}(I, Iop.N, Iop.N)
    IJ = Matrix{Float64}(I, Jop.N, Jop.N)

    # Real symmetric body-fixed Hamiltonian
    R1sq_r = kron(Iop.Jx^2, IJ) + kron(II, Jop.Jx^2) - 2.0 .* kron(Iop.Jx, Jop.Jx)
    R2sq_r = kron(-Iop.Jy_im^2, IJ) + kron(II, -Jop.Jy_im^2) - 2.0 .* kron(Iop.Jy_im, Jop.Jy_im)
    R3sq_r = kron(Iop.Jz^2, IJ) + kron(II, Jop.Jz^2) - 2.0 .* kron(Iop.Jz, Jop.Jz)
    j2 = j * (j + 1)
    hdef_r = kappa_def .* (cos(γ) .* (3.0 .* Jop.Jz^2 - j2 .* IJ) +
                           (0.5 * sqrt(3.0) * sin(γ)) .* (Jop.Jp^2 + (Jop.Jp')^2))
    H_real = A[1] .* R1sq_r + A[2] .* R2sq_r + A[3] .* R3sq_r + kron(II, hdef_r)

    # Complex Hermitian isomorphism: I_y = -i I_{y,im}, J_y = +i J_{y,im}
    Ioc = spin_ops_complex_explicit(I_tot)
    Joc = spin_ops_complex_explicit(j)
    Iyc = -ComplexF64.(1.0im .* Iop.Jy_im)
    Jyc = Joc.Jy
    IIc = Matrix{ComplexF64}(I, Ioc.N, Ioc.N)
    IJc = Matrix{ComplexF64}(I, Joc.N, Joc.N)
    R1sq_c = kron(Ioc.Jx^2, IJc) + kron(IIc, Joc.Jx^2) - 2.0 .* kron(Ioc.Jx, Joc.Jx)
    R2sq_c = kron(Iyc^2, IJc) + kron(IIc, Jyc^2) - 2.0 .* kron(Iyc, Jyc)
    R3sq_c = kron(Ioc.Jz^2, IJc) + kron(IIc, Joc.Jz^2) - 2.0 .* kron(Ioc.Jz, Joc.Jz)
    hdef_c = ComplexF64.(hdef_r)
    H_complex = A[1] .* R1sq_c + A[2] .* R2sq_c + A[3] .* R3sq_c + kron(IIc, hdef_c)

    # Full-space D2 symmetry generators R3(pi) and R1(pi)
    r3_diag = [iseven(round(Int, Iop.ms[iK] - Jop.ms[iO])) ? 1.0 : -1.0
               for iK in 1:Iop.N for iO in 1:Jop.N]
    R3_pi = Diagonal(r3_diag) |> Matrix
    sgn_R1 = isodd(round(Int, I_tot - j)) ? -1.0 : 1.0
    R1_pi = sgn_R1 .* kron(Iop.Pflip, Jop.Pflip)

    return (; H_real, H_complex, R3_pi, R1_pi, Iop, Jop)
end

function build_prm_2p_real_and_complex(I_tot::Real, j1::Real, j2::Real;
                                       J0_inv::Float64=0.22, gamma_deg::Float64=27.6,
                                       kappa1::Float64=0.12, kappa2::Float64=0.12, v_pn::Float64=-0.35)
    γ = deg2rad(gamma_deg)
    A = [J0_inv / max(sin(γ - 2π * k / 3)^2, 1e-6) for k in 1:3]
    Iop = spin_ops_real(I_tot)
    J1 = spin_ops_real(j1); J2 = spin_ops_real(j2)
    I1 = Matrix{Float64}(I, J1.N, J1.N)
    I2 = Matrix{Float64}(I, J2.N, J2.N)
    II = Matrix{Float64}(I, Iop.N, Iop.N)
    IJ = Matrix{Float64}(I, J1.N * J2.N, J1.N * J2.N)

    Jx = kron(J1.Jx, I2) + kron(I1, J2.Jx)
    Jy_im = kron(J1.Jy_im, I2) + kron(I1, J2.Jy_im)
    Jz = kron(J1.Jz, I2) + kron(I1, J2.Jz)
    R1sq_r = kron(Iop.Jx^2, IJ) + kron(II, Jx^2) - 2.0 .* kron(Iop.Jx, Jx)
    R2sq_r = kron(-Iop.Jy_im^2, IJ) + kron(II, -Jy_im^2) - 2.0 .* kron(Iop.Jy_im, Jy_im)
    R3sq_r = kron(Iop.Jz^2, IJ) + kron(II, Jz^2) - 2.0 .* kron(Iop.Jz, Jz)

    h1 = kappa1 .* (cos(γ) .* (3.0 .* J1.Jz^2 - j1 * (j1 + 1) .* I1) +
                    (0.5 * sqrt(3.0) * sin(γ)) .* (J1.Jp^2 + (J1.Jp')^2))
    h2 = kappa2 .* (cos(γ) .* (3.0 .* J2.Jz^2 - j2 * (j2 + 1) .* I2) +
                    (0.5 * sqrt(3.0) * sin(γ)) .* (J2.Jp^2 + (J2.Jp')^2))
    JdotJ = kron(J1.Jx, J2.Jx) - kron(J1.Jy_im, J2.Jy_im) + kron(J1.Jz, J2.Jz)
    hval_r = kron(h1, I2) + kron(I1, h2) + v_pn .* JdotJ
    H_real = A[1] .* R1sq_r + A[2] .* R2sq_r + A[3] .* R3sq_r + kron(II, hval_r)

    # Complex Hermitian lift with I_y = -i I_{y,im} and J_{a,y} = +i J_{a,y,im}
    Ioc = spin_ops_complex_explicit(I_tot)
    J1c = spin_ops_complex_explicit(j1); J2c = spin_ops_complex_explicit(j2)
    I1c = Matrix{ComplexF64}(I, J1c.N, J1c.N)
    I2c = Matrix{ComplexF64}(I, J2c.N, J2c.N)
    IIc = Matrix{ComplexF64}(I, Ioc.N, Ioc.N)
    IJc = Matrix{ComplexF64}(I, J1c.N * J2c.N, J1c.N * J2c.N)
    Iyc = -ComplexF64.(1.0im .* Iop.Jy_im)
    Jxc = kron(J1c.Jx, I2c) + kron(I1c, J2c.Jx)
    Jyc = kron(J1c.Jy, I2c) + kron(I1c, J2c.Jy)
    Jzc = kron(J1c.Jz, I2c) + kron(I1c, J2c.Jz)
    JdotJ_c = kron(J1c.Jx, J2c.Jx) + kron(J1c.Jy, J2c.Jy) + kron(J1c.Jz, J2c.Jz)
    R1sq_c = kron(Ioc.Jx^2, IJc) + kron(IIc, Jxc^2) - 2.0 .* kron(Ioc.Jx, Jxc)
    R2sq_c = kron(Iyc^2, IJc) + kron(IIc, Jyc^2) - 2.0 .* kron(Iyc, Jyc)
    R3sq_c = kron(Ioc.Jz^2, IJc) + kron(IIc, Jzc^2) - 2.0 .* kron(Ioc.Jz, Jzc)
    hval_c = kron(ComplexF64.(h1), I2c) + kron(I1c, ComplexF64.(h2)) + v_pn .* JdotJ_c
    H_complex = A[1] .* R1sq_c + A[2] .* R2sq_c + A[3] .* R3sq_c + kron(IIc, hval_c)

    ms_J = [J1.ms[i1] + J2.ms[i2] for i1 in 1:J1.N for i2 in 1:J2.N]
    r3_diag = [iseven(round(Int, Iop.ms[iK] - ms_J[iO])) ? 1.0 : -1.0
               for iK in 1:Iop.N for iO in eachindex(ms_J)]
    R3_pi = Diagonal(r3_diag) |> Matrix
    sgn_R1 = isodd(round(Int, I_tot - j1 - j2)) ? -1.0 : 1.0
    R1_pi = sgn_R1 .* kron(Iop.Pflip, kron(J1.Pflip, J2.Pflip))

    return (; H_real, H_complex, R3_pi, R1_pi)
end

function d2_complex_eigs(H_complex::Matrix{ComplexF64}, R3_pi::Matrix{Float64}, R1_pi::Matrix{Float64})
    keep = findall(i -> R3_pi[i, i] > 0.5, 1:size(R3_pi, 1))
    R1_sub = ComplexF64.(R1_pi[keep, keep])
    F_r1 = eigen(Hermitian(0.5 .* (R1_sub .+ R1_sub')))
    U_phys = F_r1.vectors[:, findall(λ -> λ > 0.5, F_r1.values)]
    H_sub = H_complex[keep, keep]
    return eigvals(Hermitian(0.5 .* (U_phys' * H_sub * U_phys .+ (U_phys' * H_sub * U_phys)')))
end

function run_suite3(logline::Function)
    logline("\n==========================================================================================")
    logline("[Suite 3] Real-Symmetric D2 Triaxial PRM Verification (k=0,1,2, Hodge -kappa, 68Se)")
    logline("==========================================================================================")

    gam = 27.6
    J0_inv = 0.22
    kappa_def = 0.12

    # 3.1 Complex-to-Real Isomorphism & D2 Commutation Checks (k=1 and k=2)
    b1 = build_prm_1p_real_and_complex(4.5, 4.5; J0_inv=J0_inv, gamma_deg=gam, kappa_def=kappa_def)
    iso_err_1 = norm(ComplexF64.(b1.H_real) - b1.H_complex)
    sym_err_1 = norm(b1.H_real - b1.H_real')
    c_r3_1 = norm(b1.H_real * b1.R3_pi - b1.R3_pi * b1.H_real)
    c_r1_1 = norm(b1.H_real * b1.R1_pi - b1.R1_pi * b1.H_real)
    @assert iso_err_1 < 1e-13 && sym_err_1 == 0.0 && c_r3_1 < 1e-13 && c_r1_1 < 1e-13

    b2 = build_prm_2p_real_and_complex(5.0, 4.5, 4.5; J0_inv=J0_inv, gamma_deg=gam, kappa1=kappa_def, kappa2=kappa_def, v_pn=-0.35)
    iso_err_2 = norm(ComplexF64.(b2.H_real) - b2.H_complex)
    sym_err_2 = norm(b2.H_real - b2.H_real')
    c_r3_2 = norm(b2.H_real * b2.R3_pi - b2.R3_pi * b2.H_real)
    c_r1_2 = norm(b2.H_real * b2.R1_pi - b2.R1_pi * b2.H_real)
    @assert iso_err_2 < 1e-13 && sym_err_2 == 0.0 && c_r3_2 < 1e-13 && c_r1_2 < 1e-13

    logline(@sprintf("  Complex->Real Isomorphism: k=1 ||Hr-Hc||=%.2e, ||Hr-Hr'||=%.1e, ||[H,R3]||=%.2e, ||[H,R1]||=%.2e",
                     iso_err_1, sym_err_1, c_r3_1, c_r1_1))
    logline(@sprintf("                             k=2 ||Hr-Hc||=%.2e, ||Hr-Hr'||=%.1e, ||[H,R3]||=%.2e, ||[H,R1]||=%.2e",
                     iso_err_2, sym_err_2, c_r3_2, c_r1_2))

    # 3.2 k=0 Core (64Ge, I = 0, 2, 3, 4)
    max_k0_eig_diff = 0.0
    e0_r = solve_triaxial_prm_1p(0, 0; J0_inv=J0_inv, gamma_deg=gam, kappa_def=0.0).energies[1]
    s2_r = solve_triaxial_prm_1p(2, 0; J0_inv=J0_inv, gamma_deg=gam, kappa_def=0.0)
    s3_r = solve_triaxial_prm_1p(3, 0; J0_inv=J0_inv, gamma_deg=gam, kappa_def=0.0)
    s4_r = solve_triaxial_prm_1p(4, 0; J0_inv=J0_inv, gamma_deg=gam, kappa_def=0.0)
    for (I_val, sol_r) in ((0, [e0_r]), (2, s2_r.energies), (3, s3_r.energies), (4, s4_r.energies))
        blk = build_prm_1p_real_and_complex(I_val, 0; J0_inv=J0_inv, gamma_deg=gam, kappa_def=0.0)
        e_c = d2_complex_eigs(blk.H_complex, blk.R3_pi, blk.R1_pi)
        max_k0_eig_diff = max(max_k0_eig_diff, maximum(abs, sol_r .- e_c))
    end
    @assert length(s2_r.energies) == 2 && length(s3_r.energies) == 1
    df_sum_err = abs((s2_r.energies[1] - e0_r) + (s2_r.energies[2] - e0_r) - (s3_r.energies[1] - e0_r))
    df_ratio = (s2_r.energies[2] - e0_r) / (s2_r.energies[1] - e0_r)
    @assert max_k0_eig_diff < 1e-12 && df_sum_err < 1e-12 && df_ratio >= 2.0
    logline(@sprintf("  [k=0 64Ge]: E(2_1+)=%.4f, E(2_2+)=%.4f, E(3_1+)=%.4f, E(4_1+)=%.4f | DF_sum_err=%.2e | E(2_2)/E(2_1)=%.4f | real-vs-complex=%.2e",
                     s2_r.energies[1] - e0_r, s2_r.energies[2] - e0_r, s3_r.energies[1] - e0_r, s4_r.energies[1] - e0_r,
                     df_sum_err, df_ratio, max_k0_eig_diff))

    # 3.3 k=1 Odd-A (65Ge/65As, 0g9/2) + R=0 singlet + Hodge -1 <-> +1 duality
    r_half = solve_triaxial_prm_1p(0.5, 0.5; J0_inv=J0_inv, gamma_deg=gam, kappa_def=kappa_def)
    @assert abs(r_half.energies[1]) < 1e-12
    max_k1_eig_diff = 0.0
    max_hodge_e_diff = 0.0
    max_hodge_ax_diff = 0.0
    logline("  [k=1 Odd-A 65Ge/65As (0g9/2) & Hodge (-1 <-> +1) Duality]:")
    e_92 = solve_triaxial_prm_1p(4.5, 4.5; J0_inv=J0_inv, gamma_deg=gam, kappa_def=kappa_def).energies[1]
    for I_val in (4.5, 5.5, 6.5, 7.5, 8.5, 10.5)
        sol_p = solve_triaxial_prm_1p(I_val, 4.5; J0_inv=J0_inv, gamma_deg=gam, kappa_def=+kappa_def)
        sol_m = solve_triaxial_prm_1p(I_val, 4.5; J0_inv=J0_inv, gamma_deg=60.0 - gam, kappa_def=-kappa_def)
        blk_p = build_prm_1p_real_and_complex(I_val, 4.5; J0_inv=J0_inv, gamma_deg=gam, kappa_def=+kappa_def)
        e_c = d2_complex_eigs(blk_p.H_complex, blk_p.R3_pi, blk_p.R1_pi)
        diff_rc = maximum(abs, sol_p.energies .- e_c)
        diff_he = maximum(abs, sol_p.energies .- sol_m.energies)
        ax_swap_err = max(
            abs(sol_p.yrast_axes.I1_sq - sol_m.yrast_axes.I1_sq),
            abs(sol_p.yrast_axes.I2_sq - sol_m.yrast_axes.I3_sq),
            abs(sol_p.yrast_axes.I3_sq - sol_m.yrast_axes.I2_sq),
        )
        max_k1_eig_diff = max(max_k1_eig_diff, diff_rc)
        max_hodge_e_diff = max(max_hodge_e_diff, diff_he)
        max_hodge_ax_diff = max(max_hodge_ax_diff, ax_swap_err)
        logline(@sprintf("    I=%4.1f+: Ex=%6.3f | <I^2>(+k,g)=(%5.2f,%5.2f,%5.2f) vs (-k,60-g)=(%5.2f,%5.2f,%5.2f) | dE_Hodge=%.2e",
                         I_val, sol_p.energies[1] - e_92,
                         sol_p.yrast_axes.I1_sq, sol_p.yrast_axes.I2_sq, sol_p.yrast_axes.I3_sq,
                         sol_m.yrast_axes.I1_sq, sol_m.yrast_axes.I2_sq, sol_m.yrast_axes.I3_sq,
                         diff_he))
    end
    @assert max_k1_eig_diff < 1e-12 && max_hodge_e_diff < 1e-12 && max_hodge_ax_diff < 1e-11

    # 3.4 k=2 Odd-Odd 66As (pi g9/2 x nu g9/2, I = 1+..13+) & I1_sq -> I2_sq flip
    logline("  [k=2 Odd-Odd 66As (pi g9/2 x nu g9/2, R1(pi) phase (-1)^(I-9))]:")
    max_k2_eig_diff = 0.0
    max_k2_rel_diff = 0.0
    e_ref2 = solve_triaxial_prm_2p(1, 4.5, 4.5; J0_inv=J0_inv, gamma_deg=gam).energies[1]
    i1_low = 0.0; i2_low = 0.0; i1_hi = 0.0; i2_hi = 0.0
    for I_val in (1, 3, 5, 7, 9, 11, 13)
        sol2 = solve_triaxial_prm_2p(I_val, 4.5, 4.5; J0_inv=J0_inv, gamma_deg=gam)
        blk2 = build_prm_2p_real_and_complex(I_val, 4.5, 4.5; J0_inv=J0_inv, gamma_deg=gam)
        e_c2 = d2_complex_eigs(blk2.H_complex, blk2.R3_pi, blk2.R1_pi)
        diff2 = maximum(abs, sol2.energies .- e_c2)
        rel2 = diff2 / max(1.0, maximum(abs, sol2.energies))
        max_k2_eig_diff = max(max_k2_eig_diff, diff2)
        max_k2_rel_diff = max(max_k2_rel_diff, rel2)
        ax = sol2.yrast_axes
        dom = ax.I2_sq > ax.I1_sq ? "SHORT (I2)" : "INTERMEDIATE (I1)"
        logline(@sprintf("    I=%2d+: Ex=%7.3f MeV | <I1^2,I2^2,I3^2>=(%6.2f,%6.2f,%6.2f) -> %-17s | real-vs-complex=%.2e (rel=%.2e)",
                         I_val, sol2.energies[1] - e_ref2, ax.I1_sq, ax.I2_sq, ax.I3_sq, dom, diff2, rel2))
        if I_val == 1; i1_low = ax.I1_sq; i2_low = ax.I2_sq; end
        if I_val == 11; i1_hi = ax.I1_sq; i2_hi = ax.I2_sq; end
    end
    @assert max_k2_eig_diff < 5e-12 && max_k2_rel_diff < 1e-12
    @assert i1_low > i2_low && i2_hi > i1_hi "Expected I1_sq (int) -> I2_sq (short) rotation-axis flip!"

    # 3.5 Grade +2 (68Se, gamma_alpha = 54 deg) perpendicular-axis max_two_smallest check
    pGe = FiveGradedBohrMottelson.CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 54.0, 0.45, 3.5)
    g_p2 = FiveGradedBohrMottelson.solve_grade_p2_alpha_doublet(6, pGe)
    γ_a = deg2rad(pGe.gamma_alpha)
    A_eff = [pGe.J0_inv / max(sin(γ_a - 2π * k / 3)^2, 1e-8) for k in 1:3]
    B_rot_safe = 0.5 * sum(sort(A_eff)[1:2])
    B_rot_naive_12 = 0.5 * (A_eff[1] + A_eff[2])
    @assert A_eff[2] > 5.0 * A_eff[1] && B_rot_safe < B_rot_naive_12
    p2_err = maximum(abs(st.E - (B_rot_safe * st.I * (st.I + 1) + (iseven(st.I) ? 0.0 : pGe.parity_split0 * exp(-st.I / pGe.I_parity_scale)))) for st in g_p2)
    @assert p2_err < 1e-12
    logline(@sprintf("  [Grade +2 68Se gamma_alpha=54 deg]: A_eff=(%.3f, %.3f, %.3f) | B_rot_safe=%.4f < B_naive12=%.4f | band_err=%.2e",
                     A_eff[1], A_eff[2], A_eff[3], B_rot_safe, B_rot_naive_12, p2_err))

    logline("  [PASS] Suite 3 verified.")
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    rng = MersenneTwister(20260419)
    logline("==========================================================================================")
    logline("Wigner SU(4) Exterior + Klein Quadric + Dikin-BKM Warm-Start + Triaxial D2 PRM Verify")
    logline("==========================================================================================")

    run_suite1(logline, rng)
    run_suite2(logline, rng)
    run_suite3(logline)

    logline(@sprintf("\nTotal Elapsed = %.2fs", time() - t0))
    logline("ALL_WIGNER_SU4_KLEIN_DIKIN_PRM_VERIFY_PASSED")
    mkpath(dirname(VERIFY_REPORT_PATH))
    write(VERIFY_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", VERIFY_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
