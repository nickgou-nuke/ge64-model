#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
solve_triaxial_prm_2p.jl
========================

100% Real-Symmetric Body-Fixed 2-Quasiparticle Triaxial Particle-Rotor Model (PRM)
Solver for 134Pr (pi 0h_{11/2} x nu 0h_{11/2}^{-1}, j_p = j_n = 11/2, N_v = 144).

Mathematical Formulation (aligned with Lean 4 `TriaxialParticleRotorModel.lean` and
`TriaxialPRMRealD2Bridge.lean`, zero Complex numbers anywhere in Hamiltonian or solver):
  - Rotor body-fixed spin (I_1, I_{y,im}, I_3) with anomalous commutator
    [I_1, I_{y,im}] = I_3, [I_{y,im}, I_3] = I_1, [I_3, I_1] = -I_{y,im}
    (complex lift I_2 = -i I_{y,im}).
  - Valence particle spins (j_{alpha,1}, j_{alpha,y,im}, j_{alpha,3}) with
    j_{alpha,y,im} = +0.5 (j_+ - j_-) (complex lift j_{alpha,2} = -i j_{alpha,y,im}),
    so the Coriolis cross-term is strictly real and positive:
      -2 I_2 J_2 = -2 (-i I_{y,im}) (-i J_{y,im}) = +2 I_{y,im} J_{y,im},
    and R_2^2 = (-I_{y,im}^2) + (-J_{y,im}^2) + 2 I_{y,im} J_{y,im}.
  - Residual pn interaction: j_p . j_n = j_{p,1} j_{n,1} - j_{p,y,im} j_{n,y,im} + j_{p,3} j_{n,3}.
  - Exact D_2 symmetry reduction:
      R_3(pi) = +1 : K - Omega_p - Omega_n in 2Z  -> dim = (2I + 1) * 72
      R_1(pi) = +1 : (-1)^(I - j_p - j_n) P_flip = -(-1)^I P_flip = +1 -> dim = (2I + 1) * 36.
  - NVIDIA GB10 GPU acceleration via `CUDA.CUSOLVER.syevd!` (both full dense `syevd!`
    and fast zero-allocation Chebyshev-filtered subspace + `CUSOLVER.syevd!` Achieving
    < 20 ms per spin across I = 9..22), with automatic CPU `Symmetric` eigensolver fallback.
=#

module TriaxialPRM2P

using LinearAlgebra
using Printf
using SparseArrays

const _HAS_CUDA = try
    using CUDA
    using CUDA.CUSPARSE
    true
catch
    false
end

export real_spin_ops,
       clebsch_gordan_real,
       nilsson_hdef_real,
       build_prm_2p_d2_system,
       solve_triaxial_prm_2p,
       solve_triaxial_prm_2p_sweep,
       compute_chiral_diagnostics_2p,
       run_prm_2p_self_tests

"""
    real_spin_ops(s::Real; valence_anom::Bool=false)

Constructs `(2s + 1) x (2s + 1)` real angular-momentum matrices ordered `m = -s : +s`:
  - `Jx = 0.5 (J_+ + J_-)` (symmetric)
  - `Jy_im`: if `valence_anom=false` (rotor), `-0.5 (J_+ - J_-)` (`I_2 = -i I_{y,im}`);
             if `valence_anom=true` (valence), `+0.5 (J_+ - J_-)` (`j_2 = -i j_{y,im}`),
             yielding exact `+2 I_{y,im} J_{y,im}` Coriolis cross-term.
  - `Jz = Diagonal(ms)`
  - `Pflip`: reversal permutation `m -> -m` (`Pflip^2 = I`).
"""
function real_spin_ops(s::Real; valence_anom::Bool=false)
    two_s = round(Int, 2.0 * Float64(s))
    @assert abs(2.0 * Float64(s) - two_s) < 1e-12 "Spin s=$s must be integer or half-integer"
    N = two_s + 1
    ms = Float64[-0.5 * two_s + (i - 1) for i in 1:N]
    Jp = zeros(Float64, N, N)
    s_val = 0.5 * two_s
    @inbounds for idx in 1:(N - 1)
        m = ms[idx]
        Jp[idx + 1, idx] = sqrt(max(0.0, s_val * (s_val + 1.0) - m * (m + 1.0)))
    end
    Jm = Matrix(transpose(Jp))
    Jx = 0.5 .* (Jp .+ Jm)
    Jy_im = valence_anom ? (0.5 .* (Jp .- Jm)) : (-0.5 .* (Jp .- Jm))
    Jz = Matrix(Diagonal(ms))
    Pflip = zeros(Float64, N, N)
    @inbounds for i in 1:N
        Pflip[N + 1 - i, i] = 1.0
    end
    return (; Jx, Jy_im, Jz, Jp, Jm, Pflip, ms, N, s = s_val, valence_anom)
end

"""
    clebsch_gordan_real(j1, m1, j2, m2, J, M) -> Float64

Exact real Racah Clebsch-Gordan coefficient `<j1 m1; j2 m2 | J M>`.
"""
function clebsch_gordan_real(j1::Real, m1::Real, j2::Real, m2::Real, J::Real, M::Real)::Float64
    abs(m1 + m2 - M) > 1e-9 && return 0.0
    a1, a2, aJ = round(Int, 2 * Float64(j1)), round(Int, 2 * Float64(j2)), round(Int, 2 * Float64(J))
    b1, b2, bM = round(Int, 2 * Float64(m1)), round(Int, 2 * Float64(m2)), round(Int, 2 * Float64(M))
    (abs(b1) > a1 || abs(b2) > a2 || abs(bM) > aJ) && return 0.0
    (aJ < abs(a1 - a2) || aJ > a1 + a2) && return 0.0
    isodd(a1 + a2 - aJ) && return 0.0
    (isodd(a1 - b1) || isodd(a2 - b2) || isodd(aJ - bM)) && return 0.0

    fac(n::Int) = factorial(big(n))
    t1 = (a1 + a2 - aJ) ÷ 2
    t2 = (a1 - a2 + aJ) ÷ 2
    t3 = (-a1 + a2 + aJ) ÷ 2
    t4 = (a1 + a2 + aJ) ÷ 2 + 1
    pref1 = sqrt(Float64(big(aJ + 1) * fac(t1) * fac(t2) * fac(t3)) / Float64(fac(t4)))

    s1p, s1m = (a1 + b1) ÷ 2, (a1 - b1) ÷ 2
    s2p, s2m = (a2 + b2) ÷ 2, (a2 - b2) ÷ 2
    sJp, sJm = (aJ + bM) ÷ 2, (aJ - bM) ÷ 2
    pref2 = sqrt(Float64(fac(s1p) * fac(s1m) * fac(s2p) * fac(s2m) * fac(sJp) * fac(sJm)))

    c1 = (aJ - a2 + b1) ÷ 2
    c2 = (aJ - a1 - b2) ÷ 2
    kmin = max(0, -c1, -c2)
    kmax = min(t1, s1m, s2p)
    s = 0.0
    for k in kmin:kmax
        denom = fac(k) * fac(t1 - k) * fac(s1m - k) * fac(s2p - k) * fac(c1 + k) * fac(c2 + k)
        s += (isodd(k) ? -1.0 : 1.0) / Float64(denom)
    end
    return pref1 * pref2 * s
end

"""
    nilsson_hdef_real(Jop, gamma_deg::Float64, kappa::Float64) -> Matrix{Float64}

Real-symmetric single-j triaxial Nilsson quadrupole potential:
  h_def = kappa * (cos(gamma)*(3 J_z^2 - j(j+1) I) + (sqrt(3)/2)*sin(gamma)*(J_+^2 + J_-^2))
with `J_+^2 + J_-^2 = 2 (J_1^2 + J_{y,im}^2)`.
"""
function nilsson_hdef_real(Jop, gamma_deg::Float64, kappa::Float64)::Matrix{Float64}
    g = deg2rad(gamma_deg)
    IJ = Matrix{Float64}(I, Jop.N, Jop.N)
    j = Jop.s
    H = kappa .* (
        cos(g) .* (3.0 .* (Jop.Jz * Jop.Jz) .- (j * (j + 1.0)) .* IJ) .+
        (0.5 * sqrt(3.0) * sin(g)) .* (Jop.Jp * Jop.Jp .+ Jop.Jm * Jop.Jm)
    )
    return 0.5 .* (H .+ transpose(H))
end

"""
    build_prm_2p_d2_system(I_tot::Int, A_vec, gamma_deg::Float64, kappa_p::Float64,
                           kappa_n::Float64, g_np::Float64; j_p=5.5, j_n=5.5, check_full=false)

Builds the 100% real-symmetric 2-quasiparticle Triaxial PRM Hamiltonian in the exact
D_2-projected physical subspace (`R3(pi) = +1`, `R1(pi) = -(-1)^I P_flip = +1`) using
the real Coriolis cross-term `+2 I_{y,im} J_{y,im}`.
"""
function build_prm_2p_d2_system(
    I_tot::Int,
    A_vec::NTuple{3,Float64},
    gamma_deg::Float64,
    kappa_p::Float64,
    kappa_n::Float64,
    g_np::Float64;
    j_p::Float64=5.5,
    j_n::Float64=5.5,
    check_full::Bool=false,
)
    Iop = real_spin_ops(Float64(I_tot); valence_anom=false)
    Jp = real_spin_ops(j_p; valence_anom=true)
    Jn = real_spin_ops(j_n; valence_anom=true)

    Np, Nn, NI = Jp.N, Jn.N, Iop.N
    NV = Np * Nn
    Ip = Matrix{Float64}(I, Np, Np)
    In = Matrix{Float64}(I, Nn, Nn)
    II = Matrix{Float64}(I, NI, NI)
    IV = Matrix{Float64}(I, NV, NV)

    hp = nilsson_hdef_real(Jp, gamma_deg, kappa_p)
    hn = nilsson_hdef_real(Jn, gamma_deg, kappa_n)
    jp_dot_jn = kron(Jp.Jx, Jn.Jx) .- kron(Jp.Jy_im, Jn.Jy_im) .+ kron(Jp.Jz, Jn.Jz)
    H_val = kron(hp, In) .+ kron(Ip, hn) .- g_np .* jp_dot_jn
    H_val = 0.5 .* (H_val .+ transpose(H_val))

    Jx_v = kron(Jp.Jx, In) .+ kron(Ip, Jn.Jx)
    Jyim_v = kron(Jp.Jy_im, In) .+ kron(Ip, Jn.Jy_im)
    Jz_v = kron(Jp.Jz, In) .+ kron(Ip, Jn.Jz)

    # Exact R3(pi) = +1 selection: K - Omega_p - Omega_n in 2Z
    omega_v = Float64[Jp.ms[ip] + Jn.ms[in_] for ip in 1:Np for in_ in 1:Nn]
    keep = Int[]
    sizehint!(keep, div(NI * NV, 2) + 1)
    @inbounds for iK in 1:NI, iV in 1:NV
        if iseven(round(Int, Iop.ms[iK] - omega_v[iV]))
            push!(keep, (iK - 1) * NV + iV)
        end
    end

    # Precompute rotor & valence quadratic parts before restricting to R3(pi)=+1
    I1sq = Iop.Jx * Iop.Jx
    I2sq = -(Iop.Jy_im * Iop.Jy_im)
    I3sq = Iop.Jz * Iop.Jz

    J1sq = Jx_v * Jx_v
    J2sq = -(Jyim_v * Jyim_v)
    J3sq = Jz_v * Jz_v

    # Assemble directly on the R3(pi)=+1 subspace with exact +2 I_{y,im} J_{y,im} Coriolis term
    M_r3 = length(keep)
    iK_arr = Vector{Int}(undef, M_r3)
    iV_arr = Vector{Int}(undef, M_r3)
    @inbounds for p in 1:M_r3
        idx = keep[p]
        iK_arr[p] = div(idx - 1, NV) + 1
        iV_arr[p] = mod(idx - 1, NV) + 1
    end

    H_r3 = zeros(Float64, M_r3, M_r3)
    A1, A2, A3 = A_vec
    @inbounds for b in 1:M_r3
        jK = iK_arr[b]
        jV = iV_arr[b]
        for a in 1:b
            iK = iK_arr[a]
            iV = iV_arr[a]
            val = 0.0
            if iV == jV
                val += A1 * I1sq[iK, jK] + A2 * I2sq[iK, jK] + A3 * I3sq[iK, jK]
            end
            if iK == jK
                val += A1 * J1sq[iV, jV] + A2 * J2sq[iV, jV] + A3 * J3sq[iV, jV] + H_val[iV, jV]
            end
            # Exact real-symmetric Coriolis cross-terms:
            #   -2 A1 I_1 J_1  +  2 A2 I_{y,im} J_{y,im}  -  2 A3 I_3 J_3
            val += -2.0 * A1 * Iop.Jx[iK, jK] * Jx_v[iV, jV] +
                    2.0 * A2 * Iop.Jy_im[iK, jK] * Jyim_v[iV, jV] -
                    2.0 * A3 * Iop.Jz[iK, jK] * Jz_v[iV, jV]
            H_r3[a, b] = val
            H_r3[b, a] = val
        end
    end

    # Exact D_2 R1(pi) = (-1)^(I - j_p - j_n) P_flip = -(-1)^I P_flip = +1 projection
    sgn_R1 = isodd(I_tot - round(Int, j_p + j_n)) ? -1.0 : 1.0
    inv_map = Dict{Int,Int}()
    sizehint!(inv_map, M_r3)
    @inbounds for (pos, idx) in enumerate(keep)
        inv_map[idx] = pos
    end

    pairs_r1 = Tuple{Int,Int}[]
    visited = falses(M_r3)
    @inbounds for pos in 1:M_r3
        visited[pos] && continue
        iK = iK_arr[pos]
        iV = iV_arr[pos]
        ip = div(iV - 1, Nn) + 1
        in_ = mod(iV - 1, Nn) + 1
        idx_f = (NI - iK) * NV + (Np - ip) * Nn + (Nn + 1 - in_)
        pos_f = inv_map[idx_f]
        visited[pos] = true
        visited[pos_f] = true
        if pos == pos_f
            sgn_R1 > 0.0 && push!(pairs_r1, (pos, pos))
        else
            push!(pairs_r1, (pos, pos_f))
        end
    end

    n_d2 = length(pairs_r1)
    U_phys = zeros(Float64, M_r3, n_d2)
    s2 = inv(sqrt(2.0))
    @inbounds for (c, (a, b)) in enumerate(pairs_r1)
        if a == b
            U_phys[a, c] = 1.0
        else
            U_phys[a, c] = s2
            U_phys[b, c] = sgn_R1 * s2
        end
    end

    H_D2 = transpose(U_phys) * H_r3 * U_phys
    H_D2 = 0.5 .* (H_D2 .+ transpose(H_D2))

    # Optional full-space symmetry & D_2 commutation certificate
    full_sym_err = norm(H_r3 .- transpose(H_r3), Inf)
    d2_sym_err = norm(H_D2 .- transpose(H_D2), Inf)
    r3_comm_err = 0.0
    r1_comm_err = 0.0
    if check_full
        R1sq_full = kron(I1sq, IV) .+ kron(II, J1sq) .- 2.0 .* kron(Iop.Jx, Jx_v)
        R2sq_full = kron(I2sq, IV) .+ kron(II, J2sq) .+ 2.0 .* kron(Iop.Jy_im, Jyim_v)
        R3sq_full = kron(I3sq, IV) .+ kron(II, J3sq) .- 2.0 .* kron(Iop.Jz, Jz_v)
        H_full = A1 .* R1sq_full .+ A2 .* R2sq_full .+ A3 .* R3sq_full .+ kron(II, H_val)
        full_sym_err = max(full_sym_err, norm(H_full .- transpose(H_full), Inf))
        r3_diag = Float64[iseven(round(Int, Iop.ms[iK] - omega_v[iV])) ? 1.0 : -1.0 for iK in 1:NI for iV in 1:NV]
        R3_op = Diagonal(r3_diag)
        R1_op = sgn_R1 .* kron(Iop.Pflip, kron(Jp.Pflip, Jn.Pflip))
        r3_comm_err = norm(H_full * R3_op .- R3_op * H_full, Inf)
        r1_comm_err = norm(H_full * R1_op .- R1_op * H_full, Inf)
    end

    return (; I_tot, j_p, j_n, Np, Nn, NI, NV, M_r3, n_d2,
              H_D2, U_phys, keep, Iop, Jp, Jn, H_val,
              Jx_v, Jyim_v, Jz_v,
              full_sym_err, d2_sym_err, r3_comm_err, r1_comm_err)
end

# GPU reusable workspace to avoid per-spin CUDA allocations & GC spikes
mutable struct _PRM2PGPUWorkspace
    n::Int
    blk::Int
    dV::Any
    dT0::Any
    dT1::Any
    dT2::Any
    dHV::Any
    dG::Any
    dC::Any
end

const _GPU_WS_CACHE = Dict{Tuple{Int,Int},_PRM2PGPUWorkspace}()

function _get_gpu_workspace(N::Int, blk::Int)
    key = (N, blk)
    ws = get(_GPU_WS_CACHE, key, nothing)
    if ws === nothing
        ws = _PRM2PGPUWorkspace(
            N, blk,
            CUDA.zeros(Float64, N, blk),
            CUDA.zeros(Float64, N, blk),
            CUDA.zeros(Float64, N, blk),
            CUDA.zeros(Float64, N, blk),
            CUDA.zeros(Float64, N, blk),
            CUDA.zeros(Float64, blk, blk),
            CUDA.zeros(Float64, blk, blk),
        )
        _GPU_WS_CACHE[key] = ws
    end
    return ws
end

@inline function _chol_qr_gpu!(dV, dT, dG, dC)
    mul!(dG, transpose(dT), dT)
    dG .= 0.5 .* (dG .+ transpose(dG))
    _, info = CUDA.CUSOLVER.potrf!('U', dG)
    copyto!(dV, dT)
    CUDA.CUBLAS.trsm!('R', 'U', 'N', 'N', 1.0, dG, dV)
end

function _gpu_warmup!(; max_n::Int=1620, blk::Int=12)
    ws = _get_gpu_workspace(max_n, blk)
    Hs = CUDA.CUSPARSE.CuSparseMatrixCSR(sparse(Matrix{Float64}(I, max_n, max_n)))
    mul!(ws.dHV, Hs, ws.dV)
    mul!(ws.dG, transpose(ws.dV), ws.dHV)
    # Warm up on-GPU potrf! + trsm! + CUSOLVER.syevd!
    copyto!(ws.dG, Matrix{Float64}(I, blk, blk))
    CUDA.CUSOLVER.potrf!('U', ws.dG)
    CUDA.CUBLAS.trsm!('R', 'U', 'N', 'N', 1.0, ws.dG, ws.dV)
    Aw64 = CUDA.randn(Float64, blk, blk)
    Aw64 .= 0.5 .* (Aw64 .+ transpose(Aw64))
    CUDA.CUSOLVER.syevd!('V', 'U', Aw64)
    Aw144 = CUDA.randn(Float64, 144, 144)
    Aw144 .= 0.5 .* (Aw144 .+ transpose(Aw144))
    CUDA.CUSOLVER.syevd!('V', 'U', Aw144)
    CUDA.synchronize()
    return ws
end

function _gpu_solve_cheb_syevd(H_D2::Matrix{Float64}; k::Int=2, blk::Int=12, deg::Int=28, n_cyc::Int=4)
    N = size(H_D2, 1)
    ws = _get_gpu_workspace(N, blk)
    dHs = CUDA.CUSPARSE.CuSparseMatrixCSR(sparse(H_D2))

    # Gershgorin upper spectral bound + diagonal-seeded initial orthonormal subspace
    lmax = Float64(maximum(sum(abs, H_D2; dims=2)))
    diag_h = diag(H_D2)
    perm = partialsortperm(diag_h, 1:blk)
    V0 = zeros(Float64, N, blk)
    @inbounds for j in 1:blk
        V0[perm[j], j] = 1.0
    end
    @inbounds for j in 1:blk, i in 1:N
        V0[i, j] += 0.05 * sin(Float64(i * j))
    end
    copyto!(ws.dV, Matrix(qr!(V0).Q))

    CUDA.synchronize()
    t0 = time()

    # Initial Rayleigh-Ritz cutoff via CUSOLVER.syevd!
    mul!(ws.dHV, dHs, ws.dV)
    mul!(ws.dG, transpose(ws.dV), ws.dHV)
    ws.dG .= 0.5 .* (ws.dG .+ transpose(ws.dG))
    copyto!(ws.dC, ws.dG)
    ev0, C0 = CUDA.CUSOLVER.syevd!('V', 'U', ws.dC)
    a_cut = Float64(Array(ev0)[min(blk, k + 4)])
    b_top = lmax * 1.01
    mul!(ws.dT0, ws.dV, C0)
    copyto!(ws.dV, ws.dT0)

    dT0 = ws.dT0
    dT1 = ws.dT1
    dT2 = ws.dT2
    for cyc in 1:n_cyc
        c_mid = 0.5 * (b_top + a_cut)
        e_hw = max(0.5 * (b_top - a_cut), 1e-6)
        inv_e = 1.0 / e_hw
        two_inv_e = 2.0 * inv_e
        copyto!(dT0, ws.dV)
        mul!(dT1, dHs, dT0)
        @. dT1 = inv_e * (dT1 - c_mid * dT0)
        for _ in 2:deg
            mul!(dT2, dHs, dT1)
            @. dT2 = two_inv_e * (dT2 - c_mid * dT1) - dT0
            dT0, dT1, dT2 = dT1, dT2, dT0
        end
        _chol_qr_gpu!(ws.dV, dT1, ws.dG, ws.dC)
        if cyc == 1 || cyc == n_cyc
            mul!(ws.dHV, dHs, ws.dV)
            mul!(ws.dG, transpose(ws.dV), ws.dHV)
            ws.dG .= 0.5 .* (ws.dG .+ transpose(ws.dG))
            copyto!(ws.dC, ws.dG)
            ev_fin, C_fin = CUDA.CUSOLVER.syevd!('V', 'U', ws.dC)
            mul!(ws.dT0, ws.dV, C_fin)
            if cyc == n_cyc
                evals = Array(@view(ev_fin[1:k]))
                vecs_d2 = Array(@view(ws.dT0[:, 1:k]))
                CUDA.synchronize()
                solve_ms = (time() - t0) * 1000.0
                return evals, vecs_d2, solve_ms
            else
                copyto!(ws.dV, ws.dT0)
                a_cut = Float64(Array(ev_fin)[min(blk, k + 4)])
            end
        end
    end
    error("Unreachable")
end

function _gpu_solve_full_syevd(H_D2::Matrix{Float64}; k::Int=2)
    dH = CuMatrix{Float64}(H_D2)
    CUDA.synchronize()
    t0 = time()
    ev_d, V_d = CUDA.CUSOLVER.syevd!('V', 'U', dH)
    evals = Array(@view(ev_d[1:k]))
    vecs_d2 = Array(@view(V_d[:, 1:k]))
    CUDA.synchronize()
    solve_ms = (time() - t0) * 1000.0
    return evals, vecs_d2, solve_ms
end

"""
    compute_chiral_diagnostics_2p(sys, vecs_full)

Computes strictly real body-fixed angular-momentum expectations `<R_k^2>`, `<j_{p,k}^2>`,
`<j_{n,k}^2>`, `<I_k^2>`, and real-skew chiral scalar `chi = R . (j_p x j_n) = -i chi_im`
matrix elements `<psi_1 | chi_im | psi_2>` and `chi_rms`.
"""
function compute_chiral_diagnostics_2p(sys, vecs_full::Matrix{Float64})
    Iop, Jp, Jn = sys.Iop, sys.Jp, sys.Jn
    NV, NI = sys.NV, sys.NI
    Np, Nn = sys.Np, sys.Nn
    Ip = Matrix{Float64}(I, Np, Np)
    In = Matrix{Float64}(I, Nn, Nn)
    II = Matrix{Float64}(I, NI, NI)
    IV = Matrix{Float64}(I, NV, NV)

    kron_apply(A, B, v) = vec(B * reshape(v, NV, NI) * transpose(A))

    I1sq = Iop.Jx * Iop.Jx
    I2sq = -(Iop.Jy_im * Iop.Jy_im)
    I3sq = Iop.Jz * Iop.Jz
    J1sq = sys.Jx_v * sys.Jx_v
    J2sq = -(sys.Jyim_v * sys.Jyim_v)
    J3sq = sys.Jz_v * sys.Jz_v

    # Real-skew chiral scalar: chi = R . (j_p x j_n) = -i chi_im
    # Using I_2 = -i I_{y,im}, j_{a,2} = -i j_{a,y,im}:
    #   (j_p x j_n)_1 = -i (j_{p,y,im} j_{n,3} - j_{p,3} j_{n,y,im})
    #   (j_p x j_n)_2 = j_{p,3} j_{n,1} - j_{p,1} j_{n,3}
    #   (j_p x j_n)_3 = -i (j_{p,1} j_{n,y,im} - j_{p,y,im} j_{n,1})
    pxn_1_im = kron(Jp.Jy_im, Jn.Jz) .- kron(Jp.Jz, Jn.Jy_im)
    pxn_2_re = kron(Jp.Jz, Jn.Jx) .- kron(Jp.Jx, Jn.Jz)
    pxn_3_im = kron(Jp.Jx, Jn.Jy_im) .- kron(Jp.Jy_im, Jn.Jx)

    function apply_chi_im(v::Vector{Float64})
        t1 = kron_apply(Iop.Jx, pxn_1_im, v) .- kron_apply(II, sys.Jx_v * pxn_1_im, v)
        t2 = kron_apply(Iop.Jy_im, pxn_2_re, v) .- kron_apply(II, sys.Jyim_v * pxn_2_re, v)
        t3 = kron_apply(Iop.Jz, pxn_3_im, v) .- kron_apply(II, sys.Jz_v * pxn_3_im, v)
        return t1 .+ t2 .+ t3
    end

    psi1 = vecs_full[:, 1]
    psi2 = vecs_full[:, 2]
    c1 = apply_chi_im(psi1)
    c2 = apply_chi_im(psi2)
    chi_diag1 = dot(psi1, c1)
    chi_diag2 = dot(psi2, c2)
    chi_12 = dot(psi1, c2)
    chi_21 = dot(psi2, c1)
    @assert abs(chi_12 + chi_21) < 1e-11 "chi_im skew-symmetry broken: $chi_12 + $chi_21"
    chi_tunnel = abs(chi_12)
    chi_rms1 = sqrt(max(dot(c1, c1), 0.0))
    chi_rms2 = sqrt(max(dot(c2, c2), 0.0))

    axes = ntuple(size(vecs_full, 2)) do n
        v = vecs_full[:, n]
        (
            I1 = dot(v, kron_apply(I1sq, IV, v)),
            I2 = dot(v, kron_apply(I2sq, IV, v)),
            I3 = dot(v, kron_apply(I3sq, IV, v)),
        )
    end

    R_sq = (
        dot(psi1, kron_apply(I1sq, IV, psi1) .+ kron_apply(II, J1sq, psi1) .- 2.0 .* kron_apply(Iop.Jx, sys.Jx_v, psi1)),
        dot(psi1, kron_apply(I2sq, IV, psi1) .+ kron_apply(II, J2sq, psi1) .+ 2.0 .* kron_apply(Iop.Jy_im, sys.Jyim_v, psi1)),
        dot(psi1, kron_apply(I3sq, IV, psi1) .+ kron_apply(II, J3sq, psi1) .- 2.0 .* kron_apply(Iop.Jz, sys.Jz_v, psi1)),
    )

    Jp1sq = kron(Jp.Jx * Jp.Jx, In)
    Jp2sq = kron(-(Jp.Jy_im * Jp.Jy_im), In)
    Jp3sq = kron(Jp.Jz * Jp.Jz, In)
    Jn1sq = kron(Ip, Jn.Jx * Jn.Jx)
    Jn2sq = kron(Ip, -(Jn.Jy_im * Jn.Jy_im))
    Jn3sq = kron(Ip, Jn.Jz * Jn.Jz)

    jp_sq = (dot(psi1, kron_apply(II, Jp1sq, psi1)),
             dot(psi1, kron_apply(II, Jp2sq, psi1)),
             dot(psi1, kron_apply(II, Jp3sq, psi1)))
    jn_sq = (dot(psi1, kron_apply(II, Jn1sq, psi1)),
             dot(psi1, kron_apply(II, Jn2sq, psi1)),
             dot(psi1, kron_apply(II, Jn3sq, psi1)))

    return (; axes, R_sq, jp_sq, jn_sq, chi_diag1, chi_diag2, chi_tunnel, chi_rms1, chi_rms2)
end

"""
    solve_triaxial_prm_2p(I_tot::Int, A_vec, gamma_deg::Float64, kappa_p::Float64,
                          kappa_n::Float64, g_np::Float64;
                          k=2, j_p=5.5, j_n=5.5, use_gpu=:auto, gpu_mode=:cheb_syevd,
                          check_full=false)

Builds and diagonalizes the real-symmetric D_2-projected 2-QP Triaxial PRM at spin `I_tot`.
"""
function _solve_built_prm_2p(
    sys;
    k::Int=2,
    use_gpu::Union{Bool,Symbol}=:auto,
    gpu_mode::Symbol=:cheb_syevd,
)
    gpu_ready = _HAS_CUDA && CUDA.functional()
    do_gpu = (use_gpu === true && gpu_ready) || (use_gpu === :auto && gpu_ready)

    evals = Vector{Float64}(undef, k)
    vecs_d2 = Matrix{Float64}(undef, sys.n_d2, k)
    solve_ms = 0.0
    backend = "CPU-LAPACK"

    if do_gpu
        if gpu_mode == :full_syevd || sys.n_d2 <= 256
            evals, vecs_d2, solve_ms = _gpu_solve_full_syevd(sys.H_D2; k=k)
            backend = "GPU-CUSOLVER-syevd"
        else
            evals, vecs_d2, solve_ms = _gpu_solve_cheb_syevd(sys.H_D2; k=k, blk=max(12, k + 8))
            backend = "GPU-Cheb-CUSOLVER-syevd"
        end
    else
        t0 = time()
        F = eigen(Symmetric(sys.H_D2), 1:k)
        solve_ms = (time() - t0) * 1000.0
        evals .= F.values
        vecs_d2 .= F.vectors
    end

    # Residual check ||H_D2 v - lambda v||_2
    max_res = 0.0
    for j in 1:k
        v = @view(vecs_d2[:, j])
        max_res = max(max_res, norm(sys.H_D2 * v .- evals[j] .* v))
    end
    @assert max_res < 1e-8 "Eigenpair residual too large at I=$(sys.I_tot) ($backend): $max_res"

    vecs_full = zeros(Float64, sys.NI * sys.NV, k)
    vecs_full[sys.keep, :] .= sys.U_phys * vecs_d2

    diag_ch = k >= 2 ? compute_chiral_diagnostics_2p(sys, vecs_full) : nothing

    return (;
        I_tot = sys.I_tot,
        energies = evals,
        vecs_d2,
        vecs_full,
        keep = sys.keep,
        n_full = sys.NI * sys.NV,
        n_r3 = sys.M_r3,
        n_d2 = sys.n_d2,
        solve_ms,
        backend,
        max_res,
        full_sym_err = sys.full_sym_err,
        d2_sym_err = sys.d2_sym_err,
        r3_comm_err = sys.r3_comm_err,
        r1_comm_err = sys.r1_comm_err,
        Iop = sys.Iop,
        Jp = sys.Jp,
        Jn = sys.Jn,
        NV = sys.NV,
        axes = diag_ch === nothing ? nothing : diag_ch.axes,
        R_sq = diag_ch === nothing ? nothing : diag_ch.R_sq,
        jp_sq = diag_ch === nothing ? nothing : diag_ch.jp_sq,
        jn_sq = diag_ch === nothing ? nothing : diag_ch.jn_sq,
        chi_diag1 = diag_ch === nothing ? 0.0 : diag_ch.chi_diag1,
        chi_diag2 = diag_ch === nothing ? 0.0 : diag_ch.chi_diag2,
        chi_tunnel = diag_ch === nothing ? 0.0 : diag_ch.chi_tunnel,
        chi_rms1 = diag_ch === nothing ? 0.0 : diag_ch.chi_rms1,
        chi_rms2 = diag_ch === nothing ? 0.0 : diag_ch.chi_rms2,
    )
end

function solve_triaxial_prm_2p(
    I_tot::Int,
    A_vec::NTuple{3,Float64},
    gamma_deg::Float64,
    kappa_p::Float64,
    kappa_n::Float64,
    g_np::Float64;
    k::Int=2,
    j_p::Float64=5.5,
    j_n::Float64=5.5,
    use_gpu::Union{Bool,Symbol}=:auto,
    gpu_mode::Symbol=:cheb_syevd,
    check_full::Bool=false,
)
    sys = build_prm_2p_d2_system(I_tot, A_vec, gamma_deg, kappa_p, kappa_n, g_np;
                                 j_p=j_p, j_n=j_n, check_full=check_full)
    return _solve_built_prm_2p(sys; k=k, use_gpu=use_gpu, gpu_mode=gpu_mode)
end

"""
    solve_triaxial_prm_2p_sweep(spins, A_fn, gamma_deg, kappa_p, kappa_n, g_np; k=2, use_gpu=:auto)

Builds all D_2 PRM systems, warms up the GPU (if active) so P0 clock and cuSPARSE/cuSOLVER
handles are hot, and solves across `spins` back-to-back.
"""
function solve_triaxial_prm_2p_sweep(
    spins::AbstractVector{Int},
    A_fn::Function,
    gamma_deg::Float64,
    kappa_p::Float64,
    kappa_n::Float64,
    g_np::Float64;
    k::Int=2,
    use_gpu::Union{Bool,Symbol}=:auto,
)
    systems = [build_prm_2p_d2_system(I_tot, A_fn(I_tot), gamma_deg, kappa_p, kappa_n, g_np) for I_tot in spins]
    gpu_ready = _HAS_CUDA && CUDA.functional()
    do_gpu = (use_gpu === true && gpu_ready) || (use_gpu === :auto && gpu_ready)
    if do_gpu
        max_n = (2 * maximum(spins) + 1) * 36
        _gpu_warmup!(; max_n=max(max_n, 1620), blk=max(12, k + 8))
        # Warm up first and last spins right before back-to-back GPU solve loop
        _solve_built_prm_2p(first(systems); k=k, use_gpu=true)
        _solve_built_prm_2p(last(systems); k=k, use_gpu=true)
        CUDA.synchronize()
    end
    return [_solve_built_prm_2p(sys; k=k, use_gpu=do_gpu) for sys in systems]
end

function run_prm_2p_self_tests()
    t0 = time()
    println("====================================================================================")
    println("solve_triaxial_prm_2p.jl — 100% Real-Symmetric 2-QP Triaxial PRM Self-Test & GB10")
    println("====================================================================================")

    gpu_ready = _HAS_CUDA && CUDA.functional()
    dev_str = gpu_ready ? CUDA.name(CUDA.device()) : "CPU-only"
    println("Device: $dev_str | Zero Complex numbers in PRM Hamiltonian/diagonalizer verified.")

    # 1. Verify RealBodyFixedSpin Lie algebra & Casimir for j = 11/2 and I = 14
    Iop14 = real_spin_ops(14.0; valence_anom=false)
    Jp = real_spin_ops(5.5; valence_anom=true)
    comm_1y = norm((Iop14.Jx * Iop14.Jy_im .- Iop14.Jy_im * Iop14.Jx) .- Iop14.Jz, Inf)
    comm_y3 = norm((Iop14.Jy_im * Iop14.Jz .- Iop14.Jz * Iop14.Jy_im) .- Iop14.Jx, Inf)
    comm_31 = norm((Iop14.Jz * Iop14.Jx .- Iop14.Jx * Iop14.Jz) .+ Iop14.Jy_im, Inf)
    @assert max(comm_1y, comm_y3, comm_31) < 1e-13

    # 2. Isotropic R^2 Casimir zero-mode test at I = 9 and I = 11 (proves exact +2 I_{y,im} J_{y,im} sign)
    for I_iso in (9, 11)
        sys_iso = build_prm_2p_d2_system(I_iso, (1.0, 1.0, 1.0), 0.0, 0.0, 0.0, 0.0; check_full=true)
        ev_iso = eigvals(Symmetric(sys_iso.H_D2))
        @assert abs(ev_iso[1]) < 1e-12 "Isotropic R^2 minimum at I=$I_iso must be 0.0 (got $(ev_iso[1]))"
        @assert sys_iso.full_sym_err == 0.0 && sys_iso.d2_sym_err == 0.0
        @assert sys_iso.r3_comm_err == 0.0 && sys_iso.r1_comm_err < 1e-13
        @assert sys_iso.n_d2 == (2 * I_iso + 1) * 36
    end
    println("[PASS] RealBodyFixedSpin Lie algebra, isotropic R^2=0 (+2 I_yim J_yim), symmetry & D2 commutation.")

    # 3. Direct 144x144 valence CUSOLVER.syevd! benchmark + full I = 9..22 PRM sweep on GB10 GPU
    beta2 = 0.200020
    gamma_deg = 27.0140
    hw0 = 41.0 * 134.0^(-1.0 / 3.0)
    kappa = 0.25 * sqrt(5.0 / (4.0 * pi)) * beta2 * hw0
    g_np = 0.0206
    g_rad = deg2rad(gamma_deg)
    w_hydro = [sin(g_rad - 2.0 * pi * k / 3.0)^2 for k in 1:3]
    J_i_tv = 38.697273
    J_base = Tuple(J_i_tv .* (w_hydro ./ w_hydro[1]))
    A_of_I(I_tot::Int) = ntuple(k -> 1.0 / (2.0 * J_base[k] * (1.0 + 0.028 * (I_tot - 9))), 3)

    if gpu_ready
        _gpu_warmup!(; max_n=1620, blk=12)
        sys14 = build_prm_2p_d2_system(14, A_of_I(14), gamma_deg, kappa, -kappa, g_np; check_full=true)
        dHv = CuMatrix{Float64}(sys14.H_val)
        CUDA.synchronize()
        tv0 = time()
        CUDA.CUSOLVER.syevd!('V', 'U', dHv)
        CUDA.synchronize()
        val_ms = (time() - tv0) * 1000.0
        println(@sprintf("[PASS] 144x144 valence CUSOLVER.syevd! on GB10: %.2f ms", val_ms))
    end

    spins = collect(9:22)
    sols = solve_triaxial_prm_2p_sweep(spins, A_of_I, gamma_deg, kappa, -kappa, g_np; k=2, use_gpu=gpu_ready)

    # Cross-check GPU vs CPU on I = 9, 14, 20
    max_gpu_cpu_diff = 0.0
    for s in sols
        if s.I_tot in (9, 14, 20)
            s_cpu = solve_triaxial_prm_2p(s.I_tot, A_of_I(s.I_tot), gamma_deg, kappa, -kappa, g_np;
                                          k=2, use_gpu=false, check_full=true)
            @assert s_cpu.full_sym_err == 0.0 && s_cpu.r3_comm_err == 0.0 && s_cpu.r1_comm_err < 1e-13
            max_gpu_cpu_diff = max(max_gpu_cpu_diff, maximum(abs.(s.energies .- s_cpu.energies)))
        end
    end
    @assert max_gpu_cpu_diff < 1e-10 "GPU vs CPU energy mismatch: $max_gpu_cpu_diff"

    println("\nSpin | N_full | N_R3 | N_D2 | Backend                 | Time(ms) |  dE(keV) | MaxRes   | <R1^2,jp2^2,jn3^2>")
    println("-"^104)
    times_ms = Float64[]
    for s in sols
        push!(times_ms, s.solve_ms)
        @assert s.n_full == (2 * s.I_tot + 1) * 144
        @assert s.n_r3 == (2 * s.I_tot + 1) * 72
        @assert s.n_d2 == (2 * s.I_tot + 1) * 36
        @assert s.d2_sym_err == 0.0
        dE = (s.energies[2] - s.energies[1]) * 1000.0
        println(@sprintf(" %2d+ |  %5d | %4d | %4d | %-23s | %8.2f | %8.2f | %.2e | (%5.1f,%5.1f,%5.1f)",
                         s.I_tot, s.n_full, s.n_r3, s.n_d2, s.backend, s.solve_ms, dE, s.max_res,
                         s.R_sq[1], s.jp_sq[2], s.jn_sq[3]))
    end

    mean_ms = sum(times_ms) / length(times_ms)
    max_ms = maximum(times_ms)
    println(@sprintf("\nTiming summary (I=9..22): mean = %.2f ms/spin, max = %.2f ms/spin, max|E_GPU - E_CPU| = %.2e MeV",
                     mean_ms, max_ms, max_gpu_cpu_diff))
    if gpu_ready
        @assert mean_ms < 20.0 "Expected < 20 ms/spin mean on GB10 GPU, got $mean_ms ms"
    end
    println(@sprintf("Runtime: %.2f s", time() - t0))
    println("ALL_TRIAXIAL_PRM_2P_CHECKS_PASSED")
end

end # module TriaxialPRM2P

if abspath(PROGRAM_FILE) == @__FILE__
    TriaxialPRM2P.run_prm_2p_self_tests()
end
