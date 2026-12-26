#!/usr/bin/env julia
#=
GB10 Benchmark & Physics Diagnostic for 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24, Chiral NN+2n3n):
1. Part A: Quantum Geometric Tensor (QGT) metric g_{μν}(λ20, λ22) & Berry curvature Ω_{12}(λ20, λ22)
   on the triaxial (β₂, γ) deformation surface, testing:
   - Time-reversal symmetric (ħω = 0.00 MeV): vanishing Berry curvature Ω_{12} = 0
   - Tilted-axis cranked (|ħω| = 0.40 MeV, -(ωx Jx + ωy Jy)): nonzero Ω_{12} and strict
     Robertson–Schrödinger determinant bound det(g) >= (1/4) Ω_{12}² at every grid point
   - Plaquette Pancharatnam–Berry fluxes & GB10 Ozaki-II CRT doubled-real cross-check
2. Part B: Single-symmetry-sector Configuration Interaction (0p0h + 1p1h + 2p2h) in 40Ca-core 64Ge,
   measuring Brody β and Altland–Zirnbauer level-spacing ratio <r> across excitation energy Ex:
   - Unperturbed H_0 (Poisson baseline)
   - Zero-cranking H_CI (D2h single irrep, AZ class AI / GOE) across Ex windows
   - Tilted-cranked H_CI (|ħω| = 0.40 MeV, broken T & D2h, AZ class A / GUE crossover)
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

const REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_qgt_berry_rmt_report.txt")

# ---------------------------------------------------------------------------
# Pure-Julia Lanczos Gamma for Brody Distribution (zero extra package deps)
# ---------------------------------------------------------------------------

function gamma_lanczos(z::Float64)::Float64
    p = (
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    )
    if z < 0.5
        return pi / (sin(pi * z) * gamma_lanczos(1.0 - z))
    end
    z1 = z - 1.0
    x = 0.99999999999980993
    for i in eachindex(p)
        x += p[i] / (z1 + i)
    end
    t = z1 + length(p) - 0.5
    return sqrt(2.0 * pi) * t^(z1 + 0.5) * exp(-t) * x
end

# ---------------------------------------------------------------------------
# Complex Hermitian Fock Matrix & Adiabatic Constrained/Cranked Slater Solver
# ---------------------------------------------------------------------------

function build_sparse_fock_operator(H::SparseH)::SparseMatrixCSC{Float64, Int}
    N = H.N
    rows = H.a .+ (H.c .- 1) .* N
    cols = H.d .+ (H.b .- 1) .* N
    vals = 2.0 .* H.v
    return sparse(rows, cols, vals, N * N, N * N)
end

function slater_fock_matrix_complex_ref(H::SparseH, rho::Matrix{ComplexF64})::Matrix{ComplexF64}
    F = copy(H.h)
    av = H.a; bv = H.b; cv = H.c; dv = H.d; vv = H.v
    @inbounds for idx in eachindex(vv)
        F[av[idx], cv[idx]] += 2.0 * vv[idx] * rho[dv[idx], bv[idx]]
    end
    return 0.5 .* (F .+ F')
end

function slater_fock_matrix_complex(
    H::SparseH,
    V_fock::SparseMatrixCSC{Float64, Int},
    rho::Matrix{ComplexF64},
)::Matrix{ComplexF64}
    F = H.h .+ reshape(V_fock * vec(rho), H.N, H.N)
    return 0.5 .* (F .+ F')
end

function solve_cranked_constrained_slater(
    H::SparseH,
    V_fock::SparseMatrixCSC{Float64, Int},
    Qfield::Matrix{ComplexF64},
    J_crank::Matrix{ComplexF64},
    omega::Float64,
    C_init::Matrix{ComplexF64};
    n_iter::Int=70,
    tol::Float64=1e-9,
)
    A_val = size(C_init, 2)
    C = copy(C_init)
    rho = C * C'
    F_ext = Qfield .+ omega .* J_crank
    res = Inf
    for iter in 1:n_iter
        F = slater_fock_matrix_complex(H, V_fock, rho) .- F_ext
        ev = eigen(Hermitian(0.5 .* (F .+ F')))
        C_new = Matrix{ComplexF64}(ev.vectors[:, 1:A_val])
        rho_new = C_new * C_new'
        res = norm(rho_new - rho)
        if res < tol
            return C_new, rho_new, res
        end
        alpha = iter <= 6 ? 0.5 : 0.7
        rho = (1.0 - alpha) .* rho .+ alpha .* rho_new
        C = C_new
    end
    F_fin = slater_fock_matrix_complex(H, V_fock, rho) .- F_ext
    ev_fin = eigen(Hermitian(0.5 .* (F_fin .+ F_fin')))
    C = Matrix{ComplexF64}(ev_fin.vectors[:, 1:A_val])
    rho = C * C'
    return C, rho, res
end

function solve_unconstrained_grassmann_hf(H::SparseH, C_start::Matrix{ComplexF64};
                                          n_iter::Int=260, step::Float64=0.02)
    C = copy(C_start)
    for _ in 1:n_iter
        rho = C * C'
        F = ComplexF64.(slater_fock_matrix(H, real.(rho)))
        G = (I - rho) * (F * C)
        C = Matrix(qr(C .- step .* G).Q)
        norm(G) < 1e-10 && break
    end
    return C
end

# ---------------------------------------------------------------------------
# Doubled-Real GB10 Ozaki-II CRT Cross-Check for Complex 60x60 Products
# ---------------------------------------------------------------------------

function doubled_real_matmul_crt(A::Matrix{ComplexF64}, B::Matrix{ComplexF64}; num_moduli::Int=16)
    N = size(A, 1)
    @assert size(A) == (N, N) && size(B) == (N, N)
    Ar = Float64.(real.(A)); Ai = Float64.(imag.(A))
    Br = Float64.(real.(B)); Bi = Float64.(imag.(B))
    A_dr = [Ar -Ai; Ai Ar]
    B_dr = [Br -Bi; Bi Br]
    dA = CuMatrix{Float64}(A_dr)
    dB = CuMatrix{Float64}(B_dr)
    dC = CUDA.zeros(Float64, 2 * N, 2 * N)
    Ozaki2CRT.crt_dgemm!(dC, dA, dB; num_moduli=num_moduli)
    CUDA.synchronize()
    C_dr = Array(dC)
    return ComplexF64.(C_dr[1:N, 1:N], C_dr[(N + 1):(2 * N), 1:N])
end

# ---------------------------------------------------------------------------
# Part A: QGT & Berry Curvature Measurement on (λ20, λ22) Triaxial Surface
# ---------------------------------------------------------------------------

function measure_qgt_surface(
    H::SparseH,
    V_fock::SparseMatrixCSC{Float64, Int},
    Q20_op::Matrix{ComplexF64},
    Q22_op::Matrix{ComplexF64},
    Qfull,
    J_crank::Matrix{ComplexF64},
    omega::Float64,
    C_seed::Matrix{ComplexF64};
    l20_vals::Vector{Float64}=[-0.20, -0.10, 0.00, 0.10, 0.20],
    l22_vals::Vector{Float64}=[-0.15, -0.075, 0.00, 0.075, 0.15],
    delta::Float64=0.01,
)
    n1 = length(l20_vals)
    n2 = length(l22_vals)
    N = H.N
    C_grid = Matrix{Matrix{ComplexF64}}(undef, n1, n2)
    P_grid = Matrix{Matrix{ComplexF64}}(undef, n1, n2)

    g11 = zeros(Float64, n1, n2)
    g12 = zeros(Float64, n1, n2)
    g22 = zeros(Float64, n1, n2)
    Om12 = zeros(Float64, n1, n2)
    det_g = zeros(Float64, n1, n2)
    margin = zeros(Float64, n1, n2)
    sat_eta = zeros(Float64, n1, n2)
    Qtot_grid = zeros(Float64, n1, n2)
    gamma_grid = zeros(Float64, n1, n2)
    d_gram_raw = zeros(Float64, n1, n2)

    center_Q_cpu = zero(ComplexF64)
    center_Q_crt = zero(ComplexF64)

    for i in 1:n1, j in 1:n2
        l20 = l20_vals[i]; l22 = l22_vals[j]
        Qf = l20 .* Q20_op .+ l22 .* Q22_op
        C0, P0, _ = solve_cranked_constrained_slater(H, V_fock, Qf, J_crank, omega, C_seed)
        C_grid[i, j] = C0
        P_grid[i, j] = P0

        invq = quadrupole_tensor_invariants(P0, Qfull)
        Qtot_grid[i, j] = invq.Qtot
        gamma_grid[i, j] = invq.gamma_deg

        # Central-difference perturbations starting adiabatically from C0
        _, Pp1, _ = solve_cranked_constrained_slater(H, V_fock, (l20 + delta) .* Q20_op .+ l22 .* Q22_op, J_crank, omega, C0)
        _, Pm1, _ = solve_cranked_constrained_slater(H, V_fock, (l20 - delta) .* Q20_op .+ l22 .* Q22_op, J_crank, omega, C0)
        _, Pp2, _ = solve_cranked_constrained_slater(H, V_fock, l20 .* Q20_op .+ (l22 + delta) .* Q22_op, J_crank, omega, C0)
        _, Pm2, _ = solve_cranked_constrained_slater(H, V_fock, l20 .* Q20_op .+ (l22 - delta) .* Q22_op, J_crank, omega, C0)

        dP1 = (Pp1 .- Pm1) ./ (2.0 * delta)
        dP2 = (Pp2 .- Pm2) ./ (2.0 * delta)

        # Tangent projection A_μ = (I - P0) dP_μ C0 makes Q_{μν} = tr(A_μ' A_ν) exact Gram!
        Qperp = Matrix{ComplexF64}(I, N, N) .- P0
        A1 = Qperp * (dP1 * C0)
        A2 = Qperp * (dP2 * C0)

        q11 = tr(A1' * A1)
        q22 = tr(A2' * A2)
        q12 = tr(A1' * A2)

        # Compare tangent Gram Q12 against raw tr(P0 * dP1 * dP2)
        q12_raw = tr(P0 * dP1 * dP2)
        d_gram_raw[i, j] = abs(q12 - q12_raw)

        if l20 == 0.0 && l22 == 0.0
            center_Q_cpu = q12_raw
            T1 = doubled_real_matmul_crt(P0, dP1)
            T2 = doubled_real_matmul_crt(T1, dP2)
            center_Q_crt = tr(T2)
        end

        g11[i, j] = real(q11)
        g22[i, j] = real(q22)
        g12[i, j] = real(q12)
        Om12[i, j] = -2.0 * imag(q12)
        det_g[i, j] = g11[i, j] * g22[i, j] - g12[i, j]^2
        margin[i, j] = det_g[i, j] - 0.25 * Om12[i, j]^2
        sat_eta[i, j] = det_g[i, j] > 1e-18 ? (0.25 * Om12[i, j]^2) / det_g[i, j] : 0.0
    end

    # Discrete plaquette Pancharatnam–Berry phases on the (n1-1) x (n2-1) cells
    plaq_phi = zeros(Float64, n1 - 1, n2 - 1)
    plaq_int_om = zeros(Float64, n1 - 1, n2 - 1)
    dA = (l20_vals[2] - l20_vals[1]) * (l22_vals[2] - l22_vals[1])
    for i in 1:(n1 - 1), j in 1:(n2 - 1)
        M01 = C_grid[i, j]' * C_grid[i + 1, j]
        M12 = C_grid[i + 1, j]' * C_grid[i + 1, j + 1]
        M23 = C_grid[i + 1, j + 1]' * C_grid[i, j + 1]
        M30 = C_grid[i, j + 1]' * C_grid[i, j]
        loop_det = det(M01 * M12 * M23 * M30)
        plaq_phi[i, j] = angle(loop_det)
        om_avg = 0.25 * (Om12[i, j] + Om12[i + 1, j] + Om12[i + 1, j + 1] + Om12[i, j + 1])
        plaq_int_om[i, j] = om_avg * dA
    end

    return (
        l20=l20_vals, l22=l22_vals,
        g11=g11, g12=g12, g22=g22, Om12=Om12,
        det_g=det_g, margin=margin, sat_eta=sat_eta,
        Qtot=Qtot_grid, gamma=gamma_grid,
        d_gram_raw=d_gram_raw,
        plaq_phi=plaq_phi, plaq_int_om=plaq_int_om,
        center_crt_err=abs(center_Q_crt - center_Q_cpu),
    )
end

# ---------------------------------------------------------------------------
# Part B: Fast 4-Index Tensor Transform + Single-Irrep CI & Brody/RMT Analysis
# ---------------------------------------------------------------------------

function transform_two_body_hf(V::Array{Float64, 4}, C::Matrix{ComplexF64})::Array{ComplexF64, 4}
    N = size(C, 1)
    Cdag = Matrix{ComplexF64}(C')
    Ctrans = Matrix{ComplexF64}(transpose(C))

    # T1[i, b, c, d] = sum_a Cdag[i, a] V[a, b, c, d]
    T1 = reshape(Cdag * reshape(ComplexF64.(V), N, N^3), N, N, N, N)
    # T2[j, i, c, d] = sum_b Cdag[j, b] T1[i, b, c, d]
    T1p = permutedims(T1, (2, 1, 3, 4))
    T2p = reshape(Cdag * reshape(T1p, N, N^3), N, N, N, N)
    T2 = permutedims(T2p, (2, 1, 3, 4))
    # T3[k, i, j, d] = sum_c Ctrans[k, c] T2[i, j, c, d]
    T2p = permutedims(T2, (3, 1, 2, 4))
    T3p = reshape(Ctrans * reshape(T2p, N, N^3), N, N, N, N)
    # T4[l, i, j, k] = sum_d Ctrans[l, d] T3[k, i, j, d] -> T3p is (k, i, j, d)
    T3p2 = permutedims(T3p, (4, 2, 3, 1)) # (d, i, j, k)
    T4p = reshape(Ctrans * reshape(T3p2, N, N^3), N, N, N, N) # (l, i, j, k)
    return permutedims(T4p, (2, 3, 4, 1)) # (i, j, k, l) = <i j | V | k l>_A
end

@inline function parity_sign_between(mask::UInt64, lo::Int, hi::Int)::Int
    lo == hi && return 1
    a = min(lo, hi)
    b = max(lo, hi)
    # bits strictly between a and b (1-based indices)
    span_mask = ((UInt64(1) << (b - 1)) - UInt64(1)) & ~((UInt64(1) << a) - UInt64(1))
    return iseven(count_ones(mask & span_mask)) ? 1 : -1
end

function annihilate_bit(mask::UInt64, pos::Int)::Tuple{UInt64, Int}
    below_mask = (UInt64(1) << (pos - 1)) - UInt64(1)
    sgn = iseven(count_ones(mask & below_mask)) ? 1 : -1
    return mask & ~(UInt64(1) << (pos - 1)), sgn
end

function create_bit(mask::UInt64, pos::Int)::Tuple{UInt64, Int}
    below_mask = (UInt64(1) << (pos - 1)) - UInt64(1)
    sgn = iseven(count_ones(mask & below_mask)) ? 1 : -1
    return mask | (UInt64(1) << (pos - 1)), sgn
end

function bit_positions(mask::UInt64)::Vector{Int}
    pos = Int[]
    m = mask
    while m != 0
        tz = trailing_zeros(m)
        push!(pos, tz + 1)
        m &= m - UInt64(1)
    end
    return pos
end

function slater_condon_element(
    det_i::UInt64,
    det_j::UInt64,
    h_hf::Matrix{ComplexF64},
    V_hf::Array{ComplexF64, 4},
)::ComplexF64
    xor_m = det_i ⊻ det_j
    ndiff2 = count_ones(xor_m)
    ndiff2 > 4 && return zero(ComplexF64)
    if ndiff2 == 0
        occ = bit_positions(det_i)
        e1 = zero(ComplexF64)
        e2 = zero(ComplexF64)
        @inbounds for a in occ
            e1 += h_hf[a, a]
        end
        @inbounds for idx1 in 1:length(occ)
            a = occ[idx1]
            for idx2 in (idx1 + 1):length(occ)
                b = occ[idx2]
                e2 += V_hf[a, b, a, b]
            end
        end
        return e1 + e2
    elseif ndiff2 == 2
        # Single replacement: q in det_j -> p in det_i
        p = trailing_zeros(det_i & xor_m) + 1
        q = trailing_zeros(det_j & xor_m) + 1
        m_rem, s1 = annihilate_bit(det_j, q)
        m_new, s2 = create_bit(m_rem, p)
        @assert m_new == det_i
        sgn = Float64(s1 * s2)
        common = det_i & det_j
        val = h_hf[p, q]
        c_pos = bit_positions(common)
        @inbounds for r in c_pos
            val += V_hf[p, r, q, r]
        end
        return sgn * val
    else
        # ndiff2 == 4: two replacements q1 < q2 in det_j -> p1 < p2 in det_i
        rem_i = det_i & xor_m
        p1 = trailing_zeros(rem_i) + 1
        rem_i &= rem_i - UInt64(1)
        p2 = trailing_zeros(rem_i) + 1

        rem_j = det_j & xor_m
        q1 = trailing_zeros(rem_j) + 1
        rem_j &= rem_j - UInt64(1)
        q2 = trailing_zeros(rem_j) + 1

        # Apply c_p1^dag c_p2^dag c_q2 c_q1 |det_j> (since q1 < q2, p1 < p2)
        m1, s1 = annihilate_bit(det_j, q1)
        m2, s2 = annihilate_bit(m1, q2)
        m3, s3 = create_bit(m2, p2)
        m4, s4 = create_bit(m3, p1)
        @assert m4 == det_i
        return Float64(s1 * s2 * s3 * s4) * V_hf[p1, p2, q1, q2]
    end
end

function build_ci_matrix(
    dets::Vector{UInt64},
    h_hf::Matrix{ComplexF64},
    V_hf::Array{ComplexF64, 4},
)::Matrix{ComplexF64}
    D = length(dets)
    Hmat = zeros(ComplexF64, D, D)
    @inbounds for i in 1:D
        di = dets[i]
        Hmat[i, i] = slater_condon_element(di, di, h_hf, V_hf)
        for j in (i + 1):D
            dj = dets[j]
            count_ones(di ⊻ dj) > 4 && continue
            val = slater_condon_element(di, dj, h_hf, V_hf)
            Hmat[i, j] = val
            Hmat[j, i] = conj(val)
        end
    end
    return 0.5 .* (Hmat .+ Hmat')
end

function build_ci_onebody_matrix(
    dets::Vector{UInt64},
    op_hf::Matrix{ComplexF64},
)::Matrix{ComplexF64}
    D = length(dets)
    Omat = zeros(ComplexF64, D, D)
    @inbounds for i in 1:D
        di = dets[i]
        acc = zero(ComplexF64)
        for a in bit_positions(di)
            acc += op_hf[a, a]
        end
        Omat[i, i] = acc
        for j in (i + 1):D
            dj = dets[j]
            xor_m = di ⊻ dj
            count_ones(xor_m) == 2 || continue
            p = trailing_zeros(di & xor_m) + 1
            q = trailing_zeros(dj & xor_m) + 1
            m_rem, s1 = annihilate_bit(dj, q)
            m_new, s2 = create_bit(m_rem, p)
            @assert m_new == di
            val = Float64(s1 * s2) * op_hf[p, q]
            Omat[i, j] = val
            Omat[j, i] = conj(val)
        end
    end
    return 0.5 .* (Omat .+ Omat')
end

function build_d2h_symmetric_hf_basis(
    data,
    F0::Matrix{ComplexF64},
    C0::Matrix{ComplexF64},
    Pi_op::Matrix{ComplexF64},
    Jops,
)
    N = length(data.morbs)
    A_val = size(C0, 2)
    P0 = C0 * C0'
    Q0 = Matrix{ComplexF64}(I, N, N) .- P0

    # Symmetries commuting with F0 and P0: tz (exact), Pi (exact), Rz = (-1)^(m-1/2) (exact), i*Rx (exact)
    # Using real eigenvectors inside each (tz, π, r_z) block keeps orbitals strictly real and splits
    # Kramers pairs cleanly under R_x, while i*R_x inside (tz, π) splits r_x = ±1.
    # For D2h irrep projection on Slater determinants, let's build R_x unitary matrix directly in HF basis!
    tz_vec = [mp.tz < 0 ? -1 : 1 for mp in data.morbs]
    Rz = diagm([ComplexF64(exp(1im * pi * (0.5 * mp.m2 - 0.5))) for mp in data.morbs])

    # Project F0 separately into occupied (P0) and unoccupied (Q0) subspaces, then diagonalize inside
    # (tz, π, r_z) sectors cleanly.
    orb_C = zeros(ComplexF64, N, N)
    orb_eps = zeros(Float64, N)
    orb_tz = zeros(Int, N)
    orb_pi = zeros(Int, N)
    orb_rz = zeros(Int, N)

    # Diagonalize P0*F0*P0 and Q0*F0*Q0 inside each (tz, π, r_z) block
    occ_idx = 1
    vir_idx = A_val + 1
    for tz in (-1, 1), pi_s in (1, -1), rz_s in (1, -1)
        sub = [k for k in 1:N if tz_vec[k] == tz &&
               round(Int, real(Pi_op[k, k])) == pi_s &&
               round(Int, real(Rz[k, k])) == rz_s]
        isempty(sub) && continue
        m = length(sub)
        Psub = real.(P0[sub, sub])
        Fsub = real.(F0[sub, sub])
        evP = eigen(Symmetric(0.5 .* (Psub .+ Psub')))
        n_occ_blk = count(>(0.5), evP.values)
        n_vir_blk = m - n_occ_blk

        if n_occ_blk > 0
            Uocc = evP.vectors[:, (m - n_occ_blk + 1):m]
            Focc = Symmetric(0.5 .* (Uocc' * Fsub * Uocc .+ (Uocc' * Fsub * Uocc)'))
            evf = eigen(Focc)
            vecs = Uocc * evf.vectors
            for j in 1:n_occ_blk
                orb_C[sub, occ_idx] .= ComplexF64.(vecs[:, j])
                orb_eps[occ_idx] = evf.values[j]
                orb_tz[occ_idx] = tz
                orb_pi[occ_idx] = pi_s
                orb_rz[occ_idx] = rz_s
                occ_idx += 1
            end
        end
        if n_vir_blk > 0
            Uvir = evP.vectors[:, 1:n_vir_blk]
            Fvir = Symmetric(0.5 .* (Uvir' * Fsub * Uvir .+ (Uvir' * Fsub * Uvir)'))
            evf = eigen(Fvir)
            vecs = Uvir * evf.vectors
            for j in 1:n_vir_blk
                orb_C[sub, vir_idx] .= ComplexF64.(vecs[:, j])
                orb_eps[vir_idx] = evf.values[j]
                orb_tz[vir_idx] = tz
                orb_pi[vir_idx] = pi_s
                orb_rz[vir_idx] = rz_s
                vir_idx += 1
            end
        end
    end
    @assert occ_idx == A_val + 1 && vir_idx == N + 1

    # Sort hole states (1:A_val) and particle states ((A_val+1):N) by increasing HF energy
    p_h = sortperm(orb_eps[1:A_val])
    p_p = sortperm(orb_eps[(A_val + 1):N]) .+ A_val
    perm = vcat(p_h, p_p)
    orb_C = orb_C[:, perm]
    orb_eps = orb_eps[perm]
    orb_tz = orb_tz[perm]
    orb_pi = orb_pi[perm]
    orb_rz = orb_rz[perm]

    return (C=orb_C, eps=orb_eps, tz=orb_tz, pi=orb_pi, rz=orb_rz)
end

function compute_rmt_metrics(evals::Vector{Float64}; label::String="")
    E = sort(evals)
    m = length(E)
    if m < 25
        return (n=m, n_deg=0, r_mean=NaN, r_err=NaN, beta_brody=NaN)
    end
    # Count exact/near degeneracies (< 1e-9 MeV) before unfolding check
    diffs_raw = diff(E)
    n_deg = count(<(1e-9), diffs_raw)

    # Smooth degree-4 polynomial unfolding of cumulative staircase N(E)
    E_shift = E .- E[1]
    scale = max(E[end] - E[1], 1e-12)
    x = E_shift ./ scale
    Xmat = hcat(ones(m), x, x.^2, x.^3, x.^4)
    y = collect(1.0:Float64(m))
    coeffs = Xmat \ y
    E_unf = Xmat * coeffs
    s_raw = diff(E_unf)
    # Guard any tiny negative polynomial wiggle with raw local scaling fallback
    if any(<=(0.0), s_raw)
        coeffs2 = hcat(ones(m), x, x.^2) \ y
        E_unf = hcat(ones(m), x, x.^2) * coeffs2
        s_raw = diff(E_unf)
        if any(<=(0.0), s_raw)
            s_raw = max.(diffs_raw, 1e-12)
        end
    end
    s = s_raw ./ mean(s_raw)

    # Level-spacing ratio r_n = min(s_n, s_{n-1}) / max(s_n, s_{n-1}) using raw spacings
    s_loc = diffs_raw
    ratios = Float64[]
    sizehint!(ratios, length(s_loc) - 1)
    for k in 2:length(s_loc)
        a = s_loc[k - 1]; b = s_loc[k]
        mx = max(a, b)
        mx <= 0.0 && continue
        push!(ratios, min(a, b) / mx)
    end
    r_mean = mean(ratios)
    r_err = std(ratios) / sqrt(length(ratios))

    # Brody MLE fit on unfolded positive spacings s (clamp tiny 1e-15 floor)
    s_pos = max.(s, 1e-12)
    function brody_ll(beta::Float64)::Float64
        g = gamma_lanczos((beta + 2.0) / (beta + 1.0))
        b_coef = g^(beta + 1.0)
        ll = 0.0
        @inbounds for sv in s_pos
            ll += log((beta + 1.0) * b_coef) + beta * log(sv) - b_coef * sv^(beta + 1.0)
        end
        return ll
    end
    best_b = 0.0
    best_ll = -Inf
    for b_cand in 0.0:0.01:1.5
        ll = brody_ll(b_cand)
        if ll > best_ll
            best_ll = ll
            best_b = b_cand
        end
    end
    lo_b = max(0.0, best_b - 0.02)
    hi_b = min(1.5, best_b + 0.02)
    for b_cand in range(lo_b, hi_b; length=201)
        ll = brody_ll(b_cand)
        if ll > best_ll
            best_ll = ll
            best_b = b_cand
        end
    end

    return (n=m, n_deg=n_deg, r_mean=r_mean, r_err=r_err, beta_brody=best_b)
end

mean(v::AbstractVector{<:Real}) = sum(v) / length(v)
std(v::AbstractVector{<:Real}) = sqrt(sum((x - mean(v))^2 for x in v) / max(1, length(v) - 1))

# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

function main()
    t0 = time()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Live 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24, Chiral NN+2n3n)")
    logline("QGT Robertson-Schrodinger / Berry Curvature & Brody / AZ <r> RMT Crossover (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_2n3n = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT_2n3n.snt"
    rho_3n = real.(deserialize("/home/goutev/ge64-model/runs/64Ge/hfb_ca40_3n_rho.jls"))
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20_op = ComplexF64.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22_op = ComplexF64.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                                   (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))

    C_seed0 = solve_constrained_octupole_slater(
        H, zeros(60, 60), extract_slater_orbitals(rho_3n, 24), 0.0; n_iter=150
    )
    C0_raw = solve_unconstrained_grassmann_hf(H, C_seed0; n_iter=260)

    # 3D chiral tilted-axis cranking operator (Jx + Jy + Jz)/sqrt(3) breaks T, R_x, R_y, R_z AND Θ_x, Θ_y, Θ_z!
    J_crank = (1.0 / sqrt(3.0)) .* (Jops.Jx .+ Jops.Jy .+ Jops.Jz)

    V_fock = build_sparse_fock_operator(H)
    C0 = copy(C0_raw)
    rho0 = C0 * C0'
    hf_res = Inf
    for _ in 1:1500
        F_pol = slater_fock_matrix_complex(H, V_fock, rho0)
        ev_pol = eigen(Hermitian(0.5 .* (F_pol .+ F_pol')))
        C_new = Matrix{ComplexF64}(ev_pol.vectors[:, 1:24])
        rho_new = C_new * C_new'
        hf_res = norm(rho_new - rho0)
        if hf_res < 1e-12
            C0 = C_new
            rho0 = rho_new
            break
        end
        rho0 = 0.65 .* rho0 .+ 0.35 .* rho_new
        C0 = C_new
    end
    F_fin0 = slater_fock_matrix_complex(H, V_fock, rho0)
    C0 = ComplexF64.(real.(eigen(Hermitian(0.5 .* (F_fin0 .+ F_fin0'))).vectors[:, 1:24]))
    C0 = Matrix(qr(C0).Q)
    rho0 = C0 * C0'
    E_hf_ref = real(slater_two_body_energy(H, rho0))
    inv_ref = quadrupole_tensor_invariants(rho0, Qfull)
    logline(@sprintf("Converged unconstrained HF: E_HF=%.6f MeV | Qtot=%.3f | gamma_SO3=%.2f deg | scf_res=%.3e",
                     E_hf_ref, inv_ref.Qtot, inv_ref.gamma_deg, hf_res))

    rho_test = rho0 .+ 0.05 .* Jops.Jy
    fock_sp_err = norm(slater_fock_matrix_complex(H, V_fock, rho_test) .- slater_fock_matrix_complex_ref(H, rho_test))
    logline(@sprintf("Sparse complex Fock verification error: %.3e", fock_sp_err))
    @assert fock_sp_err < 1e-12

    # -----------------------------------------------------------------------
    # PART A: QGT Metric & Berry Curvature on 5x5 Triaxial (λ20, λ22) Surface
    # -----------------------------------------------------------------------
    logline("\n--- PART A: QGT Metric g_{μν}(λ20, λ22) & Berry Curvature Ω_{12}(λ20, λ22) ---")

    res_w0 = measure_qgt_surface(H, V_fock, Q20_op, Q22_op, Qfull, J_crank, 0.00, C0)
    res_w4 = measure_qgt_surface(H, V_fock, Q20_op, Q22_op, Qfull, J_crank, 0.40, C0)

    logline(@sprintf("  [ħω = 0.00 MeV, T-symmetric]  min det(g)=%.4e | max |Ω12|=%.4e | min(det_g - Ω12²/4)=%.4e | crt_err=%.3e",
                     minimum(res_w0.det_g), maximum(abs.(res_w0.Om12)), minimum(res_w0.margin), res_w0.center_crt_err))
    logline(@sprintf("  [ħω = 0.40 MeV, tilted crank] min det(g)=%.4e | max |Ω12|=%.4e | min(det_g - Ω12²/4)=%.4e | max η=%.4f | crt_err=%.3e",
                     minimum(res_w4.det_g), maximum(abs.(res_w4.Om12)), minimum(res_w4.margin),
                     maximum(res_w4.sat_eta), res_w4.center_crt_err))
    logline(@sprintf("  Plaquette flux vs integrated Ω12 (ħω=0.40): sum Φ_plaq=%.6f rad | sum Ω_avg*dA=%.6f rad | max |Δ|=%.3e | max|Q_gram-Q_raw|=%.3e",
                     sum(res_w4.plaq_phi), sum(res_w4.plaq_int_om),
                     maximum(abs.(res_w4.plaq_phi .- res_w4.plaq_int_om)),
                     maximum(res_w4.d_gram_raw)))

    logline("\n  Selected (λ20, λ22) grid points at |ħω| = 0.40 MeV (3D chiral (Jx+Jy+Jz)/√3):")
    logline("    ( λ20 ,  λ22 ) | Qtot  |  γ°  |   g11    |   g12    |   g22    |  det(g)  |   Ω12    | det_g - Ω²/4 |  η")
    for i in 1:length(res_w4.l20), j in 1:length(res_w4.l22)
        if (i in (1, 3, 5) && j in (1, 3, 5)) || abs(res_w4.Om12[i, j]) == maximum(abs.(res_w4.Om12))
            logline(@sprintf("    (%+5.2f,%+6.3f) | %5.2f | %4.1f | %8.3f | %+8.3f | %8.3f | %8.3f | %+8.4f | %12.4e | %.4f",
                             res_w4.l20[i], res_w4.l22[j], res_w4.Qtot[i, j], res_w4.gamma[i, j],
                             res_w4.g11[i, j], res_w4.g12[i, j], res_w4.g22[i, j],
                             res_w4.det_g[i, j], res_w4.Om12[i, j], res_w4.margin[i, j], res_w4.sat_eta[i, j]))
        end
    end

    @assert maximum(abs.(res_w0.Om12)) < 1e-10 "Expected zero Berry curvature at ω=0, got $(maximum(abs.(res_w0.Om12)))"
    @assert minimum(res_w0.margin) >= -1e-12 "Robertson-Schrodinger violated at ω=0"
    @assert minimum(res_w4.margin) >= -1e-12 "Robertson-Schrodinger violated at ω=0.40"
    @assert maximum(abs.(res_w4.Om12)) > 1e-4 "Expected nonzero Berry curvature under tilted cranking"
    @assert res_w4.center_crt_err < 1e-11 "Ozaki-II CRT cross-check error too large: $(res_w4.center_crt_err)"

    # -----------------------------------------------------------------------
    # PART B: Single-Symmetry-Sector CI + Brody & Altland-Zirnbauer <r>
    # -----------------------------------------------------------------------
    logline("\n--- PART B: Brody β & Altland-Zirnbauer <r> Crossover Across Ex (40Ca-core 64Ge) ---")

    F0 = ComplexF64.(slater_fock_matrix(H, real.(rho0)))
    hf = build_d2h_symmetric_hf_basis(data, F0, C0, Pi_op, Jops)
    N = H.N
    A_val = 24

    # Check exact diagonalization of F0 in the D2h HF basis
    F_hf = hf.C' * F0 * hf.C
    brillouin_err = maximum(abs.(F_hf[(A_val + 1):N, 1:A_val]))
    logline(@sprintf("  HF Brillouin residual max |F_ph| = %.3e MeV", brillouin_err))
    @assert brillouin_err < 1e-8

    h_hf = hf.C' * H.h * hf.C
    V_hf = transform_two_body_hf(data.V, hf.C)

    # Check exact reference energy in HF basis via 0p0h Slater-Condon
    vac_mask = (UInt64(1) << A_val) - UInt64(1)
    E0_sc = real(slater_condon_element(vac_mask, vac_mask, h_hf, V_hf))
    dE_vac = abs(E0_sc - E_hf_ref)
    logline(@sprintf("  Two-body HF transform check: E0_SC=%.8f MeV vs E_HF=%.8f MeV (|Δ|=%.3e)",
                     E0_sc, E_hf_ref, dE_vac))
    @assert dE_vac < 1e-10

    # Build (tz=0, π=+1, rz=+1) 0p0h + 1p1h + lowest 2p2h configurations
    holes = 1:A_val
    parts = (A_val + 1):N

    dets_rz1 = UInt64[vac_mask]
    e0_rz1 = Float64[0.0]

    # 1p1h states (π=+1, rz=+1, same tz)
    for h1 in holes, p1 in parts
        hf.tz[h1] == hf.tz[p1] || continue
        hf.pi[h1] == hf.pi[p1] || continue
        hf.rz[h1] == hf.rz[p1] || continue
        m = (vac_mask & ~(UInt64(1) << (h1 - 1))) | (UInt64(1) << (p1 - 1))
        push!(dets_rz1, m)
        push!(e0_rz1, hf.eps[p1] - hf.eps[h1])
    end
    n_1p1h_rz1 = length(dets_rz1) - 1

    # Generate all 2p2h candidates with (tz=0, π=+1, rz=+1) and keep lowest up to target dim
    cand_2p2h = Tuple{Float64, UInt64}[]
    for idx_h1 in 1:A_val
        h1 = idx_h1
        for idx_h2 in (idx_h1 + 1):A_val
            h2 = idx_h2
            tz_h = hf.tz[h1] + hf.tz[h2]
            pi_h = hf.pi[h1] * hf.pi[h2]
            rz_h = hf.rz[h1] * hf.rz[h2]
            for p1 in (A_val + 1):N
                for p2 in (p1 + 1):N
                    (hf.tz[p1] + hf.tz[p2] == tz_h) || continue
                    (hf.pi[p1] * hf.pi[p2] == pi_h) || continue
                    (hf.rz[p1] * hf.rz[p2] == rz_h) || continue
                    de0 = hf.eps[p1] + hf.eps[p2] - hf.eps[h1] - hf.eps[h2]
                    m = (vac_mask & ~(UInt64(1) << (h1 - 1)) & ~(UInt64(1) << (h2 - 1))) |
                        (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1))
                    push!(cand_2p2h, (de0, m))
                end
            end
        end
    end
    sort!(cand_2p2h; by=first)
    # Keep top 2p2h states inside (π=+1, rz=+1) so total dimension D ~ 1800, then isolate Rx = +1 irrep!
    # Wait: because [H_CI(0), Rx] = 0 inside the rz=+1 block, Rx splits ~1800 into two clean ~900 irreps!
    max_2p2h = min(length(cand_2p2h), 1700)
    for k in 1:max_2p2h
        push!(dets_rz1, cand_2p2h[k][2])
        push!(e0_rz1, cand_2p2h[k][1])
    end

    # Skip full (π=+1, rz=+1) diagonalization; construct exact pure D2h A1 (π=+1, rx=+1, rz=+1) block directly!
    # First build HF basis diagonalizing (tz, π, i*Rx_sp) inside P0=rho0 and Q0=I-rho0:
    Rx_sp = exp(1.0im * pi * Jops.Jx) # unitary, Rx_sp^2 = -I on single fermion
    # Build HF basis diagonalizing (tz, π, i*Rx_sp) inside P0 and Q0:
    tz_vec = [mp.tz < 0 ? -1 : 1 for mp in data.morbs]
    Rx_herm = 1.0im .* Rx_sp # Hermitian with eigenvalues ±1!
    Rx_herm = 0.5 .* (Rx_herm .+ Rx_herm')

    orb_Cx = zeros(ComplexF64, N, N)
    orb_epsx = zeros(Float64, N)
    orb_tzx = zeros(Int, N)
    orb_pix = zeros(Int, N)
    orb_sx = zeros(Int, N) # eigenvalue of i*Rx_sp in {+1, -1}
    Rz_sp = diagm([ComplexF64(exp(1im * pi * (0.5 * mp.m2 - 0.5))) for mp in data.morbs])

    occ_i = 1
    vir_i = A_val + 1
    for tz in (-1, 1), pi_s in (1, -1)
        sub = [k for k in 1:N if tz_vec[k] == tz && round(Int, real(Pi_op[k, k])) == pi_s]
        isempty(sub) && continue
        m = length(sub)
        Psub = rho0[sub, sub]
        Fsub = F0[sub, sub]
        evP = eigen(Hermitian(0.5 .* (Psub .+ Psub')))
        no = count(>(0.5), evP.values)
        nv = m - no

        for (is_occ, cols) in ((true, (m - no + 1):m), (false, 1:nv))
            isempty(cols) && continue
            Usub = evP.vectors[:, cols]
            Rsub = Usub' * Rx_herm[sub, sub] * Usub
            evR = eigen(Hermitian(0.5 .* (Rsub .+ Rsub')))
            # Split into s_x = -1 and s_x = +1
            for sgn in (-1, 1)
                idx_s = sgn == -1 ? findall(<(0.0), evR.values) : findall(>(0.0), evR.values)
                isempty(idx_s) && continue
                Us = Usub * evR.vectors[:, idx_s]
                Fblk = Us' * Fsub * Us
                evf = eigen(Hermitian(0.5 .* (Fblk .+ Fblk')))
                vecs = Us * evf.vectors
                for j in 1:size(vecs, 2)
                    target = is_occ ? occ_i : vir_i
                    orb_Cx[sub, target] .= vecs[:, j]
                    orb_epsx[target] = evf.values[j]
                    orb_tzx[target] = tz
                    orb_pix[target] = pi_s
                    orb_sx[target] = sgn
                    if is_occ
                        occ_i += 1
                    else
                        vir_i += 1
                    end
                end
            end
        end
    end
    @assert occ_i == A_val + 1 && vir_i == N + 1
    perm_x = vcat(sortperm(orb_epsx[1:A_val]), sortperm(orb_epsx[(A_val + 1):N]) .+ A_val)
    Cx = orb_Cx[:, perm_x]
    epsx = orb_epsx[perm_x]
    tzx = orb_tzx[perm_x]
    pix = orb_pix[perm_x]
    sx = orb_sx[perm_x]

    # Verify Rz maps each orbital cleanly to a partner of opposite sx (up to unitary within degenerate Kramers pair)
    Rz_xbasis = Cx' * Rz_sp * Cx
    h_x = Cx' * H.h * Cx
    V_x = transform_two_body_hf(data.V, Cx)
    # Check vacuum R_x eigenvalue = prod_{h=1}^{24} (-i * sx[h]) = (-i)^24 * prod sx[h] = prod sx[h]
    vac_sx = prod(sx[1:A_val])
    logline(@sprintf("  D2h (i*Rx) HF basis check: vac_sx=%+d | E0=%.8f MeV",
                     vac_sx, real(slater_condon_element(vac_mask, vac_mask, h_x, V_x))))

    # Build pure (π=+1, rx=+1) configurations (0p0h + 1p1h + lowest 2p2h) in Cx basis!
    dets_rx = UInt64[vac_mask]
    e0_rx = Float64[0.0]
    for h1 in 1:A_val, p1 in (A_val + 1):N
        tzx[h1] == tzx[p1] || continue
        pix[h1] == pix[p1] || continue
        sx[h1] == sx[p1] || continue
        push!(dets_rx, (vac_mask & ~(UInt64(1) << (h1 - 1))) | (UInt64(1) << (p1 - 1)))
        push!(e0_rx, epsx[p1] - epsx[h1])
    end
    n_1p1h_rx = length(dets_rx) - 1
    cand_rx = Tuple{Float64, UInt64}[]
    for h1 in 1:A_val, h2 in (h1 + 1):A_val
        tzh = tzx[h1] + tzx[h2]; pih = pix[h1] * pix[h2]; sxh = sx[h1] * sx[h2]
        for p1 in (A_val + 1):N, p2 in (p1 + 1):N
            (tzx[p1] + tzx[p2] == tzh) || continue
            (pix[p1] * pix[p2] == pih) || continue
            (sx[p1] * sx[p2] == sxh) || continue
            de0 = epsx[p1] + epsx[p2] - epsx[h1] - epsx[h2]
            m = (vac_mask & ~(UInt64(1) << (h1 - 1)) & ~(UInt64(1) << (h2 - 1))) |
                (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1))
            push!(cand_rx, (de0, m))
        end
    end
    sort!(cand_rx; by=first)
    keep_rx = min(length(cand_rx), 1500)
    for k in 1:keep_rx
        push!(dets_rx, cand_rx[k][2])
        push!(e0_rx, cand_rx[k][1])
    end
    H_rx = build_ci_matrix(dets_rx, h_x, V_x)

    # Exact Rz involution on the `dets_rx` subspace? Wait: Rz might slightly leak out of truncated 2p2h
    # if Kramers partners straddle the E0 cutoff, so compute Rz in `Cx` basis ONLY on orbital pairs where
    # |Rz_xbasis| has clean 1-to-1 pairing, OR check `evals_H_rx` directly vs `Rx` + `Rz`!
    # Wait: even cleaner: build the many-body operator P_z = prod_{a=1}^N ... no, Rz commutes with H_rx
    # modulo tiny cutoff leakage! Instead, build the EXACT 1-to-1 matched `cand_rx` cutoff using Kramers-partner
    # invariance, OR build the `(tz, π)` orbital basis that diagonalizes F0 + 1e-9*(Rz? no Rz anticommutes with Rx on single fermion!)
    # Wait: on 2-particle states `(a, b)`, `[R_z, R_x] = 0`! On 1-particle states, `R_z` flips `s_x -> -s_x` with
    # EXACT partner `kbar` (since `eps` is Kramers-degenerate, if we keep degenerate pairs together, `R_z`
    # leaves `dets_rx` invariant!). Let's verify `Rz_CI` matrix on `dets_rx` directly or check `Rz_xbasis`!
    # Even simpler: identify for each orbital `i` its unique maximum-overlap `Rz` partner `kbar[i]`:
    kbar = [argmax(abs.(Rz_xbasis[:, i])) for i in 1:N]
    rz_leak = maximum([1.0 - abs(Rz_xbasis[kbar[i], i]) for i in 1:N])
    logline(@sprintf("  (π=+1, rx=+1) CI space: dim=%d (1p1h=%d, 2p2h=%d) | Rz-pairing leak=%.3e",
                     length(dets_rx), n_1p1h_rx, keep_rx, rz_leak))

    # Build the exact Rz operator on `dets_rx` (each `det` maps to single `det_bar` if kbar is a permutation!)
    # Note: on `vac_mask`, Rz(vac) = ±vac (since vac fills all 24 hole orbitals closed under Rz).
    # Build Rz_CI unitary on `dets_rx` and split into Rz=+1 (totally symmetric D2h A_1) & Rz=-1!
    det_to_idx = Dict(d => idx for (idx, d) in enumerate(dets_rx))
    # Ensure closed under Rz pairing so Rz is an exact unitary involution inside the truncated basis:
    function map_det_rz(d::UInt64)::Tuple{UInt64, ComplexF64}
        pos = bit_positions(d)
        # Apply Rz_xbasis one orbital at a time via kbar permutation + phase
        # Specifically: c^\dagger_i -> sum_j Rz[j, i] c^\dagger_j = Rz[kbar[i], i] c^\dagger_{kbar[i]}
        phase = one(ComplexF64)
        new_pos = Vector{Int}(undef, length(pos))
        for (idx, p) in enumerate(pos)
            kp = kbar[p]
            phase *= Rz_xbasis[kp, p]
            new_pos[idx] = kp
        end
        # Sort new_pos to canonical ascending order, counting swap parity!
        swaps = 0
        for a in 1:length(new_pos), b in (a + 1):length(new_pos)
            if new_pos[a] > new_pos[b]
                new_pos[a], new_pos[b] = new_pos[b], new_pos[a]
                swaps += 1
            end
        end
        if isodd(swaps)
            phase = -phase
        end
        m = zero(UInt64)
        for kp in new_pos
            m |= UInt64(1) << (kp - 1)
        end
        return m, phase
    end

    # Collect symmetric combinations inside closed orbits under Rz
    if rz_leak < 1e-8
        # Build exact Rz matrix on closed subset of `dets_rx`
        closed_idx = Int[]
        for (idx, d) in enumerate(dets_rx)
            dbar, _ = map_det_rz(d)
            if haskey(det_to_idx, dbar)
                push!(closed_idx, idx)
            end
        end
        dets_closed = dets_rx[closed_idx]
        H_rx_cl = H_rx[closed_idx, closed_idx]
        Dcl = length(dets_closed)
        cl_map = Dict(d => idx for (idx, d) in enumerate(dets_closed))
        Rz_cl = zeros(ComplexF64, Dcl, Dcl)
        for (i, d) in enumerate(dets_closed)
            dbar, ph = map_det_rz(d)
            j = cl_map[dbar]
            Rz_cl[j, i] = ph
        end
        # Make Rz_cl^2 = ±I normalized to +I eigenvalue (±1): note for A=24, Rz^2 = (-1)^24 = +1!
        Rz_cl = 0.5 .* (Rz_cl .+ Rz_cl')
        comm_H_Rz = norm(H_rx_cl * Rz_cl - Rz_cl * H_rx_cl) / max(1.0, norm(H_rx_cl))
        evRz = eigen(Hermitian(Rz_cl))
        idx_A1 = findall(>(0.0), evRz.values)
        U_A1 = evRz.vectors[:, idx_A1]
        H_A1 = Hermitian(0.5 .* (U_A1' * H_rx_cl * U_A1 .+ (U_A1' * H_rx_cl * U_A1)'))
        evals_A1 = eigvals(H_A1) .- E0_sc
        logline(@sprintf("  Pure D2h A_1 irrep (π=+1, rx=+1, rz=+1): dim=%d | ||[H,Rz]||/||H||=%.3e",
                         length(evals_A1), comm_H_Rz))
    else
        evals_A1 = eigvals(Hermitian(H_rx)) .- E0_sc
        logline("  Warning: Rz-pairing leak=$(rz_leak), using (π=+1, rx=+1) block dim=$(length(evals_A1))")
    end

    # Diagonal H_0 baseline in (π=+1, rx=+1)
    m_H0 = compute_rmt_metrics(e0_rx[2:end]; label="H0_Poisson")
    m_A1_all = compute_rmt_metrics(evals_A1; label="D2h_A1_all")

    # Watch integrable-to-RMT crossover across 4 excitation energy Ex quartiles in pure A_1 sector!
    nA1 = length(evals_A1)
    logline(@sprintf("\n  %-36s | %5s | %4s | %8s | %8s | %6s | %s",
                     "Sector / Ex Window", "N_lv", "Deg", "<r>", "±err", "β_Brody", "Ex Range [MeV]"))
    logline("  " * "-"^96)
    logline(@sprintf("  %-36s | %5d | %4d | %8.4f | %8.4f | %7.3f | [%.2f, %.2f] (Poisson ref: <r>=0.3863)",
                     "Unperturbed H0 (1p1h+2p2h diag)", m_H0.n, m_H0.n_deg,
                     m_H0.r_mean, m_H0.r_err, m_H0.beta_brody, minimum(e0_rx), maximum(e0_rx)))
    logline(@sprintf("  %-36s | %5d | %4d | %8.4f | %8.4f | %7.3f | [%.2f, %.2f] (GOE ref: 0.5307)",
                     "Zero-cranking D2h A1 (full bulk)", m_A1_all.n, m_A1_all.n_deg,
                     m_A1_all.r_mean, m_A1_all.r_err, m_A1_all.beta_brody, evals_A1[1], evals_A1[end]))

    q_bounds = [round(Int, 1 + (k - 1) * (nA1 - 1) / 4) for k in 1:5]
    win_names = ["D2h A1 Q1 (low Ex, collective/1p1h)",
                 "D2h A1 Q2 (lower-mid Ex crossover)",
                 "D2h A1 Q3 (upper-mid Ex, RMT bulk)",
                 "D2h A1 Q4 (high Ex, chaotic sea)"]
    m_A1_wins = Any[]
    for w in 1:4
        lo = q_bounds[w]; hi = q_bounds[w + 1]
        subE = evals_A1[lo:hi]
        mw = compute_rmt_metrics(subE)
        push!(m_A1_wins, mw)
        logline(@sprintf("  %-36s | %5d | %4d | %8.4f | %8.4f | %7.3f | [%.2f, %.2f]",
                         win_names[w], mw.n, mw.n_deg, mw.r_mean, mw.r_err, mw.beta_brody, subE[1], subE[end]))
    end

    # Now Tilted-Axis Cranking |ħω| = 0.40 MeV (-(Jx+Jy)/sqrt(2)): breaks D2h signatures & T!
    # Build (π=+1, T_z=0) basis of size ~1100 (0p0h + all π=+1 1p1h + lowest π=+1 2p2h) in Cx basis,
    # evaluate H_CI(ω=0.40) = H_CI(0) - 0.40 * J_crank_CI, and compare <r> and β_Brody (AZ class AI -> A)!
    dets_pi1 = UInt64[vac_mask]
    for h1 in 1:A_val, p1 in (A_val + 1):N
        tzx[h1] == tzx[p1] || continue
        pix[h1] == pix[p1] || continue
        push!(dets_pi1, (vac_mask & ~(UInt64(1) << (h1 - 1))) | (UInt64(1) << (p1 - 1)))
    end
    n_1p1h_pi1 = length(dets_pi1) - 1
    cand_pi1 = Tuple{Float64, UInt64}[]
    for h1 in 1:A_val, h2 in (h1 + 1):A_val
        tzh = tzx[h1] + tzx[h2]; pih = pix[h1] * pix[h2]
        for p1 in (A_val + 1):N, p2 in (p1 + 1):N
            (tzx[p1] + tzx[p2] == tzh) || continue
            (pix[p1] * pix[p2] == pih) || continue
            de0 = epsx[p1] + epsx[p2] - epsx[h1] - epsx[h2]
            m = (vac_mask & ~(UInt64(1) << (h1 - 1)) & ~(UInt64(1) << (h2 - 1))) |
                (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1))
            push!(cand_pi1, (de0, m))
        end
    end
    sort!(cand_pi1; by=first)
    keep_pi1 = min(length(cand_pi1), 1000)
    for k in 1:keep_pi1
        push!(dets_pi1, cand_pi1[k][2])
    end

    J_crank_x = Cx' * J_crank * Cx
    H_pi1_0 = build_ci_matrix(dets_pi1, h_x, V_x)
    J_pi1_CI = build_ci_onebody_matrix(dets_pi1, J_crank_x)
    H_pi1_w4 = Hermitian(0.5 .* ((H_pi1_0 .- 0.40 .* J_pi1_CI) .+ (H_pi1_0 .- 0.40 .* J_pi1_CI)'))
    evals_w4_all = eigvals(H_pi1_w4) .- E0_sc
    m_w4_all = compute_rmt_metrics(evals_w4_all)
    m_w4_mid = compute_rmt_metrics(evals_w4_all[(round(Int, 0.25 * length(evals_w4_all))):(round(Int, 0.85 * length(evals_w4_all)))])

    logline(@sprintf("  %-36s | %5d | %4d | %8.4f | %8.4f | %7.3f | [%.2f, %.2f] (GUE ref: 0.5996)",
                     "Tilted-cranked |ħω|=0.40 (full π=+1)", m_w4_all.n, m_w4_all.n_deg,
                     m_w4_all.r_mean, m_w4_all.r_err, m_w4_all.beta_brody, evals_w4_all[1], evals_w4_all[end]))
    logline(@sprintf("  %-36s | %5d | %4d | %8.4f | %8.4f | %7.3f | [%.2f, %.2f]",
                     "Tilted-cranked |ħω|=0.40 (25-85% Ex)", m_w4_mid.n, m_w4_mid.n_deg,
                     m_w4_mid.r_mean, m_w4_mid.r_err, m_w4_mid.beta_brody,
                     evals_w4_all[round(Int, 0.25 * length(evals_w4_all))],
                     evals_w4_all[round(Int, 0.85 * length(evals_w4_all))]))

    # Sanity assertions on RMT diagnostics
    @assert m_A1_all.n_deg == 0 "Found accidental exact degeneracies in pure D2h A1 sector"
    @assert m_w4_all.n_deg == 0 "Found accidental exact degeneracies in tilted-cranked π=+1 sector"
    @assert m_A1_all.r_mean > m_H0.r_mean + 0.05 "Expected GOE repulsion > Poisson H0"
    @assert m_w4_mid.r_mean > m_A1_all.r_mean "Expected AZ class A (GUE) <r> > class AI (GOE) <r>"

    elapsed = time() - t0
    logline(@sprintf("\nSummary: min(det_g - Ω12²/4) = %.4e | max |Ω12|(0.40) = %.4f | <r>: H0=%.4f -> A1(GOE)=%.4f -> Cranked(GUE)=%.4f | elapsed=%.2fs",
                     minimum(res_w4.margin), maximum(abs.(res_w4.Om12)),
                     m_H0.r_mean, m_A1_all.r_mean, m_w4_mid.r_mean, elapsed))
    logline("ALL_GE64_QGT_BERRY_RMT_CHECKS_PASSED")

    mkpath(dirname(REPORT_PATH))
    open(REPORT_PATH, "w") do io
        for ln in lines
            println(io, ln)
        end
    end
    println("Saved report to ", REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
