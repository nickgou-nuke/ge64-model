#!/usr/bin/env julia
#=
GB10 Verification of T_d^D / O_h^D Double Point-Group Spinor Symmetry,
Tetrahedral Harmonic beta_32 (xyz), Cubic lambda=4, and Live 64Ge
(40Ca-core NN+2n3n) Constrained Q_32 + 3^- Majorana Octahedral Multipoles.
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

const REPORT_PATH = joinpath(@__DIR__, "runs", "tetrahedral_td_double_group_report.txt")

# ---------------------------------------------------------------------------
# Self-contained Majorana Star & T1..T4 Multipole Extractor (integer/1/2-int)
# ---------------------------------------------------------------------------

function majorana_stars_td(J::Real, fK::AbstractVector{<:Number}; tol::Float64=1e-12)
    twoJ = Int(round(2 * J))
    @assert abs(2 * J - twoJ) < 1e-12
    @assert length(fK) == twoJ + 1
    twoJ == 0 && return (stars_S2=NTuple{3, Float64}[], m_north=0, m_south=0)

    c = ComplexF64.(fK) ./ norm(fK)
    a = Vector{ComplexF64}(undef, twoJ + 1)
    for k in 0:twoJ
        sgn = isodd(twoJ - k) ? -1.0 : 1.0
        a[k + 1] = sgn * sqrt(Float64(binomial(BigInt(twoJ), BigInt(k)))) * c[k + 1]
    end
    cutoff = tol * max(maximum(abs, a), eps(Float64))
    nz = findall(x -> abs(x) > cutoff, a)
    m_north = nz[1] - 1
    d_deg = nz[end] - 1
    m_south = twoJ - d_deg
    deg_rem = d_deg - m_north

    stars_S2 = NTuple{3, Float64}[]
    for _ in 1:m_north
        push!(stars_S2, (0.0, 0.0, 1.0))
    end
    if deg_rem > 0
        sub_a = a[(m_north + 1):(d_deg + 1)]
        C = zeros(ComplexF64, deg_rem, deg_rem)
        for i in 1:(deg_rem - 1)
            C[i + 1, i] = 1.0 + 0.0im
        end
        C[:, end] .= .-(sub_a[1:deg_rem] ./ sub_a[end])
        for z in eigvals(C)
            r2 = abs2(z)
            inv_d = 1.0 / (1.0 + r2)
            push!(stars_S2, (2.0 * real(z) * inv_d, 2.0 * imag(z) * inv_d, (1.0 - r2) * inv_d))
        end
    end
    for _ in 1:m_south
        push!(stars_S2, (0.0, 0.0, -1.0))
    end
    return (; stars_S2, m_north, m_south)
end

function legendre_multipoles(stars_S2::AbstractVector{NTuple{3, Float64}})
    M = length(stars_S2)
    M == 0 && return (T1=0.0, T2=0.0, T3=0.0, T4=0.0)
    s1 = s2 = s3 = s4 = 0.0
    @inbounds for a in 1:M, b in 1:M
        na, nb = stars_S2[a], stars_S2[b]
        x = clamp(na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3], -1.0, 1.0)
        x2 = x * x
        s1 += x
        s2 += 0.5 * (3.0 * x2 - 1.0)
        s3 += 0.5 * (5.0 * x2 * x - 3.0 * x)
        s4 += 0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0)
    end
    invM2 = 1.0 / (M * M)
    return (T1=max(0.0, s1 * invM2), T2=max(0.0, s2 * invM2),
            T3=max(0.0, s3 * invM2), T4=max(0.0, s4 * invM2))
end

# ---------------------------------------------------------------------------
# Part A: Exact 3D Cartesian HO + Spin-Orbit + T_d^D / O_h^D Double Group
# ---------------------------------------------------------------------------

function build_1d_ho_ops(N_sh::Int)
    N_buf = N_sh + 6
    a = zeros(ComplexF64, N_buf, N_buf)
    ad = zeros(ComplexF64, N_buf, N_buf)
    for n in 1:(N_buf - 1)
        s = sqrt(Float64(n))
        a[n, n + 1] = s
        ad[n + 1, n] = s
    end
    x1 = (ad .+ a) ./ sqrt(2.0)
    p1 = (1.0im / sqrt(2.0)) .* (ad .- a)
    x2 = x1 * x1
    x4 = x2 * x2
    rng = 1:(N_sh + 1)
    id1 = Matrix{ComplexF64}(I, N_sh + 1, N_sh + 1)
    return (
        id = id1,
        x1 = x1[rng, rng],
        p1 = p1[rng, rng],
        x2 = x2[rng, rng],
        x4 = x4[rng, rng],
    )
end

function build_td_cartesian_basis(N_sh::Int)
    states = NTuple{3, Int}[]
    for N in 0:N_sh
        for nx in 0:N, ny in 0:(N - nx)
            nz = N - nx - ny
            push!(states, (nx, ny, nz))
        end
    end
    idx_map = Dict(st => k for (k, st) in enumerate(states))
    return states, idx_map
end

function lift_spatial_tensor(states, ops, Ax, Ay, Az)
    n_orb = length(states)
    M = zeros(ComplexF64, n_orb, n_orb)
    @inbounds for j in 1:n_orb
        nxj, nyj, nzj = states[j]
        for i in 1:n_orb
            nxi, nyi, nzi = states[i]
            val = Ax[nxi + 1, nxj + 1] * Ay[nyi + 1, nyj + 1] * Az[nzi + 1, nzj + 1]
            abs(val) > 1e-15 && (M[i, j] = val)
        end
    end
    return M
end

function count_multiplet_degeneracies(evals::Vector{Float64}; tol::Float64=1e-7)
    groups = Vector{Tuple{Float64, Int}}()
    for e in sort(evals)
        if isempty(groups) || abs(e - groups[end][1]) > tol
            push!(groups, (e, 1))
        else
            avg, cnt = groups[end]
            groups[end] = ((avg * cnt + e) / (cnt + 1), cnt + 1)
        end
    end
    return groups
end

function run_part_a!(logline)
    logline("\n--- Part A: 3D Cartesian HO + Spin-Orbit + T_d^D / O_h^D Spinor Multiplets (N_sh=6) ---")
    N_sh = 6
    ops = build_1d_ho_ops(N_sh)
    states, idx_map = build_td_cartesian_basis(N_sh)
    n_orb = length(states)
    n_so = 2 * n_orb
    @assert n_orb == 84 && n_so == 168

    # Spatial operators in n_orb = 84
    H_ho_orb = diagm(ComplexF64[Float64(nx + ny + nz) + 1.5 for (nx, ny, nz) in states])
    Pi_orb = diagm(ComplexF64[iseven(nx + ny + nz) ? 1.0 : -1.0 for (nx, ny, nz) in states])

    Lx_orb = lift_spatial_tensor(states, ops, ops.id, ops.x1, ops.p1) .-
             lift_spatial_tensor(states, ops, ops.id, ops.p1, ops.x1)
    Ly_orb = lift_spatial_tensor(states, ops, ops.p1, ops.id, ops.x1) .-
             lift_spatial_tensor(states, ops, ops.x1, ops.id, ops.p1)
    Lz_orb = lift_spatial_tensor(states, ops, ops.x1, ops.p1, ops.id) .-
             lift_spatial_tensor(states, ops, ops.p1, ops.x1, ops.id)

    Q32_orb = lift_spatial_tensor(states, ops, ops.x1, ops.x1, ops.x1)
    K4_orb = (lift_spatial_tensor(states, ops, ops.x4, ops.id, ops.id) .+
              lift_spatial_tensor(states, ops, ops.id, ops.x4, ops.id) .+
              lift_spatial_tensor(states, ops, ops.id, ops.id, ops.x4)) .-
             3.0 .* (lift_spatial_tensor(states, ops, ops.x2, ops.x2, ops.id) .+
                     lift_spatial_tensor(states, ops, ops.id, ops.x2, ops.x2) .+
                     lift_spatial_tensor(states, ops, ops.x2, ops.id, ops.x2))
    Q20_orb = 2.0 .* lift_spatial_tensor(states, ops, ops.id, ops.id, ops.x2) .-
              lift_spatial_tensor(states, ops, ops.x2, ops.id, ops.id) .-
              lift_spatial_tensor(states, ops, ops.id, ops.x2, ops.id)

    # Pauli matrices & spin-orbit 2(L . S)
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -1im; 1im 0]
    sz = ComplexF64[1 0; 0 -1]
    id2 = Matrix{ComplexF64}(I, 2, 2)
    id_orb = Matrix{ComplexF64}(I, n_orb, n_orb)

    twoLS = kron(sx, Lx_orb) .+ kron(sy, Ly_orb) .+ kron(sz, Lz_orb)
    L2_orb = Lx_orb * Lx_orb .+ Ly_orb * Ly_orb .+ Lz_orb * Lz_orb
    H_sph = kron(id2, H_ho_orb .- 0.02 .* L2_orb) .- 0.06 .* twoLS
    Q32 = kron(id2, Q32_orb)
    K4 = kron(id2, K4_orb)
    Q20 = kron(id2, Q20_orb)
    Pi = kron(id2, Pi_orb)

    # Explicit T_d^D double-group generators U(C3) and U(S4):
    # Spatial C3: |nx, ny, nz> -> |nz, nx, ny>
    C3_orb = zeros(ComplexF64, n_orb, n_orb)
    S4_orb = zeros(ComplexF64, n_orb, n_orb)
    for (j, (nx, ny, nz)) in enumerate(states)
        C3_orb[idx_map[(nz, nx, ny)], j] = 1.0
        S4_orb[idx_map[(ny, nx, nz)], j] = isodd(nx + nz) ? -1.0 : 1.0
    end
    U_C3_spin = cos(pi / 3) .* id2 .- (1.0im * sin(pi / 3) / sqrt(3.0)) .* (sx .+ sy .+ sz)
    U_S4_spin = cos(pi / 4) .* id2 .- (1.0im * sin(pi / 4)) .* sz
    U_C3 = kron(U_C3_spin, C3_orb)
    U_S4 = kron(U_S4_spin, S4_orb)

    @assert norm(U_C3^3 + Matrix{ComplexF64}(I, n_so, n_so)) < 1e-12
    @assert norm(U_S4^4 + Matrix{ComplexF64}(I, n_so, n_so)) < 1e-12
    @assert norm(U_C3' * U_C3 - Matrix{ComplexF64}(I, n_so, n_so)) < 1e-12
    @assert norm(U_S4' * U_S4 - Matrix{ComplexF64}(I, n_so, n_so)) < 1e-12

    # Verify Lean theorem tdDouble_low_j_splitting: m_{G_{3/2}}(j=k+1/2) = [0, 1, 1, 1, 2, 2]
    # Perturbative tetrahedral field splits each N_sh=5 harmonic-oscillator j-shell into T_d^D irreps!
    H_pert = Hermitian(0.5 .* ((H_sph .+ 1e-3 .* Q32) .+ (H_sph .+ 1e-3 .* Q32)'))
    @assert norm(H_pert * U_C3 - U_C3 * H_pert) < 1e-12
    @assert norm(H_pert * U_S4 - U_S4 * H_pert) < 1e-12
    ev_pert = eigvals(H_pert)
    # Inspect the lowest spinor-orbit shells N=0..5 stretched j=l+1/2:
    # 0s1/2 (1), 0p3/2 (2), 0d5/2 (3), 0f7/2 (4), 0g9/2 (5), 0h11/2 (6)
    g32_counts_low = Int[]
    # Group exact (N, l, j) spherical levels inside N_sh <= 5 by running cumulative count
    ev_sph = count_multiplet_degeneracies(eigvals(Hermitian(0.5 .* (H_sph .+ H_sph'))))
    stretch_dims = [2, 4, 6, 8, 10, 12]
    groups_pert = count_multiplet_degeneracies(ev_pert; tol=1e-9)
    # Extract stretched j = N + 1/2 subshell multiplicities from N = 0..5 lowest energy in each N shell
    for N in 0:5
        twoj = 2 * N + 1
        # In H_sph, within shell N, the lowest subshell is stretched j = N + 1/2 with degeneracy 2N+2
        sub_idxs = findall(g -> abs(g[1] - (N + 1.5 - 0.02 * N * (N + 1) - 0.06 * N)) < 1e-4, ev_sph)
        @assert length(sub_idxs) == 1 && ev_sph[sub_idxs[1]][2] == twoj + 1
        e_target = ev_sph[sub_idxs[1]][1]
        near = filter(g -> abs(g[1] - e_target) < 5e-3, groups_pert)
        @assert sum(g -> g[2], near) == twoj + 1
        @assert all(g -> g[2] == 2 || g[2] == 4, near)
        push!(g32_counts_low, count(g -> g[2] == 4, near))
    end
    @assert g32_counts_low == [0, 1, 1, 1, 2, 2]
    logline("  Low-j T_d^D G_{3/2} counts (j=1/2..11/2) = $(g32_counts_low) (matches Lean tdDouble_low_j_splitting)")

    # Finite T_d deformation (lambda32 = 0.08): check exact [H, U_C3] = [H, U_S4] = 0, broken parity,
    # pure {2, 4} multiplets, and shell gaps at Dudek magic numbers N in {16, 20, 32, 40, 56, 64, 70}
    H_td_raw = H_sph .+ 0.08 .* Q32
    H_td = Hermitian(0.5 .* (H_td_raw .+ H_td_raw'))
    comm_C3 = norm(H_td * U_C3 - U_C3 * H_td)
    comm_S4 = norm(H_td * U_S4 - U_S4 * H_td)
    comm_Pi_td = norm(H_td * Pi - Pi * H_td)
    @assert comm_C3 < 1e-12 && comm_S4 < 1e-12 && comm_Pi_td > 0.1
    ev_td = eigvals(H_td)
    gr_td = count_multiplet_degeneracies(ev_td; tol=1e-7)
    degs_td = sort(unique([g[2] for g in gr_td]))
    @assert degs_td == [2, 4]
    n_g32_td = count(g -> g[2] == 4, gr_td)
    n_e_td = count(g -> g[2] == 2, gr_td)
    logline(@sprintf("  T_d^D (lambda32=0.08): ||[H,C3]||=%.2e ||[H,S4]||=%.2e ||[H,Pi]||=%.3f | mults=%s (4-fold=%d, 2-fold=%d)",
                     comm_C3, comm_S4, comm_Pi_td, string(degs_td), n_g32_td, n_e_td))

    # Print gaps at classic Dudek magic numbers (among cumulative occupied counts matching multiplet boundaries)
    cum = 0
    magic_gaps = String[]
    for idx in 1:(length(gr_td) - 1)
        cum += gr_td[idx][2]
        if cum in (16, 20, 32, 40, 56, 64, 70)
            gap = gr_td[idx + 1][1] - gr_td[idx][1]
            push!(magic_gaps, @sprintf("N=%d:Δ=%.3f", cum, gap))
        end
    end
    logline("  T_d magic shell gaps (hbar*omega=1): " * join(magic_gaps, ", "))

    # O_h cubic lambda=4 (lambda4c = 0.015, lambda32 = 0): parity-conserving 4-fold degeneracies!
    H_oh_raw = H_sph .+ 0.015 .* K4
    H_oh = Hermitian(0.5 .* (H_oh_raw .+ H_oh_raw'))
    comm_Pi_oh = norm(H_oh * Pi - Pi * H_oh)
    @assert norm(H_oh * U_C3 - U_C3 * H_oh) < 1e-12
    @assert norm(H_oh * U_S4 - U_S4 * H_oh) < 1e-12
    @assert comm_Pi_oh < 1e-12
    gr_oh = count_multiplet_degeneracies(eigvals(H_oh); tol=1e-7)
    degs_oh = sort(unique([g[2] for g in gr_oh]))
    @assert degs_oh == [2, 4]
    logline(@sprintf("  O_h^D (lambda4c=0.015): ||[H,Pi]||=%.2e | mults=%s (4-fold=%d, 2-fold=%d)",
                     comm_Pi_oh, string(degs_oh), count(g -> g[2] == 4, gr_oh), count(g -> g[2] == 2, gr_oh)))

    # Quadrupole breaking T_d^D -> D_2d / C_2v: 4-fold G_{3/2} collapses to pure 2-fold Kramers!
    H_brk_raw = H_td_raw .+ 0.05 .* Q20
    H_brk = Hermitian(0.5 .* (H_brk_raw .+ H_brk_raw'))
    gr_brk = count_multiplet_degeneracies(eigvals(H_brk); tol=1e-7)
    degs_brk = sort(unique([g[2] for g in gr_brk]))
    @assert degs_brk == [2]
    logline(@sprintf("  Broken T_d (+Q20=0.05): ||[H,C3]||=%.3f | mults=%s (all 84 Kramers pairs)",
                     norm(H_brk * U_C3 - U_C3 * H_brk), string(degs_brk)))
end

# ---------------------------------------------------------------------------
# Part B: Live 64Ge (40Ca-core NN+2n3n) Constrained Q_32 + 3^- AMP & Stars
# ---------------------------------------------------------------------------

function build_sparse_fock_op(H::SparseH)
    N = H.N
    rows = H.a .+ (H.c .- 1) .* N
    cols = H.d .+ (H.b .- 1) .* N
    vals = 2.0 .* H.v
    return sparse(rows, cols, vals, N * N, N * N)
end

function solve_hf_field(H::SparseH, V_fock::SparseMatrixCSC{Float64, Int},
                        F_ext::Matrix{ComplexF64}, C_init::Matrix{ComplexF64};
                        n_iter::Int=140, tol::Float64=1e-10)
    N = H.N
    A_val = size(C_init, 2)
    C = copy(C_init)
    rho = C * C'
    res = Inf
    for iter in 1:n_iter
        F = H.h .+ reshape(V_fock * vec(rho), N, N) .- F_ext
        ev = eigen(Hermitian(0.5 .* (F .+ F')))
        C_new = Matrix{ComplexF64}(ev.vectors[:, 1:A_val])
        rho_new = C_new * C_new'
        res = norm(rho_new - rho)
        C = C_new
        if res < tol
            rho = rho_new
            break
        end
        alpha = iter <= 10 ? 0.45 : 0.65
        rho = (1.0 - alpha) .* rho .+ alpha .* rho_new
    end
    F_fin = H.h .+ reshape(V_fock * vec(rho), N, N) .- F_ext
    ev_fin = eigen(Hermitian(0.5 .* (F_fin .+ F_fin')))
    C = Matrix{ComplexF64}(ev_fin.vectors[:, 1:A_val])
    rho = C * C'
    F_int = H.h .+ reshape(V_fock * vec(rho), N, N)
    E_hf = real(tr(0.5 .* (H.h .+ F_int) * rho))
    return (; C, rho, E_hf, res)
end

function run_part_b!(logline)
    logline("\n--- Part B: Live 64Ge (40Ca core, fp+0g9/2, NN+2n3n) Constrained Q_32 (beta_32) & 3^- Stars ---")
    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    rho_3n = real.(deserialize(joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_3n_rho.jls")))
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    V_fock = build_sparse_fock_op(H)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    N = H.N

    # Isoscalar Q_32 propto xyz = (Y_{3,+2} - Y_{3,-2}) / (i sqrt(2)), plus D_2h symmetry ops
    Q3_iso = build_multipole_operators(data, 3, 64; e_p=1.0, e_n=1.0)
    Q32_raw = (Q3_iso[6] .- Q3_iso[2]) ./ (1.0im * sqrt(2.0))
    Q32_op = 0.5 .* (Q32_raw .+ Q32_raw')

    Rz_sp = diagm([ComplexF64(exp(1.0im * pi * (0.5 * mp.m2 - 0.5))) for mp in data.morbs])
    Rx_sp = exp(1.0im * pi * Jops.Jx)
    @assert norm(Q32_op - Q32_op') < 1e-13
    @assert norm(Q32_op * Pi_op + Pi_op * Q32_op) < 1e-13
    @assert norm(Q32_op * Rz_sp - Rz_sp * Q32_op) < 1e-13
    @assert norm(Q32_op * Rx_sp - Rx_sp * Q32_op) < 1e-13
    logline(@sprintf("  Q32 (xyz) operator checks: ||Q32||=%.2f | ||{Q32,Pi}||=%.2e | ||[Q32,Rz]||=%.2e | ||[Q32,Rx]||=%.2e",
                     norm(Q32_op), norm(Q32_op * Pi_op + Pi_op * Q32_op),
                     norm(Q32_op * Rz_sp - Rz_sp * Q32_op), norm(Q32_op * Rx_sp - Rx_sp * Q32_op)))

    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20_op = ComplexF64.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22_op = ComplexF64.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                                 (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))

    C_seed = solve_hf_field(H, V_fock, zeros(ComplexF64, N, N), extract_slater_orbitals(rho_3n, 24)).C

    # Scan constrained Q32 strengths (MeV / fm^3); find threshold where 0g9/2 (Pi=+1) mixing sets in
    lam32_scan = [0.0, 0.25, 0.60, 1.00, 1.50]
    C_tet = copy(C_seed)
    for l32 in lam32_scan
        sol = solve_hf_field(H, V_fock, l32 .* Q32_op, C_seed; n_iter=150)
        q32_exp = real(tr(sol.rho * Q32_op))
        invq = quadrupole_tensor_invariants(sol.rho, Qfull)
        Pi_pos_rho = 0.5 .* (Matrix{ComplexF64}(I, N, N) .+ Pi_op) * sol.rho
        pos_occ = real(tr(Pi_pos_rho))
        logline(@sprintf("  lam32=%.2f : E_HF=%9.4f MeV | <Q32>=%6.2f | 0g9/2_pos_occ=%.4f | Qtot=%.3f",
                         l32, sol.E_hf, q32_exp, pos_occ, invq.Qtot))
        if l32 == 0.0
            @assert abs(q32_exp) < 1e-10 && pos_occ < 1e-10
        end
        if l32 == 1.50
            @assert abs(q32_exp) > 1.0 && pos_occ > 0.05
            C_tet = sol.C
        end
    end

    # Also build a quadrupole + tetrahedral mixed state (simulating real soft 64Ge surface)
    sol_mix = solve_hf_field(H, V_fock, 0.12 .* Q20_op .+ 0.18 .* Q22_op .+ 1.50 .* Q32_op, C_tet; n_iter=150)
    inv_mix = quadrupole_tensor_invariants(sol_mix.rho, Qfull)
    logline(@sprintf("  Mixed (Q20+Q22+Q32): E_HF=%9.4f MeV | <Q32>=%6.2f | Qtot=%.2f (gamma=%.1f deg)",
                     sol_mix.E_hf, real(tr(sol_mix.rho * Q32_op)), inv_mix.Qtot, inv_mix.gamma_deg))

    # 3D AMP J=3^- projection via Ozaki-II CRT on GB10 GPU!
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=14, n_gamma=12)
    for (tag, C_st) in (("Pure_Td_Q32(1.50)", C_tet), ("Mixed_Triaxial_Q32", sol_mix.C))
        ker = compute_amp_gcm_kernels([C_st], H, Pi_op, grid, [3];
                                      parity=-1, need_parity_mix=true)
        N3 = ker.Nmat[3]
        H3 = ker.Hmat[3]
        trN3 = real(tr(N3))
        @assert trN3 > 1e-4 "Expected nontrivial 3^- overlap weight for $(tag), got $(trN3)"
        s3 = solve_hill_wheeler_ozaki(N3, H3; norm_cut=1e-6, tol=1e-12,
                                      use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
        @assert s3.converged && !isempty(s3.evals)
        g_K = s3.vecs[:, 1]
        f_K = s3.W * (N3 * g_K)
        f_K ./= norm(f_K)
        ms = majorana_stars_td(3, f_K)
        mp = legendre_multipoles(ms.stars_S2)
        wK = abs2.(f_K) # K = -3, -2, -1, 0, +1, +2, +3
        w_pm2 = wK[2] + wK[6]
        logline(@sprintf("  3_1^- AMP %-18s: tr(N3)=%.4f | E3=%.3f MeV | P(|K|=2)=%.4f | T=(%.4f, %.4f, %.4f, %.4f)",
                         tag, trN3, s3.evals[1], w_pm2, mp.T1, mp.T2, mp.T3, mp.T4))
        if tag == "Pure_Td_Q32(1.50)"
            # Pure T_d octupole places 100% weight in |K|=2 (Y_32 - Y_3,-2) => Platonic octahedron T4 = 7/12 = 0.5833!
            @assert w_pm2 > 0.99
            @assert mp.T1 < 1e-5 && mp.T2 < 1e-5 && mp.T3 < 1e-5 && abs(mp.T4 - 7.0 / 12.0) < 1e-4
        end
    end
end

function main()
    BLAS.set_num_threads(2)
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("T_d^D / O_h^D Double Point Group, beta_32 Harmonic & 64Ge 3^- Majorana Octahedron")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    run_part_a!(logline)
    run_part_b!(logline)

    dt = time() - t0
    logline(@sprintf("\nElapsed: %.2f s", dt))
    logline("ALL_TETRAHEDRAL_TD_DOUBLE_GROUP_CHECKS_PASSED")

    mkpath(dirname(REPORT_PATH))
    open(REPORT_PATH, "w") do io
        for ln in lines
            println(io, ln)
        end
    end
    println("Wrote report -> ", REPORT_PATH)
end

main()
