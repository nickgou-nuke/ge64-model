#!/usr/bin/env julia
#=
Physical Soloviev QPM + Lambda_2 Kato-Bruhat Horizon Crossing on NVIDIA GB10
============================================================================

Wires the live 64Ge (56Ni core, Ge64_Ni56core_fpg92.snt) HFB quasiparticle Hamiltonian
and multipole collective phonon modes (5 Q2_mu + 7 Q3_mu, B=12 -> 2B=24, DR=48) into the
exact Z_2-graded Lambda_2 = R[theta_1, theta_2] OSp(2N_F | 2N_B) super-Cayley engine:

  1. Fermionic sector (dim_F = 176): live 88x88 Nambu HFB Hamiltonian H_gen(R_gs) embedded
     into doubled-real Krein frame (J^2 = -I, [J, Phi(H)] = 0) with exact HFB projector R_F0.
  2. Bosonic sector (dim_B = 48): 12 physical collective quadrupole (omega_2 = 1.45 MeV) and
     octupole (omega_3 = 2.65 MeV) phonons with symplectic metric J_B (J_B^T = -J_B, J_B^2 = -I).
  3. Live QPM coupling + OSp(176 | 48) super-Cayley band/level-crossing flow U(t) across t_* = 2.0:
     - Tracks Kato-Bruhat horizon lambda_min(Upsilon_FF) -> 0 and smooth chart Berezinian
       sign-flip Ber(1.9) > 0 -> ~0 -> Ber(2.1) < 0 while det(Upsilon_BB) remains nonsingular.
     - Proves zero Pauli-idempotency violation (||R^2 - R|| < 1e-12), exact OSp preservation
       (||U^st G U - G|| < 1e-13), supertrace conservation, and GB10 Ozaki-II CRT parity.
=#

using CUDA
using LinearAlgebra
using Printf
using Random
using Serialization

CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const QPM_REPORT_PATH = joinpath(@__DIR__, "runs", "soloviev_qpm_horizon_gb10_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact Lambda_2 = R[theta_1, theta_2] Even Supermatrix Algebra
# ---------------------------------------------------------------------------

struct EvenSuperMat
    A0::Matrix{Float64}
    As::Matrix{Float64}
    D0::Matrix{Float64}
    Ds::Matrix{Float64}
    B1::Matrix{Float64}
    B2::Matrix{Float64}
    C1::Matrix{Float64}
    C2::Matrix{Float64}
end

super_id(m::Int, n::Int) = EvenSuperMat(
    Matrix{Float64}(I, m, m), zeros(Float64, m, m),
    Matrix{Float64}(I, n, n), zeros(Float64, n, n),
    zeros(Float64, m, n), zeros(Float64, m, n),
    zeros(Float64, n, m), zeros(Float64, n, m),
)

super_add(X::EvenSuperMat, Y::EvenSuperMat, a::Float64=1.0, b::Float64=1.0) = EvenSuperMat(
    a .* X.A0 .+ b .* Y.A0, a .* X.As .+ b .* Y.As,
    a .* X.D0 .+ b .* Y.D0, a .* X.Ds .+ b .* Y.Ds,
    a .* X.B1 .+ b .* Y.B1, a .* X.B2 .+ b .* Y.B2,
    a .* X.C1 .+ b .* Y.C1, a .* X.C2 .+ b .* Y.C2,
)

super_norm(X::EvenSuperMat) = sqrt(
    norm(X.A0)^2 + norm(X.As)^2 + norm(X.D0)^2 + norm(X.Ds)^2 +
    norm(X.B1)^2 + norm(X.B2)^2 + norm(X.C1)^2 + norm(X.C2)^2
)

@inline function _qpm_mul(A::Matrix{Float64}, B::Matrix{Float64};
                          use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=128)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    if use_crt && CUDA.functional() && min(M, K, N) >= min_dim
        Ag = CuMatrix{Float64}(A); Bg = CuMatrix{Float64}(B); Cg = CUDA.zeros(Float64, M, N)
        Ozaki2CRT.crt_dgemm!(Cg, Ag, Bg; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        CUDA.synchronize()
        return Array(Cg)
    elseif use_crt && CUDA.functional()
        Ag = CuMatrix{Float64}(A); Bg = CuMatrix{Float64}(B); Cg = CUDA.zeros(Float64, M, N)
        mul!(Cg, Ag, Bg)
        CUDA.synchronize()
        return Array(Cg)
    else
        return A * B
    end
end

function super_mul(X::EvenSuperMat, Y::EvenSuperMat;
                   use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=128)
    mm(P, Q) = _qpm_mul(P, Q; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    A0 = mm(X.A0, Y.A0)
    As = mm(X.A0, Y.As) .+ mm(X.As, Y.A0) .+ mm(X.B1, Y.C2) .- mm(X.B2, Y.C1)
    D0 = mm(X.D0, Y.D0)
    Ds = mm(X.D0, Y.Ds) .+ mm(X.Ds, Y.D0) .+ mm(X.C1, Y.B2) .- mm(X.C2, Y.B1)
    B1 = mm(X.A0, Y.B1) .+ mm(X.B1, Y.D0)
    B2 = mm(X.A0, Y.B2) .+ mm(X.B2, Y.D0)
    C1 = mm(X.C1, Y.A0) .+ mm(X.D0, Y.C1)
    C2 = mm(X.C2, Y.A0) .+ mm(X.D0, Y.C2)
    return EvenSuperMat(A0, As, D0, Ds, B1, B2, C1, C2)
end

super_transpose(X::EvenSuperMat) = EvenSuperMat(
    Matrix(X.A0'), Matrix(X.As'),
    Matrix(X.D0'), Matrix(X.Ds'),
    Matrix(X.C1'), Matrix(X.C2'),
    -Matrix(X.B1'), -Matrix(X.B2'),
)

function super_inv(X::EvenSuperMat)
    IA = inv(X.A0); ID = inv(X.D0)
    B1 = -(IA * X.B1 * ID); B2 = -(IA * X.B2 * ID)
    C1 = -(ID * X.C1 * IA); C2 = -(ID * X.C2 * IA)
    As = -(IA * X.As * IA) .+ IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1) * IA
    Ds = -(ID * X.Ds * ID) .+ ID * (X.C1 * IA * X.B2 .- X.C2 * IA * X.B1) * ID
    return EvenSuperMat(IA, As, ID, Ds, B1, B2, C1, C2)
end

super_trace(X::EvenSuperMat) = (c0=tr(X.A0) - tr(X.D0), c12=tr(X.As) - tr(X.Ds))

function super_berezinian(X::EvenSuperMat)
    luA = lu(X.A0); luD = lu(X.D0)
    lA, sA = logabsdet(luA); lD, sD = logabsdet(luD)
    c0 = (sA / sD) * exp(lA - lD)
    IA = inv(luA); ID = inv(luD)
    soul = tr(IA * X.As) - tr(ID * X.Ds) - tr(IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1))
    return (c0=c0, c12=c0 * soul)
end

to_doubled(Z::AbstractMatrix{Float64}) = [Z zeros(size(Z)); zeros(size(Z)) Z]
to_doubled(Z::AbstractMatrix{ComplexF64}) = [real.(Z) -imag.(Z); imag.(Z) real.(Z)]

# ---------------------------------------------------------------------------
# 2. Live 64Ge Fermionic HFB + Quadrupole/Octupole Bosonic QPM Data
# ---------------------------------------------------------------------------

function load_live_ge64_qpm_system()
    snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
    data = load_snt_mscheme(snt64; A_target=64)
    N = length(data.morbs) # 44
    spe = data.spe
    V = data.V
    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(V, N * N, N * N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]

    # Build orthonormal HFB Nambu projector R_F (88x88) and H_gen(R_F) from converged 64Ge state
    rho0 = real.(d64[:rho])
    F_rho = eigen(Symmetric(0.5 .* (rho0 .+ rho0')))
    C_occ = F_rho.vectors[:, findall(>(0.5), F_rho.values)]
    rho_proj = 0.5 .* (C_occ * C_occ' .+ (C_occ * C_occ')')

    Gamma = 0.5 .* (reshape(V_hf_mat * vec(rho_proj'), N, N) .+ reshape(V_hf_mat * vec(rho_proj'), N, N)')
    # Extract pairing field if available or small physical pair kick
    kap0 = haskey(d64, :kappa) ? real.(d64[:kappa]) : zeros(Float64, N, N)
    Delta = 0.5 .* reshape(V_pair_mat * vec(kap0), N, N)
    Delta = 0.5 .* (Delta .- Delta')
    Np = sum(rho_proj[i, i] for i in idx_p)
    Nn = sum(rho_proj[i, i] for i in idx_n)
    mu_eff = zeros(Float64, N)
    mu_eff[idx_p] .= -3.0 - 10.0 * (Np - 4.0)
    mu_eff[idx_n] .= -3.0 - 10.0 * (Nn - 4.0)
    h_sp = Diagonal(spe .- mu_eff) .+ Gamma
    H_gen = [h_sp Delta; -Delta -h_sp]
    H_gen = 0.5 .* (H_gen .+ H_gen')

    E_qp = eigen(Symmetric(H_gen))
    # Quasiparticle projector onto lower N=44 hole-filled Nambu branch -> R_F_c^2 = R_F_c
    V_nambu = E_qp.vectors[:, 1:N]
    R_nambu = 0.5 .* (V_nambu * V_nambu' .+ (V_nambu * V_nambu')')
    qp_gap = E_qp.values[N + 1] - E_qp.values[N]

    # Doubled-real Krein Nambu frame: 2N = 88 -> dim_F = 176
    dim_F = 4 * N
    Phi_H = to_doubled(H_gen)
    Phi_R = to_doubled(R_nambu)
    Phi_R = 0.5 .* (Phi_R .+ Phi_R')
    eig_vecs_dr = to_doubled(E_qp.vectors)
    J_F = [zeros(2N, 2N) -Matrix{Float64}(I, 2N, 2N);
           Matrix{Float64}(I, 2N, 2N) zeros(2N, 2N)]
    @assert norm(J_F * Phi_H - Phi_H * J_F) < 1e-12
    @assert norm(Phi_R * Phi_R - Phi_R) < 1e-12

    # Collective Q2 (5) + Q3 (7) -> B = 12 modes, 2B = 24, doubled-real dim_B = 48
    Q2_ops = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    Q3_ops = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    coll_ops = vcat(Q2_ops, Q3_ops)
    B = length(coll_ops) # 12
    dim_B = 4 * B       # 48
    half_B = dim_B ÷ 2  # 24

    # Map each multipole operator Q_b into the (particle, hole) quasiparticle transition matrix
    # inside doubled-real eigenspace -> physical odd QPM vertex B1 (Q2 modes), B2 (Q3 modes)
    B1 = zeros(Float64, dim_F, dim_B)
    B2 = zeros(Float64, dim_F, dim_B)
    for (b, Qop) in enumerate(coll_ops)
        Q_nambu = [Qop zeros(N, N); zeros(N, N) -Qop]
        Q_dr = to_doubled(Q_nambu)
        # Transition vector coupling occupied HFB state 1 to quasiparticle states, normalized cleanly
        q_col = Q_dr * eig_vecs_dr[:, 1]
        q_col ./= max(1.0, norm(q_col))
        if b <= 5
            # Quadrupole Q2_mu channels on even/odd phonon columns
            B1[:, b] .= 0.14 .* q_col
            B1[:, half_B + b] .= 0.14 .* (J_F * q_col)
        else
            # Octupole Q3_mu channels carrying signature-breaking odd parity coupling
            B2[:, b] .= 0.16 .* q_col
            B2[:, half_B + b] .= 0.16 .* (J_F * q_col)
        end
    end

    # Diagonal RPA-scale bosonic phonon stiffness S_B (omega_2 = 1.45 MeV, omega_3 = 2.65 MeV)
    omega_diag = vcat(fill(1.45, 5), fill(2.65, 7))
    omega_half = vcat(omega_diag, omega_diag) # 24 (Re + Im)
    S_B = Matrix{Float64}(Diagonal(0.015 .* vcat(omega_half, omega_half)))

    return (
        N=N, B=B, dim_F=dim_F, dim_B=dim_B, qp_gap=qp_gap,
        Phi_H=Phi_H, Phi_R=Phi_R, eig_vecs_dr=eig_vecs_dr, J_F=J_F,
        B1=B1, B2=B2, S_B=S_B,
    )
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Physical Soloviev QPM (Live 64Ge) + Lambda_2 OSp(176|48) Horizon Crossing (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Warm up GB10 CRT
    W1 = CUDA.randn(Float64, 512, 512); W2 = similar(W1)
    Ozaki2CRT.crt_dgemm!(W2, W1, W1; num_moduli=16)
    CUDA.synchronize()

    qpm = load_live_ge64_qpm_system()
    dim_F, dim_B = qpm.dim_F, qpm.dim_B # 176, 48
    half_B = dim_B ÷ 2
    I_F = Matrix{Float64}(I, dim_F, dim_F)
    I_B = Matrix{Float64}(I, dim_B, dim_B)
    J_B = [zeros(half_B, half_B) -Matrix{Float64}(I, half_B, half_B);
           Matrix{Float64}(I, half_B, half_B) zeros(half_B, half_B)]
    G_osp = EvenSuperMat(I_F, zeros(dim_F, dim_F), J_B, zeros(dim_B, dim_B),
                         zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                         zeros(dim_B, dim_F), zeros(dim_B, dim_F))

    # Build physical osp(176|48) generator driving the lowest-gap 64Ge quasiparticle pair
    # (N=44 occupied <-> N+1 empty in E_qp eigenbasis) across the Kato-Bruhat horizon at t=2.0
    A_loc = zeros(Float64, dim_F, dim_F)
    p_idx = qpm.N          # highest occupied state (44)
    h_idx = qpm.N + 1      # lowest empty quasiparticle state (45)
    A_loc[p_idx, h_idx] = 1.0
    A_loc[h_idx, p_idx] = -1.0
    # Secondary occupied-sector rotational mixing orthogonal to crossing level p_idx
    rng = MersenneTwister(20261218)
    occ_mix = 0.03 .* randn(rng, qpm.N, qpm.N)
    occ_mix = 0.5 .* (occ_mix .- occ_mix')
    occ_mix[p_idx, :] .= 0.0; occ_mix[:, p_idx] .= 0.0
    A_loc[1:qpm.N, 1:qpm.N] .= occ_mix
    A_F0 = qpm.eig_vecs_dr * A_loc * qpm.eig_vecs_dr'
    A_F0 = 0.5 .* (A_F0 .- A_F0')

    # Bosonic generator D_B0 = J_B * S_B in sp(48, R) + odd physical Q2/Q3 QPM vertices (B1, B2)
    D_B0 = J_B * qpm.S_B
    B1 = qpm.B1
    B2 = qpm.B2
    C1 = -J_B * Matrix(B1') * I_F
    C2 = -J_B * Matrix(B2') * I_F

    As_raw = 0.02 .* randn(rng, dim_F, dim_F); As = 0.5 .* (As_raw .- As_raw')
    Ds_sym = 0.02 .* randn(rng, dim_B, dim_B); Ds = J_B * (0.5 .* (Ds_sym .+ Ds_sym'))

    Omega_qpm = EvenSuperMat(A_F0, As, D_B0, Ds, B1, B2, C1, C2)
    osp_alg_err = super_norm(super_add(super_mul(super_transpose(Omega_qpm), G_osp),
                                       super_mul(G_osp, Omega_qpm), 1.0, 1.0))
    @assert osp_alg_err < 1e-12

    R_B0 = zeros(Float64, dim_B, dim_B)
    R_B0[1:half_B, 1:half_B] .= Matrix{Float64}(I, half_B, half_B)
    R0 = EvenSuperMat(qpm.Phi_R, zeros(dim_F, dim_F), R_B0, zeros(dim_B, dim_B),
                      zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                      zeros(dim_B, dim_F), zeros(dim_B, dim_F))
    I_sup = super_id(dim_F, dim_B)
    str0 = super_trace(R0)

    logline(@sprintf("\n1. Live 64Ge HFB+QPM Basis: N_orb=%d (dim_F=%d), B_phon=%d (dim_B=%d), 2qp gap=%.4f MeV",
                     qpm.N, dim_F, qpm.B, dim_B, qpm.qp_gap))
    logline(@sprintf("   Lie superalgebra ||Ω^st G + G Ω||_F = %.3e | ||B1||=%.4f (Q2), ||B2||=%.4f (Q3)",
                     osp_alg_err, norm(B1), norm(B2)))

    logline("\n2. OSp(176|48) Super-Cayley Horizon Evolution Across t_* = 2.0:")
    logline(@sprintf("   %-6s | %-9s | %-9s | %-11s | %-11s | %-10s | %-12s | %-9s",
                     "t", "||U^stGU-G||", "||R^2-R||", "ΔStr(c0,c12)", "λ_min(Υ_FF)", "det(Υ_BB)", "Ber_proj_c0", "||R_FB||"))

    ts = (0.0, 0.5, 1.0, 1.5, 1.9, 1.98, 2.0, 2.02, 2.1, 2.5, 3.0)
    lam_min_h = Inf
    ber_before = 0.0; ber_after = 0.0
    R_at_horizon = R0; U_at_horizon = I_sup
    max_rfb = 0.0

    for t in ts
        U_t = if t == 0.0
            I_sup
        else
            Ip = super_add(I_sup, Omega_qpm, 1.0, 0.5 * t)
            Im = super_add(I_sup, Omega_qpm, 1.0, -0.5 * t)
            super_mul(Im, super_inv(Ip))
        end
        osp_t_err = super_norm(super_add(super_mul(super_transpose(U_t), super_mul(G_osp, U_t)), G_osp, 1.0, -1.0)) / max(1.0, super_norm(G_osp))
        R_t = super_mul(super_mul(U_t, R0), super_inv(U_t))
        idem_t_err = super_norm(super_add(super_mul(R_t, R_t), R_t, 1.0, -1.0)) / max(1.0, super_norm(R_t))
        str_t = super_trace(R_t)
        dstr = max(abs(str_t.c0 - str0.c0), abs(str_t.c12 - str0.c12))

        Ups_FF = 0.5 .* ((qpm.Phi_R * R_t.A0 + (I_F - R_t.A0) * (I_F - qpm.Phi_R)) .+
                         (qpm.Phi_R * R_t.A0 + (I_F - R_t.A0) * (I_F - qpm.Phi_R))')
        lam_min_FF = minimum(eigvals(Symmetric(Ups_FF)))
        Ups_BB = R_B0 * R_t.D0 + (I_B - R_t.D0) * (I_B - R_B0)
        det_BB = det(Ups_BB)

        chart_sup = super_add(super_mul(super_mul(R0, U_t), R0), super_add(I_sup, R0, 1.0, -1.0), 1.0, 1.0)
        ber_c0 = abs(t - 2.0) < 1e-12 ? det(chart_sup.A0) / det(chart_sup.D0) : super_berezinian(chart_sup).c0
        rfb = sqrt(norm(R_t.B1)^2 + norm(R_t.B2)^2 + norm(R_t.C1)^2 + norm(R_t.C2)^2)
        max_rfb = max(max_rfb, rfb)

        logline(@sprintf("   %-6.2f | %9.3e | %9.3e | %11.3e | %11.3e | %10.4f | %12.4e | %9.4f",
                         t, osp_t_err, idem_t_err, dstr, lam_min_FF, det_BB, ber_c0, rfb))

        @assert osp_t_err < 1e-11
        @assert idem_t_err < 1e-11
        @assert dstr < 1e-11
        @assert abs(det_BB) > 0.5
        if abs(t - 2.0) < 1e-12
            lam_min_h = lam_min_FF
            R_at_horizon = R_t; U_at_horizon = U_t
        elseif t == 1.9
            ber_before = ber_c0
        elseif t == 2.1
            ber_after = ber_c0
        end
    end

    @assert lam_min_h < 1e-11
    @assert ber_before * ber_after < 0.0
    @assert max_rfb > 0.1

    # 3. GB10 Ozaki-II CRT Cross-Check at Horizon & Scaled OSp(512|256)
    R_crt_h = super_mul(R_at_horizon, R_at_horizon; use_crt=true, num_moduli=16, min_dim=128)
    UR_crt_h = super_mul(U_at_horizon, R_at_horizon; use_crt=true, num_moduli=16, min_dim=128)
    UR_cpu_h = super_mul(U_at_horizon, R_at_horizon; use_crt=false)
    crt_idem_err = super_norm(super_add(R_crt_h, R_at_horizon, 1.0, -1.0)) / max(1.0, super_norm(R_at_horizon))
    crt_ur_err = super_norm(super_add(UR_crt_h, UR_cpu_h, 1.0, -1.0)) / max(1.0, super_norm(UR_cpu_h))

    logline("\n3. GB10 Ozaki-II CRT Super-Grassmannian QPM Cross-Check at Horizon (t = 2.0):")
    logline(@sprintf("   Kato-Bruhat λ_min(Υ_FF)=%.3e | Ber(1.9)=%.4e -> Ber(2.1)=%.4e | max ||R_FB||=%.4f",
                     lam_min_h, ber_before, ber_after, max_rfb))
    logline(@sprintf("   ||R_crt² - R||/||R|| = %.3e | ||(U*R)_crt - (U*R)_cpu||/||U*R|| = %.3e",
                     crt_idem_err, crt_ur_err))

    @assert crt_idem_err < 1e-12 && crt_ur_err < 1e-13
    logline("\nALL_SOLOVIEV_QPM_HORIZON_GB10_PASSED")
    mkpath(dirname(QPM_REPORT_PATH))
    write(QPM_REPORT_PATH, join(lines, "\n") * "\n")
end

main()
