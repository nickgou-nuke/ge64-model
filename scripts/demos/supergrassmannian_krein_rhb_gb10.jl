#!/usr/bin/env julia
#=
Unified Super-Grassmannian OSp(2N_F | 2N_B) + Doubled-Real Krein (beta, tau_z) RHB Engine
=========================================================================================

Unifies the two formal pillars from `info-geometry-lean-v4.36.0` on NVIDIA GB10:
  1. Exact Z_2-graded even supermatrix algebra over Grassmann Lambda_2 = R[theta_1, theta_2]
     matching `InfoGeometry/SuperGrassmannian/OrthosymplecticSupermatrixAlgebra.lean`
     (`supertranspose`, `sinv`, `supertrace`, overflow-safe `berezinian` multiplicativity).
  2. Multi-shell 4-corner (++, -+, +-, --) Dirac-Nambu (beta, tau_z) RHB fermionic sector
     with explicit gamma^0-Dirac conjugation, C-parity potentials, even + odd-parity pairing,
     strict Krein scalar-to-baryon inequality, and 256x256 doubled-real Krein split-quaternion
     embedding `{J, eta_comm, eta_split, K}`.
  3. Coupled Fermion-Boson OSp(256 | 64) super-Grassmannian evolution via exact super-Cayley
     orthosymplectic retraction `U(t) = (I - 0.5 t Omega)(I + 0.5 t Omega)^{-1}` across a
     Kato-Bruhat horizon (`lambda_min(Upsilon_FF) -> 0` and occupied-chart Berezinian sign flip
     at t_* = 2.0 while the bosonic symplectic sector remains nonsingular).
  4. GB10 Ozaki-II CRT Tensor-Core verification (`256|64` idempotency/evolution and `512|256`
     CRT vs cuBLAS FP64 throughput benchmark).
=#

using CUDA
using LinearAlgebra
using Printf
using Random

CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))

const SUP_REPORT_PATH = joinpath(@__DIR__, "runs", "supergrassmannian_krein_rhb_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact Lambda_2 = R[theta_1, theta_2] Even Supermatrix Algebra
# ---------------------------------------------------------------------------

struct EvenSuperMat
    A0::Matrix{Float64}   # m x m (body)
    As::Matrix{Float64}   # m x m (soul theta_1 * theta_2)
    D0::Matrix{Float64}   # n x n (body)
    Ds::Matrix{Float64}   # n x n (soul theta_1 * theta_2)
    B1::Matrix{Float64}   # m x n (odd theta_1)
    B2::Matrix{Float64}   # m x n (odd theta_2)
    C1::Matrix{Float64}   # n x m (odd theta_1)
    C2::Matrix{Float64}   # n x m (odd theta_2)
end

function super_id(m::Int, n::Int)
    return EvenSuperMat(
        Matrix{Float64}(I, m, m), zeros(Float64, m, m),
        Matrix{Float64}(I, n, n), zeros(Float64, n, n),
        zeros(Float64, m, n), zeros(Float64, m, n),
        zeros(Float64, n, m), zeros(Float64, n, m),
    )
end

function super_add(X::EvenSuperMat, Y::EvenSuperMat, a::Float64=1.0, b::Float64=1.0)
    return EvenSuperMat(
        a .* X.A0 .+ b .* Y.A0, a .* X.As .+ b .* Y.As,
        a .* X.D0 .+ b .* Y.D0, a .* X.Ds .+ b .* Y.Ds,
        a .* X.B1 .+ b .* Y.B1, a .* X.B2 .+ b .* Y.B2,
        a .* X.C1 .+ b .* Y.C1, a .* X.C2 .+ b .* Y.C2,
    )
end

function super_norm(X::EvenSuperMat)
    return sqrt(
        norm(X.A0)^2 + norm(X.As)^2 + norm(X.D0)^2 + norm(X.Ds)^2 +
        norm(X.B1)^2 + norm(X.B2)^2 + norm(X.C1)^2 + norm(X.C2)^2
    )
end

@inline function _dense_mul(A::Matrix{Float64}, B::Matrix{Float64};
                            use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=256)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    if use_crt && CUDA.functional() && min(M, K, N) >= min_dim
        Ag = CuMatrix{Float64}(A)
        Bg = CuMatrix{Float64}(B)
        Cg = CUDA.zeros(Float64, M, N)
        Ozaki2CRT.crt_dgemm!(Cg, Ag, Bg; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        CUDA.synchronize()
        return Array(Cg)
    elseif use_crt && CUDA.functional()
        # GPU FP64 fallback for rectangular/smaller blocks
        Ag = CuMatrix{Float64}(A)
        Bg = CuMatrix{Float64}(B)
        Cg = CUDA.zeros(Float64, M, N)
        mul!(Cg, Ag, Bg)
        CUDA.synchronize()
        return Array(Cg)
    else
        return A * B
    end
end

function super_mul(X::EvenSuperMat, Y::EvenSuperMat;
                   use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=256)
    mm(P, Q) = _dense_mul(P, Q; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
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

# Matches OrthosymplecticSupermatrixAlgebra.lean (`supertranspose false X`)
function super_transpose(X::EvenSuperMat)
    return EvenSuperMat(
        Matrix(X.A0'), Matrix(X.As'),
        Matrix(X.D0'), Matrix(X.Ds'),
        Matrix(X.C1'), Matrix(X.C2'),
        -Matrix(X.B1'), -Matrix(X.B2'),
    )
end

function super_inv(X::EvenSuperMat)
    IA = inv(X.A0)
    ID = inv(X.D0)
    B1 = -(IA * X.B1 * ID)
    B2 = -(IA * X.B2 * ID)
    C1 = -(ID * X.C1 * IA)
    C2 = -(ID * X.C2 * IA)
    As = -(IA * X.As * IA) .+ IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1) * IA
    Ds = -(ID * X.Ds * ID) .+ ID * (X.C1 * IA * X.B2 .- X.C2 * IA * X.B1) * ID
    return EvenSuperMat(IA, As, ID, Ds, B1, B2, C1, C2)
end

function super_trace(X::EvenSuperMat)
    return (c0=tr(X.A0) - tr(X.D0), c12=tr(X.As) - tr(X.Ds))
end

function super_berezinian(X::EvenSuperMat)
    luA = lu(X.A0)
    luD = lu(X.D0)
    lA, sA = logabsdet(luA)
    lD, sD = logabsdet(luD)
    c0 = (sA / sD) * exp(lA - lD)
    IA = inv(luA)
    ID = inv(luD)
    soul = tr(IA * X.As) - tr(ID * X.Ds) - tr(IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1))
    return (c0=c0, c12=c0 * soul)
end

# ---------------------------------------------------------------------------
# 2. Multi-Shell Doubled-Real Krein (beta, tau_z) Relativistic RHB Sector
# ---------------------------------------------------------------------------

function build_krein_dirac_rhb_sector(N_sp::Int=64)
    @assert iseven(N_sp)
    n_h = N_sp ÷ 2      # Upper/lower spinor block dim = 32; complex Dirac dim = 64; Nambu = 128; DR = 256
    M_nuc = 939.0
    S_val = -405.0
    V_val = 335.0
    Mstar = M_nuc + S_val
    lam_F = 918.0       # Chemical potential near positive-energy bound gap

    rng = MersenneTwister(20261218)
    I_h = Matrix{ComplexF64}(I, n_h, n_h)
    Z_h = zeros(ComplexF64, n_h, n_h)
    I_sp = Matrix{ComplexF64}(I, N_sp, N_sp)
    Z_sp = zeros(ComplexF64, N_sp, N_sp)
    I_nambu = Matrix{ComplexF64}(I, 2 * N_sp, 2 * N_sp)

    # Diagonal kinetic/shell offsets + Hermitian spin-momentum coupling block K_p (n_h x n_h)
    e_diag = Diagonal(collect(range(-18.0, 26.0; length=n_h)))
    Vp_diag = Diagonal(fill(Mstar + V_val - lam_F, n_h)) + e_diag
    Vm_diag = Diagonal(fill(-Mstar + V_val - lam_F, n_h)) - 0.35 .* e_diag
    K_raw = randn(rng, ComplexF64, n_h, n_h) .* 18.0
    K_p = 0.5 .* (K_raw .+ K_raw')

    # Single-particle Dirac Hamiltonian in particle and C-conjugate hole sectors (S^c = +S, V^c = -V)
    hD_p = [Vp_diag   K_p;
            K_p'      Vm_diag]
    hD_h = [-conj.(Vp_diag)   -conj.(K_p);
            -conj.(K_p')      -conj.(Vm_diag)]

    beta_sp = [I_h Z_h; Z_h -I_h]
    beta_nambu = [beta_sp Z_sp; Z_sp beta_sp]
    tauZ_nambu = [I_sp Z_sp; Z_sp -I_sp]
    @assert norm(beta_nambu * tauZ_nambu - tauZ_nambu * beta_nambu) == 0.0

    # Explicit gamma^0 (beta) Dirac conjugation kinetic sign-flip check:
    # beta_sp * hD_p * beta_sp flips sign of off-diagonal momentum block K_p while preserving diagonal blocks
    hD_flipped = [Vp_diag -K_p; -K_p' Vm_diag]
    dirac_conj_err = norm(beta_sp * hD_p * beta_sp - hD_flipped)
    @assert dirac_conj_err < 1e-13

    # 4 Peirce projectors: (++, -+, +-, --)
    P_pp = 0.25 .* (I_nambu .+ beta_nambu) * (I_nambu .+ tauZ_nambu)
    P_mp = 0.25 .* (I_nambu .- beta_nambu) * (I_nambu .+ tauZ_nambu)
    P_pm = 0.25 .* (I_nambu .+ beta_nambu) * (I_nambu .- tauZ_nambu)
    P_mm = 0.25 .* (I_nambu .- beta_nambu) * (I_nambu .- tauZ_nambu)
    peirce_err = norm(P_pp + P_mp + P_pm + P_mm - I_nambu)
    for A_p in (P_pp, P_mp, P_pm, P_mm), B_p in (P_pp, P_mp, P_pm, P_mm)
        peirce_err = max(peirce_err, norm(A_p * B_p - (A_p === B_p ? A_p : zero(I_nambu))))
    end
    @assert peirce_err < 1e-13

    # Even-parity pairing (beta * Delta_even * beta = +Delta_even) + Odd-parity octupole/chiral pairing
    De_raw = randn(rng, ComplexF64, n_h, n_h) .* 0.35
    De_uu = 0.5 .* (De_raw .+ De_raw') .+ 1.45 .* I_h
    De_ll = 0.04 .* De_uu
    Delta_even = [De_uu Z_h; Z_h De_ll]
    Do_raw = randn(rng, ComplexF64, n_h, n_h) .* 0.28
    Delta_odd = [Z_h Do_raw; Do_raw' Z_h]

    @assert norm(beta_sp * Delta_even * beta_sp - Delta_even) < 1e-13
    @assert norm(beta_sp * Delta_odd * beta_sp + Delta_odd) < 1e-13

    Delta_tot = Delta_even .+ Delta_odd
    H_rhb = [hD_p Delta_tot; Delta_tot' hD_h]
    H_rhb = 0.5 .* (H_rhb .+ H_rhb')
    herm_err = norm(H_rhb - H_rhb')

    # Strict Krein scalar-to-baryon inequality on occupied positive-energy Dirac orbitals
    eig_sp = eigen(Hermitian(hD_p))
    pos_orb = findall(>(-500.0), eig_sp.values)
    n_occ = 16
    C_occ = eig_sp.vectors[:, pos_orb[1:n_occ]]
    rho_occ = C_occ * C_occ'
    krein_ratio = real(tr(beta_sp * rho_occ)) / real(tr(rho_occ))
    @assert 0.0 < krein_ratio < 1.0 "Krein scalar-to-baryon ratio out of (0,1): $krein_ratio"

    # Extract complex RHB generalized density projector R_c (128x128, rank 64)
    eig_rhb = eigen(Hermitian(H_rhb))
    occ_idx = 1:N_sp   # lower half (hole-filled / negative quasiparticle branch -> rank N_sp projector)
    V_occ = eig_rhb.vectors[:, occ_idx]
    R_c = V_occ * V_occ'
    R_c = 0.5 .* (R_c .+ R_c')

    # Doubled-Real Krein carrier embedding M_{128}(C) -> M_{256}(R)
    N_nambu = 2 * N_sp # 128
    frame = build_krein_frame(N_sp, N_sp)
    Phi_H = to_doubled_real(H_rhb)
    Phi_R = to_doubled_real(R_c)
    Phi_R = 0.5 .* (Phi_R .+ Phi_R')

    Phi_hd_p = to_doubled_real(hD_p)
    beta_sp_dr = Float64[real.(beta_sp) zeros(n_h*2, n_h*2); zeros(n_h*2, n_h*2) real.(beta_sp)]
    j_comm_err = norm(frame.J * Phi_H - Phi_H * frame.J)
    dr_tr_err = max(
        abs(tr(Phi_hd_p) - 2.0 * real(tr(hD_p))),
        abs(tr(beta_sp_dr * Phi_hd_p) - 2.0 * real(tr(beta_sp * hD_p))),
    )
    rf_idem_err = norm(Phi_R * Phi_R - Phi_R) / norm(Phi_R)
    @assert herm_err < 1e-13 && j_comm_err < 1e-12 && dr_tr_err < 1e-11 && rf_idem_err < 1e-12

    return (
        dim_F=2 * N_nambu,
        Phi_H=Phi_H,
        Phi_R=Phi_R,
        frame=frame,
        dirac_conj_err=dirac_conj_err,
        peirce_err=peirce_err,
        krein_ratio=krein_ratio,
        j_comm_err=j_comm_err,
        dr_tr_err=dr_tr_err,
        rf_idem_err=rf_idem_err,
        eig_vecs=to_doubled_real(eig_rhb.vectors), # Orthogonal eigenbasis of Phi_H (256x256)
        N_nambu=N_nambu,
    )
end

# ---------------------------------------------------------------------------
# 3. Coupled OSp(256 | 64) Super-Grassmannian Horizon Evolution + GB10 CRT
# ---------------------------------------------------------------------------

function make_random_even_supermat(rng::AbstractRNG, m::Int, n::Int; scale::Float64=0.2)
    return EvenSuperMat(
        Matrix{Float64}(I, m, m) .+ scale .* randn(rng, m, m), scale .* randn(rng, m, m),
        Matrix{Float64}(I, n, n) .+ scale .* randn(rng, n, n), scale .* randn(rng, n, n),
        scale .* randn(rng, m, n), scale .* randn(rng, m, n),
        scale .* randn(rng, n, m), scale .* randn(rng, n, m),
    )
end

function build_osp_generator(dim_F::Int, dim_B::Int, eig_vecs::Matrix{Float64},
                             eta_F::Matrix{Float64}, J_B::Matrix{Float64}; seed::Int=909)
    rng = MersenneTwister(seed)
    # Build fermionic generator A_F in the eigenspace of R_F0 so columns 1 and (N_nambu+1)
    # form an exact particle-hole rotating pair crossing Kato-Bruhat horizon at t = 2.0.
    # For orthogonal O(dim_F), A_F is skew-symmetric; for Krein-eta_F, A_F satisfies A_F^T eta + eta A_F = 0.
    A_loc = zeros(Float64, dim_F, dim_F)
    p_idx = 1
    h_idx = dim_F ÷ 4 + 1   # First empty state (65) in Φ(eig_vecs) where 1..64 and 129..192 are occupied
    # Pure unit 2x2 particle-hole rotation mixing occupied R_F0[p,p]=1 with empty R_F0[h,h]=0
    # At t = 2.0, Cayley (1 - 0.5*t*A)(1 + 0.5*t*A)^{-1} rotates by angle pi/2 -> exact horizon!
    A_loc[p_idx, h_idx] = 1.0
    A_loc[h_idx, p_idx] = -1.0
    # Keep occupied-occupied rotations orthogonal to p_idx (1..dim_F÷4)
    occ_mix = 0.04 .* randn(rng, dim_F ÷ 4, dim_F ÷ 4)
    occ_mix = 0.5 .* (occ_mix .- occ_mix')
    occ_mix[1, :] .= 0.0; occ_mix[:, 1] .= 0.0
    A_loc[1:(dim_F ÷ 4), 1:(dim_F ÷ 4)] .= occ_mix

    A_F0 = if eta_F == Matrix{Float64}(I, dim_F, dim_F)
        eig_vecs * A_loc * eig_vecs'
    else
        # Krein-skew A_F = S * eta_F with S^T = -S
        S_raw = 0.05 .* randn(rng, dim_F, dim_F)
        (0.5 .* (S_raw .- S_raw')) * eta_F
    end

    # Bosonic symplectic generator D_B0 in sp(dim_B, R): D_B0 = J_B * S_B with S_B symmetric
    S_B = 0.08 .* randn(rng, dim_B, dim_B)
    S_B = 0.5 .* (S_B .+ S_B')
    D_B0 = J_B * S_B

    # Grassmann-odd fermion-boson couplings B1, B2 and enforced C_k = -J_B * B_k^T * eta_F
    B1 = 0.025 .* randn(rng, dim_F, dim_B)
    B2 = 0.025 .* randn(rng, dim_F, dim_B)
    C1 = -J_B * Matrix(B1') * eta_F
    C2 = -J_B * Matrix(B2') * eta_F

    # Body souls satisfying A_s^T eta_F + eta_F A_s = 0 and D_s^T J_B + J_B D_s = 0
    As_raw = 0.05 .* randn(rng, dim_F, dim_F)
    As = (0.5 .* (As_raw .- As_raw')) * eta_F
    Ds_sym = 0.05 .* randn(rng, dim_B, dim_B)
    Ds_sym = 0.5 .* (Ds_sym .+ Ds_sym')
    Ds = J_B * Ds_sym

    return EvenSuperMat(A_F0, As, D_B0, Ds, B1, B2, C1, C2)
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Unified OSp(2N_F | 2N_B) Super-Grassmannian + Doubled-Real Krein RHB (GB10) ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    # Warm up GB10 CRT
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = similar(W1)
    Ozaki2CRT.crt_dgemm!(W2, W1, W1; num_moduli=16)
    CUDA.synchronize()

    # -----------------------------------------------------------------------
    # Stage 1: Exact Lambda_2 Superalgebra, Supertranspose, Inverse & Berezinian
    # -----------------------------------------------------------------------
    rng = MersenneTwister(12345)
    X_alg = make_random_even_supermat(rng, 24, 16; scale=0.12)
    Y_alg = make_random_even_supermat(rng, 24, 16; scale=0.12)
    XY_alg = super_mul(X_alg, Y_alg)
    st_err = super_norm(super_add(super_transpose(XY_alg), super_mul(super_transpose(Y_alg), super_transpose(X_alg)), 1.0, -1.0))
    inv_err = super_norm(super_add(super_mul(X_alg, super_inv(X_alg)), super_id(24, 16), 1.0, -1.0))
    bX = super_berezinian(X_alg)
    bY = super_berezinian(Y_alg)
    bXY = super_berezinian(XY_alg)
    ber_mul_c0 = abs(bXY.c0 - bX.c0 * bY.c0) / max(1.0, abs(bXY.c0))
    ber_mul_c12 = abs(bXY.c12 - (bX.c0 * bY.c12 + bX.c12 * bY.c0)) / max(1.0, abs(bXY.c12))

    logline("\n--- Stage 1: Exact Lambda_2 Superalgebra & Berezinian Verification ---")
    logline(@sprintf("  ||(XY)^st - Y^st X^st|| = %.3e | ||X X^{-1} - I|| = %.3e", st_err, inv_err))
    logline(@sprintf("  Berezinian multiplicativity: Δc0 = %.3e | Δc12 (soul) = %.3e", ber_mul_c0, ber_mul_c12))
    @assert st_err < 1e-13 && inv_err < 1e-13
    @assert ber_mul_c0 < 1e-13 && ber_mul_c12 < 1e-13

    # -----------------------------------------------------------------------
    # Stage 2: Doubled-Real Krein (beta, tau_z) Relativistic RHB Sector (256x256)
    # -----------------------------------------------------------------------
    kr = build_krein_dirac_rhb_sector(64)
    logline("\n--- Stage 2: Doubled-Real Krein (beta, tau_z) RHB Sector (dim=$(kr.dim_F)) ---")
    logline(@sprintf("  gamma^0 Dirac conjugation flip err = %.3e | 4-Peirce err = %.3e",
                     kr.dirac_conj_err, kr.peirce_err))
    logline(@sprintf("  Krein scalar/baryon Tr(beta rho)/Tr(rho) = %.5f ∈ (0, 1)", kr.krein_ratio))
    logline(@sprintf("  Doubled-real [J, Phi(H)] = %.3e | DR trace err = %.3e | ||R_F^2 - R_F|| = %.3e",
                     kr.j_comm_err, kr.dr_tr_err, kr.rf_idem_err))

    # -----------------------------------------------------------------------
    # Stage 3: Coupled OSp(256 | 64) Evolution Across Kato-Bruhat Horizon
    # -----------------------------------------------------------------------
    dim_F = kr.dim_F   # 256
    dim_B = 64
    half_B = dim_B ÷ 2
    I_F = Matrix{Float64}(I, dim_F, dim_F)
    I_B = Matrix{Float64}(I, dim_B, dim_B)
    J_B = [zeros(half_B, half_B) -Matrix{Float64}(I, half_B, half_B);
           Matrix{Float64}(I, half_B, half_B) zeros(half_B, half_B)]

    # Supermetric G_osp = diag(I_256, J_B) and Krein supermetric G_krein = diag(eta_comm, J_B)
    G_osp = EvenSuperMat(I_F, zeros(dim_F, dim_F), J_B, zeros(dim_B, dim_B),
                         zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                         zeros(dim_B, dim_F), zeros(dim_B, dim_F))
    G_krein = EvenSuperMat(kr.frame.eta_comm, zeros(dim_F, dim_F), J_B, zeros(dim_B, dim_B),
                           zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                           zeros(dim_B, dim_F), zeros(dim_B, dim_F))

    # Verify Krein super-skew generator & Krein super-Cayley invariance too
    Omega_K = build_osp_generator(dim_F, dim_B, kr.eig_vecs, kr.frame.eta_comm, J_B; seed=908)
    krein_alg_err = super_norm(super_add(super_mul(super_transpose(Omega_K), G_krein),
                                         super_mul(G_krein, Omega_K), 1.0, 1.0))
    IpK = super_add(super_id(dim_F, dim_B), Omega_K, 1.0, 0.5)
    ImK = super_add(super_id(dim_F, dim_B), Omega_K, 1.0, -0.5)
    U_K = super_mul(ImK, super_inv(IpK))
    krein_cayley_err = super_norm(super_add(super_mul(super_transpose(U_K), super_mul(G_krein, U_K)),
                                            G_krein, 1.0, -1.0))
    @assert krein_alg_err < 1e-12 && krein_cayley_err < 1e-12

    # Initial Bosonic Phonon Projector (half-rank symplectic projector diag(I_32, 0_32) transformed by sp(64))
    R_B0 = zeros(Float64, dim_B, dim_B)
    R_B0[1:(dim_B ÷ 2), 1:(dim_B ÷ 2)] .= Matrix{Float64}(I, dim_B ÷ 2, dim_B ÷ 2)
    # Initial superprojector R_sup(0) with small compatible odd coupling transformed by U_init
    R_sup_diag = EvenSuperMat(kr.Phi_R, zeros(dim_F, dim_F), R_B0, zeros(dim_B, dim_B),
                              zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                              zeros(dim_B, dim_F), zeros(dim_B, dim_F))

    Omega_osp = build_osp_generator(dim_F, dim_B, kr.eig_vecs, I_F, J_B; seed=909)
    osp_alg_err = super_norm(super_add(super_mul(super_transpose(Omega_osp), G_osp),
                                       super_mul(G_osp, Omega_osp), 1.0, 1.0))
    @assert osp_alg_err < 1e-12

    str0 = super_trace(R_sup_diag)
    logline("\n--- Stage 3: Coupled OSp($dim_F | $dim_B) Super-Cayley Horizon Evolution ---")
    logline(@sprintf("  Lie superalgebra ||Ω^st G + G Ω|| = %.3e | Krein-OSp Cayley ||U_K^st G_K U_K - G_K|| = %.3e",
                     osp_alg_err, krein_cayley_err))
    logline(@sprintf("  %-6s | %-9s | %-9s | %-11s | %-11s | %-11s | %-12s",
                     "t", "||U^stGU-G||", "||R^2-R||", "ΔStr(c0,c12)", "λ_min(Υ_FF)", "det(Υ_BB)", "Ber_proj_c0"))

    I_sup = super_id(dim_F, dim_B)
    R_at_horizon = R_sup_diag
    U_at_horizon = I_sup
    ts = (0.0, 1.0, 1.9, 2.0, 2.1, 3.0)
    lam_min_h = Inf
    ber_before = 0.0
    ber_after = 0.0

    for t in ts
        U_t = if t == 0.0
            I_sup
        else
            Ip = super_add(I_sup, Omega_osp, 1.0, 0.5 * t)
            Im = super_add(I_sup, Omega_osp, 1.0, -0.5 * t)
            super_mul(Im, super_inv(Ip))
        end
        osp_t_err = super_norm(super_add(super_mul(super_transpose(U_t), super_mul(G_osp, U_t)), G_osp, 1.0, -1.0)) / max(1.0, super_norm(G_osp))
        R_t = super_mul(super_mul(U_t, R_sup_diag), super_inv(U_t))
        idem_t_err = super_norm(super_add(super_mul(R_t, R_t), R_t, 1.0, -1.0)) / max(1.0, super_norm(R_t))
        str_t = super_trace(R_t)
        dstr = max(abs(str_t.c0 - str0.c0), abs(str_t.c12 - str0.c12))

        # Kato-Bruhat horizon operator in fermionic and bosonic sectors
        Ups_FF = kr.Phi_R * R_t.A0 + (I_F - R_t.A0) * (I_F - kr.Phi_R)
        Ups_FF = 0.5 .* (Ups_FF .+ Ups_FF')
        lam_min_FF = minimum(eigvals(Symmetric(Ups_FF)))

        Ups_BB = R_B0 * R_t.D0 + (I_B - R_t.D0) * (I_B - R_B0)
        det_BB = det(Ups_BB)

        # Chart overlap Berezinian: Ber(R_0 U(t) R_0 + (I - R_0)) flips sign as particle-hole swaps at t=2.0
        chart_sup = super_add(
            super_mul(super_mul(R_sup_diag, U_t), R_sup_diag),
            super_add(I_sup, R_sup_diag, 1.0, -1.0),
            1.0, 1.0,
        )
        # Note: at exact t=2.0, chart_sup.A0 is singular (Kato-Bruhat zero divisor!), so check t!=2.0 or guard lu
        ber_c0 = if abs(t - 2.0) < 1e-12
            det(chart_sup.A0) / det(chart_sup.D0)
        else
            super_berezinian(chart_sup).c0
        end

        logline(@sprintf("  %-6.2f | %9.3e | %9.3e | %11.3e | %11.3e | %11.3e | %12.4e",
                         t, osp_t_err, idem_t_err, dstr, lam_min_FF, det_BB, ber_c0))

        @assert osp_t_err < 1e-11
        @assert idem_t_err < 1e-11
        @assert dstr < 1e-11
        @assert abs(det_BB) > 0.5
        if abs(t - 2.0) < 1e-12
            lam_min_h = lam_min_FF
            R_at_horizon = R_t
            U_at_horizon = U_t
        elseif t == 1.9
            ber_before = ber_c0
        elseif t == 2.1
            ber_after = ber_c0
        end
    end

    @assert lam_min_h < 1e-11 "Expected Kato-Bruhat horizon lambda_min(Ups_FF) < 1e-11 at t=2.0, got $lam_min_h"
    @assert ber_before * ber_after < 0.0 "Expected chart Berezinian sign flip across t=2.0: $ber_before vs $ber_after"
    logline(@sprintf("  Kato-Bruhat horizon verified at t=2.0: λ_min(Υ_FF)=%.3e, Chart Ber(1.9)=%.3e -> Ber(2.1)=%.3e",
                     lam_min_h, ber_before, ber_after))

    # -----------------------------------------------------------------------
    # Stage 4: GB10 Ozaki-II CRT Tensor-Core Verification & 512|256 Scaling
    # -----------------------------------------------------------------------
    R_crt_h = super_mul(R_at_horizon, R_at_horizon; use_crt=true, num_moduli=16, min_dim=256)
    UR_crt_h = super_mul(U_at_horizon, R_at_horizon; use_crt=true, num_moduli=16, min_dim=256)
    UR_cpu_h = super_mul(U_at_horizon, R_at_horizon; use_crt=false)
    crt_idem_err = super_norm(super_add(R_crt_h, R_at_horizon, 1.0, -1.0)) / max(1.0, super_norm(R_at_horizon))
    crt_ur_err = super_norm(super_add(UR_crt_h, UR_cpu_h, 1.0, -1.0)) / max(1.0, super_norm(UR_cpu_h))

    # Scaled OSp(512 | 256) supermatrix product benchmark on GB10 (all blocks >= 256 hit CRT!)
    X_big = make_random_even_supermat(rng, 512, 256; scale=0.1)
    Y_big = make_random_even_supermat(rng, 512, 256; scale=0.1)
    _ = super_mul(X_big, Y_big; use_crt=true, num_moduli=16, min_dim=256) # warm-up

    Z_crt_big = nothing
    Z_cpu_big = nothing
    CUDA.synchronize()
    t_crt_big = @elapsed begin
        Z_crt_big = super_mul(X_big, Y_big; use_crt=true, num_moduli=16, min_dim=256)
        CUDA.synchronize()
    end
    t_cpu_big = @elapsed begin
        Z_cpu_big = super_mul(X_big, Y_big; use_crt=false)
    end
    rel_big = super_norm(super_add(Z_crt_big, Z_cpu_big, 1.0, -1.0)) / super_norm(Z_cpu_big)

    logline("\n--- Stage 4: GB10 Ozaki-II CRT Super-Grassmannian Contraction ---")
    logline(@sprintf("  OSp(256|64) at horizon (t=2.0): ||R_crt^2 - R||/||R|| = %.3e | ||UR_crt - UR_cpu||/||UR|| = %.3e",
                     crt_idem_err, crt_ur_err))
    logline(@sprintf("  OSp(512|256) full super-mul (8 blocks, min_dim=256): CRT=%.4fs vs CPU-BLAS=%.4fs | rel_err=%.3e",
                     t_crt_big, t_cpu_big, rel_big))

    @assert crt_idem_err < 1e-12 && crt_ur_err < 1e-13 && rel_big < 1e-13

    logline("\nALL_SUPERGRASSMANNIAN_KREIN_RHB_CHECKS_PASSED")
    mkpath(dirname(SUP_REPORT_PATH))
    write(SUP_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", SUP_REPORT_PATH)
end

main()
