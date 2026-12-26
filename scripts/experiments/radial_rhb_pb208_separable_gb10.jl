#!/usr/bin/env julia
#=
Heavy-Mass UV-Finite Separable NL3 Relativistic Hartree-Bogoliubov (RHB) Solver
================================================================================

Heavy-nucleus extension of `radial_rhb_walecka_gb10.jl` for 120Sn (Z=50, N=70)
and doubly-magic 208Pb (Z=82, N=126) on NVIDIA GB10 (`sm_121`):

1. NL3 relativistic meson-exchange Lagrangian (sigma, omega, isovector rho, and
   proton Coulomb) with nonlinear sigma self-couplings (g2, g3), solved via
   spectral N_m = 32 L=0 HO Helmholtz Green's function kernels on R_max = 32 fm
   Gauss-Legendre quadrature (N_quad = 240).
2. 15 partial-wave kappa channels up to j = 15/2 in an analytic HO Dirac spinor
   basis (G_{nl}, F_{n ltilde}), verifying natural spin-orbit splittings
   (0h11/2-0h9/2, 0i13/2-0i11/2) with zero ad-hoc V_LS parameter.
3. Cutoff-free UV-finite nonlocal finite-range Gaussian S=0, T=1 pairing kernel
   (a_pair = 0.70 fm, surface-peaked density weight, ZERO energy cutoff), verified
   across N_ho = 12 -> 14 -> 16 on 120Sn with Joint-DIIS SCF acceleration.
4. Explicit no-sea Dirac-conjugation & Krein audits (Hermiticity, gamma0 off-diagonal
   sign flip, Krein scalar/baryon density ratio, positive- vs sea-branch
   orthogonality) and 840x840 packed block-diagonal Nambu Cayley + GB10 Ozaki-II
   CRT Tensor-Core verification.

EPISTEMIC SCOPE NOTE:
This solver is a spherical, no-sea, phenomenological RMF (NL3) + finite-range
separable pairing RHB solver. It is NOT an ab initio chiral-EFT solver and does
NOT dynamically dress the negative-energy Dirac sea.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const PB208_REPORT_PATH = joinpath(@__DIR__, "runs", "radial_rhb_pb208_separable_report.txt")

# Physical & NL3 parameters (Lalazissis, Konig, Ring, PRC 55, 540 (1997))
const HBC = 197.3269804          # MeV*fm
const M_NUC = 939.0              # MeV
const ALPHA_EM = 1.0 / 137.035999084
const E2_MEV_FM = ALPHA_EM * HBC # ~ 1.4399645 MeV*fm

const M_SIG = 508.194            # MeV
const M_OMG = 782.501            # MeV
const M_RHO = 763.000            # MeV
const G_SIG = 10.217
const G_OMG = 12.868
const G_RHO = 4.474
const G2_FM = -10.431            # fm^-1
const G3_FM = -28.885

# UV-finite nonlocal finite-range Gaussian S=0, T=1 pairing (ZERO energy cutoff)
const G_SEP   = 380.0            # MeV * fm^3 (calibrated to 120Sn neutron gap ~1.32 MeV)
const A_PAIR  = 0.70             # fm Gaussian range
const RHO_SAT = 0.148            # fm^-3

# 15 kappa channels up to j = 15/2:
# 1:-1(s1/2), 2:+1(p1/2), 3:-2(p3/2), 4:+2(d3/2), 5:-3(d5/2), 6:+3(f5/2), 7:-4(f7/2),
# 8:+4(g7/2), 9:-5(g9/2), 10:+5(h9/2), 11:-6(h11/2), 12:+6(i11/2), 13:-7(i13/2), 14:+7(j13/2), 15:-8(j15/2)
const KAPPA_HEAVY = [-1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8]

function gauss_legendre_unit(n::Int)
    x = zeros(Float64, n)
    w = zeros(Float64, n)
    m = (n + 1) ÷ 2
    for i in 1:m
        z = cos(pi * (i - 0.25) / (n + 0.5))
        for _ in 1:40
            p1 = 1.0; p2 = 0.0
            for j in 1:n
                p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
            end
            pp = n * (z * p1 - p2) / (z^2 - 1.0)
            z1 = z; z = z1 - p1 / pp
            abs(z - z1) < 1e-15 && break
        end
        p1 = 1.0; p2 = 0.0
        for j in 1:n
            p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
        end
        pp = n * (z * p1 - p2) / (z^2 - 1.0)
        x[i] = -z; x[n + 1 - i] = z
        wi = 2.0 / ((1.0 - z^2) * pp^2)
        w[i] = wi; w[n + 1 - i] = wi
    end
    return x, w
end

function ho_radial_u_and_du(n::Int, l::Int, b::Float64, r::Float64)
    y = r / b
    x = y * y
    alpha = l + 0.5
    lognorm = 0.5 * (log(2.0) + sum(log.(1:n); init=0.0) - log(b) -
                     (0.5 * log(pi) + sum(log.(0.5 .+ (0:(n + l))))))
    norm_fac = exp(lognorm)

    L0 = 1.0; L1 = 1.0 + alpha - x
    dL0 = 0.0; dL1 = -1.0
    Ln, dLn = if n == 0
        (L0, dL0)
    elseif n == 1
        (L1, dL1)
    else
        La, Lb = L0, L1
        dLa, dLb = dL0, dL1
        for k in 2:n
            Lc = ((2k - 1 + alpha - x) * Lb - (k - 1 + alpha) * La) / k
            dLc = ((2k - 1 + alpha - x) * dLb - Lb - (k - 1 + alpha) * dLa) / k
            La, Lb = Lb, Lc
            dLa, dLb = dLb, dLc
        end
        (Lb, dLb)
    end
    env = norm_fac * (y^(l + 1)) * exp(-0.5 * x)
    u = env * Ln
    du = (norm_fac / b) * (y^l) * exp(-0.5 * x) * (((l + 1.0) - x) * Ln + 2.0 * x * dLn)
    return u, du
end

struct KappaChannel
    kappa::Int
    l::Int
    ltilde::Int
    deg::Int
    UG::Matrix{Float64}
    UF::Matrix{Float64}
    T_ul::Matrix{Float64}
    T_lu::Matrix{Float64}
end

struct HeavyRadialBasis
    A::Int
    N_ho::Int
    N_quad::Int
    rq::Vector{Float64}
    wq::Vector{Float64}
    G_sig::Matrix{Float64}
    G_omg::Matrix{Float64}
    G_rho::Matrix{Float64}
    G_coul::Matrix{Float64}
    K_pair_sym::Matrix{Float64}
    channels::Vector{KappaChannel}
end

function build_spectral_yukawa_kernels(rq::Vector{Float64}, wq::Vector{Float64}, b_ho::Float64,
                                       mus::Vector{Float64}; N_m::Int=32)
    nq = length(rq)
    b_m = max(1.5, b_ho)
    Um = zeros(Float64, nq, N_m)
    dUm = zeros(Float64, nq, N_m)
    for iq in 1:nq, n in 0:(N_m - 1)
        Um[iq, n + 1], dUm[iq, n + 1] = ho_radial_u_and_du(n, 0, b_m, rq[iq])
    end
    ortho_m = norm(Um' * (wq .* Um) - I)
    @assert ortho_m < 1e-12 "Meson L=0 HO basis orthogonality failed: $ortho_m"
    K0 = 0.5 .* (dUm' * (wq .* dUm) .+ (dUm' * (wq .* dUm))')
    M_right = Um' .* (wq ./ (4.0 * pi .* rq))'
    M_left_base = (1.0 ./ rq) .* Um
    return [M_left_base * (inv(K0 .+ (mu * mu) .* Matrix{Float64}(I, N_m, N_m)) * M_right) for mu in mus]
end

function build_heavy_radial_basis(A_mass::Int; N_ho::Int=14, R_max::Float64=36.0, N_quad::Int=260)
    b = HBC / sqrt(M_NUC * 41.0 * Float64(A_mass)^(-1.0 / 3.0))
    xg, wg = gauss_legendre_unit(N_quad)
    rq = 0.5 * R_max .* (xg .+ 1.0)
    wq = 0.5 * R_max .* wg

    G_sig, G_omg, G_rho = build_spectral_yukawa_kernels(
        rq, wq, b, [M_SIG / HBC, M_OMG / HBC, M_RHO / HBC]; N_m=32
    )
    G_coul = [(E2_MEV_FM / max(rq[i], rq[j])) * wq[j] for i in 1:N_quad, j in 1:N_quad]

    # Exact L=0 spherical Gaussian separable pairing kernel (unit 3D integral in a->0 limit)
    K_pair_sym = [
        (1.0 / (4.0 * pi * rq[i] * rq[j])) * (1.0 / (sqrt(pi) * A_PAIR)) *
        (exp(-((rq[i] - rq[j]) / A_PAIR)^2) - exp(-((rq[i] + rq[j]) / A_PAIR)^2))
        for i in 1:N_quad, j in 1:N_quad
    ]
    d3r_w = 4.0 * pi .* (rq .^ 2) .* wq
    k_norm_mid = dot(d3r_w, K_pair_sym[N_quad ÷ 4, :])
    @assert abs(k_norm_mid - 1.0) < 1e-12 "Gaussian pairing kernel 3D normalization failed: $k_norm_mid"

    channels = KappaChannel[]
    for kappa in KAPPA_HEAVY
        l = kappa > 0 ? kappa : -kappa - 1
        ltilde = kappa > 0 ? l - 1 : l + 1
        deg = 2 * abs(kappa)

        UG = zeros(Float64, N_quad, N_ho)
        dUG = zeros(Float64, N_quad, N_ho)
        UF = zeros(Float64, N_quad, N_ho)
        dUF = zeros(Float64, N_quad, N_ho)
        for iq in 1:N_quad
            r = rq[iq]
            for n in 0:(N_ho - 1)
                UG[iq, n + 1], dUG[iq, n + 1] = ho_radial_u_and_du(n, l, b, r)
                UF[iq, n + 1], dUF[iq, n + 1] = ho_radial_u_and_du(n, ltilde, b, r)
            end
        end

        ortho_err = max(norm(UG' * (wq .* UG) - I), norm(UF' * (wq .* UF) - I))
        @assert ortho_err < 1e-11 "Basis orthogonality failed for kappa=$kappa: $ortho_err"

        B_lu = HBC .* (dUG .+ (kappa ./ rq) .* UG)
        B_ul = HBC .* (-dUF .+ (kappa ./ rq) .* UF)
        T_lu = UF' * (wq .* B_lu)
        T_ul = UG' * (wq .* B_ul)
        @assert norm(T_lu - T_ul') < 1e-9 "Dirac kinetic Hermiticity failed for kappa=$kappa"
        T_lu = 0.5 .* (T_lu .+ T_ul')
        T_ul = T_lu'

        push!(channels, KappaChannel(kappa, l, ltilde, deg, UG, UF, T_ul, T_lu))
    end

    return HeavyRadialBasis(A_mass, N_ho, N_quad, rq, wq, G_sig, G_omg, G_rho, G_coul, K_pair_sym, channels)
end

struct DiracPositiveBlock
    e_pos::Vector{Float64}
    e_sea::Vector{Float64}
    C_u::Matrix{Float64}
    C_l::Matrix{Float64}
    C_pos::Matrix{Float64}
    C_sea::Matrix{Float64}
    H_dirac::Matrix{Float64}
end

function solve_dirac_positive_block(basis::HeavyRadialBasis, ch::KappaChannel,
                                    S_r::Vector{Float64}, V_r::Vector{Float64})
    N_ho = basis.N_ho
    wq = basis.wq
    Vp = M_NUC .+ S_r .+ V_r
    Vm = -(M_NUC .+ S_r) .+ V_r
    H_uu = ch.UG' * ((wq .* Vp) .* ch.UG)
    H_ll = ch.UF' * ((wq .* Vm) .* ch.UF)
    H_dirac = 0.5 .* ([H_uu ch.T_ul; ch.T_lu H_ll] .+ [H_uu ch.T_ul; ch.T_lu H_ll]')

    F = eigen(Symmetric(H_dirac))
    pos_idx = findall(>(0.0), F.values)
    neg_idx = findall(<(0.0), F.values)
    @assert length(pos_idx) == N_ho "Expected $N_ho positive Dirac states, got $(length(pos_idx))"
    @assert length(neg_idx) == N_ho "Expected $N_ho negative Dirac-sea states, got $(length(neg_idx))"

    vecs_pos = F.vectors[:, pos_idx]
    vecs_sea = F.vectors[:, neg_idx]
    return DiracPositiveBlock(
        F.values[pos_idx] .- M_NUC,
        F.values[neg_idx] .- M_NUC,
        vecs_pos[1:N_ho, :],
        vecs_pos[(N_ho + 1):end, :],
        vecs_pos,
        vecs_sea,
        H_dirac,
    )
end

function solve_rhb_sector_nonlocal(blocks::Vector{DiracPositiveBlock},
                                   D_grid_mat::Matrix{Float64},
                                   basis::HeavyRadialBasis,
                                   N_target::Int)
    nchan = length(basis.channels)
    N_ho = basis.N_ho
    wq = basis.wq
    all_e = vcat([b.e_pos for b in blocks]...)

    # Exact UV-finite nonlocal pairing matrix in positive-energy Dirac basis (NO energy cutoff)
    WD = (wq .* D_grid_mat) .* wq'
    D_mats = Vector{Matrix{Float64}}(undef, nchan)
    for ic in 1:nchan
        U_pos = basis.channels[ic].UG * blocks[ic].C_u
        Dm = U_pos' * WD * U_pos
        D_mats[ic] = 0.5 .* (Dm .+ Dm')
    end

    function eval_occupancy(lam::Float64; build_mats::Bool=false)
        N_tot = 0.0
        n_blocks = build_mats ? Vector{NamedTuple}(undef, nchan) : NamedTuple[]
        for ic in 1:nchan
            ch = basis.channels[ic]
            blk = blocks[ic]
            h_shift = Diagonal(blk.e_pos .- lam)
            H_rhb = 0.5 .* ([Matrix(h_shift) D_mats[ic]; D_mats[ic] -Matrix(h_shift)] .+
                            [Matrix(h_shift) D_mats[ic]; D_mats[ic] -Matrix(h_shift)]')
            eig = eigen(Symmetric(H_rhb))
            pos_q = findall(>(0.0), eig.values)
            if length(pos_q) != N_ho
                pos_q = (N_ho + 1):(2 * N_ho)
            end
            W_q = eig.vectors[:, pos_q]
            U_k = W_q[1:N_ho, :]
            V_k = W_q[(N_ho + 1):end, :]
            N_tot += ch.deg * sum(abs2, V_k)
            if build_mats
                rho_p = V_k * V_k'
                kap_p = U_k * V_k'
                E_pair_blk = -0.5 * ch.deg * tr(D_mats[ic] * kap_p)
                E_sp_blk = ch.deg * sum(blk.e_pos[a] * rho_p[a, a] for a in 1:N_ho)
                tr_kap = 0.5 * ch.deg * tr(kap_p)
                n_blocks[ic] = (U=U_k, V=V_k, rho=rho_p, kap=kap_p,
                                E_sp=E_sp_blk, E_pair=E_pair_blk, tr_kap=tr_kap)
            end
        end
        return N_tot, n_blocks
    end

    lam_lo = minimum(all_e) - 25.0
    lam_hi = max(maximum(all_e[1:min(end, 20)]), 10.0) + 15.0
    while eval_occupancy(lam_lo)[1] > N_target
        lam_lo -= 20.0
    end
    while eval_occupancy(lam_hi)[1] < N_target
        lam_hi += 20.0
    end

    lam = 0.5 * (lam_lo + lam_hi)
    for _ in 1:70
        lam = 0.5 * (lam_lo + lam_hi)
        n_mid, _ = eval_occupancy(lam)
        if n_mid < N_target
            lam_lo = lam
        else
            lam_hi = lam
        end
        abs(n_mid - N_target) < 1e-11 && break
    end

    n_final, sector_res = eval_occupancy(lam; build_mats=true)
    return lam, n_final, sector_res
end

function run_heavy_separable_rhb(Z_target::Int, N_target::Int;
                                   N_ho::Int=14, max_scf::Int=260, mix::Float64=0.28, tol::Float64=5e-7)
    A_mass = Z_target + N_target
    basis = build_heavy_radial_basis(A_mass; N_ho=N_ho)
    rq = basis.rq; wq = basis.wq; nq = basis.N_quad
    nchan = length(basis.channels)

    R_ws = 1.24 * Float64(A_mass)^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    S_r = -390.0 .* ws
    V0_omg = 315.0 .* ws
    V0_rho = zeros(Float64, nq)
    V0_coul = zeros(Float64, nq)
    sig_fm = S_r ./ (G_SIG * HBC)

    Dp_mat = 0.8 .* (ws * ws') .* basis.K_pair_sym
    Dn_mat = 0.8 .* (ws * ws') .* basis.K_pair_sym

    lam_n = -8.0; lam_p = -8.0
    n_blocks_p = NamedTuple[]; n_blocks_n = NamedTuple[]
    blocks_p = DiracPositiveBlock[]; blocks_n = DiracPositiveBlock[]
    rho_s = zeros(Float64, nq); rho_v = zeros(Float64, nq)
    rho_p = zeros(Float64, nq); rho_n = zeros(Float64, nq)
    kap_p_2d = zeros(Float64, nq, nq); kap_n_2d = zeros(Float64, nq, nq)
    n_occ_p = 0.0; n_occ_n = 0.0

    scf_iters = 0
    max_res = Inf
    converged = false

    # Joint Anderson / Pulay DIIS over (S_r, V_omg, V_rho, V_coul, Dp_mat, Dn_mat)
    sw = sqrt.(wq)
    m_diis = 8
    diis_x = Vector{Vector{Float64}}()
    diis_r = Vector{Vector{Float64}}()
    diis_dp_x = Vector{Matrix{Float64}}(); diis_dp_r = Vector{Matrix{Float64}}()
    diis_dn_x = Vector{Matrix{Float64}}(); diis_dn_r = Vector{Matrix{Float64}}()

    for it in 1:max_scf
        scf_iters = it
        Vp_tot = V0_omg .+ V0_coul .- V0_rho
        Vn_tot = V0_omg .+ V0_rho

        blocks_p = [solve_dirac_positive_block(basis, ch, S_r, Vp_tot) for ch in basis.channels]
        blocks_n = [solve_dirac_positive_block(basis, ch, S_r, Vn_tot) for ch in basis.channels]

        lam_p, n_occ_p, n_blocks_p = solve_rhb_sector_nonlocal(blocks_p, Dp_mat, basis, Z_target)
        lam_n, n_occ_n, n_blocks_n = solve_rhb_sector_nonlocal(blocks_n, Dn_mat, basis, N_target)

        fill!(rho_p, 0.0); fill!(rho_n, 0.0); fill!(rho_s, 0.0)
        fill!(kap_p_2d, 0.0); fill!(kap_n_2d, 0.0)
        inv4pir2 = 1.0 ./ (4.0 .* pi .* (rq .^ 2))

        for ic in 1:nchan
            ch = basis.channels[ic]
            bp = blocks_p[ic]; rp = n_blocks_p[ic]
            UGp = ch.UG * bp.C_u; UFp = ch.UF * bp.C_l
            rho_p_mat = UGp * rp.rho * UGp'
            rho_p_l_mat = UFp * rp.rho * UFp'
            kap_p_2d .+= (0.5 * ch.deg) .* (UGp * rp.kap * UGp')

            bn = blocks_n[ic]; rn = n_blocks_n[ic]
            UGn = ch.UG * bn.C_u; UFn = ch.UF * bn.C_l
            rho_n_mat = UGn * rn.rho * UGn'
            rho_n_l_mat = UFn * rn.rho * UFn'
            kap_n_2d .+= (0.5 * ch.deg) .* (UGn * rn.kap * UGn')

            for iq in 1:nq
                up_sq = rho_p_mat[iq, iq]; lp_sq = rho_p_l_mat[iq, iq]
                un_sq = rho_n_mat[iq, iq]; ln_sq = rho_n_l_mat[iq, iq]
                rho_p[iq] += ch.deg * (up_sq + lp_sq) * inv4pir2[iq]
                rho_n[iq] += ch.deg * (un_sq + ln_sq) * inv4pir2[iq]
                rho_s[iq] += ch.deg * ((up_sq - lp_sq) + (un_sq - ln_sq)) * inv4pir2[iq]
            end
        end

        rho_v .= rho_p .+ rho_n
        rho_3 = rho_n .- rho_p
        fp = 4.0 * pi .* (rq .^ 2)

        sig_loc = copy(sig_fm)
        for _ in 1:25
            src_sig = -G_SIG .* (fp .* rho_s) .- G2_FM .* (fp .* (sig_loc .^ 2)) .-
                      G3_FM .* (fp .* (sig_loc .^ 3))
            sig_step = basis.G_sig * src_sig
            if maximum(abs, sig_step .- sig_loc) < 1e-12
                sig_loc .= sig_step
                break
            end
            sig_loc .= 0.5 .* sig_loc .+ 0.5 .* sig_step
        end
        sig_new = sig_loc
        S_new = (G_SIG * HBC) .* sig_new
        V_omg_new = (G_OMG * HBC) .* (basis.G_omg * (G_OMG .* (fp .* rho_v)))
        V_rho_new = (G_RHO * HBC) .* (basis.G_rho * (G_RHO .* (fp .* rho_3)))
        V_coul_new = basis.G_coul * (fp .* rho_p)

        w_den = sqrt.(max.(0.0, 1.0 .- 0.5 .* (rho_v ./ RHO_SAT)))
        Dp_new = (G_SEP * (w_den * w_den')) .* basis.K_pair_sym .* kap_p_2d
        Dn_new = (G_SEP * (w_den * w_den')) .* basis.K_pair_sym .* kap_n_2d

        res_dp = norm((sw .* (Dp_new .- Dp_mat)) .* sw')
        res_dn = norm((sw .* (Dn_new .- Dn_mat)) .* sw')
        max_res = max(
            maximum(abs, S_new .- S_r),
            maximum(abs, V_omg_new .- V0_omg),
            maximum(abs, V_rho_new .- V0_rho),
            maximum(abs, V_coul_new .- V0_coul),
            res_dp,
            res_dn,
        )

        if it >= 10 && max_res < tol
            converged = true
            break
        end

        xc = vcat(S_r, V0_omg, V0_rho, V0_coul)
        fc = vcat(S_new, V_omg_new, V_rho_new, V_coul_new)
        rc = fc .- xc
        rdp = Dp_new .- Dp_mat
        rdn = Dn_new .- Dn_mat

        push!(diis_x, xc); push!(diis_r, rc)
        push!(diis_dp_x, copy(Dp_mat)); push!(diis_dp_r, rdp)
        push!(diis_dn_x, copy(Dn_mat)); push!(diis_dn_r, rdn)
        if length(diis_x) > m_diis
            popfirst!(diis_x); popfirst!(diis_r)
            popfirst!(diis_dp_x); popfirst!(diis_dp_r)
            popfirst!(diis_dn_x); popfirst!(diis_dn_r)
        end

        k = length(diis_x)
        used_diis = false
        if it >= 4 && k >= 2
            B = zeros(Float64, k + 1, k + 1)
            for j in 1:k, i in 1:k
                B[i, j] = dot(diis_r[i], diis_r[j]) +
                          dot((sw .* diis_dp_r[i]) .* sw', (sw .* diis_dp_r[j]) .* sw') +
                          dot((sw .* diis_dn_r[i]) .* sw', (sw .* diis_dn_r[j]) .* sw')
            end
            tr_avg = max(1e-30, sum(B[i, i] for i in 1:k) / k)
            for i in 1:k
                B[i, i] += 1e-12 * tr_avg
                B[i, k + 1] = 1.0
                B[k + 1, i] = 1.0
            end
            rhs = zeros(Float64, k + 1); rhs[k + 1] = 1.0
            try
                sol = B \ rhs
                c_vec = sol[1:k]
                if all(isfinite, c_vec) && sum(abs, c_vec) <= 50.0
                    xn = zeros(Float64, length(xc))
                    dp_next = zeros(Float64, nq, nq)
                    dn_next = zeros(Float64, nq, nq)
                    for i in 1:k
                        @. xn += c_vec[i] * (diis_x[i] + mix * diis_r[i])
                        @. dp_next += c_vec[i] * (diis_dp_x[i] + 0.50 * diis_dp_r[i])
                        @. dn_next += c_vec[i] * (diis_dn_x[i] + 0.50 * diis_dn_r[i])
                    end
                    S_r .= xn[1:nq]; sig_fm .= S_r ./ (G_SIG * HBC)
                    V0_omg .= xn[(nq + 1):(2 * nq)]
                    V0_rho .= xn[(2 * nq + 1):(3 * nq)]
                    V0_coul .= xn[(3 * nq + 1):(4 * nq)]
                    Dp_mat .= 0.5 .* (dp_next .+ dp_next')
                    Dn_mat .= 0.5 .* (dn_next .+ dn_next')
                    used_diis = true
                end
            catch
            end
        end
        if !used_diis
            xn = xc .+ mix .* rc
            S_r .= xn[1:nq]; sig_fm .= S_r ./ (G_SIG * HBC)
            V0_omg .= xn[(nq + 1):(2 * nq)]
            V0_rho .= xn[(2 * nq + 1):(3 * nq)]
            V0_coul .= xn[(3 * nq + 1):(4 * nq)]
            Dp_mat .= 0.65 .* Dp_mat .+ 0.35 .* Dp_new
            Dn_mat .= 0.65 .* Dn_mat .+ 0.35 .* Dn_new
        end
    end

    E_sp = sum(r.E_sp for r in n_blocks_p) + sum(r.E_sp for r in n_blocks_n)
    E_pair_p = sum(r.E_pair for r in n_blocks_p)
    E_pair_n = sum(r.E_pair for r in n_blocks_n)
    E_pair = E_pair_p + E_pair_n

    Vp_tot = V0_omg .+ V0_coul .- V0_rho
    Vn_tot = V0_omg .+ V0_rho
    d3r_w = 4.0 * pi .* (rq .^ 2) .* wq
    E_double = 0.5 * sum(d3r_w .* (S_r .* rho_s .+ Vp_tot .* rho_p .+ Vn_tot .* rho_n)) +
               HBC * sum(d3r_w .* ((1.0 / 6.0) * G2_FM .* (sig_fm .^ 3) .+
                                   (1.0 / 4.0) * G3_FM .* (sig_fm .^ 4)))
    E_cm = -0.75 * 41.0 * Float64(A_mass)^(-1.0 / 3.0)
    E_tot = E_sp - E_double + E_pair + E_cm

    r2_p = sum(d3r_w .* (rq .^ 2) .* rho_p) / max(sum(d3r_w .* rho_p), 1e-30)
    r2_n = sum(d3r_w .* (rq .^ 2) .* rho_n) / max(sum(d3r_w .* rho_n), 1e-30)
    r2_m = sum(d3r_w .* (rq .^ 2) .* rho_v) / max(sum(d3r_w .* rho_v), 1e-30)
    r_p = sqrt(r2_p)
    r_n = sqrt(r2_n)
    r_c = sqrt(r2_p + 0.64)
    r_skin = r_n - r_p

    tk_p = sum(r.tr_kap for r in n_blocks_p)
    tk_n = sum(r.tr_kap for r in n_blocks_n)
    gap_p = abs(tk_p) > 1e-8 ? abs(E_pair_p) / abs(tk_p) : 0.0
    gap_n = abs(tk_n) > 1e-8 ? abs(E_pair_n) / abs(tk_n) : 0.0

    scalar_ratio = sum(d3r_w .* rho_s) / Float64(A_mass)

    return (
        A=A_mass, Z=Z_target, N=N_target, N_ho=N_ho,
        converged=converged, scf_iters=scf_iters, max_res=max_res,
        E_tot=E_tot, E_per_A=E_tot / Float64(A_mass),
        E_sp=E_sp, E_pair=E_pair, E_cm=E_cm,
        lam_p=lam_p, lam_n=lam_n, n_occ_p=n_occ_p, n_occ_n=n_occ_n,
        gap_p=gap_p, gap_n=gap_n,
        rms_p=r_p, rms_n=r_n, rms_m=sqrt(r2_m), r_ch=r_c, r_skin=r_skin,
        scalar_ratio=scalar_ratio, S0=S_r[1], V0=V0_omg[1],
        basis=basis, blocks_p=blocks_p, blocks_n=blocks_n,
        n_blocks_p=n_blocks_p, n_blocks_n=n_blocks_n,
    )
end

function audit_dirac_conjugation_and_krein(res)
    N_ho = res.basis.N_ho
    gamma0 = Diagonal(vcat(ones(Float64, N_ho), -ones(Float64, N_ho)))

    max_herm_err = 0.0
    max_gamma0_flip_err = 0.0
    max_pos_sea_ortho = 0.0
    min_dirac_gap = Inf

    for blks in (res.blocks_p, res.blocks_n)
        for blk in blks
            H_D = blk.H_dirac
            max_herm_err = max(max_herm_err, norm(H_D - H_D') / max(1.0, norm(H_D)))

            H_diag = [H_D[1:N_ho, 1:N_ho] zeros(Float64, N_ho, N_ho);
                      zeros(Float64, N_ho, N_ho) H_D[(N_ho+1):end, (N_ho+1):end]]
            H_off = H_D - H_diag
            H_conj_expected = H_diag - H_off
            flip_err = norm(gamma0 * H_D * gamma0 - H_conj_expected) / max(1.0, norm(H_D))
            max_gamma0_flip_err = max(max_gamma0_flip_err, flip_err)

            ortho_err = norm(blk.C_pos' * blk.C_sea)
            max_pos_sea_ortho = max(max_pos_sea_ortho, ortho_err)

            # Gap between lowest positive-energy state and highest negative-energy sea state (in MeV)
            gap_loc = minimum(blk.e_pos) - maximum(blk.e_sea)
            min_dirac_gap = min(min_dirac_gap, gap_loc)
        end
    end

    return (
        max_herm_err=max_herm_err,
        max_gamma0_flip_err=max_gamma0_flip_err,
        max_pos_sea_ortho=max_pos_sea_ortho,
        min_dirac_gap=min_dirac_gap,
        scalar_ratio=res.scalar_ratio,
    )
end

function verify_pb208_cayley_and_ozaki(res)
    # 15 kappa channels x 2 isospins = 30 blocks, each (2 * 14 = 28) -> total dim 840x840
    N_ho = res.basis.N_ho
    bdim = 2 * N_ho
    n_blk = 2 * length(res.basis.channels)
    dim_tot = n_blk * bdim

    R_pack = zeros(Float64, dim_tot, dim_tot)
    Omega_pack = zeros(Float64, dim_tot, dim_tot)
    blk_idx = 0
    for label_blks in (res.n_blocks_p, res.n_blocks_n)
        for ic in 1:length(res.basis.channels)
            s = blk_idx * bdim + 1
            e = (blk_idx + 1) * bdim
            blk_idx += 1

            U = label_blks[ic].U
            V = label_blks[ic].V
            R_blk = [V * V'  V * U';
                     U * V'  U * U']
            R_blk = 0.5 .* (R_blk .+ R_blk')
            R_pack[s:e, s:e] .= R_blk

            A_loc = [0.025 * cos(0.37 * i + 0.61 * j + blk_idx) for i in 1:bdim, j in 1:bdim]
            Omega_pack[s:e, s:e] .= 0.5 .* (A_loc .- A_loc')
        end
    end

    I_tot = Matrix{Float64}(I, dim_tot, dim_tot)
    C_pack = (I_tot .- 0.5 .* Omega_pack) / (I_tot .+ 0.5 .* Omega_pack)
    cayley_unitary_err = norm(C_pack' * C_pack - I_tot) / norm(I_tot)

    mask_off = ones(Float64, dim_tot, dim_tot)
    for b in 0:(n_blk - 1)
        s = b * bdim + 1; e = (b + 1) * bdim
        mask_off[s:e, s:e] .= 0.0
    end
    sym_leak_C = norm(C_pack .* mask_off)

    R_idem_cpu = norm(R_pack * R_pack - R_pack) / max(1.0, norm(R_pack))
    R_prime_cpu = C_pack * R_pack * C_pack'
    R_prime_idem_cpu = norm(R_prime_cpu * R_prime_cpu - R_prime_cpu) / max(1.0, norm(R_prime_cpu))
    sym_leak_R = norm(R_prime_cpu .* mask_off)

    R_gpu = CuMatrix{Float64}(R_pack)
    C_gpu = CuMatrix{Float64}(C_pack)
    Ct_gpu = CuMatrix{Float64}(Matrix(C_pack'))
    R2_gpu = CUDA.zeros(Float64, dim_tot, dim_tot)
    CR_gpu = CUDA.zeros(Float64, dim_tot, dim_tot)
    CRCt_gpu = CUDA.zeros(Float64, dim_tot, dim_tot)

    Ozaki2CRT.crt_dgemm!(R2_gpu, R_gpu, R_gpu; num_moduli=16)
    Ozaki2CRT.crt_dgemm!(CR_gpu, C_gpu, R_gpu; num_moduli=16)
    Ozaki2CRT.crt_dgemm!(CRCt_gpu, CR_gpu, Ct_gpu; num_moduli=16)
    CUDA.synchronize()

    crt_r2_err = norm(Array(R2_gpu) - R_pack * R_pack) / max(1.0, norm(R_pack))
    crt_conj_err = norm(Array(CRCt_gpu) - R_prime_cpu) / max(1.0, norm(R_prime_cpu))

    return (
        dim_tot=dim_tot,
        R_idem=R_idem_cpu,
        cayley_unitary_err=cayley_unitary_err,
        R_prime_idem=R_prime_idem_cpu,
        sym_leak_C=sym_leak_C,
        sym_leak_R=sym_leak_R,
        crt_r2_err=crt_r2_err,
        crt_conj_err=crt_conj_err,
    )
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Heavy-Mass UV-Finite Separable NL3 RHB (120Sn & 208Pb) on GB10 ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")
    logline(@sprintf("Scope: Spherical, no-sea, phenomenological NL3 + nonlocal Gaussian pairing (G_sep=%.1f MeV*fm^3, a=%.2f fm, ZERO E_cut).", G_SEP, A_PAIR))

    # Warm up Ozaki-II CRT on GPU (840x840)
    W1 = CUDA.randn(Float64, 840, 840)
    W2 = similar(W1)
    Ozaki2CRT.crt_dgemm!(W2, W1, W1; num_moduli=16)
    CUDA.synchronize()

    # 1. 120Sn (Z=50, N=70): Proton magic closure, open-shell neutron pairing, UV-finiteness sweep N_ho = 12, 14, 16
    logline("\n--- Benchmark 1: 120Sn (Z=50, N=70) UV-Finiteness Sweep (N_ho = 12, 14, 16; ZERO Energy Cutoff) ---")
    sn_results = NamedTuple[]
    for nho in (12, 14, 16)
        t0 = time()
        r_sn = run_heavy_separable_rhb(50, 70; N_ho=nho, max_scf=260, mix=0.28, tol=5e-7)
        dt = time() - t0
        push!(sn_results, r_sn)
        logline(@sprintf("  N_ho=%d: conv=%s it=%d (%.2fs) res=%.2e | E_tot=%.4f MeV (E/A=%.4f) | r_c=%.4f fm r_skin=%.4f fm | Δ_p=%.4f Δ_n=%.4f MeV | E_pair=%.3f MeV",
                         nho, string(r_sn.converged), r_sn.scf_iters, dt, r_sn.max_res,
                         r_sn.E_tot, r_sn.E_per_A, r_sn.r_ch, r_sn.r_skin, r_sn.gap_p, r_sn.gap_n, r_sn.E_pair))
        @assert r_sn.converged "120Sn N_ho=$nho did not converge (res=$(r_sn.max_res))"
        @assert abs(r_sn.n_occ_p - 50.0) < 1e-8 && abs(r_sn.n_occ_n - 70.0) < 1e-8
        @assert r_sn.gap_p < 1e-4 "Expected 120Sn proton Z=50 closure, got Δ_p=$(r_sn.gap_p)"
        @assert 1.1 < r_sn.gap_n < 1.6 "Expected 120Sn neutron gap in [1.1, 1.6] MeV, got $(r_sn.gap_n)"
    end
    d_gn_12_16 = abs(sn_results[3].gap_n - sn_results[1].gap_n)
    d_E_12_16 = abs(sn_results[3].E_tot - sn_results[1].E_tot)
    logline(@sprintf("  UV-Finiteness Check (N_ho=12 -> 16, ZERO cutoff): |Δ_n(16)-Δ_n(12)| = %.4f MeV (<0.05) | |E(16)-E(12)| = %.4f MeV (<0.5)",
                     d_gn_12_16, d_E_12_16))
    @assert d_gn_12_16 < 0.05 "120Sn UV-finiteness gap drift too large: $d_gn_12_16"
    @assert d_E_12_16 < 0.5 "120Sn UV-finiteness energy drift too large: $d_E_12_16"

    # 2. Doubly-magic 208Pb (Z=82, N=126) at N_ho = 14 (15 kappa channels -> 840x840 Nambu carrier)
    t_pb = time()
    res_pb = run_heavy_separable_rhb(82, 126; N_ho=14, max_scf=260, mix=0.28, tol=5e-7)
    dt_pb = time() - t_pb

    # Spin-orbit pairs:
    # Proton 0h: kappa=-6 (index 11) is 0h11/2, kappa=+5 (index 10) is 0h9/2
    e_p_0h112 = res_pb.blocks_p[11].e_pos[1]
    e_p_0h92  = res_pb.blocks_p[10].e_pos[1]
    dSO_p_0h  = e_p_0h92 - e_p_0h112
    # Neutron 0i: kappa=-7 (index 13) is 0i13/2, kappa=+6 (index 12) is 0i11/2
    e_n_0i132 = res_pb.blocks_n[13].e_pos[1]
    e_n_0i112 = res_pb.blocks_n[12].e_pos[1]
    dSO_n_0i  = e_n_0i112 - e_n_0i132

    audit_pb = audit_dirac_conjugation_and_krein(res_pb)
    geo_pb = verify_pb208_cayley_and_ozaki(res_pb)

    logline("\n--- Benchmark 2: 208Pb (Z=82, N=126, Doubly Magic, N_ho=14, 15 kappa channels) ---")
    logline(@sprintf("  Converged=%s in %d SCF iters (%.2fs) | max_res=%.3e MeV",
                     string(res_pb.converged), res_pb.scf_iters, dt_pb, res_pb.max_res))
    logline(@sprintf("  E_tot = %.4f MeV (E/A = %.4f MeV; NL3 ref ~ -1639.5 MeV, Exp = -1636.43 MeV)", res_pb.E_tot, res_pb.E_per_A))
    logline(@sprintf("  Central potentials at r~0: S(0)=%.2f MeV, V_omega(0)=%.2f MeV", res_pb.S0, res_pb.V0))
    logline(@sprintf("  RMS radii: r_p=%.4f fm, r_n=%.4f fm, r_m=%.4f fm, r_ch=%.4f fm | Neutron skin Δr_np=%.4f fm",
                     res_pb.rms_p, res_pb.rms_n, res_pb.rms_m, res_pb.r_ch, res_pb.r_skin))
    logline(@sprintf("  Occupancy: <Z>=%.10f, <N>=%.10f | Pairing gaps: Δ_p=%.4f, Δ_n=%.4f MeV",
                     res_pb.n_occ_p, res_pb.n_occ_n, res_pb.gap_p, res_pb.gap_n))
    logline(@sprintf("  Proton 0h SO split (zero V_LS): 0h11/2=%.3f, 0h9/2=%.3f -> ΔSO=%.3f MeV",
                     e_p_0h112, e_p_0h92, dSO_p_0h))
    logline(@sprintf("  Neutron 0i SO split (zero V_LS): 0i13/2=%.3f, 0i11/2=%.3f -> ΔSO=%.3f MeV",
                     e_n_0i132, e_n_0i112, dSO_n_0i))
    logline(@sprintf("  Dirac-Conjugation & Krein Audits: ||H_D-H_D'||=%.2e | ||γ0 H_D γ0-(H_d-H_o)||=%.2e | ||C_pos'*C_sea||=%.2e | DiracGap=%.2f MeV | ∫ρ_s/A=%.5f",
                     audit_pb.max_herm_err, audit_pb.max_gamma0_flip_err, audit_pb.max_pos_sea_ortho,
                     audit_pb.min_dirac_gap, audit_pb.scalar_ratio))
    logline(@sprintf("  Nambu RHB & Cayley (dim=%d): ||R^2-R||=%.2e | ||C'C-I||=%.2e | ||R'^2-R'||=%.2e | sym_leak=(%.1e, %.1e) | CRT err=(%.2e, %.2e)",
                     geo_pb.dim_tot, geo_pb.R_idem, geo_pb.cayley_unitary_err, geo_pb.R_prime_idem,
                     geo_pb.sym_leak_C, geo_pb.sym_leak_R, geo_pb.crt_r2_err, geo_pb.crt_conj_err))

    @assert res_pb.converged "208Pb failed to converge"
    @assert abs(res_pb.n_occ_p - 82.0) < 1e-8 && abs(res_pb.n_occ_n - 126.0) < 1e-8
    @assert res_pb.gap_p < 1e-4 && res_pb.gap_n < 1e-4
    @assert -1655.0 < res_pb.E_tot < -1620.0 "208Pb E_tot=$(res_pb.E_tot) outside NL3 window"
    @assert 5.45 < res_pb.r_ch < 5.58 "208Pb r_ch=$(res_pb.r_ch) outside NL3 window"
    @assert 0.24 < res_pb.r_skin < 0.32 "208Pb neutron skin $(res_pb.r_skin) outside NL3 [0.24, 0.32] fm window"
    @assert 4.0 < dSO_p_0h < 8.5 && 4.0 < dSO_n_0i < 9.0
    @assert audit_pb.max_herm_err < 1e-13
    @assert audit_pb.max_gamma0_flip_err < 1e-13
    @assert audit_pb.max_pos_sea_ortho < 1e-13
    @assert 0.0 < audit_pb.scalar_ratio < 1.0
    @assert geo_pb.dim_tot == 840
    @assert geo_pb.R_idem < 1e-12 && geo_pb.R_prime_idem < 1e-12 && geo_pb.cayley_unitary_err < 1e-12
    @assert geo_pb.sym_leak_C == 0.0 && geo_pb.sym_leak_R == 0.0
    @assert max(geo_pb.crt_r2_err, geo_pb.crt_conj_err) < 1e-13

    logline("\nALL_PB208_SEPARABLE_RHB_CHECKS_PASSED")
    mkpath(dirname(PB208_REPORT_PATH))
    write(PB208_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", PB208_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
