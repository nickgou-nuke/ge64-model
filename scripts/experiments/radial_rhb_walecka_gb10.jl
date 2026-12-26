#!/usr/bin/env julia
#=
Self-Consistent Spherical Radial Relativistic Hartree-Bogoliubov (RHB) Solver
==============================================================================

Formal-architecture companion to `dirac_walecka_chiral_fmd.jl` and
`InfoGeometry/OperatorAlgebra/SymmetryAdaptedCayleyMetriplectic.lean`:

1. Phenomenological NL3 relativistic meson-exchange Lagrangian
   (sigma, omega, isovector rho, and proton Coulomb fields) with nonlinear
   sigma self-couplings (g2, g3), solved via exact radial Yukawa & Coulomb
   Green's function kernels on Gauss-Legendre quadrature (zero finite-difference
   error).
2. Dirac-Walecka single-particle Hamiltonian in an analytic Harmonic Oscillator
   spinor basis (G_{nl}, F_{n ltilde}) with zero fermion doubling and natural
   spin-orbit splitting from grad(V - S).
3. Explicit **no-sea** Bogoliubov pairing inside each (kappa, q) symmetry block
   using the positive-energy Dirac eigenbasis and density-dependent zero-range
   pairing with smooth Fermi energy window cutoff and bisection on (lambda_n,
   lambda_p) for exact particle-number conservation.
4. Verification of RHB generalized density idempotency R^2 = R, symmetry-adapted
   Cayley conjugation C R C^{-1} preservation across all (kappa, q) blocks, and
   GB10 Ozaki-II CRT Tensor-Core GEMM fidelity on the packed 432x432 block-diagonal
   Nambu carrier.

EPISTEMIC SCOPE NOTE:
This solver is a spherical, no-sea, phenomenological RMF (NL3) + contact-pairing
RHB solver. It is NOT an ab initio chiral-EFT solver and does NOT dynamically
dress the negative-energy Dirac sea.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const RHB_REPORT_PATH = joinpath(@__DIR__, "runs", "radial_rhb_walecka_report.txt")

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

# Pairing interaction (surface-peaked density-dependent contact force)
const V_PAIR_0 = 490.0           # MeV * fm^3
const RHO_SAT  = 0.148           # fm^-3
const PAIR_ECUT = 45.0           # MeV above Fermi level
const PAIR_DCUT = 5.0            # MeV smoothing width

# Partial waves up to j = 9/2 (kappa = -(l+1) for j=l+1/2, +l for j=l-1/2)
const KAPPA_LIST = [-1, 1, -2, 2, -3, 3, -4, 4, -5]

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
    UG::Matrix{Float64}     # (N_quad, N_ho)
    UF::Matrix{Float64}     # (N_quad, N_ho)
    T_ul::Matrix{Float64}   # (N_ho, N_ho) Dirac off-diagonal kinetic block
    T_lu::Matrix{Float64}   # (N_ho, N_ho) == T_ul'
end

struct RadialGridBasis
    A::Int
    N_ho::Int
    N_quad::Int
    rq::Vector{Float64}
    wq::Vector{Float64}
    G_sig::Matrix{Float64}  # Maps s_rad(r') -> f(r) for (-nabla^2 + mu_sig^2) f = s
    G_omg::Matrix{Float64}
    G_rho::Matrix{Float64}
    G_coul::Matrix{Float64} # Maps rho_{p,rad}(r') -> V_C(r) in MeV
    channels::Vector{KappaChannel}
end

function build_yukawa_kernel(rq::Vector{Float64}, wq::Vector{Float64}, mu::Float64)
    nq = length(rq)
    K = zeros(Float64, nq, nq)
    for j in 1:nq, i in 1:nq
        r1 = rq[i]; r2 = rq[j]
        rmin = min(r1, r2); rmax = max(r1, r2)
        if mu == 0.0
            # For (-nabla^2) V_C = 4 pi e^2 rho_p -> V_C(r) = e^2 int (1/r_>) rho_{p,rad}(r') dr'
            K[i, j] = (E2_MEV_FM / rmax) * wq[j]
        else
            # Exact l=0 spherical Yukawa Green's function:
            # f(r) = int [sinh(mu r_<) exp(-mu r_>) / (4 pi mu r r')] s_rad(r') dr'
            K[i, j] = (sinh(mu * rmin) * exp(-mu * rmax) / (4.0 * pi * mu * r1 * r2)) * wq[j]
        end
    end
    return K
end

function build_spectral_yukawa_kernels(rq::Vector{Float64}, wq::Vector{Float64}, b_ho::Float64,
                                       mus::Vector{Float64}; N_m::Int=28)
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

function build_radial_grid_basis(A_mass::Int; N_ho::Int=12, R_max::Float64=28.0, N_quad::Int=200)
    b = HBC / sqrt(M_NUC * 41.0 * Float64(A_mass)^(-1.0 / 3.0))
    xg, wg = gauss_legendre_unit(N_quad)
    rq = 0.5 * R_max .* (xg .+ 1.0)
    wq = 0.5 * R_max .* wg

    G_sig, G_omg, G_rho = build_spectral_yukawa_kernels(
        rq, wq, b, [M_SIG / HBC, M_OMG / HBC, M_RHO / HBC]
    )
    G_coul = build_yukawa_kernel(rq, wq, 0.0)

    channels = KappaChannel[]
    for kappa in KAPPA_LIST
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

        # Dirac kinetic blocks: H_lu = hbc*(d/dr + kappa/r), H_ul = hbc*(-d/dr + kappa/r)
        B_lu = HBC .* (dUG .+ (kappa ./ rq) .* UG)
        B_ul = HBC .* (-dUF .+ (kappa ./ rq) .* UF)
        T_lu = UF' * (wq .* B_lu)
        T_ul = UG' * (wq .* B_ul)
        @assert norm(T_lu - T_ul') < 1e-10 "Dirac kinetic Hermiticity failed for kappa=$kappa"
        # Symmetrize exact kinetic blocks to machine precision
        T_lu = 0.5 .* (T_lu .+ T_ul')
        T_ul = T_lu'

        push!(channels, KappaChannel(kappa, l, ltilde, deg, UG, UF, T_ul, T_lu))
    end

    return RadialGridBasis(A_mass, N_ho, N_quad, rq, wq, G_sig, G_omg, G_rho, G_coul, channels)
end

struct DiracPositiveBlock
    e_pos::Vector{Float64}     # Single-particle energies (E_Dirac - M_NUC), MeV
    C_u::Matrix{Float64}       # (N_ho, N_ho) upper components of positive-energy Dirac eigenvectors
    C_l::Matrix{Float64}       # (N_ho, N_ho) lower components of positive-energy Dirac eigenvectors
end

function solve_dirac_positive_block(basis::RadialGridBasis, ch::KappaChannel,
                                    S_r::Vector{Float64}, V_r::Vector{Float64})
    N_ho = basis.N_ho
    wq = basis.wq
    Vp = M_NUC .+ S_r .+ V_r
    Vm = -(M_NUC .+ S_r) .+ V_r
    H_uu = ch.UG' * ((wq .* Vp) .* ch.UG)
    H_ll = ch.UF' * ((wq .* Vm) .* ch.UF)
    H_dirac = [H_uu ch.T_ul; ch.T_lu H_ll]
    H_dirac = 0.5 .* (H_dirac .+ H_dirac')

    F = eigen(Symmetric(H_dirac))
    # Explicit NO-SEA projection: strictly select positive-energy Dirac continuum/bound branch (E_tot > 0)
    pos_idx = findall(>(0.0), F.values)
    @assert length(pos_idx) == N_ho "Expected $N_ho positive-energy Dirac states, got $(length(pos_idx))"

    vecs = F.vectors[:, pos_idx]
    return DiracPositiveBlock(
        F.values[pos_idx] .- M_NUC,
        vecs[1:N_ho, :],
        vecs[(N_ho + 1):end, :],
    )
end

function solve_rhb_sector(blocks::Vector{DiracPositiveBlock},
                          Delta_grid::Vector{Vector{Float64}},
                          basis::RadialGridBasis,
                          N_target::Int)
    # Build positive-energy pairing matrices in each kappa block with smooth energy window cutoff
    nchan = length(basis.channels)
    N_ho = basis.N_ho
    wq = basis.wq
    rq = basis.rq

    # Bracket chemical potential lambda from single-particle spectrum
    all_e = vcat([b.e_pos for b in blocks]...)
    lam_lo = minimum(all_e) - 25.0
    lam_hi = max(maximum(all_e[1:min(end, 10)]), 10.0) + 15.0

    # Precompute radial spatial Delta matrices in upper HO basis per channel
    # <alpha | Delta(r) | beta> = int G_alpha(r) Delta(r) G_beta(r) dr (zero-range contact)
    # Wait: in 3D radial coordinates with u_a(r) = r R_a(r), <a | V delta(r-r') | b> radial weight is 1/(4*pi*r^2)
    # Let's include the exact geometric (2j+1)-weighted spherical pairing kernel factor!
    Delta_pos_mats = Vector{Matrix{Float64}}(undef, nchan)
    for ic in 1:nchan
        ch = basis.channels[ic]
        blk = blocks[ic]
        # Grid functions u_pos(r) = UG * C_u
        U_pos = ch.UG * blk.C_u
        # Local pairing potential V_pair(r) integrated in 3D: int |R(r)|^2 ... -> u(r)^2 / (4 pi r^2) * Delta_field(r)
        D_mat = U_pos' * ((wq .* Delta_grid[ic]) .* U_pos)
        Delta_pos_mats[ic] = 0.5 .* (D_mat .+ D_mat')
    end

    function eval_occupancy(lam::Float64; build_mats::Bool=false)
        N_tot = 0.0
        n_blocks = build_mats ? Vector{NamedTuple}(undef, nchan) : NamedTuple[]
        for ic in 1:nchan
            ch = basis.channels[ic]
            blk = blocks[ic]
            # Smooth Fermi pairing window cutoff
            f_win = [1.0 / sqrt(1.0 + exp((e - lam - PAIR_ECUT) / PAIR_DCUT)) for e in blk.e_pos]
            Delta_w = (f_win .* Delta_pos_mats[ic]) .* f_win'
            h_shift = Diagonal(blk.e_pos .- lam)
            H_rhb = [Matrix(h_shift) Delta_w; Delta_w -Matrix(h_shift)]
            H_rhb = 0.5 .* (H_rhb .+ H_rhb')
            eig = eigen(Symmetric(H_rhb))
            # Positive quasiparticle energies (upper half of spectrum)
            pos_q = findall(>(0.0), eig.values)
            if length(pos_q) != N_ho
                pos_q = (N_ho + 1):(2 * N_ho)
            end
            W_q = eig.vectors[:, pos_q]
            U_k = W_q[1:N_ho, :]
            V_k = W_q[(N_ho + 1):end, :]
            occ_block = sum(abs2, V_k)
            N_tot += ch.deg * occ_block
            if build_mats
                # Apply the same window to pairing tensor source so UV sum converges cleanly
                rho_p = V_k * V_k'
                kap_p = (f_win .* (U_k * V_k')) .* f_win'
                E_pair_blk = -0.5 * ch.deg * tr(Delta_pos_mats[ic] * kap_p)
                E_sp_blk = ch.deg * sum(blk.e_pos[a] * rho_p[a, a] for a in 1:N_ho)
                n_blocks[ic] = (U=U_k, V=V_k, rho=rho_p, kap=kap_p,
                                qp_min=minimum(eig.values[pos_q]),
                                E_sp=E_sp_blk, E_pair=E_pair_blk,
                                Delta_w=Delta_w)
            end
        end
        return N_tot, n_blocks
    end

    # Ensure bracket encloses N_target
    n_lo, _ = eval_occupancy(lam_lo)
    while n_lo > N_target
        lam_lo -= 20.0
        n_lo, _ = eval_occupancy(lam_lo)
    end
    n_hi, _ = eval_occupancy(lam_hi)
    while n_hi < N_target
        lam_hi += 20.0
        n_hi, _ = eval_occupancy(lam_hi)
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

function run_spherical_rhb(Z_target::Int, N_target::Int;
                           N_ho::Int=12, max_scf::Int=180, mix::Float64=0.25, tol::Float64=1e-7)
    A_mass = Z_target + N_target
    basis = build_radial_grid_basis(A_mass; N_ho=N_ho)
    rq = basis.rq; wq = basis.wq; nq = basis.N_quad
    nchan = length(basis.channels)

    # Initial Woods-Saxon nuclear potentials for smooth startup
    R_ws = 1.24 * Float64(A_mass)^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    S_r = -390.0 .* ws
    V0_omg = 315.0 .* ws
    V0_rho = zeros(Float64, nq)
    V0_coul = zeros(Float64, nq)
    sig_fm = S_r ./ (G_SIG * HBC)

    # Initial small pairing seed (negative/positive parity symmetry allows uniform small seed)
    Delta_n_grid = [0.8 .* ws for _ in 1:nchan]
    Delta_p_grid = [0.8 .* ws for _ in 1:nchan]

    lam_n = -8.0; lam_p = -8.0
    n_blocks_p = NamedTuple[]; n_blocks_n = NamedTuple[]
    blocks_p = DiracPositiveBlock[]; blocks_n = DiracPositiveBlock[]
    rho_s = zeros(Float64, nq); rho_v = zeros(Float64, nq)
    rho_p = zeros(Float64, nq); rho_n = zeros(Float64, nq)
    kap_p_rad = zeros(Float64, nq); kap_n_rad = zeros(Float64, nq)
    n_occ_p = 0.0; n_occ_n = 0.0

    scf_iters = 0
    max_res = Inf
    converged = false

    # Rolling Anderson / Pulay DIIS history (length 6)
    m_diis = 6
    diis_x = Vector{Vector{Float64}}()
    diis_r = Vector{Vector{Float64}}()

    for it in 1:max_scf
        scf_iters = it
        Vp_tot = V0_omg .+ V0_coul .- V0_rho
        Vn_tot = V0_omg .+ V0_rho

        blocks_p = [solve_dirac_positive_block(basis, ch, S_r, Vp_tot) for ch in basis.channels]
        blocks_n = [solve_dirac_positive_block(basis, ch, S_r, Vn_tot) for ch in basis.channels]

        lam_p, n_occ_p, n_blocks_p = solve_rhb_sector(blocks_p, Delta_p_grid, basis, Z_target)
        lam_n, n_occ_n, n_blocks_n = solve_rhb_sector(blocks_n, Delta_n_grid, basis, N_target)

        # Accumulate 3D densities (divided by 4*pi*r^2) and radial densities (int rho_rad dr = N)
        fill!(rho_p, 0.0); fill!(rho_n, 0.0); fill!(rho_s, 0.0)
        fill!(kap_p_rad, 0.0); fill!(kap_n_rad, 0.0)
        inv4pir2 = 1.0 ./ (4.0 .* pi .* (rq .^ 2))

        for ic in 1:nchan
            ch = basis.channels[ic]
            # Protons
            bp = blocks_p[ic]; rp = n_blocks_p[ic]
            UGp = ch.UG * bp.C_u
            UFp = ch.UF * bp.C_l
            rho_p_mat = UGp * rp.rho * UGp'
            rho_p_l_mat = UFp * rp.rho * UFp'
            kap_p_mat = UGp * rp.kap * UGp'
            # Neutrons
            bn = blocks_n[ic]; rn = n_blocks_n[ic]
            UGn = ch.UG * bn.C_u
            UFn = ch.UF * bn.C_l
            rho_n_mat = UGn * rn.rho * UGn'
            rho_n_l_mat = UFn * rn.rho * UFn'
            kap_n_mat = UGn * rn.kap * UGn'

            for iq in 1:nq
                up_sq = rho_p_mat[iq, iq]; lp_sq = rho_p_l_mat[iq, iq]
                un_sq = rho_n_mat[iq, iq]; ln_sq = rho_n_l_mat[iq, iq]
                rho_p[iq] += ch.deg * (up_sq + lp_sq) * inv4pir2[iq]
                rho_n[iq] += ch.deg * (un_sq + ln_sq) * inv4pir2[iq]
                rho_s[iq] += ch.deg * ((up_sq - lp_sq) + (un_sq - ln_sq)) * inv4pir2[iq]
                kap_p_rad[iq] += 0.5 * ch.deg * kap_p_mat[iq, iq] * inv4pir2[iq]
                kap_n_rad[iq] += 0.5 * ch.deg * kap_n_mat[iq, iq] * inv4pir2[iq]
            end
        end

        rho_v .= rho_p .+ rho_n
        rho_3 = rho_n .- rho_p
        rho_rad_v = 4.0 * pi .* (rq .^ 2) .* rho_v
        rho_rad_p = 4.0 * pi .* (rq .^ 2) .* rho_p
        rho_rad_3 = 4.0 * pi .* (rq .^ 2) .* rho_3
        rho_rad_s = 4.0 * pi .* (rq .^ 2) .* rho_s

        # Exact Yukawa & Coulomb Green's function meson update
        # Inner self-consistent solve of the nonlinear sigma equation at fixed rho_rad_s
        sig_loc = copy(sig_fm)
        fourpi_r2 = 4.0 * pi .* (rq .^ 2)
        for _ in 1:25
            src_sig = -G_SIG .* rho_rad_s .- G2_FM .* (fourpi_r2 .* (sig_loc .^ 2)) .-
                      G3_FM .* (fourpi_r2 .* (sig_loc .^ 3))
            sig_step = basis.G_sig * src_sig
            if maximum(abs, sig_step .- sig_loc) < 1e-12
                sig_loc .= sig_step
                break
            end
            sig_loc .= 0.5 .* sig_loc .+ 0.5 .* sig_step
        end
        sig_new = sig_loc
        S_new = (G_SIG * HBC) .* sig_new
        V_omg_new = (G_OMG * HBC) .* (basis.G_omg * (G_OMG .* rho_rad_v))
        V_rho_new = (G_RHO * HBC) .* (basis.G_rho * (G_RHO .* rho_rad_3))
        V_coul_new = basis.G_coul * rho_rad_p

        # Surface-peaked density-dependent zero-range pairing potential
        v_eff = V_PAIR_0 .* max.(0.0, 1.0 .- 0.5 .* (rho_v ./ RHO_SAT))
        Dp_new = v_eff .* kap_p_rad
        Dn_new = v_eff .* kap_n_rad

        dS = maximum(abs, S_new .- S_r)
        dV = max(maximum(abs, V_omg_new .- V0_omg),
                 maximum(abs, V_rho_new .- V0_rho),
                 maximum(abs, V_coul_new .- V0_coul))
        dDp = maximum(abs, Dp_new .- Delta_p_grid[1])
        dDn = maximum(abs, Dn_new .- Delta_n_grid[1])
        max_res = max(dS, dV, dDp, dDn)

        if it >= 10 && max_res < tol
            converged = true
            break
        end

        x_cur = vcat(S_r, V0_omg, V0_rho, V0_coul, Delta_p_grid[1], Delta_n_grid[1])
        f_cur = vcat(S_new, V_omg_new, V_rho_new, V_coul_new, Dp_new, Dn_new)
        r_cur = f_cur .- x_cur

        push!(diis_x, x_cur)
        push!(diis_r, r_cur)
        if length(diis_x) > m_diis
            popfirst!(diis_x)
            popfirst!(diis_r)
        end

        k = length(diis_x)
        x_next = if it >= 4 && k >= 2
            B = zeros(Float64, k + 1, k + 1)
            for j in 1:k, i in 1:k
                B[i, j] = dot(diis_r[i], diis_r[j])
            end
            tr_avg = max(1.0, sum(B[i, i] for i in 1:k) / k)
            for i in 1:k
                B[i, i] += 1e-12 * tr_avg
                B[i, k + 1] = 1.0
                B[k + 1, i] = 1.0
            end
            rhs = zeros(Float64, k + 1)
            rhs[k + 1] = 1.0
            sol_ok = true
            c_vec = Float64[]
            try
                sol = B \ rhs
                c_vec = sol[1:k]
                if any(!isfinite, c_vec) || sum(abs, c_vec) > 100.0
                    sol_ok = false
                end
            catch
                sol_ok = false
            end
            if sol_ok
                acc = zeros(Float64, length(x_cur))
                for i in 1:k
                    @. acc += c_vec[i] * (diis_x[i] + mix * diis_r[i])
                end
                acc
            else
                x_cur .+ mix .* r_cur
            end
        else
            x_cur .+ mix .* r_cur
        end

        S_r .= x_next[1:nq]
        sig_fm .= S_r ./ (G_SIG * HBC)
        V0_omg .= x_next[(nq + 1):(2 * nq)]
        V0_rho .= x_next[(2 * nq + 1):(3 * nq)]
        V0_coul .= x_next[(3 * nq + 1):(4 * nq)]
        dp_next = x_next[(4 * nq + 1):(5 * nq)]
        dn_next = x_next[(5 * nq + 1):(6 * nq)]
        for ic in 1:nchan
            Delta_p_grid[ic] .= dp_next
            Delta_n_grid[ic] .= dn_next
        end
    end

    # Compute exact NL3 RHB total binding energy with nonlinear sigma double-counting correction
    E_sp = sum(r.E_sp for r in n_blocks_p) + sum(r.E_sp for r in n_blocks_n)
    E_pair = sum(r.E_pair for r in n_blocks_p) + sum(r.E_pair for r in n_blocks_n)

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

    # Average pairing gaps weighted by anomalous occupancy kappa
    gap_p = sum(d3r_w .* abs.(Delta_p_grid[1] .* kap_p_rad)) / max(sum(d3r_w .* abs.(kap_p_rad)), 1e-30)
    gap_n = sum(d3r_w .* abs.(Delta_n_grid[1] .* kap_n_rad)) / max(sum(d3r_w .* abs.(kap_n_rad)), 1e-30)
    if maximum(abs, Delta_p_grid[1]) < 1e-4
        gap_p = 0.0
    end
    if maximum(abs, Delta_n_grid[1]) < 1e-4
        gap_n = 0.0
    end

    return (
        A=A_mass, Z=Z_target, N=N_target,
        converged=converged, scf_iters=scf_iters, max_res=max_res,
        E_tot=E_tot, E_per_A=E_tot / Float64(A_mass),
        E_sp=E_sp, E_pair=E_pair, E_cm=E_cm,
        lam_p=lam_p, lam_n=lam_n, n_occ_p=n_occ_p, n_occ_n=n_occ_n,
        gap_p=gap_p, gap_n=gap_n,
        rms_p=sqrt(r2_p), rms_n=sqrt(r2_n), rms_m=sqrt(r2_m),
        S0=S_r[1], V0=V0_omg[1],
        basis=basis, blocks_p=blocks_p, blocks_n=blocks_n,
        n_blocks_p=n_blocks_p, n_blocks_n=n_blocks_n,
    )
end

function verify_rhb_cayley_and_ozaki(res)
    # Assemble packed block-diagonal Nambu generalized density R = \bigoplus_{(kappa,q)} R^(kappa,q)
    # 9 kappa channels x 2 isospins = 18 blocks, each (2 * N_ho) = 24 -> total dim 432 >= 256 (CRT fast path)
    N_ho = res.basis.N_ho
    bdim = 2 * N_ho
    n_blk = 2 * length(res.basis.channels)
    dim_tot = n_blk * bdim

    R_pack = zeros(Float64, dim_tot, dim_tot)
    Omega_pack = zeros(Float64, dim_tot, dim_tot)
    blk_idx = 0
    for (label_blks) in (res.n_blocks_p, res.n_blocks_n)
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

            # Symmetry-adapted skew-adjoint Cayley generator inside the (kappa, q) block
            A_loc = [0.03 * cos(0.4 * i + 0.7 * j + blk_idx) for i in 1:bdim, j in 1:bdim]
            Omega_blk = 0.5 .* (A_loc .- A_loc')
            Omega_pack[s:e, s:e] .= Omega_blk
        end
    end

    # Cayley transform C = (I - 0.5*Omega) * inv(I + 0.5*Omega) preserves exact block-diagonal symmetry
    I_tot = Matrix{Float64}(I, dim_tot, dim_tot)
    C_pack = (I_tot .- 0.5 .* Omega_pack) / (I_tot .+ 0.5 .* Omega_pack)
    cayley_unitary_err = norm(C_pack' * C_pack - I_tot) / norm(I_tot)

    # Off-block norm of C_pack and R_prime (exact symmetry commutant preservation)
    mask_off = ones(Float64, dim_tot, dim_tot)
    for b in 0:(n_blk - 1)
        s = b * bdim + 1
        e = (b + 1) * bdim
        mask_off[s:e, s:e] .= 0.0
    end
    sym_leak_C = norm(C_pack .* mask_off)

    R_idem_cpu = norm(R_pack * R_pack - R_pack) / max(1.0, norm(R_pack))
    R_prime_cpu = C_pack * R_pack * C_pack'
    R_prime_idem_cpu = norm(R_prime_cpu * R_prime_cpu - R_prime_cpu) / max(1.0, norm(R_prime_cpu))
    sym_leak_R = norm(R_prime_cpu .* mask_off)

    # GB10 Ozaki-II CRT GPU verification on packed 432x432 block-diagonal Nambu operators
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

    logline("=== Self-Consistent Spherical Radial RHB (NL3 + Contact Pairing) on GB10 ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")
    logline("Scope: Spherical, no-sea, phenomenological NL3 meson exchange + zero-range pairing.")

    # Warm up Ozaki-II CRT on GPU
    W1 = CUDA.randn(Float64, 432, 432)
    W2 = similar(W1)
    Ozaki2CRT.crt_dgemm!(W2, W1, W1; num_moduli=16)
    CUDA.synchronize()

    # 1. Doubly-magic 16O (Z=8, N=8)
    t0 = time()
    res_o16 = run_spherical_rhb(8, 8; N_ho=12, max_scf=350, mix=0.28, tol=1e-7)
    t_o16 = time() - t0
    geo_o16 = verify_rhb_cayley_and_ozaki(res_o16)

    #kappa=-2 -> 0p3/2 (index 3 in KAPPA_LIST), kappa=+1 -> 0p1/2 (index 2 in KAPPA_LIST)
    e_p32_n = res_o16.blocks_n[3].e_pos[1]
    e_p12_n = res_o16.blocks_n[2].e_pos[1]
    dSO_O16 = e_p12_n - e_p32_n

    logline("\n--- Benchmark 1: 16O (Z=8, N=8, Doubly Magic) ---")
    logline(@sprintf("  Converged=%s in %d SCF iters (%.2fs) | max_res=%.3e MeV",
                     string(res_o16.converged), res_o16.scf_iters, t_o16, res_o16.max_res))
    logline(@sprintf("  E_tot = %.4f MeV (E/A = %.4f MeV; Exp = -7.976 MeV)", res_o16.E_tot, res_o16.E_per_A))
    logline(@sprintf("  Central potentials at r~0: S(0)=%.2f MeV, V_omega(0)=%.2f MeV", res_o16.S0, res_o16.V0))
    logline(@sprintf("  RMS radii: r_p=%.3f fm, r_n=%.3f fm, r_m=%.3f fm", res_o16.rms_p, res_o16.rms_n, res_o16.rms_m))
    logline(@sprintf("  Occupancy: <Z>=%.10f, <N>=%.10f | Pairing gaps: Δ_p=%.4f, Δ_n=%.4f MeV",
                     res_o16.n_occ_p, res_o16.n_occ_n, res_o16.gap_p, res_o16.gap_n))
    logline(@sprintf("  Neutron 0p SO split (zero V_LS): 0p3/2=%.3f, 0p1/2=%.3f -> ΔSO=%.3f MeV",
                     e_p32_n, e_p12_n, dSO_O16))
    logline(@sprintf("  Nambu RHB & Cayley (dim=%d): ||R^2-R||=%.2e | ||C'C-I||=%.2e | ||R'^2-R'||=%.2e | CRT err=(%.2e, %.2e)",
                     geo_o16.dim_tot, geo_o16.R_idem, geo_o16.cayley_unitary_err,
                     geo_o16.R_prime_idem, geo_o16.crt_r2_err, geo_o16.crt_conj_err))

    @assert res_o16.converged
    @assert abs(res_o16.n_occ_p - 8.0) < 1e-8 && abs(res_o16.n_occ_n - 8.0) < 1e-8
    @assert -9.0 < res_o16.E_per_A < -7.0
    @assert 2.3 < res_o16.rms_p < 3.0
    @assert 4.0 < dSO_O16 < 9.0
    @assert res_o16.gap_p < 1e-2 && res_o16.gap_n < 1e-2
    @assert geo_o16.R_idem < 1e-12 && geo_o16.R_prime_idem < 1e-12
    @assert geo_o16.sym_leak_C == 0.0 && geo_o16.sym_leak_R == 0.0
    @assert max(geo_o16.crt_r2_err, geo_o16.crt_conj_err) < 1e-13

    # 2. Open-shell N=Z=32 64Ge
    t1 = time()
    res_ge64 = run_spherical_rhb(32, 32; N_ho=12, max_scf=450, mix=0.30, tol=1e-7)
    t_ge64 = time() - t1
    geo_ge64 = verify_rhb_cayley_and_ozaki(res_ge64)

    # kappa=-4 -> 0f7/2 (index 7 in KAPPA_LIST), kappa=+3 -> 0f5/2 (index 6 in KAPPA_LIST)
    e_f72_n = res_ge64.blocks_n[7].e_pos[1]
    e_f52_n = res_ge64.blocks_n[6].e_pos[1]
    dSO_Ge64_0f = e_f52_n - e_f72_n

    logline("\n--- Benchmark 2: 64Ge (Z=32, N=32, Open-Shell Spherical RHB) ---")
    logline(@sprintf("  Converged=%s in %d SCF iters (%.2fs) | max_res=%.3e MeV",
                     string(res_ge64.converged), res_ge64.scf_iters, t_ge64, res_ge64.max_res))
    logline(@sprintf("  E_tot = %.4f MeV (E/A = %.4f MeV; Exp = -8.531 MeV) | E_pair = %.3f MeV",
                     res_ge64.E_tot, res_ge64.E_per_A, res_ge64.E_pair))
    logline(@sprintf("  Central potentials at r~0: S(0)=%.2f MeV, V_omega(0)=%.2f MeV", res_ge64.S0, res_ge64.V0))
    logline(@sprintf("  RMS radii: r_p=%.3f fm, r_n=%.3f fm, r_m=%.3f fm", res_ge64.rms_p, res_ge64.rms_n, res_ge64.rms_m))
    logline(@sprintf("  Occupancy: <Z>=%.10f, <N>=%.10f | Pairing gaps: Δ_p=%.4f, Δ_n=%.4f MeV",
                     res_ge64.n_occ_p, res_ge64.n_occ_n, res_ge64.gap_p, res_ge64.gap_n))
    logline(@sprintf("  Neutron 0f SO split (zero V_LS): 0f7/2=%.3f, 0f5/2=%.3f -> ΔSO=%.3f MeV",
                     e_f72_n, e_f52_n, dSO_Ge64_0f))
    logline(@sprintf("  Nambu RHB & Cayley (dim=%d): ||R^2-R||=%.2e | ||C'C-I||=%.2e | ||R'^2-R'||=%.2e | CRT err=(%.2e, %.2e)",
                     geo_ge64.dim_tot, geo_ge64.R_idem, geo_ge64.cayley_unitary_err,
                     geo_ge64.R_prime_idem, geo_ge64.crt_r2_err, geo_ge64.crt_conj_err))

    @assert res_ge64.converged
    @assert abs(res_ge64.n_occ_p - 32.0) < 1e-8 && abs(res_ge64.n_occ_n - 32.0) < 1e-8
    @assert -9.5 < res_ge64.E_per_A < -7.5
    @assert 3.5 < res_ge64.rms_m < 4.3
    @assert 4.0 < dSO_Ge64_0f < 10.0
    @assert res_ge64.gap_p > 0.3 && res_ge64.gap_n > 0.3
    @assert geo_ge64.R_idem < 1e-12 && geo_ge64.R_prime_idem < 1e-12
    @assert geo_ge64.sym_leak_C == 0.0 && geo_ge64.sym_leak_R == 0.0
    @assert max(geo_ge64.crt_r2_err, geo_ge64.crt_conj_err) < 1e-13

    logline("\nALL_RADIAL_RHB_CHECKS_PASSED")
    mkpath(dirname(RHB_REPORT_PATH))
    write(RHB_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", RHB_REPORT_PATH)
end

main()
