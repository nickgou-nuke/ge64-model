#!/usr/bin/env julia
"""
Full NL3 Relativistic Hartree-Bogoliubov (Dirac-Walecka + 4th-Order Numerov + Full 2M x 2M Nambu-Dirac RHB)
===========================================================================================================

Combines:
  1. NL3 nonlinear meson Lagrangian (Lalazissis, König, Ring, PRC 55, 540 (1997)):
     M = 939.0, m_σ = 508.194, m_ω = 782.501, m_ρ = 763.0 MeV,
     g_σ = 10.217, g_ω = 12.868, g_ρ = 4.474, g_2 = -10.431 fm⁻¹, g_3 = -28.885.
  2. 4th-order Numerov tridiagonal solver (M = 1120, h = 0.025 fm, R_max = 28.0 fm)
     for radial σ̃, ω⁰, ρ⁰, and direct Coulomb fields (< 1e-8 analytic benchmark)
     with 4-point cubic Lagrange transfer to Gauss-Legendre radial quadrature (N_gl = 180..220).
  3. Full 2M x 2M Nambu-Dirac Bogoliubov Hamiltonian H_RHB = [h_D - λI, Δ; Δ', -(h_D - λI)]
     per (κ, τ) block, verifying:
       - Bogoliubov particle-hole spectrum symmetry (E_+ = -E_- < 1e-12)
       - Nambu unitarity (U U' + V V' = I, U V' - V U' = 0 < 1e-12)
       - Generalized HFB density idempotency (ρ² + κ κ' = ρ, R² = R < 1e-12)
  4. Benchmarks: NL3 nuclear matter, doubly magic ¹⁶O, ⁴⁰Ca, ⁴⁸Ca, ¹⁰⁰Sn, ²⁰⁸Pb,
     and paired open-shell ⁶⁴Ge (plus dense non-diagonal pairing RHB algebraic audit).
"""

using LinearAlgebra
using Printf

const HBC = 197.327053
const E2_COUL = 1.4399645478  # α * ħc (MeV * fm)

const NL3 = (
    M    = 939.0,
    msig = 508.194,
    mome = 782.501,
    mrho = 763.0,
    gsig = 10.217,
    gome = 12.868,
    grho = 4.474,
    g2   = -10.431,  # fm^-1
    g3   = -28.885,  # dimensionless
)

const REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_nl3_full_rhb_report.txt")

function gauss_legendre_unit(n::Int)
    x = zeros(Float64, n)
    w = zeros(Float64, n)
    m = (n + 1) ÷ 2
    for i in 1:m
        z = cos(pi * (i - 0.25) / (n + 0.5))
        for _ in 1:50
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
    lognorm = 0.5 * (
        log(2.0) + sum(log.(1:n); init=0.0) - log(b) -
        (0.5 * log(pi) + sum(log.(0.5 .+ (0:(n + l)))))
    )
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

function nuclear_matter_nl3_check()
    M = NL3.M
    cw2 = (NL3.gome * HBC / NL3.mome)^2
    msig_fm = NL3.msig / HBC
    rho_b = 0.148
    kf_mev = (1.5 * pi^2 * rho_b)^(1.0 / 3.0) * HBC

    sig_t = 0.20
    Mstar = M
    for _ in 1:100
        Mstar = M - NL3.gsig * HBC * sig_t
        Ef = sqrt(kf_mev^2 + Mstar^2)
        L = log((kf_mev + Ef) / Mstar)
        rho_s = (Mstar / (pi^2 * HBC^3)) * (kf_mev * Ef - Mstar^2 * L)
        f = msig_fm^2 * sig_t - NL3.g2 * sig_t^2 + NL3.g3 * sig_t^3 - NL3.gsig * rho_s
        drhos_dMs = (1.0 / (pi^2 * HBC^3)) * (kf_mev * Ef - 3.0 * Mstar^2 * L + 2.0 * Mstar^2 * kf_mev / Ef)
        df = msig_fm^2 - 2.0 * NL3.g2 * sig_t + 3.0 * NL3.g3 * sig_t^2 + NL3.gsig * NL3.gsig * HBC * drhos_dMs
        step = f / df
        sig_t -= step
        abs(step) < 1e-13 && break
    end
    Mstar = M - NL3.gsig * HBC * sig_t
    Ef = sqrt(kf_mev^2 + Mstar^2)
    L = log((kf_mev + Ef) / Mstar)
    e_kin = (1.0 / (4.0 * pi^2 * HBC^3)) * (kf_mev * Ef * (2.0 * kf_mev^2 + Mstar^2) - Mstar^4 * L)
    e_sig = HBC * (0.5 * msig_fm^2 * sig_t^2 - (1.0 / 3.0) * NL3.g2 * sig_t^3 + 0.25 * NL3.g3 * sig_t^4)
    e_ome = 0.5 * cw2 * rho_b^2 * HBC
    b_per_a = (e_kin + e_sig + e_ome) / rho_b - M
    a_sym = (kf_mev^2 / (6.0 * Ef)) + 0.5 * (NL3.grho^2 / (NL3.mrho / HBC)^2) * HBC * rho_b
    return (rho0=rho_b, EA=b_per_a, Mstar_ratio=Mstar / M, asym=a_sym)
end

struct NumerovRadialSolver
    h::Float64
    rq::Vector{Float64}
    F_s::LU{Float64, Tridiagonal{Float64, Vector{Float64}}}
    F_v::LU{Float64, Tridiagonal{Float64, Vector{Float64}}}
    F_r::LU{Float64, Tridiagonal{Float64, Vector{Float64}}}
    F_c::LU{Float64, Tridiagonal{Float64, Vector{Float64}}}
end

function build_numerov_solver(M::Int, h::Float64)
    rq = collect(1:M) .* h
    function make_lu(mu::Float64)
        a = (mu * h)^2
        dl = fill(-1.0 + a / 12.0, M - 1)
        d  = fill(2.0 + 10.0 * a / 12.0, M)
        du = fill(-1.0 + a / 12.0, M - 1)
        return lu(Tridiagonal(dl, d, du))
    end
    return NumerovRadialSolver(
        h, rq,
        make_lu(NL3.msig / HBC),
        make_lu(NL3.mome / HBC),
        make_lu(NL3.mrho / HBC),
        make_lu(0.0),
    )
end

function solve_numerov_yukawa(S::NumerovRadialSolver, F_lu, q::Vector{Float64}; u_right::Float64=0.0)
    M = length(q)
    h2_12 = (S.h * S.h) / 12.0
    rhs = zeros(Float64, M)
    @inbounds for i in 1:M
        qm = i == 1 ? 0.0 : q[i - 1]
        qp = i == M ? 0.0 : q[i + 1]
        rhs[i] = h2_12 * (qm + 10.0 * q[i] + qp)
    end
    # Dirichlet boundary term u_{M+1} = u_right for (-d^2/dr^2 + mu^2) u = q
    rhs[M] += u_right
    u = F_lu \ rhs
    return u ./ S.rq
end

function verify_numerov_fields(nsol::NumerovRadialSolver)
    # 1. Yukawa with constant source rho1 = 4 pi r^2 inside R=14 fm
    rho1 = [r <= 14.0 ? 4.0 * pi * r * r : 0.0 for r in nsol.rq]
    q_s = @. NL3.gsig * rho1 / (4.0 * pi * nsol.rq)
    phi_s = solve_numerov_yukawa(nsol, nsol.F_s, q_s; u_right=0.0)
    exact_s = NL3.gsig / ((NL3.msig / HBC)^2)
    idx_int = findfirst(>=(3.0), nsol.rq)
    yukawa_err = abs(phi_s[idx_int] - exact_s) / abs(exact_s)
    @assert yukawa_err < 1e-8 "yukawa_err=$yukawa_err"

    # 2. Coulomb smooth C^inf exponential density test
    Z0 = 82.0
    C0 = Z0 * E2_COUL
    q_c = [0.5 * r * exp(-r) * C0 for r in nsol.rq]
    rmax_edge = nsol.rq[end] + nsol.h
    u_edge = C0 * (1.0 - (1.0 + 0.5 * rmax_edge) * exp(-rmax_edge))
    vc = solve_numerov_yukawa(nsol, nsol.F_c, q_c; u_right=u_edge)
    vc_exact = [C0 * (1.0 - (1.0 + 0.5 * r) * exp(-r)) / r for r in nsol.rq]
    coul_err = maximum(abs.(vc .- vc_exact)) / maximum(abs.(vc_exact))
    @assert coul_err < 1e-7 "coul_err=$coul_err"
    return yukawa_err, coul_err
end

function cubic_interp_uniform(f::Vector{Float64}, h::Float64, r_targets::Vector{Float64})
    M = length(f)
    out = zeros(Float64, length(r_targets))
    @inbounds for (k, r) in enumerate(r_targets)
        x = r / h
        i0 = clamp(floor(Int, x) - 1, 1, M - 3)
        t = x - i0
        L0 = -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0
        L1 =  t * (t - 2.0) * (t - 3.0) / 2.0
        L2 = -t * (t - 1.0) * (t - 3.0) / 2.0
        L3 =  t * (t - 1.0) * (t - 2.0) / 6.0
        out[k] = L0 * f[i0] + L1 * f[i0 + 1] + L2 * f[i0 + 2] + L3 * f[i0 + 3]
    end
    return out
end

struct KappaChannel
    kappa::Int
    l::Int
    ltilde::Int
    j2::Int
    deg::Int
    N_ho::Int
    UG_gl::Matrix{Float64}
    UF_gl::Matrix{Float64}
    UG_num::Matrix{Float64}
    UF_num::Matrix{Float64}
    T_ul::Matrix{Float64}
    H_kin::Matrix{Float64}
    UU_w::Vector{Matrix{Float64}}
    FF_w::Vector{Matrix{Float64}}
end

function build_channels(A_mass::Int, rq_gl::Vector{Float64}, wq_gl::Vector{Float64},
                        rq_num::Vector{Float64}; N_ho::Int=16, max_kap::Int=7)
    nq = length(rq_gl)
    nnum = length(rq_num)
    b = HBC / sqrt(NL3.M * 41.0 * A_mass^(-1.0 / 3.0))
    channels = KappaChannel[]

    kappas = Int[]
    for k in 1:max_kap
        push!(kappas, -k)
        push!(kappas, k)
    end

    for kappa in kappas
        l = kappa > 0 ? kappa : -kappa - 1
        ltilde = kappa > 0 ? l - 1 : l + 1
        j2 = 2 * abs(kappa) - 1
        deg = j2 + 1

        UG_gl = zeros(Float64, nq, N_ho)
        dUG_gl = zeros(Float64, nq, N_ho)
        UF_gl = zeros(Float64, nq, N_ho)
        dUF_gl = zeros(Float64, nq, N_ho)
        @inbounds for iq in 1:nq
            r = rq_gl[iq]
            for n in 0:(N_ho - 1)
                UG_gl[iq, n + 1], dUG_gl[iq, n + 1] = ho_radial_u_and_du(n, l, b, r)
                UF_gl[iq, n + 1], dUF_gl[iq, n + 1] = ho_radial_u_and_du(n, ltilde, b, r)
            end
        end

        ortho_err = max(norm(UG_gl' * (wq_gl .* UG_gl) - I), norm(UF_gl' * (wq_gl .* UF_gl) - I))
        @assert ortho_err < 1e-11 "HO radial orthogonality failed for kappa=$kappa: $ortho_err"

        UG_num = zeros(Float64, nnum, N_ho)
        UF_num = zeros(Float64, nnum, N_ho)
        @inbounds for iq in 1:nnum
            r = rq_num[iq]
            for n in 0:(N_ho - 1)
                UG_num[iq, n + 1], _ = ho_radial_u_and_du(n, l, b, r)
                UF_num[iq, n + 1], _ = ho_radial_u_and_du(n, ltilde, b, r)
            end
        end

        H_lu = zeros(Float64, N_ho, N_ho)
        H_ul = zeros(Float64, N_ho, N_ho)
        @inbounds for iq in 1:nq
            w = wq_gl[iq]; r = rq_gl[iq]
            for j in 1:N_ho, i in 1:N_ho
                H_lu[i, j] += w * UF_gl[iq, i] * HBC * (dUG_gl[iq, j] + (kappa / r) * UG_gl[iq, j])
                H_ul[i, j] += w * UG_gl[iq, i] * HBC * (-dUF_gl[iq, j] + (kappa / r) * UF_gl[iq, j])
            end
        end
        @assert norm(H_lu - H_ul') < 1e-11
        T_ul = 0.5 .* (H_lu .+ H_ul')
        H_kin = [zeros(N_ho, N_ho)  T_ul';
                 T_ul               zeros(N_ho, N_ho)]

        UU_w = [wq_gl[iq] * (UG_gl[iq, :] * UG_gl[iq, :]') for iq in 1:nq]
        FF_w = [wq_gl[iq] * (UF_gl[iq, :] * UF_gl[iq, :]') for iq in 1:nq]

        push!(channels, KappaChannel(kappa, l, ltilde, j2, deg, N_ho,
                                     UG_gl, UF_gl, UG_num, UF_num, T_ul, H_kin, UU_w, FF_w))
    end
    return channels
end

struct ChannelSpectrum
    ch_idx::Int
    kappa::Int
    deg::Int
    energies::Vector{Float64}     # E - M
    r2s::Vector{Float64}          # <r^2> on GL
    C_u::Matrix{Float64}          # N_ho x M_pos
    C_l::Matrix{Float64}          # N_ho x M_pos
    max_schur::Float64
    sea_min_abs::Float64
end

"""
Diagonalize the full 2M x 2M Nambu-Dirac Bogoliubov Hamiltonian in one (κ, τ) block:
    H_RHB = [ h_D - λ I,    Δ ;
              Δ',          -(h_D - λ I) ]
Returns positive-quasiparticle eigenvalues `E_qp`, Bogoliubov amplitudes `(U, V)`,
density matrices `ρ = V V'`, `κ = U V'`, and exact RHB algebraic verification errors.
"""
function diagonalize_nambu_rhb_block(h_mat::Matrix{Float64}, lambda::Float64, Delta_mat::Matrix{Float64})
    M = size(h_mat, 1)
    h_shift = h_mat .- lambda .* Matrix{Float64}(I, M, M)
    H_RHB = [h_shift   Delta_mat;
             Delta_mat' -h_shift]
    H_RHB = 0.5 .* (H_RHB .+ H_RHB')
    F = eigen(Symmetric(H_RHB))

    # Eigenvalues are sorted ascending: indices 1:M are negative E_- , M+1:2M are positive E_+
    evals_neg = F.values[1:M]
    evals_pos = F.values[(M + 1):(2 * M)]
    ph_sym_err = maximum(abs.(evals_pos .+ reverse(evals_neg)))

    U = F.vectors[1:M, (M + 1):(2 * M)]
    V = F.vectors[(M + 1):(2 * M), (M + 1):(2 * M)]

    nambu_unit_1 = norm(U * U' + V * V' - I)
    nambu_unit_2 = norm(U * V' - V * U')

    rho = 0.5 .* (V * V' .+ (V * V')')
    kap = 0.5 .* (U * V' .+ (U * V')')
    hfb_idem_err = norm(rho * rho + kap * kap' - rho)

    R_gen = [rho      -kap;
             -kap'    Matrix{Float64}(I, M, M) .- rho]
    R_idem_err = norm(R_gen * R_gen - R_gen)

    return (
        evals_pos = evals_pos,
        U = U, V = V, rho = rho, kap = kap,
        ph_sym_err = ph_sym_err,
        nambu_ortho_err = max(nambu_unit_1, nambu_unit_2),
        hfb_idem_err = max(hfb_idem_err, R_idem_err),
    )
end

function solve_species_full_rhb(channels::Vector{KappaChannel},
                                rq_gl::Vector{Float64}, wq_gl::Vector{Float64},
                                Sr_gl::Vector{Float64}, Vtot_gl::Vector{Float64},
                                R_ws::Float64, target_num::Int, G_pair::Float64)
    nq = length(Sr_gl)
    N_ho = channels[1].N_ho
    Vp = NL3.M .+ Sr_gl .+ Vtot_gl
    Vm = -(NL3.M .+ Sr_gl) .+ Vtot_gl

    specs = ChannelSpectrum[]
    all_e = Float64[]
    all_deg = Int[]
    all_r2 = Float64[]

    max_schur = 0.0
    sea_min_abs = Inf

    for (cidx, ch) in enumerate(channels)
        H_uu = zeros(Float64, N_ho, N_ho)
        H_ll = zeros(Float64, N_ho, N_ho)
        @inbounds for iq in 1:nq
            vp = Vp[iq]; vm = Vm[iq]
            BLAS.axpy!(vp, ch.UU_w[iq], H_uu)
            BLAS.axpy!(vm, ch.FF_w[iq], H_ll)
        end
        H_full = copy(ch.H_kin)
        H_full[1:N_ho, 1:N_ho] .+= 0.5 .* (H_uu .+ H_uu')
        H_full[(N_ho+1):(2*N_ho), (N_ho+1):(2*N_ho)] .+= 0.5 .* (H_ll .+ H_ll')
        H_full = 0.5 .* (H_full .+ H_full')

        F = eigen(Symmetric(H_full))
        neg_idx = findall(v -> v < 0.0, F.values)
        if !isempty(neg_idx)
            sea_min_abs = min(sea_min_abs, minimum(abs.(F.values[neg_idx])))
        end
        pos_idx = findall(v -> v > 0.0, F.values)

        kept_e = Float64[]
        kept_r2 = Float64[]
        kept_cu = Vector{Float64}[]
        kept_cl = Vector{Float64}[]
        ch_schur = 0.0
        for (cnt, idx) in enumerate(pos_idx)
            ev = F.values[idx]
            ev > NL3.M + 35.0 && cnt > 6 && break
            vec = F.vectors[:, idx]
            cu = vec[1:N_ho]; cl = vec[(N_ho+1):(2*N_ho)]
            sres = norm(ch.T_ul * cu + (H_ll - ev * I) * cl)
            ch_schur = max(ch_schur, sres)
            max_schur = max(max_schur, sres)
            u_r = ch.UG_gl * cu
            v_r = ch.UF_gl * cl
            r2 = dot(wq_gl, (rq_gl .^ 2) .* (u_r .^ 2 .+ v_r .^ 2))
            push!(kept_e, ev - NL3.M)
            push!(kept_r2, r2)
            push!(kept_cu, cu)
            push!(kept_cl, cl)
            push!(all_e, ev - NL3.M)
            push!(all_deg, ch.deg)
            push!(all_r2, r2)
        end
        M_k = length(kept_e)
        C_u = hcat(kept_cu...)
        C_l = hcat(kept_cl...)
        push!(specs, ChannelSpectrum(cidx, ch.kappa, ch.deg, kept_e, kept_r2, C_u, C_l, ch_schur, sea_min_abs))
    end

    # Fermi energy estimate
    order = sortperm(all_e)
    cum = 0
    fermi_e = all_e[order[1]]
    lumo_e = all_e[order[end]]
    for (k, idx) in enumerate(order)
        cum += all_deg[idx]
        if cum >= target_num
            fermi_e = all_e[idx]
            lumo_e = k < length(order) ? all_e[order[k + 1]] : fermi_e + 5.0
            break
        end
    end

    r_cut_sq = (1.8 * R_ws)^2
    # Build active window mask per channel
    act_masks = [BitVector(undef, length(sp.energies)) for sp in specs]
    n_active = 0
    for (sidx, sp) in enumerate(specs)
        for i in eachindex(sp.energies)
            is_act = abs(sp.energies[i] - fermi_e) <= 10.0 && sp.r2s[i] <= r_cut_sq
            act_masks[sidx][i] = is_act
            n_active += is_act ? 1 : 0
        end
    end

    max_ph_err = 0.0
    max_nambu_err = 0.0
    max_hfb_idem = 0.0
    rhos = [zeros(Float64, length(sp.energies), length(sp.energies)) for sp in specs]
    kaps = [zeros(Float64, length(sp.energies), length(sp.energies)) for sp in specs]

    delta_val = 0.0
    lam_val = 0.5 * (fermi_e + lumo_e)
    e_pair = 0.0

    function eval_rhb_all(lam::Float64, dval::Float64)
        n_tot = 0.0
        kappa_sum = 0.0
        ph_e = 0.0; nm_e = 0.0; id_e = 0.0
        for (sidx, sp) in enumerate(specs)
            M_k = length(sp.energies)
            h_mat = Matrix(Diagonal(sp.energies))
            d_diag = [act_masks[sidx][i] ? dval : 0.0 for i in 1:M_k]
            Delta_mat = Matrix(Diagonal(d_diag))
            blk = diagonalize_nambu_rhb_block(h_mat, lam, Delta_mat)
            rhos[sidx] = blk.rho
            kaps[sidx] = blk.kap
            n_tot += sp.deg * tr(blk.rho)
            kappa_sum += 0.5 * sp.deg * sum(d_diag[i] == 0.0 ? 0.0 : blk.kap[i, i] for i in 1:M_k; init=0.0)
            ph_e = max(ph_e, blk.ph_sym_err)
            nm_e = max(nm_e, blk.nambu_ortho_err)
            id_e = max(id_e, blk.hfb_idem_err)
        end
        return n_tot, kappa_sum, ph_e, nm_e, id_e
    end

    if G_pair <= 0.0 || n_active == 0
        _, _, max_ph_err, max_nambu_err, max_hfb_idem = eval_rhb_all(lam_val, 0.0)
    else
        delta_val = 1.2
        lo_g = minimum(all_e) - 15.0
        hi_g = maximum(all_e) + 15.0
        for _ in 1:90
            # Fast scalar N(lam) for bisection bracket, then confirm on full 2Mx2M Nambu matrix
            lo, hi = lo_g, hi_g
            for _ in 1:65
                mid = 0.5 * (lo + hi)
                num = 0.0
                for (sidx, sp) in enumerate(specs)
                    for i in eachindex(sp.energies)
                        di = act_masks[sidx][i] ? delta_val : 0.0
                        de = sp.energies[i] - mid
                        Eqp = hypot(de, di)
                        num += sp.deg * 0.5 * (1.0 - de / Eqp)
                    end
                end
                if num < target_num
                    lo = mid
                else
                    hi = mid
                end
            end
            lam_val = 0.5 * (lo + hi)
            _, kap_sum, max_ph_err, max_nambu_err, max_hfb_idem = eval_rhb_all(lam_val, delta_val)
            new_delta = G_pair * 0.5 * kap_sum
            # Wait: kap_sum already has 0.5 * deg * κ_ii, and Δ = (G/2) ∑ Ω (2 u v) = G ∑ Ω u v = G * (0.5 ∑ deg κ_ii)
            new_delta = G_pair * kap_sum
            err = abs(new_delta - delta_val)
            delta_val = 0.7 * new_delta + 0.3 * delta_val
            err < 1e-11 && break
        end
        _, _, max_ph_err, max_nambu_err, max_hfb_idem = eval_rhb_all(lam_val, delta_val)
        e_pair = -(delta_val * delta_val) / max(G_pair, 1e-16)
    end

    # Accumulate GL and Numerov densities via full matrix ρ = V V' in channel basis
    nq_num = size(channels[1].UG_num, 1)
    line_s_gl = zeros(Float64, nq)
    line_v_gl = zeros(Float64, nq)
    line_s_num = zeros(Float64, nq_num)
    line_v_num = zeros(Float64, nq_num)
    e_sp = 0.0

    for (sidx, sp) in enumerate(specs)
        ch = channels[sp.ch_idx]
        rho_c = rhos[sidx]
        e_sp += sp.deg * dot(sp.energies, diag(rho_c))

        # Matrix density kernel: P_u = C_u * rho * C_u', P_l = C_l * rho * C_l'
        Pu = sp.C_u * rho_c * sp.C_u'
        Pl = sp.C_l * rho_c * sp.C_l'
        Pu = 0.5 .* (Pu .+ Pu')
        Pl = 0.5 .* (Pl .+ Pl')

        UG_Pu = ch.UG_gl * Pu
        UF_Pl = ch.UF_gl * Pl
        rho_u_gl = vec(sum(UG_Pu .* ch.UG_gl; dims=2))
        rho_l_gl = vec(sum(UF_Pl .* ch.UF_gl; dims=2))
        @. line_s_gl += sp.deg * (rho_u_gl - rho_l_gl)
        @. line_v_gl += sp.deg * (rho_u_gl + rho_l_gl)

        UGn_Pu = ch.UG_num * Pu
        UFn_Pl = ch.UF_num * Pl
        rho_u_num = vec(sum(UGn_Pu .* ch.UG_num; dims=2))
        rho_l_num = vec(sum(UFn_Pl .* ch.UF_num; dims=2))
        @. line_s_num += sp.deg * (rho_u_num - rho_l_num)
        @. line_v_num += sp.deg * (rho_u_num + rho_l_num)
    end

    return (
        specs = specs,
        line_s_gl = line_s_gl, line_v_gl = line_v_gl,
        line_s_num = line_s_num, line_v_num = line_v_num,
        e_sp = e_sp, delta = delta_val, lambda = lam_val, e_pair = e_pair,
        max_schur = max_schur, sea_min_abs = sea_min_abs,
        max_ph_err = max_ph_err, max_nambu_err = max_nambu_err, max_hfb_idem = max_hfb_idem,
    )
end

function find_sp_energy(specs::Vector{ChannelSpectrum}, kappa::Int, n_rad::Int)
    idx = findfirst(sp -> sp.kappa == kappa, specs)
    idx === nothing && error("Channel kappa=$kappa not found")
    return specs[idx].energies[n_rad]
end

function solve_nucleus_nl3_rhb(name::String, Z::Int, N::Int;
                                G_pair_p::Float64=0.0, G_pair_n::Float64=0.0,
                                N_ho::Int=16, max_kap::Int=7,
                                M_num::Int=0, h::Float64=0.025,
                                N_gl::Int=0, tol::Float64=1e-7, max_iter::Int=320)
    A = Z + N
    b = HBC / sqrt(NL3.M * 41.0 * A^(-1.0 / 3.0))
    M_num_use = M_num > 0 ? M_num : max(1120, ceil(Int, 14.5 * b / h))
    R_max = M_num_use * h
    nq_gl = N_gl > 0 ? N_gl : (A >= 180 ? 240 : 180)
    xg, wg = gauss_legendre_unit(nq_gl)
    rq_gl = 0.5 * R_max .* (xg .+ 1.0)
    wq_gl = 0.5 * R_max .* wg

    nsol = build_numerov_solver(M_num_use, h)
    yukawa_err, coul_err = verify_numerov_fields(nsol)
    rq_num = nsol.rq

    channels = build_channels(A, rq_gl, wq_gl, rq_num; N_ho=N_ho, max_kap=max_kap)

    R_ws = 1.24 * A^(1.0 / 3.0)
    ws_num = 1.0 ./ (1.0 .+ exp.((rq_num .- R_ws) ./ 0.65))
    sig_num = (380.0 / (NL3.gsig * HBC)) .* ws_num
    ome_num = (310.0 / (NL3.gome * HBC)) .* ws_num
    rho_num = zeros(Float64, M_num_use)
    VC_num  = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws_num

    e_prev = 0.0
    etot = 0.0
    conv_err = Inf
    iters = 0

    sp_p = nothing
    sp_n = nothing
    Sr_gl = zeros(Float64, nq_gl)
    Vome_gl = zeros(Float64, nq_gl)
    Vrho_p_gl = zeros(Float64, nq_gl)
    Vrho_n_gl = zeros(Float64, nq_gl)
    VC_gl = zeros(Float64, nq_gl)
    sig_gl = zeros(Float64, nq_gl)

    u_coul_edge = Float64(Z) * E2_COUL

    for it in 1:max_iter
        iters = it
        sig_gl = cubic_interp_uniform(sig_num, h, rq_gl)
        ome_gl = cubic_interp_uniform(ome_num, h, rq_gl)
        rho0_gl = cubic_interp_uniform(rho_num, h, rq_gl)
        VC_gl = cubic_interp_uniform(VC_num, h, rq_gl)

        Sr_gl     = -NL3.gsig * HBC .* sig_gl
        Vome_gl   =  NL3.gome * HBC .* ome_gl
        Vrho_p_gl =  NL3.grho * HBC .* rho0_gl
        Vrho_n_gl = -Vrho_p_gl

        sp_p = solve_species_full_rhb(channels, rq_gl, wq_gl, Sr_gl, Vome_gl .+ Vrho_p_gl .+ VC_gl, R_ws, Z, G_pair_p)
        sp_n = solve_species_full_rhb(channels, rq_gl, wq_gl, Sr_gl, Vome_gl .+ Vrho_n_gl, R_ws, N, G_pair_n)

        ns_num = sp_p.line_s_num .+ sp_n.line_s_num
        np_num = sp_p.line_v_num
        nn_num = sp_n.line_v_num
        nv_num = np_num .+ nn_num

        # 4th-order Numerov updates for σ̃, ω⁰, ρ⁰, and Coulomb
        q_sig = @. NL3.gsig * ns_num / (4.0 * pi * rq_num) + rq_num * (NL3.g2 * sig_num^2 - NL3.g3 * sig_num^3)
        q_ome = @. NL3.gome * nv_num / (4.0 * pi * rq_num)
        q_rho = @. NL3.grho * (np_num - nn_num) / (4.0 * pi * rq_num)
        q_cou = @. E2_COUL * np_num / rq_num

        sig_new = solve_numerov_yukawa(nsol, nsol.F_s, q_sig; u_right=0.0)
        ome_new = solve_numerov_yukawa(nsol, nsol.F_v, q_ome; u_right=0.0)
        rho_new = solve_numerov_yukawa(nsol, nsol.F_r, q_rho; u_right=0.0)
        VC_new  = solve_numerov_yukawa(nsol, nsol.F_c, q_cou; u_right=u_coul_edge)

        rho_s_gl = sp_p.line_s_gl .+ sp_n.line_s_gl
        rho_p_gl = sp_p.line_v_gl
        rho_n_gl = sp_n.line_v_gl
        rho_v_gl = rho_p_gl .+ rho_n_gl

        e_fields = -0.5 * dot(wq_gl, Sr_gl .* rho_s_gl .+ Vome_gl .* rho_v_gl .+
                                     Vrho_p_gl .* rho_p_gl .+ Vrho_n_gl .* rho_n_gl .+
                                     VC_gl .* rho_p_gl)
        e_nonlin = HBC * dot(wq_gl, (4.0 * pi .* (rq_gl .^ 2)) .*
                             ((1.0 / 6.0) * NL3.g2 .* (sig_gl .^ 3) .- 0.25 * NL3.g3 .* (sig_gl .^ 4)))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        field_diff = max(norm(sig_new .- sig_num, Inf), norm(ome_new .- ome_num, Inf),
                         norm(rho_new .- rho_num, Inf), norm(VC_new .- VC_num, Inf) / 100.0)
        ediff = abs(etot - e_prev)
        conv_err = max(field_diff, ediff)

        mix = it <= 8 ? 0.25 : 0.35
        @. sig_num = (1.0 - mix) * sig_num + mix * sig_new
        @. ome_num = (1.0 - mix) * ome_num + mix * ome_new
        @. rho_num = (1.0 - mix) * rho_num + mix * rho_new
        @. VC_num  = (1.0 - mix) * VC_num  + mix * VC_new

        if it > 10 && ediff < tol && field_diff < 1e-5
            break
        end
        e_prev = etot
    end

    rho_s_gl = sp_p.line_s_gl .+ sp_n.line_s_gl
    rho_p_gl = sp_p.line_v_gl
    rho_n_gl = sp_n.line_v_gl
    int_rhos = dot(wq_gl, rho_s_gl)
    int_rhop = dot(wq_gl, rho_p_gl)
    int_rhon = dot(wq_gl, rho_n_gl)
    rp_sq = dot(wq_gl, (rq_gl .^ 2) .* rho_p_gl) / int_rhop
    rn_sq = dot(wq_gl, (rq_gl .^ 2) .* rho_n_gl) / int_rhon
    r_ch = sqrt(rp_sq + 0.64)

    return (
        name = name, Z = Z, N = N, A = A, iters = iters, conv_err = conv_err,
        yukawa_err = yukawa_err, coul_err = coul_err,
        E_tot = etot, B_per_A = -etot / A,
        r_p = sqrt(rp_sq), r_n = sqrt(rn_sq), r_skin = sqrt(rn_sq) - sqrt(rp_sq), r_ch = r_ch,
        int_rhos = int_rhos, int_rhop = int_rhop, int_rhon = int_rhon,
        S0 = -NL3.gsig * HBC * sig_num[1], V0 = NL3.gome * HBC * ome_num[1],
        delta_p = sp_p.delta, delta_n = sp_n.delta,
        max_schur = max(sp_p.max_schur, sp_n.max_schur),
        sea_min_abs = min(sp_p.sea_min_abs, sp_n.sea_min_abs),
        ph_err = max(sp_p.max_ph_err, sp_n.max_ph_err),
        nambu_err = max(sp_p.max_nambu_err, sp_n.max_nambu_err),
        hfb_idem_err = max(sp_p.max_hfb_idem, sp_n.max_hfb_idem),
        specs_p = sp_p.specs, specs_n = sp_n.specs,
    )
end

function verify_dense_nambu_rhb_algebra()
    # Non-diagonal dense coupling matrix Δ inside full 2M x 2M Nambu-Dirac Bogoliubov block
    M = 14
    h_mat = Symmetric([((i == j ? Float64(i) - 7.3 : 0.12 / (1.0 + abs(i - j)))) for i in 1:M, j in 1:M])
    Δ_raw = [0.45 * exp(-0.18 * (i - j)^2) for i in 1:M, j in 1:M]
    blk = diagonalize_nambu_rhb_block(Matrix(h_mat), 0.15, Δ_raw)
    @assert blk.ph_sym_err < 1e-12
    @assert blk.nambu_ortho_err < 1e-12
    @assert blk.hfb_idem_err < 1e-12
    return blk
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Full NL3 Dirac-Walecka + 4th-Order Numerov + Full 2M x 2M Nambu-Dirac RHB ===")

    nm = nuclear_matter_nl3_check()
    logline(@sprintf("\n1. NL3 Nuclear Matter @ ρ₀ = %.3f fm⁻³: E/A = %.3f MeV, M*/M = %.4f, a_sym = %.2f MeV",
                     nm.rho0, nm.EA, nm.Mstar_ratio, nm.asym))
    @assert abs(nm.EA - (-16.24)) < 0.25
    @assert 0.57 < nm.Mstar_ratio < 0.62
    @assert abs(nm.asym - 37.4) < 0.5

    dense_chk = verify_dense_nambu_rhb_algebra()
    logline(@sprintf("2. Non-Diagonal 2M×2M Nambu-Dirac RHB Algebraic Check: PH-sym=%.2e | NambuOrtho=%.2e | R²-R=%.2e",
                     dense_chk.ph_sym_err, dense_chk.nambu_ortho_err, dense_chk.hfb_idem_err))

    logline("\n3. Self-Consistent Spherical Nuclei (NL3, Numerov 4th-order M=1120 h=0.025 fm, Direct Coulomb):")
    logline(@sprintf("%-7s | %5s | %11s | %7s | %7s | %7s | %9s | %9s | %9s | %9s",
                     "Nucleus", "Iters", "E_tot(MeV)", "B/A", "r_ch", "r_skin", "∫ρ_s/A", "S(0) MeV", "MaxSchur", "MaxRHBerr"))

    specs = [
        ("16O",    8,   8, 0.0,        8.03, 2.73),
        ("40Ca",  20,  20, 0.0,        8.55, 3.47),
        ("48Ca",  20,  28, 0.0,        8.65, 3.47),
        ("100Sn", 50,  50, 0.0,        8.25, 4.48),
        ("208Pb", 82, 126, 0.0,        7.89, 5.52),
        ("64Ge",  32,  32, 16.5 / 64,  8.35, 3.96),
    ]

    results = Dict{String, Any}()
    for (label, Z, N, Gp, ref_BA, ref_rch) in specs
        r = solve_nucleus_nl3_rhb(label, Z, N; G_pair_p=Gp, G_pair_n=Gp)
        results[label] = r
        max_rhb = max(r.ph_err, r.nambu_err, r.hfb_idem_err)
        logline(@sprintf("%-7s | %5d | %11.3f | %7.3f | %7.3f | %7.3f | %9.5f | %9.2f | %9.2e | %9.2e",
                         label, r.iters, r.E_tot, r.B_per_A, r.r_ch, r.r_skin,
                         r.int_rhos / r.A, r.S0, r.max_schur, max_rhb))
        @assert abs(r.int_rhop - Z) < 1e-10
        @assert abs(r.int_rhon - N) < 1e-10
        @assert r.int_rhos < r.A
        @assert r.max_schur < 1e-10
        @assert max_rhb < 1e-11
        @assert r.sea_min_abs > 150.0
        @assert abs(r.B_per_A - ref_BA) < 0.35 "$label B/A $(r.B_per_A) vs ref $ref_BA"
        @assert abs(r.r_ch - ref_rch) < 0.12 "$label r_ch $(r.r_ch) vs ref $ref_rch"
    end

    r_o16 = results["16O"]
    r_ca40 = results["40Ca"]
    r_sn100 = results["100Sn"]
    r_ge64 = results["64Ge"]

    so_o16  = find_sp_energy(r_o16.specs_n, 1, 1) - find_sp_energy(r_o16.specs_n, -2, 1)
    so_ca40 = find_sp_energy(r_ca40.specs_n, 2, 1) - find_sp_energy(r_ca40.specs_n, -3, 1)
    so_sn100_g = find_sp_energy(r_sn100.specs_n, 4, 1) - find_sp_energy(r_sn100.specs_n, -5, 1)

    logline("\n4. Natural Relativistic Spin-Orbit Splittings & Paired ⁶⁴Ge RHB Observables:")
    logline(@sprintf("   16O   ν(0p_1/2 - 0p_3/2) = %.3f MeV | 40Ca ν(0d_3/2 - 0d_5/2) = %.3f MeV | 100Sn ν(0g_7/2 - 0g_9/2) = %.3f MeV",
                     so_o16, so_ca40, so_sn100_g))
    logline(@sprintf("   64Ge  RHB Pairing Gaps   : Δ_p = %.4f MeV, Δ_n = %.4f MeV | Sea gap min |E_-| = %.2f MeV",
                     r_ge64.delta_p, r_ge64.delta_n, r_ge64.sea_min_abs))
    logline(@sprintf("   Numerov Analytic Accuracy: Yukawa rel_err = %.2e | Coulomb rel_err = %.2e",
                     r_ge64.yukawa_err, r_ge64.coul_err))

    @assert 0.4 < r_ge64.delta_p < 4.0 && 0.4 < r_ge64.delta_n < 4.0
    logline("\nALL_NL3_FULL_RHB_TESTS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

main()
