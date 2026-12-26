#!/usr/bin/env julia
#=
Self-Consistent Spherical 4-Component Dirac-Walecka (Sigma-Omega + Coulomb + RHB/BCS) Solver

Uses:
  - Gauss-Legendre radial quadrature (N_quad=140, R_max=18 fm) for machine-precision
    analytic HO spinor matrix elements (ortho < 1e-12, H_lu = H_ul' < 1e-11)
  - 4th-order Numerov tridiagonal solver (M=720, h=0.025 fm) for exact Yukawa
    (sigma, omega) & Coulomb radial fields (O(1e-10)) + 4-point cubic Lagrange transfer
  - Horowitz-Serot (1981) QHD-I parameters (M=939, m_s=520, m_v=783 MeV,
    g_s^2=109.626, g_v^2=190.431) + BCS/RHB pairing for open-shell 64Ge.
=#

using LinearAlgebra
using Printf

const HBC = 197.327053
const M_NUC = 939.0
const M_SIGMA = 520.0
const M_OMEGA = 783.0
const G_SIGMA_SQ = 109.626
const G_OMEGA_SQ = 190.431
const ALPHA_EM = 1.0 / 137.035999084

function gauss_legendre_unit(n::Int)
    x = zeros(Float64, n); w = zeros(Float64, n)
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

struct NumerovRadialSolver
    h::Float64
    rq::Vector{Float64}
    F_s::LU{Float64, Tridiagonal{Float64, Vector{Float64}}}
    F_v::LU{Float64, Tridiagonal{Float64, Vector{Float64}}}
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
        make_lu(M_SIGMA / HBC),
        make_lu(M_OMEGA / HBC),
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
    rhs[M] += u_right
    u = F_lu \ rhs
    return u ./ S.rq
end

function cubic_interp_uniform(f::Vector{Float64}, h::Float64, r_targets::Vector{Float64})
    M = length(f)
    out = zeros(Float64, length(r_targets))
    @inbounds for (k, r) in enumerate(r_targets)
        x = r / h
        i0 = clamp(floor(Int, x) - 1, 1, M - 3)
        t = x - i0 # nodes at t = 0, 1, 2, 3
        w0 = -t * (t - 1.0) * (t - 2.0) * (t - 3.0) # wait: 4-pt Lagrange at 0,1,2,3:
        L0 = -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0
        L1 =  t * (t - 2.0) * (t - 3.0) / 2.0
        L2 = -t * (t - 1.0) * (t - 3.0) / 2.0
        L3 =  t * (t - 1.0) * (t - 2.0) / 6.0
        out[k] = L0 * f[i0] + L1 * f[i0 + 1] + L2 * f[i0 + 2] + L3 * f[i0 + 3]
    end
    return out
end

function solve_meson_fields(nsol::NumerovRadialSolver, ns_num::Vector{Float64},
                            nv_num::Vector{Float64}, np_num::Vector{Float64}, Z_tot::Float64)
    q_s = @. -(G_SIGMA_SQ * HBC) * ns_num / (4.0 * pi * nsol.rq)
    q_v = @. +(G_OMEGA_SQ * HBC) * nv_num / (4.0 * pi * nsol.rq)
    q_c = @. +(ALPHA_EM * HBC) * np_num / nsol.rq

    Sr = solve_numerov_yukawa(nsol, nsol.F_s, q_s; u_right=0.0)
    Vr = solve_numerov_yukawa(nsol, nsol.F_v, q_v; u_right=0.0)
    Vc = solve_numerov_yukawa(nsol, nsol.F_c, q_c; u_right=Z_tot * ALPHA_EM * HBC)
    return Sr, Vr, Vc
end

struct KappaChannel
    kappa::Int
    j2::Int
    UG_gl::Matrix{Float64}
    UF_gl::Matrix{Float64}
    UG_num::Matrix{Float64}
    UF_num::Matrix{Float64}
    H_kin::Matrix{Float64}
    UU_w::Vector{Matrix{Float64}}
    FF_w::Vector{Matrix{Float64}}
end

function build_channels(A_mass::Int, rq_gl::Vector{Float64}, wq_gl::Vector{Float64},
                        rq_num::Vector{Float64};
                        N_ho::Int=12, kappas=[-1, 1, -2, 2, -3, 3, -4, 4, -5])
    nq = length(rq_gl)
    nnum = length(rq_num)
    b = HBC / sqrt(M_NUC * 41.0 * A_mass^(-1.0 / 3.0))
    channels = KappaChannel[]

    for kappa in kappas
        l = kappa > 0 ? kappa : -kappa - 1
        ltilde = kappa > 0 ? l - 1 : l + 1
        j2 = 2 * abs(kappa) - 1

        UG_gl = zeros(Float64, nq, N_ho)
        dUG_gl = zeros(Float64, nq, N_ho)
        UF_gl = zeros(Float64, nq, N_ho)
        dUF_gl = zeros(Float64, nq, N_ho)
        for iq in 1:nq
            r = rq_gl[iq]
            for n in 0:(N_ho - 1)
                UG_gl[iq, n + 1], dUG_gl[iq, n + 1] = ho_radial_u_and_du(n, l, b, r)
                UF_gl[iq, n + 1], dUF_gl[iq, n + 1] = ho_radial_u_and_du(n, ltilde, b, r)
            end
        end

        ortho_err = max(norm(UG_gl' * (wq_gl .* UG_gl) - I), norm(UF_gl' * (wq_gl .* UF_gl) - I))
        @assert ortho_err < 1e-12 "HO basis ortho_err=$ortho_err for kappa=$kappa"

        UG_num = zeros(Float64, nnum, N_ho)
        UF_num = zeros(Float64, nnum, N_ho)
        for iq in 1:nnum
            r = rq_num[iq]
            for n in 0:(N_ho - 1)
                UG_num[iq, n + 1], _ = ho_radial_u_and_du(n, l, b, r)
                UF_num[iq, n + 1], _ = ho_radial_u_and_du(n, ltilde, b, r)
            end
        end

        H_lu = zeros(Float64, N_ho, N_ho)
        H_ul = zeros(Float64, N_ho, N_ho)
        for iq in 1:nq
            w = wq_gl[iq]; r = rq_gl[iq]
            for j in 1:N_ho, i in 1:N_ho
                H_lu[i, j] += w * UF_gl[iq, i] * HBC * (dUG_gl[iq, j] + (kappa / r) * UG_gl[iq, j])
                H_ul[i, j] += w * UG_gl[iq, i] * HBC * (-dUF_gl[iq, j] + (kappa / r) * UF_gl[iq, j])
            end
        end
        @assert norm(H_lu - H_ul') < 1e-11
        H_kin = [zeros(N_ho, N_ho)  0.5 * (H_ul + H_lu');
                 0.5 * (H_ul' + H_lu)  zeros(N_ho, N_ho)]

        UU_w = [wq_gl[iq] * (UG_gl[iq, :] * UG_gl[iq, :]') for iq in 1:nq]
        FF_w = [wq_gl[iq] * (UF_gl[iq, :] * UF_gl[iq, :]') for iq in 1:nq]

        push!(channels, KappaChannel(kappa, j2, UG_gl, UF_gl, UG_num, UF_num, H_kin, UU_w, FF_w))
    end
    return channels
end

struct DiracLevel
    ch_idx::Int
    n_node::Int
    kappa::Int
    j2::Int
    deg::Int
    energy::Float64
    G_gl::Vector{Float64}
    F_gl::Vector{Float64}
    G_num::Vector{Float64}
    F_num::Vector{Float64}
end

function solve_species_levels(channels::Vector{KappaChannel},
                              Sr_gl::Vector{Float64}, Vr_gl::Vector{Float64};
                              Vc_gl::Vector{Float64}=zeros(length(Sr_gl)))
    nq = length(Sr_gl)
    N_ho = size(channels[1].UG_gl, 2)
    levels = DiracLevel[]

    Vp = M_NUC .+ Sr_gl .+ Vr_gl .+ Vc_gl
    Vm = -(M_NUC .+ Sr_gl) .+ Vr_gl .+ Vc_gl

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

        F = eigen(Symmetric(H_full))
        pos_idx = findall(e -> e > 0.0, F.values)
        for (node0, idx) in enumerate(pos_idx)
            c = F.vectors[:, idx]
            cu = c[1:N_ho]; cl = c[(N_ho+1):(2*N_ho)]
            push!(levels, DiracLevel(
                cidx, node0 - 1, ch.kappa, ch.j2, ch.j2 + 1, F.values[idx],
                ch.UG_gl * cu, ch.UF_gl * cl,
                ch.UG_num * cu, ch.UF_num * cl,
            ))
        end
    end
    sort!(levels, by = lv -> lv.energy)
    return levels
end

function solve_bcs_rhb(levels::Vector{DiracLevel}, target_N::Int, G_pair::Float64;
                       active_half_window::Float64=12.0)
    cum = 0
    fermi_idx = 1
    for (i, lv) in enumerate(levels)
        cum += lv.deg
        if cum >= target_N
            fermi_idx = i
            break
        end
    end
    e_fermi = levels[fermi_idx].energy

    occs = zeros(Float64, length(levels))
    if G_pair <= 0.0 || (cum == target_N && fermi_idx < length(levels) &&
       (levels[fermi_idx + 1].energy - levels[fermi_idx].energy > 4.0))
        rem = Float64(target_N)
        for i in 1:length(levels)
            take = min(rem, Float64(levels[i].deg))
            occs[i] = take / levels[i].deg
            rem -= take
            rem <= 0.0 && break
        end
        return occs, 0.0, e_fermi, 0.0
    end

    active = findall(i -> abs(levels[i].energy - e_fermi) <= active_half_window, 1:length(levels))
    core_idx = findall(i -> levels[i].energy < e_fermi - active_half_window, 1:length(levels))
    N_core = sum(levels[i].deg for i in core_idx; init=0)
    for i in core_idx
        occs[i] = 1.0
    end
    N_val = Float64(target_N - N_core)

    function n_of(lam::Float64, delta::Float64)
        s = 0.0
        for i in active
            d = levels[i].energy - lam
            E_qp = sqrt(d * d + delta * delta)
            s += levels[i].deg * 0.5 * (1.0 - d / E_qp)
        end
        return s
    end

    function find_lambda(delta::Float64)
        lo = levels[first(active)].energy - 15.0
        hi = levels[last(active)].energy + 15.0
        for _ in 1:80
            mid = 0.5 * (lo + hi)
            if n_of(mid, delta) < N_val
                lo = mid
            else
                hi = mid
            end
        end
        return 0.5 * (lo + hi)
    end

    delta = 1.5
    lam = find_lambda(delta)
    for _ in 1:80
        lam = find_lambda(delta)
        rhs = 0.0
        for i in active
            d = levels[i].energy - lam
            E_qp = sqrt(d * d + delta * delta)
            rhs += 0.5 * levels[i].deg / E_qp
        end
        delta_new = delta * (0.5 * G_pair * rhs)
        if abs(delta_new - delta) < 1e-12
            delta = delta_new
            break
        end
        delta = 0.5 * delta + 0.5 * max(delta_new, 0.0)
        if delta < 1e-6
            delta = 0.0
            break
        end
    end

    lam = find_lambda(max(delta, 1e-8))
    E_pair = 0.0
    for i in active
        d = levels[i].energy - lam
        E_qp = sqrt(d * d + delta * delta)
        v2 = 0.5 * (1.0 - d / E_qp)
        occs[i] = v2
        E_pair += 0.5 * levels[i].deg * delta * (0.5 * delta / E_qp)
    end
    return occs, delta, lam, E_pair
end

function verify_numerov_fields(nsol::NumerovRadialSolver)
    rho1 = [r <= 12.0 ? 4.0 * pi * r * r : 0.0 for r in nsol.rq]
    q_s = @. -(G_SIGMA_SQ * HBC) * rho1 / (4.0 * pi * nsol.rq)
    phi_s = solve_numerov_yukawa(nsol, nsol.F_s, q_s; u_right=0.0)
    exact_s = -(G_SIGMA_SQ * HBC^3) / (M_SIGMA^2)
    idx_int = findfirst(>=(3.0), nsol.rq)
    yukawa_err = abs(phi_s[idx_int] - exact_s) / abs(exact_s)
    @assert yukawa_err < 1e-8 "yukawa_err=$yukawa_err"

    Z0 = 20.0
    C0 = Z0 * ALPHA_EM * HBC
    q_c = [0.5 * r * exp(-r) * C0 for r in nsol.rq]
    rmax_edge = nsol.rq[end] + nsol.h
    u_edge = C0 * (1.0 - (1.0 + 0.5 * rmax_edge) * exp(-rmax_edge))
    vc = solve_numerov_yukawa(nsol, nsol.F_c, q_c; u_right=u_edge)
    vc_exact = [C0 * (1.0 - (1.0 + 0.5 * r) * exp(-r)) / r for r in nsol.rq]
    coul_err = maximum(abs.(vc .- vc_exact)) / maximum(abs.(vc_exact))
    @assert coul_err < 1e-7 "coul_err=$coul_err"
    return yukawa_err, coul_err
end

function solve_nucleus_scf(name::String, Z::Int, N_neut::Int;
                           N_ho::Int=12, N_gl::Int=180, M_num::Int=1120, h::Float64=0.025,
                           G_pair_factor::Float64=20.0, alpha::Float64=0.35, maxiter::Int=120)
    A = Z + N_neut
    R_max = M_num * h
    xg, wg = gauss_legendre_unit(N_gl)
    rq_gl = 0.5 * R_max .* (xg .+ 1.0)
    wq_gl = 0.5 * R_max .* wg

    nsol = build_numerov_solver(M_num, h)
    yukawa_err, coul_err = verify_numerov_fields(nsol)
    rq_num = nsol.rq

    channels = build_channels(A, rq_gl, wq_gl, rq_num; N_ho=N_ho)

    R_ws = 1.24 * A^(1.0 / 3.0)
    Sr_num = -405.0 ./ (1.0 .+ exp.((rq_num .- R_ws) ./ 0.65))
    Vr_num = +340.0 ./ (1.0 .+ exp.((rq_num .- R_ws) ./ 0.65))
    Vc_num = zeros(Float64, M_num)

    levels_p = DiracLevel[]
    levels_n = DiracLevel[]
    occs_p = Float64[]
    occs_n = Float64[]
    dp = 0.0; dn = 0.0; epair_p = 0.0; epair_n = 0.0

    ns_num = zeros(Float64, M_num); nv_num = zeros(Float64, M_num); np_num = zeros(Float64, M_num)
    ns_gl  = zeros(Float64, N_gl);  nv_gl  = zeros(Float64, N_gl);  np_gl  = zeros(Float64, N_gl)

    Gp = G_pair_factor / A
    Gn = G_pair_factor / A

    conv = Inf
    iters = 0
    for it in 1:maxiter
        iters = it
        Sr_gl = cubic_interp_uniform(Sr_num, h, rq_gl)
        Vr_gl = cubic_interp_uniform(Vr_num, h, rq_gl)
        Vc_gl = cubic_interp_uniform(Vc_num, h, rq_gl)

        levels_p = solve_species_levels(channels, Sr_gl, Vr_gl; Vc_gl=Vc_gl)
        levels_n = solve_species_levels(channels, Sr_gl, Vr_gl)

        occs_p, dp, _, epair_p = solve_bcs_rhb(levels_p, Z, Gp)
        occs_n, dn, _, epair_n = solve_bcs_rhb(levels_n, N_neut, Gn)

        fill!(ns_num, 0.0); fill!(nv_num, 0.0); fill!(np_num, 0.0)
        for (lv, v2) in zip(levels_p, occs_p)
            v2 <= 1e-14 && continue
            w = lv.deg * v2
            @. ns_num += w * (lv.G_num^2 - lv.F_num^2)
            @. nv_num += w * (lv.G_num^2 + lv.F_num^2)
            @. np_num += w * (lv.G_num^2 + lv.F_num^2)
        end
        for (lv, v2) in zip(levels_n, occs_n)
            v2 <= 1e-14 && continue
            w = lv.deg * v2
            @. ns_num += w * (lv.G_num^2 - lv.F_num^2)
            @. nv_num += w * (lv.G_num^2 + lv.F_num^2)
        end

        Sr_new, Vr_new, Vc_new = solve_meson_fields(nsol, ns_num, nv_num, np_num, Float64(Z))

        conv = max(maximum(abs.(Sr_new .- Sr_num)),
                   maximum(abs.(Vr_new .- Vr_num)),
                   maximum(abs.(Vc_new .- Vc_num)))
        Sr_num .= (1.0 - alpha) .* Sr_num .+ alpha .* Sr_new
        Vr_num .= (1.0 - alpha) .* Vr_num .+ alpha .* Vr_new
        Vc_num .= (1.0 - alpha) .* Vc_num .+ alpha .* Vc_new

        conv < 1e-8 && break
    end

    fill!(ns_gl, 0.0); fill!(nv_gl, 0.0); fill!(np_gl, 0.0)
    for (lv, v2) in zip(levels_p, occs_p)
        v2 <= 1e-14 && continue
        w = lv.deg * v2
        @. ns_gl += w * (lv.G_gl^2 - lv.F_gl^2)
        @. nv_gl += w * (lv.G_gl^2 + lv.F_gl^2)
        @. np_gl += w * (lv.G_gl^2 + lv.F_gl^2)
    end
    for (lv, v2) in zip(levels_n, occs_n)
        v2 <= 1e-14 && continue
        w = lv.deg * v2
        @. ns_gl += w * (lv.G_gl^2 - lv.F_gl^2)
        @. nv_gl += w * (lv.G_gl^2 + lv.F_gl^2)
    end

    Sr_gl = cubic_interp_uniform(Sr_num, h, rq_gl)
    Vr_gl = cubic_interp_uniform(Vr_num, h, rq_gl)
    Vc_gl = cubic_interp_uniform(Vc_num, h, rq_gl)

    A_int = dot(wq_gl, nv_gl)
    As_int = dot(wq_gl, ns_gl)
    Z_int = dot(wq_gl, np_gl)
    r2_m = dot(wq_gl, (rq_gl .^ 2) .* nv_gl) / A_int
    r2_p = dot(wq_gl, (rq_gl .^ 2) .* np_gl) / Z_int
    r_rms_m = sqrt(r2_m)
    r_rms_c = sqrt(r2_p + 0.64)

    e_sp_p = sum(lv.deg * v2 * (lv.energy - M_NUC) for (lv, v2) in zip(levels_p, occs_p))
    e_sp_n = sum(lv.deg * v2 * (lv.energy - M_NUC) for (lv, v2) in zip(levels_n, occs_n))
    e_field = 0.5 * dot(wq_gl, Sr_gl .* ns_gl .+ Vr_gl .* nv_gl .+ Vc_gl .* np_gl)
    e_cm = 0.75 * 41.0 * A^(-1.0 / 3.0)
    E_tot = (e_sp_p + e_sp_n) - e_field - (epair_p + epair_n) - e_cm

    function find_lv(lvs, kappa, node0)
        idx = findfirst(lv -> lv.kappa == kappa && lv.n_node == node0, lvs)
        return idx === nothing ? NaN : lvs[idx].energy - M_NUC
    end

    return (
        name=name, Z=Z, N=N_neut, A=A,
        iters=iters, conv=conv, yukawa_err=yukawa_err, coul_err=coul_err,
        E_tot=E_tot, E_A=E_tot / A,
        r_rms_m=r_rms_m, r_rms_c=r_rms_c,
        S0=Sr_num[1], V0=Vr_num[1], Mstar_over_M=(M_NUC + Sr_num[1]) / M_NUC,
        A_err=abs(A_int - A), Z_err=abs(Z_int - Z),
        krein_ratio=As_int / A_int,
        dp=dp, dn=dn,
        so_0p=find_lv(levels_n, 1, 0) - find_lv(levels_n, -2, 0),
        so_0d=find_lv(levels_n, 2, 0) - find_lv(levels_n, -3, 0),
        so_0f=find_lv(levels_n, 3, 0) - find_lv(levels_n, -4, 0),
    )
end

function main()
    println("============================================================================")
    println("Self-Consistent 4-Component Dirac-Walecka (Sigma-Omega + Coulomb + RHB) SCF")
    println("============================================================================")

    for (name, Z, N_neut) in (("16O", 8, 8), ("40Ca", 20, 20), ("64Ge", 32, 32))
        res = solve_nucleus_scf(name, Z, N_neut)
        @assert res.conv < 1e-8
        @assert res.A_err < 1e-10
        @assert res.Z_err < 1e-10
        @assert res.krein_ratio < 1.0

        @printf("\n[%s (Z=%d, N=%d, A=%d)] SCF iters=%d | dPot=%.2e MeV | Yukawa=%.2e | Coul=%.2e\n",
                res.name, res.Z, res.N, res.A, res.iters, res.conv, res.yukawa_err, res.coul_err)
        @printf("  E_tot = %9.3f MeV | E/A = %7.4f MeV | r_m = %.4f fm | r_c = %.4f fm\n",
                res.E_tot, res.E_A, res.r_rms_m, res.r_rms_c)
        @printf("  S(0) = %7.2f MeV | V(0) = +%6.2f MeV | M*(0)/M = %.4f | int(rho_s)/A = %.5f < 1\n",
                res.S0, res.V0, res.Mstar_over_M, res.krein_ratio)
        @printf("  Pairing gaps (MeV): Delta_p = %.4f, Delta_n = %.4f | Particle err (A, Z) = (%.2e, %.2e)\n",
                res.dp, res.dn, res.A_err, res.Z_err)
        @printf("  Neutron SO splittings (MeV): 0p=%.3f | 0d=%.3f | 0f=%.3f\n",
                res.so_0p, res.so_0d, res.so_0f)
    end
    println("\nALL_SELF_CONSISTENT_DIRAC_WALECKA_RHB_PASSED")
end

main()
