#!/usr/bin/env julia
"""
Track 2: N = Z Shape-Coexistence & Core-Breaking HFB + Z_16 x Z_16 Peirce PNP Sweep
for 68Se (Z=34, N=34) and 72Kr (Z=36, N=36) across:
  1. 56Ni core (Ge64_Ni56core_fpg92.snt, N_sp = 44, SO(88)/U(44))
  2. 40Ca core (Ge64_Ca40core_chiEFT.snt, N_sp = 60, SO(120)/U(60))

Isolated module implementation (does not collide in Main with ge64_hfb_grassmann.jl
or ge64_hfb_ca40_precond.jl, and does not modify runs/64Ge/ or any shared solver).
"""

module NZShapeCoexistence

using LinearAlgebra
using SparseArrays
using Printf
using Serialization
using Dates

include(joinpath(@__DIR__, "snt_mscheme.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

"""
    pack_R(rho, kappa) -> 2N x 2N real symmetric projector on SO(2N)/U(N)
"""
function pack_R(rho::Matrix{Float64}, kappa::Matrix{Float64})
    N = size(rho, 1)
    R = zeros(Float64, 2N, 2N)
    R[1:N, 1:N] .= rho
    R[1:N, (N+1):2N] .= kappa
    R[(N+1):2N, 1:N] .= -kappa
    R[(N+1):2N, (N+1):2N] .= Matrix{Float64}(I, N, N) .- rho
    return 0.5 .* (R .+ R')
end

"""
    build_Jx_matrix(data) -> N x N real symmetric J_x angular-momentum matrix
"""
function build_Jx_matrix(data)
    N = length(data.morbs)
    Jx = zeros(Float64, N, N)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.orbit != mq.orbit && continue
        if mp.m2 == mq.m2 + 2
            Jx[p, q] = 0.25 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mp.m2 * (mq.m2 + 2) + 0.0))
        end
    end
    # Exact formula matching ge64_hfb_grassmann.jl:
    fill!(Jx, 0.0)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.orbit != mq.orbit && continue
        if mp.m2 == mq.m2 + 2
            Jx[p, q] = 0.25 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
        elseif mp.m2 + 2 == mq.m2
            Jx[p, q] = 0.25 * sqrt(Float64(mp.j2 * (mp.j2 + 2) - mp.m2 * (mp.m2 + 2)))
        end
    end
    return 0.5 .* (Jx .+ Jx')
end

"""
    build_Q20_diag_matrix(data) -> N x N diagonal mass quadrupole operator (3z^2 - r^2)/b^2
in the harmonic-oscillator spherical basis:
  <n l j m | (3z^2 - r^2)/b^2 | n l j m> = -(2n + l + 3/2) * (3m^2 - j(j+1)) / (2j(j+1))
Convention-independent diagonal quadrupole diagnostic:
  Q20 > 0 => prolate (low-|m| favored); Q20 < 0 => oblate (high-|m| favored).
"""
function build_Q20_diag_matrix(data)
    N = length(data.morbs)
    q = zeros(Float64, N)
    for i in 1:N
        m = data.morbs[i]
        orb = data.orbits[m.orbit]
        r2_avg = 2.0 * orb.n + orb.l + 1.5
        j = 0.5 * m.j2
        mz = 0.5 * m.m2
        q[i] = -r2_avg * (3.0 * mz^2 - j * (j + 1.0)) / (2.0 * j * (j + 1.0))
    end
    return Diagonal(q)
end

"""
    eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n; ...)

Evaluates HFB energy, pairing energy, cranked Routhian E_hfb - omega <J_x>, and H_gen(R).
Uses transpose(rho) for Gamma matching peirce_projectors.jl and ge64_hfb_grassmann.jl.
"""
function eval_hfb(R::Matrix{Float64}, spe::Vector{Float64},
                  V_hf_mat::AbstractMatrix{Float64}, V_pair_mat::AbstractMatrix{Float64},
                  idx_p::Vector{Int}, idx_n::Vector{Int};
                  Np_target::Float64=4.0, Nn_target::Float64=4.0,
                  pen::Float64=20.0, mu_p::Float64=0.0, mu_n::Float64=0.0,
                  omega::Float64=0.0, Jx::Matrix{Float64}=zeros(Float64, length(spe), length(spe)))
    N = length(spe)
    rho = R[1:N, 1:N]
    kappa = R[1:N, (N+1):2N]

    rho_t_vec = vec(copy(transpose(rho)))
    kap_vec = vec(copy(kappa))
    Gamma = reshape(V_hf_mat * rho_t_vec, N, N)
    Gamma = 0.5 .* (Gamma .+ Gamma')

    Delta = 0.5 .* reshape(V_pair_mat * kap_vec, N, N)
    Delta = 0.5 .* (Delta .- transpose(Delta))

    E_sp = dot(spe, diag(rho))
    E_hf_int = 0.5 * dot(rho, Gamma)
    E_pair = 0.5 * dot(kappa, Delta)
    E_hfb = E_sp + E_hf_int + E_pair
    jx_exp = dot(Jx, rho)
    E_routh = E_hfb - omega * jx_exp

    Np = sum(rho[i, i] for i in idx_p)
    Nn = sum(rho[i, i] for i in idx_n)
    E_pen = -mu_p * (Np - Np_target) - mu_n * (Nn - Nn_target) +
            0.5 * pen * ((Np - Np_target)^2 + (Nn - Nn_target)^2)
    K_tot = E_routh + E_pen

    mu_eff = zeros(Float64, N)
    lam_p = mu_p - pen * (Np - Np_target)
    lam_n = mu_n - pen * (Nn - Nn_target)
    mu_eff[idx_p] .= lam_p
    mu_eff[idx_n] .= lam_n

    h = Diagonal(spe .- mu_eff) .+ Gamma .- omega .* Jx
    H_gen = zeros(Float64, 2N, 2N)
    H_gen[1:N, 1:N] .= h
    H_gen[1:N, (N+1):2N] .= Delta
    H_gen[(N+1):2N, 1:N] .= -Delta
    H_gen[(N+1):2N, (N+1):2N] .= -h
    H_gen = 0.5 .* (H_gen .+ H_gen')

    return (E_hfb=E_hfb, E_hf=E_sp + E_hf_int, E_pair=E_pair, E_routh=E_routh, jx_exp=jx_exp,
            K_tot=K_tot, Np=Np, Nn=Nn, H_gen=H_gen, Gamma=Gamma, Delta=Delta, rho=rho, kappa=kappa)
end

"""
Bisection normalization of pair occupation vector v2[pairs] onto [lo, hi]
so that 2 * sum(v2[pairs]) == target_occ to machine precision (avoiding clamp saturation traps).
"""
function normalize_pair_v2(v2_raw::Vector{Float64}, target_occ::Float64;
                           lo::Float64=0.01, hi::Float64=0.99)
    n_pairs = length(v2_raw)
    target_pairs = target_occ / 2.0
    @assert lo * n_pairs <= target_pairs <= hi * n_pairs "Target $target_occ outside [$lo, $hi] capacity $(2*n_pairs)"
    a_lo, a_hi = 1e-6, 1e6
    for _ in 1:80
        a_mid = sqrt(a_lo * a_hi)
        s = sum(clamp.(a_mid .* v2_raw, lo, hi))
        if s < target_pairs
            a_lo = a_mid
        else
            a_hi = a_mid
        end
    end
    a_opt = sqrt(a_lo * a_hi)
    return clamp.(a_opt .* v2_raw, lo, hi)
end

"""
Constructs a symmetry-breaking BCS initial Grassmannian projector R0 on SO(2N)/U(N)
with exact species particle numbers Np_target, Nn_target and controlled shape/parity seed.
`seed_mode` in (:default, :oblate, :prolate, :g92_seeded).
"""
function build_initial_R(data, V_hf_mat::AbstractMatrix{Float64},
                         Np_target::Float64, Nn_target::Float64;
                         seed_mode::Symbol=:default,
                         break_parity::Bool=false)
    N = length(data.morbs)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    fp_idx  = [m.idx for m in data.morbs if !(data.orbits[m.orbit].l == 4 && m.j2 == 9)]
    g92_idx = [m.idx for m in data.morbs if data.orbits[m.orbit].l == 4 && m.j2 == 9]

    Q20 = build_Q20_diag_matrix(data)
    q_diag = diag(Q20)

    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        m_rep = data.morbs[2k - 1]
        orb = data.orbits[m_rep.orbit]
        base = if orb.l == 3 && orb.j2 == 7        # 1f7/2 (40Ca core only)
            0.90
        elseif orb.l == 1 && orb.j2 == 3    # 1p3/2 / 2p3/2
            0.60
        elseif orb.l == 3 && orb.j2 == 5    # 0f5/2 / 1f5/2
            0.35
        elseif orb.l == 1 && orb.j2 == 1    # 1p1/2 / 2p1/2
            0.22
        else                                # 0g9/2
            seed_mode == :g92_seeded ? 0.30 : (seed_mode == :prolate ? 0.16 : 0.06)
        end

        qk = q_diag[2k - 1]
        if seed_mode == :oblate
            # Favor high-|m| (qk < 0)
            v2[k] = base * exp(-1.1 * qk)
        elseif seed_mode == :prolate
            # Favor low-|m| (qk > 0)
            v2[k] = base * exp(+1.1 * qk)
        elseif seed_mode == :g92_seeded
            v2[k] = base * exp(+0.4 * qk)
        else
            v2[k] = base
        end
    end

    p_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0]
    n_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0]
    v2[p_pairs] .= normalize_pair_v2(v2[p_pairs], Np_target; lo=0.01, hi=0.99)
    v2[n_pairs] .= normalize_pair_v2(v2[n_pairs], Nn_target; lo=0.01, hi=0.99)

    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k])
        uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]
        rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk
        kappa0[j, i] = -uk * vk
    end

    # Estimate initial chemical potentials from Hartree-Fock spectrum of rho0
    Gamma0 = reshape(V_hf_mat * vec(copy(transpose(rho0))), N, N)
    Gamma0 = 0.5 .* (Gamma0 .+ Gamma0')
    h0 = Diagonal(data.spe) .+ Gamma0
    ep = sort(eigvals(Hermitian(h0[idx_p, idx_p])))
    en = sort(eigvals(Hermitian(h0[idx_n, idx_n])))
    zp = clamp(Int(round(Np_target)), 1, length(ep) - 1)
    zn = clamp(Int(round(Nn_target)), 1, length(en) - 1)
    mu_est = (0.5 * (ep[zp] + ep[zp + 1]), 0.5 * (en[zn] + en[zn + 1]))

    # Orthogonal symmetry-breaking perturbation
    A_seed = zeros(Float64, N, N)
    for p in idx_p, n_i in idx_n
        if data.morbs[p].m2 == -data.morbs[n_i].m2
            A_seed[p, n_i] = 0.03
            A_seed[n_i, p] = -0.03
        end
    end
    quad_amp = (seed_mode == :oblate) ? -0.06 : ((seed_mode == :prolate) ? 0.06 : 0.04)
    for p in 1:N, q in (p + 1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_seed[p, q] += quad_amp
            A_seed[q, p] -= quad_amp
        end
    end

    K_seed = zeros(Float64, N, N)
    for p in idx_p, n_i in idx_n
        if data.morbs[p].orbit == data.morbs[n_i].orbit - (length(data.orbits) ÷ 2) &&
           data.morbs[p].m2 == -data.morbs[n_i].m2
            K_seed[p, n_i] = 0.025 * sign(data.morbs[p].m2)
            K_seed[n_i, p] = -K_seed[p, n_i]
        end
    end

    if break_parity && !isempty(g92_idx)
        for p in fp_idx, g in g92_idx
            dm = abs(data.morbs[p].m2 - data.morbs[g].m2)
            if dm <= 6 && data.morbs[p].tz == data.morbs[g].tz
                s_val = 0.14 * ((data.morbs[p].orbit % 2 == 1) ? 1.0 : -1.0) / (1.0 + 0.5 * dm)
                A_seed[p, g] += s_val
                A_seed[g, p] -= s_val
            end
            if dm <= 2
                k_val = 0.06 * sign(data.morbs[g].m2)
                K_seed[p, g] += k_val
                K_seed[g, p] -= k_val
            end
        end
    end

    G0 = [A_seed K_seed; K_seed A_seed]
    I2N = Matrix{Float64}(I, 2N, 2N)
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    R0 = U0 * pack_R(rho0, kappa0) * U0'
    R0 = 0.5 .* (R0 .+ R0')
    return R0, mu_est
end

"""
    solve_hfb_precond(snt_path; A_target, Np_target, Nn_target, ...)

Preconditioned Riemannian geodesic solver on SO(2N)/U(N) using quasiparticle-basis
energy-gap preconditioning and Cayley retraction + augmented Lagrangian particle-number control.
Returns the exact contract tuple:
  (R, rho, kappa, mu, E_hfb, E_hf, E_pair, E_routh, jx_exp, Delta, Np, Nn, gnorm, idem_err, ph_err)
"""
function prepare_hamiltonian(snt_path::String, A_target::Int)
    data = load_snt_mscheme(snt_path; A_target=A_target)
    N = length(data.morbs)
    Jx = build_Jx_matrix(data)
    PS = build_nuclear_peirce_system(data, Jx)
    Q20 = build_Q20_diag_matrix(data)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(data.V, N * N, N * N)
    V_hf_sp = sparse(V_hf_mat)
    V_pair_sp = sparse(V_pair_mat)
    return (data=data, N=N, Jx=Jx, PS=PS, Q20=Q20,
            V_hf_mat=V_hf_mat, V_pair_mat=V_pair_mat,
            V_hf_sp=V_hf_sp, V_pair_sp=V_pair_sp)
end

"""
    solve_hfb_precond(snt_path; A_target, Np_target, Nn_target, ...)

Preconditioned Riemannian geodesic solver on SO(2N)/U(N) using quasiparticle-basis
energy-gap preconditioning and Cayley retraction + augmented Lagrangian particle-number control.
Returns the exact contract tuple:
  (R, rho, kappa, mu, E_hfb, E_hf, E_pair, E_routh, jx_exp, Delta, Np, Nn, gnorm, idem_err, ph_err)
"""
function solve_hfb_precond(snt_path::String;
                           A_target::Int,
                           Np_target::Float64,
                           Nn_target::Float64,
                           max_iter::Int=5000,
                           tol::Float64=1e-7,
                           omega::Float64=0.0,
                           break_parity::Bool=false,
                           seed_mode::Symbol=:default,
                           init_R::Union{Nothing, Matrix{Float64}}=nothing,
                           mu_init::Union{Nothing, Tuple{Float64, Float64}}=nothing,
                           use_precond::Bool=true,
                           precomp=nothing,
                           verbose::Bool=false)
    ham = precomp === nothing ? prepare_hamiltonian(snt_path, A_target) : precomp
    data = ham.data
    N = ham.N
    spe = data.spe
    Jx = ham.Jx
    V_hf_sp = ham.V_hf_sp
    V_pair_sp = ham.V_pair_sp

    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]

    R0, mu_est = build_initial_R(data, V_hf_sp, Np_target, Nn_target;
                                 seed_mode=seed_mode, break_parity=break_parity)
    R = init_R === nothing ? R0 : copy(init_R)
    mu_p, mu_n = mu_init === nothing ? mu_est : mu_init

    I2N = Matrix{Float64}(I, 2N, 2N)
    SigX = [zeros(N, N) Matrix{Float64}(I, N, N); Matrix{Float64}(I, N, N) zeros(N, N)]

    pen = 20.0
    eta = use_precond ? 0.35 : 0.08
    st = eval_hfb(R, spe, V_hf_sp, V_pair_sp, idx_p, idx_n;
                  Np_target=Np_target, Nn_target=Nn_target,
                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)

    gnorm = Inf
    t_start = time()
    g_prev = nothing
    d_prev = nothing
    gz_prev = 0.0
    stall_cnt = 0
    for it in 1:max_iter
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        G = 0.5 .* (G .+ SigX * G * SigX)
        gnorm = norm(G)
        err_N = max(abs(st.Np - Np_target), abs(st.Nn - Nn_target))

        if gnorm < tol && err_N < 1e-6
            if verbose
                @printf("  Converged SO(%d)/U(%d) at iter %d (%.2f s): ||[H_gen, R]||_F = %.3e, err_N = %.2e\n",
                        2N, N, it, time() - t_start, gnorm, err_N)
            end
            break
        end

        # Quasiparticle-basis diagonal energy preconditioner (preserves so(2N) & ph symmetry)
        Z = if use_precond
            F = eigen(Hermitian(st.H_gen))
            G_eig = F.vectors' * G * F.vectors
            vals = F.values
            Z_eig = similar(G_eig)
            @inbounds for j in 1:2N, i in 1:2N
                denom = max(1.0, abs(vals[i] - vals[j]))
                Z_eig[i, j] = G_eig[i, j] / denom
            end
            Z_raw = F.vectors * Z_eig * F.vectors'
            Z_raw = 0.5 .* (Z_raw .- Z_raw')
            0.5 .* (Z_raw .+ SigX * Z_raw * SigX)
        else
            G
        end

        gz = dot(G, Z)
        if d_prev === nothing || it % 40 == 0
            D = Z
        else
            # Horizontal projection onto Grassmannian tangent space at R
            d_tr = R * d_prev .+ d_prev * R .- 2.0 .* (R * d_prev * R)
            d_tr = 0.5 .* (d_tr .- d_tr')
            d_tr = 0.5 .* (d_tr .+ SigX * d_tr * SigX)
            beta = max(0.0, dot(G .- g_prev, Z) / max(gz_prev, 1e-30))
            D = Z .+ beta .* d_tr
            if dot(G, D) <= 0.1 * gz
                D = Z
            end
        end
        g_prev = G
        d_prev = D
        gz_prev = gz

        accepted = false
        step = eta
        for _ in 1:18
            A = (0.5 * step) .* D
            U = (I2N .+ A) \ (I2N .- A)
            R_try = U * R * U'
            R_try = 0.5 .* (R_try .+ R_try')
            st_try = eval_hfb(R_try, spe, V_hf_sp, V_pair_sp, idx_p, idx_n;
                              Np_target=Np_target, Nn_target=Nn_target,
                              pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try
                st = st_try
                eta = min(1.0, step * 1.25)
                accepted = true
                stall_cnt = 0
                break
            end
            step *= 0.5
        end
        if !accepted
            d_prev = nothing
            eta = 0.15
            # Fallback steepest raw gradient step
            step_fb = 0.08
            fb_ok = false
            for _ in 1:14
                A = (0.5 * step_fb) .* G
                U = (I2N .+ A) \ (I2N .- A)
                R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
                st_try = eval_hfb(R_try, spe, V_hf_sp, V_pair_sp, idx_p, idx_n;
                                  Np_target=Np_target, Nn_target=Nn_target,
                                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
                if st_try.K_tot <= st.K_tot + 1e-12
                    R = R_try
                    st = st_try
                    fb_ok = true
                    stall_cnt = 0
                    break
                end
                step_fb *= 0.5
            end
            if !fb_ok
                stall_cnt += 1
                if stall_cnt >= 6 && err_N < 1e-6 && gnorm < 1e-3
                    break
                end
            end
        end

        if it % 12 == 0 || (gnorm < 1e-4 && err_N > 1e-6 && it % 4 == 0)
            mu_p -= pen * (st.Np - Np_target)
            mu_n -= pen * (st.Nn - Nn_target)
            if it > 500 && err_N > 1e-5 && pen < 160.0
                pen = min(160.0, pen * 1.25)
            end
            d_prev = nothing
            st = eval_hfb(R, spe, V_hf_sp, V_pair_sp, idx_p, idx_n;
                          Np_target=Np_target, Nn_target=Nn_target,
                          pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
        end
    end

    idem_err = norm(R * R .- R)
    ph_err = norm(SigX * R * SigX .- (I2N .- R))

    return (R=R, rho=st.rho, kappa=st.kappa, mu=(mu_p, mu_n),
            E_hfb=st.E_hfb, E_hf=st.E_hf, E_pair=st.E_pair, E_routh=st.E_routh,
            jx_exp=st.jx_exp, Delta=st.Delta, Np=st.Np, Nn=st.Nn,
            gnorm=gnorm, idem_err=idem_err, ph_err=ph_err)
end

"""
Computes all observables, asserts particle-number targets before PNP, runs Z_16 x Z_16 Peirce PNP
and Peirce block norms, and returns a rich NamedTuple record.
"""
function analyze_configuration(res, data, PS::NuclearPeirceSystem,
                               Jx::Matrix{Float64}, Q20::Diagonal{Float64},
                               V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                               Np_target::Float64, Nn_target::Float64)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    f72_p = [m.idx for m in data.morbs if m.tz < 0 && data.orbits[m.orbit].l == 3 && m.j2 == 7]
    f72_n = [m.idx for m in data.morbs if m.tz > 0 && data.orbits[m.orbit].l == 3 && m.j2 == 7]
    g92_p = [m.idx for m in data.morbs if m.tz < 0 && data.orbits[m.orbit].l == 4 && m.j2 == 9]
    g92_n = [m.idx for m in data.morbs if m.tz > 0 && data.orbits[m.orbit].l == 4 && m.j2 == 9]
    g92_all = vcat(g92_p, g92_n)
    fp_all = [m.idx for m in data.morbs if !(data.orbits[m.orbit].l == 4 && m.j2 == 9)]

    tr_rho_p = tr(res.rho[idx_p, idx_p])
    tr_rho_n = tr(res.rho[idx_n, idx_n])
    @assert abs(tr_rho_p - Np_target) < 1e-6 && abs(tr_rho_n - Nn_target) < 1e-6 "Particle-number mismatch before PNP: tr(rho_p)=$tr_rho_p vs $Np_target, tr(rho_n)=$tr_rho_n vs $Nn_target"

    pnp = peirce_pnp_energy(res.R, data.spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                            Z_target=Int(round(Np_target)), N_target=Int(round(Nn_target)),
                            M_p=16, M_n=16)
    bn = peirce_block_norms(res.rho, PS)

    has_f72 = !isempty(f72_p)
    n_f72_p = has_f72 ? sum(res.rho[i, i] for i in f72_p) : 0.0
    n_f72_n = has_f72 ? sum(res.rho[i, i] for i in f72_n) : 0.0
    h_p = has_f72 ? (8.0 - n_f72_p) : 0.0
    h_n = has_f72 ? (8.0 - n_f72_n) : 0.0
    h_tot = h_p + h_n

    n_g92_p = isempty(g92_p) ? 0.0 : sum(res.rho[i, i] for i in g92_p)
    n_g92_n = isempty(g92_n) ? 0.0 : sum(res.rho[i, i] for i in g92_n)
    n_g92 = n_g92_p + n_g92_n
    jx_g92 = isempty(g92_all) ? 0.0 : dot(Jx[g92_all, g92_all], res.rho[g92_all, g92_all])

    q20_diag = sum(Q20.diag[i] * res.rho[i, i] for i in 1:length(data.morbs))
    q20_p = sum(Q20.diag[i] * res.rho[i, i] for i in idx_p)
    q20_n = sum(Q20.diag[i] * res.rho[i, i] for i in idx_n)

    delta_tot = norm(res.Delta)
    delta_pp  = norm(res.Delta[idx_p, idx_p])
    delta_nn  = norm(res.Delta[idx_n, idx_n])
    delta_pn  = norm(res.Delta[idx_p, idx_n])

    rho_par_mix = norm(res.rho[fp_all, g92_all])
    kap_par_mix = norm(res.kappa[fp_all, g92_all])

    return (E_hfb=res.E_hfb, E_hf=res.E_hf, E_pair=res.E_pair, E_routh=res.E_routh,
            E_pnp=pnp.E_pnp, E_corr_pnp=pnp.E_corr_pnp,
            Np=tr_rho_p, Nn=tr_rho_n, var_Np=pnp.var_Np, var_Nn=pnp.var_Nn,
            jx_exp=res.jx_exp, jx_g92=jx_g92,
            q20_diag=q20_diag, q20_p=q20_p, q20_n=q20_n,
            delta_tot=delta_tot, delta_pp=delta_pp, delta_nn=delta_nn, delta_pn=delta_pn,
            has_f72=has_f72, n_f72_p=n_f72_p, n_f72_n=n_f72_n, h_p=h_p, h_n=h_n, h_tot=h_tot,
            n_g92_p=n_g92_p, n_g92_n=n_g92_n, n_g92=n_g92,
            bn=bn, rho_par_mix=rho_par_mix, kap_par_mix=kap_par_mix,
            gnorm=res.gnorm, idem_err=res.idem_err, ph_err=res.ph_err, mu=res.mu)
end

function run_sanity_check_64Ge()
    println("=== Internal Sanity Check: 64Ge (40Ca core, SO(120)/U(60)) ===")
    flush(stdout)
    ca40_snt = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")
    ham = prepare_hamiltonian(ca40_snt, 64)
    res = solve_hfb_precond(ca40_snt; A_target=64, Np_target=12.0, Nn_target=12.0,
                            break_parity=false, seed_mode=:default, precomp=ham, verbose=true)
    obs = analyze_configuration(res, ham.data, ham.PS, ham.Jx, ham.Q20,
                                ham.V_hf_mat, ham.V_pair_mat, 12.0, 12.0)
    @printf("  64Ge (40Ca) E_HFB=%.5f MeV, E_PNP=%.5f MeV, h_p=%.4f, h_n=%.4f, h_tot=%.4f\n",
            obs.E_hfb, obs.E_pnp, obs.h_p, obs.h_n, obs.h_tot)
    @assert abs(obs.E_hfb - (-427.97447)) < 0.05 "64Ge 40Ca energy unexpected: $(obs.E_hfb)"
    println("  [OK] Matches ge64_hfb_ca40_precond.jl reference.")
    flush(stdout)
end

function run_nucleus_core_sweep(nuc::String, Z_tot::Int, N_tot::Int, A_tot::Int,
                                core_label::String, snt_path::String,
                                Np_val::Float64, Nn_val::Float64;
                                omegas::Vector{Float64}=[0.0, 0.20, 0.40, 0.60, 0.80])
    out_dir = joinpath(@__DIR__, "runs", nuc)
    mkpath(out_dir)

    ham = prepare_hamiltonian(snt_path, A_tot)
    data = ham.data
    N = ham.N
    Jx = ham.Jx
    PS = ham.PS
    Q20 = ham.Q20
    V_hf_mat = ham.V_hf_mat
    V_pair_mat = ham.V_pair_mat

    println("\n=================================================================================")
    @printf("  %s (Z=%d, N=%d, A=%d) | Core: %s (%s, N_sp=%d, SO(%d)/U(%d), val=%.0fp+%.0fn)\n",
            nuc, Z_tot, N_tot, A_tot, core_label, basename(snt_path), N, 2N, N, Np_val, Nn_val)
    println("=================================================================================")
    flush(stdout)

    # 1. Static shape-coexistence & parity-breaking probes at omega = 0.0
    probes = [
        ("default_pcons",     :default,    false),
        ("default_pbreak",    :default,    true),
        ("oblate_pcons",      :oblate,     false),
        ("oblate_pbreak",     :oblate,     true),
        ("prolate_pcons",     :prolate,    false),
        ("prolate_pbreak",    :prolate,    true),
        ("g92_seeded_pcons",  :g92_seeded, false),
        ("g92_seeded_pbreak", :g92_seeded, true),
    ]

    static_rows = []
    for (tag, smode, bp) in probes
        res = solve_hfb_precond(snt_path; A_target=A_tot, Np_target=Np_val, Nn_target=Nn_val,
                                omega=0.0, break_parity=bp, seed_mode=smode,
                                max_iter=3500, tol=1e-7, use_precond=true, precomp=ham, verbose=false)
        obs = analyze_configuration(res, data, PS, Jx, Q20, V_hf_mat, V_pair_mat, Np_val, Nn_val)

        jls_path = joinpath(out_dir, "$(nuc)_$(core_label)_$(tag)_w0.00.jls")
        serialize(jls_path, Dict(
            :nucleus => nuc, :core => core_label, :tag => tag, :omega => 0.0,
            :R => res.R, :rho => res.rho, :kappa => res.kappa, :Delta => res.Delta,
            :mu => res.mu, :E_hfb => obs.E_hfb, :E_pnp => obs.E_pnp,
            :h_p => obs.h_p, :h_n => obs.h_n, :n_g92 => obs.n_g92, :q20_diag => obs.q20_diag,
            :bn => obs.bn
        ))

        shape_lbl = abs(obs.q20_diag) < 0.05 ? "spherical" : (obs.q20_diag > 0 ? "prolate" : "oblate")
        @printf("  %-18s [%9s] E_HFB=%10.5f  E_PNP=%10.5f  ||Δ||=%.4f  Q20=%+6.3f  h_tot=%.4f  <g9/2>=%.4f  ||[H,R]||=%.2e\n",
                tag, shape_lbl, obs.E_hfb, obs.E_pnp, obs.delta_tot, obs.q20_diag, obs.h_tot, obs.n_g92, obs.gnorm)
        flush(stdout)
        push!(static_rows, (tag=tag, seed_mode=string(smode), break_parity=bp, shape=shape_lbl,
                            omega=0.0, obs=obs, res=res, jls_path=jls_path))
    end

    # Identify global minimum (tie-break: prefer parity-conserving) and genuine competing minimum
    best_idx = argmin([r.obs.E_hfb + (r.break_parity ? 1e-9 : 0.0) for r in static_rows])
    best_row = static_rows[best_idx]

    competing_row = nothing
    for r in static_rows
        is_distinct = abs(r.obs.E_hfb - best_row.obs.E_hfb) > 1e-2 ||
                      abs(r.obs.n_g92 - best_row.obs.n_g92) > 0.2 ||
                      abs(r.obs.h_tot - best_row.obs.h_tot) > 0.2
        if is_distinct
            if competing_row === nothing || r.obs.E_hfb < competing_row.obs.E_hfb
                competing_row = r
            end
        end
    end

    # 2. Cranking sweep on the lowest-energy static branch (and competing branch if genuinely distinct)
    crank_branches = [("yrast_$(best_row.tag)", best_row)]
    if competing_row !== nothing
        push!(crank_branches, ("coexist_$(competing_row.tag)", competing_row))
    end

    crank_rows = []
    I2N_c = Matrix{Float64}(I, 2N, 2N)
    Jx_nambu = [Jx zeros(N, N); zeros(N, N) -Jx]
    for (bname, anchor) in crank_branches
        println("  --- Cranking sweep ($bname) ---")
        flush(stdout)
        prev_R = anchor.res.R
        prev_mu = anchor.res.mu
        prev_jx = anchor.obs.jx_exp
        is_yrast = startswith(bname, "yrast_")
        for w in omegas
            res = if w == 0.0
                anchor.res
            else
                # Adiabatic continuation from prev_R (with gentle Jx-symmetry kick if prev_jx ~ 0)
                seed_R = if abs(prev_jx) < 1e-3
                    G_kick = 0.03 .* (Jx_nambu * prev_R .- prev_R * Jx_nambu)
                    G_kick = 0.5 .* (G_kick .- G_kick')
                    Uk = (I2N_c .+ 0.5 .* G_kick) \ (I2N_c .- 0.5 .* G_kick)
                    0.5 .* (Uk * prev_R * Uk' .+ (Uk * prev_R * Uk')')
                else
                    prev_R
                end
                r_adiab = solve_hfb_precond(snt_path; A_target=A_tot, Np_target=Np_val, Nn_target=Nn_val,
                                            omega=w, break_parity=anchor.break_parity,
                                            seed_mode=Symbol(anchor.seed_mode),
                                            init_R=seed_R, mu_init=prev_mu,
                                            max_iter=2500, tol=1e-7, use_precond=true, precomp=ham, verbose=false)
                ok_a = max(abs(r_adiab.Np - Np_val), abs(r_adiab.Nn - Nn_val)) < 1e-6
                if is_yrast && w >= 0.60
                    r_fresh = solve_hfb_precond(snt_path; A_target=A_tot, Np_target=Np_val, Nn_target=Nn_val,
                                                omega=w, break_parity=anchor.break_parity,
                                                seed_mode=Symbol(anchor.seed_mode),
                                                init_R=nothing, mu_init=prev_mu,
                                                max_iter=2500, tol=1e-7, use_precond=true, precomp=ham, verbose=false)
                    ok_f = max(abs(r_fresh.Np - Np_val), abs(r_fresh.Nn - Nn_val)) < 1e-6
                    if ok_a && ok_f
                        r_adiab.E_routh <= r_fresh.E_routh ? r_adiab : r_fresh
                    elseif ok_a
                        r_adiab
                    else
                        r_fresh
                    end
                elseif ok_a
                    r_adiab
                else
                    solve_hfb_precond(snt_path; A_target=A_tot, Np_target=Np_val, Nn_target=Nn_val,
                                      omega=w, break_parity=anchor.break_parity,
                                      seed_mode=Symbol(anchor.seed_mode),
                                      init_R=nothing, mu_init=prev_mu,
                                      max_iter=2500, tol=1e-7, use_precond=true, precomp=ham, verbose=false)
                end
            end
            prev_R = res.R
            prev_mu = res.mu
            prev_jx = res.jx_exp
            obs = analyze_configuration(res, data, PS, Jx, Q20, V_hf_mat, V_pair_mat, Np_val, Nn_val)

            jls_path = joinpath(out_dir, "$(nuc)_$(core_label)_$(bname)_w$(@sprintf("%.2f", w)).jls")
            serialize(jls_path, Dict(
                :nucleus => nuc, :core => core_label, :branch => bname, :omega => w,
                :R => res.R, :rho => res.rho, :kappa => res.kappa, :Delta => res.Delta,
                :mu => res.mu, :E_hfb => obs.E_hfb, :E_routh => obs.E_routh, :E_pnp => obs.E_pnp,
                :jx_exp => obs.jx_exp, :h_p => obs.h_p, :h_n => obs.h_n, :n_g92 => obs.n_g92,
                :q20_diag => obs.q20_diag, :bn => obs.bn
            ))

            @printf("    ω=%.2f  E_Routh=%10.5f  E_HFB=%10.5f  E_PNP=%10.5f  <Jx>=%6.3f  ||Δ||=%.4f  h_tot=%.4f  <g9/2>=%.4f\n",
                    w, obs.E_routh, obs.E_hfb, obs.E_pnp, obs.jx_exp, obs.delta_tot, obs.h_tot, obs.n_g92)
            flush(stdout)
            push!(crank_rows, (branch=bname, omega=w, break_parity=anchor.break_parity,
                               obs=obs, jls_path=jls_path))
        end
    end

    return (nuc=nuc, Z=Z_tot, N=N_tot, A=A_tot, core=core_label, snt=basename(snt_path),
            N_sp=N, Np_val=Np_val, Nn_val=Nn_val, static_rows=static_rows, crank_rows=crank_rows)
end

function write_nucleus_reports(nuc::String, res_ni, res_ca)
    out_dir = joinpath(@__DIR__, "runs", nuc)
    mkpath(out_dir)

    # 1. Write machine-readable CSV across all static + cranked configurations
    csv_path = joinpath(out_dir, "$(nuc)_shape_coexistence_all.csv")
    open(csv_path, "w") do io
        println(io, "nucleus,core,N_sp,Np_val,Nn_val,category,label,break_parity,omega,E_hfb,E_routh,E_pnp,E_corr_pnp,delta_tot,delta_pp,delta_nn,delta_pn,h_p,h_n,h_tot,n_f72_p,n_f72_n,n_g92,q20_diag,jx_exp,jx_g92,f72_f72,fp_fp,g92_g92,f72_fp,f72_g92,fp_g92,sig_pp,sig_mm,sig_pm,rho_par_mix,kap_par_mix,gnorm,idem_err,ph_err")
        for cr in (res_ni, res_ca)
            for r in cr.static_rows
                o = r.obs; b = o.bn
                @printf(io, "%s,%s,%d,%.1f,%.1f,static,%s,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6e,%.6e,%.3e,%.3e,%.3e\n",
                        cr.nuc, cr.core, cr.N_sp, cr.Np_val, cr.Nn_val,
                        r.tag, string(r.break_parity), r.omega,
                        o.E_hfb, o.E_routh, o.E_pnp, o.E_corr_pnp,
                        o.delta_tot, o.delta_pp, o.delta_nn, o.delta_pn,
                        o.h_p, o.h_n, o.h_tot, o.n_f72_p, o.n_f72_n, o.n_g92,
                        o.q20_diag, o.jx_exp, o.jx_g92,
                        b.f72_f72, b.fp_fp, b.g92_g92, b.f72_fp, b.f72_g92, b.fp_g92,
                        b.sig_pp, b.sig_mm, b.sig_pm, o.rho_par_mix, o.kap_par_mix,
                        o.gnorm, o.idem_err, o.ph_err)
            end
            for r in cr.crank_rows
                o = r.obs; b = o.bn
                @printf(io, "%s,%s,%d,%.1f,%.1f,cranking,%s,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6e,%.6e,%.3e,%.3e,%.3e\n",
                        cr.nuc, cr.core, cr.N_sp, cr.Np_val, cr.Nn_val,
                        r.branch, string(r.break_parity), r.omega,
                        o.E_hfb, o.E_routh, o.E_pnp, o.E_corr_pnp,
                        o.delta_tot, o.delta_pp, o.delta_nn, o.delta_pn,
                        o.h_p, o.h_n, o.h_tot, o.n_f72_p, o.n_f72_n, o.n_g92,
                        o.q20_diag, o.jx_exp, o.jx_g92,
                        b.f72_f72, b.fp_fp, b.g92_g92, b.f72_fp, b.f72_g92, b.fp_g92,
                        b.sig_pp, b.sig_mm, b.sig_pm, o.rho_par_mix, o.kap_par_mix,
                        o.gnorm, o.idem_err, o.ph_err)
            end
        end
    end

    # 2. Write Markdown summary report
    md_path = joinpath(out_dir, "shape_coexistence_summary.md")
    open(md_path, "w") do io
        println(io, "# $nuc Shape-Coexistence, Cranking & Core-Breaking HFB + Peirce PNP Summary")
        println(io, "- Timestamp: $(Dates.now())")
        println(io, "- Nuclide: Z = $(res_ni.Z), N = $(res_ni.N), A = $(res_ni.A)")
        println(io, "- 56Ni Core (`Ge64_Ni56core_fpg92.snt`, N=44, `SO(88)/U(44)`): valence `$(Int(res_ni.Np_val))p + $(Int(res_ni.Nn_val))n` (`1f7/2` frozen => `h_p = h_n = 0.0000`)")
        println(io, "- 40Ca Core (`Ge64_Ca40core_chiEFT.snt`, N=60, `SO(120)/U(60)`): valence `$(Int(res_ca.Np_val))p + $(Int(res_ca.Nn_val))n` (`1f7/2` active)")
        println(io, "- Particle-number projection: `Z_16 x Z_16` discrete Fourier Peirce PNP (`M_p=16, M_n=16`)\n")

        for cr in (res_ni, res_ca)
            println(io, "## $(cr.core) Core (`$(cr.snt)`, `SO($(2*cr.N_sp))/U($(cr.N_sp))`, valence `$(Int(cr.Np_val))p + $(Int(cr.Nn_val))n`)\n")
            println(io, "### Static Shape-Coexistence & Parity-Breaking Probes (`ħω = 0.0 MeV`)\n")
            println(io, "| Seed / Mode | Shape (`Q20_diag`) | `E_HFB` (MeV) | `E_PNP` (MeV) | `||Δ||_F` (`pp / nn / pn`) | `1f7/2` holes (`h_p + h_n = h_tot`) | `<n(0g9/2)>` | Shell Peirce (`f72 / fp / g92 / f72-fp / f72-g92 / fp-g92`) |")
            println(io, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
            for r in cr.static_rows
                o = r.obs; b = o.bn
                h_str = cr.core == "56Ni" ? "0.0000 (`P_f72=0`)" : @sprintf("%.4f + %.4f = %.4f", o.h_p, o.h_n, o.h_tot)
                @printf(io, "| `%s` | %s (`%+.3f`) | %.5f | %.5f | %.4f (`%.4f / %.4f / %.4f`) | %s | %.4f | `%.4f / %.4f / %.4f / %.4f / %.4f / %.4f` |\n",
                        r.tag, r.shape, o.q20_diag, o.E_hfb, o.E_pnp,
                        o.delta_tot, o.delta_pp, o.delta_nn, o.delta_pn,
                        h_str, o.n_g92,
                        b.f72_f72, b.fp_fp, b.g92_g92, b.f72_fp, b.f72_g92, b.fp_g92)
            end

            println(io, "\n### Cranked Routhian Sweep (`-ω J_x`)\n")
            println(io, "| Branch | `ħω` (MeV) | `E_Routh` (MeV) | `E_HFB` (MeV) | `E_PNP` (MeV) | `<J_x>` | `||Δ||_F` (`pp / nn / pn`) | `1f7/2` holes (`h_tot`) | `<n(0g9/2)>` | Shell Peirce (`f72 / fp / g92 / f72-fp / fp-g92`) |")
            println(io, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
            for r in cr.crank_rows
                o = r.obs; b = o.bn
                @printf(io, "| `%s` | %.2f | %.5f | %.5f | %.5f | %.4f | %.4f (`%.4f / %.4f / %.4f`) | %.4f | %.4f | `%.4f / %.4f / %.4f / %.4f / %.4f` |\n",
                        r.branch, r.omega, o.E_routh, o.E_hfb, o.E_pnp, o.jx_exp,
                        o.delta_tot, o.delta_pp, o.delta_nn, o.delta_pn,
                        o.h_tot, o.n_g92,
                        b.f72_f72, b.fp_fp, b.g92_g92, b.f72_fp, b.fp_g92)
            end
            println(io, "")
        end
    end
    println("Saved reports for $nuc to $md_path and $csv_path")
    return md_path, csv_path
end

function main(args::Vector{String}=ARGS)
    BLAS.set_num_threads(1)
    only_nuc = isempty(args) ? "all" : args[1]
    run_sanity_check_64Ge()

    ni56_snt = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    ca40_snt = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")

    if only_nuc in ("all", "68Se")
        # 68Se: Z=34, N=34 -> 6p+6n on 56Ni; 14p+14n on 40Ca
        se68_ni = run_nucleus_core_sweep("68Se", 34, 34, 68, "56Ni", ni56_snt, 6.0, 6.0)
        se68_ca = run_nucleus_core_sweep("68Se", 34, 34, 68, "40Ca", ca40_snt, 14.0, 14.0)
        write_nucleus_reports("68Se", se68_ni, se68_ca)
    end

    if only_nuc in ("all", "72Kr")
        # 72Kr: Z=36, N=36 -> 8p+8n on 56Ni; 16p+16n on 40Ca
        kr72_ni = run_nucleus_core_sweep("72Kr", 36, 36, 72, "56Ni", ni56_snt, 8.0, 8.0)
        kr72_ca = run_nucleus_core_sweep("72Kr", 36, 36, 72, "40Ca", ca40_snt, 16.0, 16.0)
        write_nucleus_reports("72Kr", kr72_ni, kr72_ca)
    end
end

end # module NZShapeCoexistence

if abspath(PROGRAM_FILE) == @__FILE__
    NZShapeCoexistence.main()
end
