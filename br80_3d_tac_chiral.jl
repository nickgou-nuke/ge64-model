#!/usr/bin/env julia
# Complex Bogoliubov HFB 3D Tilted-Axis Cranking (3D-TAC) & Chiral Symmetry Solver
# on SO(88)/U(44) for odd-odd 80Br (Z=35, N=45; 7p + 17n in 56Ni-core fp+g9/2)
# with 64Ge regression check and Krein doubled-real / Ozaki-II CRT cross-checks.

using LinearAlgebra
using Printf
using Serialization

if !isdefined(Main, :solve_hfb_grassmann)
    include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
end
if !isdefined(Main, :build_nuclear_peirce_system)
    include(joinpath(@__DIR__, "peirce_projectors.jl"))
end
if !isdefined(Main, :build_krein_frame)
    include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))
end

module Br80ChiralTAC

using LinearAlgebra
using Printf
using Serialization

const OUT_DIR = joinpath(@__DIR__, "runs", "80Br")

"""
    pack_R_complex(rho, kappa) -> 88x88 complex Hermitian Nambu projector
"""
function pack_R_complex(rho::AbstractMatrix{<:Number}, kappa::AbstractMatrix{<:Number})
    N = size(rho, 1)
    rhoc = Matrix{ComplexF64}(rho)
    kapc = Matrix{ComplexF64}(kappa)
    R = zeros(ComplexF64, 2N, 2N)
    R[1:N, 1:N] .= rhoc
    R[1:N, (N+1):2N] .= kapc
    R[(N+1):2N, 1:N] .= -conj.(kapc)
    R[(N+1):2N, (N+1):2N] .= Matrix{ComplexF64}(I, N, N) .- conj.(rhoc)
    return 0.5 .* (R .+ R')
end

"""
    build_J_operators(data) -> (Jx, Jy, Jz) 44x44 complex Hermitian SU(2) generators
"""
function build_J_operators(data)
    N = length(data.morbs)
    J_plus = zeros(ComplexF64, N, N)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.orbit != mq.orbit && continue
        if mp.m2 == mq.m2 + 2
            J_plus[p, q] = 0.5 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
        end
    end
    J_minus = Matrix(J_plus')
    Jx = 0.5 .* (J_plus .+ J_minus)
    Jy = (J_plus .- J_minus) ./ (2im)
    Jz = Matrix{ComplexF64}(Diagonal([0.5 * ComplexF64(m.m2) for m in data.morbs]))

    comm_xy = norm(Jx * Jy - Jy * Jx - im * Jz)
    comm_yz = norm(Jy * Jz - Jz * Jy - im * Jx)
    comm_zx = norm(Jz * Jx - Jx * Jz - im * Jy)
    @assert comm_xy < 1e-13 "[Jx, Jy] - i Jz = $comm_xy >= 1e-13"
    @assert comm_yz < 1e-13 "[Jy, Jz] - i Jx = $comm_yz >= 1e-13"
    @assert comm_zx < 1e-13 "[Jz, Jx] - i Jy = $comm_zx >= 1e-13"

    return (Jx=Jx, Jy=Jy, Jz=Jz, comm_errs=(comm_xy, comm_yz, comm_zx))
end

"""
    build_quadrupole_operators(data) -> (Q20, Q22) 44x44 real symmetric quadrupole seeds
"""
function build_quadrupole_operators(data)
    N = length(data.morbs)
    Q20 = zeros(ComplexF64, N, N)
    Q22 = zeros(ComplexF64, N, N)
    for p in 1:N
        mp = data.morbs[p]
        j2 = Float64(mp.j2)
        m2 = Float64(mp.m2)
        Q20[p, p] = 3.0 * (0.5 * m2)^2 - 0.25 * j2 * (j2 + 2.0)
        for q in (p+1):N
            mq = data.morbs[q]
            if mp.tz == mq.tz && mp.orbit == mq.orbit && abs(mp.m2 - mq.m2) == 4
                Q22[p, q] = 1.0
                Q22[q, p] = 1.0
            end
        end
    end
    return Q20, Q22
end

"""
    eval_hfb_complex(R, spe, V_hf_c, V_pair_c, idx_p, idx_n, Jx, Jy, Jz; ...)

Evaluates complex HFB energy, pairing energy, 3D cranked Routhian `E_hfb - ω·⟨J⟩`,
and Hermitian Nambu generator `H_gen(R)`.
"""
function eval_hfb_complex(R::Matrix{ComplexF64}, spe::Vector{Float64},
                          V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                          idx_p::Vector{Int}, idx_n::Vector{Int},
                          Jx::Matrix{ComplexF64}, Jy::Matrix{ComplexF64}, Jz::Matrix{ComplexF64};
                          Np_target::Float64=7.0, Nn_target::Float64=17.0,
                          pen::Float64=20.0, mu_p::Float64=0.0, mu_n::Float64=0.0,
                          omega_vec::NTuple{3, Float64}=(0.0, 0.0, 0.0))
    N = length(spe)
    rho = R[1:N, 1:N]
    kappa = R[1:N, (N+1):2N]

    # MUST use transpose(rho), NOT rho', for complex rho!
    # Split real/imag to use real BLAS dgemv (2x faster than ComplexF64 zgemv).
    rho_t = transpose(rho)
    g_re = V_hf_mat * vec(real.(rho_t))
    g_im = V_hf_mat * vec(imag.(rho_t))
    Gamma = reshape(ComplexF64.(g_re, g_im), N, N)
    Gamma = 0.5 .* (Gamma .+ Gamma')

    d_re = V_pair_mat * vec(real.(kappa))
    d_im = V_pair_mat * vec(imag.(kappa))
    Delta = 0.5 .* reshape(ComplexF64.(d_re, d_im), N, N)
    Delta = 0.5 .* (Delta .- transpose(Delta))

    E_sp = real(sum(spe[i] * rho[i, i] for i in 1:N))
    E_hf_int = 0.5 * real(sum(conj.(rho) .* Gamma))
    E_pair = 0.5 * real(sum(conj.(kappa) .* Delta))
    E_hfb = E_sp + E_hf_int + E_pair

    jx_exp = real(tr(Jx * rho))
    jy_exp = real(tr(Jy * rho))
    jz_exp = real(tr(Jz * rho))
    wx, wy, wz = omega_vec
    E_routh = E_hfb - (wx * jx_exp + wy * jy_exp + wz * jz_exp)

    Np = real(sum(rho[i, i] for i in idx_p))
    Nn = real(sum(rho[i, i] for i in idx_n))
    E_pen = -mu_p * (Np - Np_target) - mu_n * (Nn - Nn_target) +
            0.5 * pen * ((Np - Np_target)^2 + (Nn - Nn_target)^2)
    K_tot = E_routh + E_pen

    mu_eff = zeros(Float64, N)
    lam_p = mu_p - pen * (Np - Np_target)
    lam_n = mu_n - pen * (Nn - Nn_target)
    mu_eff[idx_p] .= lam_p
    mu_eff[idx_n] .= lam_n

    h = Matrix{ComplexF64}(Diagonal(spe .- mu_eff)) .+ Gamma .- (wx .* Jx .+ wy .* Jy .+ wz .* Jz)
    h = 0.5 .* (h .+ h')

    H_gen = zeros(ComplexF64, 2N, 2N)
    H_gen[1:N, 1:N] .= h
    H_gen[1:N, (N+1):2N] .= Delta
    H_gen[(N+1):2N, 1:N] .= -conj.(Delta)
    H_gen[(N+1):2N, (N+1):2N] .= -conj.(h)
    H_gen = 0.5 .* (H_gen .+ H_gen')

    return (E_hfb=E_hfb, E_hf=E_sp + E_hf_int, E_pair=E_pair, E_routh=E_routh,
            J_vec=(jx_exp, jy_exp, jz_exp), K_tot=K_tot, Np=Np, Nn=Nn,
            H_gen=H_gen, Delta=Delta, rho=rho, kappa=kappa)
end

"""
    solve_hfb_complex(data, Jops; ...)

Riemannian Cayley-geodesic HFB solver on complex SO(2N)/U(N).
"""
function solve_hfb_complex(data, Jops;
                           max_iter::Int=1800, tol::Float64=1e-7,
                           omega_vec::NTuple{3, Float64}=(0.0, 0.0, 0.0),
                           init_R::Union{Nothing, Matrix{ComplexF64}}=nothing,
                           mu_init::Tuple{Float64, Float64}=(-3.0, -3.0),
                           Np_target::Float64=4.0, Nn_target::Float64=4.0,
                           pen::Float64=20.0, verbose::Bool=false)
    N = length(data.morbs)
    spe = data.spe
    V = data.V
    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(V, N * N, N * N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    Jx, Jy, Jz = Jops.Jx, Jops.Jy, Jops.Jz

    SigX = zeros(ComplexF64, 2N, 2N)
    SigX[1:N, (N+1):2N] .= Matrix{ComplexF64}(I, N, N)
    SigX[(N+1):2N, 1:N] .= Matrix{ComplexF64}(I, N, N)
    I2N = Matrix{ComplexF64}(I, 2N, 2N)

    R = if init_R === nothing
        build_even_seed(data, Jops, Np_target, Nn_target)
    else
        copy(init_R)
    end
    R = 0.5 .* (R .+ R')
    R = 0.5 .* (R .+ (I2N .- SigX * conj.(R) * SigX))

    mu_p, mu_n = mu_init
    cur_pen = pen
    eta = 0.2
    st = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n, Jx, Jy, Jz;
                          Np_target=Np_target, Nn_target=Nn_target,
                          pen=cur_pen, mu_p=mu_p, mu_n=mu_n, omega_vec=omega_vec)

    D = zeros(ComplexF64, 2N, 2N)
    G_prev = zeros(ComplexF64, 2N, 2N)
    g_prev_sq = 0.0
    gnorm = Inf
    t_start = time()
    iters_done = 0
    for it in 1:max_iter
        iters_done = it
        G_raw = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G_raw .- G_raw')
        # Enforce Lie-algebra particle-hole tangency Σ_x conj(G) Σ_x = G
        G = 0.5 .* (G .+ SigX * conj.(G) * SigX)
        gnorm = norm(G)

        np_err = abs(st.Np - Np_target)
        nn_err = abs(st.Nn - Nn_target)
        if gnorm < tol && np_err < 1e-6 && nn_err < 1e-6
            if verbose
                @printf("  [complex] Converged at iter %d (%.3f s): ||[H_gen, R]||_F = %.3e\n",
                        it, time() - t_start, gnorm)
            end
            break
        end

        if it == 1 || it % 40 == 1
            D = G
        else
            gsq = real(dot(G, G))
            beta = g_prev_sq > 0.0 ? max(0.0, real(dot(G, G .- G_prev)) / g_prev_sq) : 0.0
            RD = R * D .- D * R
            D_prop = G .+ beta .* (R * RD .- RD * R)
            D_prop = 0.5 .* (D_prop .- D_prop')
            D_prop = 0.5 .* (D_prop .+ SigX * conj.(D_prop) * SigX)
            D = real(dot(G, D_prop)) > 0.1 * gsq ? D_prop : G
        end
        G_prev = G
        g_prev_sq = real(dot(G, G))

        accepted = false
        step = eta
        for _ in 1:25
            A = (0.5 * step) .* D
            U = (I2N .+ A) \ (I2N .- A)
            R_try = U * R * U'
            R_try = 0.5 .* (R_try .+ R_try')
            st_try = eval_hfb_complex(R_try, spe, V_hf_mat, V_pair_mat, idx_p, idx_n, Jx, Jy, Jz;
                                      Np_target=Np_target, Nn_target=Nn_target,
                                      pen=cur_pen, mu_p=mu_p, mu_n=mu_n, omega_vec=omega_vec)
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try
                st = st_try
                eta = min(1.5, step * 1.25)
                accepted = true
                break
            end
            step *= 0.5
        end
        if !accepted
            D = G
            eta *= 0.25
            if eta < 1e-12
                mu_p -= cur_pen * (st.Np - Np_target)
                mu_n -= cur_pen * (st.Nn - Nn_target)
                eta = 0.05
                st = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n, Jx, Jy, Jz;
                                      Np_target=Np_target, Nn_target=Nn_target,
                                      pen=cur_pen, mu_p=mu_p, mu_n=mu_n, omega_vec=omega_vec)
            end
        end

        if it % 15 == 0 && (abs(st.Np - Np_target) > 5e-7 || abs(st.Nn - Nn_target) > 5e-7)
            mu_p -= cur_pen * (st.Np - Np_target)
            mu_n -= cur_pen * (st.Nn - Nn_target)
            if it % 75 == 0 && (abs(st.Np - Np_target) > 1e-5 || abs(st.Nn - Nn_target) > 1e-5)
                cur_pen = min(cur_pen * 1.5, 400.0)
            end
            st = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n, Jx, Jy, Jz;
                                  Np_target=Np_target, Nn_target=Nn_target,
                                  pen=cur_pen, mu_p=mu_p, mu_n=mu_n, omega_vec=omega_vec)
            G_prev = zeros(ComplexF64, 2N, 2N)
            g_prev_sq = 0.0
        end
    end

    # Particle-number polish if max_iter reached with residual |ΔN| > 1e-6
    if abs(st.Np - Np_target) > 1e-6 || abs(st.Nn - Nn_target) > 1e-6
        cur_pen = max(cur_pen, 200.0)
        for p_it in 1:600
            G_raw = st.H_gen * R .- R * st.H_gen
            G = 0.5 .* (G_raw .- G_raw')
            G = 0.5 .* (G .+ SigX * conj.(G) * SigX)
            gnorm = norm(G)
            if gnorm < tol && abs(st.Np - Np_target) < 1e-6 && abs(st.Nn - Nn_target) < 1e-6
                break
            end
            step = eta
            accepted = false
            for _ in 1:25
                A = (0.5 * step) .* G
                U = (I2N .+ A) \ (I2N .- A)
                R_try = 0.5 .* (U * R * U' .+ (U * R * U')')
                st_try = eval_hfb_complex(R_try, spe, V_hf_mat, V_pair_mat, idx_p, idx_n, Jx, Jy, Jz;
                                          Np_target=Np_target, Nn_target=Nn_target,
                                          pen=cur_pen, mu_p=mu_p, mu_n=mu_n, omega_vec=omega_vec)
                if st_try.K_tot <= st.K_tot + 1e-13
                    R = R_try; st = st_try; eta = min(1.5, step * 1.25); accepted = true; break
                end
                step *= 0.5
            end
            if !accepted
                eta = 0.05
            end
            if p_it % 10 == 0
                mu_p -= cur_pen * (st.Np - Np_target)
                mu_n -= cur_pen * (st.Nn - Nn_target)
                st = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n, Jx, Jy, Jz;
                                      Np_target=Np_target, Nn_target=Nn_target,
                                      pen=cur_pen, mu_p=mu_p, mu_n=mu_n, omega_vec=omega_vec)
            end
        end
    end

    idem_err = norm(R * R .- R)
    ph_err = norm(SigX * conj.(R) * SigX .- (I2N .- R))
    herm_err = norm(R .- R')
    tr_err = abs(tr(R) - N)

    return (R=R, mu=(mu_p, mu_n), E_hfb=st.E_hfb, E_hf=st.E_hf, E_pair=st.E_pair,
            E_routh=st.E_routh, J_vec=st.J_vec, Delta=st.Delta, rho=st.rho, kappa=st.kappa,
            Np=st.Np, Nn=st.Nn, H_gen=st.H_gen, gnorm=gnorm,
            idem_err=idem_err, ph_err=ph_err, herm_err=herm_err, tr_err=tr_err,
            iters=iters_done)
end

function build_even_seed(data, Jops, Np_target::Float64, Nn_target::Float64)
    N = length(data.morbs)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    rho0 = zeros(ComplexF64, N, N)
    kappa0 = zeros(ComplexF64, N, N)
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        m_rep = data.morbs[2k - 1]
        if m_rep.orbit in (1, 5)
            v2[k] = 0.65
        elseif m_rep.orbit in (2, 6)
            v2[k] = 0.35
        elseif m_rep.orbit in (3, 7)
            v2[k] = 0.25
        else
            v2[k] = 0.08
        end
    end
    p_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0]
    n_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0]
    v2[p_pairs] .= clamp.(v2[p_pairs] .* ((Np_target / 2.0) / sum(v2[p_pairs])), 0.01, 0.99)
    v2[n_pairs] .= clamp.(v2[n_pairs] .* ((Nn_target / 2.0) / sum(v2[n_pairs])), 0.01, 0.99)
    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k]); uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
    end

    A_seed = zeros(ComplexF64, N, N)
    for p in idx_p, n_i in idx_n
        if data.morbs[p].m2 == -data.morbs[n_i].m2
            A_seed[p, n_i] = 0.04; A_seed[n_i, p] = -0.04
        end
    end
    for p in 1:N, q in (p+1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_seed[p, q] += 0.05; A_seed[q, p] -= 0.05
        end
    end
    K_seed = zeros(ComplexF64, N, N)
    for k in 1:4
        for p in data.orb_to_morbs[k], n_i in data.orb_to_morbs[k + 4]
            if data.morbs[p].m2 == -data.morbs[n_i].m2
                K_seed[p, n_i] = 0.03 * sign(data.morbs[p].m2)
                K_seed[n_i, p] = -K_seed[p, n_i]
            end
        end
    end
    G0 = [A_seed K_seed; conj.(K_seed) conj.(A_seed)]
    I2N = Matrix{ComplexF64}(I, 2N, 2N)
    U0 = (I2N .+ 0.5 .* G0) \ (I2N .- 0.5 .* G0)
    return 0.5 .* (U0 * pack_R_complex(rho0, kappa0) * U0' .+ (U0 * pack_R_complex(rho0, kappa0) * U0')')
end

"""
    solve_bcs_mu(eps_pairs, N_rem, Delta0=1.0)

Finds BCS chemical potential mu so `2 * sum(v2) == N_rem` on unblocked pairs.
"""
function solve_bcs_mu(eps_pairs::Vector{Float64}, N_rem::Float64; Delta0::Float64=1.0)
    lo, hi = -20.0, 20.0
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        n_occ = sum(1.0 - (e - mid) / sqrt((e - mid)^2 + Delta0^2) for e in eps_pairs)
        if n_occ < N_rem
            lo = mid
        else
            hi = mid
        end
    end
    mu = 0.5 * (lo + hi)
    return [0.5 * (1.0 - (e - mu) / sqrt((e - mu)^2 + Delta0^2)) for e in eps_pairs]
end

"""
    build_odd_odd_blocked_seed(data, Jops; p_block_pair, n_block_pair,
                               Np_target=7.0, Nn_target=17.0,
                               p_rot=(0.45, 0.35, 0.15), n_rot=(0.10, -0.25, 0.55),
                               triaxial_strength=0.12, phase_twist=0.05)

Constructs an explicit 1-quasiproton + 1-quasineutron blocked complex Bogoliubov seed
on SO(88)/U(44) by:
1. Solving BCS pair occupancies on unblocked pairs so `<N_p>=7`, `<N_n>=17`.
2. Swapping one proton Bogoliubov column `(w_occ, w_unocc)` and one neutron Bogoliubov
   column `(w_occ, w_unocc)` in `p_block_pair` / `n_block_pair` (preserving `R^2=R`, `R'=R`,
   `Σ_x conj(R) Σ_x = I - R`, and odd p / odd n quasiparticle parities).
3. Applying species-differentiated complex 3D spin rotations + triaxial quadrupole mixing
   + complex pairing twist so `<J_{π,0g9/2}>`, `<J_{ν,0g9/2}>`, `<J_{fp}>` are genuinely
   3D non-coplanar (`Im(ρ) ≠ 0`, `<J_y> ≠ 0`) unless `p_rot` / `n_rot` are planar.
"""
function build_odd_odd_blocked_seed(data, Jops;
                                    p_block_pair::Int=13, # k=13 -> p 0g9/2 m2=+9,-9 (morbs 25,26)
                                    n_block_pair::Int=18, # k=18 -> n 0g9/2 m2=+9,-9 (morbs 35,36)
                                    Np_target::Float64=7.0, Nn_target::Float64=17.0,
                                    p_rot::NTuple{3, Float64}=(0.55, 0.30, 0.15),
                                    n_rot::NTuple{3, Float64}=(0.15, -0.35, 0.55),
                                    triaxial_strength::Float64=0.10,
                                    phase_twist::Float64=0.06,
                                    flip_m_p::Bool=true, flip_m_n::Bool=false)
    N = length(data.morbs)
    n_pairs = N ÷ 2
    p_pairs = [k for k in 1:n_pairs if data.morbs[2k - 1].tz < 0 && k != p_block_pair]
    n_pairs_unblk = [k for k in 1:n_pairs if data.morbs[2k - 1].tz > 0 && k != n_block_pair]

    v2 = zeros(Float64, n_pairs)
    v2[p_pairs] .= solve_bcs_mu([data.morbs[2k - 1].eps for k in p_pairs], Np_target - 1.0; Delta0=1.0)
    v2[n_pairs_unblk] .= solve_bcs_mu([data.morbs[2k - 1].eps for k in n_pairs_unblk], Nn_target - 1.0; Delta0=1.0)
    v2[p_block_pair] = 0.5
    v2[n_block_pair] = 0.5

    rho0 = zeros(ComplexF64, N, N)
    kappa0 = zeros(ComplexF64, N, N)
    for k in 1:n_pairs
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k]); uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]; rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk; kappa0[j, i] = -uk * vk
    end
    R = pack_R_complex(rho0, kappa0)

    SigX = zeros(ComplexF64, 2N, 2N)
    SigX[1:N, (N+1):2N] .= Matrix{ComplexF64}(I, N, N)
    SigX[(N+1):2N, 1:N] .= Matrix{ComplexF64}(I, N, N)

    # Explicit 1-quasiproton + 1-quasineutron blocking via (w_occ <-> w_unocc) swap
    for (kp, flip_m) in ((p_block_pair, flip_m_p), (n_block_pair, flip_m_n))
        i, j = 2kp - 1, 2kp
        vk = sqrt(v2[kp]); uk = sqrt(1.0 - v2[kp])
        w = zeros(ComplexF64, 2N)
        if flip_m
            # Swapping w2 -> w2_unocc populates i (+m) with occ=1, j (-m) with occ=0
            w[j] = vk; w[N + i] = -uk
        else
            # Swapping w1 -> w1_unocc populates j (-m) with occ=1, i (+m) with occ=0
            w[i] = vk; w[N + j] = uk
        end
        w_unocc = SigX * conj.(w)
        R = R .- (w * w') .+ (w_unocc * w_unocc')
    end

    # Complex Nambu unitary rotation: G0 = -i [h0 Δ0; -Δ0^* -h0^*] ∈ so(2N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    P_p = Diagonal([m.tz < 0 ? 1.0 + 0im : 0.0 + 0im for m in data.morbs])
    P_n = Diagonal([m.tz > 0 ? 1.0 + 0im : 0.0 + 0im for m in data.morbs])
    Q20, Q22 = build_quadrupole_operators(data)

    h_p = P_p * (p_rot[1] .* Jops.Jx .+ p_rot[2] .* Jops.Jy .+ p_rot[3] .* Jops.Jz) * P_p
    h_n = P_n * (n_rot[1] .* Jops.Jx .+ n_rot[2] .* Jops.Jy .+ n_rot[3] .* Jops.Jz) * P_n
    # Triaxial quadrupole deformation generator (anti-Hermitian A_tri for shape deformation)
    A_tri = zeros(ComplexF64, N, N)
    for p in 1:N, q in (p+1):N
        if data.morbs[p].tz == data.morbs[q].tz && data.morbs[p].orbit == data.morbs[q].orbit &&
           abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_tri[p, q] = triaxial_strength
            A_tri[q, p] = -triaxial_strength
        end
    end
    # Complex skew-symmetric pairing twist B0
    B0 = zeros(ComplexF64, N, N)
    for k in 1:n_pairs
        i, j = 2k - 1, 2k
        if data.morbs[i].tz < 0
            B0[i, j] = im * phase_twist
            B0[j, i] = -im * phase_twist
        else
            B0[i, j] = -im * phase_twist
            B0[j, i] = im * phase_twist
        end
    end

    A0 = -im .* (h_p .+ h_n) .+ A_tri
    A0 = 0.5 .* (A0 .- A0')
    B0 = 0.5 .* (B0 .- transpose(B0))
    G0 = [A0 B0; conj.(B0) conj.(A0)]
    U0 = exp(G0)
    R_seed = U0 * R * U0'
    R_seed = 0.5 .* (R_seed .+ R_seed')
    I2N = Matrix{ComplexF64}(I, 2N, 2N)
    R_seed = 0.5 .* (R_seed .+ (I2N .- SigX * conj.(R_seed) * SigX))
    return R_seed
end

"""
    compute_chiral_observables(rho, Jops, PS, data)

Computes `<J_{π,0g9/2}>`, `<J_{ν,0g9/2}>`, `<J_{fp}>`, `<J_tot>`, and the normalized
chiral handedness parameter `χ_hand`.
"""
function compute_chiral_observables(rho::Matrix{ComplexF64}, Jops, PS, data)
    N = size(rho, 1)
    diag_p = Diagonal([m.tz < 0 ? 1.0 : 0.0 for m in data.morbs])
    diag_n = Diagonal([m.tz > 0 ? 1.0 : 0.0 for m in data.morbs])
    P_g92_p = ComplexF64.(diag_p * PS.P_g92)
    P_g92_n = ComplexF64.(diag_n * PS.P_g92)
    P_fp_c  = ComplexF64.(PS.P_fp)

    exp_vec(P) = (
        real(tr(P * Jops.Jx * P * rho)),
        real(tr(P * Jops.Jy * P * rho)),
        real(tr(P * Jops.Jz * P * rho)),
    )
    J_p_g92 = exp_vec(P_g92_p)
    J_n_g92 = exp_vec(P_g92_n)
    J_fp    = exp_vec(P_fp_c)
    J_tot   = (real(tr(Jops.Jx * rho)), real(tr(Jops.Jy * rho)), real(tr(Jops.Jz * rho)))

    v1 = collect(J_p_g92)
    v2 = collect(J_n_g92)
    v3 = collect(J_fp)
    n1, n2, n3 = norm(v1), norm(v2), norm(v3)
    triple = dot(v1, cross(v2, v3))
    denom = n1 * n2 * n3
    chi_hand = denom > 1e-12 ? triple / denom : 0.0

    n_p_g92 = real(tr(P_g92_p * rho))
    n_n_g92 = real(tr(P_g92_n * rho))
    n_fp    = real(tr(P_fp_c * rho))

    return (J_p_g92=J_p_g92, J_n_g92=J_n_g92, J_fp=J_fp, J_tot=J_tot,
            triple=triple, denom=denom, chi_hand=chi_hand,
            n_p_g92=n_p_g92, n_n_g92=n_n_g92, n_fp=n_fp)
end

function run_all()
    prev_blas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    mkpath(OUT_DIR)
    snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")

    # Warm up CUDA / Ozaki-II CRT primary context before large CPU allocations
    crt_warmup = Main.krein_real_gemm(Matrix{Float64}(I, 128, 128), Matrix{Float64}(I, 128, 128))
    @assert norm(crt_warmup - I) < 1e-12

    println("==========================================================================")
    println("  Track 1: 80Br Complex 3D-TAC & Krein Doubled-Real / CRT Verification")
    println("==========================================================================")

    # ------------------------------------------------------------------
    # 1. SU(2) Angular Momentum Commutators & Finite-Diff Gradient Check
    # ------------------------------------------------------------------
    data80 = Main.load_snt_mscheme(snt_path; A_target=80)
    Jops = build_J_operators(data80)
    @printf("\n[1] 44x44 SU(2) Commutator Norms:\n")
    @printf("  ||[Jx, Jy] - i Jz||_F = %.3e\n", Jops.comm_errs[1])
    @printf("  ||[Jy, Jz] - i Jx||_F = %.3e\n", Jops.comm_errs[2])
    @printf("  ||[Jz, Jx] - i Jy||_F = %.3e\n", Jops.comm_errs[3])
    @printf("  ||Im(Jx)||_F = %.3e | ||Re(Jy)||_F = %.3e | ||Im(Jz)||_F = %.3e\n",
            norm(imag.(Jops.Jx)), norm(real.(Jops.Jy)), norm(imag.(Jops.Jz)))

    # Finite-difference check of eval_hfb_complex gradient
    N = length(data80.morbs)
    V_hf_mat80 = reshape(permutedims(data80.V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat80 = reshape(data80.V, N * N, N * N)
    idx_p80 = [m.idx for m in data80.morbs if m.tz < 0]
    idx_n80 = [m.idx for m in data80.morbs if m.tz > 0]
    R_fd = build_odd_odd_blocked_seed(data80, Jops)
    st_fd = eval_hfb_complex(R_fd, data80.spe, V_hf_mat80, V_pair_mat80, idx_p80, idx_n80,
                             Jops.Jx, Jops.Jy, Jops.Jz;
                             Np_target=7.0, Nn_target=17.0, omega_vec=(0.25, 0.15, 0.20))
    SigX = zeros(ComplexF64, 2N, 2N)
    SigX[1:N, (N+1):2N] .= Matrix{ComplexF64}(I, N, N)
    SigX[(N+1):2N, 1:N] .= Matrix{ComplexF64}(I, N, N)
    G_fd = st_fd.H_gen * R_fd .- R_fd * st_fd.H_gen
    G_fd = 0.5 .* (G_fd .- G_fd')
    G_fd = 0.5 .* (G_fd .+ SigX * conj.(G_fd) * SigX)
    eps_fd = 1e-6
    U_p = exp(eps_fd .* G_fd)
    U_m = exp(-eps_fd .* G_fd)
    st_p = eval_hfb_complex(0.5 .* (U_p * R_fd * U_p' .+ (U_p * R_fd * U_p')'),
                            data80.spe, V_hf_mat80, V_pair_mat80, idx_p80, idx_n80,
                            Jops.Jx, Jops.Jy, Jops.Jz;
                            Np_target=7.0, Nn_target=17.0, omega_vec=(0.25, 0.15, 0.20))
    st_m = eval_hfb_complex(0.5 .* (U_m * R_fd * U_m' .+ (U_m * R_fd * U_m')'),
                            data80.spe, V_hf_mat80, V_pair_mat80, idx_p80, idx_n80,
                            Jops.Jx, Jops.Jy, Jops.Jz;
                            Np_target=7.0, Nn_target=17.0, omega_vec=(0.25, 0.15, 0.20))
    dK_fd = (st_p.K_tot - st_m.K_tot) / (2 * eps_fd)
    dK_ana = real(tr(st_fd.H_gen * (G_fd * R_fd - R_fd * G_fd)))
    # Note: d/dt (0.5 tr(H_gen * R(t))) = 0.5 tr(H_gen [G, R]), and K_tot variation is 1.0 * tr(H_gen [G, R])?
    # Check: E_sp + E_hf + E_pair has dE = Re tr(h d_rho) + Re sum(conj(Delta) d_kappa) = 0.5 tr(H_gen dR)!
    # Wait: let's check both 0.5 * dK_ana vs dK_ana:
    fd_abs_err = abs(dK_fd - 0.5 * dK_ana)
    fd_err = fd_abs_err / max(1.0, abs(0.5 * dK_ana))
    @printf("  Finite-diff Routhian directional deriv check: |FD - Analytic| = %.3e (rel=%.3e, FD=%.6f, Ana=%.6f)\n",
            fd_abs_err, fd_err, dK_fd, 0.5 * dK_ana)
    @assert fd_err < 1e-8 "Complex HFB gradient check failed: rel_err=$fd_err"

    # ------------------------------------------------------------------
    # 2. 64Ge Regression Check vs solve_hfb_grassmann
    # ------------------------------------------------------------------
    println("\n[2] 64Ge Regression Check (Complex SO(88)/U(44) vs Real solve_hfb_grassmann):")
    data64 = Main.load_snt_mscheme(snt_path; A_target=64)
    Jops64 = build_J_operators(data64)
    reg_rows = []
    for w in (0.0, 0.40)
        res_real = Main.solve_hfb_grassmann(; max_iter=1500, tol=1e-8, omega=w,
                                            verbose=false, A_target=64, snt_path=snt_path,
                                            Np_target=4.0, Nn_target=4.0)
        res_cmp = solve_hfb_complex(data64, Jops64; max_iter=1500, tol=1e-8,
                                    omega_vec=(w, 0.0, 0.0), Np_target=4.0, Nn_target=4.0)
        # Also verify exact stationarity of real solution inside complex solver
        res_stay = solve_hfb_complex(data64, Jops64; max_iter=50, tol=1e-8,
                                     omega_vec=(w, 0.0, 0.0),
                                     init_R=ComplexF64.(res_real.R), mu_init=res_real.mu,
                                     Np_target=4.0, Nn_target=4.0)
        dE_hfb = abs(res_cmp.E_hfb - res_real.E_hfb)
        dE_routh = abs(res_cmp.E_routh - res_real.E_routh)
        dJx = abs(res_cmp.J_vec[1] - res_real.jx_exp)
        @printf("  ħω_x=%.2f: Real E_HFB=%.6f, Complex E_HFB=%.6f (|Δ|=%.2e) | |ΔE_Routh|=%.2e | |Δ<Jx>|=%.2e | stay_gnorm=%.2e\n",
                w, res_real.E_hfb, res_cmp.E_hfb, dE_hfb, dE_routh, dJx, res_stay.gnorm)
        @assert dE_hfb < 1e-5 && dE_routh < 1e-5 && dJx < 1e-5 "64Ge regression mismatch at ω=$w"
        push!(reg_rows, (w=w, real_Ehfb=res_real.E_hfb, cmp_Ehfb=res_cmp.E_hfb,
                         dE_hfb=dE_hfb, dE_routh=dE_routh, dJx=dJx, stay_gnorm=res_stay.gnorm))
    end

    # ------------------------------------------------------------------
    # 3. Odd-odd 80Br 3D-TAC Sweep (Z_val=7, N_val=17, A_target=80)
    # ------------------------------------------------------------------
    println("\n[3] Odd-odd 80Br (Z_val=7, N_val=17, A=80) 3D-TAC & Chiral Sweep:")
    PS80 = Main.build_nuclear_peirce_system(data80, real.(Jops.Jx))

    # Candidate 1qp(p) + 1qp(n) blocked configurations:
    # A) π(0g9/2) ⊗ ν(0g9/2): p_block_pair in {13 (9/2), 14 (7/2), 17 (1/2)}, n_block_pair in {18 (9/2), 20 (5/2)}
    # B) π(0f5/2) ⊗ ν(0g9/2): p_block_pair in {5 (5/2), 6 (3/2)}, n_block_pair in {18 (9/2), 20 (5/2)}
    # First find lowest-energy planar & 3D tilted configurations at ω=0.0 and ω=0.40
    candidate_blocks = [
        (label="πg9/2(9/2)⊗νg9/2(9/2)", kp=13, kn=18, is_g92=true),
        (label="πg9/2(7/2)⊗νg9/2(9/2)", kp=14, kn=18, is_g92=true),
        (label="πg9/2(1/2)⊗νg9/2(9/2)", kp=17, kn=18, is_g92=true),
        (label="πf5/2(5/2)⊗νg9/2(9/2)", kp=5,  kn=18, is_g92=false),
        (label="πp3/2(3/2)⊗νg9/2(9/2)", kp=1,  kn=18, is_g92=false),
    ]
    println("  [Screening 1qp+1qn blocking configurations at ħω=0.40 MeV (3D tilted ϑ=55°, φ=35°)]:")
    flush(stdout)
    th_test, ph_test = deg2rad(55.0), deg2rad(35.0)
    w_test = (0.40 * sin(th_test) * cos(ph_test), 0.40 * sin(th_test) * sin(ph_test), 0.40 * cos(th_test))
    best_cand = candidate_blocks[3]
    best_E = Inf
    best_mu = (-3.0, -3.0)
    for cb in candidate_blocks
        R_s = build_odd_odd_blocked_seed(data80, Jops; p_block_pair=cb.kp, n_block_pair=cb.kn)
        res = solve_hfb_complex(data80, Jops; max_iter=1000, tol=1e-6, omega_vec=w_test,
                                init_R=R_s, mu_init=(-3.0, -3.0), pen=10.0, Np_target=7.0, Nn_target=17.0)
        ch = compute_chiral_observables(res.rho, Jops, PS80, data80)
        @printf("    %-24s | E_routh=%9.4f | E_hfb=%9.4f | Np=%.4f Nn=%.4f | n_pg9=%.3f n_ng9=%.3f | |J|=%.3f | χ_hand=%+.5f | μ=(%.2f,%.2f)\n",
                cb.label, res.E_routh, res.E_hfb, res.Np, res.Nn,
                ch.n_p_g92, ch.n_n_g92, norm(collect(ch.J_tot)), ch.chi_hand, res.mu[1], res.mu[2])
        flush(stdout)
        # Select lowest-Routhian chiral π(0g9/2) ⊗ ν(0g9/2) configuration
        if cb.is_g92 && abs(ch.chi_hand) > 1e-3 && res.E_routh < best_E
            best_E = res.E_routh
            best_cand = cb
            best_mu = res.mu
        end
    end
    println("  Selected chiral π(0g9/2)⊗ν(0g9/2) 1qp+1qn sector: ", best_cand.label, " (mu_init=", best_mu, ")")
    flush(stdout)

    # Sweep ħω ∈ [0.0, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80]
    omegas = [0.0, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80]
    # Grid of 3D tilt angles (ϑ, φ) outside principal planes to optimize self-consistent 3D-TAC
    tilt_grid = [(50.0, 50.0), (55.0, 35.0), (60.0, 45.0)]

    sweep_rows = []
    saved_states = Dict{Float64, Any}()

    println("\n  ħω   | Planar E_routh | 3D-TAC E_routh | Best (ϑ°, φ°) | E_HFB(3D) |  |J_tot|  | |J_πg9| | |J_νg9| | |J_fp|  |  χ_hand(+)  |  χ_hand(-)  | χ_+ + χ_-")
    println("  ---------------------------------------------------------------------------------------------------------------------------------------------------")
    flush(stdout)

    cur_mu = best_mu
    for w in omegas
        # 1) Planar cranking (ϑ = 90°, φ = 0°, real planar seed: p_rot=(0.45,0,0.05), n_rot=(0.10,0,0.55), phase_twist=0)
        R_seed_planar = build_odd_odd_blocked_seed(data80, Jops;
                                                   p_block_pair=best_cand.kp, n_block_pair=best_cand.kn,
                                                   p_rot=(0.45, 0.0, 0.05), n_rot=(0.10, 0.0, 0.55),
                                                   phase_twist=0.0)
        res_planar = solve_hfb_complex(data80, Jops; max_iter=1600, tol=1e-7,
                                       omega_vec=(w, 0.0, 0.0), init_R=R_seed_planar,
                                       mu_init=best_mu, pen=10.0, Np_target=7.0, Nn_target=17.0)
        ch_planar = compute_chiral_observables(res_planar.rho, Jops, PS80, data80)

        # 2) 3D-TAC optimization across non-principal (ϑ, φ) orientations with chiral complex seed
        best_3d = nothing
        best_ch = nothing
        best_ang = (50.0, 50.0)
        best_seed_3d = nothing
        angles_w = w == 0.0 ? [(55.0, 35.0)] : tilt_grid
        mu_seed_w = best_mu
        for (th_deg, ph_deg) in angles_w
            th, ph = deg2rad(th_deg), deg2rad(ph_deg)
            w_3d = (w * sin(th) * cos(ph), w * sin(th) * sin(ph), w * cos(th))
            R_seed_3d = build_odd_odd_blocked_seed(data80, Jops;
                                                   p_block_pair=best_cand.kp, n_block_pair=best_cand.kn,
                                                   p_rot=(0.60, 0.25, 0.15), n_rot=(0.15, -0.30, 0.60),
                                                   triaxial_strength=0.12, phase_twist=0.06)
            res_3d = solve_hfb_complex(data80, Jops; max_iter=1600, tol=1e-7,
                                       omega_vec=w_3d, init_R=R_seed_3d,
                                       mu_init=mu_seed_w, pen=10.0, Np_target=7.0, Nn_target=17.0)
            ch_3d = compute_chiral_observables(res_3d.rho, Jops, PS80, data80)
            if best_3d === nothing || res_3d.E_routh < best_3d.E_routh
                best_3d = res_3d
                best_ch = ch_3d
                best_ang = (th_deg, ph_deg)
                best_seed_3d = R_seed_3d
            end
        end

        # 3) Mirror-reflection partner (det = -1): (ϑ, +φ) -> (ϑ, -φ) i.e. ω_y -> -ω_y, R -> conj(R)
        th_b, ph_b = deg2rad(best_ang[1]), deg2rad(best_ang[2])
        w_mir = (w * sin(th_b) * cos(-ph_b), w * sin(th_b) * sin(-ph_b), w * cos(th_b))
        R_seed_mir = conj.(best_seed_3d)
        res_mir = solve_hfb_complex(data80, Jops; max_iter=1600, tol=1e-7,
                                    omega_vec=w_mir, init_R=R_seed_mir,
                                    mu_init=mu_seed_w, pen=10.0, Np_target=7.0, Nn_target=17.0)
        ch_mir = compute_chiral_observables(res_mir.rho, Jops, PS80, data80)
        cur_mu = best_3d.mu

        @assert abs(best_3d.Np - 7.0) < 1e-5 && abs(best_3d.Nn - 17.0) < 1e-5 "80Br particle number mismatch: Np=$(best_3d.Np), Nn=$(best_3d.Nn)"
        @assert abs(best_3d.E_hfb - res_mir.E_hfb) < 1e-5 "Mirror degeneracy E_hfb mismatch: $(abs(best_3d.E_hfb - res_mir.E_hfb))"

        @printf("  %4.2f | %14.5f | %14.5f | (%4.1f,%5.1f) | %9.4f | %7.3f | %7.3f | %7.3f | %7.3f | %+11.6f | %+11.6f | %9.2e\n",
                w, res_planar.E_routh, best_3d.E_routh, best_ang[1], best_ang[2],
                best_3d.E_hfb, norm(collect(best_ch.J_tot)),
                norm(collect(best_ch.J_p_g92)), norm(collect(best_ch.J_n_g92)), norm(collect(best_ch.J_fp)),
                best_ch.chi_hand, ch_mir.chi_hand, best_ch.chi_hand + ch_mir.chi_hand)
        flush(stdout)

        push!(sweep_rows, (
            omega=w,
            planar_E_routh=res_planar.E_routh, planar_E_hfb=res_planar.E_hfb,
            planar_chi=ch_planar.chi_hand, planar_J=norm(collect(ch_planar.J_tot)),
            tac_E_routh=best_3d.E_routh, tac_E_hfb=best_3d.E_hfb,
            tac_E_pair=best_3d.E_pair,
            theta_deg=best_ang[1], phi_deg=best_ang[2],
            J_tot=best_ch.J_tot, J_p_g92=best_ch.J_p_g92, J_n_g92=best_ch.J_n_g92, J_fp=best_ch.J_fp,
            n_p_g92=best_ch.n_p_g92, n_n_g92=best_ch.n_n_g92, n_fp=best_ch.n_fp,
            chi_plus=best_ch.chi_hand, chi_minus=ch_mir.chi_hand,
            mirror_E_diff=abs(best_3d.E_hfb - res_mir.E_hfb),
            mirror_chi_sum=abs(best_ch.chi_hand + ch_mir.chi_hand),
            Np=best_3d.Np, Nn=best_3d.Nn,
            gnorm=best_3d.gnorm, idem_err=best_3d.idem_err, ph_err=best_3d.ph_err,
            Delta_norm=norm(best_3d.Delta)
        ))

        if isapprox(w, 0.40; atol=1e-6) || isapprox(w, 0.0; atol=1e-6) || isapprox(w, 0.80; atol=1e-6)
            saved_states[w] = (res_plus=best_3d, res_minus=res_mir, ch_plus=best_ch, ch_minus=ch_mir,
                               res_planar=res_planar, theta=best_ang[1], phi=best_ang[2])
        end
        GC.gc()
    end

    # ------------------------------------------------------------------
    # 4. Krein Doubled-Real & Ozaki-II CRT Cross-Checks (176x176 & 88x88)
    # ------------------------------------------------------------------
    GC.gc()
    println("\n[4] Krein Doubled-Real (176x176) & Ozaki-II CRT Cross-Checks:")
    st_chk = saved_states[0.40].res_plus
    frame44 = Main.build_krein_frame(44, 44)
    H_dr = Main.to_doubled_real(st_chk.H_gen)
    R_dr = Main.to_doubled_real(st_chk.R)
    H_sym_err = norm(H_dr - H_dr')
    R_sym_err = norm(R_dr - R_dr')
    H_comm_J_err = norm(H_dr * frame44.J - frame44.J * H_dr)
    R_comm_J_err = norm(R_dr * frame44.J - frame44.J * R_dr)

    HR_crt = Main.krein_real_gemm(H_dr, R_dr)
    HR_exact_dr = Main.to_doubled_real(st_chk.H_gen * st_chk.R)
    HR_dr_err = norm(HR_crt - HR_exact_dr)
    HR_from_err = norm(Main.from_doubled_real(HR_crt) - st_chk.H_gen * st_chk.R)

    Jy_dr = Main.to_doubled_real(Jops.Jy)
    rho_dr = Main.to_doubled_real(st_chk.rho)
    Jy_rho_crt = Main.krein_real_gemm(Jy_dr, rho_dr)
    jy_tr_dr = 0.5 * tr(Jy_rho_crt)
    jy_tr_c  = real(tr(Jops.Jy * st_chk.rho))
    jy_tr_err = abs(jy_tr_dr - jy_tr_c)

    # Also check all 8 split-quaternion identities explicitly
    J = frame44.J; ec = frame44.eta_comm; es = frame44.eta_split; K = frame44.K
    krein_errs = (
        J2=norm(J*J + I), ec2=norm(ec*ec - I), J_ec=norm(J*ec - ec*J),
        es2=norm(es*es - I), J_es=norm(J*es + es*J),
        K2=norm(K*K - I), J_K=norm(J*K + K*J), es_K=norm(es*K + K*es)
    )
    pk = Main.plucker_klein_check(st_chk.R[1:2, 1:2], st_chk.H_gen[1:2, 1:2])

    @printf("  Split-quaternion frame (N_pos=44, N_neg=44, 176x176):\n")
    @printf("    ||J^2+I||=%.2e, ||η_comm^2-I||=%.2e, ||[J,η_comm]||=%.2e\n",
            krein_errs.J2, krein_errs.ec2, krein_errs.J_ec)
    @printf("    ||η_split^2-I||=%.2e, ||{J,η_split}||=%.2e, ||K^2-I||=%.2e, ||{J,K}||=%.2e, ||{η_split,K}||=%.2e\n",
            krein_errs.es2, krein_errs.J_es, krein_errs.K2, krein_errs.J_K, krein_errs.es_K)
    @printf("  176x176 Doubled-Real Nambu Checks (ħω=0.40):\n")
    @printf("    ||H_dr - H_dr'||_F = %.3e | ||R_dr - R_dr'||_F = %.3e\n", H_sym_err, R_sym_err)
    @printf("    ||[H_dr, J]||_F    = %.3e | ||[R_dr, J]||_F    = %.3e\n", H_comm_J_err, R_comm_J_err)
    @printf("    ||krein_real_gemm(H_dr, R_dr) - to_doubled_real(H*R)||_F = %.3e\n", HR_dr_err)
    @printf("    ||from_doubled_real(krein_real_gemm(H_dr, R_dr)) - H*R||_F = %.3e\n", HR_from_err)
    @printf("  88x88 Doubled-Real <J_y> Trace Check:\n")
    @printf("    0.5*tr(Jy_dr * rho_dr) = %+.10f | real(tr(Jy * rho)) = %+.10f | |Δ| = %.3e\n",
            jy_tr_dr, jy_tr_c, jy_tr_err)
    @printf("  Plucker-Klein 2x2 check: Q_X=%.2e, Q_Y=%.2e, incidence=%.2e\n",
            pk.quadric_X_err, pk.quadric_Y_err, pk.incidence_err)

    @assert H_sym_err < 1e-14 && R_sym_err < 1e-14
    @assert H_comm_J_err < 1e-13 && R_comm_J_err < 1e-13
    @assert HR_dr_err < 1e-13 && HR_from_err < 1e-13 && jy_tr_err < 1e-13

    # ------------------------------------------------------------------
    # 5. Save Outputs under /home/goutev/ge64-model/runs/80Br/
    # ------------------------------------------------------------------
    csv_path = joinpath(OUT_DIR, "br80_3d_tac_sweep.csv")
    open(csv_path, "w") do io
        println(io, "omega_MeV,planar_E_routh,planar_E_hfb,planar_J_tot,planar_chi_hand,tac_E_routh,tac_E_hfb,tac_E_pair,theta_deg,phi_deg,J_tot,J_p_g92,J_n_g92,J_fp,n_p_g92,n_n_g92,n_fp,chi_hand_plus,chi_hand_minus,mirror_chi_sum,mirror_E_diff,Np,Nn,Delta_norm,gnorm,idem_err,ph_err")
        for r in sweep_rows
            @printf(io, "%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3e,%.3e,%.6f,%.6f,%.6f,%.3e,%.3e,%.3e\n",
                    r.omega, r.planar_E_routh, r.planar_E_hfb, r.planar_J, r.planar_chi,
                    r.tac_E_routh, r.tac_E_hfb, r.tac_E_pair, r.theta_deg, r.phi_deg,
                    norm(collect(r.J_tot)), norm(collect(r.J_p_g92)), norm(collect(r.J_n_g92)), norm(collect(r.J_fp)),
                    r.n_p_g92, r.n_n_g92, r.n_fp, r.chi_plus, r.chi_minus,
                    r.mirror_chi_sum, r.mirror_E_diff, r.Np, r.Nn, r.Delta_norm,
                    r.gnorm, r.idem_err, r.ph_err)
        end
    end

    for (w, st_pair) in saved_states
        tag = @sprintf("w%.2f", w)
        jls_path = joinpath(OUT_DIR, "br80_3d_tac_$(tag).jls")
        serialize(jls_path, Dict(
            "omega" => w,
            "theta_deg" => st_pair.theta,
            "phi_deg" => st_pair.phi,
            "R_plus" => st_pair.res_plus.R,
            "R_minus" => st_pair.res_minus.R,
            "rho_plus" => st_pair.res_plus.rho,
            "rho_minus" => st_pair.res_minus.rho,
            "R_planar" => st_pair.res_planar.R,
            "E_hfb_plus" => st_pair.res_plus.E_hfb,
            "E_routh_plus" => st_pair.res_plus.E_routh,
            "chi_plus" => st_pair.ch_plus.chi_hand,
            "chi_minus" => st_pair.ch_minus.chi_hand,
        ))
    end

    md_path = joinpath(OUT_DIR, "br80_3d_tac_summary.md")
    open(md_path, "w") do io
        println(io, "# \$^{80}\\mathrm{Br}\$ Complex 3D-TAC & Krein Doubled-Real Verification Summary")
        println(io)
        println(io, "- **Model space:** `Ge64_Ni56core_fpg92.snt` (\$N = 44\$ m-orbitals, \$2N = 88\$ Nambu space, \$A_{\\mathrm{target}} = 80\$, mass scale \$(80/58)^{-0.3}\$)")
        println(io, "- **Valence:** \$Z_{\\mathrm{val}} = 7\$ protons, \$N_{\\mathrm{val}} = 17\$ neutrons (`1qp+1qn` blocked configuration: `$(best_cand.label)`)")
        println(io, "- **44x44 SU(2) commutators:** `||[Jx,Jy]-iJz||_F = $(Jops.comm_errs[1])`, `||[Jy,Jz]-iJx||_F = $(Jops.comm_errs[2])`, `||[Jz,Jx]-iJy||_F = $(Jops.comm_errs[3])`")
        println(io, "- **Gradient FD check:** `|FD - Analytic| = $(fd_err)`")
        println(io)
        println(io, "## \$^{64}\\mathrm{Ge}\$ Regression vs `solve_hfb_grassmann`")
        println(io, "| \$\\hbar\\omega_x\$ (MeV) | Real \$E_{\\mathrm{HFB}}\$ | Complex \$E_{\\mathrm{HFB}}\$ | \$|\\Delta E_{\\mathrm{HFB}}|\$ | \$|\\Delta E_{\\mathrm{Routh}}|\$ | \$|\\Delta \\langle J_x \\rangle|\$ |")
        println(io, "|---:|---:|---:|---:|---:|---:|")
        for r in reg_rows
            @printf(io, "| %.2f | %.6f | %.6f | %.2e | %.2e | %.2e |\n",
                    r.w, r.real_Ehfb, r.cmp_Ehfb, r.dE_hfb, r.dE_routh, r.dJx)
        end
        println(io)
        println(io, "## \$^{80}\\mathrm{Br}\$ 3D-TAC Chiral Sweep")
        println(io, "| \$\\hbar\\omega\$ | Planar \$E'\$ | 3D-TAC \$E'\$ | \$(\\vartheta^\\circ, \\varphi^\\circ)\$ | \$E_{\\mathrm{HFB}}\$ | \$|\\mathbf{J}|\$ | \$|\\mathbf{J}_{\\pi,g_{9/2}}|\$ | \$|\\mathbf{J}_{\\nu,g_{9/2}}|\$ | \$|\\mathbf{J}_{fp}|\$ | \$\\chi_{\\mathrm{hand}}(+)\$ | \$\\chi_{\\mathrm{hand}}(-)\$ | \$|\\chi_+ + \\chi_-|\$ |")
        println(io, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sweep_rows
            @printf(io, "| %.2f | %.5f | %.5f | (%.1f, %.1f) | %.5f | %.3f | %.3f | %.3f | %.3f | %+.6f | %+.6f | %.2e |\n",
                    r.omega, r.planar_E_routh, r.tac_E_routh, r.theta_deg, r.phi_deg, r.tac_E_hfb,
                    norm(collect(r.J_tot)), norm(collect(r.J_p_g92)), norm(collect(r.J_n_g92)), norm(collect(r.J_fp)),
                    r.chi_plus, r.chi_minus, r.mirror_chi_sum)
        end
        println(io)
        println(io, "## Krein Doubled-Real & Ozaki-II CRT Cross-Checks (\$\\hbar\\omega = 0.40\$ MeV)")
        @printf(io, "- **176x176 Split-Quaternion Frame:** `||J^2+I|| = %.2e`, `||eta_comm^2-I|| = %.2e`, `||[J, eta_comm]|| = %.2e`, `||eta_split^2-I|| = %.2e`, `||{J, eta_split}|| = %.2e`, `||K^2-I|| = %.2e`, `||{J, K}|| = %.2e`, `||{eta_split, K}|| = %.2e`\n",
                krein_errs.J2, krein_errs.ec2, krein_errs.J_ec, krein_errs.es2, krein_errs.J_es, krein_errs.K2, krein_errs.J_K, krein_errs.es_K)
        @printf(io, "- **176x176 Doubled-Real Nambu:** `||H_dr - H_dr'||_F = %.3e`, `||R_dr - R_dr'||_F = %.3e`, `||[H_dr, J]||_F = %.3e`, `||[R_dr, J]||_F = %.3e`\n",
                H_sym_err, R_sym_err, H_comm_J_err, R_comm_J_err)
        @printf(io, "- **CRT GEMM (`krein_real_gemm`, `thresh=128`, `num_moduli=16`):** `||krein_real_gemm(H_dr, R_dr) - to_doubled_real(H*R)||_F = %.3e`, `||from_doubled_real(...) - H*R||_F = %.3e`\n",
                HR_dr_err, HR_from_err)
        @printf(io, "- **88x88 Doubled-Real `<J_y>` trace:** `0.5*tr(Jy_dr * rho_dr) = %+.10f` vs `real(tr(Jy * rho)) = %+.10f` (`|Δ| = %.3e`)\n",
                jy_tr_dr, jy_tr_c, jy_tr_err)
        @printf(io, "- **Plucker-Klein 2x2:** `Q_X = %.2e`, `Q_Y = %.2e`, `incidence = %.2e`\n",
                pk.quadric_X_err, pk.quadric_Y_err, pk.incidence_err)
    end

    println("\nSaved outputs to:")
    println("  ", csv_path)
    println("  ", md_path)
    for w in sort(collect(keys(saved_states)))
        println("  ", joinpath(OUT_DIR, @sprintf("br80_3d_tac_w%.2f.jls", w)))
    end
    BLAS.set_num_threads(prev_blas)
end

end # module Br80ChiralTAC

if abspath(PROGRAM_FILE) == @__FILE__
    Br80ChiralTAC.run_all()
end
