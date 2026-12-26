#!/usr/bin/env julia
"""
3D Tilted-Axis Cranking (3D-TAC) & Chiral Symmetry Breaking on SO(88)/U(44)
for 80Br (Z = 35 = 28 + 7, N = 45 = 28 + 17) in Ge64_Ni56core_fpg92.snt,
with Doubled-Real Krein Split-Quaternion & Plucker-Klein Quadric Cross-Check.

Implements Milestone P1-A:
  - Exact 44x44 complex Hermitian su(2) angular momentum operators (J_x, J_y, J_z)
  - 88x88 Nambu particle-hole embeddings J_alpha_2N = [J_alpha 0; 0 -conj(J_alpha)]
  - Odd-odd pi(0g9/2)^(+1) x nu(0g9/2)^(-1) SO(88)/U(44) seed with exact
    sum-preserving water-filling normalization and non-planar complex Cayley twist
  - Complex Hermitian SO(88)/U(44) Riemannian L-BFGS Cayley geodesic optimization
    with augmented-Lagrangian particle-number locking (<Np>=7.0, <Nn>=17.0)
  - Chiral order parameter chi_hand = J_p . (J_n x J_core) / (|J_p||J_n||J_core|)
  - Frequency/orientation sweep across omega in [0.0, 0.25, 0.40, 0.60] MeV
  - Doubled-real Phi(R), Phi(H') Krein triad & Plucker-Klein cross-checks
"""

using LinearAlgebra
using Printf

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "ge64_metriplectic_hfb.jl"))
module _KreinBridgeMod
    include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))
end
using ._KreinBridgeMod: KreinSplitQuaternionFrame, build_krein_frame, to_doubled_real,
                        from_doubled_real, krein_real_gemm, plucker_klein_check

const BR80_A_TARGET = 80
const BR80_NP_TARGET = 7.0
const BR80_NN_TARGET = 17.0

"""
    build_angular_momentum_44(data) -> (Jx, Jy, Jz)

Constructs exact N x N complex Hermitian angular momentum operators (N = 44)
in the m-scheme basis `data.morbs` and verifies Hermiticity and su(2) commutators.
"""
function build_angular_momentum_44(data)
    N = length(data.morbs)
    Jp = zeros(ComplexF64, N, N)
    Jz_diag = zeros(Float64, N)
    for p in 1:N
        mp = data.morbs[p]
        Jz_diag[p] = 0.5 * Float64(mp.m2)
        for q in 1:N
            mq = data.morbs[q]
            if mp.orbit == mq.orbit && mp.m2 == mq.m2 + 2
                val = 0.5 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
                Jp[p, q] = ComplexF64(val, 0.0)
            end
        end
    end
    Jm = Matrix(Jp')
    Jx = 0.5 .* (Jp .+ Jm)
    Jy = (Jp .- Jm) ./ (2.0im)
    Jz = Matrix{ComplexF64}(Diagonal(Jz_diag))

    herm_err = maximum(norm(J - J') for J in (Jx, Jy, Jz))
    c_xy = norm(Jx * Jy - Jy * Jx - 1.0im * Jz)
    c_yz = norm(Jy * Jz - Jz * Jy - 1.0im * Jx)
    c_zx = norm(Jz * Jx - Jx * Jz - 1.0im * Jy)
    @assert herm_err < 1e-13 "J_alpha Hermiticity violated: $herm_err"
    @assert c_xy < 1e-12 "[Jx, Jy] != i Jz: $c_xy"
    @assert c_yz < 1e-12 "[Jy, Jz] != i Jx: $c_yz"
    @assert c_zx < 1e-12 "[Jz, Jx] != i Jy: $c_zx"

    return (Jx=Jx, Jy=Jy, Jz=Jz, herm_err=herm_err, su2_errs=(c_xy, c_yz, c_zx))
end

"""
    embed_nambu_2N(J_op, SigX) -> J_2N

Embeds an N x N Hermitian single-particle operator into the 2N x 2N Nambu space
via `J_2N = [J_op 0; 0 -conj(J_op)]`, asserting Hermiticity and PH-oddness.
"""
function embed_nambu_2N(J_op::Matrix{ComplexF64}, SigX::Matrix{ComplexF64})
    N = size(J_op, 1)
    Z_N = zeros(ComplexF64, N, N)
    J_2N = [J_op Z_N; Z_N -conj.(J_op)]
    herm_err = norm(J_2N' - J_2N)
    ph_err = norm(SigX * conj.(J_2N) * SigX .+ J_2N)
    @assert herm_err < 1e-13 "Nambu J_2N Hermiticity violated: $herm_err"
    @assert ph_err < 1e-12 "Nambu J_2N PH-oddness violated: $ph_err"
    return (mat=J_2N, herm_err=herm_err, ph_err=ph_err)
end

"""
    waterfill_occupations(weights, target_sum; lo=0.01, hi=0.99)

Exact sum-preserving bisection/water-filling keeping every pair occupation in `[lo, hi]`.
"""
function waterfill_occupations(weights::Vector{Float64}, target_sum::Float64;
                               lo::Float64=0.01, hi::Float64=0.99)
    n = length(weights)
    @assert n * lo - 1e-12 <= target_sum <= n * hi + 1e-12 "Infeasible waterfill target=$target_sum for n=$n"
    lam_lo = 0.0
    lam_hi = 1.0
    while sum(clamp.(weights .* lam_hi, lo, hi)) < target_sum
        lam_hi *= 2.0
    end
    for _ in 1:100
        lam_mid = 0.5 * (lam_lo + lam_hi)
        if sum(clamp.(weights .* lam_mid, lo, hi)) < target_sum
            lam_lo = lam_mid
        else
            lam_hi = lam_mid
        end
    end
    v2 = clamp.(weights .* (0.5 * (lam_lo + lam_hi)), lo, hi)
    @assert abs(sum(v2) - target_sum) < 1e-12 "Waterfill sum mismatch: $(sum(v2)) vs $target_sum"
    return v2
end

"""
    build_br80_odd_odd_seed(data, Jx, Jy, Jz, SigX; phi_sign=1.0)

Constructs a valid SO(88)/U(44) odd-odd HFB projector seed pi(0g9/2)^(+1) x nu(0g9/2)^(-1)
with exact Np = 7.0, Nn = 17.0, then applies a small non-planar complex Cayley twist
satisfying A' = -A and SigX * conj(A) * SigX = A.
"""
function build_br80_odd_odd_seed(data, Jx::Matrix{ComplexF64}, Jy::Matrix{ComplexF64},
                                 Jz::Matrix{ComplexF64}, SigX::Matrix{ComplexF64};
                                 phi_sign::Float64=1.0)
    N = length(data.morbs)
    I2N = Matrix{ComplexF64}(I, 2N, 2N)
    Z_N = zeros(ComplexF64, N, N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    fp_idx = [m.idx for m in data.morbs if m.orbit in (1, 2, 3, 5, 6, 7)]

    n_pairs = N ÷ 2
    p_pairs = [k for k in 1:n_pairs if data.morbs[2k - 1].tz < 0]
    n_pairs_idx = [k for k in 1:n_pairs if data.morbs[2k - 1].tz > 0]

    # Block one proton 0g9/2 Kramers pair (m2 = +-9) and one neutron 0g9/2 pair (m2 = +-1)
    p_block_k = findfirst(k -> data.morbs[2k - 1].orbit == 4 && data.morbs[2k - 1].m2 == 9, 1:n_pairs)
    n_block_k = findfirst(k -> data.morbs[2k - 1].orbit == 8 && data.morbs[2k - 1].m2 == 1, 1:n_pairs)
    @assert p_block_k !== nothing && n_block_k !== nothing

    p_rem = [k for k in p_pairs if k != p_block_k]
    n_rem = [k for k in n_pairs_idx if k != n_block_k]

    function pair_weight(k)
        o = data.morbs[2k - 1].orbit
        if o in (1, 5)
            return 0.90
        elseif o in (2, 6)
            return 0.65
        elseif o in (3, 7)
            return 0.45
        else
            return 0.15
        end
    end

    # Remaining particles: 6.0 protons (pair sum 3.0), 16.0 neutrons (pair sum 8.0)
    v2_p_rem = waterfill_occupations([pair_weight(k) for k in p_rem], 3.0)
    v2_n_rem = waterfill_occupations([pair_weight(k) for k in n_rem], 8.0)

    R_base = zeros(ComplexF64, 2N, 2N)
    for (idx, k) in enumerate(p_rem)
        i, j = 2k - 1, 2k
        v2 = v2_p_rem[idx]
        uv = sqrt(v2 * (1.0 - v2))
        R_base[i, i] = v2; R_base[j, j] = v2
        R_base[N + i, N + i] = 1.0 - v2; R_base[N + j, N + j] = 1.0 - v2
        R_base[i, N + j] = uv; R_base[j, N + i] = -uv
        R_base[N + i, j] = -uv; R_base[N + j, i] = uv
    end
    for (idx, k) in enumerate(n_rem)
        i, j = 2k - 1, 2k
        v2 = v2_n_rem[idx]
        uv = sqrt(v2 * (1.0 - v2))
        R_base[i, i] = v2; R_base[j, j] = v2
        R_base[N + i, N + i] = 1.0 - v2; R_base[N + j, N + j] = 1.0 - v2
        R_base[i, N + j] = uv; R_base[j, N + i] = -uv
        R_base[N + i, j] = -uv; R_base[N + j, i] = uv
    end

    # Blocked odd-odd pairs: v=1, u=0 on +m (2k-1) and v=0, u=1 on -m (2k)
    ip, jp = 2p_block_k - 1, 2p_block_k
    R_base[ip, ip] = 1.0
    R_base[N + jp, N + jp] = 1.0

    in_b, jn_b = 2n_block_k - 1, 2n_block_k
    R_base[in_b, in_b] = 1.0
    R_base[N + jn_b, N + jn_b] = 1.0

    R_base = 0.5 .* (R_base .+ R_base')
    Np_base = real(sum(R_base[i, i] for i in idx_p))
    Nn_base = real(sum(R_base[i, i] for i in idx_n))
    @assert abs(Np_base - BR80_NP_TARGET) < 1e-12 "Seed Np mismatch: $Np_base"
    @assert abs(Nn_base - BR80_NN_TARGET) < 1e-12 "Seed Nn mismatch: $Nn_base"
    @assert norm(R_base * R_base - R_base) < 1e-12 "Untwisted seed idempotency failed"
    @assert norm(SigX * conj.(R_base) * SigX - (I2N - R_base)) < 1e-12 "Untwisted seed PH symmetry failed"

    # Small non-planar complex Cayley twist in SO(88)/U(44)
    P_g9p = Diagonal([m.orbit == 4 ? 1.0 : 0.0 for m in data.morbs])
    P_g9n = Diagonal([m.orbit == 8 ? 1.0 : 0.0 for m in data.morbs])
    P_fp  = Diagonal([m.orbit in (1, 2, 3, 5, 6, 7) ? 1.0 : 0.0 for m in data.morbs])

    A11 = zeros(ComplexF64, N, N)
    for p in 1:N, q in (p + 1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A11[p, q] += 0.08
            A11[q, p] -= 0.08
        end
    end
    A11 .+= (0.15im) .* (P_g9p * Jy * P_g9p)
    A11 .+= (0.25im) .* (P_g9n * Jy * P_g9n)
    A11 .+= (0.25im * phi_sign) .* (P_g9n * Jx * P_g9n)
    A11 .+= (0.15im) .* (P_fp * Jy * P_fp)
    A11 .+= (0.15im * phi_sign) .* (P_fp * Jx * P_fp)
    A11 = 0.5 .* (A11 .- A11')

    A_2N = [A11 Z_N; Z_N conj.(A11)]
    @assert norm(A_2N' + A_2N) < 1e-13 "Twist generator A_2N not skew-Hermitian"
    @assert norm(SigX * conj.(A_2N) * SigX - A_2N) < 1e-13 "Twist generator A_2N violates PH"

    U_tw = (I2N .+ 0.5 .* A_2N) \ (I2N .- 0.5 .* A_2N)
    R_seed = U_tw * R_base * U_tw'
    R_seed = 0.5 .* (R_seed .+ R_seed')

    @assert norm(R_seed * R_seed - R_seed) < 1e-12 "Twisted seed idempotency failed"
    @assert norm(SigX * conj.(R_seed) * SigX - (I2N - R_seed)) < 1e-12 "Twisted seed PH symmetry failed"
    Np_seed = real(sum(R_seed[i, i] for i in idx_p))
    Nn_seed = real(sum(R_seed[i, i] for i in idx_n))
    @assert abs(Np_seed - BR80_NP_TARGET) < 1e-12 "Twisted seed Np mismatch: $Np_seed"
    @assert abs(Nn_seed - BR80_NN_TARGET) < 1e-12 "Twisted seed Nn mismatch: $Nn_seed"

    return R_seed
end

"""
    compute_chiral_vectors(rho, Jx, Jy, Jz, g92_p_idx, g92_n_idx, fp_idx)

Computes `J_p_vec` (0g9/2 protons), `J_n_vec` (0g9/2 neutrons), `J_core_vec` (fp core),
and chiral order parameter `chi_hand`.
"""
function compute_chiral_vectors(rho::Matrix{ComplexF64},
                                Jx::Matrix{ComplexF64}, Jy::Matrix{ComplexF64}, Jz::Matrix{ComplexF64},
                                g92_p_idx::Vector{Int}, g92_n_idx::Vector{Int}, fp_idx::Vector{Int})
    Jp_vec = [real(tr(J[g92_p_idx, g92_p_idx] * rho[g92_p_idx, g92_p_idx])) for J in (Jx, Jy, Jz)]
    Jn_vec = [real(tr(J[g92_n_idx, g92_n_idx] * rho[g92_n_idx, g92_n_idx])) for J in (Jx, Jy, Jz)]
    Jc_vec = [real(tr(J[fp_idx, fp_idx] * rho[fp_idx, fp_idx])) for J in (Jx, Jy, Jz)]
    denom = norm(Jp_vec) * norm(Jn_vec) * norm(Jc_vec) + 1e-16
    chi_hand = dot(Jp_vec, cross(Jn_vec, Jc_vec)) / denom
    return (Jp_vec=Jp_vec, Jn_vec=Jn_vec, Jc_vec=Jc_vec, chi_hand=chi_hand)
end

"""
    eval_routhian_3d(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n, Jx, Jy, Jz,
                     ox, oy, oz, mu_p, mu_n, pen)

Fast complex HFB + 3D tilted Routhian evaluator avoiding per-iteration `ComplexF64.(V)` copies.
"""
function eval_routhian_3d(R::Matrix{ComplexF64}, spe::Vector{Float64},
                          V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                          idx_p::Vector{Int}, idx_n::Vector{Int},
                          Jx::Matrix{ComplexF64}, Jy::Matrix{ComplexF64}, Jz::Matrix{ComplexF64},
                          ox::Float64, oy::Float64, oz::Float64,
                          mu_p::Float64, mu_n::Float64, pen::Float64)
    N = length(spe)
    rho = R[1:N, 1:N]
    kappa = R[1:N, (N + 1):(2N)]

    rho_t_vec = vec(transpose(rho))
    Gamma_vec = Complex.(V_hf_mat * real.(rho_t_vec), V_hf_mat * imag.(rho_t_vec))
    Gamma = reshape(Gamma_vec, N, N)
    Gamma = 0.5 .* (Gamma .+ Gamma')

    kap_vec = vec(kappa)
    Delta_vec = 0.5 .* Complex.(V_pair_mat * real.(kap_vec), V_pair_mat * imag.(kap_vec))
    Delta = reshape(Delta_vec, N, N)
    Delta = 0.5 .* (Delta .- transpose(Delta))

    E_sp = real(sum(spe[i] * rho[i, i] for i in 1:N))
    E_hf_int = 0.5 * real(sum(conj.(rho) .* Gamma))
    E_pair = 0.5 * real(sum(conj.(kappa) .* Delta))
    E_hfb = E_sp + E_hf_int + E_pair

    jx = real(tr(Jx * rho))
    jy = real(tr(Jy * rho))
    jz = real(tr(Jz * rho))
    E_routh = E_hfb - (ox * jx + oy * jy + oz * jz)

    Np = real(sum(rho[i, i] for i in idx_p))
    Nn = real(sum(rho[i, i] for i in idx_n))
    K_tot = E_routh - mu_p * (Np - BR80_NP_TARGET) - mu_n * (Nn - BR80_NN_TARGET) +
            0.5 * pen * ((Np - BR80_NP_TARGET)^2 + (Nn - BR80_NN_TARGET)^2)

    mu_eff = zeros(Float64, N)
    mu_eff[idx_p] .= mu_p - pen * (Np - BR80_NP_TARGET)
    mu_eff[idx_n] .= mu_n - pen * (Nn - BR80_NN_TARGET)

    h_eff = Diagonal(spe .- mu_eff) .+ Gamma .- ox .* Jx .- oy .* Jy .- oz .* Jz
    H_prime = zeros(ComplexF64, 2N, 2N)
    H_prime[1:N, 1:N] .= h_eff
    H_prime[1:N, (N + 1):(2N)] .= Delta
    H_prime[(N + 1):(2N), 1:N] .= -conj.(Delta)
    H_prime[(N + 1):(2N), (N + 1):(2N)] .= -conj.(h_eff)
    H_prime = 0.5 .* (H_prime .+ H_prime')

    return (E_hfb=E_hfb, E_routh=E_routh, K_tot=K_tot, Np=Np, Nn=Nn,
            H_prime=H_prime, rho=rho, Delta=Delta, jvec=[jx, jy, jz])
end

"""
    solve_3dtac_cayley(R0, data, V_hf_mat, V_pair_mat, Jx, Jy, Jz,
                       Jx_2N, Jy_2N, Jz_2N, SigX, omega, theta, phi; ...)

Optimizes the complex Hermitian 3D-TAC Routhian on SO(88)/U(44) via Riemannian L-BFGS
with Cayley backtracking retraction and augmented-Lagrangian particle-number locking.
"""
function solve_3dtac_cayley(R0::Matrix{ComplexF64}, data,
                            V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                            Jx::Matrix{ComplexF64}, Jy::Matrix{ComplexF64}, Jz::Matrix{ComplexF64},
                            Jx_2N::Matrix{ComplexF64}, Jy_2N::Matrix{ComplexF64}, Jz_2N::Matrix{ComplexF64},
                            SigX::Matrix{ComplexF64},
                            omega::Float64, theta::Float64, phi::Float64;
                            max_iter::Int=1000, tol::Float64=1e-7,
                            mu_init::Tuple{Float64, Float64}=(-11.0, -2.0),
                            pen::Float64=15.0)
    N = length(data.morbs)
    spe = data.spe
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    g92_p_idx = [m.idx for m in data.morbs if m.orbit == 4]
    g92_n_idx = [m.idx for m in data.morbs if m.orbit == 8]
    g92_idx = [m.idx for m in data.morbs if m.orbit in (4, 8)]
    fp_idx = [m.idx for m in data.morbs if m.orbit in (1, 2, 3, 5, 6, 7)]
    I2N = Matrix{ComplexF64}(I, 2N, 2N)

    ox = omega * sin(theta) * cos(phi)
    oy = omega * sin(theta) * sin(phi)
    oz = omega * cos(theta)

    R = copy(R0)
    mu_p, mu_n = mu_init
    st = eval_routhian_3d(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n,
                          Jx, Jy, Jz, ox, oy, oz, mu_p, mu_n, pen)

    m_hist = 10
    s_list = Matrix{ComplexF64}[]
    y_list = Matrix{ComplexF64}[]
    rho_list = Float64[]
    gnorm = Inf
    iters = 0

    for it in 1:max_iter
        iters = it
        G = 0.5 .* ((st.H_prime * R .- R * st.H_prime) .- (st.H_prime * R .- R * st.H_prime)')
        gnorm = norm(G)
        if gnorm < tol && abs(st.Np - BR80_NP_TARGET) < 1e-5 && abs(st.Nn - BR80_NN_TARGET) < 1e-5
            break
        end

        q = -G
        k_len = length(s_list)
        alphas = zeros(Float64, k_len)
        for i in k_len:-1:1
            alphas[i] = rho_list[i] * real(tr(s_list[i]' * q))
            q = q .- alphas[i] .* y_list[i]
        end
        gamma = if k_len > 0
            real(tr(s_list[end]' * y_list[end])) / (real(tr(y_list[end]' * y_list[end])) + 1e-30)
        else
            0.02
        end
        r = gamma .* q
        for i in 1:k_len
            beta = rho_list[i] * real(tr(y_list[i]' * r))
            r = r .+ (alphas[i] - beta) .* s_list[i]
        end
        D = -r
        D = 0.5 .* (D .- D')
        D = 0.5 .* (D .+ SigX * conj.(D) * SigX)
        slope = 0.5 * real(tr(G' * D))
        if slope <= 1e-16
            D = G
            slope = 0.5 * gnorm^2
            empty!(s_list); empty!(y_list); empty!(rho_list)
        end

        dnorm = norm(D)
        step = dnorm > 0.06 ? 0.06 / dnorm : 1.0
        accepted = false
        R_new = R
        st_new = st

        for _ in 1:25
            A = (0.5 * step) .* D
            U = (I2N .+ A) \ (I2N .- A)
            Rt = 0.5 .* (U * R * U' .+ (U * R * U')')
            stt = eval_routhian_3d(Rt, spe, V_hf_mat, V_pair_mat, idx_p, idx_n,
                                   Jx, Jy, Jz, ox, oy, oz, mu_p, mu_n, pen)
            if stt.K_tot <= st.K_tot - 1e-4 * step * slope + 1e-13
                R_new = Rt
                st_new = stt
                accepted = true
                break
            end
            step *= 0.5
        end

        if !accepted
            D = G
            slope = 0.5 * gnorm^2
            step = 0.02
            for _ in 1:20
                A = (0.5 * step) .* D
                U = (I2N .+ A) \ (I2N .- A)
                Rt = 0.5 .* (U * R * U' .+ (U * R * U')')
                stt = eval_routhian_3d(Rt, spe, V_hf_mat, V_pair_mat, idx_p, idx_n,
                                       Jx, Jy, Jz, ox, oy, oz, mu_p, mu_n, pen)
                if stt.K_tot <= st.K_tot + 1e-13
                    R_new = Rt
                    st_new = stt
                    accepted = true
                    break
                end
                step *= 0.5
            end
            empty!(s_list); empty!(y_list); empty!(rho_list)
        end

        if accepted
            G_new = 0.5 .* ((st_new.H_prime * R_new .- R_new * st_new.H_prime) .-
                            (st_new.H_prime * R_new .- R_new * st_new.H_prime)')
            s_k = step .* D
            y_k = G .- G_new
            sy = real(tr(s_k' * y_k))
            if sy > 1e-12 * norm(s_k) * norm(y_k)
                if length(s_list) == m_hist
                    popfirst!(s_list); popfirst!(y_list); popfirst!(rho_list)
                end
                push!(s_list, s_k)
                push!(y_list, y_k)
                push!(rho_list, 1.0 / sy)
            end
            R = R_new
            st = st_new
        end

        if (it % 25 == 0) && (abs(st.Np - BR80_NP_TARGET) > 1e-5 || abs(st.Nn - BR80_NN_TARGET) > 1e-5)
            mu_p -= pen * (st.Np - BR80_NP_TARGET)
            mu_n -= pen * (st.Nn - BR80_NN_TARGET)
            st = eval_routhian_3d(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n,
                                  Jx, Jy, Jz, ox, oy, oz, mu_p, mu_n, pen)
            empty!(s_list); empty!(y_list); empty!(rho_list)
        end
    end

    # Cross-check against eval_hfb_complex from ge64_metriplectic_hfb.jl
    ref = eval_hfb_complex(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                           Np_target=BR80_NP_TARGET, Nn_target=BR80_NN_TARGET,
                           pen=pen, mu_p=mu_p, mu_n=mu_n, omega=0.0,
                           Jx=real.(Jx), g92_idx=g92_idx)
    Hp_ref = ref.H_gen .- ox .* Jx_2N .- oy .* Jy_2N .- oz .* Jz_2N
    Hp_ref = 0.5 .* (Hp_ref .+ Hp_ref')
    @assert abs(ref.E_hfb - st.E_hfb) < 1e-12 "eval_hfb_complex energy mismatch"
    @assert norm(Hp_ref - st.H_prime) < 1e-11 "eval_hfb_complex H' mismatch"

    # Manifold & Hamiltonian invariants
    idem_err = norm(R * R .- R)
    herm_err = norm(R .- R')
    ph_err   = norm(SigX * conj.(R) * SigX .- (I2N .- R))
    tr_err   = abs(tr(R) - N)
    hp_herm_err = norm(st.H_prime .- st.H_prime')
    hp_ph_err   = norm(SigX * conj.(st.H_prime) * SigX .+ st.H_prime)

    @assert idem_err < 1e-12 "R^2 != R: $idem_err"
    @assert herm_err < 1e-12 "R' != R: $herm_err"
    @assert ph_err < 1e-12 "SigX*conj(R)*SigX != I-R: $ph_err"
    @assert tr_err < 1e-11 "Tr(R) != N: $tr_err"
    @assert hp_herm_err < 1e-12 "H' Hermiticity failed: $hp_herm_err"
    @assert hp_ph_err < 1e-12 "H' PH-oddness failed: $hp_ph_err"
    @assert abs(st.Np - BR80_NP_TARGET) < 1e-4 "Np lock violated: $(st.Np)"
    @assert abs(st.Nn - BR80_NN_TARGET) < 1e-4 "Nn lock violated: $(st.Nn)"

    ch = compute_chiral_vectors(st.rho, Jx, Jy, Jz, g92_p_idx, g92_n_idx, fp_idx)
    return (
        R=R, H_prime=st.H_prime, mu=(mu_p, mu_n),
        E_hfb=st.E_hfb, E_routh=st.E_routh, Np=st.Np, Nn=st.Nn,
        jvec=st.jvec, Jp_vec=ch.Jp_vec, Jn_vec=ch.Jn_vec, Jc_vec=ch.Jc_vec,
        chi_hand=ch.chi_hand, delta_norm=norm(st.Delta),
        gnorm=gnorm, iters=iters,
        idem_err=idem_err, herm_err=herm_err, ph_err=ph_err,
        hp_herm_err=hp_herm_err, hp_ph_err=hp_ph_err
    )
end

function run_br80_3dtac_suite()
    snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    data = load_snt_mscheme(snt_path; A_target=BR80_A_TARGET)
    N = length(data.morbs)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(data.V, N * N, N * N)
    I_N = Matrix{ComplexF64}(I, N, N)
    Z_N = zeros(ComplexF64, N, N)
    SigX = [Z_N I_N; I_N Z_N]

    println("======================================================================================================")
    println("  80Br (Z=35, N=45; Z_val=7, N_val=17) 3D Tilted-Axis Cranking on SO(88)/U(44)")
    println("======================================================================================================")
    @printf("Loaded %s: N=%d orbitals, A_target=%d, mass_scale=%.6f, max_j_err=%.3e\n",
            basename(snt_path), N, BR80_A_TARGET, data.mass_scale, data.max_j_err)

    Jops = build_angular_momentum_44(data)
    Jx, Jy, Jz = Jops.Jx, Jops.Jy, Jops.Jz
    @printf("44x44 su(2) checks: max||J-J'||=%.2e | ||[Jx,Jy]-iJz||=%.2e | ||[Jy,Jz]-iJx||=%.2e | ||[Jz,Jx]-iJy||=%.2e\n",
            Jops.herm_err, Jops.su2_errs[1], Jops.su2_errs[2], Jops.su2_errs[3])

    Jx_emb = embed_nambu_2N(Jx, SigX)
    Jy_emb = embed_nambu_2N(Jy, SigX)
    Jz_emb = embed_nambu_2N(Jz, SigX)
    Jx_2N, Jy_2N, Jz_2N = Jx_emb.mat, Jy_emb.mat, Jz_emb.mat
    @printf("88x88 Nambu checks: max||J_2N'-J_2N||=%.2e | max||SigX*conj(J_2N)*SigX+J_2N||=%.2e\n",
            max(Jx_emb.herm_err, Jy_emb.herm_err, Jz_emb.herm_err),
            max(Jx_emb.ph_err, Jy_emb.ph_err, Jz_emb.ph_err))

    R_seed_right = build_br80_odd_odd_seed(data, Jx, Jy, Jz, SigX; phi_sign=1.0)
    R_seed_left  = 0.5 .* (conj.(R_seed_right) .+ conj.(R_seed_right)')
    g92_p_idx = [m.idx for m in data.morbs if m.orbit == 4]
    g92_n_idx = [m.idx for m in data.morbs if m.orbit == 8]
    fp_idx = [m.idx for m in data.morbs if m.orbit in (1, 2, 3, 5, 6, 7)]
    ch_seed = compute_chiral_vectors(R_seed_right[1:N, 1:N], Jx, Jy, Jz, g92_p_idx, g92_n_idx, fp_idx)
    @printf("Odd-odd seed pi(0g9/2)^(+1) x nu(0g9/2)^(-1): |Jp|=%.3f |Jn|=%.3f |Jc|=%.3f chi_seed=%+.6f\n",
            norm(ch_seed.Jp_vec), norm(ch_seed.Jn_vec), norm(ch_seed.Jc_vec), ch_seed.chi_hand)

    omegas = [0.0, 0.25, 0.40, 0.60]
    orientations = [
        ("planar",       pi / 2,  0.0,     R_seed_right),
        ("tilted_right", pi / 4,  pi / 4,  R_seed_right),
        ("tilted_left",  pi / 4, -pi / 4,  R_seed_left),
    ]

    println("\n--------------------------------------------------------------------------------------------------------------------------")
    @printf("%5s | %-12s | %10s | %10s | %8s | %8s | %7s | %7s | %7s | %10s | %9s\n",
            "omega", "orientation", "E_hfb", "E_routh", "Np", "Nn", "||Jp||", "||Jn||", "||Jc||", "chi_hand", "max_inv")
    println("--------------------------------------------------------------------------------------------------------------------------")

    results = Dict{Tuple{Float64, String}, Any}()
    max_all_inv = 0.0
    for w in omegas
        for (lbl, th, ph, R_init) in orientations
            res = solve_3dtac_cayley(R_init, data, V_hf_mat, V_pair_mat,
                                     Jx, Jy, Jz, Jx_2N, Jy_2N, Jz_2N, SigX,
                                     w, th, ph)
            results[(w, lbl)] = res
            inv_err = max(res.idem_err, res.herm_err, res.ph_err, res.hp_herm_err, res.hp_ph_err)
            max_all_inv = max(max_all_inv, inv_err)
            @printf("%5.2f | %-12s | %10.5f | %10.5f | %8.5f | %8.5f | %7.3f | %7.3f | %7.3f | %+10.6f | %9.2e\n",
                    w, lbl, res.E_hfb, res.E_routh, res.Np, res.Nn,
                    norm(res.Jp_vec), norm(res.Jn_vec), norm(res.Jc_vec),
                    res.chi_hand, inv_err)
            flush(stdout)
        end

        r_pl = results[(w, "planar")]
        r_rt = results[(w, "tilted_right")]
        r_lt = results[(w, "tilted_left")]
        @assert abs(r_pl.chi_hand) < 1e-6 "Planar chirality non-zero at w=$w: $(r_pl.chi_hand)"
        @assert abs(r_rt.E_routh - r_lt.E_routh) < 1e-5 "Left/right Routhian degeneracy failed at w=$w"
        @assert abs(r_rt.chi_hand + r_lt.chi_hand) < 1e-5 "Left/right chirality flip failed at w=$w"
    end
    println("--------------------------------------------------------------------------------------------------------------------------")

    # Assert nonzero chiral breaking at omega = 0.60 MeV
    r60_rt = results[(0.60, "tilted_right")]
    r60_lt = results[(0.60, "tilted_left")]
    r60_pl = results[(0.60, "planar")]
    @assert abs(r60_rt.chi_hand) > 0.05 "Expected nonzero chiral symmetry breaking at omega=0.60, got $(r60_rt.chi_hand)"
    @printf("\nChiral onset at omega=0.60 MeV: chi(+pi/4) = %+.6f, chi(-pi/4) = %+.6f, chi(planar) = %+.2e\n",
            r60_rt.chi_hand, r60_lt.chi_hand, r60_pl.chi_hand)
    @printf("Chiral Routhian lowering vs planar at omega=0.60: %.5f MeV | |E_R(+pi/4) - E_R(-pi/4)| = %.3e MeV\n",
            r60_rt.E_routh - r60_pl.E_routh, abs(r60_rt.E_routh - r60_lt.E_routh))
    @printf("Max SO(88)/U(44) & H' invariant error across all 12 points: %.3e\n", max_all_inv)

    # Intermediate-angle regression check: (theta = pi/3, phi = +-pi/6) at omega = 0.60 MeV
    println("\n--------------------------------------------------------------------------------------------------------------------------")
    println("  Intermediate-Angle Chiral Regression Check: (theta = pi/3, phi = +-pi/6) at omega = 0.60 MeV")
    println("--------------------------------------------------------------------------------------------------------------------------")
    r_mid_rt = solve_3dtac_cayley(R_seed_right, data, V_hf_mat, V_pair_mat,
                                  Jx, Jy, Jz, Jx_2N, Jy_2N, Jz_2N, SigX,
                                  0.60, pi / 3, pi / 6)
    r_mid_lt = solve_3dtac_cayley(R_seed_left, data, V_hf_mat, V_pair_mat,
                                  Jx, Jy, Jz, Jx_2N, Jy_2N, Jz_2N, SigX,
                                  0.60, pi / 3, -pi / 6)
    inv_mid_rt = max(r_mid_rt.idem_err, r_mid_rt.herm_err, r_mid_rt.ph_err, r_mid_rt.hp_herm_err, r_mid_rt.hp_ph_err)
    inv_mid_lt = max(r_mid_lt.idem_err, r_mid_lt.herm_err, r_mid_lt.ph_err, r_mid_lt.hp_herm_err, r_mid_lt.hp_ph_err)
    @printf(" 0.60 | mid_right    | %10.5f | %10.5f | %8.5f | %8.5f | %7.3f | %7.3f | %7.3f | %+10.6f | %9.2e\n",
            r_mid_rt.E_hfb, r_mid_rt.E_routh, r_mid_rt.Np, r_mid_rt.Nn,
            norm(r_mid_rt.Jp_vec), norm(r_mid_rt.Jn_vec), norm(r_mid_rt.Jc_vec),
            r_mid_rt.chi_hand, inv_mid_rt)
    @printf(" 0.60 | mid_left     | %10.5f | %10.5f | %8.5f | %8.5f | %7.3f | %7.3f | %7.3f | %+10.6f | %9.2e\n",
            r_mid_lt.E_hfb, r_mid_lt.E_routh, r_mid_lt.Np, r_mid_lt.Nn,
            norm(r_mid_lt.Jp_vec), norm(r_mid_lt.Jn_vec), norm(r_mid_lt.Jc_vec),
            r_mid_lt.chi_hand, inv_mid_lt)
    @assert inv_mid_rt < 1e-12 && inv_mid_lt < 1e-12 "Intermediate-angle invariant error >= 1e-12"
    @assert abs(r_mid_rt.E_routh - r_mid_lt.E_routh) < 1e-5 "Intermediate-angle Routhian degeneracy failed"
    @assert abs(r_mid_rt.chi_hand + r_mid_lt.chi_hand) < 1e-5 "Intermediate-angle chirality flip failed"
    @assert abs(r_mid_rt.chi_hand) > 1e-3 "Expected nonzero chiral symmetry breaking at (pi/3, +-pi/6), got $(r_mid_rt.chi_hand)"
    @printf("Intermediate-angle (pi/3, +-pi/6): chi(+pi/6) = %+.6f, chi(-pi/6) = %+.6f, |dE_R| = %.3e MeV\n",
            r_mid_rt.chi_hand, r_mid_lt.chi_hand, abs(r_mid_rt.E_routh - r_mid_lt.E_routh))

    # Doubled-Real Krein Bridge & Plucker-Klein Quadric Cross-Check
    println("\n======================================================================================================")
    println("  Doubled-Real Krein Bridge (176x176) & Plucker-Klein Quadric Cross-Check (omega=0.60 tilted_right)")
    println("======================================================================================================")
    frame = build_krein_frame(N, N) # 44 + 44 = 88 -> 176x176 doubled real
    I176 = Matrix{Float64}(I, 4N, 4N)
    triad_j_sq   = norm(frame.J * frame.J + I176)
    triad_eta_l  = norm(frame.J * frame.eta_lin - frame.eta_lin * frame.J)
    triad_eta_c  = norm(frame.J * frame.eta_conj + frame.eta_conj * frame.J)
    triad_k_sq   = norm(frame.K * frame.K - I176)
    @assert triad_j_sq < 1e-12 && triad_eta_l < 1e-12 && triad_eta_c < 1e-12 && triad_k_sq < 1e-12

    Phi_R  = to_doubled_real(r60_rt.R)
    Phi_Hp = to_doubled_real(r60_rt.H_prime)
    R_rec  = from_doubled_real(Phi_R)

    phi_r_herm = norm(Phi_R' - Phi_R)
    phi_r_idem = norm(Phi_R * Phi_R - Phi_R)
    phi_r_comm = norm(Phi_R * frame.J - frame.J * Phi_R)
    phi_r_rt   = norm(R_rec - r60_rt.R)

    phi_hp_herm = norm(Phi_Hp' - Phi_Hp)
    phi_hp_comm = norm(Phi_Hp * frame.J - frame.J * Phi_Hp)

    gemm_backend = "Ozaki-II CRT GPU"
    Phi_prod = try
        res_gemm = krein_real_gemm(Phi_Hp, Phi_R)
        if norm(res_gemm - Phi_Hp * Phi_R) == 0.0
            gemm_backend = "CPU BLAS (krein_real_gemm fallback)"
        end
        res_gemm
    catch e
        gemm_backend = "CPU BLAS fallback (caught $(typeof(e)))"
        Phi_Hp * Phi_R
    end
    gemm_err = norm(Phi_prod - to_doubled_real(r60_rt.H_prime * r60_rt.R))

    @assert phi_r_herm < 1e-12 && phi_r_idem < 1e-12 && phi_r_comm < 1e-12 && phi_r_rt < 1e-13
    @assert phi_hp_herm < 1e-12 && phi_hp_comm < 1e-12 && gemm_err < 1e-12

    X_blk = r60_rt.R[g92_p_idx[1:2], g92_p_idx[1:2]]
    Y_blk = r60_rt.R[g92_n_idx[1:2], g92_n_idx[1:2]]
    pk = plucker_klein_check(X_blk, Y_blk)
    @assert pk.quadric_X_err < 1e-12 && pk.quadric_Y_err < 1e-12 && pk.incidence_err < 1e-12

    @printf("Krein Triad checks   : ||J^2+I||=%.2e | ||[J,eta_lin]||=%.2e | ||{J,eta_conj}||=%.2e | ||K^2-I||=%.2e\n",
            triad_j_sq, triad_eta_l, triad_eta_c, triad_k_sq)
    @printf("Phi(R) checks        : ||Phi(R)'-Phi(R)||=%.2e | ||Phi(R)^2-Phi(R)||=%.2e | ||[Phi(R),J]||=%.2e | ||roundtrip||=%.2e\n",
            phi_r_herm, phi_r_idem, phi_r_comm, phi_r_rt)
    @printf("Phi(H') & GEMM checks: ||Phi(H')'-Phi(H')||=%.2e | ||[Phi(H'),J]||=%.2e | ||krein_real_gemm - Phi(H'R)||=%.2e [%s]\n",
            phi_hp_herm, phi_hp_comm, gemm_err, gemm_backend)
    @printf("Plucker-Klein 2x2    : quadric_X_err=%.2e | quadric_Y_err=%.2e | incidence_err=%.2e\n",
            pk.quadric_X_err, pk.quadric_Y_err, pk.incidence_err)
    println("ALL 80Br 3D-TAC & KREIN BRIDGE ASSERTIONS PASSED.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_br80_3dtac_suite()
end
