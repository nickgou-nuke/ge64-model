# Hartree-Fock-Bogoliubov (HFB) Riemannian Geodesic Solver on the
# Orthogonal Grassmannian SO(2N)/U(N) (N = 44, 88x88 Nambu projector)
# for 64Ge (4p + 4n in fp + g9/2, Ge64_Ni56core_fpg92.snt).

using LinearAlgebra
using Printf

const _HAS_CUDA = try
    using CUDA
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
    using .Ozaki2CRT
    true
catch
    false
end

include(joinpath(@__DIR__, "snt_mscheme.jl"))

const TARGET_NUCLEUS = get(ENV, "TARGET_NUCLEUS", "64Ge")
const TARGET_A       = parse(Int, get(ENV, "TARGET_A", "64"))
const Z_VAL          = parse(Int, get(ENV, "Z_VAL", "4"))
const N_VAL          = parse(Int, get(ENV, "N_VAL", "4"))
const SNT_PATH       = get(ENV, "SNT_PATH", joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"))
const OUT_DIR        = get(ENV, "OUT_DIR", @__DIR__)

"""
    pack_R(rho, kappa) -> 88x88 symmetric projector on SO(2N)/U(N)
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
    build_Jx_matrix(data) -> 44x44 real symmetric J_x angular-momentum matrix
"""
function build_Jx_matrix(data)
    N = length(data.morbs)
    Jx = zeros(Float64, N, N)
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
    eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n; ...)

Evaluates HFB energy, pairing energy, cranked Routhian `E_hfb - ω ⟨J_x⟩`, and `H_gen(R)`.
"""
function eval_hfb(R::Matrix{Float64}, spe::Vector{Float64},
                  V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                  idx_p::Vector{Int}, idx_n::Vector{Int};
                  Np_target::Float64=4.0, Nn_target::Float64=4.0,
                  pen::Float64=10.0, mu_p::Float64=0.0, mu_n::Float64=0.0,
                  omega::Float64=0.0, Jx::Matrix{Float64}=zeros(Float64, length(spe), length(spe)))
    N = length(spe)
    rho = R[1:N, 1:N]
    kappa = R[1:N, (N+1):2N]

    # Γ[p, r] = ∑_{q, s} V[p, q, r, s] * ρ[s, q]
    Gamma = reshape(V_hf_mat * vec(rho'), N, N)
    Gamma = 0.5 .* (Gamma .+ Gamma')

    # Δ[p, q] = 0.5 * ∑_{r, s} V[p, q, r, s] * κ[r, s]
    Delta = 0.5 .* reshape(V_pair_mat * vec(kappa), N, N)
    Delta = 0.5 .* (Delta .- Delta')

    E_sp = dot(spe, diag(rho))
    E_hf_int = 0.5 * dot(rho, Gamma)
    E_pair = 0.5 * dot(kappa, Delta) # = +0.25 ∑ V_pqrs κ_pq κ_rs
    E_hfb = E_sp + E_hf_int + E_pair
    jx_exp = dot(Jx, rho)
    E_routh = E_hfb - omega * jx_exp

    Np = sum(rho[i, i] for i in idx_p)
    Nn = sum(rho[i, i] for i in idx_n)
    E_pen = -mu_p * (Np - Np_target) - mu_n * (Nn - Nn_target) +
            0.5 * pen * ((Np - Np_target)^2 + (Nn - Nn_target)^2)
    K_tot = E_routh + E_pen

    # Effective chemical potential (Lagrange + penalty gradient wrt N_p, N_n)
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
            K_tot=K_tot, Np=Np, Nn=Nn, H_gen=H_gen, Delta=Delta, rho=rho, kappa=kappa)
end

function solve_hfb_grassmann(; max_iter::Int=1400, tol::Float64=1e-8,
                             break_parity::Bool=false, omega::Float64=0.0,
                             init_R::Union{Nothing, Matrix{Float64}}=nothing,
                             mu_init::Tuple{Float64, Float64}=(-3.0, -3.0),
                             verbose::Bool=true,
                             A_target::Int=TARGET_A,
                             snt_path::String=SNT_PATH,
                             Np_target::Float64=Float64(Z_VAL),
                             Nn_target::Float64=Float64(N_VAL))
    data = load_snt_mscheme(snt_path; A_target=A_target)
    N = length(data.morbs)
    spe = data.spe
    V = data.V
    Jx = build_Jx_matrix(data)

    # Pre-reshape tensors for single-BLAS-call contractions:
    # V_hf_mat[(p,r), (s,q)] = V[p,q,r,s] -> Gamma = reshape(V_hf_mat * vec(rho'), N, N)
    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    # V_pair_mat[(p,q), (r,s)] = V[p,q,r,s] -> 2*Delta = reshape(V_pair_mat * vec(kappa), N, N)
    V_pair_mat = reshape(V, N * N, N * N)

    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]

    # Symmetry-breaking Bardeen-Cooper-Schrieffer initial seed on SO(2N)/U(N):
    # Fractional pair occupancies in lowest fp shells + time-reversed (m, -m) κ pairs + weak pn mix
    rho0 = zeros(Float64, N, N)
    kappa0 = zeros(Float64, N, N)
    # morbs are ordered in (m, -m) adjacent pairs: (2k-1, 2k) for k = 1..22
    # Fill lowest p3/2 + partial f5/2 pairs smoothly so W = [V; U] gives valid SO(2N)/U(N) point
    v2 = zeros(Float64, N ÷ 2)
    for k in 1:(N ÷ 2)
        m_rep = data.morbs[2k - 1]
        if m_rep.orbit in (1, 5) # 1p3/2 (2 pairs per species -> occ ~ 0.65 each -> 2.60)
            v2[k] = 0.65
        elseif m_rep.orbit in (2, 6) # 0f5/2 (3 pairs -> occ ~ 0.35 each -> 2.10)
            v2[k] = 0.35
        elseif m_rep.orbit in (3, 7) # 1p1/2
            v2[k] = 0.25
        else # 0g9/2
            v2[k] = 0.08
        end
    end
    # Normalize each species pair sum to Np_target/2 and Nn_target/2 while keeping v2 in (0, 1)
    p_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz < 0]
    n_pairs = [k for k in 1:(N ÷ 2) if data.morbs[2k - 1].tz > 0]
    v2[p_pairs] .= clamp.(v2[p_pairs] .* ((Np_target / 2.0) / sum(v2[p_pairs])), 0.01, 0.99)
    v2[n_pairs] .= clamp.(v2[n_pairs] .* ((Nn_target / 2.0) / sum(v2[n_pairs])), 0.01, 0.99)

    for k in 1:(N ÷ 2)
        i, j = 2k - 1, 2k
        vk = sqrt(v2[k])
        uk = sqrt(1.0 - v2[k])
        rho0[i, i] = v2[k]
        rho0[j, j] = v2[k]
        kappa0[i, j] = uk * vk
        kappa0[j, i] = -uk * vk
    end

    # Small quadrupole/pn-mixing symmetry-breaking orthogonal perturbation so HFB can leave spherical/T=1 saddle
    A_seed = zeros(Float64, N, N)
    for p in idx_p, n_i in idx_n
        if data.morbs[p].m2 == -data.morbs[n_i].m2
            A_seed[p, n_i] = 0.04
            A_seed[n_i, p] = -0.04
        end
    end
    # Also gentle m-mixing within shells for deformed quadrupole solutions
    for p in 1:N, q in (p+1):N
        if data.morbs[p].tz == data.morbs[q].tz && abs(data.morbs[p].m2 - data.morbs[q].m2) == 4
            A_seed[p, q] += 0.05
            A_seed[q, p] -= 0.05
        end
    end
    K_seed = zeros(Float64, N, N)
    for k in 1:4
        # subtle pn (T=0, S=1 / J=0) pair seed between proton and neutron time-reversed states
        for p in data.orb_to_morbs[k], n_i in data.orb_to_morbs[k + 4]
            if data.morbs[p].m2 == -data.morbs[n_i].m2
                K_seed[p, n_i] = 0.03 * sign(data.morbs[p].m2)
                K_seed[n_i, p] = -K_seed[p, n_i]
            end
        end
    end
    fp_idx = [m.idx for m in data.morbs if m.orbit in (1, 2, 3, 5, 6, 7)]
    g92_idx = [m.idx for m in data.morbs if m.orbit in (4, 8)]
    if break_parity
        # Octupole / cross-shell parity-breaking fp <-> 0g9/2 seed (|Δm| ≤ 3)
        for p in fp_idx, g in g92_idx
            dm = abs(data.morbs[p].m2 - data.morbs[g].m2)
            if dm <= 6 && data.morbs[p].tz == data.morbs[g].tz
                s_val = 0.14 * ((data.morbs[p].orbit % 2 == 1) ? 1.0 : -1.0) / (1.0 + 0.5 * dm)
                A_seed[p, g] += s_val
                A_seed[g, p] -= s_val
            end
            if dm <= 2
                k_val = 0.08 * sign(data.morbs[g].m2)
                K_seed[p, g] += k_val
                K_seed[g, p] -= k_val
            end
        end
    end
    G0 = [A_seed K_seed; K_seed A_seed]
    I2N0 = Matrix{Float64}(I, 2N, 2N)
    U0 = (I2N0 .+ 0.5 .* G0) \ (I2N0 .- 0.5 .* G0)
    R = if init_R === nothing
        R_tmp = U0 * pack_R(rho0, kappa0) * U0'
        0.5 .* (R_tmp .+ R_tmp')
    else
        copy(init_R)
    end
    SigX = [zeros(N, N) Matrix{Float64}(I, N, N); Matrix{Float64}(I, N, N) zeros(N, N)]

    pen = 20.0
    mu_p, mu_n = mu_init
    eta = 0.08
    st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                  Np_target=Np_target, Nn_target=Nn_target,
                  pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)

    gnorm = Inf
    t_start = time()
    for it in 1:max_iter
        # Riemannian gradient on SO(2N)/U(N): G = [H_gen, R] ∈ so(2N)
        # Note G^T = -G and Σ_x G Σ_x = G
        G = st.H_gen * R .- R * st.H_gen
        G = 0.5 .* (G .- G')
        gnorm = norm(G)
        if gnorm < tol && abs(st.Np - Np_target) < 1e-6 && abs(st.Nn - Nn_target) < 1e-6
            if verbose
                @printf("Converged at iter %d (%.3f s): ||[H_gen, R]||_F = %.3e\n",
                        it, time() - t_start, gnorm)
            end
            break
        end

        # Backtracking Cayley geodesic retraction R_new = U * R * U'
        accepted = false
        step = eta
        I2N = Matrix{Float64}(I, 2N, 2N)
        for _ in 1:25
            A = (0.5 * step) .* G
            U = (I2N .+ A) \ (I2N .- A)
            R_try = U * R * U'
            R_try = 0.5 .* (R_try .+ R_try')
            st_try = eval_hfb(R_try, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                              Np_target=Np_target, Nn_target=Nn_target,
                              pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
            if st_try.K_tot <= st.K_tot + 1e-13
                R = R_try
                st = st_try
                eta = min(0.25, step * 1.15)
                accepted = true
                break
            end
            step *= 0.5
        end
        if !accepted
            eta *= 0.25
        end

        # Augmented Lagrangian multiplier update every 15 steps to lock <N_p>=Np_target, <N_n>=Nn_target
        if it % 15 == 0
            mu_p -= pen * (st.Np - Np_target)
            mu_n -= pen * (st.Nn - Nn_target)
            st = eval_hfb(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                          Np_target=Np_target, Nn_target=Nn_target,
                          pen=pen, mu_p=mu_p, mu_n=mu_n, omega=omega, Jx=Jx)
        end
    end

    # Geometric invariants on SO(88)/U(44)
    idem_err = norm(R * R .- R)
    ph_err = norm(SigX * R * SigX .- (Matrix{Float64}(I, 2N, 2N) .- R))
    tr_err = abs(tr(R) - N)

    # Pairing tensor norms across pp, nn, pn channels + parity-breaking norm (fp <-> 0g9/2)
    D_pp = norm(st.Delta[idx_p, idx_p])
    D_nn = norm(st.Delta[idx_n, idx_n])
    D_pn = norm(st.Delta[idx_p, idx_n])
    rho_par_mix = norm(st.rho[fp_idx, g92_idx])
    kap_par_mix = norm(st.kappa[fp_idx, g92_idx])
    jx_g92 = dot(Jx[g92_idx, g92_idx], st.rho[g92_idx, g92_idx])
    n_g92 = sum(st.rho[idx, idx] for idx in g92_idx)

    # Ozaki-II CRT GPU cross-check on final R^2 = R (88x88)
    crt_check = "not run"
    if verbose && _HAS_CUDA
        try
            R_d = CUDA.CuArray(R)
            R2_crt = CUDA.zeros(Float64, 2N, 2N)
            Ozaki2CRT.crt_dgemm!(R2_crt, R_d, R_d; num_moduli=16)
            CUDA.synchronize()
            crt_err = norm(Array(R2_crt) .- R)
            crt_check = @sprintf("||crt(R^2) - R||_F = %.3e (16-moduli GB10)", crt_err)
        catch e
            crt_check = "skipped ($(typeof(e)))"
        end
    end

    if verbose
        mode_str = break_parity ? "PARITY-BROKEN (fp <-> 0g9/2 seeded)" : "PARITY-CONSERVING"
        println("\n=== 64Ge HFB on Orthogonal Grassmannian SO(88)/U(44) [$mode_str, ħω=$omega] ===")
        @printf("Final ||[H_gen, R]||_F     : %.3e\n", gnorm)
        @printf("E_HFB (total)              : %10.5f MeV  (E_Routh = %.5f MeV, <J_x> = %.4f)\n",
                st.E_hfb, st.E_routh, st.jx_exp)
        @printf("  E_HF (normal sp + Γ)     : %10.5f MeV\n", st.E_hf)
        @printf("  E_pair (κ·Δ correlation) : %10.5f MeV\n", st.E_pair)
        @printf("Exact KSHELL 0+_1          :  -32.27321 MeV  (beyond-HFB corr = %.5f MeV)\n",
                -32.27321 - st.E_hfb)
        @printf("<N_p> = %.6f (μ_p = %.4f) | <N_n> = %.6f (μ_n = %.4f)\n",
                st.Np, mu_p, st.Nn, mu_n)
        @printf("Pairing gaps ||Δ_pp||=%.4f, ||Δ_nn||=%.4f, ||Δ_pn||=%.4f MeV\n",
                D_pp, D_nn, D_pn)
        @printf("Parity-breaking norms      : ||ρ_{fp,g9/2}||_F = %.5f | ||κ_{fp,g9/2}||_F = %.5f\n",
                rho_par_mix, kap_par_mix)
        @printf("Manifold invariants: ||R^2 - R||_F = %.3e | ||Σ_x R Σ_x - (I-R)||_F = %.3e | |Tr(R)-44| = %.3e\n",
                idem_err, ph_err, tr_err)
        println("GPU Ozaki-II R^2 check     : ", crt_check)

        println("\nSubshell occupancies (HFB vs exact KSHELL 0+_1):")
        kshell_p = [1.670, 1.276, 0.441, 0.613]
        kshell_n = [1.670, 1.274, 0.437, 0.619]
        names = ["1p_3/2", "0f_5/2", "1p_1/2", "0g_9/2"]
        for s in 1:4
            occ_p = sum(st.rho[idx, idx] for idx in data.orb_to_morbs[s])
            occ_n = sum(st.rho[idx, idx] for idx in data.orb_to_morbs[s + 4])
            @printf("  %s : p HFB=%.3f (KSHELL %.3f) | n HFB=%.3f (KSHELL %.3f)\n",
                    names[s], occ_p, kshell_p[s], occ_n, kshell_n[s])
        end
    end

    return (R=R, mu=(mu_p, mu_n), E_hfb=st.E_hfb, E_routh=st.E_routh, E_pair=st.E_pair,
            jx_exp=st.jx_exp, jx_g92=jx_g92, n_g92=n_g92, delta_norm=norm(st.Delta),
            gnorm=gnorm, idem_err=idem_err, ph_err=ph_err)
end

function run_cranking_sweep(; omegas=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5])
    println("\n=========================================================================================================")
    println("  64Ge Cranked HFB Routhian Sweep (-ω J_x) on SO(88)/U(44) [Ge64_Ni56core_fpg92.snt]")
    println("=========================================================================================================")
    @printf("%6s | %10s | %10s | %8s | %9s | %8s | %8s | %8s | %9s\n",
            "ħω", "E_Routh", "E_HFB", "<J_x>", "<J_x(g9)>", "<n(g9/2)>", "||Δ||_F", "J(1)", "||R^2-R||")
    println("---------------------------------------------------------------------------------------------------------")
    prev_R = nothing
    prev_mu = (-3.0, -3.0)
    for w in omegas
        # Seed fresh on every ω up to small ω, or continue with tiny J_x-mixing seed to prevent symmetry lock
        res = solve_hfb_grassmann(; max_iter=1500, tol=1e-7, break_parity=false,
                                  omega=w, init_R=nothing, mu_init=prev_mu, verbose=false)
        prev_mu = res.mu
        j1 = w > 1e-6 ? res.jx_exp / w : 0.0
        @printf("%6.2f | %10.5f | %10.5f | %8.4f | %9.4f | %8.4f | %8.4f | %8.4f | %9.2e\n",
                w, res.E_routh, res.E_hfb, res.jx_exp, res.jx_g92, res.n_g92,
                res.delta_norm, j1, res.idem_err)
    end
    println("---------------------------------------------------------------------------------------------------------")
end

if abspath(PROGRAM_FILE) == @__FILE__
    solve_hfb_grassmann(; break_parity=false)
    solve_hfb_grassmann(; break_parity=true)
    run_cranking_sweep()
end
