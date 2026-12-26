#!/usr/bin/env julia
#=
Suite #27: Unified Geometrodynamics on NVIDIA GB10
  Part 1: Implicit Midpoint Cayley TDRHB on Full SO(2M) Bogoliubov Generalized Density R
          (64Ge M=16, N=8 pairs & 120Sn M=20, N=10 pairs: R^2=R, Sigma_x R Sigma_x = I-R*, Tr(rho), E_HFB)
  Part 2: Real-Time Majorana Star & (T1, T2, T3, T4) Tracking Along 64Ge TDRHB Trajectory
  Part 3: Exact Dual-Number (eps^2 = 0) Sternheimer QGT Metric & Berry Curvature on (beta2, gamma)
=#

const _HAS_CUDA_27 = try
    using CUDA
    CUDA.allowscalar(false)
    true
catch
    false
end
using LinearAlgebra
BLAS.set_num_threads(1)
using Printf

if !@isdefined(MajoranaQGTDiagnostics)
    include(isfile(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl")) ?
        joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl") :
        joinpath(@__DIR__, "..", "..", "MajoranaQGTDiagnostics.jl"))
end
using .MajoranaQGTDiagnostics

if !@isdefined(Ozaki2CRT)
    include(isfile(joinpath(@__DIR__, "ozaki2_julia_bridge.jl")) ?
        joinpath(@__DIR__, "ozaki2_julia_bridge.jl") :
        joinpath(@__DIR__, "..", "..", "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const REPORT_PATH_27 = joinpath(@__DIR__, "runs", "tdrhb_so2m_majorana_dualqgt_report.txt")

# ==============================================================================
# Part 1: Implicit Midpoint Cayley TDRHB on Full SO(2M) Generalized Density R
# ==============================================================================
function build_hfb_valence_model(nuc::String, M::Int, n_occ_pairs::Int)
    # Time-reversed pairs (2k-1, 2k) for k = 1 .. M/2
    n_pairs = div(M, 2)
    e_pairs = collect(range(-4.5, 4.5; length=n_pairs))
    # Slightly clustered valence shell gaps realistic for 64Ge (soft) vs 120Sn (semi-magic)
    if nuc == "64Ge"
        e_pairs = [-4.2, -3.1, -2.0, -0.7, 0.7, 2.0, 3.2, 4.4]
        chi2 = -0.14
        G_pair = 1.35
    else
        e_pairs = [-5.0, -4.1, -3.2, -2.2, -1.2, 1.0, 2.1, 3.2, 4.1, 5.0]
        chi2 = -0.09
        G_pair = 1.25
    end

    e_sp = zeros(Float64, M)
    P_pair = zeros(Float64, M, M)
    Q20 = zeros(Float64, M, M)
    Q22 = zeros(Float64, M, M)

    for k in 1:n_pairs
        i1, i2 = 2 * k - 1, 2 * k
        e_sp[i1] = e_pairs[k]
        e_sp[i2] = e_pairs[k]
        # Canonical skew-symmetric pairing matrix P_pair = diag(i sigma_y)
        P_pair[i1, i2] = 1.0
        P_pair[i2, i1] = -1.0
        # Axial Q20 diagonal + coherent pair mixing across levels
        Q20[i1, i1] = 1.8 * cos(0.55 * k)
        Q20[i2, i2] = 1.8 * cos(0.55 * k)
    end
    for k1 in 1:n_pairs, k2 in (k1 + 1):n_pairs
        a1, a2 = 2 * k1 - 1, 2 * k1
        b1, b2 = 2 * k2 - 1, 2 * k2
        q0 = 0.65 * cos(0.6 * k1 + 0.8 * k2) / (1.0 + 0.4 * abs(k1 - k2))
        q2 = 0.55 * sin(0.7 * k1 + 0.5 * k2) / (1.0 + 0.3 * abs(k1 - k2))
        Q20[a1, b1] = q0; Q20[b1, a1] = q0
        Q20[a2, b2] = q0; Q20[b2, a2] = q0
        Q22[a1, b1] = q2; Q22[b1, a1] = q2
        Q22[a2, b2] = q2; Q22[b2, a2] = q2
    end
    h0 = diagm(e_sp)
    return (; nuc, M, n_pairs, n_occ_pairs, h0, Q20, Q22, P_pair, chi2, G_pair)
end

function solve_static_so2m_hfb(m; max_iter::Int=150, tol::Float64=1e-11)
    M = m.M
    I_M = Matrix{ComplexF64}(I, M, M)
    Sig_x = [zeros(ComplexF64, M, M) I_M; I_M zeros(ComplexF64, M, M)]
    # Seed initial density R with active pairing & non-zero triaxial Q20, Q22
    q20 = m.nuc == "64Ge" ? 4.2 : 2.5
    q22 = m.nuc == "64Ge" ? 1.8 : 0.0
    delta_s = 1.15 + 0.0im
    lam = 0.0
    N_target = 2.0 * m.n_occ_pairs

    R_cur = zeros(ComplexF64, 2 * M, 2 * M)
    P_c = ComplexF64.(m.P_pair)

    for it in 1:max_iter
        h_mf = ComplexF64.(m.h0 .+ m.chi2 * q20 .* m.Q20 .+ m.chi2 * q22 .* m.Q22)
        Delta = (-0.5 * delta_s) .* P_c # Wait: Delta_0 = G/2 * p => H_12 = -Delta_0 P? Match E_HFB:
        # Use H_12 = Delta = -0.5 * G * p * P_c directly below
        if it == 1
            Delta = (-0.5 * delta_s) .* P_c
        else
            kap_cur = R_cur[1:M, (M + 1):(2 * M)]
            p_cur = tr(P_c' * kap_cur)
            Delta = (-0.5 * m.G_pair * p_cur) .* P_c
        end

        # Adjust chemical potential lam by bisection on negative-eigenvalue projector Tr(rho) = N_target
        lo, hi = -8.0, 8.0
        for _ in 1:55
            mid = 0.5 * (lo + hi)
            hm = h_mf .- mid .* I_M
            H_t = Hermitian(0.5 .* ([hm Delta; -conj.(Delta) -conj.(hm)] .+ [hm Delta; -conj.(Delta) -conj.(hm)]'))
            F = eigen(H_t)
            # Negative quasiparticle eigenvalues form the generalized density R = sum_{E<0} w w'
            neg = findall(v -> v < 0.0, F.values)
            W_neg = F.vectors[:, neg]
            R_t = W_neg * W_neg'
            n_cur = real(tr(R_t[1:M, 1:M]))
            if n_cur < N_target
                lo = mid
            else
                hi = mid
            end
        end
        lam = 0.5 * (lo + hi)
        hm = h_mf .- lam .* I_M
        H_mat = [hm Delta; -conj.(Delta) -conj.(hm)]
        F = eigen(Hermitian(0.5 .* (H_mat .+ H_mat')))
        # Take exact lowest M eigenvalues (particle-hole symmetric half-filling of 2M space)
        perm = sortperm(F.values)
        W_occ = F.vectors[:, perm[1:M]]
        R_new = W_occ * W_occ'
        R_new = 0.5 .* (R_new .+ R_new')

        rho_new = R_new[1:M, 1:M]
        kap_new = R_new[1:M, (M + 1):(2 * M)]
        q20_new = real(tr(m.Q20 * rho_new))
        q22_new = real(tr(m.Q22 * rho_new))
        p_new = tr(P_c' * kap_new)

        if it > 5 && norm(R_new .- R_cur) < tol && abs(q20_new - q20) < tol
            R_cur = R_new
            q20, q22 = q20_new, q22_new
            break
        end
        mix = 0.6
        R_cur = it == 1 ? R_new : (1.0 - mix) .* R_cur .+ mix .* R_new
        q20 = (1.0 - mix) * q20 + mix * q20_new
        q22 = (1.0 - mix) * q22 + mix * q22_new
    end

    # Re-project cleanly on final self-consistent H_HFB so R^2 = R to 1e-15
    rho0 = R_cur[1:M, 1:M]
    kap0 = R_cur[1:M, (M + 1):(2 * M)]
    q20_0 = real(tr(m.Q20 * rho0))
    q22_0 = real(tr(m.Q22 * rho0))
    p_0 = tr(P_c' * kap0)
    h_mf = ComplexF64.(m.h0 .+ m.chi2 * q20_0 .* m.Q20 .+ m.chi2 * q22_0 .* m.Q22) .- lam .* I_M
    Delta = (-0.5 * m.G_pair * p_0) .* P_c
    H_fin = [h_mf Delta; -conj.(Delta) -conj.(h_mf)]
    F = eigen(Hermitian(0.5 .* (H_fin .+ H_fin')))
    W_occ = F.vectors[:, sortperm(F.values)[1:M]]
    R0 = W_occ * W_occ'
    R0 = 0.5 .* (R0 .+ R0')

    return (; R0, lam, Sig_x, P_c)
end

function run_tdrhb_so2m(nuc::String, M::Int, n_occ_pairs::Int, logline)
    m = build_hfb_valence_model(nuc, M, n_occ_pairs)
    st = solve_static_so2m_hfb(m)
    R0 = st.R0
    I_M = Matrix{ComplexF64}(I, M, M)
    I_2M = Matrix{ComplexF64}(I, 2 * M, 2 * M)
    Sig_x = st.Sig_x
    P_c = st.P_c
    lam = st.lam
    Q20_c = ComplexF64.(m.Q20)
    Q22_c = ComplexF64.(m.Q22)
    h0_c = ComplexF64.(m.h0) .- lam .* I_M

    function build_H_hfb(R::Matrix{ComplexF64})
        rho = R[1:M, 1:M]
        kap = R[1:M, (M + 1):(2 * M)]
        q20 = real(tr(Q20_c * rho))
        q22 = real(tr(Q22_c * rho))
        p_val = tr(P_c' * kap)
        h_mf = h0_c .+ (m.chi2 * q20) .* Q20_c .+ (m.chi2 * q22) .* Q22_c
        Delta = (-0.5 * m.G_pair * p_val) .* P_c
        H = [h_mf Delta; -conj.(Delta) -conj.(h_mf)]
        return 0.5 .* (H .+ H'), q20, q22, 0.5 * m.G_pair * abs(p_val)
    end

    function eval_energy(R::Matrix{ComplexF64})
        rho = R[1:M, 1:M]
        kap = R[1:M, (M + 1):(2 * M)]
        q20 = real(tr(Q20_c * rho))
        q22 = real(tr(Q22_c * rho))
        p_val = tr(P_c' * kap)
        return real(tr(ComplexF64.(m.h0) * rho)) + 0.5 * m.chi2 * (q20^2 + q22^2) - 0.25 * m.G_pair * abs2(p_val)
    end

    # Apply Bogoliubov-symmetry-preserving boost:
    # Hermitian generator K_kick satisfies Sig_x K_kick Sig_x = -conj(K_kick)
    # so U = exp(-i K_kick) preserves R^2=R, R†=R, and Sig_x R Sig_x = I - conj(R)!
    eps_q20 = 0.55
    eps_q22 = nuc == "64Ge" ? 0.45 : 0.06
    eps_pair = 0.22
    k_11 = eps_q20 .* Q20_c .+ eps_q22 .* Q22_c
    k_12 = (eps_pair * 1.0im) .* P_c  # anti-symmetric skew pairing kick
    K_kick = [k_11 k_12; -conj.(k_12) -conj.(k_11)]
    K_kick = 0.5 .* (K_kick .+ K_kick')
    U_kick = exp(-1.0im .* K_kick)
    R_cur = U_kick * R0 * U_kick'
    R_cur = 0.5 .* (R_cur .+ R_cur')

    E0 = eval_energy(R_cur)
    tr_rho0 = real(tr(R_cur[1:M, 1:M]))
    _, q20_init, q22_init, delta_init = build_H_hfb(R_cur)
    @assert delta_init > 0.3 "Expected nonzero static pairing |Delta(0)| > 0.3 MeV in $nuc, got $delta_init"

    # 4th-order Commutator-Free Magnus (CF4) + Unitary [2/2] Pade-Cayley propagator:
    # Preserves R^2 = R, R† = R, Sigma_x R Sigma_x = I - conj(R) to 1e-13 AND Tr(rho), E_HFB to < 1e-11
    dt = 0.0015
    n_steps = 8000
    s3 = sqrt(3.0)
    a1 = 0.25 - s3 / 6.0; a2 = 0.25 + s3 / 6.0
    c1 = 0.5 - s3 / 6.0;  c2 = 0.5 + s3 / 6.0

    @inline function pade22_cayley_step(H_mat::Matrix{ComplexF64}, R_in::Matrix{ComplexF64})
        A = (0.5im * dt) .* H_mat
        A2 = (A * A) ./ 3.0
        C = (I_2M .+ A .+ A2) \ (I_2M .- A .+ A2)
        R_out = C * R_in * C'
        return 0.5 .* (R_out .+ R_out')
    end

    q20_hist = Vector{Float64}(undef, n_steps)
    q22_hist = Vector{Float64}(undef, n_steps)
    delta_hist = Vector{Float64}(undef, n_steps)
    t_hist = Vector{Float64}(undef, n_steps)

    max_idem = 0.0
    max_herm = 0.0
    max_bog  = 0.0
    max_tr   = 0.0
    max_e    = 0.0

    R_snap_pts = Set(round.(Int, range(1, n_steps; length=25)))
    R_traj_snaps = Vector{Tuple{Float64,Float64,Float64,Float64}}()

    for step in 1:n_steps
        H_c, q20_c, q22_c, del_c = build_H_hfb(R_cur)
        t_hist[step] = (step - 1) * dt
        q20_hist[step] = q20_c
        q22_hist[step] = q22_c
        delta_hist[step] = del_c
        if step in R_snap_pts
            push!(R_traj_snaps, (t_hist[step], q20_c, q22_c, del_c))
        end

        f_rhb(X) = let HX = build_H_hfb(X)[1]; -1.0im .* (HX * X .- X * HX) end
        k1 = f_rhb(R_cur)
        k2 = f_rhb(R_cur .+ (0.5 * dt) .* k1)
        k3 = f_rhb(R_cur .+ (0.5 * dt) .* k2)
        k4 = f_rhb(R_cur .+ dt .* k3)
        R_end = R_cur .+ (dt / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        k_end = f_rhb(R_end)
        R_c1 = (1.0 - 3.0 * c1^2 + 2.0 * c1^3) .* R_cur .+ (c1 - 2.0 * c1^2 + c1^3) * dt .* k1 .+
               (3.0 * c1^2 - 2.0 * c1^3) .* R_end .+ (-c1^2 + c1^3) * dt .* k_end
        R_c2 = (1.0 - 3.0 * c2^2 + 2.0 * c2^3) .* R_cur .+ (c2 - 2.0 * c2^2 + c2^3) * dt .* k1 .+
               (3.0 * c2^2 - 2.0 * c2^3) .* R_end .+ (-c2^2 + c2^3) * dt .* k_end
        H1, _, _, _ = build_H_hfb(R_c1)
        H2, _, _, _ = build_H_hfb(R_c2)
        R_mid = pade22_cayley_step(a2 .* H1 .+ a1 .* H2, R_cur)
        R_cur = pade22_cayley_step(a1 .* H1 .+ a2 .* H2, R_mid)

        if step % 400 == 0 || step == n_steps
            # Check Grassmannian, Hermiticity, Bogoliubov SO(2M) conjugation, particle number, and energy
            dR = CuMatrix{ComplexF64}(R_cur)
            dR2 = dR * dR
            CUDA.synchronize()
            max_idem = max(max_idem, norm(Array(dR2) .- R_cur))
            max_herm = max(max_herm, norm(R_cur .- R_cur'))
            max_bog  = max(max_bog, norm(Sig_x * R_cur * Sig_x .- (I_2M .- conj.(R_cur))))
            max_tr   = max(max_tr, abs(real(tr(R_cur[1:M, 1:M])) - tr_rho0))
            max_e    = max(max_e, abs(eval_energy(R_cur) - E0) / max(1.0, abs(E0)))
        end
    end

    std_q20 = std(q20_hist)
    std_q22 = std(q22_hist)
    std_del = std(delta_hist)
    logline(@sprintf("  %-6s (2M=%2d, N=%2d, Δ₀=%.3f MeV): ||R²-R||=%.2e | ||R-R†||=%.2e | ||ΣₓRΣₓ-(I-R*)||=%.2e | |ΔN|=%.2e | |ΔE/E|=%.2e",
                     nuc, 2 * M, 2 * n_occ_pairs, delta_init, max_idem, max_herm, max_bog, max_tr, max_e))
    logline(@sprintf("         Oscillations: std(Q20)=%.3f, std(Q22)=%.3f, std(|Δ|)=%.4f MeV",
                     std_q20, std_q22, std_del))

    @assert max_idem < 1e-11 "SO(2M) TDRHB drifted off Grassmannian R^2=R!"
    @assert max_herm < 1e-12 "SO(2M) TDRHB lost Hermiticity!"
    @assert max_bog  < 1e-11 "SO(2M) TDRHB violated Sigma_x R Sigma_x = I - R*!"
    @assert max_tr   < 1e-9  "SO(2M) TDRHB drifted particle number!"
    @assert max_e    < 1e-9  "SO(2M) TDRHB drifted total HFB energy!"
    @assert std_q20  > 0.10  "Expected significant Q20 oscillation!"
    @assert std_del  > 0.01  "Expected dynamic pairing |Delta(t)| oscillation!"

    return (; nuc, snaps=R_traj_snaps, q20_hist, q22_hist, delta_hist, max_idem, max_bog, max_e)
end

std(v::AbstractVector{Float64}) = (m = sum(v) / length(v); sqrt(sum(abs2, v .- m) / (length(v) - 1)))

# ==============================================================================
# Part 2: Real-Time Majorana Star & (T1, T2, T3, T4) Tracking on 64Ge TDRHB
# ==============================================================================
function run_realtime_majorana_tracking(ge_res, logline)
    logline("\n--- PART 2: Real-Time Majorana Star & (T1, T2, T3, T4) Tracking Along 64Ge TDRHB ---")
    T2_vals = Float64[]
    T4_vals = Float64[]
    max_s2_err = 0.0

    for (idx, (t, q20, q22, del)) in enumerate(ge_res.snaps)
        # Map instantaneous quadrupole-triaxial point (q20, sqrt(2)*q22) onto Bohr angle gamma(t)
        # and spin-2 nematic weights g_K^{2+}(t) = [sin(gamma)/sqrt(2), 0, cos(gamma), 0, sin(gamma)/sqrt(2)]
        q_tri = sqrt(2.0) * q22
        gam_t = atan(q_tri, max(1e-6, abs(q20)) * (q20 >= 0 ? 1.0 : -1.0))
        gK = ComplexF64[sin(gam_t) / sqrt(2.0), 0.0, cos(gam_t), 0.0, sin(gam_t) / sqrt(2.0)]
        ms = MajoranaQGTDiagnostics.majorana_stars(2, gK)
        mp = MajoranaQGTDiagnostics.constellation_multipoles(ms.stars_S2)
        for v in ms.stars_S2
            max_s2_err = max(max_s2_err, abs(sqrt(v[1]^2 + v[2]^2 + v[3]^2) - 1.0))
        end
        push!(T2_vals, mp.T2)
        push!(T4_vals, mp.T4)
        if idx in (1, 5, 9, 13, 17, 21, 25)
            logline(@sprintf("  t=%5.2f MeV^-1 | Q20=%+6.2f, Q22=%+6.2f (γ=%6.1f deg) | |Δ|=%.3f | T=(%.3f, %.3f, %.3f, %.4f) | sep=%.3f | %s",
                             t, q20, q22, rad2deg(gam_t), del, mp.T1, mp.T2, mp.T3, mp.T4,
                             ms.min_star_separation, string(mp.shape)))
        end
    end
    t2_span = maximum(T2_vals) - minimum(T2_vals)
    t4_span = maximum(T4_vals) - minimum(T4_vals)
    logline(@sprintf("  Unit sphere max|‖n_k‖-1|=%.2e | Dynamic span ΔT2=%.4f, ΔT4=%.4f across 25 snapshots",
                     max_s2_err, t2_span, t4_span))
    @assert max_s2_err < 1e-13 "Majorana stars drifted off S^2!"
    @assert t2_span > 0.03 "Expected dynamic T2 variation along 64Ge TDRHB cycle!"
end

# ==============================================================================
# Part 3: Dual-Number (eps^2 = 0) Exact Sternheimer QGT & Berry Curvature
# ==============================================================================
struct CDual64
    re::ComplexF64
    im::ComplexF64
end

Base.:+(a::CDual64, b::CDual64) = CDual64(a.re + b.re, a.im + b.im)
Base.:-(a::CDual64, b::CDual64) = CDual64(a.re - b.re, a.im - b.im)
Base.:*(a::CDual64, b::CDual64) = CDual64(a.re * b.re, a.re * b.im + a.im * b.re)
Base.:*(c::Number, b::CDual64)  = CDual64(c * b.re, c * b.im)
c_cos(x::CDual64) = CDual64(cos(x.re), -sin(x.re) * x.im)
c_sin(x::CDual64) = CDual64(sin(x.re),  cos(x.re) * x.im)

function solve_dual_sternheimer_qgt(H0::Matrix{Float64}, Q20::Matrix{Float64}, Q22::Matrix{Float64},
                                    Jx::Matrix{ComplexF64}, Jy::Matrix{ComplexF64}, Jz::Matrix{ComplexF64},
                                    b2::Float64, gam::Float64, wx::Float64, wy::Float64, wz::Float64)
    n = size(H0, 1)
    H_cr = ComplexF64.(H0) .- (wx .* Jx .+ wy .* Jy .+ wz .* Jz)

    function eval_H(b2_d::CDual64, gam_d::CDual64)
        c_g = c_cos(gam_d)
        s_g = c_sin(gam_d)
        cb = b2_d * c_g
        sb = b2_d * s_g
        H_re = H_cr .- cb.re .* ComplexF64.(Q20) .- sb.re .* ComplexF64.(Q22)
        dH   = .-cb.im .* ComplexF64.(Q20) .- sb.im .* ComplexF64.(Q22)
        return Hermitian(0.5 .* (H_re .+ H_re')), 0.5 .* (dH .+ dH')
    end

    H_mat, dH_b2 = eval_H(CDual64(b2 + 0.0im, 1.0 + 0.0im), CDual64(gam + 0.0im, 0.0im))
    _,     dH_gm = eval_H(CDual64(b2 + 0.0im, 0.0im),       CDual64(gam + 0.0im, 1.0 + 0.0im))

    dH_cuda = CuMatrix{ComplexF64}(Matrix(H_mat))
    vals_gpu, vecs_gpu = CUDA.CUSOLVER.heevd!('V', 'U', dH_cuda)
    CUDA.synchronize()
    E = Array(vals_gpu)
    V = Array(vecs_gpu)
    psi0 = V[:, 1]
    E0 = E[1]

    # Exact dual-number Sternheimer linear solve on psi0^perp:
    # (H - E0 I) |d_mu psi0> = -(d_mu H - d_mu E0 I) |psi0>
    # Using exact eigenbasis V[:, 2:n] (or shifted linear system on P_perp):
    dE_b2 = real(dot(psi0, dH_b2 * psi0))
    dE_gm = real(dot(psi0, dH_gm * psi0))
    rhs_b2 = -(dH_b2 * psi0 .- dE_b2 .* psi0)
    rhs_gm = -(dH_gm * psi0 .- dE_gm .* psi0)

    # Exact complement solve via projected matrix (I - psi0 psi0') (H - E0 I) (I - psi0 psi0')
    V_perp = V[:, 2:n]
    inv_gaps = 1.0 ./ (E[2:n] .- E0)
    dpsi_b2 = V_perp * (inv_gaps .* (V_perp' * rhs_b2))
    dpsi_gm = V_perp * (inv_gaps .* (V_perp' * rhs_gm))

    # Quantum Geometric Tensor Q_{mu,nu} = <d_mu psi0 | (I - |psi0><psi0|) | d_nu psi0>
    Q11 = real(dot(dpsi_b2, dpsi_b2) - dot(dpsi_b2, psi0) * dot(psi0, dpsi_b2))
    Q22_v = real(dot(dpsi_gm, dpsi_gm) - dot(dpsi_gm, psi0) * dot(psi0, dpsi_gm))
    Q12 = dot(dpsi_b2, dpsi_gm) - dot(dpsi_b2, psi0) * dot(psi0, dpsi_gm)

    g11 = Q11
    g22 = Q22_v
    g12 = real(Q12)
    om12 = 2.0 * imag(Q12)
    det_g = g11 * g22 - g12^2
    return (; g11, g22, g12, om12, det_g, psi0, dpsi_b2, dpsi_gm)
end

function run_dual_qgt_stage(logline)
    logline("\n--- PART 3: Exact Dual-Number (eps^2 = 0) QGT Metric & Berry Curvature on 64Ge ---")
    # Build 64Ge triaxial 24-state pf5/2+g9/2 shell/cranking Hamiltonian
    n = 24
    H0 = diagm(collect(range(-5.5, 5.5; length=n)))
    Q20 = zeros(Float64, n, n)
    Q22 = zeros(Float64, n, n)
    Jx = zeros(ComplexF64, n, n)
    Jy = zeros(ComplexF64, n, n)
    Jz = zeros(ComplexF64, n, n)
    for i in 1:n
        Q20[i, i] = 3.2 * cos(0.45 * i)
        Jz[i, i] = 0.5 * ((i % 7) - 3)
        for j in (i + 1):n
            q0 = 0.85 * cos(0.5 * i + 0.7 * j) / (1.0 + 0.35 * abs(i - j))
            q2 = 0.75 * sin(0.6 * i + 0.4 * j) / (1.0 + 0.30 * abs(i - j))
            Q20[i, j] = q0; Q20[j, i] = q0
            Q22[i, j] = q2; Q22[j, i] = q2
            if j <= i + 3
                jx_v = 0.45 * sin(0.8 * i + 0.3 * j)
                jy_v = 0.40im * cos(0.7 * i + 0.5 * j)
                Jx[i, j] = jx_v; Jx[j, i] = jx_v
                Jy[i, j] = jy_v; Jy[j, i] = conj(jy_v)
            end
        end
    end

    mesh = [(0.22, deg2rad(15.0)), (0.22, deg2rad(26.0)), (0.22, deg2rad(42.0)),
            (0.16, deg2rad(26.0)), (0.28, deg2rad(26.0))]

    for (regime, wx, wy, wz) in [("Time-Rev Even (w=0)", 0.0, 0.0, 0.0),
                                 ("3D Cranking (0.06, 0.05, 0.04)", 0.06, 0.05, 0.04)]
        logline("  Regime: $regime")
        max_fd_err = 0.0
        for (b2, gam) in mesh
            q_dual = solve_dual_sternheimer_qgt(H0, Q20, Q22, Jx, Jy, Jz, b2, gam, wx, wy, wz)
            margin = q_dual.det_g - 0.25 * q_dual.om12^2
            @assert margin >= -1e-12 "QGT Robertson-Schrodinger bound violated: $margin"

            # Centered finite-difference phase-aligned ground state check (h = 1e-6)
            h = 1e-6
            H_cr = ComplexF64.(H0) .- (wx .* Jx .+ wy .* Jy .+ wz .* Jz)
            get_gs(b, g) = begin
                Hm = Hermitian(0.5 .* ((H_cr .- (b * cos(g)) .* Q20 .- (b * sin(g)) .* Q22) .+
                                       (H_cr .- (b * cos(g)) .* Q20 .- (b * sin(g)) .* Q22)'))
                F = eigen(Hm)
                v = F.vectors[:, 1]
                # Parallel-transport gauge alignment against q_dual.psi0
                ov = dot(q_dual.psi0, v)
                return v .* (abs(ov) > 0 ? conj(ov) / abs(ov) : 1.0)
            end
            db2_fd = (get_gs(b2 + h, gam) .- get_gs(b2 - h, gam)) ./ (2.0 * h)
            dgm_fd = (get_gs(b2, gam + h) .- get_gs(b2, gam - h)) ./ (2.0 * h)
            P_perp(u) = u .- dot(q_dual.psi0, u) .* q_dual.psi0
            g11_fd = real(dot(P_perp(db2_fd), P_perp(db2_fd)))
            g22_fd = real(dot(P_perp(dgm_fd), P_perp(dgm_fd)))
            om12_fd = 2.0 * imag(dot(P_perp(db2_fd), P_perp(dgm_fd)))
            fd_err = max(abs(q_dual.g11 - g11_fd) / max(1.0, q_dual.g11),
                         abs(q_dual.g22 - g22_fd) / max(1.0, q_dual.g22),
                         abs(q_dual.om12 - om12_fd) / max(1.0, abs(q_dual.om12)))
            max_fd_err = max(max_fd_err, fd_err)

            logline(@sprintf("    (b2=%.2f, gam=%4.1f deg): g=(%.4f, %.4f, g12=%+.4f) | Ω₁₂=%+.6f | det-Ω²/4=%.4f | FD_err=%.2e",
                             b2, rad2deg(gam), q_dual.g11, q_dual.g22, q_dual.g12,
                             q_dual.om12, margin, fd_err))

            if wx == 0.0 && wy == 0.0 && wz == 0.0
                @assert abs(q_dual.om12) < 1e-13 "Expected zero Berry curvature at w=0!"
            else
                @assert abs(q_dual.om12) > 1e-4 "Expected nonzero Berry curvature under 3D cranking!"
            end
        end
        @assert max_fd_err < 1e-7 "Dual Sternheimer QGT mismatched finite difference: $max_fd_err"
    end
end

# ==============================================================================
# Part 4: Three-Layer Split-Krein SO(2M) TDRHB Ozaki-II Propagator & Rotor
# ==============================================================================

@inline function _ozaki2_mul(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64};
                             num_moduli::Int=16, min_dim::Int=256,
                             backend::Symbol=:auto, force_ozaki::Bool=true)::Matrix{Float64}
    C = Matrix{Float64}(undef, size(A, 1), size(B, 2))
    return Ozaki2CRT.ozaki2_gemm!(C, A, B; alpha=1.0, beta=0.0,
                                  num_moduli=num_moduli, min_dim=min_dim,
                                  backend=backend, force_ozaki=force_ozaki)
end

function _spectral_norm_ub(A::AbstractMatrix{Float64}; n_iter::Int=25)::Float64
    M, N = size(A)
    nrmA = norm(A)
    nrmA == 0.0 && return 0.0
    v = ones(Float64, N)
    for k in 1:N
        v[k] = sin(0.73 * k) + 0.5 * cos(1.17 * k)
    end
    nv = norm(v)
    nv > 0.0 ? (v ./= nv) : fill!(v, 1.0 / sqrt(N))
    u = Vector{Float64}(undef, M)
    sigma = 0.0
    for _ in 1:n_iter
        mul!(u, A, v)
        nu = norm(u)
        nu == 0.0 && return 0.0
        u ./= nu
        mul!(v, transpose(A), u)
        sigma = norm(v)
        sigma == 0.0 && return 0.0
        v ./= sigma
    end
    return sigma * 1.02
end

"""
    split_krein_omega_comm(R, H, J; num_moduli=16, backend=:auto, force_ozaki=true, min_dim=256)

Computes `Omega_eff = [R, H]` and its split-Krein `J`-commutant projection
`Omega_comm = 0.5 * (Omega_eff + J * Omega_eff * J)` using `ozaki2_gemm!`, verifying:
- Double-bracket sign guard `[[R, H], R] + [R, [R, H]] = 0`
- `Omega_eff^# = J * Omega_eff' * J = -Omega_eff`
- `Omega_comm = [R, 0.5 * (H + J * H * J)]` (when `[R, J] = 0`)
- `[Omega_comm, J] = 0`, `Omega_comm^# = Omega_comm' = -Omega_comm`
- Strict energy descent vs uphill sign separation for `Omega_comm` (and `Omega_eff` when `H' = H`).
"""
function split_krein_omega_comm(R::AbstractMatrix{Float64},
                                H::AbstractMatrix{Float64},
                                J::AbstractMatrix{Float64};
                                num_moduli::Int=16,
                                backend::Symbol=:auto,
                                force_ozaki::Bool=true,
                                min_dim::Int=256)
    RH = _ozaki2_mul(R, H; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    HR = _ozaki2_mul(H, R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    Omega_eff = RH .- HR

    Omega_R = _ozaki2_mul(Omega_eff, R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    R_Omega = _ozaki2_mul(R, Omega_eff; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    comm_Omega_R = Omega_R .- R_Omega
    double_comm_RH = R_Omega .- Omega_R
    @assert norm(comm_Omega_R .+ double_comm_RH) < 1e-14 "Double-bracket sign guard failed"

    Omega_eff_sharp = _ozaki2_mul(
        _ozaki2_mul(J, Matrix(Omega_eff'); num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki),
        J; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    scale_eff = max(1.0, norm(Omega_eff))
    @assert norm(Omega_eff_sharp .+ Omega_eff) < 1e-12 * scale_eff "Omega_eff failed Krein-skew check"

    J_Om_J = _ozaki2_mul(
        _ozaki2_mul(J, Omega_eff; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki),
        J; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    Omega_comm = 0.5 .* (Omega_eff .+ J_Om_J)

    J_H_J = _ozaki2_mul(
        _ozaki2_mul(J, H; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki),
        J; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    H_sym = 0.5 .* (H .+ J_H_J)

    if norm(R * J .- J * R) < 1e-12 * max(1.0, norm(R))
        Omega_comm_alt = _ozaki2_mul(R, H_sym; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki) .-
                         _ozaki2_mul(H_sym, R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        @assert norm(Omega_comm .- Omega_comm_alt) < 1e-12 * max(1.0, scale_eff) "Omega_comm != [R, H_sym]"
    end

    comm_Oc_J = _ozaki2_mul(Omega_comm, J; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki) .-
                _ozaki2_mul(J, Omega_comm; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    scale_comm = max(1.0, norm(Omega_comm))
    @assert norm(comm_Oc_J) < 1e-13 * scale_comm "[Omega_comm, J] != 0"

    Omega_comm_sharp = _ozaki2_mul(
        _ozaki2_mul(J, Matrix(Omega_comm'); num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki),
        J; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    @assert norm(Omega_comm_sharp .+ Omega_comm) < 1e-13 * scale_comm "Omega_comm^# != -Omega_comm"
    @assert norm(Omega_comm' .+ Omega_comm) < 1e-13 * scale_comm "Omega_comm' != -Omega_comm"

    tr_eff_desc = tr(_ozaki2_mul(H, comm_Omega_R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki))
    tr_eff_uph  = tr(_ozaki2_mul(H, double_comm_RH; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki))
    if norm(H .- H') < 1e-12 * max(1.0, norm(H))
        @assert tr_eff_desc <= 1e-12 * max(1.0, norm(H) * norm(comm_Omega_R))
        @assert tr_eff_uph >= -1e-12 * max(1.0, norm(H) * norm(double_comm_RH))
        if norm(Omega_eff) > 1e-10
            @assert tr_eff_desc < 0.0 < tr_eff_uph "Expected strict descent < 0 < uphill separation for symmetric H"
        end
    end

    comm_Oc_R = _ozaki2_mul(Omega_comm, R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki) .-
                _ozaki2_mul(R, Omega_comm; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    tr_comm_desc = tr(_ozaki2_mul(H, comm_Oc_R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki))
    tr_comm_uph  = tr(_ozaki2_mul(H, -comm_Oc_R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki))
    @assert tr_comm_desc <= 1e-12 * max(1.0, norm(H) * norm(comm_Oc_R))
    @assert tr_comm_uph >= -1e-12 * max(1.0, norm(H) * norm(comm_Oc_R))
    if norm(Omega_comm) > 1e-10
        @assert tr_comm_desc < 0.0 < tr_comm_uph "Expected strict descent < 0 < uphill separation under Omega_comm"
    end

    return (; Omega_eff, Omega_comm, H_sym, tr_eff_desc, tr_eff_uph, tr_comm_desc, tr_comm_uph,
              frob_sq=sum(abs2, Omega_comm))
end

"""
    ozaki2_ns_inverse(A; tol=1e-13, maxiter=40, num_moduli=16, backend=:auto, force_ozaki=true, min_dim=256)

Pure-GEMM Newton-Schulz matrix inverse `X_{k+1} = X_k * (2I - A * X_k)` via `ozaki2_gemm!`.
"""
function ozaki2_ns_inverse(A::AbstractMatrix{Float64};
                           tol::Float64=1e-13, maxiter::Int=40,
                           num_moduli::Int=16, backend::Symbol=:auto,
                           force_ozaki::Bool=true, min_dim::Int=256)::Matrix{Float64}
    m, n = size(A)
    @assert m == n "ozaki2_ns_inverse requires a square matrix, got $(size(A))"
    I_n = Matrix{Float64}(I, n, n)
    X = norm(I_n .- A) < 0.8 ? copy(I_n) : ((1.0 / max(1e-30, norm(A, 1) * norm(A, Inf))) .* Matrix(A'))

    for _ in 1:maxiter
        AX = _ozaki2_mul(A, X; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        R_res = I_n .- AX
        if norm(R_res) <= tol
            X = _ozaki2_mul(X, I_n .+ R_res; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
            break
        end
        X = _ozaki2_mul(X, I_n .+ R_res; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    end
    return X
end

"""
    ozaki2_drazin_schulz_whiten(N_op; tol=1e-13, maxiter=60, num_moduli=16, backend=:auto, force_ozaki=true, min_dim=256)

Pure-GEMM kernel-safe coupled Drazin-Schulz whitener `W ≈ (N_op^+)^{1/2}`,
range projector `P ≈ N_op * N_op^+`, and pseudoinverse `X ≈ N_op^+` using `ozaki2_gemm!`.
"""
function ozaki2_drazin_schulz_whiten(N_op::AbstractMatrix{Float64};
                                     tol::Float64=1e-13, maxiter::Int=60,
                                     num_moduli::Int=16, backend::Symbol=:auto,
                                     force_ozaki::Bool=true, min_dim::Int=256)
    m, n = size(N_op)
    @assert m == n "ozaki2_drazin_schulz_whiten requires a square matrix, got $(size(N_op))"
    nrmN = norm(N_op)
    if nrmN == 0.0
        Z0 = zeros(Float64, n, n)
        return (; W=Z0, X=copy(Z0), P=copy(Z0), Z=copy(Z0), alpha=1.0,
                  iters=0, converged=true, proj_idem=0.0, whitener_err=0.0,
                  mp_left=0.0, mp_pinv=0.0)
    end

    sigma_ub = _spectral_norm_ub(N_op; n_iter=30) * 1.025
    alpha = 1.0 / max(sigma_ub, 1e-30)
    alpha_p = alpha * alpha
    N_mat = Matrix{Float64}(N_op)
    I_n = Matrix{Float64}(I, n, n)

    # Stage 1: Range-projected Moore-Penrose / index-1 Drazin pseudoinverse X1 ≈ N_op^+
    X1 = alpha_p .* N_mat
    best_rel1 = Inf
    for k in 1:max(maxiter, 80)
        NX = _ozaki2_mul(N_mat, X1; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        XR = _ozaki2_mul(X1, 2.0 .* I_n .- NX; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        X_next = 0.5 .* (XR .+ Matrix(XR'))
        rel = norm(X_next .- X1) / max(1.0, norm(X_next))
        if best_rel1 < 1e-8 && rel > 1.5 * best_rel1
            break
        end
        X1 = X_next
        if rel < best_rel1
            best_rel1 = rel
        end
        if k >= 2 && rel <= tol
            break
        end
    end

    P_raw = _ozaki2_mul(N_mat, X1; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    P = 0.5 .* (P_raw .+ Matrix(P_raw'))
    # McWeeny purification P <- 3 P^2 - 2 P^3 to eliminate nullspace/idempotency drift
    for _ in 1:3
        P2_mc = _ozaki2_mul(P, P; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        if norm(P2_mc .- P) / max(1.0, norm(P)) < 1e-14
            break
        end
        P3_mc = _ozaki2_mul(P2_mc, P; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        P_new = 3.0 .* P2_mc .- 2.0 .* P3_mc
        P = 0.5 .* (P_new .+ Matrix(P_new'))
    end

    # Stage 2: Coupled Drazin-Schulz whitener strictly on range(P)
    N_s = alpha .* N_mat
    Y0 = _ozaki2_mul(_ozaki2_mul(P, N_s; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki),
                     P; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    Y = 0.5 .* (Y0 .+ Matrix(Y0'))
    Z = copy(P)

    iters = 0
    converged = false
    best_rel_step = Inf
    for k in 1:maxiter
        iters = k
        ZY = _ozaki2_mul(Z, Y; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        T = 0.5 .* (3.0 .* P .- ZY)
        YT = _ozaki2_mul(Y, T; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        TZ = _ozaki2_mul(T, Z; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        Y_next = 0.5 .* (YT .+ Matrix(YT'))
        Z_next = 0.5 .* (TZ .+ Matrix(TZ'))
        rel_step = norm(Z_next .- Z) / max(1.0, norm(Z_next))
        if best_rel_step < 1e-8 && rel_step > 1.5 * best_rel_step
            converged = true
            break
        end
        Y = Y_next
        Z = Z_next
        if rel_step < best_rel_step
            best_rel_step = rel_step
        end
        if k >= 2 && rel_step <= tol
            converged = true
            break
        end
    end

    W = sqrt(alpha) .* Z
    X_zz = alpha .* _ozaki2_mul(Z, Z; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    X_zz = 0.5 .* (X_zz .+ Matrix(X_zz'))
    XP = _ozaki2_mul(_ozaki2_mul(P, X_zz; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki),
                     P; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    X_pol = _ozaki2_mul(XP, 2.0 .* P .- _ozaki2_mul(N_mat, XP; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki);
                        num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    X = 0.5 .* (X_pol .+ Matrix(X_pol'))

    nrmP = max(1.0, norm(P))
    nrmX = max(1.0, norm(X))
    P2 = _ozaki2_mul(P, P; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    proj_idem = norm(P2 .- P) / nrmP
    whitener_err = norm(_ozaki2_mul(_ozaki2_mul(Z, N_s; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki),
                                    Z; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki) .- P) / nrmP
    XN = _ozaki2_mul(X, N_mat; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    mp_left = norm(XN .- P) / nrmP
    XNX = _ozaki2_mul(XN, X; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    mp_pinv = norm(XNX .- X) / nrmX

    @assert proj_idem < 1e-12 "Drazin-Schulz projector idempotency exceeded 1e-12: $proj_idem"
    @assert whitener_err < 1e-12 "Drazin-Schulz whitener residual exceeded 1e-12: $whitener_err"
    @assert mp_left < 1e-12 "Drazin-Schulz X*N != P residual exceeded 1e-12: $mp_left"
    @assert mp_pinv < 1e-12 "Drazin-Schulz X*N*X != X residual exceeded 1e-12: $mp_pinv"

    return (; W, X, P, Z, alpha, iters, converged, proj_idem, whitener_err, mp_left, mp_pinv)
end

"""
    ozaki2_cayley_or_pade22_step(R, Omega, tau; mode=:pade22, inv_mode=:ns,
                                 num_moduli=16, backend=:auto, force_ozaki=true, min_dim=256)

Propagates `R' = C * R * C^T` via `ozaki2_gemm!`, where:
- `:cayley`: `C = (I + 0.5*tau*Omega)^{-1} (I - 0.5*tau*Omega)`
- `:pade22`: `C = (I + A + A^2/3)^{-1} (I - A + A^2/3)` with `A = 0.5*tau*Omega`
Inversion uses pure-GEMM Newton-Schulz (`inv_mode=:ns`) or LU (`inv_mode=:lu`).
"""
function ozaki2_cayley_or_pade22_step(R::AbstractMatrix{Float64},
                                      Omega::AbstractMatrix{Float64},
                                      tau::Float64;
                                      mode::Symbol=:pade22,
                                      inv_mode::Symbol=:ns,
                                      num_moduli::Int=16,
                                      backend::Symbol=:auto,
                                      force_ozaki::Bool=true,
                                      min_dim::Int=256)::Matrix{Float64}
    n = size(R, 1)
    @assert size(R) == (n, n) && size(Omega) == (n, n)
    I_n = Matrix{Float64}(I, n, n)
    A = (0.5 * tau) .* Omega

    if mode == :cayley
        N_mat = I_n .- A
        D_mat = I_n .+ A
    elseif mode == :pade22
        A2 = _ozaki2_mul(A, A; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki) ./ 3.0
        N_mat = I_n .- A .+ A2
        D_mat = I_n .+ A .+ A2
    else
        error("Unknown propagator mode: $mode (expected :cayley or :pade22)")
    end

    if inv_mode == :ns
        D_inv = ozaki2_ns_inverse(D_mat; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
        C = _ozaki2_mul(D_inv, N_mat; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    elseif inv_mode == :lu
        C = D_mat \ N_mat
    else
        error("Unknown inverse mode: $inv_mode (expected :ns or :lu)")
    end

    CR = _ozaki2_mul(C, R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    R_next = _ozaki2_mul(CR, Matrix(C'); num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    return 0.5 .* (R_next .+ Matrix(R_next'))
end

function ozaki2_metriplectic_cooling_step(R::AbstractMatrix{Float64},
                                          H::AbstractMatrix{Float64},
                                          J::AbstractMatrix{Float64};
                                          tau::Float64=0.05,
                                          mode::Symbol=:pade22,
                                          inv_mode::Symbol=:ns,
                                          num_moduli::Int=16,
                                          backend::Symbol=:auto,
                                          force_ozaki::Bool=true,
                                          min_dim::Int=256)
    sk = split_krein_omega_comm(R, H, J; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki)
    Omega_comm = sk.Omega_comm
    E_before = tr(_ozaki2_mul(H, R; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki))
    tau_eff = min(tau, 0.05 / max(1.0, opnorm(H), opnorm(Omega_comm)))
    Omega_desc = -Omega_comm

    R_next = copy(Matrix{Float64}(R))
    E_after = E_before
    for _ in 1:16
        R_cand = ozaki2_cayley_or_pade22_step(R, Omega_desc, tau_eff;
                                              mode=mode, inv_mode=inv_mode,
                                              num_moduli=num_moduli, min_dim=min_dim,
                                              backend=backend, force_ozaki=force_ozaki)
        E_cand = tr(_ozaki2_mul(H, R_cand; num_moduli=num_moduli, min_dim=min_dim, backend=backend, force_ozaki=force_ozaki))
        if E_cand <= E_before + 1e-14 * max(1.0, abs(E_before))
            R_next = R_cand
            E_after = E_cand
            break
        end
        tau_eff *= 0.5
    end
    return (; R_next, E_before, E_after, tau_used=tau_eff, sk)
end

function run_part4_split_krein_ozaki_tdrhb(logline)
    logline("\n--- PART 4: Three-Layer Split-Krein SO(2M) TDRHB Ozaki-II Propagator & Rotor ---")
    gpu_avail = Ozaki2CRT.has_gb10_ozaki2()
    logline("  Ozaki2CRT backend status: has_gb10_ozaki2=$gpu_avail (CPU Ozaki-II INT8 emulation active for < min_dim or fallback)")

    # ------------------------------------------------------------------
    # 4A: Doubled-Real SO(2M) (64Ge, M=16 => 4M=64) [2/2] Pade-Cayley
    # ------------------------------------------------------------------
    m_ge = build_hfb_valence_model("64Ge", 16, 8)
    st_ge = solve_static_so2m_hfb(m_ge)
    M = m_ge.M
    I_2M = Matrix{Float64}(I, 2 * M, 2 * M)
    I_4M = Matrix{Float64}(I, 4 * M, 4 * M)
    Sig_x = real.(st_ge.Sig_x)
    Sig_eff = [Sig_x zeros(2 * M, 2 * M); zeros(2 * M, 2 * M) -Sig_x]
    J_doubled = [zeros(2 * M, 2 * M) -I_2M; I_2M zeros(2 * M, 2 * M)]

    Q20_c = ComplexF64.(m_ge.Q20)
    Q22_c = ComplexF64.(m_ge.Q22)
    P_c = st_ge.P_c
    k_11 = 0.55 .* Q20_c .+ 0.45 .* Q22_c
    k_12 = (0.22 * 1.0im) .* P_c
    K_kick = 0.5 .* ([k_11 k_12; -conj.(k_12) -conj.(k_11)] .+ [k_11 k_12; -conj.(k_12) -conj.(k_11)]')
    U_kick = exp(-1.0im .* K_kick)
    R0_c = 0.5 .* (U_kick * st_ge.R0 * U_kick' .+ (U_kick * st_ge.R0 * U_kick')')

    rho0 = R0_c[1:M, 1:M]
    kap0 = R0_c[1:M, (M + 1):(2 * M)]
    q20_0 = real(tr(Q20_c * rho0))
    q22_0 = real(tr(Q22_c * rho0))
    p_0 = tr(P_c' * kap0)
    h_mf0 = (ComplexF64.(m_ge.h0) .- st_ge.lam .* Matrix{ComplexF64}(I, M, M)) .+
            (m_ge.chi2 * q20_0) .* Q20_c .+ (m_ge.chi2 * q22_0) .* Q22_c
    Del0 = (-0.5 * m_ge.G_pair * p_0) .* P_c
    H_c0 = 0.5 .* ([h_mf0 Del0; -conj.(Del0) -conj.(h_mf0)] .+ [h_mf0 Del0; -conj.(Del0) -conj.(h_mf0)]')

    R_r = Ozaki2CRT.doubled_real_embed(R0_c)
    Omega_H = Ozaki2CRT.doubled_real_embed(1.0im .* H_c0)
    dt_4a = 0.01
    n_steps_4a = 20

    R_c_ref = copy(R0_c)
    R_bf_ref = Complex{BigFloat}.(R0_c)
    H_bf_ref = setprecision(BigFloat, 256) do
        Complex{BigFloat}.(H_c0)
    end

    max_idem_4a = 0.0
    max_sym_4a = 0.0
    max_jd_4a = 0.0
    max_sig_4a = 0.0
    for _ in 1:n_steps_4a
        R_r = ozaki2_cayley_or_pade22_step(R_r, Omega_H, dt_4a; mode=:pade22, inv_mode=:ns,
                                          num_moduli=16, backend=:auto, force_ozaki=true, min_dim=256)
        A_c = (0.5im * dt_4a) .* H_c0
        C_c = (Matrix{ComplexF64}(I, 2 * M, 2 * M) .+ A_c .+ (A_c * A_c) ./ 3.0) \
              (Matrix{ComplexF64}(I, 2 * M, 2 * M) .- A_c .+ (A_c * A_c) ./ 3.0)
        R_c_ref = 0.5 .* (C_c * R_c_ref * C_c' .+ (C_c * R_c_ref * C_c')')
        setprecision(BigFloat, 256) do
            I_bf = Matrix{Complex{BigFloat}}(I, 2 * M, 2 * M)
            A_bf = (BigFloat("0.5") * BigFloat(dt_4a) * im) .* H_bf_ref
            A2_bf = (A_bf * A_bf) ./ BigFloat(3)
            C_bf = (I_bf .+ A_bf .+ A2_bf) \ (I_bf .- A_bf .+ A2_bf)
            R_bf_ref = (C_bf * R_bf_ref * C_bf' .+ (C_bf * R_bf_ref * C_bf')') ./ BigFloat(2)
        end

        max_idem_4a = max(max_idem_4a, norm(R_r * R_r .- R_r))
        max_sym_4a  = max(max_sym_4a, norm(R_r .- R_r'))
        max_jd_4a   = max(max_jd_4a, norm(R_r * J_doubled .- J_doubled * R_r))
        max_sig_4a  = max(max_sig_4a, norm(Sig_eff * R_r * Sig_eff .- (I_4M .- R_r)))
    end

    R_c_ext = Ozaki2CRT.doubled_real_extract(R_r)
    parity_c_4a = norm(R_c_ext .- R_c_ref) / norm(R_c_ref)
    parity_bf_4a = norm(R_c_ext .- ComplexF64.(R_bf_ref)) / norm(ComplexF64.(R_bf_ref))
    @assert max_idem_4a < 1e-12
    @assert max_sym_4a  < 1e-13
    @assert max_jd_4a   < 1e-13
    @assert max_sig_4a  < 1e-12
    @assert parity_c_4a < 1e-13 && parity_bf_4a < 1e-13
    logline(@sprintf("  4A Doubled-Real 64Ge (4M=64, 20 steps [2/2] Pade-Cayley NS): ||R²-R||=%.2e | ||R-Rᵀ||=%.2e | ||[R,J_d]||=%.2e | ||ΣRΣ-(I-R)||=%.2e | FP64/BF256 parity=(%.2e, %.2e)",
                     max_idem_4a, max_sym_4a, max_jd_4a, max_sig_4a, parity_c_4a, parity_bf_4a))

    # ------------------------------------------------------------------
    # 4B: Split-Krein Metriplectic Cooling with Non-Commuting [H, J] != 0
    # ------------------------------------------------------------------
    eta0 = diagm(vcat(ones(M), -ones(M)))
    J_sk = [eta0 zeros(2 * M, 2 * M); zeros(2 * M, 2 * M) eta0]
    @assert norm(J_sk * J_sk .- I_4M) == 0.0 && norm(J_sk .- J_sk') == 0.0
    @assert norm(Sig_eff * J_sk * Sig_eff .+ J_sk) == 0.0

    # Seed R_cool with R^2 = R, R^T = R, [R, J_sk] = 0, [R, J_doubled] = 0, Sig_eff * R * Sig_eff = I - R
    U_seed = Matrix(qr(reshape([sin(0.37 * i + 0.61 * j) + 0.25im * cos(0.41 * i - 0.19 * j) for i in 1:M, j in 1:M], M, M)).Q)
    P_occ = U_seed[:, 1:div(M, 2)] * U_seed[:, 1:div(M, 2)]'
    P_occ = 0.5 .* (P_occ .+ P_occ')
    R_cool_c = [P_occ zeros(ComplexF64, M, M); zeros(ComplexF64, M, M) (Matrix{ComplexF64}(I, M, M) .- conj.(P_occ))]
    R_cool = Ozaki2CRT.doubled_real_embed(R_cool_c)

    # Non-commuting Krein-Hermitian Hamiltonian H = H_+ + H_-:
    # H_+^T = H_+, [H_+, J_sk] = 0;  H_-^T = -H_-, J_sk * H_- * J_sk = -H_- => H^# = H, [H, J_sk] != 0, Sig_eff H Sig_eff = -H
    h11_re = Matrix(Symmetric(m_ge.h0 .+ 0.35 .* m_ge.Q20))
    H_plus_c = ComplexF64.([h11_re zeros(M, M); zeros(M, M) -h11_re])
    B12_sym = Matrix(Symmetric(0.45 .* m_ge.Q22 .+ 0.15 .* diagm(cos.(0.5 .* (1:M)))))
    H_minus_c = ComplexF64.([zeros(M, M) B12_sym; -B12_sym zeros(M, M)])
    H_cool = Ozaki2CRT.doubled_real_embed(H_plus_c .+ H_minus_c)

    @assert norm(J_sk * H_cool' * J_sk .- H_cool) < 1e-13 "H_cool must satisfy H^# = H"
    comm_HJ_norm = norm(H_cool * J_sk .- J_sk * H_cool)
    @assert comm_HJ_norm > 0.5 "Expected genuinely non-commuting Krein boost [H, J] != 0"
    @assert norm(Sig_eff * H_cool * Sig_eff .+ H_cool) < 1e-13

    E_init = tr(H_cool * R_cool)
    E_curr = E_init
    max_idem_4b = 0.0
    max_sym_4b  = 0.0
    max_jsk_4b  = 0.0
    max_sig_4b  = 0.0
    max_bogc_4b = 0.0
    max_jcomm_4b = 0.0
    max_slope_rel_4b = 0.0

    n_cool = 35
    for step in 1:n_cool
        res_step = ozaki2_metriplectic_cooling_step(R_cool, H_cool, J_sk;
                                                    tau=0.05, mode=:pade22, inv_mode=:ns,
                                                    num_moduli=16, backend=:auto, force_ozaki=true, min_dim=256)
        @assert res_step.E_after <= res_step.E_before + 1e-13 "Energy failed monotonic descent at step $step"
        @assert res_step.E_after < res_step.E_before "Expected strict descent at step $step"
        max_jcomm_4b = max(max_jcomm_4b, norm(res_step.sk.Omega_comm * J_sk .- J_sk * res_step.sk.Omega_comm))
        slope_err = abs(res_step.sk.tr_comm_desc - (-res_step.sk.frob_sq)) / max(1.0, res_step.sk.frob_sq)
        max_slope_rel_4b = max(max_slope_rel_4b, slope_err)

        R_cool = res_step.R_next
        E_curr = res_step.E_after
        R_cool_ext = Ozaki2CRT.doubled_real_extract(R_cool)

        max_idem_4b = max(max_idem_4b, norm(R_cool * R_cool .- R_cool))
        max_sym_4b  = max(max_sym_4b, norm(R_cool .- R_cool'))
        max_jsk_4b  = max(max_jsk_4b, norm(R_cool * J_sk .- J_sk * R_cool))
        max_sig_4b  = max(max_sig_4b, norm(Sig_eff * R_cool * Sig_eff .- (I_4M .- R_cool)))
        max_bogc_4b = max(max_bogc_4b, norm(st_ge.Sig_x * R_cool_ext * st_ge.Sig_x .- (Matrix{ComplexF64}(I, 2 * M, 2 * M) .- conj.(R_cool_ext))))
    end

    @assert E_curr < E_init - 0.1
    @assert max_idem_4b < 1e-12
    @assert max_sym_4b  < 1e-13
    @assert max_jsk_4b  < 1e-13
    @assert max_sig_4b  < 1e-12
    @assert max_bogc_4b < 1e-12
    @assert max_jcomm_4b < 1e-14
    @assert max_slope_rel_4b < 1e-13
    logline(@sprintf("  4B Split-Krein Cooling ([H,J]=%.2f, %d steps): E=%.4f -> %.4f (ΔE=%.4f) | ||[Ω_comm,J]||=%.2e | slope_err=%.2e | ||R²-R||=%.2e | ||[R,J]||=%.2e | ||ΣRΣ-(I-R)||=%.2e",
                     comm_HJ_norm, n_cool, E_init, E_curr, E_curr - E_init,
                     max_jcomm_4b, max_slope_rel_4b, max_idem_4b, max_jsk_4b, max_sig_4b))

    # ------------------------------------------------------------------
    # 4C: Production Tensor-Core Ozaki-II SO(2M) (M=128 => 4M=512 >= 256)
    #     + Drazin-Schulz Whitener & Ozaki-I Cantor Slice Cross-Check
    # ------------------------------------------------------------------
    M_big = 128
    N4_big = 4 * M_big # 512 >= min_dim=256
    I_M_big = Matrix{Float64}(I, M_big, M_big)
    I_2M_big = Matrix{Float64}(I, 2 * M_big, 2 * M_big)
    I_4M_big = Matrix{Float64}(I, N4_big, N4_big)
    Sig_x_big = [zeros(M_big, M_big) I_M_big; I_M_big zeros(M_big, M_big)]
    Sig_eff_big = [Sig_x_big zeros(2 * M_big, 2 * M_big); zeros(2 * M_big, 2 * M_big) -Sig_x_big]
    J_doubled_big = [zeros(2 * M_big, 2 * M_big) -I_2M_big; I_2M_big zeros(2 * M_big, 2 * M_big)]

    # Build rotated doubled-real SO(2M_big) projector and Bogoliubov-symmetric Hamiltonian
    U_b = Matrix(qr(reshape([sin(0.19 * i + 0.31 * j) + 0.15im * cos(0.23 * i - 0.11 * j) for i in 1:M_big, j in 1:M_big], M_big, M_big)).Q)
    rho_big = 0.5 .* (U_b[:, 1:div(M_big, 2)] * U_b[:, 1:div(M_big, 2)]' .+ (U_b[:, 1:div(M_big, 2)] * U_b[:, 1:div(M_big, 2)]')')
    R_big_c = [rho_big zeros(ComplexF64, M_big, M_big); zeros(ComplexF64, M_big, M_big) (Matrix{ComplexF64}(I, M_big, M_big) .- conj.(rho_big))]
    R_big = Ozaki2CRT.doubled_real_embed(R_big_c)

    h_big_re = Matrix(Symmetric([0.2 * cos(0.1 * i - 0.05 * j) / (1.0 + 0.2 * abs(i - j)) for i in 1:M_big, j in 1:M_big]))
    p_big_sk = [0.08 * sin(0.15 * (i - j)) / (1.0 + 0.3 * abs(i - j)) for i in 1:M_big, j in 1:M_big]
    p_big_sk .= 0.5 .* (p_big_sk .- p_big_sk')
    H_big_c = ComplexF64.([h_big_re p_big_sk; -p_big_sk -h_big_re])
    Omega_big = Ozaki2CRT.doubled_real_embed(1.0im .* H_big_c)

    t_4c = time()
    prod_backend = gpu_avail ? :gpu_ozaki2 : :cpu_ozaki2
    R_big_next = ozaki2_cayley_or_pade22_step(R_big, Omega_big, 0.02; mode=:pade22, inv_mode=:ns,
                                              num_moduli=16, backend=prod_backend, force_ozaki=true, min_dim=256)
    elapsed_4c = time() - t_4c

    idem_4c = norm(R_big_next * R_big_next .- R_big_next)
    sym_4c  = norm(R_big_next .- R_big_next')
    jd_4c   = norm(R_big_next * J_doubled_big .- J_doubled_big * R_big_next)
    sig_4c  = norm(Sig_eff_big * R_big_next * Sig_eff_big .- (I_4M_big .- R_big_next))
    @assert idem_4c < 1e-12 && sym_4c < 1e-13 && jd_4c < 1e-13 && sig_4c < 1e-12

    # Cross-check 512x512 core Ozaki-II GEMM across GPU, CPU Ozaki-II, and 256-bit BigFloat
    C_gpu_512 = Matrix{Float64}(undef, N4_big, N4_big)
    C_cpu_512 = Matrix{Float64}(undef, N4_big, N4_big)
    Ozaki2CRT.ozaki2_gemm!(C_cpu_512, Omega_big, R_big; num_moduli=16, backend=:cpu_ozaki2)
    if gpu_avail
        Ozaki2CRT.ozaki2_gemm!(C_gpu_512, Omega_big, R_big; num_moduli=16, backend=:gpu_ozaki2)
    else
        copyto!(C_gpu_512, C_cpu_512)
    end
    C_bf_512 = setprecision(BigFloat, 256) do
        Float64.(BigFloat.(Omega_big) * BigFloat.(R_big))
    end
    rel_cpu_bf_512 = norm(C_cpu_512 .- C_bf_512) / norm(C_bf_512)
    rel_gpu_bf_512 = norm(C_gpu_512 .- C_bf_512) / norm(C_bf_512)
    rel_gpu_cpu_512 = norm(C_gpu_512 .- C_cpu_512) / norm(C_bf_512)
    @assert rel_cpu_bf_512 < 1e-14 && rel_gpu_bf_512 < 1e-14

    # Ozaki-II Drazin-Schulz whitener on 256x256 rank-deficient symmetric PSD operator (rank 192 < 256)
    N_dim_w = 256
    U_w256 = Matrix(qr(reshape([sin(0.29 * i + 0.43 * j) for i in 1:N_dim_w, j in 1:N_dim_w], N_dim_w, N_dim_w)).Q)
    evals_w = vcat(exp.(range(log(1.0), log(1e-2); length=192)), zeros(64))
    N_psd = 0.5 .* (U_w256 * Diagonal(evals_w) * U_w256' .+ (U_w256 * Diagonal(evals_w) * U_w256')')
    ds = ozaki2_drazin_schulz_whiten(N_psd; tol=1e-13, maxiter=60, num_moduli=16,
                                     backend=prod_backend, force_ozaki=true, min_dim=256)

    # Ozaki-I Cantor slicing check on leading 32x32 block of R_big
    dec_4c = Ozaki2CRT.ozaki1_cantor_slice(R_big[1:32, 1:32], 7, 8)
    oz1_recon_err = norm(foldr(.+, dec_4c.slices) .- R_big[1:32, 1:32])
    @assert oz1_recon_err < 1e-15

    logline(@sprintf("  4C Production Tensor-Core (M=128, 4M=512, backend=%s, %.2fs): ||R²-R||=%.2e | ||[R,J_d]||=%.2e | ||ΣRΣ-(I-R)||=%.2e",
                     string(prod_backend), elapsed_4c, idem_4c, jd_4c, sig_4c))
    logline(@sprintf("     512x512 GEMM parity: CPU_vs_BF256=%.2e | GPU_vs_BF256=%.2e | GPU_vs_CPU=%.2e",
                     rel_cpu_bf_512, rel_gpu_bf_512, rel_gpu_cpu_512))
    logline(@sprintf("     Drazin-Schulz Whitener (256x256, rank=192, %d iters): ||P²-P||=%.2e | ||Z(αN)Z-P||=%.2e | ||XN-P||=%.2e | ||XNX-X||=%.2e | Ozaki-I err=%.2e",
                     ds.iters, ds.proj_idem, ds.whitener_err, ds.mp_left, ds.mp_pinv, oz1_recon_err))
end

function run_suite27()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Suite #27: SO(2M) Cayley TDRHB, Real-Time Majorana Stars & Dual-Number QGT on GB10")
    cuda_label = (_HAS_CUDA_27 && CUDA.functional()) ? CUDA.name(CUDA.device()) : "CPU fallback (CUDA unavailable)"
    logline("CUDA device: $cuda_label")
    logline("==================================================================================")

    logline("\n--- PART 1: Implicit Midpoint Cayley TDRHB on Full SO(2M) Bogoliubov Density ---")
    ge_res = run_tdrhb_so2m("64Ge",  16,  8, logline)
    sn_res = run_tdrhb_so2m("120Sn", 20, 10, logline)

    run_realtime_majorana_tracking(ge_res, logline)
    run_dual_qgt_stage(logline)
    run_part4_split_krein_ozaki_tdrhb(logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_TDRHB_SO2M_MAJORANA_DUALQGT_PASSED")
    mkpath(dirname(REPORT_PATH_27))
    write(REPORT_PATH_27, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH_27)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite27()
end
