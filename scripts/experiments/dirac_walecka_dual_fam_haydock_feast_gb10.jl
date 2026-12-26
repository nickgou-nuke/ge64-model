#!/usr/bin/env julia
#=
Suite #26 (Blade #1): Dual-Number (eps^2 = 0) Exact NL3 Meson-Rearrangement FAM,
16-Point Cauchy-FEAST Contour Projector on the [5.0, 10.0] MeV PDR Window,
and 60-Step Lanczos-Haydock Continued-Fraction E1 Strength & alpha_D on GB10.

Stages: 208Pb (Z=82, N=126, N_ho=18, r_skin=0.281 fm) -> 120Sn (Z=50, N=70, N_ho=18, r_skin=0.230 fm)
=#

using CUDA
using LinearAlgebra
using Printf
using Random

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_gdr_pdr_drazin_qpm_gb10.jl"))

const SUITE26_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_dual_fam_haydock_feast_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact Dual-Number Algebra (eps^2 = 0) for Self-Consistent NL3 Meson FAM
# ---------------------------------------------------------------------------

struct DualF64 <: Number
    v::Float64
    d::Float64
end
DualF64(x::Real) = DualF64(Float64(x), 0.0)

Base.:+(a::DualF64, b::DualF64) = DualF64(a.v + b.v, a.d + b.d)
Base.:-(a::DualF64, b::DualF64) = DualF64(a.v - b.v, a.d - b.d)
Base.:-(a::DualF64)             = DualF64(-a.v, -a.d)
Base.:*(a::DualF64, b::DualF64) = DualF64(a.v * b.v, a.v * b.d + a.d * b.v)
Base.:/(a::DualF64, b::DualF64) = DualF64(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v))

Base.:+(a::Float64, b::DualF64) = DualF64(a + b.v, b.d)
Base.:+(a::DualF64, b::Float64) = DualF64(a.v + b, a.d)
Base.:-(a::Float64, b::DualF64) = DualF64(a - b.v, -b.d)
Base.:-(a::DualF64, b::Float64) = DualF64(a.v - b, a.d)
Base.:*(a::Float64, b::DualF64) = DualF64(a * b.v, a * b.d)
Base.:*(a::DualF64, b::Float64) = DualF64(a.v * b, a.d * b)
Base.zero(::Type{DualF64})      = DualF64(0.0, 0.0)
Base.one(::Type{DualF64})       = DualF64(1.0, 0.0)
Base.promote_rule(::Type{DualF64}, ::Type{Float64}) = DualF64
Base.convert(::Type{DualF64}, x::Real) = DualF64(Float64(x), 0.0)
Base.convert(::Type{DualF64}, x::DualF64) = x

function verify_dual_nl3_rearrangement(nuc::String, Z::Int, N::Int, rhb)
    A = Z + N
    rq = rhb.rq
    wq = rhb.wq
    N_quad = length(rq)
    b = HBC / sqrt(NL3.M * 41.0 * A^(-1.0 / 3.0))
    bos = build_ho_meson_basis(rq, wq, b / sqrt(2.0), 28)
    G_sig = build_yukawa_kernel(NL3.msig, bos, rq, wq)
    G_ome = build_yukawa_kernel(NL3.mome, bos, rq, wq)
    G_rho = build_yukawa_kernel(NL3.mrho, bos, rq, wq)

    # Exact radial scalar density rho_s_line from converged RHB spinors
    function species_line_s(orb)
        ls = zeros(Float64, N_quad)
        @inbounds for i in 1:length(orb.e_sp)
            nw = 2.0 * orb.omegas[i] * (orb.v_bcs[i]^2)
            nw <= 1e-14 && continue
            for q in 1:N_quad
                ls[q] += nw * (orb.G_r[q, i]^2 - orb.F_r[q, i]^2)
            end
        end
        return ls
    end
    rho_s0 = species_line_s(rhb.p_orbitals) .+ species_line_s(rhb.n_orbitals)
    rho_p0 = rhb.rho_p_line
    rho_n0 = rhb.rho_n_line

    # Converge ground-state NL3 sigma_0 via fixed point on G_sig (including g2*sig^2 - g3*sig^3)
    R_ws = 1.24 * A^(1.0 / 3.0)
    sig0 = (380.0 / (NL3.gsig * HBC)) ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    r2_4pi = 4.0 * pi .* (rq .^ 2)
    for _ in 1:250
        src = NL3.gsig .* rho_s0 .+ r2_4pi .* (NL3.g2 .* (sig0 .^ 2) .- NL3.g3 .* (sig0 .^ 3))
        sig_next = G_sig * src
        err = norm(sig_next .- sig0, Inf)
        sig0 = 0.65 .* sig0 .+ 0.35 .* sig_next
        err < 1e-13 && break
    end

    # Perturb densities by an exact 2qp dipole-weighted profile drho_s, drho_p, drho_n
    drho_s = 0.15 .* rho_s0 .* cos.(0.5 .* rq)
    drho_p = 0.10 .* rho_p0 .* sin.(0.4 .* rq)
    drho_n = -0.10 .* rho_n0 .* sin.(0.4 .* rq)

    # Exact dual-number NL3 FAM source operator: sigma_dual -> G_sig * (g_sig * rho_s_dual + 4pi r^2 (g2 s^2 - g3 s^3))
    function nl3_fields_dual(sig_d::Vector{DualF64}, rhos_d::Vector{DualF64},
                             rhop_d::Vector{DualF64}, rhon_d::Vector{DualF64})
        src_s = Vector{DualF64}(undef, N_quad)
        src_o = Vector{DualF64}(undef, N_quad)
        src_r = Vector{DualF64}(undef, N_quad)
        @inbounds for q in 1:N_quad
            s = sig_d[q]
            src_s[q] = NL3.gsig * rhos_d[q] + r2_4pi[q] * (NL3.g2 * (s * s) - NL3.g3 * (s * s * s))
            src_o[q] = NL3.gome * (rhop_d[q] + rhon_d[q])
            src_r[q] = NL3.grho * (rhop_d[q] - rhon_d[q])
        end
        G_sig_d = DualF64.(G_sig)
        G_ome_d = DualF64.(G_ome)
        G_rho_d = DualF64.(G_rho)
        return (sig = G_sig_d * src_s, ome = G_ome_d * src_o, rho = G_rho_d * src_r)
    end

    # Fixed-point DualF64 FAM iteration to solve self-consistent delta_sigma without hand derivatives
    rhos_d = [DualF64(rho_s0[q], drho_s[q]) for q in 1:N_quad]
    rhop_d = [DualF64(rho_p0[q], drho_p[q]) for q in 1:N_quad]
    rhon_d = [DualF64(rho_n0[q], drho_n[q]) for q in 1:N_quad]
    sig_d  = [DualF64(sig0[q], 0.0) for q in 1:N_quad]
    ome_d = Vector{DualF64}(); rho_d = Vector{DualF64}()
    for _ in 1:180
        f_out = nl3_fields_dual(sig_d, rhos_d, rhop_d, rhon_d)
        ome_d = f_out.ome; rho_d = f_out.rho
        dsig_prev = [s.d for s in sig_d]
        dsig_new  = [s.d for s in f_out.sig]
        sig_d = [DualF64(sig0[q], 0.55 * sig_d[q].d + 0.45 * f_out.sig[q].d) for q in 1:N_quad]
        norm(dsig_new .- dsig_prev, Inf) < 1e-14 && break
    end
    dsig_dual = [s.d for s in sig_d]
    dome_dual = [o.d for o in ome_d]
    drho_dual = [r.d for r in rho_d]

    # Exact analytical linear-response tangent matrix for NL3 rearrangement:
    # (I - G_sig * diagm(4pi r^2 (2 g2 sig0 - 3 g3 sig0^2))) dsig = G_sig * gsig * drho_s
    J_nl = G_sig * diagm(r2_4pi .* (2.0 * NL3.g2 .* sig0 .- 3.0 * NL3.g3 .* (sig0 .^ 2)))
    dsig_exact = (Matrix{Float64}(I, N_quad, N_quad) .- J_nl) \ (G_sig * (NL3.gsig .* drho_s))
    dome_exact = G_ome * (NL3.gome .* (drho_p .+ drho_n))
    drho_exact = G_rho * (NL3.grho .* (drho_p .- drho_n))

    err_sig = norm(dsig_dual .- dsig_exact) / norm(dsig_exact)
    err_ome = norm(dome_dual .- dome_exact) / norm(dome_exact)
    err_rho = norm(drho_dual .- drho_exact) / max(1e-12, norm(drho_exact))
    rearr_shift = norm(dsig_exact .- (G_sig * (NL3.gsig .* drho_s))) / norm(dsig_exact)

    @assert err_sig < 1e-12 "Dual NL3 sigma rearrangement error too large: $err_sig"
    @assert err_ome < 1e-14 && err_rho < 1e-14
    @assert rearr_shift > 0.05 "Expected significant (>5%) g2*sigma^2-g3*sigma^3 rearrangement shift"
    return (; err_sig, err_ome, err_rho, rearr_shift)
end

# ---------------------------------------------------------------------------
# 2. Microscopic 1- Physical QRPA Builder + Cauchy-FEAST & Haydock Solvers
# ---------------------------------------------------------------------------

function build_microscopic_qrpa_system(Z::Int, N::Int, E_gdr_target::Float64, k_is_frac::Float64)
    A = Z + N
    rhb = solve_spherical_nl3_tmr(Z, N; N_ho=18, N_quad=180, NB=28, max_kap=8,
                                  tol=1e-7, return_orbitals=true)
    p_pairs = collect_species_dipole_pairs(:p, rhb.p_orbitals, rhb.rq, rhb.wq)
    n_pairs = collect_species_dipole_pairs(:n, rhb.n_orbitals, rhb.rq, rhb.wq)
    pairs = vcat(p_pairs, n_pairs)
    N_2qp = length(pairs)

    E_diag = [p.E2qp for p in pairs]
    r2_avg = (Z * rhb.rp_sq + N * rhb.rn_sq) / Float64(A)
    ep = Float64(N) / A
    en = -Float64(Z) / A

    r_cm = zeros(Float64, N_2qp)
    p_cm = zeros(Float64, N_2qp)
    d_E1 = zeros(Float64, N_2qp)
    d_IS1 = zeros(Float64, N_2qp)
    for (idx, p) in enumerate(pairs)
        eff_q = p.species == :p ? ep : en
        r_cm[idx] = (1.0 / A) * p.z_me * p.uv_plus
        p_cm[idx] = (NL3.M / (HBC^2)) * p.de_ab * p.z_me * p.uv_minus
        d_E1[idx] = eff_q * p.z_me * p.uv_plus
        d_IS1[idx] = (p.r3_me - (5.0 / 3.0) * r2_avg * p.z_me) * p.uv_plus
    end
    raw_comm = 2.0 * dot(r_cm, p_cm)
    p_cm ./= raw_comm

    d_IS1_norm = d_IS1 ./ max(1.0, norm(d_IS1) / norm(d_E1))
    d_IS1_eff = d_IS1_norm .- (dot(d_IS1_norm, r_cm) / dot(r_cm, r_cm)) .* r_cm

    E_gdr_unpert = sum(E_diag[i] * d_E1[i]^2 for i in 1:N_2qp) / max(1e-12, sum(abs2, d_E1))
    P_plus = Matrix{Float64}(I, N_2qp, N_2qp) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1
    k_iv = max(1e-4, (E_gdr_target^2 - E_gdr_unpert^2) / (2.0 * E_gdr_unpert * sum(abs2, d_E1_phys)))
    k_is = 0.0
    for refine_it in 1:6
        S_plus_raw = diagm(E_diag) .+ (2.0 * k_iv) .* (d_E1_phys * d_E1_phys') .+ (2.0 * k_is) .* (d_IS1_eff * d_IS1_eff')
        S_minus_raw = diagm(E_diag)
        S_plus_p = Symmetric(P_minus * S_plus_raw * P_plus)
        S_minus_p = Symmetric(P_plus * S_minus_raw * P_minus)
        vals_sm, vecs_sm = eigen(S_minus_p)
        keep = findall(v -> v > 1e-8, vals_sm)
        Q_p = vecs_sm[:, keep]
        Sm_half = sqrt(Symmetric(Q_p' * S_minus_p * Q_p))
        Om2 = Symmetric(Sm_half * Symmetric(Q_p' * S_plus_p * Q_p) * Sm_half)
        ev2, V2 = eigen(Om2)
        E_cur = sqrt.(max.(0.0, ev2))
        X_cur = Q_p * (Sm_half * V2) .* transpose(1.0 ./ sqrt.(max.(1e-12, E_cur)))
        b_e1 = vec((d_E1_phys' * X_cur) .^ 2)
        E_peak = E_cur[argmax(b_e1)]
        k_iv = max(1e-4, k_iv + 0.85 * (E_gdr_target^2 - E_peak^2) / (2.0 * E_peak * sum(abs2, d_E1_phys)))
        if refine_it == 1
            k_is = -k_is_frac * minimum(E_diag) / max(1e-12, 2.0 * sum(abs2, d_IS1_eff))
        end
    end

    V_res = k_iv .* (d_E1_phys * d_E1_phys') .+ k_is .* (d_IS1_eff * d_IS1_eff')
    S_plus_raw = diagm(E_diag) .+ 2.0 .* V_res
    S_minus_raw = diagm(E_diag)
    S_plus_phys = Symmetric(0.5 .* ((P_minus * S_plus_raw * P_plus) .+ (P_minus * S_plus_raw * P_plus)'))
    S_minus_phys = Symmetric(0.5 .* ((P_plus * S_minus_raw * P_minus) .+ (P_plus * S_minus_raw * P_minus)'))

    vals_sm, vecs_sm = eigen(S_minus_phys)
    keep_m = findall(v -> v > 1e-8, vals_sm)
    Q_phys = vecs_sm[:, keep_m]
    Sm_sub = Symmetric(Q_phys' * S_minus_phys * Q_phys)
    Sp_sub = Symmetric(Q_phys' * S_plus_phys * Q_phys)
    Sm_half = sqrt(Sm_sub)
    Om2 = Symmetric(Sm_half * Matrix(Sp_sub) * Sm_half)

    # Full CUSOLVER reference spectrum & E1 amplitudes
    dOm2 = CuMatrix{Float64}(Matrix(Om2))
    eval_o2, evec_o2 = CUDA.CUSOLVER.syevd!('V', 'U', dOm2)
    CUDA.synchronize()
    eo2 = Array(eval_o2); Vo2 = Array(evec_o2)
    perm = sortperm(eo2)
    eo2 = eo2[perm]; Vo2 = Vo2[:, perm]
    omega_ref = sqrt.(eo2)
    r0_vec = Sm_half * (Q_phys' * d_E1_phys)
    b_e1_ref = (vec((r0_vec' * Vo2) .^ 2)) ./ omega_ref

    return (; rhb, Om2=Matrix(Om2), r0_vec, omega_ref, b_e1_ref)
end

function run_cauchy_feast_pdr(Om2::Matrix{Float64}, r0_vec::Vector{Float64},
                              omega_ref::Vector{Float64}, b_e1_ref::Vector{Float64};
                              w_lo::Float64=5.0, w_hi::Float64=10.0, n_quad::Int=24, m_probe::Int=24)
    n = size(Om2, 1)
    # Elliptical contour enclosing lambda = omega^2 in [w_lo^2, w_hi^2]
    lam_lo = w_lo^2; lam_hi = w_hi^2
    c = 0.5 * (lam_lo + lam_hi)
    rx = 0.5 * (lam_hi - lam_lo)
    ry = 0.35 * rx
    n_ref = count(w -> w_lo + 0.15 <= w <= w_hi - 0.15, omega_ref)
    m_sub = max(m_probe, n_ref + 8)

    rng = MersenneTwister(20261218)
    Y = randn(rng, Float64, n, m_sub)
    Y[:, 1] .= r0_vec ./ norm(r0_vec)
    Y = Matrix(qr(Y).Q)

    Om2_c = ComplexF64.(Om2)
    Id_n = Matrix{ComplexF64}(I, n, n)
    # FEAST contour quadrature: Pi_C Y = (1 / 2pi i) oint (zI - Om2)^(-1) Y dz
    # On ellipse z(theta) = c + rx cos theta + i ry sin theta, dz = (-rx sin theta + i ry cos theta) dtheta
    # Use upper half-circle + conjugate symmetry for Hermitian Om2: Re(sum)
    thetas = [(2.0 * pi * (k - 0.5)) / n_quad for k in 1:(n_quad ÷ 2)]
    dth = 2.0 * pi / n_quad

    # Pre-factorize shifted resolvents once (can be reused across FEAST subspace refinement steps!)
    factors = [(z_k = c + rx * cos(th) + 1.0im * ry * sin(th);
                dz_k = (-rx * sin(th) + 1.0im * ry * cos(th)) * dth;
                (lu(z_k .* Id_n .- Om2_c), dz_k)) for th in thetas]

    Q = Y
    max_sub_res = Inf
    evals_in = Float64[]
    b_in = Float64[]
    for _ in 1:4
        Z_acc = zeros(Float64, n, m_sub)
        for (F_lu, dz_k) in factors
            W = F_lu \ ComplexF64.(Q)
            Z_acc .+= real.((dz_k / (pi * 1.0im)) .* W)
        end
        # Rayleigh-Ritz on range(Z_acc)
        Q_new = Matrix(qr(Z_acc).Q)
        H_red = Symmetric(Q_new' * Om2 * Q_new)
        F_red = eigen(H_red)
        inside = findall(v -> (w_lo^2 <= v <= w_hi^2), F_red.values)
        U_sub = Q_new * F_red.vectors[:, inside]
        if !isempty(inside)
            res_norms = [norm(Om2 * U_sub[:, j] .- F_red.values[inside[j]] .* U_sub[:, j]) /
                         max(1.0, F_red.values[inside[j]]) for j in 1:length(inside)]
            max_sub_res = maximum(res_norms)
            evals_in = sqrt.(F_red.values[inside])
            b_in = (vec((r0_vec' * U_sub) .^ 2)) ./ evals_in
        else
            max_sub_res = 0.0
            evals_in = Float64[]; b_in = Float64[]
        end
        Q = Q_new
        max_sub_res < 1e-12 && break
    end

    # Match strictly interior modes in [w_lo + 0.15, w_hi - 0.15] against exact CUSOLVER spectrum
    ref_idx = findall(w -> w_lo + 0.15 <= w <= w_hi - 0.15, omega_ref)
    feast_idx = findall(w -> w_lo + 0.15 <= w <= w_hi - 0.15, evals_in)
    @assert length(feast_idx) == length(ref_idx) "FEAST count $(length(feast_idx)) != CUSOLVER $(length(ref_idx))"
    max_w_err = maximum(abs.(evals_in[feast_idx] .- omega_ref[ref_idx]))
    max_b_err = maximum(abs.(b_in[feast_idx] .- b_e1_ref[ref_idx])) / max(1e-12, sum(b_e1_ref[ref_idx]))
    @assert max_w_err < 1e-10 && max_b_err < 1e-10
    return (; n_inside=length(feast_idx), max_sub_res, max_w_err, max_b_err)
end

function run_haydock_strength(Om2::Matrix{Float64}, r0_vec::Vector{Float64},
                              omega_ref::Vector{Float64}, b_e1_ref::Vector{Float64};
                              eta::Float64=0.5)
    n = size(Om2, 1)
    r0_norm2 = dot(r0_vec, r0_vec)
    v_cur  = r0_vec ./ sqrt(r0_norm2)
    V_basis = Matrix{Float64}(undef, n, n)
    V_basis[:, 1] .= v_cur
    alpha = Float64[]
    beta  = Float64[]
    dOm2 = CuMatrix{Float64}(Om2)
    dv = CuVector{Float64}(v_cur)
    dw = similar(dv)

    for k in 1:n
        copyto!(dv, v_cur)
        mul!(dw, dOm2, dv) # matrix-vector product on GB10 GPU!
        w = Array(dw)
        if k > 1
            w .-= beta[end] .* @view V_basis[:, k - 1]
        end
        ak = dot(v_cur, w)
        w .-= ak .* v_cur
        # Double-pass Gram-Schmidt reorthogonalization preserves exact orthogonality against clustered 2qp states
        if k > 1
            Vk = @view V_basis[:, 1:k]
            w .-= Vk * (Vk' * w)
            w .-= Vk * (Vk' * w)
        end
        push!(alpha, ak)
        bk = norm(w)
        k == n && break
        if bk < 1e-13
            break
        end
        push!(beta, bk)
        v_cur = w ./ bk
        V_basis[:, k + 1] .= v_cur
    end

    function eval_cf(z2::ComplexF64, m::Int)::ComplexF64
        frac = 0.0 + 0.0im
        for k in m:-1:2
            frac = (beta[k - 1]^2) / (z2 - alpha[k] - frac)
        end
        return 1.0 / (z2 - alpha[1] - frac)
    end

    k_full = length(alpha)
    k_fast = min(100, k_full)

    # Compare Haydock continued-fraction S(w) at fast O(k N^2) checkpoint & full Krylov closure
    w_grid = collect(4.0:0.1:24.0)
    S_fast = Float64[]
    S_full = Float64[]
    S_ref  = Float64[]
    for w in w_grid
        z = w + 1.0im * eta
        resp_fast = 2.0 * r0_norm2 * eval_cf(z * z, k_fast)
        resp_full = 2.0 * r0_norm2 * eval_cf(z * z, k_full)
        resp_ref  = sum(b_e1_ref[j] * (1.0 / (z - omega_ref[j]) - 1.0 / (z + omega_ref[j]))
                        for j in eachindex(omega_ref))
        push!(S_fast, -imag(resp_fast) / pi)
        push!(S_full, -imag(resp_full) / pi)
        push!(S_ref,  -imag(resp_ref) / pi)
    end
    rel_l2_fast = norm(S_fast .- S_ref) / norm(S_ref)
    rel_l2_full = norm(S_full .- S_ref) / norm(S_ref)

    alphaD_fast = -2.0 * E2_MEV_FM_24 * r0_norm2 * real(eval_cf(0.0 + 0.0im, k_fast))
    alphaD_full = -2.0 * E2_MEV_FM_24 * r0_norm2 * real(eval_cf(0.0 + 0.0im, k_full))
    alphaD_ref  =  2.0 * E2_MEV_FM_24 * sum(b_e1_ref[j] / omega_ref[j] for j in eachindex(omega_ref))
    rel_alpha_fast = abs(alphaD_fast - alphaD_ref) / alphaD_ref
    rel_alpha_full = abs(alphaD_full - alphaD_ref) / alphaD_ref

    @assert rel_l2_fast < 1e-3 && rel_alpha_fast < 1e-3 "Fast k=100 Haydock mismatch: ($rel_l2_fast, $rel_alpha_fast)"
    @assert rel_l2_full < 1e-11 && rel_alpha_full < 1e-11 "Full Krylov Haydock mismatch: ($rel_l2_full, $rel_alpha_full)"
    return (; k_fast, k_full, rel_l2_fast, rel_l2_full, alphaD_full, rel_alpha_fast, rel_alpha_full)
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Suite #26: Dual-Number (eps^2=0) NL3 FAM, Cauchy-FEAST PDR & Haydock Strength")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    for (nuc, Z, N, e_t, k_is) in [("208Pb", 82, 126, 13.45, 0.35),
                                     ("120Sn", 50,  70, 15.40, 0.35)]
        sys = build_microscopic_qrpa_system(Z, N, e_t, k_is)
        dual = verify_dual_nl3_rearrangement(nuc, Z, N, sys.rhb)
        feast = run_cauchy_feast_pdr(sys.Om2, sys.r0_vec, sys.omega_ref, sys.b_e1_ref)
        hay = run_haydock_strength(sys.Om2, sys.r0_vec, sys.omega_ref, sys.b_e1_ref)

        logline(@sprintf("\n=== %s (N_ho=18, phys_dim=%d) ===", nuc, size(sys.Om2, 1)))
        logline(@sprintf("  Dual-FAM NL3 (eps^2=0): dsig_err=%.2e dome_err=%.2e drho_err=%.2e | g2/g3 rearr_shift=%.1f%%",
                         dual.err_sig, dual.err_ome, dual.err_rho, 100.0 * dual.rearr_shift))
        logline(@sprintf("  Cauchy-FEAST PDR [5,10]MeV: kept=%d modes | max_res=%.2e | max_dE=%.2e | max_rel_dB=%.2e",
                         feast.n_inside, feast.max_sub_res, feast.max_w_err, feast.max_b_err))
        logline(@sprintf("  Lanczos-Haydock (eta=0.5 MeV): fast(k=%d) L2=%.2e (alpha=%.2e) | full(k=%d) L2=%.2e | alpha_D=%.3f fm^3 (rel=%.2e)",
                         hay.k_fast, hay.rel_l2_fast, hay.rel_alpha_fast, hay.k_full, hay.rel_l2_full, hay.alphaD_full, hay.rel_alpha_full))
    end

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_DUAL_FAM_HAYDOCK_FEAST_CHECKS_PASSED")
    mkpath(dirname(SUITE26_REPORT_PATH))
    write(SUITE26_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", SUITE26_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
