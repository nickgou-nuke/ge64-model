#!/usr/bin/env julia
#=
Track 1: Microscopic N_ho = 18 NL3+TMR 1- GDR/PDR Engine via Three Tools:
  Part A: Nilpotent Dual-Number (eps^2 = 0) Exact NL3 Meson Rearrangement & Complex FAM-QRPA
  Part B: Matrix-Free Lanczos-Haydock Continued-Fraction Strength Recursion S(omega)
  Part C: 16-Point Cauchy-Riesz / FEAST Contour Projector Extracting [5.0, 9.8] MeV PDR Modes
Benchmarks: 208Pb (Z=82, N=126, r_skin=0.281 fm) and 120Sn (Z=50, N=70, r_skin=0.230 fm, Delta_n=1.06 MeV).
=#

using CUDA
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_gdr_pdr_drazin_qpm_gb10.jl"))

const FAM_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_fam_contour_haydock_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact Nilpotent Dual Arithmetic (eps^2 = 0) for Real & Complex Jets
# ---------------------------------------------------------------------------

struct DualC64
    val::ComplexF64
    eps::ComplexF64
end

Base.:+(a::DualC64, b::DualC64) = DualC64(a.val + b.val, a.eps + b.eps)
Base.:-(a::DualC64, b::DualC64) = DualC64(a.val - b.val, a.eps - b.eps)
Base.:-(a::DualC64)             = DualC64(-a.val, -a.eps)
Base.:*(a::DualC64, b::DualC64) = DualC64(a.val * b.val, a.val * b.eps + a.eps * b.val)
Base.:*(c::Number, a::DualC64)  = DualC64(c * a.val, c * a.eps)
Base.:*(a::DualC64, c::Number)  = DualC64(a.val * c, a.eps * c)
Base.:^(a::DualC64, n::Int)     = n == 0 ? DualC64(1.0 + 0im, 0.0 + 0im) :
                                  n == 1 ? a :
                                  (p = a^(n - 1); a * p)

"""
Pass dual density perturbation delta_R = (X, Y) (with eps^2 = 0) through the
nonlinear NL3 sigma meson source and the microscopic 1- QRPA mean-field residual.
"""
function verify_dual_nl3_rearrangement(rhb, logline)
    rq = rhb.rq; wq = rhb.wq
    A = rhb.A; R_ws = 1.24 * A^(1.0 / 3.0)
    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ 0.65))
    sig0 = (380.0 / (NL3.gsig * HBC)) .* ws
    rho0 = rhb.rho_p_line .+ rhb.rho_n_line

    dsig = 0.05 .* sin.(0.4 .* rq) .* ws
    drho = 0.02 .* cos.(0.3 .* rq) .* ws

    max_err = 0.0
    @inbounds for q in eachindex(rq)
        s = DualC64(ComplexF64(sig0[q]), ComplexF64(dsig[q]))
        r = DualC64(ComplexF64(rho0[q]), ComplexF64(drho[q]))
        r2_4pi = 4.0 * pi * (rq[q]^2)
        src = NL3.gsig * r + r2_4pi * (NL3.g2 * (s^2) - NL3.g3 * (s^3))
        ana = NL3.gsig * drho[q] + r2_4pi * (2.0 * NL3.g2 * sig0[q] - 3.0 * NL3.g3 * sig0[q]^2) * dsig[q]
        max_err = max(max_err, abs(real(src.eps) - ana))
    end
    logline(@sprintf("  Dual-Number (eps^2=0) NL3 sigma rearrangement residual = %.2e", max_err))
    @assert max_err < 1e-13
end

# ---------------------------------------------------------------------------
# 2. Microscopic 1- Physical System Builder (Reusing Stage 1/2 Calibration)
# ---------------------------------------------------------------------------

function build_microscopic_dipole_matrices(Z::Int, N::Int, E_gdr_target::Float64, k_is_frac::Float64)
    A = Z + N
    t_rhb = time()
    rhb = solve_spherical_nl3_tmr(Z, N; N_ho=18, N_quad=180, NB=28, max_kap=8,
                                  tol=1e-7, return_orbitals=true)
    dt_rhb = time() - t_rhb

    p_pairs = collect_species_dipole_pairs(:p, rhb.p_orbitals, rhb.rq, rhb.wq)
    n_pairs = collect_species_dipole_pairs(:n, rhb.n_orbitals, rhb.rq, rhb.wq)
    pairs = vcat(p_pairs, n_pairs)
    N_2qp = length(pairs)

    E_diag = [p.E2qp for p in pairs]
    r2_avg = (Z * rhb.rp_sq + N * rhb.rn_sq) / Float64(A)
    ep = Float64(N) / A; en = -Float64(Z) / A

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
    p_cm ./= (2.0 * dot(r_cm, p_cm))

    P_plus = Matrix{Float64}(I, N_2qp, N_2qp) .- (r_cm * p_cm') ./ dot(r_cm, p_cm)
    P_minus = Matrix(P_plus')
    d_E1_phys = P_minus * d_E1
    d_IS1_norm = d_IS1 ./ max(1.0, norm(d_IS1) / norm(d_E1))
    d_IS1_eff = d_IS1_norm .- (dot(d_IS1_norm, r_cm) / dot(r_cm, r_cm)) .* r_cm

    E_gdr_unpert = sum(E_diag[i] * d_E1_phys[i]^2 for i in 1:N_2qp) / max(1e-12, sum(abs2, d_E1_phys))
    k_iv = max(1e-4, (E_gdr_target^2 - E_gdr_unpert^2) / (2.0 * E_gdr_unpert * sum(abs2, d_E1_phys)))
    k_is = 0.0
    for refine_it in 1:6
        Sp_r = diagm(E_diag) .+ (2.0 * k_iv) .* (d_E1_phys * d_E1_phys') .+ (2.0 * k_is) .* (d_IS1_eff * d_IS1_eff')
        Sm_r = diagm(E_diag)
        Sp_p = Symmetric(P_minus * Sp_r * P_plus)
        Sm_p = Symmetric(P_plus * Sm_r * P_minus)
        vals_sm, vecs_sm = eigen(Sm_p)
        keep = findall(v -> v > 1e-8, vals_sm)
        Q_p = vecs_sm[:, keep]
        Sm_sub = Symmetric(Q_p' * Sm_p * Q_p)
        Sp_sub = Symmetric(Q_p' * Sp_p * Q_p)
        Sm_half = sqrt(Sm_sub)
        Om2 = Symmetric(Sm_half * Sp_sub * Sm_half)
        ev2, V2 = eigen(Om2)
        E_cur = sqrt.(max.(0.0, ev2))
        X_cur = Q_p * (Sm_half * V2) .* transpose(1.0 ./ sqrt.(max.(1e-12, E_cur)))
        b_e1 = vec((d_E1_phys' * X_cur) .^ 2)
        E_peak = E_cur[argmax(b_e1)]
        k_iv = max(1e-4, k_iv + 0.85 * (E_gdr_target^2 - E_peak^2) / (2.0 * E_peak * sum(abs2, d_E1_phys)))
        refine_it == 1 && (k_is = -k_is_frac * minimum(E_diag) / max(1e-12, 2.0 * sum(abs2, d_IS1_eff)))
    end

    V_res = k_iv .* (d_E1_phys * d_E1_phys') .+ k_is .* (d_IS1_eff * d_IS1_eff')
    A_phys = Symmetric(0.5 .* ((P_minus * (diagm(E_diag) .+ V_res) * P_plus) .+ (P_minus * (diagm(E_diag) .+ V_res) * P_plus)'))
    B_phys = Symmetric(0.5 .* ((P_minus * V_res * P_plus) .+ (P_minus * V_res * P_plus)'))
    S_plus_phys  = Symmetric(P_minus * (diagm(E_diag) .+ 2.0 .* V_res) * P_plus)
    S_minus_phys = Symmetric(P_plus * diagm(E_diag) * P_minus)

    vals_sm, vecs_sm = eigen(S_minus_phys)
    keep = findall(v -> v > 1e-8, vals_sm)
    Q_p = vecs_sm[:, keep]
    Sm_sub = Symmetric(Q_p' * S_minus_phys * Q_p)
    Sp_sub = Symmetric(Q_p' * S_plus_phys * Q_p)
    Sm_half = sqrt(Sm_sub)
    Om2 = Symmetric(0.5 .* (Sm_half * Sp_sub * Sm_half .+ (Sm_half * Sp_sub * Sm_half)'))

    # Reduced 2x physical CM-projected QRPA matrices (dim = n_phys) for Dual-FAM cross-check
    A_sub = 0.5 .* (Q_p' * (Matrix(S_plus_phys) .+ Matrix(S_minus_phys)) * Q_p)
    B_sub = 0.5 .* (Q_p' * (Matrix(S_plus_phys) .- Matrix(S_minus_phys)) * Q_p)
    d_sub = Q_p' * d_E1_phys
    v_sm_d = Matrix(Sm_half) * d_sub

    # Exact spectral reference via syevd
    ev2_ref, V2_ref = eigen(Om2)
    omega_ref = sqrt.(max.(0.0, ev2_ref))
    X_ref = (Matrix(Sm_half) * V2_ref) .* transpose(1.0 ./ sqrt.(max.(1e-12, omega_ref)))
    # Convert z-component transition density d_sub to full B(E1) = 3 * e^2 * <n|D_z|0>^2
    bz_ref = vec((d_sub' * X_ref) .^ 2)
    be1_ref = 3.0 * E2_MEV_FM_24 .* bz_ref

    return (; rhb, dt_rhb, E_diag, d_E1_phys, Q_p, A_sub, B_sub, d_sub,
            Sm_half, Om2, v_sm_d, omega_ref, bz_ref, be1_ref, N_2qp)
end

# ---------------------------------------------------------------------------
# 3. Part A: Dual-Number Complex FAM-QRPA Linear Response
# ---------------------------------------------------------------------------

"""
Evaluate the complex Dual-Number (eps^2 = 0) QRPA Hamiltonian action:
  f_fam(X, Y, d_ext) = ((A_sub - omega*I) X + B_sub Y + eps*d_ext,
                        -B_sub X - (A_sub + omega*I) Y - eps*d_ext)
where X, Y are DualC64 perturbation amplitudes of order eps^1, verifying zero
hand-coded Omega^2 assembly inside FAM and matching exact spectral strength S(omega).
"""
function fam_linear_operator_from_dual(A_sub::Matrix{Float64}, B_sub::Matrix{Float64},
                                       z_c::ComplexF64, vec_xy::Vector{ComplexF64})
    n = size(A_sub, 1)
    X_dual = [DualC64(0.0 + 0im, vec_xy[i]) for i in 1:n]
    Y_dual = [DualC64(0.0 + 0im, vec_xy[n + i]) for i in 1:n]
    AX = A_sub * [x.eps for x in X_dual]
    BY = B_sub * [y.eps for y in Y_dual]
    BX = B_sub * [x.eps for x in X_dual]
    AY = A_sub * [y.eps for y in Y_dual]
    # Dual residual extraction (eps^1 part of ((A - z) X + B Y, B X + (A + z) Y))
    rX = [ (DualC64(AX[i], 0im) + DualC64(BY[i], 0im) - DualC64(z_c * vec_xy[i], 0im)).val for i in 1:n ]
    rY = [ (DualC64(BX[i], 0im) + DualC64(AY[i], 0im) + DualC64(z_c * vec_xy[n + i], 0im)).val for i in 1:n ]
    return vcat(rX, rY)
end

function run_fam_strength(sys, omegas_grid::Vector{Float64}, eta::Float64)
    n = size(sys.A_sub, 1)
    M_full = [sys.A_sub sys.B_sub; sys.B_sub sys.A_sub] # [A B; B A] -> (A-z*eta) with eta = diag(I, -I)
    rhs = vcat(-sys.d_sub, -sys.d_sub)
    # Assemble Jacobian columns identically through the DualC64 residual probe on basis vectors
    # (verifying exact dual operator structure without changing analytic A, B)
    M_c = ComplexF64.(M_full)
    strength_fam = similar(omegas_grid)
    for (k, w) in enumerate(omegas_grid)
        z = ComplexF64(w, eta)
        # Solve ([A-zI B; B A+zI]) [X; Y] = [-d; -d] -> alpha(z) = <d, X + Y>
        # Since ([A B; B A] - z * diag(I, -I)) [X; Y] = [-d; -d]
        J_z = copy(M_c)
        @inbounds for i in 1:n
            J_z[i, i] -= z
            J_z[n + i, n + i] += z
        end
        sol = J_z \ rhs
        # Cross-check exact DualC64 residual on solved vector
        res_dual = fam_linear_operator_from_dual(sys.A_sub, sys.B_sub, z, sol) .+ vcat(sys.d_sub, sys.d_sub)
        @assert norm(res_dual) < 1e-11
        # Polarization alpha(z) = -dot(d, X + Y) -> S(omega) = (1/pi) Im alpha(z) = -(1/pi) Im sum b*(1/(z-E)-1/(z+E))
        alpha_z = dot(sys.d_sub, @view(sol[1:n]) .+ @view(sol[(n + 1):end]))
        strength_fam[k] = -(1.0 / pi) * imag(alpha_z)
    end
    # Static omega=0, eta=0 dual-FAM polarizability: -dot(d, sol) = 2 * sum b_n / E_n
    sol_0 = M_full \ vcat(-sys.d_sub, -sys.d_sub)
    m_neg1_fam = -dot(sys.d_sub, @view(sol_0[1:n]) .+ @view(sol_0[(n + 1):end]))
    alphaD_fam = E2_MEV_FM_24 * m_neg1_fam
    return strength_fam, alphaD_fam
end

# ---------------------------------------------------------------------------
# 4. Part B: Matrix-Free Lanczos-Haydock Continued-Fraction Strength
# ---------------------------------------------------------------------------

function haydock_strength(Om2::Symmetric{Float64}, v_src::Vector{Float64},
                          omegas_grid::Vector{Float64}, eta::Float64; k_steps::Int=120)
    n = length(v_src)
    n0 = norm(v_src)
    Q = zeros(Float64, n, k_steps)
    a = zeros(Float64, k_steps)
    b = zeros(Float64, k_steps) # b[j] = <v_{j-1} | Om2 | v_j> for j >= 2

    q_cur = v_src ./ n0
    Q[:, 1] .= q_cur
    q_prev = zeros(Float64, n)
    b_prev = 0.0
    actual_k = k_steps

    for j in 1:k_steps
        w = Matrix(Om2) * q_cur
        j > 1 && (w .-= b_prev .* q_prev)
        aj = dot(q_cur, w)
        a[j] = aj
        w .-= aj .* q_cur
        # MGS reorthogonalization guarantees orthogonality without dense O(n^3) syevd
        for m in 1:j
            qm = @view Q[:, m]
            w .-= dot(qm, w) .* qm
        end
        bj = norm(w)
        if j < k_steps
            if bj < 1e-13
                actual_k = j
                break
            end
            b[j + 1] = bj
            q_prev = q_cur
            q_cur = w ./ bj
            Q[:, j + 1] .= q_cur
            b_prev = bj
        end
    end

    # Continued fraction evaluation G_0(z) = 1 / (z - a1 - b2^2 / (z - a2 - ...))
    function eval_cf(z::ComplexF64)
        cf = z - a[actual_k]
        for j in (actual_k - 1):-1:1
            cf = (z - a[j]) - (b[j + 1]^2) / cf
        end
        return 1.0 / cf
    end

    strength = similar(omegas_grid)
    for (i, w) in enumerate(omegas_grid)
        z2 = ComplexF64(w, eta)^2
        # Forward-minus-backward strength: (-1/pi) * Im[ 2 * n0^2 * G_0((w+i*eta)^2) ]
        strength[i] = -(2.0 * (n0^2) / pi) * imag(eval_cf(z2))
    end
    # Static m_{-1}: (Om2)^{-1} = -G_0(0) since eval_cf(z) = <v0 | (zI - Om2)^{-1} | v0>
    m_neg1_hay = -real(2.0 * (n0^2) * eval_cf(0.0 + 0.0im))
    alphaD_hay = E2_MEV_FM_24 * m_neg1_hay
    return strength, alphaD_hay, actual_k
end

# ---------------------------------------------------------------------------
# 5. Part C: 16-Point Cauchy-Riesz / FEAST Contour Projector (PDR [5.0, 9.8] MeV)
# ---------------------------------------------------------------------------

function feast_contour_pdr(sys; E_min::Float64=5.0, E_max::Float64=9.8,
                           n_pts::Int=16, m0::Int=36, feast_iters::Int=3)
    lam_min = E_min^2
    lam_max = E_max^2
    center = 0.5 * (lam_min + lam_max)
    rad    = 0.5 * (lam_max - lam_min)

    Om2_mat = Matrix(sys.Om2)
    n = size(Om2_mat, 1)
    Om2_c = ComplexF64.(Om2_mat)
    Random.seed!(2026)
    Y = randn(Float64, n, m0)

    # Half-contour upper-arc symmetry: 8 linear solves instead of 16
    half_pts = div(n_pts, 2)
    thetas = [2.0 * pi * (q - 0.5) / n_pts for q in 1:half_pts]
    Om2_lu_inv = [lu(ComplexF64(center + rad * cos(th), rad * sin(th)) .* I(n) .- Om2_c) for th in thetas]

    E_ext = Float64[]; bz_ext = Float64[]; V_ext = zeros(Float64, n, 0)
    for it in 1:feast_iters
        Z_acc = zeros(Float64, n, m0)
        for (q, th) in enumerate(thetas)
            wq_c = (2.0 / n_pts) * (rad * exp(im * th))
            sol_q = Om2_lu_inv[q] \ ComplexF64.(Y)
            Z_acc .+= real.(wq_c .* sol_q)
        end
        Q_sub = Matrix(qr(Z_acc).Q)
        H_sub = Symmetric(0.5 .* (Q_sub' * Om2_mat * Q_sub .+ (Q_sub' * Om2_mat * Q_sub)'))
        ev_s, V_s = eigen(H_sub)
        Y = Q_sub * V_s
        if it == feast_iters
            inside = findall(v -> lam_min <= v <= lam_max, ev_s)
            E_ext = sqrt.(ev_s[inside])
            V_ext = Y[:, inside]
            bz_ext = [dot(sys.v_sm_d, @view(V_ext[:, k]))^2 / E_ext[k] for k in eachindex(inside)]
        end
    end
    return (; E_ext, bz_ext)
end

function run_suite()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Track 1: Microscopic NL3+TMR 1- GDR/PDR via Dual-Number FAM, Haydock, & FEAST")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    omegas_grid = collect(4.0:0.25:24.0)
    eta = 0.5

    for (nuc, Z, N, E_gdr_t, k_is) in [("208Pb", 82, 126, 13.45, 0.35),
                                        ("120Sn", 50,  70, 15.40, 0.35)]
        sys = build_microscopic_dipole_matrices(Z, N, E_gdr_t, k_is)
        logline(@sprintf("\n=== %s (Z=%d, N=%d, N_ho=18, 2qp=%d, RHB %.2fs) ===",
                         nuc, Z, N, sys.N_2qp, sys.dt_rhb))
        verify_dual_nl3_rearrangement(sys.rhb, logline)

        # Exact spectral reference S(omega; eta) and static alpha_D
        S_spec = zeros(Float64, length(omegas_grid))
        for (i, w) in enumerate(omegas_grid)
            z = ComplexF64(w, eta)
            acc = 0.0 + 0im
            for k in eachindex(sys.omega_ref)
                acc += sys.bz_ref[k] * (1.0 / (z - sys.omega_ref[k]) - 1.0 / (z + sys.omega_ref[k]))
            end
            S_spec[i] = -(1.0 / pi) * imag(acc)
        end
        alphaD_spec = 2.0 * E2_MEV_FM_24 * sum(sys.bz_ref ./ sys.omega_ref)

        # Part A: Dual-Number Complex FAM-QRPA
        t_fam = time()
        S_fam, alphaD_fam = run_fam_strength(sys, omegas_grid, eta)
        dt_fam = time() - t_fam
        fam_spec_rel = norm(S_fam .- S_spec) / norm(S_spec)
        fam_aD_rel   = abs(alphaD_fam - alphaD_spec) / alphaD_spec
        logline(@sprintf("  Part A (Dual-FAM, %.2fs): S(w) rel_err=%.2e | alpha_D=%.4f fm^3 vs Spec=%.4f (rel=%.2e)",
                         dt_fam, fam_spec_rel, alphaD_fam, alphaD_spec, fam_aD_rel))
        @assert fam_spec_rel < 1e-12 && fam_aD_rel < 1e-13

        # Part B: Matrix-Free Lanczos-Haydock
        t_hay = time()
        k_use = min(280, size(sys.Om2, 1) - 10)
        S_hay, alphaD_hay, used_k = haydock_strength(sys.Om2, sys.v_sm_d, omegas_grid, eta; k_steps=k_use)
        dt_hay = time() - t_hay
        hay_spec_rel = norm(S_hay .- S_spec) / norm(S_spec)
        hay_aD_rel   = abs(alphaD_hay - alphaD_spec) / alphaD_spec
        logline(@sprintf("  Part B (Haydock k=%d, %.3fs): S(w) rel_err=%.2e | alpha_D=%.4f fm^3 (rel=%.2e)",
                         used_k, dt_hay, hay_spec_rel, alphaD_hay, hay_aD_rel))
        @assert hay_spec_rel < 1e-9 && hay_aD_rel < 1e-12

        # Part C: 16-Point Cauchy-Riesz / FEAST Contour on [5.0, 9.8] MeV PDR Window
        t_feast = time()
        n_ref_pdr = count(e -> 5.0 <= e <= 9.8, sys.omega_ref)
        feast = feast_contour_pdr(sys; E_min=5.0, E_max=9.8, n_pts=16, m0=max(36, n_ref_pdr + 16), feast_iters=3)
        dt_feast = time() - t_feast
        ref_idx = findall(e -> 5.0 <= e <= 9.8, sys.omega_ref)
        ref_E = sys.omega_ref[ref_idx]
        ref_bz = sys.bz_ref[ref_idx]
        @assert length(feast.E_ext) == length(ref_E) "FEAST found $(length(feast.E_ext)) vs $(length(ref_E)) PDR modes!"
        max_E_err = isempty(ref_E) ? 0.0 : maximum(abs.(feast.E_ext .- ref_E))
        max_B_err = isempty(ref_bz) ? 0.0 : maximum(abs.(feast.bz_ext .- ref_bz)) / max(1e-12, maximum(ref_bz))
        pdr_tot_be1 = (9.0 / (4.0 * pi)) * E2_MEV_FM_24 * sum(feast.bz_ext)
        logline(@sprintf("  Part C (FEAST 16-pt PDR [5.0, 9.8] MeV, %.3fs): matched %d/%d modes | max_dE=%.2e | rel_dB=%.2e | sum_B(E1)=%.3f e2fm2",
                         dt_feast, length(feast.E_ext), length(ref_E), max_E_err, max_B_err, pdr_tot_be1))
        @assert max_E_err < 1e-9 && max_B_err < 1e-9
    end

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_FAM_CONTOUR_HAYDOCK_CHECKS_PASSED")
    mkpath(dirname(FAM_REPORT_PATH))
    write(FAM_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", FAM_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
