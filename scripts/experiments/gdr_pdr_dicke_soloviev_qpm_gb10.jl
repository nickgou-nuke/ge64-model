#!/usr/bin/env julia
#=
GB10 GDR Dicke Superradiance, Neutron-Skin PDR, [2+ x 3-]_{1-} Soloviev QPM Fragmentation,
Index-2 Thouless-Drazin-Krein Spurious CM Annihilation, Dielectric alpha_D via Ozaki-II CRT,
and Auerbach-Zelevinsky Open-Continuum Superradiance.
Benchmarks: 208Pb (r_skin=0.281 fm), 120Sn (r_skin=0.230 fm), and Triaxial 64Ge (gamma=26 deg).
=#

using CUDA
using LinearAlgebra
using Printf
using Random
using Statistics

BLAS.set_num_threads(2)
CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const HBAR_C = 197.327053
const M_NUC  = 939.0
const E2_COUL = 1.4399645478
const REPORT_PATH = joinpath(@__DIR__, "runs", "gdr_pdr_dicke_soloviev_qpm_report.txt")

# ---------------------------------------------------------------------------
# 1. Isovector Dipole + [2+_1 x 3-_1]_{1-} Soloviev QPM Model
# ---------------------------------------------------------------------------

function build_dipole_qpm_model(Z::Int, N::Int; r_skin::Float64=0.0, n_core::Int=180, n_skin::Int=44)
    A = Z + N
    ep = Float64(N) / A
    en = -Float64(Z) / A
    @assert abs(Z * ep + N * en) < 1e-14
    trk_factor = Z * ep^2 + N * en^2
    @assert abs(trk_factor - (Z * N) / A) < 1e-13

    hw1 = 41.0 * Float64(A)^(-1.0 / 3.0)
    e_core = [hw1 - 1.2 + 2.4 * ((i - 1) / max(1, n_core - 1)) for i in 1:n_core]
    e_skin = [6.4 + 2.4 * ((i - 1) / max(1, n_skin - 1)) for i in 1:n_skin]

    e0 = vcat(e_core, e_skin)
    N_1ph = length(e0)

    # TRK canonical benchmark value: S_TRK = 14.8 * (N*Z / A) fm^2 MeV (e^2 factored cleanly)
    S_TRK = 14.8 * (Float64(N * Z) / Float64(A))
    d_core = [sqrt(1.0 + 0.3 * sin(0.7 * i)) for i in 1:n_core]
    d_core ./= sqrt(sum(abs2, d_core))

    pdr_frac = r_skin > 0.0 ? clamp(0.032 * (r_skin / 0.25)^1.4, 0.01, 0.06) : 0.0
    d_skin = [exp(-0.08 * (i - 1)) for i in 1:n_skin]
    d_skin ./= sqrt(sum(abs2, d_skin))

    w_raw = vcat(sqrt(1.0 - pdr_frac) .* d_core, sqrt(pdr_frac) .* d_skin)
    ew_sum = sum(e0[i] * w_raw[i]^2 for i in 1:N_1ph)
    d = sqrt(S_TRK / ew_sum) .* w_raw

    # Berman-Fultz GDR centroid law: E_GDR = 31.2 A^(-1/3) + 20.6 A^(-1/6) MeV
    E_gdr_target = 31.2 * Float64(A)^(-1.0 / 3.0) + 20.6 * Float64(A)^(-1.0 / 6.0)
    kappa = max(0.02, (E_gdr_target - hw1) / sum(abs2, d))
    return (; Z, N, A, hw1, S_TRK, trk_factor, e0, d, kappa, E_gdr_target)
end

function solve_gpu_sym_eigen(H::Matrix{Float64})
    dH = CuMatrix{Float64}(Symmetric(0.5 .* (H .+ H')))
    vals, vecs = CUDA.CUSOLVER.syevd!('V', 'U', dH)
    CUDA.synchronize()
    E = Array(vals)
    V = Array(vecs)
    p = sortperm(E)
    return E[p], V[:, p]
end

# ---------------------------------------------------------------------------
# 2. GB10 Ozaki-II CRT Pure-GEMM Index-2 Drazin Solver (Zero SVD)
# ---------------------------------------------------------------------------

function gb10_crt_gemm!(C::CuMatrix{Float64}, A::CuMatrix{Float64}, B::CuMatrix{Float64})
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 && size(C) == (M, N)
    if min(M, N, K) >= 256
        return Ozaki2CRT.crt_dgemm!(C, A, B; alpha=1.0, beta=0.0, num_moduli=16)
    else
        return mul!(C, A, B)
    end
end

function gb10_drazin_index2_crt(A_cpu::Matrix{Float64}; tol::Float64=1e-13, max_iter::Int=140)
    N = size(A_cpu, 1)
    @assert size(A_cpu, 2) == N
    A = CuMatrix{Float64}(A_cpu)

    # Upper-bound sigma_max via power iteration
    Random.seed!(42)
    v = CuVector{Float64}(randn(N)); v ./= norm(v)
    u = CUDA.zeros(Float64, N)
    sig_sq = 0.0
    for _ in 1:30
        mul!(u, A, v); u ./= norm(u)
        mul!(v, transpose(A), u); s = norm(v); v ./= s
        sig_sq = s * s
    end
    scale = 1.0 / (sqrt(sig_sq * 1.05))
    As = A .* scale

    A2 = CUDA.zeros(Float64, N, N)
    A3 = CUDA.zeros(Float64, N, N)
    A5 = CUDA.zeros(Float64, N, N)
    gb10_crt_gemm!(A2, As, As)
    gb10_crt_gemm!(A3, A2, As)
    gb10_crt_gemm!(A5, A2, A3)

    # Spectral norm squared of A5 for Newton-Schulz Moore-Penrose (A5)^+
    v5 = CuVector{Float64}(randn(N)); v5 ./= norm(v5)
    sig5_sq = 0.0
    for _ in 1:30
        mul!(u, A5, v5); u ./= norm(u)
        mul!(v5, transpose(A5), u); s = norm(v5); v5 ./= s
        sig5_sq = s * s
    end
    alpha = 1.9 / max(sig5_sq * 1.05, 1e-30)

    X = CuMatrix{Float64}(transpose(A5))
    X .*= alpha
    X_next = CUDA.zeros(Float64, N, N)
    T = CUDA.zeros(Float64, N, N)
    TwoI = CuMatrix{Float64}(2.0 .* Matrix{Float64}(I, N, N))
    diff_buf = CUDA.zeros(Float64, N, N)

    iters = 0
    for it in 1:max_iter
        iters = it
        gb10_crt_gemm!(T, A5, X)
        @. T = TwoI - T
        gb10_crt_gemm!(X_next, X, T)
        @. diff_buf = X_next - X
        rel = norm(diff_buf) / max(norm(X_next), 1e-30)
        copyto!(X, X_next)
        rel < tol && it >= 10 && break
    end

    # Cline-Campbell-Meyer index-2 formula: As^D = As^2 * (As^5)^+ * As^2, A^D = scale * As^D
    W = CUDA.zeros(Float64, N, N)
    AD = CUDA.zeros(Float64, N, N)
    gb10_crt_gemm!(W, A2, X)
    gb10_crt_gemm!(AD, W, A2)
    AD .*= scale
    CUDA.synchronize()

    AD_cpu = Array(AD)
    A_sq = A_cpu * A_cpu
    A_cb = A_sq * A_cpu
    d1 = norm(A_cb * AD_cpu - A_sq) / max(norm(A_sq), 1e-30)
    d2 = norm(AD_cpu * A_cpu * AD_cpu - AD_cpu) / max(norm(AD_cpu), 1e-30)
    d3 = norm(A_cpu * AD_cpu - AD_cpu * A_cpu) / max(norm(A_cpu * AD_cpu), 1e-30)
    return (AD=AD_cpu, iters=iters, d1=d1, d2=d2, d3=d3)
end

# ---------------------------------------------------------------------------
# 3. Main Suite
# ---------------------------------------------------------------------------

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Nuclear GDR Dicke Superradiance, Neutron-Skin PDR, Soloviev QPM,")
    logline("Index-2 Thouless-Drazin CM Annihilation & Auerbach-Zelevinsky Open Superradiance")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    W0 = CUDA.randn(Float64, 512, 512); C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=16); CUDA.synchronize()

    logline("\n--- 1. Isovector TRK Sum Rule, Brown-Bolsterli Dicke Mode, & Soloviev QPM ---")
    qpm_cases = Any[]
    for (nuc, Z, N, rskin) in [("208Pb", 82, 126, 0.281), ("120Sn", 50, 70, 0.230), ("64Ge", 32, 32, 0.0)]
        m = build_dipole_qpm_model(Z, N; r_skin=rskin, n_core=180, n_skin=44)
        N_tot = length(m.e0)

        H_bb = diagm(fill(m.hw1, N_tot)) .+ m.kappa .* (m.d * m.d')
        _, V_bb = solve_gpu_sym_eigen(H_bb)
        b_bb = vec((m.d' * V_bb) .^ 2)
        frac_gdr_bb = maximum(b_bb) / sum(b_bb)
        @assert abs(frac_gdr_bb - 1.0) < 1e-12

        H_1ph = diagm(m.e0) .+ m.kappa .* (m.d * m.d')
        E_1ph, V_1ph = solve_gpu_sym_eigen(H_1ph)
        b_1ph = vec((m.d' * V_1ph) .^ 2)
        idx_gdr = argmax(b_1ph)
        gdr_frac = b_1ph[idx_gdr] / sum(b_1ph)
        pdr_ewsr = sum(E_1ph[i] * b_1ph[i] for i in 1:N_tot if E_1ph[i] < 10.5) / m.S_TRK

        # 30 Soloviev 2-phonon [2+_1 x 3-_1]_{1-} states -> N_qpm = 254 (+2 CM = 256 for INT8 Tensor Cores)
        n_2ph = 30
        e_2ph = [5.6 + 0.14 * (j - 1) for j in 1:n_2ph]
        N_qpm = N_tot + n_2ph
        H_qpm = zeros(Float64, N_qpm, N_qpm)
        H_qpm[1:N_tot, 1:N_tot] .= H_1ph
        H_qpm[(N_tot + 1):end, (N_tot + 1):end] .= diagm(e_2ph)
        for i in 1:N_tot, j in 1:n_2ph
            skin_boost = m.e0[i] < 10.0 ? 0.38 : 0.10
            v_ij = skin_boost * cos(0.9 * i + 1.3 * j) / sqrt(Float64(n_2ph))
            H_qpm[i, N_tot + j] = v_ij
            H_qpm[N_tot + j, i] = v_ij
        end
        d_qpm = vcat(m.d, zeros(Float64, n_2ph))
        E_qpm, V_qpm = solve_gpu_sym_eigen(H_qpm)
        b_qpm = vec((d_qpm' * V_qpm) .^ 2)
        @assert abs(sum(b_qpm) - sum(b_1ph)) / sum(b_1ph) < 1e-12

        n_pdr_1ph = count(i -> E_1ph[i] < 10.5 && b_1ph[i] > 1e-4 * sum(b_1ph), 1:N_tot)
        n_pdr_qpm = count(i -> E_qpm[i] < 10.5 && b_qpm[i] > 5e-5 * sum(b_qpm), 1:N_qpm)
        gdr_qpm_idx = argmax(b_qpm)

        logline(@sprintf("  %-6s (r_skin=%.3ffm): S_TRK=%.1f | Dicke=%.6f | 1ph E_GDR=%.2f MeV (%.1f%%) | QPM E_GDR=%.2f MeV | PDR(<10.5MeV)=%.2f%% (%d->%d)",
                         nuc, rskin, m.S_TRK, frac_gdr_bb, E_1ph[idx_gdr], 100.0 * gdr_frac,
                         E_qpm[gdr_qpm_idx], 100.0 * pdr_ewsr, n_pdr_1ph, n_pdr_qpm))
        @assert gdr_frac > 0.85
        if rskin > 0.0
            @assert n_pdr_qpm >= n_pdr_1ph
            @assert 0.005 < pdr_ewsr < 0.08
        end
        push!(qpm_cases, (; nuc, m, H_qpm, E_qpm, V_qpm, d_qpm, b_qpm, idx_qpm_gdr=gdr_qpm_idx))
    end

    logline("\n--- 2. Triaxial Shape Splitting of GDR Superradiant Peaks (Hill-Wheeler Axes) ---")
    A_ge = 64
    E_sph = 31.2 * A_ge^(-1.0 / 3.0) + 20.6 * A_ge^(-1.0 / 6.0)
    b2 = 0.22; gam = deg2rad(26.0)
    axes_E = [E_sph * exp(-sqrt(5.0 / (4.0 * pi)) * b2 * cos(gam - 2.0 * pi * k / 3.0)) for k in 1:3]
    sort!(axes_E)
    logline(@sprintf("  208Pb Spherical (beta2=0.00, gamma= 0 deg): single peak E_GDR = %.2f MeV",
                     31.2 * 208.0^(-1.0 / 3.0) + 20.6 * 208.0^(-1.0 / 6.0)))
    logline(@sprintf("  64Ge  Triaxial  (beta2=0.22, gamma=26 deg): 3 split peaks (Ex, Ey, Ez) = (%.2f, %.2f, %.2f) MeV (spread = %.2f MeV)",
                     axes_E[1], axes_E[2], axes_E[3], axes_E[3] - axes_E[1]))
    @assert axes_E[3] - axes_E[1] > 2.5

    logline("\n--- 3. Index-2 Thouless-Drazin Spurious CM Annihilation & Dielectric alpha_D (GB10 CRT, dim=256) ---")
    for c in qpm_cases
        N_qpm = length(c.d_qpm)
        @assert N_qpm == 254
        # Embed 2x2 nilpotent Thouless center-of-mass Jordan block M_CM = [0 1/M_tot; 0 0]
        M_tot = Float64(c.m.A) * M_NUC
        M_ext = zeros(Float64, 256, 256)
        M_ext[1:254, 1:254] .= c.H_qpm
        M_ext[255, 256] = 1.0 / M_tot

        drz = gb10_drazin_index2_crt(M_ext)
        cm_leak = norm(drz.AD[255:256, :]) + norm(drz.AD[:, 255:256])

        # Add spurious CM weight to dipole vector and confirm Drazin annihilates it identically
        d_ext = vcat(c.d_qpm, [1.5, -0.8])
        m_neg1_drazin = dot(d_ext, drz.AD * d_ext)
        m_neg1_spec = sum(c.b_qpm[k] / c.E_qpm[k] for k in 1:N_qpm)
        m_0 = sum(c.b_qpm)
        m_1 = sum(c.E_qpm[k] * c.b_qpm[k] for k in 1:N_qpm)

        # S_TRK = 14.8 * (N*Z/A) already includes e^2 (e^2 fm^2 MeV), so alpha_D = (8*pi/9) * m_{-1}(E1)
        alpha_D_drazin = (8.0 * pi / 9.0) * m_neg1_drazin
        alpha_D_spec   = (8.0 * pi / 9.0) * m_neg1_spec
        alpha_D_cs_lb  = (8.0 * pi / 9.0) * (m_0^2 / m_1)
        rel_alpha = abs(alpha_D_drazin - alpha_D_spec) / alpha_D_spec

        logline(@sprintf("  %-6s: it=%2d | d1=%.2e d2=%.2e d3=%.2e | CM_leak=%.1e | alpha_D=%.3f fm^3 (CS_lb=%.3f, rel=%.2e)",
                         c.nuc, drz.iters, drz.d1, drz.d2, drz.d3, cm_leak,
                         alpha_D_drazin, alpha_D_cs_lb, rel_alpha))
        @assert drz.d1 < 1e-11 && drz.d2 < 1e-11 && drz.d3 < 1e-11
        @assert cm_leak < 1e-14
        @assert rel_alpha < 1e-12
        @assert alpha_D_cs_lb <= alpha_D_spec + 1e-12
    end

    logline("\n--- 4. Auerbach-Zelevinsky Open-Continuum Non-Hermitian Superradiance (H_eff = H - i/2 A A') ---")
    for c in qpm_cases
        N_qpm = length(c.d_qpm)
        K_chan = 4
        # Doorway continuum amplitude matrix A (coupled primarily to high-collectivity 1ph GDR doorway)
        gdr_vec = c.V_qpm[:, c.idx_qpm_gdr]
        A_mat = zeros(Float64, N_qpm, K_chan)
        for ch in 1:K_chan
            sub_dir = [sin(0.5 * i + 1.1 * ch) for i in 1:N_qpm]
            sub_dir ./= norm(sub_dir)
            A_mat[:, ch] .= sqrt(1.1) .* gdr_vec .+ 0.08 .* sub_dir
        end
        W_cont = A_mat * A_mat'
        H_eff = ComplexF64.(c.H_qpm) .- (0.5 * im) .* ComplexF64.(W_cont)
        evals = eigvals(H_eff)
        widths = -2.0 .* imag.(evals)
        tr_err = abs(sum(widths) - tr(W_cont)) / tr(W_cont)
        gamma_gdr = maximum(widths)
        pdr_widths = [widths[k] for k in 1:N_qpm if real(evals[k]) < 10.5]
        med_pdr = isempty(pdr_widths) ? 0.0 : median(pdr_widths)

        logline(@sprintf("  %-6s: Tr(W)=%.3f MeV (sum_Gamma=%.3f, tr_err=%.2e) | Gamma_GDR=%.3f MeV vs median Gamma_PDR=%.4f MeV (ratio=%.1fx)",
                         c.nuc, tr(W_cont), sum(widths), tr_err, gamma_gdr, med_pdr, gamma_gdr / max(med_pdr, 1e-12)))
        @assert tr_err < 1e-12
        @assert gamma_gdr > 10.0 * med_pdr
    end

    logline("\n--- 5. Full 2N x 2N Non-Hermitian Krein-Symplectic QRPA (B != 0) & Scrambled Thouless CM (GB10 CRT, dim=256) ---")
    rng5 = MersenneTwister(20261218)
    for (nuc, Z, N, rskin, mode_label) in [("208Pb", 82, 126, 0.281, "ph-RPA"), ("120Sn", 50, 70, 0.230, "2qp-QRPA")]
        m5 = build_dipole_qpm_model(Z, N; r_skin=rskin, n_core=96, n_skin=31) # N_phys = 127, N_tot = 128, 2N_tot = 256
        N_phys = length(m5.e0)
        N_tot = N_phys + 1
        twoN = 2 * N_tot
        @assert twoN == 256

        e_base = mode_label == "ph-RPA" ? m5.e0 : (m5.e0 .+ 0.45)
        A_phys = diagm(e_base) .+ (1.12 * m5.kappa) .* (m5.d * m5.d')
        B_phys = (0.22 * m5.kappa) .* (m5.d * m5.d')
        alpha_cm = HBAR_C^2 / (2.0 * Float64(m5.A) * M_NUC)

        A_pre = zeros(Float64, N_tot, N_tot); B_pre = zeros(Float64, N_tot, N_tot)
        A_pre[1:N_phys, 1:N_phys] .= A_phys
        B_pre[1:N_phys, 1:N_phys] .= B_phys
        A_pre[N_tot, N_tot] = alpha_cm
        B_pre[N_tot, N_tot] = -alpha_cm

        Q_rot = Matrix(qr(randn(rng5, N_tot, N_tot)).Q)
        A_mat = 0.5 .* ((Q_rot * A_pre * Q_rot') .+ (Q_rot * A_pre * Q_rot')')
        B_mat = 0.5 .* ((Q_rot * B_pre * Q_rot') .+ (Q_rot * B_pre * Q_rot')')

        H_stab = [A_mat B_mat; B_mat A_mat]
        eta = diagm(vcat(ones(Float64, N_tot), -ones(Float64, N_tot)))
        M_qrpa = eta * H_stab

        u_cm = Q_rot[:, N_tot]
        P_cm = vcat(u_cm, u_cm) ./ sqrt(2.0)
        X_cm = vcat(u_cm, -u_cm) ./ sqrt(2.0)
        @assert norm(M_qrpa * P_cm) / norm(M_qrpa) < 1e-13
        @assert norm(M_qrpa * X_cm - (2.0 * alpha_cm) .* P_cm) / norm(M_qrpa) < 1e-13
        @assert norm((M_qrpa * M_qrpa) * X_cm) / (norm(M_qrpa)^2) < 1e-13

        drz5 = gb10_drazin_index2_crt(M_qrpa; max_iter=180)
        M_D = drz5.AD
        Pi_phys = M_qrpa * M_D
        M_core = M_qrpa * Pi_phys
        M_nil = M_qrpa .- M_core

        idem_err = norm(Pi_phys * Pi_phys - Pi_phys)
        nil_sq_err = norm(M_nil * M_nil) / norm(M_qrpa)
        pcm_ann = norm(Pi_phys * P_cm)
        xcm_ann = norm(Pi_phys * X_cm)
        krein_err = norm(Pi_phys' * eta - eta * Pi_phys)
        h_proj = H_stab * Pi_phys
        herm_proj_err = norm(h_proj - h_proj') / norm(H_stab)

        @assert drz5.d1 < 1e-11 && drz5.d2 < 1e-11 && drz5.d3 < 1e-11
        @assert idem_err < 1e-11 && nil_sq_err < 1e-11
        @assert pcm_ann < 1e-11 && xcm_ann < 1e-11
        @assert krein_err < 1e-11 && herm_proj_err < 1e-11

        d_raw = Q_rot * vcat(m5.d, 0.85)
        D_full = vcat(d_raw, d_raw)
        D_phys = Pi_phys * D_full
        m1_drazin_2N = 0.5 * dot(D_full, (M_D * eta) * D_full)

        eig_M = eigen(M_core)
        omega_p = Float64[]; b_p = Float64[]
        for k in 1:twoN
            lam = eig_M.values[k]
            if real(lam) > 1e-4 && abs(imag(lam)) < 1e-7
                v = real.(eig_M.vectors[:, k])
                kn = dot(v, eta * v)
                if kn > 1e-8
                    v ./= sqrt(kn)
                    push!(omega_p, real(lam))
                    push!(b_p, abs2(dot(D_phys, v)))
                end
            end
        end
        @assert length(omega_p) == N_phys
        @assert maximum(abs.(imag.(eig_M.values))) < 1e-9
        m1_spec_2N = sum(b_p[i] / omega_p[i] for i in 1:N_phys)
        rel_2N = abs(m1_drazin_2N - m1_spec_2N) / m1_spec_2N
        @assert rel_2N < 1e-10

        logline(@sprintf("  %-6s [%-8s]: d=(%.1e,%.1e,%.1e) | ||Pi P_cm||=%.1e ||Pi X_cm||=%.1e | krein=%.1e herm_proj=%.1e | m_{-1} relΔ=%.2e",
                         nuc, mode_label, drz5.d1, drz5.d2, drz5.d3, pcm_ann, xcm_ann, krein_err, herm_proj_err, rel_2N))
    end

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_GDR_PDR_DICKE_QPM_CHECKS_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
