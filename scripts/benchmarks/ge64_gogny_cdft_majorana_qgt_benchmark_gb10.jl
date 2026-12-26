#!/usr/bin/env julia
#=
Step 2: 64Ge MajoranaQGTDiagnostics + QGT Benchmark vs. Gogny D1S / CDFT / Experiment (GB10)
Reuses `MajoranaQGTDiagnostics` and `amp_gcm_3d_engine.jl` with zero duplicated helpers.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
using .MajoranaQGTDiagnostics

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const BENCH_REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_gogny_cdft_majorana_qgt_benchmark_report.txt")

function converge_constrained_slater(H::SparseH, C_start::Matrix{ComplexF64},
                                     Q20_op::Matrix{Float64}, Q22_op::Matrix{Float64},
                                     lam20::Float64, lam22::Float64;
                                     n_iter::Int=200, step::Float64=0.02)
    C = copy(C_start)
    for _ in 1:n_iter
        rho = C * C'
        F = ComplexF64.(slater_fock_matrix(H, real.(rho)) .- (lam20 .* Q20_op .+ lam22 .* Q22_op))
        G = (I - rho) * (F * C)
        C_new = Matrix(qr(C .- step .* G).Q)
        if norm(G) < 1e-7
            C = C_new
            break
        end
        C = C_new
    end
    return C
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
    logline("64Ge MajoranaQGTDiagnostics & QGT Benchmark vs. Gogny D1S / CDFT / Experiment")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_ca40 = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT.snt")
    rho0_saved = real.(deserialize(joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_rho.jls")))
    data = load_snt_mscheme(snt_ca40; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=14, n_gamma=12)

    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20_op = real.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22_op = real.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                           (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))

    C_seed = solve_constrained_octupole_slater(
        H, zeros(60, 60), extract_slater_orbitals(rho0_saved, 24), 0.0; n_iter=120)
    C0 = converge_constrained_slater(H, C_seed, Q20_op, Q22_op, 0.0, 0.0; n_iter=200)
    rho0 = real.(C0 * C0')
    E_hf0 = real(slater_two_body_energy(H, C0 * C0'))
    inv0 = quadrupole_tensor_invariants(rho0, Qfull)
    logline(@sprintf("\n--- 1. Live 64Ge (40Ca-core EM500 N3LO) Intrinsic & 3D AMP Spectroscopy ---"))
    logline(@sprintf("  HF Minimum: E_HF=%.5f MeV | Qtot=%.2f | gamma_SO3=%.1f deg", E_hf0, inv0.Qtot, inv0.gamma_deg))

    Q2_p = build_multipole_operators(data, 2, 64; e_p=1.0, e_n=0.0)
    Q2_n = build_multipole_operators(data, 2, 64; e_p=0.0, e_n=1.0)
    ker_p = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
    ker_n = compute_amp_gcm_kernels([C0], H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_n)

    s0 = solve_hill_wheeler_ozaki(ker_p.Nmat[0], ker_p.Hmat[0]; norm_cut=1e-5, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
    s2 = solve_hill_wheeler_ozaki(ker_p.Nmat[2], ker_p.Hmat[2]; norm_cut=1e-5, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
    s4 = solve_hill_wheeler_ozaki(ker_p.Nmat[4], ker_p.Hmat[4]; norm_cut=1e-5, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)

    E0 = s0.evals[1]
    Ex2_1 = s2.evals[1] - E0
    Ex4_1 = s4.evals[1] - E0
    R42 = Ex4_1 / Ex2_1

    wu2 = weisskopf_EL(2, 64)
    mp20 = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], ker_p.Q2int[2], 1).rme
    mn20 = compute_BEL(2, 2, s2.vecs[:, 1], 0, s0.vecs[:, 1], ker_n.Q2int[2], 1).rme
    be2_std_wu = (abs2(1.5 * mp20 + 0.5 * mn20) / 5.0) / wu2
    be2_loi_wu = (abs2(1.7 * mp20 + 0.7 * mn20) / 5.0) / wu2

    logline(@sprintf("  3D AMP (1-state): E(0_1^+)=%.5f MeV | Ex(2_1^+)=%.5f MeV | Ex(4_1^+)=%.5f MeV | R42=%.3f",
                     E0, Ex2_1, Ex4_1, R42))
    logline(@sprintf("  B(E2; 2_1^+ -> 0_1^+): %.2f W.u. [std (1.5,0.5)] | %.2f W.u. [LOI (1.7,0.7)]",
                     be2_std_wu, be2_loi_wu))
    @assert 0.5 < Ex2_1 < 1.5 && be2_std_wu > 15.0 "Unexpected 3D AMP 64Ge values: Ex2=$Ex2_1, BE2=$be2_std_wu"

    # Extract 2_2^+ from triaxial generator (lambda20=0.04, lambda22=0.14) if single-ref norm_cut only keeps 1 mode
    C_tri = converge_constrained_slater(H, C0, Q20_op, Q22_op, 0.04, 0.14; n_iter=100)
    inv_tri = quadrupole_tensor_invariants(real.(C_tri * C_tri'), Qfull)
    ker_tri = compute_amp_gcm_kernels([C_tri], H, Pi_op, grid, [0, 2, 4]; parity=1)
    s0_t = solve_hill_wheeler_ozaki(ker_tri.Nmat[0], ker_tri.Hmat[0]; norm_cut=1e-5, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
    s2_t = solve_hill_wheeler_ozaki(ker_tri.Nmat[2], ker_tri.Hmat[2]; norm_cut=1e-5, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)

    logline("\n--- 2. Whitened Majorana Constellations & SO(3) Frame-Invariance Audit ---")
    # Whitened amplitudes for J=2_1^+ (from GS AMP) and J=2_1^+, 2_2^+ (from triaxial AMP)
    f2_gs = whiten_hill_wheeler_K(ker_p.Nmat[2], s2.vecs[:, 1])
    ms_gs = majorana_stars(2, f2_gs)
    cs_gs = constellation_multipoles(ms_gs.stars_S2)
    @assert length(s2_t.evals) >= 2 "Expected both 2_1^+ and 2_2^+ from triaxial generator (gamma=$(inv_tri.gamma_deg))"
    f2_t1 = whiten_hill_wheeler_K(ker_tri.Nmat[2], s2_t.vecs[:, 1])
    f2_t2 = whiten_hill_wheeler_K(ker_tri.Nmat[2], s2_t.vecs[:, 2])
    ms_t1 = majorana_stars(2, f2_t1); cs_t1 = constellation_multipoles(ms_t1.stars_S2)
    ms_t2 = majorana_stars(2, f2_t2); cs_t2 = constellation_multipoles(ms_t2.stars_S2)

    logline(@sprintf("  GS  2_1^+ (gamma=%.1f deg): shape=%-24s | T=(%.3f, %.3f, %.3f, %.3f) | eq=%.2f",
                     inv0.gamma_deg, string(cs_gs.shape), cs_gs.T1, cs_gs.T2, cs_gs.T3, cs_gs.T4, ms_gs.equatorial_fraction))
    logline(@sprintf("  Tri 2_1^+ (gamma=%.1f deg): shape=%-24s | T=(%.3f, %.3f, %.3f, %.3f) | eq=%.2f",
                     inv_tri.gamma_deg, string(cs_t1.shape), cs_t1.T1, cs_t1.T2, cs_t1.T3, cs_t1.T4, ms_t1.equatorial_fraction))
    logline(@sprintf("  Tri 2_2^+ (Ex_tri=%.3f)   : shape=%-24s | T=(%.3f, %.3f, %.3f, %.3f) | eq=%.2f",
                     s2_t.evals[2] - s0_t.evals[1], string(cs_t2.shape), cs_t2.T1, cs_t2.T2, cs_t2.T3, cs_t2.T4, ms_t2.equatorial_fraction))

    # SU(2) Euler-frame rotation test: |f_K|^2 changes dramatically while (T1..T4) are invariant to < 1e-13!
    D_rot = wigner_D_su2(2, cos(0.45) * exp(0.30im), sin(0.45) * exp(-0.25im))
    max_dT = 0.0
    max_dfK = 0.0
    for (lbl, fvec, cs_ref) in (("GS 2_1^+", f2_gs, cs_gs), ("Tri 2_1^+", f2_t1, cs_t1), ("Tri 2_2^+", f2_t2, cs_t2))
        f_rot = D_rot * fvec
        ms_r = majorana_stars(2, f_rot)
        cs_r = constellation_multipoles(ms_r.stars_S2)
        dT = max(abs(cs_r.T1 - cs_ref.T1), abs(cs_r.T2 - cs_ref.T2),
                 abs(cs_r.T3 - cs_ref.T3), abs(cs_r.T4 - cs_ref.T4))
        dfK = norm(abs2.(f_rot) .- abs2.(fvec))
        max_dT = max(max_dT, dT)
        max_dfK = max(max_dfK, dfK)
        logline(@sprintf("  SU(2) rotation (%-8s): ||Δ|f_K|^2||=%.3f (frame-dependent!) vs max |ΔT_l|=%.2e (SO(3)-invariant!)",
                         lbl, dfK, dT))
    end
    @assert max_dfK > 0.25 "Expected nontrivial |f_K|^2 frame change under SU(2) rotation"
    @assert max_dT < 1e-12 "Legendre invariants T_l broke SO(3) invariance: $max_dT"

    # 3. 2x2 Projector QGT (g_QGT, Omega) on triaxial (lambda20, lambda22) plane
    logline("\n--- 3. Projector QGT Metric & Berry Curvature on (λ20, λ22) Deformation Plane ---")
    h_fd = 0.005
    qgt_pts = [("GS_min (0.00, 0.00)", 0.00, 0.00, C0),
               ("Tri    (0.04, 0.14)", 0.04, 0.14, C_tri)]
    for (tag, l20, l22, C_ctr) in qgt_pts
        P0 = ComplexF64.(C_ctr * C_ctr')
        Cp = converge_constrained_slater(H, C_ctr, Q20_op, Q22_op, l20 + h_fd, l22; n_iter=100)
        Cm = converge_constrained_slater(H, C_ctr, Q20_op, Q22_op, l20 - h_fd, l22; n_iter=100)
        Qp = converge_constrained_slater(H, C_ctr, Q20_op, Q22_op, l20, l22 + h_fd; n_iter=100)
        Qm = converge_constrained_slater(H, C_ctr, Q20_op, Q22_op, l20, l22 - h_fd; n_iter=100)
        dP1 = ComplexF64.((Cp * Cp' .- Cm * Cm') ./ (2.0 * h_fd))
        dP2 = ComplexF64.((Qp * Qp' .- Qm * Qm') ./ (2.0 * h_fd))
        qgt = projector_qgt_pair(P0, dP1, dP2)
        @assert qgt.g11 > 0 && qgt.g22 > 0 && qgt.excess >= -1e-13 "QGT positivity failed at $tag: $(qgt)"
        logline(@sprintf("  %-20s: g11=%.3f g22=%.3f g12=%.3f | det(g)=%.3f | Ω=%.2e | det(g)-Ω^2/4=%.3f",
                         tag, qgt.g11, qgt.g22, qgt.g12, qgt.det_g, qgt.omega, qgt.excess))
    end

    # 4. Quantitative Benchmark Comparison Table vs. Experiment / Gogny D1S / CDFT
    logline("\n--- 4. Benchmark Comparison: 40Ca-Core EM500 3D AMP vs. Published Gogny D1S, CDFT & ENSDF ---")
    logline("  Framework                      | γ_SO3 / shape   | Ex(2_1^+) MeV | Ex(4_1^+) MeV | R_42  | B(E2;2+->0+) W.u.")
    logline(@sprintf("  This work (EM500 std / LOI)    | %5.1f deg triax | %13.3f | %13.3f | %5.2f | %5.2f (std) / %5.2f (LOI)",
                     inv0.gamma_deg, Ex2_1, Ex4_1, R42, be2_std_wu, be2_loi_wu))
    logline("  Gogny D1S 3D AMP+GCM / 5DCH    | 27-30 deg triax |    0.85-1.05  |    2.10-2.50  | 2.3-2.5| 22-28")
    logline("  CDFT (PC-PK1 / DD-PC1 5DCH)    | 25-30 deg triax |    0.80-1.00  |    2.05-2.40  | 2.3-2.6| 21-27")
    logline("  Experiment (ENSDF, 64Ge)       | γ-soft triaxial |        0.902  |        2.053  | 2.28  | 20-26")

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_GE64_GOGNY_CDFT_MAJORANA_QGT_BENCHMARK_PASSED")
    mkpath(dirname(BENCH_REPORT_PATH))
    write(BENCH_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", BENCH_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
