#!/usr/bin/env julia
#=
Task 1: Triaxial 3D AMP+GCM + MajoranaQGTDiagnostics on 64Ge, 66Ge, 66Se
& 3D Triaxial NL3+TMR RHB MDE(66Se - 66Ge) vs ENSDF
Reuses:
  - amp_gcm_3d_engine.jl + ozaki2_julia_bridge.jl (40Ca-core NN+2n3n 3D AMP+GCM)
  - MajoranaQGTDiagnostics.jl (J=2 Majorana star constellations)
  - dirac_walecka_triaxial_3d_nl3_tmr_gb10.jl (3D triaxial NL3+TMR RHB)
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

BLAS.set_num_threads(4)
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))
include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
include(joinpath(@__DIR__, "dirac_walecka_triaxial_3d_nl3_tmr_gb10.jl"))

const TASK1_REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_ge66_se66_triaxial_amp_gcm_report.txt")

function solve_pn_slater(H::SparseH, Qfield::Matrix{Float64}, idx_p::Vector{Int}, idx_n::Vector{Int},
                         Zv::Int, Nv::Int, C_seed::Matrix{ComplexF64}; n_iter::Int=140,
                         mix::Float64=0.5)
    N = size(C_seed, 1)
    C = copy(C_seed)
    rho = real.(C * C')
    for _ in 1:n_iter
        F = slater_fock_matrix(H, rho) .- Qfield
        F = 0.5 .* (F .+ F')
        C_new = zeros(ComplexF64, N, Zv + Nv)
        Fp = eigvecs(Symmetric(F[idx_p, idx_p]))[:, 1:Zv]
        Fn = eigvecs(Symmetric(F[idx_n, idx_n]))[:, 1:Nv]
        C_new[idx_p, 1:Zv] .= Fp
        C_new[idx_n, (Zv + 1):(Zv + Nv)] .= Fn
        rho_new = real.(C_new * C_new')
        if norm(rho_new - rho) < 1e-10
            C = C_new
            break
        end
        rho = (1.0 - mix) .* rho .+ mix .* rho_new
        C = C_new
    end
    return ComplexF64.(qr(C).Q)[:, 1:(Zv + Nv)]
end

function run_nuc_triaxial_gcm(nuc::String, A_tot::Int, Zv::Int, Nv::Int,
                              snt_path::String, logline::Function)
    data = load_snt_mscheme(snt_path; A_target=A_tot)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=14, n_gamma=12)

    idx_p = [i for i in eachindex(data.morbs) if data.morbs[i].tz == -1]
    idx_n = [i for i in eachindex(data.morbs) if data.morbs[i].tz == 1]

    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20_op = real.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22_op = real.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                           (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))

    # Seed unconstrained triaxial minimum via soft triaxial kick then relaxation
    N = length(data.morbs)
    C_init = zeros(ComplexF64, N, Zv + Nv)
    H_kick = diagm(data.spe) .- 0.15 .* Q20_op .+ 0.10 .* Q22_op
    C_init[idx_p, 1:Zv] .= eigvecs(Symmetric(H_kick[idx_p, idx_p]))[:, 1:Zv]
    C_init[idx_n, (Zv + 1):(Zv + Nv)] .= eigvecs(Symmetric(H_kick[idx_n, idx_n]))[:, 1:Nv]
    C_kicked = solve_pn_slater(H, 0.15 .* Q20_op .- 0.10 .* Q22_op, idx_p, idx_n, Zv, Nv, C_init; n_iter=60)
    C0 = solve_pn_slater(H, zeros(N, N), idx_p, idx_n, Zv, Nv, C_kicked; n_iter=160)

    specs = [
        ("GS_min",   0.00,  0.00),
        ("Pro",     +0.18, -0.09),
        ("Tri_max",  0.00, +0.25),
        ("Obl",     -0.22, +0.12),
        ("Soft",    -0.15, -0.10),
    ]
    basis5 = Matrix{ComplexF64}[]
    logline(@sprintf("\n--- %s (Z_val=%d, N_val=%d, A=%d): 5-State Triaxial Manifold ---", nuc, Zv, Nv, A_tot))
    for (lbl, l20, l22) in specs
        Cq = (l20 == 0.0 && l22 == 0.0) ? C0 :
             solve_pn_slater(H, l20 .* Q20_op .+ l22 .* Q22_op, idx_p, idx_n, Zv, Nv, C0; n_iter=120)
        rho = Cq * Cq'
        Eq = real(slater_two_body_energy(H, rho))
        invq = quadrupole_tensor_invariants(rho, Qfull)
        logline(@sprintf("  Gen %-8s: E_HF=%10.5f MeV | Qtot=%6.2f | gamma_SO3=%5.1f deg",
                         lbl, Eq, invq.Qtot, invq.gamma_deg))
        push!(basis5, Cq)
    end

    Q2_p = build_multipole_operators(data, 2, A_tot; e_p=1.0, e_n=0.0)
    Q2_n = build_multipole_operators(data, 2, A_tot; e_p=0.0, e_n=1.0)
    ker_p = compute_amp_gcm_kernels(basis5, H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_p)
    ker_n = compute_amp_gcm_kernels(basis5, H, Pi_op, grid, [0, 2, 4]; parity=1, Q2=Q2_n)

    s0 = solve_hill_wheeler_ozaki(ker_p.Nmat[0], ker_p.Hmat[0]; norm_cut=1e-3, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
    s2 = solve_hill_wheeler_ozaki(ker_p.Nmat[2], ker_p.Hmat[2]; norm_cut=1e-3, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
    s4 = solve_hill_wheeler_ozaki(ker_p.Nmat[4], ker_p.Hmat[4]; norm_cut=1e-3, tol=1e-12, use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)

    E0 = s0.evals[1]
    # Pick lowest physical 2+ / 4+ state with Ex > 0.05 MeV above 0+_1 (ejecting any near-null ghost)
    idx2 = findfirst(e -> e - E0 > 0.05, s2.evals)
    idx2 === nothing && (idx2 = 1)
    idx4 = findfirst(e -> e - E0 > 0.05, s4.evals)
    idx4 === nothing && (idx4 = 1)
    ex2 = s2.evals[idx2] - E0
    ex4 = s4.evals[idx4] - E0
    r42 = ex4 / ex2

    wu2 = weisskopf_EL(2, A_tot)
    Mst = length(basis5)
    mp20 = compute_BEL(2, 2, s2.vecs[:, idx2], 0, s0.vecs[:, 1], ker_p.Q2int[2], Mst).rme
    mn20 = compute_BEL(2, 2, s2.vecs[:, idx2], 0, s0.vecs[:, 1], ker_n.Q2int[2], Mst).rme
    b20_bare = abs2(1.0 * mp20) / 5.0
    b20_std  = abs2(1.5 * mp20 + 0.5 * mn20) / 5.0

    # Extract J=2 Majorana stars from the physical 2+_1 state norm-projected K-amplitudes
    v2 = s2.vecs[:, idx2]
    N2 = ker_p.Nmat[2]
    n2_v = N2 * v2
    ck = zeros(ComplexF64, 5)
    for k_idx in 1:5
        idxs = k_idx:5:(5 * Mst)
        ck[k_idx] = sum(conj(v2[i]) * n2_v[i] for i in idxs)
    end
    ck_amp = ComplexF64[v2[k] for k in 1:5]
    if norm(ck_amp) < 1e-12
        ck_amp = ComplexF64[sqrt(max(0.0, real(ck[k]))) for k in 1:5]
    end
    ck_amp ./= norm(ck_amp)
    maj = MajoranaQGTDiagnostics.majorana_stars(2.0, ck_amp)
    mult = MajoranaQGTDiagnostics.constellation_multipoles(maj.stars_S2)

    top_n2 = sort(real.(s2.norm_eigs); rev=true)
    logline(@sprintf("  GCM [cut=1e-3, kept J=2: %d/%d, top norm_eigs=%s]: E(0+_1)=%10.4f | Ex(2+_1)=%.4f | Ex(4+_1)=%.4f | R42=%.3f",
                     length(s2.evals), length(top_n2),
                     join([@sprintf("%.2e", x) for x in top_n2[1:min(4, end)]], ","),
                     E0, ex2, ex4, r42))
    logline(@sprintf("  B(E2; 2+_1->0+_1): bare(1.0,0.0)=%.2f W.u. (%.1f e^2fm^4) | std(1.5,0.5)=%.2f W.u. (%.1f e^2fm^4)",
                     b20_bare / wu2, b20_bare, b20_std / wu2, b20_std))
    logline(@sprintf("  Majorana 2+_1 stars: T2=%.4f | T4=%.4f | min_sep=%.4f",
                     mult.T2, mult.T4, maj.min_star_separation))

    return (; nuc, E0, ex2, ex4, r42, b20_bare_wu=b20_bare/wu2, b20_std_wu=b20_std/wu2, mult, min_sep=maj.min_star_separation)
end

function run_task1()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("==========================================================================================")
    logline("Task 1: Triaxial 3D AMP+GCM + MajoranaQGTDiagnostics (64Ge, 66Ge, 66Se) & 3D NL3+TMR MDE")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==========================================================================================")

    snt_2n3n = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT_2n3n.snt"
    g64 = run_nuc_triaxial_gcm("64Ge", 64, 12, 12, snt_2n3n, logline)
    g66 = run_nuc_triaxial_gcm("66Ge", 66, 12, 14, snt_2n3n, logline)
    s66 = run_nuc_triaxial_gcm("66Se", 66, 14, 12, snt_2n3n, logline)

    logline("\n--- AGATA Collectivity Drop Summary (40Ca-core NN+2n3n 3D AMP+GCM vs ENSDF) ---")
    logline(@sprintf("  B(E2; 2_1+->0_1+) std(1.5,0.5): 64Ge=%.2f W.u. (ENSDF 27.0) -> 66Ge=%.2f W.u. (ENSDF 12.0) | ratio=%.3f",
                     g64.b20_std_wu, g66.b20_std_wu, g64.b20_std_wu / g66.b20_std_wu))
    logline(@sprintf("  B(E2; 2_1+->0_1+) bare(1.0,0.0): 64Ge=%.2f W.u. -> 66Ge=%.2f W.u. | 66Se=%.2f W.u.",
                     g64.b20_bare_wu, g66.b20_bare_wu, s66.b20_bare_wu))

    # Part 2: 3D Triaxial NL3+TMR RHB for 66Se vs 66Ge (testing deformed MDE vs ENSDF +21.479 MeV)
    logline("\n--- Part 2: Full 3D Triaxial NL3+TMR RHB (N_sh=5) MDE(66Se - 66Ge) ---")
    se66_sph = solve_triaxial_3d_nl3_tmr("66Se_sph", 34, 32; N_sh=5, N_B=16, N_1d=20, beta_target=0.00, gamma_deg_target=0.0, C2=0.001, max_iter=200)
    ge66_sph = solve_triaxial_3d_nl3_tmr("66Ge_sph", 32, 34; N_sh=5, N_B=16, N_1d=20, beta_target=0.00, gamma_deg_target=0.0, C2=0.001, max_iter=200)
    se66_tri = solve_triaxial_3d_nl3_tmr("66Se_tri", 34, 32; N_sh=5, N_B=16, N_1d=20, beta_target=0.22, gamma_deg_target=30.0, C2=0.001, max_iter=200)
    ge66_tri = solve_triaxial_3d_nl3_tmr("66Ge_tri", 32, 34; N_sh=5, N_B=16, N_1d=20, beta_target=0.22, gamma_deg_target=30.0, C2=0.001, max_iter=200)

    mde_sph = se66_sph.E_tot - ge66_sph.E_tot
    mde_tri = se66_tri.E_tot - ge66_tri.E_tot
    logline(@sprintf("  Spherical (beta=0.00): E(66Se)=%.3f, E(66Ge)=%.3f MeV | MDE=%.3f MeV (ENSDF=+21.479 MeV)",
                     se66_sph.E_tot, ge66_sph.E_tot, mde_sph))
    logline(@sprintf("  Triaxial  (beta=0.22, gamma=30°): E(66Se)=%.3f, E(66Ge)=%.3f MeV | MDE=%.3f MeV (shift=%+.3f MeV)",
                     se66_tri.E_tot, ge66_tri.E_tot, mde_tri, mde_tri - mde_sph))

    @assert g64.ex2 > 0.0 && g66.ex2 > 0.0 && s66.ex2 > 0.0 "Expected positive Ex(2+_1) after ejecting ghosts!"
    @assert g64.ex4 > g64.ex2 && g66.ex4 > g66.ex2 && s66.ex4 > s66.ex2 "Expected normal spin ordering Ex(4+) > Ex(2+)!"
    @assert g64.b20_std_wu > 0.0 && g66.b20_std_wu > 0.0 && s66.b20_std_wu > 0.0
    @assert mde_tri > 0.0 && mde_sph > 0.0

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_TASK1_TRIAXIAL_AMP_GCM_MIRROR_CHECKS_PASSED")
    mkpath(dirname(TASK1_REPORT_PATH))
    write(TASK1_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", TASK1_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_task1()
end
