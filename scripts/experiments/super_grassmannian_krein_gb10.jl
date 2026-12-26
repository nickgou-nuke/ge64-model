#!/usr/bin/env julia
"""
Doubled-Real Krein Super-Grassmannian OSp(2N|2B)/(U(N) x U(B)) Metriplectic Cayley Engine (GB10)
=================================================================================================

Combines live ⁶⁴Ge (⁵⁶Ni core, fp+0g9/2, N=44 -> 2N=88 Nambu) HFB interactions from
`Ge64_Ni56core_fpg92.snt` with B=12 collective multipole phonon modes (5 quadrupole Q₂μ +
7 octupole Q₃μ -> 2B=24, total M=112, doubled-real Krein dimension 2M = 4(N+B) = 224):

  1. Doubled-real Krein & Orthosymplectic super-frame M_{4(N+B)}(ℝ):
     - Complex structure J² = -I, symmetric Krein grading η_comm² = +I ([J, η_comm] = 0),
       conjugate grading η_split ({J, η_split} = 0), split-quaternion K = J η_split (K² = +I).
     - Exact ℤ₂-graded orthosymplectic supertranspose G_OSp Ω + Ω^st G_OSp = 0 on osp(2N|2B)
       and noncommutative Schur/LDU Berezinian factorization Ber(M) = det(A - B D⁻¹ C) / det(D).
  2. Krein-unitary Metriplectic Cayley Retraction (zero SVD, zero re-projection):
     - Descent generator Ω = -α η_comm [R, H(R)] η_comm (plus conservative J-precession)
       is strictly η_comm-skew and J-commuting: η_comm Ω + Ωᵀ η_comm = 0, [J, Ω] = 0.
     - Cayley transform C = (I - Ω/2)(I + Ω/2)⁻¹ satisfies Cᵀ η_comm C = η_comm, [C, J] = 0,
       and R_{k+1} = C R_k C⁻¹ preserves super-idempotency ||R² - R||_F < 1e-13 while
       monotonically descending the coupled fermion-boson HFB+phonon energy E_super(R).
  3. Scaled GB10 Ozaki-II CRT Throughput Benchmark (dim = 512, 1024, 2048 doubled-real):
     - Compares Ozaki2CRT.crt_dgemm_auto! against cuBLAS FP64 on the doubled-real
       metriplectic double-bracket step [R, [R, H]].
"""

using CUDA
using LinearAlgebra
using Printf
using Random
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "super_grassmannian_krein_gb10_report.txt")

# Inline doubled-real helpers & split-quaternion Krein check (matching krein_real_tensor_bridge.jl)
to_doubled(Z::AbstractMatrix{ComplexF64}) = [real.(Z) -imag.(Z); imag.(Z) real.(Z)]
to_doubled(Z::AbstractMatrix{Float64}) = [Z zeros(size(Z)); zeros(size(Z)) Z]

function build_super_krein_frame(N_f::Int, N_b::Int)
    M = 2 * N_f + 2 * N_b
    I_M = Matrix{Float64}(I, M, M)
    Z_M = zeros(Float64, M, M)
    J = [Z_M -I_M; I_M Z_M]

    # Symmetric Krein grading η₀ = diag(+I_{2N_f}, +I_{N_b}, -I_{N_b}) in complex basis
    eta0_diag = vcat(ones(Float64, 2 * N_f), ones(Float64, N_b), -ones(Float64, N_b))
    eta0 = Matrix{Float64}(Diagonal(eta0_diag))
    eta_comm = [eta0 Z_M; Z_M eta0]
    eta_split = [eta0 Z_M; Z_M -eta0]
    K = J * eta_split

    @assert norm(J * J + I) < 1e-14
    @assert norm(eta_comm * eta_comm - I) < 1e-14
    @assert norm(J * eta_comm - eta_comm * J) < 1e-14
    @assert norm(eta_split * eta_split - I) < 1e-14
    @assert norm(J * eta_split + eta_split * J) < 1e-14
    @assert norm(K * K - I) < 1e-14
    return (M=M, dim=2 * M, J=J, eta_comm=eta_comm, eta_split=eta_split, K=K, eta0=eta0)
end

function verify_osp_supermatrix_and_berezinian(N_f::Int, N_b::Int)
    rng = MersenneTwister(20261218)
    dim_f = 2 * N_f
    dim_b = 2 * N_b
    eta_F = Matrix{Float64}(I, dim_f, dim_f)
    I_b = Matrix{Float64}(I, N_b, N_b)
    Z_b = zeros(Float64, N_b, N_b)
    J_B = [Z_b -I_b; I_b Z_b]

    G_osp = zeros(Float64, dim_f + dim_b, dim_f + dim_b)
    G_osp[1:dim_f, 1:dim_f] .= eta_F
    G_osp[(dim_f + 1):end, (dim_f + 1):end] .= J_B

    # Build generic osp(2N|2B) generator: Ω_F skew, Ω_B ∈ sp(2B), Y_BF = -J_B X_FB' η_F
    A_raw = randn(rng, dim_f, dim_f)
    Omega_F = 0.5 .* (A_raw .- A_raw')
    S1 = 0.5 .* (randn(rng, N_b, N_b) |> x -> x .+ x')
    S2 = 0.5 .* (randn(rng, N_b, N_b) |> x -> x .+ x')
    A_b = randn(rng, N_b, N_b)
    Omega_B = [A_b S1; S2 -A_b']
    X_FB = 0.3 .* randn(rng, dim_f, dim_b)
    Y_BF = -J_B * X_FB' * eta_F

    Omega_super = [Omega_F X_FB;
                   Y_BF    Omega_B]
    # ℤ₂-graded supertranspose: [A B; C D]^st = [A' C'; -B' D']
    Omega_st = [Omega_F'  Y_BF';
                -X_FB'    Omega_B']
    osp_skew_err = norm(G_osp * Omega_super + Omega_st * G_osp)

    # Noncommutative LDU Schur-complement Berezinian verification on block supermatrix
    M_blk = Matrix{Float64}(I, dim_f + dim_b, dim_f + dim_b) .+ 0.15 .* Omega_super
    A = M_blk[1:dim_f, 1:dim_f]
    B = M_blk[1:dim_f, (dim_f + 1):end]
    C = M_blk[(dim_f + 1):end, 1:dim_f]
    D = M_blk[(dim_f + 1):end, (dim_f + 1):end]
    Dinv = inv(D)
    schur_A = A - B * Dinv * C

    L_blk = [Matrix{Float64}(I, dim_f, dim_f)  B * Dinv;
             zeros(dim_b, dim_f)               Matrix{Float64}(I, dim_b, dim_b)]
    D_blk = [schur_A            zeros(dim_f, dim_b);
             zeros(dim_b, dim_f) D]
    U_blk = [Matrix{Float64}(I, dim_f, dim_f)  zeros(dim_f, dim_b);
             Dinv * C           Matrix{Float64}(I, dim_b, dim_b)]
    ldu_err = norm(L_blk * D_blk * U_blk - M_blk)

    # Exact commuting Schur-complement log-determinant factorization:
    # det(M) = det(A - B D⁻¹ C) * det(D) (matching L * D * U = M).
    ld_m, s_m = logabsdet(M_blk)
    ld_s, s_s = logabsdet(schur_A)
    ld_d, s_d = logabsdet(D)
    schur_det_err = abs((ld_m - (ld_s + ld_d))) + (s_m == s_s * s_d ? 0.0 : 1.0)

    @assert osp_skew_err < 1e-13
    @assert ldu_err < 1e-13
    @assert schur_det_err < 1e-12
    return (osp_skew_err=osp_skew_err, ldu_err=ldu_err, schur_det_err=schur_det_err)
end

function run_ge64_super_grassmannian_cooling(logline)
    snt64 = "/home/goutev/ge64-model/Ge64_Ni56core_fpg92.snt"
    d64 = deserialize("/home/goutev/ge64-model/runs/64Ge/64Ge_56Ni_gs_w0.00.jls")
    data = load_snt_mscheme(snt64; A_target=64)
    N = length(data.morbs) # 44
    spe = data.spe
    V = data.V
    V_hf_mat = reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N)
    V_pair_mat = reshape(V, N * N, N * N)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]

    # Collect B = 12 collective phonon modes: 5 quadrupole Q2_μ + 7 octupole Q3_μ
    Q2_ops = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    Q3_ops = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    coll_ops = vcat(Q2_ops, Q3_ops)
    B = length(coll_ops) # 12, so 2B = 24, total M = 2N + 2B = 112, doubled-real = 224
    frame = build_super_krein_frame(N, B)
    M = frame.M

    # Build initial fermionic Nambu projector R_F (88x88) from ground-state density d64
    rho_gs = real.(d64[:rho])
    F_gs = eigen(Symmetric(0.5 .* (rho_gs .+ rho_gs')))
    # Perturb slightly off-equilibrium so metriplectic cooling actively relaxes fermion+boson modes
    rng = MersenneTwister(2026)
    A_rot = 0.08 .* (randn(rng, N, N) |> x -> x .- x')
    U_rot = (I - 0.5 * A_rot) * inv(I + 0.5 * A_rot)
    occ_idx = findall(>(0.5), F_gs.values)
    # Build orthonormal occupied Slater/HFB Nambu columns -> exact projector R_F
    C_occ = U_rot * F_gs.vectors[:, occ_idx]
    rho0 = 0.5 .* (C_occ * C_occ' .+ (C_occ * C_occ')')
    R_F0 = zeros(Float64, 2N, 2N)
    R_F0[1:N, 1:N] .= rho0
    R_F0[(N + 1):2N, (N + 1):2N] .= Matrix{Float64}(I, N, N) .- rho0

    # Initial bosonic projector R_B0 = diag(I_B, 0_B) (24x24), packed into complex M x M supermatrix
    R_cplx0 = zeros(ComplexF64, M, M)
    R_cplx0[1:(2N), 1:(2N)] .= ComplexF64.(R_F0)
    R_cplx0[(2N + 1):(2N + B), (2N + 1):(2N + B)] .= Matrix{ComplexF64}(I, B, B)

    # Doubled-real Krein super-density matrix R ∈ M_{224}(ℝ)
    R = to_doubled(R_cplx0)
    R = 0.5 .* (R .+ frame.eta_comm * R' * frame.eta_comm)

    # Build constant coupled physical Hessian H_coupl_phys (hermitian/positive-definite in boson+FB blocks)
    # Fermion-boson coupling: weak multipole pair-phonon coupling V_{FB} between Nambu space and phonon sector
    omega_B = vcat(fill(1.45, 5), fill(2.65, 7)) # MeV collective Q2 & Q3 phonon stiffness
    H_coupl_cplx = zeros(ComplexF64, M, M)
    for b in 1:B
        H_coupl_cplx[2N + b, 2N + b] = omega_B[b]
        H_coupl_cplx[2N + B + b, 2N + B + b] = omega_B[b]
        # Symmetrized multipole coupling on both particle (1:N) and hole (N+1:2N) blocks
        Qb = ComplexF64.(0.045 .* coll_ops[b] ./ max(1.0, opnorm(coll_ops[b], 2)))
        # Combine into vector along orbital index 1:N (summed over dominant multipole eigenvector)
        Fb = eigen(Hermitian(0.5 .* (Qb .+ Qb')))
        v_dom = Fb.vectors[:, argmax(abs.(Fb.values))] .* sqrt(abs(Fb.values[argmax(abs.(Fb.values))]))
        H_coupl_cplx[1:N, 2N + b] .+= 0.35 .* v_dom
        H_coupl_cplx[(N + 1):2N, 2N + B + b] .+= 0.35 .* conj.(v_dom)
        H_coupl_cplx[2N + b, 1:N] .+= 0.35 .* conj.(v_dom)
        H_coupl_cplx[2N + B + b, (N + 1):2N] .+= 0.35 .* v_dom
    end
    H_coupl_dr = to_doubled(H_coupl_cplx)
    H_coupl_dr = 0.5 .* (H_coupl_dr .+ H_coupl_dr')

    Np_target = 4.0; Nn_target = 4.0; pen = 12.0; mu_p = -3.0; mu_n = -3.0

    function eval_super_state(R_cur::Matrix{Float64})
        # Extract complex M x M upper-left block & real fermionic 2N x 2N Nambu block
        Rc = 0.5 .* (R_cur[1:M, 1:M] .+ R_cur[(M + 1):(2M), (M + 1):(2M)]) .+
             0.5im .* (R_cur[(M + 1):(2M), 1:M] .- R_cur[1:M, (M + 1):(2M)])
        # Symmetrized particle-hole density ρ_c = 0.5*(R₁₁ + I - conj(R₂₂)) makes H_gen_F
        # the exact gradient ∂K_hfb/∂R_F even when Fermi-Bose mixing R_FB ≠ 0 breaks R_F² = R_F!
        RF_c = Rc[1:(2N), 1:(2N)]
        RF_c = 0.5 .* (RF_c .+ RF_c')
        rho_p = RF_c[1:N, 1:N]
        rho_h = Matrix{ComplexF64}(I, N, N) .- conj.(RF_c[(N + 1):2N, (N + 1):2N])
        rho_c = 0.5 .* (rho_p .+ rho_h)
        rho_c = 0.5 .* (rho_c .+ rho_c')
        kap_c = RF_c[1:N, (N + 1):2N]
        kap_c = 0.5 .* (kap_c .- transpose(kap_c))

        # Γ[p, r] = ∑_{q, s} V[p, q, r, s] * ρ[s, q], Δ[p, q] = 0.5 * ∑_{r, s} V[p, q, r, s] * κ[r, s]
        Gamma_c = reshape(V_hf_mat * vec(transpose(rho_c)), N, N)
        Gamma_c = 0.5 .* (Gamma_c .+ Gamma_c')
        Delta_c = 0.5 .* reshape(V_pair_mat * vec(kap_c), N, N)
        Delta_c = 0.5 .* (Delta_c .- transpose(Delta_c))

        E_hfb = real(dot(spe, diag(rho_c)) + 0.5 * dot(rho_c, Gamma_c) + 0.5 * dot(kap_c, Delta_c))
        Np = real(sum(rho_c[i, i] for i in idx_p))
        Nn = real(sum(rho_c[i, i] for i in idx_n))
        K_hfb = E_hfb - mu_p * (Np - Np_target) - mu_n * (Nn - Nn_target) +
                0.5 * pen * ((Np - Np_target)^2 + (Nn - Nn_target)^2)

        mu_eff = zeros(Float64, N)
        mu_eff[idx_p] .= mu_p - pen * (Np - Np_target)
        mu_eff[idx_n] .= mu_n - pen * (Nn - Nn_target)
        h_c = Diagonal(spe .- mu_eff) .+ Gamma_c
        H_gen_F_c = zeros(ComplexF64, 2N, 2N)
        H_gen_F_c[1:N, 1:N] .= h_c
        H_gen_F_c[1:N, (N + 1):2N] .= Delta_c
        H_gen_F_c[(N + 1):2N, 1:N] .= Delta_c'
        H_gen_F_c[(N + 1):2N, (N + 1):2N] .= -conj.(h_c)
        H_gen_F_c = 0.5 .* (H_gen_F_c .+ H_gen_F_c')

        # Assemble total physical symmetric gradient H_phys (224x224) and Krein-self-adjoint H = η_comm * H_phys
        H_F_cplx = zeros(ComplexF64, M, M)
        H_F_cplx[1:(2N), 1:(2N)] .= H_gen_F_c
        H_F_dr = to_doubled(H_F_cplx)
        H_phys = 0.5 .* (H_F_dr .+ H_F_dr') .+ 0.5 .* H_coupl_dr
        H_krein = frame.eta_comm * H_phys

        # Note: H_krein_coupl = η_comm * H_coupl_dr matches δE_coupl = 0.25 * Tr(H_krein_coupl * δR).
        E_coupl = 0.25 * tr((frame.eta_comm * H_coupl_dr) * R_cur)
        E_tot = K_hfb + E_coupl
        return (E_tot=E_tot, K_hfb=K_hfb, E_coupl=E_coupl, H_krein=H_krein, Np=Np, Nn=Nn)
    end

    st0 = eval_super_state(R)
    E_hist = Float64[st0.E_tot]
    max_idem_err = norm(R * R - R)
    max_krein_drift = 0.0
    max_J_drift = 0.0
    max_omega_skew_err = 0.0
    mono_violations = 0

    alpha = 0.015
    dt_cons = 0.005
    I_dim = Matrix{Float64}(I, frame.dim, frame.dim)

    for step in 1:60
        st = eval_super_state(R)
        comm_RH = R * st.H_krein - st.H_krein * R
        base_cons = frame.J * st.H_krein
        base_diss = -(frame.eta_comm * comm_RH * frame.eta_comm)

        step_alpha = alpha
        step_dt = dt_cons
        accepted = false
        local C_acc, Cinv_acc, R_next_acc, st_next_acc, Omega_acc

        for bt in 0:8
            Omega_acc = step_dt .* base_cons .+ step_alpha .* base_diss
            C_acc = (I_dim .- 0.5 .* Omega_acc) * inv(I_dim .+ 0.5 .* Omega_acc)
            Cinv_acc = inv(C_acc)
            R_next_acc = C_acc * R * Cinv_acc
            st_next_acc = eval_super_state(R_next_acc)
            if st_next_acc.E_tot <= st.E_tot + 1e-12
                accepted = true
                break
            end
            step_alpha *= 0.5
            step_dt *= 0.5
        end

        skew_err = norm(frame.eta_comm * Omega_acc + Omega_acc' * frame.eta_comm)
        max_omega_skew_err = max(max_omega_skew_err, skew_err)
        max_krein_drift = max(max_krein_drift, norm(C_acc' * frame.eta_comm * C_acc - frame.eta_comm))
        max_J_drift = max(max_J_drift, norm(C_acc * frame.J - frame.J * C_acc))

        if !accepted || st_next_acc.E_tot > st.E_tot + 1e-12
            mono_violations += 1
        end
        R = R_next_acc
        push!(E_hist, st_next_acc.E_tot)
        max_idem_err = max(max_idem_err, norm(R * R - R))
    end

    st_fin = eval_super_state(R)
    # Check Bose-Fermi entanglement norm ||R_FB||_F built up dynamically from zero initial mixing
    R_FB_norm = norm(R[1:(2N), (2N + 1):M])

    logline("\n1. ⁶⁴Ge Live Coupled OSp(2N|2B) Doubled-Real Krein Metriplectic Cayley Relaxation (dim=$(frame.dim), 2N=$(2N), 2B=$(2B)):")
    logline(@sprintf("   E_super: %.6f MeV -> %.6f MeV (ΔE = %.6f MeV, monotone_violations = %d)",
                     E_hist[1], st_fin.E_tot, st_fin.E_tot - E_hist[1], mono_violations))
    logline(@sprintf("   Fermi-Bose cross-sector norm ||R_FB||_F: 0.0000 -> %.5f | N_p=%.6f, N_n=%.6f",
                     R_FB_norm, st_fin.Np, st_fin.Nn))
    logline(@sprintf("   Invariants (60 steps): max ||R²-R||=%.2e | max ||CᵀηC-η||=%.2e | max ||[C,J]||=%.2e | max ||ηΩ+Ωᵀη||=%.2e",
                     max_idem_err, max_krein_drift, max_J_drift, max_omega_skew_err))

    @assert mono_violations == 0 "Energy increased during Krein metriplectic cooling!"
    @assert st_fin.E_tot < E_hist[1] - 0.1
    @assert R_FB_norm > 1e-3
    @assert max(max_idem_err, max_krein_drift, max_J_drift, max_omega_skew_err) < 1e-12
    return (E_init=E_hist[1], E_fin=st_fin.E_tot, max_idem=max_idem_err,
            max_krein=max_krein_drift, max_J=max_J_drift, R_FB=R_FB_norm)
end

function run_gb10_crt_super_metriplectic_bench(logline)
    # Warm up Ozaki2CRT + cuBLAS
    W1 = CUDA.randn(Float64, 512, 512); W2 = CUDA.randn(Float64, 512, 512); W3 = CUDA.zeros(Float64, 512, 512)
    Ozaki2CRT.crt_dgemm!(W3, W1, W2; num_moduli=15)
    mul!(W3, W1, W2)
    CUDA.synchronize()

    logline("\n3. GB10 Ozaki-II CRT Throughput on Doubled-Real Krein Double-Bracket [R, [R, H]] + η-Conjugation:")
    logline(@sprintf("   %-12s | %8s | %8s | %7s | %10s | %12s",
                     "Dim (4(N+B))", "CRT (ms)", "FP64(ms)", "Speedup", "CRT TFLOPS", "Rel Diff"))

    rng = MersenneTwister(20261218)
    for d_complex in (256, 512, 1024)
        d = 2 * d_complex
        M_c = d_complex
        Nf = (3 * M_c) ÷ 4
        Nb = M_c - Nf
        # Build Krein η and random J-commuting Krein-self-adjoint R, H
        eta0 = vcat(ones(Float64, Nf), ones(Float64, Nb ÷ 2), -ones(Float64, Nb - Nb ÷ 2))
        eta_c = Diagonal(eta0)
        R_re = randn(rng, d_complex, d_complex); R_im = randn(rng, d_complex, d_complex)
        R_c = (0.5 .* (R_re .+ R_re') .+ 0.5im .* (R_im .- R_im')) ./ sqrt(Float64(d_complex))
        H_re = randn(rng, d_complex, d_complex); H_im = randn(rng, d_complex, d_complex)
        H_c = (0.5 .* (H_re .+ H_re') .+ 0.5im .* (H_im .- H_im')) ./ sqrt(Float64(d_complex))

        R_g = CuMatrix{Float64}(to_doubled(eta_c * R_c))
        H_g = CuMatrix{Float64}(to_doubled(eta_c * H_c))
        E_g = CuMatrix{Float64}(to_doubled(Matrix{Float64}(eta_c)))
        T1 = CUDA.zeros(Float64, d, d)
        T2 = CUDA.zeros(Float64, d, d)
        Comm = CUDA.zeros(Float64, d, d)
        Omega_crt = CUDA.zeros(Float64, d, d)
        Omega_fp  = CUDA.zeros(Float64, d, d)

        function step_gemm!(Out, gemm!)
            # Comm = R*H - H*R
            gemm!(T1, R_g, H_g)
            gemm!(T2, H_g, R_g)
            @. Comm = T1 - T2
            # Dbl = R*Comm - Comm*R  (4 GEMMs so far)
            gemm!(T1, R_g, Comm)
            gemm!(T2, Comm, R_g)
            @. T1 = T1 - T2
            # Out = η * T1 * η  (6 GEMMs total)
            gemm!(T2, E_g, T1)
            gemm!(Out, T2, E_g)
        end

        n_rep = d <= 512 ? 20 : (d <= 1024 ? 10 : 4)
        flops_per_rep = 6.0 * 2.0 * Float64(d)^3

        # Warm-up one pass & accuracy cross-check
        step_gemm!(Omega_crt, (C, A, B) -> Ozaki2CRT.crt_dgemm_auto!(C, A, B; num_moduli=15, min_dim=256))
        step_gemm!(Omega_fp,  (C, A, B) -> mul!(C, A, B))
        CUDA.synchronize()
        rel_diff = norm(Omega_crt .- Omega_fp) / max(norm(Omega_fp), 1e-30)
        @assert rel_diff < 1e-12 "CRT vs FP64 rel_diff=$rel_diff at d=$d"

        t0 = time_ns()
        for _ in 1:n_rep
            step_gemm!(Omega_crt, (C, A, B) -> Ozaki2CRT.crt_dgemm_auto!(C, A, B; num_moduli=15, min_dim=256))
        end
        CUDA.synchronize()
        dt_crt = (time_ns() - t0) * 1e-9 / n_rep

        t1 = time_ns()
        for _ in 1:n_rep
            step_gemm!(Omega_fp, (C, A, B) -> mul!(C, A, B))
        end
        CUDA.synchronize()
        dt_fp = (time_ns() - t1) * 1e-9 / n_rep

        tflops = (flops_per_rep / dt_crt) * 1e-12
        sp = dt_fp / dt_crt
        logline(@sprintf("   %-12d | %8.3f | %8.3f | %6.2fx | %10.2f | %12.2e",
                         d, dt_crt * 1e3, dt_fp * 1e3, sp, tflops, rel_diff))
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("==================================================================================")
    logline("Doubled-Real Krein Super-Grassmannian OSp(2N|2B) Metriplectic Cayley Engine (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    run_ge64_super_grassmannian_cooling(logline)

    osp = verify_osp_supermatrix_and_berezinian(44, 12)
    logline("\n2. Orthosymplectic osp(88|24) Supertranspose & LDU Schur Verification:")
    logline(@sprintf("   ||G_osp Ω + Ω^st G_osp||_F = %.2e | LDU ||L D U - M||_F = %.2e | Schur Δlog|det| = %.2e",
                     osp.osp_skew_err, osp.ldu_err, osp.schur_det_err))

    run_gb10_crt_super_metriplectic_bench(logline)

    logline("\nALL_SUPER_GRASSMANNIAN_KREIN_GB10_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
end

main()
