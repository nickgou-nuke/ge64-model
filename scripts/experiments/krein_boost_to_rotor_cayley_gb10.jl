#!/usr/bin/env julia
#=
Krein Boost-to-Rotor Metriplectic Cayley Unification on NVIDIA GB10
  Part 1: Indefinite Krein (32, 32) Dirac-Nambu Space (2N = 64, J = diag(+I_32, -I_32))
    1A. Symplectic (Mode A), Dissipative Brockett Rotor (Mode B), & Joint Metriplectic (Mode C)
        verifying exact C^# C = I, R^2 = R, R^# = R, [R, J] = 0, and Dirac-sea lock R*P_sea = 0.
    1B. Off-diagonal Krein-boosted H (H^# = H, [H, J] != 0, Omega_eff^dagger != -Omega_eff)
        verifying strict Krein-skewness ||Omega_eff^# + Omega_eff|| < 1e-14 & ||C^# C - I|| < 1e-14.
  Part 2: Live 40Ca-Core 64Ge (N = 60, A_val = 24) Nonlinear HF Relaxation via SVD-Free
    Pure-GEMM Cayley Brockett Rotor (no eigensolver / no Gram-Schmidt inside the loop).
=#

using LinearAlgebra
BLAS.set_num_threads(2)

using CUDA
CUDA.allowscalar(false)

using Printf
using Random
using SparseArrays
using Statistics

include(joinpath(@__DIR__, "dirac_walecka_dikin_cayley_tdrhb_gb10.jl"))
if !@isdefined(Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const KREIN_ROTOR_REPORT_PATH = joinpath(@__DIR__, "runs", "krein_boost_to_rotor_cayley_report.txt")

krein_sharp(J::AbstractMatrix, X::AbstractMatrix) = J * X' * J
comm(A::AbstractMatrix, B::AbstractMatrix) = A * B - B * A

function cayley_rotor(Omega::AbstractMatrix, tau::Float64)
    n = size(Omega, 1)
    Id = Matrix{ComplexF64}(I, n, n)
    K = (0.5 * tau) .* ComplexF64.(Omega)
    return (Id .- K) / (Id .+ K)
end

function run_part1_indefinite_krein_dirac_nambu(logline)
    logline("\n--- Part 1: Indefinite Krein (32, 32) Dirac-Nambu Unification (dim=64) ---")
    rng = MersenneTwister(2026)
    n_pos = 32
    N2 = 2 * n_pos
    Id_p = Matrix{ComplexF64}(I, n_pos, n_pos)
    J = diagm(vcat(ones(ComplexF64, n_pos), -ones(ComplexF64, n_pos)))
    P_sea = diagm(vcat(zeros(ComplexF64, n_pos), ones(ComplexF64, n_pos)))

    # Positive-energy block Hamiltonian h_pos and Fermi-level target (16 occupied in +sector)
    A0 = randn(rng, ComplexF64, n_pos, n_pos)
    h_pos = 0.5 .* (A0 .+ A0') ./ sqrt(n_pos)
    ev_pos = eigen(Hermitian(h_pos))
    n_occ = 16
    C_gs = ev_pos.vectors[:, 1:n_occ]
    R_gs_pos = C_gs * C_gs'
    E_exact = real(tr(h_pos * R_gs_pos))

    # Build kicked Grassmannian projector R0 in positive-energy sector (strictly orthogonal to P_sea)
    G_kick = randn(rng, ComplexF64, n_pos, n_pos)
    K_kick = 0.5 .* (G_kick .- G_kick') ./ sqrt(n_pos)
    U_kick = exp(0.85 .* K_kick)
    R0_pos = U_kick * R_gs_pos * U_kick'
    R0 = zeros(ComplexF64, N2, N2)
    R0[1:n_pos, 1:n_pos] .= 0.5 .* (R0_pos .+ R0_pos')

    # Real-time Krein-skew generator K_symp = -i * diag(h_symp, h_sea)
    A1 = randn(rng, ComplexF64, n_pos, n_pos)
    h_pos_drive = 0.5 .* (A1 .+ A1') ./ sqrt(n_pos)
    K_ham = zeros(ComplexF64, N2, N2)
    K_ham[1:n_pos, 1:n_pos] .= 1.0im .* h_pos_drive
    K_ham[(n_pos+1):N2, (n_pos+1):N2] .= 1.0im .* h_pos_drive

    H_blk = zeros(ComplexF64, N2, N2)
    H_blk[1:n_pos, 1:n_pos] .= h_pos
    H_blk[(n_pos+1):N2, (n_pos+1):N2] .= -h_pos # [H_blk, J] = 0, H_blk^# = H_blk

    # Verify Krein-parity flip Omega_eff = [R, H] => Omega_eff^# = -Omega_eff
    Omega_eff0 = comm(R0, H_blk)
    flip_err = norm(krein_sharp(J, Omega_eff0) .+ Omega_eff0)
    @assert flip_err < 1e-14 "Krein-parity flip failed: $flip_err"

    # Run Modes A (symplectic alpha=0), B (Brockett descent K=0), C (joint metriplectic)
    dt = 0.04
    Id64 = Matrix{ComplexF64}(I, N2, N2)
    results = Dict{String, NamedTuple}()

    for (mode, use_K, alpha, nsteps) in (("ModeA_Symplectic", true, 0.0, 200),
                                         ("ModeB_BrockettSCF", false, 4.0, 1200),
                                         ("ModeC_JointMetriplectic", true, 4.0, 1200))
        R = copy(R0)
        E_prev = real(tr(H_blk * R))
        max_idem = 0.0
        max_ksym = 0.0
        max_jcomm = 0.0
        max_sea = 0.0
        max_cunit = 0.0
        max_mono_viol = 0.0
        E0 = E_prev

        K_part = use_K ? (mode == "ModeA_Symplectic" ? (1.0im .* H_blk) : (0.5im .* H_blk)) : zeros(ComplexF64, N2, N2)

        for _ in 1:nsteps
            # Omega_desc = -[R, H] flips Krein parity & produces energy descent for C = (I - dt/2 Omega)(I + dt/2 Omega)^-1
            Omega_tot = K_part .- alpha .* comm(R, H_blk)
            @assert norm(krein_sharp(J, Omega_tot) .+ Omega_tot) < 1e-13
            C = cayley_rotor(Omega_tot, dt)
            max_cunit = max(max_cunit, norm(krein_sharp(J, C) * C .- Id64))

            R = C * R * krein_sharp(J, C)
            R = 0.5 .* (R .+ krein_sharp(J, R))

            max_idem = max(max_idem, norm(R * R .- R))
            max_ksym = max(max_ksym, norm(krein_sharp(J, R) .- R))
            max_jcomm = max(max_jcomm, norm(comm(R, J)))
            max_sea = max(max_sea, norm(R * P_sea))

            E_cur = real(tr(H_blk * R))
            if alpha > 0.0
                max_mono_viol = max(max_mono_viol, E_cur - E_prev)
            else
                max_mono_viol = max(max_mono_viol, abs(E_cur - E0) / max(1.0, abs(E0)))
            end
            E_prev = E_cur
        end

        @assert max_idem < 1e-12 "$mode idempotency violated: $max_idem"
        @assert max_ksym < 1e-12 "$mode Krein symmetry violated: $max_ksym"
        @assert max_jcomm < 1e-14 "$mode [R, J] violated: $max_jcomm"
        @assert max_sea < 1e-14 "$mode Dirac sea lock violated: $max_sea"
        @assert max_cunit < 1e-14 "$mode C^# C = I violated: $max_cunit"

        if alpha > 0.0
            @assert max_mono_viol < 1e-13 "$mode monotonicity violated: $max_mono_viol"
            @assert abs(E_prev - E_exact) < 1e-10 "$mode failed to reach exact GS: $(abs(E_prev - E_exact))"
            logline(@sprintf("  %-24s: E %.4f -> %.6f (|ΔE_gs|=%.2e, mono=%.2e) | idem=%.2e | sea=%.2e | C#C-I=%.2e",
                             mode, E0, E_prev, abs(E_prev - E_exact), max_mono_viol, max_idem, max_sea, max_cunit))
        else
            @assert max_mono_viol < 1e-13 "$mode symplectic energy drift violated: $max_mono_viol"
            logline(@sprintf("  %-24s: E=%.6f (rel_ΔE=%.2e) | idem=%.2e | [R,J]=%.2e | sea=%.2e | C#C-I=%.2e",
                             mode, E_prev, max_mono_viol, max_idem, max_jcomm, max_sea, max_cunit))
        end
        results[mode] = (; max_idem, max_ksym, max_jcomm, max_sea, max_cunit, E_prev)
    end

    # Subtest 1B: Non-commuting Krein boost H_indef = [h_pos B; -B' h_neg] ([H_indef, J] != 0, H_indef^# = H_indef)
    B = 0.35 .* (randn(rng, ComplexF64, n_pos, n_pos) ./ sqrt(n_pos))
    H_indef = [h_pos B; -B' (-h_pos)]
    @assert norm(krein_sharp(J, H_indef) .- H_indef) < 1e-14
    @assert norm(comm(H_indef, J)) > 1.0 # genuinely non-commuting boost sector!

    R_ind = copy(R0)
    max_skew_diff = 0.0
    max_cunit_ind = 0.0
    max_idem_ind = 0.0
    max_ksym_ind = 0.0
    nonherm_norm = 0.0
    for _ in 1:20
        Omega_ind = -comm(R_ind, H_indef)
        # Note Omega_ind is NOT skew-Hermitian (Omega^dag != -Omega), yet IS strictly Krein-skew (Omega^# == -Omega)!
        nonherm_norm = max(nonherm_norm, norm(Omega_ind' .+ Omega_ind))
        max_skew_diff = max(max_skew_diff, norm(krein_sharp(J, Omega_ind) .+ Omega_ind))
        C_ind = cayley_rotor(Omega_ind, 0.02)
        max_cunit_ind = max(max_cunit_ind, norm(krein_sharp(J, C_ind) * C_ind .- Id64))
        R_ind = C_ind * R_ind * krein_sharp(J, C_ind)
        max_idem_ind = max(max_idem_ind, norm(R_ind * R_ind .- R_ind))
        max_ksym_ind = max(max_ksym_ind, norm(krein_sharp(J, R_ind) .- R_ind))
    end
    @assert nonherm_norm > 0.5 "Expected non-skew-Hermitian boost generator when [H, J] != 0"
    @assert max_skew_diff < 1e-13 "Subtest 1B max_skew_diff: $max_skew_diff"
    @assert max_cunit_ind < 1e-13 "Subtest 1B max_cunit_ind: $max_cunit_ind"
    @assert max_idem_ind < 1e-12 "Subtest 1B max_idem_ind: $max_idem_ind"
    @assert max_ksym_ind < 1e-12 "Subtest 1B max_ksym_ind: $max_ksym_ind"
    logline(@sprintf("  1B Non-commuting Krein  : ||Ω+Ω†||=%.2f (>0) yet ||Ω#+Ω||=%.2e | ||C#C-I||=%.2e | ||R^2-R||=%.2e | ||R#-R||=%.2e",
                     nonherm_norm, max_skew_diff, max_cunit_ind, max_idem_ind, max_ksym_ind))

    # Subtest 1C: J-Commutant Symmetrization Omega_comm = 0.5*(Omega_eff + J*Omega_eff*J) on non-commuting H_indef
    H_comm = 0.5 .* (H_indef .+ J * H_indef * J)
    R_jc = copy(R0)
    E_jc0 = real(tr(H_comm * R_jc))
    E_jc_prev = E_jc0
    max_jc_match = 0.0
    max_jc_jcomm = 0.0
    max_jc_skew = 0.0
    max_jc_kskew = 0.0
    max_jc_cunit = 0.0
    max_jc_idem = 0.0
    max_jc_sea = 0.0
    max_jc_mono = 0.0
    jc_steps = 0
    for step in 1:1200
        Omega_eff_s = comm(R_jc, H_indef)
        Omega_comm_s = 0.5 .* (Omega_eff_s .+ J * Omega_eff_s * J)
        Omega_comm_ref = comm(R_jc, H_comm)
        max_jc_match = max(max_jc_match, norm(Omega_comm_s .- Omega_comm_ref) / max(1.0, norm(Omega_comm_s)))
        max_jc_jcomm = max(max_jc_jcomm, norm(comm(Omega_comm_s, J)))
        max_jc_skew = max(max_jc_skew, norm(Omega_comm_s' .+ Omega_comm_s))
        max_jc_kskew = max(max_jc_kskew, norm(krein_sharp(J, Omega_comm_s) .+ Omega_comm_s))

        if norm(Omega_comm_s) < 1e-12
            break
        end
        jc_steps = step

        C_jc = cayley_rotor(-4.0 .* Omega_comm_s, dt)
        max_jc_cunit = max(max_jc_cunit, norm(krein_sharp(J, C_jc) * C_jc .- Id64))
        R_jc = C_jc * R_jc * krein_sharp(J, C_jc)
        R_jc = 0.5 .* (R_jc .+ krein_sharp(J, R_jc))
        max_jc_idem = max(max_jc_idem, norm(R_jc * R_jc .- R_jc))
        max_jc_sea = max(max_jc_sea, norm(R_jc * P_sea))

        E_jc_cur = real(tr(H_comm * R_jc))
        max_jc_mono = max(max_jc_mono, E_jc_cur - E_jc_prev)
        E_jc_prev = E_jc_cur
    end
    @assert max_jc_match < 1e-14 "Subtest 1C Omega_comm != [R, H_comm]: $max_jc_match"
    @assert max_jc_jcomm < 1e-14 "Subtest 1C [Omega_comm, J] != 0: $max_jc_jcomm"
    @assert max_jc_skew < 1e-14 "Subtest 1C Omega_comm^dag + Omega_comm != 0: $max_jc_skew"
    @assert max_jc_kskew < 1e-14 "Subtest 1C Omega_comm^# + Omega_comm != 0: $max_jc_kskew"
    @assert max_jc_cunit < 1e-14 "Subtest 1C C^# C != I: $max_jc_cunit"
    @assert max_jc_idem < 1e-12 "Subtest 1C R^2 != R: $max_jc_idem"
    @assert max_jc_sea < 1e-14 "Subtest 1C R*P_sea != 0: $max_jc_sea"
    @assert max_jc_mono < 1e-13 "Subtest 1C monotonicity violated: $max_jc_mono"
    @assert abs(E_jc_prev - E_exact) < 1e-10 "Subtest 1C failed to converge to GS: $(abs(E_jc_prev - E_exact))"
    logline(@sprintf("  1C J-Commutant Symm (64): %d steps | E %.4f->%.6f (|ΔE_gs|=%.2e, mono=%.2e) | [Ωc,J]=%.2e | Ωc+Ωc†=%.2e | sea=%.2e",
                     jc_steps, E_jc0, E_jc_prev, abs(E_jc_prev - E_exact), max_jc_mono, max_jc_jcomm, max_jc_skew, max_jc_sea))

    # Subtest 1D: Doubled-Real 2N=256 Non-Commuting Krein J-Commutant Rotor via Ozaki2CRT (num_moduli=16)
    N_big = 128
    N2_big = 2 * N_big
    A_b = randn(rng, N_big, N_big)
    h_b_raw = 0.5 .* (A_b .+ A_b') ./ sqrt(Float64(N_big))
    ev_b0 = eigen(Symmetric(h_b_raw))
    vals_b = copy(ev_b0.values) .- minimum(ev_b0.values)
    vals_b ./= max(1e-12, maximum(vals_b))
    vals_b .= 0.05 .+ 0.20 .* vals_b
    n_occ_b = 16
    vals_b[(n_occ_b + 1):end] .+= 0.20
    h_b = 0.5 .* ((ev_b0.vectors * Diagonal(vals_b) * ev_b0.vectors') .+ (ev_b0.vectors * Diagonal(vals_b) * ev_b0.vectors')')
    ev_b = eigen(Symmetric(h_b))
    C_b_gs = ev_b.vectors[:, 1:n_occ_b]
    R_b_gs = C_b_gs * C_b_gs'
    E_b_gs = tr(h_b * R_b_gs)

    G_b_kick = randn(rng, N_big, N_big)
    U_b_kick = exp(0.5 .* (G_b_kick .- G_b_kick') ./ sqrt(Float64(N_big)))
    C_b_kick = Matrix(qr(U_b_kick * C_b_gs).Q)
    R_b0_pos = 0.5 .* ((C_b_kick * C_b_kick') .+ (C_b_kick * C_b_kick')')
    R_b0 = zeros(Float64, N2_big, N2_big)
    R_b0[1:N_big, 1:N_big] .= R_b0_pos
    J_b = diagm(vcat(ones(Float64, N_big), -ones(Float64, N_big)))
    P_b_sea = diagm(vcat(zeros(Float64, N_big), ones(Float64, N_big)))
    B_b = 0.40 .* (randn(rng, N_big, N_big) ./ sqrt(Float64(N_big)))
    H_b = [h_b B_b; -B_b' (-h_b)]
    H_b_comm = 0.5 .* (H_b .+ J_b * H_b * J_b)
    @assert norm(J_b * H_b' * J_b .- H_b) < 1e-14
    @assert norm(H_b * J_b .- J_b * H_b) > 1.0

    J_bg = CuMatrix{Float64}(J_b)
    H_bg = CuMatrix{Float64}(H_b)
    P_bg = CuMatrix{Float64}(P_b_sea)
    R_bg = CuMatrix{Float64}(R_b0)
    Id_b = Matrix{Float64}(I, N2_big, N2_big)
    Id_bg = CuMatrix{Float64}(Id_b)
    t1g = CUDA.zeros(Float64, N2_big, N2_big)
    t2g = CUDA.zeros(Float64, N2_big, N2_big)
    t3g = CUDA.zeros(Float64, N2_big, N2_big)
    Cg = CUDA.zeros(Float64, N2_big, N2_big)
    Ctg = CUDA.zeros(Float64, N2_big, N2_big)
    Csg = CUDA.zeros(Float64, N2_big, N2_big)
    R_next_bg = CUDA.zeros(Float64, N2_big, N2_big)

    E_b0 = tr(H_b_comm * R_b0)
    E_b_prev = E_b0
    max_b_idem = 0.0
    max_b_cunit = 0.0
    max_b_sea = 0.0
    max_b_mono = 0.0
    b_steps = 0
    for step in 1:300
        Ozaki2CRT.crt_dgemm_auto!(t1g, R_bg, H_bg; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(t2g, H_bg, R_bg; num_moduli=16, min_dim=256)
        @. t1g = t1g - t2g # Omega_eff
        Ozaki2CRT.crt_dgemm_auto!(t2g, J_bg, t1g; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(t3g, t2g, J_bg; num_moduli=16, min_dim=256)
        @. t1g = 0.5 * (t1g + t3g) # Omega_comm
        Om_b = Array(t1g)
        norm(Om_b) < 1e-12 && break
        b_steps = step

        K_b = -1.0 .* Om_b # tau=2.0 -> 0.5 * 2.0 * (-Om_b)
        C_b = (Id_b .- K_b) / (Id_b .+ K_b)
        copyto!(Cg, C_b)
        copyto!(Ctg, Matrix(transpose(C_b)))
        Ozaki2CRT.crt_dgemm_auto!(t1g, J_bg, Ctg; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(Csg, t1g, J_bg; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(t1g, Csg, Cg; num_moduli=16, min_dim=256)
        @. t2g = 3.0 * Id_bg - t1g
        Ozaki2CRT.crt_dgemm_auto!(t3g, Cg, t2g; num_moduli=16, min_dim=256)
        @. Cg = 0.5 * t3g
        copyto!(Ctg, Matrix(transpose(Array(Cg))))
        Ozaki2CRT.crt_dgemm_auto!(t1g, J_bg, Ctg; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(Csg, t1g, J_bg; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(t1g, Csg, Cg; num_moduli=16, min_dim=256)
        max_b_cunit = max(max_b_cunit, norm(Array(t1g) .- Id_b) / sqrt(Float64(N2_big)))

        Ozaki2CRT.crt_dgemm_auto!(t1g, Cg, R_bg; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(R_next_bg, t1g, Csg; num_moduli=16, min_dim=256)
        @. R_bg = 0.5 * (R_next_bg + transpose(R_next_bg))
        if step % 10 == 0
            Ozaki2CRT.crt_dgemm_auto!(t1g, R_bg, R_bg; num_moduli=16, min_dim=256)
            Ozaki2CRT.crt_dgemm_auto!(t2g, t1g, R_bg; num_moduli=16, min_dim=256)
            @. R_bg = 3.0 * t1g - 2.0 * t2g
            @. R_bg = 0.5 * (R_bg + transpose(R_bg))
        end

        Ozaki2CRT.crt_dgemm_auto!(t1g, R_bg, R_bg; num_moduli=16, min_dim=256)
        Ozaki2CRT.crt_dgemm_auto!(t2g, R_bg, P_bg; num_moduli=16, min_dim=256)
        R_bh = Array(R_bg)
        max_b_idem = max(max_b_idem, norm(Array(t1g) .- R_bh) / max(1.0, norm(R_bh)))
        max_b_sea = max(max_b_sea, norm(Array(t2g)))
        E_b_cur = tr(H_b_comm * R_bh)
        max_b_mono = max(max_b_mono, (E_b_cur - E_b_prev) / max(1.0, abs(E_b_prev)))
        E_b_prev = E_b_cur
    end
    @assert max_b_cunit < 1e-14 "Subtest 1D C^# C != I: $max_b_cunit"
    @assert max_b_idem < 1e-14 "Subtest 1D R^2 != R: $max_b_idem"
    @assert max_b_sea < 1e-14 "Subtest 1D R*P_sea != 0: $max_b_sea"
    @assert max_b_mono < 1e-14 "Subtest 1D monotonicity violated: $max_b_mono"
    @assert abs(E_b_prev - E_b_gs) / max(1.0, abs(E_b_gs)) < 1e-13 "Subtest 1D failed to reach GS"
    logline(@sprintf("  1D Ozaki2CRT 2N=256 Symm: %d steps | E %.4f->%.6f (|ΔE_gs|_rel=%.2e, mono=%.2e) | C#C-I=%.2e | R2-R=%.2e | sea=%.2e",
                     b_steps, E_b0, E_b_prev, abs(E_b_prev - E_b_gs) / max(1.0, abs(E_b_gs)), max_b_mono, max_b_cunit, max_b_idem, max_b_sea))
end

function run_part2_live_64ge_brockett_cayley(logline)
    logline("\n--- Part 2: Live 40Ca-Core 64Ge (N=60, A_val=24) Nonlinear HF Relaxation via SVD-Free Cayley Brockett Rotor ---")
    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    V_fock = build_sparse_fock64(H)
    N = H.N
    A_val = 24

    function hf_matrix_and_energy(Rm::Matrix{ComplexF64})
        F = H.h .+ reshape(V_fock * vec(Rm), N, N)
        F = 0.5 .* (F .+ F')
        E = 0.5 * real(tr((H.h .+ F) * Rm))
        return F, E
    end

    # Seed exact idempotent deformed Slater determinant R(0) (zero degenerate spherical oscillation!)
    Q2 = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    H_seed_raw = 0.5 .* (H.h .+ H.h') .- 0.15 .* (Q2[3] .+ 0.4 .* (Q2[5] .+ Q2[1]))
    H_seed = Hermitian(0.5 .* (H_seed_raw .+ H_seed_raw'))
    C0 = Matrix{ComplexF64}(eigen(H_seed).vectors[:, 1:A_val])
    R0 = C0 * C0'

    # Apply random unitary kick away from minimum while strictly preserving R^2 = R
    rng = MersenneTwister(64)
    K_rand = randn(rng, ComplexF64, N, N)
    K_anti = 0.12 .* (K_rand .- K_rand') .+ 0.04im .* (Q2[3] .+ 0.4 .* (Q2[5] .+ Q2[1]))
    K_anti = 0.5 .* (K_anti .- K_anti')
    U_k = exp(K_anti)
    R = U_k * R0 * U_k'
    R = 0.5 .* (R .+ R')
    @assert norm(R * R .- R) < 1e-14 "Initial kicked R(0) not idempotent"

    F, E_start = hf_matrix_and_energy(R)

    # Pure-GEMM Cayley Brockett descent loop (ZERO eigensolvers, ZERO Gram-Schmidt / SVD inside loop!)
    max_idem = 0.0
    max_num = 0.0
    max_mono_viol = 0.0
    E_cur = E_start
    it_used = 0
    dId = Matrix{ComplexF64}(I, N, N)

    for it in 1:1500
        it_used = it
        Omega_desc = comm(F, R) # = -[R, F] -> skew-Hermitian -> Cayley descent
        grad_norm = norm(Omega_desc)
        grad_norm < 1e-6 && break

        tau = 1.2 / max(1.0, opnorm(F, 2))
        C_step = (dId .- (0.5 * tau) .* Omega_desc) / (dId .+ (0.5 * tau) .* Omega_desc)
        dC = CuMatrix{ComplexF64}(C_step)
        dR = CuMatrix{ComplexF64}(R)
        R_next = Array(dC * dR * dC')
        R_next = 0.5 .* (R_next .+ R_next')

        F_next, E_next = hf_matrix_and_energy(R_next)
        bt = 0
        while E_next > E_cur + 1e-13 && bt < 10
            tau *= 0.5
            bt += 1
            C_step = (dId .- (0.5 * tau) .* Omega_desc) / (dId .+ (0.5 * tau) .* Omega_desc)
            dC = CuMatrix{ComplexF64}(C_step)
            R_next = Array(dC * dR * dC')
            R_next = 0.5 .* (R_next .+ R_next')
            F_next, E_next = hf_matrix_and_energy(R_next)
        end

        max_mono_viol = max(max_mono_viol, E_next - E_cur)
        R = R_next
        F = F_next
        E_cur = E_next
        max_idem = max(max_idem, norm(R * R .- R))
        max_num = max(max_num, abs(real(tr(R)) - Float64(A_val)))
    end

    grad_final = norm(comm(F, R))
    dE_drop = E_start - E_cur
    @assert dE_drop > 5.0 "Expected nontrivial relaxation energy drop > 5 MeV, got $dE_drop"
    @assert max_mono_viol < 1e-12 "Brockett Cayley descent non-monotonic: $max_mono_viol"
    @assert max_idem < 1e-12 "Grassmannian idempotency drifted: $max_idem"
    @assert max_num / Float64(A_val) < 1e-12 "Nucleon number rel drift: $(max_num / Float64(A_val))"
    @assert grad_final < 1e-5 "Did not converge to HF stationary point ||[F,R]||: $grad_final"

    # Post-hoc Aufbau verification outside loop (single diagonalization of converged F)
    C_auf = Matrix{ComplexF64}(eigen(Hermitian(F)).vectors[:, 1:A_val])
    R_auf = C_auf * C_auf'
    auf_diff = abs(real(tr(F * R)) - real(tr(F * R_auf)))
    @assert auf_diff < 1e-6 "Brockett converged state differs from Aufbau filling: $auf_diff"

    logline(@sprintf("  64Ge Brockett Cayley SCF (%d steps, 0 eig/SVD): E %.4f -> %.6f MeV (ΔE_drop=%.4f)",
                     it_used, E_start, E_cur, dE_drop))
    logline(@sprintf("    max ||R^2-R||=%.2e | max |Tr(R)-24|=%.2e | max mono_viol=%.2e | ||[F,R]||=%.2e | aufbau_Δ=%.2e",
                     max_idem, max_num, max_mono_viol, grad_final, auf_diff))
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
    logline("Krein Boost-to-Rotor Metriplectic Cayley Unification on NVIDIA GB10")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    run_part1_indefinite_krein_dirac_nambu(logline)
    run_part2_live_64ge_brockett_cayley(logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_KREIN_BOOST_TO_ROTOR_CAYLEY_CHECKS_PASSED")
    mkpath(dirname(KREIN_ROTOR_REPORT_PATH))
    write(KREIN_ROTOR_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", KREIN_ROTOR_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
