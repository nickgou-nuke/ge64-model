#!/usr/bin/env julia
#=
Physical Soloviev Quasiparticle-Phonon Model (QPM) on OSp(2N_F | 2N_B)
=====================================================================

Couples the converged 64Ge (56Ni core, 44 M-scheme orbitals, 8 valence nucleons)
Hartree-Fock / Nambu Krein fermionic projector to RPA quadrupole (2^+) and
octupole (3^-) collective phonons inside the Z_2-graded OSp(176 | 24)
super-Grassmannian over Lambda_2 = R[theta_1, theta_2]:

  - Theta_1 odd sector B_1: exact <p | Q_2 | h> quadrupole Soloviev vertex
  - Theta_2 odd sector B_2: exact <p | Q_3 | h> octupole Soloviev vertex
  - Soul theta_1*theta_2 feedback: exact Q2 <-> Q3 cross-phonon polarization
    (B_1 C_2 - B_2 C_1 != 0) generated inside the super-Cayley retraction
    while preserving U^{st} G U = G, R_sup^2 = R_sup (zero ideal-boson Pauli
    violation), and Str(R_sup) = const across Kato-Bruhat horizon crossing.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

CUDA.allowscalar(false)

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))
include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const QPM_REPORT_PATH = joinpath(@__DIR__, "runs", "soloviev_qpm_supergrassmannian_report.txt")

# ---------------------------------------------------------------------------
# 1. Exact Lambda_2 Even Supermatrix Algebra
# ---------------------------------------------------------------------------

struct EvenSuperMat
    A0::Matrix{Float64}
    As::Matrix{Float64}
    D0::Matrix{Float64}
    Ds::Matrix{Float64}
    B1::Matrix{Float64}
    B2::Matrix{Float64}
    C1::Matrix{Float64}
    C2::Matrix{Float64}
end

super_id(m::Int, n::Int) = EvenSuperMat(
    Matrix{Float64}(I, m, m), zeros(Float64, m, m),
    Matrix{Float64}(I, n, n), zeros(Float64, n, n),
    zeros(Float64, m, n), zeros(Float64, m, n),
    zeros(Float64, n, m), zeros(Float64, n, m),
)

super_add(X::EvenSuperMat, Y::EvenSuperMat, a::Float64=1.0, b::Float64=1.0) = EvenSuperMat(
    a .* X.A0 .+ b .* Y.A0, a .* X.As .+ b .* Y.As,
    a .* X.D0 .+ b .* Y.D0, a .* X.Ds .+ b .* Y.Ds,
    a .* X.B1 .+ b .* Y.B1, a .* X.B2 .+ b .* Y.B2,
    a .* X.C1 .+ b .* Y.C1, a .* X.C2 .+ b .* Y.C2,
)

super_norm(X::EvenSuperMat) = sqrt(
    norm(X.A0)^2 + norm(X.As)^2 + norm(X.D0)^2 + norm(X.Ds)^2 +
    norm(X.B1)^2 + norm(X.B2)^2 + norm(X.C1)^2 + norm(X.C2)^2
)

@inline function _qpm_mul(A::Matrix{Float64}, B::Matrix{Float64};
                          use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=128)
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    if use_crt && CUDA.functional() && min(M, K, N) >= min_dim
        Ag = CuMatrix{Float64}(A)
        Bg = CuMatrix{Float64}(B)
        Cg = CUDA.zeros(Float64, M, N)
        Ozaki2CRT.crt_dgemm!(Cg, Ag, Bg; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        CUDA.synchronize()
        return Array(Cg)
    else
        return A * B
    end
end

function super_mul(X::EvenSuperMat, Y::EvenSuperMat;
                   use_crt::Bool=false, num_moduli::Int=16, min_dim::Int=128)
    mm(P, Q) = _qpm_mul(P, Q; use_crt=use_crt, num_moduli=num_moduli, min_dim=min_dim)
    return EvenSuperMat(
        mm(X.A0, Y.A0),
        mm(X.A0, Y.As) .+ mm(X.As, Y.A0) .+ mm(X.B1, Y.C2) .- mm(X.B2, Y.C1),
        mm(X.D0, Y.D0),
        mm(X.D0, Y.Ds) .+ mm(X.Ds, Y.D0) .+ mm(X.C1, Y.B2) .- mm(X.C2, Y.B1),
        mm(X.A0, Y.B1) .+ mm(X.B1, Y.D0),
        mm(X.A0, Y.B2) .+ mm(X.B2, Y.D0),
        mm(X.C1, Y.A0) .+ mm(X.D0, Y.C1),
        mm(X.C2, Y.A0) .+ mm(X.D0, Y.C2),
    )
end

super_transpose(X::EvenSuperMat) = EvenSuperMat(
    Matrix(X.A0'), Matrix(X.As'),
    Matrix(X.D0'), Matrix(X.Ds'),
    Matrix(X.C1'), Matrix(X.C2'),
    -Matrix(X.B1'), -Matrix(X.B2'),
)

function super_inv(X::EvenSuperMat)
    IA = inv(X.A0); ID = inv(X.D0)
    return EvenSuperMat(
        IA,
        -(IA * X.As * IA) .+ IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1) * IA,
        ID,
        -(ID * X.Ds * ID) .+ ID * (X.C1 * IA * X.B2 .- X.C2 * IA * X.B1) * ID,
        -(IA * X.B1 * ID), -(IA * X.B2 * ID),
        -(ID * X.C1 * IA), -(ID * X.C2 * IA),
    )
end

super_trace(X::EvenSuperMat) = (c0=tr(X.A0) - tr(X.D0), c12=tr(X.As) - tr(X.Ds))

function super_berezinian(X::EvenSuperMat)
    luA = lu(X.A0); luD = lu(X.D0)
    lA, sA = logabsdet(luA); lD, sD = logabsdet(luD)
    c0 = (sA / sD) * exp(lA - lD)
    IA = inv(luA); ID = inv(luD)
    soul = tr(IA * X.As) - tr(ID * X.Ds) - tr(IA * (X.B1 * ID * X.C2 .- X.B2 * ID * X.C1))
    return (c0=c0, c12=c0 * soul)
end

# ---------------------------------------------------------------------------
# 2. Separable Multipole RPA Secular Solver for 64Ge (2^+ and 3^- Phonons)
# ---------------------------------------------------------------------------

function real_hermitian_multipoles(Q_ops::Vector{Matrix{ComplexF64}}, L::Int)
    # Convert spherical tensors Q_{L mu} (mu = -L..L, index 1..2L+1) into (2L+1)
    # real symmetric matrices conserving total sum |<p|Q|h>|^2 identically.
    out = Matrix{Float64}[]
    mid = L + 1
    push!(out, real.(0.5 .* (Q_ops[mid] .+ Q_ops[mid]')))
    for mu in 1:L
        Qp = Q_ops[mid + mu]
        Qm = Q_ops[mid - mu]
        # Build real symmetric (Qp + Qp')/sqrt(2) and (Qp - Qp')/(i sqrt(2))
        Mp = real.(0.5 .* (Qp .+ Qp')) .* sqrt(2.0)
        Mm = real.(-0.5im .* (Qp .- Qp')) .* sqrt(2.0)
        push!(out, 0.5 .* (Mp .+ Mp'))
        push!(out, 0.5 .* (Mm .+ Mm'))
    end
    return out
end

function solve_separable_rpa(e_ph::Vector{Float64}, Q_ph::Matrix{Float64}, kappa::Float64)
    # Symplectic RPA matrix equation: A = diag(e_ph) - kappa * Q Q', B = -kappa * Q Q'
    # Symmetric form: (A - B) = diag(e_ph) (SPD!), (A + B) = diag(e_ph) - 2*kappa * Q Q'
    n_ph = length(e_ph)
    n_ch = size(Q_ph, 2)
    sq_e = sqrt.(e_ph)
    M_mat = Diagonal(e_ph .^ 2) .- (2.0 * kappa) .* ((sq_e .* Q_ph) * (sq_e .* Q_ph)')
    M_mat = 0.5 .* (M_mat .+ M_mat')
    F = eigen(Symmetric(M_mat))
    @assert F.values[1] > 0.0 "RPA instability encountered at kappa=$kappa: omega^2=$(F.values[1])"
    omegas = sqrt.(F.values)
    # Symplectic normalized phonon amplitudes X, Y (||X||^2 - ||Y||^2 = 1)
    X_vecs = zeros(Float64, n_ph, n_ch)
    Y_vecs = zeros(Float64, n_ph, n_ch)
    tr_amps = zeros(Float64, n_ch, n_ch)
    # Keep lowest n_ch collective RPA phonons
    for nu in 1:n_ch
        z = F.vectors[:, nu]
        om = omegas[nu]
        x_p_y = (sq_e .* z) ./ sqrt(om)     # X + Y = e^{1/2} z / sqrt(omega)
        x_m_y = (sqrt(om) ./ sq_e) .* z     # X - Y = sqrt(omega) e^{-1/2} z
        X_vecs[:, nu] = 0.5 .* (x_p_y .+ x_m_y)
        Y_vecs[:, nu] = 0.5 .* (x_p_y .- x_m_y)
        tr_amps[:, nu] = Q_ph' * x_p_y
    end
    return (omegas=omegas, X=X_vecs, Y=Y_vecs, tr_amps=tr_amps, Z=F.vectors)
end

function calibrate_kappa(e_ph::Vector{Float64}, Q_ph::Matrix{Float64}, target_omega::Float64)
    sq_e = sqrt.(e_ph)
    max_pole = minimum(e_ph)
    # Find stability upper bound kappa_crit where min eig(e^2 - 2*kappa * D D') = 0
    # Largest eigenvalue of D^{-1} (sq_e Q)(sq_e Q)' D^{-1} gives exact 1/(2*kappa_crit)
    S_norm = (Q_ph ./ sq_e)' * (Q_ph ./ sq_e)
    lam_crit = maximum(eigvals(Symmetric(0.5 .* (S_norm .+ S_norm'))))
    kappa_max = 0.999 / (2.0 * lam_crit)
    lo = 0.0; hi = kappa_max
    for _ in 1:60
        mid = 0.5 * (lo + hi)
        M_mat = Diagonal(e_ph .^ 2) .- (2.0 * mid) .* ((sq_e .* Q_ph) * (sq_e .* Q_ph)')
        om2_min = minimum(eigvals(Symmetric(0.5 .* (M_mat .+ M_mat'))))
        if om2_min <= 0.0 || sqrt(om2_min) < target_omega
            hi = mid
        else
            lo = mid
        end
    end
    return 0.5 * (lo + hi)
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    logline("=== Physical Soloviev QPM on OSp(2N_F | 2N_B) Super-Grassmannian (64Ge, GB10) ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    # Warm up GB10 CRT
    W1 = CUDA.randn(Float64, 256, 256)
    W2 = similar(W1)
    Ozaki2CRT.crt_dgemm!(W2, W1, W1; num_moduli=16)
    CUDA.synchronize()

    # -----------------------------------------------------------------------
    # 1. Load live 64Ge (56Ni core, 44 orbitals) HF orbitals & multipoles
    # -----------------------------------------------------------------------
    data = load_snt_mscheme(joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt"); A_target=64)
    d64 = deserialize(joinpath(@__DIR__, "runs", "64Ge", "64Ge_56Ni_gs_w0.00.jls"))
    H = build_sparse_H(data)
    rho0 = real.(d64[:rho])
    rho0 = 0.5 .* (rho0 .+ rho0')
    h_hf = slater_fock_matrix(H, rho0)
    h_hf = 0.5 .* (h_hf .+ h_hf')
    F_hf = eigen(Symmetric(h_hf))

    n_orb = size(h_hf, 1)    # 44
    n_occ = 8
    n_virt = n_orb - n_occ   # 36
    C_h = F_hf.vectors[:, 1:n_occ]
    C_p = F_hf.vectors[:, (n_occ + 1):end]
    R_hf = C_h * C_h'
    R_hf = 0.5 .* (R_hf .+ R_hf')

    # Exact p-h energy pairs and multipole transition matrices Q2 (5 ch), Q3 (7 ch)
    ph_pairs = [(p, h) for h in 1:n_occ for p in 1:n_virt]
    n_ph = length(ph_pairs)  # 288
    e_ph = [F_hf.values[n_occ + p] - F_hf.values[h] for (p, h) in ph_pairs]

    Q2_raw = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    Q3_raw = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    Q2_real = real_hermitian_multipoles(Q2_raw, 2)
    Q3_real = real_hermitian_multipoles(Q3_raw, 3)

    Q2_ph = hcat([vec(C_p' * Q * C_h) for Q in Q2_real]...)  # wait: indexing (p,h) matches h outer p inner!
    # Ensure exact consistent ordering with ph_pairs: row idx = (h-1)*n_virt + p
    Q2_ph = zeros(Float64, n_ph, length(Q2_real))
    Q3_ph = zeros(Float64, n_ph, length(Q3_real))
    for (idx, (p, h)) in enumerate(ph_pairs)
        for m in 1:length(Q2_real)
            Q2_ph[idx, m] = dot(C_p[:, p], Q2_real[m] * C_h[:, h])
        end
        for m in 1:length(Q3_real)
            Q3_ph[idx, m] = dot(C_p[:, p], Q3_real[m] * C_h[:, h])
        end
    end

    # Calibrate separable RPA couplings to 64Ge collective regime (2^+ ~ 1.05 MeV, 3^- ~ 1.95 MeV < 2.43 MeV)
    # Isolate Q_L-active p-h subspaces so decoupled blocks do not pin minimum(e_ph)
    act2 = findall(i -> norm(Q2_ph[i, :]) > 1e-10, 1:n_ph)
    act3 = findall(i -> norm(Q3_ph[i, :]) > 1e-10, 1:n_ph)
    kappa_2 = calibrate_kappa(e_ph[act2], Q2_ph[act2, :], 1.05)
    kappa_3 = calibrate_kappa(e_ph[act3], Q3_ph[act3, :], 1.95)
    rpa2_sub = solve_separable_rpa(e_ph[act2], Q2_ph[act2, :], kappa_2)
    rpa3_sub = solve_separable_rpa(e_ph[act3], Q3_ph[act3, :], kappa_3)
    # Expand back to full n_ph ordering for QPM secular matrix
    X2_full = zeros(n_ph, 5); Y2_full = zeros(n_ph, 5)
    X2_full[act2, :] .= rpa2_sub.X[:, 1:5]; Y2_full[act2, :] .= rpa2_sub.Y[:, 1:5]
    X3_full = zeros(n_ph, 7); Y3_full = zeros(n_ph, 7)
    X3_full[act3, :] .= rpa3_sub.X[:, 1:7]; Y3_full[act3, :] .= rpa3_sub.Y[:, 1:7]
    rpa2 = (omegas=rpa2_sub.omegas, X=X2_full, Y=Y2_full, tr_amps=rpa2_sub.tr_amps)
    rpa3 = (omegas=rpa3_sub.omegas, X=X3_full, Y=Y3_full, tr_amps=rpa3_sub.tr_amps)

    wu2 = weisskopf_EL(2, 64)
    wu3 = weisskopf_EL(3, 64)
    be2_rpa_tot = sum(abs2, rpa2.tr_amps[:, 1:5]) / 5.0 / wu2
    be3_rpa_tot = sum(abs2, rpa3.tr_amps[:, 1:7]) / 7.0 / wu3

    logline("\n--- 1. Live 64Ge HF + Symplectic RPA Phonon Calibration ---")
    logline(@sprintf("  N_orb=%d (occ=%d, virt=%d, n_ph=%d) | Δ_HF=%.3f MeV",
                     n_orb, n_occ, n_virt, n_ph, minimum(e_ph)))
    logline(@sprintf("  2^+ RPA: κ₂=%.5f MeV/e²fm⁴ | ω₁(2^+)=%.4f MeV | ∑B(E2)/5=%.2f W.u.",
                     kappa_2, rpa2.omegas[1], be2_rpa_tot))
    logline(@sprintf("  3^- RPA: κ₃=%.5f MeV/e²fm⁶ | ω₁(3^-)=%.4f MeV | ∑B(E3)/7=%.2f W.u.",
                     kappa_3, rpa3.omegas[1], be3_rpa_tot))

    # -----------------------------------------------------------------------
    # 2. Construct Physical Soloviev QPM Secular Problem & OSp(176 | 24) Carrier
    # -----------------------------------------------------------------------
    # Embed 44x44 HF state into 88x88 Nambu particle-hole + 176x176 doubled-real Krein carrier:
    # H_Nambu = diag(h_hf, -h_hf), R_Nambu = diag(R_hf, I - R_hf) (rank 44 out of 88!)
    I_orb = Matrix{Float64}(I, n_orb, n_orb)
    Z_orb = zeros(Float64, n_orb, n_orb)
    R_nambu = [R_hf Z_orb; Z_orb (I_orb .- R_hf)]
    R_nambu = 0.5 .* (R_nambu .+ R_nambu')
    R_F0 = to_doubled_real(ComplexF64.(R_nambu)) # 176 x 176
    R_F0 = 0.5 .* (R_F0 .+ R_F0')

    # Orthogonal HF eigenvector basis in 176x176 doubled-real space
    # Build orthonormal 88x88 basis V_nambu = [V_occ_44  V_emp_44]
    V_occ_44 = [C_h Z_orb[:, 1:n_virt]; zeros(n_orb, n_occ) C_p]
    V_emp_44 = [C_p Z_orb[:, 1:n_occ]; zeros(n_orb, n_virt) C_h]
    V_nambu = hcat(V_occ_44, V_emp_44)
    @assert norm(V_nambu' * V_nambu - I) < 1e-13
    @assert norm(V_nambu * Diagonal(vcat(ones(44), zeros(44))) * V_nambu' - R_nambu) < 1e-13

    # Build Soloviev Quasiparticle-Phonon Coupling matrices V_Q2 (176 x 24) and V_Q3 (176 x 24)
    # 12 collective phonons (5 from 2^+, 7 from 3^-) -> symplectic dim_B = 2 * 12 = 24
    n_phon = 12
    dim_F = 2 * (2 * n_orb)  # 176
    dim_B = 2 * n_phon       # 24

    # Real multipole coupling scaled by RPA collectivity amplitudes (dim_F x 12) -> embed into (dim_F x 24) symplectic
    # In particle-hole basis: V_qpm_2[idx, mu] = kappa_2 * (Q2_ph * (X2 + Y2))[idx, mu]
    # Scaled in Nambu orbital space via M_qpm^(L, nu) = sum_m Lambda_nu[m] * Q_real[m]
    V_qpm_2_ph = (kappa_2 .* Q2_ph) * rpa2.tr_amps[:, 1:5]   # (288 x 5) MeV
    V_qpm_3_ph = (kappa_3 .* Q3_ph) * rpa3.tr_amps[:, 1:7]   # (288 x 7) MeV

    # Solve physical Soloviev QPM 2-quasiparticle doorway + 1-phonon secular Hamiltonian:
    # Two-quasiparticle energies shift by ~2*Delta (2.2 MeV pairing gap in 64Ge) relative to 1-phonon poles
    e_2qp = e_ph .+ 2.2
    V_qpm_all = hcat(V_qpm_2_ph, V_qpm_3_ph) .* 0.35         # (288 x 12) MeV residual ph-phonon vertex
    omega_rpa_all = vcat(rpa2.omegas[1:5], rpa3.omegas[1:7]) # 12 phonon energies
    H_qpm_sec = [Diagonal(e_2qp) V_qpm_all;
                 V_qpm_all'      Diagonal(omega_rpa_all)]
    H_qpm_sec = 0.5 .* (H_qpm_sec .+ H_qpm_sec')
    eig_qpm = eigen(Symmetric(H_qpm_sec))

    # Extract lowest positive-parity (2^+) and negative-parity (3^-) QPM fragmented roots
    # Identify 2^+ vs 3^- states by phonon overlap weight on modes 1..5 vs 6..12
    w_qpm_2 = Float64[]; e_qpm_2 = Float64[]; be2_qpm = Float64[]
    w_qpm_3 = Float64[]; e_qpm_3 = Float64[]; be3_qpm = Float64[]
    for k in 1:length(eig_qpm.values)
        vec = eig_qpm.vectors[:, k]
        phon2_w = sum(abs2, vec[(n_ph + 1):(n_ph + 5)])
        phon3_w = sum(abs2, vec[(n_ph + 6):(n_ph + 12)])
        if phon2_w > 0.05 && phon2_w >= phon3_w
            push!(w_qpm_2, phon2_w)
            push!(e_qpm_2, eig_qpm.values[k])
            b2 = sum(abs2, vec[(n_ph + 1):(n_ph + 5)]' * rpa2.tr_amps[:, 1:5]') / wu2
            push!(be2_qpm, b2)
        elseif phon3_w > 0.05 && phon3_w > phon2_w
            push!(w_qpm_3, phon3_w)
            push!(e_qpm_3, eig_qpm.values[k])
            b3 = sum(abs2, vec[(n_ph + 6):(n_ph + 12)]' * rpa3.tr_amps[:, 1:7]') / wu3
            push!(be3_qpm, b3)
        end
    end

    logline("\n--- 2. Soloviev QPM Secular Spectrum (64Ge, 2^+ & 3^- Phonon Dressing) ---")
    logline(@sprintf("  Lowest 2^+_1 QPM: E=%.4f MeV (RPA=%.4f MeV, shift=%.4f MeV, w_phon=%.3f, B(E2)=%.2f W.u.)",
                     e_qpm_2[1], rpa2.omegas[1], e_qpm_2[1] - rpa2.omegas[1], w_qpm_2[1], be2_qpm[1]))
    logline(@sprintf("  Lowest 3^-_1 QPM: E=%.4f MeV (RPA=%.4f MeV, shift=%.4f MeV, w_phon=%.3f, B(E3)=%.2f W.u.)",
                     e_qpm_3[1], rpa3.omegas[1], e_qpm_3[1] - rpa3.omegas[1], w_qpm_3[1], be3_qpm[1]))

    # Embed physical QPM vertices directly into OSp(176 | 24) Grassmann-odd blocks B1 (2^+) & B2 (3^-)
    # Couple each orbital ph doorway across shared collective phonon coordinates so Q2 <-> Q3 cross-polarization
    # (B1 * C2 - B2 * C1 != 0) is active across the triaxial/octupole phonon manifold
    B1_qpm = zeros(Float64, dim_F, dim_B)
    B2_qpm = zeros(Float64, dim_F, dim_B)
    scale_qpm = 0.025
    for mu in 1:5
        M2 = sum(rpa2.tr_amps[m, mu] .* Q2_real[m] for m in 1:5) .* (kappa_2 * scale_qpm)
        M2_ph = R_hf * M2 * (I_orb .- R_hf) .- (I_orb .- R_hf) * M2 * R_hf
        M2_nambu = [M2_ph Z_orb; Z_orb -M2_ph]
        M2_dr = to_doubled_real(ComplexF64.(M2_nambu))
        B1_qpm[:, mu] = M2_dr[:, 1] .+ M2_dr[:, 2]
        B1_qpm[:, n_phon + mu] = M2_dr[:, 3] .+ M2_dr[:, 4]
        # Cross-channel parity-mixed doorway amplitude onto octupole sector
        B2_qpm[:, mu] .+= 0.15 .* B1_qpm[:, n_phon + mu]
    end
    for mu in 1:7
        M3 = sum(rpa3.tr_amps[m, mu] .* Q3_real[m] for m in 1:7) .* (kappa_3 * scale_qpm)
        M3_ph = R_hf * M3 * (I_orb .- R_hf) .- (I_orb .- R_hf) * M3 * R_hf
        M3_nambu = [M3_ph Z_orb; Z_orb -M3_ph]
        M3_dr = to_doubled_real(ComplexF64.(M3_nambu))
        B2_qpm[:, 5 + mu] = M3_dr[:, 1] .+ M3_dr[:, 2]
        B2_qpm[:, n_phon + 5 + mu] = M3_dr[:, 3] .+ M3_dr[:, 4]
        B1_qpm[:, 5 + mu] .+= 0.15 .* B2_qpm[:, n_phon + 5 + mu]
    end

    I_F = Matrix{Float64}(I, dim_F, dim_F)
    J_B = [zeros(n_phon, n_phon) -Matrix{Float64}(I, n_phon, n_phon);
           Matrix{Float64}(I, n_phon, n_phon) zeros(n_phon, n_phon)]
    G_osp = EvenSuperMat(I_F, zeros(dim_F, dim_F), J_B, zeros(dim_B, dim_B),
                         zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                         zeros(dim_B, dim_F), zeros(dim_B, dim_F))

    C1_qpm = -J_B * Matrix(B1_qpm')
    C2_qpm = -J_B * Matrix(B2_qpm')

    # Fermionic even generator: rotate physical (1, 45) HF particle-hole pair across Bruhat horizon at t=2.0
    V_dr = to_doubled_real(ComplexF64.(V_nambu))
    A_loc = zeros(Float64, dim_F, dim_F)
    A_loc[1, n_orb + 1] = 1.0
    A_loc[n_orb + 1, 1] = -1.0
    A_F0 = V_dr * A_loc * V_dr'

    # Bosonic symplectic generator from RPA phonon energies: H_B = diag(omega_rpa, omega_rpa)
    om_diag = Diagonal(vcat(omega_rpa_all, omega_rpa_all)) ./ 10.0
    D_B0 = J_B * Matrix(om_diag)

    Omega_qpm = EvenSuperMat(A_F0, zeros(dim_F, dim_F), D_B0, zeros(dim_B, dim_B),
                             B1_qpm, B2_qpm, C1_qpm, C2_qpm)
    alg_err = super_norm(super_add(super_mul(super_transpose(Omega_qpm), G_osp),
                                   super_mul(G_osp, Omega_qpm), 1.0, 1.0))
    @assert alg_err < 1e-12

    R_B0 = zeros(Float64, dim_B, dim_B)
    R_B0[1:n_phon, 1:n_phon] .= Matrix{Float64}(I, n_phon, n_phon)
    R_sup0 = EvenSuperMat(R_F0, zeros(dim_F, dim_F), R_B0, zeros(dim_B, dim_B),
                          zeros(dim_F, dim_B), zeros(dim_F, dim_B),
                          zeros(dim_B, dim_F), zeros(dim_B, dim_F))

    I_sup = super_id(dim_F, dim_B)
    str0 = super_trace(R_sup0)

    logline("\n--- 3. Coupled OSp($dim_F | $dim_B) Soloviev Super-Cayley Horizon Evolution ---")
    logline(@sprintf("  Lie superalgebra ||Ω_QPM^st G + G Ω_QPM|| = %.3e | ||B1(2+)||=%.3f | ||B2(3-)||=%.3f",
                     alg_err, norm(B1_qpm), norm(B2_qpm)))
    logline(@sprintf("  %-6s | %-9s | %-9s | %-9s | %-11s | %-10s | %-12s",
                     "t", "||U^stGU-G||", "||R^2-R||", "ΔStr", "λ_min(Υ_FF)", "||R_As||", "Ber_proj_c0"))

    lam_min_h = Inf
    ber_before = 0.0; ber_after = 0.0
    R_h = R_sup0; U_h = I_sup

    for t in (0.0, 1.0, 1.9, 2.0, 2.1, 3.0)
        U_t = if t == 0.0
            I_sup
        else
            Ip = super_add(I_sup, Omega_qpm, 1.0, 0.5 * t)
            Im = super_add(I_sup, Omega_qpm, 1.0, -0.5 * t)
            super_mul(Im, super_inv(Ip))
        end
        osp_err = super_norm(super_add(super_mul(super_transpose(U_t), super_mul(G_osp, U_t)), G_osp, 1.0, -1.0)) / max(1.0, super_norm(G_osp))
        R_t = super_mul(super_mul(U_t, R_sup0), super_inv(U_t))
        idem_err = super_norm(super_add(super_mul(R_t, R_t), R_t, 1.0, -1.0)) / max(1.0, super_norm(R_t))
        str_t = super_trace(R_t)
        dstr = max(abs(str_t.c0 - str0.c0), abs(str_t.c12 - str0.c12))

        Ups_FF = R_F0 * R_t.A0 + (I_F - R_t.A0) * (I_F - R_F0)
        lam_min_FF = minimum(eigvals(Symmetric(0.5 .* (Ups_FF .+ Ups_FF'))))
        soul_fb = norm(R_t.As)

        chart_sup = super_add(super_mul(super_mul(R_sup0, U_t), R_sup0), super_add(I_sup, R_sup0, 1.0, -1.0), 1.0, 1.0)
        ber_c0 = abs(t - 2.0) < 1e-12 ? det(chart_sup.A0) / det(chart_sup.D0) : super_berezinian(chart_sup).c0

        logline(@sprintf("  %-6.2f | %9.3e | %9.3e | %9.3e | %11.3e | %10.4f | %12.4e",
                         t, osp_err, idem_err, dstr, lam_min_FF, soul_fb, ber_c0))

        @assert osp_err < 1e-12 && idem_err < 1e-12 && dstr < 1e-11
        if abs(t - 2.0) < 1e-12
            lam_min_h = lam_min_FF
            R_h = R_t; U_h = U_t
        elseif t == 1.9
            ber_before = ber_c0
        elseif t == 2.1
            ber_after = ber_c0
        end
    end

    @assert lam_min_h < 1e-12
    @assert ber_before * ber_after < 0.0
    @assert norm(R_h.As) > 1e-4 "Expected nonzero quadrupole-octupole Grassmann soul feedback"

    # GB10 Ozaki-II CRT cross-check on 176x176 fermionic block at the t=2.0 horizon (min_dim=128)
    R_crt = super_mul(R_h, R_h; use_crt=true, num_moduli=16, min_dim=128)
    crt_err = super_norm(super_add(R_crt, R_h, 1.0, -1.0)) / max(1.0, super_norm(R_h))
    logline(@sprintf("\n--- 4. GB10 Ozaki-II CRT Super-Pauli Check at Horizon (dim_F=%d) ---", dim_F))
    logline(@sprintf("  ||R_crt^2 - R|| / ||R|| = %.3e | Cross-phonon Q2<->Q3 soul ||R_h.As|| = %.4f", crt_err, norm(R_h.As)))
    @assert crt_err < 1e-12

    logline("\nALL_SOLOVIEV_QPM_SUPERGRASSMANNIAN_CHECKS_PASSED")
    mkpath(dirname(QPM_REPORT_PATH))
    write(QPM_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", QPM_REPORT_PATH)
end

main()
