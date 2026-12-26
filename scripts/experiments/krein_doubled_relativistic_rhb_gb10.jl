#!/usr/bin/env julia
"""
Doubled-Real Krein Relativistic Hartree-Bogoliubov (NL3 Dirac-Walecka) on the Grassmannian
===========================================================================================

Lifts the axially deformed cylindrical (Ω, π) NL3 Dirac-Walecka solver onto the
doubled-real Krein Nambu-Gorkov Grassmannian:

  1. Exact Krein γ⁰ sea separation: inside every (Ω, π) block, diagonalizes the 4-component
     Dirac matrix H_D = [H_uu D_lu'; D_lu H_ll] to form the positive-energy sea projector
     P_+ = V_+ V_+^T (separating particle modes E > 0 from the negative-energy Dirac sea E < 0).
  2. Doubled-real Nambu-Gorkov Grassmannian R_R = Φ(R) ∈ M_{4 n_+}(ℝ) with `KreinSplitQuaternionFrame`
     {J, η_lin, η_conj, K = J η_conj}, preserving R_R^2 = R_R, R_R^T = R_R, [R_R, J] = 0,
     and exact Nambu particle-hole conjugation without re-projection.
  3. Non-diagonal localized pairing Δ_ab (monopole G₀ + separable quadrupole pairing G₂ = 0.15 G₀)
     evolved via symmetry-adapted Cayley double-bracket metriplectic retraction:
       Ω = +α (W ⊙ [R_R, H_R(λ)]),   C = (I - ½ Ω)⁻¹ (I + ½ Ω),   R_R ← C R_R C^T.
  4. Benchmarks:
     - Split-quaternion & Krein Grassmannian invariant audit (< 1e-12)
     - Self-consistent ⁶⁴Ge (prolate & oblate) and ⁶⁸Se (oblate & prolate) Krein RHB
     - GB10 pure-GEMM doubled-real Cayley double-bracket step (5-iter Newton-Schulz inverse)
       using `Ozaki2CRT.crt_dgemm_auto!` vs cuBLAS FP64 at 4N = 1024, 2048.
"""

using CUDA
using LinearAlgebra
using Printf
using Random

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "krein_real_tensor_bridge.jl"))
include(joinpath(@__DIR__, "dirac_walecka_axial_rhb_gb10.jl"))

const KREIN_RHB_REPORT_PATH = joinpath(@__DIR__, "runs", "krein_doubled_relativistic_rhb_report.txt")

# ----------------------------------------------------------------------------
# 1. Exact Doubled-Real Nambu-Gorkov Grassmannian Utilities
# ----------------------------------------------------------------------------

function embed_nambu_doubled_real(rho::Matrix{ComplexF64}, kappa::Matrix{ComplexF64})
    n = size(rho, 1)
    R_c = zeros(ComplexF64, 2 * n, 2 * n)
    R_c[1:n, 1:n] .= rho
    R_c[1:n, (n + 1):(2 * n)] .= kappa
    R_c[(n + 1):(2 * n), 1:n] .= kappa'
    R_c[(n + 1):(2 * n), (n + 1):(2 * n)] .= Matrix{ComplexF64}(I, n, n) .- conj.(rho)
    R_c = 0.5 .* (R_c .+ R_c')
    R_r = to_doubled_real(R_c)
    return 0.5 .* (R_r .+ R_r')
end

function extract_nambu_from_doubled_real(R_r::Matrix{Float64}, n::Int)
    R_c = from_doubled_real(R_r)
    rho = 0.5 .* (R_c[1:n, 1:n] .+ R_c[1:n, 1:n]')
    kap = 0.5 .* (R_c[1:n, (n + 1):(2 * n)] .+ transpose(R_c[1:n, (n + 1):(2 * n)]))
    return rho, kap
end

function embed_hamiltonian_doubled_real(h::Matrix{ComplexF64}, Delta::Matrix{ComplexF64})
    n = size(h, 1)
    H_c = zeros(ComplexF64, 2 * n, 2 * n)
    H_c[1:n, 1:n] .= h
    H_c[1:n, (n + 1):(2 * n)] .= Delta
    H_c[(n + 1):(2 * n), 1:n] .= Delta'
    H_c[(n + 1):(2 * n), (n + 1):(2 * n)] .= -conj.(h)
    H_c = 0.5 .* (H_c .+ H_c')
    H_r = to_doubled_real(H_c)
    return 0.5 .* (H_r .+ H_r')
end

function check_krein_nambu_invariants(R_r::Matrix{Float64}, frame::KreinSplitQuaternionFrame, n::Int)
    sym_err = norm(R_r - transpose(R_r))
    idem_err = norm(R_r * R_r - R_r)
    j_comm_err = norm(R_r * frame.J - frame.J * R_r)
    R_c = from_doubled_real(R_r)
    Z_n = zeros(ComplexF64, n, n)
    I_n = Matrix{ComplexF64}(I, n, n)
    Sigma = [Z_n -I_n; I_n Z_n]
    ph_err = norm(Sigma * conj.(R_c) * transpose(Sigma) - (Matrix{ComplexF64}(I, 2 * n, 2 * n) .- R_c))
    return (sym_err=sym_err, idem_err=idem_err, j_comm_err=j_comm_err, ph_err=ph_err)
end

# Build Hadamard preconditioner weight matrix in M_{4n}(R) for block eigenvalues `d = e - lam`
function build_precond_weights(d::Vector{Float64}; e0::Float64=6.0)
    n = length(d)
    w_single = zeros(Float64, 2 * n, 2 * n)
    vals = vcat(d, -d)
    for j in 1:(2 * n), i in 1:(2 * n)
        w_single[i, j] = 1.0 / max(e0, abs(vals[i] - vals[j]) + 0.5 * (abs(vals[i]) + abs(vals[j])))
    end
    W = [w_single w_single; w_single w_single]
    return W
end

function cayley_step_doubled_real(R_r::Matrix{Float64}, H_r::Matrix{Float64},
                                  W_prec::Matrix{Float64}, alpha::Float64)
    A = R_r * H_r - H_r * R_r
    Omega = alpha .* (W_prec .* A)
    Omega = 0.5 .* (Omega .- transpose(Omega))
    dim = size(R_r, 1)
    I_d = Matrix{Float64}(I, dim, dim)
    C = (I_d .- 0.5 .* Omega) \ (I_d .+ 0.5 .* Omega)
    R_next = C * R_r * transpose(C)
    R_next = 0.5 .* (R_next .+ transpose(R_next))
    return R_next, C, norm(A)
end

# ----------------------------------------------------------------------------
# 2. Doubled-Real Krein Grassmannian Relativistic RHB Solver
# ----------------------------------------------------------------------------

mutable struct BlockRHBState
    V_pos::Matrix{Float64}     # (nu+nl) × nu positive-energy eigenvectors
    h_pos::Matrix{Float64}     # nu × nu positive-energy Dirac matrix (shifted by -M)
    R_r::Matrix{Float64}       # 4*nu × 4*nu doubled-real Nambu density
    P_win::Matrix{Float64}     # nu × nu localization window projector
    Q_win::Matrix{Float64}     # nu × nu localized traceless quadrupole matrix
    q20_full::Matrix{Float64}  # nu × nu quadrupole matrix
end

function solve_krein_doubled_rhb(Z::Int, N::Int; beta_init::Float64=0.0,
                                 G0::Float64=20.5 / (Z + N), G2::Float64=0.15 * (20.5 / (Z + N)),
                                 N_F::Int=10, tol::Float64=1e-5, max_iter::Int=160,
                                 grid::Union{Nothing, AxialGrid}=nothing)
    A = Z + N
    b0 = HBC / sqrt(NL3.M * 41.0 * A^(-1.0 / 3.0))
    g = grid === nothing ? build_axial_grid(b0; N_F=N_F) : grid
    nb = length(g.blocks)

    R_ws = 1.24 * A^(1.0 / 3.0)
    Y20_q = sqrt(5.0 / (16.0 * pi)) .* (3.0 .* (g.cos_q .^ 2) .- 1.0)
    R_def = R_ws .* (1.0 .+ beta_init .* Y20_q)
    ws = 1.0 ./ (1.0 .+ exp.((g.r_q .- R_def) ./ 0.65))

    sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
    ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
    rho_0 = zeros(Float64, g.nq)
    V_C   = (1.15 * Z * E2_COUL / max(R_ws, 1.0)) .* ws

    # Precompute 2*z^2 - r_perp^2 operator matrix in each block
    q20_op = (2.0 .* (g.z_q .^ 2) .- (g.rp_q .^ 2)) ./ max(R_ws^2, 1.0)
    block_q20_uu = [blk.U_up' * ((g.w_q .* q20_op) .* blk.U_up) .+ blk.U_dn' * ((g.w_q .* q20_op) .* blk.U_dn) for blk in g.blocks]
    block_q20_ll = [blk.L_up' * ((g.w_q .* q20_op) .* blk.L_up) .+ blk.L_dn' * ((g.w_q .* q20_op) .* blk.L_dn) for blk in g.blocks]
    block_r2_uu  = [blk.U_up' * ((g.w_q .* (g.r_q .^ 2)) .* blk.U_up) .+ blk.U_dn' * ((g.w_q .* (g.r_q .^ 2)) .* blk.U_dn) for blk in g.blocks]
    block_r2_ll  = [blk.L_up' * ((g.w_q .* (g.r_q .^ 2)) .* blk.L_up) .+ blk.L_dn' * ((g.w_q .* (g.r_q .^ 2)) .* blk.L_dn) for blk in g.blocks]

    # Build KreinSplitQuaternionFrame audit sample on block 1
    frame_sample = build_krein_frame(g.blocks[1].nu, g.blocks[1].nu)

    states_p = Vector{Union{Nothing, BlockRHBState}}(fill(nothing, nb))
    states_n = Vector{Union{Nothing, BlockRHBState}}(fill(nothing, nb))
    lam_p = -8.0
    lam_n = -8.0

    e_prev = 0.0
    etot = 0.0
    iters = 0
    max_idem_err = 0.0
    max_jcomm_err = 0.0
    max_ph_err = 0.0
    max_cayley_orth_err = 0.0
    max_proj_orth_err = 0.0
    krein_sea_min_abs = Inf
    norm_kap_p = 0.0
    norm_kap_n = 0.0
    rho_s_2d = zeros(Float64, g.nq)
    rho_v_2d = zeros(Float64, g.nq)
    rho_p_2d = zeros(Float64, g.nq)
    rho_n_2d = zeros(Float64, g.nq)
    cayley_descent_steps = 0
    cayley_total_steps = 0

    for it in 1:max_iter
        iters = it
        krein_sea_min_abs = Inf
        Sr     = -NL3.gsig * HBC .* sig_t
        Vome   =  NL3.gome * HBC .* ome_0
        Vrho_p =  NL3.grho * HBC .* rho_0
        Vrho_n = -Vrho_p
        Vp_tot = Vome .+ Vrho_p .+ V_C
        Vn_tot = Vome .+ Vrho_n

        function evolve_species(V_r::Vector{Float64}, target_num::Int,
                                states::Vector{Union{Nothing, BlockRHBState}}, lam_init::Float64)
            M_eff_p =  (NL3.M .+ Sr .+ V_r)
            M_eff_m = -(NL3.M .+ Sr) .+ V_r
            wp_u = g.w_q .* M_eff_p
            wp_l = g.w_q .* M_eff_m

            # 1. Dirac diagonalization per (Ω, π) to extract exact γ⁰ sea separation V_+ (E > 0)
            Vpos_list = Vector{Matrix{Float64}}(undef, nb)
            Vneg_list = Vector{Matrix{Float64}}(undef, nb)
            h_list    = Vector{Matrix{Float64}}(undef, nb)
            evals_list = Vector{Vector{Float64}}(undef, nb)
            r2_list   = Vector{Vector{Float64}}(undef, nb)
            q20_list  = Vector{Matrix{Float64}}(undef, nb)

            for (bi, blk) in enumerate(g.blocks)
                H_uu = blk.U_up' * (wp_u .* blk.U_up) .+ blk.U_dn' * (wp_u .* blk.U_dn)
                H_ll = blk.L_up' * (wp_l .* blk.L_up) .+ blk.L_dn' * (wp_l .* blk.L_dn)
                H_D = [H_uu blk.D_lu'; blk.D_lu H_ll]
                H_D = 0.5 .* (H_D .+ H_D')
                F = eigen(Symmetric(H_D))
                neg_idx = findall(v -> v < 0.0, F.values)
                pos_idx = findall(v -> v > 0.0, F.values)
                krein_sea_min_abs = min(krein_sea_min_abs, minimum(abs.(F.values[neg_idx])))

                Vp = F.vectors[:, pos_idx]
                Vn = F.vectors[:, neg_idx]
                max_proj_orth_err = max(max_proj_orth_err, norm(Vp' * Vn))
                Vpos_list[bi] = Vp
                Vneg_list[bi] = Vn
                evals_list[bi] = F.values[pos_idx] .- NL3.M
                h_list[bi] = Matrix(Diagonal(evals_list[bi]))

                # Full r^2 expectation & q20 matrix inside positive-energy subspace
                Ru = Vp[1:blk.nu, :]
                Rl = Vp[(blk.nu + 1):end, :]
                r2_mat = Ru' * block_r2_uu[bi] * Ru .+ Rl' * block_r2_ll[bi] * Rl
                r2_list[bi] = real.(diag(r2_mat))
                q20_m = Ru' * block_q20_uu[bi] * Ru .+ Rl' * block_q20_ll[bi] * Rl
                q20_list[bi] = 0.5 .* (q20_m .+ q20_m')
            end

            # Determine Fermi energy & localized pairing window W
            all_e_diag = reduce(vcat, evals_list)
            order = sortperm(all_e_diag)
            fermi_e = all_e_diag[order[min(length(order), max(1, fld(target_num + 1, 2)))]]
            r_cut_sq = (1.8 * R_ws)^2

            Pwin_list = Vector{Matrix{Float64}}(undef, nb)
            Qwin_list = Vector{Matrix{Float64}}(undef, nb)
            W_prec_list = Vector{Matrix{Float64}}(undef, nb)

            # Initialize or polar-transport doubled-real Grassmannian state R_r into new V_+ basis
            for bi in 1:nb
                n_b = length(evals_list[bi])
                eb = evals_list[bi]
                rb = r2_list[bi]
                mask = [abs(eb[a] - fermi_e) <= 10.0 && rb[a] <= r_cut_sq ? 1.0 : 0.0 for a in 1:n_b]
                Pw = Matrix(Diagonal(mask))
                Qw = Pw * q20_list[bi] * Pw
                # Remove trace overlap with Pw so G2 is orthogonal quadrupole pairing channel
                if tr(Pw) > 1e-12
                    Qw .-= (tr(Qw) / tr(Pw)) .* Pw
                end
                Pwin_list[bi] = Pw
                Qwin_list[bi] = 0.5 .* (Qw .+ Qw')

                if states[bi] === nothing
                    # Seed smooth BCS state in doubled-real Nambu Grassmannian
                    lam_init = fermi_e
                    rho0 = zeros(ComplexF64, n_b, n_b)
                    kap0 = zeros(ComplexF64, n_b, n_b)
                    delta_seed = 0.9
                    for a in 1:n_b
                        de = eb[a] - fermi_e
                        if mask[a] > 0.5
                            eqp = sqrt(de * de + delta_seed * delta_seed)
                            rho0[a, a] = 0.5 * (1.0 - de / eqp)
                            kap0[a, a] = 0.5 * (delta_seed / eqp)
                        else
                            rho0[a, a] = de < 0.0 ? 1.0 : 0.0
                        end
                    end
                    # Small symmetric complex pairing perturbation within window to break strictly diagonal symmetry
                    for a in 1:(n_b - 1)
                        if mask[a] > 0.5 && mask[a + 1] > 0.5
                            mix_k = 0.02 * Qw[a, a + 1]
                            kap0[a, a + 1] += ComplexF64(mix_k, 0.25 * mix_k)
                            kap0[a + 1, a] = kap0[a, a + 1]
                        end
                    end
                    # Re-normalize on Grassmannian via one exact symmetric Nambu eigensolver on the seed
                    Hseed = zeros(ComplexF64, 2 * n_b, 2 * n_b)
                    Hseed[1:n_b, 1:n_b] .= Diagonal(eb .- fermi_e)
                    Dseed = ComplexF64.(-delta_seed .* Pw .- 0.1 * Qw)
                    Dseed = 0.5 .* (Dseed .+ transpose(Dseed))
                    Hseed[1:n_b, (n_b + 1):(2 * n_b)] .= Dseed
                    Hseed[(n_b + 1):(2 * n_b), 1:n_b] .= Dseed'
                    Hseed[(n_b + 1):(2 * n_b), (n_b + 1):(2 * n_b)] .= -Diagonal(eb .- fermi_e)
                    Fs = eigen(Hermitian(0.5 .* (Hseed .+ Hseed')))
                    neg_s = findall(v -> v < 0.0, Fs.values)
                    Vneg = Fs.vectors[:, neg_s]
                    Rseed = Vneg * Vneg'
                    R_r = to_doubled_real(Rseed)
                    R_r = 0.5 .* (R_r .+ transpose(R_r))
                    states[bi] = BlockRHBState(Vpos_list[bi], h_list[bi], R_r, Pw, Qwin_list[bi], q20_list[bi])
                else
                    st = states[bi]
                    O = Vpos_list[bi]' * st.V_pos
                    sv = svd(O)
                    U_tr = sv.U * sv.Vt   # Exact orthogonal transport U_tr' U_tr = I
                    rho_old, kap_old = extract_nambu_from_doubled_real(st.R_r, n_b)
                    rho_new = U_tr * rho_old * U_tr'
                    kap_new = U_tr * kap_old * transpose(U_tr)
                    st.R_r = embed_nambu_doubled_real(ComplexF64.(rho_new), ComplexF64.(kap_new))
                    st.V_pos = Vpos_list[bi]
                    st.h_pos = h_list[bi]
                    st.P_win = Pw
                    st.Q_win = Qwin_list[bi]
                    st.q20_full = q20_list[bi]
                end
            end

            # 2. Adjust chemical potential λ and evolve doubled-real Cayley metriplectic flow
            #    (no eigen inside flow!)
            function compute_pair_and_num()
                sP = 0.0 + 0.0im
                sQ = 0.0 + 0.0im
                num = 0.0
                for bi in 1:nb
                    n_b = length(evals_list[bi])
                    rho_b, kap_b = extract_nambu_from_doubled_real(states[bi].R_r, n_b)
                    num += 2.0 * real(tr(rho_b))
                    sP += tr(Pwin_list[bi] * kap_b)
                    sQ += tr(Qwin_list[bi] * kap_b)
                end
                return num, sP, sQ
            end

            num_cur, sP, sQ = compute_pair_and_num()
            # Quick number calibration along tangent generator [R, N] if |num - target| > 1e-4
            for _ in 1:6
                abs(num_cur - target_num) < 1e-6 && break
                num_cur, _, _ = compute_pair_and_num()
                # Total derivative dN/dμ via [R, [R, N]]
                chi_N = 0.0
                Rn_list = Vector{Matrix{Float64}}(undef, nb)
                for bi in 1:nb
                    n_b = length(evals_list[bi])
                    R_r = states[bi].R_r
                    I_b = Matrix{Float64}(I, n_b, n_b)
                    Z_b = zeros(Float64, n_b, n_b)
                    N1 = [I_b Z_b; Z_b -I_b]
                    N_r = [N1 zeros(2*n_b, 2*n_b); zeros(2*n_b, 2*n_b) N1]
                    # Wait: [R, N_r] in tangent space gives dR = α [ [R, N_r], R ]? Note dTr(N_r R)/dα = Tr(N_r [Ω, R]) = Tr([R, N_r] Ω)
                    AN = R_r * N_r - N_r * R_r
                    Rn_list[bi] = AN
                    chi_N += 2.0 * 0.5 * sum(abs2, AN) # factor 2 (Kramers) * 0.5 (doubled real) = 1.0
                end
                chi_N < 1e-10 && break
                dmu = clamp((target_num - num_cur) / chi_N, -0.6, 0.6)
                for bi in 1:nb
                    R_r = states[bi].R_r
                    Om = -dmu .* Rn_list[bi]
                    # Wait: Ω = -dmu [R, N_r] gives dTr(N_r R) = Tr([R, N_r] (-dmu [R, N_r])) = +dmu ||AN||^2!
                    dim = size(R_r, 1)
                    I_d = Matrix{Float64}(I, dim, dim)
                    C = (I_d .- 0.5 .* Om) \ (I_d .+ 0.5 .* Om)
                    R_next = C * R_r * transpose(C)
                    states[bi].R_r = 0.5 .* (R_next .+ transpose(R_next))
                end
                num_cur, sP, sQ = compute_pair_and_num()
            end

            # Run symmetry-adapted Cayley double-bracket steps (pure Grassmannian update, zero eigen)
            n_cayley = it <= 6 ? 12 : 6
            lam_cur = lam_init
            alpha_c = 0.85
            for cs in 1:n_cayley
                num_cur, sP, sQ = compute_pair_and_num()
                DeltaP_tot = -G0 * sP
                DeltaQ_tot = -G2 * sQ

                # Evaluate H0_r (without -λ N) and N_r across blocks, compute tangent-projected λ
                H_blocks = Vector{Matrix{Float64}}(undef, nb)
                A0_blocks = Vector{Matrix{Float64}}(undef, nb)
                AN_blocks = Vector{Matrix{Float64}}(undef, nb)
                E_before = 0.0
                num_inner = 0.0
                den_inner = 0.0

                for bi in 1:nb
                    n_b = length(evals_list[bi])
                    h_b = ComplexF64.(h_list[bi])
                    D_b = ComplexF64.(DeltaP_tot .* Pwin_list[bi] .+ DeltaQ_tot .* Qwin_list[bi])
                    D_b = 0.5 .* (D_b .+ transpose(D_b))
                    H0_r = embed_hamiltonian_doubled_real(h_b, D_b)
                    H_blocks[bi] = H0_r
                    R_r = states[bi].R_r
                    I_b = Matrix{Float64}(I, n_b, n_b)
                    Z_b = zeros(Float64, n_b, n_b)
                    N1 = [I_b Z_b; Z_b -I_b]
                    N_r = [N1 zeros(2*n_b, 2*n_b); zeros(2*n_b, 2*n_b) N1]
                    W_prec = build_precond_weights(evals_list[bi] .- lam_cur; e0=6.0)
                    W_prec_list[bi] = W_prec

                    A0 = R_r * H0_r - H0_r * R_r
                    AN = R_r * N_r - N_r * R_r
                    A0_blocks[bi] = A0
                    AN_blocks[bi] = AN

                    # Tangent projection <AN, W ⊙ A0> / <AN, W ⊙ AN> so Cayley flow conserves particle number!
                    WA0 = W_prec .* A0
                    WAN = W_prec .* AN
                    num_inner += sum(AN .* WA0)
                    den_inner += sum(AN .* WAN)

                    rho_b, kap_b = extract_nambu_from_doubled_real(R_r, n_b)
                    E_before += 2.0 * real(tr(h_list[bi] * rho_b)) + real(tr(D_b * kap_b'))
                end

                if den_inner > 1e-10
                    lam_cur = (num_inner + 0.5 * (target_num - num_cur)) / den_inner
                end

                # Build total Ω_b = +α * (W_prec ⊙ [R, H0 - λ N]) and take Armijo-checked Cayley step
                R_trials = Vector{Matrix{Float64}}(undef, nb)
                while alpha_c >= 0.05
                    E_after = 0.0
                    for bi in 1:nb
                        n_b = length(evals_list[bi])
                        R_r = states[bi].R_r
                        A_tot = A0_blocks[bi] .- lam_cur .* AN_blocks[bi]
                        Omega = alpha_c .* (W_prec_list[bi] .* A_tot)
                        Omega = 0.5 .* (Omega .- transpose(Omega))
                        dim = size(R_r, 1)
                        I_d = Matrix{Float64}(I, dim, dim)
                        C = (I_d .- 0.5 .* Omega) \ (I_d .+ 0.5 .* Omega)
                        R_next = C * R_r * transpose(C)
                        R_next = 0.5 .* (R_next .+ transpose(R_next))
                        R_trials[bi] = R_next

                        if bi == 1
                            max_cayley_orth_err = max(max_cayley_orth_err, norm(transpose(C) * C - I_d))
                        end

                        rho_n, kap_n = extract_nambu_from_doubled_real(R_next, n_b)
                        D_b = ComplexF64.(DeltaP_tot .* Pwin_list[bi] .+ DeltaQ_tot .* Qwin_list[bi])
                        E_after += 2.0 * real(tr(h_list[bi] * rho_n)) + real(tr(D_b * kap_n'))
                    end
                    if E_after <= E_before + 1e-6 * abs(E_before) + 1e-4
                        for bi in 1:nb
                            states[bi].R_r = R_trials[bi]
                        end
                        if E_after <= E_before
                            cayley_descent_steps += 1
                        end
                        cayley_total_steps += 1
                        alpha_c = min(1.15, alpha_c * 1.1)
                        break
                    else
                        alpha_c *= 0.5
                    end
                end
            end

            # Final particle-number polish after Cayley sweeps
            num_cur, sP, sQ = compute_pair_and_num()
            for _ in 1:4
                abs(num_cur - target_num) < 1e-7 && break
                chi_N = 0.0
                Rn_list = Vector{Matrix{Float64}}(undef, nb)
                for bi in 1:nb
                    n_b = length(evals_list[bi])
                    R_r = states[bi].R_r
                    I_b = Matrix{Float64}(I, n_b, n_b)
                    Z_b = zeros(Float64, n_b, n_b)
                    N1 = [I_b Z_b; Z_b -I_b]
                    N_r = [N1 zeros(2*n_b, 2*n_b); zeros(2*n_b, 2*n_b) N1]
                    AN = R_r * N_r - N_r * R_r
                    Rn_list[bi] = AN
                    chi_N += sum(abs2, AN)
                end
                chi_N < 1e-10 && break
                dmu = clamp((target_num - num_cur) / chi_N, -0.5, 0.5)
                for bi in 1:nb
                    R_r = states[bi].R_r
                    Om = -dmu .* Rn_list[bi]
                    dim = size(R_r, 1)
                    I_d = Matrix{Float64}(I, dim, dim)
                    C = (I_d .- 0.5 .* Om) \ (I_d .+ 0.5 .* Om)
                    R_next = C * R_r * transpose(C)
                    states[bi].R_r = 0.5 .* (R_next .+ transpose(R_next))
                end
                num_cur, sP, sQ = compute_pair_and_num()
            end

            # Audit Grassmannian invariants & build 2D spatial densities ρ_s, ρ_v
            dens_s = zeros(Float64, g.nq)
            dens_v = zeros(Float64, g.nq)
            e_sp_sum = 0.0
            norm_kap_sq = 0.0
            for (bi, blk) in enumerate(g.blocks)
                n_b = length(evals_list[bi])
                st = states[bi]
                if bi == 1
                    chk1 = check_krein_nambu_invariants(st.R_r, frame_sample, n_b)
                    max_idem_err = max(max_idem_err, chk1.idem_err)
                    max_jcomm_err = max(max_jcomm_err, chk1.j_comm_err)
                    max_ph_err = max(max_ph_err, chk1.ph_err)
                else
                    max_idem_err = max(max_idem_err, norm(st.R_r * st.R_r - st.R_r))
                end
                rho_b, kap_b = extract_nambu_from_doubled_real(st.R_r, n_b)
                rho_real = 0.5 .* (real.(rho_b) .+ transpose(real.(rho_b)))
                norm_kap_sq += 2.0 * sum(abs2, kap_b)
                e_sp_sum += 2.0 * tr(h_list[bi] * rho_real)

                # Project ρ_b back to full Dirac upper/lower spinors: V_+ * ρ_b * V_+^T
                # Factor 2 for Kramers degeneracy
                C_full = st.V_pos * (2.0 .* rho_real) * st.V_pos'
                Cuu = C_full[1:blk.nu, 1:blk.nu]
                Cll = C_full[(blk.nu + 1):end, (blk.nu + 1):end]
                psi_u_up = blk.U_up * Cuu
                psi_u_dn = blk.U_dn * Cuu
                psi_l_up = blk.L_up * Cll
                psi_l_dn = blk.L_dn * Cll
                du = vec(sum(psi_u_up .* blk.U_up .+ psi_u_dn .* blk.U_dn; dims=2))
                dl = vec(sum(psi_l_up .* blk.L_up .+ psi_l_dn .* blk.L_dn; dims=2))
                @. dens_s += du - dl
                @. dens_v += du + dl
            end

            e_pair = -(G0 * abs2(sP) + G2 * abs2(sQ))
            return (dens_s=dens_s, dens_v=dens_v, e_sp=e_sp_sum, e_pair=e_pair,
                    lam=lam_cur, norm_kap=sqrt(norm_kap_sq), sp=abs(G0 * sP))
        end

        sp_p = evolve_species(Vp_tot, Z, states_p, lam_p)
        sp_n = evolve_species(Vn_tot, N, states_n, lam_n)
        lam_p = sp_p.lam
        lam_n = sp_n.lam
        norm_kap_p = sp_p.norm_kap
        norm_kap_n = sp_n.norm_kap

        rho_s_2d .= sp_p.dens_s .+ sp_n.dens_s
        rho_p_2d .= sp_p.dens_v
        rho_n_2d .= sp_n.dens_v
        rho_v_2d .= rho_p_2d .+ rho_n_2d

        inv2pi = 1.0 / (2.0 * pi)
        sig_src = NL3.gsig .* (rho_s_2d .* inv2pi) .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
        sig_new = g.G_sig * sig_src
        ome_new = g.G_ome * (NL3.gome .* (rho_v_2d .* inv2pi))
        rho_new = g.G_rho * (NL3.grho .* ((rho_p_2d .- rho_n_2d) .* inv2pi))
        VC_new  = g.G_cou * rho_p_2d

        e_fields = -0.5 * sum(g.w_q .* (Sr .* rho_s_2d .+ Vome .* rho_v_2d .+
                                        Vrho_p .* rho_p_2d .+ Vrho_n .* rho_n_2d .+
                                        V_C .* rho_p_2d))
        e_nonlin = HBC * (2.0 * pi) * sum(g.w_q .* ((1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .- 0.25 * NL3.g3 .* (sig_t .^ 4)))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        etot = sp_p.e_sp + sp_n.e_sp + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        field_diff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf),
                         norm(rho_new .- rho_0, Inf), norm(VC_new .- V_C, Inf) / 100.0)
        ediff = abs(etot - e_prev)

        mix = it <= 6 ? 0.25 : 0.35
        @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
        @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
        @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
        @. V_C   = (1.0 - mix) * V_C   + mix * VC_new

        if it > 14 && ediff < tol && field_diff < 5e-4
            break
        end
        e_prev = etot
    end

    int_rhos = sum(g.w_q .* rho_s_2d)
    int_rhop = sum(g.w_q .* rho_p_2d)
    int_rhon = sum(g.w_q .* rho_n_2d)
    rp_sq = sum(g.w_q .* (g.r_q .^ 2) .* rho_p_2d) / int_rhop
    r_ch = sqrt(rp_sq + 0.64)
    Q2 = sum(g.w_q .* (2.0 .* (g.z_q .^ 2) .- (g.rp_q .^ 2)) .* rho_v_2d)
    R0 = 1.2 * A^(1.0 / 3.0)
    beta2 = sqrt(5.0 / (16.0 * pi)) * (4.0 * pi / (3.0 * A * R0 * R0)) * Q2

    return (
        Z=Z, N=N, A=A, iters=iters, E_tot=etot, B_per_A=-etot / A, beta2=beta2, r_ch=r_ch,
        int_rhos=int_rhos, int_rhop=int_rhop, int_rhon=int_rhon,
        norm_kap_p=norm_kap_p, norm_kap_n=norm_kap_n,
        krein_sea_min_abs=krein_sea_min_abs,
        max_idem_err=max_idem_err, max_jcomm_err=max_jcomm_err,
        max_ph_err=max_ph_err, max_cayley_orth_err=max_cayley_orth_err,
        max_proj_orth_err=max_proj_orth_err,
        descent_frac=cayley_descent_steps / max(1, cayley_total_steps),
        grid=g
    )
end

# ----------------------------------------------------------------------------
# 3. GB10 Pure-GEMM Doubled-Real Cayley Double-Bracket Step Benchmark
# ----------------------------------------------------------------------------

function gpu_cayley_double_bracket_step!(R_gpu::CuMatrix{Float64}, H_gpu::CuMatrix{Float64},
                                         alpha::Float64, num_moduli::Int, min_dim::Int)
    n = size(R_gpu, 1)
    T1 = similar(R_gpu)
    T2 = similar(R_gpu)
    Om = similar(R_gpu)
    A  = similar(R_gpu)
    X  = CuMatrix{Float64}(I, n, n)
    Xn = similar(R_gpu)
    AX = similar(R_gpu)
    Tmp = similar(R_gpu)
    C  = similar(R_gpu)
    I_n = CuMatrix{Float64}(I, n, n)

    CUDA.synchronize()
    t0 = time_ns()

    # 1. Ω = +α (R H - H R)  (2 GEMMs)
    Ozaki2CRT.crt_dgemm_auto!(T1, R_gpu, H_gpu; num_moduli=num_moduli, min_dim=min_dim)
    Ozaki2CRT.crt_dgemm_auto!(T2, H_gpu, R_gpu; num_moduli=num_moduli, min_dim=min_dim)
    @. Om = alpha * (T1 - T2)
    @. Om = 0.5 * (Om - transpose(Om))

    # 2. A = I - 0.5 Ω, invert via 5 Newton-Schulz steps X_{k+1} = X_k (2I - A X_k) (10 GEMMs)
    @. A = I_n - 0.5 * Om
    for _ in 1:5
        Ozaki2CRT.crt_dgemm_auto!(AX, A, X; num_moduli=num_moduli, min_dim=min_dim)
        @. Tmp = 2.0 * I_n - AX
        Ozaki2CRT.crt_dgemm_auto!(Xn, X, Tmp; num_moduli=num_moduli, min_dim=min_dim)
        X .= Xn
    end

    # 3. C = A⁻¹ (I + 0.5 Ω)  (1 GEMM)
    @. Tmp = I_n + 0.5 * Om
    Ozaki2CRT.crt_dgemm_auto!(C, X, Tmp; num_moduli=num_moduli, min_dim=min_dim)

    # 4. R_next = C R C^T  (2 GEMMs)
    Ozaki2CRT.crt_dgemm_auto!(T1, C, R_gpu; num_moduli=num_moduli, min_dim=min_dim)
    Ct = CuMatrix{Float64}(transpose(C))
    Ozaki2CRT.crt_dgemm_auto!(T2, T1, Ct; num_moduli=num_moduli, min_dim=min_dim)
    @. T2 = 0.5 * (T2 + transpose(T2))

    CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9
    tflops = (15.0 * 2.0 * n * n * n / elapsed) * 1e-12
    return T2, C, elapsed, tflops
end

function run_gb10_cayley_benchmark(logline)
    # Warm-up Ozaki2CRT & cuBLAS
    W1 = CUDA.randn(Float64, 512, 512)
    W2 = CUDA.randn(Float64, 512, 512)
    W3 = similar(W1)
    Ozaki2CRT.crt_dgemm_auto!(W3, W1, W2; num_moduli=15, min_dim=256)
    mul!(W3, W1, W2)
    CUDA.synchronize()

    logline("\n3. GB10 Pure-GEMM Doubled-Real Cayley Double-Bracket Retraction (15 GEMMs/step, 5-iter NS inverse):")
    logline(@sprintf("   %-6s | %-18s | %-18s | %-7s | %-10s | %-10s | %-10s",
                     "4N", "Ozaki-II (s/TFLOPS)", "cuBLAS (s/TFLOPS)", "Speedup", "||R²-R||", "||C'C-I||", "||[C,J]||"))

    rng = MersenneTwister(20261218)
    for dim4n in (1024, 2048)
        n = dim4n ÷ 4
        frame = build_krein_frame(n, n)
        # Construct random complex Hermitian Grassmannian projector R_c of size 2n x 2n, embedded into 4n x 4n
        Z = randn(rng, ComplexF64, 2 * n, n)
        Q = Matrix(qr(Z).Q)[:, 1:n]
        R_c = Q * Q'
        R_c = 0.5 .* (R_c .+ R_c')
        R_r = to_doubled_real(R_c)
        R_r = 0.5 .* (R_r .+ transpose(R_r))

        H_c = randn(rng, ComplexF64, 2 * n, 2 * n)
        H_c = 0.5 .* (H_c .+ H_c') ./ sqrt(Float64(2 * n))
        H_r = to_doubled_real(H_c)
        H_r = 0.5 .* (H_r .+ transpose(H_r))

        # Scale alpha so ||0.5 * Ω|| ≤ 0.25 for quadratic 5-step Newton-Schulz convergence
        A0 = R_r * H_r - H_r * R_r
        alpha = 0.40 / max(1.0, opnorm(A0, 2))

        R_gpu = CuMatrix{Float64}(R_r)
        H_gpu = CuMatrix{Float64}(H_r)

        # Untimed warmup at dim4n so first-call workspace allocation in libozaki2_crt.so is excluded
        gpu_cayley_double_bracket_step!(R_gpu, H_gpu, alpha, 15, 256)
        gpu_cayley_double_bracket_step!(R_gpu, H_gpu, alpha, 15, 10^9)

        R_oz, C_oz, t_oz, tf_oz = gpu_cayley_double_bracket_step!(R_gpu, H_gpu, alpha, 15, 256)
        R_fp, C_fp, t_fp, tf_fp = gpu_cayley_double_bracket_step!(R_gpu, H_gpu, alpha, 15, 10^9)

        R_oz_cpu = Array(R_oz)
        C_oz_cpu = Array(C_oz)
        idem_err = norm(R_oz_cpu * R_oz_cpu - R_oz_cpu) / norm(R_oz_cpu)
        orth_err = norm(transpose(C_oz_cpu) * C_oz_cpu - I) / norm(C_oz_cpu)
        jcomm_err = norm(C_oz_cpu * frame.J - frame.J * C_oz_cpu) / norm(C_oz_cpu)
        sp = t_fp / t_oz

        logline(@sprintf("   %-6d | %6.3fs / %5.2f TF | %6.3fs / %5.2f TF | %6.2fx | %10.2e | %10.2e | %10.2e",
                         dim4n, t_oz, tf_oz, t_fp, tf_fp, sp, idem_err, orth_err, jcomm_err))

        @assert idem_err < 1e-12
        @assert orth_err < 1e-12
        @assert jcomm_err < 1e-12
        @assert norm(R_oz_cpu - Array(R_fp)) / norm(R_oz_cpu) < 1e-12
        @assert sp > 1.5
    end
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        flush(stdout)
        push!(lines, s)
    end

    logline("=== Doubled-Real Krein Relativistic RHB on the Grassmannian (NL3 + Split-Quaternion Frame) ===")
    logline("GPU: $(CUDA.name(CUDA.device()))")

    # 1. Split-quaternion Krein frame audit
    fr = build_krein_frame(16, 16)
    @assert norm(fr.J * fr.J + I) < 1e-14
    @assert norm(fr.eta_lin * fr.eta_lin - I) < 1e-14
    @assert norm(fr.J * fr.eta_lin - fr.eta_lin * fr.J) < 1e-14
    @assert norm(fr.J * fr.eta_conj + fr.eta_conj * fr.J) < 1e-14
    @assert norm(fr.K * fr.K - I) < 1e-14
    logline("\n1. KreinSplitQuaternionFrame {J, η_lin, η_conj, K=J*η_conj} axioms verified (< 1e-14).")

    # 2. Self-consistent Doubled-Real Krein RHB (64Ge prolate/oblate, 68Se oblate/prolate)
    logline("\n2. Self-Consistent Doubled-Real Krein Grassmannian RHB (G0 = 20.5/A, G2 = 0.15*G0, N_F = 10):")
    logline(@sprintf("   %-5s | %-10s | %4s | %10s | %7s | %6s | %6s | %6s | %7s | %7s | %9s | %9s",
                     "Nuc", "Seed", "Iter", "E_tot(MeV)", "β₂", "r_ch", "||κ_p||", "||κ_n||", "∫ρ_s/A", "SeaGap", "||R²-R||", "||[R,J]||"))

    for (lbl, Z, N) in (("64Ge", 32, 32), ("68Se", 34, 34))
        A = Z + N
        G0 = 20.5 / A
        G2 = 0.15 * G0
        g_reuse = nothing
        seeds = lbl == "64Ge" ? (("pro(+0.25)", 0.25), ("obl(-0.25)", -0.25)) : (("obl(-0.25)", -0.25), ("pro(+0.25)", 0.25))
        for (slbl, b_init) in seeds
            r = solve_krein_doubled_rhb(Z, N; beta_init=b_init, G0=G0, G2=G2, N_F=10, grid=g_reuse)
            g_reuse = r.grid
            logline(@sprintf("   %-5s | %-10s | %4d | %10.3f | %7.4f | %6.3f | %6.3f | %6.3f | %7.5f | %7.2f | %9.2e | %9.2e",
                             lbl, slbl, r.iters, r.E_tot, r.beta2, r.r_ch,
                             r.norm_kap_p, r.norm_kap_n, r.int_rhos / A, r.krein_sea_min_abs,
                             r.max_idem_err, r.max_jcomm_err))
            @assert abs(r.int_rhop - Z) < 1e-6
            @assert abs(r.int_rhon - N) < 1e-6
            @assert r.int_rhos < A
            @assert r.krein_sea_min_abs > 200.0
            @assert r.max_idem_err < 1e-11
            @assert r.max_jcomm_err < 1e-11
            @assert r.max_ph_err < 1e-11
            @assert r.max_cayley_orth_err < 1e-12
            @assert r.max_proj_orth_err < 1e-12
        end
    end

    # 3. GB10 Ozaki-II Cayley double-bracket step benchmark
    run_gb10_cayley_benchmark(logline)

    logline("\nALL_KREIN_DOUBLED_RHB_CHECKS_PASSED")
    mkpath(dirname(KREIN_RHB_REPORT_PATH))
    write(KREIN_RHB_REPORT_PATH, join(lines, "\n") * "\n")
end

main()
