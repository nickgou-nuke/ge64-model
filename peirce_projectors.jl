#!/usr/bin/env julia
"""
Algebraic Peirce Projectors (e_a^2 = e_a, e_a e_b = delta_ab e_a, sum e_a = I)
and Vectorized Continuous-Phase Discrete Z_M Fourier Particle-Number Projection (PNP)
for 56Ni-core (N=44) and 40Ca-core (N=60) nuclear HFB spaces.

Mirrors the noncommutative Peirce / Grassmannian identities formalized in
InfoGeometry/OperatorAlgebra/NoncommGrassmannMetriplecticObstruction.lean and
InfoGeometry/SuperGrassmannian/SuperMetriplecticGrassmannian.lean.
"""

using LinearAlgebra
using Printf

struct NuclearPeirceSystem
    P_f72::Matrix{Float64}      # 1f7/2 core shell projector (0 for 56Ni core)
    P_fp::Matrix{Float64}       # (2p3/2, 1f5/2, 2p1/2) normal valence projector
    P_g92::Matrix{Float64}      # 0g9/2 / 1g9/2 intruder shell projector
    P_even::Matrix{Float64}     # Even-parity single-particle projector (l even)
    P_odd::Matrix{Float64}      # Odd-parity single-particle projector (l odd)
    P_sig_p::Matrix{ComplexF64} # Cranking signature r_x = +i projector: 1/2 (I - i exp(-i pi Jx))
    P_sig_m::Matrix{ComplexF64} # Cranking signature r_x = -i projector: 1/2 (I + i exp(-i pi Jx))
end

"""
    build_nuclear_peirce_system(data, Jx_mat)

Constructs the orthogonal shell, parity, and cranking-signature Peirce idempotents
from `data = load_snt_mscheme(...)` and asserts completeness, idempotency, and orthogonality.
"""
function build_nuclear_peirce_system(data, Jx_mat::Matrix{Float64})
    N = length(data.morbs)
    P_f72  = zeros(Float64, N, N)
    P_fp   = zeros(Float64, N, N)
    P_g92  = zeros(Float64, N, N)
    P_even = zeros(Float64, N, N)
    P_odd  = zeros(Float64, N, N)

    for m in data.morbs
        i = m.idx
        orb = data.orbits[m.orbit]
        if orb.l == 3 && orb.j2 == 7
            P_f72[i, i] = 1.0
        elseif orb.l == 4 && orb.j2 == 9
            P_g92[i, i] = 1.0
        else
            P_fp[i, i] = 1.0
        end
        if orb.l % 2 == 0
            P_even[i, i] = 1.0
        else
            P_odd[i, i] = 1.0
        end
    end

    I_N = Matrix{ComplexF64}(I, N, N)
    Rx = exp(-1im * pi * ComplexF64.(Jx_mat))
    P_sig_p = 0.5 .* (I_N .- 1im .* Rx)
    P_sig_m = 0.5 .* (I_N .+ 1im .* Rx)

    # Verify Peirce axioms: completeness, idempotency, and mutual orthogonality
    @assert norm(P_f72 .+ P_fp .+ P_g92 .- Matrix{Float64}(I, N, N)) < 1e-13 "Shell Peirce completeness violated"
    @assert norm(P_even .+ P_odd .- Matrix{Float64}(I, N, N)) < 1e-13 "Parity Peirce completeness violated"
    @assert norm(P_f72 * P_fp) < 1e-13 && norm(P_f72 * P_g92) < 1e-13 && norm(P_fp * P_g92) < 1e-13
    @assert norm(P_sig_p .+ P_sig_m .- I_N) < 1e-12 "Signature Peirce completeness violated"
    @assert norm(P_sig_p * P_sig_p .- P_sig_p) < 1e-12 "Signature P_{+i} idempotency violated"
    @assert norm(P_sig_m * P_sig_m .- P_sig_m) < 1e-12 "Signature P_{-i} idempotency violated"
    @assert norm(P_sig_p * P_sig_m) < 1e-12 "Signature Peirce orthogonality violated"

    return NuclearPeirceSystem(P_f72, P_fp, P_g92, P_even, P_odd, P_sig_p, P_sig_m)
end

"""
    peirce_block_norms(O::AbstractMatrix, PS::NuclearPeirceSystem)

Computes Frobenius norms of an `N x N` single-particle operator across the shell Peirce
blocks `{f7/2, fp, g9/2}` and cranking-signature Peirce blocks `{+i, -i}`.
"""
function peirce_block_norms(O::AbstractMatrix, PS::NuclearPeirceSystem)
    Oc = ComplexF64.(O)
    return (
        f72_f72 = norm(PS.P_f72 * Oc * PS.P_f72),
        fp_fp   = norm(PS.P_fp  * Oc * PS.P_fp),
        g92_g92 = norm(PS.P_g92 * Oc * PS.P_g92),
        f72_fp  = norm(PS.P_f72 * Oc * PS.P_fp),
        f72_g92 = norm(PS.P_f72 * Oc * PS.P_g92),
        fp_g92  = norm(PS.P_fp  * Oc * PS.P_g92),
        sig_pp  = norm(PS.P_sig_p * Oc * PS.P_sig_p),
        sig_mm  = norm(PS.P_sig_m * Oc * PS.P_sig_m),
        sig_pm  = norm(PS.P_sig_p * Oc * PS.P_sig_m),
    )
end

"""
    extract_bogoliubov_UV(R::AbstractMatrix{<:Number})

Extracts the `N`-dimensional occupied Nambu eigenvector basis `W = [V_blk; U_blk]` (`2N x N`)
from a pure HFB projector `R` (`R^2 = R`, `R = R'`, `Tr(R) = N`), verifying
`||V_blk * V_blk' - R[1:N, 1:N]||_F < 1e-10` and `||V_blk * U_blk' - R[1:N, N+1:2N]||_F < 1e-10`.
"""
function extract_bogoliubov_UV(R::AbstractMatrix{<:Number})
    N2 = size(R, 1)
    N = N2 ÷ 2
    Rc = 0.5 .* (Matrix{ComplexF64}(R) .+ Matrix{ComplexF64}(R)')
    F = eigen(Hermitian(Rc))
    occ_cols = findall(v -> v > 0.5, real.(F.values))
    @assert length(occ_cols) == N "Expected $N occupied Nambu eigenstates, got $(length(occ_cols))"
    W = F.vectors[:, occ_cols]
    V_blk = W[1:N, :]
    U_blk = W[(N+1):N2, :]
    @assert norm(V_blk * V_blk' .- Rc[1:N, 1:N]) < 1e-10 "Bogoliubov rho reconstruction mismatch"
    @assert norm(V_blk * U_blk' .- Rc[1:N, (N+1):N2]) < 1e-10 "Bogoliubov kappa reconstruction mismatch"
    return V_blk, U_blk
end

"""
    peirce_pnp_energy(R, spe, V_hf_mat, V_pair_mat, idx_p, idx_n;
                      Z_target=4, N_target=4, M_p=16, M_n=16)

Evaluates the exact discrete `Z_{M_p} x Z_{M_n}` Fourier Peirce particle-number-projected
HFB energy using vectorized BLAS contractions and branch-flattened continuous Onishi phase tracking.
"""
function peirce_pnp_energy(R::AbstractMatrix{<:Number}, spe::Vector{Float64},
                           V_hf_mat::Matrix{Float64}, V_pair_mat::Matrix{Float64},
                           idx_p::Vector{Int}, idx_n::Vector{Int};
                           Z_target::Int=4, N_target::Int=4,
                           M_p::Int=16, M_n::Int=16)
    N = length(spe)
    V_blk, U_blk = extract_bogoliubov_UV(R)
    V_hf_c   = ComplexF64.(V_hf_mat)
    V_pair_c = ComplexF64.(V_pair_mat)
    spe_c    = ComplexF64.(spe)

    # Unprojected baseline for (phi_p=0, phi_n=0) cross-check
    rho0   = V_blk * V_blk'
    kappa0 = V_blk * U_blk'
    Gamma0 = reshape(V_hf_c * vec(transpose(rho0)), N, N)
    Delta0 = 0.5 .* reshape(V_pair_c * vec(kappa0), N, N)
    E_hfb0 = real(sum(spe_c[i] * rho0[i, i] for i in 1:N) +
                  0.5 * sum(conj.(rho0) .* Gamma0) +
                  0.5 * sum(conj.(kappa0) .* Delta0))

    Np_orb = length(idx_p)
    Nn_orb = length(idx_n)
    V_dag = Matrix(V_blk')
    U_dag = Matrix(U_blk')

    # Preallocate 2D grids for continuous branch-cut phase tracking
    ov_grid   = zeros(ComplexF64, M_p, M_n)
    E_grid    = zeros(ComplexF64, M_p, M_n)
    Np_grid   = zeros(ComplexF64, M_p, M_n)
    Nn_grid   = zeros(ComplexF64, M_p, M_n)
    Np2_grid  = zeros(ComplexF64, M_p, M_n)
    Nn2_grid  = zeros(ComplexF64, M_p, M_n)

    for ip in 1:M_p, in_idx in 1:M_n
        phi_p = (2.0 * pi * (ip - 1)) / M_p
        phi_n = (2.0 * pi * (in_idx - 1)) / M_n

        zd = ones(ComplexF64, N)
        zd[idx_p] .= exp(1im * phi_p)
        zd[idx_n] .= exp(1im * phi_n)
        ZD = Diagonal(zd)

        # Nambu gauge overlap matrix M_tilde = V' * ZD * V + U' * conj(ZD) * U
        M_tilde = V_dag * (ZD * V_blk) .+ U_dag * (conj(ZD) * U_blk)

        # Factor out expected mean winding alpha so det(M_flat) stays near phase 0
        alpha = ((2 * Z_target - Np_orb) * phi_p + (2 * N_target - Nn_orb) * phi_n) / N
        M_flat = exp(-1im * alpha) .* M_tilde
        s_ov = sqrt(det(M_flat))
        ov_grid[ip, in_idx] = s_ov

        # Exact Balian-Brezin / Onishi non-orthogonal transition densities
        Minv = inv(M_tilde)
        rho_phi     = (ZD * V_blk) * (Minv * V_dag)
        kappa_RL    = (ZD * V_blk) * (Minv * U_dag)       # <Phi| c_q c_p e^{i phi N} |Phi> / <Phi|Phi(phi)>
        kappab_RL   = -(conj(ZD) * U_blk) * (Minv * V_dag) # -<Phi| c_p^+ c_q^+ e^{i phi N} |Phi> / <Phi|Phi(phi)>
        # Check: at phi=0, rho_phi = rho0, kappa_RL = kappa0, kappab_RL = -U*V' = conj(kappa0)!

        Gamma_phi = reshape(V_hf_c * vec(transpose(rho_phi)), N, N)
        Delta_phi = 0.5 .* reshape(V_pair_c * vec(kappa_RL), N, N)

        E_1b = sum(spe_c[i] * rho_phi[i, i] for i in 1:N)
        # Contract sum_{p,q} rho_phi[q, p] * Gamma_phi[p, q] / 2 + sum_{p,q} kappab_RL[p, q] * Delta_phi[p, q] / 2
        E_2b_hf   = 0.5 * sum(transpose(rho_phi) .* Gamma_phi)
        E_2b_pair = 0.5 * sum(kappab_RL .* Delta_phi)
        E_tot_phi = E_1b + E_2b_hf + E_2b_pair
        E_grid[ip, in_idx] = E_tot_phi

        if ip == 1 && in_idx == 1
            err0 = abs(real(E_tot_phi) - E_hfb0) + abs(imag(E_tot_phi))
            @assert err0 < 1e-10 "PNP phi=0 mismatch vs E_hfb: err=$err0"
        end

        Np_phi = sum(rho_phi[i, i] for i in idx_p)
        Nn_phi = sum(rho_phi[i, i] for i in idx_n)
        Np_grid[ip, in_idx] = Np_phi
        Nn_grid[ip, in_idx] = Nn_phi
        # Particle number variance via <Phi| N^2 e^{i phi N} |Phi>/<Phi|Phi(phi)>:
        # <N^2>_tr = (<N>_tr)^2 + Tr(rho_tr * (I - rho_tr)) + Tr(kappab_tr * kappa_tr^T)
        # Wait: exact Wick contraction for N_s = sum_{i in s} c_i^+ c_i gives:
        # <N_s^2> = (<N_s>)^2 + sum_{i,j in s} ( -rho_{ji} rho_{ij} + delta_{ij} rho_{ii} + kappab_{ij} kappa_{ij} )
        rho_p_tr = rho_phi[idx_p, idx_p]
        kap_p_tr = kappa_RL[idx_p, idx_p]
        kb_p_tr  = kappab_RL[idx_p, idx_p]
        Np2_grid[ip, in_idx] = Np_phi^2 + tr(rho_p_tr) - tr(rho_p_tr * rho_p_tr) + sum(kb_p_tr .* kap_p_tr)

        rho_n_tr = rho_phi[idx_n, idx_n]
        kap_n_tr = kappa_RL[idx_n, idx_n]
        kb_n_tr  = kappab_RL[idx_n, idx_n]
        Nn2_grid[ip, in_idx] = Nn_phi^2 + tr(rho_n_tr) - tr(rho_n_tr * rho_n_tr) + sum(kb_n_tr .* kap_n_tr)
    end

    # Continuous 2D phase unwrapping so sqrt(det) never crosses branch cut:
    # Step A: unwrap ip = 1..M_p along in_idx = 1 (from positive real ov_grid[1, 1] ≈ 1)
    for ip in 2:M_p
        if real(ov_grid[ip, 1] * conj(ov_grid[ip - 1, 1])) < 0.0
            ov_grid[ip:end, 1] .*= -1.0
        end
    end
    # Step B: for each ip, unwrap in_idx = 2..M_n relative to in_idx - 1
    for ip in 1:M_p
        for in_idx in 2:M_n
            if real(ov_grid[ip, in_idx] * conj(ov_grid[ip, in_idx - 1])) < 0.0
                ov_grid[ip, in_idx:end] .*= -1.0
            end
        end
    end

    norm_sum = sum(ov_grid) / (M_p * M_n)
    E_sum    = sum(ov_grid .* E_grid) / (M_p * M_n)
    Np_sum   = sum(ov_grid .* Np_grid) / (M_p * M_n)
    Nn_sum   = sum(ov_grid .* Nn_grid) / (M_p * M_n)
    Np2_sum  = sum(ov_grid .* Np2_grid) / (M_p * M_n)
    Nn2_sum  = sum(ov_grid .* Nn2_grid) / (M_p * M_n)

    norm_pnp = real(norm_sum)
    @assert norm_pnp > 1e-12 && abs(imag(norm_sum)) < 1e-8 "Projected norm invalid: $norm_sum"

    E_pnp   = real(E_sum / norm_sum)
    Np_proj = real(Np_sum / norm_sum)
    Nn_proj = real(Nn_sum / norm_sum)
    var_Np  = real(Np2_sum / norm_sum) - Np_proj^2
    var_Nn  = real(Nn2_sum / norm_sum) - Nn_proj^2

    return (E_hfb=E_hfb0, E_pnp=E_pnp, E_corr_pnp=E_pnp - E_hfb0,
            norm_pnp=norm_pnp, Np_proj=Np_proj, Nn_proj=Nn_proj,
            var_Np=var_Np, var_Nn=var_Nn)
end
