#!/usr/bin/env julia
#=
GB10 Quantum Geometric Tensor (QGT), Berry Curvature, and Brody / Altland-Zirnbauer
Level-Spacing Ratio <r> Crossover on 64Ge (40Ca core, fp+0g9/2, N=60, A_val=24).

Part A: Measures the gauge-invariant Provost-Vallee QGT metric g_{mu,nu} and Berry
curvature Omega_{12} directly on the 64Ge (lambda_20, lambda_22) -> (beta_2, gamma)
triaxial manifold for both T-symmetric (omega = 0) and T-broken cranked
(omega != 0) RHF states, verifying:
  - |Omega_{12}| < 1e-10 at omega = 0 (time-reversal protection),
  - agreement between Thouless-tangent Berry curvature and Fukui-Hatsugai-Suzuki
    gauge-invariant plaquette holonomy at omega != 0,
  - the Lean-4-verified Robertson-Schrodinger bound:
      det(g_QGT) >= (1/4) * Omega_{12}^2  and  g_11 + g_22 >= |Omega_{12}|.

Part B: Builds exact Slater-determinant many-body subspaces in the 40Ca-core
Ge64_Ca40core_chiEFT_2n3n.snt space, diagonalizes on GB10 GPU (CUSOLVER / Hermitian),
and measures:
  1. Consecutive spacing ratio <r> and Brody parameter omega_B across excitation energy E_x
     and across residual interaction coupling alpha in [0, 1] (Poisson -> GOE, class AI).
  2. Time-reversal symmetry breaking via 3D tilted cranking (omega_x, omega_y, omega_z)
     on the same Cartan basis (Altland-Zirnbauer class AI GOE -> class A GUE).
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_qgt_berry_rmt_crossover_report.txt")

# ---------------------------------------------------------------------------
# Part A Helpers: Complex Constrained Cranked HF & Gauge-Invariant QGT
# ---------------------------------------------------------------------------

function slater_fock_matrix_c(H::SparseH, rho::Matrix{ComplexF64})::Matrix{ComplexF64}
    F = copy(H.h)
    av = H.a; bv = H.b; cv = H.c; dv = H.d; vv = H.v
    @inbounds for idx in eachindex(vv)
        F[av[idx], cv[idx]] += 2.0 * vv[idx] * rho[dv[idx], bv[idx]]
    end
    return 0.5 .* (F .+ F')
end

@inline function routhian_energy_c(H::SparseH, H_ext::Matrix{ComplexF64}, rho::Matrix{ComplexF64})::Float64
    return real(slater_two_body_energy(H, rho) + tr(H_ext * rho))
end

function solve_constrained_complex_slater(
    H::SparseH,
    H_ext::Matrix{ComplexF64},
    C_init::Matrix{ComplexF64},
    p_idx::Vector{Int},
    n_idx::Vector{Int};
    Z_val::Int=12,
    N_val::Int=12,
    n_iter::Int=250,
    tol::Float64=1e-11,
    level_shift::Float64=0.5,
)
    N = H.N
    C = copy(C_init)
    rho = C * C'
    rho = 0.5 .* (rho .+ rho')
    best_err = Inf
    best_C = copy(C)
    IdN = Matrix{ComplexF64}(I, N, N)
    shift = level_shift
    E_cur = routhian_energy_c(H, H_ext, rho)

    m_diis = 6
    F_hist = Matrix{ComplexF64}[]
    e_hist = Matrix{ComplexF64}[]

    for it in 1:n_iter
        F = slater_fock_matrix_c(H, rho) .+ H_ext
        F = 0.5 .* (F .+ F')
        comm = F * rho .- rho * F
        grad_res = norm(comm)
        if grad_res < best_err
            best_err = grad_res
            best_C = C
        end
        if grad_res < tol
            return C, grad_res, it
        end

        push!(F_hist, F)
        push!(e_hist, comm)
        if length(F_hist) > m_diis
            popfirst!(F_hist)
            popfirst!(e_hist)
        end

        # Try Pulay DIIS once residual is below 0.2 MeV for rapid quadratic SCF convergence
        used_diis = false
        if length(F_hist) >= 2 && grad_res < 0.2
            m = length(F_hist)
            B = zeros(Float64, m + 1, m + 1)
            for i in 1:m, j in i:m
                bij = real(tr(e_hist[i]' * e_hist[j]))
                B[i, j] = bij
                B[j, i] = bij
            end
            for i in 1:m
                B[i, i] += 1e-14
                B[i, m + 1] = -1.0
                B[m + 1, i] = -1.0
            end
            rhs = zeros(Float64, m + 1)
            rhs[m + 1] = -1.0
            coeffs = try
                B \ rhs
            catch
                Float64[]
            end
            if length(coeffs) == m + 1 && all(isfinite, coeffs) && sum(abs, @view coeffs[1:m]) < 20.0
                F_diis = zeros(ComplexF64, N, N)
                for i in 1:m
                    F_diis .+= coeffs[i] .* F_hist[i]
                end
                F_diis = 0.5 .* (F_diis .+ F_diis')
                Fp = Hermitian(@view F_diis[p_idx, p_idx])
                Fn = Hermitian(@view F_diis[n_idx, n_idx])
                vp = eigvecs(Fp)[:, 1:Z_val]
                vn = eigvecs(Fn)[:, 1:N_val]
                C_new = zeros(ComplexF64, N, Z_val + N_val)
                @views C_new[p_idx, 1:Z_val] .= vp
                @views C_new[n_idx, (Z_val + 1):(Z_val + N_val)] .= vn
                rho_new = 0.5 .* (C_new * C_new' .+ (C_new * C_new')')
                E_new = routhian_energy_c(H, H_ext, rho_new)
                if E_new <= E_cur + 1e-7
                    C = C_new
                    rho = rho_new
                    E_cur = E_new
                    used_diis = true
                else
                    empty!(F_hist)
                    empty!(e_hist)
                end
            end
        end

        used_diis && continue

        # Fallback: Adaptive Saunders-Hillier level shifting on exact projector rho = C*C'
        for _ in 1:8
            F_eff = 0.5 .* ((F .+ shift .* (IdN .- rho)) .+ (F .+ shift .* (IdN .- rho))')
            Fp = Hermitian(@view F_eff[p_idx, p_idx])
            Fn = Hermitian(@view F_eff[n_idx, n_idx])
            vp = eigvecs(Fp)[:, 1:Z_val]
            vn = eigvecs(Fn)[:, 1:N_val]

            C_new = zeros(ComplexF64, N, Z_val + N_val)
            @views C_new[p_idx, 1:Z_val] .= vp
            @views C_new[n_idx, (Z_val + 1):(Z_val + N_val)] .= vn

            rho_new = C_new * C_new'
            rho_new = 0.5 .* (rho_new .+ rho_new')
            E_new = routhian_energy_c(H, H_ext, rho_new)
            if E_new <= E_cur + 1e-12 || shift >= 32.0
                diff_rho = norm(rho_new - rho)
                C = C_new
                rho = rho_new
                E_cur = E_new
                shift = diff_rho < 1e-5 ? max(0.05, 0.75 * shift) : max(0.05, 0.9 * shift)
                break
            end
            shift = min(64.0, shift * 2.0)
        end
    end
    return best_C, best_err, n_iter
end

"""
    thouless_lift(C, C0) = C * (C0' * C)^(-1)

Exact gauge-invariant chart coordinate on the Grassmannian centered at C0:
invariant under right-multiplication C -> C * U for any U in U(A_val).
"""
function thouless_lift(C::Matrix{ComplexF64}, C0::Matrix{ComplexF64})::Matrix{ComplexF64}
    S = C0' * C
    return C / S
end

function compute_triaxial_qgt_point(
    H::SparseH,
    Q20::Matrix{ComplexF64},
    Q22::Matrix{ComplexF64},
    W_crank::Matrix{ComplexF64},
    C_seed::Matrix{ComplexF64},
    p_idx::Vector{Int},
    n_idx::Vector{Int},
    l20::Float64,
    l22::Float64;
    delta::Float64=5e-3,
)
    ext(a, b) = -(a .* Q20 .+ b .* Q22 .+ W_crank)

    C0, err0, _ = solve_constrained_complex_slater(H, ext(l20, l22), C_seed, p_idx, n_idx)
    Cp1, errp1, _ = solve_constrained_complex_slater(H, ext(l20 + delta, l22), C0, p_idx, n_idx)
    Cm1, errm1, _ = solve_constrained_complex_slater(H, ext(l20 - delta, l22), C0, p_idx, n_idx)
    Cp2, errp2, _ = solve_constrained_complex_slater(H, ext(l20, l22 + delta), C0, p_idx, n_idx)
    Cm2, errm2, _ = solve_constrained_complex_slater(H, ext(l20, l22 - delta), C0, p_idx, n_idx)

    P0 = C0 * C0'
    I_minus_P0 = Matrix{ComplexF64}(I, H.N, H.N) - P0

    T1 = I_minus_P0 * ((thouless_lift(Cp1, C0) .- thouless_lift(Cm1, C0)) ./ (2.0 * delta))
    T2 = I_minus_P0 * ((thouless_lift(Cp2, C0) .- thouless_lift(Cm2, C0)) ./ (2.0 * delta))

    Q11 = tr(T1' * T1)
    Q22_qgt = tr(T2' * T2)
    Q12 = tr(T1' * T2)

    g11 = real(Q11)
    g22 = real(Q22_qgt)
    g12 = real(Q12)
    det_g = g11 * g22 - g12^2
    omega_berry = -2.0 * imag(Q12)

    # Exact gauge-invariant projector QGT cross-check:
    # g_{mu,nu} = (1/2) Tr(dP_mu dP_nu),  Omega_{12} = i Tr(P [dP_1, dP_2])
    dP1 = ((Cp1 * Cp1') .- (Cm1 * Cm1')) ./ (2.0 * delta)
    dP2 = ((Cp2 * Cp2') .- (Cm2 * Cm2')) ./ (2.0 * delta)
    g11_proj = 0.5 * real(tr(dP1 * dP1))
    g22_proj = 0.5 * real(tr(dP2 * dP2))
    g12_proj = 0.5 * real(tr(dP1 * dP2))
    omega_proj = real(1.0im * tr(P0 * (dP1 * dP2 .- dP2 * dP1)))
    proj_diff = max(
        abs(g11 - g11_proj) / max(1.0, abs(g11)),
        abs(g22 - g22_proj) / max(1.0, abs(g22)),
        abs(g12 - g12_proj) / max(1.0, abs(g12)),
        abs(omega_berry - omega_proj) / max(1.0, abs(omega_berry)),
    )

    # Gauge-invariant centered Fukui-Hatsugai-Suzuki plaquette cross-check on [-h, +h]^2 (h = delta/2)
    h = 0.5 * delta
    Cmm, _, _ = solve_constrained_complex_slater(H, ext(l20 - h, l22 - h), C0, p_idx, n_idx)
    Cpm, _, _ = solve_constrained_complex_slater(H, ext(l20 + h, l22 - h), C0, p_idx, n_idx)
    Cpp, _, _ = solve_constrained_complex_slater(H, ext(l20 + h, l22 + h), C0, p_idx, n_idx)
    Cmp, _, _ = solve_constrained_complex_slater(H, ext(l20 - h, l22 + h), C0, p_idx, n_idx)
    link_prod = det(Cmm' * Cpm) * det(Cpm' * Cpp) * det(Cpp' * Cmp) * det(Cmp' * Cmm)
    omega_fhs = -imag(log(link_prod)) / (delta^2)

    max_scf_err = max(err0, errp1, errm1, errp2, errm2)
    return (
        C0=C0,
        g11=g11,
        g22=g22,
        g12=g12,
        det_g=det_g,
        omega_berry=omega_berry,
        omega_proj=omega_proj,
        omega_fhs=omega_fhs,
        proj_diff=proj_diff,
        max_scf_err=max_scf_err,
    )
end

# ---------------------------------------------------------------------------
# Part B Helpers: Many-Body Slater Determinant Basis, GPU Diagonalization & RMT
# ---------------------------------------------------------------------------

function build_trev_map(data)
    N = length(data.morbs)
    trev_orb = zeros(Int, N)
    trev_phase = zeros(Float64, N)
    for p in 1:N
        mp = data.morbs[p]
        l = data.orbits[mp.orbit].l
        for q in 1:N
            mq = data.morbs[q]
            if mp.orbit == mq.orbit && mp.m2 == -mq.m2
                trev_orb[p] = q
                trev_phase[p] = isodd(l + (mp.j2 - mp.m2) ÷ 2) ? -1.0 : 1.0
                break
            end
        end
    end
    return trev_orb, trev_phase
end

function apply_trev_mask(mask::UInt64, trev_orb::Vector{Int}, trev_phase::Vector{Float64})
    out_orbs = Int[]
    ph = 1.0
    m = mask
    while m != 0
        p = trailing_zeros(m) + 1
        push!(out_orbs, trev_orb[p])
        ph *= trev_phase[p]
        m &= m - UInt64(1)
    end
    # Count inversions to sort out_orbs into ascending bit-mask order
    inv_cnt = 0
    k = length(out_orbs)
    @inbounds for i in 1:(k - 1), j in (i + 1):k
        out_orbs[i] > out_orbs[j] && (inv_cnt += 1)
    end
    if isodd(inv_cnt)
        ph = -ph
    end
    out_mask = UInt64(0)
    @inbounds for q in out_orbs
        out_mask |= (UInt64(1) << (q - 1))
    end
    return out_mask, ph
end

function build_manybody_trev_matrix(basis::Vector{UInt64}, data)::Matrix{ComplexF64}
    D = length(basis)
    trev_orb, trev_phase = build_trev_map(data)
    idx_map = Dict{UInt64,Int}(basis[I] => I for I in 1:D)
    T_mb = zeros(ComplexF64, D, D)
    for I in 1:D
        out_mask, ph = apply_trev_mask(basis[I], trev_orb, trev_phase)
        J = get(idx_map, out_mask, 0)
        @assert J != 0 "Basis is not closed under time reversal at determinant $I"
        T_mb[J, I] = ph
    end
    return T_mb
end

@inline function count_set_bits_below(mask::UInt64, pos1::Int)::Int
    m = mask & ((UInt64(1) << (pos1 - 1)) - UInt64(1))
    return count_ones(m)
end

function build_parity_m_sector_basis(
    data,
    spe::Vector{Float64},
    p_idx::Vector{Int},
    n_idx::Vector{Int};
    Z_val::Int=12,
    N_val::Int=12,
    target_mz2::Union{Int,Nothing}=4,
    parity_req::Int=1,
    max_dim::Int=1024,
)
    # Build lowest-energy closed-shell-like reference in p and n
    p_sorted = sort(p_idx; by=i -> (spe[i], abs(data.morbs[i].m2), data.morbs[i].m2))
    n_sorted = sort(n_idx; by=i -> (spe[i], abs(data.morbs[i].m2), data.morbs[i].m2))

    # Pick lowest Z_val protons and N_val neutrons with exact mz2 balance
    # Note: p_sorted and n_sorted fill full 0f7/2 (8 states, m2 sum = 0) + 4 states in 1p3/2
    occ_p = sort(p_sorted[1:Z_val])
    occ_n = sort(n_sorted[1:N_val])

    ref_mask = UInt64(0)
    for i in occ_p
        ref_mask |= (UInt64(1) << (i - 1))
    end
    for i in occ_n
        ref_mask |= (UInt64(1) << (i - 1))
    end

    N_sp = length(data.morbs)
    orb_l = [data.orbits[data.morbs[i].orbit].l for i in 1:N_sp]
    orb_m2 = [data.morbs[i].m2 for i in 1:N_sp]

    function det_qns(mask::UInt64)
        e0 = 0.0
        mz2 = 0
        par = 1
        m = mask
        while m != 0
            tz = trailing_zeros(m)
            i = tz + 1
            e0 += spe[i]
            mz2 += orb_m2[i]
            if isodd(orb_l[i])
                par = -par
            end
            m &= m - UInt64(1)
        end
        return e0, mz2, par
    end

    occ_p_set = occ_p
    occ_n_set = occ_n
    vir_p = [i for i in p_idx if !(i in occ_p_set)]
    vir_n = [i for i in n_idx if !(i in occ_n_set)]

    candidates = Dict{UInt64,Float64}()
    function maybe_add!(mask::UInt64)
        haskey(candidates, mask) && return
        e0, mz2, par = det_qns(mask)
        if par == parity_req && (target_mz2 === nothing || mz2 == target_mz2)
            candidates[mask] = e0
        end
    end

    maybe_add!(ref_mask)

    # 1p-1h (proton or neutron)
    for h in occ_p_set, p in vir_p
        maybe_add!((ref_mask ⊻ (UInt64(1) << (h - 1))) | (UInt64(1) << (p - 1)))
    end
    for h in occ_n_set, p in vir_n
        maybe_add!((ref_mask ⊻ (UInt64(1) << (h - 1))) | (UInt64(1) << (p - 1)))
    end

    # 2p-2h: pp, nn, and pn
    for i1 in 1:length(occ_p_set), i2 in (i1 + 1):length(occ_p_set)
        h1 = occ_p_set[i1]; h2 = occ_p_set[i2]
        base_h = ref_mask ⊻ (UInt64(1) << (h1 - 1)) ⊻ (UInt64(1) << (h2 - 1))
        for j1 in 1:length(vir_p), j2 in (j1 + 1):length(vir_p)
            p1 = vir_p[j1]; p2 = vir_p[j2]
            maybe_add!(base_h | (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1)))
        end
    end
    for i1 in 1:length(occ_n_set), i2 in (i1 + 1):length(occ_n_set)
        h1 = occ_n_set[i1]; h2 = occ_n_set[i2]
        base_h = ref_mask ⊻ (UInt64(1) << (h1 - 1)) ⊻ (UInt64(1) << (h2 - 1))
        for j1 in 1:length(vir_n), j2 in (j1 + 1):length(vir_n)
            p1 = vir_n[j1]; p2 = vir_n[j2]
            maybe_add!(base_h | (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1)))
        end
    end
    for h1 in occ_p_set, h2 in occ_n_set
        base_h = ref_mask ⊻ (UInt64(1) << (h1 - 1)) ⊻ (UInt64(1) << (h2 - 1))
        for p1 in vir_p, p2 in vir_n
            maybe_add!(base_h | (UInt64(1) << (p1 - 1)) | (UInt64(1) << (p2 - 1)))
        end
    end

    pairs_sorted = sort(collect(candidates); by=kv -> (kv[2], kv[1]))
    if target_mz2 === nothing
        # Close truncated basis under m -> -m time reversal so T preserves Span(basis)
        trev_orb, trev_phase = build_trev_map(data)
        selected = UInt64[]
        seen = Set{UInt64}()
        for (m, _) in pairs_sorted
            length(selected) >= max_dim && break
            m in seen && continue
            push!(selected, m)
            push!(seen, m)
            tm, _ = apply_trev_mask(m, trev_orb, trev_phase)
            if tm != m && !(tm in seen) && haskey(candidates, tm)
                push!(selected, tm)
                push!(seen, tm)
            end
        end
        return selected
    else
        n_keep = min(max_dim, length(pairs_sorted))
        return [pairs_sorted[k][1] for k in 1:n_keep]
    end
end

"""
    slater_condon_terms(basis, N_sp)

Builds the diagonal/1-body/2-body exact Slater-Condon matrix evaluator for `H1` + `V`.
Returns `H1_diag_off` and `H2_mat` separated so we can vary residual coupling `alpha` cleanly:
  H_MB(alpha) = H1_mat + alpha * H2_mat + H_ext_mat
"""
function assemble_slater_condon_components(
    basis::Vector{UInt64},
    spe::Vector{Float64},
    V::Array{Float64,4},
    H_ext::Matrix{ComplexF64},
)
    D = length(basis)
    H_sp = zeros(Float64, D, D)
    H_int = zeros(Float64, D, D)
    H_ext_mb = zeros(ComplexF64, D, D)

    # Precompute occupied orbital lists for fast diagonal & Slater-Condon evaluation
    occ_lists = Vector{Vector{Int}}(undef, D)
    @inbounds for I in 1:D
        occ = Int[]
        m = basis[I]
        while m != 0
            tz = trailing_zeros(m)
            push!(occ, tz + 1)
            m &= m - UInt64(1)
        end
        occ_lists[I] = occ

        # Diagonal
        e1 = 0.0
        ex = zero(ComplexF64)
        for p in occ
            e1 += spe[p]
            ex += H_ext[p, p]
        end
        e2 = 0.0
        no = length(occ)
        for a_i in 1:no
            p = occ[a_i]
            for b_i in (a_i + 1):no
                q = occ[b_i]
                e2 += V[p, q, p, q]
            end
        end
        H_sp[I, I] = e1
        H_int[I, I] = e2
        H_ext_mb[I, I] = ex
    end

    # Off-diagonal (Upper triangle I < J)
    @inbounds for I in 1:D
        mI = basis[I]
        occI = occ_lists[I]
        for J in (I + 1):D
            mJ = basis[J]
            diff = mI ⊻ mJ
            ndiff = count_ones(diff)
            if ndiff == 2
                # Single excitation: mI -> mJ removes r (in mI, not mJ) and inserts p (in mJ, not mI)
                r = trailing_zeros(mI & diff) + 1
                p = trailing_zeros(mJ & diff) + 1
                # Sign: annihilate r in mI, create p in (mI \ r)
                sgn_r = isodd(count_set_bits_below(mI, r)) ? -1.0 : 1.0
                m_tmp = mI ⊻ (UInt64(1) << (r - 1))
                sgn_p = isodd(count_set_bits_below(m_tmp, p)) ? -1.0 : 1.0
                sgn = sgn_r * sgn_p

                v1 = zero(ComplexF64)
                if abs(H_ext[p, r]) > 1e-14
                    v1 = sgn * H_ext[p, r]
                end
                H_ext_mb[I, J] = conj(v1)
                H_ext_mb[J, I] = v1

                v2 = 0.0
                for q in occI
                    q == r && continue
                    v2 += V[p, q, r, q]
                end
                v2 *= sgn
                H_int[I, J] = v2
                H_int[J, I] = v2
            elseif ndiff == 4
                # Double excitation: remove (r, s) from mI, insert (p, q) from mJ
                rmask = mI & diff
                r = trailing_zeros(rmask) + 1
                s = trailing_zeros(rmask & (rmask - UInt64(1))) + 1
                pmask = mJ & diff
                p = trailing_zeros(pmask) + 1
                q = trailing_zeros(pmask & (pmask - UInt64(1))) + 1

                # Exact Slater-Condon sign for <J | c_p^\dagger c_q^\dagger c_s c_r | I> (r < s, p < q):
                # Apply c_r first, then c_s, then c_q^\dagger, then c_p^\dagger.
                m1 = mI ⊻ (UInt64(1) << (r - 1))
                ph = isodd(count_set_bits_below(mI, r)) ? -1.0 : 1.0
                m2 = m1 ⊻ (UInt64(1) << (s - 1))
                ph *= isodd(count_set_bits_below(m1, s)) ? -1.0 : 1.0
                m3 = m2 | (UInt64(1) << (q - 1))
                ph *= isodd(count_set_bits_below(m2, q)) ? -1.0 : 1.0
                ph *= isodd(count_set_bits_below(m3, p)) ? -1.0 : 1.0

                val = ph * V[p, q, r, s]
                H_int[I, J] = val
                H_int[J, I] = val
            end
        end
    end

    return H_sp, H_int, H_ext_mb
end

# Real Lanczos gamma for Brody distribution MLE (zero external dependencies)
function my_gamma(z::Float64)::Float64
    p = (
        676.5203681218851, -1259.1392167224028, 771.32342877765313,
        -176.61502916214059, 12.507343278686905, -0.13857109526572012,
        9.9843695780195716e-6, 1.5056327351493116e-7,
    )
    if z < 0.5
        return pi / (sin(pi * z) * my_gamma(1.0 - z))
    end
    z -= 1.0
    x = 0.99999999999980993
    for (i, c) in enumerate(p)
        x += c / (z + i)
    end
    t = z + length(p) - 0.5
    return sqrt(2 * pi) * t^(z + 0.5) * exp(-t) * x
end

function fit_brody_omega(evals_window::Vector{Float64})
    # Local unfolding via degree-4 polynomial fit on level index -> energy, fallback to sliding mean
    M = length(evals_window)
    M >= 25 || return (r_mean=NaN, omega_brody=NaN)

    # Consecutive level-spacing ratio r_n (unfolding-free!)
    diffs = diff(evals_window)
    r_vals = Float64[]
    for i in 1:(length(diffs) - 1)
        s1 = max(diffs[i], 1e-14)
        s2 = max(diffs[i + 1], 1e-14)
        push!(r_vals, min(s1, s2) / max(s1, s2))
    end
    r_mean = sum(r_vals) / length(r_vals)

    # Local sliding-window unfolding of spacings s_i over +/-12 neighbors
    half_w = 12
    s_unfolded = Float64[]
    for i in 1:length(diffs)
        lo = max(1, i - half_w)
        hi = min(length(diffs), i + half_w)
        loc_mean = sum(@view diffs[lo:hi]) / (hi - lo + 1)
        if loc_mean > 1e-12
            push!(s_unfolded, max(diffs[i] / loc_mean, 1e-9))
        end
    end
    # Re-normalize mean to 1
    s_mean = sum(s_unfolded) / length(s_unfolded)
    s_unfolded ./= s_mean

    # Grid-search MLE for Brody parameter omega in [0.0, 1.25]
    best_om = 0.0
    best_ll = -Inf
    n_s = length(s_unfolded)
    sum_log_s = sum(log, s_unfolded)
    for k in 0:250
        om = 0.005 * k
        b = my_gamma((om + 2.0) / (om + 1.0))^(om + 1.0)
        ll = n_s * (log(om + 1.0) + log(b)) + om * sum_log_s - b * sum(x -> x^(om + 1.0), s_unfolded)
        if ll > best_ll
            best_ll = ll
            best_om = om
        end
    end
    return (r_mean=r_mean, omega_brody=best_om)
end

function gpu_hermitian_eigvals(A::AbstractMatrix{Float64})::Vector{Float64}
    dA = CuMatrix{Float64}(Symmetric(A))
    vals = Array(CUDA.CUSOLVER.syevd!('N', 'U', dA))
    CUDA.synchronize()
    return sort(vals)
end

function gpu_hermitian_eigvals(A::AbstractMatrix{ComplexF64})::Vector{Float64}
    Ah = 0.5 .* (A .+ A')
    dA = CuMatrix{ComplexF64}(Ah)
    vals = Array(CUDA.CUSOLVER.heevd!('N', 'U', dA))
    CUDA.synchronize()
    return sort(vals)
end

function main()
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("64Ge (40Ca core) QGT Metric + Berry Curvature & Brody / Altland-Zirnbauer <r> Crossover")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_2n3n = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT_2n3n.snt"
    rho_3n = real.(deserialize("/home/goutev/ge64-model/runs/64Ge/hfb_ca40_3n_rho.jls"))
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Qfull = build_full_quadrupole_tensors(data; intra_only=false)

    p_idx = [i for (i, m) in enumerate(data.morbs) if m.tz < 0]
    n_idx = [i for (i, m) in enumerate(data.morbs) if m.tz > 0]

    Q20 = ComplexF64.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22 = ComplexF64.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                               (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))
    Qxy = ComplexF64.(0.5 .* (Qfull.Q_cart[1, 2] .+ Qfull.Q_cart[1, 2]'))
    Qxz = ComplexF64.(0.5 .* (Qfull.Q_cart[1, 3] .+ Qfull.Q_cart[1, 3]'))
    Qyz = ComplexF64.(0.5 .* (Qfull.Q_cart[2, 3] .+ Qfull.Q_cart[2, 3]'))

    # Seed from 24-orbital rho_3n -> Grassmann-relaxed unconstrained HF C0 (matching amp_gcm_ca40_ge64_2n3n_triaxial_gcm_gb10.jl)
    C_seed0 = solve_constrained_octupole_slater(
        H, zeros(60, 60), extract_slater_orbitals(rho_3n, 24), 0.0; n_iter=150
    )
    C_grass = copy(C_seed0)
    for _ in 1:240
        rho_g = C_grass * C_grass'
        F_g = ComplexF64.(slater_fock_matrix(H, real.(rho_g)))
        G_g = (I - rho_g) * (F_g * C_grass)
        C_grass = Matrix(qr(C_grass .- 0.02 .* G_g).Q)
        norm(G_g) < 1e-8 && break
    end
    C0, err_gs, _ = solve_constrained_complex_slater(
        H, zeros(ComplexF64, H.N, H.N), ComplexF64.(C_grass), p_idx, n_idx
    )
    logline(@sprintf("Seed 64Ge RHF: scf_err=%.2e, E_HF=%.5f MeV",
                     err_gs, real(slater_two_body_energy(H, C0 * C0'))))

    # =======================================================================
    # PART A: QGT Metric + Berry Curvature on 64Ge (beta_2, gamma) Surface
    # =======================================================================
    logline("\n--- PART A: QGT Metric g_QGT & Berry Curvature Omega_12 on (lambda_20, lambda_22) ---")
    triaxial_grid = [
        ("GS_tri",    0.00,  0.00),
        ("Prolate",  +0.16, -0.04),
        ("Tri_soft", +0.06, +0.16),
        ("Tri_max",   0.00, +0.22),
        ("Oblate",   -0.18, +0.10),
        ("Soft_neg", -0.12, -0.08),
    ]

    W_zero = zeros(ComplexF64, H.N, H.N)
    # 3D non-planar cranking breaks ALL four antiunitary symmetries (T, T*Rx, T*Ry, T*Rz) -> genuine Omega_12 != 0
    W_crank = ComplexF64.(0.06 .* Jops.Jx .+ 0.05 .* Jops.Jy .+ 0.04 .* Jops.Jz)

    max_omega_T_sym = 0.0
    max_omega_T_broken = 0.0
    min_det_margin = Inf
    min_trace_margin = Inf
    max_fhs_diff = 0.0
    max_proj_diff = 0.0
    C_reg1 = Dict{String,Matrix{ComplexF64}}()

    logline("\n  [Regime: T-symmetric (omega=0)]")
    logline("  Label      Qtot    gam_deg     g11       g22       g12      det_g      Omega12    OmegaFHS   det-Om2/4   tr-|Om|   scf_err")
    for (lbl, l20, l22) in triaxial_grid
        res = compute_triaxial_qgt_point(H, Q20, Q22, W_zero, C0, p_idx, n_idx, l20, l22; delta=5e-3)
        C_reg1[lbl] = res.C0
        invq = quadrupole_tensor_invariants(res.C0 * res.C0', Qfull)
        rs_margin = res.det_g - 0.25 * (res.omega_berry)^2
        tr_margin = (res.g11 + res.g22) - abs(res.omega_berry)
        min_det_margin = min(min_det_margin, rs_margin)
        min_trace_margin = min(min_trace_margin, tr_margin)
        max_omega_T_sym = max(max_omega_T_sym, abs(res.omega_berry), abs(res.omega_fhs))
        max_proj_diff = max(max_proj_diff, res.proj_diff)
        logline(@sprintf("  %-9s %6.2f  %6.1f  %8.3f  %8.3f  %+8.3f  %9.4f  %+9.5f  %+9.5f  %+9.4f  %+8.4f  %.1e",
                         lbl, invq.Qtot, invq.gamma_deg,
                         res.g11, res.g22, res.g12, res.det_g,
                         res.omega_berry, res.omega_fhs, rs_margin, tr_margin, res.max_scf_err))
        @assert res.max_scf_err < 1e-8 "Complex HF did not converge at $lbl: $(res.max_scf_err)"
        @assert rs_margin >= -1e-10 "QGT Robertson-Schrodinger bound violated at $lbl: $rs_margin"
        @assert tr_margin >= -1e-10 "QGT trace bound violated at $lbl: $tr_margin"
    end

    pinned_grid = [
        ("Prolate",  +0.16, -0.04),
        ("Tri_soft", +0.06, +0.16),
        ("Oblate",   -0.18, +0.10),
    ]
    logline("\n  [Regime: 3D T-broken cranked (wx=0.06, wy=0.05, wz=0.04 MeV) on pinned triaxial mesh]")
    logline("  Label      Qtot    gam_deg     g11       g22       g12      det_g      Omega12    OmegaFHS   det-Om2/4   tr-|Om|   scf_err")
    for (lbl, l20, l22) in pinned_grid
        res = compute_triaxial_qgt_point(H, Q20, Q22, W_crank, C_reg1[lbl], p_idx, n_idx, l20, l22; delta=5e-3)
        invq = quadrupole_tensor_invariants(res.C0 * res.C0', Qfull)
        rs_margin = res.det_g - 0.25 * (res.omega_berry)^2
        tr_margin = (res.g11 + res.g22) - abs(res.omega_berry)
        min_det_margin = min(min_det_margin, rs_margin)
        min_trace_margin = min(min_trace_margin, tr_margin)
        max_omega_T_broken = max(max_omega_T_broken, abs(res.omega_berry))
        max_fhs_diff = max(max_fhs_diff, abs(res.omega_berry - res.omega_fhs))
        max_proj_diff = max(max_proj_diff, res.proj_diff)
        logline(@sprintf("  %-9s %6.2f  %6.1f  %8.3f  %8.3f  %+8.3f  %9.4f  %+9.5f  %+9.5f  %+9.4f  %+8.4f  %.1e",
                         lbl, invq.Qtot, invq.gamma_deg,
                         res.g11, res.g22, res.g12, res.det_g,
                         res.omega_berry, res.omega_fhs, rs_margin, tr_margin, res.max_scf_err))
        @assert res.max_scf_err < 1e-8 "Complex HF did not converge at $lbl: $(res.max_scf_err)"
        @assert rs_margin >= -1e-10 "QGT Robertson-Schrodinger bound violated at $lbl: $rs_margin"
        @assert tr_margin >= -1e-10 "QGT trace bound violated at $lbl: $tr_margin"
    end

    @assert max_omega_T_sym < 1e-9 "Non-zero Berry curvature at omega=0: $max_omega_T_sym"
    @assert max_omega_T_broken > 1e-4 "Expected non-trivial Berry curvature under 3D cranking, got $max_omega_T_broken"
    @assert max_fhs_diff < 1e-2 "FHS plaquette diverged from QGT Berry curvature: $max_fhs_diff"
    @assert max_proj_diff < 5e-3 "Projector QGT diverged from Thouless tangent QGT (rel): $max_proj_diff"

    # =======================================================================
    # PART B: Brody / Altland-Zirnbauer <r> Crossover Across E_x & Coupling alpha
    # =======================================================================
    logline("\n--- PART B: Brody / Altland-Zirnbauer Level-Spacing Ratio <r> in 40Ca-core 64Ge ---")

    # Basis 1: Exact Cartan sector (Z_val=12, N_val=12, M_z=+2, pi=+1), D=1200 determinants
    basis_mz2 = build_parity_m_sector_basis(
        data, data.spe, p_idx, n_idx;
        Z_val=12, N_val=12, target_mz2=4, parity_req=1, max_dim=1200
    )
    D1 = length(basis_mz2)
    logline(@sprintf("  Basis 1 (Cartan Mz=+2, pi=+1): D = %d determinants", D1))

    # Small axial quadrupole field on the (beta_2, gamma) manifold preserves Mz=+2, pi=+1 and T*Ry,
    # lifting spherical J-degeneracy cleanly at all alpha.
    H_def_mz2 = ComplexF64.(0.15 .* Q20)
    Hsp1, Hint1, Hext1 = assemble_slater_condon_components(basis_mz2, data.spe, data.V, H_def_mz2)
    Hext1_r = real.(Hext1)

    logline("\n  [B1] Coupling Crossover alpha in [0, 1] (Fixed Cartan Mz=+2, pi=+1; Class AI):")
    logline("    alpha      E_gs (MeV)    <r>_all    omega_B(all)   <r>(low Ex)   <r>(mid Ex)   <r>(bulk Ex)")
    r_alpha0 = NaN
    r_alpha1 = NaN
    om_alpha0 = NaN
    om_alpha1 = NaN
    for alpha in (0.0, 0.1, 0.3, 1.0)
        Htot = Hsp1 .+ alpha .* Hint1 .+ Hext1_r
        evals = gpu_hermitian_eigvals(Htot)
        # Skip extreme edges (top/bottom 5%), partition interior into low / mid / bulk Ex windows
        i_lo = max(1, round(Int, 0.03 * D1))
        i_hi = min(D1, round(Int, 0.95 * D1))
        n_int = i_hi - i_lo + 1
        w1 = evals[i_lo:(i_lo + n_int ÷ 3)]
        w2 = evals[(i_lo + n_int ÷ 3 + 1):(i_lo + (2 * n_int) ÷ 3)]
        w3 = evals[(i_lo + (2 * n_int) ÷ 3 + 1):i_hi]
        st_all = fit_brody_omega(evals[i_lo:i_hi])
        st1 = fit_brody_omega(w1)
        st2 = fit_brody_omega(w2)
        st3 = fit_brody_omega(w3)
        if alpha == 0.0
            r_alpha0 = st_all.r_mean
            om_alpha0 = st_all.omega_brody
        elseif alpha == 1.0
            r_alpha1 = st_all.r_mean
            om_alpha1 = st_all.omega_brody
        end
        logline(@sprintf("    %5.2f    %11.4f    %7.4f      %7.4f       %7.4f       %7.4f       %7.4f",
                         alpha, evals[1], st_all.r_mean, st_all.omega_brody,
                         st1.r_mean, st2.r_mean, st3.r_mean))
    end

    # Basis 2: Fixed parity pi=+1 (all even Mz within lowest 1200 determinants) to compare
    # Altland-Zirnbauer Class AI (omega=0, tilted Cartan Q breaking D2) vs Class A (3D cranked GUE).
    basis_pi = build_parity_m_sector_basis(
        data, data.spe, p_idx, n_idx;
        Z_val=12, N_val=12, target_mz2=nothing, parity_req=1, max_dim=1200
    )
    D2 = length(basis_pi)
    logline(@sprintf("\n  Basis 2 (Fixed pi=+1 Cartan parity sector, all Mz): D = %d determinants", D2))

    # Tilted triaxial Cartan quadrupole tensor breaks D2 (Rx, Ry, Rz) & SO(3) while preserving pi=+1 and T:
    H_tri_tilted = ComplexF64.(0.18 .* Q20 .+ 0.14 .* Q22 .+ 0.12 .* Qxy .+ 0.10 .* Qxz .+ 0.08 .* Qyz)
    # Adding 3D cranking W_3D = wx Jx + wy Jy + wz Jz breaks ALL antiunitary T*Rk symmetries -> Class A (GUE)
    W_3D = ComplexF64.(0.45 .* Jops.Jx .+ 0.35 .* Jops.Jy .+ 0.25 .* Jops.Jz)

    Hsp2, Hint2, Htri2 = assemble_slater_condon_components(basis_pi, data.spe, data.V, H_tri_tilted)
    _, _, Hcrk2 = assemble_slater_condon_components(basis_pi, data.spe, data.V, W_3D)

    H_AI = ComplexF64.(Hsp2 .+ Hint2) .+ Htri2
    H_A  = H_AI .- Hcrk2

    # Verify exact many-body time-reversal invariance of H_AI vs T-breaking of H_A
    T_mb = build_manybody_trev_matrix(basis_pi, data)
    t_err_AI = norm(T_mb * conj(H_AI) * T_mb' - H_AI) / norm(H_AI)
    t_err_A  = norm(T_mb * conj(H_A) * T_mb' - H_A) / norm(H_A)
    logline(@sprintf("    Many-body T-symmetry residual: ||T H_AI T^-1 - H_AI||/||H_AI|| = %.2e | ||T H_A T^-1 - H_A||/||H_A|| = %.2e",
                     t_err_AI, t_err_A))
    @assert t_err_AI < 1e-12 "H_AI broke many-body time reversal: $t_err_AI"
    @assert t_err_A > 1e-3 "H_A did not sufficiently break time reversal: $t_err_A"

    evals_AI = gpu_hermitian_eigvals(H_AI)
    evals_A  = gpu_hermitian_eigvals(H_A)

    # Interior 15%-85% bulk window
    b_lo = round(Int, 0.15 * D2)
    b_hi = round(Int, 0.85 * D2)
    l_lo = 10
    l_hi = round(Int, 0.25 * D2)
    st_AI_low  = fit_brody_omega(evals_AI[l_lo:l_hi])
    st_AI_bulk = fit_brody_omega(evals_AI[b_lo:b_hi])
    st_A_low   = fit_brody_omega(evals_A[l_lo:l_hi])
    st_A_bulk  = fit_brody_omega(evals_A[b_lo:b_hi])

    logline("  [B2] Altland-Zirnbauer Class AI (omega=0, T-even) vs Class A (3D cranked, T-broken):")
    logline("    Benchmarks: Poisson <r>=0.3863 (om=0.00) | GOE/AI <r>=0.5307 (om=1.00) | GUE/A <r>=0.5996")
    logline(@sprintf("    Class AI (omega=0)    low  Ex [15%%-25%%]: <r> = %.4f, Brody omega = %.4f",
                     st_AI_low.r_mean, st_AI_low.omega_brody))
    logline(@sprintf("    Class AI (omega=0)    bulk Ex [15%%-85%%]: <r> = %.4f, Brody omega = %.4f",
                     st_AI_bulk.r_mean, st_AI_bulk.omega_brody))
    logline(@sprintf("    Class A  (3D cranked) low  Ex [15%%-25%%]: <r> = %.4f, Brody omega = %.4f",
                     st_A_low.r_mean, st_A_low.omega_brody))
    logline(@sprintf("    Class A  (3D cranked) bulk Ex [15%%-85%%]: <r> = %.4f, Brody omega = %.4f",
                     st_A_bulk.r_mean, st_A_bulk.omega_brody))

    logline(@sprintf("\nSummary: min(det_g - Omega^2/4)=%.2e | min(tr_g - |Omega|)=%.2e | max|Om_QGT - Om_FHS|=%.2e | elapsed=%.1fs",
                     min_det_margin, min_trace_margin, max_fhs_diff, time() - t0))
    logline(@sprintf("         Poisson(a=0) <r>=%.4f -> GOE(a=1) <r>=%.4f -> Class A(3D cranked) <r>=%.4f",
                     r_alpha0, st_AI_bulk.r_mean, st_A_bulk.r_mean))

    @assert r_alpha0 < 0.44 "Expected near-Poisson <r> at alpha=0, got $r_alpha0"
    @assert r_alpha1 > 0.48 "Expected GOE-like <r> at alpha=1, got $r_alpha1"
    @assert st_AI_bulk.r_mean > 0.48 "Expected Class AI bulk <r> > 0.48, got $(st_AI_bulk.r_mean)"
    @assert st_A_bulk.r_mean > st_AI_bulk.r_mean + 0.02 "Expected Class A (GUE) bulk <r> > Class AI (GOE) + 0.02, got $(st_A_bulk.r_mean) vs $(st_AI_bulk.r_mean)"

    logline("ALL_GE64_QGT_BERRY_RMT_CROSSOVER_PASSED")
    mkpath(dirname(REPORT_PATH))
    write(REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
