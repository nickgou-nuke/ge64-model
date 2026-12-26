# SPDX-License-Identifier: Apache-2.0
module CayleyIMSRG2

using LinearAlgebra
using Random
using SparseArrays

# Resolve Ozaki2 from parent NuclearV2 (or Main), with standalone fallback if ShellModel
# is included directly outside NuclearV2.
const _OZAKI2_MOD = let pm = parentmodule(@__MODULE__)
    ppm = parentmodule(pm)
    if isdefined(ppm, :Ozaki2)
        getfield(ppm, :Ozaki2)
    elseif isdefined(Main, :Ozaki2)
        getfield(Main, :Ozaki2)
    else
        include(joinpath(@__DIR__, "..", "Ozaki2", "Ozaki2.jl"))
        Ozaki2
    end
end

const _DEFAULT_BACKEND = _OZAKI2_MOD.AutoBackend(; num_moduli=16, min_dim=64)

export HFReference,
       NormalOrderedHamiltonian,
       CayleyIMSRG2Result,
       solve_hf_reference,
       normal_order_snt,
       un_normal_order,
       normal_order_bare,
       compute_hod_norm,
       white_arctan_generator,
       wegner_generator,
       no2b_commutator,
       ns_inverse_ozaki2,
       cayley_rotor_ozaki2,
       ozaki2_complex_mul,
       ns_inverse_ozaki2_complex,
       cayley_rotor_complex_ozaki2,
       apply_1b_cayley,
       apply_2b_pphh_cayley,
       cayley_imsrg2_flow,
       exact_diagonalize_snt

# ==============================================================================
# Data Structures
# ==============================================================================

struct HFReference
    C_hf::Matrix{Float64}
    occ_idx::Vector{Int}
    virt_idx::Vector{Int}
    E_hf::Float64
    f_diag::Vector{Float64}
    hf_od_norm::Float64
    p_gap::Float64
    n_gap::Float64
    converged::Bool
end

struct NormalOrderedHamiltonian
    E0::Float64
    f::Matrix{Float64}
    Gamma::Array{Float64, 4}
    occ_idx::Vector{Int}
    virt_idx::Vector{Int}
    tz::Vector{Int}
    m2::Vector{Int}
end

struct CayleyIMSRG2Result
    E0::Float64
    E0_init::Float64
    E_corr::Float64
    f::Matrix{Float64}
    Gamma::Array{Float64, 4}
    U1_tot::Matrix{Float64}
    hod_init::Float64
    hod_final::Float64
    rel_decouple::Float64
    max_unit_err_1b::Float64
    max_krein_err_2b::Float64
    max_herm_err_1b::Float64
    max_herm_err_2b::Float64
    max_asym_err_2b::Float64
    steps_taken::Int
    s_final::Float64
    converged::Bool
    history::Vector{NamedTuple{(:step, :s, :E0, :hod_rel), Tuple{Int, Float64, Float64, Float64}}}
end

# ==============================================================================
# Ozaki-II CRT & Newton-Schulz Cayley Rotor Helpers
# ==============================================================================

function _ozaki_mul!(C::Matrix{Float64}, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64};
                     use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)
    if use_ozaki2 && min(size(A, 1), size(A, 2), size(B, 2)) >= 1
        _OZAKI2_MOD.crt_dgemm!(backend, C, Matrix{Float64}(A), Matrix{Float64}(B))
    else
        mul!(C, A, B)
    end
    return C
end

function _ozaki_mul(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64};
                    use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)::Matrix{Float64}
    C = Matrix{Float64}(undef, size(A, 1), size(B, 2))
    return _ozaki_mul!(C, A, B; use_ozaki2=use_ozaki2, backend=backend)
end

"""
    ns_inverse_ozaki2(A; tol=1e-13, maxiter=40, use_ozaki2=true, backend=_DEFAULT_BACKEND)

Matrix inverse via Newton-Schulz iteration accelerated by `Ozaki2.crt_dgemm!`.
"""
function ns_inverse_ozaki2(A::AbstractMatrix{Float64};
                           tol::Float64=1e-13, maxiter::Int=40,
                           use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)::Matrix{Float64}
    m, n = size(A)
    @assert m == n "ns_inverse_ozaki2 requires a square matrix, got $(size(A))"
    n == 0 && return zeros(Float64, 0, 0)
    A_m = Matrix{Float64}(A)
    I_n = Matrix{Float64}(I, n, n)
    if norm(I_n .- A_m) < 0.7
        X = copy(I_n)
    else
        AtA = transpose(A_m) * A_m
        v = fill(1.0 / sqrt(Float64(n)), n)
        sigma2 = 0.0
        for _ in 1:12
            w = AtA * v
            nw = norm(w)
            nw == 0.0 && break
            sigma2 = nw
            v = w ./ nw
        end
        is_i_plus_skew = norm((A_m .+ transpose(A_m)) .- 2.0 .* I_n) < 1e-10
        alpha = if sigma2 > 0.0
            is_i_plus_skew ? (2.0 / (1.05 * sigma2 + 1.0)) : (1.0 / (1.05 * sigma2 + 1e-12))
        else
            1.0 / max(1e-30, opnorm(A_m, 1) * opnorm(A_m, Inf))
        end
        X = alpha .* Matrix{Float64}(transpose(A_m))
    end
    AX = Matrix{Float64}(undef, n, n)
    X_next = Matrix{Float64}(undef, n, n)
    for _ in 1:maxiter
        _ozaki_mul!(AX, A_m, X; use_ozaki2=use_ozaki2, backend=backend)
        R_res = I_n .- AX
        done = norm(R_res) <= tol
        _ozaki_mul!(X_next, X, I_n .+ R_res; use_ozaki2=use_ozaki2, backend=backend)
        X .= X_next
        done && break
    end
    return X
end

"""
    cayley_rotor_ozaki2(Omega; use_ozaki2=true, backend=_DEFAULT_BACKEND, ns_tol=1e-13)

Computes the BCH-free Cayley transform `U = (I - Omega) * (I + Omega)^{-1}` using
`ns_inverse_ozaki2` and `Ozaki2.crt_dgemm!`.
"""
function cayley_rotor_ozaki2(Omega::AbstractMatrix{Float64};
                             use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND,
                             ns_tol::Float64=1e-13)::Matrix{Float64}
    n = size(Omega, 1)
    @assert size(Omega, 2) == n
    n == 0 && return zeros(Float64, 0, 0)
    I_n = Matrix{Float64}(I, n, n)
    if use_ozaki2
        W = ns_inverse_ozaki2(I_n .+ Omega; tol=ns_tol, use_ozaki2=true, backend=backend)
        return _ozaki_mul(I_n .- Omega, W; use_ozaki2=true, backend=backend)
    else
        return (I_n .- Omega) / (I_n .+ Omega)
    end
end

function ozaki2_complex_mul(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64};
                            use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)::Matrix{ComplexF64}
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2
    if !use_ozaki2
        return Matrix{ComplexF64}(A) * Matrix{ComplexF64}(B)
    end
    Ar = _OZAKI2_MOD.doubled_real_embed(A)
    Br = _OZAKI2_MOD.doubled_real_embed(B)
    Cr = _ozaki_mul(Ar, Br; use_ozaki2=true, backend=backend)
    return _OZAKI2_MOD.doubled_real_extract(Cr)
end

function ns_inverse_ozaki2_complex(A::AbstractMatrix{ComplexF64};
                                   tol::Float64=1e-13, maxiter::Int=40,
                                   use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)::Matrix{ComplexF64}
    Ar = _OZAKI2_MOD.doubled_real_embed(A)
    Wr = ns_inverse_ozaki2(Ar; tol=tol, maxiter=maxiter, use_ozaki2=use_ozaki2, backend=backend)
    return _OZAKI2_MOD.doubled_real_extract(Wr)
end

function cayley_rotor_complex_ozaki2(Omega::AbstractMatrix{ComplexF64};
                                     use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND,
                                     ns_tol::Float64=1e-13)::Matrix{ComplexF64}
    n = size(Omega, 1)
    @assert size(Omega, 2) == n
    I_n = Matrix{ComplexF64}(I, n, n)
    if use_ozaki2
        W = ns_inverse_ozaki2_complex(I_n .+ Omega; tol=ns_tol, use_ozaki2=true, backend=backend)
        return ozaki2_complex_mul(I_n .- Omega, W; use_ozaki2=true, backend=backend)
    else
        return (I_n .- Omega) / (I_n .+ Omega)
    end
end

# ==============================================================================
# Hartree-Fock Canonicalization & Normal Ordering
# ==============================================================================

"""
    solve_hf_reference(snt_data; n_p, n_n, occ_seed=nothing, break_symmetry=true,
                       seed=42, maxiter=250, tol=1e-12) -> HFReference

Solves self-consistent Hartree-Fock in the proton and neutron sectors for `(n_p, n_n)`
valence nucleons on `snt_data`, optionally breaking spherical degeneracy via axial
`(l, m2)`-conserving orbital mixing to lift open-shell Fermi-level degeneracies.
Returns a canonical `HFReference` where `f_pp` and `f_nn` are diagonalized.
"""
function solve_hf_reference(snt_data; n_p::Int, n_n::Int,
                            occ_seed::Union{Nothing, Vector{Int}}=nothing,
                            break_symmetry::Bool=true,
                            axial_only::Bool=false,
                            seed::Int=42, maxiter::Int=250, tol::Float64=1e-12)::HFReference
    N = length(snt_data.morbs)
    spe = snt_data.spe
    V = snt_data.V
    V_hf_mat = sparse(reshape(permutedims(V, (1, 3, 4, 2)), N * N, N * N))

    idx_p = [m.idx for m in snt_data.morbs if m.tz < 0]
    idx_n = [m.idx for m in snt_data.morbs if m.tz > 0]
    @assert 0 <= n_p <= length(idx_p) "Invalid n_p=$n_p for $(length(idx_p)) proton orbitals"
    @assert 0 <= n_n <= length(idx_n) "Invalid n_n=$n_n for $(length(idx_n)) neutron orbitals"

    P = zeros(Float64, N, N)
    if occ_seed !== nothing
        for i in occ_seed
            P[i, i] = 1.0
        end
    else
        perm_p = sortperm(spe[idx_p])
        perm_n = sortperm(spe[idx_n])
        for k in 1:n_p
            P[idx_p[perm_p[k]], idx_p[perm_p[k]]] = 1.0
        end
        for k in 1:n_n
            P[idx_n[perm_n[k]], idx_n[perm_n[k]]] = 1.0
        end
    end

    if break_symmetry
        rng = MersenneTwister(seed)
        K_seed = zeros(Float64, N, N)
        for sub_idx in (idx_p, idx_n)
            for p in sub_idx, q in sub_idx
                if p < q && snt_data.morbs[p].m2 == snt_data.morbs[q].m2 &&
                   snt_data.orbits[snt_data.morbs[p].orbit].l == snt_data.orbits[snt_data.morbs[q].orbit].l
                    val = 0.45 * randn(rng)
                    K_seed[p, q] = val
                    K_seed[q, p] = -val
                end
            end
        end
        U_seed = exp(K_seed)
        P = U_seed * P * transpose(U_seed)
        P = 0.5 .* (P .+ transpose(P))
    end

    C_hf = Matrix{Float64}(I, N, N)
    occ_cols = vcat(n_p > 0 ? idx_p[1:n_p] : Int[], n_n > 0 ? idx_n[1:n_n] : Int[])
    virt_cols = setdiff(collect(1:N), occ_cols)
    E_hf = 0.0
    f_diag = copy(spe)
    hf_od_norm = Inf
    converged = false

    m2_all = [m.m2 for m in snt_data.morbs]
    function _diag_sector(f_mat::Matrix{Float64}, sub_idx::Vector{Int})
        ns = length(sub_idx)
        if axial_only
            C_sub = zeros(Float64, ns, ns)
            evals_sub = zeros(Float64, ns)
            for mv in sort(unique(m2_all[sub_idx]))
                loc = [l for (l, g) in enumerate(sub_idx) if m2_all[g] == mv]
                F = eigen(Symmetric(f_mat[sub_idx[loc], sub_idx[loc]]))
                C_sub[loc, loc] .= F.vectors
                evals_sub[loc] .= F.values
            end
            perm = sortperm(evals_sub)
            return C_sub[:, perm], evals_sub[perm]
        else
            F = eigen(Symmetric(f_mat[sub_idx, sub_idx]))
            return F.vectors, F.values
        end
    end

    for _ in 1:maxiter
        Gamma = reshape(V_hf_mat * collect(vec(transpose(P))), N, N)
        Gamma = 0.5 .* (Gamma .+ transpose(Gamma))
        f_cur = 0.5 .* (diagm(spe) .+ Gamma .+ transpose(diagm(spe) .+ Gamma))
        E_hf = dot(spe, diag(P)) + 0.5 * dot(P, Gamma)

        C_new = zeros(Float64, N, N)
        if !isempty(idx_p)
            Vp, _ = _diag_sector(f_cur, idx_p)
            C_new[idx_p, idx_p] .= Vp
        end
        if !isempty(idx_n)
            Vn, _ = _diag_sector(f_cur, idx_n)
            C_new[idx_n, idx_n] .= Vn
        end

        P_new = isempty(occ_cols) ? zeros(Float64, N, N) : (C_new[:, occ_cols] * transpose(C_new[:, occ_cols]))
        P_new = 0.5 .* (P_new .+ transpose(P_new))

        if norm(P_new .- P) < tol
            C_hf = C_new
            P = P_new
            Gamma_fin = reshape(V_hf_mat * collect(vec(transpose(P))), N, N)
            Gamma_fin = 0.5 .* (Gamma_fin .+ transpose(Gamma_fin))
            f_fin = 0.5 .* (diagm(spe) .+ Gamma_fin .+ transpose(diagm(spe) .+ Gamma_fin))
            E_hf = dot(spe, diag(P)) + 0.5 * dot(P, Gamma_fin)
            f_canon = transpose(C_hf) * f_fin * C_hf
            f_diag = diag(f_canon)
            hf_od_norm = norm(f_canon .- Diagonal(f_diag))
            converged = true
            break
        end
        P = 0.5 .* P .+ 0.5 .* P_new
    end

    if !converged
        Gamma_fin = reshape(V_hf_mat * collect(vec(transpose(P))), N, N)
        Gamma_fin = 0.5 .* (Gamma_fin .+ transpose(Gamma_fin))
        f_fin = 0.5 .* (diagm(spe) .+ Gamma_fin .+ transpose(diagm(spe) .+ Gamma_fin))
        C_new = zeros(Float64, N, N)
        if !isempty(idx_p)
            Vp, _ = _diag_sector(f_fin, idx_p)
            C_new[idx_p, idx_p] .= Vp
        end
        if !isempty(idx_n)
            Vn, _ = _diag_sector(f_fin, idx_n)
            C_new[idx_n, idx_n] .= Vn
        end
        C_hf = C_new
        f_canon = transpose(C_hf) * f_fin * C_hf
        f_diag = diag(f_canon)
        hf_od_norm = norm(f_canon .- Diagonal(f_diag))
    end

    p_gap = (0 < n_p < length(idx_p)) ? (f_diag[idx_p[n_p + 1]] - f_diag[idx_p[n_p]]) : Inf
    n_gap = (0 < n_n < length(idx_n)) ? (f_diag[idx_n[n_n + 1]] - f_diag[idx_n[n_n]]) : Inf

    return HFReference(C_hf, occ_cols, virt_cols, E_hf, f_diag, hf_od_norm, p_gap, n_gap, converged)
end

function _rotate_1b_2b(C::AbstractMatrix{Float64}, t::AbstractMatrix{Float64},
                       V::Array{Float64, 4})
    N = size(t, 1)
    Ct = Matrix{Float64}(transpose(C))
    t_rot = Ct * t * Matrix{Float64}(C)
    t_rot = 0.5 .* (t_rot .+ transpose(t_rot))

    T1 = reshape(Ct * reshape(V, N, N^3), N, N, N, N)
    T2 = permutedims(reshape(Ct * reshape(permutedims(T1, (2, 1, 3, 4)), N, N^3), N, N, N, N), (2, 1, 3, 4))
    T3 = permutedims(reshape(Ct * reshape(permutedims(T2, (3, 1, 2, 4)), N, N^3), N, N, N, N), (2, 3, 1, 4))
    V_rot = permutedims(reshape(Ct * reshape(permutedims(T3, (4, 1, 2, 3)), N, N^3), N, N, N, N), (2, 3, 4, 1))
    V_rot = 0.5 .* (V_rot .+ permutedims(V_rot, (3, 4, 1, 2)))
    return t_rot, V_rot
end

"""
    normal_order_bare(E_vac, t, V, occ_idx; tz=Int[], m2=Int[]) -> NormalOrderedHamiltonian

Normal-orders bare `(E_vac, t, V)` relative to the Slater determinant `occ_idx`.
"""
function normal_order_bare(E_vac::Float64, t::AbstractMatrix{Float64}, V::Array{Float64, 4},
                           occ_idx::Vector{Int};
                           tz::Vector{Int}=Int[], m2::Vector{Int}=Int[])::NormalOrderedHamiltonian
    N = size(t, 1)
    occ_sorted = sort(occ_idx)
    virt_sorted = setdiff(collect(1:N), occ_sorted)

    E0 = E_vac
    @inbounds for i in occ_sorted
        E0 += t[i, i]
        for j in occ_sorted
            E0 += 0.5 * V[i, j, i, j]
        end
    end

    f = Matrix{Float64}(t)
    @inbounds for q in 1:N, p in 1:N
        acc = 0.0
        for i in occ_sorted
            acc += V[p, i, q, i]
        end
        f[p, q] += acc
    end
    f = 0.5 .* (f .+ transpose(f))
    Gamma = 0.5 .* (V .+ permutedims(V, (3, 4, 1, 2)))
    tz_vec = isempty(tz) ? zeros(Int, N) : copy(tz)
    m2_vec = isempty(m2) ? zeros(Int, N) : copy(m2)
    return NormalOrderedHamiltonian(E0, f, Gamma, occ_sorted, virt_sorted, tz_vec, m2_vec)
end

function un_normal_order(E0::Float64, f::AbstractMatrix{Float64}, G::Array{Float64, 4},
                         occ_idx::Vector{Int})
    N = size(f, 1)
    t = Matrix{Float64}(f)
    @inbounds for q in 1:N, p in 1:N
        acc = 0.0
        for i in occ_idx
            acc += G[p, i, q, i]
        end
        t[p, q] -= acc
    end
    t = 0.5 .* (t .+ transpose(t))
    E_vac = E0
    @inbounds for i in occ_idx
        E_vac -= t[i, i]
        for j in occ_idx
            E_vac -= 0.5 * G[i, j, i, j]
        end
    end
    return E_vac, t, G
end

"""
    normal_order_snt(snt_data, occ_idx; C_hf=nothing) -> NormalOrderedHamiltonian
    normal_order_snt(snt_data, hf::HFReference) -> NormalOrderedHamiltonian

Transforms `(spe, V)` from `snt_data` into the `C_hf` canonical basis (if given) and
normal-orders relative to `occ_idx`.
"""
function normal_order_snt(snt_data, occ_idx::Vector{Int};
                          C_hf::Union{Nothing, AbstractMatrix{Float64}}=nothing)::NormalOrderedHamiltonian
    N = length(snt_data.morbs)
    tz = [m.tz for m in snt_data.morbs]
    m2 = [m.m2 for m in snt_data.morbs]
    if C_hf === nothing
        t0 = Matrix{Float64}(Diagonal(snt_data.spe))
        return normal_order_bare(0.0, t0, snt_data.V, occ_idx; tz=tz, m2=m2)
    else
        t_rot, V_rot = _rotate_1b_2b(C_hf, Matrix{Float64}(Diagonal(snt_data.spe)), snt_data.V)
        # Canonical basis tz/m2 inferred from dominant weight in C_hf
        tz_rot = [tz[argmax(abs.(view(C_hf, :, a)))] for a in 1:N]
        m2_rot = [m2[argmax(abs.(view(C_hf, :, a)))] for a in 1:N]
        return normal_order_bare(0.0, t_rot, V_rot, occ_idx; tz=tz_rot, m2=m2_rot)
    end
end

function normal_order_snt(snt_data, hf::HFReference)::NormalOrderedHamiltonian
    return normal_order_snt(snt_data, hf.occ_idx; C_hf=hf.C_hf)
end

# ==============================================================================
# Off-Diagonal Norm & Generators (White-Arctan & Wegner)
# ==============================================================================

"""
    compute_hod_norm(f, Gamma, occ_idx, virt_idx) -> Float64

Frobenius norm of the decoupling off-diagonal part `H_od = (f_ph+hp, Gamma_pphh+hhpp)`.
"""
function compute_hod_norm(f::AbstractMatrix{Float64}, G::Array{Float64, 4},
                          occ_idx::Vector{Int}, virt_idx::Vector{Int})::Float64
    s1 = 2.0 * sum(abs2, @view f[virt_idx, occ_idx])
    s2 = 0.0
    nv = length(virt_idx); no = length(occ_idx)
    @inbounds for ia in 1:nv, ib in (ia + 1):nv
        a = virt_idx[ia]; b = virt_idx[ib]
        for ii in 1:no, ij in (ii + 1):no
            i = occ_idx[ii]; j = occ_idx[ij]
            s2 += 2.0 * abs2(G[a, b, i, j])
        end
    end
    return sqrt(s1 + s2)
end

"""
    white_arctan_generator(f, Gamma, occ_idx, virt_idx; delta_reg=1e-8, delta_zero=1e-12)

Computes the anti-Hermitian 1-body (`ph`) and 2-body (`2p2h`) White-arctan generators
`(eta1, eta2)` with smooth Epstein-Nesbet denominator regularization and exact `Δ -> 0`
`sign(v) * pi/4` limit.
"""
function white_arctan_generator(f::AbstractMatrix{Float64}, G::Array{Float64, 4},
                                occ_idx::Vector{Int}, virt_idx::Vector{Int};
                                delta_reg::Float64=1e-8, delta_zero::Float64=1e-12)
    N = size(f, 1)
    eta1 = zeros(Float64, N, N)
    eta2 = zeros(Float64, N, N, N, N)

    @inbounds for a in virt_idx, i in occ_idx
        v = f[a, i]
        abs(v) < 1e-15 && continue
        d = f[a, a] - f[i, i] - G[a, i, a, i]
        th = if abs(d) < delta_zero
            sign(v) * (pi / 4.0)
        else
            dr = abs(d) < delta_reg ? (d < 0.0 ? -delta_reg : delta_reg) : d
            0.5 * atan(2.0 * v / dr)
        end
        eta1[a, i] = th
        eta1[i, a] = -th
    end

    nv = length(virt_idx); no = length(occ_idx)
    @inbounds for ia in 1:nv, ib in (ia + 1):nv
        a = virt_idx[ia]; b = virt_idx[ib]
        faa = f[a, a]; fbb = f[b, b]; Gabab = G[a, b, a, b]
        for ii in 1:no, ij in (ii + 1):no
            i = occ_idx[ii]; j = occ_idx[ij]
            v = G[a, b, i, j]
            abs(v) < 1e-15 && continue
            d = faa + fbb - f[i, i] - f[j, j] + Gabab + G[i, j, i, j] -
                G[a, i, a, i] - G[a, j, a, j] - G[b, i, b, i] - G[b, j, b, j]
            th = if abs(d) < delta_zero
                sign(v) * (pi / 4.0)
            else
                dr = abs(d) < delta_reg ? (d < 0.0 ? -delta_reg : delta_reg) : d
                0.5 * atan(2.0 * v / dr)
            end
            eta2[a, b, i, j] = th;  eta2[b, a, i, j] = -th
            eta2[a, b, j, i] = -th; eta2[b, a, j, i] = th
            eta2[i, j, a, b] = -th; eta2[j, i, a, b] = th
            eta2[i, j, b, a] = th;  eta2[j, i, b, a] = -th
        end
    end
    return eta1, eta2
end

"""
    wegner_generator(f, Gamma, occ_idx, virt_idx)

Computes the anti-Hermitian Wegner generator `eta_W = P_od([H_d, H_od]_NO2B)` projected
onto the `1p1h` (`eta1`) and `2p2h` (`eta2`) off-diagonal decoupling sectors.
"""
function wegner_generator(f::AbstractMatrix{Float64}, G::Array{Float64, 4},
                          occ_idx::Vector{Int}, virt_idx::Vector{Int})
    N = size(f, 1)
    f_od = zeros(Float64, N, N)
    f_od[virt_idx, occ_idx] .= @view f[virt_idx, occ_idx]
    f_od[occ_idx, virt_idx] .= @view f[occ_idx, virt_idx]
    f_d = f .- f_od

    G_od = zeros(Float64, N, N, N, N)
    @inbounds for a in virt_idx, b in virt_idx, i in occ_idx, j in occ_idx
        v = G[a, b, i, j]
        G_od[a, b, i, j] = v
        G_od[i, j, a, b] = v
    end
    G_d = G .- G_od

    eta1 = zeros(Float64, N, N)
    C1_ff = f_d * f_od - f_od * f_d
    hh_pairs = [(occ_idx[ii], occ_idx[ij]) for ii in 1:length(occ_idx) for ij in (ii + 1):length(occ_idx)]
    pp_pairs = [(virt_idx[ia], virt_idx[ib]) for ia in 1:length(virt_idx) for ib in (ia + 1):length(virt_idx)]
    nv = length(virt_idx); no = length(occ_idx)

    @inbounds for a in virt_idx, i in occ_idx
        v = C1_ff[a, i]
        for b in virt_idx, j in occ_idx
            v += f_od[b, j] * G_d[j, a, b, i]
        end
        for t in occ_idx, (c, d) in pp_pairs
            v += G_d[a, t, c, d] * G_od[c, d, i, t]
        end
        for t in virt_idx, (k, l) in hh_pairs
            v -= G_od[a, t, k, l] * G_d[k, l, i, t]
        end
        eta1[a, i] = v
        eta1[i, a] = -v
    end

    # Vectorized 2-body contractions for eta2[pp, hh]
    eta2 = zeros(Float64, N, N, N, N)
    npp = length(pp_pairs); nhh = length(hh_pairs)
    (npp == 0 || nhh == 0) && return eta1, eta2

    # [f_d, G_od]_{abij} - [f_od, G_d]_{abij}
    T_fd = reshape(f_d * reshape(G_od, N, N^3), N, N, N, N)
    T_fo = reshape(f_od * reshape(G_d, N, N^3), N, N, N, N)

    # pp and hh matrix contractions
    Gd_pp = Matrix{Float64}(undef, npp, npp)
    God_pphh = Matrix{Float64}(undef, npp, nhh)
    Gd_hh = Matrix{Float64}(undef, nhh, nhh)
    @inbounds for (j, (c, d)) in enumerate(pp_pairs), (i, (a, b)) in enumerate(pp_pairs)
        Gd_pp[i, j] = G_d[a, b, c, d]
    end
    @inbounds for (j, (k, l)) in enumerate(hh_pairs), (i, (a, b)) in enumerate(pp_pairs)
        God_pphh[i, j] = G_od[a, b, k, l]
    end
    @inbounds for (j, (k, l)) in enumerate(hh_pairs), (i, (m, n)) in enumerate(hh_pairs)
        Gd_hh[i, j] = G_d[m, n, k, l]
    end
    M_pphh = Gd_pp * God_pphh + God_pphh * Gd_hh

    # ph channel: (1-P_ab)(1-P_ij) sum_{k in occ, c in virt} G_d[a,k,i,c] * G_od[c,b,k,j]
    hp_list = [(k, c) for k in occ_idx for c in virt_idx]
    nhp = length(hp_list)
    Gd_ph = Matrix{Float64}(undef, nv * no, nhp)
    God_ph = Matrix{Float64}(undef, nhp, nv * no)
    @inbounds for (col, (k, c)) in enumerate(hp_list)
        row = 0
        for i in occ_idx, a in virt_idx
            row += 1
            Gd_ph[row, col] = G_d[a, k, i, c]
        end
    end
    @inbounds for (row, (k, c)) in enumerate(hp_list)
        col = 0
        for j in occ_idx, b in virt_idx
            col += 1
            God_ph[row, col] = G_od[c, b, k, j]
        end
    end
    X_ph = reshape(Gd_ph * God_ph, nv, no, nv, no)

    @inbounds for ia in 1:nv, ib in (ia + 1):nv
        a = virt_idx[ia]; b = virt_idx[ib]
        ipp = (ia - 1) * nv - ((ia * (ia - 1)) ÷ 2) + (ib - ia)
        for ii in 1:no, ij in (ii + 1):no
            i = occ_idx[ii]; j = occ_idx[ij]
            ihh = (ii - 1) * no - ((ii * (ii - 1)) ÷ 2) + (ij - ii)
            v = T_fd[a, b, i, j] - T_fd[b, a, i, j] - T_fd[a, b, j, i] + T_fd[b, a, j, i]
            # Wait: check sign of [f_d, G_od] on ket:
            # sum_t (-G_od[a,b,t,j]*f_d[t,i] - G_od[a,b,i,t]*f_d[t,j])
            # Since f_d is symmetric and G_od[a,b,t,j] = G_od[t,j,a,b],
            # sum_t f_d[i,t]*G_od[t,j,a,b] = T_fd[i,j,a,b]! So -T_fd[i,j,a,b] + T_fd[j,i,a,b]!
            # Let us check! Earlier: -T1 had +T1[r,s,p,q], here f_d is SYMMETRIC (unlike eta1^T = -eta1),
            # so -G_od[a,b,t,j]*f_d[t,i] = -T_fd[i,j,a,b] and -G_od[a,b,i,t]*f_d[t,j] = +T_fd[j,i,a,b]!
            # Wait: T_fd[a,b,i,j] has f_d on a -> sum_c f_d[a,c]*G_od[c,b,i,j].
            # Wait: -T_fd[b,a,i,j] = -sum_c f_d[b,c]*G_od[c,a,i,j] = +sum_c f_d[b,c]*G_od[a,c,i,j] (exact!).
            # What about T_fd[a,b,j,i]?! T_fd[a,b,j,i] has f_d on a, NOT on i/j!!
            # GOOD CATCH! Re-read carefully:
            # T_fd[p,q,r,s] = sum_t f_d[p,t]*G_od[t,q,r,s]!
            # So to act with f_d on i, we need T_fd[i, j, a, b]!
            v = (T_fd[a, b, i, j] - T_fd[b, a, i, j] - T_fd[i, j, a, b] + T_fd[j, i, a, b]) -
                (T_fo[a, b, i, j] - T_fo[b, a, i, j] - T_fo[i, j, a, b] + T_fo[j, i, a, b])
            v += M_pphh[ipp, ihh]
            v += X_ph[ia, ii, ib, ij] - X_ph[ib, ii, ia, ij] - X_ph[ia, ij, ib, ii] + X_ph[ib, ij, ia, ii]
            eta2[a, b, i, j] = v;  eta2[b, a, i, j] = -v
            eta2[a, b, j, i] = -v; eta2[b, a, j, i] = v
            eta2[i, j, a, b] = -v; eta2[j, i, a, b] = v
            eta2[i, j, b, a] = v;  eta2[j, i, b, a] = -v
        end
    end
    return eta1, eta2
end

# ==============================================================================
# Full NO2B Commutator [A, B]_NO2B (A anti-Hermitian, B Hermitian)
# ==============================================================================

function _is_m2_conserved(f::AbstractMatrix{Float64}, G::Array{Float64, 4}, m2::Vector{Int})::Bool
    isempty(m2) && return false
    any(!=(0), m2) || return false
    N = size(f, 1)
    @inbounds for q in 1:N, p in (q + 1):N
        m2[p] != m2[q] && abs(f[p, q]) > 1e-11 && return false
    end
    @inbounds for s in 1:N, r in (s + 1):N
        m_rs = m2[r] + m2[s]
        for q in 1:N, p in (q + 1):N
            (m2[p] + m2[q] != m_rs) && abs(G[p, q, r, s]) > 1e-11 && return false
        end
    end
    return true
end

"""
    no2b_commutator(A1, A2, B1, B2, occ_idx, virt_idx; tz=nothing, m2=nothing,
                    use_ozaki2=false, backend=_DEFAULT_BACKEND)

Computes the normal-ordered 2-body commutator `[A, B]_NO2B = (C0, C1, C2)` for
anti-Hermitian `A = (A1, A2)` and Hermitian `B = (B1, B2)` across all 0b, 1b, and 2b
(`pp`, `hh`, `ph`) channels.
"""
function no2b_commutator(A1::AbstractMatrix{Float64}, A2::Array{Float64, 4},
                         B1::AbstractMatrix{Float64}, B2::Array{Float64, 4},
                         occ_idx::Vector{Int}, virt_idx::Vector{Int};
                         tz::Union{Nothing, Vector{Int}}=nothing,
                         m2::Union{Nothing, Vector{Int}}=nothing,
                         use_ozaki2::Bool=false, backend=_DEFAULT_BACKEND)
    N = size(B1, 1)
    no = length(occ_idx); nv = length(virt_idx)

    # 0-body
    dE = 0.0
    @inbounds for a in virt_idx, i in occ_idx
        dE -= 2.0 * A1[a, i] * B1[a, i]
    end
    @inbounds for ia in 1:nv, ib in (ia + 1):nv
        a = virt_idx[ia]; b = virt_idx[ib]
        for ii in 1:no, ij in (ii + 1):no
            i = occ_idx[ii]; j = occ_idx[ij]
            dE -= 2.0 * A2[a, b, i, j] * B2[a, b, i, j]
        end
    end

    # 1-body: [A1, B1] + [A1, B2]_1b + [A2, B1]_1b + [A2, B2]_1b
    df = _ozaki_mul(A1, B1; use_ozaki2=use_ozaki2, backend=backend) .-
         _ozaki_mul(B1, A1; use_ozaki2=use_ozaki2, backend=backend)
    @inbounds for a in virt_idx, i in occ_idx
        e = A1[a, i]
        e == 0.0 && continue
        for q in 1:N, p in 1:N
            df[p, q] -= e * (B2[a, p, i, q] + B2[a, q, i, p])
        end
    end
    @inbounds for b in virt_idx, j in occ_idx
        acc = 0.0
        for a in virt_idx, i in occ_idx
            acc += B1[a, i] * A2[a, b, i, j]
        end
        df[b, j] -= acc
        df[j, b] -= acc
    end

    hh_pairs = [(occ_idx[ii], occ_idx[ij]) for ii in 1:no for ij in (ii + 1):no]
    pp_pairs = [(virt_idx[ia], virt_idx[ib]) for ia in 1:nv for ib in (ia + 1):nv]
    nhh = length(hh_pairs); npp = length(pp_pairs)
    df_22 = zeros(Float64, N, N)
    if npp > 0
        E_pt = Matrix{Float64}(undef, no, npp)
        B_tq = Matrix{Float64}(undef, npp, N)
        M = Matrix{Float64}(undef, no, N)
        @inbounds for t in occ_idx
            for (ipp, (c, d)) in enumerate(pp_pairs), (ip, p) in enumerate(occ_idx)
                E_pt[ip, ipp] = A2[p, t, c, d]
            end
            for q in 1:N, (ipp, (c, d)) in enumerate(pp_pairs)
                B_tq[ipp, q] = B2[c, d, q, t]
            end
            _ozaki_mul!(M, E_pt, B_tq; use_ozaki2=use_ozaki2, backend=backend)
            for q in 1:N, (ip, p) in enumerate(occ_idx)
                v = M[ip, q]
                df_22[p, q] += v
                df_22[q, p] += v
            end
        end
    end
    if nhh > 0
        E_pt = Matrix{Float64}(undef, nv, nhh)
        B_tq = Matrix{Float64}(undef, nhh, N)
        M = Matrix{Float64}(undef, nv, N)
        @inbounds for t in virt_idx
            for (ihh, (k, l)) in enumerate(hh_pairs), (ip, p) in enumerate(virt_idx)
                E_pt[ip, ihh] = A2[p, t, k, l]
            end
            for q in 1:N, (ihh, (k, l)) in enumerate(hh_pairs)
                B_tq[ihh, q] = B2[k, l, q, t]
            end
            _ozaki_mul!(M, E_pt, B_tq; use_ozaki2=use_ozaki2, backend=backend)
            for q in 1:N, (ip, p) in enumerate(virt_idx)
                v = M[ip, q]
                df_22[p, q] += v
                df_22[q, p] += v
            end
        end
    end
    df .+= df_22
    df = 0.5 .* (df .+ transpose(df))

    # 2-body: [A1, B2]_2b + [A2, B1]_2b + [A2, B2]_{pp+hh} + [A2, B2]_{ph}
    dG = zeros(Float64, N, N, N, N)
    T1 = reshape(Matrix{Float64}(A1) * reshape(B2, N, N^3), N, N, N, N)
    T2 = reshape(Matrix{Float64}(B1) * reshape(A2, N, N^3), N, N, N, N)
    @inbounds for s in 1:N, r in 1:N, q in 1:N, p in 1:N
        dG[p, q, r, s] += (T1[p, q, r, s] - T1[q, p, r, s] + T1[r, s, p, q] - T1[s, r, p, q]) +
                          (-T2[p, q, r, s] + T2[q, p, r, s] - T2[r, s, p, q] + T2[s, r, p, q])
    end

    # pp+hh channel grouped by (Tz, M2)
    use_tz = (tz !== nothing && any(!=(0), tz))
    use_m2 = (m2 !== nothing && any(!=(0), m2))
    @inline _pair_key(p::Int, q::Int) = (use_tz ? tz[p] + tz[q] : 0, use_m2 ? m2[p] + m2[q] : 0)

    hh_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    pp_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    all_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    for pr in hh_pairs; push!(get!(hh_by_k, _pair_key(pr[1], pr[2]), Tuple{Int, Int}[]), pr); end
    for pr in pp_pairs; push!(get!(pp_by_k, _pair_key(pr[1], pr[2]), Tuple{Int, Int}[]), pr); end
    for p in 1:N, q in (p + 1):N
        push!(get!(all_by_k, _pair_key(p, q), Tuple{Int, Int}[]), (p, q))
    end

    for (key, hh_s) in hh_by_k
        pp_s = get(pp_by_k, key, Tuple{Int, Int}[])
        isempty(pp_s) && continue
        all_s = all_by_k[key]
        nhh_s = length(hh_s); npp_s = length(pp_s); np_s = length(all_s)
        pair_map = Dict{Tuple{Int, Int}, Int}()
        sizehint!(pair_map, np_s)
        for (k, pr) in enumerate(all_s); pair_map[pr] = k; end
        hh_pos = [pair_map[(min(p, q), max(p, q))] for (p, q) in hh_s]
        pp_pos = [pair_map[(min(p, q), max(p, q))] for (p, q) in pp_s]

        B_all_hh = Matrix{Float64}(undef, np_s, nhh_s)
        B_all_pp = Matrix{Float64}(undef, np_s, npp_s)
        E_pp_hh = Matrix{Float64}(undef, npp_s, nhh_s)
        @inbounds for (ihh, (k, l)) in enumerate(hh_s), (ia, (p, q)) in enumerate(all_s)
            B_all_hh[ia, ihh] = B2[p, q, k, l]
        end
        @inbounds for (ipp, (c, d)) in enumerate(pp_s), (ia, (p, q)) in enumerate(all_s)
            B_all_pp[ia, ipp] = B2[p, q, c, d]
        end
        @inbounds for (ihh, (k, l)) in enumerate(hh_s), (ipp, (c, d)) in enumerate(pp_s)
            E_pp_hh[ipp, ihh] = A2[c, d, k, l]
        end
        M_hh = _ozaki_mul(-transpose(E_pp_hh), transpose(B_all_pp); use_ozaki2=use_ozaki2, backend=backend)
        M_pp = _ozaki_mul(-E_pp_hh, transpose(B_all_hh); use_ozaki2=use_ozaki2, backend=backend)
        C_s = zeros(Float64, np_s, np_s)
        @views begin
            C_s[hh_pos, :] .+= M_hh; C_s[:, hh_pos] .+= transpose(M_hh)
            C_s[pp_pos, :] .+= M_pp; C_s[:, pp_pos] .+= transpose(M_pp)
        end
        @inbounds for (J, (r, s)) in enumerate(all_s), (I_p, (p, q)) in enumerate(all_s)
            v = C_s[I_p, J]
            v == 0.0 && continue
            dG[p, q, r, s] += v; dG[q, p, r, s] -= v
            dG[p, q, s, r] -= v; dG[q, p, s, r] += v
        end
    end

    # ph channel: (1-P_pq)(1-P_rs) sum_{tu} (n_t - n_u) A2[p,t,r,u] * B2[u,q,t,s]
    _add_ph_channel!(dG, A2, B2, occ_idx, virt_idx; tz=tz, m2=m2, use_ozaki2=use_ozaki2, backend=backend)
    _symmetrize_4d!(dG)
    return dE, df, dG
end

function _add_ph_channel!(dG::Array{Float64, 4}, A2::Array{Float64, 4}, B2::Array{Float64, 4},
                          occ_idx::Vector{Int}, virt_idx::Vector{Int};
                          tz::Union{Nothing, Vector{Int}}=nothing,
                          m2::Union{Nothing, Vector{Int}}=nothing,
                          use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)
    N = size(dG, 1)
    use_tz = (tz !== nothing && any(!=(0), tz))
    use_m2 = (m2 !== nothing && any(!=(0), m2))
    @inline _diff_key(a::Int, b::Int) = (use_tz ? tz[a] - tz[b] : 0, use_m2 ? m2[a] - m2[b] : 0)

    row_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    mid_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    col_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()

    for j in occ_idx, b in virt_idx
        push!(get!(row_by_k, _diff_key(j, b), Tuple{Int, Int}[]), (j, b))
    end
    for i in occ_idx, a in virt_idx
        push!(get!(mid_by_k, _diff_key(a, i), Tuple{Int, Int}[]), (i, a))
    end
    for s in 1:N, q in 1:N
        push!(get!(col_by_k, _diff_key(s, q), Tuple{Int, Int}[]), (q, s))
    end

    for (key, row_list) in row_by_k
        mid_list = get(mid_by_k, key, Tuple{Int, Int}[])
        isempty(mid_list) && continue
        nrow = length(row_list); nmid = length(mid_list)

        E_hp = Matrix{Float64}(undef, nrow, nmid)
        @inbounds for (idx2, (i, a)) in enumerate(mid_list), (idx1, (j, b)) in enumerate(row_list)
            E_hp[idx1, idx2] = A2[j, i, b, a]
        end

        col1_list = get(col_by_k, key, Tuple{Int, Int}[])
        if !isempty(col1_list)
            nqs1 = length(col1_list)
            G_ph1 = Matrix{Float64}(undef, nmid, nqs1)
            @inbounds for (col, (q, s)) in enumerate(col1_list), (idx2, (i, a)) in enumerate(mid_list)
                G_ph1[idx2, col] = B2[a, q, i, s]
            end
            X1 = _ozaki_mul(E_hp, G_ph1; use_ozaki2=use_ozaki2, backend=backend)
            @inbounds for (col, (q, s)) in enumerate(col1_list), (idx1, (j, b)) in enumerate(row_list)
                v1 = X1[idx1, col]
                if v1 != 0.0
                    dG[j, q, b, s] += v1; dG[q, j, b, s] -= v1
                    dG[j, q, s, b] -= v1; dG[q, j, s, b] += v1
                end
            end
        end

        neg_key = (-key[1], -key[2])
        col2_list = get(col_by_k, neg_key, Tuple{Int, Int}[])
        if !isempty(col2_list)
            nqs2 = length(col2_list)
            G_ph2 = Matrix{Float64}(undef, nmid, nqs2)
            @inbounds for (col, (q, s)) in enumerate(col2_list), (idx2, (i, a)) in enumerate(mid_list)
                G_ph2[idx2, col] = B2[i, q, a, s]
            end
            X2 = _ozaki_mul(E_hp, G_ph2; use_ozaki2=use_ozaki2, backend=backend)
            @inbounds for (col, (q, s)) in enumerate(col2_list), (idx1, (j, b)) in enumerate(row_list)
                v2 = X2[idx1, col]
                if v2 != 0.0
                    dG[b, q, j, s] += v2; dG[q, b, j, s] -= v2
                    dG[b, q, s, j] -= v2; dG[q, b, s, j] += v2
                end
            end
        end
    end
    return dG
end

# ==============================================================================
# BCH-Free 1-Body & 2-Body Pair-Space Cayley Rotor Transformations
# ==============================================================================

function _symmetrize_4d!(G::Array{Float64, 4})
    N = size(G, 1)
    N2 = N * N
    Gm = reshape(G, N2, N2)
    Gt = Matrix{Float64}(transpose(Gm))
    Gm .= 0.5 .* (Gm .+ Gt)
    return G
end

"""
    apply_1b_cayley(U1, E0, f, Gamma, occ_idx; use_ozaki2=true, backend=_DEFAULT_BACKEND)

Applies the 1-body unitary Cayley rotor `U1` to `(E0, f, Gamma)` without BCH truncation
by un-normal-ordering to `(E_vac, t, V)`, rotating `(t, V)` by `U1`, and re-normal-ordering
relative to `occ_idx`.
"""
function apply_1b_cayley(U1::AbstractMatrix{Float64}, E0::Float64,
                         f::AbstractMatrix{Float64}, G::Array{Float64, 4},
                         occ_idx::Vector{Int};
                         use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)
    N = size(f, 1)
    U1_m = Matrix{Float64}(U1)
    if norm(U1_m - I) < 1e-14
        return E0, Matrix{Float64}(f), copy(G)
    end
    E_vac, t, V = un_normal_order(E0, f, G, occ_idx)
    U1_t = Matrix{Float64}(transpose(U1_m))
    t_rot = _ozaki_mul(_ozaki_mul(U1_m, t; use_ozaki2=use_ozaki2, backend=backend),
                       U1_t; use_ozaki2=use_ozaki2, backend=backend)
    t_rot = 0.5 .* (t_rot .+ transpose(t_rot))

    N2 = N * N
    V_tmp = zeros(Float64, N, N, N, N)
    buf = Matrix{Float64}(undef, N, N)
    buf2 = Matrix{Float64}(undef, N, N)
    @inbounds for s in 1:N, r in 1:(s - 1)
        mul!(buf, U1_m, view(V, :, :, r, s))
        mul!(buf2, buf, U1_t)
        V_tmp[:, :, r, s] .= buf2
        V_tmp[:, :, s, r] .= .-buf2
    end
    V_tr = Matrix{Float64}(transpose(reshape(V_tmp, N2, N2)))
    V_tr4 = reshape(V_tr, N, N, N, N)
    V_rot = zeros(Float64, N, N, N, N)
    @inbounds for q in 1:N, p in 1:(q - 1)
        mul!(buf, U1_m, view(V_tr4, :, :, p, q))
        mul!(buf2, buf, U1_t)
        V_rot[:, :, p, q] .= buf2
        V_rot[:, :, q, p] .= .-buf2
    end
    V_out = reshape(Matrix{Float64}(transpose(reshape(V_rot, N2, N2))), N, N, N, N)
    _symmetrize_4d!(V_out)

    H_rot = normal_order_bare(E_vac, t_rot, V_out, occ_idx)
    return H_rot.E0, H_rot.f, H_rot.Gamma
end

"""
    apply_2b_pphh_cayley(eta2, ds, f, Gamma, occ_idx, virt_idx;
                         tz=nothing, m2=nothing, use_ozaki2=true, backend=_DEFAULT_BACKEND) -> (G_new, krein_err)

Applies the exact `(T_z, M_2)`-blocked Krein/Narain 2-body pair-space Cayley rotor
`C2 = (I - Omega2)(I + Omega2)^{-1}` (`Omega2 = -(ds/2) * S * eta2_pair`, `S = diag(-I_hh, +I_pp)`)
via block-Schur inversion with `Ozaki2` CRT GEMM + Newton-Schulz, integrating the full
`pp+hh` flow of `f_diag + Gamma` without BCH truncation.
"""
function apply_2b_pphh_cayley(eta2::Array{Float64, 4}, ds::Float64,
                              f::AbstractMatrix{Float64}, G::Array{Float64, 4},
                              occ_idx::Vector{Int}, virt_idx::Vector{Int};
                              tz::Union{Nothing, Vector{Int}}=nothing,
                              m2::Union{Nothing, Vector{Int}}=nothing,
                              use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)
    N = size(f, 1)
    no = length(occ_idx); nv = length(virt_idx)
    G_new = copy(G)
    max_krein = 0.0

    use_tz = (tz !== nothing && any(!=(0), tz))
    use_m2 = (m2 !== nothing && any(!=(0), m2))
    @inline _pk(p::Int, q::Int) = (use_tz ? tz[p] + tz[q] : 0, use_m2 ? m2[p] + m2[q] : 0)

    hh_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    pp_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    ph_by_k = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    for ii in 1:no, ij in (ii + 1):no
        p = occ_idx[ii]; q = occ_idx[ij]
        push!(get!(hh_by_k, _pk(p, q), Tuple{Int, Int}[]), (p, q))
    end
    for ia in 1:nv, ib in (ia + 1):nv
        p = virt_idx[ia]; q = virt_idx[ib]
        push!(get!(pp_by_k, _pk(p, q), Tuple{Int, Int}[]), (p, q))
    end
    for p in occ_idx, q in virt_idx
        push!(get!(ph_by_k, _pk(p, q), Tuple{Int, Int}[]), (min(p, q), max(p, q)))
    end

    for (key, hh) in hh_by_k
        pp = get(pp_by_k, key, Tuple{Int, Int}[])
        isempty(pp) && continue
        ph = get(ph_by_k, key, Tuple{Int, Int}[])
        nhh = length(hh); npp = length(pp); nph = length(ph)

        B = Matrix{Float64}(undef, npp, nhh)
        @inbounds for (ihh, (i, j)) in enumerate(hh), (ipp, (a, b)) in enumerate(pp)
            B[ipp, ihh] = -(0.5 * ds) * eta2[a, b, i, j]
        end
        Bt = Matrix{Float64}(transpose(B))
        BtB = _ozaki_mul(Bt, B; use_ozaki2=use_ozaki2, backend=backend)
        I_hh = Matrix{Float64}(I, nhh, nhh)
        I_pp = Matrix{Float64}(I, npp, npp)
        X_hh = use_ozaki2 ?
            ns_inverse_ozaki2(I_hh .- BtB; use_ozaki2=true, backend=backend) :
            inv(I_hh .- BtB)

        n2 = nhh + npp
        XB = _ozaki_mul(X_hh, Bt; use_ozaki2=use_ozaki2, backend=backend)
        BX = Matrix{Float64}(transpose(XB))
        BXB = _ozaki_mul(B, XB; use_ozaki2=use_ozaki2, backend=backend)
        C2_inv = Matrix{Float64}(undef, n2, n2)
        C2_inv[1:nhh, 1:nhh] .= 2.0 .* X_hh .- I_hh
        C2_inv[1:nhh, (nhh + 1):n2] .= 2.0 .* XB
        C2_inv[(nhh + 1):n2, 1:nhh] .= 2.0 .* BX
        C2_inv[(nhh + 1):n2, (nhh + 1):n2] .= I_pp .+ 2.0 .* BXB
        C2_inv = 0.5 .* (C2_inv .+ transpose(C2_inv))

        S_vec = vcat(fill(-1.0, nhh), fill(1.0, npp))
        S_mat = Diagonal(S_vec)
        max_krein = max(max_krein, norm(transpose(C2_inv) * S_mat * C2_inv - Matrix(S_mat)))

        pairs2 = vcat(hh, pp)
        G22 = Matrix{Float64}(undef, n2, n2)
        @inbounds for J in 1:n2, I_p in 1:n2
            p, q = pairs2[I_p]; r, s = pairs2[J]
            G22[I_p, J] = G[p, q, r, s]
        end
        F_diag = Vector{Float64}(undef, n2)
        @inbounds for k in 1:n2
            p, q = pairs2[k]
            F_diag[k] = S_vec[k] * (f[p, p] + f[q, q])
            G22[k, k] += F_diag[k]
        end
        G22_tmp = _ozaki_mul(G22, C2_inv; use_ozaki2=use_ozaki2, backend=backend)
        G22_rot = _ozaki_mul(C2_inv, G22_tmp; use_ozaki2=use_ozaki2, backend=backend)
        @inbounds for k in 1:n2
            G22_rot[k, k] -= F_diag[k]
        end
        G22_rot = 0.5 .* (G22_rot .+ transpose(G22_rot))

        @inbounds for J in 1:n2, I_p in 1:n2
            v = G22_rot[I_p, J]
            p, q = pairs2[I_p]; r, s = pairs2[J]
            G_new[p, q, r, s] = v; G_new[q, p, r, s] = -v
            G_new[p, q, s, r] = -v; G_new[q, p, s, r] = v
        end

        if nph > 0
            G2ph = Matrix{Float64}(undef, n2, nph)
            @inbounds for J in 1:nph, I_p in 1:n2
                p, q = pairs2[I_p]; r, s = ph[J]
                G2ph[I_p, J] = G[p, q, r, s]
            end
            G2ph_rot = _ozaki_mul(C2_inv, G2ph; use_ozaki2=use_ozaki2, backend=backend)
            @inbounds for J in 1:nph, I_p in 1:n2
                v = G2ph_rot[I_p, J]
                p, q = pairs2[I_p]; r, s = ph[J]
                G_new[p, q, r, s] = v; G_new[q, p, r, s] = -v
                G_new[p, q, s, r] = -v; G_new[q, p, s, r] = v
                G_new[r, s, p, q] = v; G_new[s, r, p, q] = -v
                G_new[r, s, q, p] = -v; G_new[s, r, q, p] = v
            end
        end
    end
    return G_new, max_krein
end

# Remaining NO2B derivative (without [eta1, .] and without [eta2, f_diag + G]^{pp+hh},
# which are handled exactly to all orders by the 1b and 2b Cayley rotors).
function _rem_no2b_deriv(eta2::Array{Float64, 4}, f::AbstractMatrix{Float64},
                         G::Array{Float64, 4}, occ_idx::Vector{Int}, virt_idx::Vector{Int};
                         tz::Union{Nothing, Vector{Int}}=nothing,
                         m2::Union{Nothing, Vector{Int}}=nothing,
                         use_ozaki2::Bool=true, backend=_DEFAULT_BACKEND)
    N = size(f, 1)
    no = length(occ_idx); nv = length(virt_idx)
    dE = 0.0
    @inbounds for ia in 1:nv, ib in (ia + 1):nv
        a = virt_idx[ia]; b = virt_idx[ib]
        for ii in 1:no, ij in (ii + 1):no
            i = occ_idx[ii]; j = occ_idx[ij]
            dE -= 2.0 * eta2[a, b, i, j] * G[a, b, i, j]
        end
    end

    df = zeros(Float64, N, N)
    @inbounds for b in virt_idx, j in occ_idx
        acc = 0.0
        for a in virt_idx, i in occ_idx
            acc += f[a, i] * eta2[a, b, i, j]
        end
        df[b, j] -= acc
        df[j, b] -= acc
    end

    hh_pairs = [(occ_idx[ii], occ_idx[ij]) for ii in 1:no for ij in (ii + 1):no]
    pp_pairs = [(virt_idx[ia], virt_idx[ib]) for ia in 1:nv for ib in (ia + 1):nv]
    nhh = length(hh_pairs); npp = length(pp_pairs)
    if npp > 0
        E_pt = Matrix{Float64}(undef, no, npp)
        G_tq = Matrix{Float64}(undef, npp, N)
        M = Matrix{Float64}(undef, no, N)
        @inbounds for t in occ_idx
            for (ipp, (c, d)) in enumerate(pp_pairs), (ip, p) in enumerate(occ_idx)
                E_pt[ip, ipp] = eta2[p, t, c, d]
            end
            for q in 1:N, (ipp, (c, d)) in enumerate(pp_pairs)
                G_tq[ipp, q] = G[c, d, q, t]
            end
            _ozaki_mul!(M, E_pt, G_tq; use_ozaki2=use_ozaki2, backend=backend)
            for q in 1:N, (ip, p) in enumerate(occ_idx)
                v = M[ip, q]
                df[p, q] += v
                df[q, p] += v
            end
        end
    end
    if nhh > 0
        E_pt = Matrix{Float64}(undef, nv, nhh)
        G_tq = Matrix{Float64}(undef, nhh, N)
        M = Matrix{Float64}(undef, nv, N)
        @inbounds for t in virt_idx
            for (ihh, (k, l)) in enumerate(hh_pairs), (ip, p) in enumerate(virt_idx)
                E_pt[ip, ihh] = eta2[p, t, k, l]
            end
            for q in 1:N, (ihh, (k, l)) in enumerate(hh_pairs)
                G_tq[ihh, q] = G[k, l, q, t]
            end
            _ozaki_mul!(M, E_pt, G_tq; use_ozaki2=use_ozaki2, backend=backend)
            for q in 1:N, (ip, p) in enumerate(virt_idx)
                v = M[ip, q]
                df[p, q] += v
                df[q, p] += v
            end
        end
    end
    df = 0.5 .* (df .+ transpose(df))

    f_nodiag = Matrix{Float64}(f)
    @inbounds for p in 1:N
        f_nodiag[p, p] = 0.0
    end
    dG = zeros(Float64, N, N, N, N)
    if nv > 0 && no > 0
        E_voo = reshape(@view(eta2[virt_idx, virt_idx, occ_idx, occ_idx]), nv, nv * no * no)
        T_v = reshape(f_nodiag[:, virt_idx] * E_voo, N, nv, no, no)
        @inbounds for ij in 1:no, ii in 1:no
            i = occ_idx[ii]; j = occ_idx[ij]
            for ib in 1:nv
                b = virt_idx[ib]
                for p in 1:N
                    v = T_v[p, ib, ii, ij]
                    v == 0.0 && continue
                    dG[p, b, i, j] -= v; dG[b, p, i, j] += v
                    dG[i, j, p, b] -= v; dG[j, i, p, b] += v
                end
            end
        end

        E_ovv = reshape(@view(eta2[occ_idx, occ_idx, virt_idx, virt_idx]), no, no * nv * nv)
        T_o = reshape(f_nodiag[:, occ_idx] * E_ovv, N, no, nv, nv)
        @inbounds for ib in 1:nv, ia in 1:nv
            a = virt_idx[ia]; b = virt_idx[ib]
            for ij in 1:no
                j = occ_idx[ij]
                for p in 1:N
                    v = T_o[p, ij, ia, ib]
                    v == 0.0 && continue
                    dG[p, j, a, b] -= v; dG[j, p, a, b] += v
                    dG[a, b, p, j] -= v; dG[b, a, p, j] += v
                end
            end
        end
    end

    _add_ph_channel!(dG, eta2, G, occ_idx, virt_idx; tz=tz, m2=m2, use_ozaki2=use_ozaki2, backend=backend)
    _symmetrize_4d!(dG)
    return dE, df, dG
end

# ==============================================================================
# Coupled NO2B Cayley-IMSRG(2) Flow Driver
# ==============================================================================

"""
    cayley_imsrg2_flow(H0::NormalOrderedHamiltonian; mode=:white, ds=0.8, max_steps=100,
                       tol_rel=1e-9, delta_reg=1e-8, max_step_norm=4.0,
                       use_ozaki2=true, ozaki2_contractions=true,
                       backend=_DEFAULT_BACKEND) -> CayleyIMSRG2Result

Flows the coupled NO2B 1-body + 2-body Hamiltonian `(E(s), f(s), Gamma(s))` via
BCH-free discrete unitary Cayley rotors on both 1-body (`U1`) and antisymmetrized
2-body pair (`C2`) spaces, coupled with exact NO2B 1b<->2b and `ph` contractions
accelerated by `Ozaki2.crt_dgemm!`.
"""
function cayley_imsrg2_flow(H0::NormalOrderedHamiltonian;
                            mode::Symbol=:white,
                            ds::Float64=0.75,
                            max_steps::Int=120,
                            tol_rel::Float64=1e-9,
                            delta_reg::Float64=1e-8,
                            max_step_norm::Float64=1.4,
                            use_ozaki2::Bool=true,
                            ozaki2_contractions::Bool=(size(H0.f, 1) <= 32 || _OZAKI2_MOD.gpu_available()),
                            backend=_DEFAULT_BACKEND)::CayleyIMSRG2Result
    @assert mode in (:white, :wegner) "Unsupported generator mode=$mode (expected :white or :wegner)"
    E = H0.E0
    E0_init = H0.E0
    f = copy(H0.f)
    G = copy(H0.Gamma)
    occ_idx = H0.occ_idx
    virt_idx = H0.virt_idx
    tz = isempty(H0.tz) ? nothing : H0.tz
    m2 = _is_m2_conserved(f, G, H0.m2) ? H0.m2 : nothing
    N = size(f, 1)
    I_N = Matrix{Float64}(I, N, N)
    U1_tot = Matrix{Float64}(I, N, N)

    hod_init = compute_hod_norm(f, G, occ_idx, virt_idx)
    hod_cur = hod_init
    max_u1_err = 0.0
    max_c2_err = 0.0
    steps_taken = 0
    s_cur = 0.0
    converged = (hod_init <= 1e-14)
    hist = NamedTuple{(:step, :s, :E0, :hod_rel), Tuple{Int, Float64, Float64, Float64}}[
        (step=0, s=0.0, E0=E, hod_rel=1.0)
    ]

    function _gen(f_in, G_in)
        if mode == :white
            return white_arctan_generator(f_in, G_in, occ_idx, virt_idx; delta_reg=delta_reg)
        else
            return wegner_generator(f_in, G_in, occ_idx, virt_idx)
        end
    end

    for step in 1:max_steps
        hod_cur = compute_hod_norm(f, G, occ_idx, virt_idx)
        if hod_cur <= tol_rel * max(hod_init, 1e-15)
            converged = true
            break
        end
        steps_taken = step

        eta1_0, eta2_0 = _gen(f, G)
        norm_eta1 = norm(eta1_0)
        norm_eta2_pair = 0.5 * sqrt(sum(abs2, @view eta2_0[virt_idx, virt_idx, occ_idx, occ_idx]))
        ds_stiff = if mode == :wegner
            df_diag = diag(f)
            span_2b = 2.0 * (maximum(df_diag[virt_idx]) - minimum(df_diag[occ_idx])) + 8.0
            1.1 / max(span_2b^2, 1.0)
        else
            ds
        end
        ds_eff = min(ds, ds_stiff, max_step_norm / max(norm_eta1, norm_eta2_pair, 1e-12))

        # Midpoint predictor (0.5 * ds_eff)
        U1_h = cayley_rotor_ozaki2(-(0.25 * ds_eff) .* eta1_0; use_ozaki2=false, backend=backend)
        Eh, fh, Gh = apply_1b_cayley(U1_h, E, f, G, occ_idx; use_ozaki2=false, backend=backend)
        dEh, dfh, dGh = _rem_no2b_deriv(eta2_0, fh, Gh, occ_idx, virt_idx; tz=tz, m2=m2, use_ozaki2=false, backend=backend)
        Gh, _ = apply_2b_pphh_cayley(eta2_0, 0.5 * ds_eff, fh, Gh, occ_idx, virt_idx; tz=tz, m2=m2, use_ozaki2=false, backend=backend)
        Eh += 0.5 * ds_eff * dEh
        fh = 0.5 .* (fh .+ (0.5 * ds_eff) .* dfh .+ transpose(fh .+ (0.5 * ds_eff) .* dfh))
        Gh .+= (0.5 * ds_eff) .* dGh

        # Midpoint generator & committed unitary Cayley + NO2B step
        eta1_m, eta2_m = _gen(fh, Gh)
        norm_eta1_m = norm(eta1_m)
        norm_eta2_m = 0.5 * sqrt(sum(abs2, @view eta2_m[virt_idx, virt_idx, occ_idx, occ_idx]))
        ds_step = min(ds_eff, max_step_norm / max(norm_eta1_m, norm_eta2_m, 1e-12))
        dEm, dfm, dGm = _rem_no2b_deriv(eta2_m, fh, Gh, occ_idx, virt_idx; tz=tz, m2=m2, use_ozaki2=ozaki2_contractions && use_ozaki2, backend=backend)

        U1 = cayley_rotor_ozaki2(-(0.5 * ds_step) .* eta1_m; use_ozaki2=use_ozaki2, backend=backend)
        u1_step_err = norm(_ozaki_mul(transpose(U1), U1; use_ozaki2=use_ozaki2, backend=backend) .- I_N)
        max_u1_err = max(max_u1_err, u1_step_err)
        U1_tot = _ozaki_mul(U1, U1_tot; use_ozaki2=use_ozaki2, backend=backend)

        E1, f1, G1 = apply_1b_cayley(U1, E, f, G, occ_idx; use_ozaki2=use_ozaki2, backend=backend)
        G1, c2_err = apply_2b_pphh_cayley(eta2_m, ds_step, f1, G1, occ_idx, virt_idx; tz=tz, m2=m2, use_ozaki2=ozaki2_contractions && use_ozaki2, backend=backend)
        max_c2_err = max(max_c2_err, c2_err)

        E = E1 + ds_step * dEm
        f = 0.5 .* (f1 .+ ds_step .* dfm .+ transpose(f1 .+ ds_step .* dfm))
        G = G1 .+ ds_step .* dGm

        s_cur += ds_step
        hod_after = compute_hod_norm(f, G, occ_idx, virt_idx)
        push!(hist, (step=step, s=s_cur, E0=E, hod_rel=hod_after / max(hod_init, 1e-15)))
    end

    hod_cur = compute_hod_norm(f, G, occ_idx, virt_idx)
    if hod_cur <= tol_rel * max(hod_init, 1e-15)
        converged = true
    end
    max_u1_err = max(max_u1_err, norm(_ozaki_mul(transpose(U1_tot), U1_tot; use_ozaki2=use_ozaki2, backend=backend) .- I_N))
    max_herm_1b = norm(f .- transpose(f))
    max_herm_2b = norm(G .- permutedims(G, (3, 4, 1, 2)))
    max_asym_2b = max(norm(G .+ permutedims(G, (2, 1, 3, 4))), norm(G .+ permutedims(G, (1, 2, 4, 3))))

    return CayleyIMSRG2Result(
        E, E0_init, E - E0_init, f, G, U1_tot,
        hod_init, hod_cur, hod_cur / max(hod_init, 1e-15),
        max_u1_err, max_c2_err, max_herm_1b, max_herm_2b, max_asym_2b,
        steps_taken, s_cur, converged, hist
    )
end

function cayley_imsrg2_flow(snt_data, occ_idx::Vector{Int};
                            C_hf::Union{Nothing, AbstractMatrix{Float64}}=nothing,
                            kwargs...)::CayleyIMSRG2Result
    H0 = normal_order_snt(snt_data, occ_idx; C_hf=C_hf)
    return cayley_imsrg2_flow(H0; kwargs...)
end

function cayley_imsrg2_flow(snt_data, hf::HFReference; kwargs...)::CayleyIMSRG2Result
    H0 = normal_order_snt(snt_data, hf)
    return cayley_imsrg2_flow(H0; kwargs...)
end

# ==============================================================================
# Exact Diagonalization Helper on Small .snt Spaces
# ==============================================================================

function _gen_combs(pool::Vector{Int}, k::Int)
    res = Vector{Vector{Int}}()
    k == 0 && (push!(res, Int[]); return res)
    cur = Int[]
    function rec(start::Int)
        if length(cur) == k
            push!(res, copy(cur))
            return
        end
        for i in start:length(pool)
            push!(cur, pool[i])
            rec(i + 1)
            pop!(cur)
        end
    end
    rec(1)
    return res
end

"""
    exact_diagonalize_snt(snt_data; n_p, n_n, m2_tot=0, max_dim=5000)

Builds and diagonalizes the exact Slater-Condon m-scheme Hamiltonian in the
`(n_p, n_n, M2 = m2_tot)` subspace for small `.snt` benchmark validations.
"""
function exact_diagonalize_snt(snt_data; n_p::Int, n_n::Int, m2_tot::Int=0, max_dim::Int=5000)
    spe = snt_data.spe
    V = snt_data.V
    p_pool = [m.idx for m in snt_data.morbs if m.tz < 0]
    n_pool = [m.idx for m in snt_data.morbs if m.tz > 0]
    m2_all = [m.m2 for m in snt_data.morbs]

    p_dets = _gen_combs(p_pool, n_p)
    n_dets = _gen_combs(n_pool, n_n)

    # Group by M2 for O(np + nn) pairing
    n_by_m2 = Dict{Int, Vector{Vector{Int}}}()
    for dn in n_dets
        mn = isempty(dn) ? 0 : sum(m2_all[i] for i in dn)
        push!(get!(n_by_m2, mn, Vector{Vector{Int}}()), dn)
    end
    dets = Vector{Vector{Int}}()
    for dp in p_dets
        mp = isempty(dp) ? 0 : sum(m2_all[i] for i in dp)
        target_mn = m2_tot - mp
        haskey(n_by_m2, target_mn) || continue
        for dn in n_by_m2[target_mn]
            push!(dets, vcat(dp, dn))
        end
    end
    nd = length(dets)
    @assert 1 <= nd <= max_dim "ED basis dimension $nd out of bounds (1..$max_dim)"

    H = zeros(Float64, nd, nd)
    @inbounds for I_d in 1:nd
        d1 = dets[I_d]
        L = length(d1)
        # Diagonal
        val_diag = 0.0
        for a in 1:L
            val_diag += spe[d1[a]]
            for b in (a + 1):L
                val_diag += V[d1[a], d1[b], d1[a], d1[b]]
            end
        end
        H[I_d, I_d] = val_diag
        for J_d in (I_d + 1):nd
            d2 = dets[J_d]
            # Count differences between sorted-within-species determinants
            diff1 = Int[]
            diff2 = Int[]
            pos1 = Int[]
            pos2 = Int[]
            for (p, x) in enumerate(d1)
                if !(x in d2)
                    push!(diff1, x); push!(pos1, p)
                end
            end
            length(diff1) > 2 && continue
            for (p, x) in enumerate(d2)
                if !(x in d1)
                    push!(diff2, x); push!(pos2, p)
                end
            end
            if length(diff1) == 1
                a = diff1[1]; c = diff2[1]
                sgn = isodd(pos1[1] + pos2[1]) ? -1.0 : 1.0
                val = 0.0
                for k in d1
                    k == a && continue
                    val += V[a, k, c, k]
                end
                H[I_d, J_d] = sgn * val
                H[J_d, I_d] = H[I_d, J_d]
            elseif length(diff1) == 2
                a, b = diff1[1], diff1[2]
                c, d = diff2[1], diff2[2]
                sgn = isodd(pos1[1] + pos1[2] + pos2[1] + pos2[2]) ? -1.0 : 1.0
                H[I_d, J_d] = sgn * V[a, b, c, d]
                H[J_d, I_d] = H[I_d, J_d]
            end
        end
    end
    evals = eigvals(Symmetric(H))
    return (E0=evals[1], evals=evals, dim=nd)
end

end # module CayleyIMSRG2
