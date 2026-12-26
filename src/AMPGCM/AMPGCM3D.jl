# SPDX-License-Identifier: Apache-2.0
"""
    AMPGCM3D

Native 3D angular-momentum & parity projection + Hill-Wheeler Generator Coordinate
Method (AMP+GCM) engine with full harmonic-oscillator inter- and intra-subshell
multipole/quadrupole tensors, Parlett-Reid Pfaffian overlaps, and SVD-free coupled
Newton-Schulz / Ozaki-II CRT Hill-Wheeler whitening.
"""
module AMPGCM3D

using LinearAlgebra
using Printf

function _find_module_up(sym::Symbol)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        if isdefined(pm, sym)
            return getfield(pm, sym)
        end
        pm === cur && return nothing
        cur = pm
    end
end

if _find_module_up(:CoreNumerics) === nothing
    include(joinpath(@__DIR__, "..", "Core", "CoreNumerics.jl"))
end
const _CORE_NUM = let m = _find_module_up(:CoreNumerics)
    m !== nothing ? m : getfield(@__MODULE__, :CoreNumerics)
end

if _find_module_up(:ShellModel) === nothing
    include(joinpath(@__DIR__, "..", "ShellModel", "ShellModel.jl"))
end
const _SHELL = let m = _find_module_up(:ShellModel)
    m !== nothing ? m : getfield(@__MODULE__, :ShellModel)
end

const _OZAKI2_MOD = _find_module_up(:Ozaki2)

const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")

@inline function _resolve_cuda(cuda_mod=nothing)
    get(ENV, "JULIA_SMOKE_CPU_ONLY", "0") == "1" && return nothing
    cmod = cuda_mod !== nothing ? cuda_mod : get(Base.loaded_modules, _CUDA_PKGID, nothing)
    if cmod === nothing && isdefined(Main, :CUDA)
        cmod = getfield(Main, :CUDA)
    end
    cmod === nothing && return nothing
    try
        return cmod.functional() ? cmod : nothing
    catch
        return nothing
    end
end

@inline function _resolve_crt_gemm(crt_gemm_fn=nothing; num_moduli::Int=16)
    crt_gemm_fn !== nothing && return crt_gemm_fn
    if isdefined(Main, :Ozaki2CRT)
        m = getfield(Main, :Ozaki2CRT)
        try
            if m.has_gb10_ozaki2()
                return (C, A, B) -> m.crt_dgemm!(C, A, B; alpha=1.0, beta=0.0, num_moduli=num_moduli)
            end
        catch
        end
    end
    if _OZAKI2_MOD !== nothing
        try
            if _OZAKI2_MOD.gpu_available()
                m = _OZAKI2_MOD.Ozaki2CRT
                return (C, A, B) -> m.crt_dgemm!(C, A, B; alpha=1.0, beta=0.0, num_moduli=num_moduli)
            end
        catch
        end
    end
    return nothing
end

export SparseH, EulerGrid, RotatedKernels, BogoliubovGCMState, pfaffian
export robledo_pfaffian_overlap, robledo_pfaffian_wick, bogoliubov_states_from_rhb
export build_multipole_operators, build_euler_grid, compute_amp_gcm_kernels
export solve_hill_wheeler, solve_hill_wheeler_ozaki, compute_BEL
export half_int_gamma, laguerre_coeffs_halfint, ho_r2_radial, ho_r_pow_radial
export build_J_operators, build_full_quadrupole_tensors, quadrupole_tensor_invariants
export ho_b2, weisskopf_EL, gauss_legendre, wigner_d, cg_int
export build_parity_operator, build_sparse_H, slater_two_body_energy, bogoliubov_two_body_energy
export slater_fock_matrix, extract_slater_orbitals, solve_constrained_octupole_slater
export load_snt_mscheme, HBAR_C_MEV_FM, M_NUC_MEV

const HBAR_C_MEV_FM = _CORE_NUM.HBARC_MEV_FM
const M_NUC_MEV     = 938.9187

load_snt_mscheme(args...; kwargs...) = _SHELL.load_snt_mscheme(args...; kwargs...)

ho_b2(A::Int) = (HBAR_C_MEV_FM^2) / (M_NUC_MEV * 41.0 * Float64(A)^(-1.0 / 3.0))
weisskopf_EL(L::Int, A::Int) = (1.2^(2 * L)) / (4.0 * pi) * (3.0 / (L + 3))^2 * Float64(A)^(2.0 * L / 3.0)

gauss_legendre(n::Int) = _CORE_NUM.gauss_legendre_unit(n)

# ---------------------------------------------------------------------------
# 1. Exact Full-HO Radial & Quadrupole Tensor Helpers (absorbed from full_quadrupole_tensor.jl)
# ---------------------------------------------------------------------------

function half_int_gamma(two_k_plus_1::Int)::Float64
    @assert two_k_plus_1 >= 1 && isodd(two_k_plus_1)
    k = (two_k_plus_1 - 1) ÷ 2
    val = sqrt(pi)
    for i in 1:k
        val *= (i - 0.5)
    end
    return val
end

function laguerre_coeffs_halfint(n::Int, l::Int)::Vector{Float64}
    coeffs = zeros(Float64, n + 1)
    g_nl = half_int_gamma(2 * n + 2 * l + 3)
    for p in 0:n
        g_pl = half_int_gamma(2 * p + 2 * l + 3)
        binom_nl = g_nl / (factorial(n - p) * g_pl)
        coeffs[p + 1] = ((-1.0)^p) * binom_nl / factorial(p)
    end
    return coeffs
end

"""
    ho_r2_radial(na, la, nb, lb)

Exact dimensionless radial harmonic-oscillator matrix element `<n_a l_a | r^2 / b^2 | n_b l_b>`.
"""
function ho_r2_radial(na::Int, la::Int, nb::Int, lb::Int)::Float64
    isodd(la + lb) && return 0.0
    ca = laguerre_coeffs_halfint(na, la)
    cb = laguerre_coeffs_halfint(nb, lb)
    norm_a = sqrt(factorial(na) / half_int_gamma(2 * na + 2 * la + 3))
    norm_b = sqrt(factorial(nb) / half_int_gamma(2 * nb + 2 * lb + 3))
    half_sum_l = (la + lb) ÷ 2
    acc = 0.0
    for p in 0:na, q in 0:nb
        acc += ca[p + 1] * cb[q + 1] * half_int_gamma(2 * (half_sum_l + p + q) + 5)
    end
    return norm_a * norm_b * acc
end

"""
    build_J_operators(data) -> (Jx, Jy, Jz)
"""
function build_J_operators(data)
    N = length(data.morbs)
    Jx = zeros(ComplexF64, N, N)
    Jy = zeros(ComplexF64, N, N)
    Jz = zeros(ComplexF64, N, N)
    for p in 1:N
        mp = data.morbs[p]
        Jz[p, p] = 0.5 * mp.m2
        for q in 1:N
            mq = data.morbs[q]
            mp.orbit == mq.orbit || continue
            if mp.m2 == mq.m2 + 2
                val = 0.5 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
                Jx[p, q] += 0.5 * val
                Jy[p, q] += -0.5im * val
            elseif mp.m2 + 2 == mq.m2
                val = 0.5 * sqrt(Float64(mp.j2 * (mp.j2 + 2) - mp.m2 * (mp.m2 + 2)))
                Jx[p, q] += 0.5 * val
                Jy[p, q] += 0.5im * val
            end
        end
    end
    return (Jx=Jx, Jy=Jy, Jz=Jz)
end

"""
    build_full_quadrupole_tensors(data; intra_only=false)

Builds all 5 spherical rank-2 quadrupole operators `Q2[-2..+2]` and the traceless
symmetric 3x3 Cartesian tensor operators `Q_cart[a, b]`.
"""
function build_full_quadrupole_tensors(data; intra_only::Bool=false)
    N = length(data.morbs)
    Q2 = [zeros(ComplexF64, N, N) for _ in 1:5]

    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.tz == mq.tz || continue
        intra_only && (mp.orbit != mq.orbit) && continue

        oa = data.orbits[mp.orbit]; ob = data.orbits[mq.orbit]
        isodd(oa.l + ob.l) && continue
        (abs(oa.l - ob.l) <= 2 <= oa.l + ob.l) || continue
        dmu2 = mp.m2 - mq.m2
        isodd(dmu2) && continue
        mu = dmu2 ÷ 2
        (-2 <= mu <= 2) || continue
        (abs(oa.j2 - ob.j2) <= 4 <= oa.j2 + ob.j2) || continue

        R_rad = ho_r2_radial(oa.n, oa.l, ob.n, ob.l)
        abs(R_rad) < 1e-14 && continue

        ja = 0.5 * oa.j2; jb = 0.5 * ob.j2
        ma = 0.5 * mp.m2; mb = 0.5 * mq.m2
        rme = ((-1)^((oa.j2 + 1) ÷ 2)) * 2.0 * sqrt(Float64((oa.j2 + 1) * (ob.j2 + 1))) *
              _CORE_NUM.wigner3j(ja, 2, jb, 0.5, 0, -0.5)
        we = ((-1)^((oa.j2 - mp.m2) ÷ 2)) * _CORE_NUM.wigner3j(ja, 2, jb, -ma, mu, mb)
        Q2[mu + 3][p, q] = R_rad * rme * we
    end

    Q_zz = Q2[3]
    s32 = sqrt(1.5)
    Q_xx = -0.5 .* Q_zz .+ 0.5 * s32 .* (Q2[5] .+ Q2[1])
    Q_yy = -0.5 .* Q_zz .- 0.5 * s32 .* (Q2[5] .+ Q2[1])
    Q_xy = -0.5im * s32 .* (Q2[5] .- Q2[1])
    Q_xz =  0.5 * s32 .* (Q2[2] .- Q2[4])
    Q_yz =  0.5im * s32 .* (Q2[2] .+ Q2[4])

    Q_cart = Matrix{Matrix{ComplexF64}}(undef, 3, 3)
    Q_cart[1, 1] = Q_xx; Q_cart[1, 2] = Q_xy; Q_cart[1, 3] = Q_xz
    Q_cart[2, 1] = Q_xy; Q_cart[2, 2] = Q_yy; Q_cart[2, 3] = Q_yz
    Q_cart[3, 1] = Q_xz; Q_cart[3, 2] = Q_yz; Q_cart[3, 3] = Q_zz
    return (Q2=Q2, Q_cart=Q_cart)
end

function quadrupole_tensor_invariants(rho::AbstractMatrix{<:Number}, Qpack)
    rho_c = ComplexF64.(rho)
    T = zeros(Float64, 3, 3)
    for a in 1:3, b in 1:3
        T[a, b] = real(tr(Qpack.Q_cart[a, b] * rho_c))
    end
    T = 0.5 .* (T .+ T')
    evals = sort(eigvals(Symmetric(T)); rev=true)
    Qtot = sqrt(max(0.0, (2.0 / 3.0) * sum(evals .^ 2)))
    gamma_deg = Qtot > 1e-10 ? rad2deg(acos(clamp(4.0 * prod(evals) / (Qtot^3), -1.0, 1.0)) / 3.0) : 0.0
    q_sph = [tr(Qpack.Q2[k] * rho_c) for k in 1:5]
    return (T=T, evals=evals, Qtot=Qtot, gamma_deg=gamma_deg, q20_z=T[3, 3],
            sph_norm=sqrt(max(0.0, real(sum(abs2, q_sph)))))
end

# ---------------------------------------------------------------------------
# 2. Wigner d-matrices, Clebsch-Gordan helper & Parlett-Reid Pfaffian
# ---------------------------------------------------------------------------

function wigner_d(J::Int, M::Int, K::Int, beta::Float64)::Float64
    (abs(M) > J || abs(K) > J) && return 0.0
    cb = cos(0.5 * beta)
    sb = sin(0.5 * beta)
    kmin = max(0, M - K)
    kmax = min(J + M, J - K)
    pref = sqrt(factorial(J + K) * factorial(J - K) * factorial(J + M) * factorial(J - M))
    acc = 0.0
    for k in kmin:kmax
        sgn = iseven(k) ? 1.0 : -1.0
        denom = factorial(J + M - k) * factorial(k) * factorial(K - M + k) * factorial(J - K - k)
        pow_c = 2 * J + M - K - 2 * k
        pow_s = K - M + 2 * k
        acc += (sgn / denom) * (cb^pow_c) * (sb^pow_s)
    end
    return pref * acc
end

@inline function cg_int(j1::Int, m1::Int, j2::Int, m2::Int, J::Int, M::Int)::Float64
    return _CORE_NUM.clebsch_gordan(2 * j1, 2 * m1, 2 * j2, 2 * m2, 2 * J, 2 * M)
end

function pfaffian(A_in::AbstractMatrix{T})::ComplexF64 where {T<:Number}
    n = size(A_in, 1)
    @assert size(A_in, 2) == n
    isodd(n) && return 0.0 + 0.0im
    n == 0 && return 1.0 + 0.0im
    A = ComplexF64.(A_in)
    A .= 0.5 .* (A .- transpose(A))
    pf = 1.0 + 0.0im
    k = 1
    while k < n
        piv = k + 1
        maxv = abs(A[k + 1, k])
        for i in (k + 2):n
            v = abs(A[i, k])
            if v > maxv
                maxv = v; piv = i
            end
        end
        maxv < 1e-15 && return 0.0 + 0.0im
        if piv != k + 1
            for j in 1:n
                A[k + 1, j], A[piv, j] = A[piv, j], A[k + 1, j]
            end
            for j in 1:n
                A[j, k + 1], A[j, piv] = A[j, piv], A[j, k + 1]
            end
            pf = -pf
        end
        p_val = A[k, k + 1]
        pf *= p_val
        if k + 2 <= n
            @inbounds for j in (k + 2):n, i in (k + 2):n
                A[i, j] += (A[i, k + 1] * A[j, k] - A[i, k] * A[j, k + 1]) / p_val
            end
        end
        k += 2
    end
    return pf
end

# ---------------------------------------------------------------------------
# 3. Exact Full-HO Radial & Spherical Tensor Operators Q_{L, mu} (L = 2, 3)
# ---------------------------------------------------------------------------

function ho_r_pow_radial(na::Int, la::Int, nb::Int, lb::Int, L::Int)::Float64
    isodd(la + lb + L) && return 0.0
    ca = laguerre_coeffs_halfint(na, la)
    cb = laguerre_coeffs_halfint(nb, lb)
    norm_a = sqrt(factorial(na) / half_int_gamma(2 * na + 2 * la + 3))
    norm_b = sqrt(factorial(nb) / half_int_gamma(2 * nb + 2 * lb + 3))
    half_pow = (la + lb + L) ÷ 2
    acc = 0.0
    for p in 0:na, q in 0:nb
        acc += ca[p + 1] * cb[q + 1] * half_int_gamma(2 * (half_pow + p + q) + 3)
    end
    return norm_a * norm_b * acc
end

function build_multipole_operators(data, L::Int, A_mass::Int; e_p::Float64=1.5, e_n::Float64=0.5)
    N = length(data.morbs)
    bL = ho_b2(A_mass)^(0.5 * L)
    Q = [zeros(ComplexF64, N, N) for _ in 1:(2 * L + 1)]
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.tz == mq.tz || continue
        oa = data.orbits[mp.orbit]; ob = data.orbits[mq.orbit]
        isodd(oa.l + ob.l + L) && continue
        (abs(oa.l - ob.l) <= L <= oa.l + ob.l) || continue
        dmu2 = mp.m2 - mq.m2
        isodd(dmu2) && continue
        mu = dmu2 ÷ 2
        (-L <= mu <= L) || continue
        (abs(oa.j2 - ob.j2) <= 2 * L <= oa.j2 + ob.j2) || continue

        R_rad = ho_r_pow_radial(oa.n, oa.l, ob.n, ob.l, L)
        abs(R_rad) < 1e-14 && continue

        ja = 0.5 * oa.j2; jb = 0.5 * ob.j2
        ma = 0.5 * mp.m2; mb = 0.5 * mq.m2
        sgn_rme = iseven((oa.j2 + 2 * L - 1) ÷ 2) ? 1.0 : -1.0
        rme = sgn_rme * sqrt((2.0 * L + 1.0) * Float64((oa.j2 + 1) * (ob.j2 + 1)) / (4.0 * pi)) *
              _CORE_NUM.wigner3j(ja, L, jb, 0.5, 0, -0.5)
        sgn_we = iseven((oa.j2 - mp.m2) ÷ 2) ? 1.0 : -1.0
        we = sgn_we * _CORE_NUM.wigner3j(ja, L, jb, -ma, mu, mb)
        eff_q = mp.tz < 0 ? e_p : e_n
        Q[mu + L + 1][p, q] = eff_q * bL * R_rad * rme * we
    end
    return Q
end

function build_parity_operator(data)::Matrix{ComplexF64}
    N = length(data.morbs)
    P = zeros(ComplexF64, N, N)
    for p in 1:N
        l = data.orbits[data.morbs[p].orbit].l
        P[p, p] = iseven(l) ? 1.0 + 0.0im : -1.0 + 0.0im
    end
    return P
end

# ---------------------------------------------------------------------------
# 4. Sparse Two-Body Hamiltonian & Exact Wick Matrix Elements
# ---------------------------------------------------------------------------

struct SparseH
    N::Int
    h::Matrix{ComplexF64}
    a::Vector{Int}
    b::Vector{Int}
    c::Vector{Int}
    d::Vector{Int}
    v::Vector{Float64}
end

function build_sparse_H(data)
    N = length(data.morbs)
    h = ComplexF64.(diagm(data.spe))
    a_v = Int[]; b_v = Int[]; c_v = Int[]; d_v = Int[]; val_v = Float64[]
    V = data.V
    @inbounds for d in 1:N, c in 1:N, b in 1:N, a in 1:N
        v = V[a, b, c, d]
        if abs(v) > 1e-13
            push!(a_v, a); push!(b_v, b); push!(c_v, c); push!(d_v, d); push!(val_v, 0.5 * v)
        end
    end
    return SparseH(N, h, a_v, b_v, c_v, d_v, val_v)
end

@inline function slater_two_body_energy(H::SparseH, rho_tr::Matrix{ComplexF64})::ComplexF64
    e1 = zero(ComplexF64)
    @inbounds for p in 1:H.N
        e1 += H.h[p, p] * rho_tr[p, p]
    end
    e2 = zero(ComplexF64)
    av = H.a; bv = H.b; cv = H.c; dv = H.d; vv = H.v
    @inbounds @simd for idx in eachindex(vv)
        e2 += vv[idx] * rho_tr[cv[idx], av[idx]] * rho_tr[dv[idx], bv[idx]]
    end
    return e1 + e2
end

@inline function bogoliubov_two_body_energy(
    H::SparseH,
    rho_tr::Matrix{ComplexF64},
    kap_ba::Matrix{ComplexF64},
    kap_ab_star::Matrix{ComplexF64},
)::ComplexF64
    e1 = zero(ComplexF64)
    @inbounds for p in 1:H.N
        e1 += H.h[p, p] * rho_tr[p, p]
    end
    e2 = zero(ComplexF64)
    av = H.a; bv = H.b; cv = H.c; dv = H.d; vv = H.v
    @inbounds @simd for idx in eachindex(vv)
        a = av[idx]; b = bv[idx]; c = cv[idx]; d = dv[idx]
        e2 += vv[idx] * (rho_tr[c, a] * rho_tr[d, b] + 0.5 * kap_ab_star[a, b] * kap_ba[d, c])
    end
    return e1 + e2
end

struct BogoliubovGCMState
    U::Matrix{ComplexF64}
    V::Matrix{ComplexF64}
    E_qp::Vector{Float64}
    n_occ::Int
end

function _extract_occupied_canonical(U::Matrix{ComplexF64}, V::Matrix{ComplexF64}, tol::Float64)
    VtV = 0.5 .* (V' * V .+ (V' * V)')
    F = eigen(Hermitian(VtV))
    v_scale = isempty(F.values) ? 1.0 : max(1.0, maximum(F.values))
    occ_tol2 = max(tol * tol, 1e-12 * v_scale)
    occ = findall(>(occ_tol2), F.values)
    W_occ = F.vectors[:, occ]
    U_occ = U * W_occ
    V_occ = V * W_occ
    lam = max.(F.values[occ], 0.0)
    norm_v = prod(x -> x^0.25, lam; init=1.0)
    return U_occ, V_occ, norm_v, length(occ)
end

"""
    robledo_pfaffian_overlap(Ua, Va, Ub, Vb; R=I, tol=1e-10) -> ComplexF64

Computes the exact Robledo-Bertsch Bogoliubov overlap `<Phi_a | R | Phi_b>` using
`AMPGCM3D.pfaffian` in the occupied canonical basis (`v_k^2 > tol^2`), cleanly handling
empty canonical orbitals (`v_k = 0`), number-parity mismatches (`0.0im`), and odd `n_occ`
blocked states with exact Robledo-Bertsch sign `iseven((n_occ_b * (n_occ_b + 1)) ÷ 2)`.
"""
function robledo_pfaffian_overlap(
    Ua::AbstractMatrix{<:Number},
    Va::AbstractMatrix{<:Number},
    Ub::AbstractMatrix{<:Number},
    Vb::AbstractMatrix{<:Number};
    R::AbstractMatrix{<:Number}=Matrix{ComplexF64}(I, size(Ua, 1), size(Ua, 1)),
    tol::Float64=1e-10,
)::ComplexF64
    n = size(Ua, 1)
    size(Ua, 2) == n && size(Va) == (n, n) && size(Ub) == (n, n) && size(Vb) == (n, n) ||
        throw(DimensionMismatch("Ua, Va, Ub, Vb must all be square n x n matrices"))
    size(R) == (n, n) || throw(DimensionMismatch("R must be an n x n matrix"))

    Ua_c = Matrix{ComplexF64}(Ua)
    Va_c = Matrix{ComplexF64}(Va)
    Ub_c = Matrix{ComplexF64}(Ub)
    Vb_c = Matrix{ComplexF64}(Vb)
    R_c  = Matrix{ComplexF64}(R)

    Uoa, Voa, na, n_occ_a = _extract_occupied_canonical(Ua_c, Va_c, tol)
    Uob, Vob, nb, n_occ_b = _extract_occupied_canonical(Ub_c, Vb_c, tol)

    if isodd(n_occ_a + n_occ_b)
        return 0.0 + 0.0im
    end
    if n_occ_a == 0 && n_occ_b == 0
        n == 0 && return 1.0 + 0.0im
        return sqrt(det(Ua_c' * conj.(R_c) * Ub_c))
    end

    M11 = transpose(Vob) * Uob
    M12 = -(transpose(Vob) * transpose(R_c) * conj.(Voa))
    M21 = Voa' * R_c * Vob
    M22 = Uoa' * conj.(Voa)
    M = [M11 M12; M21 M22]
    M .= 0.5 .* (M .- transpose(M))

    pf = pfaffian(M)
    sgn = iseven((n_occ_b * (n_occ_b + 1)) ÷ 2) ? 1.0 : -1.0
    return sgn * pf / (na * nb)
end

"""
    robledo_pfaffian_wick(Ua, Va, Ub, Vb; R=I, tol=1e-10)

Computes the Robledo-Bertsch overlap `ov = <Phi_a | R | Phi_b>` together with the
Generalized Wick Theorem transition density and anomalous pairing tensors
`(; ov, rho_tr, kap_ba, kap_ab_star)` when `abs(ov) >= 1e-13`.
"""
function robledo_pfaffian_wick(
    Ua::AbstractMatrix{<:Number},
    Va::AbstractMatrix{<:Number},
    Ub::AbstractMatrix{<:Number},
    Vb::AbstractMatrix{<:Number};
    R::AbstractMatrix{<:Number}=Matrix{ComplexF64}(I, size(Ua, 1), size(Ua, 1)),
    tol::Float64=1e-10,
)
    n = size(Ua, 1)
    Ua_c = Matrix{ComplexF64}(Ua)
    Va_c = Matrix{ComplexF64}(Va)
    Ub_c = Matrix{ComplexF64}(Ub)
    Vb_c = Matrix{ComplexF64}(Vb)
    R_c  = Matrix{ComplexF64}(R)

    ov = robledo_pfaffian_overlap(Ua_c, Va_c, Ub_c, Vb_c; R=R_c, tol=tol)
    if abs(ov) < 1e-13
        z = zeros(ComplexF64, n, n)
        return (ov=0.0 + 0.0im, rho_tr=z, kap_ba=copy(z), kap_ab_star=copy(z))
    end

    Ub_rot = conj.(R_c) * Ub_c
    Vb_rot = R_c * Vb_c
    O = Ua_c' * Ub_rot .+ Va_c' * Vb_rot
    F_lu = lu(O; check=false)
    if !issuccess(F_lu)
        z = zeros(ComplexF64, n, n)
        return (ov=0.0 + 0.0im, rho_tr=z, kap_ba=copy(z), kap_ab_star=copy(z))
    end
    invO = inv(F_lu)
    rho_tr = Vb_rot * invO * Va_c'
    kap_ba = conj.(Ua_c) * transpose(invO) * transpose(Vb_rot)
    kap_ab_star = conj.(Va_c) * transpose(invO) * transpose(Ub_rot)
    return (ov=ov, rho_tr=rho_tr, kap_ba=kap_ba, kap_ab_star=kap_ab_star)
end

function _build_mscheme_time_reversal(data)::Matrix{Float64}
    N = length(data.morbs)
    T = zeros(Float64, N, N)
    for (p, mp) in enumerate(data.morbs)
        for (q, mq) in enumerate(data.morbs)
            if mp.orbit == mq.orbit && mp.tz == mq.tz && mp.m2 == -mq.m2
                sgn = isodd((mp.j2 - mp.m2) ÷ 2) ? -1.0 : 1.0
                T[q, p] = sgn
                break
            end
        end
    end
    return T
end

"""
    bogoliubov_states_from_rhb(rmf, rmf_3d, data, Z, N; beta_list=nothing, g_pair=0.35) -> Vector{BogoliubovGCMState}

Constructs deformed Bogoliubov `(U, V)` generator-coordinate states satisfying
`U^T V + V^T U = 0` and `U^† U + V^† V = I`, seeded from converged microscopic/3D RHB
single-particle energies, pairing gaps, and quadrupole deformations.
"""
function bogoliubov_states_from_rhb(
    rmf,
    rmf_3d,
    data,
    Z::Int,
    N::Int;
    beta_list::Union{Nothing,AbstractVector{<:Real}}=nothing,
    g_pair::Float64=0.35,
)::Vector{BogoliubovGCMState}
    N_m = length(data.morbs)
    H_gcm = build_sparse_H(data)
    Q2_gcm = build_full_quadrupole_tensors(data)
    T_op = _build_mscheme_time_reversal(data)

    all_p = all(m -> m.tz < 0, data.morbs)
    all_n = all(m -> m.tz > 0, data.morbs)
    n_val = if all_p
        Z >= 28 ? clamp(Z - 28, 1, N_m - 1) : clamp(Z >= 20 ? Z - 20 : Z - 8, 1, N_m - 1)
    elseif all_n
        N >= 28 ? clamp(N - 28, 1, N_m - 1) : clamp(N >= 20 ? N - 20 : N - 8, 1, N_m - 1)
    else
        clamp((Z >= 28 ? Z - 28 : Z - 20) + (N >= 28 ? N - 28 : N - 20), 2, N_m - 2)
    end

    # Pairing gap seed from 3D/spherical RHB + g_pair scaling
    delta_fb = 12.0 / sqrt(Float64(Z + N))
    delta_seed = delta_fb
    if rmf !== nothing
        d_src = all_n ? rmf.Delta_n : rmf.Delta_p
        vals = filter(x -> isfinite(x) && abs(x) > 1e-4, d_src)
        !isempty(vals) && (delta_seed = clamp(sum(abs, vals) / length(vals), 0.35, 2.5))
    end
    if rmf_3d !== nothing
        d3 = all_n ? (hasproperty(rmf_3d, :delta_n) ? rmf_3d.delta_n : 0.0) :
                     (hasproperty(rmf_3d, :delta_p) ? rmf_3d.delta_p : 0.0)
        isfinite(d3) && d3 > 0.15 && (delta_seed = clamp(Float64(d3), 0.35, 2.5))
    end
    Delta = clamp(delta_seed * max(0.25, g_pair / 0.35), 0.30, 3.0)

    b_list = if beta_list !== nothing
        Float64.(collect(beta_list))
    else
        b0 = (rmf_3d !== nothing && hasproperty(rmf_3d, :beta) && isfinite(rmf_3d.beta) && rmf_3d.beta > 0.04) ?
             clamp(Float64(rmf_3d.beta), 0.08, 0.40) : 0.22
        Float64[max(0.05, b0 - 0.08), b0, min(0.45, b0 + 0.08)]
    end

    out = BogoliubovGCMState[]
    h0 = real.(0.5 .* (H_gcm.h .+ H_gcm.h'))
    q20 = real.(0.5 .* (Q2_gcm.Q2[3] .+ Q2_gcm.Q2[3]'))

    for b2 in b_list
        h_def = Symmetric(h0 .- (3.0 * b2) .* q20)
        F = eigen(h_def)
        evals, vecs = F.values, F.vectors

        used = falses(N_m)
        pairs = Tuple{Vector{Float64}, Vector{Float64}, Float64}[]
        for i in 1:N_m
            used[i] && continue
            used[i] = true
            v1 = vecs[:, i]
            tv1 = T_op * v1
            tv1 .-= dot(v1, tv1) .* v1
            best_j = 0
            best_ov = -1.0
            for j in (i + 1):N_m
                used[j] && continue
                abs(evals[j] - evals[i]) > 1e-6 && continue
                ov = abs(dot(vecs[:, j], tv1))
                if ov > best_ov
                    best_ov = ov
                    best_j = j
                end
            end
            if best_j > 0
                used[best_j] = true
                v2_raw = T_op * v1
                v2_raw .-= dot(v1, v2_raw) .* v1
                nrm = norm(v2_raw)
                v2 = nrm > 1e-12 ? (v2_raw ./ nrm) : vecs[:, best_j]
                push!(pairs, (v1, v2, 0.5 * (evals[i] + evals[best_j])))
            else
                v2 = T_op * v1
                v2 ./= max(1e-12, norm(v2))
                push!(pairs, (v1, v2, evals[i]))
            end
        end

        n_pairs = length(pairs)
        e_pairs = Float64[p[3] for p in pairs]
        is_odd_val = isodd(n_val)
        n_pair_target = is_odd_val ? Float64(n_val - 1) : Float64(n_val)

        # Pick blocked pair if odd valence number
        blk_pair = 0
        if is_odd_val
            # Estimate Fermi index by filling pairs
            k_est = clamp(ceil(Int, 0.5 * n_val), 1, n_pairs)
            blk_pair = k_est
        end

        active_pairs = [k for k in 1:n_pairs if k != blk_pair]
        lam = 0.0
        if !isempty(active_pairs)
            f_occ(mu) = sum(1.0 - (e_pairs[k] - mu) / sqrt((e_pairs[k] - mu)^2 + Delta^2) for k in active_pairs) - n_pair_target
            lo, hi = minimum(e_pairs) - 15.0, maximum(e_pairs) + 15.0
            for _ in 1:80
                mid = 0.5 * (lo + hi)
                if f_occ(mid) < 0.0
                    lo = mid
                else
                    hi = mid
                end
            end
            lam = 0.5 * (lo + hi)
        end

        U = zeros(ComplexF64, N_m, N_m)
        V = zeros(ComplexF64, N_m, N_m)
        E_qp = zeros(Float64, N_m)
        n_occ_cnt = 0
        for k in 1:n_pairs
            v1, v2, ek = pairs[k]
            c1, c2 = 2 * k - 1, 2 * k
            if k == blk_pair
                # Exact blocked mode: c1 occupied (u=0, v=1), c2 empty (u=1, v=0)
                Eqp_k = hypot(ek - lam, Delta)
                E_qp[c1] = Eqp_k
                E_qp[c2] = Eqp_k
                V[:, c1] .= ComplexF64.(v1)
                U[:, c2] .= ComplexF64.(v2)
                n_occ_cnt += 1
            else
                Eqp_k = sqrt((ek - lam)^2 + Delta^2)
                vk2 = 0.5 * (1.0 - (ek - lam) / Eqp_k)
                vk = sqrt(clamp(vk2, 0.0, 1.0))
                uk = sqrt(clamp(1.0 - vk2, 0.0, 1.0))
                E_qp[c1] = Eqp_k
                E_qp[c2] = Eqp_k
                U[:, c1] .= ComplexF64.(uk .* v1)
                U[:, c2] .= ComplexF64.(uk .* v2)
                V[:, c1] .= ComplexF64.((-vk) .* v2)
                V[:, c2] .= ComplexF64.(vk .* v1)
                if vk > 1e-10
                    n_occ_cnt += 2
                end
            end
        end

        push!(out, BogoliubovGCMState(U, V, E_qp, n_occ_cnt))
    end
    return out
end

function slater_fock_matrix(H::SparseH, rho::Matrix{Float64})::Matrix{Float64}
    F = real.(H.h)
    av = H.a; bv = H.b; cv = H.c; dv = H.d; vv = H.v
    @inbounds for idx in eachindex(vv)
        F[av[idx], cv[idx]] += 2.0 * vv[idx] * rho[dv[idx], bv[idx]]
    end
    return 0.5 .* (F .+ F')
end

function extract_slater_orbitals(rho::Matrix{Float64}, A_val::Int)
    F = eigen(Symmetric(0.5 .* (rho .+ rho')))
    idx = sortperm(F.values; rev=true)[1:A_val]
    @assert minimum(F.values[idx]) > 0.99 "Reference state is not a clean Slater determinant! min occ=$(minimum(F.values[idx]))"
    return ComplexF64.(F.vectors[:, idx])
end

function solve_constrained_octupole_slater(H::SparseH, Q30::Matrix{Float64}, C0::Matrix{ComplexF64},
                                            lam3::Float64; n_iter::Int=60)
    A_val = size(C0, 2)
    rho = real.(C0 * C0')
    F0 = slater_fock_matrix(H, rho)
    F_seed = Symmetric(F0 .- (lam3 == 0.0 ? 0.0 : (lam3 + 0.15)) .* Q30)
    C = eigvecs(F_seed)[:, 1:A_val]
    for _ in 1:n_iter
        rho_new = C * C'
        rho = 0.5 .* rho .+ 0.5 .* rho_new
        F = slater_fock_matrix(H, rho) .- lam3 .* Q30
        C_new = eigvecs(Symmetric(F))[:, 1:A_val]
        if norm(C_new * C_new' - C * C') < 1e-11
            C = C_new
            break
        end
        C = C_new
    end
    return ComplexF64.(C)
end

struct EulerGrid
    alphas::Vector{Float64}
    betas::Vector{Float64}
    gammas::Vector{Float64}
    w_alpha::Float64
    w_beta::Vector{Float64}
    w_gamma::Float64
    m2_list::Vector{Float64}
    Ry_list::Vector{Matrix{ComplexF64}}
end

function build_euler_grid(data, Jops; n_alpha::Int=12, n_beta::Int=16, n_gamma::Int=12)
    alphas = [2.0 * pi * (a - 1) / n_alpha for a in 1:n_alpha]
    gammas = [2.0 * pi * (g - 1) / n_gamma for g in 1:n_gamma]
    cb, wb = gauss_legendre(n_beta)
    betas = acos.(cb)
    w_alpha = 2.0 * pi / n_alpha
    w_gamma = 2.0 * pi / n_gamma
    m2_list = [0.5 * mp.m2 for mp in data.morbs]
    Ry_list = [exp(-1.0im * beta * Jops.Jy) for beta in betas]
    return EulerGrid(alphas, betas, gammas, w_alpha, wb, w_gamma, m2_list, Ry_list)
end

# ---------------------------------------------------------------------------
# 5. Core 3D AMP + Parity Kernel Evaluator & Hill-Wheeler Solver
# ---------------------------------------------------------------------------

struct RotatedKernels
    J_list::Vector{Int}
    parity::Int
    Nmat::Dict{Int, Matrix{ComplexF64}}
    Hmat::Dict{Int, Matrix{ComplexF64}}
end

function compute_amp_gcm_kernels(
    states::Vector{Matrix{ComplexF64}},
    H::SparseH,
    Pi_op::Matrix{ComplexF64},
    grid::EulerGrid,
    J_list::Vector{Int};
    parity::Int=1,
    need_parity_mix::Bool=false,
    Q2::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
    Q3::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
    pi_Q_source::Int=1
)
    Mst = length(states)
    Jmax = maximum(J_list)

    Nmat = Dict(J => zeros(ComplexF64, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Hmat = Dict(J => zeros(ComplexF64, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Q2int = Q2 === nothing ? nothing : Dict(J => zeros(ComplexF64, 5, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Q3int = Q3 === nothing ? nothing : Dict(J => zeros(ComplexF64, 7, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)

    nA = length(grid.alphas); nB = length(grid.betas); nG = length(grid.gammas)
    N = H.N
    pi_signs = need_parity_mix ? ((+1, 0.5), (-1, 0.5 * Float64(parity))) : ((+1, 1.0),)

    d_tab = Dict{Int, Array{Float64, 3}}()
    for J in J_list
        arr = zeros(Float64, 2J + 1, 2J + 1, nB)
        for ib in 1:nB, K in -J:J, M in -J:J
            arr[M + J + 1, K + J + 1, ib] = wigner_d(J, M, K, grid.betas[ib])
        end
        d_tab[J] = arr
    end

    phaseA = Vector{ComplexF64}(undef, N)
    phaseG = Vector{ComplexF64}(undef, N)
    Rmat = Matrix{ComplexF64}(undef, N, N)
    Ca_dag = [Matrix(c') for c in states]
    Pi_states = [Pi_op * c for c in states]

    expA_pos = [exp(1.0im * K * alpha) for K in -Jmax:Jmax, alpha in grid.alphas]
    expG_pos = [exp(1.0im * K * gamma) for K in -Jmax:Jmax, gamma in grid.gammas]

    vol_factor = grid.w_alpha * grid.w_gamma / (8.0 * pi^2)

    for (sp, coef_p) in pi_signs
        coef_Q = need_parity_mix ? (sp == 1 ? 0.5 : 0.5 * Float64(pi_Q_source)) : 1.0
        for ib in 1:nB
            wb_vol = grid.w_beta[ib] * vol_factor
            Ry = grid.Ry_list[ib]
            ON_ag  = zeros(ComplexF64, nA, nG, Mst, Mst)
            OH_ag  = zeros(ComplexF64, nA, nG, Mst, Mst)
            OQ2_ag = Q2 === nothing ? nothing : zeros(ComplexF64, 5, nA, nG, Mst, Mst)
            OQ3_ag = Q3 === nothing ? nothing : zeros(ComplexF64, 7, nA, nG, Mst, Mst)

            for ia in 1:nA
                alpha = grid.alphas[ia]
                @inbounds for p in 1:N
                    phaseA[p] = exp(-1.0im * alpha * grid.m2_list[p])
                end
                RA = phaseA .* Ry
                for ig in 1:nG
                    gamma = grid.gammas[ig]
                    @inbounds for q in 1:N
                        phaseG[q] = exp(-1.0im * gamma * grid.m2_list[q])
                    end
                    @inbounds for q in 1:N, p in 1:N
                        Rmat[p, q] = RA[p, q] * phaseG[q]
                    end

                    for b in 1:Mst
                        Cb_rot = Rmat * (sp == 1 ? states[b] : Pi_states[b])
                        for a in 1:Mst
                            S_ab = Ca_dag[a] * Cb_rot
                            F_lu = lu(S_ab; check=false)
                            ov = det(F_lu)
                            abs(ov) < 1e-13 && continue
                            invS_Ca = F_lu \ Ca_dag[a]
                            rho_tr = Cb_rot * invS_Ca
                            ON_ag[ia, ig, a, b] = ov
                            OH_ag[ia, ig, a, b] = ov * slater_two_body_energy(H, rho_tr)
                            if Q2 !== nothing
                                for m in 1:5
                                    OQ2_ag[m, ia, ig, a, b] = ov * tr(Q2[m] * rho_tr)
                                end
                            end
                            if Q3 !== nothing
                                for m in 1:7
                                    OQ3_ag[m, ia, ig, a, b] = ov * tr(Q3[m] * rho_tr)
                                end
                            end
                        end
                    end
                end
            end

            for b in 1:Mst, a in 1:Mst
                ON_sub = @view ON_ag[:, :, a, b]
                OH_sub = @view OH_ag[:, :, a, b]
                FN = expA_pos * ON_sub * transpose(expG_pos)
                FH = expA_pos * OH_sub * transpose(expG_pos)

                for J in J_list
                    wJ = Float64(2 * J + 1) * wb_vol
                    off = Jmax - J
                    dJ = @view d_tab[J][:, :, ib]
                    NJ = Nmat[J]; HJ = Hmat[J]
                    nK = 2 * J + 1
                    row0 = (a - 1) * nK; col0 = (b - 1) * nK
                    @inbounds for kp in 1:nK, k in 1:nK
                        f = wJ * dJ[k, kp]
                        NJ[row0 + k, col0 + kp] += coef_p * f * FN[off + k, off + kp]
                        HJ[row0 + k, col0 + kp] += coef_p * f * FH[off + k, off + kp]
                    end
                end

                if Q2 !== nothing
                    for m in 1:5
                        OQ2_sub = @view OQ2_ag[m, :, :, a, b]
                        FQ2 = expA_pos * OQ2_sub * transpose(expG_pos)
                        for J in J_list
                            wJ = Float64(2 * J + 1) * wb_vol
                            off = Jmax - J; dJ = @view d_tab[J][:, :, ib]
                            nK = 2 * J + 1
                            row0 = (a - 1) * nK; col0 = (b - 1) * nK
                            QI = Q2int[J]
                            @inbounds for kp in 1:nK, k in 1:nK
                                QI[m, row0 + k, col0 + kp] += coef_Q * wJ * dJ[k, kp] * FQ2[off + k, off + kp]
                            end
                        end
                    end
                end
                if Q3 !== nothing
                    for m in 1:7
                        OQ3_sub = @view OQ3_ag[m, :, :, a, b]
                        FQ3 = expA_pos * OQ3_sub * transpose(expG_pos)
                        for J in J_list
                            wJ = Float64(2 * J + 1) * wb_vol
                            off = Jmax - J; dJ = @view d_tab[J][:, :, ib]
                            nK = 2 * J + 1
                            row0 = (a - 1) * nK; col0 = (b - 1) * nK
                            QI = Q3int[J]
                            @inbounds for kp in 1:nK, k in 1:nK
                                QI[m, row0 + k, col0 + kp] += coef_Q * wJ * dJ[k, kp] * FQ3[off + k, off + kp]
                            end
                        end
                    end
                end
            end
        end
    end

    return (Nmat=Nmat, Hmat=Hmat, Q2int=Q2int, Q3int=Q3int)
end

function compute_amp_gcm_kernels(
    states::Vector{BogoliubovGCMState},
    H::SparseH,
    Pi_op::Matrix{ComplexF64},
    grid::EulerGrid,
    J_list::Vector{Int};
    parity::Int=1,
    need_parity_mix::Bool=false,
    Q2::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
    Q3::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
    pi_Q_source::Int=1,
    tol::Float64=1e-10,
)
    Mst = length(states)
    Jmax = maximum(J_list)

    Nmat = Dict(J => zeros(ComplexF64, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Hmat = Dict(J => zeros(ComplexF64, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Q2int = Q2 === nothing ? nothing : Dict(J => zeros(ComplexF64, 5, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)
    Q3int = Q3 === nothing ? nothing : Dict(J => zeros(ComplexF64, 7, Mst * (2J + 1), Mst * (2J + 1)) for J in J_list)

    nA = length(grid.alphas); nB = length(grid.betas); nG = length(grid.gammas)
    N = H.N
    pi_signs = need_parity_mix ? ((+1, 0.5), (-1, 0.5 * Float64(parity))) : ((+1, 1.0),)

    d_tab = Dict{Int, Array{Float64, 3}}()
    for J in J_list
        arr = zeros(Float64, 2J + 1, 2J + 1, nB)
        for ib in 1:nB, K in -J:J, M in -J:J
            arr[M + J + 1, K + J + 1, ib] = wigner_d(J, M, K, grid.betas[ib])
        end
        d_tab[J] = arr
    end

    phaseA = Vector{ComplexF64}(undef, N)
    phaseG = Vector{ComplexF64}(undef, N)
    Rmat = Matrix{ComplexF64}(undef, N, N)
    Pi_U = [Pi_op * st.U for st in states]
    Pi_V = [Pi_op * st.V for st in states]

    expA_pos = [exp(1.0im * K * alpha) for K in -Jmax:Jmax, alpha in grid.alphas]
    expG_pos = [exp(1.0im * K * gamma) for K in -Jmax:Jmax, gamma in grid.gammas]

    vol_factor = grid.w_alpha * grid.w_gamma / (8.0 * pi^2)

    for (sp, coef_p) in pi_signs
        coef_Q = need_parity_mix ? (sp == 1 ? 0.5 : 0.5 * Float64(pi_Q_source)) : 1.0
        for ib in 1:nB
            wb_vol = grid.w_beta[ib] * vol_factor
            Ry = grid.Ry_list[ib]
            ON_ag  = zeros(ComplexF64, nA, nG, Mst, Mst)
            OH_ag  = zeros(ComplexF64, nA, nG, Mst, Mst)
            OQ2_ag = Q2 === nothing ? nothing : zeros(ComplexF64, 5, nA, nG, Mst, Mst)
            OQ3_ag = Q3 === nothing ? nothing : zeros(ComplexF64, 7, nA, nG, Mst, Mst)

            for ia in 1:nA
                alpha = grid.alphas[ia]
                @inbounds for p in 1:N
                    phaseA[p] = exp(-1.0im * alpha * grid.m2_list[p])
                end
                RA = phaseA .* Ry
                for ig in 1:nG
                    gamma = grid.gammas[ig]
                    @inbounds for q in 1:N
                        phaseG[q] = exp(-1.0im * gamma * grid.m2_list[q])
                    end
                    @inbounds for q in 1:N, p in 1:N
                        Rmat[p, q] = RA[p, q] * phaseG[q]
                    end

                    for b in 1:Mst
                        Ub_p = sp == 1 ? states[b].U : Pi_U[b]
                        Vb_p = sp == 1 ? states[b].V : Pi_V[b]
                        for a in 1:Mst
                            w = robledo_pfaffian_wick(states[a].U, states[a].V, Ub_p, Vb_p; R=Rmat, tol=tol)
                            abs(w.ov) < 1e-13 && continue
                            ON_ag[ia, ig, a, b] = w.ov
                            OH_ag[ia, ig, a, b] = w.ov * bogoliubov_two_body_energy(H, w.rho_tr, w.kap_ba, w.kap_ab_star)
                            if Q2 !== nothing
                                for m in 1:5
                                    OQ2_ag[m, ia, ig, a, b] = w.ov * tr(Q2[m] * w.rho_tr)
                                end
                            end
                            if Q3 !== nothing
                                for m in 1:7
                                    OQ3_ag[m, ia, ig, a, b] = w.ov * tr(Q3[m] * w.rho_tr)
                                end
                            end
                        end
                    end
                end
            end

            for b in 1:Mst, a in 1:Mst
                ON_sub = @view ON_ag[:, :, a, b]
                OH_sub = @view OH_ag[:, :, a, b]
                FN = expA_pos * ON_sub * transpose(expG_pos)
                FH = expA_pos * OH_sub * transpose(expG_pos)

                for J in J_list
                    wJ = Float64(2 * J + 1) * wb_vol
                    off = Jmax - J
                    dJ = @view d_tab[J][:, :, ib]
                    NJ = Nmat[J]; HJ = Hmat[J]
                    nK = 2 * J + 1
                    row0 = (a - 1) * nK; col0 = (b - 1) * nK
                    @inbounds for kp in 1:nK, k in 1:nK
                        f = wJ * dJ[k, kp]
                        NJ[row0 + k, col0 + kp] += coef_p * f * FN[off + k, off + kp]
                        HJ[row0 + k, col0 + kp] += coef_p * f * FH[off + k, off + kp]
                    end
                end

                if Q2 !== nothing
                    for m in 1:5
                        OQ2_sub = @view OQ2_ag[m, :, :, a, b]
                        FQ2 = expA_pos * OQ2_sub * transpose(expG_pos)
                        for J in J_list
                            wJ = Float64(2 * J + 1) * wb_vol
                            off = Jmax - J; dJ = @view d_tab[J][:, :, ib]
                            nK = 2 * J + 1
                            row0 = (a - 1) * nK; col0 = (b - 1) * nK
                            QI = Q2int[J]
                            @inbounds for kp in 1:nK, k in 1:nK
                                QI[m, row0 + k, col0 + kp] += coef_Q * wJ * dJ[k, kp] * FQ2[off + k, off + kp]
                            end
                        end
                    end
                end
                if Q3 !== nothing
                    for m in 1:7
                        OQ3_sub = @view OQ3_ag[m, :, :, a, b]
                        FQ3 = expA_pos * OQ3_sub * transpose(expG_pos)
                        for J in J_list
                            wJ = Float64(2 * J + 1) * wb_vol
                            off = Jmax - J; dJ = @view d_tab[J][:, :, ib]
                            nK = 2 * J + 1
                            row0 = (a - 1) * nK; col0 = (b - 1) * nK
                            QI = Q3int[J]
                            @inbounds for kp in 1:nK, k in 1:nK
                                QI[m, row0 + k, col0 + kp] += coef_Q * wJ * dJ[k, kp] * FQ3[off + k, off + kp]
                            end
                        end
                    end
                end
            end
        end
    end

    return (Nmat=Nmat, Hmat=Hmat, Q2int=Q2int, Q3int=Q3int)
end

"""
    solve_hill_wheeler_ozaki(N_raw, H_raw; norm_cut=1e-5, tol=1e-12, maxiter=80,
                             use_gpu=false, use_crt=true, num_moduli=16, min_dim=256,
                             sign_filter=true, sign_maxiter=65, cuda_mod=nothing, crt_gemm_fn=nothing)

SVD-free and eigendecomposition-free whitening for the Hill-Wheeler norm matrix
`N` via coupled Newton-Schulz inverse square root in the real doubled-real embedding.
Runs on CPU by default (`use_gpu=false`); when `use_gpu=true` and CUDA is loaded and
functional, dispatches through `crt_gemm_fn` / `Ozaki2CRT` or cuBLAS.
"""
function solve_hill_wheeler_ozaki(N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                                  norm_cut::Float64=1e-5, tol::Float64=1e-12,
                                  maxiter::Int=80, use_gpu::Bool=false,
                                  use_crt::Bool=true, num_moduli::Int=16,
                                  min_dim::Int=256, sign_filter::Bool=true,
                                  sign_maxiter::Int=65,
                                  cuda_mod=nothing, crt_gemm_fn=nothing)
    n = size(N_raw, 1)
    Ns = 0.5 .* (N_raw .+ N_raw')
    Hs = 0.5 .* (H_raw .+ H_raw')
    N_dr = Float64[real(Ns) -imag(Ns); imag(Ns) real(Ns)]
    N_dr = 0.5 .* (N_dr .+ N_dr')

    n2 = 2 * n
    nrmN = norm(N_dr)
    if nrmN == 0.0
        return (evals=Float64[], vecs=zeros(ComplexF64, n, 0), norm_eigs=Float64[],
                W=zeros(ComplexF64, n, n), P=zeros(ComplexF64, n, n),
                iters=0, converged=true, wnw_p_err=0.0, proj_idem=0.0, elapsed=0.0)
    end

    cmod = use_gpu ? _resolve_cuda(cuda_mod) : nothing
    crt_fn = (cmod !== nothing && use_crt && n2 >= min_dim) ? _resolve_crt_gemm(crt_gemm_fn; num_moduli=num_moduli) : nothing

    t0 = time_ns()
    iters = 0
    converged = false

    v_init = Float64[(i % 2 == 0 ? 1.0 : 0.7) + 0.13 * cos(Float64(i)) for i in 1:n2]
    v_init ./= norm(v_init)

    W_dr = if cmod !== nothing
        CuMat = cmod.CuMatrix{Float64}
        CuVec = cmod.CuVector{Float64}
        N_gpu = CuMat(N_dr)
        v = CuVec(v_init)
        w = cmod.zeros(Float64, n2)
        sigma = 0.0
        for _ in 1:30
            mul!(w, N_gpu, v)
            nw = norm(w)
            nw == 0.0 && break
            w ./= nw
            sigma = abs(dot(v, N_gpu * w))
            copyto!(v, w)
        end
        sigma_ub = max(sigma, norm(N_gpu * v)) * 1.02
        alpha = 1.0 / max(sigma_ub, 1e-30)

        Y2 = cmod.zeros(Float64, n2, n2)
        T = cmod.zeros(Float64, n2, n2)
        Y_next = cmod.zeros(Float64, n2, n2)
        diff_buf = cmod.zeros(Float64, n2, n2)
        I_gpu = CuMat(Matrix{Float64}(I, n2, n2))

        gemm_fn! = crt_fn !== nothing ? crt_fn : ((C, A, B) -> mul!(C, A, B))

        cut_thresh_filter = norm_cut * max(1.0, sigma_ub)
        W_res_gpu = if sign_filter && cut_thresh_filter > 0.0
            S = (N_gpu .- cut_thresh_filter .* I_gpu) .* (1.0 / (sigma_ub + cut_thresh_filter))
            prev_s_step = Inf
            for k in 1:sign_maxiter
                gemm_fn!(Y2, S, S)
                @. T = 0.5 * (3.0 * I_gpu - Y2)
                gemm_fn!(Y_next, S, T)
                if !all(isfinite, Y_next) || norm(Y_next) > 1e12
                    break
                end
                diff_buf .= Y_next .- S
                rel_step = norm(diff_buf) / max(norm(Y_next), 1e-30)
                if rel_step < tol
                    copyto!(S, Y_next)
                    gemm_fn!(Y2, S, S)
                    @. T = 0.5 * (3.0 * I_gpu - Y2)
                    gemm_fn!(Y_next, S, T)
                    all(isfinite, Y_next) && copyto!(S, Y_next)
                    break
                end
                if k >= 20 && rel_step < 1e-8 && rel_step >= 0.8 * prev_s_step
                    copyto!(S, Y_next)
                    break
                end
                copyto!(S, Y_next)
                prev_s_step = rel_step
            end
            P_pos = 0.5 .* (I_gpu .+ S)
            P_pos .= 0.5 .* (P_pos .+ P_pos')
            gemm_fn!(Y2, N_gpu, P_pos)
            gemm_fn!(T, P_pos, Y2)
            T .= 0.5 .* (T .+ T')
            N_work = copy(T)
            P_ref = P_pos

            Y = N_work .* alpha
            Z = copy(P_ref)
            Z_next = cmod.zeros(Float64, n2, n2)
            ZY = Y2
            prev_rel_step = Inf
            for m in 1:maxiter
                iters = m
                gemm_fn!(ZY, Z, Y)
                @. T = 0.5 * (3.0 * P_ref - ZY)
                gemm_fn!(Y_next, Y, T)
                gemm_fn!(Z_next, T, Z)
                if !all(isfinite, Z_next) || !all(isfinite, Y_next) || norm(Z_next) > 1e12
                    converged = false
                    break
                end
                diff_buf .= Z_next .- Z
                rel_step = norm(diff_buf) / max(1.0, norm(Z_next))
                if rel_step < tol
                    copyto!(Y, Y_next); copyto!(Z, Z_next)
                    gemm_fn!(ZY, Z, Y)
                    @. T = 0.5 * (3.0 * P_ref - ZY)
                    gemm_fn!(Y_next, Y, T)
                    gemm_fn!(Z_next, T, Z)
                    if all(isfinite, Z_next)
                        copyto!(Y, Y_next); copyto!(Z, Z_next)
                        iters += 1
                        converged = true
                    end
                    break
                end
                if m >= 12 && rel_step < 1e-9 && rel_step >= 0.8 * prev_rel_step
                    copyto!(Y, Y_next); copyto!(Z, Z_next)
                    converged = true
                    break
                end
                copyto!(Y, Y_next); copyto!(Z, Z_next)
                prev_rel_step = rel_step
            end
            Z
        else
            N_s = N_gpu .* alpha
            Y = copy(N_s)
            prev_rel_step = Inf
            for m in 1:maxiter
                iters = m
                gemm_fn!(Y2, Y, Y)
                gemm_fn!(T, N_s, Y2)
                @. T = 0.5 * (3.0 * I_gpu - T)
                gemm_fn!(Y_next, Y, T)
                if !all(isfinite, Y_next) || norm(Y_next) > 1e12
                    converged = false
                    break
                end
                diff_buf .= Y_next .- Y
                rel_step = norm(diff_buf) / max(norm(Y_next), 1e-30)
                if rel_step < tol
                    copyto!(Y, Y_next)
                    gemm_fn!(Y2, Y, Y)
                    gemm_fn!(T, N_s, Y2)
                    @. T = 0.5 * (3.0 * I_gpu - T)
                    gemm_fn!(Y_next, Y, T)
                    if all(isfinite, Y_next)
                        copyto!(Y, Y_next)
                        iters += 1
                        converged = true
                    end
                    break
                end
                if m >= 12 && rel_step < 1e-8 && rel_step >= 0.8 * prev_rel_step
                    converged = true
                    break
                end
                copyto!(Y, Y_next)
                prev_rel_step = rel_step
            end
            Y
        end
        cmod.synchronize()
        Array(W_res_gpu) .* sqrt(alpha)
    else
        # Pure CPU coupled Newton-Schulz (with optional Ozaki2 CPU CRT GEMM if requested & dim >= min_dim)
        cpu_gemm! = if use_crt && n2 >= min_dim && _OZAKI2_MOD !== nothing
            (C, A, B) -> _OZAKI2_MOD.crt_dgemm_cpu!(C, A, B; alpha=1.0, beta=0.0, num_moduli=num_moduli)
        else
            (C, A, B) -> mul!(C, A, B)
        end

        v = copy(v_init)
        sigma = 0.0
        for _ in 1:30
            w = N_dr * v
            nw = norm(w)
            nw == 0.0 && break
            w ./= nw
            sigma = abs(dot(v, N_dr * w))
            v .= w
        end
        sigma_ub = max(sigma, norm(N_dr * v)) * 1.02
        alpha = 1.0 / max(sigma_ub, 1e-30)

        I_n2 = Matrix{Float64}(I, n2, n2)
        N_work = N_dr
        P_ref = I_n2
        S2 = zeros(Float64, n2, n2)
        S3 = zeros(Float64, n2, n2)
        cut_thresh_filter = norm_cut * max(1.0, sigma_ub)
        if sign_filter && cut_thresh_filter > 0.0
            S = (N_dr .- cut_thresh_filter .* I_n2) .* (1.0 / (sigma_ub + cut_thresh_filter))
            prev_s_step = Inf
            for k in 1:sign_maxiter
                cpu_gemm!(S2, S, S)
                @. S3 = 0.5 * (3.0 * I_n2 - S2)
                S_next = similar(S)
                cpu_gemm!(S_next, S, S3)
                rel_step = norm(S_next - S) / max(norm(S_next), 1e-30)
                if rel_step < tol
                    cpu_gemm!(S2, S_next, S_next)
                    @. S3 = 0.5 * (3.0 * I_n2 - S2)
                    cpu_gemm!(S, S_next, S3)
                    break
                end
                if k >= 20 && rel_step < 1e-8 && rel_step >= 0.8 * prev_s_step
                    S = S_next
                    break
                end
                S = S_next
                prev_s_step = rel_step
            end
            P_pos = 0.5 .* (I_n2 .+ S)
            P_pos = 0.5 .* (P_pos .+ P_pos')
            N_work = 0.5 .* (P_pos * N_dr * P_pos .+ (P_pos * N_dr * P_pos)')
            P_ref = P_pos
        end

        Y = N_work .* alpha
        Z = copy(P_ref)
        ZY = zeros(Float64, n2, n2)
        T = zeros(Float64, n2, n2)
        prev_rel_step = Inf
        for m in 1:maxiter
            iters = m
            cpu_gemm!(ZY, Z, Y)
            @. T = 0.5 * (3.0 * P_ref - ZY)
            Y_next = similar(Y)
            Z_next = similar(Z)
            cpu_gemm!(Y_next, Y, T)
            cpu_gemm!(Z_next, T, Z)
            rel_step = norm(Z_next - Z) / max(1.0, norm(Z_next))
            if rel_step < tol
                cpu_gemm!(ZY, Z_next, Y_next)
                @. T = 0.5 * (3.0 * P_ref - ZY)
                cpu_gemm!(Z, T, Z_next)
                iters += 1
                converged = true
                break
            end
            if m >= 12 && rel_step < 1e-9 && rel_step >= 0.8 * prev_rel_step
                Z = Z_next
                converged = true
                break
            end
            Y = Y_next; Z = Z_next
            prev_rel_step = rel_step
        end
        Z .* sqrt(alpha)
    end
    elapsed = (time_ns() - t0) * 1e-9
    if !converged || !all(isfinite, W_dr)
        return (evals=Float64[], vecs=zeros(ComplexF64, n, 0), norm_eigs=Float64[],
                W=zeros(ComplexF64, n, n), P=zeros(ComplexF64, n, n),
                iters=iters, converged=false, wnw_p_err=NaN, proj_idem=NaN, elapsed=elapsed)
    end

    W_c = W_dr[1:n, 1:n] .+ im .* W_dr[(n + 1):n2, 1:n]
    W_c = 0.5 .* (W_c .+ W_c')
    P_raw = W_c * Ns * W_c
    P_c = 0.5 .* (P_raw .+ P_raw')
    proj_idem = norm(P_c * P_c - P_c) / max(1.0, norm(P_c))
    wnw_p_err = norm(P_raw - P_c) / max(1.0, norm(P_c))

    H_w = Hermitian(0.5 .* (W_c' * Hs * W_c .+ (W_c' * Hs * W_c)'))
    G = eigen(H_w)

    v_n = ones(ComplexF64, n) ./ sqrt(Float64(n))
    lam_max = 0.0
    for _ in 1:15
        w_n = Ns * v_n
        nw = norm(w_n)
        nw == 0.0 && break
        v_n = w_n ./ nw
        lam_max = real(dot(v_n, Ns * v_n))
    end
    cut_thresh = norm_cut * max(1.0, lam_max)

    keep_idx = Int[]
    g_cols = Vector{Vector{ComplexF64}}()
    for i in 1:n
        v_eig = G.vectors[:, i]
        if norm(P_c * v_eig) > 0.5
            g_cand = W_c * v_eig
            nrm = real(dot(g_cand, Ns * g_cand))
            rayleigh_n = nrm / max(real(dot(g_cand, g_cand)), 1e-30)
            if nrm > 0.0 && rayleigh_n > cut_thresh
                push!(keep_idx, i)
                push!(g_cols, g_cand ./ sqrt(nrm))
            end
        end
    end

    g_vecs = isempty(g_cols) ? zeros(ComplexF64, n, 0) : hcat(g_cols...)
    return (evals=real.(G.values[keep_idx]), vecs=g_vecs, norm_eigs=Float64[],
            W=W_c, P=P_c, iters=iters, converged=converged,
            wnw_p_err=wnw_p_err, proj_idem=proj_idem, elapsed=elapsed)
end

function solve_hill_wheeler(N_raw::Matrix{ComplexF64}, H_raw::Matrix{ComplexF64};
                            norm_cut::Float64=1e-5, method::Symbol=:eigen, kwargs...)
    if method === :ozaki_whiten
        return solve_hill_wheeler_ozaki(N_raw, H_raw; norm_cut=norm_cut, kwargs...)
    elseif method !== :eigen
        error("Unknown Hill-Wheeler method: $method (expected :eigen or :ozaki_whiten)")
    end
    Ns = Hermitian(0.5 .* (N_raw .+ N_raw'))
    Hs = Hermitian(0.5 .* (H_raw .+ H_raw'))
    F = eigen(Ns)
    max_n = maximum(F.values)
    keep = findall(v -> v > norm_cut * max(1.0, max_n), F.values)
    isempty(keep) && return (evals=Float64[], vecs=zeros(ComplexF64, size(N_raw, 1), 0), norm_eigs=F.values)
    U_k = F.vectors[:, keep]
    lam_inv_sqrt = 1.0 ./ sqrt.(F.values[keep])
    X = U_k .* lam_inv_sqrt'
    H_orth = Hermitian(X' * Matrix(Hs) * X)
    G = eigen(H_orth)
    g_vecs = X * G.vectors
    for nu in 1:size(g_vecs, 2)
        nrm = real(g_vecs[:, nu]' * Matrix(Ns) * g_vecs[:, nu])
        g_vecs[:, nu] ./= sqrt(max(nrm, 1e-18))
    end
    return (evals=real.(G.values), vecs=g_vecs, norm_eigs=F.values)
end

function compute_BEL(
    L::Int,
    Ji::Int, gi::AbstractVector{ComplexF64},
    Jf::Int, gf::AbstractVector{ComplexF64},
    Qint_Ji::Array{ComplexF64, 3},
    Mst::Int
)
    nKi = 2 * Ji + 1
    nKf = 2 * Jf + 1
    rme = 0.0 + 0.0im
    for b in 1:Mst, kp_idx in 1:nKi
        Ki = kp_idx - Ji - 1
        col = (b - 1) * nKi + kp_idx
        c_i = gi[col]
        abs(c_i) < 1e-14 && continue
        for a in 1:Mst, kf_idx in 1:nKf
            Kf = kf_idx - Jf - 1
            row_f = (a - 1) * nKf + kf_idx
            c_f = conj(gf[row_f])
            abs(c_f) < 1e-14 && continue
            for mu in -L:L
                Ktilde = Kf - mu
                abs(Ktilde) > Ji && continue
                cg = cg_int(Ji, Ktilde, L, mu, Jf, Kf)
                cg == 0.0 && continue
                row_tilde = (a - 1) * nKi + (Ktilde + Ji + 1)
                rme += sqrt(2.0 * Jf + 1.0) * c_f * c_i * cg * Qint_Ji[mu + L + 1, row_tilde, col]
            end
        end
    end
    B_down = abs2(rme) / Float64(2 * Ji + 1)
    return (rme=rme, B_down=B_down)
end

end # module AMPGCM3D
