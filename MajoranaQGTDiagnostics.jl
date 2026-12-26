# SPDX-License-Identifier: Apache-2.0
#=
MajoranaQGTDiagnostics.jl

Coordinate-free Majorana stellar constellation extractor, SO(3)-invariant Legendre
multipole classifier (T1, T2, T3, T4), permutation-invariant Majorana aplanarity chi_Maj,
gauge-invariant Pancharatnam-Berry holonomy & QGT around planar chiral barriers,
antipodal parity reflection, and SVD-free Newton-Schulz / Schulz-Drazin Hill-Wheeler
whitening helper for 3D AMP+GCM eigenstates.

Fixes vs. naive implementations:
  1. Guards J == 0 (0_1^+ states) cleanly without 0/0 = NaN.
  2. Uses twoJ = Int(round(2 * J)) to support both integer and half-integer spins.
  3. Deflates exact polar roots at z = 0 (+z) and z = Inf (-z) before companion-matrix
     eigvals to avoid O(eps^(1/J)) Jordan-block noise.
  4. Provides SVD/eigen-free whiten_hill_wheeler_K(N_J, g_K) = (N_J^(1/2) * g_K) / norm
     and svd_free_whitening_operators(N_J) via coupled Newton-Schulz + Schulz-Drazin
     (zero LAPACK.dgesdd / svd / eigen on N_J or K).
  5. Distinguishes true 3D parity antipodal inversion z -> -1/conj(z) from equatorial
     reflection z -> +1/conj(z).
  6. Adds strictly S_{2I}-permutation-invariant Majorana aplanarity chi_Maj plus
     polar-angle rank-ordered signed chiral sum, and 2-band planar chiral barrier
     Pancharatnam-Berry holonomy gamma_Berry = pi (mod 2pi) with QGT (g, Omega).
=#

module MajoranaQGTDiagnostics

using LinearAlgebra
using Printf
using Random

const _HAS_OZAKI2_DRAZIN = if (try @eval using CUDA; true catch; false end)
    try
        include(joinpath(@__DIR__, "ozaki2_drazin_pinv.jl"))
        true
    catch
        false
    end
else
    false
end

const DIAGNOSTICS_REPORT_PATH = joinpath(@__DIR__, "runs", "majorana_qgt_diagnostics_report.txt")

export majorana_stars,
       constellation_multipoles,
       majorana_aplanarity,
       chiral_berry_holonomy,
       antipodal_parity_stars,
       svd_free_whitening_operators,
       whiten_hill_wheeler_K,
       projector_qgt_pair,
       qubit_to_bloch,
       qubit_to_stereo,
       stereo_to_bloch,
       bloch_to_stereo,
       spin_coherent_ket,
       majorana_poly_eval,
       stars_to_ket,
       husimi_Q,
       mobius_su2,
       wigner_D_su2,
       run_self_tests,
       majorana_monic_divisor_eval,
       majorana_homogeneous_eval,
       majorana_log_one_form,
       majorana_log_residue_integral,
       majorana_poly_residue_integral,
       majorana_gram_aplanarity

function _power_spectral_bound(Ns::AbstractMatrix{ComplexF64}; n_iter::Int=35)::Tuple{Float64,Float64}
    n = size(Ns, 1)
    n == 0 && return (0.0, 0.0)
    diag_re = [real(Ns[i, i]) for i in 1:n]
    i0 = argmax(diag_re)
    v = ComplexF64[0.1 * (cos(0.37 * i) + im * sin(0.61 * i)) for i in 1:n]
    v[i0] += 1.0 + 0.0im
    nv0 = norm(v)
    nv0 > 0.0 && (v ./= nv0)
    lmax_raw = 0.0
    for _ in 1:n_iter
        w = Ns * v
        nw = norm(w)
        nw == 0.0 && return (0.0, 0.0)
        v = w ./ nw
        lmax_raw = real(dot(v, Ns * v))
    end
    w_fin = Ns * v
    lmax_est = max(lmax_raw, norm(w_fin), 0.0)
    return (lmax_est, lmax_est * 1.02)
end

function _cpu_spectral_projector(Ns::Matrix{ComplexF64}, lmax_raw::Float64, lmax::Float64, norm_cut::Float64)::Matrix{ComplexF64}
    n = size(Ns, 1)
    In = Matrix{ComplexF64}(I, n, n)
    if norm_cut <= 0.0
        # Pure Schulz-Drazin range projector for exact zero-mode removal
        c = 1.0 / max(lmax, 1e-30)
        X = c .* Ns
        for k in 1:70
            NX = Ns * X
            X_next = 0.5 .* (X * (2.0 .* In .- NX) .+ adjoint(X * (2.0 .* In .- NX)))
            rel = norm(X_next - X) / max(1.0, norm(X_next))
            X = X_next
            if k >= 4 && rel <= 1e-14
                break
            end
        end
        P = 0.5 .* (Ns * X .+ adjoint(Ns * X))
        P2 = P * P
        P = 0.5 .* (P2 * (3.0 .* In .- 2.0 .* P) .+ adjoint(P2 * (3.0 .* In .- 2.0 .* P)))
        return P
    end

    cut_eff = norm_cut * max(1.0, lmax_raw) * (1.0 + 1e-4) + 1e-14 * max(1.0, lmax_raw)
    tau = cut_eff / max(lmax, 1e-30)
    tau >= 1.0 && return zeros(ComplexF64, n, n)

    A = Ns ./ lmax
    # Order-5 Newton-Schulz sign iteration on S0 = A - tau*I (pure GEMM, zero SVD/eigen)
    Sgn = A .- tau .* In
    for k in 1:95
        S2 = Sgn * Sgn
        S4 = S2 * S2
        Sgn_next = 0.125 .* (Sgn * (15.0 .* In .- 10.0 .* S2 .+ 3.0 .* S4))
        Sgn_next = 0.5 .* (Sgn_next .+ adjoint(Sgn_next))
        if k >= 10 && norm(Sgn_next - Sgn) / max(1.0, norm(Sgn_next)) <= 1e-15
            Sgn = Sgn_next
            break
        end
        Sgn = Sgn_next
    end
    P = 0.5 .* (In .+ Sgn)
    P = 0.5 .* (P .+ adjoint(P))
    for _ in 1:3
        P2 = P * P
        P = P2 * (3.0 .* In .- 2.0 .* P)
        P = 0.5 .* (P .+ adjoint(P))
    end
    return P
end

function _gpu_ozaki_whitening_core(Ns::Matrix{ComplexF64}, lmax_raw::Float64, lmax::Float64, norm_cut::Float64, tol::Float64)
    n = size(Ns, 1)
    # Embed n x n complex Hermitian Ns into 2n x 2n symmetric real matrix via Ozaki2CRT.doubled_real_embed
    R_ns = Ozaki2DrazinPinv.Ozaki2CRT.doubled_real_embed(Ns)
    R_ns = 0.5 .* (R_ns .+ transpose(R_ns))
    dN = Ozaki2DrazinPinv.CUDA.CuMatrix{Float64}(R_ns)
    n2 = 2 * n
    I2 = Ozaki2DrazinPinv.CUDA.CuMatrix{Float64}(I, n2, n2)
    num_mod = 16
    min_d = 256

    dP = if norm_cut > 0.0
        cut_eff = norm_cut * max(1.0, lmax_raw) * (1.0 + 1e-4) + 1e-14 * max(1.0, lmax_raw)
        tau = cut_eff / max(lmax, 1e-30)
        if tau >= 1.0
            Ozaki2DrazinPinv.CUDA.zeros(Float64, n2, n2)
        else
            dS = (1.0 / lmax) .* dN .- tau .* I2
            dS2 = similar(dS)
            dS4 = similar(dS)
            dPoly = similar(dS)
            dS_next = similar(dS)
            dDiff = similar(dS)
            for k in 1:95
                Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dS2, dS, dS; num_moduli=num_mod, min_dim=min_d)
                Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dS4, dS2, dS2; num_moduli=num_mod, min_dim=min_d)
                @. dPoly = 15.0 * I2 - 10.0 * dS2 + 3.0 * dS4
                Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dS_next, dS, dPoly; num_moduli=num_mod, min_dim=min_d)
                @. dS_next = 0.125 * dS_next
                if k >= 10
                    @. dDiff = dS_next - dS
                    rel = norm(dDiff) / max(1.0, norm(dS_next))
                    dS, dS_next = dS_next, dS
                    rel <= 1e-15 && break
                else
                    dS, dS_next = dS_next, dS
                end
            end
            dP0 = similar(dS)
            @. dP0 = 0.5 * (I2 + dS)
            # 3 McWeeny projector polish steps: P <- P^2 (3I - 2P)
            dP2 = similar(dS)
            for _ in 1:3
                Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dP2, dP0, dP0; num_moduli=num_mod, min_dim=min_d)
                @. dPoly = 3.0 * I2 - 2.0 * dP0
                Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dS_next, dP2, dPoly; num_moduli=num_mod, min_dim=min_d)
                dP0, dS_next = dS_next, dP0
            end
            dP0
        end
    else
        dNp0, _ = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(dN, 1; tol=1e-14, maxiter=80, num_moduli=num_mod, min_dim=min_d)
        dP0 = similar(dN)
        Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dP0, dN, dNp0; num_moduli=num_mod, min_dim=min_d)
        dP0
    end

    dTmp = similar(dN)
    dN_kept = similar(dN)
    Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dTmp, dP, dN; num_moduli=num_mod, min_dim=min_d)
    Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dN_kept, dTmp, dP; num_moduli=num_mod, min_dim=min_d)

    # Schulz-Drazin inverse N_kept^+ via Ozaki2DrazinPinv
    dN_pinv, _ = Ozaki2DrazinPinv.ozaki_drazin_direct_schulz(
        dN_kept, 1; tol=1e-14, maxiter=80, num_moduli=num_mod, min_dim=min_d
    )

    # Coupled Newton-Schulz on GPU: Y_0 = c * N_kept, Z_0 = P
    c = 1.0 / max(lmax, 1e-30)
    dY = c .* dN_kept
    dZ = copy(dP)
    dY_next = similar(dN)
    dZ_next = similar(dN)
    dZY = similar(dN)
    dT = similar(dN)
    dDiff = similar(dN)
    for k in 1:60
        Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dZY, dZ, dY; num_moduli=num_mod, min_dim=min_d)
        @. dT = 0.5 * (3.0 * dP - dZY)
        Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dY_next, dY, dT; num_moduli=num_mod, min_dim=min_d)
        Ozaki2DrazinPinv.Ozaki2CRT.crt_dgemm_auto!(dZ_next, dT, dZ; num_moduli=num_mod, min_dim=min_d)
        if k >= 4
            @. dDiff = dZ_next - dZ
            rel = norm(dDiff) / max(1.0, norm(dZ_next))
            dY, dY_next = dY_next, dY
            dZ, dZ_next = dZ_next, dZ
            rel <= tol && break
        else
            dY, dY_next = dY_next, dY
            dZ, dZ_next = dZ_next, dZ
        end
    end

    W_R = Array(dZ) .* sqrt(c)
    P_R = Array(dP)
    Nk_R = Array(dN_kept)
    Np_R = Array(dN_pinv)

    W = Ozaki2DrazinPinv.Ozaki2CRT.doubled_real_extract(W_R)
    P_kept = Ozaki2DrazinPinv.Ozaki2CRT.doubled_real_extract(P_R)
    N_kept = Ozaki2DrazinPinv.Ozaki2CRT.doubled_real_extract(Nk_R)
    N_pinv = Ozaki2DrazinPinv.Ozaki2CRT.doubled_real_extract(Np_R)

    W = 0.5 .* (W .+ adjoint(W))
    P_kept = 0.5 .* (P_kept .+ adjoint(P_kept))
    N_kept = 0.5 .* (N_kept .+ adjoint(N_kept))
    N_pinv = 0.5 .* (N_pinv .+ adjoint(N_pinv))

    # 2-4 FP64 residual-form polish steps to guarantee ||W N_kept W - P_kept||_F / ||P_kept||_F <= 1e-15
    normP = max(norm(P_kept), 1e-30)
    best_W = copy(W)
    best_err = norm(W * N_kept * W - P_kept) / normP
    for _ in 1:4
        E = P_kept - W * N_kept * W
        Ep = 0.5 .* (P_kept * E * P_kept .+ adjoint(P_kept * E * P_kept))
        W_cand = 0.5 .* ((W .+ 0.25 .* (W * Ep .+ Ep * W)) .+ adjoint(W .+ 0.25 .* (W * Ep .+ Ep * W)))
        err_cand = norm(W_cand * N_kept * W_cand - P_kept) / normP
        W = W_cand
        if err_cand < best_err
            best_err = err_cand
            best_W = copy(W_cand)
        end
        best_err <= 5e-16 && break
    end
    W = best_W
    S_fwd = 0.5 .* (N_kept * W .+ adjoint(N_kept * W))
    return (; W, S=S_fwd, P_kept, N_kept, N_pinv, whiten_err=best_err)
end

"""
    svd_free_whitening_operators(N_J::AbstractMatrix{<:Number}; norm_cut=1e-12, tol=1e-15, use_gpu=:auto)

Computes the SVD/eigen-free Hill-Wheeler whitening operators for a Hermitian PSD overlap
matrix `N_J`:
  - `W = (N_kept^+)^{1/2}` satisfying `||W N_kept W - P_kept||_F / ||P_kept||_F <= 1e-15`
  - `S = N_kept^{1/2}` satisfying `S^2 = N_kept`
  - `P_kept`: orthogonal projector onto retained spectral subspace (`> norm_cut * max(1, lambda_max)`)
  - `N_kept = P_kept N_J P_kept`
  - `N_pinv`: Schulz-Drazin index-1 pseudoinverse `N_kept^+`
Uses `Ozaki2DrazinPinv` / Ozaki-II CRT GPU Tensor Cores when active (`use_gpu=true` or `2n >= 256`),
and pure matrix-multiply coupled Newton-Schulz + Schulz-Drazin on CPU otherwise (zero `svd`/`eigen`).
"""
function svd_free_whitening_operators(
    N_J::AbstractMatrix{<:Number};
    norm_cut::Float64=1e-12,
    tol::Float64=1e-15,
    use_gpu::Union{Bool,Symbol}=:auto,
)
    n, m = size(N_J)
    @assert n == m "Overlap matrix N_J must be square, got ($n, $m)"
    Ns = 0.5 .* (ComplexF64.(N_J) .+ adjoint(ComplexF64.(N_J)))

    if n == 0 || norm(Ns) == 0.0
        Z0 = zeros(ComplexF64, n, n)
        return (; W=Z0, S=Z0, P_kept=Z0, N_kept=Z0, N_pinv=Z0, whiten_err=0.0)
    end

    if n == 1
        val = real(Ns[1, 1])
        cut = norm_cut * max(1.0, val)
        if val <= max(cut, 0.0)
            Z1 = zeros(ComplexF64, 1, 1)
            return (; W=Z1, S=Z1, P_kept=Z1, N_kept=Z1, N_pinv=Z1, whiten_err=0.0)
        end
        P1 = fill(1.0 + 0.0im, 1, 1)
        W1 = fill(1.0 / sqrt(val) + 0.0im, 1, 1)
        S1 = fill(sqrt(val) + 0.0im, 1, 1)
        Np1 = fill(1.0 / val + 0.0im, 1, 1)
        return (; W=W1, S=S1, P_kept=P1, N_kept=Ns, N_pinv=Np1, whiten_err=0.0)
    end

    lmax_raw, lmax = _power_spectral_bound(Ns; n_iter=35)
    gpu_ready = _HAS_OZAKI2_DRAZIN && Ozaki2DrazinPinv.Ozaki2CRT.has_gb10_ozaki2()
    do_gpu = (use_gpu === true && gpu_ready) || (use_gpu === :auto && gpu_ready && 2 * n >= 256)
    if do_gpu
        return _gpu_ozaki_whitening_core(Ns, lmax_raw, lmax, norm_cut, tol)
    end

    P_kept = _cpu_spectral_projector(Ns, lmax_raw, lmax, norm_cut)
    normP = norm(P_kept)
    if normP < 1e-14
        Z0 = zeros(ComplexF64, n, n)
        return (; W=Z0, S=Z0, P_kept=Z0, N_kept=Z0, N_pinv=Z0, whiten_err=0.0)
    end

    N_kept = 0.5 .* (P_kept * Ns * P_kept .+ adjoint(P_kept * Ns * P_kept))
    c = 1.0 / max(lmax, 1e-30)

    # Pure-GEMM Schulz-Drazin Drazin inverse N_kept^+
    N_pinv = c .* N_kept
    for k in 1:70
        NP = N_kept * N_pinv
        Np_next = 0.5 .* (N_pinv * (2.0 .* P_kept .- NP) .+ adjoint(N_pinv * (2.0 .* P_kept .- NP)))
        rel = norm(Np_next - N_pinv) / max(1.0, norm(Np_next))
        N_pinv = Np_next
        if k >= 4 && rel <= 1e-14
            break
        end
    end

    # Coupled Newton-Schulz: Y_0 = c * N_kept -> sqrt(c) * S, Z_0 = P_kept -> W / sqrt(c)
    Y = c .* N_kept
    Z = copy(P_kept)
    best_W = sqrt(c) .* Z
    best_err = Inf
    for k in 1:80
        ZY = Z * Y
        T = 0.5 .* (3.0 .* P_kept .- ZY)
        Y_next = 0.5 .* (Y * T .+ adjoint(Y * T))
        Z_next = 0.5 .* (T * Z .+ adjoint(T * Z))
        rel = norm(Z_next - Z) / max(1.0, norm(Z_next))
        Y = Y_next
        Z = Z_next
        if k >= 10
            W_k = 0.5 .* (sqrt(c) .* Z .+ adjoint(sqrt(c) .* Z))
            err_k = norm(W_k * N_kept * W_k - P_kept) / max(normP, 1e-30)
            if err_k < best_err
                best_err = err_k
                best_W = W_k
            end
            (best_err <= 5e-16 || rel <= 1e-15) && break
        end
    end

    W = best_W
    # P_kept-projected residual polish (accepted strictly if err decreases; safe across all kappa)
    for _ in 1:4
        E = P_kept - W * N_kept * W
        Ep = 0.5 .* (P_kept * E * P_kept .+ adjoint(P_kept * E * P_kept))
        W_cand = 0.5 .* (P_kept * (W .+ 0.25 .* (W * Ep .+ Ep * W)) * P_kept)
        W_cand = W_cand .+ adjoint(W_cand)
        err_cand = norm(W_cand * N_kept * W_cand - P_kept) / max(normP, 1e-30)
        err_cand < best_err || break
        best_err = err_cand
        W = W_cand
        best_err <= 5e-16 && break
    end
    S_fwd = 0.5 .* (N_kept * W .+ adjoint(N_kept * W))

    return (; W, S=S_fwd, P_kept, N_kept, N_pinv, whiten_err=best_err)
end

"""
    whiten_hill_wheeler_K(N_J::AbstractMatrix{<:Number}, g_K::AbstractVector{<:Number}; norm_cut=1e-12)

Maps non-orthogonal Hill-Wheeler K-amplitudes `g_K` into the orthonormal `|J, K⟩`
basis via `f_K = N_J^{1/2} g_K`, normalized so `‖f_K‖ = 1`, using SVD/eigen-free
coupled Newton-Schulz / Schulz-Drazin whitening.
"""
function whiten_hill_wheeler_K(
    N_J::AbstractMatrix{<:Number},
    g_K::AbstractVector{<:Number};
    norm_cut::Float64=1e-12,
)::Vector{ComplexF64}
    ops = svd_free_whitening_operators(N_J; norm_cut=norm_cut, tol=1e-15)
    f = ops.S * ComplexF64.(g_K)
    nf = norm(f)
    @assert nf > 1e-14 "Zero whitened norm in whiten_hill_wheeler_K"
    return f ./ nf
end

"""
    majorana_stars(J::Real, cK::AbstractVector{<:Number}; tol::Float64=1e-12)

Extracts the `2J` stereographic Majorana stars `z ∈ ℂ ∪ {∞}` and unit Bloch vectors
`stars_S2` from orthonormal Dicke/K-amplitudes `cK` ordered `K = -J : +J`.
"""
function majorana_stars(J::Real, cK::AbstractVector{<:Number}; tol::Float64=1e-12)
    twoJ = Int(round(2 * Float64(J)))
    @assert abs(2 * Float64(J) - twoJ) < 1e-12 "J=$J must be integer or half-integer"
    @assert length(cK) == twoJ + 1 "Expected 2J+1=$(twoJ + 1) amplitudes, got $(length(cK))"

    if twoJ == 0
        return (
            roots=ComplexF64[],
            stars_S2=NTuple{3,Float64}[],
            n_north=0,
            n_south=0,
            dipole_norm=0.0,
            equatorial_fraction=0.0,
            min_star_separation=0.0,
        )
    end

    c = ComplexF64.(cK) ./ norm(cK)
    # P(z) = sum_{d=0}^{2J} (-1)^{2J-d} sqrt(binomial(2J, d)) c_{d - J} z^d
    a = Vector{ComplexF64}(undef, twoJ + 1)
    for d in 0:twoJ
        sgn = isodd(twoJ - d) ? -1.0 : 1.0
        a[d + 1] = sgn * sqrt(Float64(binomial(BigInt(twoJ), BigInt(d)))) * c[d + 1]
    end

    max_c = max(maximum(abs, a), eps(Float64))
    n_north = 0
    while n_north < twoJ && abs(a[n_north + 1]) <= tol * max_c
        n_north += 1
    end
    n_south = 0
    while (n_north + n_south) < twoJ && abs(a[end - n_south]) <= tol * max_c
        n_south += 1
    end

    roots = ComplexF64[]
    stars_S2 = NTuple{3,Float64}[]

    for _ in 1:n_north
        push!(roots, ComplexF64(0.0, 0.0))
        push!(stars_S2, (0.0, 0.0, 1.0))
    end

    deg_rem = twoJ - n_north - n_south
    if deg_rem > 0
        sub_a = a[(n_north + 1):(twoJ + 1 - n_south)]
        b = sub_a[1:deg_rem] ./ sub_a[end]
        C = zeros(ComplexF64, deg_rem, deg_rem)
        for i in 1:(deg_rem - 1)
            C[i + 1, i] = 1.0 + 0.0im
        end
        C[:, end] .= .-b
        for z in eigvals(C)
            push!(roots, z)
            r2 = abs2(z)
            inv_d = 1.0 / (1.0 + r2)
            push!(stars_S2, (2.0 * real(z) * inv_d, 2.0 * imag(z) * inv_d, (1.0 - r2) * inv_d))
        end
    end

    for _ in 1:n_south
        push!(roots, ComplexF64(Inf, 0.0))
        push!(stars_S2, (0.0, 0.0, -1.0))
    end

    cx = sum(s[1] for s in stars_S2) / twoJ
    cy = sum(s[2] for s in stars_S2) / twoJ
    cz = sum(s[3] for s in stars_S2) / twoJ
    dipole_norm = sqrt(cx^2 + cy^2 + cz^2)
    n_eq = count(z -> !isinf(z) && abs(abs(z) - 1.0) < 1e-3, roots)

    min_sep = Inf
    for i in 1:(twoJ - 1), j in (i + 1):twoJ
        d = hypot(
            stars_S2[i][1] - stars_S2[j][1],
            stars_S2[i][2] - stars_S2[j][2],
            stars_S2[i][3] - stars_S2[j][3],
        )
        min_sep = min(min_sep, d)
    end
    min_sep = isinf(min_sep) ? 0.0 : min_sep

    return (;
        roots,
        stars_S2,
        n_north,
        n_south,
        dipole_norm,
        equatorial_fraction=n_eq / twoJ,
        min_star_separation=min_sep,
    )
end

"""
    constellation_multipoles(stars_S2; tol=1e-6)

Computes exact SO(3)-invariant Legendre multipole invariants
  T_l = (1 / M^2) sum_{a,b} P_l(n_a · n_b)  for l = 1..4
and classifies the k-anticoherence order and Platonic/nuclear shape.
"""
function constellation_multipoles(stars_S2::AbstractVector{NTuple{3,Float64}}; tol::Float64=1e-6)
    M = length(stars_S2)
    M == 0 && return (T1=0.0, T2=0.0, T3=0.0, T4=0.0, k_anticoherent=-1, shape=:scalar_J0)

    s1 = s2 = s3 = s4 = 0.0
    @inbounds for a in 1:M, b in 1:M
        na, nb = stars_S2[a], stars_S2[b]
        x = clamp(na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3], -1.0, 1.0)
        x2 = x * x
        s1 += x
        s2 += 0.5 * (3.0 * x2 - 1.0)
        s3 += 0.5 * (5.0 * x2 * x - 3.0 * x)
        s4 += 0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0)
    end
    invM2 = 1.0 / (M * M)
    T1 = max(0.0, s1 * invM2)
    T2 = max(0.0, s2 * invM2)
    T3 = max(0.0, s3 * invM2)
    T4 = max(0.0, s4 * invM2)

    k = T1 > tol ? 0 : (T2 > tol ? 1 : (T3 > tol ? 2 : (T4 > tol ? 3 : 4)))
    shape = if k == 0
        T1 > 1.0 - tol ? :coherent : :polarized
    elseif k == 1
        T2 > 1.0 - tol ? :axial_K0_poles : (M == 4 && abs(T2 - 0.25) < 1e-3 ? :equatorial_square : :triaxial_1_anticoherent)
    elseif k == 2
        (M == 4 && abs(T3 - 5.0 / 9.0) < 1e-3) ? :platonic_tetrahedron : :isotropic_2_anticoherent
    elseif k == 3
        (M == 6 && abs(T4 - 7.0 / 12.0) < 1e-3) ? :platonic_octahedron : :isotropic_3_anticoherent
    else
        :high_order_spherical_design
    end
    return (; T1, T2, T3, T4, k_anticoherent=k, shape)
end

"""
    majorana_aplanarity(stars_S2; tol=1e-12)

Strictly `S_M`-permutation-invariant squared pseudoscalar Majorana aplanarity:
  chi_Maj := (1 / M^3) * sum_{i,j,k=1}^M [n_i · (n_j × n_k)]^2 >= 0,
which vanishes iff all stars are coplanar on a great circle, paired with the
polar-angle rank-ordered (`theta_1 <= ... <= theta_M`) signed chiral sum diagnostic
so root-permutation ambiguity is completely resolved.
"""
function majorana_aplanarity(stars_S2::AbstractVector{NTuple{3,Float64}}; tol::Float64=1e-12)
    M = length(stars_S2)
    if M < 3
        polar_angles = [acos(clamp(s[3], -1.0, 1.0)) for s in stars_S2]
        sort!(polar_angles)
        return (
            chi_Maj=0.0,
            signed_ordered_sum=0.0,
            abs_triple_mean=0.0,
            is_planar=true,
            polar_angles=polar_angles,
        )
    end

    # Strictly permutation-invariant squared pseudoscalar invariant over all triples (i, j, k)
    sum_sq = 0.0
    @inbounds for i in 1:M
        ni = stars_S2[i]
        for j in 1:M
            i == j && continue
            nj = stars_S2[j]
            for k in 1:M
                (k == i || k == j) && continue
                nk = stars_S2[k]
                det3 = ni[1] * (nj[2] * nk[3] - nj[3] * nk[2]) +
                       ni[2] * (nj[3] * nk[1] - nj[1] * nk[3]) +
                       ni[3] * (nj[1] * nk[2] - nj[2] * nk[1])
                sum_sq += det3 * det3
            end
        end
    end
    chi_Maj = max(0.0, sum_sq / Float64(M^3))

    # Canonical rank ordering by polar angle theta_1 <= ... <= theta_M (tie-break by azimuth phi, coords)
    ordered = sort(collect(stars_S2); by=s -> (
        acos(clamp(s[3], -1.0, 1.0)),
        atan(s[2], s[1]),
        s[1], s[2], s[3],
    ))
    polar_angles = [acos(clamp(s[3], -1.0, 1.0)) for s in ordered]

    signed_sum = 0.0
    abs_sum = 0.0
    n_triples = 0
    @inbounds for i in 1:(M - 2)
        ni = ordered[i]
        for j in (i + 1):(M - 1)
            nj = ordered[j]
            for k in (j + 1):M
                nk = ordered[k]
                det3 = ni[1] * (nj[2] * nk[3] - nj[3] * nk[2]) +
                       ni[2] * (nj[3] * nk[1] - nj[1] * nk[3]) +
                       ni[3] * (nj[1] * nk[2] - nj[2] * nk[1])
                signed_sum += det3
                abs_sum += abs(det3)
                n_triples += 1
            end
        end
    end
    signed_ordered_sum = signed_sum / Float64(n_triples)
    abs_triple_mean = abs_sum / Float64(n_triples)
    is_planar = chi_Maj <= tol

    return (; chi_Maj, signed_ordered_sum, abs_triple_mean, is_planar, polar_angles)
end

"""
    majorana_aplanarity(J::Real, cK::AbstractVector{<:Number}; tol=1e-12)

Convenience overload extracting Majorana stars from Dicke amplitudes `cK` (`K = -J : +J`)
and computing `majorana_aplanarity(stars_S2; tol=tol)`.
"""
function majorana_aplanarity(J::Real, cK::AbstractVector{<:Number}; tol::Float64=1e-12)
    mres = majorana_stars(J, cK; tol=max(tol, 1e-12))
    return majorana_aplanarity(mres.stars_S2; tol=tol)
end

"""
    chiral_berry_holonomy(states::AbstractVector{<:AbstractVector{<:Number}})

Computes the gauge-invariant discrete Pancharatnam-Berry holonomy around a closed loop
`states = [ψ_1, ..., ψ_L]` (with `ψ_{L+1} ≡ ψ_1`):
  gamma_Berry = arg(∏_{m=1}^L ⟨ψ_m | ψ_{m+1}⟩)  mod 2π.
"""
function chiral_berry_holonomy(states::AbstractVector{<:AbstractVector{<:Number}})
    L = length(states)
    @assert L >= 3 "chiral_berry_holonomy requires at least 3 loop states, got $L"
    normed = [ComplexF64.(s) ./ norm(s) for s in states]
    prod_ov = 1.0 + 0.0im
    min_ov = Inf
    for m in 1:L
        nxt = (m == L) ? 1 : (m + 1)
        ov = dot(normed[m], normed[nxt])
        aov = abs(ov)
        min_ov = min(min_ov, aov)
        @assert aov > 1e-14 "Orthogonal adjacent states at step $m -> $nxt in chiral_berry_holonomy"
        prod_ov *= ov / aov
    end
    raw_angle = angle(prod_ov)
    gamma_berry = mod(raw_angle, 2.0 * pi)
    if abs(gamma_berry - 2.0 * pi) < 1e-14
        gamma_berry = 0.0
    end
    z2_sign = real(prod_ov) >= 0.0 ? 1 : -1
    return (; gamma_berry, signed_angle=raw_angle, bargmann_product=prod_ov, z2_sign, min_overlap=min_ov, n_steps=L)
end

"""
    chiral_berry_holonomy(; n_theta=128, radius=1.0, E_bar=0.0, mass_reg=1e-4, n_grid=25, n_rad=24, n_ang=48)

Constructs the explicit 2-band planar-barrier diabolical-point chiral doublet model
  H(x, y; m) = E_bar * I_2 + [x  y - i*m; y + i*m  -x],
evaluating:
  1. Exact discrete Pancharatnam-Berry loop holonomy around `(x, y) = R(cos θ, sin θ)` at `m = 0`:
     `gamma_berry = π (mod 2π)`.
  2. Gauge-invariant Fukui-Hatsugai-Suzuki plaquette Berry curvature integral on a Cartesian
     grid enclosing `(0, 0)` at `m = 0`: `plaquette_berry_integral = π (mod 2π)`.
  3. Smooth projector QGT metric `g_{μν}` & Berry curvature `Ω_{12}` via `projector_qgt_pair`
     at regularized mass `m = mass_reg > 0`, verifying Robertson-Schrödinger saturation and
     `∫_D Ω_{12} dx dy = π (1 - m / √(R^2 + m^2)) → π`.
"""
function chiral_berry_holonomy(;
    n_theta::Int=128,
    radius::Float64=1.0,
    E_bar::Float64=0.0,
    mass_reg::Float64=1e-4,
    n_grid::Int=25,
    n_rad::Int=32,
    n_ang::Int=64,
)
    @assert isodd(n_grid) "n_grid=$n_grid must be odd so (0, 0) lies inside the central plaquette"
    function two_band_H(x::Float64, y::Float64, m::Float64)
        return ComplexF64[
            E_bar + x       y - 1.0im * m;
            y + 1.0im * m   E_bar - x
        ]
    end
    function yrast_vec(x::Float64, y::Float64, m::Float64)
        F = eigen(Hermitian(two_band_H(x, y, m)))
        return ComplexF64.(F.vectors[:, 1])
    end

    # 1. Boundary loop at planar barrier m = 0
    thetas = [2.0 * pi * (k - 1) / n_theta for k in 1:n_theta]
    states = [yrast_vec(radius * cos(th), radius * sin(th), 0.0) for th in thetas]
    hol = chiral_berry_holonomy(states)

    # 2. Plaquette Berry curvature sum on [-radius, radius]^2 (odd n_grid avoids origin vertex)
    xs = collect(range(-radius, radius; length=n_grid + 1))
    ys = collect(range(-radius, radius; length=n_grid + 1))
    grid_vecs = [yrast_vec(xs[ix], ys[iy], 0.0) for ix in 1:(n_grid + 1), iy in 1:(n_grid + 1)]
    plaq_sum = 0.0
    for ix in 1:n_grid, iy in 1:n_grid
        v1 = grid_vecs[ix, iy]
        v2 = grid_vecs[ix + 1, iy]
        v3 = grid_vecs[ix + 1, iy + 1]
        v4 = grid_vecs[ix, iy + 1]
        p_ov = dot(v1, v2) * dot(v2, v3) * dot(v3, v4) * dot(v4, v1)
        plaq_sum += angle(p_ov)
    end
    plaquette_berry_integral = mod(plaq_sum, 2.0 * pi)
    if abs(plaquette_berry_integral - 2.0 * pi) < 1e-14
        plaquette_berry_integral = 0.0
    end

    # 3. Smooth projector QGT (g_{μν}, Ω_{12}) on regularized disk r <= radius with m = mass_reg
    # Log-hyperbolic radial quadrature s = log(sqrt(r^2 + m^2) / m) in [0, log(hypot(R, m) / m)]
    # resolves the r ~ m Berry curvature peak cleanly for arbitrarily small mass_reg > 0.
    beta_gl = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n_rad - 1)]
    F_gl = eigen(SymTridiagonal(zeros(n_rad), beta_gl))
    s_max = log(hypot(radius, mass_reg) / mass_reg)
    s_nodes = 0.5 * s_max .* (F_gl.values .+ 1.0)
    s_weights = 0.5 * s_max .* (2.0 .* (F_gl.vectors[1, :] .^ 2))
    dth = 2.0 * pi / n_ang

    sig_x = ComplexF64[0.0 1.0; 1.0 0.0]
    sig_z = ComplexF64[1.0 0.0; 0.0 -1.0]
    qgt_omega_integral = 0.0
    max_rs_excess = 0.0
    qgt_sample = nothing
    for (ir, s_val) in enumerate(s_nodes)
        u_val = mass_reg * exp(s_val)
        r_val = sqrt(max(0.0, u_val * u_val - mass_reg * mass_reg))
        jac_r = u_val * u_val * s_weights[ir] # r * dr = u^2 * ds
        inv_2u = 0.5 / u_val
        inv_2u3 = 0.5 / (u_val^3)
        for ia in 1:n_ang
            th = (ia - 0.5) * dth
            x = r_val * cos(th)
            y = r_val * sin(th)
            dH = ComplexF64[x  y - 1.0im * mass_reg; y + 1.0im * mass_reg  -x]
            P0 = 0.5 .* ComplexF64[1.0 0.0; 0.0 1.0] .- inv_2u .* dH
            dPx = -inv_2u .* sig_z .+ (x * inv_2u3) .* dH
            dPy = -inv_2u .* sig_x .+ (y * inv_2u3) .* dH
            qgt = projector_qgt_pair(P0, dPx, dPy)
            max_rs_excess = max(max_rs_excess, abs(qgt.excess) / max(1.0, qgt.g11 * qgt.g22))
            qgt_omega_integral += qgt.omega * jac_r * dth
            if ir == div(n_rad, 2) && ia == 1
                qgt_sample = qgt
            end
        end
    end
    qgt_omega_analytic = pi * (1.0 - mass_reg / hypot(radius, mass_reg))

    return (;
        gamma_berry=hol.gamma_berry,
        signed_angle=hol.signed_angle,
        bargmann_product=hol.bargmann_product,
        z2_sign=hol.z2_sign,
        plaquette_berry_integral,
        qgt_omega_integral,
        qgt_omega_analytic,
        qgt_sample,
        max_robertson_schrodinger_excess=max_rs_excess,
        states,
    )
end

"""
    antipodal_parity_stars(roots::AbstractVector{ComplexF64})

Exact spatial parity inversion on CP^1 (`z -> -1 / conj(z)`), sending `0 <-> Inf`
and flipping `n -> -n` on `S^2`.
"""
function antipodal_parity_stars(roots::AbstractVector{ComplexF64})::Vector{ComplexF64}
    out = Vector{ComplexF64}(undef, length(roots))
    for (i, z) in enumerate(roots)
        if isinf(z)
            out[i] = ComplexF64(0.0, 0.0)
        elseif abs(z) < 1e-14
            out[i] = ComplexF64(Inf, 0.0)
        else
            out[i] = -1.0 / conj(z)
        end
    end
    return out
end

"""
    projector_qgt_pair(P0, dP1, dP2)

Smooth gauge-invariant QGT metric `g` and Berry curvature `Omega` directly from
rank-k projectors (smooth right through Majorana star collisions, Bruno PRL 2012):
  g_{mu,nu} = (1/2) Re Tr(dP_mu dP_nu),  Omega_12 = Re(i Tr(P0 [dP_1, dP_2])).
"""
function projector_qgt_pair(P0::AbstractMatrix{<:Number}, dP1::AbstractMatrix{<:Number}, dP2::AbstractMatrix{<:Number})
    g11 = 0.5 * real(tr(dP1 * dP1))
    g22 = 0.5 * real(tr(dP2 * dP2))
    g12 = 0.5 * real(tr(dP1 * dP2))
    det_g = g11 * g22 - g12^2
    omega = real(1.0im * tr(P0 * (dP1 * dP2 .- dP2 * dP1)))
    excess = det_g - 0.25 * omega^2
    return (; g11, g22, g12, det_g, omega, excess)
end

"""
    qubit_to_bloch(α::Number, β::Number) -> NTuple{3,Float64}

Pauli expectation vector `(⟨X⟩, ⟨Y⟩, ⟨Z⟩)` on `S²` for `|ψ⟩ = α|↑⟩ + β|↓⟩`.
"""
function qubit_to_bloch(α::Number, β::Number)::NTuple{3,Float64}
    a = ComplexF64(α)
    b = ComplexF64(β)
    n2 = abs2(a) + abs2(b)
    @assert n2 > 0 "Zero qubit state"
    a /= sqrt(n2)
    b /= sqrt(n2)
    cross = conj(a) * b
    return (2.0 * real(cross), 2.0 * imag(cross), abs2(a) - abs2(b))
end

"""
    qubit_to_stereo(α::Number, β::Number) -> ComplexF64

Complex stereographic coordinate `z = β / α ∈ ℂ ∪ {∞}` for `α|↑⟩ + β|↓⟩`.
"""
function qubit_to_stereo(α::Number, β::Number)::ComplexF64
    a = ComplexF64(α)
    b = ComplexF64(β)
    return abs(a) <= 1e-15 * max(1.0, abs(b)) ? ComplexF64(Inf, 0.0) : (b / a)
end

"""
    stereo_to_bloch(z::Number) -> NTuple{3,Float64}

Stereographic map `ℂ ∪ {∞} → S²` sending `∞ ↦ (0, 0, -1)`.
"""
function stereo_to_bloch(z::Number)::NTuple{3,Float64}
    zc = ComplexF64(z)
    if isinf(zc)
        return (0.0, 0.0, -1.0)
    end
    r2 = abs2(zc)
    inv_d = 1.0 / (1.0 + r2)
    return (2.0 * real(zc) * inv_d, 2.0 * imag(zc) * inv_d, (1.0 - r2) * inv_d)
end

"""
    bloch_to_stereo(n::NTuple{3,Real}) -> ComplexF64

Inverse stereographic map `S² → ℂ ∪ {∞}` sending `(0, 0, -1) ↦ ∞`.
"""
function bloch_to_stereo(n::NTuple{3,Real})::ComplexF64
    x, y, z = Float64(n[1]), Float64(n[2]), Float64(n[3])
    denom = 1.0 + z
    if abs(denom) <= 1e-15
        return ComplexF64(Inf, 0.0)
    end
    return ComplexF64(x / denom, y / denom)
end

"""
    spin_coherent_ket(J::Real, z::Number) -> Vector{ComplexF64}

Normalized spin-`J` coherent state `|z⟩` in Dicke basis `m = -J : +J` (`c[d+1]` is `m = d - J`),
such that all `2J` Majorana stars coalesce at `z ∈ ℂ ∪ {∞}`.
"""
function spin_coherent_ket(J::Real, z::Number)::Vector{ComplexF64}
    twoJ = Int(round(2 * Float64(J)))
    @assert abs(2 * Float64(J) - twoJ) < 1e-12 "J=$J must be integer or half-integer"
    twoJ == 0 && return ComplexF64[1.0 + 0.0im]
    zc = ComplexF64(z)
    out = zeros(ComplexF64, twoJ + 1)
    if isinf(zc)
        out[1] = 1.0 + 0.0im
        return out
    end
    # Use polar log-free stabilization if |z| > 1
    if abs2(zc) <= 1.0
        inv_n = (1.0 + abs2(zc))^(-0.5 * twoJ)
        for d in 0:twoJ
            w = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
            out[d + 1] = inv_n * w * zc^(twoJ - d)
        end
    else
        iz = 1.0 / zc
        inv_n = (1.0 + abs2(iz))^(-0.5 * twoJ) * (zc / abs(zc))^twoJ
        for d in 0:twoJ
            w = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
            out[d + 1] = inv_n * w * iz^d
        end
    end
    return out ./ norm(out)
end

"""
    majorana_poly_eval(J::Real, cK::AbstractVector{<:Number}, z::Number) -> ComplexF64

Evaluates the Majorana polynomial `P_ψ(z) = ∑_{d=0}^{2J} (-1)^{2J-d} √(C(2J, d)) c_d z^d`.
"""
function majorana_poly_eval(J::Real, cK::AbstractVector{<:Number}, z::Number)::ComplexF64
    twoJ = Int(round(2 * Float64(J)))
    @assert length(cK) == twoJ + 1
    zc = ComplexF64(z)
    val = 0.0 + 0.0im
    for d in 0:twoJ
        sgn = isodd(twoJ - d) ? -1.0 : 1.0
        w = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
        val += sgn * w * ComplexF64(cK[d + 1]) * zc^d
    end
    return val
end

"""
    stars_to_ket(J::Real, roots::AbstractVector{<:Number}; n_south::Int=0) -> Vector{ComplexF64}

Vieta inverse Majorana map: reconstructs the unique normalized spin-`J` Dicke ket (`m = -J : +J`)
from finite roots `roots` and `n_south` stars at `z = ∞` (`length(roots) + n_south == 2J`).
"""
function stars_to_ket(J::Real, roots::AbstractVector{<:Number}; n_south::Int=0)::Vector{ComplexF64}
    twoJ = Int(round(2 * Float64(J)))
    finite_roots = ComplexF64[]
    south_count = n_south
    for r in roots
        rc = ComplexF64(r)
        if isinf(rc)
            south_count += 1
        else
            push!(finite_roots, rc)
        end
    end
    @assert length(finite_roots) + south_count == twoJ "Expected 2J=$twoJ total stars"
    # Build polynomial Q(z) = prod_{r in finite_roots} (z - r) = sum_{k=0}^{deg} coeff[k+1] z^k
    deg = length(finite_roots)
    coeff = zeros(ComplexF64, deg + 1)
    coeff[1] = 1.0 + 0.0im
    for (step, r) in enumerate(finite_roots)
        next_c = zeros(ComplexF64, deg + 1)
        for k in 0:(step - 1)
            next_c[k + 2] += coeff[k + 1]
            next_c[k + 1] -= r * coeff[k + 1]
        end
        coeff = next_c
    end
    # Embed into degree twoJ (n_south stars at Inf means z^{deg}..z^0 are coeff[deg+1]..coeff[1], high terms 0)
    ket = zeros(ComplexF64, twoJ + 1)
    for d in 0:deg
        sgn = isodd(twoJ - d) ? -1.0 : 1.0
        w = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
        ket[d + 1] = coeff[d + 1] / (sgn * w)
    end
    return ket ./ norm(ket)
end

"""
    husimi_Q(J::Real, cK::AbstractVector{<:Number}, z::Number) -> Float64

Normalized Husimi Q-function `Q(z) = ((2J + 1) / (4π)) |⟨z | ψ⟩|²` on `S²`.
"""
function husimi_Q(J::Real, cK::AbstractVector{<:Number}, z::Number)::Float64
    twoJ = Int(round(2 * Float64(J)))
    c = ComplexF64.(cK) ./ norm(cK)
    kz = spin_coherent_ket(J, z)
    return ((twoJ + 1) / (4.0 * pi)) * abs2(dot(kz, c))
end

"""
    mobius_su2(a::Number, b::Number, z::Number) -> ComplexF64

Fractional-linear `SU(2)` Möbius map `z ↦ (a z + b) / (-conj(b) z + conj(a))` on `ℂP¹`.
"""
function mobius_su2(a::Number, b::Number, z::Number)::ComplexF64
    ac, bc, zc = ComplexF64(a), ComplexF64(b), ComplexF64(z)
    if isinf(zc)
        return abs(bc) <= 1e-15 * max(1.0, abs(ac)) ? ComplexF64(Inf, 0.0) : (-ac / conj(bc))
    end
    den = -conj(bc) * zc + conj(ac)
    num = ac * zc + bc
    return abs(den) <= 1e-15 * max(1.0, abs(num)) ? ComplexF64(Inf, 0.0) : (num / den)
end

"""
    wigner_D_su2(J::Real, a::Number, b::Number) -> Matrix{ComplexF64}

Exact unitary `(2J+1)×(2J+1)` `SU(2)` spin-`J` Wigner representation matrix for `[a b; -b̄ ā]`
in Dicke basis `m = -J : +J`, covariant with `mobius_su2(a, b, z)` and exact on the `(-1)^{2J}`
spinor double-cover sign.
"""
function wigner_D_su2(J::Real, a::Number, b::Number)::Matrix{ComplexF64}
    twoJ = Int(round(2 * Float64(J)))
    @assert abs(2 * Float64(J) - twoJ) < 1e-12 "J=$J must be integer or half-integer"
    ac, bc = ComplexF64(a), ComplexF64(b)
    n2 = abs2(ac) + abs2(bc)
    ac /= sqrt(n2); bc /= sqrt(n2)
    twoJ == 0 && return fill(1.0 + 0.0im, 1, 1)

    D = zeros(ComplexF64, twoJ + 1, twoJ + 1)
    # Build (a z + b)^(twoJ - d') * (-conj(b) z + conj(a))^d' expanded in z^(twoJ - d)
    for dp in 0:twoJ
        nA = twoJ - dp
        nB = dp
        polyA = zeros(ComplexF64, nA + 1)
        for p in 0:nA
            polyA[p + 1] = Float64(binomial(BigInt(nA), BigInt(p))) * ac^p * bc^(nA - p)
        end
        polyB = zeros(ComplexF64, nB + 1)
        for q in 0:nB
            polyB[q + 1] = Float64(binomial(BigInt(nB), BigInt(q))) * (-conj(bc))^q * conj(ac)^(nB - q)
        end
        prod_poly = zeros(ComplexF64, twoJ + 1)
        for p in 0:nA, q in 0:nB
            prod_poly[p + q + 1] += polyA[p + 1] * polyB[q + 1]
        end
        w_dp = sqrt(Float64(binomial(BigInt(twoJ), BigInt(dp))))
        for d in 0:twoJ
            pow_z = twoJ - d
            w_d = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
            D[dp + 1, d + 1] = (w_dp / w_d) * prod_poly[pow_z + 1]
        end
    end
    return D
end

"""
    majorana_monic_divisor_eval(roots::AbstractVector{<:Number}, z::Number; lead::Number=1.0+0.0im) -> ComplexF64

Evaluates `lead * ∏_{r ∈ roots, |r| < ∞} (z - r)`, ignoring stars at `z = ∞` (matching degree deflation).
"""
function majorana_monic_divisor_eval(
    roots::AbstractVector{<:Number},
    z::Number;
    lead::Number=1.0 + 0.0im,
)::ComplexF64
    zc = ComplexF64(z)
    acc = ComplexF64(lead)
    for r in roots
        rc = ComplexF64(r)
        if !isinf(rc)
            acc *= (zc - rc)
        end
    end
    return acc
end

"""
    majorana_homogeneous_eval(J::Real, cK::AbstractVector{<:Number}, u::Number, v::Number) -> ComplexF64

Evaluates the homogeneous Borel-Weil section on `ℂP¹`:
  `P_hom(u, v) = ∑_{d=0}^{2J} (-1)^{2J-d} √(C(2J, d)) c_{d+1} u^d v^{2J-d}`
satisfying `P_hom(λu, λv) = λ^{2J} P_hom(u, v)` and `P_hom(z, 1) = majorana_poly_eval(J, cK, z)`.
"""
function majorana_homogeneous_eval(
    J::Real,
    cK::AbstractVector{<:Number},
    u::Number,
    v::Number,
)::ComplexF64
    twoJ = Int(round(2 * Float64(J)))
    @assert abs(2 * Float64(J) - twoJ) < 1e-12 "J=$J must be integer or half-integer"
    @assert length(cK) == twoJ + 1 "Expected 2J+1=$(twoJ + 1) amplitudes, got $(length(cK))"
    uc = ComplexF64(u)
    vc = ComplexF64(v)
    val = 0.0 + 0.0im
    for d in 0:twoJ
        sgn = isodd(twoJ - d) ? -1.0 : 1.0
        w = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
        val += sgn * w * ComplexF64(cK[d + 1]) * (uc^d) * (vc^(twoJ - d))
    end
    return val
end

"""
    majorana_log_one_form(roots::AbstractVector{<:Number}, z::Number) -> ComplexF64

Evaluates the logarithmic 1-form coefficient `∑_{r ∈ roots, |r| < ∞} (z - r)^{-1}`
on `ℂP¹ \\ {z_1, ..., z_{2J}}`.
"""
function majorana_log_one_form(roots::AbstractVector{<:Number}, z::Number)::ComplexF64
    zc = ComplexF64(z)
    acc = 0.0 + 0.0im
    for r in roots
        rc = ComplexF64(r)
        if !isinf(rc)
            diff = zc - rc
            @assert abs(diff) > 0.0 "Evaluation point z=$z coincides with pole r=$rc"
            acc += 1.0 / diff
        end
    end
    return acc
end

"""
    majorana_log_residue_integral(roots::AbstractVector{<:Number}, center::Number, radius::Real; n_pts::Int=512) -> ComplexF64

Evaluates `(2πi)^{-1} ∮_{C(center, radius)} majorana_log_one_form(roots, z) dz` via
periodic trapezoidal quadrature on `z(θ) = center + radius * e^{iθ}`, asserting
`radius > 0`, contour separation from every finite pole (`> 1e-10`), and minimum
monic polynomial magnitude (`> 1e-12`) on the contour.
"""
function majorana_log_residue_integral(
    roots::AbstractVector{<:Number},
    center::Number,
    radius::Real;
    n_pts::Int=512,
)::ComplexF64
    R = Float64(radius)
    @assert R > 0.0 "Contour radius must be positive, got $radius"
    @assert n_pts >= 4 "n_pts must be >= 4, got $n_pts"
    cc = ComplexF64(center)
    finite_roots = ComplexF64[ComplexF64(r) for r in roots if !isinf(ComplexF64(r))]
    if !isempty(finite_roots)
        min_pole_gap = minimum(abs(abs(r - cc) - R) for r in finite_roots)
        @assert min_pole_gap > 1e-10 "Contour C($center, $R) passes on or within 1e-10 of a pole (gap=$min_pole_gap)"
    end

    acc = 0.0 + 0.0im
    min_poly_abs = Inf
    for k in 1:n_pts
        theta = 2.0 * pi * (k - 1) / n_pts
        dz_factor = R * exp(1.0im * theta) # (z - center) = dz / (i dtheta)
        z = cc + dz_factor
        p_val = majorana_monic_divisor_eval(finite_roots, z)
        min_poly_abs = min(min_poly_abs, abs(p_val))
        acc += majorana_log_one_form(finite_roots, z) * dz_factor
    end
    @assert min_poly_abs > 1e-12 "Minimum |P(z)|=$min_poly_abs <= 1e-12 on contour C($center, $R)"
    return acc / n_pts
end

"""
    majorana_poly_residue_integral(J::Real, cK::AbstractVector{<:Number}, center::Number, radius::Real; n_pts::Int=512) -> ComplexF64

Evaluates `(2πi)^{-1} ∮_{C(center, radius)} (P'(z) / P(z)) dz` directly from
`majorana_poly_eval` via holomorphic 4-point central derivative and periodic trapezoidal
quadrature, asserting `radius > 0`, pole separation `> 1e-10`, and `min |P(z(θ))| > 1e-12`.
"""
function majorana_poly_residue_integral(
    J::Real,
    cK::AbstractVector{<:Number},
    center::Number,
    radius::Real;
    n_pts::Int=512,
)::ComplexF64
    R = Float64(radius)
    @assert R > 0.0 "Contour radius must be positive, got $radius"
    @assert n_pts >= 4 "n_pts must be >= 4, got $n_pts"
    cc = ComplexF64(center)
    ms = majorana_stars(J, cK)
    finite_roots = ComplexF64[r for r in ms.roots if !isinf(r)]
    twoJ = Int(round(2 * Float64(J)))
    c_norm = ComplexF64.(cK) ./ norm(cK)
    a_poly = ComplexF64[
        (isodd(twoJ - d) ? -1.0 : 1.0) * sqrt(Float64(binomial(BigInt(twoJ), BigInt(d)))) * c_norm[d + 1]
        for d in 0:twoJ
    ]
    if !isempty(finite_roots)
        min_pole_gap = minimum(abs(abs(r - cc) - R) for r in finite_roots)
        @assert min_pole_gap > 1e-10 "Contour C($center, $R) passes on or within 1e-10 of a pole (gap=$min_pole_gap)"
        for r in finite_roots
            dr = r - cc
            adr = abs(dr)
            if adr > 0.0
                z_proj = cc + R * (dr / adr)
                pz_proj = majorana_poly_eval(J, c_norm, z_proj)
                poly_scale = sum(abs(a_poly[d + 1]) * (abs(z_proj)^d) for d in 0:twoJ)
                @assert abs(pz_proj) > 1e-12 * max(1.0, poly_scale) "Contour C($center, $R) hits or grazes a (possibly multiple) pole at z_proj=$z_proj (|P|=$(abs(pz_proj)), scale=$poly_scale)"
            end
        end
    end

    acc = 0.0 + 0.0im
    min_poly_abs = Inf
    for k in 1:n_pts
        theta = 2.0 * pi * (k - 1) / n_pts
        dz_factor = R * exp(1.0im * theta)
        z = cc + dz_factor
        pz = majorana_poly_eval(J, c_norm, z)
        min_poly_abs = min(min_poly_abs, abs(pz))
        h = 1e-3 * min(1.0, max(1e-2, 0.25 * R))
        dpz = (majorana_poly_eval(J, c_norm, z + h) -
               majorana_poly_eval(J, c_norm, z - h) -
               1.0im * (majorana_poly_eval(J, c_norm, z + 1.0im * h) -
                        majorana_poly_eval(J, c_norm, z - 1.0im * h))) / (4.0 * h)
        acc += (dpz / pz) * dz_factor
    end
    @assert min_poly_abs > 1e-12 "Minimum |P(z)|=$min_poly_abs <= 1e-12 on contour C($center, $R)"
    return acc / n_pts
end

"""
    majorana_gram_aplanarity(stars_S2::AbstractVector{NTuple{3,Float64}}) -> Float64

Computes the O(3)-invariant Lagrange/Gram determinant sum
  `∑_{i,j,k=1}^M det(G_{ijk})` where `(G_{ijk})_{ab} = n_{idx_a} · n_{idx_b}`
over all ordered triples `(i, j, k)` as a coordinate-free cross-check against
`M^3 * majorana_aplanarity(stars_S2).chi_Maj`.
"""
function majorana_gram_aplanarity(stars_S2::AbstractVector{NTuple{3,Float64}})::Float64
    M = length(stars_S2)
    M < 3 && return 0.0
    total = 0.0
    @inbounds for i in 1:M
        ni = stars_S2[i]
        g11 = ni[1] * ni[1] + ni[2] * ni[2] + ni[3] * ni[3]
        for j in 1:M
            i == j && continue
            nj = stars_S2[j]
            g22 = nj[1] * nj[1] + nj[2] * nj[2] + nj[3] * nj[3]
            g12 = ni[1] * nj[1] + ni[2] * nj[2] + ni[3] * nj[3]
            for k in 1:M
                (k == i || k == j) && continue
                nk = stars_S2[k]
                g33 = nk[1] * nk[1] + nk[2] * nk[2] + nk[3] * nk[3]
                g13 = ni[1] * nk[1] + ni[2] * nk[2] + ni[3] * nk[3]
                g23 = nj[1] * nk[1] + nj[2] * nk[2] + nj[3] * nk[3]
                detG = g11 * g22 * g33 + 2.0 * g12 * g23 * g13 -
                       g11 * g23 * g23 - g22 * g13 * g13 - g33 * g12 * g12
                total += max(0.0, detG)
            end
        end
    end
    return total
end

function run_self_tests()
    t0 = time()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))

    logline("==========================================================================")
    logline("MajoranaQGTDiagnostics Self-Test Suite")
    logline("==========================================================================")

    # 1. J = 0 guard (0_1^+ ground state)
    m0 = majorana_stars(0, [1.0])
    cls0 = constellation_multipoles(m0.stars_S2)
    ap0 = majorana_aplanarity(m0.stars_S2)
    @assert isempty(m0.roots) && !isnan(m0.dipole_norm) && cls0.shape == :scalar_J0 && ap0.chi_Maj == 0.0
    logline(@sprintf("  [PASS] J=0 scalar guard: shape=%s, dipole_norm=%.1f (no NaN)", string(cls0.shape), m0.dipole_norm))

    # 2. Half-integer spin J = 3/2 (K = -3/2, -1/2, +1/2, +3/2) symmetric coherent vs Kramers
    m32 = majorana_stars(1.5, [0.0, 0.0, 0.0, 1.0])
    cls32 = constellation_multipoles(m32.stars_S2)
    @assert m32.n_north == 3 && abs(cls32.T1 - 1.0) < 1e-13
    logline(@sprintf("  [PASS] Half-integer J=3/2 |3/2,+3/2>: n_north=%d, T1=%.4f", m32.n_north, cls32.T1))

    # 3. Axial K = 0 rotor (J = 2) -> coplanar great-circle stars (chi_Maj < 1e-28)
    m2_ax = majorana_stars(2, [0.0, 0.0, 1.0, 0.0, 0.0])
    cls2_ax = constellation_multipoles(m2_ax.stars_S2)
    ap2_ax = majorana_aplanarity(m2_ax.stars_S2)
    @assert m2_ax.n_north == 2 && m2_ax.n_south == 2
    @assert abs(cls2_ax.T1) < 1e-14 && abs(cls2_ax.T2 - 1.0) < 1e-14 && cls2_ax.shape == :axial_K0_poles
    @assert ap2_ax.chi_Maj < 1e-28 && ap2_ax.is_planar
    logline(@sprintf("  [PASS] Axial K=0 (J=2): (N,S)=(%d,%d), (T1,T2,T3,T4)=(%.3f,%.3f,%.3f,%.3f) chi_Maj=%.2e [%s]",
                     m2_ax.n_north, m2_ax.n_south, cls2_ax.T1, cls2_ax.T2, cls2_ax.T3, cls2_ax.T4, ap2_ax.chi_Maj, string(cls2_ax.shape)))

    # 4. Strong triaxial equatorial square (1/sqrt(2) (|2,+2> + |2,-2>)) -> coplanar great circle (chi_Maj < 1e-28)
    m2_sq = majorana_stars(2, [1.0, 0.0, 0.0, 0.0, 1.0] ./ sqrt(2.0))
    cls2_sq = constellation_multipoles(m2_sq.stars_S2)
    ap2_sq = majorana_aplanarity(m2_sq.stars_S2)
    @assert abs(m2_sq.equatorial_fraction - 1.0) < 1e-14
    @assert abs(cls2_sq.T1) < 1e-14 && abs(cls2_sq.T2 - 0.25) < 1e-14 && abs(cls2_sq.T4 - 11.0 / 16.0) < 1e-14
    @assert cls2_sq.shape == :equatorial_square
    @assert ap2_sq.chi_Maj < 1e-28 && ap2_sq.is_planar
    logline(@sprintf("  [PASS] Triaxial equatorial square (J=2): eq=%.2f, chi_Maj=%.2e [%s]",
                     m2_sq.equatorial_fraction, ap2_sq.chi_Maj, string(cls2_sq.shape)))

    # 5. Cyclic / chiral Platonic tetrahedron [-1, 0, sqrt(2), 0, 1] -> non-planar chi_Maj > 0
    m2_tet = majorana_stars(2, [-1.0, 0.0, sqrt(2.0), 0.0, 1.0])
    cls2_tet = constellation_multipoles(m2_tet.stars_S2)
    ap2_tet = majorana_aplanarity(m2_tet.stars_S2)
    radii_tet = sort(abs.(m2_tet.roots))
    r_lo = sqrt(2.0 - sqrt(3.0))
    r_hi = sqrt(2.0 + sqrt(3.0))
    @assert abs(radii_tet[1] - r_lo) < 1e-13 && abs(radii_tet[4] - r_hi) < 1e-13
    @assert cls2_tet.k_anticoherent == 2 && abs(cls2_tet.T3 - 5.0 / 9.0) < 1e-13 && cls2_tet.shape == :platonic_tetrahedron
    @assert ap2_tet.chi_Maj > 0.1 && !ap2_tet.is_planar
    logline(@sprintf("  [PASS] Platonic tetrahedron (J=2): |z|=(%.4f, %.4f), T3=%.4f, chi_Maj=%.6f [%s]",
                     radii_tet[1], radii_tet[4], cls2_tet.T3, ap2_tet.chi_Maj, string(cls2_tet.shape)))

    # 6. Octahedral T_d 3^- state (|3,+2> - |3,-2>)/sqrt(2) -> non-planar chi_Maj > 0
    m3_oct = majorana_stars(3, [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0))
    cls3_oct = constellation_multipoles(m3_oct.stars_S2)
    ap3_oct = majorana_aplanarity(m3_oct.stars_S2)
    @assert m3_oct.n_north == 1 && m3_oct.n_south == 1
    @assert cls3_oct.k_anticoherent == 3 && abs(cls3_oct.T4 - 7.0 / 12.0) < 1e-13 && cls3_oct.shape == :platonic_octahedron
    @assert ap3_oct.chi_Maj > 0.1 && !ap3_oct.is_planar
    logline(@sprintf("  [PASS] Platonic octahedron (J=3): (N,S)=(%d,%d), T4=%.4f, chi_Maj=%.6f [%s]",
                     m3_oct.n_north, m3_oct.n_south, cls3_oct.T4, ap3_oct.chi_Maj, string(cls3_oct.shape)))

    # 7. Antipodal spatial parity map z -> -1/conj(z) flips every star n -> -n
    z_test = [ComplexF64(0.6, 0.8), ComplexF64(-1.2, 0.3)]
    z_ant = antipodal_parity_stars(z_test)
    for (z, za) in zip(z_test, z_ant)
        n1 = stereo_to_bloch(z)
        n2 = stereo_to_bloch(za)
        @assert hypot(n1[1] + n2[1], n1[2] + n2[2], n1[3] + n2[3]) < 1e-14
    end
    logline("  [PASS] Antipodal parity map z -> -1/conj(z) exact to < 1e-14")

    # 8. S_{2I} Permutation Invariance of chi_Maj & rank-ordered signed chiral sum (J = 2 & I = 14)
    rng = MersenneTwister(20261219)
    # 8a. Coplanar great-circle stars for I = 14 (2I = 28 stars on tilted great circle)
    u_ax = (0.3, -0.5, sqrt(1.0 - 0.09 - 0.25))
    v_ax = (-u_ax[2], u_ax[1], 0.0)
    v_ax = v_ax ./ hypot(v_ax...)
    w_ax = (
        u_ax[2] * v_ax[3] - u_ax[3] * v_ax[2],
        u_ax[3] * v_ax[1] - u_ax[1] * v_ax[3],
        u_ax[1] * v_ax[2] - u_ax[2] * v_ax[1],
    )
    great_circle_28 = [
        begin
            ph = 2.0 * pi * (k - 0.3) / 28
            (cos(ph) * v_ax[1] + sin(ph) * w_ax[1],
             cos(ph) * v_ax[2] + sin(ph) * w_ax[2],
             cos(ph) * v_ax[3] + sin(ph) * w_ax[3])
        end for k in 1:28
    ]
    ap_gc28 = majorana_aplanarity(great_circle_28)
    @assert ap_gc28.chi_Maj < 1e-28 && ap_gc28.is_planar

    # 8b. Non-planar 3D chiral state at I = 14 (2I = 28 stars) + S_{2I} shuffle invariance
    cK_chiral14 = ComplexF64[
        exp(-(m / 5.5)^2) * exp(0.4im * m) + 0.35 * (isodd(m + 14) ? 1.0im : -1.0) * exp(-((m - 6) / 4.0)^2)
        for m in -14:14
    ]
    cK_chiral14 ./= norm(cK_chiral14)
    stars_14 = majorana_stars(14, cK_chiral14).stars_S2
    ap_14 = majorana_aplanarity(stars_14)
    @assert ap_14.chi_Maj > 1e-3 && !ap_14.is_planar
    max_perm_diff_chi = 0.0
    max_perm_diff_ord = 0.0
    for _ in 1:20
        perm_stars = stars_14[randperm(rng, length(stars_14))]
        ap_p = majorana_aplanarity(perm_stars)
        max_perm_diff_chi = max(max_perm_diff_chi, abs(ap_p.chi_Maj - ap_14.chi_Maj))
        max_perm_diff_ord = max(max_perm_diff_ord, abs(ap_p.signed_ordered_sum - ap_14.signed_ordered_sum))
    end
    @assert max_perm_diff_chi < 1e-14
    @assert max_perm_diff_ord < 1e-14
    logline(@sprintf("  [PASS] S_{2I} permutation invariance (I=14, 2I=28): chi_Maj=%.6f, gc_chi=%.2e, max_perm_err=(%.2e, %.2e)",
                     ap_14.chi_Maj, ap_gc28.chi_Maj, max_perm_diff_chi, max_perm_diff_ord))

    # 9. Chiral Berry holonomy gamma_Berry = pi (mod 2pi) around planar chiral barrier + gauge invariance + QGT
    berry_res = chiral_berry_holonomy(n_theta=128, radius=1.0, mass_reg=1e-4, n_grid=25, n_rad=32, n_ang=64)
    @assert abs(berry_res.gamma_berry - pi) < 1e-12
    @assert abs(berry_res.plaquette_berry_integral - pi) < 1e-12
    @assert abs(berry_res.qgt_omega_integral - berry_res.qgt_omega_analytic) < 1e-6
    @assert berry_res.max_robertson_schrodinger_excess < 1e-12
    # Random U(1) gauge scramble on states
    gauged_states = [exp(1.0im * 2.0 * pi * rand(rng)) .* s for s in berry_res.states]
    berry_gauged = chiral_berry_holonomy(gauged_states)
    @assert abs(berry_gauged.gamma_berry - pi) < 1e-12
    @assert abs(berry_gauged.gamma_berry - berry_res.gamma_berry) < 1e-14
    logline(@sprintf("  [PASS] Planar-barrier Berry holonomy: loop=%.12f (|g-pi|=%.2e), plaquette=%.12f, QGT_int=%.6f (RS_excess=%.2e)",
                     berry_res.gamma_berry, abs(berry_res.gamma_berry - pi),
                     berry_res.plaquette_berry_integral, berry_res.qgt_omega_integral,
                     berry_res.max_robertson_schrodinger_excess))

    # 10. SVD/eigen-free whiten_hill_wheeler_K & ||W N W - P_kept||_F / ||P_kept||_F <= 1e-15
    # 10a. CPU small rank-deficient Hermitian overlap matrix (n=15, rank=10, kappa=15)
    n_cpu, r_cpu = 15, 10
    Q_cpu = Matrix(qr(randn(rng, ComplexF64, n_cpu, n_cpu)).Q)
    lams_cpu = vcat(exp.(range(log(1.0), log(1.0 / 15.0); length=r_cpu)), fill(1e-14, 2), zeros(n_cpu - r_cpu - 2))
    N_cpu = 0.5 .* (Q_cpu * Diagonal(lams_cpu) * adjoint(Q_cpu) .+ adjoint(Q_cpu * Diagonal(lams_cpu) * adjoint(Q_cpu)))
    wops_cpu = svd_free_whitening_operators(N_cpu; norm_cut=1e-12, tol=1e-15, use_gpu=false)
    rel_whiten_cpu = norm(wops_cpu.W * wops_cpu.N_kept * wops_cpu.W - wops_cpu.P_kept) / norm(wops_cpu.P_kept)
    @assert rel_whiten_cpu <= 1e-15
    g_test = randn(rng, ComplexF64, n_cpu)
    f_whitened = whiten_hill_wheeler_K(N_cpu, g_test; norm_cut=1e-12)
    @assert abs(norm(f_whitened) - 1.0) < 1e-14

    # 10b. Exact boundary norm_cut = 1e-12 rejection (eigenvalue == norm_cut must be discarded)
    lams_bnd = [1.0, 1e-2, 1e-3, 1e-4, 1e-12, 0.0, 0.0, 0.0]
    Q_bnd = Matrix(qr(randn(rng, ComplexF64, 8, 8)).Q)
    N_bnd = 0.5 .* (Q_bnd * Diagonal(lams_bnd) * adjoint(Q_bnd) .+ adjoint(Q_bnd * Diagonal(lams_bnd) * adjoint(Q_bnd)))
    wops_bnd = svd_free_whitening_operators(N_bnd; norm_cut=1e-12, tol=1e-15, use_gpu=false)
    @assert abs(real(tr(wops_bnd.P_kept)) - 4.0) < 1e-10
    @assert norm(wops_bnd.W * wops_bnd.N_kept * wops_bnd.W - wops_bnd.P_kept) / norm(wops_bnd.P_kept) < 1e-12

    # 10c. GPU Ozaki2DrazinPinv whitening verification (when CUDA & Ozaki2CRT available)
    rel_whiten_gpu = NaN
    if _HAS_OZAKI2_DRAZIN && Ozaki2DrazinPinv.Ozaki2CRT.has_gb10_ozaki2()
        n_gpu, r_gpu = 128, 96
        Q_gpu = Matrix(qr(randn(rng, ComplexF64, n_gpu, n_gpu)).Q)
        lams_gpu = vcat(exp.(range(log(1.0), log(1.0 / 15.0); length=r_gpu)), zeros(n_gpu - r_gpu))
        N_gmat = 0.5 .* (Q_gpu * Diagonal(lams_gpu) * adjoint(Q_gpu) .+ adjoint(Q_gpu * Diagonal(lams_gpu) * adjoint(Q_gpu)))
        wops_gpu = svd_free_whitening_operators(N_gmat; norm_cut=1e-12, tol=1e-15, use_gpu=true)
        rel_whiten_gpu = norm(wops_gpu.W * wops_gpu.N_kept * wops_gpu.W - wops_gpu.P_kept) / norm(wops_gpu.P_kept)
        @assert rel_whiten_gpu <= 1e-15
        g_gpu = randn(rng, ComplexF64, n_gpu)
        f_gpu = whiten_hill_wheeler_K(N_gmat, g_gpu; norm_cut=1e-12)
        @assert abs(norm(f_gpu) - 1.0) < 1e-14
    end
    logline(@sprintf("  [PASS] SVD-free whiten_hill_wheeler_K: CPU rel_err=%.3e (<=1e-15) | GPU Ozaki2 rel_err=%.3e",
                     rel_whiten_cpu, rel_whiten_gpu))

    # 11. Majorana monic divisor factorization (including n_south > 0 leading coeff) & homogeneous scaling
    # 11a. Generic spin-2 tetrahedral state (n_south == 0)
    c_tet = ComplexF64[-1.0, 0.0, sqrt(2.0), 0.0, 1.0] ./ 2.0
    ms_tet = majorana_stars(2, c_tet)
    lead_tet = (-1.0)^0 * sqrt(Float64(binomial(BigInt(4), BigInt(4)))) * c_tet[5]
    max_div_err_tet = maximum(
        abs(majorana_poly_eval(2, c_tet, z) - majorana_monic_divisor_eval(ms_tet.roots, z; lead=lead_tet))
        for z in (0.3 + 0.4im, -1.1 + 0.7im, 0.2 - 1.3im)
    )
    @assert max_div_err_tet < 1e-13

    # 11b. Octahedral T_d 3^- state (n_north = 1, n_south = 1 -> leading coeff at a[2J + 1 - n_south])
    c_oct = ComplexF64[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0)
    ms_oct = majorana_stars(3, c_oct)
    twoJ_oct = 6
    @assert ms_oct.n_south == 1
    d_lead_oct = twoJ_oct - ms_oct.n_south
    lead_oct = (isodd(twoJ_oct - d_lead_oct) ? -1.0 : 1.0) *
               sqrt(Float64(binomial(BigInt(twoJ_oct), BigInt(d_lead_oct)))) * c_oct[d_lead_oct + 1]
    max_div_err_oct = maximum(
        abs(majorana_poly_eval(3, c_oct, z) - majorana_monic_divisor_eval(ms_oct.roots, z; lead=lead_oct))
        for z in (0.5 + 0.2im, -0.8 + 0.6im, 1.4 - 0.9im)
    )
    @assert max_div_err_oct < 1e-13

    # 11c. Homogeneous Borel-Weil section scaling P_hom(lambda*u, lambda*v) == lambda^{2J} P_hom(u, v)
    lam_scale = 1.35 * exp(0.42im)
    u0, v0 = 0.7 - 0.3im, 1.1 + 0.5im
    phom_base = majorana_homogeneous_eval(3, c_oct, u0, v0)
    phom_scaled = majorana_homogeneous_eval(3, c_oct, lam_scale * u0, lam_scale * v0)
    hom_scale_err = abs(phom_scaled - (lam_scale^6) * phom_base)
    hom_dehom_err = abs(majorana_homogeneous_eval(3, c_oct, u0, 1.0) - majorana_poly_eval(3, c_oct, u0))
    @assert hom_scale_err < 1e-13 && hom_dehom_err < 1e-14
    logline(@sprintf("  [PASS] Monic divisor (n_inf=%d) & homogeneous scaling: div_err=(%.2e, %.2e), hom_err=%.2e",
                     ms_oct.n_south, max_div_err_tet, max_div_err_oct, hom_scale_err))

    # 12. Logarithmic 1-form residue integrals & contour-on-pole guard
    r0_tet = ms_tet.roots[1]
    rad_tet = 0.15
    res_log_1 = majorana_log_residue_integral(ms_tet.roots, r0_tet, rad_tet)
    res_poly_1 = majorana_poly_residue_integral(2, c_tet, r0_tet, rad_tet)
    res_log_all = majorana_log_residue_integral(ms_tet.roots, 0.0, 3.0)
    res_poly_all = majorana_poly_residue_integral(2, c_tet, 0.0, 3.0)
    res_log_out = majorana_log_residue_integral(ms_tet.roots, 10.0 + 0.0im, 0.5)
    @assert abs(res_log_1 - 1.0) < 1e-12 && abs(res_poly_1 - 1.0) < 1e-11
    @assert abs(res_log_all - 4.0) < 1e-12 && abs(res_poly_all - 4.0) < 1e-11
    @assert abs(res_log_out) < 1e-12

    # Verify contour-on-pole fails loudly for both residue integral functions
    threw_log = false
    try
        majorana_log_residue_integral(ms_tet.roots, 0.0, abs(r0_tet))
    catch err
        threw_log = err isa AssertionError
    end
    threw_poly = false
    try
        majorana_poly_residue_integral(2, c_tet, 0.0, abs(r0_tet))
    catch err
        threw_poly = err isa AssertionError
    end
    @assert threw_log && threw_poly

    # Regression: multiplicity m >= 2 pole on contour must throw AssertionError despite O(eps^(1/m)) companion splitting
    z_mult = 0.65 - 0.42im
    for J_mult in (1.0, 1.5, 2.0)
        threw_mult = false
        try
            majorana_poly_residue_integral(J_mult, spin_coherent_ket(J_mult, z_mult), 0.0, abs(z_mult))
        catch err
            threw_mult = err isa AssertionError
        end
        @assert threw_mult "Expected AssertionError for multiplicity-$(Int(round(2 * J_mult))) pole on contour at J=$J_mult"
    end
    logline(@sprintf("  [PASS] Log 1-form residues: single=%.12f+%.1ei, total=%.12f, out=%.2e, pole_guard=(%s,%s,mult=true)",
                     real(res_log_1), imag(res_log_1), real(res_log_all), abs(res_log_out), string(threw_log), string(threw_poly)))

    # 13. Gram aplanarity parity against M^3 * chi_Maj (128/9 tetrahedron, 48 octahedron, 0 planar)
    gram_tet = majorana_gram_aplanarity(m2_tet.stars_S2)
    gram_oct = majorana_gram_aplanarity(m3_oct.stars_S2)
    gram_ax = majorana_gram_aplanarity(m2_ax.stars_S2)
    gram_sq = majorana_gram_aplanarity(m2_sq.stars_S2)
    @assert abs(gram_tet - 128.0 / 9.0) < 1e-12
    @assert abs(gram_tet - (4^3) * ap2_tet.chi_Maj) < 1e-12
    @assert abs(gram_oct - 48.0) < 1e-12
    @assert abs(gram_oct - (6^3) * ap3_oct.chi_Maj) < 1e-12
    @assert gram_ax < 1e-13 && gram_sq < 1e-13
    @assert abs(gram_ax - (4^3) * ap2_ax.chi_Maj) < 1e-13
    @assert abs(gram_sq - (4^3) * ap2_sq.chi_Maj) < 1e-13
    logline(@sprintf("  [PASS] Gram aplanarity parity: tet=%.6f (128/9), oct=%.6f (48), planar=(%.2e, %.2e)",
                     gram_tet, gram_oct, gram_ax, gram_sq))

    elapsed = time() - t0
    logline(@sprintf("Runtime: %.2f s", elapsed))
    logline("ALL_MAJORANA_QGT_DIAGNOSTICS_PASSED")
    mkpath(dirname(DIAGNOSTICS_REPORT_PATH))
    write(DIAGNOSTICS_REPORT_PATH, join(lines, "\n") * "\n")
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    MajoranaQGTDiagnostics.run_self_tests()
end
