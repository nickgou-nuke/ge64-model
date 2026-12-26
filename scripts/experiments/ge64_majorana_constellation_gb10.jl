#!/usr/bin/env julia
#=
Majorana Stellar Constellation, SO(3)-Invariant Legendre Multipoles (T1..T4),
Spin-2 BEC <-> Nuclear (beta2, gamma) Invariants, Cauchy Argument Principle,
and Whitened 3D AMP Body-Frame Extraction on 64Ge (40Ca core, NN+2n3n) on GB10.
=#

using CUDA
using LinearAlgebra
using Printf
using Serialization

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
using .Ozaki2CRT

include(joinpath(@__DIR__, "amp_gcm_3d_engine.jl"))

const REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_majorana_constellation_report.txt")

# ---------------------------------------------------------------------------
# 1. Bug-Fixed Pole-Deflated Majorana Constellation Extractor (J=0 & 1/2-int safe)
# ---------------------------------------------------------------------------

function majorana_stars(J::Real, fK::AbstractVector{<:Number}; tol::Float64=1e-12)
    twoJ = Int(round(2 * J))
    @assert abs(2 * J - twoJ) < 1e-12 "J must be integer or half-integer, got $J"
    @assert length(fK) == twoJ + 1 "Expected 2J+1 = $(twoJ + 1) amplitudes, got $(length(fK))"

    if twoJ == 0
        return (stars_z=ComplexF64[], stars_S2=NTuple{3, Float64}[],
                m_north=0, m_south=0, equatorial_fraction=0.0,
                min_star_separation=0.0, dipole_norm=0.0)
    end

    c = ComplexF64.(fK) ./ norm(fK)
    a = Vector{ComplexF64}(undef, twoJ + 1)
    for k in 0:twoJ
        # Ordering fK[k+1] corresponds to K = -J + k -> d = J + K = k, J - K = twoJ - k
        sgn = isodd(twoJ - k) ? -1.0 : 1.0
        a[k + 1] = sgn * sqrt(Float64(binomial(BigInt(twoJ), BigInt(k)))) * c[k + 1]
    end

    cutoff = tol * max(maximum(abs, a), eps(Float64))
    nz_idx = findall(x -> abs(x) > cutoff, a)
    @assert !isempty(nz_idx) "Zero state vector passed to majorana_stars"

    m_north = nz_idx[1] - 1
    d_deg   = nz_idx[end] - 1
    m_south = twoJ - d_deg
    deg_rem = d_deg - m_north

    stars_z = ComplexF64[]
    stars_S2 = NTuple{3, Float64}[]

    for _ in 1:m_north
        push!(stars_z, ComplexF64(0.0, 0.0))
        push!(stars_S2, (0.0, 0.0, 1.0))
    end

    if deg_rem > 0
        sub_a = a[(m_north + 1):(d_deg + 1)]
        C = zeros(ComplexF64, deg_rem, deg_rem)
        for i in 1:(deg_rem - 1)
            C[i + 1, i] = 1.0 + 0.0im
        end
        C[:, end] .= .-(sub_a[1:deg_rem] ./ sub_a[end])
        for z in eigvals(C)
            push!(stars_z, z)
            r2 = abs2(z)
            inv_d = 1.0 / (1.0 + r2)
            push!(stars_S2, (2.0 * real(z) * inv_d, 2.0 * imag(z) * inv_d, (1.0 - r2) * inv_d))
        end
    end

    for _ in 1:m_south
        push!(stars_z, ComplexF64(Inf, 0.0))
        push!(stars_S2, (0.0, 0.0, -1.0))
    end

    n_eq = count(p -> abs(p[3]) < 1e-3, stars_S2)
    cx = sum(p[1] for p in stars_S2) / twoJ
    cy = sum(p[2] for p in stars_S2) / twoJ
    cz = sum(p[3] for p in stars_S2) / twoJ
    dipole_norm = sqrt(cx^2 + cy^2 + cz^2)

    min_sep = Inf
    for i in 1:(twoJ - 1), j in (i + 1):twoJ
        d = hypot(stars_S2[i][1] - stars_S2[j][1],
                  stars_S2[i][2] - stars_S2[j][2],
                  stars_S2[i][3] - stars_S2[j][3])
        d < min_sep && (min_sep = d)
    end
    min_sep = isinf(min_sep) ? 0.0 : min_sep

    return (; stars_z, stars_S2, m_north, m_south,
            equatorial_fraction=(n_eq / twoJ),
            min_star_separation=min_sep,
            dipole_norm)
end

# ---------------------------------------------------------------------------
# 2. SO(3)-Invariant Legendre Multipoles (T1..T4) & Spin-2 BEC Invariants
# ---------------------------------------------------------------------------

function constellation_multipoles(stars_S2::AbstractVector{NTuple{3, Float64}}; tol::Float64=1e-6)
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
        if T2 > 1.0 - tol
            :axial_K0_poles
        elseif M == 4 && abs(T2 - 0.25) < 1e-3
            :triaxial_equatorial_ring
        else
            :triaxial_1_anticoherent
        end
    elseif k == 2
        (M == 4 && abs(T3 - 5.0 / 9.0) < 1e-3) ? :platonic_tetrahedron : Symbol("2_anticoherent")
    elseif k == 3
        (M == 6 && abs(T4 - 7.0 / 12.0) < 1e-3) ? :platonic_octahedron : Symbol("3_anticoherent")
    else
        :high_order_spherical_design
    end
    return (; T1, T2, T3, T4, k_anticoherent=k, shape)
end

function spin2_bec_invariants(fK::AbstractVector{<:Number})
    @assert length(fK) == 5 "Spin-2 BEC invariants require J = 2 (length 5)"
    c = ComplexF64.(fK) ./ norm(fK)
    # Ordered K = -2, -1, 0, +1, +2
    gm2, gm1, g0, gp1, gp2 = c[1], c[2], c[3], c[4], c[5]
    A00 = abs(g0^2 - 2.0 * gp1 * gm1 + 2.0 * gp2 * gm2)
    # Dipole magnetization <F>
    Fz = sum((-2 + (idx - 1)) * abs2(c[idx]) for idx in 1:5)
    Fp = sqrt(4.0) * conj(gp2) * gp1 + sqrt(6.0) * conj(gp1) * g0 +
         sqrt(6.0) * conj(g0) * gm1 + sqrt(4.0) * conj(gm1) * gm2
    mag = sqrt(real(Fz)^2 + abs2(Fp))
    return (; mag, A00)
end

# Holomorphic Majorana polynomial evaluation & Cauchy Argument Principle star counter
function eval_majorana_poly(J::Real, fK::AbstractVector{<:Number}, z::ComplexF64)::ComplexF64
    twoJ = Int(round(2 * J))
    c = ComplexF64.(fK) ./ norm(fK)
    acc = zero(ComplexF64)
    z_pow = one(ComplexF64)
    for k in 0:twoJ
        sgn = isodd(twoJ - k) ? -1.0 : 1.0
        coef = sgn * sqrt(Float64(binomial(BigInt(twoJ), BigInt(k)))) * c[k + 1]
        acc += coef * z_pow
        z_pow *= z
    end
    return acc
end

function count_stars_in_disk(J::Real, fK::AbstractVector{<:Number}, R::Float64; n_pts::Int=512)::Int
    winding = 0.0
    z_prev = ComplexF64(R, 0.0)
    p_prev = eval_majorana_poly(J, fK, z_prev)
    for k in 1:n_pts
        theta = (2.0 * pi * k) / n_pts
        z = ComplexF64(R * cos(theta), R * sin(theta))
        p = eval_majorana_poly(J, fK, z)
        winding += angle(p / p_prev)
        p_prev = p
    end
    return round(Int, winding / (2.0 * pi))
end

# ---------------------------------------------------------------------------
# 3. Main Analytical Verification + Live 64Ge 3D AMP Whitened Constellation
# ---------------------------------------------------------------------------

function main()
    BLAS.set_num_threads(2)
    lines = String[]
    function logline(s::String)
        println(s)
        push!(lines, s)
    end

    t0 = time()
    logline("==================================================================================")
    logline("Majorana Stellar Constellation, T1..T4 Platonic Classifier & Live 64Ge 3D AMP")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    logline("\n--- Part 1: Exact Analytical & Bug-Fix Benchmarks ---")

    # 1. J = 0 ground state guard (no NaN)
    m0 = majorana_stars(0, [1.0])
    c0 = constellation_multipoles(m0.stars_S2)
    @assert isempty(m0.stars_z) && !isnan(m0.dipole_norm) && !isnan(m0.equatorial_fraction)
    @assert c0.shape === :scalar_J0 && c0.k_anticoherent == -1
    logline("  J=0 ground state guard : shape=$(c0.shape), no NaN verified")

    # 2. Half-integer spin J = 3/2 (odd-A supermultiplet check)
    m32 = majorana_stars(1.5, [0.0, 1.0, 0.0, 1.0] ./ sqrt(2.0))
    c32 = constellation_multipoles(m32.stars_S2)
    @assert length(m32.stars_z) == 3
    logline(@sprintf("  Half-int J=3/2 check   : 2J=%d stars | T=(%.3f, %.3f, %.3f, %.3f)",
                     length(m32.stars_z), c32.T1, c32.T2, c32.T3, c32.T4))

    # 3. Coherent |2, +2>
    m_coh = majorana_stars(2, [0.0, 0.0, 0.0, 0.0, 1.0])
    c_coh = constellation_multipoles(m_coh.stars_S2)
    @assert c_coh.shape === :coherent && abs(c_coh.T1 - 1.0) < 1e-12
    logline(@sprintf("  Coherent |2,+2>        : shape=%-24s | T=(%.4f, %.4f, %.4f, %.4f)",
                     string(c_coh.shape), c_coh.T1, c_coh.T2, c_coh.T3, c_coh.T4))

    # 4. Axial K = 0 (2^+)
    m_ax = majorana_stars(2, [0.0, 0.0, 1.0, 0.0, 0.0])
    c_ax = constellation_multipoles(m_ax.stars_S2)
    @assert m_ax.m_north == 2 && m_ax.m_south == 2 && c_ax.shape === :axial_K0_poles
    @assert abs(c_ax.T2 - 1.0) < 1e-12 && abs(c_ax.T4 - 1.0) < 1e-12
    logline(@sprintf("  Axial K=0 (2^+)        : shape=%-24s | T=(%.4f, %.4f, %.4f, %.4f) | poles=(%d,%d)",
                     string(c_ax.shape), c_ax.T1, c_ax.T2, c_ax.T3, c_ax.T4, m_ax.m_north, m_ax.m_south))

    # 5. Strong triaxial equatorial ring (K = +-2 symmetric)
    m_eq = majorana_stars(2, [1.0, 0.0, 0.0, 0.0, 1.0] ./ sqrt(2.0))
    c_eq = constellation_multipoles(m_eq.stars_S2)
    b_eq = spin2_bec_invariants([1.0, 0.0, 0.0, 0.0, 1.0] ./ sqrt(2.0))
    @assert c_eq.shape === :triaxial_equatorial_ring && abs(c_eq.T2 - 0.25) < 1e-12 && abs(c_eq.T4 - 11.0/16.0) < 1e-12
    @assert abs(b_eq.A00 - 1.0) < 1e-12
    logline(@sprintf("  Triaxial K=+-2 ring    : shape=%-24s | T=(%.4f, %.4f, %.4f, %.4f) | |A00|=%.4f",
                     string(c_eq.shape), c_eq.T1, c_eq.T2, c_eq.T3, c_eq.T4, b_eq.A00))

    # 6. Cyclic Platonic Tetrahedron (T-broken 2_2^+ / Spin-2 BEC cyclic phase):
    #    Check exact root moduli sqrt(2 +- sqrt(3)) ~ (0.5176, 1.9319), NOT sqrt(2)+-1!
    psi_tet = [-1.0, 0.0, sqrt(2.0), 0.0, 1.0] ./ 2.0
    m_tet = majorana_stars(2, psi_tet)
    c_tet = constellation_multipoles(m_tet.stars_S2)
    b_tet = spin2_bec_invariants(psi_tet)
    mods = sort(abs.(m_tet.stars_z))
    r_lo = sqrt(2.0 - sqrt(3.0))
    r_hi = sqrt(2.0 + sqrt(3.0))
    @assert c_tet.shape === :platonic_tetrahedron && c_tet.k_anticoherent == 2
    @assert abs(c_tet.T3 - 5.0 / 9.0) < 1e-12 && abs(c_tet.T4 - 7.0 / 27.0) < 1e-12
    @assert abs(b_tet.A00) < 1e-12
    @assert abs(mods[1] - r_lo) < 1e-12 && abs(mods[4] - r_hi) < 1e-12
    # Verify Cauchy Argument Principle counts 2 stars inside |z|=1.0 and 4 inside |z|=2.5
    @assert count_stars_in_disk(2, psi_tet, 1.0) == 2
    @assert count_stars_in_disk(2, psi_tet, 2.5) == 4
    logline(@sprintf("  Platonic Tetrahedron   : shape=%-24s | T=(%.4f, %.4f, %.4f, %.4f) | |A00|=%.4f | |z|=(%.4f, %.4f)",
                     string(c_tet.shape), c_tet.T1, c_tet.T2, c_tet.T3, c_tet.T4, b_tet.A00, mods[1], mods[4]))

    # 7. Platonic Octahedron (T_d 3^- octupole: K = -3..+3 -> [0, +1, 0, 0, 0, -1, 0]/sqrt(2))
    psi_oct = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2.0)
    m_oct = majorana_stars(3, psi_oct)
    c_oct = constellation_multipoles(m_oct.stars_S2)
    @assert m_oct.m_north == 1 && m_oct.m_south == 1 && c_oct.shape === :platonic_octahedron
    @assert c_oct.k_anticoherent == 3 && abs(c_oct.T4 - 7.0 / 12.0) < 1e-12
    logline(@sprintf("  Platonic Octahedron 3^-: shape=%-24s | T=(%.4f, %.4f, %.4f, %.4f) | k=%d-anticoherent",
                     string(c_oct.shape), c_oct.T1, c_oct.T2, c_oct.T3, c_oct.T4, c_oct.k_anticoherent))

    # 8. Critical triaxial star-collision threshold |c0/c2| = sqrt(2/3) (both c2 weights equal)
    for (tag, ratio) in (("Meridian (<crit -> >sqrt(2/3))", 1.15), ("Equatorial (>crit -> <sqrt(2/3))", 0.55))
        c2w = 1.0
        c0w = ratio * sqrt(2.0 / 3.0)
        psi_t = ComplexF64[c2w, 0.0, c0w, 0.0, c2w]
        psi_t ./= norm(psi_t)
        mt = majorana_stars(2, psi_t)
        ct = constellation_multipoles(mt.stars_S2)
        logline(@sprintf("  Triaxial scan %-32s: eq_frac=%.2f | T2=%.4f | |A00|=%.4f",
                         tag, mt.equatorial_fraction, ct.T2, spin2_bec_invariants(psi_t).A00))
    end

    # -----------------------------------------------------------------------
    # Part 2: Live 64Ge (40Ca core, NN+2n3n) Whitened 3D AMP Stars via GB10 Ozaki-II CRT
    # -----------------------------------------------------------------------
    logline("\n--- Part 2: Live 64Ge (40Ca core, NN+2n3n) Whitened 3D AMP f_K = N^{1/2} g_K ---")
    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    rho_3n = real.(deserialize(joinpath(@__DIR__, "runs", "64Ge", "hfb_ca40_3n_rho.jls")))
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    Jops = build_J_operators(data)
    Pi_op = build_parity_operator(data)
    grid = build_euler_grid(data, Jops; n_alpha=12, n_beta=14, n_gamma=12)

    C_seed = solve_constrained_octupole_slater(
        H, zeros(60, 60), extract_slater_orbitals(rho_3n, 24), 0.0; n_iter=150)
    # Triaxial constrained Slater vacuum on 64Ge
    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    Q20_op = real.(0.5 .* (Qfull.Q_cart[3, 3] .+ Qfull.Q_cart[3, 3]'))
    Q22_op = real.(0.5 .* ((Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2]) .+
                           (Qfull.Q_cart[1, 1] .- Qfull.Q_cart[2, 2])'))
    rho_tri = C_seed * C_seed'
    C_tri = copy(C_seed)
    for _ in 1:80
        F = slater_fock_matrix(H, real.(rho_tri)) .- (0.06 .* Q20_op .+ 0.14 .* Q22_op)
        C_new = eigvecs(Symmetric(F))[:, 1:24]
        rho_new = ComplexF64.(C_new * C_new')
        if norm(rho_new - rho_tri) < 1e-11
            C_tri = ComplexF64.(C_new)
            break
        end
        rho_tri = 0.5 .* rho_tri .+ 0.5 .* rho_new
        C_tri = ComplexF64.(C_new)
    end
    inv_tri = quadrupole_tensor_invariants(real.(C_tri * C_tri'), Qfull)
    logline(@sprintf("  Intrinsic 64Ge triaxial state: Qtot=%.2f, gamma_SO3=%.1f deg", inv_tri.Qtot, inv_tri.gamma_deg))

    ker = compute_amp_gcm_kernels([C_tri], H, Pi_op, grid, [0, 2, 4]; parity=1)
    E0_gs = 0.0
    for J in (0, 2, 4)
        N_J = ker.Nmat[J]
        H_J = ker.Hmat[J]
        s_oz = solve_hill_wheeler_ozaki(N_J, H_J; norm_cut=1e-5, tol=1e-12,
                                        use_gpu=true, use_crt=true, num_moduli=16, min_dim=1)
        @assert s_oz.converged && !isempty(s_oz.evals)
        J == 0 && (E0_gs = s_oz.evals[1])
        N_sqrt = Matrix(sqrt(Hermitian(0.5 .* (N_J .+ N_J'))))
        n_states = min(length(s_oz.evals), J == 2 ? 2 : 1)
        for st in 1:n_states
            g_K = s_oz.vecs[:, st]
            # Exact whitened orthonormal amplitude f_K = W * (N_J * g_K) == N_J^{1/2} * g_K
            f_K_oz = s_oz.W * (N_J * g_K)
            f_K_sq = N_sqrt * g_K
            w_err = norm(f_K_oz - f_K_sq)
            nrm_err = abs(norm(f_K_oz) - 1.0)
            @assert nrm_err < 1e-9
            @assert w_err < 1e-7

            ms = majorana_stars(J, f_K_oz)
            cs = constellation_multipoles(ms.stars_S2)
            Ex = s_oz.evals[st] - E0_gs
            extra = if J == 2
                bec = spin2_bec_invariants(f_K_oz)
                @assert abs(bec.A00 - 1.0) < 1e-3 "Expected static nematic |A00|=1, got $(bec.A00)"
                @sprintf(" | |A00|=%.4f, eq=%.2f", bec.A00, ms.equatorial_fraction)
            else
                ""
            end
            logline(@sprintf("  64Ge J^pi=%d_%d^+ : Ex=%6.3f MeV | shape=%-24s | T=(%.3f,%.3f,%.3f,%.3f) | k=%d | whiten_err=%.2e%s",
                             J, st, Ex, string(cs.shape), cs.T1, cs.T2, cs.T3, cs.T4,
                             cs.k_anticoherent, w_err, extra))
        end
    end

    dt = time() - t0
    logline(@sprintf("\nElapsed: %.2f s", dt))
    logline("ALL_GE64_MAJORANA_CONSTELLATION_CHECKS_PASSED")

    mkpath(dirname(REPORT_PATH))
    open(REPORT_PATH, "w") do io
        for ln in lines
            println(io, ln)
        end
    end
    println("Wrote report -> ", REPORT_PATH)
end

main()
