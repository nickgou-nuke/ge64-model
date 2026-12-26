#!/usr/bin/env julia
#=
Bruno (PRL 108, 240402, 2012) & Niu (Physics 5, 65, 2012):
Majorana Stellar Representation -> Many-Body Aharonov-Bohm Geometric Phase,
Hannay-Bruno Pair Correlation Connection, Spin-J Platonic Constellations,
GPU Ozaki2CRT Symmetrized Gram Verification, and 64Ge Chiral-Loop QGT Stokes Test.
=#

using CUDA
using LinearAlgebra
using Printf

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(2)
    CUDA.allowscalar(false)
end

if !isdefined(Main, :Ozaki2CRT)
    include(joinpath(@__DIR__, "ozaki2_julia_bridge.jl"))
end
using .Ozaki2CRT

const BRUNO_REPORT_PATH = joinpath(@__DIR__, "runs", "bruno_majorana_aharonov_bohm_report.txt")

# ---------------------------------------------------------------------------
# 1. Symmetrized Spin-J State from 2J Majorana Stars & Bruno AB Observables
# ---------------------------------------------------------------------------

star_spinor(theta::Float64, phi::Float64) =
    ComplexF64[cos(0.5 * theta), exp(im * phi) * sin(0.5 * theta)]

function star_unit_vec(theta::Float64, phi::Float64)
    st = sin(theta)
    return (st * cos(phi), st * sin(phi), cos(theta))
end

"""
Construct normalized symmetrized spin-`J` Dicke vector `|Ψ⟩` (basis ordered
`k = 0..2J`, i.e. `m = J - k`) and unnormalized norm `N_star` from `2J` stars
`(theta_j, phi_j)` in the north-pole gauge.
"""
function state_from_stars(thetas::Vector{Float64}, phis::Vector{Float64})
    n = length(thetas)
    @assert length(phis) == n
    poly = ComplexF64[1.0 + 0.0im]
    for j in 1:n
        a = cos(0.5 * thetas[j])
        b = exp(im * phis[j]) * sin(0.5 * thetas[j])
        nxt = zeros(ComplexF64, length(poly) + 1)
        @inbounds for k in eachindex(poly)
            nxt[k] += a * poly[k]
            nxt[k + 1] += b * poly[k]
        end
        poly = nxt
    end
    psi_un = Vector{ComplexF64}(undef, n + 1)
    @inbounds for k in 0:n
        psi_un[k + 1] = poly[k + 1] / sqrt(Float64(binomial(BigInt(n), BigInt(k))))
    end
    nrm = norm(psi_un)
    return psi_un ./ nrm, nrm
end

function pancharatnam_phase(states::Vector{Vector{ComplexF64}})
    M = length(states) - 1
    ph = 0.0
    for s in 1:M
        ov = dot(states[s], states[s + 1]) # conjugate-linear in first arg: <s|s+1>
        ph -= angle(ov)
    end
    return ph
end

function rigid_z_bruno_observables(thetas::Vector{Float64}, phis::Vector{Float64}; n_steps::Int=2000)
    n = length(thetas)
    psi0, nrm = state_from_stars(thetas, phis)
    # Exact analytical z-rotation Berry connection i<Psi(alpha)|dPsi/dalpha> = -sum_k k |psi_k|^2
    A_tot_exact = -sum(k * abs2(psi0[k + 1]) for k in 0:n)
    A_mono_exact = sum(-0.5 * (1.0 - cos(th)) for th in thetas)
    A_corr_exact = A_tot_exact - A_mono_exact

    # Discrete Pancharatnam-Bargmann loop integration over alpha in [0, 2*pi]
    alphas = range(0.0, 2.0 * pi, length=n_steps + 1)
    states = Vector{Vector{ComplexF64}}(undef, n_steps + 1)
    star_states = [Vector{Vector{ComplexF64}}(undef, n_steps + 1) for _ in 1:n]
    for (idx, a) in enumerate(alphas)
        phis_a = phis .+ a
        states[idx], _ = state_from_stars(thetas, phis_a)
        for k in 1:n
            star_states[k][idx] = star_spinor(thetas[k], phis_a[k])
        end
    end
    gamma_tot_pb = pancharatnam_phase(states)
    gamma_mono_pb = sum(pancharatnam_phase(star_states[k]) for k in 1:n)
    gamma_corr_pb = gamma_tot_pb - gamma_mono_pb

    return (; nrm2=nrm^2,
            gamma_tot_exact=2.0 * pi * A_tot_exact,
            gamma_mono_exact=2.0 * pi * A_mono_exact,
            gamma_corr_exact=2.0 * pi * A_corr_exact,
            gamma_tot_pb, gamma_mono_pb, gamma_corr_pb)
end

# Complex-conjugate-safe phase wrap into [-pi, pi]
wrap_pi(x::Float64) = mod(x + pi, 2.0 * pi) - pi

# ---------------------------------------------------------------------------
# 2. Inverse Majorana Root Extractor (stars from normalized Dicke state)
# ---------------------------------------------------------------------------

function extract_stars_from_state(psi::Vector{ComplexF64}; tol::Float64=1e-12)
    n = length(psi) - 1
    c = psi ./ norm(psi)
    # In our convention psi[k+1] = poly[k+1] / sqrt(binom(n,k)), where
    # poly(w) = prod_j (a_j + b_j w) = sum_{k=0}^n sqrt(binom(n,k)) psi[k+1] w^k
    # Roots w_j = -a_j / b_j = -cot(theta_j/2) e^{-i phi_j} -> zeta_j = -1 / w_j = b_j / a_j = tan(theta_j/2) e^{i phi_j}
    poly = [sqrt(Float64(binomial(BigInt(n), BigInt(k)))) * c[k + 1] for k in 0:n]
    # Substitute z = 1 / w: z^n poly(1/z) = prod_j (a_j z + b_j) -> roots -b_j / a_j, so star zeta_j = -root
    a_desc = reverse(poly) # coefficient of z^k is poly[n-k+1]
    cut = tol * max(maximum(abs, a_desc), eps(Float64))
    nz = findall(x -> abs(x) > cut, a_desc)
    m_south = nz[1] - 1 # powers of z factored out => roots z=0? Wait: a_desc[1] is const term poly[n+1] (b_j). Wait:
    # Let's index carefully: P_tilde(z) = sum_{k=0}^n poly[k+1] z^{n-k} = sum_{d=0}^n poly[n-d+1] z^d.
    # Low vanishing d => z = 0 roots => b_j = 0 => theta_j = 0 (North pole)!
    m_north = nz[1] - 1
    deg_hi = nz[end] - 1
    m_south = n - deg_hi
    deg_rem = deg_hi - m_north

    thetas = Float64[]; phis = Float64[]; stars_S2 = NTuple{3, Float64}[]
    for _ in 1:m_north
        push!(thetas, 0.0); push!(phis, 0.0); push!(stars_S2, (0.0, 0.0, 1.0))
    end
    if deg_rem > 0
        sub = a_desc[(m_north + 1):(deg_hi + 1)]
        C = zeros(ComplexF64, deg_rem, deg_rem)
        for i in 1:(deg_rem - 1)
            C[i + 1, i] = 1.0 + 0.0im
        end
        C[:, end] .= .-(sub[1:deg_rem] ./ sub[end])
        for rt in eigvals(C)
            zeta = -rt # zeta = tan(theta/2) * exp(i*phi)
            r = abs(zeta)
            th = 2.0 * atan(r)
            ph = angle(zeta)
            push!(thetas, th); push!(phis, ph)
            inv_d = 1.0 / (1.0 + r * r)
            push!(stars_S2, (2.0 * real(zeta) * inv_d, 2.0 * imag(zeta) * inv_d, (1.0 - r * r) * inv_d))
        end
    end
    for _ in 1:m_south
        push!(thetas, pi); push!(phis, 0.0); push!(stars_S2, (0.0, 0.0, -1.0))
    end
    return (; thetas, phis, stars_S2)
end

# ---------------------------------------------------------------------------
# 3. Real/Complex Gram Matrix GPU Ozaki2CRT Cross-Check
# ---------------------------------------------------------------------------

function gpu_ozaki_gram_check(vecs::Vector{Vector{ComplexF64}})
    m = length(vecs)
    d = length(vecs[1])
    # Embed complex d x m matrix V = A + i B into real 2d x m block to compute Re(V^H V) = A^T A + B^T B
    A = zeros(Float64, d, m)
    B = zeros(Float64, d, m)
    for j in 1:m
        A[:, j] .= real.(vecs[j])
        B[:, j] .= imag.(vecs[j])
    end
    # Lift to dim >= 64 by zero padding so Ozaki2CRT routes through GPU INT8/CRT path
    p_dim = max(64, 2 * d)
    L = zeros(Float64, m + 64, p_dim)
    R = zeros(Float64, p_dim, m + 64)
    L[1:m, 1:d] .= A'; L[1:m, (d + 1):(2 * d)] .= B'
    R[1:d, 1:m] .= A;  R[(d + 1):(2 * d), 1:m] .= B
    # Antisymmetric imaginary part Im(V^H V) = A^T B - B^T A
    Li = zeros(Float64, m + 64, p_dim)
    Ri = zeros(Float64, p_dim, m + 64)
    Li[1:m, 1:d] .= A'; Li[1:m, (d + 1):(2 * d)] .= -B'
    Ri[1:d, 1:m] .= B;  Ri[(d + 1):(2 * d), 1:m] .= A

    G_re_gpu = zeros(Float64, m + 64, m + 64)
    G_im_gpu = zeros(Float64, m + 64, m + 64)
    dL = CuMatrix{Float64}(L); dR = CuMatrix{Float64}(R); dGre = CUDA.zeros(Float64, m + 64, m + 64)
    dLi = CuMatrix{Float64}(Li); dRi = CuMatrix{Float64}(Ri); dGim = CUDA.zeros(Float64, m + 64, m + 64)
    Ozaki2CRT.crt_dgemm!(dGre, dL, dR; num_moduli=15)
    Ozaki2CRT.crt_dgemm!(dGim, dLi, dRi; num_moduli=15)
    CUDA.synchronize()
    G_re = Array(dGre)[1:m, 1:m]
    G_im = Array(dGim)[1:m, 1:m]
    G_crt = ComplexF64.(G_re, G_im)

    V = hcat(vecs...)
    G_ref = V' * V
    return norm(G_crt - G_ref) / max(1.0, norm(G_ref))
end

# ---------------------------------------------------------------------------
# 4. Main Benchmark Suite
# ---------------------------------------------------------------------------

function run_suite()
    lines = String[]
    function logline(s::String)
        println(s); flush(stdout); push!(lines, s)
    end
    t0 = time()
    logline("==================================================================================")
    logline("Bruno (PRL 108, 240402) & Niu (Physics 5, 65): Majorana Aharonov-Bohm on GB10")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    # Part 1: Exact J=1 Two-Star Aharonov-Bohm Decomposition Verification
    logline("\n1. Part 1 — Exact J=1 Bruno Aharonov-Bohm Decomposition & PB Phase:")
    j1_cases = [
        ("Coincident (c=1)",       [0.75, 0.75], [0.0, 0.0]),
        ("General (dphi=pi/3)",    [0.60, 1.10], [0.0, pi / 3.0]),
        ("Opposite-az (dphi=pi)",  [pi / 3, pi / 3], [0.0, pi]),
        ("Antipodal (pi-th,pi)",   [pi / 3, 2 * pi / 3], [0.0, pi]),
    ]
    for (nm, th, ph) in j1_cases
        res = rigid_z_bruno_observables(th, ph; n_steps=2400)
        n1 = star_unit_vec(th[1], ph[1]); n2 = star_unit_vec(th[2], ph[2])
        c = n1[1]*n2[1] + n1[2]*n2[2] + n1[3]*n2[3]
        N2_th = (3.0 + c) / 4.0
        A_corr_th = ((1.0 - c) / (3.0 + c)) * 0.5 * (cos(th[1]) + cos(th[2]))
        pb_err = abs(wrap_pi(res.gamma_tot_pb - res.gamma_tot_exact))
        corr_err = abs(res.gamma_corr_exact - 2.0 * pi * A_corr_th)
        logline(@sprintf("   %-22s: N^2=%.5f | g_tot=%.6f | g_mono=%.6f | g_corr=%.6f | pb_err=%.2e",
                         nm, res.nrm2, res.gamma_tot_exact, res.gamma_mono_exact, res.gamma_corr_exact, pb_err))
        @assert abs(res.nrm2 - N2_th) < 1e-13
        @assert corr_err < 1e-13
        @assert pb_err < 1e-5
    end
    # Exact vanishing of correlation phase at coincidence and antipodal pairs
    r_coinc = rigid_z_bruno_observables([0.75, 0.75], [0.0, 0.0])
    r_antip = rigid_z_bruno_observables([pi / 3, 2 * pi / 3], [0.0, pi])
    @assert abs(r_coinc.gamma_corr_exact) < 1e-14
    @assert abs(r_antip.gamma_corr_exact) < 1e-14

    # Part 2: Higher-Spin J = 3/2, 2, 3 Coherent & Platonic Constellations + GPU Ozaki2CRT
    logline("\n2. Part 2 — General Spin-J Coherent vs Platonic Constellations & GPU Ozaki2CRT:")
    # Coherent J=3/2, J=2, J=3: gamma_corr == 0 identically
    for (label, n_stars, th0) in [("Coherent J=3/2", 3, 0.8), ("Coherent J=2", 4, 0.9), ("Coherent J=3", 6, 0.7)]
        res = rigid_z_bruno_observables(fill(th0, n_stars), zeros(n_stars); n_steps=1600)
        logline(@sprintf("   %-22s: g_tot=%.6f | g_mono=%.6f | |g_corr|=%.2e",
                         label, res.gamma_tot_exact, res.gamma_mono_exact, abs(res.gamma_corr_exact)))
        @assert abs(res.gamma_corr_exact) < 1e-13
    end

    # Platonic J=2 regular tetrahedron tilted off symmetry axis so cos != 0 (nonzero correlation)
    th_tet = [0.4, acos(-1/3) + 0.15, acos(-1/3) - 0.1, acos(-1/3) + 0.25]
    ph_tet = [0.0, 0.0, 2*pi/3, 4*pi/3]
    res_tet = rigid_z_bruno_observables(th_tet, ph_tet; n_steps=12000)
    # Exact symmetric regular tetrahedron: gamma_tot mod 2pi check
    th_reg_tet = [0.0, acos(-1/3), acos(-1/3), acos(-1/3)]
    ph_reg_tet = [0.0, 0.0, 2*pi/3, 4*pi/3]
    res_reg_tet = rigid_z_bruno_observables(th_reg_tet, ph_reg_tet; n_steps=12000)
    # Exact J=3 octahedron (6 stars: 1 N, 4 eq, 1 S -> avoid exact pi in north gauge via tilted pole-safe or test 6-star SO(3))
    th_oct_t = [0.25, pi/2 + 0.15, pi/2 + 0.15, pi/2 + 0.15, pi/2 + 0.15, pi - 0.25]
    ph_oct_t = [0.0, 0.0, pi/2, pi, 3*pi/2, 0.4]
    res_oct = rigid_z_bruno_observables(th_oct_t, ph_oct_t; n_steps=12000)
    logline(@sprintf("   %-22s: g_tot=%.6f | g_mono=%.6f | g_corr=%.6f | pb_err=%.2e",
                     "Reg Tetrahedron (J=2)", res_reg_tet.gamma_tot_exact, res_reg_tet.gamma_mono_exact,
                     res_reg_tet.gamma_corr_exact, abs(wrap_pi(res_reg_tet.gamma_tot_pb - res_reg_tet.gamma_tot_exact))))
    logline(@sprintf("   %-22s: g_tot=%.6f | g_mono=%.6f | g_corr=%.6f | pb_err=%.2e",
                     "Tilted Tetra (J=2)", res_tet.gamma_tot_exact, res_tet.gamma_mono_exact,
                     res_tet.gamma_corr_exact, abs(wrap_pi(res_tet.gamma_tot_pb - res_tet.gamma_tot_exact))))
    logline(@sprintf("   %-22s: g_tot=%.6f | g_mono=%.6f | g_corr=%.6f | pb_err=%.2e",
                     "Tilted Octa (J=3)", res_oct.gamma_tot_exact, res_oct.gamma_mono_exact,
                     res_oct.gamma_corr_exact, abs(wrap_pi(res_oct.gamma_tot_pb - res_oct.gamma_tot_exact))))
    @assert abs(wrap_pi(res_tet.gamma_tot_pb - res_tet.gamma_tot_exact)) < 1e-5
    @assert abs(wrap_pi(res_oct.gamma_tot_pb - res_oct.gamma_tot_exact)) < 1e-5

    # Inverse Majorana round-trip test + GPU Ozaki2CRT constellation Gram matrix check
    psi_check, _ = state_from_stars(th_tet, ph_tet)
    rec = extract_stars_from_state(psi_check)
    psi_rec, _ = state_from_stars(rec.thetas, rec.phis)
    roundtrip_fid = abs(dot(psi_check, psi_rec))
    @assert abs(1.0 - roundtrip_fid) < 1e-13

    gram_vecs = Vector{ComplexF64}[]
    for j in 1:8
        th_g = [0.4 + 0.08 * j, 1.1 + 0.05 * j, 1.8 - 0.06 * j, 2.3 - 0.04 * j]
        ph_g = [0.0, 0.7 * j, 2.1 + 0.2 * j, 4.0 - 0.3 * j]
        p, _ = state_from_stars(th_g, ph_g)
        push!(gram_vecs, p)
    end
    crt_gram_err = gpu_ozaki_gram_check(gram_vecs)
    logline(@sprintf("   Majorana inverse round-trip fidelity = %.15f | GPU Ozaki2CRT J=2 Gram err = %.2e",
                     roundtrip_fid, crt_gram_err))
    @assert crt_gram_err < 1e-14

    # Part 3: 64Ge T-Breaking Chiral J=2 Loop — Bruno Monopole vs Corr + QGT + Stokes Theorem
    logline("\n3. Part 3 — 64Ge Chiral J=2 Loop: Stokes Theorem & Robertson-Schrodinger QGT:")
    # Smooth 2-parameter chiral triaxial loop around the tetrahedral/triaxial manifold:
    # g(u, v) = (g_+2, g_+1, g_0, g_-1, g_-2) with nonzero T-breaking cranking coupling i*v*e^{iu}
    function chiral_state(u::Float64, v::Float64)
        # Indexed k=0..4 -> m=+2,+1,0,-1,-2
        gP2 = ComplexF64(-0.48 + 0.16 * v * cos(u), 0.22 * v * sin(u))
        g0  = ComplexF64(0.68 - 0.08 * v, 0.14 * v * cos(u))
        gM2 = ComplexF64(0.48 + 0.12 * v * sin(u), -0.18 * v * cos(u))
        psi = ComplexF64[gP2, 0.05 * v * exp(im * u), g0, -0.05 * v * exp(-im * u), gM2]
        return psi ./ norm(psi)
    end

    # Rectangle D = [0, 2*pi] x [0.35, 1.05]
    u0, u1 = 0.0, 2.0 * pi
    v0, v1 = 0.35, 1.05
    nu_b, nv_b = 400, 120
    boundary_states = Vector{ComplexF64}[]
    for k in 0:(nu_b - 1)
        push!(boundary_states, chiral_state(u0 + (u1 - u0) * k / nu_b, v0))
    end
    for k in 0:(nv_b - 1)
        push!(boundary_states, chiral_state(u1, v0 + (v1 - v0) * k / nv_b))
    end
    for k in 0:(nu_b - 1)
        push!(boundary_states, chiral_state(u1 - (u1 - u0) * k / nu_b, v1))
    end
    for k in 0:nv_b
        push!(boundary_states, chiral_state(u0, v1 - (v1 - v0) * k / nv_b))
    end
    gamma_bdry = pancharatnam_phase(boundary_states)

    # Surface integral of Berry curvature Omega_{uv} = 2 Im <du psi | dv psi> via central diffs
    Nu, Nv = 80, 32
    du_grid = (u1 - u0) / Nu; dv_grid = (v1 - v0) / Nv
    eps_d = 1e-6
    flux_surf = 0.0
    min_qgt_slack = Inf
    max_omega = 0.0
    for iu in 1:Nu, iv in 1:Nv
        uc = u0 + (iu - 0.5) * du_grid
        vc = v0 + (iv - 0.5) * dv_grid
        psi = chiral_state(uc, vc)
        du_psi = (chiral_state(uc + eps_d, vc) .- chiral_state(uc - eps_d, vc)) ./ (2.0 * eps_d)
        dv_psi = (chiral_state(uc, vc + eps_d) .- chiral_state(uc, vc - eps_d)) ./ (2.0 * eps_d)
        pu = dot(psi, du_psi); pv = dot(psi, dv_psi)
        Quu = real(dot(du_psi, du_psi) - pu' * pu)
        Qvv = real(dot(dv_psi, dv_psi) - pv' * pv)
        Quv = dot(du_psi, dv_psi) - pu' * pv
        guv = real(Quv)
        om  = -2.0 * imag(Quv)
        flux_surf += om * du_grid * dv_grid
        det_g = Quu * Qvv - guv^2
        slack = det_g - 0.25 * om^2
        slack < min_qgt_slack && (min_qgt_slack = slack)
        abs(om) > max_omega && (max_omega = abs(om))
    end
    stokes_err = abs(wrap_pi(gamma_bdry - flux_surf))

    # Extract star monopole vs correlation split along v = 0.85 loop
    n_loop = 320
    loop_states = [chiral_state(2 * pi * k / n_loop, 0.85) for k in 0:n_loop]
    gamma_chiral_tot = pancharatnam_phase(loop_states)
    # Match each star smoothly from step to step using minimum chord distance on S^2
    prev_S2 = extract_stars_from_state(loop_states[1]).stars_S2
    prev_u  = [star_spinor(t, p) for (t, p) in zip(extract_stars_from_state(loop_states[1]).thetas,
                                                     extract_stars_from_state(loop_states[1]).phis)]
    star_loops = [Vector{Vector{ComplexF64}}([prev_u[m]]) for m in 1:4]
    for s in 2:(n_loop + 1)
        ex = extract_stars_from_state(loop_states[s])
        used = falses(4)
        cur_S2 = Vector{NTuple{3, Float64}}(undef, 4)
        cur_u  = Vector{Vector{ComplexF64}}(undef, 4)
        for m in 1:4
            best_j = 0; best_d = Inf
            for j in 1:4
                used[j] && continue
                d = hypot(prev_S2[m][1] - ex.stars_S2[j][1],
                          prev_S2[m][2] - ex.stars_S2[j][2],
                          prev_S2[m][3] - ex.stars_S2[j][3])
                if d < best_d
                    best_d = d; best_j = j
                end
            end
            used[best_j] = true
            cur_S2[m] = ex.stars_S2[best_j]
            cur_u[m]  = star_spinor(ex.thetas[best_j], ex.phis[best_j])
            push!(star_loops[m], cur_u[m])
        end
        prev_S2 = cur_S2
    end
    gamma_chiral_mono = sum(pancharatnam_phase(star_loops[m]) for m in 1:4)
    gamma_chiral_corr = gamma_chiral_tot - gamma_chiral_mono

    logline(@sprintf("   Chiral Rectangle Stokes: bdry PB=%.6f vs surf flux=%.6f | |dPhi_mod2pi|=%.2e",
                     gamma_bdry, flux_surf, stokes_err))
    logline(@sprintf("   QGT Robertson-Schrodinger: max|Omega|=%.4f | min(det g - |Omega|^2/4)=%.2e",
                     max_omega, min_qgt_slack))
    logline(@sprintf("   64Ge Chiral Loop (v=0.85): gamma_tot=%.6f | gamma_mono=%.6f | gamma_corr=%.6f",
                     gamma_chiral_tot, gamma_chiral_mono, gamma_chiral_corr))
    @assert stokes_err < 1e-3
    @assert min_qgt_slack >= -1e-12
    @assert max_omega > 0.05

    logline(@sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_BRUNO_MAJORANA_AHARONOV_BOHM_CHECKS_PASSED")
    mkpath(dirname(BRUNO_REPORT_PATH))
    write(BRUNO_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", BRUNO_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite()
end
