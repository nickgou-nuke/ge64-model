#!/usr/bin/env julia
#=
Majorana Stars Convention Audit (heyredhat.github.io/10_Introduction_to_Majorana_Stars.html
vs. MajoranaConstellationMultipoles.lean / MajoranaQGTDiagnostics.jl)
& Live Suite #27B 40Ca-Core 64Ge Implicit-Midpoint Cayley TDHF 2+ (2J=4) and 3- (2J=6)
Majorana Star Constellation Tracking + Bloch-Sphere SVG Visualization.
=#

using CUDA
using LinearAlgebra
using Printf
using Random
using SparseArrays
using Statistics

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
using .MajoranaQGTDiagnostics

include(joinpath(@__DIR__, "dirac_walecka_dikin_cayley_tdrhb_gb10.jl"))

const AUDIT_REPORT_PATH = joinpath(@__DIR__, "runs", "ge64_tdhf_majorana_stars_audit_report.txt")
const SVG_PATH = joinpath(@__DIR__, "runs", "ge64_tdhf_majorana_stars_trajectories.svg")

# ---------------------------------------------------------------------------
# Part 1: heyredhat.github.io vs. Lean 4 / MajoranaQGTDiagnostics Audit
# ---------------------------------------------------------------------------

"""
Exact implementation of Matt Weiss (heyredhat) Majorana polynomial convention:
  - QuTiP amplitude vector `a = reverse(fK)` (`a[1]` = `|+J⟩`, `a[2J+1]` = `|-J⟩`)
  - `p_hey(z) = ∑_{m=-J}^J (-1)^{J+m} √(C(2J, J-m)) a_{J+m} z^{J-m}`
  - Stereographic map `ℂ ∪ {∞} → S²`: `z ↦ (2 Re z, 2 Im z, 1 - |z|²) / (1 + |z|²)`, `∞ ↦ (0, 0, -1)`.
"""
function heyredhat_majorana_stars(J::Real, fK::AbstractVector{<:Number}; tol::Float64=1e-12)
    twoJ = Int(round(2 * Float64(J)))
    @assert length(fK) == twoJ + 1
    if twoJ == 0
        return (roots=ComplexF64[], stars_S2=NTuple{3,Float64}[])
    end

    c_norm = ComplexF64.(fK) ./ norm(fK)
    a_qutip = reverse(c_norm) # a_qutip[1] = |+J>, ..., a_qutip[twoJ+1] = |-J>

    # poly_coeff[k+1] is coefficient of z^k for k = J - m ∈ 0:twoJ, where J + m = twoJ - k
    poly_coeff = Vector{ComplexF64}(undef, twoJ + 1)
    for k in 0:twoJ
        j_plus_m = twoJ - k
        sgn = isodd(j_plus_m) ? -1.0 : 1.0
        poly_coeff[k + 1] = sgn * sqrt(Float64(binomial(BigInt(twoJ), BigInt(k)))) * a_qutip[j_plus_m + 1]
    end

    max_c = max(maximum(abs, poly_coeff), eps(Float64))
    n_north = 0
    while n_north < twoJ && abs(poly_coeff[n_north + 1]) <= tol * max_c
        n_north += 1
    end
    n_south = 0
    while (n_north + n_south) < twoJ && abs(poly_coeff[end - n_south]) <= tol * max_c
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
        sub_c = poly_coeff[(n_north + 1):(twoJ + 1 - n_south)]
        C = zeros(ComplexF64, deg_rem, deg_rem)
        for i in 1:(deg_rem - 1)
            C[i + 1, i] = 1.0 + 0.0im
        end
        C[:, end] .= .-(sub_c[1:deg_rem] ./ sub_c[end])
        for z in eigvals(C)
            push!(roots, z)
            push!(stars_S2, stereo_to_bloch(z))
        end
    end
    for _ in 1:n_south
        push!(roots, ComplexF64(Inf, 0.0))
        push!(stars_S2, (0.0, 0.0, -1.0))
    end
    return (; roots, stars_S2)
end

function hausdorff_s2(A::Vector{NTuple{3,Float64}}, B::Vector{NTuple{3,Float64}})
    length(A) == length(B) || return Inf
    isempty(A) && return 0.0
    d1 = maximum(minimum(hypot(a[1]-b[1], a[2]-b[2], a[3]-b[3]) for b in B) for a in A)
    d2 = maximum(minimum(hypot(a[1]-b[1], a[2]-b[2], a[3]-b[3]) for a in A) for b in B)
    return max(d1, d2)
end

antipodal_z(z::ComplexF64) = isinf(z) ? ComplexF64(0.0, 0.0) :
    (abs(z) < 1e-14 ? ComplexF64(Inf, 0.0) : (-1.0 / conj(z)))

function run_heyredhat_convention_audit(logline)
    logline("\n--- Part 1: heyredhat.github.io/10_Introduction_to_Majorana_Stars.html vs. Lean/Julia Audit ---")
    rng = MersenneTwister(42)
    cases = Tuple{String, Float64, Vector{ComplexF64}}[
        ("|1/2, +1/2⟩ (North Pole)", 0.5, ComplexF64[0.0, 1.0]),
        ("|1/2, -1/2⟩ (South Pole)", 0.5, ComplexF64[1.0, 0.0]),
        ("|+x⟩ spin-1/2",           0.5, ComplexF64[1.0, 1.0] ./ sqrt(2)),
        ("|+y⟩ spin-1/2",           0.5, ComplexF64[1.0, 1.0im] ./ sqrt(2)),
        ("spin-1 |1, 0⟩",           1.0, ComplexF64[0.0, 1.0, 0.0]),
        ("spin-3/2 W-state",        1.5, ComplexF64[0.0, 1.0, 0.0, 0.0]),
        ("2+ Axial K=0",            2.0, ComplexF64[0.0, 0.0, 1.0, 0.0, 0.0]),
        ("2+ Equatorial Square",    2.0, ComplexF64[1.0, 0.0, 0.0, 0.0, 1.0] ./ sqrt(2)),
        ("2+ Regular Tetrahedron",  2.0, ComplexF64[-1.0, 0.0, sqrt(2), 0.0, 1.0] ./ 2.0),
        ("3- Octahedron",           3.0, ComplexF64[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0] ./ sqrt(2)),
    ]
    for J in (0.5, 1.0, 1.5, 2.0, 3.0)
        twoJ = Int(round(2 * J))
        v = randn(rng, ComplexF64, twoJ + 1)
        push!(cases, ("Random J=$(J)", J, v ./ norm(v)))
    end

    max_haus = 0.0
    max_ant_zero = 0.0
    max_parity_err = 0.0
    max_eq_refl_err = 0.0

    for (label, J, fK) in cases
        c = fK ./ norm(fK)
        ms_lib = majorana_stars(J, c)
        ms_hey = heyredhat_majorana_stars(J, c)
        hd = hausdorff_s2(ms_lib.stars_S2, ms_hey.stars_S2)
        max_haus = max(max_haus, hd)

        ant_err = 0.0
        for (idx, z) in enumerate(ms_lib.roots)
            z_ant = antipodal_z(z)
            ov = abs(dot(spin_coherent_ket(J, z_ant), c))
            ant_err = max(ant_err, ov)
            max_ant_zero = max(max_ant_zero, ov)

            # Check Lean MajoranaConstellationMultipoles stereographic parity vs equatorial reflection
            if !isinf(z) && abs(z) > 1e-8
                p_orig = stereo_to_bloch(z)
                p_anti = stereo_to_bloch(-1.0 / conj(z))
                p_eqrf = stereo_to_bloch(+1.0 / conj(z))
                max_parity_err = max(max_parity_err,
                    hypot(p_anti[1] + p_orig[1], p_anti[2] + p_orig[2], p_anti[3] + p_orig[3]))
                max_eq_refl_err = max(max_eq_refl_err,
                    hypot(p_eqrf[1] - p_orig[1], p_eqrf[2] - p_orig[2], p_eqrf[3] + p_orig[3]))
            end
        end
        @assert hd < 1e-11 "Convention mismatch on $label: hausdorff=$hd"
        @assert ant_err < 1e-11 "Antipodal zero failure on $label: ov=$ant_err"
    end

    @assert max_haus < 1e-12 "Max Hausdorff error too large: $max_haus"
    @assert max_ant_zero < 1e-12 "Max antipodal <z_ant|psi> too large: $max_ant_zero"
    @assert max_parity_err < 1e-14 "Stereographic 3D parity error: $max_parity_err"
    @assert max_eq_refl_err < 1e-14 "Stereographic equatorial reflection error: $max_eq_refl_err"

    logline(@sprintf("  Audited %d states across J in {1/2, 1, 3/2, 2, 3}:", length(cases)))
    logline(@sprintf("    heyredhat p_hey(z) [|+J>..|-J>] == MajoranaQGTDiagnostics [|-J>..|+J>]: max S^2 Hausdorff = %.2e", max_haus))
    logline(@sprintf("    Antipodal zero law |<z_ant|psi>|:                                        max residual       = %.2e", max_ant_zero))
    logline(@sprintf("    Lean stereoS2 parity (-1/conj z -> -n) & eq. refl (+1/conj z -> -nz):    max err            = %.2e / %.2e", max_parity_err, max_eq_refl_err))
    return (; max_haus, max_ant_zero, max_parity_err, max_eq_refl_err)
end

# ---------------------------------------------------------------------------
# Part 2: Live Suite #27B 64Ge TDHF Trajectory + 2+ & 3- Majorana Tracking
# ---------------------------------------------------------------------------

function write_bloch_svg(path::String, times::Vector{Float64},
                         traj2::Vector{Vector{NTuple{3,Float64}}},
                         traj3::Vector{Vector{NTuple{3,Float64}}})
    # Two side-by-side equirectangular (lambda = atan(y,x) in [-pi,pi], lat = asin(z) in [-pi/2,pi/2])
    # Bloch sphere trajectory maps for 2+ (4 stars) and 3- (6 stars).
    W, H_svg = 1120, 480
    panel_w, panel_h = 460.0, 260.0
    y0 = 115.0
    x_left, x_right = 60.0, 600.0
    palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]

    function map_pt(x0::Float64, n::NTuple{3,Float64})
        lon = atan(n[2], n[1]) # [-pi, pi]
        lat = asin(clamp(n[3], -1.0, 1.0)) # [-pi/2, pi/2]
        px = x0 + ((lon + pi) / (2 * pi)) * panel_w
        py = y0 + (0.5 - lat / pi) * panel_h
        return px, py
    end

    # Track each star continuously by nearest-neighbor matching across steps
    function match_tracks(traj::Vector{Vector{NTuple{3,Float64}}})
        K = length(traj[1])
        tracks = [[traj[1][k]] for k in 1:K]
        for s in 2:length(traj)
            prev = [tracks[k][end] for k in 1:K]
            cur = copy(traj[s])
            used = falses(K)
            assigned = Vector{NTuple{3,Float64}}(undef, K)
            # Greedy minimum distance matching (small K <= 6)
            pairs = Tuple{Float64,Int,Int}[]
            for i in 1:K, j in 1:K
                d = hypot(prev[i][1]-cur[j][1], prev[i][2]-cur[j][2], prev[i][3]-cur[j][3])
                push!(pairs, (d, i, j))
            end
            sort!(pairs, by = t -> t[1])
            done_i = falses(K)
            for (_, i, j) in pairs
                if !done_i[i] && !used[j]
                    assigned[i] = cur[j]
                    done_i[i] = true
                    used[j] = true
                end
            end
            for k in 1:K
                push!(tracks[k], assigned[k])
            end
        end
        return tracks
    end

    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H_svg" viewBox="0 0 $W $H_svg" style="background:#ffffff;font-family:monospace;">""")
    println(io, """  <text x="560" y="34" text-anchor="middle" font-size="18" font-weight="bold" fill="#111827">Live 40Ca-Core 64Ge Implicit-Midpoint Cayley TDHF (500 steps, T=10 MeV^-1)</text>""")
    println(io, """  <text x="560" y="58" text-anchor="middle" font-size="13" fill="#4b5563">Majorana Star Trajectories on the Bloch Sphere S^2 (circle = t=0, filled dot = t=10)</text>""")

    for (title, x0, traj) in (("J = 2+ (2J = 4 Majorana Stars)", x_left, traj2),
                              ("J = 3- (2J = 6 Majorana Stars)", x_right, traj3))
        println(io, """  <rect x="$x0" y="$y0" width="$panel_w" height="$panel_h" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>""")
        # Equator and prime meridian
        yeq = y0 + 0.5 * panel_h
        xpm = x0 + 0.5 * panel_w
        println(io, """  <line x1="$x0" y1="$yeq" x2="$(x0+panel_w)" y2="$yeq" stroke="#cbd5e1" stroke-dasharray="5,4" stroke-width="1"/>""")
        println(io, """  <line x1="$xpm" y1="$y0" x2="$xpm" y2="$(y0+panel_h)" stroke="#cbd5e1" stroke-dasharray="5,4" stroke-width="1"/>""")
        println(io, """  <text x="$xpm" y="$(y0-14)" text-anchor="middle" font-size="14" font-weight="bold" fill="#1e293b">$title</text>""")
        println(io, """  <text x="$x0" y="$(y0+panel_h+18)" font-size="11" fill="#64748b">phi=-pi</text>""")
        println(io, """  <text x="$xpm" y="$(y0+panel_h+18)" text-anchor="middle" font-size="11" fill="#64748b">phi=0</text>""")
        println(io, """  <text x="$(x0+panel_w)" y="$(y0+panel_h+18)" text-anchor="end" font-size="11" fill="#64748b">phi=+pi</text>""")
        println(io, """  <text x="$(x0-8)" y="$(y0+10)" text-anchor="end" font-size="11" fill="#64748b">+N</text>""")
        println(io, """  <text x="$(x0-8)" y="$(yeq+4)" text-anchor="end" font-size="11" fill="#64748b">eq</text>""")
        println(io, """  <text x="$(x0-8)" y="$(y0+panel_h)" text-anchor="end" font-size="11" fill="#64748b">-S</text>""")

        tracks = match_tracks(traj)
        for (k, trk) in enumerate(tracks)
            col = palette[k]
            # Split polyline segments if wrapping across phi = +-pi
            pts = [map_pt(x0, p) for p in trk]
            seg = String[]
            for i in eachindex(pts)
                if i > 1 && abs(pts[i][1] - pts[i-1][1]) > 0.5 * panel_w
                    if length(seg) >= 2
                        println(io, """  <polyline fill="none" stroke="$col" stroke-width="2" points="$(join(seg, " "))"/>""")
                    end
                    empty!(seg)
                end
                push!(seg, @sprintf("%.1f,%.1f", pts[i][1], pts[i][2]))
            end
            if length(seg) >= 2
                println(io, """  <polyline fill="none" stroke="$col" stroke-width="2" points="$(join(seg, " "))"/>""")
            end
            p0, pf = pts[1], pts[end]
            println(io, @sprintf("""  <circle cx="%.1f" cy="%.1f" r="4.5" fill="#ffffff" stroke="%s" stroke-width="2"/>""", p0[1], p0[2], col))
            println(io, @sprintf("""  <circle cx="%.1f" cy="%.1f" r="4.5" fill="%s"/>""", pf[1], pf[2], col))
        end
    end
    println(io, """  <text x="560" y="445" text-anchor="middle" font-size="12" fill="#475569">Generated by ge64_tdhf_majorana_stars_audit_gb10.jl (64Ge 40Ca-core chiEFT 2n3n)</text>""")
    println(io, "</svg>")
    write(path, String(take!(io)))
end

function run_live_64ge_tdhf_majorana(logline)
    logline("\n--- Part 2: Live Suite #27B 40Ca-Core 64Ge TDHF (500 steps) + 2+ (2J=4) & 3- (2J=6) Majorana Stars ---")
    snt_2n3n = joinpath(@__DIR__, "Ge64_Ca40core_chiEFT_2n3n.snt")
    data = load_snt_mscheme(snt_2n3n; A_target=64)
    H = build_sparse_H(data)
    V_fock = build_sparse_fock64(H)
    N = H.N
    A_val = 24

    # Converge HF ground state R0
    C = Matrix{ComplexF64}(eigen(Hermitian(0.5 .* (H.h .+ H.h'))).vectors[:, 1:A_val])
    R = C * C'
    for _ in 1:80
        F = H.h .+ reshape(V_fock * vec(R), N, N)
        F = 0.5 .* (F .+ F')
        C_new = Matrix{ComplexF64}(eigen(Hermitian(F)).vectors[:, 1:A_val])
        R_new = C_new * C_new'
        norm(R_new - R) < 1e-11 && (R = R_new; break)
        R = 0.4 .* R .+ 0.6 .* R_new
    end
    F0 = 0.5 .* ((H.h .+ reshape(V_fock * vec(R), N, N)) .+ (H.h .+ reshape(V_fock * vec(R), N, N))')
    C0 = Matrix{ComplexF64}(eigen(Hermitian(F0)).vectors[:, 1:A_val])
    R = C0 * C0'

    # Spherical multipole tensors Q2 (length 5, mu=-2..+2) & Q3 (length 7, mu=-3..+3)
    Q2 = build_multipole_operators(data, 2, 64; e_p=1.5, e_n=0.5)
    Q3 = build_multipole_operators(data, 3, 64; e_p=1.5, e_n=0.5)
    @assert length(Q2) == 5 && length(Q3) == 7
    @assert norm(Q3[4]) > 1e-6 "Expected nonzero octupole operator Q3 on 40Ca-core pf+0g9/2 space"

    # Triaxial quadrupole + octupole collective kick
    K_raw = 0.015 .* (Q2[3] .+ 0.45 .* (Q2[5] .+ Q2[1])) .+
            0.008 .* (Q3[4] .+ 0.40 .* (Q3[6] .+ Q3[2]))
    K_op = 0.5 .* (K_raw .+ K_raw')
    U_kick = exp(-1.0im .* K_op)
    R = 0.5 .* (U_kick * R * U_kick' .+ (U_kick * R * U_kick')')

    function hf_matrix_and_energy(Rm::Matrix{ComplexF64})
        F = H.h .+ reshape(V_fock * vec(Rm), N, N)
        F = 0.5 .* (F .+ F')
        E = 0.5 * real(tr((H.h .+ F) * Rm))
        return F, E
    end

    dt = 0.02
    n_steps = 500
    IdN = Matrix{ComplexF64}(I, N, N)
    _, E_init = hf_matrix_and_energy(R)

    max_idem_err = 0.0
    max_num_err = 0.0
    max_e_drift = 0.0
    max_ant_tdhf = 0.0

    times = Float64[]
    traj2 = Vector{NTuple{3,Float64}}[]
    traj3 = Vector{NTuple{3,Float64}}[]
    q20_vals = Float64[]
    q30_vals = Float64[]
    v_fs2 = Float64[]
    v_fs3 = Float64[]
    prev_u2 = ComplexF64[]
    prev_u3 = ComplexF64[]
    snapshots = String[]

    for step in 1:n_steps
        t_cur = (step - 1) * dt
        push!(times, t_cur)

        f2 = ComplexF64[tr(Q2[m] * R) for m in 1:5]
        f3 = ComplexF64[tr(Q3[m] * R) for m in 1:7]
        n2 = norm(f2); n3 = norm(f3)
        @assert n2 > 1e-2 "2+ multipole amplitude too small: $n2"
        @assert n3 > 1e-3 "3- multipole amplitude too small: $n3"
        u2 = f2 ./ n2
        u3 = f3 ./ n3

        if !isempty(prev_u2)
            push!(v_fs2, acos(clamp(abs(dot(prev_u2, u2)), 0.0, 1.0)) / dt)
            push!(v_fs3, acos(clamp(abs(dot(prev_u3, u3)), 0.0, 1.0)) / dt)
        end
        prev_u2 = u2
        prev_u3 = u3

        push!(q20_vals, real(f2[3]))
        push!(q30_vals, real(f3[4]))

        ms2 = majorana_stars(2, u2)
        cs2 = constellation_multipoles(ms2.stars_S2)
        ms3 = majorana_stars(3, u3)
        cs3 = constellation_multipoles(ms3.stars_S2)
        push!(traj2, ms2.stars_S2)
        push!(traj3, ms3.stars_S2)

        if step == 1 || step % 25 == 0
            for z in ms2.roots
                max_ant_tdhf = max(max_ant_tdhf, abs(dot(spin_coherent_ket(2, antipodal_z(z)), u2)))
            end
            for z in ms3.roots
                max_ant_tdhf = max(max_ant_tdhf, abs(dot(spin_coherent_ket(3, antipodal_z(z)), u3)))
            end
        end

        if step in (1, 101, 201, 301, 401, 500)
            push!(snapshots, @sprintf("  t=%5.2f | Q20=%7.3f 2+:(%-18s T=(%.3f,%.3f,%.3f,%.3f) dip=%.3f sep=%.3f) | Q30=%6.3f 3-:(%-18s T=(%.3f,%.3f,%.3f,%.3f) dip=%.3f sep=%.3f)",
                                      t_cur, real(f2[3]), string(cs2.shape), cs2.T1, cs2.T2, cs2.T3, cs2.T4, ms2.dipole_norm, ms2.min_star_separation,
                                      real(f3[4]), string(cs3.shape), cs3.T1, cs3.T2, cs3.T3, cs3.T4, ms3.dipole_norm, ms3.min_star_separation))
        end

        if step < n_steps
            R_next = R
            for _ in 1:20
                R_avg = 0.5 .* (R .+ R_next)
                F_mid, _ = hf_matrix_and_energy(R_avg)
                C_full = (IdN .+ (0.5im * dt) .* F_mid) \ (IdN .- (0.5im * dt) .* F_mid)
                R_new = C_full * R * C_full'
                R_new = 0.5 .* (R_new .+ R_new')
                if norm(R_new .- R_next) < 1e-14
                    R_next = R_new
                    break
                end
                R_next = R_new
            end
            R = R_next
            max_idem_err = max(max_idem_err, norm(R * R .- R))
            max_num_err  = max(max_num_err, abs(real(tr(R)) - Float64(A_val)))
            _, E_cur = hf_matrix_and_energy(R)
            max_e_drift = max(max_e_drift, abs(E_cur - E_init) / max(1.0, abs(E_init)))
        end
    end

    @assert max_idem_err < 1e-12 "Idempotency drift: $max_idem_err"
    @assert max_num_err < 1e-12 "Number drift: $max_num_err"
    @assert max_e_drift < 1e-12 "Energy drift: $max_e_drift"
    @assert max_ant_tdhf < 1e-11 "Antipodal star residual along TDHF: $max_ant_tdhf"
    @assert std(q20_vals) > 1e-2 && std(q30_vals) > 1e-3

    logline(@sprintf("  TDHF Invariants (500 steps, dt=0.02): max ||R^2-R||=%.2e | max |Tr(R)-24|=%.2e | rel ΔE=%.2e | max |<z_ant|u>|=%.2e",
                     max_idem_err, max_num_err, max_e_drift, max_ant_tdhf))
    logline(@sprintf("  Multipole amplitudes: std(Q20)=%.3f, std(Q30)=%.3f | Fubini-Study speed mean(v_2+)=%.3f, mean(v_3-)=%.3f MeV",
                     std(q20_vals), std(q30_vals), mean(v_fs2), mean(v_fs3)))
    logline("  Trajectory Snapshots:")
    for ln in snapshots
        logline(ln)
    end

    write_bloch_svg(SVG_PATH, times, traj2, traj3)
    logline("  Saved Bloch sphere trajectory SVG -> " * SVG_PATH)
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
    logline("Ge64 TDHF 2+/3- Majorana Star Trajectory & heyredhat Convention Audit")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    run_heyredhat_convention_audit(logline)
    run_live_64ge_tdhf_majorana(logline)

    logline(@sprintf("\nElapsed = %.2fs", time() - t0))
    logline("ALL_GE64_TDHF_MAJORANA_STARS_AUDIT_PASSED")
    mkpath(dirname(AUDIT_REPORT_PATH))
    write(AUDIT_REPORT_PATH, join(lines, "\n") * "\n")
    println("Saved report to: ", AUDIT_REPORT_PATH)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
