# SPDX-License-Identifier: Apache-2.0
#=
MajoranaCelestialHolography.jl

Production Julia module corresponding to the Lean 4 formalizations:
  - PuncturedCelestialDeRhamMonodromy.lean (Archetype A & B)
  - TwoSheetDeWittPeirceProjectiveBridge.lean (Archetype C)
  - MajoranaCelestialHolographyBridge.lean (Nuclear Spin-I / RHB / Krein synthesis)
  - MajoranaSpinCoherentVietaBridge.lean, RelativisticNambuPeirceKreinRHB.lean,
    FiveGradedSplit55TripotentAndSuperPoincare.lean

Connects cleanly to MajoranaQGTDiagnostics.jl without modifying it.
=#

if !@isdefined(MajoranaQGTDiagnostics)
    if isdefined(Main, :MajoranaQGTDiagnostics)
        const MajoranaQGTDiagnostics = Main.MajoranaQGTDiagnostics
    else
        include(joinpath(@__DIR__, "MajoranaQGTDiagnostics.jl"))
    end
end

module MajoranaCelestialHolography

using LinearAlgebra
using Printf

import ..MajoranaQGTDiagnostics

export lean_ket_to_dicke,
       dicke_to_lean_ket,
       elementary_symmetric_polys,
       vieta_ket,
       vieta_dicke_ket,
       spin_coherent_unnorm,
       filter_infinite_stars,
       majorana_poly_coeffs,
       effective_poly_coeffs,
       majorana_poly_lean,
       majorana_star_poly_eval,
       poly_eval_and_deriv,
       inv_stereo,
       log_deriv_poly,
       log_deriv_majorana,
       log_deriv_majorana_lean,
       log_deriv_stars,
       wirtinger_derivatives,
       wirtinger_dbar,
       cluster_roots,
       circle_contour_integral,
       contour_winding_period,
       residue_at_infinity,
       cp1_residue_sum,
       unwrap_log_monodromy,
       two_sheet_monodromy_sign,
       pauli_matrices,
       pauli_bloch_operator,
       bloch_peirce_projectors,
       bloch_peirce_projectors_homogeneous,
       bloch_peirce_qgt,
       chiral_peirce_decompose,
       tripotent_frame,
       nambu_dirac_peirce_system,
       pairing_block,
       rhb_block4,
       doubled_real,
       krein_majorana_pack,
       krein_majorana_unpack,
       krein_operators,
       run_celestial_holography_diagnostics

# ==============================================================================
# 1. Exact k = 2J - d Majorana/Vieta Dictionary & Punctured Celestial Sphere
# ==============================================================================

"""
    lean_ket_to_dicke(psi::AbstractVector{<:Number}) -> Vector{ComplexF64}

Converts a spin-`J` state `psi` indexed by Lean's `k = 0..2J` (`majoranaPoly`
coefficient on `z^{2J-k}`) into `MajoranaQGTDiagnostics`'s Dicke ordering
`K = -J : +J` (`d = 0..2J`, `cK[d+1]` on `z^d`), via `k = 2J - d`.
"""
function lean_ket_to_dicke(psi::AbstractVector{<:Number})::Vector{ComplexF64}
    return reverse(ComplexF64.(psi))
end

"""
    dicke_to_lean_ket(cK::AbstractVector{<:Number}) -> Vector{ComplexF64}

Converts a Dicke vector `cK` ordered `K = -J : +J` (`d = 0..2J`) into Lean's
`Fin (2J + 1)` Majorana ordering `k = 2J - d`.
"""
function dicke_to_lean_ket(cK::AbstractVector{<:Number})::Vector{ComplexF64}
    return reverse(ComplexF64.(cK))
end

"""
    filter_infinite_stars(roots::AbstractVector{<:Number})

Filters `isinf` stars at the South Pole `z = ∞` from finite roots `z ∈ ℂ`.
Returns `(; finite_roots, n_fin, n_inf)`.
"""
function filter_infinite_stars(roots::AbstractVector{<:Number})
    finite_roots = ComplexF64[]
    n_inf = 0
    for r in roots
        rc = ComplexF64(r)
        if isinf(rc)
            n_inf += 1
        else
            !isnan(rc) || throw(ArgumentError("NaN root encountered in filter_infinite_stars"))
            push!(finite_roots, rc)
        end
    end
    return (; finite_roots, n_fin=length(finite_roots), n_inf)
end

"""
    filter_infinite_stars(J::Real, roots::AbstractVector{<:Number})

Filters `isinf` stars for spin `J` (`2J` total stars on `ℂP¹`), verifying
`n_fin + n_inf == 2J` (or treating missing stars as South Pole stars if
`length(roots) < 2J`, while validating `length(roots) <= 2J`).
"""
function filter_infinite_stars(J::Real, roots::AbstractVector{<:Number})
    twoJ = Int(round(2 * Float64(J)))
    abs(2 * Float64(J) - twoJ) < 1e-12 || throw(ArgumentError("J=$J must be integer or half-integer"))
    res = filter_infinite_stars(roots)
    n_total = res.n_fin + res.n_inf
    n_total <= twoJ || throw(ArgumentError("Got $n_total stars > 2J=$twoJ"))
    n_inf_full = twoJ - res.n_fin
    return (; finite_roots=res.finite_roots, n_fin=res.n_fin, n_inf=n_inf_full)
end

"""
    elementary_symmetric_polys(roots::AbstractVector{<:Number}) -> Vector{ComplexF64}

Computes the elementary symmetric polynomials `[e_0, e_1, ..., e_n]` in O(n²)
time matching Lean `MajoranaSpinCoherentVietaBridge.elemSym n k r` (`e_0 = 1`).
"""
function elementary_symmetric_polys(roots::AbstractVector{<:Number})::Vector{ComplexF64}
    n = length(roots)
    e = zeros(ComplexF64, n + 1)
    e[1] = 1.0 + 0.0im
    for r in roots
        rc = ComplexF64(r)
        for k in n:-1:1
            e[k + 1] += rc * e[k]
        end
    end
    return e
end

"""
    vieta_ket(roots::AbstractVector{<:Number}; normalize::Bool=false) -> Vector{ComplexF64}

General degree-`n` Lean-ordered Vieta ket:
`psi[k + 1] = elemSym(n, k, r) / sqrt(binomial(n, k))` (`k = 0..n`),
satisfying `majorana_poly_lean(vieta_ket(r), z) == prod(z .- r)`.
Any `isinf` roots are filtered out (reducing the effective finite degree `n_fin`).
"""
function vieta_ket(roots::AbstractVector{<:Number}; normalize::Bool=false)::Vector{ComplexF64}
    fres = filter_infinite_stars(roots)
    r_fin = fres.finite_roots
    n = length(r_fin)
    e = elementary_symmetric_polys(r_fin)
    psi = Vector{ComplexF64}(undef, n + 1)
    for k in 0:n
        w = sqrt(Float64(binomial(BigInt(n), BigInt(k))))
        psi[k + 1] = e[k + 1] / w
    end
    if normalize
        nrm = norm(psi)
        nrm > 0.0 && (psi ./= nrm)
    end
    return psi
end

"""
    vieta_dicke_ket(J::Real, roots::AbstractVector{<:Number}; n_south::Int=0, normalize::Bool=true) -> Vector{ComplexF64}

Reconstructs the spin-`J` Dicke ket (`K = -J : +J`) from finite roots and
South Pole `∞` stars (`n_fin + n_inf == 2J`), matching `MajoranaQGTDiagnostics.stars_to_ket`
and Lean `vietaKet` under `k = 2J - d` when `n_south == 0`.
"""
function vieta_dicke_ket(
    J::Real,
    roots::AbstractVector{<:Number};
    n_south::Int=0,
    normalize::Bool=true,
)::Vector{ComplexF64}
    twoJ = Int(round(2 * Float64(J)))
    abs(2 * Float64(J) - twoJ) < 1e-12 || throw(ArgumentError("J=$J must be integer or half-integer"))
    fres = filter_infinite_stars(roots)
    r_fin = fres.finite_roots
    south_count = fres.n_inf + n_south
    length(r_fin) + south_count == twoJ ||
        throw(ArgumentError("Expected 2J=$twoJ total stars, got $(length(r_fin)) finite + $south_count at Inf"))

    deg = length(r_fin)
    e = elementary_symmetric_polys(r_fin)
    cK = zeros(ComplexF64, twoJ + 1)
    for d in 0:deg
        k_fin = deg - d
        coeff_d = (isodd(k_fin) ? -1.0 : 1.0) * e[k_fin + 1]
        sgn_full = isodd(twoJ - d) ? -1.0 : 1.0
        w = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
        cK[d + 1] = coeff_d / (sgn_full * w)
    end
    if normalize
        nrm = norm(cK)
        nrm > 0.0 && (cK ./= nrm)
    end
    return cK
end

"""
    spin_coherent_unnorm(n::Int, alpha::Number) -> Vector{ComplexF64}

Unnormalized Lean-ordered spin-coherent ket `spinCoherentUnnorm n α`:
`psi[k + 1] = sqrt(binomial(n, k)) * α^k` (`k = 0..n`),
satisfying `majorana_poly_lean(spin_coherent_unnorm(n, α), z) == (z - α)^n`.
"""
function spin_coherent_unnorm(n::Int, alpha::Number)::Vector{ComplexF64}
    n >= 0 || throw(ArgumentError("Degree n=$n must be nonnegative"))
    ac = ComplexF64(alpha)
    psi = Vector{ComplexF64}(undef, n + 1)
    for k in 0:n
        w = sqrt(Float64(binomial(BigInt(n), BigInt(k))))
        psi[k + 1] = w * ac^k
    end
    return psi
end

"""
    majorana_poly_coeffs(J::Real, cK::AbstractVector{<:Number}; normalize::Bool=false) -> Vector{ComplexF64}

Returns ascending-power polynomial coefficients `[a_0, a_1, ..., a_{2J}]` such that
`P(z) = ∑_{d=0}^{2J} a_d z^d = majorana_poly_eval(J, cK, z)`,
matching `a_d = (-1)^{2J - d} sqrt(binomial(2J, d)) * cK[d + 1]`.
"""
function majorana_poly_coeffs(
    J::Real,
    cK::AbstractVector{<:Number};
    normalize::Bool=false,
)::Vector{ComplexF64}
    twoJ = Int(round(2 * Float64(J)))
    abs(2 * Float64(J) - twoJ) < 1e-12 || throw(ArgumentError("J=$J must be integer or half-integer"))
    length(cK) == twoJ + 1 || throw(ArgumentError("Expected $(twoJ + 1) amplitudes, got $(length(cK))"))

    c = ComplexF64.(cK)
    if normalize
        nrm = norm(c)
        nrm > 0.0 || throw(ArgumentError("Cannot normalize zero ket"))
        c ./= nrm
    end
    a = Vector{ComplexF64}(undef, twoJ + 1)
    for d in 0:twoJ
        sgn = isodd(twoJ - d) ? -1.0 : 1.0
        w = sqrt(Float64(binomial(BigInt(twoJ), BigInt(d))))
        a[d + 1] = sgn * w * c[d + 1]
    end
    return a
end

"""
    effective_poly_coeffs(coeffs::AbstractVector{<:Number}; zero_tol::Float64=0.0) -> Vector{ComplexF64}

Deflates trailing zero (or near-zero when `zero_tol > 0`) leading coefficients
(`|a_d| <= zero_tol * max |a|`) corresponding to Majorana stars at `z = ∞`,
returning `[a_0, ..., a_{n_fin}]`. Defaults to `zero_tol = 0.0` so high-modulus
finite roots (`|z| >= 10^4`, where `|a_n| / |a_0| ~ R^{-n}`) are never falsely
deflated as `Inf` stars.
"""
function effective_poly_coeffs(
    coeffs::AbstractVector{<:Number};
    zero_tol::Float64=0.0,
)::Vector{ComplexF64}
    c = ComplexF64.(coeffs)
    isempty(c) && return ComplexF64[]
    max_a = maximum(abs, c)
    max_a == 0.0 && return ComplexF64[0.0 + 0.0im]
    cutoff = zero_tol * max_a
    hi = length(c)
    while hi > 1 && abs(c[hi]) <= cutoff
        hi -= 1
    end
    return c[1:hi]
end

"""
    poly_eval_and_deriv(coeffs::AbstractVector{<:Number}, z::Number) -> Tuple{ComplexF64, ComplexF64}

Exact Horner evaluation of `(P(z), P'(z))` for ascending polynomial coefficients
`coeffs = [a_0, ..., a_n]`.
"""
function poly_eval_and_deriv(
    coeffs::AbstractVector{<:Number},
    z::Number,
)::Tuple{ComplexF64,ComplexF64}
    n = length(coeffs) - 1
    n < 0 && return (0.0 + 0.0im, 0.0 + 0.0im)
    zc = ComplexF64(z)
    p = ComplexF64(coeffs[end])
    dp = 0.0 + 0.0im
    @inbounds for d in n:-1:1
        dp = dp * zc + p
        p = p * zc + ComplexF64(coeffs[d])
    end
    return (p, dp)
end

"""
    majorana_poly_lean(psi::AbstractVector{<:Number}, z::Number) -> ComplexF64

Evaluates Lean's `MajoranaSpinCoherentVietaBridge.majoranaPoly n ψ z`:
`∑_{k=0}^n (-1)^k sqrt(binomial(n, k)) * psi[k + 1] * z^{n - k}`.
"""
function majorana_poly_lean(psi::AbstractVector{<:Number}, z::Number)::ComplexF64
    n = length(psi) - 1
    n >= 0 || throw(ArgumentError("psi must be nonempty"))
    twoJ_half = 0.5 * n
    cK = lean_ket_to_dicke(psi)
    coeffs = majorana_poly_coeffs(twoJ_half, cK; normalize=false)
    p, _ = poly_eval_and_deriv(coeffs, z)
    return p
end

"""
    majorana_star_poly_eval(roots::AbstractVector{<:Number}, z::Number; lead::Number=1.0) -> ComplexF64

Evaluates `lead * ∏_{m=1}^{n_fin} (z - z_m)`, automatically filtering `isinf` roots.
Matches Lean `PuncturedCelestialDeRhamMonodromy.majoranaStarPoly`.
"""
function majorana_star_poly_eval(
    roots::AbstractVector{<:Number},
    z::Number;
    lead::Number=1.0,
)::ComplexF64
    zc = ComplexF64(z)
    val = ComplexF64(lead)
    for r in roots
        rc = ComplexF64(r)
        isinf(rc) && continue
        val *= (zc - rc)
    end
    return val
end

"""
    inv_stereo(x::Real, y::Real, z::Real) -> ComplexF64

Inverse stereographic map `S² \\ {(0, 0, -1)} → ℂ`, matching Lean `invStereo`
and `MajoranaQGTDiagnostics.bloch_to_stereo`.
"""
function inv_stereo(x::Real, y::Real, z::Real)::ComplexF64
    return MajoranaQGTDiagnostics.bloch_to_stereo((x, y, z))
end

# ==============================================================================
# 2. Logarithmic 1-Form d log P(z), Projective Invariance & Wirtinger ∂/∂z̄
# ==============================================================================

"""
    log_deriv_poly(coeffs::AbstractVector{<:Number}, z::Number) -> ComplexF64

Coefficient-based logarithmic derivative `P'(z) / P(z)` computed via Horner's
method without companion-matrix root extraction, avoiding `O(ε^{1/m})` splitting
noise at coalesced non-polar Majorana star clusters.
"""
function log_deriv_poly(coeffs::AbstractVector{<:Number}, z::Number)::ComplexF64
    p, dp = poly_eval_and_deriv(coeffs, z)
    abs(p) > 0.0 || throw(DomainError(z, "Pole of d log P at root P(z) == 0"))
    return dp / p
end

"""
    log_deriv_majorana(J::Real, cK::AbstractVector{<:Number}, z::Number) -> ComplexF64

Coefficient-based logarithmic derivative `ω_P(z) = P'(z) / P(z)` for Dicke
amplitudes `cK` (`K = -J : +J`). Strictly invariant under `cK ↦ λ * cK` (`λ ∈ ℂ×`).
"""
function log_deriv_majorana(J::Real, cK::AbstractVector{<:Number}, z::Number)::ComplexF64
    coeffs = majorana_poly_coeffs(J, cK; normalize=false)
    return log_deriv_poly(coeffs, z)
end

"""
    log_deriv_majorana_lean(psi::AbstractVector{<:Number}, z::Number) -> ComplexF64

Coefficient-based logarithmic derivative `ω_P(z) = P'(z) / P(z)` for Lean-ordered
amplitudes `psi` (`k = 0..2J`).
"""
function log_deriv_majorana_lean(psi::AbstractVector{<:Number}, z::Number)::ComplexF64
    n = length(psi) - 1
    n >= 0 || throw(ArgumentError("psi must be nonempty"))
    return log_deriv_majorana(0.5 * n, lean_ket_to_dicke(psi), z)
end

"""
    log_deriv_stars(roots::AbstractVector{<:Number}, z::Number) -> ComplexF64

Factored logarithmic derivative `∑_{m=1}^{n_fin} 1 / (z - z_m)` with `isinf`
filtering of South Pole stars.
"""
function log_deriv_stars(roots::AbstractVector{<:Number}, z::Number)::ComplexF64
    zc = ComplexF64(z)
    acc = 0.0 + 0.0im
    for r in roots
        rc = ComplexF64(r)
        isinf(rc) && continue
        diff = zc - rc
        abs(diff) > 0.0 || throw(DomainError(z, "Pole of log_deriv_stars at star $rc"))
        acc += 1.0 / diff
    end
    return acc
end

"""
    wirtinger_derivatives(f, z::Number; h::Union{Nothing,Real}=nothing)

Computes the Wirtinger derivatives
  ∂_z f(z)   = (1/2) (∂_x f - i ∂_y f),
  ∂_{z̄} f(z) = (1/2) (∂_x f + i ∂_y f)
using an 8th-order central finite-difference stencil in `(x, y)` (error `O(h⁸)`),
returning `(; dz, dbar, dbar_norm)`. For holomorphic forms `ω_P`, `dbar ≈ 0` (`< 1e-12`).
"""
function wirtinger_derivatives(f, z::Number; h::Union{Nothing,Real}=nothing)
    zc = ComplexF64(z)
    step = h === nothing ? 5e-3 * max(1.0, abs(zc)) : Float64(h)
    step > 0.0 || throw(ArgumentError("Step h=$step must be positive"))

    # 8th-order central difference weights:
    # (672(f(h)-f(-h)) - 168(f(2h)-f(-2h)) + 32(f(3h)-f(-3h)) - 3(f(4h)-f(-4h))) / (840 h)
    inv840h = 1.0 / (840.0 * step)
    df_dx = (
        672.0 * (ComplexF64(f(zc + step)) - ComplexF64(f(zc - step))) -
        168.0 * (ComplexF64(f(zc + 2.0 * step)) - ComplexF64(f(zc - 2.0 * step))) +
         32.0 * (ComplexF64(f(zc + 3.0 * step)) - ComplexF64(f(zc - 3.0 * step))) -
          3.0 * (ComplexF64(f(zc + 4.0 * step)) - ComplexF64(f(zc - 4.0 * step)))
    ) * inv840h

    ih = 1.0im * step
    df_dy = (
        672.0 * (ComplexF64(f(zc + ih)) - ComplexF64(f(zc - ih))) -
        168.0 * (ComplexF64(f(zc + 2.0 * ih)) - ComplexF64(f(zc - 2.0 * ih))) +
         32.0 * (ComplexF64(f(zc + 3.0 * ih)) - ComplexF64(f(zc - 3.0 * ih))) -
          3.0 * (ComplexF64(f(zc + 4.0 * ih)) - ComplexF64(f(zc - 4.0 * ih)))
    ) * inv840h

    dz = 0.5 * (df_dx - 1.0im * df_dy)
    dbar = 0.5 * (df_dx + 1.0im * df_dy)
    return (; dz, dbar, dbar_norm=abs(dbar))
end

"""
    wirtinger_dbar(f, z::Number; h=nothing) -> ComplexF64

Returns `∂_{z̄} f(z) = (1/2) (∂_x f + i ∂_y f)`.
"""
function wirtinger_dbar(f, z::Number; h::Union{Nothing,Real}=nothing)::ComplexF64
    return wirtinger_derivatives(f, z; h=h).dbar
end

# ==============================================================================
# 3. Root Clustering, Adaptive Circle Quadrature, Res_∞ & Monodromy
# ==============================================================================

function _initial_root_groups(roots::AbstractVector{<:Number}, cluster_tol::Float64)
    cluster_tol >= 0.0 || throw(ArgumentError("cluster_tol must be nonnegative"))
    fres = filter_infinite_stars(roots)
    fin = fres.finite_roots
    n_fin = fres.n_fin
    n_inf = fres.n_inf

    if n_fin == 0
        return (; groups=Vector{ComplexF64}[], n_fin=0, n_inf)
    end

    visited = falses(n_fin)
    raw_groups = Vector{Vector{ComplexF64}}()
    for i in 1:n_fin
        visited[i] && continue
        visited[i] = true
        queue = Int[i]
        group = ComplexF64[fin[i]]
        qhead = 1
        while qhead <= length(queue)
            u = queue[qhead]
            qhead += 1
            zu = fin[u]
            for v in 1:n_fin
                visited[v] && continue
                if abs(zu - fin[v]) <= cluster_tol
                    visited[v] = true
                    push!(queue, v)
                    push!(group, fin[v])
                end
            end
        end
        push!(raw_groups, group)
    end
    return (; groups=raw_groups, n_fin, n_inf)
end

"""
    cluster_roots(roots::AbstractVector{<:Number}; cluster_tol::Float64=1e-2, single_cluster_radius::Float64=1.0)

Filters `isinf` roots (`n_inf`) and groups finite roots (`n_fin`) into coalesced
clusters via single-linkage grouping at threshold `cluster_tol`.
Sets the contour-separation guard radius on each cluster:
  - When `≥ 2` clusters: `r_m = 0.5 * min_{k ≠ m} |z_m - z_k|`
  - When `1` cluster: `r_1 = max(single_cluster_radius, 2.0 * spread_1 + 0.5)`

Returns `(; clusters, centers, multiplicities, radii, n_fin, n_inf)`.
"""
function cluster_roots(
    roots::AbstractVector{<:Number};
    cluster_tol::Float64=1e-2,
    single_cluster_radius::Float64=1.0,
)
    init = _initial_root_groups(roots, cluster_tol)
    if init.n_fin == 0
        return (
            clusters=NamedTuple[],
            centers=ComplexF64[],
            multiplicities=Int[],
            radii=Float64[],
            n_fin=0,
            n_inf=init.n_inf,
        )
    end
    clusters = _build_cluster_records(init.groups; single_cluster_radius=Float64(single_cluster_radius), enforce_guard=true)
    centers = ComplexF64[c.center for c in clusters]
    multiplicities = Int[c.multiplicity for c in clusters]
    radii = Float64[c.radius for c in clusters]
    return (; clusters, centers, multiplicities, radii, n_fin=init.n_fin, n_inf=init.n_inf)
end

"""
    circle_contour_integral(f, c::Number, R::Real; tol::Float64=1e-13, min_n::Int=64, max_n::Int=8192) -> ComplexF64

Adaptive periodic trapezoidal quadrature for the positively oriented circle integral
`∮_{C(c, R)} f(z) dz = ∫_0^{2π} f(c + R e^{iθ}) * i R e^{iθ} dθ`.
Doubles the quadrature grid recursively (reusing prior evaluations) until successive
estimates agree within `tol`.
"""
function circle_contour_integral(
    f,
    c::Number,
    R::Real;
    tol::Float64=1e-13,
    min_n::Int=64,
    max_n::Int=8192,
)::ComplexF64
    Rf = Float64(R)
    Rf > 0.0 || throw(ArgumentError("Contour radius R=$Rf must be positive"))
    min_n >= 8 || throw(ArgumentError("min_n=$min_n must be >= 8"))
    cc = ComplexF64(c)

    # Initial uniform N = min_n grid
    n = min_n
    dth = 2.0 * pi / n
    sum_g = 0.0 + 0.0im
    for k in 0:(n - 1)
        th = k * dth
        dz_dth = 1.0im * Rf * exp(1.0im * th)
        z = cc + Rf * exp(1.0im * th)
        sum_g += ComplexF64(f(z)) * dz_dth
    end
    I_prev = dth * sum_g

    while n < max_n
        n_next = 2 * n
        dth_next = 2.0 * pi / n_next
        sum_odd = 0.0 + 0.0im
        for k in 1:2:(n_next - 1)
            th = k * dth_next
            dz_dth = 1.0im * Rf * exp(1.0im * th)
            z = cc + Rf * exp(1.0im * th)
            sum_odd += ComplexF64(f(z)) * dz_dth
        end
        sum_g += sum_odd
        I_next = dth_next * sum_g
        if abs(I_next - I_prev) <= tol * max(1.0, abs(I_next))
            return I_next
        end
        I_prev = I_next
        n = n_next
    end
    return I_prev
end

"""
    contour_winding_period(f::Function, c::Number, R::Real; tol=1e-13, min_n=64, max_n=8192) -> ComplexF64

Computes the de Rham period `(1 / (2πi)) ∮_{C(c, R)} f(z) dz`.
"""
function contour_winding_period(
    f::Function,
    c::Number,
    R::Real;
    tol::Float64=1e-13,
    min_n::Int=64,
    max_n::Int=8192,
)::ComplexF64
    return circle_contour_integral(f, c, R; tol=tol, min_n=min_n, max_n=max_n) / (2.0im * pi)
end

"""
    contour_winding_period(coeffs::AbstractVector{<:Number}, c::Number, R::Real; tol=1e-13, min_n=64, max_n=8192) -> ComplexF64

Computes `(1 / (2πi)) ∮_{C(c, R)} (P'(z) / P(z)) dz` from polynomial coefficients
`coeffs = [a_0, ..., a_n]`, exact even at coalesced non-polar star clusters.
"""
function contour_winding_period(
    coeffs::AbstractVector{<:Number},
    c::Number,
    R::Real;
    tol::Float64=1e-13,
    min_n::Int=64,
    max_n::Int=8192,
)::ComplexF64
    c_vec = ComplexF64.(coeffs)
    return contour_winding_period(z -> log_deriv_poly(c_vec, z), c, R; tol=tol, min_n=min_n, max_n=max_n)
end

"""
    contour_winding_period(J::Real, cK::AbstractVector{<:Number}, c::Number, R::Real; tol=1e-13, min_n=64, max_n=8192) -> ComplexF64

Computes `(1 / (2πi)) ∮_{C(c, R)} ω_P(z) dz` directly from `(J, cK)` via
coefficient-based `log_deriv_majorana`.
"""
function contour_winding_period(
    J::Real,
    cK::AbstractVector{<:Number},
    c::Number,
    R::Real;
    tol::Float64=1e-13,
    min_n::Int=64,
    max_n::Int=8192,
)::ComplexF64
    coeffs = majorana_poly_coeffs(J, cK; normalize=false)
    return contour_winding_period(coeffs, c, R; tol=tol, min_n=min_n, max_n=max_n)
end

function _build_cluster_records(
    raw_groups::Vector{Vector{ComplexF64}};
    single_cluster_radius::Float64=1.0,
    enforce_guard::Bool=true,
)
    isempty(raw_groups) && return NamedTuple[]
    centers_unsorted = [sum(g) / length(g) for g in raw_groups]
    perm = sortperm(eachindex(raw_groups); by=idx -> (real(centers_unsorted[idx]), imag(centers_unsorted[idx])))
    groups = raw_groups[perm]
    centers = centers_unsorted[perm]
    M = length(groups)
    multiplicities = [length(g) for g in groups]
    spreads = [maximum(abs(z - centers[m]) for z in groups[m]) for m in 1:M]

    radii = Vector{Float64}(undef, M)
    if M == 1
        radii[1] = max(Float64(single_cluster_radius), 2.0 * spreads[1] + 0.5)
    else
        for m in 1:M
            min_dist = Inf
            for k in 1:M
                k == m && continue
                min_dist = min(min_dist, abs(centers[m] - centers[k]))
            end
            r_m = 0.5 * min_dist
            if enforce_guard && !(r_m > spreads[m])
                throw(ArgumentError(
                    "Cluster $m spread=$(spreads[m]) exceeds contour guard r_m=$r_m; adjust cluster_tol",
                ))
            end
            radii[m] = r_m
        end
    end

    return [
        (; center=centers[m], members=groups[m], multiplicity=multiplicities[m],
           spread=spreads[m], radius=radii[m])
        for m in 1:M
    ]
end

function _fujiwara_root_bound(eff::Vector{ComplexF64})::Float64
    n_fin = length(eff) - 1
    n_fin <= 0 && return 1.0
    a_lead = abs(eff[end])
    a_lead > 0.0 || return 1.0
    max_term = maximum((abs(eff[n_fin + 1 - k]) / a_lead)^(1.0 / k) for k in 1:n_fin)
    return max(1.0, 2.0 * max_term)
end

"""
    residue_at_infinity(coeffs::AbstractVector{<:Number}; zero_tol=0.0, tol=1e-13, min_n=64, max_n=8192) -> ComplexF64

Computes `Res_∞(ω_P)` on `ℂP¹` via adaptive quadrature in the `w = 1/z` chart around
`w = 0`:
  `ω_P(1/w) d(1/w) = (-n_fin / w + Q'(w) / Q(w)) dw`,
where `Q(w) = w^{n_fin} P_eff(1/w)`. Uses Fujiwara's exact root bound to choose a
pole-free contour radius `ρ` without overflow/underflow. Equals `-n_fin` identically.
"""
function residue_at_infinity(
    coeffs::AbstractVector{<:Number};
    zero_tol::Float64=0.0,
    tol::Float64=1e-13,
    min_n::Int=64,
    max_n::Int=8192,
)::ComplexF64
    eff = effective_poly_coeffs(coeffs; zero_tol=zero_tol)
    n_fin = length(eff) - 1
    n_fin <= 0 && return 0.0 + 0.0im

    R_bound = _fujiwara_root_bound(eff)
    rho = 0.5 / R_bound
    Q_coeffs = reverse(eff)
    integrand(w) = -n_fin / w + log_deriv_poly(Q_coeffs, w)
    return contour_winding_period(integrand, 0.0 + 0.0im, rho; tol=tol, min_n=min_n, max_n=max_n)
end

function residue_at_infinity(
    J::Real,
    cK::AbstractVector{<:Number};
    zero_tol::Float64=0.0,
    tol::Float64=1e-13,
    min_n::Int=64,
    max_n::Int=8192,
)::ComplexF64
    coeffs = majorana_poly_coeffs(J, cK; normalize=false)
    return residue_at_infinity(coeffs; zero_tol=zero_tol, tol=tol, min_n=min_n, max_n=max_n)
end

"""
    cp1_residue_sum(coeffs, roots; cluster_tol=1e-2, zero_tol=0.0, tol=1e-13)

Computes the finite cluster residues (via `cluster_roots` contour-separation guard,
iteratively merging closest fragments whenever companion-matrix `eigvals` splitting
causes a guard circle to miss an integer multiplicity `>= 1`), `residue_at_infinity`,
and their total `ℂP¹` residue sum `∑_m Res_{C_m}(ω_P) + Res_∞(ω_P) == 0`.
"""
function cp1_residue_sum(
    coeffs::AbstractVector{<:Number},
    roots::AbstractVector{<:Number};
    cluster_tol::Float64=1e-2,
    zero_tol::Float64=0.0,
    tol::Float64=1e-13,
    period_tol::Float64=1e-11,
)
    eff = effective_poly_coeffs(coeffs; zero_tol=zero_tol)
    n_fin_eff = max(0, length(eff) - 1)
    init = _initial_root_groups(roots, cluster_tol)
    groups = init.groups

    clusters = NamedTuple[]
    finite_residues = ComplexF64[]

    if n_fin_eff > 0 && !isempty(groups)
        while true
            M = length(groups)
            recs = _build_cluster_records(groups; single_cluster_radius=1.0, enforce_guard=false)
            if M == 1
                # Ensure single cluster encloses all finite roots cleanly even at large root modulus
                R_req = max(recs[1].radius, 2.0 * _fujiwara_root_bound(eff) + abs(recs[1].center))
                if abs(R_req - recs[1].radius) > 0.0
                    c1 = recs[1]
                    recs = [(; center=c1.center, members=c1.members, multiplicity=c1.multiplicity,
                               spread=c1.spread, radius=R_req)]
                end
            end

            periods = Vector{ComplexF64}(undef, M)
            all_valid = true
            for m in 1:M
                c = recs[m]
                if M >= 2 && !(c.radius > c.spread)
                    all_valid = false
                    break
                end
                nu_m = try
                    contour_winding_period(eff, c.center, c.radius; tol=tol)
                catch err
                    if err isa DomainError
                        all_valid = false
                        break
                    end
                    rethrow(err)
                end
                nu_int = round(Int, real(nu_m))
                if abs(imag(nu_m)) > period_tol || abs(real(nu_m) - nu_int) > period_tol || nu_int < 1 || nu_int != c.multiplicity
                    all_valid = false
                    break
                end
                periods[m] = nu_m
            end

            if all_valid || M <= 1
                clusters = recs
                finite_residues = all_valid ? periods : ComplexF64[
                    contour_winding_period(eff, c.center, c.radius; tol=tol)
                    for c in recs
                ]
                break
            end

            # Merge the closest pair of clusters and re-evaluate guard circles
            best_a, best_b = 1, 2
            best_dist = Inf
            for a in 1:(M - 1), b in (a + 1):M
                d = abs(recs[a].center - recs[b].center)
                if d < best_dist
                    best_dist = d
                    best_a, best_b = a, b
                end
            end
            merged = vcat(recs[best_a].members, recs[best_b].members)
            next_groups = Vector{ComplexF64}[]
            for m in 1:M
                (m == best_a || m == best_b) && continue
                push!(next_groups, recs[m].members)
            end
            push!(next_groups, merged)
            groups = next_groups
        end
    end

    res_inf = residue_at_infinity(eff; zero_tol=0.0, tol=tol)
    total_sum = sum(finite_residues; init=0.0 + 0.0im) + res_inf
    return (; clusters, finite_residues, residue_inf=res_inf, total_sum,
              n_fin=init.n_fin, n_inf=init.n_inf)
end

"""
    cp1_residue_sum(J::Real, cK::AbstractVector{<:Number}; cluster_tol=1e-2, zero_tol=0.0, tol=1e-13, period_tol=1e-11)

Convenience overload computing `majorana_stars(J, cK; tol=zero_tol)` and evaluating
`cp1_residue_sum` using coefficient-based `ω_P` quadrature.
"""
function cp1_residue_sum(
    J::Real,
    cK::AbstractVector{<:Number};
    cluster_tol::Float64=1e-2,
    zero_tol::Float64=0.0,
    tol::Float64=1e-13,
    period_tol::Float64=1e-11,
)
    coeffs = majorana_poly_coeffs(J, cK; normalize=false)
    mres = MajoranaQGTDiagnostics.majorana_stars(J, cK; tol=zero_tol)
    return cp1_residue_sum(coeffs, mres.roots; cluster_tol=cluster_tol, zero_tol=zero_tol, tol=tol, period_tol=period_tol)
end

"""
    two_sheet_monodromy_sign(nu::Integer) -> Int

Exact `ℤ₂` sheet monodromy sign `(-1)^ν ∈ {+1, -1}` for the double cover `w² = P(z)`:
`-1` (sheet swap) for odd multiplicity `ν`, `+1` (trivial monodromy) for even `ν`.
"""
function two_sheet_monodromy_sign(nu::Integer)::Int
    return isodd(nu) ? -1 : 1
end

"""
    two_sheet_monodromy_sign(nu::Real) -> Int

Rounds `nu` to the nearest integer after asserting integrality within `1e-6`,
returning `(-1)^round(Int, nu) ∈ {+1, -1}`.
"""
function two_sheet_monodromy_sign(nu::Real)::Int
    nu_int = round(Int, Float64(nu))
    abs(Float64(nu) - nu_int) < 1e-6 || throw(ArgumentError("Winding number $nu is not close to an integer"))
    return two_sheet_monodromy_sign(nu_int)
end

"""
    unwrap_log_monodromy(P_fn::Function, c::Number, R::Real; n_steps::Int=256, max_steps::Int=1048576, dlog_fn=nothing)

Constructs a continuous logarithm lift `W(θ)` (`exp(W(θ)) = P(c + R e^{iθ})`) along
the circle `C(c, R)` by adaptive phase unwrapping until BOTH:
  (a) `dθ * max |d/dθ log P(z(θ))| < 0.25` and `max_step_phase <= 0.25 * π`, AND
  (b) successive grid doubling (`n` vs `2n`) agrees within `|ΔW_{2n} - ΔW_n| < 1e-9`
      with identical `integer_winding`.

Returns `(; delta_W, winding, integer_winding, z2_sign, z2_complex, max_step_phase, max_exp_residual, n_steps)`.
"""
function unwrap_log_monodromy(
    P_fn::Function,
    c::Number,
    R::Real;
    n_steps::Int=256,
    max_steps::Int=1048576,
    dlog_fn::Union{Nothing,Function}=nothing,
)
    Rf = Float64(R)
    Rf > 0.0 || throw(ArgumentError("Radius R=$Rf must be positive"))
    cc = ComplexF64(c)

    function eval_pass(n::Int)
        dth = 2.0 * pi / n
        z0 = cc + Rf
        P_prev = ComplexF64(P_fn(z0))
        abs(P_prev) > 0.0 || throw(DomainError(z0, "P vanishes on contour"))
        W = log(P_prev)
        W0 = W
        comp = 0.0 + 0.0im
        max_step_phase = 0.0
        max_abs_dtheta = 0.0
        max_exp_residual = abs(exp(W) - P_prev) / max(floatmin(Float64), abs(P_prev))

        for j in 0:(n - 1)
            th_cur = j * dth
            if dlog_fn !== nothing
                z_cur = (j == 0) ? z0 : (cc + Rf * exp(1.0im * th_cur))
                ld = ComplexF64(dlog_fn(z_cur))
                max_abs_dtheta = max(max_abs_dtheta, Rf * abs(ld))
            else
                z_cur = (j == 0) ? z0 : (cc + Rf * exp(1.0im * th_cur))
                h_fd = min(1e-6 * Rf, 1e-4)
                dP_est = (ComplexF64(P_fn(z_cur + h_fd)) - ComplexF64(P_fn(z_cur - h_fd))) / (2.0 * h_fd)
                P_here = (j == 0) ? P_prev : ComplexF64(P_fn(z_cur))
                max_abs_dtheta = max(max_abs_dtheta, Rf * abs(dP_est / P_here))
            end

            th_next = (j + 1 == n) ? 0.0 : ((j + 1) * dth)
            z_next = cc + Rf * exp(1.0im * th_next)
            P_cur = ComplexF64(P_fn(z_next))
            abs(P_cur) > 0.0 || throw(DomainError(z_next, "P vanishes on contour"))
            dW = log(P_cur / P_prev)
            max_step_phase = max(max_step_phase, abs(imag(dW)))

            # Kahan summation for long adaptive grids
            y = dW - comp
            t = W + y
            comp = (t - W) - y
            W = t

            res = abs(exp(W) - P_cur) / max(floatmin(Float64), abs(P_cur))
            max_exp_residual = max(max_exp_residual, res)
            P_prev = P_cur
        end
        delta_W = W - W0
        winding = imag(delta_W) / (2.0 * pi)
        integer_winding = round(Int, winding)
        return (; delta_W, winding, integer_winding, max_step_phase,
                  max_dth_step=dth * max_abs_dtheta, max_exp_residual)
    end

    n = max(16, n_steps)
    prev = eval_pass(n)
    local cur
    while true
        if n >= max_steps
            cur = prev
            break
        end
        n *= 2
        cur = eval_pass(n)
        step_ok = cur.max_step_phase <= 0.25 * pi && cur.max_dth_step < 0.25
        grid_ok = abs(cur.delta_W - prev.delta_W) < 1e-9 && cur.integer_winding == prev.integer_winding
        if step_ok && grid_ok
            break
        end
        prev = cur
    end

    if !(cur.max_step_phase <= 0.25 * pi && cur.max_dth_step < 0.25)
        throw(DomainError(cc, "Contour C($cc, $Rf) passes too close to a pole (max_dth_step=$(cur.max_dth_step))"))
    end

    z2_complex = exp(0.5 * cur.delta_W)
    z2_sign = two_sheet_monodromy_sign(cur.integer_winding)
    return (; delta_W=cur.delta_W, winding=cur.winding, integer_winding=cur.integer_winding,
              z2_sign, z2_complex, max_step_phase=cur.max_step_phase,
              max_exp_residual=cur.max_exp_residual, n_steps=n)
end

function unwrap_log_monodromy(
    coeffs::AbstractVector{<:Number},
    c::Number,
    R::Real;
    n_steps::Int=256,
    max_steps::Int=1048576,
)
    c_vec = ComplexF64.(coeffs)
    max_c = maximum(abs, c_vec)
    c_scaled = max_c > 0.0 ? (c_vec ./ max_c) : c_vec
    return unwrap_log_monodromy(
        z -> poly_eval_and_deriv(c_scaled, z)[1], c, R;
        n_steps=n_steps, max_steps=max_steps,
        dlog_fn=z -> log_deriv_poly(c_scaled, z),
    )
end

function unwrap_log_monodromy(
    J::Real,
    cK::AbstractVector{<:Number},
    c::Number,
    R::Real;
    n_steps::Int=256,
    max_steps::Int=1048576,
)
    coeffs = majorana_poly_coeffs(J, cK; normalize=false)
    return unwrap_log_monodromy(coeffs, c, R; n_steps=n_steps, max_steps=max_steps)
end

# ==============================================================================
# 4. Two-Sheet DeWitt–Peirce Projectors, Bloch–Pauli Grading, QGT,
#    Nambu–Dirac (++, -+, +-, --), and Doubled-Real Krein Sheet Swap
# ==============================================================================

"""
    pauli_matrices()

Returns the standard `2 × 2` complex Pauli matrices `(; sx, sy, sz, I2)`.
"""
function pauli_matrices()
    sx = ComplexF64[0.0 1.0; 1.0 0.0]
    sy = ComplexF64[0.0 -1.0im; 1.0im 0.0]
    sz = ComplexF64[1.0 0.0; 0.0 -1.0]
    I2 = ComplexF64[1.0 0.0; 0.0 1.0]
    return (; sx, sy, sz, I2)
end

"""
    pauli_bloch_operator(n::NTuple{3,Real}) -> Matrix{ComplexF64}

Returns `n_x σ_x + n_y σ_y + n_z σ_z`.
"""
function pauli_bloch_operator(n::NTuple{3,Real})::Matrix{ComplexF64}
    pm = pauli_matrices()
    return Float64(n[1]) .* pm.sx .+ Float64(n[2]) .* pm.sy .+ Float64(n[3]) .* pm.sz
end

"""
    bloch_peirce_projectors(z::Number)

Returns the two-sheet DeWitt–Peirce rank-1 spinor projectors over `ℂP¹`:
  `P_+(z) = 1 / (1 + |z|²) * [1  z̄; z  |z|²]`,
  `P_-(z) = I₂ - P_+(z) = 1 / (1 + |z|²) * [|z|²  -z̄; -z  1]`,
  `G(z)   = P_+(z) - P_-(z) = n(z) · σ`
with `z = ∞` mapped to South Pole `P_+ = diag(0, 1)`, `P_- = diag(1, 0)`.
"""
function bloch_peirce_projectors(z::Number)
    zc = ComplexF64(z)
    if isinf(zc)
        P_plus = ComplexF64[0.0 0.0; 0.0 1.0]
        P_minus = ComplexF64[1.0 0.0; 0.0 0.0]
        return (; P_plus, P_minus, G=P_plus .- P_minus)
    end
    r2 = abs2(zc)
    inv_d = 1.0 / (1.0 + r2)
    P_plus = inv_d .* ComplexF64[1.0 conj(zc); zc r2]
    P_minus = inv_d .* ComplexF64[r2 -conj(zc); -zc 1.0]
    return (; P_plus, P_minus, G=P_plus .- P_minus)
end

"""
    bloch_peirce_projectors_homogeneous(z1::Number, z2::Number)

Homogeneous `ℂP¹` representative `[z₁ : z₂]` projector:
  `P_+([z₁ : z₂]) = 1 / (|z₁|² + |z₂|²) * [|z₂|²  z₂ z̄₁; z̄₂ z₁  |z₁|²]`,
invariant under `[z₁ : z₂] ↦ [λ z₁ : λ z₂]` (`λ ∈ ℂ×`) and reducing to
`bloch_peirce_projectors(z₁ / z₂)` when `z₂ ≠ 0`.
"""
function bloch_peirce_projectors_homogeneous(z1::Number, z2::Number)
    c1, c2 = ComplexF64(z1), ComplexF64(z2)
    (!isnan(c1) && !isnan(c2)) || throw(ArgumentError("NaN homogeneous coordinates in CP¹"))
    s = max(abs(c1), abs(c2))
    s > 0.0 || throw(ArgumentError("Homogeneous coordinates (0, 0) are invalid in CP¹"))
    if isinf(s)
        if isinf(c1) && !isinf(c2)
            P_plus = ComplexF64[0.0 0.0; 0.0 1.0]
            P_minus = ComplexF64[1.0 0.0; 0.0 0.0]
            return (; P_plus, P_minus, G=P_plus .- P_minus)
        elseif !isinf(c1) && isinf(c2)
            P_plus = ComplexF64[1.0 0.0; 0.0 0.0]
            P_minus = ComplexF64[0.0 0.0; 0.0 1.0]
            return (; P_plus, P_minus, G=P_plus .- P_minus)
        else
            throw(ArgumentError("Indeterminate (Inf, Inf) homogeneous coordinates in CP¹"))
        end
    end
    u1 = c1 / s
    u2 = c2 / s
    inv_d = 1.0 / (abs2(u1) + abs2(u2))
    P_plus = inv_d .* ComplexF64[abs2(u2) (u2 * conj(u1)); (conj(u2) * u1) abs2(u1)]
    I2 = ComplexF64[1.0 0.0; 0.0 1.0]
    P_minus = I2 .- P_plus
    return (; P_plus, P_minus, G=P_plus .- P_minus)
end

"""
    bloch_peirce_qgt(z::Number)

Computes the analytical derivatives `(∂_x P_+, ∂_y P_+)` of `P_+(z)` (`z = x + i y`),
evaluates `MajoranaQGTDiagnostics.projector_qgt_pair(P_+, ∂_x P_+, ∂_y P_+)`,
and compares against the exact Fubini–Study metric and Berry curvature:
  `g_{11} = g_{22} = 1 / (1 + |z|²)²`, `g_{12} = 0`, `Ω_{12} = -2 / (1 + |z|²)²`.
"""
function bloch_peirce_qgt(z::Number)
    zc = ComplexF64(z)
    !isinf(zc) || throw(DomainError(z, "Affine chart QGT requires finite z"))
    x, y = real(zc), imag(zc)
    r2 = abs2(zc)
    d = 1.0 + r2
    inv_d = 1.0 / d
    inv_d2 = inv_d * inv_d

    M = ComplexF64[1.0 conj(zc); zc r2]
    dMx = ComplexF64[0.0 1.0; 1.0 2.0 * x]
    dMy = ComplexF64[0.0 -1.0im; 1.0im 2.0 * y]

    P_plus = inv_d .* M
    dPx = inv_d .* dMx .- (2.0 * x * inv_d2) .* M
    dPy = inv_d .* dMy .- (2.0 * y * inv_d2) .* M

    qgt = MajoranaQGTDiagnostics.projector_qgt_pair(P_plus, dPx, dPy)
    fs_analytic = (g11=inv_d2, g22=inv_d2, g12=0.0, det_g=inv_d2^2, omega=-2.0 * inv_d2, excess=0.0)
    return (; P_plus, dPx, dPy, qgt, fs_analytic)
end

"""
    chiral_peirce_decompose(PL::AbstractMatrix, PR::AbstractMatrix, X::AbstractMatrix)

Computes the DeWitt–Peirce decomposition from `DeWittPeirceSuperalgebra.lean`:
  `body    = PL * X * PL + PR * X * PR`,
  `soul_LR = PL * X * PR`,
  `soul_RL = PR * X * PL`,
  `soul    = soul_LR + soul_RL`,
  `grading = PL - PR`.
"""
function chiral_peirce_decompose(
    PL::AbstractMatrix,
    PR::AbstractMatrix,
    X::AbstractMatrix,
)
    body = PL * X * PL .+ PR * X * PR
    soul_LR = PL * X * PR
    soul_RL = PR * X * PL
    soul = soul_LR .+ soul_RL
    grading = PL .- PR
    return (; body, soul, soul_LR, soul_RL, grading)
end

"""
    tripotent_frame(Pp::AbstractMatrix, Pm::AbstractMatrix; tol::Float64=1e-12)

Constructs the 5-graded Jordan-triple `TripotentFrame` from orthogonal idempotents
`(Pp, Pm)` (`FiveGradedSplit55TripotentAndSuperPoincare.lean`):
  `P0 = I - Pp - Pm`, `J = Pp - Pm` (`J³ = J`),
and returns the five grading projection functions `(gradeP2, gradeP1, grade0, gradeM1, gradeM2)`.
In the degenerate limit `P0 == 0`, `J² = I`, `gradeP1 = gradeM1 = 0`, `grade0 = body`,
and `gradeP2 + gradeM2 = soul` (`tripotentFrame_to_chiralPeirceSystem`).
"""
function tripotent_frame(
    Pp::AbstractMatrix,
    Pm::AbstractMatrix;
    tol::Float64=1e-12,
)
    n, m = size(Pp)
    n == m && size(Pm) == (n, n) || throw(DimensionMismatch("Pp and Pm must be square of equal size"))
    In = Matrix{promote_type(eltype(Pp), eltype(Pm))}(I, n, n)
    P0 = In .- Pp .- Pm
    J = Pp .- Pm
    is_chiral_limit = norm(P0) <= tol

    gradeP2(X) = Pp * X * Pm
    gradeP1(X) = Pp * X * P0 .+ P0 * X * Pm
    grade0(X)  = Pp * X * Pp .+ P0 * X * P0 .+ Pm * X * Pm
    gradeM1(X) = P0 * X * Pp .+ Pm * X * P0
    gradeM2(X) = Pm * X * Pp
    return (; Pp, Pm, P0, J, is_chiral_limit, gradeP2, gradeP1, grade0, gradeM1, gradeM2)
end

"""
    nambu_dirac_peirce_system(::Type{T}=ComplexF64)

Returns the exact 4-block Nambu–Dirac `(++, -+, +-, --)` Peirce decomposition from
`RelativisticNambuPeirceKreinRHB.lean`:
  - `beta4 = diag(1, -1, 1, -1)`, `tauZ4 = diag(1, 1, -1, -1)`
  - `pPP, pMP, pPM, pMM`: four complete orthogonal rank-1 block projectors
  - `PL_dirac = pPP + pPM`, `PR_dirac = pMP + pMM` (`(I ± beta4)/2`)
  - `PL_nambu = pPP + pMP`, `PR_nambu = pPM + pMM` (`(I ± tauZ4)/2`)
  - `beta2 = diag(1, -1)`, `PL_dirac2 = diag(1, 0)`, `PR_dirac2 = diag(0, 1)`.
"""
function nambu_dirac_peirce_system(::Type{T}=ComplexF64) where {T<:Number}
    beta4 = Matrix{T}(Diagonal(T[1, -1, 1, -1]))
    tauZ4 = Matrix{T}(Diagonal(T[1, 1, -1, -1]))
    pPP = Matrix{T}(Diagonal(T[1, 0, 0, 0]))
    pMP = Matrix{T}(Diagonal(T[0, 1, 0, 0]))
    pPM = Matrix{T}(Diagonal(T[0, 0, 1, 0]))
    pMM = Matrix{T}(Diagonal(T[0, 0, 0, 1]))
    PL_dirac = pPP .+ pPM
    PR_dirac = pMP .+ pMM
    PL_nambu = pPP .+ pMP
    PR_nambu = pPM .+ pMM
    beta2 = Matrix{T}(Diagonal(T[1, -1]))
    PL_dirac2 = Matrix{T}(Diagonal(T[1, 0]))
    PR_dirac2 = Matrix{T}(Diagonal(T[0, 1]))
    return (; beta4, tauZ4, pPP, pMP, pPM, pMM,
              PL_dirac, PR_dirac, PL_nambu, PR_nambu,
              beta2, PL_dirac2, PR_dirac2)
end

"""
    pairing_block(dpp, dpm, dmp, dmm) -> Matrix{ComplexF64}

`2 × 2` Dirac pairing block `[dpp dpm; dmp dmm]` (`RelativisticNambuPeirceKreinRHB.pairingBlock`).
Even-parity `0⁺` pairing (`beta2 * Δ * beta2 = Δ`) forces `dpm = dmp = 0` (`body` only);
odd-parity `0⁻` pairing (`beta2 * Δ * beta2 = -Δ`) forces `dpp = dmm = 0` (`soul` only).
"""
function pairing_block(dpp::Number, dpm::Number, dmp::Number, dmm::Number)::Matrix{ComplexF64}
    return ComplexF64[dpp dpm; dmp dmm]
end

"""
    rhb_block4(M, S, V, lam, sp, dpp, dpm, dmp, dmm) -> Matrix{ComplexF64}

4-block Nambu–Dirac RHB operator matching `RelativisticNambuPeirceKreinRHB.rhbBlock4`:
universal scalar attraction `M + S`, opposite-sign vector shift `±(V - λ)`,
spin-orbit/kinetic coupling `sp`, and Dirac pairing `(dpp, dpm, dmp, dmm)`.
Satisfies `tr(rhb_block4(...)) == 0` identically (`rhbBlock4_diag_sum_zero`).
"""
function rhb_block4(
    M::Number, S::Number, V::Number, lam::Number, sp::Number,
    dpp::Number, dpm::Number, dmp::Number, dmm::Number,
)::Matrix{ComplexF64}
    ms = ComplexF64(M) + ComplexF64(S)
    vl = ComplexF64(V) - ComplexF64(lam)
    spc = ComplexF64(sp)
    dpp_c, dpm_c, dmp_c, dmm_c = ComplexF64(dpp), ComplexF64(dpm), ComplexF64(dmp), ComplexF64(dmm)
    return ComplexF64[
        ms + vl        spc            dpp_c        dpm_c;
        spc           -ms + vl        dmp_c        dmm_c;
        conj(dpp_c)    conj(dmp_c)   -ms - vl     -spc;
        conj(dpm_c)    conj(dmm_c)   -spc          ms - vl
    ]
end

"""
    doubled_real(a::Real, b::Real) -> Matrix{Float64}

Realified `ℂ → M₂(ℝ)` embedding `[a -b; b a]` (`RelativisticNambuPeirceKreinRHB.doubledReal`).
"""
function doubled_real(a::Real, b::Real)::Matrix{Float64}
    af, bf = Float64(a), Float64(b)
    return Float64[af -bf; bf af]
end

"""
    krein_majorana_pack(X::AbstractMatrix{<:Number}) -> Matrix{Float64}

Explicit `M_d(ℂ) → M_{2d}(ℝ)` Krein–Majorana block packing
`Φ(A + i B) = [A -B; B A]` (`RelativisticNambuPeirceKreinRHB.kreinMajoranaPack`).
"""
function krein_majorana_pack(X::AbstractMatrix{<:Number})::Matrix{Float64}
    Xc = ComplexF64.(X)
    A = real.(Xc)
    B = imag.(Xc)
    return vcat(hcat(A, -B), hcat(B, A))
end

"""
    krein_majorana_unpack(R::AbstractMatrix{<:Real}) -> Matrix{ComplexF64}

Extracts the complex `d × d` matrix from a `2d × 2d` `krein_majorana_pack` matrix.
"""
function krein_majorana_unpack(R::AbstractMatrix{<:Real})::Matrix{ComplexF64}
    n2, m2 = size(R)
    n2 == m2 && iseven(n2) || throw(DimensionMismatch("Expected even square matrix, got ($n2, $m2)"))
    d = div(n2, 2)
    A = 0.5 .* (Float64.(R[1:d, 1:d]) .+ Float64.(R[(d + 1):n2, (d + 1):n2]))
    B = 0.5 .* (Float64.(R[(d + 1):n2, 1:d]) .- Float64.(R[1:d, (d + 1):n2]))
    return ComplexF64.(A, B)
end

"""
    krein_operators(eta::Number=1.0)

Constructs the doubled-real Krein operators from `RelativisticNambuPeirceKreinRHB.lean`:
  - `J_doubled = [0 -1; 1 0]` (`J² = -I`, `[J, doubled_real(a, b)] = 0`)
  - `eta_doubled = [eta 0; 0 eta]`
  - `eta_conj = [1 0; 0 -1]` (Krein chirality generating `P_+ = [1 0; 0 0]`, `P_- = [0 0; 0 1]`)
  - `K_parakahler = J_doubled * eta_doubled * eta_conj = [0 eta; eta 0]`
satisfying `K² = I` (for `eta² = 1`) and exact sheet swap `K P_+ K = P_-`, `K P_- K = P_+`.
Also accepts a square involution matrix `eta` (`η² = I`), returning the `2d × 2d` block operators.
"""
function krein_operators(eta::Real=1.0)
    etaf = Float64(eta)
    J_doubled = Float64[0.0 -1.0; 1.0 0.0]
    eta_doubled = Float64[etaf 0.0; 0.0 etaf]
    eta_conj = Float64[1.0 0.0; 0.0 -1.0]
    K_parakahler = J_doubled * eta_doubled * eta_conj
    P_plus = Float64[1.0 0.0; 0.0 0.0]
    P_minus = Float64[0.0 0.0; 0.0 1.0]
    return (; J_doubled, eta_doubled, eta_conj, K_parakahler, P_plus, P_minus)
end

function krein_operators(eta::AbstractMatrix{<:Real})
    d, m = size(eta)
    d == m || throw(DimensionMismatch("eta must be square, got ($d, $m)"))
    Id = Matrix{Float64}(I, d, d)
    Z = zeros(Float64, d, d)
    etaf = Float64.(eta)
    J_doubled = vcat(hcat(Z, -Id), hcat(Id, Z))
    eta_doubled = vcat(hcat(etaf, Z), hcat(Z, etaf))
    eta_conj = vcat(hcat(Id, Z), hcat(Z, -Id))
    K_parakahler = J_doubled * eta_doubled * eta_conj
    P_plus = vcat(hcat(Id, Z), hcat(Z, Z))
    P_minus = vcat(hcat(Z, Z), hcat(Z, Id))
    return (; J_doubled, eta_doubled, eta_conj, K_parakahler, P_plus, P_minus)
end

# ==============================================================================
# 5. Non-Intrusive Diagnostic Entry Point
# ==============================================================================

"""
    run_celestial_holography_diagnostics(; verbose::Bool=true)

Non-intrusive diagnostic suite exercising all four formalized pillars:
  1. `k = 2J - d` Majorana/Vieta dictionary & `isinf` South Pole filtering
  2. Coefficient-based `d log P(z)`, `ℂ×` projective invariance, & Wirtinger `∂_{z̄} ω_P = 0`
  3. Cluster-aware contour winding periods (including coalesced non-polar clusters),
     `Res_∞ = -n_fin`, `∑ Res = 0`, continuous `log P` monodromy, & `ℤ₂` sheet sign `(-1)^ν`
  4. Bloch–Peirce projectors `P_±(z)`, Pauli grading `P_+ - P_- = n·σ`, analytical
     Fubini–Study QGT, Nambu–Dirac `(++, -+, +-, --)` `0^±` pairing selection,
     `TripotentFrame` `P0 = 0` limit, and doubled-real Krein sheet swap `K P_+ K = P_-`.
"""
function run_celestial_holography_diagnostics(; verbose::Bool=true)
    t0 = time()
    logline(s::String) = verbose && println(s)

    logline("==========================================================================")
    logline("MajoranaCelestialHolography Diagnostics")
    logline("==========================================================================")

    # 1. Exact k = 2J - d dictionary & Vieta reconstruction
    roots_1 = ComplexF64[0.4 + 0.3im, -0.7 + 0.5im, 1.1 - 0.2im, -0.2 - 0.9im]
    J_1 = 2.0
    psi_vieta = vieta_ket(roots_1)
    cK_vieta = lean_ket_to_dicke(psi_vieta)
    z_probe = 0.85 - 0.45im
    poly_lean = majorana_poly_lean(psi_vieta, z_probe)
    poly_qgt = MajoranaQGTDiagnostics.majorana_poly_eval(J_1, cK_vieta, z_probe)
    poly_fact = majorana_star_poly_eval(roots_1, z_probe)
    err_vieta = max(abs(poly_lean - poly_fact), abs(poly_qgt - poly_fact))
    @assert err_vieta < 1e-13

    # Coalesced non-polar coherent state |α⟩ (J = 5/2 => n = 5 coalesced stars)
    alpha = 0.65 - 0.4im
    J_coh = 2.5
    z_probe_coh = -0.85 - 0.45im
    cK_coh = MajoranaQGTDiagnostics.spin_coherent_ket(J_coh, alpha)
    psi_coh_unnorm = spin_coherent_unnorm(5, alpha)
    cK_coh_unnorm = lean_ket_to_dicke(psi_coh_unnorm)
    scale_coh = MajoranaQGTDiagnostics.majorana_poly_eval(J_coh, cK_coh, z_probe_coh) /
                MajoranaQGTDiagnostics.majorana_poly_eval(J_coh, cK_coh_unnorm, z_probe_coh)
    err_coh_dlog = abs(
        log_deriv_majorana(J_coh, cK_coh, z_probe_coh) -
        log_deriv_stars(fill(alpha, 5), z_probe_coh),
    )
    @assert err_coh_dlog < 1e-13
    logline(@sprintf("  [PASS] k=2J-d Vieta & spin-coherent dictionary: err_vieta=%.2e, err_dlog=%.2e (scale_ratio=%.4f)",
                     err_vieta, err_coh_dlog, abs(scale_coh)))

    # 2. Projective C× invariance & Wirtinger dbar = 0
    lam = -1.7 + 2.3im
    err_proj = abs(
        log_deriv_majorana(J_1, lam .* cK_vieta, z_probe) -
        log_deriv_majorana(J_1, cK_vieta, z_probe),
    )
    wirt = wirtinger_derivatives(z -> log_deriv_majorana(J_1, cK_vieta, z), z_probe)
    @assert err_proj < 1e-14
    @assert wirt.dbar_norm < 1e-13
    logline(@sprintf("  [PASS] Projective C^x invariance & Wirtinger dbar: err_proj=%.2e, |dbar omega_P|=%.2e",
                     err_proj, wirt.dbar_norm))

    # 3. Coalesced non-polar clusters, contour winding, Res_inf, CP1 sum, & Z2 monodromy
    # Build J = 3 state with multiplicity-4 star at z1 = 0.7 + 0.3i, simple star at z2 = -0.8 - 0.2i, 1 star at Inf
    z1_c, z2_c = 0.7 + 0.3im, -0.8 - 0.2im
    roots_mix = ComplexF64[z1_c, z1_c, z1_c, z1_c, z2_c, ComplexF64(Inf, 0.0)]
    cK_mix = vieta_dicke_ket(3.0, roots_mix)
    coeffs_mix = majorana_poly_coeffs(3.0, cK_mix; normalize=false)
    res_cp1 = cp1_residue_sum(3.0, cK_mix; cluster_tol=5e-2)
    @assert res_cp1.n_fin == 5 && res_cp1.n_inf == 1
    @assert sort(round.(Int, real.(res_cp1.finite_residues))) == [1, 4]
    err_cp1_sum = abs(res_cp1.total_sum)
    err_res_inf = abs(res_cp1.residue_inf - (-5.0))
    err_cluster_periods = maximum(
        abs(res_cp1.finite_residues[m] - res_cp1.clusters[m].multiplicity)
        for m in eachindex(res_cp1.clusters)
    )
    @assert err_cp1_sum < 1e-12 && err_res_inf < 1e-12 && err_cluster_periods < 1e-12

    # Continuous log P phase-unwrap monodromy & Z2 sheet sign
    c1_info = res_cp1.clusters[argmax([c.multiplicity for c in res_cp1.clusters])]
    c2_info = res_cp1.clusters[argmin([c.multiplicity for c in res_cp1.clusters])]
    mono_4 = unwrap_log_monodromy(coeffs_mix, c1_info.center, c1_info.radius)
    mono_1 = unwrap_log_monodromy(coeffs_mix, c2_info.center, c2_info.radius)
    @assert mono_4.integer_winding == 4 && mono_4.z2_sign == 1
    @assert mono_1.integer_winding == 1 && mono_1.z2_sign == -1
    @assert mono_4.max_exp_residual < 1e-13 && mono_1.max_exp_residual < 1e-13
    logline(@sprintf("  [PASS] Coalesced cluster periods & CP1 residues: max_period_err=%.2e, |Res_inf+5|=%.2e, |sum Res|=%.2e, Z2=(%+d, %+d)",
                     err_cluster_periods, err_res_inf, err_cp1_sum, mono_4.z2_sign, mono_1.z2_sign))

    # 4. Bloch-Peirce projectors, Fubini-Study QGT, Nambu-Dirac RHB, TripotentFrame, & Krein sheet swap
    bp = bloch_peirce_projectors(z_probe)
    n_bloch = MajoranaQGTDiagnostics.stereo_to_bloch(z_probe)
    err_peirce = max(
        norm(bp.P_plus * bp.P_plus - bp.P_plus),
        norm(bp.P_minus * bp.P_minus - bp.P_minus),
        norm(bp.P_plus * bp.P_minus),
        norm(bp.P_plus + bp.P_minus - I),
        norm(bp.P_plus - adjoint(bp.P_plus)),
        norm(bp.G - pauli_bloch_operator(n_bloch)),
    )
    qgt_res = bloch_peirce_qgt(z_probe)
    err_qgt = max(
        abs(qgt_res.qgt.g11 - qgt_res.fs_analytic.g11),
        abs(qgt_res.qgt.g22 - qgt_res.fs_analytic.g22),
        abs(qgt_res.qgt.g12 - qgt_res.fs_analytic.g12),
        abs(qgt_res.qgt.omega - qgt_res.fs_analytic.omega),
        abs(qgt_res.qgt.excess),
    )

    nd = nambu_dirac_peirce_system()
    H_even = rhb_block4(0.9, -0.3, 0.25, 0.1, 0.05, 0.4 + 0.1im, 0.0, 0.0, -0.4 + 0.2im)
    H_pair_even = rhb_block4(0.0, 0.0, 0.0, 0.0, 0.0, 0.4 + 0.1im, 0.0, 0.0, -0.4 + 0.2im)
    H_pair_odd  = rhb_block4(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3 - 0.2im, 0.3 + 0.2im, 0.0)
    dec_even = chiral_peirce_decompose(nd.PL_dirac, nd.PR_dirac, H_pair_even)
    dec_odd  = chiral_peirce_decompose(nd.PL_dirac, nd.PR_dirac, H_pair_odd)
    err_rhb = max(
        abs(tr(H_even)),
        norm(dec_even.soul),
        norm(dec_odd.body),
        norm(nd.pPP + nd.pMP + nd.pPM + nd.pMM - I),
    )

    tf_chiral = tripotent_frame(bp.P_plus, bp.P_minus)
    X_rand = ComplexF64[1.2 - 0.3im  0.4 + 0.7im; -0.5 + 0.2im  0.8 + 0.1im]
    dec_bp = chiral_peirce_decompose(bp.P_plus, bp.P_minus, X_rand)
    err_tripotent = max(
        norm(tf_chiral.J * tf_chiral.J - I),
        norm(tf_chiral.gradeP1(X_rand)),
        norm(tf_chiral.gradeM1(X_rand)),
        norm(tf_chiral.grade0(X_rand) - dec_bp.body),
        norm((tf_chiral.gradeP2(X_rand) .+ tf_chiral.gradeM2(X_rand)) - dec_bp.soul),
    )

    kr = krein_operators(1.0)
    err_krein = max(
        norm(kr.J_doubled * kr.J_doubled + I),
        norm(kr.K_parakahler * kr.K_parakahler - I),
        norm(kr.K_parakahler * kr.P_plus * kr.K_parakahler - kr.P_minus),
        norm(kr.K_parakahler * kr.P_minus * kr.K_parakahler - kr.P_plus),
    )

    @assert err_peirce < 1e-14 && err_qgt < 1e-14 && err_rhb < 1e-14 && err_tripotent < 1e-14 && err_krein < 1e-14
    logline(@sprintf("  [PASS] Peirce/QGT/RHB/Tripotent/Krein: peirce=%.2e, qgt=%.2e, rhb=%.2e, trip=%.2e, krein=%.2e",
                     err_peirce, err_qgt, err_rhb, err_tripotent, err_krein))
    logline(@sprintf("Runtime: %.3f s", time() - t0))
    logline("ALL_MAJORANA_CELESTIAL_HOLOGRAPHY_DIAGNOSTICS_PASSED")

    return (;
        err_vieta,
        err_coh_dlog,
        err_proj,
        dbar_norm=wirt.dbar_norm,
        err_cluster_periods,
        err_res_inf,
        err_cp1_sum,
        err_peirce,
        err_qgt,
        err_rhb,
        err_tripotent,
        err_krein,
    )
end

end # module MajoranaCelestialHolography

if abspath(PROGRAM_FILE) == @__FILE__
    MajoranaCelestialHolography.run_celestial_holography_diagnostics()
end
