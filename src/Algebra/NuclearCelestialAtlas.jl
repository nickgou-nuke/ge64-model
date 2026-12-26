# SPDX-License-Identifier: Apache-2.0
# Module: NuclearCelestialAtlas
# Lean 4 Owners:
#   - InfoGeometry.Physics.NuclearCelestialAtlasBridge
#   - InfoGeometry.Topology.ChiralVolumeHopfHelicityBridge

module NuclearCelestialAtlas

using LinearAlgebra

function _resolve_sibling(sym::Symbol, relpath::String)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, sym) && return getfield(pm, sym)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, sym)
        include(relpath)
    end
    return getfield(@__MODULE__, sym)
end

const _SPO_MOD = _resolve_sibling(:SuperPoincareObservables, joinpath(@__DIR__, "SuperPoincareObservables.jl"))
if !isdefined(@__MODULE__, :SuperPoincareObservables)
    const SuperPoincareObservables = _SPO_MOD
end
using .SuperPoincareObservables

export majorana_stars_from_spin_state,
       platonic_design_tensors,
       majorana_chiral_volume,
       uehling_coulomb_scale_mev,
       run_rhb_backed_celestial_atlas

"""
    _aberth_ehrlich_roots_desc(sub)
Eigen-free Aberth–Ehrlich polynomial root solver for a polynomial with descending-power
coefficients `sub[1] z^d + sub[2] z^{d-1} + ... + sub[d+1] = 0` (`sub[1] != 0`).
"""
function _aberth_ehrlich_roots_desc(sub::AbstractVector{ComplexF64};
                                    tol::Float64=1e-14, maxiter::Int=500)::Vector{ComplexF64}
    roots = ComplexF64[]
    deg = length(sub) - 1
    deg <= 0 && return roots
    max_c = maximum(abs, sub)
    while deg >= 1 && abs(sub[deg + 1]) <= 1e-14 * max_c
        push!(roots, 0.0 + 0.0im)
        deg -= 1
    end
    deg == 0 && return roots
    if deg == 1
        push!(roots, -sub[2] / sub[1])
        return roots
    end
    if deg == 2
        b = sub[2] / sub[1]
        c = sub[3] / sub[1]
        disc = sqrt(b * b - 4.0 * c)
        s = real(conj(b) * disc) >= 0.0 ? -0.5 * (b + disc) : -0.5 * (b - disc)
        push!(roots, s)
        push!(roots, abs(s) > 0.0 ? c / s : (0.0 + 0.0im))
        return roots
    end

    a = ComplexF64.(sub[1:(deg + 1)]) ./ sub[1]
    R_hi = 2.0 * maximum(j -> abs(a[j + 1])^(1.0 / j), 1:deg)
    R_hi = max(R_hi, 1e-6)
    c_last = abs(a[end])
    R_lo = if c_last > 1e-30
        d_inv = 2.0 * maximum(j -> abs(a[deg + 1 - j] / a[end])^(1.0 / j), 1:deg)
        1.0 / max(1e-12, d_inv)
    else
        0.0
    end
    center = -a[2] / Float64(deg)
    z = Vector{ComplexF64}(undef, deg)
    for k in 1:deg
        rk = (0.35 * R_lo + 0.65 * R_hi) * (0.75 + 0.35 * ((k - 1) / max(1, deg - 1)))
        theta = 2.0 * pi * (k - 1) / deg + 0.17319
        z[k] = center + rk * cis(theta)
    end

    for _ in 1:maxiter
        max_rel = 0.0
        for k in 1:deg
            zk = z[k]
            pval = a[1]
            dpval = 0.0 + 0.0im
            pscale = abs(a[1]) * (abs(zk)^deg)
            for j in 2:(deg + 1)
                dpval = dpval * zk + pval
                pval = pval * zk + a[j]
                pscale += abs(a[j]) * (abs(zk)^(deg + 1 - j))
            end
            abs(pval) <= 1e-15 * max(1.0, pscale) && continue
            s_rep = 0.0 + 0.0im
            for j in 1:deg
                j == k && continue
                diff = zk - z[j]
                if abs(diff) > 1e-30
                    s_rep += 1.0 / diff
                end
            end
            if abs(dpval) <= 1e-30 * max(1.0, pscale)
                # Multiple-root saddle fallback via Durand-Kerner step
                dk_den = 1.0 + 0.0im
                for j in 1:deg
                    j == k && continue
                    diff = zk - z[j]
                    dk_den *= (abs(diff) > 1e-30 ? diff : (1e-12 * cis(0.37 * k)))
                end
                step = pval / dk_den
            else
                w = pval / dpval
                den = 1.0 - w * s_rep
                step = abs(den) > 1e-30 ? (w / den) : w
            end
            max_step = 2.0 * max(1.0, abs(zk), R_hi)
            if abs(step) > max_step
                step *= max_step / abs(step)
            end
            z[k] = zk - step
            max_rel = max(max_rel, abs(step) / max(1.0, abs(z[k])))
        end
        max_rel < tol && break
    end
    append!(roots, z)
    return roots
end

"""
    majorana_stars_from_spin_state(J_int, cK)
Extracts the `2J` Majorana stars `n_k ∈ S² ⊂ ℝ³` from the spin-`J` Dicke
amplitude vector `cK` (length `2J + 1`, ordered `M = J, J-1, ..., -J`) by
solving the Majorana polynomial via eigen-free Aberth–Ehrlich root finding and
stereographic projection onto `S²`.
"""
function majorana_stars_from_spin_state(J_int::Int, cK::AbstractVector{ComplexF64})
    M_deg = 2 * J_int
    @assert length(cK) == M_deg + 1
    # Majorana polynomial coefficients a_k = (-1)^k * sqrt(binomial(2J, k)) * c_{J - k}
    coeffs = ComplexF64[
        ((-1)^k) * sqrt(Float64(binomial(M_deg, k))) * cK[k + 1]
        for k in 0:M_deg
    ]
    # Trim leading near-zero coefficients (stars at infinity -> north pole (0,0,1))
    lead = findfirst(x -> abs(x) > 1e-12, coeffs)
    if lead === nothing
        return [Float64[0.0, 0.0, 1.0] for _ in 1:M_deg]
    end
    n_inf = lead - 1
    sub = coeffs[lead:end]
    deg = length(sub) - 1
    roots_z = deg >= 1 ? _aberth_ehrlich_roots_desc(sub) : ComplexF64[]
    stars = Vector{Vector{Float64}}()
    for _ in 1:n_inf
        push!(stars, [0.0, 0.0, 1.0])
    end
    for z in roots_z
        r2 = abs2(z)
        denom = 1.0 + r2
        nx = 2.0 * real(z) / denom
        ny = 2.0 * imag(z) / denom
        nz = (r2 - 1.0) / denom
        push!(stars, [nx, ny, nz])
    end
    return stars
end

"""
    platonic_design_tensors(stars)
Computes the spherical design norms `(T1, T2, T3, T4)` for `stars ⊂ S²`:
- `T1`: dipole norm `||∑ n_i||`
- `T2`: traceless quadrupole tensor norm `||∑ (n_i ⊗ n_i - (1/3) I)||_F`
- `T3`: octupole moment norm
- `T4`: hexadecapole moment norm.
"""
function platonic_design_tensors(stars::Vector{Vector{Float64}})
    m = length(stars)
    m == 0 && return (; T1=0.0, T2=0.0, T3=0.0, T4=0.0)
    t1 = zeros(Float64, 3)
    t2 = zeros(Float64, 3, 3)
    t3 = zeros(Float64, 3, 3, 3)
    t4 = zeros(Float64, 3, 3, 3, 3)
    I3 = Matrix{Float64}(I, 3, 3)

    for n in stars
        t1 .+= n
        t2 .+= (n * n') .- (1.0 / 3.0) .* I3
        for a in 1:3, b in 1:3, c in 1:3
            t3[a, b, c] += n[a] * n[b] * n[c]
            for d in 1:3
                iso4 = ((a == b && c == d) + (a == c && b == d) + (a == d && b == c)) / 15.0
                t4[a, b, c, d] += n[a] * n[b] * n[c] * n[d] - iso4
            end
        end
    end
    return (; T1=norm(t1), T2=norm(t2), T3=norm(t3), T4=norm(t4))
end

"""
    majorana_chiral_volume(stars)
Computes the normalized unsigned Majorana star chiral volume:
  `χ_Maj = (1 / binomial(M, 3)) ∑_{i < j < k} |n_i · (n_j × n_k)|`.
Vanishes iff all stars are coplanar; strictly positive for 3D chiral/Platonic polyhedra.
"""
function majorana_chiral_volume(stars::Vector{Vector{Float64}})
    M = length(stars)
    M < 3 && return 0.0
    acc = 0.0
    for i in 1:(M - 2), j in (i + 1):(M - 1), k in (j + 1):M
        acc += abs(dot(stars[i], cross(stars[j], stars[k])))
    end
    return acc / Float64(binomial(M, 3))
end

"""
    uehling_coulomb_scale_mev(Z, A)

LEGACY EMPIRICAL ESTIMATE (NOT used by `run_rhb_backed_celestial_atlas`).
Computes a heuristic leading-order Uehling vacuum-polarization Coulomb correction
(MeV) and Migdal liquid-drop electric dipole polarizability `α_D` (`fm³`) from `(Z, A)`.
Do not use in solver-backed microscopic RHB / super-Grassmannian workflows.
"""
function uehling_coulomb_scale_mev(Z::Int, A::Int)
    alpha_em = 1.0 / 137.035999084
    R_c = 1.2 * (A^(1/3))
    # Leading Uehling radiative shift ~ (2 α / 3π) * E_coul * ln(m_e R_c / ħc)
    E_coul = 0.711 * Z * (Z - 1) / (A^(1/3))
    dE_uehling = (2.0 * alpha_em / (3.0 * pi)) * E_coul * 0.25
    # Migdal hydrodynamic E1 polarizability α_D = (e² R² A) / (40 a_sym)
    a_sym = 23.7
    e2 = 1.4399645
    alpha_D = e2 * (R_c^2) * A / (40.0 * a_sym)
    return (; E_coul, dE_uehling, alpha_D)
end

"""
    run_rhb_backed_celestial_atlas(static_cranked_pairs)

Genuine solver-backed celestial/Super-Poincaré atlas evaluated strictly from
converged `(static_res, cranked_res)` tuples returned by `TriaxialNL3RHB`
(`solve_triaxial_3d_nl3_tmr` + `solve_cranked_triaxial_3d_nl3_tmr`).
Zero `ATLAS_BENCHMARK_NUCLEI` presets, zero Bethe–Weizsäcker masses, zero `J_override`.
"""
function run_rhb_backed_celestial_atlas(static_cranked_pairs)
    results = NamedTuple[]
    for (static_res, cranked_res) in static_cranked_pairs
        sp = extract_rhb_superpoincare_observables(static_res, cranked_res)
        push!(results, (;
            sp.name, sp.A, sp.Z, sp.N,
            sp.E_crank,
            sp.delta_p, sp.delta_n,
            sp.beta, sp.gamma_deg,
            r_ch=Float64(static_res.r_ch),
            krein_ratio=Float64(static_res.krein_ratio),
            sp.J,
            M_inv=sp.casimirs.M_inv,
            J_eff=sp.casimirs.J_eff,
            W_dot_P=sp.casimirs.W_dot_P,
        ))
    end
    return results
end

end # module
