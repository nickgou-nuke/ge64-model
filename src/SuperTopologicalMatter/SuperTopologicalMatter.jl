# SPDX-License-Identifier: Apache-2.0
"""
    SuperTopologicalMatter

Additive Julia layer for the topological part of Drissi & Saidi (2023),
"From orthosymplectic structure to super topological matter".

This module is intentionally standalone and namespaced so it can be used from
`NuclearV2` without colliding with the original verification scripts or with
existing package exports.

Implemented objects:
  * 2-band PH-symmetric and TR-symmetric super-TBM models (Eqs. 6.51–6.55);
  * constructive coupling matrix `q_k = V_k D_k^{1/2}` and partner Hamiltonians
    `h_f = q_k Z q_k†`, `h_b = q_k† q_k`;
  * gauge-invariant Fukui–Hatsugai–Suzuki (FHS) lattice Chern number;
  * spectral-projector Berry curvature and its finite-difference Chern integral;
  * degree formula for the 2-band normalized `d`-vector map `T^2 -> S^2`;
  * time-reversal diagnostics and discrete curvature oddness check;
  * exact integer partitions and MacMahon `2 * P(N)` sector counts.
"""
module SuperTopologicalMatter

using LinearAlgebra

export pauli_matrices,
       two_band_ph_d, two_band_tr_d,
       two_band_hf, two_band_q, two_band_hb,
       two_band_tr_V, two_band_tr_q,
       super_tbm_d, super_tbm_eps, super_tbm_hf, super_tbm_q, super_tbm_hb,
       two_band_fhs_chern, fhs_chern_number,
       occupied_projector, projector_berry_curvature,
       projector_chern_number, two_band_degree_chern,
       chern_convergence, two_band_chern_convergence,
       tr_symmetry_residual, tr_curvature_oddness,
       integer_partitions, macmahon_2pn_counts

# ------------------------------------------------------------------------------
# Basic 2x2 / 2-band helpers
# ------------------------------------------------------------------------------

"""
    pauli_matrices()

Return `(σ₀, σ₁, σ₂, σ₃)` as `ComplexF64` 2×2 matrices.
"""
function pauli_matrices()
    s0 = ComplexF64[1 0; 0 1]
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -1im; 1im 0]
    sz = ComplexF64[1 0; 0 -1]
    return (s0, sx, sy, sz)
end

"""
    two_band_ph_d(kx, ky, M)

2-band particle-hole-symmetric super-TBM `d`-vector from Sec. 6.3:
`d = (sin kx, sin ky, M - cos kx - cos ky)`.
"""
function two_band_ph_d(kx::Real, ky::Real, M::Real)
    kxf, kyf, Mf = Float64(kx), Float64(ky), Float64(M)
    return (sin(kxf), sin(kyf), Mf - cos(kxf) - cos(kyf))
end

"""
    two_band_tr_d(kx, ky, M)

2-band spinless time-reversal-symmetric model from Eq. (6.51):
`d = (M - cos kx, sin ky, 0)`.
"""
function two_band_tr_d(kx::Real, ky::Real, M::Real)
    kxf, kyf, Mf = Float64(kx), Float64(ky), Float64(M)
    return (Mf - cos(kxf), sin(kyf), 0.0)
end

"""
    two_band_hf(dx, dy, dz)

Hermitian 2-band Hamiltonian `h_f = d_x σ₁ + d_y σ₂ + d_z σ₃`.
"""
function two_band_hf(dx::Real, dy::Real, dz::Real)
    _, sx, sy, sz = pauli_matrices()
    return ComplexF64(dx) * sx + ComplexF64(dy) * sy + ComplexF64(dz) * sz
end

"""
    two_band_q(dx, dy, dz)

Constructive coupling matrix `q_k = V_k D_k^{1/2}` satisfying
`q_k Z q_k† = h_f(d)` and `q_k† q_k = ε I₂`, with `Z = σ₃`.
"""
function two_band_q(dx::Real, dy::Real, dz::Real)
    dxf, dyf, dzf = Float64(dx), Float64(dy), Float64(dz)
    eps = hypot(hypot(dxf, dyf), dzf)
    eps <= 0.0 && return zeros(ComplexF64, 2, 2)
    r = hypot(dxf, dyf)
    e_iphi = r > 1e-15 ? (dxf + 1im * dyf) / r : 1.0 + 0.0im
    sp = sqrt(max(0.0, eps + dzf))
    sm = sqrt(max(0.0, eps - dzf))
    return (1.0 / sqrt(2.0)) * ComplexF64[
        conj(e_iphi) * sp   sm;
        sm                 -e_iphi * sp
    ]
end

"""
    two_band_hb(dx, dy, dz)

Positive bosonic partner `h_b = ε I₂` for the 2-band model.
"""
function two_band_hb(dx::Real, dy::Real, dz::Real)
    eps = hypot(hypot(Float64(dx), Float64(dy)), Float64(dz))
    return ComplexF64[eps 0; 0 eps]
end

"""
    two_band_tr_V(dx, dy)

Unitary diagonalizing matrix from Eq. (6.54) for the TR model (`dz = 0`).
"""
function two_band_tr_V(dx::Real, dy::Real)
    dxf, dyf = Float64(dx), Float64(dy)
    r = hypot(dxf, dyf)
    r <= 1e-15 && return Matrix{ComplexF64}(I, 2, 2)
    e_iphi = (dxf + 1im * dyf) / r
    e_miphi = conj(e_iphi)
    return (1.0 / sqrt(2.0)) * ComplexF64[
        e_miphi   1.0;
        1.0      -e_iphi
    ]
end

"""
    two_band_tr_q(dx, dy)

Constructive coupling matrix `q_k = sqrt(ε) V_k` from Eq. (6.55) for the TR
model (`ε = sqrt(dx² + dy²)`).
"""
function two_band_tr_q(dx::Real, dy::Real)
    dxf, dyf = Float64(dx), Float64(dy)
    eps = hypot(dxf, dyf)
    eps <= 0.0 && return zeros(ComplexF64, 2, 2)
    return sqrt(eps) * two_band_tr_V(dxf, dyf)
end

# ------------------------------------------------------------------------------
# Named super-TBM helpers matching the second standalone suite
# ------------------------------------------------------------------------------

"""
    super_tbm_d(kx, ky, M)

Named-tuple form `(dx, dy, dz, eps)` of the 2-band PH super-TBM.
"""
function super_tbm_d(kx::Real, ky::Real, M::Real)
    dx, dy, dz = two_band_ph_d(kx, ky, M)
    eps = hypot(hypot(dx, dy), dz)
    return (dx=dx, dy=dy, dz=dz, eps=eps)
end

super_tbm_eps(kx::Real, ky::Real, M::Real) = super_tbm_d(kx, ky, M).eps

function super_tbm_hf(kx::Real, ky::Real, M::Real)
    dx, dy, dz = two_band_ph_d(kx, ky, M)
    return two_band_hf(dx, dy, dz)
end

function super_tbm_q(kx::Real, ky::Real, M::Real)
    dx, dy, dz = two_band_ph_d(kx, ky, M)
    return two_band_q(dx, dy, dz)
end

function super_tbm_hb(kx::Real, ky::Real, M::Real)
    dx, dy, dz = two_band_ph_d(kx, ky, M)
    return two_band_hb(dx, dy, dz)
end

# ------------------------------------------------------------------------------
# FHS lattice Chern number (rank-1 occupied band)
# ------------------------------------------------------------------------------

"""
    fhs_chern_number(state_fn, L; offset=0.5)

Compute the gauge-invariant Fukui–Hatsugai–Suzuki lattice Chern number on an
`L × L` periodic Brillouin-zone grid for a rank-1 occupied state.

`state_fn(kx, ky)` must return a nonzero 2-component (or `r`-component) vector
representing the occupied state. Grid points are
`k = -π + 2π (i - offset)/L`, `i = 1,…,L`, with `offset = 0.5` avoiding exact
high-symmetry momenta for even `L`.

Returns a named tuple `(C_int, C_float, quant_err, L)`.
"""
function fhs_chern_number(state_fn::Function, L::Integer; offset::Real=0.5)
    L >= 2 || throw(ArgumentError("L must be at least 2"))
    Lint = Int(L)
    dk = 2π / Lint
    states = Matrix{Vector{ComplexF64}}(undef, Lint, Lint)
    for ix in 1:Lint, iy in 1:Lint
        kx = -π + 2π * (ix - offset) / Lint
        ky = -π + 2π * (iy - offset) / Lint
        u = Vector{ComplexF64}(state_fn(kx, ky))
        nu = norm(u)
        nu > 0.0 || throw(ArgumentError("occupied state vanished at ($kx, $ky)"))
        states[ix, iy] = u / nu
    end

    link(u::Vector{ComplexF64}, v::Vector{ComplexF64}) = begin
        z = dot(u, v)
        abs(z) > 1e-15 ? z / abs(z) : 1.0 + 0.0im
    end

    total_flux = 0.0
    for ix in 1:Lint, iy in 1:Lint
        ixp = mod1(ix + 1, Lint)
        iyp = mod1(iy + 1, Lint)
        Ux = link(states[ix, iy], states[ixp, iy])
        Uy1 = link(states[ixp, iy], states[ixp, iyp])
        Ux1 = link(states[ixp, iyp], states[ix, iyp])
        Uy = link(states[ix, iyp], states[ix, iy])
        total_flux += angle(Ux * Uy1 * Ux1 * Uy)
    end
    c_raw = total_flux / (2π)
    c_int = round(Int, c_raw)
    return (C_int=c_int, C_float=c_raw, quant_err=abs(c_raw - c_int), L=Lint)
end

"""
    two_band_fhs_chern(d_fn, L; offset=0.5)

FHS Chern number of the lower eigenvector of the 2-band Hamiltonian built from
`d_fn(kx, ky) -> (dx, dy, dz)`.
"""
function two_band_fhs_chern(d_fn::Function, L::Integer; offset::Real=0.5)
    state_fn = function (kx, ky)
        dx, dy, dz = d_fn(kx, ky)
        H = Hermitian(two_band_hf(dx, dy, dz))
        F = eigen(H)
        idx = argmin(F.values)
        return Vector{ComplexF64}(F.vectors[:, idx])
    end
    return fhs_chern_number(state_fn, L; offset=offset)
end

# ------------------------------------------------------------------------------
# Spectral projector, Berry curvature, and projector Chern integral
# ------------------------------------------------------------------------------

"""
    occupied_projector(H; occupied=1)

Return the spectral projector onto the `occupied` lowest eigenstates of a
Hermitian matrix `H`.
"""
function occupied_projector(H::AbstractMatrix; occupied::Integer=1)
    Hh = Hermitian(Matrix{ComplexF64}(H))
    F = eigen(Hh)
    n = size(Hh, 1)
    k = Int(occupied)
    1 <= k <= n || throw(ArgumentError("occupied must lie in 1:$n"))
    idx = sortperm(F.values)[1:k]
    V = F.vectors[:, idx]
    return V * V'
end

"""
    projector_berry_curvature(P, dPx, dPy)

Gauge-invariant finite-dimensional Berry curvature
`F = -i tr(P [dPx, dPy])`, with the sign convention matching the paper's
FHS lower-band Chern number (`C = +1` for the `M = 1` PH model).
"""
function projector_berry_curvature(P::AbstractMatrix, dPx::AbstractMatrix, dPy::AbstractMatrix)
    return real(-im * tr(Matrix{ComplexF64}(P) * (Matrix{ComplexF64}(dPx) * Matrix{ComplexF64}(dPy) -
                                                Matrix{ComplexF64}(dPy) * Matrix{ComplexF64}(dPx))))
end

"""
    projector_chern_number(projector_fn, L; offset=0.5, delta=nothing)

Compute the Chern number by integrating the gauge-invariant projector Berry
curvature `F = -i tr(P [∂_x P, ∂_y P])` over an `L × L` midpoint grid using
periodic central finite differences. `projector_fn(kx, ky)` must return a
Hermitian projector matrix.

Returns `(C_float, L, delta, max_imag, min_gap_proxy)` where `max_imag` checks
that the curvature trace is real and `min_gap_proxy` records the minimum norm of
`P - P²` (projector idempotency defect) on the grid.
"""
function projector_chern_number(projector_fn::Function, L::Integer;
                                 offset::Real=0.5, delta::Union{Nothing,Real}=nothing)
    L >= 4 || throw(ArgumentError("L must be at least 4 for central differences"))
    Lint = Int(L)
    dk = 2π / Lint
    h = delta === nothing ? dk / 4 : Float64(delta)
    h > 0.0 || throw(ArgumentError("delta must be positive"))

    Pmat = Matrix{Matrix{ComplexF64}}(undef, Lint, Lint)
    max_idem_err = 0.0
    max_imag = 0.0
    for ix in 1:Lint, iy in 1:Lint
        kx = -π + 2π * (ix - offset) / Lint
        ky = -π + 2π * (iy - offset) / Lint
        P = Matrix{ComplexF64}(projector_fn(kx, ky))
        Pmat[ix, iy] = P
        max_idem_err = max(max_idem_err, norm(P * P - P))
    end

    curvature_sum = 0.0
    for ix in 1:Lint, iy in 1:Lint
        kx = -π + 2π * (ix - offset) / Lint
        ky = -π + 2π * (iy - offset) / Lint
        P = Pmat[ix, iy]
        Pp_x = Matrix{ComplexF64}(projector_fn(kx + h, ky))
        Pm_x = Matrix{ComplexF64}(projector_fn(kx - h, ky))
        Pp_y = Matrix{ComplexF64}(projector_fn(kx, ky + h))
        Pm_y = Matrix{ComplexF64}(projector_fn(kx, ky - h))
        dPx = (Pp_x - Pm_x) / (2h)
        dPy = (Pp_y - Pm_y) / (2h)
        F_complex = -im * tr(P * (dPx * dPy - dPy * dPx))
        max_imag = max(max_imag, abs(imag(F_complex)))
        curvature_sum += real(F_complex)
    end
    c_float = curvature_sum * (dk^2) / (2π)
    return (C_float=c_float, L=Lint, delta=h, max_imag=max_imag, min_gap_proxy=max_idem_err)
end

# ------------------------------------------------------------------------------
# Degree formula for 2-band normalized d-vector map T^2 -> S^2
# ------------------------------------------------------------------------------

@inline function _solid_angle(a::NTuple{3,Float64}, b::NTuple{3,Float64}, c::NTuple{3,Float64})
    # a · (b × c)
    bx, by, bz = b
    cx, cy, cz = c
    triple = a[1] * (by * cz - bz * cy) +
             a[2] * (bz * cx - bx * cz) +
             a[3] * (bx * cy - by * cx)
    ab = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    bc = b[1] * c[1] + b[2] * c[2] + b[3] * c[3]
    ca = c[1] * a[1] + c[2] * a[2] + c[3] * a[3]
    return 2.0 * atan(triple, 1.0 + ab + bc + ca)
end

"""
    two_band_degree_chern(d_fn, L; offset=0.5, sign=-1.0)

Degree of the normalized map `n(k) = d(k)/|d(k)| : T^2 -> S^2` using a
triangulated midpoint grid. The returned `C_float` is calibrated to agree with
`two_band_fhs_chern` for the paper's 2-band lower band (hence the default
`sign = -1`).

Returns `(C_int, C_float, quant_err, L, min_norm)`.
"""
function two_band_degree_chern(d_fn::Function, L::Integer; offset::Real=0.5, sign::Real=-1.0)
    L >= 2 || throw(ArgumentError("L must be at least 2"))
    Lint = Int(L)
    n = Matrix{NTuple{3,Float64}}(undef, Lint, Lint)
    min_norm = Inf
    for ix in 1:Lint, iy in 1:Lint
        kx = -π + 2π * (ix - offset) / Lint
        ky = -π + 2π * (iy - offset) / Lint
        dx, dy, dz = d_fn(kx, ky)
        r = sqrt(dx^2 + dy^2 + dz^2)
        min_norm = min(min_norm, r)
        if r <= 1e-15
            n[ix, iy] = (0.0, 0.0, 1.0)
        else
            n[ix, iy] = (dx / r, dy / r, dz / r)
        end
    end

    total = 0.0
    for ix in 1:Lint, iy in 1:Lint
        ixp = mod1(ix + 1, Lint)
        iyp = mod1(iy + 1, Lint)
        a = n[ix, iy]
        b = n[ixp, iy]
        c = n[ixp, iyp]
        d = n[ix, iyp]
        total += _solid_angle(a, b, c) + _solid_angle(a, c, d)
    end
    c_raw = sign * total / (4π)
    c_int = round(Int, c_raw)
    return (C_int=c_int, C_float=c_raw, quant_err=abs(c_raw - c_int), L=Lint, min_norm=min_norm)
end

# ------------------------------------------------------------------------------
# Time-reversal diagnostics
# ------------------------------------------------------------------------------

"""
    tr_symmetry_residual(d_fn, L; offset=0.5)

Maximum residual of the spinless TR condition `h_f(k)* = h_f(-k)` over an
`L × L` midpoint grid.
"""
function tr_symmetry_residual(d_fn::Function, L::Integer; offset::Real=0.5)
    Lint = Int(L)
    max_res = 0.0
    for ix in 1:Lint, iy in 1:Lint
        kx = -π + 2π * (ix - offset) / Lint
        ky = -π + 2π * (iy - offset) / Lint
        Hk = two_band_hf(d_fn(kx, ky)...)
        Hmk = two_band_hf(d_fn(-kx, -ky)...)
        max_res = max(max_res, norm(conj.(Hk) - Hmk))
    end
    return max_res
end

"""
    tr_curvature_oddness(projector_fn, L; offset=0.5, delta=nothing)

Maximum residual of `F(-k) = -F(k)` on a symmetric `L × L` midpoint grid for
the projector Berry curvature. The midpoint grid is chosen so that negation
maps grid index `i` to `L - i + 1`.
"""
function tr_curvature_oddness(projector_fn::Function, L::Integer;
                              offset::Real=0.5, delta::Union{Nothing,Real}=nothing)
    Lint = Int(L)
    Lint >= 4 || throw(ArgumentError("L must be at least 4"))
    dk = 2π / Lint
    h = delta === nothing ? dk / 4 : Float64(delta)

    curvature_at(kx::Float64, ky::Float64) = begin
        P = Matrix{ComplexF64}(projector_fn(kx, ky))
        dPx = (Matrix{ComplexF64}(projector_fn(kx + h, ky)) -
               Matrix{ComplexF64}(projector_fn(kx - h, ky))) / (2h)
        dPy = (Matrix{ComplexF64}(projector_fn(kx, ky + h)) -
               Matrix{ComplexF64}(projector_fn(kx, ky - h))) / (2h)
        return projector_berry_curvature(P, dPx, dPy)
    end

    max_odd = 0.0
    for ix in 1:Lint, iy in 1:Lint
        kx = -π + 2π * (ix - offset) / Lint
        ky = -π + 2π * (iy - offset) / Lint
        max_odd = max(max_odd, abs(curvature_at(kx, ky) + curvature_at(-kx, -ky)))
    end
    return max_odd
end

"""
    chern_convergence(model_fn, Ls; offset=0.5)

Evaluate FHS Chern numbers on a sequence of grid sizes `Ls`. `model_fn` must
be a `state_fn(kx, ky)` for `fhs_chern_number`.
"""
function chern_convergence(model_fn::Function, Ls; offset::Real=0.5)
    return [fhs_chern_number(model_fn, L; offset=offset) for L in Ls]
end

"""
    two_band_chern_convergence(d_fn, Ls; offset=0.5)

Evaluate the 2-band FHS Chern number on a sequence of grid sizes `Ls`.
"""
function two_band_chern_convergence(d_fn::Function, Ls; offset::Real=0.5)
    return [two_band_fhs_chern(d_fn, L; offset=offset) for L in Ls]
end

# ------------------------------------------------------------------------------
# Exact partitions and MacMahon 2*P(N) sector counts
# ------------------------------------------------------------------------------

"""
    integer_partitions(n)

Return all integer partitions of `n` as vectors of positive integers in
nonincreasing order.
"""
function integer_partitions(n::Integer)
    n < 0 && throw(ArgumentError("n must be nonnegative"))
    nint = Int(n)
    out = Vector{Vector{Int}}()
    nint == 0 && return [Int[]]
    cur = Int[]
    function rec(rem::Int, max_part::Int)
        if rem == 0
            push!(out, copy(cur))
            return
        end
        for p in min(rem, max_part):-1:1
            push!(cur, p)
            rec(rem - p, p)
            pop!(cur)
        end
    end
    rec(nint, nint)
    return out
end

"""
    macmahon_2pn_counts(n_max)

Return `[2 * P(1), …, 2 * P(n_max)]` where `P(n)` is the integer partition
number, computed by the generating-function recurrence for
`∏_{l≥1} (1 - X^l)^{-1}`.
"""
function macmahon_2pn_counts(n_max::Integer)
    n_max < 0 && throw(ArgumentError("n_max must be nonnegative"))
    nmax = Int(n_max)
    coeffs = zeros(Int, nmax + 1)
    coeffs[1] = 1
    for l in 1:nmax
        for k in (l + 1):(nmax + 1)
            coeffs[k] += coeffs[k - l]
        end
    end
    return [2 * coeffs[n + 1] for n in 1:nmax]
end

end # module SuperTopologicalMatter
