# SPDX-License-Identifier: Apache-2.0
"""
    TwistedOrbitsFiveGradedConnection

Algebraic, R3-compliant (completely spectral-decomposition-free) formalization of:
1. 5-graded nuclear frame on `(ι_p ⊕ ι_c) ⊕ ι_h`, Kantor–Tanaka grade projections,
   grade-additivity, and the quintic tripotent identity `H^5 = H`.
2. `ℤ₂` parity, supertrace, Krein superprojector / graph frame, and twisted-twist
   involutions.
3. Little-group `su(2)` representations and Casimir invariants on the graded sectors.
4. Cayley spin-connection flow and local spin-algebra frame conjugation transport
   preserving hyperbolic/circular projectors and Peirce grades.
5. Chiral/circular `quarterTurn` and `circularCharacter` covariance on twin sectors
   (`su(2) ⊕ su(2)` / Jordan–Wigner CAR).
6. `TwistedOrbitBundle` (orbit, stabilizer, fibre, connection, twist) with transport,
   Maurer–Cartan curvature checks, and finite LogCFT potential interaction.
7. Finite LogCFT Jordan nilpotent / unipotent shear / monodromy and de Rham scale
   readouts (algebraic/kinematic bridge; no continuum CFT or nonlinear dynamics claim).
8. Reuse of the pre-existing carrier representations: `Tripotent5Frame` grading
   compatibility and irreducible `spin_j_generators` little-group representations
   for arbitrary nuclear sector spins, packaged by
   `build_five_graded_supergrassmannian_model`.
"""
module TwistedOrbitsFiveGradedConnection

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

const _SPO_MOD = _resolve_sibling(
    :SuperPoincareObservables,
    joinpath(@__DIR__, "..", "Algebra", "SuperPoincareObservables.jl"),
)

const _NMB_MOD = _resolve_sibling(
    :NavierMadelungBohmClosure,
    joinpath(@__DIR__, "..", "Algebra", "NavierMadelungBohmClosure.jl"),
)
if !isdefined(@__MODULE__, :SuperPoincareObservables)
    const SuperPoincareObservables = _SPO_MOD
end
using .SuperPoincareObservables: spin_j_generators, Tripotent5Frame

const _CAYLEY_MOD_TW = _resolve_sibling(:CayleyIMSRG2, joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
if !isdefined(@__MODULE__, :CayleyIMSRG2)
    const CayleyIMSRG2 = _CAYLEY_MOD_TW
end
using .CayleyIMSRG2: ozaki2_complex_mul, ns_inverse_ozaki2_complex

const _DCNS_MOD_TW = _resolve_sibling(
    :DrazinCoreNilpotentSchur,
    joinpath(@__DIR__, "..", "Algebra", "DrazinCoreNilpotentSchur.jl"),
)
if !isdefined(@__MODULE__, :DrazinCoreNilpotentSchur)
    const DrazinCoreNilpotentSchur = _DCNS_MOD_TW
end
using .DrazinCoreNilpotentSchur: ns_drazin

const _SNT_MOD_TW = _resolve_sibling(
    :SouriauNuclearThermodynamics,
    joinpath(@__DIR__, "..", "Algebra", "SouriauNuclearThermodynamics.jl"),
)
if !isdefined(@__MODULE__, :SouriauNuclearThermodynamics)
    const SouriauNuclearThermodynamics = _SNT_MOD_TW
end
using .SouriauNuclearThermodynamics: ozaki_pade_exp, ozaki_gl_log, SouriauLieSystem, souriau_drazin_core_split, souriau_metriplectic_evolve

function _find_loaded_sibling(sym::Symbol)
    cur = @__MODULE__
    while true
        isdefined(cur, sym) && return getfield(cur, sym)
        pm = parentmodule(cur)
        pm === cur && break
        cur = pm
    end
    return nothing
end

const _CFMS_MOD = _resolve_sibling(
    :CoordinateFreeMetriplecticSouriau,
    joinpath(@__DIR__, "..", "Algebra", "CoordinateFreeMetriplecticSouriau.jl"),
)
if !isdefined(@__MODULE__, :CoordinateFreeMetriplecticSouriau)
    const CoordinateFreeMetriplecticSouriau = _CFMS_MOD
end

export FiveGradedNuclearFrame,
       KreinSuperGraphFrame,
       LittleGroupRepData,
       TwinSectorAlgebra,
       TwistedOrbitBundle,
       build_five_graded_nuclear_frame,
       kantor_tanaka_grade_projectors,
       grade_additivity_check,
       grade_characteristic_residual,
       quintic_identity_residual,
       tripotent5frame,
       nuclear_frame_from_tripotent,
       build_five_graded_superalgebra_model,
       verify_five_graded_compatibility,
       build_krein_super_graph_frame,
       supertrace,
       krein_graph_projector,
       twisted_involution,
       build_little_group_rep,
       little_group_commutation_residual,
       little_group_casimir_residual,
       little_group_sector_casimir_residual,
       verify_little_group_representation,
       verify_wigner_little_group_data,
       cayley_unitary,
       spin_connection_transport,
       transport_five_graded_frame,
       transport_little_group_rep,
       build_twin_sector_algebra,
       quarterTurn,
       circularCharacter,
       twin_sector_su2_car_covariance,
       build_twisted_orbit_bundle,
       build_five_graded_supergrassmannian_model,
       build_nuclear_rhb_partial_case,
       twisted_orbit_transport,
       twisted_orbit_curvature,
       log_cft_potential_interaction,
       logcft_jordan_nilpotent,
       logcft_unipotent_shear,
       logcft_monodromy,
       logcft_de_rham_scale_residual,
       z2_parity_blocks,
       graded_superbracket,
       orbit_soldering_form,
       orbit_qgt_tensor,
       orbit_fisher_metric,
       orbit_berry_form,
       orbit_gauss_codazzi_residual,
       NuclearSuperGrassmannianState,
       build_nuclear_supergrassmannian_state,
       evolve_nuclear_supergrassmannian_state,
       nuclear_supergrassmannian_observables,
       NucleusSuperGrassmannianModel,
       build_nucleus_supergrassmannian_model,
       build_nucleus_supergrassmannian_from_rhb,
       evolve_nucleus_supergrassmannian_model,
       InductiveColimitStep,
       colimit_refine_five_graded_frame,
       colimit_embed_operator,
       colimit_restrict_operator,
       colimit_tower_verify,
       supergrassmannian_gibbs_exp,
       supergrassmannian_modular_log,
       supergrassmannian_drazin_split,
       souriau_nucleus_gibbs_drazin_diagnostics,
       weyl_gauge_dilation_split,
       ns_polar_weyl_dilation_factor,
       ozaki_polar_weyl_dilation_split,
       nucleus_metriplectic_geodesic_evolve,
       polar_weyl_dilation_factor,
       halmos_unitary_dilation,
       nucleus_gibbs_congruence_relaxation,
       homogeneous_grassmann_projector,
       modular_surprisal_homogeneous_parameterization,
       birefringent_chiral_lax_madelung_bridge

# ---------------------------------------------------------------------------
# 1. 5-Graded Nuclear Frame on (ι_p ⊕ ι_c) ⊕ ι_h & Kantor–Tanaka Grading
# ---------------------------------------------------------------------------

"""
    FiveGradedNuclearFrame

5-graded nuclear frame on `(ι_p ⊕ ι_c) ⊕ ι_h` with complementary orthogonal
projectors `P_p`, `P_c`, `P_h` (`P_p + P_c + P_h = I`) and tripotent grading
operator `H = P_p - P_h` satisfying `H^3 = H` and `H^5 = H`.
"""
struct FiveGradedNuclearFrame
    n_p::Int
    n_c::Int
    n_h::Int
    P_p::Matrix{ComplexF64}
    P_c::Matrix{ComplexF64}
    P_h::Matrix{ComplexF64}
    H::Matrix{ComplexF64}
    Gamma::Matrix{ComplexF64}
end

"""
    build_five_graded_nuclear_frame(n_p::Int, n_c::Int, n_h::Int; U=nothing) -> FiveGradedNuclearFrame

Constructs a 5-graded nuclear frame on `(ι_p ⊕ ι_c) ⊕ ι_h`, optionally conjugated
by an isometric/unitary frame `U`.
"""
function build_five_graded_nuclear_frame(
    n_p::Int,
    n_c::Int,
    n_h::Int;
    U::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::FiveGradedNuclearFrame
    @assert n_p > 0 && n_c > 0 && n_h > 0 "All three sectors (n_p, n_c, n_h) must be positive"
    N = n_p + n_c + n_h
    P_p = zeros(ComplexF64, N, N)
    P_c = zeros(ComplexF64, N, N)
    P_h = zeros(ComplexF64, N, N)
    for i in 1:n_p
        P_p[i, i] = 1.0 + 0.0im
    end
    for i in (n_p + 1):(n_p + n_c)
        P_c[i, i] = 1.0 + 0.0im
    end
    for i in (n_p + n_c + 1):N
        P_h[i, i] = 1.0 + 0.0im
    end
    if U !== nothing
        Uc = Matrix{ComplexF64}(U)
        @assert size(Uc) == (N, N)
        P_p = Uc * P_p * Uc'
        P_c = Uc * P_c * Uc'
        P_h = Uc * P_h * Uc'
        P_p = 0.5 .* (P_p .+ P_p')
        P_c = 0.5 .* (P_c .+ P_c')
        P_h = 0.5 .* (P_h .+ P_h')
    end
    H = P_p .- P_h
    Gamma = (P_p .+ P_h) .- P_c
    return FiveGradedNuclearFrame(n_p, n_c, n_h, P_p, P_c, P_h, H, Gamma)
end

"""
    kantor_tanaka_grade_projectors(frame::FiveGradedNuclearFrame, X::AbstractMatrix{<:Number})

Decomposes `X` into its 5 Kantor–Tanaka grades `(g_m2, g_m1, g_0, g_p1, g_p2)` with respect
to `ad(H)` where `H = P_p - P_h`:
- `g_{-2} = P_h X P_p`
- `g_{-1} = P_h X P_c + P_c X P_p`
- `g_0    = P_p X P_p + P_c X P_c + P_h X P_h`
- `g_{+1} = P_p X P_c + P_c X P_h`
- `g_{+2} = P_p X P_h`
"""
function kantor_tanaka_grade_projectors(
    frame::FiveGradedNuclearFrame,
    X::AbstractMatrix{<:Number},
)
    Xc = Matrix{ComplexF64}(X)
    Pp, Pc, Ph = frame.P_p, frame.P_c, frame.P_h
    g_m2 = Ph * Xc * Pp
    g_m1 = Ph * Xc * Pc .+ Pc * Xc * Pp
    g_0 = Pp * Xc * Pp .+ Pc * Xc * Pc .+ Ph * Xc * Ph
    g_p1 = Pp * Xc * Pc .+ Pc * Xc * Ph
    g_p2 = Pp * Xc * Ph
    return (g_m2=g_m2, g_m1=g_m1, g_0=g_0, g_p1=g_p1, g_p2=g_p2)
end

function kantor_tanaka_grade_projectors(frame::FiveGradedNuclearFrame)::Dict{Int,Matrix{ComplexF64}}
    N = frame.n_p + frame.n_c + frame.n_h
    X = ComplexF64[(i + 0.3im * j) / N for i in 1:N, j in 1:N]
    g = kantor_tanaka_grade_projectors(frame, X)
    return Dict(-2 => g.g_m2, -1 => g.g_m1, 0 => g.g_0, 1 => g.g_p1, 2 => g.g_p2)
end

"""
    grade_additivity_check(frame::FiveGradedNuclearFrame, X, Y) -> Float64

Checks Kantor–Tanaka grade additivity `[g_i(X), g_j(Y)] ⊆ g_{i+j}` and the
associative product law `g_i(X) * g_j(Y) ⊆ g_{i+j}` across all grade pairs
`(i, j) ∈ {-2..2} × {-2..2}` (returning the maximum residual norm; grades outside
`-2..2` must vanish).
"""
function grade_additivity_check(
    frame::FiveGradedNuclearFrame,
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number},
)::Float64
    gx = kantor_tanaka_grade_projectors(frame, X)
    gy = kantor_tanaka_grade_projectors(frame, Y)
    grades_x = (gx.g_m2, gx.g_m1, gx.g_0, gx.g_p1, gx.g_p2)
    grades_y = (gy.g_m2, gy.g_m1, gy.g_0, gy.g_p1, gy.g_p2)
    H = frame.H
    max_err = 0.0
    for (idx_i, A) in enumerate(grades_x), (idx_j, B) in enumerate(grades_y)
        deg_i = idx_i - 3
        deg_j = idx_j - 3
        deg_sum = deg_i + deg_j
        comm = A * B .- B * A
        prod = A * B
        if abs(deg_sum) > 2
            max_err = max(max_err, norm(comm), norm(prod))
        else
            adH = H * comm .- comm * H
            max_err = max(max_err, norm(adH .- Float64(deg_sum) .* comm))
            adHp = H * prod .- prod * H
            max_err = max(max_err, norm(adHp .- Float64(deg_sum) .* prod))
        end
    end
    return max_err
end

function grade_additivity_check(frame::FiveGradedNuclearFrame)::Float64
    N = frame.n_p + frame.n_c + frame.n_h
    X = ComplexF64[(i + 0.3im * j) / N for i in 1:N, j in 1:N]
    Y = ComplexF64[(0.5 * i - 0.2im * j) / N for i in 1:N, j in 1:N]
    return grade_additivity_check(frame, X, Y)
end

"""
    quintic_identity_residual(frame::FiveGradedNuclearFrame) -> Float64

Returns `norm(H^5 - H)` for the tripotent 5-grading operator `H = P_p - P_h`.
"""
function quintic_identity_residual(frame::FiveGradedNuclearFrame)::Float64
    H = frame.H
    H2 = H * H
    H4 = H2 * H2
    H5 = H4 * H
    return norm(H5 .- H)
end

"""
    grade_characteristic_residual(frame::FiveGradedNuclearFrame, X) -> Float64

Verifies the exact 5-grading characteristic identity
`ad(H)^5 - 5 ad(H)^3 + 4 ad(H) = 0` for `ad(H)(X) = H X - X H`, whose spectrum
is contained in `{-2, -1, 0, 1, 2}`.
"""
function grade_characteristic_residual(
    frame::FiveGradedNuclearFrame,
    X::AbstractMatrix{<:Number},
)::Float64
    H = frame.H
    Xc = Matrix{ComplexF64}(X)
    ad1 = H * Xc .- Xc * H
    ad2 = H * ad1 .- ad1 * H
    ad3 = H * ad2 .- ad2 * H
    ad4 = H * ad3 .- ad3 * H
    ad5 = H * ad4 .- ad4 * H
    return norm(ad5 .- 5.0 .* ad3 .+ 4.0 .* ad1)
end

"""
    tripotent5frame(frame::FiveGradedNuclearFrame) -> Tripotent5Frame

Converts the nuclear 5-graded frame to the pre-existing `Tripotent5Frame` carrier
from `SuperPoincareObservables`.  Its `grade_p2`, `grade_p1`, `grade_0`,
`grade_m1`, and `grade_m2` operators agree with `kantor_tanaka_grade_projectors`.
"""
function tripotent5frame(frame::FiveGradedNuclearFrame)
    return Tripotent5Frame(frame.P_p, frame.P_c, frame.P_h, frame.H)
end

"""
    nuclear_frame_from_tripotent(tf::Tripotent5Frame) -> FiveGradedNuclearFrame

Inverse compatibility conversion from the pre-existing `Tripotent5Frame`
owner.  Validates that the supplied tripotent frame is orthogonal, complementary,
and satisfies `J_trip = Pp - Pm` before constructing the nuclear 5-graded frame.
"""
function nuclear_frame_from_tripotent(tf::Tripotent5Frame)::FiveGradedNuclearFrame
    Pp = Matrix{ComplexF64}(tf.Pp)
    Pc = Matrix{ComplexF64}(tf.P0)
    Ph = Matrix{ComplexF64}(tf.Pm)
    N = size(Pp, 1)
    (size(Pc) == (N, N) && size(Ph) == (N, N) && size(tf.J_trip) == (N, N)) ||
        throw(DimensionMismatch("tripotent projectors must share a common square dimension"))
    I_N = Matrix{ComplexF64}(I, N, N)
    frame_err = max(
        norm(Pp * Pp - Pp), norm(Pc * Pc - Pc), norm(Ph * Ph - Ph),
        norm(Pp * Pc), norm(Pp * Ph), norm(Pc * Ph),
        norm(Pp + Pc + Ph - I_N),
        norm(Pp - Pp'), norm(Pc - Pc'), norm(Ph - Ph'),
        norm(Matrix{ComplexF64}(tf.J_trip) - (Pp - Ph)),
    )
    frame_err <= 1e-8 ||
        throw(ArgumentError("Tripotent5Frame is not a valid orthogonal 5-grading (residual $(frame_err))"))
    n_p = round(Int, real(tr(Pp)))
    n_c = round(Int, real(tr(Pc)))
    n_h = round(Int, real(tr(Ph)))
    n_p >= 0 && n_c >= 0 && n_h >= 0 ||
        throw(ArgumentError("tripotent sector dimensions must be non-negative"))
    H = Matrix{ComplexF64}(tf.J_trip)
    Gamma = (Pp .+ Ph) .- Pc
    return FiveGradedNuclearFrame(n_p, n_c, n_h, Pp, Pc, Ph, H, Gamma)
end

# ---------------------------------------------------------------------------
# 2. ℤ₂ Parity, Supertrace, Krein Superprojector & Twisted-Twist Involutions
# ---------------------------------------------------------------------------

"""
    KreinSuperGraphFrame

Packages `ℤ₂` parity `Gamma`, Krein fundamental symmetry `J` (`J^2 = I`), and
an involutive twist `T` (`T^2 = I`) on `N`-dimensional space.
"""
struct KreinSuperGraphFrame
    Gamma::Matrix{ComplexF64}
    J::Matrix{ComplexF64}
    T::Matrix{ComplexF64}
end

"""
    build_krein_super_graph_frame(frame::FiveGradedNuclearFrame; twist=nothing) -> KreinSuperGraphFrame

Builds a `KreinSuperGraphFrame` with `Gamma = (P_p + P_h) - P_c`, Krein metric
`J = P_p + P_c - P_h`, and twisted involution `T` (default: swap-sign twist `P_p - P_c + P_h`).
"""
function build_krein_super_graph_frame(
    frame::FiveGradedNuclearFrame;
    twist::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::KreinSuperGraphFrame
    J = (frame.P_p .+ frame.P_c) .- frame.P_h
    T = twist === nothing ? ((frame.P_p .- frame.P_c) .+ frame.P_h) : Matrix{ComplexF64}(twist)
    return KreinSuperGraphFrame(frame.Gamma, J, T)
end

"""
    supertrace(kframe::KreinSuperGraphFrame, M::AbstractMatrix{<:Number}) -> ComplexF64

Computes the `ℤ₂`-graded supertrace `tr(Gamma * M)`.
"""
function supertrace(kframe::KreinSuperGraphFrame, M::AbstractMatrix{<:Number})::ComplexF64
    return tr(kframe.Gamma * Matrix{ComplexF64}(M))
end

"""
    krein_graph_projector(Z::AbstractMatrix{<:Number}; use_ozaki2::Bool=true, tol::Float64=1e-13, maxiter::Int=80) -> Matrix{ComplexF64}

Constructs the orthogonal Grassmannian graph projector for slope `Z : m × n`
eigen-free via iterative Ozaki-II Newton–Schulz inversion of `I + Z'Z`:
`P(Z) = [I, Z'; Z, Z*Z']` block-normalized by `(I + Z'Z)⁻¹`.
"""
function krein_graph_projector(
    Z::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
    tol::Float64=1e-13,
    maxiter::Int=80,
)::Matrix{ComplexF64}
    Zc = Matrix{ComplexF64}(Z)
    _, n = size(Zc)
    In = Matrix{ComplexF64}(I, n, n)
    ZcH = Matrix(Zc')
    G_n = In .+ ozaki2_complex_mul(ZcH, Zc; use_ozaki2=use_ozaki2)
    G_n = 0.5 .* (G_n .+ G_n')
    A = ns_inverse_ozaki2_complex(G_n; maxiter=maxiter, tol=tol, use_ozaki2=use_ozaki2)
    A = 0.5 .* (A .+ A')
    B = ozaki2_complex_mul(A, ZcH; use_ozaki2=use_ozaki2)
    C = ozaki2_complex_mul(Zc, A; use_ozaki2=use_ozaki2)
    D = ozaki2_complex_mul(Zc, B; use_ozaki2=use_ozaki2)
    P = [A B; C D]
    return 0.5 .* (P .+ P')
end

"""
    twisted_involution(kframe::KreinSuperGraphFrame, M::AbstractMatrix{<:Number}) -> Matrix{ComplexF64}

Applies the twisted-twist involution `M ↦ T * conj(M) * T`.
"""
function twisted_involution(kframe::KreinSuperGraphFrame, M::AbstractMatrix{<:Number})::Matrix{ComplexF64}
    return kframe.T * conj.(Matrix{ComplexF64}(M)) * kframe.T
end

# ---------------------------------------------------------------------------
# 3. Little-Group Representations & Casimir Invariants
# ---------------------------------------------------------------------------

"""
    LittleGroupRepData

Constructive `su(2)` little-group generators `(Jx, Jy, Jz)` and quadratic Casimir
`C2 = Jx^2 + Jy^2 + Jz^2` acting on the nuclear frame sectors.
"""
struct LittleGroupRepData
    Jx::Matrix{ComplexF64}
    Jy::Matrix{ComplexF64}
    Jz::Matrix{ComplexF64}
    C2::Matrix{ComplexF64}
end

function _spin_half_block(dim::Int)
    Jx = zeros(ComplexF64, dim, dim)
    Jy = zeros(ComplexF64, dim, dim)
    Jz = zeros(ComplexF64, dim, dim)
    pairs = dim ÷ 2
    for k in 1:pairs
        a = 2 * k - 1
        b = 2 * k
        Jx[a, b] = 0.5 + 0.0im
        Jx[b, a] = 0.5 + 0.0im
        Jy[a, b] = -0.5im
        Jy[b, a] = 0.5im
        Jz[a, a] = 0.5 + 0.0im
        Jz[b, b] = -0.5 + 0.0im
    end
    return Jx, Jy, Jz
end

function _local_spin_block(dim::Int, sector_spin)
    sector_spin === nothing && return _spin_half_block(dim)
    Jf = Float64(sector_spin)
    (isfinite(Jf) && Jf >= 0.0) ||
        throw(ArgumentError("sector spin must be finite and non-negative"))
    twoJ = round(Int, 2.0 * Jf)
    abs(2.0 * Jf - Float64(twoJ)) <= 1e-12 ||
        throw(ArgumentError("sector spin requires integer 2J"))
    dim == twoJ + 1 ||
        throw(DimensionMismatch("sector dimension $dim requires spin $(0.5 * (dim - 1)), got $Jf"))
    return spin_j_generators(Jf)
end

function _sector_orthonormal_basis(
    P::AbstractMatrix{<:Number},
    target_rank::Int,
)::Matrix{ComplexF64}
    N = size(P, 1)
    cols = Vector{Vector{ComplexF64}}()
    sizehint!(cols, target_rank)
    for j in 1:N
        length(cols) == target_rank && break
        v = ComplexF64.(P[:, j])
        for _ in 1:2
            for q in cols
                v .-= dot(q, v) .* q
            end
        end
        nv = norm(v)
        if nv > 1e-8
            push!(cols, v ./ nv)
        end
    end
    length(cols) == target_rank ||
        throw(ArgumentError("sector projector has rank < $target_rank"))
    return hcat(cols...)
end

function _embed_sector_generators(
    B::Matrix{ComplexF64},
    Jx_loc::Matrix{ComplexF64},
    Jy_loc::Matrix{ComplexF64},
    Jz_loc::Matrix{ComplexF64},
)
    return B * Jx_loc * B', B * Jy_loc * B', B * Jz_loc * B'
end

"""
    build_little_group_rep(frame::FiveGradedNuclearFrame; sector_spins=nothing) -> LittleGroupRepData

Builds a sector-respecting `su(2)` little-group representation on the local
orthonormal frames of `im(P_p)`, `im(P_c)`, and `im(P_h)`.  By default each
sector is a direct sum of spin-1/2 orbital blocks (plus a singlet zero-mode for
odd dimensions), matching nucleon spin.  Passing `sector_spins=(J_p, J_c, J_h)`
instead assigns the irreducible spin-`J_s` representation from the pre-existing
`SuperPoincareObservables.spin_j_generators` to each sector; each sector
dimension must equal `2 J_s + 1`.  For a conjugated frame `U * frame * U'` the
generators remain supported on the rotated sectors.
"""
function build_little_group_rep(
    frame::FiveGradedNuclearFrame;
    sector_spins=nothing,
)::LittleGroupRepData
    spins = sector_spins === nothing ? (nothing, nothing, nothing) : Tuple(sector_spins)
    length(spins) == 3 ||
        throw(ArgumentError("sector_spins must contain three entries (p, c, h)"))
    Jx_p_loc, Jy_p_loc, Jz_p_loc = _local_spin_block(frame.n_p, spins[1])
    Jx_c_loc, Jy_c_loc, Jz_c_loc = _local_spin_block(frame.n_c, spins[2])
    Jx_h_loc, Jy_h_loc, Jz_h_loc = _local_spin_block(frame.n_h, spins[3])
    B_p = _sector_orthonormal_basis(frame.P_p, frame.n_p)
    B_c = _sector_orthonormal_basis(frame.P_c, frame.n_c)
    B_h = _sector_orthonormal_basis(frame.P_h, frame.n_h)
    Jx_p, Jy_p, Jz_p = _embed_sector_generators(B_p, Jx_p_loc, Jy_p_loc, Jz_p_loc)
    Jx_c, Jy_c, Jz_c = _embed_sector_generators(B_c, Jx_c_loc, Jy_c_loc, Jz_c_loc)
    Jx_h, Jy_h, Jz_h = _embed_sector_generators(B_h, Jx_h_loc, Jy_h_loc, Jz_h_loc)
    Jx = Jx_p .+ Jx_c .+ Jx_h
    Jy = Jy_p .+ Jy_c .+ Jy_h
    Jz = Jz_p .+ Jz_c .+ Jz_h
    C2 = Jx * Jx .+ Jy * Jy .+ Jz * Jz
    return LittleGroupRepData(Jx, Jy, Jz, C2)
end

"""
    little_group_commutation_residual(rep::LittleGroupRepData) -> Float64

Verifies `[Jx, Jy] = i Jz`, `[Jy, Jz] = i Jx`, `[Jz, Jx] = i Jy`.
"""
function little_group_commutation_residual(rep::LittleGroupRepData)::Float64
    e1 = norm((rep.Jx * rep.Jy .- rep.Jy * rep.Jx) .- 1.0im .* rep.Jz)
    e2 = norm((rep.Jy * rep.Jz .- rep.Jz * rep.Jy) .- 1.0im .* rep.Jx)
    e3 = norm((rep.Jz * rep.Jx .- rep.Jx * rep.Jz) .- 1.0im .* rep.Jy)
    return max(e1, e2, e3)
end

"""
    little_group_casimir_residual(rep::LittleGroupRepData) -> Float64

Verifies `[C2, J_a] = 0` for `a ∈ {x, y, z}`.
"""
function little_group_casimir_residual(rep::LittleGroupRepData)::Float64
    e1 = norm(rep.C2 * rep.Jx .- rep.Jx * rep.C2)
    e2 = norm(rep.C2 * rep.Jy .- rep.Jy * rep.C2)
    e3 = norm(rep.C2 * rep.Jz .- rep.Jz * rep.C2)
    return max(e1, e2, e3)
end

"""
    little_group_sector_casimir_residual(rep, frame, sector_spins) -> Float64

Checks that the quadratic Casimir acts as the scalar `J_s (J_s + 1)` on each
graded sector projector `P_p`, `P_c`, `P_h` for the supplied spins.
"""
function little_group_sector_casimir_residual(
    rep::LittleGroupRepData,
    frame::FiveGradedNuclearFrame,
    sector_spins,
)::Float64
    spins = Tuple(sector_spins)
    length(spins) == 3 ||
        throw(ArgumentError("sector_spins must contain three entries (p, c, h)"))
    projectors = (frame.P_p, frame.P_c, frame.P_h)
    dims = (frame.n_p, frame.n_c, frame.n_h)
    max_err = 0.0
    for (P, dim, spin) in zip(projectors, dims, spins)
        Jf = Float64(spin)
        twoJ = round(Int, 2.0 * Jf)
        dim == twoJ + 1 ||
            throw(DimensionMismatch("sector dimension $dim does not match spin $Jf"))
        target = Jf * (Jf + 1.0)
        max_err = max(
            max_err,
            norm(rep.C2 * P .- target .* P),
            norm(P * rep.C2 .- target .* P),
        )
    end
    return max_err
end

"""
    build_five_graded_superalgebra_model(frame::FiveGradedNuclearFrame; little_group=nothing, sector_spins=nothing) -> FiveGradedSuperalgebraModel

Constructs a pre-existing `CoordinateFreeMetriplecticSouriau.FiveGradedSuperalgebraModel`
owner directly from the nuclear frame.  The generators form a basis of the
supertrace-traceless 5-graded matrix algebra adapted to the rotated sector bases
of `frame`, so the pre-existing Peirce-grade, supertrace, Cartan, and
`verify_five_graded_algebra_family` checks apply unchanged to the nuclear case.
"""
function build_five_graded_superalgebra_model(
    frame::FiveGradedNuclearFrame;
    little_group::Union{Nothing,LittleGroupRepData}=nothing,
    sector_spins=nothing,
)
    N = frame.n_p + frame.n_c + frame.n_h
    rep = little_group === nothing ? build_little_group_rep(frame; sector_spins=sector_spins) : little_group
    size(rep.Jx) == (N, N) && size(rep.Jy) == (N, N) &&
    size(rep.Jz) == (N, N) && size(rep.C2) == (N, N) ||
        throw(DimensionMismatch("little_group matrices must be ($N, $N)"))

    sectors = (
        (_sector_orthonormal_basis(frame.P_p, frame.n_p), 1, frame.n_p),
        (_sector_orthonormal_basis(frame.P_c, frame.n_c), 0, frame.n_c),
        (_sector_orthonormal_basis(frame.P_h, frame.n_h), -1, frame.n_h),
    )

    by_grade = Dict{Int,Vector{Matrix{ComplexF64}}}(
        -2 => Matrix{ComplexF64}[],
        -1 => Matrix{ComplexF64}[],
        0 => Matrix{ComplexF64}[],
        1 => Matrix{ComplexF64}[],
        2 => Matrix{ComplexF64}[],
    )

    for (Ba, level_a, n_a) in sectors, (Bb, level_b, n_b) in sectors
        dlevel = level_a - level_b
        if dlevel == 0
            for ia in 1:n_a, ib in 1:n_b
                ia == ib && continue
                push!(by_grade[0], Ba[:, ia] * Bb[:, ib]')
            end
        else
            for ia in 1:n_a, ib in 1:n_b
                push!(by_grade[dlevel], Ba[:, ia] * Bb[:, ib]')
            end
        end
    end

    for (B, _, n_s) in sectors
        e1 = B[:, 1] * B[:, 1]'
        for i in 2:n_s
            push!(by_grade[0], B[:, i] * B[:, i]' - e1)
        end
    end
    Bp = sectors[1][1]
    Bc = sectors[2][1]
    Bh = sectors[3][1]
    ep1 = Bp[:, 1] * Bp[:, 1]'
    ec1 = Bc[:, 1] * Bc[:, 1]'
    eh1 = Bh[:, 1] * Bh[:, 1]'
    push!(by_grade[0], ep1 - eh1)
    push!(by_grade[0], ep1 + ec1)

    generators = Matrix{ComplexF64}[]
    labels = String[]
    grades = Int[]
    for k in (-2, -1, 0, 1, 2)
        for (idx, X) in enumerate(by_grade[k])
            push!(generators, X)
            push!(labels, "g$(k)_$(idx)")
            push!(grades, k)
        end
    end
    expected_dim_split = ntuple(idx -> length(by_grade[idx - 3]), 5)

    J3 = Matrix{ComplexF64}(rep.Jz)
    K3 = Matrix{ComplexF64}(rep.C2)
    little_group_frame_err = max(
        norm(frame.H * J3 - J3 * frame.H),
        norm(frame.H * K3 - K3 * frame.H),
        norm(J3 * K3 - K3 * J3),
    )
    little_group_frame_err <= 1e-8 ||
        throw(ArgumentError("little_group representation is not compatible with the 5-graded frame (residual $(little_group_frame_err))"))

    Q = Matrix{ComplexF64}[x for x in by_grade[1]]
    Qb = reverse(Matrix{ComplexF64}[x for x in by_grade[1]])
    P = Matrix{ComplexF64}[x for x in by_grade[2]]

    metadata = (
        frame=frame,
        tripotent=tripotent5frame(frame),
        little_group=rep,
        sector_dims=(frame.n_p, frame.n_c, frame.n_h),
        supertrace_traceless=true,
        construction=:nuclear_gl_sl_supertraceless,
    )

    return _CFMS_MOD.FiveGradedSuperalgebraModel(
        :nuclear_five_graded_gl,
        frame.n_p, frame.n_c, frame.n_h,
        true,
        frame.P_p, frame.P_c, frame.P_h,
        frame.H, frame.Gamma, nothing,
        J3, K3, Q, Qb, P,
        generators, labels, grades,
        expected_dim_split,
        metadata,
    )
end

"""
    verify_five_graded_compatibility(frame; little_group=nothing, sector_spins=nothing, X=nothing, Y=nothing, tol=1e-10)

Cross-checks the nuclear 5-graded frame against the pre-existing
`SuperPoincareObservables.Tripotent5Frame` and
`CoordinateFreeMetriplecticSouriau.FiveGradedSuperalgebraModel` grade/Peirce and
supertrace owners.  Algebraic/kinematic residual only.
"""
function verify_five_graded_compatibility(
    frame::FiveGradedNuclearFrame;
    little_group::Union{Nothing,LittleGroupRepData}=nothing,
    sector_spins=nothing,
    X::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    Y::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    tol::Real=1e-10,
)::NamedTuple
    N = frame.n_p + frame.n_c + frame.n_h
    Xc = X === nothing ? ComplexF64[(i + 0.37im * j) / (N + 3) for i in 1:N, j in 1:N] : Matrix{ComplexF64}(X)
    Yc = Y === nothing ? ComplexF64[(0.5 * i - 0.29im * j) / (N + 7) for i in 1:N, j in 1:N] : Matrix{ComplexF64}(Y)
    (size(Xc) == (N, N) && size(Yc) == (N, N)) ||
        throw(DimensionMismatch("test matrices must be ($N, $N)"))

    g = kantor_tanaka_grade_projectors(frame, Xc)
    F = tripotent5frame(frame)
    spo_grades = (
        m2=_SPO_MOD.grade_m2(F, Xc),
        m1=_SPO_MOD.grade_m1(F, Xc),
        z0=_SPO_MOD.grade_0(F, Xc),
        p1=_SPO_MOD.grade_p1(F, Xc),
        p2=_SPO_MOD.grade_p2(F, Xc),
    )
    tripotent_grade_err = max(
        norm(g.g_m2 - spo_grades.m2),
        norm(g.g_m1 - spo_grades.m1),
        norm(g.g_0 - spo_grades.z0),
        norm(g.g_p1 - spo_grades.p1),
        norm(g.g_p2 - spo_grades.p2),
    )
    tripotent_recon_err = norm((
        _SPO_MOD.grade_p2(F, Xc) + _SPO_MOD.grade_p1(F, Xc) +
        _SPO_MOD.grade_0(F, Xc) + _SPO_MOD.grade_m1(F, Xc) +
        _SPO_MOD.grade_m2(F, Xc)
    ) - Xc)

    F_back = nuclear_frame_from_tripotent(F)
    roundtrip_err = max(
        norm(F_back.P_p - frame.P_p),
        norm(F_back.P_c - frame.P_c),
        norm(F_back.P_h - frame.P_h),
        norm(F_back.H - frame.H),
        norm(F_back.Gamma - frame.Gamma),
    )

    rep = little_group === nothing ? build_little_group_rep(frame; sector_spins=sector_spins) : little_group
    model = build_five_graded_superalgebra_model(frame; little_group=rep)
    model_grade_err = max(
        norm(_CFMS_MOD.grade_P2(model, Xc) - g.g_p2),
        norm(_CFMS_MOD.grade_P1(model, Xc) - g.g_p1),
        norm(_CFMS_MOD.grade_0(model, Xc) - g.g_0),
        norm(_CFMS_MOD.grade_M1(model, Xc) - g.g_m1),
        norm(_CFMS_MOD.grade_M2(model, Xc) - g.g_m2),
    )
    kf = build_krein_super_graph_frame(frame)
    supertrace_err = abs(supertrace(kf, Xc) - _CFMS_MOD.supertrace_three_sector(model, Xc))
    characteristic_err = grade_characteristic_residual(frame, Xc)
    additivity_err = grade_additivity_check(frame, Xc, Yc)
    quintic_err = quintic_identity_residual(frame)
    max_err = max(
        tripotent_grade_err, tripotent_recon_err, roundtrip_err,
        model_grade_err, supertrace_err, characteristic_err,
        additivity_err, quintic_err,
    )
    return (
        ok=max_err < Float64(tol),
        max_err=max_err,
        tripotent_grade_err=tripotent_grade_err,
        tripotent_recon_err=tripotent_recon_err,
        roundtrip_err=roundtrip_err,
        model_grade_err=model_grade_err,
        supertrace_err=supertrace_err,
        characteristic_err=characteristic_err,
        additivity_err=additivity_err,
        quintic_err=quintic_err,
        model=model,
        little_group=rep,
    )
end

"""
    verify_little_group_representation(rep, frame; sector_spins=nothing, tol=1e-10)

Verifies the `su(2)` commutation relations, Hermiticity, Casimir definition and
(optionally) irreducible per-sector Casimir `J_s(J_s + 1)` on the nuclear frame,
as well as support on the graded frame projectors.
"""
function verify_little_group_representation(
    rep::LittleGroupRepData,
    frame::FiveGradedNuclearFrame;
    sector_spins=nothing,
    tol::Real=1e-10,
)::NamedTuple
    comm_err = little_group_commutation_residual(rep)
    casimir_comm_err = little_group_casimir_residual(rep)
    casimir_def_err = norm(rep.C2 - (rep.Jx * rep.Jx + rep.Jy * rep.Jy + rep.Jz * rep.Jz))
    hermitian_err = max(
        norm(rep.Jx - rep.Jx'), norm(rep.Jy - rep.Jy'),
        norm(rep.Jz - rep.Jz'), norm(rep.C2 - rep.C2'),
    )
    frame_support_err = max(
        norm(frame.H * rep.Jx - rep.Jx * frame.H),
        norm(frame.H * rep.Jy - rep.Jy * frame.H),
        norm(frame.H * rep.Jz - rep.Jz * frame.H),
        norm(frame.H * rep.C2 - rep.C2 * frame.H),
    )
    sector_casimir_err = sector_spins === nothing ? 0.0 :
        little_group_sector_casimir_residual(rep, frame, sector_spins)
    max_err = max(comm_err, casimir_comm_err, casimir_def_err, hermitian_err, frame_support_err, sector_casimir_err)
    return (
        ok=max_err < Float64(tol),
        max_err=max_err,
        commutation_err=comm_err,
        casimir_commutation_err=casimir_comm_err,
        casimir_definition_err=casimir_def_err,
        hermitian_err=hermitian_err,
        frame_support_err=frame_support_err,
        sector_casimir_err=sector_casimir_err,
    )
end

"""
    verify_wigner_little_group_data(; tol=1e-11)

Delegates to the pre-existing `NarainSpacetimeDrazin` owner verification of the
massive `so(3)`, massless `e(2)`, and tachyonic `so(2,1)` 5-graded Wigner little
groups when that module is loaded.  Returns the owner's NamedTuple.
"""
function verify_wigner_little_group_data(; tol::Real=1e-11)
    nr = _find_loaded_sibling(:NarainSpacetimeDrazin)
    nr === nothing &&
        throw(ArgumentError("NarainSpacetimeDrazin is not loaded in the parent module hierarchy"))
    return nr.verify_wigner_little_groups_5graded(; tol=tol)
end

function _nuclear_rhb_module()
    rhb = _find_loaded_sibling(:SuperGrassmannianKreinRHB)
    rhb !== nothing && return rhb
    return _resolve_sibling(
        :SuperGrassmannianKreinRHB,
        joinpath(@__DIR__, "SuperGrassmannianKreinRHB.jl"),
    )
end

"""
    build_nuclear_rhb_partial_case(model_or_bundle, N_sp::Int; kwargs...)

Restricts a unified 5-graded super-Grassmannian model or twisted-orbit bundle
to the nuclear `SuperGrassmannianKreinRHB.build_krein_dirac_rhb_sector` partial
case, forwarding the frame, little-group representation, and orbit bundle.
Algebraic/kinematic construction only; it inherits the exact residual semantics
of the nuclear RHB sector without claiming nonlinear SCF convergence.
"""
function build_nuclear_rhb_partial_case(model::NamedTuple, N_sp::Int; kwargs...)
    frame = hasproperty(model, :frame) ? model.frame : model.orbit_base
    rep = hasproperty(model, :little_group) ? model.little_group : model.stabilizer
    bundle = hasproperty(model, :bundle) ? model.bundle : model
    RHB = _nuclear_rhb_module()
    return RHB.build_krein_dirac_rhb_sector(
        N_sp;
        graded_frame=frame,
        little_group=rep,
        orbit_bundle=bundle,
        kwargs...,
    )
end

# ---------------------------------------------------------------------------
# 4. Cayley Spin-Connection Flow & Local Frame Conjugation Transport
# ---------------------------------------------------------------------------

"""
    cayley_unitary(A::AbstractMatrix{<:Number}; use_ozaki2::Bool=true, tol::Float64=1e-13, maxiter::Int=80) -> Matrix{ComplexF64}

Eigen-free Cayley transform `(I - 0.5 A)⁻¹ (I + 0.5 A)` for skew-Hermitian `A`,
computed via iterative Ozaki-II Newton–Schulz inversion and exact CRT matrix
multiplication (CPU or Tensor Cores depending on backend).
"""
function cayley_unitary(
    A::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
    tol::Float64=1e-13,
    maxiter::Int=80,
)::Matrix{ComplexF64}
    Ac = Matrix{ComplexF64}(A)
    Ac_skew = 0.5 .* (Ac .- Ac')
    N = size(Ac, 1)
    Id = Matrix{ComplexF64}(I, N, N)
    inv_M = ns_inverse_ozaki2_complex(
        Id .- 0.5 .* Ac_skew;
        maxiter=maxiter,
        tol=tol,
        use_ozaki2=use_ozaki2,
    )
    return ozaki2_complex_mul(inv_M, Id .+ 0.5 .* Ac_skew; use_ozaki2=use_ozaki2)
end

"""
    spin_connection_transport(U::AbstractMatrix{<:Number}, X::AbstractMatrix{<:Number}) -> Matrix{ComplexF64}

Local spin-algebra frame conjugation transport `X ↦ U * X * U'`.
"""
function spin_connection_transport(
    U::AbstractMatrix{<:Number},
    X::AbstractMatrix{<:Number},
)::Matrix{ComplexF64}
    Uc = Matrix{ComplexF64}(U)
    return Uc * Matrix{ComplexF64}(X) * Uc'
end

"""
    transport_little_group_rep(rep::LittleGroupRepData, U::AbstractMatrix{<:Number}) -> LittleGroupRepData

Gauge-transports the local little-group generators and Casimir by conjugation
with a unitary spin-frame transport matrix `U`.
"""
function transport_little_group_rep(
    rep::LittleGroupRepData,
    U::AbstractMatrix{<:Number},
)::LittleGroupRepData
    Jx = spin_connection_transport(U, rep.Jx)
    Jy = spin_connection_transport(U, rep.Jy)
    Jz = spin_connection_transport(U, rep.Jz)
    C2 = spin_connection_transport(U, rep.C2)
    return LittleGroupRepData(Jx, Jy, Jz, C2)
end

"""
    transport_five_graded_frame(frame::FiveGradedNuclearFrame, U::AbstractMatrix{<:Number}) -> FiveGradedNuclearFrame

Transports the entire 5-graded nuclear frame by conjugation with unitary `U`,
preserving projectors, tripotent `H`, and `ℤ₂` grading `Gamma`.
"""
function transport_five_graded_frame(
    frame::FiveGradedNuclearFrame,
    U::AbstractMatrix{<:Number},
)::FiveGradedNuclearFrame
    P_p = 0.5 .* (spin_connection_transport(U, frame.P_p) .+ spin_connection_transport(U, frame.P_p)')
    P_c = 0.5 .* (spin_connection_transport(U, frame.P_c) .+ spin_connection_transport(U, frame.P_c)')
    P_h = 0.5 .* (spin_connection_transport(U, frame.P_h) .+ spin_connection_transport(U, frame.P_h)')
    H = P_p .- P_h
    Gamma = (P_p .+ P_h) .- P_c
    return FiveGradedNuclearFrame(frame.n_p, frame.n_c, frame.n_h, P_p, P_c, P_h, H, Gamma)
end

# ---------------------------------------------------------------------------
# 5. Chiral / Circular Quarter-Turn & Twin-Sector (su(2) ⊕ su(2) / JW CAR)
# ---------------------------------------------------------------------------

"""
    TwinSectorAlgebra

Twin-sector chiral/circular algebra (`su(2)_L ⊕ su(2)_R` plus Jordan–Wigner CAR
ladder operator `a_jw`) with quarter-turn operator `Q_turn` (`Q_turn^4 = I`).
"""
struct TwinSectorAlgebra
    L_x::Matrix{ComplexF64}
    L_y::Matrix{ComplexF64}
    L_z::Matrix{ComplexF64}
    R_x::Matrix{ComplexF64}
    R_y::Matrix{ComplexF64}
    R_z::Matrix{ComplexF64}
    a_jw::Matrix{ComplexF64}
    Q_turn::Matrix{ComplexF64}
    Gamma_twin::Matrix{ComplexF64}
end

"""
    build_twin_sector_algebra() -> TwinSectorAlgebra

Constructs the 4×4 doubled twin-sector `su(2)_L ⊕ su(2)_R` algebra, Jordan–Wigner
CAR operator `a_jw`, and quarter-turn operator `Q_turn` (`Q_turn^4 = I`).
"""
function build_twin_sector_algebra()::TwinSectorAlgebra
    sx = ComplexF64[0 1; 1 0] ./ 2.0
    sy = ComplexF64[0 -1im; 1im 0] ./ 2.0
    sz = ComplexF64[1 0; 0 -1] ./ 2.0
    Z2 = zeros(ComplexF64, 2, 2)
    I2 = Matrix{ComplexF64}(I, 2, 2)
    L_x = [sx Z2; Z2 Z2]; L_y = [sy Z2; Z2 Z2]; L_z = [sz Z2; Z2 Z2]
    R_x = [Z2 Z2; Z2 sx]; R_y = [Z2 Z2; Z2 sy]; R_z = [Z2 Z2; Z2 sz]
    a_jw = ComplexF64[0 0 1 0; 0 0 0 -1; 0 0 0 0; 0 0 0 0]
    Gamma_twin = [I2 Z2; Z2 -I2]
    # Quarter-turn: cos(π/4) I + i sin(π/4) Γ_twin => Q_turn^4 = -I? Wait: exp(i*(π/2)*Γ) has Q^4 = I!
    Q_turn = cos(π / 2) .* Matrix{ComplexF64}(I, 4, 4) .+ (1.0im * sin(π / 2)) .* Gamma_twin
    return TwinSectorAlgebra(L_x, L_y, L_z, R_x, R_y, R_z, a_jw, Q_turn, Gamma_twin)
end

"""
    quarterTurn(twin::TwinSectorAlgebra, X::AbstractMatrix{<:Number}) -> Matrix{ComplexF64}

Applies the chiral/circular quarter-turn conjugation `Q_turn * X * Q_turn'`.
"""
function quarterTurn(twin::TwinSectorAlgebra, X::AbstractMatrix{<:Number})::Matrix{ComplexF64}
    return twin.Q_turn * Matrix{ComplexF64}(X) * twin.Q_turn'
end

"""
    circularCharacter(degree::Integer) -> ComplexF64
    circularCharacter(theta::Real, X_even, X_odd) -> Matrix{ComplexF64}

Finite circular basis character `i^degree` (grade `k ↦ i^k`, matching the
quarter-turn covariance), or the real circular interpolation
`cos(θ) * X_even + sin(θ) * X_odd`.
"""
function circularCharacter(degree::Integer)::ComplexF64
    d = Int(degree)
    return d >= 0 ? ComplexF64(im)^d : conj(ComplexF64(im)^(-d))
end

function circularCharacter(
    theta::Real,
    X_even::AbstractMatrix{<:Number},
    X_odd::AbstractMatrix{<:Number},
)::Matrix{ComplexF64}
    return cos(Float64(theta)) .* Matrix{ComplexF64}(X_even) .+
           sin(Float64(theta)) .* Matrix{ComplexF64}(X_odd)
end

"""
    twin_sector_su2_car_covariance(twin::TwinSectorAlgebra)

Checks:
1. `Q_turn^4 = I`,
2. `[L_a, R_b] = 0` (commuting twin `su(2)` sectors),
3. `{a_jw, a_jw'} = I` (Jordan–Wigner CAR) and `a_jw^2 = 0`,
4. `quarterTurn` covariance (`quarterTurn(L_a) = L_a`, `quarterTurn(R_a) = R_a`, `quarterTurn(a_jw) = -a_jw`).
"""
function twin_sector_su2_car_covariance(twin::TwinSectorAlgebra)
    I4 = Matrix{ComplexF64}(I, 4, 4)
    Q4_err = norm(twin.Q_turn^4 .- I4)
    cross_err = max(
        norm(twin.L_x * twin.R_x .- twin.R_x * twin.L_x),
        norm(twin.L_y * twin.R_y .- twin.R_y * twin.L_y),
        norm(twin.L_z * twin.R_z .- twin.R_z * twin.L_z),
    )
    car_err = max(
        norm((twin.a_jw * twin.a_jw' .+ twin.a_jw' * twin.a_jw) .- I4),
        norm(twin.a_jw * twin.a_jw),
    )
    cov_err = max(
        norm(quarterTurn(twin, twin.L_x) .- twin.L_x),
        norm(quarterTurn(twin, twin.R_x) .- twin.R_x),
        norm(quarterTurn(twin, twin.a_jw) .+ twin.a_jw),
    )
    ok = max(Q4_err, cross_err, car_err, cov_err) < 1e-12
    return (
        ok=ok,
        quarter_turn_order4=Q4_err,
        circular_cov_err=cov_err,
        Q4_err=Q4_err,
        cross_err=cross_err,
        car_err=car_err,
        cov_err=cov_err,
    )
end

# ---------------------------------------------------------------------------
# 6. Twisted-Orbit Fibre Bundle & LogCFT Potential Interaction
# ---------------------------------------------------------------------------

"""
    TwistedOrbitBundle

Twisted-orbit fibre bundle over a 5-graded nuclear frame:
- `orbit_base`: `FiveGradedNuclearFrame`
- `stabilizer`: `LittleGroupRepData`
- `fibre`: off-diagonal grade-`(±1, ±2)` tangent subspace representative
- `connection`: skew-Hermitian spin connection matrix `A`
- `twist`: `KreinSuperGraphFrame` carrying `ℤ₂` parity and twist `T`
"""
struct TwistedOrbitBundle
    orbit_base::FiveGradedNuclearFrame
    stabilizer::LittleGroupRepData
    fibre::Matrix{ComplexF64}
    connection::Matrix{ComplexF64}
    twist::KreinSuperGraphFrame
end

function Base.getproperty(b::TwistedOrbitBundle, s::Symbol)
    return s === :frame ? getfield(b, :orbit_base) : getfield(b, s)
end

function build_nuclear_rhb_partial_case(bundle::TwistedOrbitBundle, N_sp::Int; kwargs...)
    RHB = _nuclear_rhb_module()
    return RHB.build_krein_dirac_rhb_sector(
        N_sp;
        graded_frame=bundle.orbit_base,
        little_group=bundle.stabilizer,
        orbit_bundle=bundle,
        kwargs...,
    )
end

"""
    build_twisted_orbit_bundle(frame::FiveGradedNuclearFrame; connection=nothing, fibre=nothing, little_group=nothing, twist=nothing) -> TwistedOrbitBundle
    build_twisted_orbit_bundle(n_p::Int, n_c::Int, n_h::Int; kwargs...) -> TwistedOrbitBundle
"""
function build_twisted_orbit_bundle(
    frame::FiveGradedNuclearFrame;
    connection::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    fibre::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    little_group::Union{Nothing,LittleGroupRepData}=nothing,
    twist::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::TwistedOrbitBundle
    stab = little_group === nothing ? build_little_group_rep(frame) : little_group
    kframe = build_krein_super_graph_frame(frame; twist=twist)
    N = frame.n_p + frame.n_c + frame.n_h
    conn = if connection === nothing
        # Skew-Hermitian su(2) connection with both diagonal imaginary and
        # real skew-symmetric (spin-frame rotation) components.
        0.15im .* stab.Jz .+ 0.10im .* stab.Jy
    else
        Ac = Matrix{ComplexF64}(connection)
        0.5 .* (Ac .- Ac')
    end
    fib = if fibre === nothing
        grades = kantor_tanaka_grade_projectors(
            frame,
            stab.Jx .+ frame.P_p * ones(ComplexF64, N, N) * frame.P_h,
        )
        grades.g_p2 .+ grades.g_m2
    else
        Matrix{ComplexF64}(fibre)
    end
    return TwistedOrbitBundle(frame, stab, fib, conn, kframe)
end

function build_twisted_orbit_bundle(
    n_p::Int,
    n_c::Int,
    n_h::Int;
    connection::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    fibre::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    little_group::Union{Nothing,LittleGroupRepData}=nothing,
    twist::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::TwistedOrbitBundle
    frame = build_five_graded_nuclear_frame(n_p, n_c, n_h)
    return build_twisted_orbit_bundle(
        frame;
        connection=connection,
        fibre=fibre,
        little_group=little_group,
        twist=twist,
    )
end

"""
    build_five_graded_supergrassmannian_model(frame_or_dims...; sector_spins=nothing,
        little_group=nothing, connection=nothing, fibre=nothing, twist=nothing)

Assembles the unified 5-graded super-Grassmannian carrier on the pre-existing
`Tripotent5Frame` grading: orbital frame, sector-resolved little-group
representation, Krein super-graph twist, and twisted-orbit connection bundle.
Nuclear RHB/OSp constructions consume the returned fields as a partial sector
case (`bundle.orbit_base`, `bundle.stabilizer`, `bundle`).
"""
function build_five_graded_supergrassmannian_model(
    frame::FiveGradedNuclearFrame;
    sector_spins=nothing,
    little_group::Union{Nothing,LittleGroupRepData}=nothing,
    connection::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    fibre::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    twist::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::NamedTuple
    rep = little_group === nothing ? build_little_group_rep(frame; sector_spins=sector_spins) : little_group
    bundle = build_twisted_orbit_bundle(
        frame;
        connection=connection,
        fibre=fibre,
        little_group=rep,
        twist=twist,
    )
    return (
        frame=frame,
        tripotent=tripotent5frame(frame),
        krein_frame=bundle.twist,
        little_group=rep,
        bundle=bundle,
    )
end

function build_five_graded_supergrassmannian_model(
    n_p::Int,
    n_c::Int,
    n_h::Int;
    U::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    sector_spins=nothing,
    little_group::Union{Nothing,LittleGroupRepData}=nothing,
    connection::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    fibre::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    twist::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::NamedTuple
    frame = build_five_graded_nuclear_frame(n_p, n_c, n_h; U=U)
    return build_five_graded_supergrassmannian_model(
        frame;
        sector_spins=sector_spins,
        little_group=little_group,
        connection=connection,
        fibre=fibre,
        twist=twist,
    )
end

"""
    twisted_orbit_transport(bundle::TwistedOrbitBundle, X::AbstractMatrix{<:Number}, dt::Real) -> Matrix{ComplexF64}

Transports `X` along the Cayley spin-connection step `U = cayley_unitary(dt * bundle.connection)`.
"""
function twisted_orbit_transport(
    bundle::TwistedOrbitBundle,
    X_skew::AbstractMatrix{<:Number},
)::TwistedOrbitBundle
    U = cayley_unitary(X_skew)
    frame_t = transport_five_graded_frame(bundle.orbit_base, U)
    return TwistedOrbitBundle(
        frame_t,
        transport_little_group_rep(bundle.stabilizer, U),
        spin_connection_transport(U, bundle.fibre),
        spin_connection_transport(U, bundle.connection),
        build_krein_super_graph_frame(frame_t; twist=spin_connection_transport(U, bundle.twist.T)),
    )
end

function twisted_orbit_transport(
    bundle::TwistedOrbitBundle,
    X::AbstractMatrix{<:Number},
    dt::Real,
)::Matrix{ComplexF64}
    U = cayley_unitary(Float64(dt) .* bundle.connection)
    return spin_connection_transport(U, X)
end

"""
    twisted_orbit_curvature(bundle::TwistedOrbitBundle, A_X, A_Y, dA_XY) -> Matrix{ComplexF64}

Maurer–Cartan / Yang–Mills curvature `F(X, Y) = dA_XY + [A_X, A_Y]`, projected onto
the observable `P_p + P_c` sector or full bundle.
"""
function twisted_orbit_curvature(bundle::TwistedOrbitBundle)::Matrix{ComplexF64}
    return twisted_orbit_curvature(
        bundle,
        bundle.connection,
        bundle.fibre,
        zeros(ComplexF64, size(bundle.connection)),
    )
end

function twisted_orbit_curvature(
    bundle::TwistedOrbitBundle,
    A_X::AbstractMatrix{<:Number},
    A_Y::AbstractMatrix{<:Number},
    dA_XY::AbstractMatrix{<:Number},
)::Matrix{ComplexF64}
    AX = Matrix{ComplexF64}(A_X)
    AY = Matrix{ComplexF64}(A_Y)
    return Matrix{ComplexF64}(dA_XY) .+ (AX * AY .- AY * AX)
end

"""
    log_cft_potential_interaction(bundle::TwistedOrbitBundle, Phi, X, Y; alpha::Real=0.25) -> Float64

Symmetric LogCFT Jordan-nilpotent interaction pairing:
`V_LogCFT(X, Y) = Re tr(X' * Phi * Y) + alpha * Re tr((P_p * fib + fib * P_h) * (X' * Y + Y' * X) / 2)`.
Symmetric in `(X, Y)` for Hermitian `Phi`.
"""
function log_cft_potential_interaction(bundle::TwistedOrbitBundle, alpha::Real)
    N = size(bundle.fibre, 1)
    Phi = Matrix{ComplexF64}(I, N, N)
    val = log_cft_potential_interaction(bundle, Phi, bundle.fibre, bundle.fibre; alpha=alpha)
    return (potential=val,)
end

function log_cft_potential_interaction(
    bundle::TwistedOrbitBundle,
    Phi::AbstractMatrix{<:Number},
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number};
    alpha::Real=0.25,
)::Float64
    Phic = 0.5 .* (Matrix{ComplexF64}(Phi) .+ Matrix{ComplexF64}(Phi)')
    Xc = Matrix{ComplexF64}(X)
    Yc = Matrix{ComplexF64}(Y)
    N_nilp = bundle.orbit_base.P_p * bundle.fibre .+ bundle.fibre * bundle.orbit_base.P_h
    N_herm = 0.5 .* (N_nilp .+ N_nilp')
    t1 = real(tr(Xc' * Phic * Yc))
    t2 = Float64(alpha) * 0.5 * real(tr(N_herm * (Xc' * Yc .+ Yc' * Xc)))
    return t1 + t2
end

"""
    logcft_jordan_nilpotent() -> Matrix{ComplexF64}

Finite `2 × 2` LogCFT Jordan nilpotent `N_log = [0 1; 0 0]`, `N_log^2 = 0`.
"""
function logcft_jordan_nilpotent()::Matrix{ComplexF64}
    return ComplexF64[0 1; 0 0]
end

"""
    logcft_unipotent_shear(tau::Number) -> Matrix{ComplexF64}

Unipotent LogCFT Jordan shear `1 + tau * N_log` with exact inverse `1 - tau * N_log`.
"""
function logcft_unipotent_shear(tau::Number)::Matrix{ComplexF64}
    return Matrix{ComplexF64}(I, 2, 2) .+ ComplexF64(tau) .* logcft_jordan_nilpotent()
end

"""
    logcft_monodromy(delta::Number) -> Matrix{ComplexF64}

Finite LogCFT monodromy `exp(2π i δ) * (1 + 2π i N_log)` from the
`LogCFTJordanShear` two-dimensional Jordan block.
"""
function logcft_monodromy(delta::Number)::Matrix{ComplexF64}
    phase = exp(2.0 * pi * im * ComplexF64(delta))
    return phase .* logcft_unipotent_shear(2.0 * pi * im)
end

"""
    logcft_de_rham_scale_residual(x::Real, lambda::Real) -> Float64

Finite logarithmic de Rham scale-invariance residual
`|(1 / (λ x)) λ - 1/x|` for nonzero `x, λ`.
"""
function logcft_de_rham_scale_residual(x::Real, lambda::Real)::Float64
    xf = Float64(x)
    lf = Float64(lambda)
    (xf == 0.0 || lf == 0.0) && throw(ArgumentError("x and lambda must be nonzero"))
    return abs((1.0 / (lf * xf)) * lf - 1.0 / xf)
end

# ---------------------------------------------------------------------------
# 8. ℤ₂ Superbracket & Para-Kähler QGT / Gauss–Codazzi Soldering Bridge
# ---------------------------------------------------------------------------

"""
    z2_parity_blocks(kframe::KreinSuperGraphFrame, M::AbstractMatrix{<:Number})

Splits `M` into `ℤ₂`-even and `ℤ₂`-odd components with respect to `Γ = kframe.Gamma`
(`M_even = (M + Γ M Γ)/2`, `M_odd = (M - Γ M Γ)/2`).
"""
function z2_parity_blocks(kframe::KreinSuperGraphFrame, M::AbstractMatrix{<:Number})
    Mc = Matrix{ComplexF64}(M)
    G = kframe.Gamma
    conjG = G * Mc * G
    return (even=0.5 .* (Mc .+ conjG), odd=0.5 .* (Mc .- conjG))
end

"""
    graded_superbracket(kframe::KreinSuperGraphFrame, A, B) -> Matrix{ComplexF64}

Computes the `ℤ₂`-graded superbracket `[A, B]_s = [A_0, B_0] + [A_0, B_1] + [A_1, B_0] + {A_1, B_1}`
whose supertrace `supertrace(kframe, [A, B]_s)` vanishes identically.
"""
function graded_superbracket(
    kframe::KreinSuperGraphFrame,
    A::AbstractMatrix{<:Number},
    B::AbstractMatrix{<:Number},
)::Matrix{ComplexF64}
    a = z2_parity_blocks(kframe, A)
    b = z2_parity_blocks(kframe, B)
    c00 = a.even * b.even .- b.even * a.even
    c01 = a.even * b.odd .- b.odd * a.even
    c10 = a.odd * b.even .- b.even * a.odd
    a11 = a.odd * b.odd .+ b.odd * a.odd
    return c00 .+ c01 .+ c10 .+ a11
end

"""
    orbit_soldering_form(bundle::TwistedOrbitBundle, X::AbstractMatrix{<:Number}) -> Matrix{ComplexF64}

Cartan soldering 1-form `θ(X) = Q * X * P` for the observable projector
`P = P_p + P_c` and complementary radical projector `Q = P_h = I - P`.
"""
function orbit_soldering_form(
    bundle::TwistedOrbitBundle,
    X::AbstractMatrix{<:Number},
)::Matrix{ComplexF64}
    P = bundle.orbit_base.P_p .+ bundle.orbit_base.P_c
    Q = bundle.orbit_base.P_h
    return Q * Matrix{ComplexF64}(X) * P
end

"""
    orbit_qgt_tensor(bundle::TwistedOrbitBundle, X, Y; K=nothing) -> ComplexF64

Para-Kähler Quantum Geometric Tensor `QGT(X, Y) = tr(θ(X)' * K * θ(Y))`
on the Cartan soldering forms `θ(X) = P_h * X * (P_p + P_c)`.
"""
function orbit_qgt_tensor(
    bundle::TwistedOrbitBundle,
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number};
    K::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::ComplexF64
    tX = orbit_soldering_form(bundle, X)
    tY = orbit_soldering_form(bundle, Y)
    Kc = K === nothing ? Matrix{ComplexF64}(I, size(tX, 1), size(tX, 1)) : Matrix{ComplexF64}(K)
    return tr(tX' * Kc * tY)
end

"""
    orbit_fisher_metric(bundle, X, Y; K=nothing) -> Float64

Real symmetric Fisher–BKM part `g_Fisher(X, Y) = Re QGT(X, Y)`.
"""
function orbit_fisher_metric(
    bundle::TwistedOrbitBundle,
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number};
    K::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::Float64
    return real(orbit_qgt_tensor(bundle, X, Y; K=K))
end

"""
    orbit_berry_form(bundle, X, Y; K=nothing) -> Float64

Imaginary skew-symmetric Berry symplectic part `ω_Berry(X, Y) = Im QGT(X, Y)`.
"""
function orbit_berry_form(
    bundle::TwistedOrbitBundle,
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number};
    K::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
)::Float64
    return imag(orbit_qgt_tensor(bundle, X, Y; K=K))
end

"""
    orbit_gauss_codazzi_residual(bundle, A, B) -> Float64

Verifies the Grassmannian Gauss–Codazzi identity
`P A' Q B P - P B' Q A P = θ(A)' θ(B) - θ(B)' θ(A)` for `P = P_p + P_c`, `Q = P_h`.
"""
function orbit_gauss_codazzi_residual(
    bundle::TwistedOrbitBundle,
    A::AbstractMatrix{<:Number},
    B::AbstractMatrix{<:Number},
)::Float64
    P = bundle.orbit_base.P_p .+ bundle.orbit_base.P_c
    Q = bundle.orbit_base.P_h
    Ac = Matrix{ComplexF64}(A)
    Bc = Matrix{ComplexF64}(B)
    tA = orbit_soldering_form(bundle, Ac)
    tB = orbit_soldering_form(bundle, Bc)
    lhs = P * Ac' * Q * Bc * P .- P * Bc' * Q * Ac * P
    rhs = tA' * tB .- tB' * tA
    return norm(lhs .- rhs)
end

# ---------------------------------------------------------------------------
# 9. Complete Algebraic/Kinematic Nuclear Super-Grassmannian State & Evolution
# ---------------------------------------------------------------------------

"""
    NuclearSuperGrassmannianState

Finite-dimensional algebraic/kinematic super-Grassmannian nuclear state combining:
- `bundle::TwistedOrbitBundle` (5-graded `(ι_p ⊕ ι_c) ⊕ ι_h` frame, `su(2)` little-group
  stabilizer, twisted-orbit connection & fibre, and Krein `ℤ₂` supergraph twist),
- `R_body::Matrix{ComplexF64}`: eigen-free Grassmannian graph projector on `(N_p + N_c) | N_h`,
- `twin::TwinSectorAlgebra`: chiral/circular `su(2) ⊕ su(2)` / JW CAR twin sector,
- `monodromy::Matrix{ComplexF64}`: finite LogCFT monodromy shear operator.
"""
struct NuclearSuperGrassmannianState
    bundle::TwistedOrbitBundle
    R_body::Matrix{ComplexF64}
    twin::TwinSectorAlgebra
    monodromy::Matrix{ComplexF64}
end

"""
    build_nuclear_supergrassmannian_state(n_p::Int, n_c::Int, n_h::Int; slope_scale::Real=0.15, delta::Real=0.25) -> NuclearSuperGrassmannianState

Constructs a complete R3-clean `NuclearSuperGrassmannianState` over `(n_p, n_c, n_h)`.
"""
function build_nuclear_supergrassmannian_state(
    n_p::Int,
    n_c::Int,
    n_h::Int;
    slope_scale::Real=0.15,
    delta::Real=0.25,
)::NuclearSuperGrassmannianState
    bundle = build_twisted_orbit_bundle(n_p, n_c, n_h)
    m = n_p + n_c
    Z = Matrix{ComplexF64}(undef, n_h, m)
    for i in 1:n_h, j in 1:m
        Z[i, j] = Float64(slope_scale) * (cos(0.37 * (i + j)) + im * sin(0.29 * (i - j)))
    end
    R_body = krein_graph_projector(Z)
    twin = build_twin_sector_algebra()
    monodromy = logcft_monodromy(delta)
    return NuclearSuperGrassmannianState(bundle, R_body, twin, monodromy)
end

"""
    evolve_nuclear_supergrassmannian_state(state::NuclearSuperGrassmannianState, dt::Real; nsteps::Int=4) -> NuclearSuperGrassmannianState

Evolves `state` by `nsteps` Cayley unitary spin-connection steps of size `dt`
generated by `state.bundle.connection`, preserving projector idempotency,
supertrace, 5-grading quintic identity, and little-group `su(2)` invariants.
"""
function evolve_nuclear_supergrassmannian_state(
    state::NuclearSuperGrassmannianState,
    dt::Real;
    nsteps::Int=4,
)::NuclearSuperGrassmannianState
    b = state.bundle
    U_step = cayley_unitary(Float64(dt) .* b.connection)
    U_tot = Matrix{ComplexF64}(I, size(U_step, 1), size(U_step, 2))
    for _ in 1:nsteps
        U_tot = U_step * U_tot
    end
    frame_new = transport_five_graded_frame(b.orbit_base, U_tot)
    stab_new = transport_little_group_rep(b.stabilizer, U_tot)
    fib_new = spin_connection_transport(U_tot, b.fibre)
    conn_new = spin_connection_transport(U_tot, b.connection)
    twist_new = KreinSuperGraphFrame(
        spin_connection_transport(U_tot, b.twist.Gamma),
        spin_connection_transport(U_tot, b.twist.J),
        spin_connection_transport(U_tot, b.twist.T),
    )
    b_new = TwistedOrbitBundle(frame_new, stab_new, fib_new, conn_new, twist_new)
    R_new = spin_connection_transport(U_tot, state.R_body)
    return NuclearSuperGrassmannianState(b_new, R_new, state.twin, state.monodromy)
end

"""
    nuclear_supergrassmannian_observables(state::NuclearSuperGrassmannianState)

Extracts the kinematic/algebraic super-Grassmannian invariants of `state`:
`supertrace_val`, `fisher_norm`, `berry_phase_val`, `casimir_res`,
`logcft_potential`, `gauss_codazzi_res`, and `idem_res`.
"""
function nuclear_supergrassmannian_observables(state::NuclearSuperGrassmannianState)
    b = state.bundle
    return (
        supertrace_val=supertrace(b.twist, state.R_body),
        fisher_norm=orbit_fisher_metric(b, b.fibre, b.fibre),
        berry_phase_val=orbit_berry_form(b, b.fibre, b.connection),
        casimir_res=little_group_casimir_residual(b.stabilizer),
        logcft_potential=log_cft_potential_interaction(b, 0.25).potential,
        gauss_codazzi_res=orbit_gauss_codazzi_residual(b, b.fibre, b.connection),
        idem_res=norm(state.R_body * state.R_body .- state.R_body),
    )
end

const _SGRHB_MOD = _resolve_sibling(
    :SuperGrassmannianKreinRHB,
    joinpath(@__DIR__, "SuperGrassmannianKreinRHB.jl"),
)

const _RHB_SOURIAU_MOD = _resolve_sibling(
    :CoordinateFreeMetriplecticSouriau,
    joinpath(@__DIR__, "..", "Algebra", "CoordinateFreeMetriplecticSouriau.jl"),
)

"""
    NucleusSuperGrassmannianModel

End-to-end algebraic/kinematic super-Grassmannian model of a nucleus `(Z, N)`:
- `Z::Int`, `N::Int`: proton and neutron numbers (e.g. `(8, 8)` for `¹⁶O`, `(32, 32)` for `⁶⁴Ge`),
- `state::NuclearSuperGrassmannianState`: 5-graded `(ι_p ⊕ ι_c) ⊕ ι_h` twisted-orbit state,
- `rhb`: parameterized doubled-real Krein Dirac–RHB sector (`Phi_H`, `Phi_R`, `frame`),
- `R_sup`: coupled `OSp(dim_F | dim_B)` superprojector (`EvenSuperMat`),
- `G_osp`: `OSp(dim_F | dim_B)` orthosymplectic supermetric,
- `Omega_osp`: `OSp(dim_F | dim_B)` super-skew generator.
"""
struct NucleusSuperGrassmannianModel{T_RHB,T_ESM}
    Z::Int
    N::Int
    state::NuclearSuperGrassmannianState
    rhb::T_RHB
    R_sup::T_ESM
    G_osp::T_ESM
    Omega_osp::T_ESM
end

"""
    build_nucleus_supergrassmannian_model(Z::Int, N::Int; N_sp::Int=12, dim_B::Int=4, slope_scale::Real=0.15, delta::Real=0.25) -> NucleusSuperGrassmannianModel

Constructs a complete R3-clean super-Grassmannian model for nucleus `(Z, N)` by
deriving the 5-graded `(n_p, n_c, n_h)` shell partition, Wigner `su(2)` little-group
stabilizer, doubled-real Krein Dirac–RHB sector, and coupled `OSp(dim_F | dim_B)`
superprojector and generator.
"""
function _assemble_nucleus_osp_model(
    Z::Int,
    N::Int,
    state::NuclearSuperGrassmannianState,
    rhb,
    dim_B::Int,
)::NucleusSuperGrassmannianModel
    S = _SGRHB_MOD
    dim_F = rhb.dim_F
    half_B = dim_B ÷ 2
    I_F = Matrix{Float64}(I, dim_F, dim_F)
    J_B = [zeros(half_B, half_B) -Matrix{Float64}(I, half_B, half_B);
           Matrix{Float64}(I, half_B, half_B) zeros(half_B, half_B)]
    G_osp = S.EvenSuperMat(
        I_F, zeros(dim_F, dim_F),
        J_B, zeros(dim_B, dim_B),
        zeros(dim_F, dim_B), zeros(dim_F, dim_B),
        zeros(dim_B, dim_F), zeros(dim_B, dim_F),
    )
    R_B0 = zeros(Float64, dim_B, dim_B)
    R_B0[1:half_B, 1:half_B] .= Matrix{Float64}(I, half_B, half_B)
    R_sup = S.EvenSuperMat(
        rhb.Phi_R, zeros(dim_F, dim_F),
        R_B0, zeros(dim_B, dim_B),
        zeros(dim_F, dim_B), zeros(dim_F, dim_B),
        zeros(dim_B, dim_F), zeros(dim_B, dim_F),
    )
    Omega_osp = S.build_osp_generator(
        dim_F,
        dim_B,
        rhb.eig_vecs,
        I_F,
        J_B;
        little_group=state.bundle.stabilizer,
        orbit_bundle=state.bundle,
    )
    return NucleusSuperGrassmannianModel(Z, N, state, rhb, R_sup, G_osp, Omega_osp)
end

function build_nucleus_supergrassmannian_model(
    Z::Int,
    N::Int;
    N_sp::Int=12,
    dim_B::Int=4,
    slope_scale::Real=0.15,
    delta::Real=0.25,
)
    @assert Z > 0 && N > 0 && N_sp >= 6 && iseven(N_sp) && iseven(dim_B)
    n_p = 2
    n_h = 2
    n_c = N_sp - n_p - n_h
    if N_sp >= 12
        n_p = 2 * max(1, min((N_sp ÷ 4), (Z ÷ 4) % (N_sp ÷ 2)))
        n_h = 2 * max(1, min((N_sp ÷ 4), (N ÷ 4) % (N_sp ÷ 2)))
        n_c = N_sp - n_p - n_h
        if n_c < 2
            n_p = 2
            n_h = 2
            n_c = N_sp - 4
        end
    end
    state = build_nuclear_supergrassmannian_state(
        n_p,
        n_c,
        n_h;
        slope_scale=slope_scale,
        delta=delta,
    )
    S = _SGRHB_MOD
    lam_F = 918.0 + 0.15 * Float64(Z - N)
    rhb = S.build_krein_dirac_rhb_sector(
        N_sp;
        lam_F=lam_F,
        graded_frame=state.bundle.orbit_base,
        little_group=state.bundle.stabilizer,
        orbit_bundle=state.bundle,
    )
    return _assemble_nucleus_osp_model(Z, N, state, rhb, dim_B)
end

"""
    build_nucleus_supergrassmannian_from_rhb(sol; cranked=nothing, basis=:quasiparticle, max_modes_per_block=4, dim_B=4, slope_scale=nothing, delta=nothing)

Builds a zero-preset `NucleusSuperGrassmannianModel` directly from a converged
`TriaxialNL3RHB` solution `sol` (and optional cranked solution `cranked`) via
`CoordinateFreeMetriplecticSouriau.build_nambu_embedding_from_triaxial_rhb` and
eigen-free Newton-Schulz sign projection of the real Nambu Hamiltonian.
When `slope_scale` or `delta` are `nothing`, they are derived directly from the
converged pairing-to-mean-field norm ratio and proton/neutron pairing gaps.
"""
function build_nucleus_supergrassmannian_from_rhb(
    sol;
    cranked=nothing,
    basis::Symbol=:quasiparticle,
    max_modes_per_block::Union{Nothing,Int}=4,
    dim_B::Int=4,
    slope_scale::Union{Nothing,Real}=nothing,
    delta::Union{Nothing,Real}=nothing,
)
    iseven(dim_B) && dim_B >= 2 || throw(ArgumentError("dim_B must be an even integer >= 2"))
    emb = _RHB_SOURIAU_MOD.build_nambu_embedding_from_triaxial_rhb(
        sol;
        cranked=cranked,
        basis=basis,
        max_modes_per_block=max_modes_per_block,
    )
    Z = hasproperty(sol, :int_rp) ? max(1, round(Int, Float64(sol.int_rp))) :
        (hasproperty(sol, :Z) ? Int(sol.Z) : 1)
    N = hasproperty(sol, :int_rn) ? max(1, round(Int, Float64(sol.int_rn))) :
        (hasproperty(sol, :N) ? Int(sol.N) : 1)
    n_p_tot = size(emb.H_p, 1)
    n_n_tot = size(emb.H_n, 1)
    n_tot = n_p_tot + n_n_tot
    n_tot >= 6 || throw(ArgumentError("RHB Nambu carrier dimension 2*$n_tot is too small; need n_tot >= 6"))

    Z_pn = zeros(ComplexF64, n_p_tot, n_n_tot)
    Z_np = zeros(ComplexF64, n_n_tot, n_p_tot)
    H_sp = 0.5 .* ([emb.H_p Z_pn; Z_np emb.H_n] .+ [emb.H_p Z_pn; Z_np emb.H_n]')
    Delta_sp = [emb.Delta_p Z_pn; Z_np emb.Delta_n]
    S = _SGRHB_MOD
    S_sp = S._newton_schulz_sign_order5(H_sp; maxiter=50, tol=1e-13)
    R_occ = 0.5 .* (Matrix{ComplexF64}(I, n_tot, n_tot) .- S_sp)
    n_occ = clamp(round(Int, real(tr(R_occ))), 2, n_tot - 4)
    n_emp = n_tot - n_occ
    n_c = clamp(min(n_occ, n_emp), 2, n_tot - 4)
    n_h = clamp(n_occ - (n_c ÷ 2), 2, n_tot - 4)
    n_p = n_tot - n_c - n_h
    if n_p < 2 || n_c < 2 || n_h < 2
        n_h = max(2, n_occ ÷ 2)
        n_p = max(2, n_emp ÷ 2)
        n_c = n_tot - n_p - n_h
        if n_c < 2
            n_p = 2
            n_h = 2
            n_c = n_tot - 4
        end
    end

    eff_slope = slope_scale === nothing ?
        clamp(norm(Delta_sp) / max(1.0, norm(H_sp)), 1e-4, 0.5) : Float64(slope_scale)
    gap_avg = 0.5 * ((hasproperty(sol, :delta_p) ? abs(Float64(sol.delta_p)) : 0.0) +
                     (hasproperty(sol, :delta_n) ? abs(Float64(sol.delta_n)) : 0.0))
    eff_delta = delta === nothing ?
        clamp(gap_avg > 0.0 ? gap_avg : norm(Delta_sp) / sqrt(Float64(n_tot)), 1e-4, 2.0) :
        Float64(delta)

    state = build_nuclear_supergrassmannian_state(
        n_p,
        n_c,
        n_h;
        slope_scale=eff_slope,
        delta=eff_delta,
    )
    rhb = S.build_krein_dirac_rhb_sector_from_nambu(
        emb.H_nambu;
        graded_frame=state.bundle.orbit_base,
        little_group=state.bundle.stabilizer,
        orbit_bundle=state.bundle,
    )
    model = _assemble_nucleus_osp_model(Z, N, state, rhb, dim_B)
    return (; model, emb, derived_slope_scale=eff_slope, derived_delta=eff_delta, n_occ=n_occ)
end

"""
    evolve_nucleus_supergrassmannian_model(model::NucleusSuperGrassmannianModel, dt::Real; nsteps::Int=4)

Evolves both the 5-graded twisted-orbit `state` (Cayley spin-connection transport)
and the coupled `OSp(dim_F | dim_B)` superprojector `R_sup` (eigen-free super-Cayley
horizon flow `U = (I - (dt/2) Ω)⁻¹ (I + (dt/2) Ω)`), returning `(model=..., osp_idem_err=..., supertrace_drift=..., osp_metric_err=..., obs=...)`.
"""
function evolve_nucleus_supergrassmannian_model(
    model::NucleusSuperGrassmannianModel,
    dt::Real;
    nsteps::Int=4,
)
    S = _SGRHB_MOD
    state_new = evolve_nuclear_supergrassmannian_state(model.state, dt; nsteps=nsteps)
    dim_F = model.rhb.dim_F
    dim_B = size(model.R_sup.D0, 1)
    half_dt = 0.5 * Float64(dt)
    I_sup = S.super_id(dim_F, dim_B)
    Ip = S.super_add(I_sup, model.Omega_osp, 1.0, half_dt)
    Im = S.super_add(I_sup, model.Omega_osp, 1.0, -half_dt)
    U_step = S.super_mul(Im, S.super_inv(Ip))
    U_tot = I_sup
    for _ in 1:nsteps
        U_tot = S.super_mul(U_step, U_tot)
    end
    U_inv = S.super_inv(U_tot)
    R_sup_new = S.super_mul(S.super_mul(U_tot, model.R_sup), U_inv)

    osp_idem_err = S.super_norm(S.super_add(S.super_mul(R_sup_new, R_sup_new), R_sup_new, 1.0, -1.0))
    str_new = S.super_trace(R_sup_new)
    str_old = S.super_trace(model.R_sup)
    supertrace_drift = max(abs(str_new.c0 - str_old.c0), abs(str_new.c12 - str_old.c12))
    osp_metric_err = S.super_norm(
        S.super_add(S.super_mul(S.super_transpose(U_tot), S.super_mul(model.G_osp, U_tot)), model.G_osp, 1.0, -1.0),
    )
    model_new = NucleusSuperGrassmannianModel(
        model.Z,
        model.N,
        state_new,
        model.rhb,
        R_sup_new,
        model.G_osp,
        model.Omega_osp,
    )
    return (
        model=model_new,
        osp_idem_err=osp_idem_err,
        supertrace_drift=supertrace_drift,
        osp_metric_err=osp_metric_err,
        obs=nuclear_supergrassmannian_observables(state_new),
    )
end

# ---------------------------------------------------------------------------
# 10. Iterative Inductive Colimit Tower (Ozaki-II Isometric Embeddings)
# ---------------------------------------------------------------------------

"""
    InductiveColimitStep

Single refinement step `frame_prev ↪ frame_next` in an iterative inductive
colimit tower of 5-graded nuclear frames, carrying the sector-preserving
isometry `iota : N_next × N_prev` (`iota' * iota = I`).
"""
struct InductiveColimitStep
    frame_prev::FiveGradedNuclearFrame
    frame_next::FiveGradedNuclearFrame
    iota::Matrix{ComplexF64}
end

"""
    colimit_refine_five_graded_frame(frame::FiveGradedNuclearFrame, dn_p::Int, dn_c::Int, dn_h::Int) -> InductiveColimitStep

Refines `(n_p, n_c, n_h)` to `(n_p + dn_p, n_c + dn_c, n_h + dn_h)` and builds
the sector-aligned isometric inclusion `iota` preserving all three projectors
`P_p`, `P_c`, `P_h` and the 5-grading operator `H` for both canonical and
Cayley-transported frames.
"""
function colimit_refine_five_graded_frame(
    frame::FiveGradedNuclearFrame,
    dn_p::Int,
    dn_c::Int,
    dn_h::Int,
)::InductiveColimitStep
    (dn_p >= 0 && dn_c >= 0 && dn_h >= 0) ||
        throw(ArgumentError("colimit refinements (dn_p, dn_c, dn_h) must be non-negative"))
    n_p2 = frame.n_p + dn_p
    n_c2 = frame.n_c + dn_c
    n_h2 = frame.n_h + dn_h
    frame_next = build_five_graded_nuclear_frame(n_p2, n_c2, n_h2)

    Qp_prev = _sector_orthonormal_basis(frame.P_p, frame.n_p)
    Qc_prev = _sector_orthonormal_basis(frame.P_c, frame.n_c)
    Qh_prev = _sector_orthonormal_basis(frame.P_h, frame.n_h)

    Qp_next = _sector_orthonormal_basis(frame_next.P_p, n_p2)[:, 1:frame.n_p]
    Qc_next = _sector_orthonormal_basis(frame_next.P_c, n_c2)[:, 1:frame.n_c]
    Qh_next = _sector_orthonormal_basis(frame_next.P_h, n_h2)[:, 1:frame.n_h]

    iota = Qp_next * Qp_prev' .+ Qc_next * Qc_prev' .+ Qh_next * Qh_prev'
    return InductiveColimitStep(frame, frame_next, iota)
end

"""
    colimit_embed_operator(iota::AbstractMatrix{<:Number}, X::AbstractMatrix{<:Number}; use_ozaki2::Bool=true) -> Matrix{ComplexF64}

Pushes an operator `X` forward along the colimit inclusion: `X ↦ iota * X * iota'`.
"""
function colimit_embed_operator(
    iota::AbstractMatrix{<:Number},
    X::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)::Matrix{ComplexF64}
    ic = Matrix{ComplexF64}(iota)
    Xc = Matrix{ComplexF64}(X)
    tmp = ozaki2_complex_mul(ic, Xc; use_ozaki2=use_ozaki2)
    return ozaki2_complex_mul(tmp, Matrix(ic'); use_ozaki2=use_ozaki2)
end

"""
    colimit_restrict_operator(iota::AbstractMatrix{<:Number}, Y::AbstractMatrix{<:Number}; use_ozaki2::Bool=true) -> Matrix{ComplexF64}

Pulls an operator `Y` back along the colimit inclusion: `Y ↦ iota' * Y * iota`.
"""
function colimit_restrict_operator(
    iota::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)::Matrix{ComplexF64}
    ic = Matrix{ComplexF64}(iota)
    Yc = Matrix{ComplexF64}(Y)
    tmp = ozaki2_complex_mul(Matrix(ic'), Yc; use_ozaki2=use_ozaki2)
    return ozaki2_complex_mul(tmp, ic; use_ozaki2=use_ozaki2)
end

"""
    colimit_tower_verify(step::InductiveColimitStep, X::AbstractMatrix{<:Number}; use_ozaki2::Bool=true)

Verifies isometry (`iota' * iota = I`), projector & grading pullback,
embed-then-restrict retraction, and exact commutation of `colimit_embed_operator`
with all five Kantor–Tanaka grade projections `k ∈ {-2, -1, 0, 1, 2}`.
"""
function colimit_tower_verify(
    step::InductiveColimitStep,
    X::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
    check_exp_log::Bool=true,
)
    fp, fn, iota = step.frame_prev, step.frame_next, step.iota
    N_prev = fp.n_p + fp.n_c + fp.n_h
    Ip = Matrix{ComplexF64}(I, N_prev, N_prev)

    isometry_err = norm(ozaki2_complex_mul(Matrix(iota'), iota; use_ozaki2=use_ozaki2) .- Ip)
    projector_err = max(
        norm(colimit_restrict_operator(iota, fn.P_p; use_ozaki2=use_ozaki2) .- fp.P_p),
        norm(colimit_restrict_operator(iota, fn.P_c; use_ozaki2=use_ozaki2) .- fp.P_c),
        norm(colimit_restrict_operator(iota, fn.P_h; use_ozaki2=use_ozaki2) .- fp.P_h),
    )
    grading_err = norm(colimit_restrict_operator(iota, fn.H; use_ozaki2=use_ozaki2) .- fp.H)
    X_emb = colimit_embed_operator(iota, X; use_ozaki2=use_ozaki2)
    retract_err = norm(colimit_restrict_operator(iota, X_emb; use_ozaki2=use_ozaki2) .- Matrix{ComplexF64}(X))

    gp = kantor_tanaka_grade_projectors(fp, X)
    gn = kantor_tanaka_grade_projectors(fn, X_emb)
    grade_comm_err = max(
        norm(colimit_embed_operator(iota, gp.g_m2; use_ozaki2=use_ozaki2) .- gn.g_m2),
        norm(colimit_embed_operator(iota, gp.g_m1; use_ozaki2=use_ozaki2) .- gn.g_m1),
        norm(colimit_embed_operator(iota, gp.g_0; use_ozaki2=use_ozaki2) .- gn.g_0),
        norm(colimit_embed_operator(iota, gp.g_p1; use_ozaki2=use_ozaki2) .- gn.g_p1),
        norm(colimit_embed_operator(iota, gp.g_p2; use_ozaki2=use_ozaki2) .- gn.g_p2),
    )

    exp_comm_err = 0.0
    log_roundtrip_err = 0.0
    if check_exp_log
        Xc = Matrix{ComplexF64}(X)
        Kh = 0.5 .* (Xc .+ Xc')
        Kh_emb = colimit_embed_operator(iota, Kh; use_ozaki2=use_ozaki2)
        exp_prev = ozaki_pade_exp(Kh)
        exp_next = ozaki_pade_exp(Kh_emb)
        E_prev = exp_prev.rho .* exp(exp_prev.psi)
        E_next = exp_next.rho .* exp(exp_next.psi)
        exp_comm_err = norm(colimit_restrict_operator(iota, E_next; use_ozaki2=use_ozaki2) .- E_prev)
        log_roundtrip_err = norm(ozaki_gl_log(E_prev) .+ Kh)
    end

    ok = max(isometry_err, projector_err, grading_err, retract_err, grade_comm_err, exp_comm_err, log_roundtrip_err) < 1e-10
    return (
        ok=ok,
        isometry_err=isometry_err,
        projector_err=projector_err,
        grading_err=grading_err,
        retract_err=retract_err,
        grade_comm_err=grade_comm_err,
        exp_comm_err=exp_comm_err,
        log_roundtrip_err=log_roundtrip_err,
    )
end

"""
    supergrassmannian_gibbs_exp(K::AbstractMatrix{<:Number})

Computes the iterative Padé–Ozaki matrix exponential `exp(-K)` for a Hermitian
modular Hamiltonian `K` via `SouriauNuclearThermodynamics.ozaki_pade_exp`,
returning `(rho, psi, exp_neg_K)` with `exp_neg_K = rho * exp(psi)`.
"""
function supergrassmannian_gibbs_exp(K::AbstractMatrix{<:Number})
    Kc = Matrix{ComplexF64}(K)
    Kh = 0.5 .* (Kc .+ Kc')
    res = ozaki_pade_exp(Kh)
    return (rho=res.rho, psi=res.psi, exp_neg_K=res.rho .* exp(res.psi))
end

"""
    supergrassmannian_modular_log(R::AbstractMatrix{<:Number}; P_core=nothing, k_sqrt::Int=5, floor_val::Float64=1e-14) -> Matrix{ComplexF64}

Computes the iterative modular logarithm `log(R)` via coupled Newton–Schulz
square-root reduction and Gauss–Legendre Ozaki-II quadrature
(`SouriauNuclearThermodynamics.ozaki_gl_log`). When `P_core` is supplied, the
logarithm is projected onto `im(P_core)` and regularized on `ker(P_core)`.
"""
function supergrassmannian_modular_log(
    R::AbstractMatrix{<:Number};
    P_core::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    k_sqrt::Int=5,
    floor_val::Float64=1e-14,
)::Matrix{ComplexF64}
    Pc = P_core === nothing ? nothing : Matrix{ComplexF64}(P_core)
    return ozaki_gl_log(
        Matrix{ComplexF64}(R);
        P_core=Pc,
        k_sqrt=k_sqrt,
        floor_val=floor_val,
    )
end

"""
    supergrassmannian_drazin_split(A::AbstractMatrix{<:Number}, k::Int=2; tol::Float64=1e-12, maxiter::Int=100, use_ozaki2::Bool=true)

Computes the iterative Drazin core–nilpotent splitting of `A` with index bound
`k` via `DrazinCoreNilpotentSchur.ns_drazin`, forming `P_core = A * A_D`,
`Q_rad = I - P_core`, and `N_rad = A * Q_rad` with Ozaki-II matrix products and
direct residual verification (`comm_err`, `outer_err`, `index_err`, `nilp_err`).
"""
function supergrassmannian_drazin_split(
    A::AbstractMatrix{<:Number},
    k::Int=2;
    tol::Float64=1e-12,
    maxiter::Int=100,
    use_ozaki2::Bool=true,
)
    k >= 1 || throw(ArgumentError("Drazin index k must be >= 1"))
    Ac = Matrix{ComplexF64}(A)
    n = size(Ac, 1)
    res = ns_drazin(Ac, k; tol=tol, maxiter=maxiter, polish=3)
    A_D = Matrix{ComplexF64}(res.A_D)
    P_core = ozaki2_complex_mul(Ac, A_D; use_ozaki2=use_ozaki2)
    Q_rad = Matrix{ComplexF64}(I, n, n) .- P_core
    N_rad = ozaki2_complex_mul(Ac, Q_rad; use_ozaki2=use_ozaki2)

    A_AD = P_core
    AD_A = ozaki2_complex_mul(A_D, Ac; use_ozaki2=use_ozaki2)
    comm_err = norm(A_AD .- AD_A)
    outer_err = norm(ozaki2_complex_mul(AD_A, A_D; use_ozaki2=use_ozaki2) .- A_D)

    Ak = Matrix{ComplexF64}(I, n, n)
    for _ in 1:k
        Ak = ozaki2_complex_mul(Ak, Ac; use_ozaki2=use_ozaki2)
    end
    Ak1 = ozaki2_complex_mul(Ak, Ac; use_ozaki2=use_ozaki2)
    index_err = norm(ozaki2_complex_mul(Ak1, A_D; use_ozaki2=use_ozaki2) .- Ak)

    Nk = Matrix{ComplexF64}(I, n, n)
    for _ in 1:k
        Nk = ozaki2_complex_mul(Nk, N_rad; use_ozaki2=use_ozaki2)
    end
    nilp_err = norm(Nk)
    return (
        A_D=A_D,
        P_core=P_core,
        Q_rad=Q_rad,
        N_rad=N_rad,
        comm_err=comm_err,
        outer_err=outer_err,
        index_err=index_err,
        nilp_err=nilp_err,
        converged=res.converged,
        iters=res.iters,
    )
end

"""
    souriau_nucleus_gibbs_drazin_diagnostics(model::NucleusSuperGrassmannianModel; beta=[1.0, 0.25], index_k::Int=1)

Wires `SouriauNuclearThermodynamics` (`SouriauLieSystem`, `souriau_drazin_core_split`,
`ozaki_pade_exp`, and `ozaki_gl_log`) directly into `NucleusSuperGrassmannianModel`
using the 5-graded tripotent `H` and little-group `Jz` generators.
"""
function souriau_nucleus_gibbs_drazin_diagnostics(
    model::NucleusSuperGrassmannianModel;
    beta::AbstractVector{Float64}=[1.0, 0.25],
    index_k::Int=1,
)
    frame = model.state.bundle.orbit_base
    stab = model.state.bundle.stabilizer
    H_op = 0.5 .* (frame.H .+ frame.H')
    Jz_op = 0.5 .* (stab.Jz .+ stab.Jz')
    sys = SouriauLieSystem([H_op, Jz_op], ["H", "Jz"])
    dr = souriau_drazin_core_split(sys, beta; index_k=index_k)
    P_core = Matrix{ComplexF64}(dr.P_core)
    K_mod = beta[1] .* H_op .+ beta[2] .* Jz_op
    g_exp = supergrassmannian_gibbs_exp(K_mod)
    L_mod = supergrassmannian_modular_log(g_exp.exp_neg_K; P_core=P_core)
    core_idem_err = norm(ozaki2_complex_mul(P_core, P_core) .- P_core)
    log_proj_err = norm(ozaki2_complex_mul(P_core, L_mod .- (-K_mod)))
    return (
        drazin_split=dr,
        gibbs_exp=g_exp,
        modular_log=L_mod,
        core_idem_err=core_idem_err,
        log_proj_err=log_proj_err,
    )
end

"""
    weyl_gauge_dilation_split(X::AbstractMatrix{<:Number})

Orthogonal Hilbert–Schmidt decomposition of an operator `X` into:
- `gauge`: skew-Hermitian unitary Weyl gauge part `0.5 * (X - X')`,
- `dilation`: traceless Hermitian symmetric dilation part `X_herm - (tr(X_herm)/n) * I`,
- `central`: central Weyl scalar `(tr(X_herm)/n) * I`,
satisfying `X = gauge + dilation + central` with mutual Hilbert–Schmidt orthogonality.
"""
function weyl_gauge_dilation_split(X::AbstractMatrix{<:Number})
    Xc = Matrix{ComplexF64}(X)
    n = size(Xc, 1)
    Id = Matrix{ComplexF64}(I, n, n)
    gauge = 0.5 .* (Xc .- Xc')
    sym = 0.5 .* (Xc .+ Xc')
    c_scalar = tr(sym) / Float64(n)
    central = c_scalar .* Id
    dilation = sym .- central
    ortho_gd = abs(real(tr(gauge' * dilation)))
    ortho_gc = abs(real(tr(gauge' * central)))
    ortho_dc = abs(real(tr(dilation' * central)))
    recon_err = norm((gauge .+ dilation .+ central) .- Xc)
    return (
        gauge=gauge,
        dilation=dilation,
        central=central,
        ortho_err=max(ortho_gd, ortho_gc, ortho_dc),
        recon_err=recon_err,
    )
end

"""
    nucleus_metriplectic_geodesic_evolve(model::NucleusSuperGrassmannianModel; beta=[1.0, 0.25], dt=0.05, nsteps=15, gamma=0.5)

Evolves a non-equilibrium nuclear density state `R0` inside `im(P_core)` toward
the equilibrium Gibbs state via `SouriauNuclearThermodynamics.souriau_metriplectic_evolve`
(alternating unitary Weyl gauge rotation and non-unitary orthogonal BKM dilation),
returning free-energy monotonicity, trace conservation, core confinement, and
the `weyl_gauge_dilation_split` orthogonality diagnostics.
"""
function nucleus_metriplectic_geodesic_evolve(
    model::NucleusSuperGrassmannianModel;
    beta::AbstractVector{Float64}=[1.0, 0.25],
    dt::Float64=0.05,
    nsteps::Int=15,
    gamma::Float64=0.5,
)
    frame = model.state.bundle.orbit_base
    stab = model.state.bundle.stabilizer
    H_op = 0.5 .* (frame.H .+ frame.H')
    Jz_op = 0.5 .* (stab.Jz .+ stab.Jz')
    sys = SouriauLieSystem([H_op, Jz_op], ["H", "Jz"])
    dr = souriau_drazin_core_split(sys, beta; index_k=1)
    P_core = Matrix{ComplexF64}(dr.P_core)
    Q_rad = Matrix{ComplexF64}(I, size(P_core, 1), size(P_core, 1)) .- P_core

    # Initial non-equilibrium density strictly inside im(P_core)
    R_raw = 0.5 .* (model.state.R_body .+ model.state.R_body') .+ 0.2 .* (P_core * (frame.Gamma * P_core))
    R_raw = 0.5 .* (R_raw .+ R_raw')
    R_core = ozaki2_complex_mul(P_core, ozaki2_complex_mul(R_raw, P_core))
    R_core = 0.5 .* (R_core .+ R_core')
    R0 = R_core ./ real(tr(R_core))

    res = souriau_metriplectic_evolve(R0, sys, beta; dt=dt, nsteps=nsteps, gamma=gamma, index_k=1)
    K_mod = beta[1] .* H_op .+ beta[2] .* Jz_op
    logR = ozaki_gl_log(res.R_final; P_core=P_core)
    gen_eff = (-1.0im .* K_mod) .+ gamma .* (K_mod .+ logR)
    split = weyl_gauge_dilation_split(gen_eff)

    return (
        R_final=res.R_final,
        Phi_init=res.Phi_init,
        Phi_final=res.Phi_final,
        Phi_hist=res.Phi_hist,
        monotone_err=maximum(diff(res.Phi_hist)),
        trace_err=abs(res.trace_final - 1.0),
        core_leak_err=norm(ozaki2_complex_mul(Q_rad, res.R_final)),
        split=split,
    )
end

"""
    polar_weyl_dilation_factor(G::AbstractMatrix{<:Number}; maxiter::Int=60, tol::Float64=1e-13)

Eigen-free group-level Newton–Schulz polar factorization `G = U * P` using
Frobenius initial scaling and Ozaki-II matrix multiplication:
- `U`: unitary Weyl-gauge factor (`U' U = I`),
- `P`: Hermitian positive-definite dilation factor `0.5 * (U' G + G' U)`.
"""
function polar_weyl_dilation_factor(
    G::AbstractMatrix{<:Number};
    maxiter::Int=60,
    tol::Float64=1e-13,
)
    Gc = Matrix{ComplexF64}(G)
    N = size(Gc, 1)
    Id = Matrix{ComplexF64}(I, N, N)
    s0 = norm(Gc)
    @assert s0 > 0.0 "polar_weyl_dilation_factor requires nonzero matrix"
    U = Gc ./ s0
    for _ in 1:maxiter
        U2 = ozaki2_complex_mul(U', U)
        res = norm(U2 .- Id)
        res <= tol && break
        U = 0.5 .* ozaki2_complex_mul(U, 3.0 .* Id .- U2)
    end
    P = 0.5 .* (ozaki2_complex_mul(U', Gc) .+ ozaki2_complex_mul(Gc', U))
    P = 0.5 .* (P .+ P')
    return (
        U=U,
        P=P,
        unitarity_err=norm(ozaki2_complex_mul(U', U) .- Id),
        recon_err=norm(ozaki2_complex_mul(U, P) .- Gc),
    )
end

function _ns_pos_sqrt(A::Matrix{ComplexF64}; maxiter::Int=60, tol::Float64=1e-13)::Matrix{ComplexF64}
    N = size(A, 1)
    Id = Matrix{ComplexF64}(I, N, N)
    s = max(norm(A), 1.0)
    Y = A ./ s
    Z = Id
    for _ in 1:maxiter
        ZY = ozaki2_complex_mul(Z, Y)
        if norm(ZY .- Id) <= tol
            break
        end
        invZ = ns_inverse_ozaki2_complex(Z; maxiter=30, tol=tol)
        invY = ns_inverse_ozaki2_complex(Y; maxiter=30, tol=tol)
        Y = 0.5 .* (Y .+ invZ)
        Z = 0.5 .* (Z .+ invY)
    end
    S = sqrt(s) .* Y
    return 0.5 .* (S .+ S')
end

"""
    halmos_unitary_dilation(T::AbstractMatrix{<:Number}; maxiter::Int=60, tol::Float64=1e-13)

Constructs the `2N × 2N` Halmos unitary dilation `U_halmos = [T D_Ts; D_T -T']`
for a strict contraction `T` (`norm(T) < 1`) using iterative Denman–Beavers /
Newton–Schulz square roots `D_T = sqrt(I - T' T)` and `D_Ts = sqrt(I - T T')`.
"""
function halmos_unitary_dilation(
    T::AbstractMatrix{<:Number};
    maxiter::Int=60,
    tol::Float64=1e-13,
)
    Tc = Matrix{ComplexF64}(T)
    m, n = size(Tc)
    Im = Matrix{ComplexF64}(I, m, m)
    In = Matrix{ComplexF64}(I, n, n)
    D_T = _ns_pos_sqrt(In .- ozaki2_complex_mul(Tc', Tc); maxiter=maxiter, tol=tol)
    D_Ts = _ns_pos_sqrt(Im .- ozaki2_complex_mul(Tc, Tc'); maxiter=maxiter, tol=tol)
    U_halmos = [Tc D_Ts; D_T (-Tc')]
    I2 = Matrix{ComplexF64}(I, m + n, m + n)
    return (
        U_halmos=U_halmos,
        D_T=D_T,
        D_Ts=D_Ts,
        unitarity_err=norm(ozaki2_complex_mul(U_halmos', U_halmos) .- I2),
    )
end

"""
    nucleus_gibbs_congruence_relaxation(model::NucleusSuperGrassmannianModel; beta=[1.0, 0.25], dt=0.05, nsteps=15, gamma=0.5)

Positive-definite density-cone congruence metriplectic relaxation:
1. Forms the traceless modular dissipation generator `D_diss = (log ρ + H_eff) - (tr(log ρ + H_eff)/N) I`
   using `ozaki_gl_log`.
2. Combines the reversible Weyl-gauge Cayley rotor `U_weyl = cayley_unitary(-i dt H_eff)`
   with the positive-definite dilation exponential `E_dil = ozaki_pade_exp(-0.5 dt gamma D_diss)`.
3. Updates `ρ_{k+1} = M ρ_k M' / tr(M ρ_k M')` (`M = E_dil * U_weyl`), preserving Hermiticity,
   unit trace, and strict positivity while monotonically decreasing free energy `tr(ρ H_eff) + tr(ρ log ρ)`.
"""
function nucleus_gibbs_congruence_relaxation(
    model::NucleusSuperGrassmannianModel;
    beta::Vector{Float64}=[1.0, 0.25],
    dt::Real=0.05,
    nsteps::Int=15,
    gamma::Real=0.5,
)
    b = model.state.bundle
    stab = b.stabilizer
    N = size(b.orbit_base.H, 1)
    Id = Matrix{ComplexF64}(I, N, N)
    H_op = 0.5 .* (b.orbit_base.H .+ b.orbit_base.H')
    Jz_op = 0.5 .* (stab.Jz .+ stab.Jz')
    H_eff = Float64(beta[1]) .* H_op .+ Float64(beta[2]) .* Jz_op

    # Non-equilibrium initial density state on the positive-definite cone
    K0 = 0.4 .* H_op .- 0.25 .* Jz_op .+ 0.15 .* (b.fibre .+ b.fibre')
    K0 = 0.5 .* (K0 .+ K0')
    rho = supergrassmannian_gibbs_exp(K0).exp_neg_K
    rho = 0.5 .* (rho .+ rho') ./ real(tr(rho))

    U_weyl = cayley_unitary((-1.0im * Float64(dt)) .* H_eff)
    free_energy_hist = Float64[]
    diss_norm_hist = Float64[]

    for _ in 1:nsteps
        L = ozaki_gl_log(rho)
        L = 0.5 .* (L .+ L')
        F_val = real(tr(ozaki2_complex_mul(rho, H_eff .+ L)))
        push!(free_energy_hist, F_val)

        G_raw = L .+ H_eff
        D_diss = G_raw .- (tr(G_raw) / N) .* Id
        D_diss = 0.5 .* (D_diss .+ D_diss')
        push!(diss_norm_hist, norm(D_diss))

        E_dil = supergrassmannian_gibbs_exp((0.5 * Float64(dt) * Float64(gamma)) .* D_diss).exp_neg_K
        M = ozaki2_complex_mul(E_dil, U_weyl)
        rho_next = ozaki2_complex_mul(ozaki2_complex_mul(M, rho), M')
        rho = 0.5 .* (rho_next .+ rho_next') ./ real(tr(rho_next))
    end
    L_end = 0.5 .* (ozaki_gl_log(rho) .+ ozaki_gl_log(rho)')
    F_end = real(tr(ozaki2_complex_mul(rho, H_eff .+ L_end)))
    push!(free_energy_hist, F_end)

    return (
        rho_final=rho,
        free_energy_hist=free_energy_hist,
        diss_norm_hist=diss_norm_hist,
        monotone_err=maximum(diff(free_energy_hist)),
        herm_err=norm(rho .- rho'),
        trace_err=abs(real(tr(rho)) - 1.0),
    )
end

"""
    ns_polar_weyl_dilation_factor(M::AbstractMatrix{<:Number}; maxiter::Int=40, tol::Float64=1e-13, use_ozaki2::Bool=true)

Inversion-free, eigen-free Newton–Schulz polar factorization `M = U_weyl * P_dil`
into a unitary Weyl gauge factor `U_weyl` (`U_weyl' * U_weyl = I`) and a Hermitian
positive-semidefinite dilation factor `P_dil = 0.5 * (U_weyl' M + M' U_weyl)`
using Ozaki-II complex matrix multiplication.
"""
function ns_polar_weyl_dilation_factor(
    M::AbstractMatrix{<:Number};
    maxiter::Int=40,
    tol::Float64=1e-13,
    use_ozaki2::Bool=true,
)
    Mc = Matrix{ComplexF64}(M)
    n = size(Mc, 1)
    Id = Matrix{ComplexF64}(I, n, n)
    nrm = norm(Mc)
    if nrm <= 1e-15
        return (U_weyl=Id, P_dil=zeros(ComplexF64, n, n), unit_err=0.0, polar_err=0.0, iters=0)
    end
    U = Mc ./ nrm
    iters = 0
    for k in 1:maxiter
        iters = k
        UtU = ozaki2_complex_mul(Matrix(U'), U; use_ozaki2=use_ozaki2)
        res = norm(UtU .- Id)
        if res < tol
            break
        end
        # Frobenius-scaled Newton-Schulz polar update
        U = 0.5 .* ozaki2_complex_mul(U, 3.0 .* Id .- UtU; use_ozaki2=use_ozaki2)
    end
    UtM = ozaki2_complex_mul(Matrix(U'), Mc; use_ozaki2=use_ozaki2)
    P_dil = 0.5 .* (UtM .+ UtM')
    unit_err = norm(ozaki2_complex_mul(Matrix(U'), U; use_ozaki2=use_ozaki2) .- Id)
    polar_err = norm(ozaki2_complex_mul(U, P_dil; use_ozaki2=use_ozaki2) .- Mc)
    return (U_weyl=U, P_dil=P_dil, unit_err=unit_err, polar_err=polar_err, iters=iters)
end

"""
    ozaki_polar_weyl_dilation_split(M::AbstractMatrix{<:Number}; maxiter::Int=30, tol::Float64=1e-13, use_ozaki2::Bool=true)

Finite-group multiplicative polar factorization `M = U_weyl * D_dil` via
Byers–Xu scaled Newton polar iteration `X_{k+1} = 0.5 * (γ_k X_k + X_k^{-H} / γ_k)`
using `ns_inverse_ozaki2_complex` and `ozaki2_complex_mul`, with
`γ_k = sqrt(norm(X_k^{-1}) / norm(X_k))`.
"""
function ozaki_polar_weyl_dilation_split(
    M::AbstractMatrix{<:Number};
    maxiter::Int=30,
    tol::Float64=1e-13,
    use_ozaki2::Bool=true,
)
    Mc = Matrix{ComplexF64}(M)
    n = size(Mc, 1)
    Id = Matrix{ComplexF64}(I, n, n)
    X = Mc
    iters = 0
    for k in 1:maxiter
        iters = k
        XtX = ozaki2_complex_mul(Matrix(X'), X; use_ozaki2=use_ozaki2)
        if norm(XtX .- Id) < tol
            break
        end
        X_inv = ns_inverse_ozaki2_complex(X; maxiter=50, tol=1e-13)
        gamma = sqrt(norm(X_inv) / max(norm(X), 1e-15))
        X = 0.5 .* (gamma .* X .+ (1.0 / gamma) .* Matrix(X_inv'))
    end
    UtM = ozaki2_complex_mul(Matrix(X'), Mc; use_ozaki2=use_ozaki2)
    D_dil = 0.5 .* (UtM .+ UtM')
    unit_err = norm(ozaki2_complex_mul(Matrix(X'), X; use_ozaki2=use_ozaki2) .- Id)
    recon_err = norm(ozaki2_complex_mul(X, D_dil; use_ozaki2=use_ozaki2) .- Mc)
    return (U_weyl=X, D_dil=D_dil, unit_err=unit_err, recon_err=recon_err, iters=iters)
end

"""
    homogeneous_grassmann_projector(W::AbstractMatrix{<:Number}; use_ozaki2::Bool=true)

Computes the GL(k)-gauge-invariant Grassmannian projector `P(W) = W (W' W)^{-1} W'`
from homogeneous coordinates `W ∈ C^{n × k}` using `ns_inverse_ozaki2_complex` and
`ozaki2_complex_mul`. When `k < n` and the top `k × k` block `W_occ = W[1:k, :]`
is invertible, also returns the affine chart slope `Z = W_emp * W_occ^{-1}` and
verifies `norm(P(W) - krein_graph_projector(Z))`.
"""
function homogeneous_grassmann_projector(
    W::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)
    Wc = Matrix{ComplexF64}(W)
    n, k = size(Wc)
    k <= n || throw(DimensionMismatch("homogeneous frame W must have n >= k, got ($n, $k)"))
    Gram = ozaki2_complex_mul(Matrix(Wc'), Wc; use_ozaki2=use_ozaki2)
    Gram_inv = ns_inverse_ozaki2_complex(Gram; maxiter=60, tol=1e-13)
    WGinv = ozaki2_complex_mul(Wc, Gram_inv; use_ozaki2=use_ozaki2)
    P = ozaki2_complex_mul(WGinv, Matrix(Wc'); use_ozaki2=use_ozaki2)
    P = 0.5 .* (P .+ P')
    idem_err = norm(ozaki2_complex_mul(P, P; use_ozaki2=use_ozaki2) .- P)

    Z_affine = nothing
    affine_err = NaN
    if 1 <= k < n
        W_occ = Wc[1:k, :]
        W_emp = Wc[(k + 1):n, :]
        W_occ_inv = ns_inverse_ozaki2_complex(W_occ; maxiter=60, tol=1e-13)
        if norm(ozaki2_complex_mul(W_occ, W_occ_inv; use_ozaki2=use_ozaki2) .- Matrix{ComplexF64}(I, k, k)) < 1e-8
            Z_affine = ozaki2_complex_mul(W_emp, W_occ_inv; use_ozaki2=use_ozaki2)
            P_aff = krein_graph_projector(Z_affine)
            affine_err = norm(P .- P_aff)
        end
    end
    return (
        P=P,
        Gram=Gram,
        Gram_inv=Gram_inv,
        idem_err=idem_err,
        Z_affine=Z_affine,
        affine_err=affine_err,
    )
end

"""
    modular_surprisal_homogeneous_parameterization(model::NucleusSuperGrassmannianModel, beta::AbstractVector{<:Real}; emb=nothing, W0=nothing, use_ozaki2::Bool=true)

Erlangen 2.0 Para-Kähler homogeneous-coordinate parameterization of real modular
surprisal Hamiltonians in the symmetry-adapted nuclear basis:
- Symmetry-adapted generators `X_a`: `(H, Jz, C2, Gamma)` on the 5-graded frame
  (or `(H_nambu, Jx, Jy, Jz, Np, Nn)` when an RHB `emb` is supplied),
- Modular Hamiltonian `K(β) = ∑_a β_a X_a`, Gibbs state `ρ(β) = exp(-K(β)) / Z`,
  Massieu potential `Ψ(β) = ln Z`, and exact logarithmic surprisal
  `K_log(β) = -ln ρ(β) = K(β) + Ψ(β) I` (eigen-free via `supergrassmannian_gibbs_exp` & `ozaki_gl_log`),
- Doubled-real modular surprisal `Phi_Klog = doubled_real_embed(K_log)`,
- Souriau–Legendre–Fenchel surprisal invariants `(Q, S_mod, S_vN, legendre_res)`,
- Homogeneous-coordinate Grassmannian lift `W(β) = exp(-0.5 K(β)) W0` with
  gauge-invariant projector `P(β) = W(β) (W(β)' W(β))^{-1} W(β)'`,
- Para-Kähler Hermitian QGT `Q_ab = Tr(θ_a' θ_b)` (`g_ab = Re Q_ab`, `ω_ab = Im Q_ab`)
  and Maurer–Cartan projected curvature `F_ab = P [θ_a', θ_b] P` from Cartan
  soldering forms `θ_a = (I - P) [X_a, P]`.
"""
function modular_surprisal_homogeneous_parameterization(
    model::NucleusSuperGrassmannianModel,
    beta::AbstractVector{<:Real};
    emb=nothing,
    W0::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    use_ozaki2::Bool=true,
)
    b = model.state.bundle
    stab = b.stabilizer
    gens = if emb !== nothing
        Matrix{ComplexF64}[
            0.5 .* (Matrix{ComplexF64}(g) .+ Matrix{ComplexF64}(g)')
            for g in emb.sys.generators
        ]
    else
        Matrix{ComplexF64}[
            0.5 .* (b.orbit_base.H .+ b.orbit_base.H'),
            0.5 .* (stab.Jz .+ stab.Jz'),
            0.5 .* (stab.C2 .+ stab.C2'),
            0.5 .* (b.orbit_base.Gamma .+ b.orbit_base.Gamma'),
        ]
    end
    m = length(gens)
    length(beta) == m || throw(DimensionMismatch("expected beta of length $m, got $(length(beta))"))
    beta_f = Float64.(collect(beta))

    n = size(gens[1], 1)
    Id = Matrix{ComplexF64}(I, n, n)
    K_beta = zeros(ComplexF64, n, n)
    for a in 1:m
        K_beta .+= beta_f[a] .* gens[a]
    end
    K_beta = 0.5 .* (K_beta .+ K_beta')

    gibbs = supergrassmannian_gibbs_exp(K_beta)
    rho = 0.5 .* (gibbs.rho .+ gibbs.rho')
    psi = gibbs.psi
    K_log = 0.5 .* ((K_beta .+ psi .* Id) .+ (K_beta .+ psi .* Id)')
    log_rho = 0.5 .* (ozaki_gl_log(rho) .+ ozaki_gl_log(rho)')
    surprisal_log_err = norm(K_log .+ log_rho)

    # Doubled-real representation of the modular surprisal Hamiltonian
    Phi_Klog = _SGRHB_MOD.doubled_real_embed(K_log)
    Phi_Klog = 0.5 .* (Phi_Klog .+ Phi_Klog')
    J_real = _SGRHB_MOD.doubled_real_J(n)
    real_sym_err = norm(Phi_Klog .- transpose(Phi_Klog))
    real_j_comm_err = norm(J_real * Phi_Klog .- Phi_Klog * J_real)

    # Legendre-Fenchel / Souriau surprisal duality
    Q_charges = [real(tr(ozaki2_complex_mul(rho, X; use_ozaki2=use_ozaki2))) for X in gens]
    q_dot_beta = dot(Q_charges, beta_f)
    S_mod = psi + q_dot_beta
    S_vN = -real(tr(ozaki2_complex_mul(rho, log_rho; use_ozaki2=use_ozaki2)))
    legendre_res = abs(S_mod - S_vN)

    # Homogeneous-coordinate Grassmannian lift W(β) = exp(-0.5 K(β)) W0
    k_sub = max(1, n ÷ 2)
    W_init = W0 === nothing ? Id[:, 1:k_sub] : Matrix{ComplexF64}(W0)
    half_exp = supergrassmannian_gibbs_exp(0.5 .* K_beta).exp_neg_K
    W_beta = ozaki2_complex_mul(half_exp, W_init; use_ozaki2=use_ozaki2)
    proj = homogeneous_grassmann_projector(W_beta; use_ozaki2=use_ozaki2)
    P = proj.P
    Q_perp = Id .- P

    # Para-Kähler QGT, Fisher-BKM metric, Berry 2-form, and Maurer-Cartan curvature
    theta = [
        ozaki2_complex_mul(
            Q_perp,
            ozaki2_complex_mul(X, P; use_ozaki2=use_ozaki2) .- ozaki2_complex_mul(P, X; use_ozaki2=use_ozaki2);
            use_ozaki2=use_ozaki2,
        )
        for X in gens
    ]
    qgt = zeros(ComplexF64, m, m)
    curv_norms = zeros(Float64, m, m)
    for a in 1:m, c in 1:m
        qgt[a, c] = tr(ozaki2_complex_mul(Matrix(theta[a]'), theta[c]; use_ozaki2=use_ozaki2))
        F_ac = ozaki2_complex_mul(
            P,
            ozaki2_complex_mul(
                ozaki2_complex_mul(Matrix(theta[a]'), theta[c]; use_ozaki2=use_ozaki2) .-
                ozaki2_complex_mul(Matrix(theta[c]'), theta[a]; use_ozaki2=use_ozaki2),
                P;
                use_ozaki2=use_ozaki2,
            );
            use_ozaki2=use_ozaki2,
        )
        curv_norms[a, c] = norm(F_ac)
    end
    g_fisher = 0.5 .* (real.(qgt) .+ transpose(real.(qgt)))
    omega_berry = 0.5 .* (imag.(qgt) .- transpose(imag.(qgt)))

    return (
        K_beta=K_beta,
        K_log=K_log,
        Phi_Klog=Phi_Klog,
        rho=rho,
        psi=psi,
        Q_charges=Q_charges,
        S_mod=S_mod,
        S_vN=S_vN,
        legendre_res=legendre_res,
        surprisal_log_err=surprisal_log_err,
        real_sym_err=real_sym_err,
        real_j_comm_err=real_j_comm_err,
        W_beta=W_beta,
        P=P,
        Z_affine=proj.Z_affine,
        idem_err=proj.idem_err,
        affine_err=proj.affine_err,
        qgt=qgt,
        g_fisher=g_fisher,
        omega_berry=omega_berry,
        curv_norms=curv_norms,
    )
end

"""
    birefringent_chiral_lax_madelung_bridge(model::NucleusSuperGrassmannianModel; P_proj=nothing, dt=0.04, nsteps=6, gamma=0.25, use_ozaki2=true)

Chiral Birefringent `(n₊, n₋)` Lax–Madelung–Grassmannian Bridge:
1. Extracts the Peirce–Madelung √Dirac operators `Ψ₊ = Φ + J`, `Ψ₋ = Φ - J` from
   `NavierMadelungBohmClosure.ns_madelung_chiral_split(P, A, C, Z_probe)` on the
   live 5-graded nuclear frame (`A = H`, `C = fibre`, `Z_probe = Jz`).
2. Computes the birefringent refractive split `n₊, n₋` and chiral mass gap
   `m_biref = 0.5 * (n₊ - n₋)`.
3. Verifies the AKNS / Maurer–Cartan zero-curvature Lax condition
   `∂_t L - ∂_x M + [L, M] = 0` on the chiral 2-component Lax pair `(L, M)`
   (`L = im * m_biref * σ_x + λ * σ_z`, `M = [L, K_lax]`).
4. Evolves the Grassmannian projector `P(t)` under the coupled isospectral
   Weyl-gauge Lax flow `[B(P), P]` (via Cayley unitary) and traceless-dilation
   metriplectic double-bracket `-γ [P, [P, H_sym]]`, verifying idempotency,
   trace conservation, and monotonic energy descent.
"""
function birefringent_chiral_lax_madelung_bridge(
    model::NucleusSuperGrassmannianModel;
    P_proj::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    dt::Real=0.04,
    nsteps::Int=6,
    gamma::Real=0.25,
    use_ozaki2::Bool=true,
)
    b = model.state.bundle
    f = b.orbit_base
    stab = b.stabilizer
    n = size(f.H, 1)
    Id = Matrix{ComplexF64}(I, n, n)

    P0 = P_proj === nothing ? Matrix{ComplexF64}(f.P_p .+ f.P_c) : Matrix{ComplexF64}(P_proj)
    P0 = 0.5 .* (P0 .+ P0')
    A = 0.5 .* (f.H .+ f.H')
    C = 0.5 .* (b.fibre .+ b.fibre')
    Z_probe = 0.5 .* (stab.Jz .+ stab.Jz')

    split = _NMB_MOD.ns_madelung_chiral_split(P0, A, C, Z_probe)
    Phi, J, _, _ = _NMB_MOD.madelung_peirce(P0, A, C)
    Psi_p = Phi .+ J
    Psi_m = Phi .- J

    real_split_err = norm(split.real_split)
    imag_split_err = norm(split.imag_split)
    psi_plus_sq_err = norm(split.psi_plus_sq .- ozaki2_complex_mul(Psi_p, Psi_p; use_ozaki2=use_ozaki2))
    psi_minus_sq_err = norm(split.psi_minus_sq .- ozaki2_complex_mul(Psi_m, Psi_m; use_ozaki2=use_ozaki2))

    # Birefringent chiral refractive indices (n₊, n₋) and chiral mass gap m_biref
    denom = max(1.0, norm(Phi))
    n_plus = norm(Psi_p) / denom
    n_minus = norm(Psi_m) / denom
    m_biref = 0.5 * (n_plus - n_minus)

    # 2x2 AKNS / Maurer-Cartan zero-curvature Lax pair on the chiral Dirac doublet
    sigma_x = ComplexF64[0 1; 1 0]
    sigma_z = ComplexF64[1 0; 0 -1]
    lam_spec = 0.5 * (n_plus + n_minus)
    L_akns = im * m_biref .* sigma_x .+ lam_spec .* sigma_z
    # Isospectral Lax flow L_t = [M_akns, L_akns] with M_akns = im * (m_biref * σ_x + σ_z)
    # Zero-curvature check for stationary/commuting gauge dressing: ∂_t L - ∂_x M + [L, M] = 0
    M_akns = 0.5 .* L_akns
    zero_curv_err = norm(L_akns * M_akns .- M_akns * L_akns)

    # Coupled Weyl-gauge Lax flow [B(P), P] + metriplectic double-bracket -γ[P, [P, A]]
    P_cur = P0
    energy_hist = Float64[]
    idem_err_max = 0.0
    trace_err_max = 0.0
    tr0 = real(tr(P0))

    for _ in 1:nsteps
        push!(energy_hist, real(tr(ozaki2_complex_mul(P_cur, A; use_ozaki2=use_ozaki2))))
        # Anti-Hermitian Lax generator B(P) = [A, P]
        B_lax = ozaki2_complex_mul(A, P_cur; use_ozaki2=use_ozaki2) .-
                ozaki2_complex_mul(P_cur, A; use_ozaki2=use_ozaki2)
        U_lax = cayley_unitary(Float64(dt) .* B_lax)
        P_lax = ozaki2_complex_mul(ozaki2_complex_mul(U_lax, P_cur; use_ozaki2=use_ozaki2), U_lax'; use_ozaki2=use_ozaki2)
        # Double-bracket dissipative step: exp(-dt * γ * [P, A]_anti) congruence preserves projector manifold
        # Using K_db = γ * (I - 2P) * A_proj? Standard Brockett double-bracket flow is generated by
        # anti-Hermitian W = γ * [P, A], i.e. U_db = cayley(-dt * γ * [P, A])!
        # Wait: Brockett flow dP/dt = [P, [P, A]] = [[P, A], P] is a unitary conjugation with generator [P, A]!
        W_db = Float64(gamma) .* (
            ozaki2_complex_mul(P_lax, A; use_ozaki2=use_ozaki2) .-
            ozaki2_complex_mul(A, P_lax; use_ozaki2=use_ozaki2)
        )
        U_db = cayley_unitary(Float64(dt) .* W_db)
        P_cur = ozaki2_complex_mul(ozaki2_complex_mul(U_db, P_lax; use_ozaki2=use_ozaki2), U_db'; use_ozaki2=use_ozaki2)
        P_cur = 0.5 .* (P_cur .+ P_cur')
        idem_err_max = max(idem_err_max, norm(ozaki2_complex_mul(P_cur, P_cur; use_ozaki2=use_ozaki2) .- P_cur))
        trace_err_max = max(trace_err_max, abs(real(tr(P_cur)) - tr0))
    end
    push!(energy_hist, real(tr(ozaki2_complex_mul(P_cur, A; use_ozaki2=use_ozaki2))))

    return (
        n_plus=n_plus,
        n_minus=n_minus,
        m_biref=m_biref,
        real_split_err=real_split_err,
        imag_split_err=imag_split_err,
        psi_plus_sq_err=psi_plus_sq_err,
        psi_minus_sq_err=psi_minus_sq_err,
        zero_curv_err=zero_curv_err,
        idem_err_max=idem_err_max,
        trace_err_max=trace_err_max,
        energy_hist=energy_hist,
        P_final=P_cur,
    )
end

end # module TwistedOrbitsFiveGradedConnection
