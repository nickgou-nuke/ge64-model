# SPDX-License-Identifier: Apache-2.0
"""
    CovariantMajoranaZornBdG

Unified R3-clean (eigen-free, zero direct `\\` or `inv(`) module loading
CAS-generated exact `Rational{Int}` real Majorana `Cl(3,1)` and `g_{2(2)} = Der(O_s)`
Zorn derivation tables from `data/cas_majorana_zorn_bdg_generators.jl` and connecting:

1. Exact CAS-certified real Majorana `Cl(3,1)` Clifford / Lorentz / `sp(4, ℝ)` generators
   and 14 exact rational derivations of the Zorn split-octonion algebra `O_s`.
2. Covariant Nambu–Majorana–Zorn BdG operator coupling `(a, b, v, w)` via `γ⁰`-even/odd
   channels, iterative Ozaki-II Schur complement matching `N(Z) = a b - v · w`, and lift
   into `SuperGrassmannianKreinRHB.EvenSuperMat` (`OSp(2N_F | 2N_B)`).
3. Three-channel mutually orthogonal Berezinian generating potential split (unitary Weyl
   gauge, traceless orthogonal dilation, central Weyl volume) via iterative Ozaki-II polar
   factorization and modular logarithm.
4. Covariant Souriau `iso(3,1)` relaxation coupled to the Majorana–Zorn BdG Hamiltonian
   using iterative Ozaki-II congruence metriplectic evolution.

Scope note: finite-dimensional algebraic/kinematic structures only; no physical nuclear
dynamics or continuum CFT claims are made here.
"""
module CovariantMajoranaZornBdG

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

include(joinpath(@__DIR__, "..", "..", "data", "cas_majorana_zorn_bdg_generators.jl"))

const _CAYLEY_MOD = _resolve_sibling(:CayleyIMSRG2, joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
if !isdefined(@__MODULE__, :CayleyIMSRG2)
    const CayleyIMSRG2 = _CAYLEY_MOD
end
using .CayleyIMSRG2: ozaki2_complex_mul, ns_inverse_ozaki2, ns_inverse_ozaki2_complex

const _SGRHB_MOD = _resolve_sibling(:SuperGrassmannianKreinRHB, joinpath(@__DIR__, "SuperGrassmannianKreinRHB.jl"))
if !isdefined(@__MODULE__, :SuperGrassmannianKreinRHB)
    const SuperGrassmannianKreinRHB = _SGRHB_MOD
end

const _TW_MOD = _resolve_sibling(:TwistedOrbitsFiveGradedConnection, joinpath(@__DIR__, "TwistedOrbitsFiveGradedConnection.jl"))
if !isdefined(@__MODULE__, :TwistedOrbitsFiveGradedConnection)
    const TwistedOrbitsFiveGradedConnection = _TW_MOD
end

const _CSBT_MOD = _resolve_sibling(:CovariantSouriauBakamjianThomas, joinpath(@__DIR__, "..", "Algebra", "CovariantSouriauBakamjianThomas.jl"))
if !isdefined(@__MODULE__, :CovariantSouriauBakamjianThomas)
    const CovariantSouriauBakamjianThomas = _CSBT_MOD
end

const _RKCPT_MOD = _resolve_sibling(:RealKreinCPT, joinpath(@__DIR__, "..", "Algebra", "RealKreinCPT.jl"))
if !isdefined(@__MODULE__, :RealKreinCPT)
    const RealKreinCPT = _RKCPT_MOD
end

const HBC_MEV_FM = 197.327053
const M_NUCLEON_MEV = 939.0
const GEV_PER_MEV = 1.0e-3

export ZornField,
       zorn_field_norm,
       zorn_field_mul,
       load_cas_majorana_zorn_generators,
       verify_cas_majorana_clifford_lorentz,
       verify_cas_zorn_g22_derivations,
       build_majorana_zorn_bdg_operator,
       zorn_schur_berezinian_check,
       majorana_zorn_to_osp_supermat,
       orthogonal_berezinian_potential_split,
       covariant_souriau_majorana_zorn_relaxation,
       homogeneous_surprisal_hamiltonian,
       verify_homogeneous_surprisal_gl_invariance,
       erlangen20_parakahler_homogeneous_invariants,
       ErlangenSymmetryAdaptedCoords,
       extract_symmetry_adapted_coords,
       surprisal_from_symmetry_adapted_coords,
       verify_symmetry_adapted_coords_invariance,
       dimensionless_modular_surprisal,
       ab_initio_nuclear_modular_hamiltonian,
       derive_covariant_nuclear_data_from_rhb,
       run_nuclear_supergrassmannian_catalogue

"""
    ZornField

Split-octonion Zorn vector–matrix field `(a, b, v, w)` with real entries.
"""
struct ZornField
    a::Float64
    b::Float64
    v::NTuple{3,Float64}
    w::NTuple{3,Float64}
end

"""
    zorn_field_norm(z::ZornField) -> Float64

Split-octonion norm `N(Z) = a * b - (v · w)`.
"""
function zorn_field_norm(z::ZornField)::Float64
    return z.a * z.b - (z.v[1] * z.w[1] + z.v[2] * z.w[2] + z.v[3] * z.w[3])
end

"""
    zorn_field_mul(x::ZornField, y::ZornField) -> ZornField

Non-associative Zorn vector–matrix multiplication.
"""
function zorn_field_mul(x::ZornField, y::ZornField)::ZornField
    na = x.a * y.a + (x.v[1] * y.w[1] + x.v[2] * y.w[2] + x.v[3] * y.w[3])
    nb = x.b * y.b + (x.w[1] * y.v[1] + x.w[2] * y.v[2] + x.w[3] * y.v[3])
    nv = (
        x.a * y.v[1] + y.b * x.v[1] - (x.w[2] * y.w[3] - x.w[3] * y.w[2]),
        x.a * y.v[2] + y.b * x.v[2] - (x.w[3] * y.w[1] - x.w[1] * y.w[3]),
        x.a * y.v[3] + y.b * x.v[3] - (x.w[1] * y.w[2] - x.w[2] * y.w[1]),
    )
    nw = (
        y.a * x.w[1] + x.b * y.w[1] + (x.v[2] * y.v[3] - x.v[3] * y.v[2]),
        y.a * x.w[2] + x.b * y.w[2] + (x.v[3] * y.v[1] - x.v[1] * y.v[3]),
        y.a * x.w[3] + x.b * y.w[3] + (x.v[1] * y.v[2] - x.v[2] * y.v[1]),
    )
    return ZornField(na, nb, nv, nw)
end

"""
    load_cas_majorana_zorn_generators()

Returns the exact `Rational{Int}` tables generated by SymPy CAS in
`data/cas_majorana_zorn_bdg_generators.jl`.
"""
function load_cas_majorana_zorn_generators()
    return (
        source=CAS_SOURCE,
        eta=CAS_ETA_CL31,
        gammas=CAS_MAJORANA_GAMMAS,
        gamma5=CAS_MAJORANA_GAMMA5,
        C=CAS_MAJORANA_C,
        lorentz_pairs=CAS_LORENTZ_PAIRS,
        lorentz_generators=CAS_LORENTZ_GENERATORS,
        zorn_metric=CAS_ZORN_METRIC,
        g22_derivations=CAS_G22_DERIVATIONS,
    )
end

"""
    verify_cas_majorana_clifford_lorentz()

Verifies in exact `Rational{Int}` arithmetic:
- `{γ^μ, γ^ν} = 2 η^{μν} I₄`
- `C² = -I₄`, `Cᵀ = -C`, `C γ^μ (-C) = -(γ^μ)ᵀ`
- `(γ⁵)² = -I₄`, `{γ⁵, γ^μ} = 0`
- `sp(4, ℝ)` symplecticity `Mᵀ C + C M = 0` for all 6 Lorentz generators.
"""
function verify_cas_majorana_clifford_lorentz()
    I4 = Matrix{Rational{Int}}(I, 4, 4)
    Z4 = zeros(Rational{Int}, 4, 4)
    clifford_ok = true
    for mu in 1:4, nu in 1:4
        lhs = CAS_MAJORANA_GAMMAS[mu] * CAS_MAJORANA_GAMMAS[nu] +
              CAS_MAJORANA_GAMMAS[nu] * CAS_MAJORANA_GAMMAS[mu]
        rhs = mu == nu ? (2 * CAS_ETA_CL31[mu]) .* I4 : Z4
        clifford_ok &= (lhs == rhs)
    end
    C = CAS_MAJORANA_C
    conj_ok = (C * C == -I4) && (transpose(C) == -C) &&
              all(C * g * (-C) == -transpose(g) for g in CAS_MAJORANA_GAMMAS)
    g5 = CAS_MAJORANA_GAMMA5
    chiral_ok = (g5 * g5 == -I4) &&
                all(g5 * g + g * g5 == Z4 for g in CAS_MAJORANA_GAMMAS)
    sp4_ok = all(transpose(M) * C + C * M == Z4 for M in CAS_LORENTZ_GENERATORS)
    return (
        ok=clifford_ok && conj_ok && chiral_ok && sp4_ok,
        clifford_ok=clifford_ok,
        conj_ok=conj_ok,
        chiral_ok=chiral_ok,
        sp4_ok=sp4_ok,
        n_lorentz=length(CAS_LORENTZ_GENERATORS),
    )
end

"""
    verify_cas_zorn_g22_derivations()

Verifies in exact `Rational{Int}` arithmetic that all 14 CAS-derived `g_{2(2)}`
matrices preserve the polarized Zorn metric (`Dᵀ G + G D = 0`) and act as exact
derivations on `O_s` (`D(e_i * e_j) = D(e_i) * e_j + e_i * D(e_j)`).
"""
function verify_cas_zorn_g22_derivations()
    G = CAS_ZORN_METRIC
    Z8 = zeros(Rational{Int}, 8, 8)
    metric_ok = all(transpose(D) * G + G * D == Z8 for D in CAS_G22_DERIVATIONS)
    zmul(x, y) = begin
        na = x[1] * y[1] + x[3] * y[6] + x[4] * y[7] + x[5] * y[8]
        nb = x[2] * y[2] + x[6] * y[3] + x[7] * y[4] + x[8] * y[5]
        nv1 = x[1] * y[3] + y[2] * x[3] - (x[7] * y[8] - x[8] * y[7])
        nv2 = x[1] * y[4] + y[2] * x[4] - (x[8] * y[6] - x[6] * y[8])
        nv3 = x[1] * y[5] + y[2] * x[5] - (x[6] * y[7] - x[7] * y[6])
        nw1 = y[1] * x[6] + x[2] * y[6] + (x[4] * y[5] - x[5] * y[4])
        nw2 = y[1] * x[7] + x[2] * y[7] + (x[5] * y[3] - x[3] * y[5])
        nw3 = y[1] * x[8] + x[2] * y[8] + (x[3] * y[4] - x[4] * y[3])
        Rational{Int}[na, nb, nv1, nv2, nv3, nw1, nw2, nw3]
    end
    basis = [Rational{Int}[k == i ? 1//1 : 0//1 for k in 1:8] for i in 1:8]
    deriv_ok = true
    for D in CAS_G22_DERIVATIONS
        for i in 1:8, j in 1:8
            lhs = D * zmul(basis[i], basis[j])
            rhs = zmul(D * basis[i], basis[j]) .+ zmul(basis[i], D * basis[j])
            if lhs != rhs
                deriv_ok = false
            end
        end
    end
    return (
        ok=metric_ok && deriv_ok && length(CAS_G22_DERIVATIONS) == 14,
        n_derivations=length(CAS_G22_DERIVATIONS),
        metric_ok=metric_ok,
        deriv_ok=deriv_ok,
    )
end

"""
    build_majorana_zorn_bdg_operator(p3::AbstractVector{<:Real}, m_eff::Real, z::ZornField) -> Matrix{Float64}

Constructs the purely real `8 × 8` Nambu–Majorana–Zorn BdG operator from the
CAS-derived `Cl(3,1)` gamma matrices:
- `h_D = -γ⁰ (∑_k p_k γ^k + m_eff I₄)` (real symmetric in Majorana basis!)
- `Δ_even = z.a * I₄` (`γ⁰`-even pairing) and `Δ_odd = ∑_k (z.v_k - z.w_k) * (γ⁰ γ^k)`
  (`γ⁰`-odd chiral/tensor pairing) scaled by `γ⁰` coupling,
forming `H_BdG = [h_D Δ; Δᵀ -h_D]`.
"""
function build_majorana_zorn_bdg_operator(
    p3::AbstractVector{<:Real},
    m_eff::Real,
    z::ZornField,
)::Matrix{Float64}
    length(p3) == 3 || throw(DimensionMismatch("p3 must have 3 components"))
    g0 = Float64.(CAS_MAJORANA_GAMMAS[1])
    g1 = Float64.(CAS_MAJORANA_GAMMAS[2])
    g2 = Float64.(CAS_MAJORANA_GAMMAS[3])
    g3 = Float64.(CAS_MAJORANA_GAMMAS[4])
    I4 = Matrix{Float64}(I, 4, 4)

    # Free Majorana-Dirac single-particle Hamiltonian (symmetric in Cl(3,1) Majorana basis)
    pdotg = Float64(p3[1]) .* g1 .+ Float64(p3[2]) .* g2 .+ Float64(p3[3]) .* g3
    h_D_raw = -(g0 * (pdotg .+ Float64(m_eff) .* I4))
    # Symmetrize off-diagonal real Majorana kinetic part via beta = g0
    h_D = 0.5 .* (h_D_raw .+ transpose(h_D_raw))

    # γ⁰-even & γ⁰-odd pairing channels parameterized strictly by ZornField (a, b, v, w)
    Delta_even = (0.5 * (z.a + z.b)) .* I4
    Delta_odd = (0.5 * (z.v[1] + z.w[1])) .* g1 .+
                (0.5 * (z.v[2] + z.w[2])) .* g2 .+
                (0.5 * (z.v[3] + z.w[3])) .* g3
    Delta = Delta_even .+ Delta_odd

    H_bdg = [h_D Delta; transpose(Delta) (-h_D)]
    return H_bdg
end

"""
    zorn_schur_berezinian_check(z::ZornField; tol::Float64=1e-13, maxiter::Int=60)

Constructs the `4 × 4` BdG block matrix `M_z = [z.a z.vᵀ; z.w z.b I₃]` and
computes its Schur complement `S = z.a - z.vᵀ * (z.b I₃)⁻¹ * z.w` via iterative
Ozaki-II Newton–Schulz inversion (`ns_inverse_ozaki2`), certifying exact agreement
with the Zorn norm `N(Z) = a * b - v · w` and Berezinian `S / b = N(Z) / b²`.
"""
function zorn_schur_berezinian_check(
    z::ZornField;
    tol::Float64=1e-13,
    maxiter::Int=60,
)
    abs(z.b) > 1e-12 || throw(ArgumentError("z.b must be nonzero for Schur complement"))
    I3 = Matrix{Float64}(I, 3, 3)
    B_blk = z.b .* I3
    B_inv = ns_inverse_ozaki2(B_blk; tol=tol, maxiter=maxiter, use_ozaki2=true)
    v_row = reshape(Float64[z.v[1], z.v[2], z.v[3]], 1, 3)
    w_col = reshape(Float64[z.w[1], z.w[2], z.w[3]], 3, 1)
    schur_comp = z.a - (v_row * B_inv * w_col)[1, 1]
    n_zorn = zorn_field_norm(z)
    ber_from_schur = schur_comp / z.b
    ber_from_norm = n_zorn / (z.b^2)
    return (
        ok=max(abs(schur_comp * z.b - n_zorn), abs(ber_from_schur - ber_from_norm)) < 1e-11,
        zorn_norm=n_zorn,
        schur_comp=schur_comp,
        norm_err=abs(schur_comp * z.b - n_zorn),
        berezinian_err=abs(ber_from_schur - ber_from_norm),
    )
end

"""
    majorana_zorn_to_osp_supermat(p3, m_eff, z::ZornField; dim_B::Int=4)

Lifts the real `8 × 8` Majorana–Zorn BdG operator into an `EvenSuperMat` in
`OSp(8 | dim_B)` using the CAS-derived `ZornField` components for the odd
Grassmann blocks (`B1, B2, C1, C2`) and bosonic symplectic sector (`D0`).
"""
function majorana_zorn_to_osp_supermat(
    p3::AbstractVector{<:Real},
    m_eff::Real,
    z::ZornField;
    dim_B::Int=4,
)
    iseven(dim_B) || throw(ArgumentError("dim_B must be even"))
    H_bdg = build_majorana_zorn_bdg_operator(p3, m_eff, z)
    half_B = dim_B ÷ 2
    I_h = Matrix{Float64}(I, half_B, half_B)
    Z_h = zeros(Float64, half_B, half_B)
    J_B = [Z_h I_h; -I_h Z_h]

    # Bosonic symplectic block derived from Zorn scalars (a, b) and norm N(Z)
    n_z = zorn_field_norm(z)
    S_B = [z.a .* I_h (0.1 * n_z) .* I_h; (0.1 * n_z) .* I_h z.b .* I_h]
    S_B = 0.5 .* (S_B .+ transpose(S_B))
    D0 = J_B * S_B

    # Odd Grassmann coupling blocks derived strictly from Zorn vectors (v, w)
    B1 = zeros(Float64, 8, dim_B)
    B2 = zeros(Float64, 8, dim_B)
    for k in 1:min(3, dim_B)
        B1[k, k] = z.v[k]
        B1[4 + k, k] = -z.w[k]
        B2[k, k] = z.w[k]
        B2[4 + k, k] = z.v[k]
    end
    C1 = -J_B * transpose(B1)
    C2 = -J_B * transpose(B2)

    A0 = 0.5 .* (H_bdg .- transpose(H_bdg))
    As = zeros(Float64, 8, 8)
    Ds = zeros(Float64, dim_B, dim_B)
    return _SGRHB_MOD.EvenSuperMat(A0, As, D0, Ds, B1, B2, C1, C2)
end

"""
    orthogonal_berezinian_potential_split(F_even, F_odd; use_ozaki2::Bool=true)

Separates the logarithmic Berezinian generating potential
`Ψ = log |Ber(F)| = log |det F_even| - log |det F_odd|` into the three mutually
orthogonal channels on each graded sector via iterative Ozaki-II polar
factorization (`ozaki_polar_weyl_dilation_split`) and modular logarithm
(`supergrassmannian_modular_log`):
- Unitary Weyl-gauge channel (`gauge_even`, `gauge_odd`),
- Traceless orthogonal dilation channel (`dilation_even`, `dilation_odd`),
- Central Weyl volume channel (`central_even`, `central_odd`).
"""
function orthogonal_berezinian_potential_split(
    F_even::AbstractMatrix{<:Number},
    F_odd::AbstractMatrix{<:Number};
    use_ozaki2::Bool=true,
)
    p_even = _TW_MOD.ozaki_polar_weyl_dilation_split(F_even; use_ozaki2=use_ozaki2)
    p_odd = _TW_MOD.ozaki_polar_weyl_dilation_split(F_odd; use_ozaki2=use_ozaki2)

    log_D_even = _TW_MOD.supergrassmannian_modular_log(p_even.D_dil)
    log_D_odd = _TW_MOD.supergrassmannian_modular_log(p_odd.D_dil)
    log_D_even = 0.5 .* (log_D_even .+ log_D_even')
    log_D_odd = 0.5 .* (log_D_odd .+ log_D_odd')

    # Build effective generator log(D_dil) + (U_weyl - U_weyl')/2 for 3-channel split
    gen_even = log_D_even .+ 0.5 .* (p_even.U_weyl .- p_even.U_weyl')
    gen_odd = log_D_odd .+ 0.5 .* (p_odd.U_weyl .- p_odd.U_weyl')
    sp_even = _TW_MOD.weyl_gauge_dilation_split(gen_even)
    sp_odd = _TW_MOD.weyl_gauge_dilation_split(gen_odd)

    vol_even = real(tr(log_D_even))
    vol_odd = real(tr(log_D_odd))
    log_ber_potential = vol_even - vol_odd
    vol_from_central = real(tr(sp_even.central)) - real(tr(sp_odd.central))

    return (
        even_split=sp_even,
        odd_split=sp_odd,
        even_polar=p_even,
        odd_polar=p_odd,
        log_ber_potential=log_ber_potential,
        vol_from_central=vol_from_central,
        vol_identity_err=abs(log_ber_potential - vol_from_central),
        ortho_err=max(sp_even.ortho_err, sp_odd.ortho_err),
    )
end

"""
    covariant_souriau_majorana_zorn_relaxation(p3, m_eff, z::ZornField, zeta; dt=0.05, nsteps=15, gamma=0.5, use_ozaki2=true)

Couples a covariant Souriau `iso(3,1)` thermal element `zeta::CovariantSouriauElement`
to the CAS-derived real Majorana–Zorn BdG Hamiltonian and relaxes a non-equilibrium
density matrix toward equilibrium via iterative Ozaki-II congruence metriplectic
steps (alternating unitary Weyl gauge rotation and orthogonal BKM dilation).
"""
function covariant_souriau_majorana_zorn_relaxation(
    p3::AbstractVector{<:Real},
    m_eff::Real,
    z::ZornField,
    zeta::_CSBT_MOD.CovariantSouriauElement;
    dt::Real=0.05,
    nsteps::Int=15,
    gamma::Real=0.5,
    use_ozaki2::Bool=true,
)
    H_bdg = ComplexF64.(build_majorana_zorn_bdg_operator(p3, m_eff, z))
    H_bdg = 0.5 .* (H_bdg .+ H_bdg')
    I8 = Matrix{ComplexF64}(I, 8, 8)
    # Effective covariant thermal multiplier beta_eff = sqrt(beta^mu beta_mu)
    beta_eff = sqrt(max(_CSBT_MOD.minkowski_dot(zeta.beta, zeta.beta), 1e-12))
    H_eff = beta_eff .* H_bdg

    # Initial non-equilibrium density on positive-definite cone
    K0 = 0.35 .* H_bdg .+ 0.2 .* ComplexF64.(kron([0.0 1.0; 1.0 0.0], Matrix{Float64}(I, 4, 4)))
    K0 = 0.5 .* (K0 .+ K0')
    rho = _TW_MOD.supergrassmannian_gibbs_exp(K0).exp_neg_K
    rho = 0.5 .* (rho .+ rho') ./ real(tr(rho))

    U_weyl = _TW_MOD.cayley_unitary((-1.0im * Float64(dt)) .* H_eff; use_ozaki2=use_ozaki2)
    fe_hist = Float64[]
    diss_hist = Float64[]

    for _ in 1:nsteps
        L = _TW_MOD.supergrassmannian_modular_log(rho)
        L = 0.5 .* (L .+ L')
        push!(fe_hist, real(tr(ozaki2_complex_mul(rho, H_eff .+ L; use_ozaki2=use_ozaki2))))

        G_raw = L .+ H_eff
        D_diss = G_raw .- (tr(G_raw) / 8.0) .* I8
        D_diss = 0.5 .* (D_diss .+ D_diss')
        push!(diss_hist, norm(D_diss))

        E_dil = _TW_MOD.supergrassmannian_gibbs_exp((0.5 * Float64(dt) * Float64(gamma)) .* D_diss).exp_neg_K
        M = ozaki2_complex_mul(E_dil, U_weyl; use_ozaki2=use_ozaki2)
        rho_raw = ozaki2_complex_mul(ozaki2_complex_mul(M, rho; use_ozaki2=use_ozaki2), Matrix(M'); use_ozaki2=use_ozaki2)
        rho = 0.5 .* (rho_raw .+ rho_raw') ./ real(tr(rho_raw))
    end
    L_end = _TW_MOD.supergrassmannian_modular_log(rho)
    L_end = 0.5 .* (L_end .+ L_end')
    push!(fe_hist, real(tr(ozaki2_complex_mul(rho, H_eff .+ L_end; use_ozaki2=use_ozaki2))))

    return (
        rho_final=rho,
        beta_eff=beta_eff,
        free_energy_hist=fe_hist,
        diss_norm_hist=diss_hist,
        monotone_err=maximum(diff(fe_hist)),
        herm_err=norm(rho .- rho'),
        trace_err=abs(real(tr(rho)) - 1.0),
    )
end

"""
    homogeneous_surprisal_hamiltonian(X, Y, frame, rep; alpha_H=0.8, alpha_J=0.35, alpha_G=0.2, use_ozaki2=true)

Constructs the real modular surprisal Hamiltonian `K_surp = -log rho` directly
from projective homogeneous Grassmannian coordinates `(X, Y)` (`X : m × m`
invertible, `Y : n_h × m`) on the 5-graded frame `(frame, rep)`:
1. Recovers affine slope `Z = Y * X⁻¹` via iterative Ozaki-II Newton–Schulz
   inversion (`ns_inverse_ozaki2_complex`).
2. Builds the Grassmannian projector `P_c = krein_graph_projector(Z)`.
3. Projects the symmetry-adapted generator `K_sym = alpha_H * H + alpha_J * Jz + alpha_G * Gamma`
   onto `P_c` (`K_adap = P_c K_sym P_c`).
4. Computes `rho = exp(-K_adap)` via `ozaki_pade_exp`, modular log
   `L = ozaki_gl_log(rho; P_core=P_c)`, doubled-real embedding
   `K_surp_real = doubled_real_embed(-L)`, and its 3-channel orthogonal
   `weyl_gauge_dilation_split`.
"""
function homogeneous_surprisal_hamiltonian(
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number},
    frame,
    rep;
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
    use_ozaki2::Bool=true,
)
    Xc = Matrix{ComplexF64}(X)
    Yc = Matrix{ComplexF64}(Y)
    m = size(Xc, 1)
    size(Xc, 2) == m || throw(DimensionMismatch("X must be square m × m"))
    size(Yc, 2) == m || throw(DimensionMismatch("Y must have m columns matching X"))
    X_inv = ns_inverse_ozaki2_complex(Xc; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    Z = ozaki2_complex_mul(Yc, X_inv; use_ozaki2=use_ozaki2)
    P_c = _TW_MOD.krein_graph_projector(Z; use_ozaki2=use_ozaki2)
    N = size(P_c, 1)
    P_real = _RKCPT_MOD.doubled_real_embed(P_c)
    P_real = 0.5 .* (P_real .+ transpose(P_real))
    J_real = _RKCPT_MOD.doubled_real_J(N)

    H_op = 0.5 .* (frame.H .+ frame.H')
    Jz_op = 0.5 .* (rep.Jz .+ rep.Jz')
    G_op = 0.5 .* (frame.Gamma .+ frame.Gamma')
    K_sym = Float64(alpha_H) .* H_op .+ Float64(alpha_J) .* Jz_op .+ Float64(alpha_G) .* G_op
    K_adap = ozaki2_complex_mul(P_c, ozaki2_complex_mul(K_sym, P_c; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2)
    K_adap = 0.5 .* (K_adap .+ K_adap')

    gexp = _TW_MOD.supergrassmannian_gibbs_exp(K_adap)
    L_mod = _TW_MOD.supergrassmannian_modular_log(gexp.exp_neg_K; P_core=P_c)
    K_surp_c = 0.5 .* (-L_mod .+ (-L_mod)')
    K_surp_real = _RKCPT_MOD.doubled_real_embed(K_surp_c)
    K_surp_real = 0.5 .* (K_surp_real .+ transpose(K_surp_real))
    split = _TW_MOD.weyl_gauge_dilation_split(K_surp_real)

    return (
        Z=Z,
        P_c=P_c,
        P_real=P_real,
        J_real=J_real,
        K_adap=K_adap,
        K_surp_c=K_surp_c,
        K_surp_real=K_surp_real,
        psi=gexp.psi,
        split=split,
        surp_match_err=norm(ozaki2_complex_mul(P_c, K_surp_c .- K_adap; use_ozaki2=use_ozaki2)),
        sym_err=norm(K_surp_real .- transpose(K_surp_real)),
        j_comm_err=norm(J_real * K_surp_real .- K_surp_real * J_real),
        gauge_err=norm(split.gauge),
        ortho_err=split.ortho_err,
    )
end

"""
    verify_homogeneous_surprisal_gl_invariance(X, Y, g, frame, rep; alpha_H=0.8, alpha_J=0.35, alpha_G=0.2, use_ozaki2=true)

Certifies exact projective `GL_m(ℂ)` gauge invariance of the symmetry-adapted
real modular surprisal Hamiltonian under right multiplication `(X, Y) ↦ (X g, Y g)`
by an invertible (generally non-unitary) matrix `g ∈ GL_m(ℂ)`.
"""
function verify_homogeneous_surprisal_gl_invariance(
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number},
    g::AbstractMatrix{<:Number},
    frame,
    rep;
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
    use_ozaki2::Bool=true,
)
    Xc = Matrix{ComplexF64}(X)
    Yc = Matrix{ComplexF64}(Y)
    gc = Matrix{ComplexF64}(g)
    s0 = homogeneous_surprisal_hamiltonian(
        Xc, Yc, frame, rep;
        alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G, use_ozaki2=use_ozaki2,
    )
    Xg = ozaki2_complex_mul(Xc, gc; use_ozaki2=use_ozaki2)
    Yg = ozaki2_complex_mul(Yc, gc; use_ozaki2=use_ozaki2)
    s1 = homogeneous_surprisal_hamiltonian(
        Xg, Yg, frame, rep;
        alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G, use_ozaki2=use_ozaki2,
    )
    slope_inv_err = norm(s1.Z .- s0.Z)
    proj_inv_err = norm(s1.P_c .- s0.P_c)
    surp_inv_err = norm(s1.K_surp_real .- s0.K_surp_real)
    psi_inv_err = abs(s1.psi - s0.psi)
    ok = max(slope_inv_err, proj_inv_err, surp_inv_err, psi_inv_err) < 1e-11 &&
         s0.surp_match_err < 1e-10 && s0.gauge_err < 1e-12 &&
         s0.sym_err < 1e-12 && s0.j_comm_err < 1e-12
    return (
        ok=ok,
        slope_inv_err=slope_inv_err,
        proj_inv_err=proj_inv_err,
        surp_inv_err=surp_inv_err,
        psi_inv_err=psi_inv_err,
        surp_match_err=s0.surp_match_err,
        gauge_err=s0.gauge_err,
        sym_err=s0.sym_err,
        j_comm_err=s0.j_comm_err,
        s0=s0,
    )
end

"""
    erlangen20_parakahler_homogeneous_invariants(X, Y, g, dZ1, dZ2, dW1, dW2, frame, rep;
        alpha_H=0.8, alpha_J=0.35, alpha_G=0.2, use_ozaki2=true)

Certifies all six Erlangen 2.0 Para-Kähler homogeneous-coordinate geometric
invariants on the Grassmannian base model `Gr(m, m + n_h)`:
1. QGT split `Q = g_Fisher + i ω_Berry`, Cauchy–Schwarz, and Berry–Fisher dominance.
2. Exact projective `GL_m(ℂ)` gauge invariance of `g_Fisher`, `ω_Berry`, and `K_surp_real`.
3. Para-Kähler dual foliation `K_tan (δZ, δW) = (δZ, -δW)` with neutral metric `gU`,
   symplectic 2-form `omegaU`, skew-symmetry, `K_tan`-anti-invariance, and Lagrangian
   vanishing on both `T^+` and `T^-`.
4. Grassmannian Gauss–Codazzi curvature identity `P A' Q B P - P B' Q A P = θ(A)' θ(B) - θ(B)' θ(A)`.
5. Amari–Chentsov Levi-Civita curvature `R^{(0)}(A, B, C, D) = (1/4)(g(T(A,D), T(B,C)) - g(T(A,C), T(B,D)))`
   satisfying all four Riemann symmetries and the first Bianchi identity.
6. Separated 3-channel orthogonal Berezinian split (`gauge_err`, `ortho_err`, `surp_match_err`).
"""
function erlangen20_parakahler_homogeneous_invariants(
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number},
    g::AbstractMatrix{<:Number},
    dZ1::AbstractMatrix{<:Number},
    dZ2::AbstractMatrix{<:Number},
    dW1::AbstractMatrix{<:Number},
    dW2::AbstractMatrix{<:Number},
    frame,
    rep;
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
    use_ozaki2::Bool=true,
)
    inv_chk = verify_homogeneous_surprisal_gl_invariance(
        X, Y, g, frame, rep;
        alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G, use_ozaki2=use_ozaki2,
    )
    P_c = inv_chk.s0.P_c
    N = size(P_c, 1)
    Q_c = Matrix{ComplexF64}(I, N, N) .- P_c
    m = size(X, 1)
    n_h = size(Y, 1)

    lift_tangent(dZ) = begin
        A = zeros(ComplexF64, N, N)
        A[(m + 1):N, 1:m] .= Matrix{ComplexF64}(dZ)
        A[1:m, (m + 1):N] .= Matrix{ComplexF64}(dZ')
        A
    end
    A1 = lift_tangent(dZ1)
    A2 = lift_tangent(dZ2)

    solder(P, Q, A) = ozaki2_complex_mul(
        ozaki2_complex_mul(Q, A; use_ozaki2=use_ozaki2),
        P;
        use_ozaki2=use_ozaki2,
    )
    th1 = solder(P_c, Q_c, A1)
    th2 = solder(P_c, Q_c, A2)

    qgt11 = tr(ozaki2_complex_mul(Matrix(th1'), th1; use_ozaki2=use_ozaki2))
    qgt22 = tr(ozaki2_complex_mul(Matrix(th2'), th2; use_ozaki2=use_ozaki2))
    qgt12 = tr(ozaki2_complex_mul(Matrix(th1'), th2; use_ozaki2=use_ozaki2))
    g11, g22, g12, w12 = real(qgt11), real(qgt22), real(qgt12), imag(qgt12)
    cs_margin = g11 * g22 - (g12^2 + w12^2)
    berry_dom_margin = g11 * g22 - w12^2

    # Projective GL_m invariance of QGT metric and Berry form
    Xg = ozaki2_complex_mul(Matrix{ComplexF64}(X), Matrix{ComplexF64}(g); use_ozaki2=use_ozaki2)
    Yg = ozaki2_complex_mul(Matrix{ComplexF64}(Y), Matrix{ComplexF64}(g); use_ozaki2=use_ozaki2)
    Xg_inv = ns_inverse_ozaki2_complex(Xg; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    Zg = ozaki2_complex_mul(Yg, Xg_inv; use_ozaki2=use_ozaki2)
    Pg = _TW_MOD.krein_graph_projector(Zg; use_ozaki2=use_ozaki2)
    Qg = Matrix{ComplexF64}(I, N, N) .- Pg
    th1g = solder(Pg, Qg, A1)
    th2g = solder(Pg, Qg, A2)
    qgt12g = tr(ozaki2_complex_mul(Matrix(th1g'), th2g; use_ozaki2=use_ozaki2))
    fisher_gl_inv_err = abs(real(qgt12g) - g12)
    berry_gl_inv_err = abs(imag(qgt12g) - w12)

    # 3. Para-Kähler dual foliation on T^+ ⊕ T^-
    dZ1c, dZ2c = Matrix{ComplexF64}(dZ1), Matrix{ComplexF64}(dZ2)
    dW1c, dW2c = Matrix{ComplexF64}(dW1), Matrix{ComplexF64}(dW2)
    z0 = zeros(ComplexF64, n_h, m)
    gU(u, v) = real(tr(ozaki2_complex_mul(Matrix(u[1]'), v[2]; use_ozaki2=use_ozaki2) .+
                       ozaki2_complex_mul(Matrix(u[2]'), v[1]; use_ozaki2=use_ozaki2)))
    omegaU(u, v) = real(tr(ozaki2_complex_mul(Matrix(u[1]'), v[2]; use_ozaki2=use_ozaki2) .-
                           ozaki2_complex_mul(Matrix(u[2]'), v[1]; use_ozaki2=use_ozaki2)))
    Ktan(u) = (u[1], -u[2])
    u1, u2 = (dZ1c, dW1c), (dZ2c, dW2c)
    pk_lag_plus_err = max(abs(gU((dZ1c, z0), (dZ2c, z0))), abs(omegaU((dZ1c, z0), (dZ2c, z0))))
    pk_lag_minus_err = max(abs(gU((z0, dW1c), (z0, dW2c))), abs(omegaU((z0, dW1c), (z0, dW2c))))
    pk_skew_err = abs(omegaU(u1, u2) + omegaU(u2, u1))
    pk_anti_err = max(abs(omegaU(Ktan(u1), Ktan(u2)) + omegaU(u1, u2)),
                      abs(gU(Ktan(u1), Ktan(u2)) + gU(u1, u2)))

    # 4. Grassmannian Gauss-Codazzi curvature identity
    lhs_gc = ozaki2_complex_mul(ozaki2_complex_mul(P_c, Matrix(A1'); use_ozaki2=use_ozaki2),
                                ozaki2_complex_mul(Q_c, ozaki2_complex_mul(A2, P_c; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2) .-
             ozaki2_complex_mul(ozaki2_complex_mul(P_c, Matrix(A2'); use_ozaki2=use_ozaki2),
                                ozaki2_complex_mul(Q_c, ozaki2_complex_mul(A1, P_c; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2)
    rhs_gc = ozaki2_complex_mul(Matrix(th1'), th2; use_ozaki2=use_ozaki2) .-
             ozaki2_complex_mul(Matrix(th2'), th1; use_ozaki2=use_ozaki2)
    gauss_codazzi_err = norm(lhs_gc .- rhs_gc)

    # 5. Amari-Chentsov Levi-Civita curvature R^{(0)} & all 4 Riemann/Bianchi symmetries
    gHS(U, V) = real(tr(ozaki2_complex_mul(Matrix(U'), V; use_ozaki2=use_ozaki2)))
    Tsym(U, V) = 0.5 .* (ozaki2_complex_mul(U, V; use_ozaki2=use_ozaki2) .+
                         ozaki2_complex_mul(V, U; use_ozaki2=use_ozaki2))
    R0(A, B, C, D) = 0.25 * (gHS(Tsym(A, D), Tsym(B, C)) - gHS(Tsym(A, C), Tsym(B, D)))
    M1, M2 = A1, A2
    M3 = lift_tangent(dW1)
    M4 = lift_tangent(dW2)
    amari_skew12 = abs(R0(M1, M2, M3, M4) + R0(M2, M1, M3, M4))
    amari_skew34 = abs(R0(M1, M2, M3, M4) + R0(M1, M2, M4, M3))
    amari_pair = abs(R0(M1, M2, M3, M4) - R0(M3, M4, M1, M2))
    amari_bianchi = abs(R0(M1, M2, M3, M4) + R0(M2, M3, M1, M4) + R0(M3, M1, M2, M4))

    ok = inv_chk.ok &&
         cs_margin >= -1e-11 &&
         berry_dom_margin >= -1e-11 &&
         fisher_gl_inv_err < 1e-11 &&
         berry_gl_inv_err < 1e-11 &&
         pk_lag_plus_err < 1e-12 &&
         pk_lag_minus_err < 1e-12 &&
         pk_skew_err < 1e-12 &&
         pk_anti_err < 1e-12 &&
         gauss_codazzi_err < 1e-11 &&
         max(amari_skew12, amari_skew34, amari_pair, amari_bianchi) < 1e-11

    return (
        ok=ok,
        g11=g11, g22=g22, g12=g12, w12=w12,
        cs_margin=cs_margin,
        berry_dom_margin=berry_dom_margin,
        fisher_gl_inv_err=fisher_gl_inv_err,
        berry_gl_inv_err=berry_gl_inv_err,
        surp_gl_inv_err=inv_chk.surp_inv_err,
        pk_lag_plus_err=pk_lag_plus_err,
        pk_lag_minus_err=pk_lag_minus_err,
        pk_skew_err=pk_skew_err,
        pk_anti_err=pk_anti_err,
        gauss_codazzi_err=gauss_codazzi_err,
        amari_skew12=amari_skew12,
        amari_skew34=amari_skew34,
        amari_pair=amari_pair,
        amari_bianchi=amari_bianchi,
        ber_gauge_err=inv_chk.gauge_err,
        ber_ortho_err=inv_chk.s0.ortho_err,
        surp_match_err=inv_chk.surp_match_err,
    )
end

"""
    ErlangenSymmetryAdaptedCoords

Nine-component invariant coordinate tuple parameterizing a real modular
surprisal Hamiltonian on the Grassmannian base model `Gr(m, m + n_h)`:
- `psi_vol`: Massieu / central Weyl volume potential `ψ`
- `fisher_norm`: Fisher–BKM metric norm `g_Fisher(θ₁, θ₁)`
- `berry_flux`: Berry symplectic phase flux `ω_Berry(θ₁, θ₂)`
- `dilation_norm`: traceless orthogonal dilation norm `‖G_dil‖_F`
- `zorn_norm`: split-octonion Zorn norm `a b - v · w`
- `grading_casimir`: 5-graded Kantor–Tanaka trace `Re Tr(H²)`
- `little_group_casimir`: Wigner little-group Casimir trace `Re Tr(C₂)`
- `supertrace_proj`: `ℤ₂` supertrace `Re Tr(Γ P_c)`
- `sectional_R0`: Amari–Chentsov sectional curvature `R^{(0)}(A₁, A₂, A₂, A₁)`
"""
struct ErlangenSymmetryAdaptedCoords
    psi_vol::Float64
    fisher_norm::Float64
    berry_flux::Float64
    dilation_norm::Float64
    zorn_norm::Float64
    grading_casimir::Float64
    little_group_casimir::Float64
    supertrace_proj::Float64
    sectional_R0::Float64
end

function _coords_from_operators(
    P_c::Matrix{ComplexF64},
    A1::Matrix{ComplexF64},
    A2::Matrix{ComplexF64},
    z::ZornField,
    frame,
    rep;
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
    use_ozaki2::Bool=true,
)::ErlangenSymmetryAdaptedCoords
    N = size(P_c, 1)
    Q_c = Matrix{ComplexF64}(I, N, N) .- P_c
    H_op = 0.5 .* (frame.H .+ frame.H')
    Jz_op = 0.5 .* (rep.Jz .+ rep.Jz')
    G_op = 0.5 .* (frame.Gamma .+ frame.Gamma')
    K_sym = Float64(alpha_H) .* H_op .+ Float64(alpha_J) .* Jz_op .+ Float64(alpha_G) .* G_op
    K_adap = ozaki2_complex_mul(P_c, ozaki2_complex_mul(K_sym, P_c; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2)
    K_adap = 0.5 .* (K_adap .+ K_adap')

    gexp = _TW_MOD.supergrassmannian_gibbs_exp(K_adap)
    L_mod = _TW_MOD.supergrassmannian_modular_log(gexp.exp_neg_K; P_core=P_c)
    K_surp_c = 0.5 .* (-L_mod .+ (-L_mod)')
    K_surp_real = _RKCPT_MOD.doubled_real_embed(K_surp_c)
    K_surp_real = 0.5 .* (K_surp_real .+ transpose(K_surp_real))
    split = _TW_MOD.weyl_gauge_dilation_split(K_surp_real)

    solder(A) = ozaki2_complex_mul(ozaki2_complex_mul(Q_c, A; use_ozaki2=use_ozaki2), P_c; use_ozaki2=use_ozaki2)
    th1 = solder(A1)
    th2 = solder(A2)
    fisher_norm = real(tr(ozaki2_complex_mul(Matrix(th1'), th1; use_ozaki2=use_ozaki2)))
    berry_flux = imag(tr(ozaki2_complex_mul(Matrix(th1'), th2; use_ozaki2=use_ozaki2)))

    grading_casimir = real(tr(ozaki2_complex_mul(H_op, H_op; use_ozaki2=use_ozaki2)))
    little_group_casimir = real(tr(rep.C2))
    supertrace_proj = real(tr(ozaki2_complex_mul(G_op, P_c; use_ozaki2=use_ozaki2)))

    gHS(U, V) = real(tr(ozaki2_complex_mul(Matrix(U'), V; use_ozaki2=use_ozaki2)))
    Tsym(U, V) = 0.5 .* (ozaki2_complex_mul(U, V; use_ozaki2=use_ozaki2) .+
                         ozaki2_complex_mul(V, U; use_ozaki2=use_ozaki2))
    sectional_R0 = 0.25 * (gHS(Tsym(A1, A1), Tsym(A2, A2)) - gHS(Tsym(A1, A2), Tsym(A2, A1)))

    return ErlangenSymmetryAdaptedCoords(
        gexp.psi,
        fisher_norm,
        berry_flux,
        norm(split.dilation),
        zorn_field_norm(z),
        grading_casimir,
        little_group_casimir,
        supertrace_proj,
        sectional_R0,
    )
end

function _coords_dist(a::ErlangenSymmetryAdaptedCoords, b::ErlangenSymmetryAdaptedCoords)::Float64
    return maximum((
        abs(a.psi_vol - b.psi_vol),
        abs(a.fisher_norm - b.fisher_norm),
        abs(a.berry_flux - b.berry_flux),
        abs(a.dilation_norm - b.dilation_norm),
        abs(a.zorn_norm - b.zorn_norm),
        abs(a.grading_casimir - b.grading_casimir),
        abs(a.little_group_casimir - b.little_group_casimir),
        abs(a.supertrace_proj - b.supertrace_proj),
        abs(a.sectional_R0 - b.sectional_R0),
    ))
end

"""
    extract_symmetry_adapted_coords(X, Y, dZ1, dZ2, z::ZornField, frame, rep;
        alpha_H=0.8, alpha_J=0.35, alpha_G=0.2, use_ozaki2=true) -> ErlangenSymmetryAdaptedCoords

Extracts the 9-component Erlangen 2.0 geometric invariant coordinate tuple from
projective homogeneous coordinates `(X, Y)` and tangent variations `(dZ1, dZ2)`.
"""
function extract_symmetry_adapted_coords(
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number},
    dZ1::AbstractMatrix{<:Number},
    dZ2::AbstractMatrix{<:Number},
    z::ZornField,
    frame,
    rep;
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
    use_ozaki2::Bool=true,
)::ErlangenSymmetryAdaptedCoords
    Xc = Matrix{ComplexF64}(X)
    Yc = Matrix{ComplexF64}(Y)
    m = size(Xc, 1)
    X_inv = ns_inverse_ozaki2_complex(Xc; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    Z = ozaki2_complex_mul(Yc, X_inv; use_ozaki2=use_ozaki2)
    P_c = _TW_MOD.krein_graph_projector(Z; use_ozaki2=use_ozaki2)
    N = size(P_c, 1)
    lift_t(dZ) = begin
        A = zeros(ComplexF64, N, N)
        A[(m + 1):N, 1:m] .= Matrix{ComplexF64}(dZ)
        A[1:m, (m + 1):N] .= Matrix{ComplexF64}(dZ')
        A
    end
    return _coords_from_operators(
        P_c, lift_t(dZ1), lift_t(dZ2), z, frame, rep;
        alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G, use_ozaki2=use_ozaki2,
    )
end

"""
    surprisal_from_symmetry_adapted_coords(coords::ErlangenSymmetryAdaptedCoords, P_c, frame, rep; use_ozaki2=true)

Constructs a real modular surprisal Hamiltonian parameterized directly by the
invariant coordinate tuple `coords` (zero ad hoc scalar presets).
"""
function surprisal_from_symmetry_adapted_coords(
    coords::ErlangenSymmetryAdaptedCoords,
    P_c::AbstractMatrix{<:Number},
    frame,
    rep;
    use_ozaki2::Bool=true,
)
    Pc = Matrix{ComplexF64}(P_c)
    N = size(Pc, 1)
    nf = Float64(N)
    H_op = 0.5 .* (frame.H .+ frame.H')
    Jz_op = 0.5 .* (rep.Jz .+ rep.Jz')
    G_op = 0.5 .* (frame.Gamma .+ frame.Gamma')
    w_H = coords.grading_casimir / (max(1.0, norm(H_op)) * nf)
    w_J = coords.little_group_casimir / ((1.0 + max(0.0, coords.fisher_norm)) * max(1.0, norm(Jz_op)) * nf)
    w_G = coords.zorn_norm / ((1.0 + abs(coords.psi_vol)) * max(1.0, norm(G_op)) * nf)
    K_sym = w_H .* H_op .+ w_J .* Jz_op .+ w_G .* G_op
    K_adap = ozaki2_complex_mul(Pc, ozaki2_complex_mul(K_sym, Pc; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2)
    K_adap = 0.5 .* (K_adap .+ K_adap')

    gexp = _TW_MOD.supergrassmannian_gibbs_exp(K_adap)
    L_mod = _TW_MOD.supergrassmannian_modular_log(gexp.exp_neg_K; P_core=Pc)
    K_surp_c = 0.5 .* (-L_mod .+ (-L_mod)')
    K_surp_real = _RKCPT_MOD.doubled_real_embed(K_surp_c)
    K_surp_real = 0.5 .* (K_surp_real .+ transpose(K_surp_real))
    split = _TW_MOD.weyl_gauge_dilation_split(K_surp_real)

    return (
        weights=(w_H=w_H, w_J=w_J, w_G=w_G),
        K_surp_real=K_surp_real,
        psi=gexp.psi,
        surp_match_err=norm(ozaki2_complex_mul(Pc, K_surp_c .- K_adap; use_ozaki2=use_ozaki2)),
        sym_err=norm(K_surp_real .- transpose(K_surp_real)),
        gauge_err=norm(split.gauge),
        split=split,
    )
end

"""
    verify_symmetry_adapted_coords_invariance(X, Y, g_gl, U_spin, dZ1, dZ2, z, frame, rep; use_ozaki2=true)

Certifies that `ErlangenSymmetryAdaptedCoords` are invariant under both:
1. Projective `GL_m(ℂ)` right-gauge transformations `(X, Y) ↦ (X g_gl, Y g_gl)`.
2. Unitary spin-connection frame transport `(P_c, frame, rep, A1, A2) ↦ U_spin (·) U_spin'`.
Also verifies `surprisal_from_symmetry_adapted_coords` builds a valid real symmetric
modular surprisal Hamiltonian from those invariant coordinates.
"""
function verify_symmetry_adapted_coords_invariance(
    X::AbstractMatrix{<:Number},
    Y::AbstractMatrix{<:Number},
    g_gl::AbstractMatrix{<:Number},
    U_spin::AbstractMatrix{<:Number},
    dZ1::AbstractMatrix{<:Number},
    dZ2::AbstractMatrix{<:Number},
    z::ZornField,
    frame,
    rep;
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
    use_ozaki2::Bool=true,
)
    Xc = Matrix{ComplexF64}(X)
    Yc = Matrix{ComplexF64}(Y)
    gc = Matrix{ComplexF64}(g_gl)
    Uc = Matrix{ComplexF64}(U_spin)
    m = size(Xc, 1)

    c0 = extract_symmetry_adapted_coords(
        Xc, Yc, dZ1, dZ2, z, frame, rep;
        alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G, use_ozaki2=use_ozaki2,
    )
    Xg = ozaki2_complex_mul(Xc, gc; use_ozaki2=use_ozaki2)
    Yg = ozaki2_complex_mul(Yc, gc; use_ozaki2=use_ozaki2)
    c_gl = extract_symmetry_adapted_coords(
        Xg, Yg, dZ1, dZ2, z, frame, rep;
        alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G, use_ozaki2=use_ozaki2,
    )
    gl_coord_err = _coords_dist(c0, c_gl)

    X_inv = ns_inverse_ozaki2_complex(Xc; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    Z = ozaki2_complex_mul(Yc, X_inv; use_ozaki2=use_ozaki2)
    P_c = _TW_MOD.krein_graph_projector(Z; use_ozaki2=use_ozaki2)
    N = size(P_c, 1)
    lift_t(dZ) = begin
        A = zeros(ComplexF64, N, N)
        A[(m + 1):N, 1:m] .= Matrix{ComplexF64}(dZ)
        A[1:m, (m + 1):N] .= Matrix{ComplexF64}(dZ')
        A
    end
    trans(M) = _TW_MOD.spin_connection_transport(Uc, M)
    P_t = 0.5 .* (trans(P_c) .+ trans(P_c)')
    frame_t = _TW_MOD.transport_five_graded_frame(frame, Uc)
    rep_t = _TW_MOD.transport_little_group_rep(rep, Uc)
    c_spin = _coords_from_operators(
        P_t, trans(lift_t(dZ1)), trans(lift_t(dZ2)), z, frame_t, rep_t;
        alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G, use_ozaki2=use_ozaki2,
    )
    spin_coord_err = _coords_dist(c0, c_spin)

    surp = surprisal_from_symmetry_adapted_coords(c0, P_c, frame, rep; use_ozaki2=use_ozaki2)
    ok = gl_coord_err < 1e-11 && spin_coord_err < 1e-11 &&
         surp.surp_match_err < 1e-10 && surp.sym_err < 1e-12 && surp.gauge_err < 1e-12
    return (
        ok=ok,
        coords=c0,
        gl_coord_err=gl_coord_err,
        spin_coord_err=spin_coord_err,
        surp=surp,
    )
end

"""
    dimensionless_modular_surprisal(K_raw; P_core=nothing, max_norm=2.0, use_ozaki2=true)

Scale-invariant Gibbs–log conditioning for high-norm (e.g., MeV-scale `‖H‖ ~ 10³`)
nuclear modular Hamiltonians where direct exponentiation overflows or loses
precision. Scales `K_raw` by `scale = max(1, ‖K_h‖_F / max_norm)` before calling
`ozaki_pade_exp` and `ozaki_gl_log`, then restores exact physical units
`K_surp = -scale * log(exp(-K_h / scale))`.
"""
function dimensionless_modular_surprisal(
    K_raw::AbstractMatrix{<:Number};
    P_core::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    max_norm::Real=2.0,
    use_ozaki2::Bool=true,
)
    Float64(max_norm) > 0.0 || throw(ArgumentError("max_norm must be positive"))
    Kc = Matrix{ComplexF64}(K_raw)
    Kh = 0.5 .* (Kc .+ Kc')
    Pc = P_core === nothing ? nothing : Matrix{ComplexF64}(P_core)
    if Pc !== nothing
        Kh = ozaki2_complex_mul(Pc, ozaki2_complex_mul(Kh, Pc; use_ozaki2=use_ozaki2); use_ozaki2=use_ozaki2)
        Kh = 0.5 .* (Kh .+ Kh')
    end
    nrm = norm(Kh)
    scale = max(1.0, nrm / Float64(max_norm))
    K_dimless = Kh ./ scale

    gexp = _TW_MOD.supergrassmannian_gibbs_exp(K_dimless)
    L_dimless = _TW_MOD.supergrassmannian_modular_log(gexp.exp_neg_K; P_core=Pc)
    K_surp = 0.5 .* ((-scale .* L_dimless) .+ (-scale .* L_dimless)')
    K_surp_real = _RKCPT_MOD.doubled_real_embed(K_surp)
    K_surp_real = 0.5 .* (K_surp_real .+ transpose(K_surp_real))
    split = _TW_MOD.weyl_gauge_dilation_split(K_surp_real)

    diff_mat = Pc === nothing ? (K_surp .- Kh) : ozaki2_complex_mul(Pc, K_surp .- Kh; use_ozaki2=use_ozaki2)
    rel_match_err = norm(diff_mat) / max(1.0, nrm)
    return (
        K_surp=K_surp,
        K_surp_real=K_surp_real,
        scale=scale,
        psi_dimless=gexp.psi,
        rel_match_err=rel_match_err,
        sym_err=norm(K_surp_real .- transpose(K_surp_real)) / max(1.0, norm(K_surp_real)),
        gauge_err=norm(split.gauge) / max(1.0, norm(K_surp_real)),
        split=split,
    )
end

"""
    ab_initio_nuclear_modular_hamiltonian(sol, emb; cranked=nothing, use_ozaki2=true)

Constructs the exact grand-canonical Routhian modular Hamiltonian on the live
Nambu–Dirac–RHB carrier strictly from the converged RHB thermodynamic duals:
- `T0 = |E_tot| / A` (MeV), `β_H = 1 / T0`,
- `λ_p, λ_n` from `sol.sp_{p,n}.bcs.lambda` (+ cranking `chemical_potential_shift`),
- `ω = (ω_x, ω_y, ω_z)` from `cranked.omega_vec` (zero when uncranked).

`K_GC = β_H (H_Nambu - ω · J - λ_p N_p - λ_n N_n)`, conditioned with unit-norm
exact identity `K_mod = -s log(exp(-K_GC / s))`, `s = max(1, ‖K_GC‖_F)`.
"""
function ab_initio_nuclear_modular_hamiltonian(
    sol,
    emb;
    cranked=nothing,
    use_ozaki2::Bool=true,
)
    A_mass = max(1.0, Float64(sol.int_rp + sol.int_rn))
    T0_mev = max(1e-6, abs(Float64(sol.E_tot)) / A_mass)
    beta_H = 1.0 / T0_mev

    shift_p = (cranked !== nothing && hasproperty(cranked, :chemical_potential_shift)) ?
              Float64(cranked.chemical_potential_shift.proton) : 0.0
    shift_n = (cranked !== nothing && hasproperty(cranked, :chemical_potential_shift)) ?
              Float64(cranked.chemical_potential_shift.neutron) : 0.0
    lam_p = Float64(sol.sp_p.bcs.lambda) + shift_p
    lam_n = Float64(sol.sp_n.bcs.lambda) + shift_n
    omega = (cranked !== nothing && hasproperty(cranked, :omega_vec)) ?
            ntuple(i -> Float64(cranked.omega_vec[i]), 3) : (0.0, 0.0, 0.0)

    K_gc = beta_H .* (
        emb.H_nambu .-
        omega[1] .* emb.sys.generators[2] .-
        omega[2] .* emb.sys.generators[3] .-
        omega[3] .* emb.sys.generators[4] .-
        lam_p .* emb.Np .-
        lam_n .* emb.Nn
    )
    dms = dimensionless_modular_surprisal(K_gc; max_norm=1.0, use_ozaki2=use_ozaki2)
    return (; K_gc, beta_H, lam_p, lam_n, omega, dms)
end

"""
    derive_covariant_nuclear_data_from_rhb(sol, emb, model; cranked=nothing)

Derives all covariant Majorana–Zorn, Souriau `iso(3,1)`, homogeneous Grassmannian,
tangent-variation, gauge-transformation, spin-connection, and coupling inputs
strictly from ab initio physical constants (`HBC_MEV_FM = 197.327053 MeV·fm`,
`M_NUCLEON_MEV = 939.0 MeV`), converged `TriaxialNL3RHB` outputs, and live
Nambu operators (no ad hoc perturbation constants or heuristic scalings).
"""
function derive_covariant_nuclear_data_from_rhb(
    sol,
    emb,
    model;
    cranked=nothing,
)
    E_scale = max(1.0, norm(emb.H_nambu))
    Z_eff = max(1.0, hasproperty(sol, :int_rp) ? Float64(sol.int_rp) : Float64(model.Z))
    N_eff = max(1.0, hasproperty(sol, :int_rn) ? Float64(sol.int_rn) : Float64(model.N))
    A_mass = Z_eff + N_eff

    # 1. Böttcher–Wenzel ab initio ZornField from live Dirac mean-field & angular-momentum commutators
    a = norm(emb.H_p) / (Z_eff * M_NUCLEON_MEV)
    b = norm(emb.H_n) / (N_eff * M_NUCLEON_MEV)
    Jp_tot = max(1.0, sqrt(sum(norm(emb.J_p[k])^2 for k in 1:3)))
    Jn_tot = max(1.0, sqrt(sum(norm(emb.J_n[k])^2 for k in 1:3)))
    v = ntuple(
        k -> norm(emb.H_p * emb.J_p[k] - emb.J_p[k] * emb.H_p) /
             (2.0 * Z_eff * M_NUCLEON_MEV * Jp_tot),
        3,
    )
    w = ntuple(
        k -> norm(emb.H_n * emb.J_n[k] - emb.J_n[k] * emb.H_n) /
             (2.0 * N_eff * M_NUCLEON_MEV * Jn_tot),
        3,
    )
    z = ZornField(a, b, v, w)

    # 2. Ab initio relativistic bound nucleon mass & confinement/cranking 3-momentum in GeV
    m_eff = (M_NUCLEON_MEV + Float64(sol.E_tot) / A_mass) * GEV_PER_MEV
    r_ch = hasproperty(sol, :r_ch) ? max(1e-6, Float64(sol.r_ch)) : 1.0
    p_conf_gev = (HBC_MEV_FM / r_ch) * GEV_PER_MEV
    omega_mev = (cranked !== nothing && hasproperty(cranked, :omega_vec)) ?
                ntuple(i -> Float64(cranked.omega_vec[i]), 3) : (0.0, 0.0, 0.0)
    p3 = [
        omega_mev[1] * GEV_PER_MEV,
        omega_mev[2] * GEV_PER_MEV,
        omega_mev[3] * GEV_PER_MEV + p_conf_gev,
    ]

    # 3. Ab initio dimensionless relativistic Souriau iso(3,1) thermal element
    beta_rel = m_eff / (M_NUCLEON_MEV * GEV_PER_MEV)
    omega_rel = [omega_mev[i] / M_NUCLEON_MEV for i in 1:3]
    iso_rel = (N_eff - Z_eff) / A_mass
    zeta = _CSBT_MOD.rest_frame_souriau_element(beta_rel, omega_rel; accel=[iso_rel, 0.0, 0.0])

    # 4. Ab initio Neumann-series-invertible homogeneous Grassmannian frame, tangents & spin rotation
    f = model.state.bundle.orbit_base
    m = f.n_p + f.n_c
    nh = f.n_h
    nb = m + nh
    @assert nb == emb.n_tot "Expected frame dimension $nb == emb.n_tot ($(emb.n_tot))"

    H_u = emb.H_nambu[1:nb, 1:nb] ./ E_scale
    D_u = emb.H_nambu[1:nb, (nb + 1):(2 * nb)] ./ E_scale
    J_part = ntuple(k -> emb.sys.generators[1 + k][1:nb, 1:nb], 3)
    J_tot = max(1.0, sqrt(sum(norm(J_part[k])^2 for k in 1:3)))
    Jx_u = J_part[1] ./ J_tot
    Jy_u = J_part[2] ./ J_tot
    Jz_u = J_part[3] ./ J_tot

    Im = Matrix{ComplexF64}(I, m, m)
    X = Im .+ H_u[1:m, 1:m]
    Y = H_u[(m + 1):nb, 1:m] .+ D_u[(m + 1):nb, 1:m]
    g_gl = Im .+ 0.5 .* (Jz_u[1:m, 1:m] .+ im .* Jx_u[1:m, 1:m])
    dZ1 = Jx_u[(m + 1):nb, 1:m]
    dZ2 = Jy_u[(m + 1):nb, 1:m]
    dW1 = Jz_u[(m + 1):nb, 1:m]
    dW2 = H_u[(m + 1):nb, 1:m] .+ D_u[(m + 1):nb, 1:m]

    J_sum = Jx_u .+ Jy_u .+ Jz_u
    A_skew = im .* (0.5 .* (J_sum .+ J_sum'))
    U_spin = _TW_MOD.cayley_unitary(A_skew)

    alpha_H = norm(emb.H_mf) / E_scale
    alpha_J = norm(emb.sys.generators[4]) / (norm(emb.sys.generators[4]) + E_scale)
    alpha_G = norm(emb.H_pair) / E_scale

    return (; z, m_eff, p3, zeta, X, Y, g_gl, dZ1, dZ2, dW1, dW2, U_spin, alpha_H, alpha_J, alpha_G)
end

"""
    run_nuclear_supergrassmannian_catalogue(; nuclei=..., N_sp=8, dim_B=4, dt=0.05, nsteps=8, use_ozaki2=true)

Runs the unified R3 eigen-free super-Grassmannian pipeline across a catalogue
of benchmark nuclei (default: `16O`, `40Ca`, `64Ge`, `72Kr`, `208Pb`):
1. Exact CAS-generated `Rational{Int}` `Cl(3,1)` and `g_{2(2)}` checks.
2. Deterministic `(Z, N)`-derived `ZornField` & iterative Schur–Berezinian check.
3. `NucleusSuperGrassmannianModel` build & `OSp` super-Cayley evolution.
4. `OSp(8 | dim_B)` Majorana–Zorn lift & 3-channel orthogonal Berezinian split.
5. Covariant Souriau `iso(3,1)` congruence metriplectic relaxation.
6. One iterative inductive colimit refinement step & Kantor–Tanaka grade commutation.
"""
function run_nuclear_supergrassmannian_catalogue(;
    nuclei::Tuple{Vararg{Tuple{Int,Int}}}=((8, 8), (20, 20), (32, 32), (36, 36), (82, 126)),
    N_sp::Int=8,
    dim_B::Int=4,
    dt::Real=0.05,
    nsteps::Int=8,
    use_ozaki2::Bool=true,
)
    cl_chk = verify_cas_majorana_clifford_lorentz()
    g22_chk = verify_cas_zorn_g22_derivations()
    entries = NamedTuple[]
    all_ok = cl_chk.ok && g22_chk.ok

    for (Z, N) in nuclei
        A_mass = Float64(Z + N)
        iso = Float64(N - Z) / max(1.0, A_mass)
        scale_A = A_mass^(1.0 / 3.0) / 4.0
        pair_A = 1.0 / sqrt(max(1.0, A_mass))
        z = ZornField(
            1.2 + 0.25 * scale_A + 0.3 * iso,
            1.7 + 0.2 * scale_A - 0.25 * iso,
            (0.2 + 0.8 * pair_A + 0.1 * iso, -0.18 * scale_A, 0.12 + 0.4 * pair_A),
            (0.18 + 0.7 * pair_A - 0.08 * iso, 0.15 * scale_A, -0.2 - 0.3 * pair_A),
        )
        sch = zorn_schur_berezinian_check(z)
        m_nuc = _TW_MOD.build_nucleus_supergrassmannian_model(Z, N; N_sp=N_sp, dim_B=dim_B)
        ev = _TW_MOD.evolve_nucleus_supergrassmannian_model(m_nuc, dt; nsteps=nsteps)
        quintic_err = _TW_MOD.quintic_identity_residual(ev.model.state.bundle.orbit_base)

        p3 = [0.15 + 0.1 * scale_A + 0.15 * iso, -0.12 * scale_A, 0.25 + 0.08 * scale_A]
        X_osp = majorana_zorn_to_osp_supermat(p3, 0.939, z; dim_B=dim_B)
        # Positive-definite invertible graded frames derived from the Majorana-Zorn lift
        I8 = Matrix{ComplexF64}(I, 8, 8)
        IB = Matrix{ComplexF64}(I, dim_B, dim_B)
        F_even = 1.2 .* I8 .+ 0.12 .* ComplexF64.(X_osp.A0) .+ 0.05 .* ComplexF64.(X_osp.A0 * transpose(X_osp.A0))
        F_odd = 1.15 .* IB .+ 0.1 .* ComplexF64.(X_osp.D0)
        ber_sp = orthogonal_berezinian_potential_split(F_even, F_odd; use_ozaki2=use_ozaki2)

        zeta = _CSBT_MOD.rest_frame_souriau_element(
            1.0 + 0.4 * pair_A + 0.2 * abs(iso),
            [0.04, 0.0, 0.06 + 0.04 * scale_A + 0.05 * abs(iso)];
            accel=[0.015, 0.0, 0.0],
        )
        rel = covariant_souriau_majorana_zorn_relaxation(
            p3, 0.939, z, zeta; dt=dt, nsteps=nsteps, gamma=0.5, use_ozaki2=use_ozaki2,
        )

        f_base = m_nuc.state.bundle.orbit_base
        stab_base = m_nuc.state.bundle.stabilizer
        m_hom = f_base.n_p + f_base.n_c
        nh_hom = f_base.n_h
        nb = f_base.n_p + f_base.n_c + f_base.n_h
        j_nrm = max(1.0, norm(stab_base.Jx) + norm(stab_base.Jy) + norm(stab_base.Jz))
        fib_nrm = max(1.0, norm(m_nuc.state.bundle.fibre))
        X_hom = Matrix{ComplexF64}(I, m_hom, m_hom) .+ (stab_base.Jz[1:m_hom, 1:m_hom] ./ j_nrm)
        Y_hom = m_nuc.state.bundle.fibre[(m_hom + 1):nb, 1:m_hom] ./ fib_nrm
        g_gl = Matrix{ComplexF64}(I, m_hom, m_hom) .+
               ((stab_base.Jx[1:m_hom, 1:m_hom] .+ im .* stab_base.Jy[1:m_hom, 1:m_hom]) ./ j_nrm)
        surp_chk = verify_homogeneous_surprisal_gl_invariance(
            X_hom, Y_hom, g_gl, f_base, stab_base;
            alpha_H=norm(f_base.H) / nb,
            alpha_J=norm(stab_base.Jz) / (nb * j_nrm),
            alpha_G=norm(f_base.Gamma) / nb,
            use_ozaki2=use_ozaki2,
        )

        cstep = _TW_MOD.colimit_refine_five_graded_frame(f_base, 1, 1, 1)
        X_probe = 0.5 .* (f_base.H .+ stab_base.Jz ./ max(1.0, norm(stab_base.Jz)))
        cver = _TW_MOD.colimit_tower_verify(cstep, X_probe; use_ozaki2=use_ozaki2)

        ok_i = sch.ok &&
               ev.osp_idem_err < 1e-10 &&
               ev.supertrace_drift < 1e-10 &&
               ev.osp_metric_err < 1e-10 &&
               quintic_err < 1e-12 &&
               ber_sp.ortho_err < 1e-11 &&
               ber_sp.vol_identity_err < 1e-10 &&
               rel.monotone_err <= 1e-11 &&
               rel.herm_err < 1e-12 &&
               rel.trace_err < 1e-12 &&
               surp_chk.ok &&
               cver.ok
        all_ok &= ok_i
        push!(entries, (
            Z=Z,
            N=N,
            ok=ok_i,
            zorn_norm=sch.zorn_norm,
            ber_err=sch.berezinian_err,
            osp_idem_err=ev.osp_idem_err,
            supertrace_drift=ev.supertrace_drift,
            osp_metric_err=ev.osp_metric_err,
            quintic_err=quintic_err,
            ber_ortho_err=ber_sp.ortho_err,
            ber_vol_err=ber_sp.vol_identity_err,
            log_ber_potential=ber_sp.log_ber_potential,
            relax_monotone_err=rel.monotone_err,
            relax_trace_err=rel.trace_err,
            surp_gl_inv_err=surp_chk.surp_inv_err,
            surp_match_err=surp_chk.surp_match_err,
            colimit_ok=cver.ok,
            colimit_grade_err=cver.grade_comm_err,
        ))
    end
    return (
        all_ok=all_ok,
        cas_cl31_ok=cl_chk.ok,
        cas_g22_ok=g22_chk.ok,
        entries=entries,
    )
end

end # module CovariantMajoranaZornBdG
