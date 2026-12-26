# SPDX-License-Identifier: Apache-2.0
"""
    CovariantMajoranaZornRHB

Unified R3-compliant (spectral-decomposition-free) covariant relativistic Bogoliubov–de Gennes /
Hartree–Fock (RHB) bridge combining:
1. Lorentz-boosted Poincaré charges `(P^μ, M^{μν})` and Majorana/Dirac operators
   (`dirac_slash`, `dirac_hamiltonian`, `lorentz_transform_poincare_charges`) from
   `CovariantSouriauBakamjianThomas`, embedded into the doubled-real Krein 5-graded frame.
2. Zorn `2 × 2` split-octonion field multiplication (`zorn_split_octonion_mul`,
   `zorn_norm`, `zorn_conj`) from `AlgebraicAndFibrationArchetypes` generating
   deterministic BdG pairing and mean-field blocks (replacing ad-hoc random blocks).
3. Metriplectic Gibbs congruence relaxation (`nucleus_gibbs_congruence_relaxation`),
   `OSp(dim_F | dim_B)` super-Cayley Berezinian evolution (`evolve_nucleus_supergrassmannian_model`),
   and Byers–Xu Ozaki-II polar Weyl-gauge / dilation factorization
   (`ozaki_polar_weyl_dilation_split`) from `TwistedOrbitsFiveGradedConnection`.
"""
module CovariantMajoranaZornRHB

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

const _CSBT_MOD = _resolve_sibling(
    :CovariantSouriauBakamjianThomas,
    joinpath(@__DIR__, "..", "Algebra", "CovariantSouriauBakamjianThomas.jl"),
)
const _AFA_MOD = _resolve_sibling(
    :AlgebraicAndFibrationArchetypes,
    joinpath(@__DIR__, "..", "Archetypes", "CausalArchetypes", "AlgebraicAndFibrationArchetypes.jl"),
)
const _SGRHB_MOD = _resolve_sibling(
    :SuperGrassmannianKreinRHB,
    joinpath(@__DIR__, "SuperGrassmannianKreinRHB.jl"),
)
const _TOGC_MOD = _resolve_sibling(
    :TwistedOrbitsFiveGradedConnection,
    joinpath(@__DIR__, "TwistedOrbitsFiveGradedConnection.jl"),
)

include("generated_cl31_zorn_g22_cas.jl")

export CovariantMajoranaZornModel,
       CAS_CL31_ETA,
       CAS_CL31_GAMMAS,
       CAS_CL31_GAMMA5,
       CAS_CL31_CHARGE_C,
       CAS_CL31_LORENTZ_SIGMAS,
       CAS_ZORN_G22_DERIVATIONS,
       verify_cas_cl31_majorana,
       verify_cas_zorn_g22_derivations,
       weyl_dilation_scalar_3channel_split,
       build_covariant_majorana_dirac_bdg,
       zorn_octonion_bdg_pairing,
       build_covariant_majorana_zorn_rhb,
       evolve_covariant_majorana_zorn_rhb

"""
    CovariantMajoranaZornModel

Packages a Lorentz-covariant Majorana/Dirac–Zorn–RHB nuclear state:
- `Z::Int`, `N::Int`: nuclear proton and neutron numbers
- `P_boosted::Vector{Float64}`, `M_boosted::Matrix{Float64}`: Lorentz-boosted Poincaré charges
- `lorentz_scalar_err::Float64`: `|P'·P' - P0·P0|` invariant residual
- `dirac_slash_majorana::Matrix{ComplexF64}`: covariant Majorana-basis `γ^μ P'_μ`
- `dirac_ham::Matrix{ComplexF64}`: 4×4 Dirac Hamiltonian `α·p' + m β`
- `H_zorn_bdg::Matrix{ComplexF64}`: Zorn split-octonion coupled `N_sp × N_sp` Hermitian BdG block
- `zorn_norm_err::Float64`: Zorn split-octonion norm multiplicativity residual
- `nucleus_model`: `NucleusSuperGrassmannianModel` carrying 5-graded frame, stabilizer, and `OSp` blocks
"""
struct CovariantMajoranaZornModel{T_NM}
    Z::Int
    N::Int
    m_eff::Float64
    P_boosted::Vector{Float64}
    M_boosted::Matrix{Float64}
    lorentz_scalar_err::Float64
    dirac_slash_majorana::Matrix{ComplexF64}
    dirac_ham::Matrix{ComplexF64}
    H_zorn_bdg::Matrix{ComplexF64}
    zorn_norm_err::Float64
    nucleus_model::T_NM
end

"""
    build_covariant_majorana_dirac_bdg(m_eff::Real, boost_dir, rapidity::Real; J_vec=(0.0, 0.0, 1.0), K_vec=(0.0, 0.0, 0.0))

Boosts rest-frame Poincaré charges `(P0, M0)` by `Λ ∈ SO⁺(3,1)` and constructs
the Majorana-basis `dirac_slash(P')` and Hermitian `dirac_hamiltonian(p', m_eff)`.
"""
function build_covariant_majorana_dirac_bdg(
    m_eff::Real,
    boost_dir::AbstractVector{<:Real},
    rapidity::Real;
    J_vec::NTuple{3,<:Real}=(0.0, 0.0, 1.0),
    K_vec::NTuple{3,<:Real}=(0.0, 0.0, 0.0),
)
    C = _CSBT_MOD
    mass = Float64(m_eff)
    P0 = Float64[mass, 0.0, 0.0, 0.0]
    M0 = C.lorentz_bivector_matrix(J_vec, K_vec)
    Lambda = C.lorentz_boost_matrix(boost_dir, rapidity)
    trf = C.lorentz_transform_poincare_charges(Lambda, P0, M0)
    scalar_err = abs(C.minkowski_dot(trf.P, trf.P) - C.minkowski_dot(P0, P0))
    S_maj = C.dirac_slash(trf.P; basis=:dirac)
    cl31_slash = sum(trf.P[mu] .* Float64.(CAS_CL31_GAMMAS[mu]) for mu in 1:4)
    H_D = C.dirac_hamiltonian(trf.P[2:4], mass)
    dirac_sq_err = norm(H_D * H_D .- (dot(trf.P[2:4], trf.P[2:4]) + mass^2) .* Matrix{ComplexF64}(I, 4, 4))
    return (
        Lambda=Lambda,
        P=trf.P,
        M=trf.M,
        lorentz_scalar_err=scalar_err,
        dirac_slash_majorana=S_maj,
        cl31_majorana_slash=cl31_slash,
        dirac_ham=H_D,
        dirac_sq_err=dirac_sq_err,
    )
end

"""
    verify_cas_cl31_majorana()

Verifies exact rational `Cl(3,1)` anticommutation, `gamma5^2 = -I`, `{gamma5, gamma_mu} = 0`,
`C^T = -C`, `C gamma_mu C^{-1} = -gamma_mu^T`, and `sp(4, R)` symplectic closure
`Sigma^T C + C Sigma = 0` on the CAS-generated matrices.
"""
function verify_cas_cl31_majorana()
    I4 = Matrix{Rational{Int}}(I, 4, 4)
    Z4 = zeros(Rational{Int}, 4, 4)
    cliff_ok = true
    for mu in 1:4, nu in 1:4
        ac = CAS_CL31_GAMMAS[mu] * CAS_CL31_GAMMAS[nu] + CAS_CL31_GAMMAS[nu] * CAS_CL31_GAMMAS[mu]
        exp_mat = mu == nu ? (2 * CAS_CL31_ETA[mu]) .* I4 : Z4
        cliff_ok &= (ac == exp_mat)
    end
    g5_sq_ok = (CAS_CL31_GAMMA5 * CAS_CL31_GAMMA5 == -I4)
    g5_anti_ok = all(CAS_CL31_GAMMA5 * g + g * CAS_CL31_GAMMA5 == Z4 for g in CAS_CL31_GAMMAS)
    C_ok = (transpose(CAS_CL31_CHARGE_C) == -CAS_CL31_CHARGE_C) &&
           (CAS_CL31_CHARGE_C * CAS_CL31_CHARGE_C == -I4) &&
           all(CAS_CL31_CHARGE_C * g * (-CAS_CL31_CHARGE_C) == -transpose(g) for g in CAS_CL31_GAMMAS)
    sp4_ok = all(transpose(s) * CAS_CL31_CHARGE_C + CAS_CL31_CHARGE_C * s == Z4 for s in CAS_CL31_LORENTZ_SIGMAS)
    return (
        ok=cliff_ok && g5_sq_ok && g5_anti_ok && C_ok && sp4_ok,
        cliff_ok=cliff_ok,
        g5_sq_ok=g5_sq_ok,
        g5_anti_ok=g5_anti_ok,
        C_ok=C_ok,
        sp4_ok=sp4_ok,
    )
end

"""
    verify_cas_zorn_g22_derivations()

Verifies all 14 exact rational `g_{2,2}` derivations satisfy the Leibniz rule
`D(x * y) = D(x) * y + x * D(y)` on the 8D Zorn split-octonion algebra.
"""
function verify_cas_zorn_g22_derivations()
    A = _AFA_MOD
    x = Rational{Int}[1//1, -2//1, 1//2, 0//1, -1//1, 3//1, -1//2, 2//1]
    y = Rational{Int}[-1//1, 3//1, 2//1, -1//2, 1//1, 0//1, 1//1, -2//1]
    xy = Rational{Int}.(round.(Int, 4 .* A.zorn_split_octonion_mul(Float64.(x), Float64.(y)))) .// 4
    max_leibniz_err = 0.0
    for D in CAS_ZORN_G22_DERIVATIONS
        Df = Float64.(D)
        xf, yf = Float64.(x), Float64.(y)
        lhs = Df * A.zorn_split_octonion_mul(xf, yf)
        rhs = A.zorn_split_octonion_mul(Df * xf, yf) .+ A.zorn_split_octonion_mul(xf, Df * yf)
        max_leibniz_err = max(max_leibniz_err, norm(lhs .- rhs))
    end
    return (dim=length(CAS_ZORN_G22_DERIVATIONS), max_leibniz_err=max_leibniz_err)
end

"""
    weyl_dilation_scalar_3channel_split(X::AbstractMatrix{<:Number})

Orthogonal 3-channel matrix decomposition with respect to the Hilbert–Schmidt inner product:
- `A_weyl`: anti-Hermitian Weyl-gauge / Berry channel `0.5 * (X - X')`,
- `D_shear`: traceless Hermitian dilation / metric shear channel,
- `S_vol`: scalar Berezinian / volume channel `(tr(H_sym) / N) * I`.
"""
function weyl_dilation_scalar_3channel_split(X::AbstractMatrix{<:Number})
    Xc = Matrix{ComplexF64}(X)
    N = size(Xc, 1)
    Id = Matrix{ComplexF64}(I, N, N)
    A_weyl = 0.5 .* (Xc .- Xc')
    H_sym = 0.5 .* (Xc .+ Xc')
    S_vol = (tr(H_sym) / N) .* Id
    D_shear = H_sym .- S_vol
    hs_wd = abs(real(tr(A_weyl' * D_shear)))
    hs_ws = abs(real(tr(A_weyl' * S_vol)))
    hs_ds = abs(real(tr(D_shear' * S_vol)))
    recon_err = norm((A_weyl .+ D_shear .+ S_vol) .- Xc)
    return (
        A_weyl=A_weyl,
        D_shear=D_shear,
        S_vol=S_vol,
        hs_ortho_err=max(hs_wd, hs_ws, hs_ds),
        recon_err=recon_err,
    )
end

"""
    zorn_octonion_bdg_pairing(z_p::AbstractVector{<:Real}, z_q::AbstractVector{<:Real}, N_sp::Int)

Derives a deterministic Hermitian `N_sp × N_sp` BdG mean-field / pairing block
from Zorn `2 × 2` split-octonion multiplication `z_prod = z_p * z_q`, verifying
norm multiplicativity `N(z_p * z_q) = N(z_p) N(z_q)`.
"""
function zorn_octonion_bdg_pairing(
    z_p::AbstractVector{<:Real},
    z_q::AbstractVector{<:Real},
    N_sp::Int,
)
    @assert N_sp >= 4 && iseven(N_sp)
    A = _AFA_MOD
    z_prod = A.zorn_split_octonion_mul(z_p, z_q)
    norm_err = abs(A.zorn_norm(z_prod) - A.zorn_norm(z_p) * A.zorn_norm(z_q))

    # Map Zorn 8-vector (a, b, x1, x2, x3, y1, y2, y3) into 4x4 Hermitian spinor block
    a, b = z_prod[1], z_prod[2]
    x1, x2, x3 = z_prod[3], z_prod[4], z_prod[5]
    y1, y2, y3 = z_prod[6], z_prod[7], z_prod[8]
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -1im; 1im 0]
    sz = ComplexF64[1 0; 0 -1]
    I2 = Matrix{ComplexF64}(I, 2, 2)
    B11 = (a + b) .* I2 .+ (x1 .* sx .+ x2 .* sy .+ x3 .* sz)
    B12 = (y1 .* sx .+ y2 .* sy .+ y3 .* sz) .+ 1.0im * (a - b) .* I2
    Z4 = [B11 B12; B12' (-B11)]
    Z4 = 0.5 .* (Z4 .+ Z4')

    H_zorn = zeros(ComplexF64, N_sp, N_sp)
    for blk in 0:((N_sp ÷ 4) - 1)
        r = (4 * blk + 1):(4 * blk + 4)
        H_zorn[r, r] .= Z4
    end
    # Add deterministic Zorn nearest-block pairing coupling when N_sp >= 8
    for blk in 0:((N_sp ÷ 4) - 2)
        r1 = (4 * blk + 1):(4 * blk + 4)
        r2 = (4 * (blk + 1) + 1):(4 * (blk + 1) + 4)
        H_zorn[r1, r2] .= 0.1 .* Z4
        H_zorn[r2, r1] .= 0.1 .* Z4'
    end
    H_zorn = 0.5 .* (H_zorn .+ H_zorn')
    return (H_zorn=H_zorn, z_prod=z_prod, zorn_norm_err=norm_err)
end

"""
    build_covariant_majorana_zorn_rhb(Z::Int, N::Int; N_sp::Int=12, dim_B::Int=4, m_eff::Real=534.0, boost_dir=[0.0, 0.0, 1.0], rapidity::Real=0.35, z_p=..., z_q=...) -> CovariantMajoranaZornModel
"""
function build_covariant_majorana_zorn_rhb(
    Z::Int,
    N::Int;
    N_sp::Int=12,
    dim_B::Int=4,
    m_eff::Real=534.0,
    boost_dir::AbstractVector{<:Real}=Float64[0.0, 0.0, 1.0],
    rapidity::Real=0.35,
    z_p::AbstractVector{<:Real}=Float64[1.2, 0.8, 0.3, -0.2, 0.4, 0.1, 0.5, -0.3],
    z_q::AbstractVector{<:Real}=Float64[0.9, 1.1, -0.2, 0.4, 0.1, 0.3, -0.2, 0.6],
)::CovariantMajoranaZornModel
    T = _TOGC_MOD
    cov = build_covariant_majorana_dirac_bdg(m_eff, boost_dir, rapidity)
    zorn = zorn_octonion_bdg_pairing(z_p, z_q, N_sp)
    nmodel = T.build_nucleus_supergrassmannian_model(Z, N; N_sp=N_sp, dim_B=dim_B)
    return CovariantMajoranaZornModel(
        Z,
        N,
        Float64(m_eff),
        cov.P,
        cov.M,
        cov.lorentz_scalar_err,
        cov.dirac_slash_majorana,
        cov.dirac_ham,
        zorn.H_zorn,
        zorn.zorn_norm_err,
        nmodel,
    )
end

"""
    evolve_covariant_majorana_zorn_rhb(model::CovariantMajoranaZornModel; beta=[1.0, 0.25], dt=0.05, nsteps=12, gamma=0.5)

Evolves the covariant Majorana–Zorn–RHB model via:
1. `nucleus_gibbs_congruence_relaxation` (monotonic free-energy decrease on the positive-definite cone),
2. `evolve_nucleus_supergrassmannian_model` (`OSp(dim_F | dim_B)` super-Cayley horizon evolution + Berezinian conservation),
3. `ozaki_polar_weyl_dilation_split` on the Zorn-coupled Dirac-RHB propagator `exp(-dt * H_zorn_bdg)`
   verifying unitary Weyl factor `U_weyl` and positive-definite dilation `P_dil`.
"""
function evolve_covariant_majorana_zorn_rhb(
    model::CovariantMajoranaZornModel;
    beta::Vector{Float64}=[1.0, 0.25],
    dt::Real=0.05,
    nsteps::Int=12,
    gamma::Real=0.5,
)
    T = _TOGC_MOD
    S = _SGRHB_MOD
    gr = T.nucleus_gibbs_congruence_relaxation(
        model.nucleus_model;
        beta=beta,
        dt=dt,
        nsteps=nsteps,
        gamma=gamma,
    )
    ev = T.evolve_nucleus_supergrassmannian_model(model.nucleus_model, dt; nsteps=4)

    dim_F = model.nucleus_model.rhb.dim_F
    dim_B = size(model.nucleus_model.R_sup.D0, 1)
    I_sup = S.super_id(dim_F, dim_B)
    ber0 = S.super_berezinian(S.super_add(I_sup, model.nucleus_model.R_sup, 1.0, 0.1))
    ber1 = S.super_berezinian(S.super_add(I_sup, ev.model.R_sup, 1.0, 0.1))
    berezinian_drift = abs(ber1.c0 - ber0.c0) + abs(ber1.c12 - ber0.c12)

    N_sp = size(model.H_zorn_bdg, 1)
    Id = Matrix{ComplexF64}(I, N_sp, N_sp)
    # Non-unitary Zorn-coupled step operator: dilation * Weyl-gauge
    D_step = T.supergrassmannian_gibbs_exp((0.1 * Float64(dt)) .* model.H_zorn_bdg).exp_neg_K
    U_step = T.cayley_unitary((-1.0im * Float64(dt)) .* model.H_zorn_bdg)
    M_zorn = T.ozaki2_complex_mul(D_step, U_step)
    polar = T.ozaki_polar_weyl_dilation_split(M_zorn; use_ozaki2=true)

    return (
        gibbs=gr,
        osp=ev,
        berezinian_drift=berezinian_drift,
        polar=polar,
        lorentz_scalar_err=model.lorentz_scalar_err,
        zorn_norm_err=model.zorn_norm_err,
    )
end

end # module CovariantMajoranaZornRHB
