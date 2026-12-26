# SPDX-License-Identifier: Apache-2.0
"""
    CovariantDiracBdGZornBridge

Thin, R3-compliant (100% eigen-free, Ozaki-II / Newton-Schulz) synthesis bridge
unifying three pre-existing algebraic/kinematic pillars:
1. Covariant `iso(3,1)` Dirac equation, Lorentz boosts, Bakamjian-Thomas
   Poincare generators, and doubled-real Majorana/Dirac Nambu-BdG spinors
   (`CovariantSouriauBakamjianThomas` + `RealKreinCPT`).
2. Split-octonion Zorn vector-matrix field algebra `O'` (`SplitOctonionG22Algebra`)
   coupled to the 5-graded twisted-orbit bundle and orthogonal Weyl-gauge /
   dilation splitting (`TwistedOrbitsFiveGradedConnection`).
3. Orthosymplectic `OSp` Berezinian supermatrices (`SuperGrassmannianKreinRHB`)
   and metriplectic geodesic relaxation toward Gibbs equilibrium
   (`SouriauNuclearThermodynamics`).
"""
module CovariantDiracBdGZornBridge

using LinearAlgebra

function _resolve_sibling(sym::Symbol, relpath::String)
    cur = @__MODULE__
    while true
        isdefined(cur, sym) && return getfield(cur, sym)
        pm = parentmodule(cur)
        pm === cur && break
        cur = pm
    end
    if !isdefined(@__MODULE__, sym)
        include(relpath)
    end
    return getfield(@__MODULE__, sym)
end

const _CSBT = _resolve_sibling(
    :CovariantSouriauBakamjianThomas,
    joinpath(@__DIR__, "..", "Algebra", "CovariantSouriauBakamjianThomas.jl"),
)
const _RKCPT = _resolve_sibling(
    :RealKreinCPT,
    joinpath(@__DIR__, "..", "Algebra", "RealKreinCPT.jl"),
)
const _ZORN = _resolve_sibling(
    :SplitOctonionG22Algebra,
    joinpath(@__DIR__, "..", "Algebra", "SplitOctonionG22Algebra.jl"),
)
const _TOFG = _resolve_sibling(
    :TwistedOrbitsFiveGradedConnection,
    joinpath(@__DIR__, "TwistedOrbitsFiveGradedConnection.jl"),
)
const _SGRHB = _resolve_sibling(
    :SuperGrassmannianKreinRHB,
    joinpath(@__DIR__, "SuperGrassmannianKreinRHB.jl"),
)
const _SNT = _resolve_sibling(
    :SouriauNuclearThermodynamics,
    joinpath(@__DIR__, "..", "Algebra", "SouriauNuclearThermodynamics.jl"),
)

export build_covariant_dirac_majorana_sector,
       majorana_cl31_gammas,
       zorn_g22_derivation_generators,
       homogeneous_grassmannian_frame,
       real_modular_surprisal_from_homogeneous,
       erlangen_symmetry_adapted_invariants,
       zorn_left_mul_matrix,
       zorn_field_associator_norm,
       build_zorn_twisted_orbit_bridge,
       build_covariant_dirac_bdg_zorn_state,
       evolve_covariant_dirac_bdg_zorn_state,
       run_covariant_nucleus_supergrassmannian_pipeline

# ---------------------------------------------------------------------------
# 1. Covariant Dirac + Doubled-Real Majorana/Dirac Nambu-BdG Sector
# ---------------------------------------------------------------------------

"""
    build_covariant_dirac_majorana_sector(p_vec, mass; boost_vel=[0.2, -0.1, 0.05], T_mev=1.2, omega=[0.05, 0.0, 0.1], pair_amp=0.18)

Constructs a Lorentz-covariant Dirac Hamiltonian `H_D(p, m)`, its eigen-free
Newton-Schulz sign & projectors `(P_+, P_-)`, its doubled-real `8x8` Majorana/Dirac
embedding (`J^2 = -I`), and the `16x16` real Nambu-BdG Hamiltonian `H_BdG_real`
with exact particle-hole anticommutation `C_ph H_BdG_real C_ph = -H_BdG_real`.
"""
function build_covariant_dirac_majorana_sector(
    p_vec::AbstractVector{<:Real},
    mass::Real;
    boost_vel::AbstractVector{<:Real}=[0.2, -0.1, 0.05],
    T_mev::Real=1.2,
    omega::AbstractVector{<:Real}=[0.05, 0.0, 0.1],
    pair_amp::Real=0.18,
)
    zeta_rest = _CSBT.rest_frame_souriau_element(Float64(T_mev), omega)
    B = _CSBT.lorentz_boost_matrix(boost_vel, norm(Float64.(boost_vel)))
    zeta_boost = _CSBT.lorentz_transform_souriau_element(B, zeta_rest)
    lorentz_inv_err = abs(
        _CSBT.minkowski_dot(zeta_boost.beta, zeta_boost.beta) -
        _CSBT.minkowski_dot(zeta_rest.beta, zeta_rest.beta),
    )

    H_D = _CSBT.dirac_hamiltonian(p_vec, mass)
    proj_D = _CSBT.dirac_projectors(H_D)
    S_D = proj_D.sign
    P_plus = proj_D.P_plus
    P_minus = proj_D.P_minus
    dirac_res = _CSBT.dirac_generator_residuals()

    H_D_real = _RKCPT.doubled_real_embed(H_D)
    S_D_real = _RKCPT.doubled_real_embed(S_D)
    P_plus_real = _RKCPT.doubled_real_embed(P_plus)
    P_minus_real = _RKCPT.doubled_real_embed(P_minus)
    J_real = _RKCPT.doubled_real_J(4)
    j_comm_err = norm(J_real * H_D_real .- H_D_real * J_real)

    # Skew-symmetric real Majorana pairing block Delta_real (8x8)
    Delta_c = Float64(pair_amp) .* ComplexF64[
        0.0  1.0  0.0  0.2im;
       -1.0  0.0 -0.2im 0.0;
        0.0  0.2im 0.0 -1.0;
       -0.2im 0.0  1.0  0.0
    ]
    Delta_real = _RKCPT.doubled_real_embed(Delta_c)
    Delta_real = 0.5 .* (Delta_real .- Delta_real')

    Z8 = zeros(Float64, 8, 8)
    I8 = Matrix{Float64}(I, 8, 8)
    H_BdG_real = [H_D_real  Delta_real;
                  Delta_real' -H_D_real]
    H_BdG_real = 0.5 .* (H_BdG_real .+ H_BdG_real')

    # Real particle-hole involution C_ph = [0 I_8; I_8 0] for real symmetric H_BdG with skew Delta
    C_ph = [Z8 I8; I8 Z8]
    ph_anticomm_err = norm(C_ph * H_BdG_real * C_ph .+ H_BdG_real)

    return (
        zeta_rest=zeta_rest,
        zeta_boost=zeta_boost,
        lorentz_inv_err=lorentz_inv_err,
        H_D=H_D,
        S_D=S_D,
        P_plus=P_plus,
        P_minus=P_minus,
        dirac_res=dirac_res,
        H_D_real=H_D_real,
        S_D_real=S_D_real,
        P_plus_real=P_plus_real,
        P_minus_real=P_minus_real,
        J_real=J_real,
        j_comm_err=j_comm_err,
        Delta_real=Delta_real,
        H_BdG_real=H_BdG_real,
        C_ph=C_ph,
        ph_anticomm_err=ph_anticomm_err,
    )
end

"""
    majorana_cl31_gammas()

Exact rational `4x4` real Majorana `Cl(3,1)` gamma matrices (`g0^2 = -I`, `g1^2 = g2^2 = g3^2 = +I`),
chirality `g5 = g0 * g1 * g2 * g3` (`g5^2 = -I`), charge conjugation `C = g0`, and the
6 symplectic Lorentz generators `M_{mu,nu} = (1/4)[g_mu, g_nu]` in `sp(4, Q)`.
"""
function majorana_cl31_gammas()
    I2 = Rational{Int}[1 0; 0 1]
    s1 = Rational{Int}[0 1; 1 0]
    eps = Rational{Int}[0 1; -1 0]
    s3 = Rational{Int}[1 0; 0 -1]
    g0 = kron(eps, I2)
    g1 = kron(s1, s1)
    g2 = kron(s3, I2)
    g3 = kron(s1, s3)
    gammas = [g0, g1, g2, g3]
    g5 = g0 * g1 * g2 * g3
    C = g0
    lorentz = Matrix{Rational{Int}}[]
    for mu in 1:4, nu in (mu + 1):4
        push!(lorentz, (1 // 4) .* (gammas[mu] * gammas[nu] .- gammas[nu] * gammas[mu]))
    end
    return (gammas=gammas, g5=g5, C=C, lorentz=lorentz)
end

"""
    zorn_g22_derivation_generators()

Reuses `SplitOctonionG22Algebra.split_derivation_basis(Rational{BigInt}; basis=:zorn)`
to return the 14 exact rational `8x8` derivation matrices of `g_{2(2)} = Der(O')`.
"""
function zorn_g22_derivation_generators()
    return _ZORN.split_derivation_basis(Rational{BigInt}; basis=:zorn)
end

# ---------------------------------------------------------------------------
# 2. Zorn Split-Octonion Field Algebra & 5-Graded Twisted-Orbit Bridge
# ---------------------------------------------------------------------------

"""
    zorn_left_mul_matrix(z::ZornVectorMatrix) -> Matrix{Float64}

Returns the `8x8` real matrix representation `L_z` of left multiplication
`x ↦ z * x` in the split octonion Zorn algebra `O'`.
"""
function zorn_left_mul_matrix(z::_ZORN.ZornVectorMatrix)::Matrix{Float64}
    basis = _ZORN.zorn_basis()
    L = Matrix{Float64}(undef, 8, 8)
    for j in 1:8
        L[:, j] .= Float64.(_ZORN.zorn_to_vec(_ZORN.zorn_mul(z, basis[j])))
    end
    return L
end

"""
    zorn_field_associator_norm(x, y, z) -> Float64

Returns `norm(zorn_to_vec(zorn_associator(x, y, z)))` measuring the
nonassociative Zorn field defect `[x, y, z] = (xy)z - x(yz)`.
"""
function zorn_field_associator_norm(
    x::_ZORN.ZornVectorMatrix,
    y::_ZORN.ZornVectorMatrix,
    z::_ZORN.ZornVectorMatrix,
)::Float64
    assoc = _ZORN.zorn_associator(x, y, z)
    return norm(Float64.(_ZORN.zorn_to_vec(assoc)))
end

"""
    build_zorn_twisted_orbit_bridge(z_field::ZornVectorMatrix)

Couples a split-octonion Zorn field `z_field` (`8x8` left-multiplication `L_z`)
to a `(3, 2, 3)` `TwistedOrbitBundle`, splitting `L_z` via both the additive
Lie-algebra `weyl_gauge_dilation_split` and multiplicative Byers-Xu
`ozaki_polar_weyl_dilation_split` (when invertible).
"""
function build_zorn_twisted_orbit_bridge(z_field::_ZORN.ZornVectorMatrix)
    L_z = zorn_left_mul_matrix(z_field)
    add_split = _TOFG.weyl_gauge_dilation_split(L_z)
    bundle = _TOFG.build_twisted_orbit_bundle(3, 2, 3; connection=add_split.gauge)
    # Invertible perturbation I + 0.25 * L_z for finite-group polar Weyl/dilation split
    M_grp = Matrix{ComplexF64}(I, 8, 8) .+ 0.25 .* ComplexF64.(L_z)
    polar_split = _TOFG.ozaki_polar_weyl_dilation_split(M_grp; use_ozaki2=true)
    return (
        L_z=L_z,
        add_split=add_split,
        polar_split=polar_split,
        bundle=bundle,
    )
end

# ---------------------------------------------------------------------------
# 3. Unified Covariant Dirac-BdG Zorn Super-Grassmannian State & Relaxation
# ---------------------------------------------------------------------------

"""
    build_covariant_dirac_bdg_zorn_state(; p_vec=[0.3, -0.2, 0.4], mass=1.0, T_mev=1.2, N_sp=8)

Builds the unified covariant Dirac-BdG Zorn super-Grassmannian state combining:
- `dirac_sector`: Lorentz-covariant Dirac & doubled-real `16x16` BdG sector,
- `zorn_bridge`: split-octonion Zorn field `L_z`, Weyl-gauge / dilation splits,
  and `(3, 2, 3)` `TwistedOrbitBundle`,
- `rhb_sector` & `G_osp` / `Omega_osp`: `OSp` supermatrix Berezinian sector,
- `souriau_sys`: `SouriauLieSystem` on the `8x8` real Dirac-Zorn carrier.
"""
function build_covariant_dirac_bdg_zorn_state(;
    p_vec::AbstractVector{<:Real}=[0.3, -0.2, 0.4],
    mass::Real=1.0,
    T_mev::Real=1.2,
    N_sp::Int=8,
)
    dirac_sec = build_covariant_dirac_majorana_sector(p_vec, mass; T_mev=T_mev)
    pv = Float64.(p_vec)
    E_rel = sqrt(Float64(mass)^2 + dot(pv, pv))
    denom = Float64(mass) + E_rel
    z_vec = Float64[Float64(mass), pv[1], pv[2], pv[3], E_rel, -pv[1], -pv[2], -pv[3]] ./ denom
    z_field = _ZORN.vec_to_zorn(z_vec)
    zorn_br = build_zorn_twisted_orbit_bridge(z_field)

    rhb = _SGRHB.build_krein_dirac_rhb_sector(
        max(N_sp, 16);
        graded_frame=zorn_br.bundle.orbit_base,
        little_group=zorn_br.bundle.stabilizer,
        orbit_bundle=zorn_br.bundle,
    )
    dim_F = rhb.dim_F
    dim_B = 4
    half_B = dim_B ÷ 2
    I_F = Matrix{Float64}(I, dim_F, dim_F)
    J_B = [zeros(half_B, half_B) -Matrix{Float64}(I, half_B, half_B);
           Matrix{Float64}(I, half_B, half_B) zeros(half_B, half_B)]
    Omega_osp = _SGRHB.build_osp_generator(
        dim_F, dim_B, rhb.eig_vecs, I_F, J_B;
        little_group=zorn_br.bundle.stabilizer,
        orbit_bundle=zorn_br.bundle,
    )
    Ip = _SGRHB.super_add(_SGRHB.super_id(dim_F, dim_B), Omega_osp, 1.0, 0.2)
    Im = _SGRHB.super_add(_SGRHB.super_id(dim_F, dim_B), Omega_osp, 1.0, -0.2)
    U_osp = _SGRHB.super_mul(Im, _SGRHB.super_inv(Ip))
    ber_U = _SGRHB.super_berezinian(U_osp)

    # Souriau Lie system combining real Dirac Hamiltonian and Zorn symmetric dilation
    H_dirac_8 = ComplexF64.(dirac_sec.H_D_real)
    D_zorn_8 = ComplexF64.(zorn_br.add_split.dilation)
    souriau_sys = _SNT.SouriauLieSystem([H_dirac_8, D_zorn_8], ["H_Dirac_real", "D_Zorn"])

    return (
        dirac_sector=dirac_sec,
        zorn_field=z_field,
        zorn_bridge=zorn_br,
        rhb=rhb,
        U_osp=U_osp,
        ber_U=ber_U,
        souriau_sys=souriau_sys,
    )
end

"""
    evolve_covariant_dirac_bdg_zorn_state(st; beta=[0.8, 0.2], dt=0.05, nsteps=12, gamma=0.5)

Evolves a non-equilibrium density inside `im(P_core)` of `st.souriau_sys` via
`SouriauNuclearThermodynamics.souriau_metriplectic_evolve`, verifying monotone
free-energy descent, trace preservation, and core confinement.
"""
function evolve_covariant_dirac_bdg_zorn_state(
    st;
    beta::AbstractVector{Float64}=[0.8, 0.2],
    dt::Float64=0.05,
    nsteps::Int=12,
    gamma::Float64=0.5,
)
    dr = _SNT.souriau_drazin_core_split(st.souriau_sys, beta; index_k=1)
    P_core = Matrix{ComplexF64}(dr.P_core)
    Q_rad = Matrix{ComplexF64}(I, 8, 8) .- P_core
    R_raw = ComplexF64.(st.dirac_sector.P_plus_real) .+ 0.15 .* Matrix{ComplexF64}(I, 8, 8)
    R_core = _TOFG.ozaki2_complex_mul(P_core, _TOFG.ozaki2_complex_mul(R_raw, P_core))
    R_core = 0.5 .* (R_core .+ R_core')
    R0 = R_core ./ real(tr(R_core))

    res = _SNT.souriau_metriplectic_evolve(
        R0, st.souriau_sys, beta;
        dt=dt, nsteps=nsteps, gamma=gamma, index_k=1,
    )
    return (
        R_final=res.R_final,
        Phi_init=res.Phi_init,
        Phi_final=res.Phi_final,
        monotone_err=maximum(diff(res.Phi_hist)),
        trace_err=abs(res.trace_final - 1.0),
        core_leak_err=norm(_TOFG.ozaki2_complex_mul(Q_rad, res.R_final)),
    )
end

"""
    run_covariant_nucleus_supergrassmannian_pipeline(Z_nuc::Int, N_nuc::Int; p_vec=[0.3, -0.2, 0.4], mass=1.0, T_mev=1.2, N_sp=12, dim_B=4, dt=0.05, nsteps=8)

End-to-end covariant Dirac-BdG + Zorn + 5-graded super-Grassmannian pipeline
for a nucleus `(Z_nuc, N_nuc)`, combining `NucleusSuperGrassmannianModel`,
`CovariantDiracBdGZornBridge`, `souriau_nucleus_gibbs_drazin_diagnostics`, and
metriplectic relaxation.
"""
function run_covariant_nucleus_supergrassmannian_pipeline(
    Z_nuc::Int,
    N_nuc::Int;
    p_vec::AbstractVector{<:Real}=[0.3, -0.2, 0.4],
    mass::Real=1.0,
    T_mev::Real=1.2,
    N_sp::Int=12,
    dim_B::Int=4,
    dt::Float64=0.05,
    nsteps::Int=8,
)
    nuc_model = _TOFG.build_nucleus_supergrassmannian_model(
        Z_nuc, N_nuc; N_sp=N_sp, dim_B=dim_B,
    )
    nuc_ev = _TOFG.evolve_nucleus_supergrassmannian_model(nuc_model, dt; nsteps=nsteps)
    nuc_diag = _TOFG.souriau_nucleus_gibbs_drazin_diagnostics(nuc_model; beta=[1.0, 0.25], index_k=1)

    cov_st = build_covariant_dirac_bdg_zorn_state(; p_vec=p_vec, mass=mass, T_mev=T_mev, N_sp=N_sp)
    cov_ev = evolve_covariant_dirac_bdg_zorn_state(cov_st; beta=[0.8, 0.2], dt=dt, nsteps=nsteps, gamma=0.5)

    return (
        Z=Z_nuc,
        N=N_nuc,
        nuc_model=nuc_model,
        nuc_ev=nuc_ev,
        nuc_diag=nuc_diag,
        cov_st=cov_st,
        cov_ev=cov_ev,
    )
end

# ---------------------------------------------------------------------------
# 4. Real Modular Surprisal Hamiltonians in Symmetry-Adapted Homogeneous Coordinates
# ---------------------------------------------------------------------------

"""
    homogeneous_grassmannian_frame(Z::AbstractMatrix{<:Number})

Constructs the eigen-free Grassmannian projector `P(Z) = krein_graph_projector(Z)`
from homogeneous slope coordinates `Z : n_h x m` and its doubled-real embedding
`P_real(Z)` (`2N x 2N`, `N = m + n_h`), verifying idempotency `P_real^2 = P_real`
and `[J_real, P_real] = 0`.
"""
function homogeneous_grassmannian_frame(Z::AbstractMatrix{<:Number})
    Zc = Matrix{ComplexF64}(Z)
    P_c = _TOFG.krein_graph_projector(Zc)
    N = size(P_c, 1)
    P_real = _RKCPT.doubled_real_embed(P_c)
    P_real = 0.5 .* (P_real .+ P_real')
    J_real = _RKCPT.doubled_real_J(N)
    idem_err = norm(P_real * P_real .- P_real)
    j_comm_err = norm(J_real * P_real .- P_real * J_real)
    return (
        Z=Zc,
        P_c=P_c,
        P_real=P_real,
        J_real=J_real,
        idem_err=idem_err,
        j_comm_err=j_comm_err,
    )
end

"""
    real_modular_surprisal_from_homogeneous(Z::AbstractMatrix{<:Number}, frame::FiveGradedNuclearFrame, rep::LittleGroupRepData; alpha_H::Real=0.8, alpha_J::Real=0.35, alpha_G::Real=0.2)

Constructs the real modular surprisal Hamiltonian `K_surp = -log rho` in
symmetry-adapted homogeneous coordinates `Z` on the 5-graded frame `(frame, rep)`:
1. Forms the symmetry-adapted generator `K_sym = alpha_H * H + alpha_J * Jz + alpha_G * Gamma`
   projected onto the homogeneous Grassmannian sector `P(Z)` (`K_adap = P(Z) K_sym P(Z)`),
2. Computes the Gibbs density `rho = exp(-K_adap)` via `ozaki_pade_exp` and its
   iterative modular logarithm `L = ozaki_gl_log(rho; P_core=P(Z))`,
3. Embeds `-L` into the doubled-real carrier `K_surp_real = doubled_real_embed(-L)`,
   splitting it into traceless dilation shear + central Weyl Berezinian potential
   via `weyl_gauge_dilation_split`.
"""
function real_modular_surprisal_from_homogeneous(
    Z::AbstractMatrix{<:Number},
    frame::_TOFG.FiveGradedNuclearFrame,
    rep::_TOFG.LittleGroupRepData;
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
)
    hf = homogeneous_grassmannian_frame(Z)
    P_c = hf.P_c
    N = size(P_c, 1)
    H_op = 0.5 .* (frame.H .+ frame.H')
    Jz_op = 0.5 .* (rep.Jz .+ rep.Jz')
    G_op = 0.5 .* (frame.Gamma .+ frame.Gamma')
    K_sym = Float64(alpha_H) .* H_op .+ Float64(alpha_J) .* Jz_op .+ Float64(alpha_G) .* G_op
    K_adap = _TOFG.ozaki2_complex_mul(P_c, _TOFG.ozaki2_complex_mul(K_sym, P_c))
    K_adap = 0.5 .* (K_adap .+ K_adap')

    gexp = _TOFG.supergrassmannian_gibbs_exp(K_adap)
    L_mod = _TOFG.supergrassmannian_modular_log(gexp.exp_neg_K; P_core=P_c)
    K_surp_c = 0.5 .* (-L_mod .+ (-L_mod)')
    K_surp_real = _RKCPT.doubled_real_embed(K_surp_c)
    K_surp_real = 0.5 .* (K_surp_real .+ K_surp_real')

    surp_match_err = norm(_TOFG.ozaki2_complex_mul(P_c, K_surp_c .- K_adap))
    sym_err = norm(K_surp_real .- K_surp_real')
    j_comm_err = norm(hf.J_real * K_surp_real .- K_surp_real * hf.J_real)
    proj_comm_err = norm(hf.P_real * K_surp_real .- K_surp_real * hf.P_real)
    split = _TOFG.weyl_gauge_dilation_split(K_surp_real)

    return (
        homog_frame=hf,
        K_adap=K_adap,
        K_surp_c=K_surp_c,
        K_surp_real=K_surp_real,
        psi=gexp.psi,
        surp_match_err=surp_match_err,
        sym_err=sym_err,
        j_comm_err=j_comm_err,
        proj_comm_err=proj_comm_err,
        gauge_err=norm(split.gauge),
        split=split,
    )
end

"""
    erlangen_symmetry_adapted_invariants(Z, frame, rep; dZ=nothing, alpha_H=0.8, alpha_J=0.35, alpha_G=0.2)

Extracts the Erlangen 2.0 geometry invariants as explicit symmetry-adapted
coordinates on the homogeneous Grassmannian base `Z`:
- Para-Kahler generating potential `psi` & `Z_2` supertrace `supertrace_P`
- Cartan soldering Fisher-BKM metric `g_fisher`, Berry curvature `omega_berry`,
  and Gauss-Codazzi residual `gauss_codazzi_res`
- 3-channel Weyl-Berezinian coordinates `(c_weyl, dilation_norm, gauge_norm)`
- Iterative Drazin core-nilpotent residual `(drazin_comm_err, drazin_nilp_norm)`
"""
function erlangen_symmetry_adapted_invariants(
    Z::AbstractMatrix{<:Number},
    frame::_TOFG.FiveGradedNuclearFrame,
    rep::_TOFG.LittleGroupRepData;
    dZ::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
    alpha_H::Real=0.8,
    alpha_J::Real=0.35,
    alpha_G::Real=0.2,
)
    ms = real_modular_surprisal_from_homogeneous(
        Z, frame, rep; alpha_H=alpha_H, alpha_J=alpha_J, alpha_G=alpha_G,
    )
    P_c = ms.homog_frame.P_c
    N = size(P_c, 1)
    Q_c = Matrix{ComplexF64}(I, N, N) .- P_c
    kframe = _TOFG.build_krein_super_graph_frame(frame)
    supertrace_P = _TOFG.supertrace(kframe, P_c)

    dZc = dZ === nothing ? (0.1 .* frame.H .+ 0.05im .* rep.Jx) : Matrix{ComplexF64}(dZ)
    theta_1 = _TOFG.ozaki2_complex_mul(Q_c, _TOFG.ozaki2_complex_mul(dZc, P_c))
    theta_2 = _TOFG.ozaki2_complex_mul(Q_c, _TOFG.ozaki2_complex_mul(rep.Jy, P_c))
    qgt_11 = tr(_TOFG.ozaki2_complex_mul(Matrix(theta_1'), theta_1))
    qgt_12 = tr(_TOFG.ozaki2_complex_mul(Matrix(theta_1'), theta_2))
    g_fisher = real(qgt_11)
    omega_berry = imag(qgt_12)

    gc_lhs = P_c * dZc' * Q_c * rep.Jy * P_c .- P_c * rep.Jy' * Q_c * dZc * P_c
    gc_rhs = theta_1' * theta_2 .- theta_2' * theta_1
    gauss_codazzi_res = norm(gc_lhs .- gc_rhs)

    c_weyl = real(tr(ms.split.central)) / Float64(size(ms.split.central, 1))
    dilation_norm = norm(ms.split.dilation)
    gauge_norm = norm(ms.split.gauge)

    dr = _TOFG.supergrassmannian_drazin_split(ms.K_adap, 1; use_ozaki2=true)

    return (
        psi=ms.psi,
        supertrace_P=supertrace_P,
        g_fisher=g_fisher,
        omega_berry=omega_berry,
        gauss_codazzi_res=gauss_codazzi_res,
        c_weyl=c_weyl,
        dilation_norm=dilation_norm,
        gauge_norm=gauge_norm,
        drazin_comm_err=dr.comm_err,
        drazin_nilp_norm=norm(dr.N_rad),
        coord_vec=Float64[ms.psi, real(supertrace_P), g_fisher, omega_berry, c_weyl, dilation_norm],
    )
end

end # module CovariantDiracBdGZornBridge
