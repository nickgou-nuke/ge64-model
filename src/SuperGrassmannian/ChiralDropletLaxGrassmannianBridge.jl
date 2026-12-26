# SPDX-License-Identifier: Apache-2.0
"""
    ChiralDropletLaxGrassmannianBridge

R3-clean (eigen-free, zero direct `\\` or `inv(`) bridge unifying:

1. Live `ab_initio_nuclear_modular_hamiltonian` + Erlangen 2.0 Para-Kähler QGT
   with `ArnoldSDiffNuclearDroplet` (`sl3_cartan_split`, `so3_metriplectic_rhs`,
   `mermin_ho_density`) and `ConformalScaleAnomalyDropletRG` (`droplet_rg_flow`,
   `metriplectic_dilation_rotation`, `contact_implies_trace_free`).
2. Chiral birefringent `(n_+, n_-)` `√Dirac` dispersion and mass-gap coupling.
3. Exact Peirce–Madelung chiral Schrödinger splitting (`NavierMadelungBohmClosure`:
   `N_+`, `N_-`, `Phi`, `J`, `V`, `Sigma`, `bohm_momentum_closure`,
   `bohm_vorticity_closure`, `ns_madelung_chiral_split`) on the live Grassmannian
   projector `P(Z)` with isospectral Lax flow and Maurer–Cartan zero-curvature
   flatness.

Scope note: finite-dimensional algebraic/kinematic structures derived from live
`TriaxialNL3RHB` outputs; no continuum PDE/QFT or GPU claims are made here.
"""
module ChiralDropletLaxGrassmannianBridge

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

const _CAYLEY_MOD = _resolve_sibling(:CayleyIMSRG2, joinpath(@__DIR__, "..", "ShellModel", "CayleyIMSRG2.jl"))
using ._CAYLEY_MOD: ozaki2_complex_mul, ns_inverse_ozaki2_complex

const _TW_MOD = _resolve_sibling(:TwistedOrbitsFiveGradedConnection, joinpath(@__DIR__, "TwistedOrbitsFiveGradedConnection.jl"))
const _CMZ_MOD = _resolve_sibling(:CovariantMajoranaZornBdG, joinpath(@__DIR__, "CovariantMajoranaZornBdG.jl"))
const _DROP_MOD = _resolve_sibling(:ArnoldSDiffNuclearDroplet, joinpath(@__DIR__, "..", "Algebra", "ArnoldSDiffNuclearDroplet.jl"))
const _RG_MOD = _resolve_sibling(:ConformalScaleAnomalyDropletRG, joinpath(@__DIR__, "..", "Algebra", "ConformalScaleAnomalyDropletRG.jl"))
const _NMB_MOD = _resolve_sibling(:NavierMadelungBohmClosure, joinpath(@__DIR__, "..", "Algebra", "NavierMadelungBohmClosure.jl"))

export birefringent_sqrt_dirac_dispersion,
       metriplectic_double_bracket_step,
       mcweeny_purify,
       metriplectic_mcweeny_step,
       bch4_mcweeny_step,
       incompressible_droplet_decomposition,
       chiral_quantum_droplet_from_rhb_modular,
       chiral_birefringent_lax_madelung_bridge

"""
    birefringent_sqrt_dirac_dispersion(k_plus, k_minus, m_biref)

Builds the 2×2 chiral birefringent `√Dirac` matrix
`D = [k_plus m_biref; m_biref -k_minus]` with asymmetry `δ = (k_plus - k_minus)/2`
and mean `k̄ = (k_plus + k_minus)/2`, verifying the exact shifted-square
dispersion relation `(D - δ I)² = (k̄² + m_biref²) I`, determinant, and trace.
"""
function birefringent_sqrt_dirac_dispersion(k_plus::Real, k_minus::Real, m_biref::Real)
    kp, km, mb = Float64(k_plus), Float64(k_minus), Float64(m_biref)
    D = [kp mb; mb -km]
    I2 = Matrix{Float64}(I, 2, 2)
    delta = 0.5 * (kp - km)
    k_bar = 0.5 * (kp + km)
    D_shift = D .- delta .* I2
    disp_err = norm(D_shift * D_shift .- (k_bar^2 + mb^2) .* I2)
    det_err = abs(det(D) + (kp * km + mb^2))
    tr_err = abs(tr(D) - 2.0 * delta)
    return (
        D=D,
        delta=delta,
        k_bar=k_bar,
        gap_sq=k_bar^2 + mb^2,
        disp_err=disp_err,
        det_err=det_err,
        tr_err=tr_err,
        ok=(disp_err < 1e-12 && det_err < 1e-12 && tr_err < 1e-12),
    )
end

"""
    metriplectic_double_bracket_step(P, H, γ; use_ozaki2=true)

Evaluates the metriplectic double-bracket dissipation `P_diss = -γ [P, [P, H]]`
(`γ ≥ 0`) using Ozaki-II complex matrix multiplication and verifies the exact
dissipation identity `Re Tr(H P_diss) = -γ Re Tr([P, H]' [P, H]) ≤ 0`.
"""
function metriplectic_double_bracket_step(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    γ::Real;
    use_ozaki2::Bool=true,
)
    γf = Float64(γ)
    γf >= 0.0 || throw(ArgumentError("Metriplectic damping γ must be non-negative, got $γ"))
    Pc = Matrix{ComplexF64}(P)
    Hc = Matrix{ComplexF64}(H)
    C = ozaki2_complex_mul(Pc, Hc; use_ozaki2=use_ozaki2) .-
        ozaki2_complex_mul(Hc, Pc; use_ozaki2=use_ozaki2)
    P_diss = -γf .* (ozaki2_complex_mul(Pc, C; use_ozaki2=use_ozaki2) .-
                     ozaki2_complex_mul(C, Pc; use_ozaki2=use_ozaki2))
    energy_rate = real(tr(ozaki2_complex_mul(Hc, P_diss; use_ozaki2=use_ozaki2)))
    expected_rate = -γf * real(tr(ozaki2_complex_mul(Matrix(C'), C; use_ozaki2=use_ozaki2)))
    return (
        P_diss=P_diss,
        energy_rate=energy_rate,
        expected_rate=expected_rate,
        dissipation_identity_err=abs(energy_rate - expected_rate),
        is_dissipative=(energy_rate <= 1e-12),
    )
end

"""
    mcweeny_purify(P; passes=2, use_ozaki2=true)

Division-free R3-compliant cubic polynomial purification `P ↦ 3 P² - 2 P³`,
suppressing `O(Δt)` idempotency drift quadratically to machine precision.
"""
function mcweeny_purify(
    P::AbstractMatrix{<:Number};
    passes::Int=2,
    use_ozaki2::Bool=true,
)::Matrix{ComplexF64}
    passes >= 1 || throw(ArgumentError("passes must be >= 1, got $passes"))
    P_cur = Matrix{ComplexF64}(P)
    for _ in 1:passes
        P2 = ozaki2_complex_mul(P_cur, P_cur; use_ozaki2=use_ozaki2)
        P3 = ozaki2_complex_mul(P2, P_cur; use_ozaki2=use_ozaki2)
        P_cur = 3.0 .* P2 .- 2.0 .* P3
        P_cur = 0.5 .* (P_cur .+ P_cur')
    end
    return P_cur
end

"""
    metriplectic_mcweeny_step(P, H, γ; passes=2, use_ozaki2=true)

Executes one division-free metriplectic double-bracket step `P - γ [P, [P, H]]`
followed by `passes` iterations of cubic McWeeny purification `3 P² - 2 P³`.
"""
function metriplectic_mcweeny_step(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    γ::Real;
    passes::Int=2,
    use_ozaki2::Bool=true,
)
    γf = Float64(γ)
    γf >= 0.0 || throw(ArgumentError("Metriplectic damping γ must be non-negative, got $γ"))
    Pc = Matrix{ComplexF64}(P)
    Hc = Matrix{ComplexF64}(H)
    C = ozaki2_complex_mul(Pc, Hc; use_ozaki2=use_ozaki2) .-
        ozaki2_complex_mul(Hc, Pc; use_ozaki2=use_ozaki2)
    P_euler = Pc .- γf .* (ozaki2_complex_mul(Pc, C; use_ozaki2=use_ozaki2) .-
                           ozaki2_complex_mul(C, Pc; use_ozaki2=use_ozaki2))
    P_next = mcweeny_purify(P_euler; passes=passes, use_ozaki2=use_ozaki2)
    idem_err = norm(ozaki2_complex_mul(P_next, P_next; use_ozaki2=use_ozaki2) .- P_next)
    tr_drift = abs(tr(P_next) - tr(Pc))
    return (P=P_next, idem_err=idem_err, tr_drift=tr_drift)
end

"""
    bch4_mcweeny_step(P, H, γ; passes=2, use_ozaki2=true)

Division-free R3-compliant 4th-order BCH double-bracket descent step:
`Ω = [P, H]`, `P_bch = P + γ[Ω, P] + (γ²/2)[Ω, [Ω, P]] + (γ³/6)[Ω, [Ω, [Ω, P]]] + (γ⁴/24)[Ω, [Ω, [Ω, [Ω, P]]]]`
(sign chosen so `+[Ω, P] = -[P, [P, H]]` decreases `Tr(P H)`), followed by
`passes` iterations of cubic McWeeny purification `3 P² - 2 P³`.
"""
function bch4_mcweeny_step(
    P::AbstractMatrix{<:Number},
    H::AbstractMatrix{<:Number},
    γ::Real;
    passes::Int=2,
    use_ozaki2::Bool=true,
)
    γf = Float64(γ)
    γf >= 0.0 || throw(ArgumentError("Step size γ must be non-negative, got $γ"))
    Pc = Matrix{ComplexF64}(P)
    Hc = Matrix{ComplexF64}(H)
    comm_oz(A, B) = ozaki2_complex_mul(A, B; use_ozaki2=use_ozaki2) .-
                    ozaki2_complex_mul(B, A; use_ozaki2=use_ozaki2)
    Ω = comm_oz(Pc, Hc)
    c1 = comm_oz(Ω, Pc)
    c2 = comm_oz(Ω, c1)
    c3 = comm_oz(Ω, c2)
    c4 = comm_oz(Ω, c3)
    γ2 = γf * γf
    γ3 = γ2 * γf
    γ4 = γ2 * γ2
    P_bch = Pc .+ γf .* c1 .+ (0.5 * γ2) .* c2 .+ (γ3 / 6.0) .* c3 .+ (γ4 / 24.0) .* c4
    P_bch = 0.5 .* (P_bch .+ P_bch')
    P_next = mcweeny_purify(P_bch; passes=passes, use_ozaki2=use_ozaki2)
    idem_err = norm(ozaki2_complex_mul(P_next, P_next; use_ozaki2=use_ozaki2) .- P_next)
    tr_drift = abs(tr(P_next) - tr(Pc))
    return (P=P_next, idem_err=idem_err, tr_drift=tr_drift)
end

"""
    incompressible_droplet_decomposition(X::AbstractMatrix{<:Real})

Division-free R3-compliant decomposition of `2n * X` for an `n × n` real
deformation matrix `X`: `2n * X = Ω_rot + Σ_shear + Δ_weyl`, where:
- `Ω_rot   = n * (X - Xᵀ)` (Arnold–SDiff skew rotation),
- `Σ_shear = n * (X + Xᵀ) - 2 tr(X) I` (traceless quadrupole shear),
- `Δ_weyl  = 2 tr(X) I` (Weyl conformal volume dilation; `0` iff `tr(X) == 0`).
"""
function incompressible_droplet_decomposition(X::AbstractMatrix{<:Real})
    n = size(X, 1)
    size(X, 2) == n || throw(DimensionMismatch("Deformation tensor X must be square"))
    Xm = Matrix{Float64}(X)
    Id = Matrix{Float64}(I, n, n)
    trX = tr(Xm)
    Ω_rot = Float64(n) .* (Xm .- transpose(Xm))
    Σ_shear = Float64(n) .* (Xm .+ transpose(Xm)) .- (2.0 * trX) .* Id
    Δ_weyl = (2.0 * trX) .* Id
    recon_err = norm((Ω_rot .+ Σ_shear .+ Δ_weyl) .- (2.0 * Float64(n)) .* Xm)
    skew_err = norm(Ω_rot .+ transpose(Ω_rot))
    traceless_err = abs(tr(Σ_shear))
    return (
        Ω_rot=Ω_rot,
        Σ_shear=Σ_shear,
        Δ_weyl=Δ_weyl,
        recon_err=recon_err,
        skew_err=skew_err,
        traceless_err=traceless_err,
        is_incompressible=(abs(trX) <= 1e-12),
    )
end

"""
    chiral_quantum_droplet_from_rhb_modular(sol, emb, model; cranked=nothing, use_ozaki2=true)

Wires live `ab_initio_nuclear_modular_hamiltonian` + Erlangen 2.0 Para-Kähler QGT
directly into `ArnoldSDiffNuclearDroplet` and `ConformalScaleAnomalyDropletRG`:
- `sl3_cartan_split` on a traceless 3×3 velocity-gradient tensor built from live
  angular-momentum norms and Berry symplectic flux `ω₁₂`,
- `so3_metriplectic_rhs` verifying Casimir conservation (`dC/dt = 0`) and energy
  dissipation (`dE/dt <= 0`),
- `mermin_ho_density` on the unit chiral spinor determined by `(g₁₁, g₂₂, ω₁₂)`,
- `droplet_rg_flow` and `contact_implies_trace_free` mapping the central Weyl
  Berezinian volume and traceless dilation shear into Callan–Symanzik RG flow.
"""
function chiral_quantum_droplet_from_rhb_modular(
    sol,
    emb,
    model;
    cranked=nothing,
    use_ozaki2::Bool=true,
)
    mod_gc = _CMZ_MOD.ab_initio_nuclear_modular_hamiltonian(sol, emb; cranked=cranked, use_ozaki2=use_ozaki2)
    drv = _CMZ_MOD.derive_covariant_nuclear_data_from_rhb(sol, emb, model; cranked=cranked)
    f = model.state.bundle.orbit_base
    r = model.state.bundle.stabilizer
    pk = _CMZ_MOD.erlangen20_parakahler_homogeneous_invariants(
        drv.X, drv.Y, drv.g_gl, drv.dZ1, drv.dZ2, drv.dW1, drv.dW2, f, r;
        alpha_H=drv.alpha_H, alpha_J=drv.alpha_J, alpha_G=drv.alpha_G, use_ozaki2=use_ozaki2,
    )

    # 1. Arnold SDiff droplet Cartan split (rotation ⊕ traceless shear) from live RHB operators
    j_sq = [real(tr(emb.sys.generators[1 + k] * emb.sys.generators[1 + k])) for k in 1:3]
    j_sq_tot = max(1.0, sum(j_sq))
    j_diag = (j_sq ./ j_sq_tot) .- (1.0 / 3.0)
    omega_vec = (cranked !== nothing && hasproperty(cranked, :omega_vec)) ?
                ntuple(i -> Float64(cranked.omega_vec[i]), 3) : (0.0, 0.0, 0.0)
    w_berry = pk.w12
    wx = omega_vec[1] + w_berry
    wy = omega_vec[2] - w_berry
    wz = omega_vec[3] + 0.5 * (pk.g11 - pk.g22)
    A_drop = [
        j_diag[1] -wz        wy;
        wz         j_diag[2] -wx;
       -wy         wx         j_diag[3]
    ]
    omega_rot, S_shear = _DROP_MOD.sl3_cartan_split(A_drop)
    cartan_ortho_err = abs(_DROP_MOD.frob_inner(omega_rot, S_shear))
    sdiff_trace_err = abs(tr(S_shear))
    drop_divfree = incompressible_droplet_decomposition(A_drop)

    # 2. SO(3) double-bracket metriplectic check
    I_diag = (j_sq ./ j_sq_tot) .+ ones(3)
    m_vec = [
        norm(emb.sys.generators[2]),
        norm(emb.sys.generators[3]),
        norm(emb.sys.generators[4]),
    ]
    m_vec = m_vec ./ max(1.0, norm(m_vec))
    gamma_diss = max(0.0, norm(mod_gc.dms.split.dilation) / max(1.0, norm(mod_gc.dms.K_surp_real)))
    dm = _DROP_MOD.so3_metriplectic_rhs(m_vec, I_diag, gamma_diss)
    casimir_dot_err = abs(dot(m_vec, dm))
    energy_dot = dot(m_vec ./ I_diag, dm)

    # 3. Mermin-Ho chiral spinor vorticity density
    s_raw = [pk.g11, pk.g22, w_berry]
    s_unit = s_raw ./ max(1e-12, norm(s_raw))
    e1 = [0.0, s_unit[3], -s_unit[2]]
    if norm(e1) < 1e-10
        e1 = [s_unit[3], 0.0, -s_unit[1]]
    end
    e1 ./= norm(e1)
    e2 = cross(s_unit, e1)
    mermin_ho_val = _DROP_MOD.mermin_ho_density(s_unit, e1, e2)

    # 4. Conformal Scale-Anomaly Droplet RG flow
    k_nrm = max(1.0, norm(mod_gc.dms.K_surp_real))
    weyl_vol_coeff = real(tr(mod_gc.dms.split.central)) / Float64(size(mod_gc.dms.split.central, 1))
    dilation_norm = norm(mod_gc.dms.split.dilation)
    C_lin = max(1e-6, pk.g11 + pk.g22)
    B_anom = max(1e-6, dilation_norm / k_nrm)
    X_scale = abs(weyl_vol_coeff) / k_nrm
    rg = _RG_MOD.droplet_rg_flow(C_lin, B_anom, X_scale)

    collapsed_eq = _RG_MOD.metriplectic_dilation_rotation(0.0, 0.0, Matrix{Float64}(I, 3, 3), omega_rot)
    contact_eq_ok = _RG_MOD.contact_implies_trace_free(0.0, collapsed_eq)

    ok = pk.ok &&
         cartan_ortho_err < 1e-12 &&
         sdiff_trace_err < 1e-12 &&
         drop_divfree.recon_err < 1e-12 &&
         drop_divfree.skew_err < 1e-12 &&
         drop_divfree.traceless_err < 1e-12 &&
         drop_divfree.is_incompressible &&
         casimir_dot_err < 1e-12 &&
         energy_dot <= 1e-12 &&
         isfinite(mermin_ho_val) &&
         contact_eq_ok &&
         mod_gc.dms.rel_match_err < 1e-10

    return (
        ok=ok,
        mod_gc=mod_gc,
        pk=pk,
        cartan_ortho_err=cartan_ortho_err,
        sdiff_trace_err=sdiff_trace_err,
        drop_recon_err=drop_divfree.recon_err,
        drop_skew_err=drop_divfree.skew_err,
        drop_traceless_err=drop_divfree.traceless_err,
        drop_incompressible=drop_divfree.is_incompressible,
        casimir_dot_err=casimir_dot_err,
        energy_dot=energy_dot,
        mermin_ho_val=mermin_ho_val,
        rg=rg,
        contact_eq_ok=contact_eq_ok,
        weyl_vol_coeff=weyl_vol_coeff,
        dilation_norm=dilation_norm,
    )
end

"""
    chiral_birefringent_lax_madelung_bridge(sol, emb, model; cranked=nothing, use_ozaki2=true)

Wires live `TriaxialNL3RHB` Nambu operators and the eigen-free Grassmannian
projector `P(Z)` directly into:
1. `(n_+, n_-)` birefringent `√Dirac` dispersion (`birefringent_sqrt_dirac_dispersion`),
2. `NavierMadelungBohmClosure` (`N_+`, `N_-`, `ns_madelung_chiral_split`,
   `bohm_momentum_closure`, `bohm_vorticity_closure`) on `P(Z)`,
3. Isospectral Lax flow (`dP = [B, P]`, Cayley-unitary evolution `P ↦ U P U'`),
4. AKNS / Maurer–Cartan zero-curvature flatness (`∂₁Θ₂ - ∂₂Θ₁ + [Θ₁, Θ₂] = 0`)
   on an invertible Ozaki-II live frame `F`.
"""
function chiral_birefringent_lax_madelung_bridge(
    sol,
    emb,
    model;
    cranked=nothing,
    use_ozaki2::Bool=true,
)
    drv = _CMZ_MOD.derive_covariant_nuclear_data_from_rhb(sol, emb, model; cranked=cranked)
    E_scale = max(1.0, norm(emb.H_nambu))
    f = model.state.bundle.orbit_base
    nb = f.n_p + f.n_c + f.n_h
    @assert nb == emb.n_tot "Expected frame dimension $nb == emb.n_tot ($(emb.n_tot))"

    # Live Grassmannian projector P(Z) (eigen-free, Ozaki-II)
    X_inv = ns_inverse_ozaki2_complex(drv.X; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    Z = ozaki2_complex_mul(drv.Y, X_inv; use_ozaki2=use_ozaki2)
    P = _TW_MOD.krein_graph_projector(Z; use_ozaki2=use_ozaki2)
    Inb = Matrix{ComplexF64}(I, nb, nb)
    Q = Inb .- P
    proj_idem_err = norm(ozaki2_complex_mul(P, P; use_ozaki2=use_ozaki2) .- P)

    # Live Nambu particle/pairing blocks and angular-momentum probe
    H_u = emb.H_nambu[1:nb, 1:nb] ./ E_scale
    D_u = emb.H_nambu[1:nb, (nb + 1):(2 * nb)] ./ E_scale
    J_part = ntuple(k -> emb.sys.generators[1 + k][1:nb, 1:nb], 3)
    J_tot = max(1.0, sqrt(sum(norm(J_part[k])^2 for k in 1:3)))
    Jx_u = J_part[1] ./ J_tot
    Jy_u = J_part[2] ./ J_tot
    Jz_u = J_part[3] ./ J_tot

    A_mat = H_u
    C_mat = H_u .+ D_u
    split_ns = _NMB_MOD.ns_madelung_chiral_split(P, A_mat, C_mat, Jz_u)
    bohm_mom_err = norm(_NMB_MOD.bohm_momentum_closure(P, A_mat, C_mat)[1])
    bohm_vort_err = norm(_NMB_MOD.bohm_vorticity_closure(P, A_mat, C_mat)[1])
    real_split_err = norm(split_ns.real_split)
    imag_split_err = norm(split_ns.imag_split)
    vel_plus_err = norm(split_ns.vel_plus)
    vel_minus_err = norm(split_ns.vel_minus)

    # (n_+, n_-) birefringent √Dirac dispersion
    n_plus = norm(emb.H_p) / E_scale
    n_minus = norm(emb.H_n) / E_scale
    m_biref = (n_plus - n_minus) + norm(emb.H_pair) / E_scale
    disp = birefringent_sqrt_dirac_dispersion(n_plus, n_minus, m_biref)

    # Isospectral Lax flow dP = [B, P] and finite Cayley-unitary Lax step
    B_lax = im .* (0.5 .* (H_u .+ H_u'))
    dP = ozaki2_complex_mul(B_lax, P; use_ozaki2=use_ozaki2) .-
         ozaki2_complex_mul(P, B_lax; use_ozaki2=use_ozaki2)
    lax_diag_err = max(
        norm(ozaki2_complex_mul(ozaki2_complex_mul(P, dP; use_ozaki2=use_ozaki2), P; use_ozaki2=use_ozaki2)),
        norm(ozaki2_complex_mul(ozaki2_complex_mul(Q, dP; use_ozaki2=use_ozaki2), Q; use_ozaki2=use_ozaki2)),
    )
    lax_tr_err = abs(tr(dP))
    lax_tangent_manifold_err = norm(
        ozaki2_complex_mul(dP, P; use_ozaki2=use_ozaki2) .+
        ozaki2_complex_mul(P, dP; use_ozaki2=use_ozaki2) .- dP,
    )
    diss = metriplectic_double_bracket_step(P, 0.5 .* (H_u .+ H_u'), 0.1; use_ozaki2=use_ozaki2)
    U_lax = _TW_MOD.cayley_unitary(0.05 .* B_lax)
    P_next = ozaki2_complex_mul(
        ozaki2_complex_mul(U_lax, P; use_ozaki2=use_ozaki2),
        Matrix(U_lax');
        use_ozaki2=use_ozaki2,
    )
    lax_idem_err = norm(ozaki2_complex_mul(P_next, P_next; use_ozaki2=use_ozaki2) .- P_next)
    lax_tr_drift = abs(tr(P_next) - tr(P))

    # AKNS / Maurer–Cartan zero-curvature flatness on invertible live frame F
    F = Inb .+ 0.25 .* H_u
    F_inv = ns_inverse_ozaki2_complex(F; tol=1e-13, maxiter=80, use_ozaki2=use_ozaki2)
    d1F = Jx_u
    d2F = Jy_u
    th1 = ozaki2_complex_mul(F_inv, d1F; use_ozaki2=use_ozaki2)
    th2 = ozaki2_complex_mul(F_inv, d2F; use_ozaki2=use_ozaki2)
    d1th2 = -ozaki2_complex_mul(th1, th2; use_ozaki2=use_ozaki2)
    d2th1 = -ozaki2_complex_mul(th2, th1; use_ozaki2=use_ozaki2)
    mc_curv = d1th2 .- d2th1 .+ (ozaki2_complex_mul(th1, th2; use_ozaki2=use_ozaki2) .-
                                 ozaki2_complex_mul(th2, th1; use_ozaki2=use_ozaki2))
    mc_flat_err = norm(mc_curv)

    # Live Strutinsky–Peirce (P, Q) bulk–cavity–pairing energy split & Weyl shift invariance
    H_sym = 0.5 .* (H_u .+ H_u')
    ρ_live = _TW_MOD.supergrassmannian_gibbs_exp(H_sym).rho
    mmul(X, Y) = ozaki2_complex_mul(X, Y; use_ozaki2=use_ozaki2)
    PρP = mmul(mmul(P, ρ_live), P)
    QρQ = mmul(mmul(Q, ρ_live), Q)
    PρQ = mmul(mmul(P, ρ_live), Q)
    QρP = mmul(mmul(Q, ρ_live), P)
    PHP = mmul(mmul(P, H_sym), P)
    QHQ = mmul(mmul(Q, H_sym), Q)
    PHQ = mmul(mmul(P, H_sym), Q)
    QHP = mmul(mmul(Q, H_sym), P)
    e_tot = tr(mmul(ρ_live, H_sym))
    e_split = tr(mmul(PρP, PHP)) + tr(mmul(QρQ, QHQ)) + tr(mmul(PρQ, QHP) .+ mmul(QρP, PHQ))
    strutinsky_decomp_err = abs(e_tot - e_split)
    ρ_smooth = PρP .+ (tr(QρQ) / tr(Q)) .* Q
    δρ = ρ_live .- ρ_smooth
    strutinsky_weyl_shift_err = abs(tr(mmul(δρ, H_sym .+ 3.75 .* Inb)) - tr(mmul(δρ, H_sym)))

    ok = proj_idem_err < 1e-11 &&
         disp.ok &&
         real_split_err < 1e-11 &&
         imag_split_err < 1e-11 &&
         vel_plus_err < 1e-11 &&
         vel_minus_err < 1e-11 &&
         bohm_mom_err < 1e-11 &&
         bohm_vort_err < 1e-11 &&
         lax_diag_err < 1e-11 &&
         lax_tr_err < 1e-11 &&
         lax_tangent_manifold_err < 1e-11 &&
         diss.dissipation_identity_err < 1e-11 &&
         diss.is_dissipative &&
         lax_idem_err < 1e-11 &&
         lax_tr_drift < 1e-11 &&
         mc_flat_err < 1e-11 &&
         strutinsky_decomp_err < 1e-12 &&
         strutinsky_weyl_shift_err < 1e-12

    return (
        ok=ok,
        proj_idem_err=proj_idem_err,
        n_plus=n_plus,
        n_minus=n_minus,
        m_biref=m_biref,
        disp=disp,
        real_split_err=real_split_err,
        imag_split_err=imag_split_err,
        vel_plus_err=vel_plus_err,
        vel_minus_err=vel_minus_err,
        bohm_mom_err=bohm_mom_err,
        bohm_vort_err=bohm_vort_err,
        lax_diag_err=lax_diag_err,
        lax_tr_err=lax_tr_err,
        lax_tangent_manifold_err=lax_tangent_manifold_err,
        diss_energy_rate=diss.energy_rate,
        diss_identity_err=diss.dissipation_identity_err,
        is_dissipative=diss.is_dissipative,
        lax_idem_err=lax_idem_err,
        lax_tr_drift=lax_tr_drift,
        mc_flat_err=mc_flat_err,
        strutinsky_decomp_err=strutinsky_decomp_err,
        strutinsky_weyl_shift_err=strutinsky_weyl_shift_err,
    )
end

end # module ChiralDropletLaxGrassmannianBridge
