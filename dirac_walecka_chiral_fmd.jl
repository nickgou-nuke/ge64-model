#!/usr/bin/env julia
#=
Relativistic Equivariant Dirac-Walecka Chiral FMD Prototype

Covers 4 coupled physics & verification pillars:
  1. Circular-polarized chiral lightcone algebra + Weyl <-> Dirac unitary equivalence
  2. Exact no-sea Walecka (sigma-omega) nuclear matter saturation & Hugenholtz-van Hove theorem
  3. Radial Dirac-Walecka bound states in 16O & 64Ge (analytic HO spinor basis, zero fermion doubling,
     automatic nuclear spin-orbit splittings from S < 0, V > 0 with zero ad-hoc V_LS)
  4. SL(2,C)-equivariant Kaiser forward-tube chiral wavepackets + Ruiz/Sinkhorn Dirac overlap (N=16, 64)
=#

using LinearAlgebra
using Printf

const HBC_DW = 197.327053
const M_NUC_DW = 939.0

# ---------------------------------------------------------------------------
# 1. Circular Lightcone Algebra & Weyl <-> Dirac Intertwiner
# ---------------------------------------------------------------------------

const P_UP      = ComplexF64[1 0; 0 0]
const P_DOWN    = ComplexF64[0 0; 0 1]
const SIG_PLUS  = ComplexF64[0 1; 0 0]
const SIG_MINUS = ComplexF64[0 0; 1 0]

pauli_lightcone(pp::Float64, pm::Float64, pperp::ComplexF64) =
    pp * P_UP + pm * P_DOWN + pperp * SIG_PLUS + conj(pperp) * SIG_MINUS

function test_circular_lightcone_and_intertwiner()
    println("\n=== Test 1: Circular Chiral Lightcone Algebra & Operator-Lifted Weyl <-> Dirac Intertwiner ===")
    @assert norm(P_UP + P_DOWN - I) < 1e-15
    @assert norm(SIG_PLUS * SIG_PLUS) == 0.0
    @assert norm(SIG_MINUS * SIG_MINUS) == 0.0
    @assert norm(SIG_PLUS * SIG_MINUS - P_UP) == 0.0
    @assert norm(SIG_MINUS * SIG_PLUS - P_DOWN) == 0.0

    # Test mass-shell momentum soldered on lightcone
    p1, p2, p3 = 185.0, -92.0, 240.0
    M_eff = 550.0
    p0 = sqrt(p1^2 + p2^2 + p3^2 + M_eff^2)
    P_lc = pauli_lightcone(p0 + p3, p0 - p3, ComplexF64(p1, -p2))
    det_err = abs(real(det(P_lc)) - M_eff^2)
    @printf("  Lightcone Pauli det(P) = %.6f vs (M^*)^2 = %.6f | err = %.3e\n",
            real(det(P_lc)), M_eff^2, det_err)
    @assert det_err < 1e-10

    # Operator-lifted 8x8 Weyl <-> Dirac Walecka equivalence
    n = 8
    rng_mat(s) = (A = [sin(0.37 * i + 0.51 * j + s) + 0.3im * cos(0.29 * i - 0.61 * j) for i in 1:n, j in 1:n]; 0.5 * (A + A'))
    M_op = 939.0 * Matrix{ComplexF64}(I, n, n)
    S_op = rng_mat(1.0) * 400.0
    V_op = rng_mat(2.0) * 350.0
    sp_op = rng_mat(3.0) * 200.0
    H_dirac = [M_op + S_op + V_op   sp_op;
               sp_op                -(M_op + S_op) + V_op]
    H_weyl  = [V_op + sp_op          M_op + S_op;
               M_op + S_op           V_op - sp_op]
    U_w2d = (1.0 / sqrt(2.0)) * [Matrix{ComplexF64}(I, n, n)   Matrix{ComplexF64}(I, n, n);
                                 Matrix{ComplexF64}(I, n, n)  -Matrix{ComplexF64}(I, n, n)]
    intertwine_err = norm(U_w2d * H_weyl * U_w2d - H_dirac)
    @printf("  Operator-lifted 16x16 ||U H_weyl U - H_dirac||_F = %.3e\n", intertwine_err)
    @assert intertwine_err < 1e-11
end

# ---------------------------------------------------------------------------
# 2. Exact No-Sea Walecka Relativistic Nuclear Matter & Hugenholtz-van Hove
# ---------------------------------------------------------------------------

function solve_mstar_walecka(kf_fm::Float64, Cs2::Float64; M::Float64=M_NUC_DW)
    kf = kf_fm * HBC_DW
    pref = Cs2 / (pi^2 * M^2)
    # Solve f(Ms) = Ms - M + pref * Ms * (kf*Ef - Ms^2 * log((kf+Ef)/Ms)) = 0
    Ms = 0.55 * M
    for _ in 1:80
        Ef = sqrt(kf^2 + Ms^2)
        L  = log((kf + Ef) / Ms)
        # rho_s_nat = Ms/pi^2 * (kf*Ef - Ms^2 * L)
        I_s = Ms * (kf * Ef - Ms^2 * L)
        f = Ms - M + pref * I_s
        abs(f) < 1e-13 && break
        # d(I_s)/dMs = (kf*Ef - Ms^2*L) + Ms*(kf*Ms/Ef - 2*Ms*L - Ms^2*( (Ms/Ef)/(kf+Ef) - 1/Ms ))
        # Simpler exact derivative via 4*M / (2*pi^2) integrand derivative
        dI_s = (kf * Ef - Ms^2 * L) + Ms * (kf * Ms / Ef - 2.0 * Ms * L + Ms^2 * (1.0 / Ms - Ms / (Ef * (kf + Ef))))
        df = 1.0 + pref * dI_s
        Ms -= f / df
        Ms = clamp(Ms, 50.0, M)
    end
    return Ms
end

function walecka_eos(kf_fm::Float64, Cs2::Float64, Cv2::Float64; M::Float64=M_NUC_DW)
    kf = kf_fm * HBC_DW
    Ms = solve_mstar_walecka(kf_fm, Cs2; M=M)
    Ef = sqrt(kf^2 + Ms^2)
    L  = log((kf + Ef) / Ms)
    # Natural units (MeV^3 and MeV^4) with spin-isospin degeneracy gamma = 4
    rho_B_nat = (2.0 / (3.0 * pi^2)) * kf^3
    rho_B_fm3 = rho_B_nat / (HBC_DW^3)
    # Kinetic energy density: (2/pi^2) int_0^kf k^2 sqrt(k^2+Ms^2) dk
    # = (1/(4 pi^2)) [kf * Ef * (2 kf^2 + Ms^2) - Ms^4 * log((kf+Ef)/Ms)]
    eps_kin = (1.0 / (4.0 * pi^2)) * (kf * Ef * (2.0 * kf^2 + Ms^2) - Ms^4 * L)
    eps_sig = 0.5 * (M^2 / Cs2) * (M - Ms)^2
    eps_ome = 0.5 * (Cv2 / M^2) * rho_B_nat^2
    eps_tot = eps_kin + eps_sig + eps_ome
    E_per_A = eps_tot / rho_B_nat - M
    S_pot = Ms - M
    V_pot = (Cv2 / M^2) * rho_B_nat
    E_fermi_m_M = Ef + V_pot - M
    return (kf=kf_fm, rho=rho_B_fm3, E_A=E_per_A, E_F=E_fermi_m_M,
            Ms=Ms, S=S_pot, V=V_pot)
end

function test_walecka_nuclear_matter()
    println("\n=== Test 2: Exact No-Sea Walecka Relativistic Nuclear Matter & Hugenholtz-van Hove ===")
    # Standard Serot-Walecka QHD-I parameters (Adv. Nucl. Phys. 16, 1986):
    Cs2 = 267.1
    Cv2 = 195.9
    # Locate exact saturation Fermi momentum kf_sat where d(E/A)/dk_F = (3/k_F)(E_F - E/A) = 0
    # Using bisection on (E_F - E_A) avoids O(sqrt(eps)) precision loss of function-only golden search.
    lo, hi = 1.25, 1.55
    for _ in 1:65
        mid = 0.5 * (lo + hi)
        s = walecka_eos(mid, Cs2, Cv2)
        if s.E_F - s.E_A < 0.0
            lo = mid
        else
            hi = mid
        end
    end
    kf_sat = 0.5 * (lo + hi)
    sat = walecka_eos(kf_sat, Cs2, Cv2)
    hvh_err = abs(sat.E_F - sat.E_A)
    @printf("  QHD-I (Cs^2=%.1f, Cv^2=%.1f) Saturation: k_F = %.5f fm^-1 (rho_0 = %.4f fm^-3)\n",
            Cs2, Cv2, sat.kf, sat.rho)
    @printf("    E/A - M = %.6f MeV | M^*/M = %.5f (M^* = %.2f MeV)\n",
            sat.E_A, sat.Ms / M_NUC_DW, sat.Ms)
    @printf("    Scalar S = %.2f MeV | Vector V = %+.2f MeV | V+S = %+.2f MeV | V-S = %.2f MeV\n",
            sat.S, sat.V, sat.V + sat.S, sat.V - sat.S)
    @printf("    Hugenholtz-van Hove: |E_Fermi - E/A| = %.3e MeV\n", hvh_err)
    @assert abs(sat.kf - 1.42) < 0.02
    @assert abs(sat.E_A - (-15.75)) < 0.25
    @assert hvh_err < 1e-10
end

# ---------------------------------------------------------------------------
# 3. Radial Dirac-Walecka Solver in Analytic HO Basis (Zero Fermion Doubling)
# ---------------------------------------------------------------------------

function gauss_legendre_unit(n::Int)
    x = zeros(Float64, n); w = zeros(Float64, n)
    m = (n + 1) ÷ 2
    for i in 1:m
        z = cos(pi * (i - 0.25) / (n + 0.5))
        for _ in 1:40
            p1 = 1.0; p2 = 0.0
            for j in 1:n
                p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
            end
            pp = n * (z * p1 - p2) / (z^2 - 1.0)
            z1 = z; z = z1 - p1 / pp
            abs(z - z1) < 1e-15 && break
        end
        p1 = 1.0; p2 = 0.0
        for j in 1:n
            p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
        end
        pp = n * (z * p1 - p2) / (z^2 - 1.0)
        x[i] = -z; x[n + 1 - i] = z
        wi = 2.0 / ((1.0 - z^2) * pp^2)
        w[i] = wi; w[n + 1 - i] = wi
    end
    return x, w
end

# Evaluate r * R_{n,l}(r) and its derivative d/dr (r * R_{n,l}(r)) stably via log-gamma
function ho_radial_u_and_du(n::Int, l::Int, b::Float64, r::Float64)
    # u_{nl}(r) = r R_{nl}(r) = norm * x^{(l+1)/2} exp(-x/2) L_n^{(l+1/2)}(x), x = (r/b)^2
    y = r / b
    x = y * y
    alpha = l + 0.5
    # Log normalization: sqrt(2 * n! / (b * Gamma(n + l + 3/2)))
    lognorm = 0.5 * (log(2.0) + sum(log.(1:n); init=0.0) - log(b) -
                     (0.5 * log(pi) + sum(log.(0.5 .+ (0:(n + l))))))
    norm_fac = exp(lognorm)

    # Generalized Laguerre L_n^(alpha)(x) and derivative dL/dx
    L0 = 1.0; L1 = 1.0 + alpha - x
    dL0 = 0.0; dL1 = -1.0
    Ln, dLn = if n == 0
        (L0, dL0)
    elseif n == 1
        (L1, dL1)
    else
        La, Lb = L0, L1
        dLa, dLb = dL0, dL1
        for k in 2:n
            Lc = ((2k - 1 + alpha - x) * Lb - (k - 1 + alpha) * La) / k
            dLc = ((2k - 1 + alpha - x) * dLb - Lb - (k - 1 + alpha) * dLa) / k
            La, Lb = Lb, Lc
            dLa, dLb = dLb, dLc
        end
        (Lb, dLb)
    end
    env = norm_fac * (y^(l + 1)) * exp(-0.5 * x)
    u = env * Ln
    # d/dr (y^(l+1) exp(-y^2/2) L_n(y^2)) = (1/b) y^l exp(-y^2/2) [ ((l+1) - y^2) L_n + 2 y^2 dL/dx ]
    du = (norm_fac / b) * (y^l) * exp(-0.5 * x) * (((l + 1.0) - x) * Ln + 2.0 * x * dLn)
    return u, du
end

function solve_radial_dirac_walecka(kappa::Int, A_mass::Int;
                                    S0::Float64=-405.0, V0::Float64=340.0,
                                    r0::Float64=1.24, a_diff::Float64=0.65,
                                    N_ho::Int=14, R_max::Float64=28.0, N_quad::Int=180)
    l = kappa > 0 ? kappa : -kappa - 1
    ltilde = kappa > 0 ? l - 1 : l + 1
    b = HBC_DW / sqrt(M_NUC_DW * 41.0 * A_mass^(-1.0 / 3.0))
    R_ws = r0 * A_mass^(1.0 / 3.0)

    xg, wg = gauss_legendre_unit(N_quad)
    rq = 0.5 * R_max .* (xg .+ 1.0)
    wq = 0.5 * R_max .* wg

    UG  = zeros(Float64, N_quad, N_ho)
    dUG = zeros(Float64, N_quad, N_ho)
    UF  = zeros(Float64, N_quad, N_ho)
    dUF = zeros(Float64, N_quad, N_ho)
    for iq in 1:N_quad
        r = rq[iq]
        for n in 0:(N_ho - 1)
            UG[iq, n + 1], dUG[iq, n + 1] = ho_radial_u_and_du(n, l, b, r)
            UF[iq, n + 1], dUF[iq, n + 1] = ho_radial_u_and_du(n, ltilde, b, r)
        end
    end

    # Verify basis orthonormality to < 1e-13
    ortho_err = max(norm(UG' * (wq .* UG) - I), norm(UF' * (wq .* UF) - I))
    @assert ortho_err < 1e-12

    ws = 1.0 ./ (1.0 .+ exp.((rq .- R_ws) ./ a_diff))
    Sr = S0 .* ws
    Vr = V0 .* ws

    H_uu = zeros(Float64, N_ho, N_ho)
    H_ll = zeros(Float64, N_ho, N_ho)
    H_lu = zeros(Float64, N_ho, N_ho)
    H_ul = zeros(Float64, N_ho, N_ho)

    # H = [ M + S + V,  hbc * (-d/dr + kappa/r);  hbc * (d/dr + kappa/r),  -(M + S) + V ]
    for iq in 1:N_quad
        w = wq[iq]; r = rq[iq]
        Vp = M_NUC_DW + Sr[iq] + Vr[iq]
        Vm = -(M_NUC_DW + Sr[iq]) + Vr[iq]
        for j in 1:N_ho, i in 1:N_ho
            H_uu[i, j] += w * UG[iq, i] * Vp * UG[iq, j]
            H_ll[i, j] += w * UF[iq, i] * Vm * UF[iq, j]
            H_lu[i, j] += w * UF[iq, i] * HBC_DW * (dUG[iq, j] + (kappa / r) * UG[iq, j])
            H_ul[i, j] += w * UG[iq, i] * HBC_DW * (-dUF[iq, j] + (kappa / r) * UF[iq, j])
        end
    end

    herm_err = norm(H_lu - H_ul')
    @assert herm_err < 1e-11
    H_full = 0.5 * ([H_uu H_ul; H_lu H_ll] + [H_uu H_ul; H_lu H_ll]')
    F = eigen(Symmetric(H_full))
    # Select bound states strictly in the positive-energy gap (0 < E < M_NUC_DW)
    pos_idx = findall(e -> 0.0 < e < M_NUC_DW, F.values)
    states = []
    for idx in pos_idx
        vec = F.vectors[:, idx]
        c_u = vec[1:N_ho]
        c_l = vec[(N_ho + 1):end]
        p_norm = dot(c_u, c_u) + dot(c_l, c_l)
        krein_norm = dot(c_u, c_u) - dot(c_l, c_l)
        push!(states, (E_bind=F.values[idx] - M_NUC_DW, E_tot=F.values[idx],
                       p_norm=p_norm, krein_norm=krein_norm, f_frac=dot(c_l, c_l)))
    end
    return states, ortho_err, herm_err
end

function test_radial_dirac_spin_orbit()
    println("\n=== Test 3: Radial Dirac-Walecka Spin-Orbit Splitting (Zero Ad-Hoc V_LS!) ===")
    # 16O p-shell: 0p_{3/2} (kappa=-2) vs 0p_{1/2} (kappa=+1)
    st_p32, o1, h1 = solve_radial_dirac_walecka(-2, 16)
    st_p12, o2, h2 = solve_radial_dirac_walecka(+1, 16)
    e_p32 = st_p32[1]; e_p12 = st_p12[1]
    dSO_O16 = e_p12.E_bind - e_p32.E_bind
    @printf("  16O (basis ortho=%.2e, herm=%.2e):\n", max(o1, o2), max(h1, h2))
    @printf("    0p_{3/2}: E_bind = %7.3f MeV (Krein <psi_bar|psi> = %.4f, lower frac = %.4f)\n",
            e_p32.E_bind, e_p32.krein_norm, e_p32.f_frac)
    @printf("    0p_{1/2}: E_bind = %7.3f MeV (Krein <psi_bar|psi> = %.4f, lower frac = %.4f)\n",
            e_p12.E_bind, e_p12.krein_norm, e_p12.f_frac)
    @printf("    Automatic Dirac-Walecka spin-orbit splitting ΔE(0p1/2 - 0p3/2) = %.3f MeV (Exp ~ 6.2 MeV)\n", dSO_O16)
    @assert dSO_O16 > 4.0 && dSO_O16 < 10.0
    @assert abs(e_p32.p_norm - 1.0) < 1e-12 && e_p32.krein_norm < 1.0

    # 64Ge fp + 0g_{9/2} spin-orbit partners (0f7/2 vs 0f5/2, 1p3/2 vs 1p1/2, 0g9/2 vs 0g7/2)
    st_f72, _, _ = solve_radial_dirac_walecka(-4, 64)
    st_f52, _, _ = solve_radial_dirac_walecka(+3, 64)
    st_p32_64, _, _ = solve_radial_dirac_walecka(-2, 64)
    st_p12_64, _, _ = solve_radial_dirac_walecka(+1, 64)
    st_g92, _, _ = solve_radial_dirac_walecka(-5, 64)
    st_g72_100, _, _ = solve_radial_dirac_walecka(+4, 100)
    st_g92_100, _, _ = solve_radial_dirac_walecka(-5, 100)

    @printf("  64Ge (A=64) fp + 0g9/2 Dirac-Walecka Single-Particle Levels:\n")
    @printf("    0f_{7/2} = %7.3f MeV | 0f_{5/2} = %7.3f MeV -> ΔSO(0f) = %.3f MeV (generates Z,N=28 gap)\n",
            st_f72[1].E_bind, st_f52[1].E_bind, st_f52[1].E_bind - st_f72[1].E_bind)
    @printf("    1p_{3/2} = %7.3f MeV | 1p_{1/2} = %7.3f MeV -> ΔSO(1p) = %.3f MeV\n",
            st_p32_64[2].E_bind, st_p12_64[2].E_bind, st_p12_64[2].E_bind - st_p32_64[2].E_bind)
    if !isempty(st_g92)
        @printf("    0g_{9/2} = %7.3f MeV (bound; 0g_{7/2} pushed into continuum across N=50 gap)\n", st_g92[1].E_bind)
    end
    @printf("  100Sn (A=100) 0g Spin-Orbit Doublet:\n")
    @printf("    0g_{9/2} = %7.3f MeV | 0g_{7/2} = %7.3f MeV -> ΔSO(0g) = %.3f MeV (generates Z,N=50 gap)\n",
            st_g92_100[1].E_bind, st_g72_100[1].E_bind, st_g72_100[1].E_bind - st_g92_100[1].E_bind)
    @assert st_f52[1].E_bind - st_f72[1].E_bind > 4.0
    @assert st_g72_100[1].E_bind - st_g92_100[1].E_bind > 4.0
end

# ---------------------------------------------------------------------------
# 4. SL(2,C)-Equivariant Kaiser Forward-Tube Chiral Wavepackets & Sinkhorn
# ---------------------------------------------------------------------------

struct DiracForwardTubeWP
    Z::Vector{ComplexF64}  # 4-vector X - i a P in R^{1,3} - i V^+
    psiL::Vector{ComplexF64}
    psiR::Vector{ComplexF64}
end

# Lorentz soldering for a 4-vector z = (z0, z1, z2, z3) under L in SL(2,C)
function lorentz_act_4vec(L::Matrix{ComplexF64}, z::Vector{ComplexF64})::Vector{ComplexF64}
    V = ComplexF64[z[1] + z[4]          z[2] - im * z[3];
                   z[2] + im * z[3]     z[1] - z[4]]
    Vp = L * V * L'
    return ComplexF64[0.5 * (Vp[1, 1] + Vp[2, 2]),
                      0.5 * (Vp[1, 2] + Vp[2, 1]),
                      0.5im * (Vp[1, 2] - Vp[2, 1]),
                      0.5 * (Vp[1, 1] - Vp[2, 2])]
end

function lorentz_act_wp(L::Matrix{ComplexF64}, wp::DiracForwardTubeWP)::DiracForwardTubeWP
    Zp = lorentz_act_4vec(L, wp.Z)
    psiLp = L * wp.psiL
    psiRp = inv(L') * wp.psiR
    return DiracForwardTubeWP(Zp, psiLp, psiRp)
end

@inline minkowski_dot(u::Vector{ComplexF64}, v::Vector{ComplexF64}) =
    u[1]*v[1] - u[2]*v[2] - u[3]*v[3] - u[4]*v[4]

function forward_tube_dirac_overlap(wp1::DiracForwardTubeWP, wp2::DiracForwardTubeWP; m_scale::Float64=0.4)
    # Cross-sheet Dirac Krein pairing: <psi_L1, psi_R2> + <psi_R1, psi_L2>
    spin_ovl = dot(wp1.psiL, wp2.psiR) + dot(wp1.psiR, wp2.psiL)
    dZ = conj.(wp1.Z) .- wp2.Z
    # In forward tube (Im(Z) in -V^+), Im(conj(Z1)-Z2) = Im(Z1) + Im(-Z2) in +V^+, so -(dZ^2) has Re > 0
    s2 = -minkowski_dot(dZ, dZ)
    tube_ovl = exp(-0.5 * m_scale * sqrt(s2))
    return spin_ovl * tube_ovl
end

function ruiz_sinkhorn_eq_complex(S::Matrix{ComplexF64}; sweeps::Int=12)
    N = size(S, 1)
    M = abs.(S)
    dL = ones(Float64, N); dR = ones(Float64, N)
    for _ in 1:sweeps
        for i in 1:N
            r = maximum(@view M[i, :])
            if r > 0.0; s = 1.0 / sqrt(r); dL[i] *= s; M[i, :] .*= s; end
        end
        for j in 1:N
            c = maximum(@view M[:, j])
            if c > 0.0; s = 1.0 / sqrt(c); dR[j] *= s; M[:, j] .*= s; end
        end
    end
    Sp = Diagonal(dL) * S * Diagonal(dR)
    F = lu(Sp)
    Sp_inv = inv(F)
    X = Diagonal(dR) * Sp_inv * Diagonal(dL)
    Id = Matrix{ComplexF64}(I, N, N)
    for _ in 1:2
        R = Id - S * X
        X .+= Diagonal(dR) * (Sp_inv * (Diagonal(dL) * R))
    end
    return X, Sp
end

function build_forward_tube_packet_set(N::Int)
    wps = DiracForwardTubeWP[]
    for k in 1:N
        X = [0.15 * sin(0.7k), 1.4 * cos(0.5k), 1.1 * sin(0.9k), 0.9 * cos(1.3k)]
        pvec = [0.22 * cos(0.8k), -0.18 * sin(1.1k), 0.14 * cos(0.6k)]
        m0 = 1.0 + 0.05 * sin(k)
        P0 = sqrt(m0^2 + sum(abs2, pvec))
        P = [P0; pvec]
        a = 1.2 + 0.18 * (k % 8)
        Z = ComplexF64.(X) .- im * a .* ComplexF64.(P)
        # Deliberate row skew matching boosted chiral basis
        amp = exp(-0.14 * (k % 16))
        th = 0.4 * k
        psiL = amp * ComplexF64[cos(th), sin(th) * exp(0.3im * k)]
        psiR = amp * ComplexF64[exp(-0.2im * k), 0.4 * cos(0.5k)]
        push!(wps, DiracForwardTubeWP(Z, psiL, psiR))
    end
    return wps
end

function test_sl2c_forward_tube_fmd()
    println("\n=== Test 4: SL(2,C)-Equivariant Kaiser Forward-Tube Wavepackets & Ruiz/Sinkhorn ===")
    # Check isolated chiral sheet null scalar vs positive observer density
    wp_L_only = DiracForwardTubeWP(ComplexF64[-1im, 0, 0, 0], ComplexF64[0.8, 0.3 - 0.5im], ComplexF64[0.0, 0.0])
    krein_L = forward_tube_dirac_overlap(wp_L_only, wp_L_only)
    obs_L   = real(dot(wp_L_only.psiL, wp_L_only.psiL))
    @printf("  Isolated Weyl sheet: Krein scalar <L|L>_Dirac = %.3e | Observer j^0_L = %.6f > 0\n",
            abs(krein_L), obs_L)
    @assert abs(krein_L) == 0.0 && obs_L > 0.0

    # Construct non-trivial SL(2,C) transformation: loxodromic MA * SU(2) * boost
    chi, theta = 0.55, 0.72
    L_lox = ComplexF64[exp(0.5 * (chi + im * theta)) 0.0; 0.0 exp(-0.5 * (chi + im * theta))]
    # Shear/boost in x-direction
    bx = 0.42
    L_boost = ComplexF64[cosh(0.5 * bx) sinh(0.5 * bx); sinh(0.5 * bx) cosh(0.5 * bx)]
    # SU(2) rotation
    al, be = 0.41, 0.87
    L_rot = ComplexF64[cos(0.5be)*exp(-0.5im*al)  -sin(0.5be)*exp(-0.5im*al);
                       sin(0.5be)*exp( 0.5im*al)   cos(0.5be)*exp( 0.5im*al)]
    L_full = L_lox * L_boost * L_rot
    @assert abs(det(L_full) - 1.0) < 1e-14

    for N in (16, 64)
        wps = build_forward_tube_packet_set(N)
        wps_tr = [lorentz_act_wp(L_full, w) for w in wps]
        S_orig = [forward_tube_dirac_overlap(wps[i], wps[j]) for i in 1:N, j in 1:N]
        S_tr   = [forward_tube_dirac_overlap(wps_tr[i], wps_tr[j]) for i in 1:N, j in 1:N]
        lorentz_err = norm(S_tr - S_orig)
        X_raw = inv(lu(S_tr))
        res_raw = norm(Matrix{ComplexF64}(I, N, N) - S_tr * X_raw)
        X_eq, Sp = ruiz_sinkhorn_eq_complex(S_tr)
        k_raw = cond(S_tr); k_eq = cond(Sp)
        res_eq = norm(Matrix{ComplexF64}(I, N, N) - S_tr * X_eq)
        @printf("  N=%2d (%s): SL(2,C) inv ||S(L*Phi)-S(Phi)||_F = %.3e | κ(S)=%.2e -> κ(S')=%.2e (%.1fx) | ||I-SX|| raw=%.2e -> eq=%.2e\n",
                N, N == 16 ? "16O" : "64Ge", lorentz_err, k_raw, k_eq, k_raw / k_eq, res_raw, res_eq)
        @assert lorentz_err < 1e-12
        @assert res_eq < 1e-9 && res_eq <= res_raw + 1e-14
    end
end

function test_rhb_8x8_peirce_doubled_real_krein()
    println("\n=== Test 5: 8x8 RHB (++, -+, +-, --) Peirce & 16x16 Doubled-Real Krein Embedding ===")
    I2 = Matrix{ComplexF64}(I, 2, 2)
    I4 = Matrix{ComplexF64}(I, 4, 4)
    I8 = Matrix{ComplexF64}(I, 8, 8)
    Z2 = zeros(ComplexF64, 2, 2)
    Z4 = zeros(ComplexF64, 4, 4)

    beta4 = [I2 Z2; Z2 -I2]
    beta8 = [beta4 Z4; Z4 beta4]
    tauZ8 = [I4 Z4; Z4 -I4]
    @assert norm(beta8 * tauZ8 - tauZ8 * beta8) == 0.0

    p_pp = 0.25 * (I8 + beta8) * (I8 + tauZ8)
    p_mp = 0.25 * (I8 - beta8) * (I8 + tauZ8)
    p_pm = 0.25 * (I8 + beta8) * (I8 - tauZ8)
    p_mm = 0.25 * (I8 - beta8) * (I8 - tauZ8)
    Ps = (p_pp, p_mp, p_pm, p_mm)
    peirce_err = norm(sum(Ps) - I8)
    for a in 1:4, b in 1:4
        target = a == b ? Ps[a] : zeros(ComplexF64, 8, 8)
        peirce_err = max(peirce_err, norm(Ps[a] * Ps[b] - target))
    end

    # Build 8x8 RHB Hamiltonian with C-parity meson potentials (S^c = +S, V^c = -V)
    sig1 = ComplexF64[0 1; 1 0]; sig2 = ComplexF64[0 -im; im 0]; sig3 = ComplexF64[1 0; 0 -1]
    sp = 110.0 * sig1 - 75.0 * sig2 + 165.0 * sig3
    S_val, V_val, lam = -416.99, 330.71, 923.25
    Mstar = M_NUC_DW + S_val
    hD_p = [(Mstar + (V_val - lam)) * I2   sp;
            sp                             (-Mstar + (V_val - lam)) * I2]
    hD_h = [(-Mstar - (V_val - lam)) * I2  -conj.(sp);
            -conj.(sp)                      (Mstar - (V_val - lam)) * I2]

    # Even-parity (0+) pairing: Δ_{+-} = Δ_{-+} = 0, Δ_{--} ≈ 0.04 Δ_{++}
    Delta_even = [1.80 * I2   Z2; Z2   0.072 * I2]
    # Odd-parity (octupole / chiral) pairing: Δ_{++} = Δ_{--} = 0
    Delta_odd  = [Z2   0.95 * (sig1 + 0.4im * sig3);
                  0.95 * (sig1 - 0.4im * sig3)   Z2]
    @assert norm(beta4 * Delta_even * beta4 - Delta_even) == 0.0
    @assert norm(beta4 * Delta_odd  * beta4 + Delta_odd)  == 0.0

    H_rhb_even = [hD_p Delta_even; Delta_even' hD_h]
    H_rhb_odd  = [hD_p Delta_odd;  Delta_odd'  hD_h]
    H_rhb      = [hD_p (Delta_even + Delta_odd); (Delta_even + Delta_odd)' hD_h]

    herm_err = norm(H_rhb - H_rhb')
    c_parity_err = abs(real(tr(p_pp * H_rhb)) / 2 - (Mstar + V_val - lam)) +
                   abs(real(tr(p_pm * H_rhb)) / 2 - (-Mstar - (V_val - lam)))
    tr_hd_vec   = real(tr(hD_p)) / 4.0
    tr_hd_scal  = real(tr(beta4 * hD_p)) / 4.0
    vec_err     = abs(tr_hd_vec - (V_val - lam))
    scal_err    = abs(tr_hd_scal - Mstar)
    nambu_tr_0  = abs(tr(H_rhb))
    sel_even_err = norm(p_pp * H_rhb_even * p_mm) + norm(p_mp * H_rhb_even * p_pm)
    sel_odd_err  = norm(p_pp * H_rhb_odd  * p_pm) + norm(p_mp * H_rhb_odd  * p_mm)

    # 16x16 Doubled-Real Krein Embedding Φ(H) = [Re H, -Im H; Im H, Re H]
    Phi(M) = [real.(M) -imag.(M); imag.(M) real.(M)]
    I8R = Matrix{Float64}(I, 8, 8); Z8R = zeros(Float64, 8, 8)
    J16 = [Z8R -I8R; I8R Z8R]
    eta8R = real.(tauZ8)
    eta16 = [eta8R Z8R; Z8R eta8R]
    eta_conj16 = [I8R Z8R; Z8R -I8R]
    K16 = J16 * eta16 * eta_conj16
    PhiH = Phi(H_rhb)

    j_sq_err  = norm(J16^2 + Matrix{Float64}(I, 16, 16))
    j_com_err = norm(J16 * PhiH - PhiH * J16)
    e_sq_err  = norm(eta16^2 - Matrix{Float64}(I, 16, 16))
    k_sq_err  = norm(K16^2 - Matrix{Float64}(I, 16, 16))

    # Trace identities on doubled-real RHB state with pairing and chiral cross-parity terms
    beta16 = [real.(beta8) Z8R; Z8R real.(beta8)]
    Phi_hd_p = [real.(hD_p) -imag.(hD_p); imag.(hD_p) real.(hD_p)]
    beta4R = real.(beta4); Z4R = zeros(Float64, 4, 4)
    beta8R = [beta4R Z4R; Z4R beta4R]
    dr_vec_err  = abs(tr(Phi_hd_p) - 2.0 * real(tr(hD_p)))
    dr_scal_err = abs(tr(beta8R * Phi_hd_p) - 2.0 * real(tr(beta4 * hD_p)))

    @printf("  Peirce4 (++, -+, +-, --) ortho/complete err = %.3e | RHB herm err = %.3e\n",
            peirce_err, herm_err)
    @printf("  C-parity (S^c=+S, V^c=-V) err = %.3e | π=+1 even Δ_+- err = %.3e | π=-1 odd Δ_++ err = %.3e\n",
            c_parity_err, sel_even_err, sel_odd_err)
    @printf("  Zorn Dirac Traces: Tr(hD)/4 = %.2f (V-λ=%.2f, err=%.2e) | Tr(β hD)/4 = %.2f (M^*=%.2f, err=%.2e) | Tr(H_RHB) = %.2e\n",
            tr_hd_vec, V_val - lam, vec_err, tr_hd_scal, Mstar, scal_err, nambu_tr_0)
    @printf("  16x16 Doubled-Real (J, η, K): ||J²+I||=%.2e | ||[J,Φ(H)]||=%.2e | ||η²-I||=%.2e | ||K²-I||=%.2e | DR-trace err=%.2e\n",
            j_sq_err, j_com_err, e_sq_err, k_sq_err, max(dr_vec_err, dr_scal_err))

    @assert peirce_err == 0.0 && herm_err < 1e-13
    @assert c_parity_err < 1e-12 && vec_err < 1e-12 && scal_err < 1e-12 && nambu_tr_0 < 1e-12
    @assert sel_even_err == 0.0 && sel_odd_err == 0.0
    @assert j_sq_err == 0.0 && j_com_err < 1e-12 && e_sq_err == 0.0 && k_sq_err == 0.0
    @assert max(dr_vec_err, dr_scal_err) < 1e-12
end

function main()
    t0 = time()
    println("============================================================================")
    println("Relativistic Equivariant Dirac-Walecka Chiral FMD Verification Suite")
    println("============================================================================")
    test_circular_lightcone_and_intertwiner()
    test_walecka_nuclear_matter()
    test_radial_dirac_spin_orbit()
    test_sl2c_forward_tube_fmd()
    test_rhb_8x8_peirce_doubled_real_krein()
    println("\nTotal runtime: ", @sprintf("%.2f s", time() - t0))
    println("ALL_DIRAC_WALECKA_CHIRAL_FMD_TESTS_PASSED")
end

main()
