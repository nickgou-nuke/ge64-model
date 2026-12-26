#!/usr/bin/env julia
"""
Numerical Verification Suite (M2 / R2) for:
  1. InfoGeometry/OperatorAlgebra/DuallyFlatBKMCurvatureUhlmann.lean
     - Part 1: Dually flat midpoint curvature R^0 = -[K_X, K_Y] & Codazzi symmetry
     - Part 2: Tomita-Takesaki modular automorphism action Delta(X) = rho X rho^-1
     - Part 3: Uhlmann purification gauge invariance (Wu)(Wu)^dag = WW^dag,
               non-abelian curvature gauge covariance, and algebraic Bianchi identity
  2. InfoGeometry/OperatorAlgebra/IwasawaWeylConePeirce.lean
     - Part 1: Exact quadratic unipotent Iwasawa group law (n_+^3 = 0,
               expNPlus = 1 + n_+ + 1/2 n_+^2, horizon-free inverse, 2-step BCH)
     - Part 2: Global KAN left-K-invariance, self-adjointness, and exact
               operator- & trace-level Weyl gauge invariance of the affine metric

Tested on live 60x60 40Ca-core 64Ge operators:
  - /home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt (0f7/2 + fp + 0g9/2, N = 60)
  - /home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls (converged 60x60 HFB density)
  - Live parity-odd octupole E3 matrix built via HO radial + _cg_racah
"""

using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "snt_mscheme.jl"))

const TOL = 1e-14

sym(A::AbstractMatrix) = 0.5 .* (A .+ A')
comm(A::AbstractMatrix, B::AbstractMatrix) = A * B - B * A
midConn(A::AbstractMatrix, B::AbstractMatrix) = 0.5 .* (A .+ B)
diffConn(A::AbstractMatrix, B::AbstractMatrix) = 0.5 .* (A .- B)

modAction(rho::AbstractMatrix, rho_inv::AbstractMatrix, Z::AbstractMatrix) = rho * Z * rho_inv
purifyProj(W::AbstractMatrix) = W * W'

function log_line(io::IO, s::AbstractString)
    println(s)
    println(io, s)
end

function check_residual(io::IO, max_res_ref::Base.RefValue{Float64}, label::String, val::Real, tol::Real=TOL)
    v = Float64(val)
    if !(isfinite(v) && v < tol)
        msg = @sprintf("FAILED [%s]: residual = %.6e >= tol = %.2e", label, v, tol)
        println(io, msg)
        flush(io)
        error(msg)
    end
    max_res_ref[] = max(max_res_ref[], v)
    return v
end

function half_int_gamma(two_k_plus_1::Int)::Float64
    @assert two_k_plus_1 >= 1 && isodd(two_k_plus_1)
    k = (two_k_plus_1 - 1) ÷ 2
    val = sqrt(pi)
    for i in 1:k
        val *= (i - 0.5)
    end
    return val
end

function laguerre_coeffs_halfint(n::Int, l::Int)::Vector{Float64}
    coeffs = zeros(Float64, n + 1)
    g_nl = half_int_gamma(2 * n + 2 * l + 3)
    for p in 0:n
        g_pl = half_int_gamma(2 * p + 2 * l + 3)
        binom_nl = g_nl / (factorial(n - p) * g_pl)
        coeffs[p + 1] = ((-1.0)^p) * binom_nl / factorial(p)
    end
    return coeffs
end

"""
    ho_r3_radial(na, la, nb, lb)

Exact dimensionless harmonic-oscillator radial integral <n_a l_a | (r/b)^3 | n_b l_b>
for parity-odd transitions (l_a + l_b odd).
"""
function ho_r3_radial(na::Int, la::Int, nb::Int, lb::Int)::Float64
    iseven(la + lb) && return 0.0
    ca = laguerre_coeffs_halfint(na, la)
    cb = laguerre_coeffs_halfint(nb, lb)
    norm_a = sqrt(factorial(na) / half_int_gamma(2 * na + 2 * la + 3))
    norm_b = sqrt(factorial(nb) / half_int_gamma(2 * nb + 2 * lb + 3))
    # Integral of x^{(la + lb + 3)/2 + p + q + 1/2} e^{-x} dx
    half_pow = (la + lb + 3) ÷ 2
    acc = 0.0
    for p in 0:na, q in 0:nb
        acc += ca[p + 1] * cb[q + 1] * half_int_gamma(2 * (half_pow + p + q) + 3)
    end
    return norm_a * norm_b * acc
end

"""
    build_octupole_e3_operator(data; e_p=1.5, e_n=0.5, mu=3)

Builds a live real-symmetric N x N parity-odd octupole (L=3) single-particle operator
using exact HO radial <r^3/b^3> integrals and _cg_racah angular couplings in the
|l m_l, 1/2 m_s> -> |j m> basis, symmetrized over +mu and -mu.
"""
function build_octupole_e3_operator(data; e_p::Float64=1.5, e_n::Float64=0.5, mu::Int=3)::Matrix{Float64}
    N = length(data.morbs)
    Q = zeros(Float64, N, N)
    mu2 = 2 * mu
    for p in 1:N, q in 1:N
        mp = data.morbs[p]
        mq = data.morbs[q]
        mp.tz == mq.tz || continue
        oa = data.orbits[mp.orbit]
        ob = data.orbits[mq.orbit]
        iseven(oa.l + ob.l) && continue
        (abs(oa.l - ob.l) <= 3 <= oa.l + ob.l) || continue
        (abs(oa.j2 - ob.j2) <= 6 <= oa.j2 + ob.j2) || continue
        mp.m2 - mq.m2 == mu2 || continue

        R_rad = ho_r3_radial(oa.n, oa.l, ob.n, ob.l)
        abs(R_rad) < 1e-14 && continue

        la2 = 2 * oa.l
        lb2 = 2 * ob.l
        cg_l0 = _cg_racah(lb2, 0, 6, 0, la2, 0)
        abs(cg_l0) < 1e-14 && continue

        ang = 0.0
        for ms2 in (-1, 1)
            mla2 = mp.m2 - ms2
            mlb2 = mq.m2 - ms2
            abs(mla2) > la2 && continue
            abs(mlb2) > lb2 && continue
            c_a = _cg_racah(la2, mla2, 1, ms2, oa.j2, mp.m2)
            c_b = _cg_racah(lb2, mlb2, 1, ms2, ob.j2, mq.m2)
            c_y = _cg_racah(lb2, mlb2, 6, mu2, la2, mla2)
            ang += c_a * c_b * c_y
        end
        pref = sqrt(7.0 * Float64(lb2 + 1) / (4.0 * pi * Float64(la2 + 1)))
        eff_q = mp.tz < 0 ? e_p : e_n
        Q[p, q] = eff_q * R_rad * pref * cg_l0 * ang
    end
    return sym(Q .+ Q')
end

struct ShellPeirce
    P1::Matrix{Float64}
    P2::Matrix{Float64}
    P3::Matrix{Float64}
end

gradePos1(T::ShellPeirce, M::AbstractMatrix) = T.P2 * M * T.P1 .+ T.P3 * M * T.P2
gradePos2(T::ShellPeirce, M::AbstractMatrix) = T.P3 * M * T.P1
nPlus(T::ShellPeirce, M::AbstractMatrix) = gradePos1(T, M) .+ gradePos2(T, M)

function expNPlus(T::ShellPeirce, M::AbstractMatrix)
    N = size(M, 1)
    I_N = Matrix{Float64}(I, N, N)
    x = nPlus(T, M)
    return I_N .+ x .+ 0.5 .* (x * x)
end

function run_verification()
    out_path = "/home/goutev/ge64-model/runs/64Ge/dually_flat_iwasawa_peirce_test.txt"
    mkpath(dirname(out_path))
    max_res = Ref(0.0)

    open(out_path, "w") do io
        log_line(io, "================================================================================")
        log_line(io, "  64Ge (40Ca-core, N=60) Lean-to-Julia Operator Algebra Verification (M2 / R2)")
        log_line(io, "  Mirrors: DuallyFlatBKMCurvatureUhlmann.lean & IwasawaWeylConePeirce.lean")
        log_line(io, "================================================================================")

        # ----------------------------------------------------------------------
        # 0. Load live 60x60 40Ca-core 64Ge operators
        # ----------------------------------------------------------------------
        snt_path = "/home/goutev/ge64-model/Ge64_Ca40core_chiEFT.snt"
        rho_path = "/home/goutev/ge64-model/runs/64Ge/hfb_ca40_rho.jls"

        data = load_snt_mscheme(snt_path; A_target=64)
        N = length(data.morbs)
        @assert N == 60 "Expected N = 60 m-orbitals for 40Ca-core 64Ge, got $N"
        I_N = Matrix{Float64}(I, N, N)

        rho_hfb = Matrix{Float64}(deserialize(rho_path))
        @assert size(rho_hfb) == (N, N)
        rho_hfb = sym(rho_hfb)

        V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
        Gamma = sym(reshape(V_hf_mat * vec(rho_hfb'), N, N))
        H0 = sym(Diagonal(data.spe) .+ Gamma)

        # Exact shared eigendecomposition for rho = exp(-0.08 H0)
        beta = 0.08
        F_H = eigen(Symmetric(H0))
        V_H = F_H.vectors
        lam_H = F_H.values
        rho = sym(V_H * Diagonal(exp.(-beta .* lam_H)) * V_H')
        rho_inv = sym(inv(Symmetric(rho)))

        rho_pade = sym(exp(-beta .* Symmetric(H0)))
        err_rho_pade = check_residual(io, max_res, "rho_eig_vs_exp",
                                      norm(rho - rho_pade) / norm(rho))
        err_rho_inv_r = check_residual(io, max_res, "rho_mul_rho_inv",
                                       norm(rho * rho_inv - I_N) / norm(I_N))
        err_rho_inv_l = check_residual(io, max_res, "rho_inv_mul_rho",
                                       norm(rho_inv * rho - I_N) / norm(I_N))

        eigs_rho = eigvals(Symmetric(rho))
        lam_min = minimum(eigs_rho)
        lam_max = maximum(eigs_rho)
        tr_rho = tr(rho)
        @assert lam_min > 0.0 "rho must be strictly positive definite"
        @assert abs(tr_rho - 1.0) > 1.0 "rho must be uncentered (Tr(rho) != 1)"

        X = Matrix{Float64}(Diagonal(data.spe))
        Y = Matrix{Float64}(Gamma)

        comm_X_rho = norm(comm(X, rho))
        comm_Y_rho = norm(comm(Y, rho))
        comm_H0_Y  = norm(comm(H0, Y))
        comm_H0_X  = norm(comm(H0, X))
        @assert comm_X_rho > 1.0 "Expected ||[X, rho]||_F > 1.0, got $comm_X_rho"
        @assert comm_Y_rho > 1.0 "Expected ||[Y, rho]||_F > 1.0, got $comm_Y_rho"
        @assert comm_H0_Y  > 1.0 "Expected ||[H0, Y]||_F > 1.0, got $comm_H0_Y"

        # Shell Peirce partition (0f7/2, fp, 0g9/2)
        P1 = zeros(Float64, N, N)
        P2 = zeros(Float64, N, N)
        P3 = zeros(Float64, N, N)
        for m in data.morbs
            i = m.idx
            orb = data.orbits[m.orbit]
            if orb.l == 3 && orb.j2 == 7
                P1[i, i] = 1.0
            elseif orb.l == 4 && orb.j2 == 9
                P3[i, i] = 1.0
            else
                P2[i, i] = 1.0
            end
        end
        @assert abs(tr(P1) - 16.0) < TOL && abs(tr(P2) - 24.0) < TOL && abs(tr(P3) - 20.0) < TOL
        T = ShellPeirce(P1, P2, P3)
        peirce_idem_err = check_residual(io, max_res, "peirce_idem",
            max(norm(P1 * P1 - P1), norm(P2 * P2 - P2), norm(P3 * P3 - P3)))
        peirce_orth_err = check_residual(io, max_res, "peirce_orth",
            max(norm(P1 * P2), norm(P2 * P1), norm(P1 * P3), norm(P3 * P1), norm(P2 * P3), norm(P3 * P2)))
        peirce_comp_err = check_residual(io, max_res, "peirce_comp",
            norm(P1 + P2 + P3 - I_N) / norm(I_N))

        # Live parity-odd octupole E3 operators via HO radial + _cg_racah
        Q3_mu3 = build_octupole_e3_operator(data; e_p=1.5, e_n=0.5, mu=3)
        Q3_mu1 = build_octupole_e3_operator(data; e_p=0.6, e_n=1.4, mu=1)
        @assert norm(P3 * Q3_mu3 * P2) > 0.1 && norm(P3 * Q3_mu3 * P1) > 0.1
        @assert norm(P3 * Q3_mu1 * P2) > 0.1 && norm(P3 * Q3_mu1 * P1) > 0.1

        log_line(io, @sprintf("\n[0. Live 60x60 40Ca-core 64Ge Operator Diagnostics]"))
        log_line(io, @sprintf("  SNT J-scheme round-trip max_j_err : %.3e", data.max_j_err))
        log_line(io, @sprintf("  rho = exp(-0.08 H0) (shared eig)  : tr=%.6f, min_eig=%.6e, cond=%.4f",
                              tr_rho, lam_min, lam_max / lam_min))
        log_line(io, @sprintf("  ||rho - exp(-0.08 H0)||_F / ||rho|| : %.3e (inv errs: %.3e, %.3e)",
                              err_rho_pade, err_rho_inv_r, err_rho_inv_l))
        log_line(io, @sprintf("  Non-commutativity norms           : ||[X, rho]||_F = %.4f, ||[Y, rho]||_F = %.4f",
                              comm_X_rho, comm_Y_rho))
        log_line(io, @sprintf("                                      ||[H0, X]||_F  = %.4f, ||[H0, Y]||_F  = %.4f",
                              comm_H0_X, comm_H0_Y))
        log_line(io, @sprintf("  Shell Peirce Tr=(16, 24, 20)      : idem=%.2e, orth=%.2e, comp=%.2e",
                              peirce_idem_err, peirce_orth_err, peirce_comp_err))
        log_line(io, @sprintf("  Live E3 norms (fp<->g9/2, f7/2<->g9/2) : mu=3 (%.4f, %.4f), mu=1 (%.4f, %.4f)",
                              norm(P3 * Q3_mu3 * P2), norm(P3 * Q3_mu3 * P1),
                              norm(P3 * Q3_mu1 * P2), norm(P3 * Q3_mu1 * P1)))

        # ----------------------------------------------------------------------
        # 1. Dually Flat Curvature & Codazzi Symmetry (R^0 = -[K_X, K_Y])
        # ----------------------------------------------------------------------
        log_line(io, "\n[1. DuallyFlatCurvature: R^0 = -[K_X, K_Y] & Codazzi Identities]")

        # General commutator-splitting identities on non-commuting (H0, Y, X, rho_hfb)
        aX_g, aY_g, bX_g, bY_g = H0, Y, X, rho_hfb
        scale_g = norm(aX_g) * norm(aY_g) + norm(bX_g) * norm(bY_g)

        lhs_mid_g = 0.5 .* (comm(aX_g, aY_g) .+ comm(bX_g, bY_g))
        rhs_mid_g = comm(midConn(aX_g, bX_g), midConn(aY_g, bY_g)) .+
                    comm(diffConn(aX_g, bX_g), diffConn(aY_g, bY_g))
        err_mid_id = check_residual(io, max_res, "duallyFlat_midpoint_identity",
                                    norm(lhs_mid_g - rhs_mid_g) / scale_g)

        lhs_cod_g = 0.5 .* (comm(aX_g, aY_g) .- comm(bX_g, bY_g))
        rhs_cod_g = comm(midConn(aX_g, bX_g), diffConn(aY_g, bY_g)) .+
                    comm(diffConn(aX_g, bX_g), midConn(aY_g, bY_g))
        err_cod_id = check_residual(io, max_res, "duallyFlat_codazzi_identity",
                                    norm(lhs_cod_g - rhs_cod_g) / scale_g)

        # Flat primal pair in exact H0 eigenbasis + flat dual pair in X eigenbasis
        aX_f = H0 ./ norm(H0)
        aY_raw = sym(V_H * Diagonal(cos.(0.25 .* lam_H)) * V_H')
        aY_f = aY_raw ./ norm(aY_raw)

        bX_f = X ./ norm(X)
        bY_raw = Matrix{Float64}(Diagonal(sin.(0.25 .* data.spe)))
        bY_f = bY_raw ./ norm(bY_raw)

        err_flat_a = check_residual(io, max_res, "flat_primal_comm_zero",
                                    norm(comm(aX_f, aY_f)))
        err_flat_b = check_residual(io, max_res, "flat_dual_comm_zero",
                                    norm(comm(bX_f, bY_f)))

        M_X = midConn(aX_f, bX_f)
        M_Y = midConn(aY_f, bY_f)
        K_X = diffConn(aX_f, bX_f)
        K_Y = diffConn(aY_f, bY_f)

        R0 = comm(M_X, M_Y)
        neg_KK = -comm(K_X, K_Y)
        norm_KK = norm(comm(K_X, K_Y))
        @assert norm_KK > 0.01 "Expected nontrivial ||[K_X, K_Y]||_F > 0.01, got $norm_KK"

        err_R0_raw = check_residual(io, max_res, "duallyFlat_midpoint_curvature_raw",
                                    norm(R0 - neg_KK))
        err_R0_rel = check_residual(io, max_res, "duallyFlat_midpoint_curvature_rel",
                                    norm(R0 - neg_KK) / norm_KK)

        cod_sym = comm(M_X, K_Y) .+ comm(K_X, M_Y)
        cod_denom = norm(M_X) * norm(K_Y) + norm(K_X) * norm(M_Y)
        err_cod_sym_raw = check_residual(io, max_res, "duallyFlat_codazzi_symmetry_raw",
                                         norm(cod_sym))
        err_cod_sym_rel = check_residual(io, max_res, "duallyFlat_codazzi_symmetry_rel",
                                         norm(cod_sym) / cod_denom)

        log_line(io, @sprintf("  duallyFlat_midpoint_identity rel  : %.3e", err_mid_id))
        log_line(io, @sprintf("  duallyFlat_codazzi_identity rel   : %.3e", err_cod_id))
        log_line(io, @sprintf("  flatness ||[aX,aY]||_F, ||[bX,bY]||_F : %.3e, %.3e", err_flat_a, err_flat_b))
        log_line(io, @sprintf("  nontrivial ||[K_X, K_Y]||_F       : %.6f (> 0.01)", norm_KK))
        log_line(io, @sprintf("  R^0 = -[K_X, K_Y] (raw / rel)     : %.3e / %.3e", err_R0_raw, err_R0_rel))
        log_line(io, @sprintf("  Codazzi symmetry  (raw / rel)     : %.3e / %.3e", err_cod_sym_raw, err_cod_sym_rel))

        # ----------------------------------------------------------------------
        # 2. Tomita-Takesaki Modular Automorphism Action Delta(X) = rho X rho^-1
        # ----------------------------------------------------------------------
        log_line(io, "\n[2. ModularAction: Delta(Z) = rho * Z * rho^-1]")

        err_mod_one = check_residual(io, max_res, "modAction_one",
            norm(modAction(rho, rho_inv, I_N) - I_N) / norm(I_N))
        dXY = modAction(rho, rho_inv, X * Y)
        err_mod_mul = check_residual(io, max_res, "modAction_mul",
            norm(dXY - modAction(rho, rho_inv, X) * modAction(rho, rho_inv, Y)) / norm(dXY))
        err_mod_inv = check_residual(io, max_res, "modAction_inv",
            norm(modAction(rho_inv, rho, modAction(rho, rho_inv, X)) - X) / norm(X))
        err_mod_sub = check_residual(io, max_res, "modAction_sub_one_mul",
            norm((modAction(rho, rho_inv, X) - X) * rho - (rho * X - X * rho)) / (norm(rho) * norm(X)))
        err_mod_tr_X = check_residual(io, max_res, "trace_modAction_X",
            abs(tr(modAction(rho, rho_inv, X)) - tr(X)) / max(abs(tr(X)), 1.0))
        err_mod_tr_Y = check_residual(io, max_res, "trace_modAction_Y",
            abs(tr(modAction(rho, rho_inv, Y)) - tr(Y)) / max(abs(tr(Y)), 1.0))

        err_mod_fixed_H0 = check_residual(io, max_res, "modAction_fixed_H0",
            norm(modAction(rho, rho_inv, H0) - H0) / norm(H0))
        diff_mod_X = norm(modAction(rho, rho_inv, X) - X)
        @assert diff_mod_X > 1.0 "Expected ||Delta(X) - X||_F > 1.0, got $diff_mod_X"

        log_line(io, @sprintf("  modAction_one rel                 : %.3e", err_mod_one))
        log_line(io, @sprintf("  modAction_mul rel                 : %.3e", err_mod_mul))
        log_line(io, @sprintf("  modAction_inv rel                 : %.3e", err_mod_inv))
        log_line(io, @sprintf("  modAction_sub_one_mul rel         : %.3e", err_mod_sub))
        log_line(io, @sprintf("  trace_modAction (X / Y) rel       : %.3e / %.3e", err_mod_tr_X, err_mod_tr_Y))
        log_line(io, @sprintf("  fixed iff comm: ||Delta(H0)-H0||/||H0|| = %.3e, ||Delta(X)-X||_F = %.4f (> 1)",
                              err_mod_fixed_H0, diff_mod_X))

        # ----------------------------------------------------------------------
        # 3. Uhlmann Purification Gauge Invariance & Frame-Dragging Curvature
        # ----------------------------------------------------------------------
        log_line(io, "\n[3. UhlmannFrameDragging: (Wu)(Wu)^dag = WW^dag, Curvature, Bianchi]")

        comm_raw = comm(H0, X)
        G_anti = 0.5 .* (comm_raw .- comm_raw')
        U_rot = exp((0.25 / norm(G_anti)) .* G_anti)
        W = Matrix{Float64}(cholesky(Symmetric(rho)).U)' * U_rot

        # Nontrivial unitary u = exp(i * 0.37 * H0)
        u = exp(1im * 0.37 .* H0)
        err_u_unitary = check_residual(io, max_res, "uhlmann_u_unitary",
            norm(u * u' - I_N) / norm(I_N))
        dist_u_I = norm(u - I_N)
        @assert dist_u_I > 1.0 "Expected nontrivial unitary ||u - I||_F > 1.0, got $dist_u_I"

        WWdag = purifyProj(W)
        WuWudag = purifyProj(ComplexF64.(W) * u)
        err_uhlmann_gauge = check_residual(io, max_res, "purifyProj_gauge_invariant",
            norm(WuWudag - WWdag) / norm(WWdag))
        err_uhlmann_rho = check_residual(io, max_res, "purifyProj_equals_rho",
            norm(WWdag - rho) / norm(rho))
        err_uhlmann_sa = check_residual(io, max_res, "purifyProj_selfAdjoint",
            norm(WuWudag' - WuWudag) / norm(WuWudag))

        # Invertible gauge transformation g = exp(0.25 * [H0, X] / ||[H0, X]||_F)
        gen_g = 0.25 .* comm_raw ./ norm(comm_raw)
        g = exp(gen_g)
        g_inv = exp(-gen_g)
        err_g_inv = check_residual(io, max_res, "gauge_g_inv",
            norm(g * g_inv - I_N) / norm(I_N))

        DX, DY, DZ = H0, Y, rho_hfb
        curv_lhs = comm(g * DX * g_inv, g * DY * g_inv)
        curv_rhs = g * comm(DX, DY) * g_inv
        err_curv_cov = check_residual(io, max_res, "curv_gauge_covariant",
            norm(curv_lhs - curv_rhs) / norm(curv_rhs))

        bianchi_res = comm(DX, comm(DY, DZ)) .+ comm(DY, comm(DZ, DX)) .+ comm(DZ, comm(DX, DY))
        bianchi_scale = norm(DX) * norm(DY) * norm(DZ)
        err_bianchi = check_residual(io, max_res, "bianchi_jacobi",
            norm(bianchi_res) / bianchi_scale)

        log_line(io, @sprintf("  unitary u: ||uu'-I||/||I|| = %.3e, ||u-I||_F = %.4f (> 1)",
                              err_u_unitary, dist_u_I))
        log_line(io, @sprintf("  purifyProj_gauge_invariant rel    : %.3e (vs rho: %.3e)",
                              err_uhlmann_gauge, err_uhlmann_rho))
        log_line(io, @sprintf("  purifyProj_selfAdjoint rel        : %.3e", err_uhlmann_sa))
        log_line(io, @sprintf("  curv_gauge_covariant rel          : %.3e (g*g_inv err: %.3e)",
                              err_curv_cov, err_g_inv))
        log_line(io, @sprintf("  bianchi_jacobi normalized         : %.3e", err_bianchi))

        # ----------------------------------------------------------------------
        # 4. Weyl-Invariant Affine Metric & Global KAN Cone
        # ----------------------------------------------------------------------
        log_line(io, "\n[4. IwasawaConeAndWeylGauge: Operator/Trace Weyl Metric & KAN Invariance]")

        C_chol = Matrix{Float64}(cholesky(Symmetric(rho)).U)
        A_fac = Diagonal(diag(C_chol))
        N_tri = A_fac \ C_chol
        K_orth = U_rot

        cone_an = N_tri' * (A_fac' * A_fac) * N_tri
        cone_kan = (K_orth * A_fac * N_tri)' * (K_orth * A_fac * N_tri)
        cone_k_u_an = (u * A_fac * N_tri)' * (u * A_fac * N_tri)
        err_kan_orth = check_residual(io, max_res, "iwasawa_cone_K_invariant_real",
            norm(cone_kan - cone_an) / norm(cone_an))
        err_kan_unit = check_residual(io, max_res, "iwasawa_cone_K_invariant_unitary",
            norm(cone_k_u_an - cone_an) / norm(cone_an))
        err_kan_sa = check_residual(io, max_res, "iwasawa_cone_selfAdjoint",
            norm(cone_an' - cone_an) / norm(cone_an))
        err_kan_rho = check_residual(io, max_res, "iwasawa_cone_reconstructs_rho",
            norm(cone_kan - rho) / norm(rho))

        log_line(io, @sprintf("  KAN left-K-invariance (real / U)  : %.3e / %.3e", err_kan_orth, err_kan_unit))
        log_line(io, @sprintf("  KAN self-adjoint / vs rho         : %.3e / %.3e", err_kan_sa, err_kan_rho))

        g_op_0 = (rho_inv * X) * (rho_inv * Y)
        g_tr_0 = tr(g_op_0)
        for lam in [0.35, 1.75, 4.2, -1.7]
            rho_lam = lam .* rho
            rho_inv_lam = (1.0 / lam) .* rho_inv
            err_w_l = check_residual(io, max_res, @sprintf("weyl_scale_inv_left_%.2f", lam),
                norm(rho_inv_lam * rho_lam - I_N) / norm(I_N))
            err_w_r = check_residual(io, max_res, @sprintf("weyl_scale_inv_right_%.2f", lam),
                norm(rho_lam * rho_inv_lam - I_N) / norm(I_N))

            g_op_lam = (rho_inv_lam * (lam .* X)) * (rho_inv_lam * (lam .* Y))
            err_w_op = check_residual(io, max_res, @sprintf("affine_metric_weyl_op_%.2f", lam),
                norm(g_op_lam - g_op_0) / norm(g_op_0))
            err_w_tr = check_residual(io, max_res, @sprintf("affine_metric_weyl_tr_%.2f", lam),
                abs(tr(g_op_lam) - g_tr_0) / max(abs(g_tr_0), 1.0))

            log_line(io, @sprintf("  lam = %+5.2f : inv=(%.2e, %.2e) | op rel=%.3e | tr rel=%.3e",
                                  lam, err_w_l, err_w_r, err_w_op, err_w_tr))
        end

        # ----------------------------------------------------------------------
        # 5. Exact Quadratic Unipotent Iwasawa Group Law + 2-Step BCH
        # ----------------------------------------------------------------------
        log_line(io, "\n[5. UnipotentIwasawa: n_+^3 = 0, expNPlus, Inverse, 2-Step BCH]")

        M1 = 0.02 .* H0 .+ 0.50 .* Q3_mu3
        M2 = 0.02 .* Y .+ 0.50 .* rho_hfb .+ 0.40 .* Q3_mu1

        n1 = nPlus(T, M1)
        n2 = nPlus(T, M2)
        comm_n12 = comm(n1, n2)
        norm_comm_n12 = norm(comm_n12)
        @assert norm_comm_n12 > 1e-2 "Expected nontrivial ||[nPlus(M1), nPlus(M2)]||_F > 1e-2, got $norm_comm_n12"

        err_cube1 = check_residual(io, max_res, "nPlus_M1_cube_zero", norm(n1 * n1 * n1))
        err_cube2 = check_residual(io, max_res, "nPlus_M2_cube_zero", norm(n2 * n2 * n2))
        err_mul_in_nplus = check_residual(io, max_res, "nPlus_mul_in_nPlus",
            norm(nPlus(T, n1 * n2) - n1 * n2) / max(norm(n1 * n2), 1.0))

        E1 = expNPlus(T, M1)
        E1_neg = expNPlus(T, -M1)
        E1_mat = exp(n1)
        err_exp_raw = check_residual(io, max_res, "expNPlus_eq_matrix_exp_raw",
            norm(E1 - E1_mat))
        err_exp_rel = check_residual(io, max_res, "expNPlus_eq_matrix_exp_rel",
            norm(E1 - E1_mat) / norm(E1))
        err_inv_r = check_residual(io, max_res, "expNPlus_mul_expNPlus_neg",
            norm(E1 * E1_neg - I_N) / norm(I_N))
        err_inv_l = check_residual(io, max_res, "expNPlus_neg_mul_expNPlus",
            norm(E1_neg * E1 - I_N) / norm(I_N))

        E2 = expNPlus(T, M2)
        bch_lhs = E1 * E2
        bch_rhs = expNPlus(T, M1 .+ M2 .+ 0.5 .* comm_n12)
        err_bch_raw = check_residual(io, max_res, "expNPlus_bch_raw",
            norm(bch_lhs - bch_rhs))
        err_bch_rel = check_residual(io, max_res, "expNPlus_bch_rel",
            norm(bch_lhs - bch_rhs) / norm(bch_lhs))

        log_line(io, @sprintf("  ||nPlus(M1)||_F = %.4f (g1=%.4f, g2=%.4f)",
                              norm(n1), norm(gradePos1(T, M1)), norm(gradePos2(T, M1))))
        log_line(io, @sprintf("  ||nPlus(M2)||_F = %.4f (g1=%.4f, g2=%.4f)",
                              norm(n2), norm(gradePos1(T, M2)), norm(gradePos2(T, M2))))
        log_line(io, @sprintf("  ||[nPlus(M1), nPlus(M2)]||_F      : %.6f (> 0.01)", norm_comm_n12))
        log_line(io, @sprintf("  ||nPlus(M1)^3||_F, ||nPlus(M2)^3||_F : %.3e, %.3e", err_cube1, err_cube2))
        log_line(io, @sprintf("  nPlus_mul_in_nPlus rel            : %.3e", err_mul_in_nplus))
        log_line(io, @sprintf("  expNPlus(M1) == exp(nPlus(M1))    : raw=%.3e / rel=%.3e", err_exp_raw, err_exp_rel))
        log_line(io, @sprintf("  expNPlus inverse (R / L)          : %.3e / %.3e", err_inv_r, err_inv_l))
        log_line(io, @sprintf("  expNPlus_bch (raw / rel)          : %.3e / %.3e", err_bch_raw, err_bch_rel))

        log_line(io, "\n================================================================================")
        log_line(io, @sprintf("  ALL 5 GROUPS PASSED | max normalized/relative residual = %.3e (< %.1e)", max_res[], TOL))
        log_line(io, "================================================================================")
    end
end

run_verification()
