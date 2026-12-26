#!/usr/bin/env julia
#=
Cranked Triaxial Grassmannian HF for ⁶⁴Ge & Odd-Odd ⁶⁶As (pi g9/2 x nu g9/2)_{I=9, T=0}
=========================================================================================
Companion to the AGATA+EUCLIDES+NEDA+PLUNGER ⁶⁴Ge proposal (Tonev et al., Sec. 1 [16,17]):
Tests rotation-axis flip in odd-odd ⁶⁶As (Z_val=5, N_val=5 outside ⁵⁶Ni in fp+0g9/2)
by comparing 3D cranked H' = H - omega*J_x (omega = 0.0..0.8 MeV) between:
  1. Triaxial ⁶⁴Ge core (4p + 4n)
  2. Aligned-pair blocked ⁶⁶As = ⁶⁴Ge_core (+) |pi 0g9/2, jx=+9/2> (+) |nu 0g9/2, jx=+9/2>
measuring (Q_tot, beta2, gamma_Lund), <J_x>, cranked B(E2) proportional to |Q_zz - Q_yy|^2,
projector idempotency ||R^2 - R||, and GB10 Ozaki-II CRT commutator fidelity.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "full_quadrupole_tensor.jl"))

const AS66_REPORT_PATH = joinpath(@__DIR__, "runs", "as66_odd_odd_cranked_axis_flip_report.txt")

function real_slater_fock(spe::Vector{Float64}, V_hf_mat::Matrix{Float64}, rho::Matrix{Float64})
    N = length(spe)
    Gamma = reshape(V_hf_mat * vec(rho'), N, N)
    F = diagm(spe) .+ 0.5 .* (Gamma .+ Gamma')
    return 0.5 .* (F .+ F')
end

function real_slater_energy(spe::Vector{Float64}, V_hf_mat::Matrix{Float64}, rho::Matrix{Float64})
    N = length(spe)
    Gamma = reshape(V_hf_mat * vec(rho'), N, N)
    return dot(spe, diag(rho)) + 0.5 * dot(vec(rho'), vec(Gamma))
end

"""
Compute Cartesian quadrupole eigenvalues and Lund cranking angle gamma_Lund (deg)
around cranking axis x (axis 1): Q_y <= Q_z in the y-z plane, with
gamma_Lund = atan((Q_y - Q_z_sign?), ...) using exact Bohr-Lund mapping:
  Q_z = Q0 cos(gamma), Q_x = Q0 cos(gamma + 2pi/3), Q_y = Q0 cos(gamma - 2pi/3)
  => gamma_Lund = atan((Q_y - Q_x)/sqrt(3), Q_z) in [-120, +120] deg.
Note: gamma_Lund < 0 corresponds to intermediate-axis rotation (Q_y < Q_x < Q_z),
      gamma_Lund > 0 corresponds to short/smallest-axis rotation (Q_x < Q_y < Q_z).
"""
function cranked_lund_observables(rho::Matrix{Float64}, Q_p, Q_n, A_mass::Int)
    N = size(rho, 1)
    # Build isoscalar traceless tensor T_is (b^2 units) and effective electric tensor T_el (e b^2 units)
    T_is = zeros(Float64, 3, 3)
    T_el = zeros(Float64, 3, 3)
    rho_c = ComplexF64.(rho)
    for a in 1:3, b in 1:3
        qp = real(tr(Q_p[a, b] * rho_c))
        qn = real(tr(Q_n[a, b] * rho_c))
        T_is[a, b] = qp + qn
        T_el[a, b] = 1.5 * qp + 0.5 * qn
    end
    T_is = 0.5 .* (T_is .+ T_is')
    T_el = 0.5 .* (T_el .+ T_el')

    F = eigen(Symmetric(T_is))
    ix = argmax(abs.(F.vectors[1, :]))
    Qx = F.values[ix]
    perp_vals = sort([F.values[k] for k in 1:3 if k != ix])
    Qy, Qz = perp_vals[1], perp_vals[2]

    Qtot_is = sqrt(max(0.0, (2.0 / 3.0) * sum(F.values .^ 2)))
    gamma_lund = Qtot_is > 1e-8 ? rad2deg(atan((Qy - Qx) / sqrt(3.0), Qz)) : 0.0

    # Electric cranking B(E2) proportional to |Q_el_zz - Q_el_yy|^2 in principal y-z plane
    Fe = eigen(Symmetric(T_el))
    ixe = argmax(abs.(Fe.vectors[1, :]))
    Qep = sort([Fe.values[k] for k in 1:3 if k != ixe])
    q_perp_diff2 = (Qep[2] - Qep[1])^2

    # Estimate effective valence+core beta2 from R0 = 1.2 * A^(1/3) fm
    b2_fm2 = (197.3269804^2) / (938.9187 * 41.0 * Float64(A_mass)^(-1.0 / 3.0))
    Q_el_tot_fm2 = sqrt(max(0.0, (2.0 / 3.0) * sum(Fe.values .^ 2))) * b2_fm2
    R0 = 1.2 * Float64(A_mass)^(1.0 / 3.0)
    Z_tot = A_mass ÷ 2
    beta2 = sqrt(5.0 * pi) / (3.0 * Float64(Z_tot) * R0^2) * Q_el_tot_fm2

    return (Qx=Qx, Qy=Qy, Qz=Qz, Qtot=Qtot_is, beta2=beta2, gamma_lund=gamma_lund, q22x_sq=q_perp_diff2)
end

function make_triaxial_core_seed(data, Jx::Matrix{Float64}, Q_is,
                                 idx_p::Vector{Int}, idx_n::Vector{Int},
                                 Zp::Int, Nn::Int, Q_blk::Matrix{Float64};
                                 q_bias::Float64=0.15, bias_sign::Float64=1.0)
    N = length(data.morbs)
    # Construct Hermitian trial 1-body matrix to break (y,z) symmetry smoothly in both proton/neutron spaces
    H_trial = diagm(data.spe) .- 0.25 .* Jx .-
              q_bias .* (Q_is[3, 3] .- 0.35 * bias_sign .* (Q_is[1, 1] .- Q_is[2, 2]))
    H_trial = 0.5 .* (H_trial .+ H_trial')

    function pick_species(idx::Vector{Int}, count::Int)
        P_s = zeros(Float64, N, N)
        for i in idx
            P_s[i, i] = 1.0
        end
        P_free = Q_blk * P_s * Q_blk
        # Basis of active orthogonal subspace inside species
        F_sub = eigen(Symmetric(0.5 .* (P_free .+ P_free')))
        keep = findall(>(0.5), F_sub.values)
        B = F_sub.vectors[:, keep]
        F_h = eigen(Symmetric(0.5 .* (B' * H_trial * B .+ (B' * H_trial * B)')))
        C = B * F_h.vectors[:, 1:count]
        return C * C'
    end

    rho_core = pick_species(idx_p, Zp) .+ pick_species(idx_n, Nn)
    return 0.5 .* (rho_core .+ rho_core')
end

function solve_cranked_grassmann_hf(spe::Vector{Float64}, V_hf_mat::Matrix{Float64},
                                   Jx::Matrix{Float64}, idx_p::Vector{Int}, idx_n::Vector{Int},
                                   rho_core_init::Matrix{Float64}, rho_blk::Matrix{Float64};
                                   omega::Float64=0.0, max_iter::Int=500, tol::Float64=1e-7)
    N = length(spe)
    Id = Matrix{Float64}(I, N, N)
    Q_blk = Id .- rho_blk
    # Species mask (conserve Z and N separately; avoid unphysical pn mixing in HF)
    mask = zeros(Float64, N, N)
    mask[idx_p, idx_p] .= 1.0
    mask[idx_n, idx_n] .= 1.0

    R_core = 0.5 .* (Q_blk * rho_core_init * Q_blk .+ (Q_blk * rho_core_init * Q_blk)')
    eta = 0.12
    rho_tot = R_core .+ rho_blk
    E_hf = real_slater_energy(spe, V_hf_mat, rho_tot)
    E_routh = E_hf - omega * dot(Jx, rho_tot)
    gnorm = Inf

    for _ in 1:max_iter
        H_gen = real_slater_fock(spe, V_hf_mat, rho_tot) .- omega .* Jx
        H_eff = 0.5 .* ((Q_blk * H_gen * Q_blk) .+ (Q_blk * H_gen * Q_blk)')
        G = (H_eff * R_core .- R_core * H_eff) .* mask
        G = 0.5 .* (G .- G')
        gnorm = norm(G)
        gnorm < tol && break

        accepted = false
        step = eta
        for _ in 1:24
            A = (0.5 * step) .* G
            U = (Id .+ A) \ (Id .- A)
            Rc_try = 0.5 .* (U * R_core * U' .+ (U * R_core * U')')
            rt_try = Rc_try .+ rho_blk
            E_try = real_slater_energy(spe, V_hf_mat, rt_try) - omega * dot(Jx, rt_try)
            if E_try <= E_routh + 1e-13
                R_core = Rc_try
                rho_tot = rt_try
                E_routh = E_try
                eta = min(0.35, step * 1.15)
                accepted = true
                break
            end
            step *= 0.5
        end
        if !accepted
            eta *= 0.25
            eta < 1e-7 && break
        end
    end

    # Re-project R_core cleanly into the orthogonal Grassmannian via polar step if needed
    E_hf = real_slater_energy(spe, V_hf_mat, rho_tot)
    jx_tot = dot(Jx, rho_tot)
    E_routh = E_hf - omega * jx_tot
    idem_err = norm(rho_tot * rho_tot - rho_tot)
    return (rho_tot=rho_tot, rho_core=R_core, E_hf=E_hf, E_routh=E_routh, jx=jx_tot, gnorm=gnorm, idem_err=idem_err)
end

function build_aligned_g92_pair(data, Jx::Matrix{Float64})
    N = length(data.morbs)
    idx_pg9 = [m.idx for m in data.morbs if m.tz < 0 && m.orbit == 4]
    idx_ng9 = [m.idx for m in data.morbs if m.tz > 0 && m.orbit == 8]
    Fp = eigen(Symmetric(Jx[idx_pg9, idx_pg9]))
    Fn = eigen(Symmetric(Jx[idx_ng9, idx_ng9]))
    vp = zeros(Float64, N); vp[idx_pg9] .= Fp.vectors[:, end]
    vn = zeros(Float64, N); vn[idx_ng9] .= Fn.vectors[:, end]
    @assert abs(Fp.values[end] - 4.5) < 1e-12 "Expected jx=+9/2 proton g9/2 state"
    @assert abs(Fn.values[end] - 4.5) < 1e-12 "Expected jx=+9/2 neutron g9/2 state"
    rho_blk = vp * vp' .+ vn * vn'
    return 0.5 .* (rho_blk .+ rho_blk')
end

function main()
    lines = String[]
    logline(s::String) = (println(s); push!(lines, s))
    t0 = time()

    logline("==================================================================================")
    logline("Cranked Triaxial Grassmannian HF: 64Ge vs Odd-Odd 66As (pi g9/2 x nu g9/2)_{I=9,T=0}")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("==================================================================================")

    snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)
    V_hf_mat = reshape(permutedims(data.V, (1, 3, 4, 2)), N * N, N * N)
    Jx = build_Jx_matrix(data)
    idx_p = [m.idx for m in data.morbs if m.tz < 0]
    idx_n = [m.idx for m in data.morbs if m.tz > 0]
    g9_idx = [m.idx for m in data.morbs if m.orbit in (4, 8)]

    Qfull = build_full_quadrupole_tensors(data; intra_only=false)
    # Build proton and neutron slices of Q_cart for real electric B(E2) ratio
    mask_p = Diagonal([m.tz < 0 ? 1.0 : 0.0 for m in data.morbs])
    mask_n = Diagonal([m.tz > 0 ? 1.0 : 0.0 for m in data.morbs])
    Q_p = [real.(0.5 .* (mask_p * Qfull.Q_cart[a, b] * mask_p .+ (mask_p * Qfull.Q_cart[a, b] * mask_p)')) for a in 1:3, b in 1:3]
    Q_n = [real.(0.5 .* (mask_n * Qfull.Q_cart[a, b] * mask_n .+ (mask_n * Qfull.Q_cart[a, b] * mask_n)')) for a in 1:3, b in 1:3]
    Q_is = [Q_p[a, b] .+ Q_n[a, b] for a in 1:3, b in 1:3]

    rho_zero_blk = zeros(Float64, N, N)
    rho_as66_blk = build_aligned_g92_pair(data, Jx)
    @assert abs(dot(Jx, rho_as66_blk) - 9.0) < 1e-12

    omegas = [0.0, 0.2, 0.4, 0.6, 0.8]

    function run_species(label::String, rho_blk::Matrix{Float64}, A_mass::Int)
        Id = Matrix{Float64}(I, N, N)
        Q_blk = Id .- rho_blk
        results = Any[]
        logline(@sprintf("\n--- %s Cranked Triaxial Sweep (hbar*omega = 0.0 .. 0.8 MeV) ---", label))
        logline("  hbar*w |  E_Routh(MeV) |   E_HF(MeV) |   <J_x> | n(g9/2) |  beta2 | gamma_Lund(deg) | Q22x_rel | ||R^2-R||")
        for w in omegas
            # Test multiple symmetry-breaking triaxial seeds and keep global lowest Routhian
            best = nothing
            for sgn in (+1.0, -1.0, 0.0)
                r0 = make_triaxial_core_seed(data, Jx, Q_is, idx_p, idx_n, 4, 4, Q_blk;
                                             q_bias=(sgn == 0.0 ? 0.01 : 0.20), bias_sign=sgn)
                sol = solve_cranked_grassmann_hf(data.spe, V_hf_mat, Jx, idx_p, idx_n, r0, rho_blk;
                                                 omega=w, max_iter=600, tol=1e-7)
                if best === nothing || sol.E_routh < best.E_routh
                    best = sol
                end
            end
            qobs = cranked_lund_observables(best.rho_tot, Q_p, Q_n, A_mass)
            ng9 = sum(best.rho_tot[i, i] for i in g9_idx)
            @assert best.idem_err < 1e-12 "Idempotency breach: $(best.idem_err)"
            push!(results, (w=w, sol=best, q=qobs, ng9=ng9))
        end
        q22_ref = max(1e-12, results[1].q.q22x_sq)
        for r in results
            logline(@sprintf("   %4.2f  | %13.5f | %11.5f | %7.3f | %7.4f | %6.4f | %15.2f | %8.4f | %.2e",
                             r.w, r.sol.E_routh, r.sol.E_hf, r.sol.jx, r.ng9,
                             r.q.beta2, r.q.gamma_lund, r.q.q22x_sq / q22_ref, r.sol.idem_err))
        end
        return results
    end

    res_ge64 = run_species("64Ge (4p+4n triaxial core)", rho_zero_blk, 64)
    res_as66 = run_species("66As (64Ge_core + (pi g9/2 x nu g9/2)_{I=9,T=0})", rho_as66_blk, 66)

    # Assert aligned blocking & rotation-axis flip signatures in 66As
    min_jx_crank = minimum(r.sol.jx for r in res_as66[2:end])
    min_ng9_as66 = minimum(r.ng9 for r in res_as66)
    @assert res_as66[1].sol.jx >= 7.5 "Expected total <J_x>(w=0) >= 7.5 (9.0 pair - fp polarization), got $(res_as66[1].sol.jx)"
    @assert min_jx_crank >= 8.5 "Expected cranked aligned <J_x> >= 8.5 in 66As, got $min_jx_crank"
    @assert min_ng9_as66 >= 1.99 "Expected n(g9/2) >= 2.0 in 66As, got $min_ng9_as66"
    @assert res_ge64[4].q.gamma_lund < -10.0 && res_as66[4].q.gamma_lund > 20.0 "Expected intermediate->short axis flip at hbar*w=0.6 MeV"

    # Rotation-axis flip diagnostic at active cranking omega = 0.6 MeV and 0.8 MeV
    r_ge_06 = res_ge64[4]; r_as_06 = res_as66[4]
    be2_ratio_06 = r_as_06.q.q22x_sq / max(1e-12, r_ge_06.q.q22x_sq)
    dgamma_06 = r_as_06.q.gamma_lund - r_ge_06.q.gamma_lund
    logline("\n--- Rotation-Axis Flip & Cranking B(E2) Comparison (66As vs 64Ge at hbar*omega = 0.6 MeV) ---")
    logline(@sprintf("  64Ge: beta2=%.4f, gamma_Lund=%.2f deg | <J_x>=%.3f | Q_cart=(%.2f, %.2f, %.2f) b^2",
                     r_ge_06.q.beta2, r_ge_06.q.gamma_lund, r_ge_06.sol.jx, r_ge_06.q.Qx, r_ge_06.q.Qy, r_ge_06.q.Qz))
    logline(@sprintf("  66As: beta2=%.4f, gamma_Lund=%.2f deg | <J_x>=%.3f | Q_cart=(%.2f, %.2f, %.2f) b^2",
                     r_as_06.q.beta2, r_as_06.q.gamma_lund, r_as_06.sol.jx, r_as_06.q.Qx, r_as_06.q.Qy, r_as_06.q.Qz))
    logline(@sprintf("  Delta gamma_Lund (66As - 64Ge) = %+.2f deg | B(E2; 66As) / B(E2; 64Ge) = %.4f",
                     dgamma_06, be2_ratio_06))

    # GB10 Ozaki2CRT check on doubled-real 66As cranked HF projector commutator (dim=88)
    sol_chk = r_as_06.sol
    H_chk = real_slater_fock(data.spe, V_hf_mat, sol_chk.rho_tot) .- 0.6 .* Jx
    R_dr = [sol_chk.rho_tot zeros(N, N); zeros(N, N) sol_chk.rho_tot]
    H_dr = [H_chk zeros(N, N); zeros(N, N) H_chk]
    C_ref = H_dr * R_dr .- R_dr * H_dr
    dR = CuMatrix{Float64}(R_dr); dH = CuMatrix{Float64}(H_dr)
    dHR = CUDA.zeros(Float64, 2N, 2N); dRH = CUDA.zeros(Float64, 2N, 2N)
    Ozaki2CRT.crt_dgemm!(dHR, dH, dR; num_moduli=16)
    Ozaki2CRT.crt_dgemm!(dRH, dR, dH; num_moduli=16)
    CUDA.synchronize()
    C_crt = Array(dHR) .- Array(dRH)
    crt_comm_err = norm(C_crt - C_ref) / max(1.0, norm(H_dr) * norm(R_dr))
    @assert crt_comm_err < 1e-14 "GB10 Ozaki2CRT commutator rel_err=$crt_comm_err exceeded 1e-14"
    logline(@sprintf("\n--- GB10 Ozaki2CRT Doubled-Real 66As Cranked Commutator Audit (dim=%d) ---", 2N))
    logline(@sprintf("  ||[H, R]_CRT - [H, R]_FP64|| / (||H|| ||R||) = %.2e | max ||R^2 - R|| = %.2e",
                     crt_comm_err, maximum(r.sol.idem_err for r in vcat(res_ge64, res_as66))))

    @printf("\nRuntime: %.2f s\n", time() - t0)
    push!(lines, @sprintf("\nRuntime: %.2f s", time() - t0))
    logline("ALL_AS66_ODD_ODD_AXIS_FLIP_CHECKS_PASSED")
    mkpath(dirname(AS66_REPORT_PATH))
    write(AS66_REPORT_PATH, join(lines, "\n") * "\n")
end

main()
