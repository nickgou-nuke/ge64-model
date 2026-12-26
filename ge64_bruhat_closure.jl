#!/usr/bin/env julia
# 64Ge Kato Bruhat-Horizon lambda_min(Upsilon(w)) and Full 3x3 Quadrupole Tensor (Q_tot, gamma)
# Closure across cranking frequencies hw = 0.00..1.00 MeV (56Ni core, SO(88)/U(44)).

using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "ge64_hfb_grassmann.jl"))
include(joinpath(@__DIR__, "peirce_projectors.jl"))

function build_cartesian_quadrupole(data)
    N = length(data.morbs)
    Jx = zeros(ComplexF64, N, N)
    Jy = zeros(ComplexF64, N, N)
    Jz = zeros(ComplexF64, N, N)
    for p in 1:N, q in 1:N
        mp = data.morbs[p]; mq = data.morbs[q]
        mp.orbit != mq.orbit && continue
        if p == q
            Jz[p, p] = mp.m2 / 2.0
        elseif mp.m2 == mq.m2 + 2
            val = 0.5 * sqrt(Float64(mq.j2 * (mq.j2 + 2) - mq.m2 * (mq.m2 + 2)))
            Jx[p, q] = 0.5 * val
            Jy[p, q] = -0.5im * val
        elseif mp.m2 + 2 == mq.m2
            val = 0.5 * sqrt(Float64(mp.j2 * (mp.j2 + 2) - mp.m2 * (mp.m2 + 2)))
            Jx[p, q] = 0.5 * val
            Jy[p, q] = 0.5im * val
        end
    end
    J2 = Jx * Jx + Jy * Jy + Jz * Jz
    Js = [Jx, Jy, Jz]
    ops = [zeros(ComplexF64, N, N) for _ in 1:3, _ in 1:3]
    for a in 1:3, b in 1:3
        ops[a, b] = 1.5 * (Js[a] * Js[b] + Js[b] * Js[a]) - (a == b ? J2 : zeros(ComplexF64, N, N))
    end
    return ops
end

function quad_invariants(rho::AbstractMatrix{<:Number}, Qops)
    Q = zeros(Float64, 3, 3)
    for a in 1:3, b in 1:3
        Q[a, b] = real(tr(Qops[a, b] * ComplexF64.(rho)))
    end
    Q = 0.5 * (Q + Q')
    evs = sort(eigvals(Symmetric(Q)))
    # Order eigenvalues in Bohr convention: Q_max = evs[3], Q_min = evs[1]
    Q_tot = sqrt((2.0 / 3.0) * sum(evs .^ 2))
    gamma_deg = Q_tot > 1e-8 ? acosd(clamp(evs[3] / Q_tot, -1.0, 1.0)) : 0.0
    return (Qzz=Q[3, 3], Q_tot=Q_tot, gamma_deg=gamma_deg, eigs=evs)
end

function main()
    snt_path = joinpath(@__DIR__, "Ge64_Ni56core_fpg92.snt")
    data = load_snt_mscheme(snt_path; A_target=64)
    N = length(data.morbs)
    I2N = Matrix{ComplexF64}(I, 2N, 2N)
    Qops = build_cartesian_quadrupole(data)

    omegas = [0.00, 0.20, 0.40, 0.60, 0.80, 1.00]
    println("===============================================================================================================")
    println("  64Ge (56Ni core, SO(88)/U(44)) Kato Bruhat Horizon & 3x3 Quadrupole Tensor Closure")
    println("===============================================================================================================")
    @printf("%6s | %11s | %8s | %8s | %8s | %10s | %10s | %9s | %7s | %6s\n",
            "hw", "E_HFB", "<Jx>", "<n(g9)>", "||D||_F", "lam_min(Y)", "sig_min", "||R-R0||", "Q_tot", "gamma")
    println("---------------------------------------------------------------------------------------------------------------")

    R0 = zeros(ComplexF64, 2N, 2N)
    W0 = zeros(ComplexF64, 2N, N)
    prev_mu = (-3.0, -3.0)

    for (idx, w) in enumerate(omegas)
        res = solve_hfb_grassmann(; max_iter=1500, tol=1e-7, break_parity=false,
                                  omega=w, init_R=nothing, mu_init=prev_mu, verbose=false)
        prev_mu = res.mu
        Rc = ComplexF64.(res.R)
        V_blk, U_blk = extract_bogoliubov_UV(Rc)
        W = [V_blk; U_blk]
        if idx == 1
            R0 = copy(Rc)
            W0 = copy(W)
        end
        Ups = 0.5 .* ((R0 * Rc + (I2N - Rc) * (I2N - R0)) + (R0 * Rc + (I2N - Rc) * (I2N - R0))')
        lam_min = max(0.0, minimum(real.(eigvals(Hermitian(Ups)))))
        sig_min = minimum(svdvals(W0' * W))
        frob = norm(Rc - R0)
        qinv = quad_invariants(Rc[1:N, 1:N], Qops)

        @printf("%6.2f | %11.5f | %8.4f | %8.4f | %8.4f | %10.3e | %10.3e | %9.5f | %7.3f | %6.2f\n",
                w, res.E_hfb, res.jx_exp, res.n_g92, res.delta_norm, lam_min, sig_min, frob, qinv.Q_tot, qinv.gamma_deg)
    end
    println("===============================================================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
