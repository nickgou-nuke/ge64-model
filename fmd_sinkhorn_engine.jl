#!/usr/bin/env julia
#=
Clean-Room Threaded Julia FMD Engine with Phase-Preserving Ruiz/Sinkhorn
Equilibrated Overlap Inversion, Analytic Volkov/Coulomb Matrix Elements,
Overlap Screening, and 3D Angular-Momentum + Parity Projection.

Bridges:
  1. Weyl-Heisenberg coherent-state Gaussian wavepackets (b_k = r_k + i a_k p_k, a_k, chi_k)
  2. Two-sided Ruiz/Sinkhorn equilibration on |S_ij| + pivoted LU + iterative refinement
     (clean-room port of tools/fmd_proto/fmd_equilibrated_lu.c)
  3. Analytic kinetic energy T, CM kinetic T_CM, central Volkov (V, sV, tV, tsV), & Coulomb
  4. Threaded 2-body contraction with optional overlap-weight screening
  5. 3D Euler AMP + Parity projection (Gauss-Legendre + shifted trapezoidal, ZCW)
=#

using LinearAlgebra
using Printf

# Exact constants from T. Neff FMD misc/physics.c
const HBC      = 197.327053
const M_PROTON = 938.27231 / HBC
const M_NEUTRON = 939.56563 / HBC
const ALPHA_EM = 1.0 / 137.0359895

@inline nuc_mass(xi::Int) = xi == 1 ? M_PROTON : (xi == -1 ? M_NEUTRON : error("bad isospin xi=$xi"))

# ---------------------------------------------------------------------------
# 1. Wavepacket & Slater Determinant Structures + Weyl-Heisenberg Actions
# ---------------------------------------------------------------------------

struct GaussianWP
    xi::Int
    chi1::ComplexF64
    chi2::ComplexF64
    a::ComplexF64
    b1::ComplexF64
    b2::ComplexF64
    b3::ComplexF64
end

struct FMDSlaterDet
    A::Int
    Z::Int
    N::Int
    wps::Vector{GaussianWP}
end

struct GaussianAux
    sig1::ComplexF64
    sig2::ComplexF64
    sig3::ComplexF64
    lambda::ComplexF64
    alpha::ComplexF64
    rho1::ComplexF64
    rho2_v::ComplexF64
    rho3::ComplexF64
    rho2::ComplexF64
    pi1::ComplexF64
    pi2_v::ComplexF64
    pi3::ComplexF64
    pi2::ComplexF64
    T::Int
    S::ComplexF64
    R::ComplexF64
    Q::ComplexF64
end

@inline function calc_gaussian_aux(g1::GaussianWP, g2::GaussianWP)::GaussianAux
    c1a = conj(g1.chi1); c1b = conj(g1.chi2)
    sig1 = c1a * g2.chi2 + c1b * g2.chi1
    sig2 = im * (c1b * g2.chi1 - c1a * g2.chi2)
    sig3 = c1a * g2.chi1 - c1b * g2.chi2

    a1c = conj(g1.a)
    lam = 1.0 / (a1c + g2.a)
    alp = a1c * g2.a * lam

    b1c = conj(g1.b1); b2c = conj(g1.b2); b3c = conj(g1.b3)
    rho1 = lam * (g2.a * b1c + a1c * g2.b1)
    rho2_v = lam * (g2.a * b2c + a1c * g2.b2)
    rho3 = lam * (g2.a * b3c + a1c * g2.b3)
    rho2 = rho1 * rho1 + rho2_v * rho2_v + rho3 * rho3

    pi1 = lam * im * (b1c - g2.b1)
    pi2_v = lam * im * (b2c - g2.b2)
    pi3 = lam * im * (b3c - g2.b3)
    pi2 = pi1 * pi1 + pi2_v * pi2_v + pi3 * pi3

    T_iso = (1 + g1.xi * g2.xi) ÷ 2
    S_sp = c1a * g2.chi1 + c1b * g2.chi2
    z_a = 2.0 * pi * alp
    R_sp = z_a * sqrt(z_a) * exp(0.5 * pi2 / lam)
    Q_ov = T_iso * S_sp * R_sp
    return GaussianAux(sig1, sig2, sig3, lam, alp, rho1, rho2_v, rho3, rho2,
                       pi1, pi2_v, pi3, pi2, T_iso, S_sp, R_sp, Q_ov)
end

function move_sd(sd::FMDSlaterDet, d::NTuple{3,Float64})::FMDSlaterDet
    wps = [GaussianWP(g.xi, g.chi1, g.chi2, g.a, g.b1 + d[1], g.b2 + d[2], g.b3 + d[3]) for g in sd.wps]
    return FMDSlaterDet(sd.A, sd.Z, sd.N, wps)
end

function boost_sd(sd::FMDSlaterDet, v::NTuple{3,Float64})::FMDSlaterDet
    v2 = v[1]^2 + v[2]^2 + v[3]^2
    wps = Vector{GaussianWP}(undef, sd.A)
    for k in 1:sd.A
        g = sd.wps[k]
        m = nuc_mass(g.xi)
        vb = v[1] * g.b1 + v[2] * g.b2 + v[3] * g.b3
        fac = exp(im * m * vb - 0.5 * g.a * m^2 * v2)
        wps[k] = GaussianWP(g.xi, g.chi1 * fac, g.chi2 * fac, g.a,
                            g.b1 + im * m * g.a * v[1],
                            g.b2 + im * m * g.a * v[2],
                            g.b3 + im * m * g.a * v[3])
    end
    return FMDSlaterDet(sd.A, sd.Z, sd.N, wps)
end

function invert_sd(sd::FMDSlaterDet)::FMDSlaterDet
    wps = [GaussianWP(g.xi, g.chi1, g.chi2, g.a, -g.b1, -g.b2, -g.b3) for g in sd.wps]
    return FMDSlaterDet(sd.A, sd.Z, sd.N, wps)
end

function timerevert_sd(sd::FMDSlaterDet)::FMDSlaterDet
    wps = [GaussianWP(g.xi, -conj(g.chi2), conj(g.chi1), conj(g.a), conj(g.b1), conj(g.b2), conj(g.b3)) for g in sd.wps]
    return FMDSlaterDet(sd.A, sd.Z, sd.N, wps)
end

function rotate_sd(sd::FMDSlaterDet, alpha::Float64, beta::Float64, gamma::Float64)::FMDSlaterDet
    ca, sa = cos(alpha), sin(alpha)
    cb, sb = cos(beta), sin(beta)
    cg, sg = cos(gamma), sin(gamma)
    r11 = cg * cb * ca - sg * sa; r12 = -sg * cb * ca - cg * sa; r13 = sb * ca
    r21 = cg * cb * sa + sg * ca; r22 = -sg * cb * sa + cg * ca; r23 = sb * sa
    r31 = -cg * sb;               r32 = sg * sb;                 r33 = cb

    cb2, sb2 = cos(0.5 * beta), sin(0.5 * beta)
    u11 = cb2 * exp(-0.5im * (alpha + gamma))
    u12 = -sb2 * exp(-0.5im * (alpha - gamma))
    u21 = sb2 * exp(0.5im * (alpha - gamma))
    u22 = cb2 * exp(0.5im * (alpha + gamma))

    wps = Vector{GaussianWP}(undef, sd.A)
    @inbounds for k in 1:sd.A
        g = sd.wps[k]
        chi1p = u11 * g.chi1 + u12 * g.chi2
        chi2p = u21 * g.chi1 + u22 * g.chi2
        b1p = r11 * g.b1 + r12 * g.b2 + r13 * g.b3
        b2p = r21 * g.b1 + r22 * g.b2 + r23 * g.b3
        b3p = r31 * g.b1 + r32 * g.b2 + r33 * g.b3
        wps[k] = GaussianWP(g.xi, chi1p, chi2p, g.a, b1p, b2p, b3p)
    end
    return FMDSlaterDet(sd.A, sd.Z, sd.N, wps)
end

function normalize_wavepackets(sd::FMDSlaterDet)::FMDSlaterDet
    wps = Vector{GaussianWP}(undef, sd.A)
    for k in 1:sd.A
        g = sd.wps[k]
        aux = calc_gaussian_aux(g, g)
        inv_sqrt_q = 1.0 / sqrt(real(aux.Q))
        wps[k] = GaussianWP(g.xi, g.chi1 * inv_sqrt_q, g.chi2 * inv_sqrt_q, g.a, g.b1, g.b2, g.b3)
    end
    return FMDSlaterDet(sd.A, sd.Z, sd.N, wps)
end

# ---------------------------------------------------------------------------
# 2. Parsers for Neff .fmd and .int Files
# ---------------------------------------------------------------------------

function parse_fmd_slaterdet(path::String)::FMDSlaterDet
    lines = readlines(path)
    i = 1
    while i <= length(lines) && !startswith(strip(lines[i]), "<SlaterDet>")
        i += 1
    end
    i > length(lines) && error("No <SlaterDet> found in $path")
    i += 1
    while isempty(strip(lines[i])); i += 1; end
    hdr = split(strip(lines[i]))
    A, Z, N = parse(Int, hdr[1]), parse(Int, hdr[2]), parse(Int, hdr[3])
    i += 1
    while isempty(strip(lines[i])); i += 1; end
    ngauss = parse(Int, strip(lines[i]))
    ngauss == A || error("Expected 1 Gaussian per nucleon in parser, got ngauss=$ngauss vs A=$A")
    i += 1
    wps = GaussianWP[]
    while i <= length(lines) && length(wps) < A
        ln = strip(lines[i])
        i += 1
        isempty(ln) && continue
        startswith(ln, "</SlaterDet>") && break
        # Format: idx xi (re,im)(re,im) (re,im) (re,im)(re,im)(re,im)
        toks = replace(ln, "(" => " ", ")" => " ", "," => " ")
        vals = split(toks)
        xi = parse(Int, vals[2])
        c(k) = ComplexF64(parse(Float64, vals[2*k + 1]), parse(Float64, vals[2*k + 2]))
        push!(wps, GaussianWP(xi, c(1), c(2), c(3), c(4), c(5), c(6)))
    end
    length(wps) == A || error("Parsed $(length(wps)) wavepackets, expected $A")
    return FMDSlaterDet(A, Z, N, wps)
end

@enum CentralIntType INT_V INT_sV INT_tV INT_tsV INT_VC

struct InteractionComp
    kind::CentralIntType
    gamma::Float64
    kappa::Float64
end

struct FMDInteraction
    name::String
    comps::Vector{InteractionComp}
end

function parse_fmd_interaction(path::String)::FMDInteraction
    comps = InteractionComp[]
    name = basename(path)
    in_block = false
    for raw in readlines(path)
        ln = strip(raw)
        isempty(ln) && continue
        startswith(ln, "#") && continue
        if startswith(ln, "<Interaction")
            in_block = true
            m = match(r"<Interaction\s+([^>]+)>", ln)
            m !== nothing && (name = strip(m.captures[1]))
            continue
        elseif startswith(ln, "</Interaction>")
            break
        elseif !in_block
            continue
        end
        vals = split(ln)
        tname = vals[1]
        gamma = parse(Float64, vals[2])
        kappa = parse(Float64, vals[3])
        if tname == "V"
            push!(comps, InteractionComp(INT_V, gamma, kappa))
        elseif tname == "sV"
            push!(comps, InteractionComp(INT_sV, gamma, kappa))
        elseif tname == "tV"
            push!(comps, InteractionComp(INT_tV, gamma, kappa))
        elseif tname == "tsV"
            push!(comps, InteractionComp(INT_tsV, gamma, kappa))
        elseif tname == "VC"
            push!(comps, InteractionComp(INT_VC, ALPHA_EM, 0.0))
        else
            error("Unsupported interaction term $tname in $path")
        end
    end
    sort!(comps; by = x -> x.kappa)
    return FMDInteraction(name, comps)
end

# ---------------------------------------------------------------------------
# 3. Phase-Preserving Ruiz / Sinkhorn Equilibrated Overlap Inversion
# ---------------------------------------------------------------------------

function build_gaux_and_overlap(sd1::FMDSlaterDet, sd2::FMDSlaterDet)
    A = sd1.A
    gaux = Matrix{GaussianAux}(undef, A, A)
    S = Matrix{ComplexF64}(undef, A, A)
    @inbounds for l in 1:A
        gl = sd2.wps[l]
        for k in 1:A
            x = calc_gaussian_aux(sd1.wps[k], gl)
            gaux[k, l] = x
            S[k, l] = x.Q
        end
    end
    return gaux, S
end

function ruiz_sinkhorn_equilibrate(S::Matrix{ComplexF64}; sweeps::Int=12)
    A = size(S, 1)
    M = abs.(S)
    dL = ones(Float64, A)
    dR = ones(Float64, A)
    for _ in 1:sweeps
        max_dev = 0.0
        @inbounds for i in 1:A
            r = 0.0
            for j in 1:A
                v = M[i, j]
                v > r && (r = v)
            end
            if r > 0.0
                s = 1.0 / sqrt(r)
                dL[i] *= s
                for j in 1:A
                    M[i, j] *= s
                end
                max_dev = max(max_dev, abs(1.0 - r))
            end
        end
        @inbounds for j in 1:A
            c = 0.0
            for i in 1:A
                v = M[i, j]
                v > c && (c = v)
            end
            if c > 0.0
                s = 1.0 / sqrt(c)
                dR[j] *= s
                for i in 1:A
                    M[i, j] *= s
                end
                max_dev = max(max_dev, abs(1.0 - c))
            end
        end
        max_dev < 1e-13 && break
    end
    Sp = Diagonal(dL) * S * Diagonal(dR)
    return Sp, dL, dR
end

function overlap_inv_det_equilibrated(S::Matrix{ComplexF64}; sweeps::Int=12, refine_steps::Int=2)
    A = size(S, 1)
    Sp, dL, dR = ruiz_sinkhorn_equilibrate(S; sweeps=sweeps)
    F = lu(Sp; check=false)
    if !issuccess(F)
        return zeros(ComplexF64, A, A), 0.0 + 0.0im, Sp, false
    end
    # det(Sp) = prod(dL) * det(S) * prod(dR) => det(S) = det(Sp) / (prod(dL) * prod(dR))
    log_scale = sum(log.(dL)) + sum(log.(dR))
    det_sp = det(F)
    ovlap = det_sp * exp(-log_scale)

    Sp_inv = inv(F)
    # X0 = D_R * (S')^-1 * D_L
    X = Diagonal(dR) * Sp_inv * Diagonal(dL)
    if refine_steps > 0
        Id = Matrix{ComplexF64}(I, A, A)
        SX = similar(S)
        R = similar(S)
        for _ in 1:refine_steps
            mul!(SX, S, X)
            @. R = Id - SX
            # dX = D_R * (S')^-1 * D_L * R
            dX = Diagonal(dR) * (Sp_inv * (Diagonal(dL) * R))
            X .+= dX
        end
    end
    return X, ovlap, Sp, true
end

function overlap_inv_det_raw(S::Matrix{ComplexF64})
    A = size(S, 1)
    F = lu(S; check=false)
    if !issuccess(F)
        return zeros(ComplexF64, A, A), 0.0 + 0.0im, false
    end
    return inv(F), det(F), true
end

# ---------------------------------------------------------------------------
# 4. Analytic Matrix Elements (T, T_CM, Central Volkov, Coulomb) + Screening
# ---------------------------------------------------------------------------

# Neff's Padé approximant for erf(sqrt(z)) / sqrt(z) from numerics/coulomb.c
const COUL_A = (0.12228728955784313, 0.019692861923536982, 0.005868041572999935,
                0.0004050529188359762, 0.000042130942417361236, 6.711788678011616e-7)
const COUL_B = (0.10837312686605202, 0.053580106371306946, 0.012218473847361057,
                0.0016581412280317082, 0.00013971095749328453, 7.460683385931586e-6,
                2.3222884805384286e-8)

@inline function zcoulomb(z::ComplexF64)::ComplexF64
    num = COUL_A[1] + z * (COUL_A[2] + z * (COUL_A[3] + z * (COUL_A[4] + z * (COUL_A[5] + z * COUL_A[6]))))
    den = COUL_B[1] + z * (COUL_B[2] + z * (COUL_B[3] + z * (COUL_B[4] + z * (COUL_B[5] + z * (COUL_B[6] + z * COUL_B[7])))))
    return num / den
end

@inline function tb_pot_pair(comps::Vector{InteractionComp},
                             g1::GaussianWP, g2::GaussianWP,
                             g3::GaussianWP, g4::GaussianWP,
                             x13::GaussianAux, x24::GaussianAux)::Tuple{ComplexF64,ComplexF64}
    TT = x13.T * x24.T
    tautau = ((1 - g1.xi * g3.xi) * (1 - g2.xi * g4.xi)) ÷ 4 + (g1.xi * g4.xi + g2.xi * g3.xi) ÷ 2
    (TT == 0 && tautau == 0) && return (0.0 + 0.0im, 0.0 + 0.0im)

    SS = x13.S * x24.S
    RR = x13.R * x24.R
    alp = x13.alpha + x24.alpha
    d1 = x13.rho1 - x24.rho1
    d2 = x13.rho2_v - x24.rho2_v
    d3 = x13.rho3 - x24.rho3
    rho2 = d1 * d1 + d2 * d2 + d3 * d3
    sigsig = x13.sig1 * x24.sig1 + x13.sig2 * x24.sig2 + x13.sig3 * x24.sig3

    v_nucl = 0.0 + 0.0im
    v_coul = 0.0 + 0.0im
    last_kap = -1.0
    Gi = 0.0 + 0.0im
    for c in comps
        if c.kind == INT_VC
            if TT != 0 && g1.xi == 1 && g2.xi == 1
                v_coul += c.gamma * TT * SS * RR / sqrt(2.0 * alp) * zcoulomb(0.5 * rho2 / alp)
            end
        else
            if c.kappa != last_kap
                iak = 1.0 / (alp + c.kappa)
                kak = c.kappa * iak
                Gi = kak * sqrt(kak) * exp(-0.5 * rho2 * iak)
                last_kap = c.kappa
            end
            if c.kind == INT_V && TT != 0
                v_nucl += c.gamma * TT * SS * RR * Gi
            elseif c.kind == INT_sV && TT != 0
                v_nucl += c.gamma * TT * sigsig * RR * Gi
            elseif c.kind == INT_tV && tautau != 0
                v_nucl += c.gamma * tautau * SS * RR * Gi
            elseif c.kind == INT_tsV && tautau != 0
                v_nucl += c.gamma * tautau * sigsig * RR * Gi
            end
        end
    end
    return v_nucl, v_coul
end

# Off-diagonal expectation values (multiplied by ovlap = det(S))
function calc_observables_od(inter::FMDInteraction, sd1::FMDSlaterDet, sd2::FMDSlaterDet,
                             gaux::Matrix{GaussianAux}, o::Matrix{ComplexF64}, ovlap::ComplexF64;
                             screen_tol::Float64=0.0)
    A = sd1.A
    Mtot = sd1.Z * M_PROTON + sd1.N * M_NEUTRON
    inv2M = 0.5 / Mtot

    t_kin = 0.0 + 0.0im
    tcm1  = 0.0 + 0.0im
    @inbounds for l in 1:A, k in 1:A
        x = gaux[k, l]
        x.T == 0 && continue
        w1 = o[l, k] * ovlap
        m = nuc_mass(sd1.wps[k].xi)
        fac = (3.0 * x.lambda + x.pi2) * x.Q * w1
        t_kin += (0.5 / m) * fac
        tcm1  += inv2M * fac
    end

    # Threaded 2-body loop over (n, l) pairs
    nth = Threads.maxthreadid()
    acc_nucl = zeros(ComplexF64, nth)
    acc_coul = zeros(ComplexF64, nth)
    acc_tcm2 = zeros(ComplexF64, nth)
    comps = inter.comps
    wps1 = sd1.wps
    wps2 = sd2.wps

    Threads.@threads for nl in 0:(A * A - 1)
        tid = Threads.threadid()
        n = nl ÷ A + 1
        l = nl % A + 1
        gn2 = wps2[n]
        gl1 = wps1[l]
        xln = gaux[l, n]
        # Note: t_cm is strictly diagonal in isospin (T != 0), while interaction has tautau charge-exchange
        local_nucl = 0.0 + 0.0im
        local_coul = 0.0 + 0.0im
        local_tcm2 = 0.0 + 0.0im
        @inbounds for m in 1:A
            gm2 = wps2[m]
            onl = o[n, l]
            oml = o[m, l]
            for k in 1:A
                xkm = gaux[k, m]
                w2 = (o[m, k] * onl - o[n, k] * oml) * ovlap
                if screen_tol > 0.0
                    # Scale-invariant, spin-flip-safe two-body density envelope (independent of det(S))
                    s13 = abs(xkm.S) + abs(xkm.sig1) + abs(xkm.sig2) + abs(xkm.sig3)
                    s24 = abs(xln.S) + abs(xln.sig1) + abs(xln.sig2) + abs(xln.sig3)
                    dm_env = abs(o[m, k] * onl - o[n, k] * oml) * abs(xkm.R * xln.R) * s13 * s24
                    if dm_env < screen_tol
                        continue
                    end
                end
                gk1 = wps1[k]
                if xkm.T != 0 && xln.T != 0
                    pdot = xkm.pi1 * xln.pi1 + xkm.pi2_v * xln.pi2_v + xkm.pi3 * xln.pi3
                    local_tcm2 += inv2M * pdot * xkm.Q * xln.Q * w2
                end
                vn, vc = tb_pot_pair(comps, gk1, gl1, gm2, gn2, xkm, xln)
                local_nucl += 0.5 * vn * w2
                local_coul += 0.5 * vc * w2
            end
        end
        acc_nucl[tid] += local_nucl
        acc_coul[tid] += local_coul
        acc_tcm2[tid] += local_tcm2
    end

    v_nucl = sum(acc_nucl)
    v_coul = sum(acc_coul)
    t_cm   = tcm1 + sum(acc_tcm2)
    t_int  = t_kin - t_cm
    h_tot  = t_int + v_nucl + v_coul
    return (ovlap=ovlap, H=h_tot * HBC, T_int=t_int * HBC, T_raw=t_kin * HBC,
            T_cm=t_cm * HBC, V_nucl=v_nucl * HBC, V_coul=v_coul * HBC)
end

function calc_intrinsic_observables(inter::FMDInteraction, sd::FMDSlaterDet; screen_tol::Float64=0.0)
    gaux, S = build_gaux_and_overlap(sd, sd)
    o, ovlap, Sp, ok = overlap_inv_det_equilibrated(S)
    ok || error("Overlap matrix singular in calc_intrinsic_observables")
    res = calc_observables_od(inter, sd, sd, gaux, o, ovlap; screen_tol=screen_tol)
    inv_n = 1.0 / real(ovlap)
    return (ovlap=real(ovlap), kappa_raw=cond(S), kappa_eq=cond(Sp),
            res_inv=norm(Matrix{ComplexF64}(I, sd.A, sd.A) - S * o),
            H=real(res.H * inv_n), T_int=real(res.T_int * inv_n), T_raw=real(res.T_raw * inv_n),
            T_cm=real(res.T_cm * inv_n), V_nucl=real(res.V_nucl * inv_n), V_coul=real(res.V_coul * inv_n))
end

# ---------------------------------------------------------------------------
# 5. 3D Angular-Momentum & Parity Projection (AMP+P)
# ---------------------------------------------------------------------------

function gauss_legendre(n::Int)
    x = zeros(Float64, n)
    w = zeros(Float64, n)
    m = (n + 1) ÷ 2
    for i in 1:m
        z = cos(pi * (i - 0.25) / (n + 0.5))
        for _ in 1:40
            p1 = 1.0; p2 = 0.0
            for j in 1:n
                p3 = p2; p2 = p1
                p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j
            end
            pp = n * (z * p1 - p2) / (z^2 - 1.0)
            z1 = z; z = z1 - p1 / pp
            abs(z - z1) < 1e-15 && break
        end
        p1 = 1.0; p2 = 0.0
        for j in 1:n
            p3 = p2; p2 = p1
            p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j
        end
        pp = n * (z * p1 - p2) / (z^2 - 1.0)
        x[i] = -z; x[n + 1 - i] = z
        wi = 2.0 / ((1.0 - z^2) * pp^2)
        w[i] = wi; w[n + 1 - i] = wi
    end
    return x, w
end

# Wigner d^J_{MK}(beta) = <J M | exp(-i beta Jy) | J K>
function wigner_d(J::Int, M::Int, K::Int, beta::Float64)::Float64
    (abs(M) > J || abs(K) > J) && return 0.0
    cb = cos(0.5 * beta); sb = sin(0.5 * beta)
    kmin = max(0, K - M)
    kmax = min(J + K, J - M)
    pref = sqrt(factorial(J + K) * factorial(J - K) * factorial(J + M) * factorial(J - M))
    acc = 0.0
    for k in kmin:kmax
        sgn = iseven(k) ? 1.0 : -1.0
        denom = factorial(J + K - k) * factorial(k) * factorial(M - K + k) * factorial(J - M - k)
        pow_c = 2 * J + K - M - 2 * k
        pow_s = M - K + 2 * k
        acc += (sgn / denom) * (cb^pow_c) * (sb^pow_s)
    end
    return pref * acc
end

# Match Neff's Djmkstar(2J, 2M, 2K, alpha, beta, gamma) = exp(i(M alpha + K gamma)) d^J_{MK}(beta)
@inline wigner_D_star(J::Int, M::Int, K::Int, a::Float64, b::Float64, g::Float64) =
    exp(im * (M * a + K * g)) * wigner_d(J, M, K, b)

const ZCW3_N = (1, 10, 21, 35, 44, 98, 142, 200, 301, 504, 1086)
const ZCW3_G = ((1,1,1), (1,2,4), (1,3,8), (1,11,16), (1,14,20),
                (1,16,44), (1,14,37), (1,64,94), (1,36,92), (1,77,130), (1,284,446))

function euler_grid_zcw(idx::Int)
    N = ZCW3_N[idx + 1]
    g = ZCW3_G[idx + 1]
    w = 8.0 * pi^2 / N
    pts = Vector{NTuple{4,Float64}}(undef, N)
    for i in 0:(N - 1)
        a = 2.0 * pi * mod(i * g[2], N) / N
        b = acos(clamp(1.0 - 2.0 * i * g[1] / N, -1.0, 1.0))
        gm = 2.0 * pi * mod(i * g[3], N) / N
        pts[i + 1] = (a, b, gm, w)
    end
    return pts
end

function euler_grid_product(nbeta::Int, nazimuth::Int)
    cb_pts, w_cb = gauss_legendre(nbeta)
    shift = 0.25
    da = 2.0 * pi / nazimuth
    alphas = [(i - 1 + shift) * da for i in 1:nazimuth]
    pts = Vector{NTuple{4,Float64}}(undef, nbeta * nazimuth^2)
    idx = 0
    for ib in 1:nbeta
        b = acos(clamp(cb_pts[ib], -1.0, 1.0))
        wb = w_cb[ib]
        for ia in 1:nazimuth, ig in 1:nazimuth
            idx += 1
            pts[idx] = (alphas[ia], b, alphas[ig], wb * da * da)
        end
    end
    return pts
end

function calc_amp_spectrum(inter::FMDInteraction, sd_in::FMDSlaterDet,
                           grid::Vector{NTuple{4,Float64}}, Jlist::Vector{Int};
                           thresh::Float64=1e-2, screen_tol::Float64=0.0)
    sd = normalize_wavepackets(sd_in)
    Jmax = maximum(Jlist)
    # Accumulate N^{J,pi}_{MK} and H^{J,pi}_{MK} for pi in (+1, -1)
    Nj = Dict((p, J) => zeros(ComplexF64, 2J + 1, 2J + 1) for p in (1, -1), J in Jlist)
    Hj = Dict((p, J) => zeros(ComplexF64, 2J + 1, 2J + 1) for p in (1, -1), J in Jlist)
    max_inv_res = 0.0

    for (a, b, g, w_ang) in grid
        sd_rot = rotate_sd(sd, a, b, g)
        for ip in 0:1
            sgn_p = ip == 0 ? 1 : -1
            sd_r = ip == 0 ? sd_rot : invert_sd(sd_rot)
            gaux, S = build_gaux_and_overlap(sd, sd_r)
            o, ovlap, _, ok = overlap_inv_det_equilibrated(S)
            ok || continue
            inv_res = norm(Matrix{ComplexF64}(I, sd.A, sd.A) - S * o)
            inv_res > max_inv_res && (max_inv_res = inv_res)
            obs = calc_observables_od(inter, sd, sd_r, gaux, o, ovlap; screen_tol=screen_tol)
            w_base = 0.5 * w_ang
            for J in Jlist
                pref = (2J + 1) / (8.0 * pi^2) * w_base
                for K in (-J):J, M in (-J):J
                    D = wigner_D_star(J, M, K, a, b, g)
                    wN = pref * D * obs.ovlap
                    wH = pref * D * obs.H
                    Nj[(1, J)][M + J + 1, K + J + 1] += wN
                    Hj[(1, J)][M + J + 1, K + J + 1] += wH
                    Nj[(-1, J)][M + J + 1, K + J + 1] += sgn_p * wN
                    Hj[(-1, J)][M + J + 1, K + J + 1] += sgn_p * wH
                end
            end
        end
    end

    results = []
    for p in (1, -1), J in Jlist
        Nmat = 0.5 .* (Nj[(p, J)] .+ Nj[(p, J)]')
        Hmat = 0.5 .* (Hj[(p, J)] .+ Hj[(p, J)]')
        F = svd(Nmat)
        isempty(F.S) && continue
        F.S[1] <= 1e-14 && continue
        m = count(s -> s / F.S[1] > thresh, F.S)
        m == 0 && continue
        U_m = F.U[:, 1:m]
        Vt_m = F.Vt[1:m, :]
        S_inv = Diagonal(1.0 ./ F.S[1:m])
        invNH = S_inv * (U_m' * (Hmat * Vt_m'))
        evals = sort(real.(eigvals(invNH)))
        push!(results, (J=J, parity=p, dim=m, max_norm=F.S[1], evals=evals))
    end
    return results, max_inv_res
end

# ---------------------------------------------------------------------------
# 6. A = 64 Deformed Triaxial Gaussian Slater Determinant Generator (64Ge)
# ---------------------------------------------------------------------------

function build_64ge_deformed_sd(; seed::Int=6432)::FMDSlaterDet
    # 16 alpha-like localized 4-nucleon quartets arranged on an ellipsoidal triaxial shell
    # with strongly heterogeneous Gaussian widths a_k (mimicking core vs halo/surface orbitals)
    # and distinct spinor phases to induce large condition-number skew under Euler rotations.
    wps = GaussianWP[]
    # 16 tetrahedral/shell cluster centers in fm
    centers = NTuple{3,Float64}[
        ( 0.00,  0.00,  0.00),
        ( 1.90,  0.00,  0.00), (-1.90,  0.00,  0.00),
        ( 0.00,  1.45,  0.00), ( 0.00, -1.45,  0.00),
        ( 0.00,  0.00,  1.15), ( 0.00,  0.00, -1.15),
        ( 2.35,  1.30,  0.75), (-2.35,  1.30,  0.75),
        ( 2.35, -1.30, -0.75), (-2.35, -1.30, -0.75),
        ( 1.65,  1.75, -1.25), (-1.65,  1.75, -1.25),
        ( 1.65, -1.75,  1.25), (-1.65, -1.75,  1.25),
        ( 2.95,  0.25, -0.15)
    ]
    for (ic, c) in enumerate(centers)
        # Heterogeneous width parameter a_k (fm^2): compact core vs wide surface wavepackets
        a_real = 1.45 + 0.18 * (ic - 1) + (ic > 12 ? 1.15 : 0.0)
        a_imag = 0.08 * sin(0.7 * ic)
        ak = ComplexF64(a_real, a_imag)
        # Triaxial momentum boosts p_k -> b_k = r_k + i * a_k * p_k
        px = 0.12 * cos(0.9 * ic); py = 0.09 * sin(1.1 * ic); pz = 0.06 * cos(1.3 * ic)
        b1 = ComplexF64(c[1], a_real * px)
        b2 = ComplexF64(c[2], a_real * py)
        b3 = ComplexF64(c[3], a_real * pz)
        # Deliberate row/norm skew (unnormalized spinors spanning >10^4 dynamic range,
        # matching the ill-conditioned FMD Euler regime benchmarked in fmd_equilibrated_lu.c)
        amp = exp(-0.22 * (ic - 1))
        for xi in (1, -1), spin in (1, -1)
            th = 0.35 * ic + (xi == 1 ? 0.1 : -0.2)
            chi1 = spin == 1 ? amp * exp(im * th) * (1.0 + 0.05im) : amp * 0.12 * exp(-im * th)
            chi2 = spin == 1 ? amp * 0.12 * exp(im * th) : amp * exp(-im * th) * (1.0 - 0.05im)
            push!(wps, GaussianWP(xi, chi1, chi2, ak, b1, b2, b3))
        end
    end
    @assert length(wps) == 64
    return FMDSlaterDet(64, 32, 32, wps)
end

# ---------------------------------------------------------------------------
# 7. Main Verification & Benchmark Suite
# ---------------------------------------------------------------------------

function main()
    t0 = time()
    repo_dir = "/home/goutev/repos/FMD-codes-from-T.-Neff-"
    volkov = parse_fmd_interaction(joinpath(repo_dir, "examples", "VolkovV1-M0.60.int"))
    av18   = isfile(joinpath(repo_dir, "He4.fmd")) ? true : false
    @assert av18

    println("============================================================================")
    println("Julia Clean-Room FMD + Ruiz/Sinkhorn Engine Verification Suite")
    println("Threads available: ", Threads.nthreads())
    println("============================================================================")

    # --- TEST 1: Exact Intrinsic Benchmarks vs Neff calcenergy ---
    println("\n=== Test 1: Exact Intrinsic Observables vs Neff calcenergy ===")
    sd_he4 = parse_fmd_slaterdet(joinpath(repo_dir, "He4.fmd"))
    res_he4 = calc_intrinsic_observables(volkov, sd_he4)
    # Neff calcenergy VolkovV1-M0.60 + He4.fmd:
    # H = -27.072, T_int = 50.386, T_cm = 16.795, Volkov = -78.301, Coulomb = 0.843
    @printf("  4He (VolkovV1-M0.60): H = %8.4f MeV (Neff: -27.072) | |ΔH| = %.3e\n",
            res_he4.H, abs(res_he4.H - (-27.072)))
    @printf("    T_int = %7.4f (50.386) | T_cm = %7.4f (16.795) | V_nucl = %8.4f (-78.301) | V_coul = %6.4f (0.843)\n",
            res_he4.T_int, res_he4.T_cm, res_he4.V_nucl, res_he4.V_coul)
    @assert abs(res_he4.H - (-27.072)) < 1e-3
    @assert abs(res_he4.V_nucl - (-78.301)) < 1e-3
    @assert abs(res_he4.V_coul - 0.843) < 1e-3

    sd_c12 = parse_fmd_slaterdet(joinpath(repo_dir, "examples", "C12.fmd"))
    res_c12 = calc_intrinsic_observables(volkov, sd_c12)
    # Neff calcenergy VolkovV1-M0.60 + C12.fmd:
    # H = -68.662, T_int = 206.207, T_cm = 14.342, Volkov = -282.964, Coulomb = 8.095
    @printf("  12C (VolkovV1-M0.60): H = %8.4f MeV (Neff: -68.662) | |ΔH| = %.3e\n",
            res_c12.H, abs(res_c12.H - (-68.662)))
    @printf("    T_int = %7.4f (206.207) | T_cm = %7.4f (14.342) | V_nucl = %8.4f (-282.964) | V_coul = %6.4f (8.095)\n",
            res_c12.T_int, res_c12.T_cm, res_c12.V_nucl, res_c12.V_coul)
    @printf("    kappa_raw = %.3e -> kappa_eq = %.3e | ||I - S*o||_F = %.3e\n",
            res_c12.kappa_raw, res_c12.kappa_eq, res_c12.res_inv)
    @assert abs(res_c12.H - (-68.662)) < 1e-3
    @assert abs(res_c12.T_int - 206.207) < 1e-3
    @assert abs(res_c12.T_cm - 14.342) < 1e-3
    @assert abs(res_c12.V_nucl - (-282.964)) < 1e-3
    @assert abs(res_c12.V_coul - 8.095) < 1e-3

    # Exact SO(3) invariance check of intrinsic observables under tilted rotation
    sd_c12_rot = rotate_sd(sd_c12, 0.73, 1.19, -0.41)
    res_c12_rot = calc_intrinsic_observables(volkov, sd_c12_rot)
    rot_err_int = abs(res_c12_rot.H - res_c12.H)
    @printf("  [Self-Test 1] Intrinsic SO(3) invariance: |H(rot) - H| = %.3e MeV\n", rot_err_int)
    @assert rot_err_int < 1e-12

    # --- TEST 2: 3D AMP + Parity on 12C vs Neff calcenergyproj ---
    println("\n=== Test 2: 3D Angular-Momentum & Parity Projection on 12C (10x10x10 vs Neff & 16x16x16 SO(3) check) ===")
    grid10 = euler_grid_product(10, 10)
    t_amp = @elapsed spec_c12, max_inv_c12 = calc_amp_spectrum(volkov, sd_c12, grid10, [0, 2, 3, 4]; thresh=0.01)

    neff_ref = Dict((1, 0) => -77.982, (1, 2) => -77.982 + 1.945,
                    (1, 4) => -77.982 + 7.257, (-1, 3) => -77.982 + 13.768,
                    (-1, 4) => -77.982 + 16.348)
    e0 = first(r.evals[1] for r in spec_c12 if r.J == 0 && r.parity == 1)
    n0 = first(r.max_norm for r in spec_c12 if r.J == 0 && r.parity == 1)
    @printf("  10x10x10 Runtime = %.2f s | max ||I - S*o||_F across 2000 evaluations = %.3e\n", t_amp, max_inv_c12)
    for r in spec_c12
        rel_n = r.max_norm / n0
        rel_n < 1e-3 && continue
        E_abs = r.evals[1]
        Ex = E_abs - e0
        pchar = r.parity == 1 ? '+' : '-'
        ref_str = haskey(neff_ref, (r.parity, r.J)) ? @sprintf("%.3f (|Δ|=%.3e)", neff_ref[(r.parity, r.J)], abs(E_abs - neff_ref[(r.parity, r.J)])) : "-"
        @printf("    J^pi = %d%c | norm/N0 = %.4f | E = %9.4f MeV | E_x = %7.4f MeV | Neff ref = %s\n",
                r.J, pchar, rel_n, E_abs, Ex, ref_str)
        if haskey(neff_ref, (r.parity, r.J))
            @assert abs(E_abs - neff_ref[(r.parity, r.J)]) < 1e-3
        end
    end
    @assert max_inv_c12 < 1e-12

    # Converged 16x16x16 SO(3) rotational invariance self-test
    grid16 = euler_grid_product(16, 16)
    t_amp16 = @elapsed spec16, max_inv16 = calc_amp_spectrum(volkov, sd_c12, grid16, [0, 2, 3, 4]; thresh=0.01)
    spec16_rot, _ = calc_amp_spectrum(volkov, sd_c12_rot, grid16, [0, 2, 3, 4]; thresh=0.01)
    max_so3_proj_err = 0.0
    @printf("  16x16x16 SO(3) Invariance Check (runtime = %.2f s, max ||I-So||_F = %.3e):\n", t_amp16, max_inv16)
    for (p_req, J_req) in ((1, 0), (1, 2), (1, 4), (-1, 3), (-1, 4))
        ra = first(x for x in spec16 if x.J == J_req && x.parity == p_req)
        rb = first(x for x in spec16_rot if x.J == J_req && x.parity == p_req)
        err = abs(ra.evals[1] - rb.evals[1])
        max_so3_proj_err = max(max_so3_proj_err, err)
        pchar = p_req == 1 ? '+' : '-'
        @printf("    J^pi = %d%c | E = %9.4f MeV | E(rot) = %9.4f MeV | SO(3) err = %.3e MeV\n",
                J_req, pchar, ra.evals[1], rb.evals[1], err)
    end
    e0_16 = first(x.evals[1] for x in spec16 if x.J == 0 && x.parity == 1)
    e0_16_rot = first(x.evals[1] for x in spec16_rot if x.J == 0 && x.parity == 1)
    @assert abs(e0_16 - e0_16_rot) < 1e-9
    @assert max_so3_proj_err < 1e-5

    # --- TEST 3: A = 64 (64Ge) Deformed Stress Test — Ruiz/Sinkhorn & Screening ---
    println("\n=== Test 3: A = 64 (64Ge) Deformed Wavepacket Stress Test ===")
    sd_ge64 = build_64ge_deformed_sd()
    betas = [0.0, 0.08, 0.20, 0.45, 0.85, 1.35, 1.90, 2.55, 3.05]
    max_raw_res = 0.0
    max_eq_res  = 0.0
    max_kraw    = 0.0
    max_keq     = 0.0
    println("  Euler β sweep: Raw LU vs. Phase-Preserving Ruiz/Sinkhorn LU + 2-Step Refinement (64x64):")
    for b in betas
        sd_rot = rotate_sd(sd_ge64, 0.31, b, -0.47)
        _, S = build_gaux_and_overlap(sd_ge64, sd_rot)
        Id = Matrix{ComplexF64}(I, 64, 64)
        o_raw, det_raw, ok_raw = overlap_inv_det_raw(S)
        o_eq,  det_eq, Sp, ok_eq = overlap_inv_det_equilibrated(S; sweeps=12, refine_steps=2)
        @assert ok_raw && ok_eq
        k_raw = cond(S); k_eq = cond(Sp)
        r_raw = norm(Id - S * o_raw); r_eq = norm(Id - S * o_eq)
        rel_det = abs(det_eq - det_raw) / max(abs(det_eq), 1e-300)
        max_raw_res = max(max_raw_res, r_raw)
        max_eq_res  = max(max_eq_res, r_eq)
        max_kraw    = max(max_kraw, k_raw)
        max_keq     = max(max_keq, k_eq)
        @printf("    β=%4.2f | κ(S)=%9.2e -> κ(S')=%9.2e (%5.1fx) | ||I-SX|| raw=%8.2e -> eq=%8.2e | |Δdet/det|=%8.2e\n",
                b, k_raw, k_eq, k_raw / k_eq, r_raw, r_eq, rel_det)
        @assert r_eq < 1e-11
        @assert r_eq <= r_raw + 1e-15
    end
    @assert max_keq < max_kraw / 10.0

    # Normalize wavepackets for physical 64Ge energy + overlap-screening speed test
    sd_ge64_n = normalize_wavepackets(sd_ge64)
    gaux64, S64 = build_gaux_and_overlap(sd_ge64_n, sd_ge64_n)
    o64, ovl64, _, ok64 = overlap_inv_det_equilibrated(S64)
    @assert ok64
    # Warmup
    calc_observables_od(volkov, sd_ge64_n, sd_ge64_n, gaux64, o64, ovl64; screen_tol=1e-10)
    t_exact = @elapsed r_exact = calc_observables_od(volkov, sd_ge64_n, sd_ge64_n, gaux64, o64, ovl64; screen_tol=0.0)
    t_scr10 = @elapsed r_scr10 = calc_observables_od(volkov, sd_ge64_n, sd_ge64_n, gaux64, o64, ovl64; screen_tol=1e-10)
    t_scr06 = @elapsed r_scr06 = calc_observables_od(volkov, sd_ge64_n, sd_ge64_n, gaux64, o64, ovl64; screen_tol=1e-6)
    H_ex = real(r_exact.H / ovl64)
    dH10 = abs(real(r_scr10.H / ovl64) - H_ex)
    dH06 = abs(real(r_scr06.H / ovl64) - H_ex)
    @printf("  64Ge (A=64, 64^4 = 16.8M quartets) exact: H = %.4f MeV in %.3f s (%d threads)\n",
            H_ex, t_exact, Threads.nthreads())
    @printf("    screen_tol=1e-10: %.3f s (%.2fx) | |ΔH| = %.3e MeV\n", t_scr10, t_exact / t_scr10, dH10)
    @printf("    screen_tol=1e-06: %.3f s (%.2fx) | |ΔH| = %.3e MeV\n", t_scr06, t_exact / t_scr06, dH06)
    @assert dH10 < 1e-8

    # --- TEST 4: Weyl-Heisenberg Nilradical & Cl(5,5) / Spin(5,5) / Pin^odd(5,5) ---
    println("\n=== Test 4: Weyl-Heisenberg (n+^3 = 0) & Cl(5,5) / Spin(5,5) / Pin^odd(5,5) Generators ===")
    run_weyl_pin55_verification(sd_c12)

    println("\nTotal FMD Sinkhorn benchmark runtime: ", @sprintf("%.2f s", time() - t0))
    println("ALL_FMD_SINKHORN_TESTS_PASSED")
end

# ---------------------------------------------------------------------------
# 7. Weyl-Heisenberg Nilradical (n_+^3 = 0) & Cl(5,5)/Spin(5,5)/Pin^odd(5,5)
# ---------------------------------------------------------------------------

function peirce_wh_matrix(d::NTuple{3,Float64}, v::NTuple{3,Float64}, z::Float64)::Matrix{Float64}
    X = zeros(Float64, 5, 5)
    for k in 1:3
        X[1, k + 1] = v[k]
        X[k + 1, 5] = d[k]
    end
    X[1, 5] = z
    return X
end

function build_cl55_car_generators()
    dim = 32
    c_dag = [zeros(Float64, dim, dim) for _ in 1:5]
    c_ann = [zeros(Float64, dim, dim) for _ in 1:5]
    for i in 1:5
        bit = 1 << (i - 1)
        for mask in 0:(dim - 1)
            if (mask & bit) == 0
                parity_below = count_ones(mask & (bit - 1))
                sgn = iseven(parity_below) ? 1.0 : -1.0
                c_dag[i][(mask | bit) + 1, mask + 1] = sgn
            end
        end
        c_ann[i] = Matrix(c_dag[i]')
    end
    x_quad = [c_ann[i] + c_dag[i] for i in 1:5]
    y_quad = [c_ann[i] - c_dag[i] for i in 1:5]
    Gamma = Matrix{Float64}(I, dim, dim)
    for i in 1:5
        Gamma = Gamma * (x_quad[i] * y_quad[i])
    end
    return c_ann, c_dag, x_quad, y_quad, Gamma
end

function run_weyl_pin55_verification(sd_c12::FMDSlaterDet)
    # 4A. 3-Peirce (1,3,1) Weyl-Heisenberg nilradical n_+^3 = 0 and exact quadratic exp
    d1 = (0.37, -0.52, 0.21); v1 = (0.14, 0.29, -0.18)
    d2 = (-0.41, 0.19, 0.63); v2 = (-0.23, 0.11, 0.31)
    X1 = peirce_wh_matrix(d1, v1, 0.15)
    X2 = peirce_wh_matrix(d2, v2, -0.07)
    n3_err = max(norm(X1^3), norm(X2^3))
    exp_poly(X) = Matrix{Float64}(I, 5, 5) + X + 0.5 * (X * X)
    comm(A, B) = A * B - B * A
    inv_err = norm(exp_poly(X1) * exp_poly(-X1) - Matrix{Float64}(I, 5, 5))
    bch_err = norm(exp_poly(X1) * exp_poly(X2) - exp_poly(X1 + X2 + 0.5 * comm(X1, X2)))
    @printf("  [4A] 3-Peirce (1,3,1) WH: ||X^3|| = %.3e | ||exp(X)exp(-X)-I|| = %.3e | BCH err = %.3e\n",
            n3_err, inv_err, bch_err)
    @assert n3_err == 0.0 && inv_err < 1e-15 && bch_err < 1e-15

    # Exact Weyl-Heisenberg projective phase on 12C FMD Slater determinant:
    # <boost(move(Phi,d),v) | move(boost(Phi,v),d)> / <Phi|Phi> = exp(-i M_tot (v . d))
    sd_n = normalize_wavepackets(sd_c12)
    _, S0 = build_gaux_and_overlap(sd_n, sd_n)
    _, ovl0, _, ok0 = overlap_inv_det_equilibrated(S0)
    @assert ok0
    sd_db = boost_sd(move_sd(sd_n, d1), v1)
    sd_bd = move_sd(boost_sd(sd_n, v1), d1)
    _, S_db_bd = build_gaux_and_overlap(sd_db, sd_bd)
    _, ovl_db_bd, _, ok1 = overlap_inv_det_equilibrated(S_db_bd)
    @assert ok1
    M_tot = sd_n.Z * M_PROTON + sd_n.N * M_NEUTRON
    vd = v1[1] * d1[1] + v1[2] * d1[2] + v1[3] * d1[3]
    phase_pred = exp(-im * M_tot * vd)
    phase_obs  = ovl_db_bd / ovl0
    wh_fmd_err = abs(phase_obs - phase_pred)
    @printf("  [4B] 12C FMD WH Weyl phase: |<db|bd>/<Phi|Phi> - exp(-i M_tot v.d)| = %.3e\n", wh_fmd_err)
    @assert wh_fmd_err < 1e-13

    # 4C. Cl(5,5) ~= M_32(R), so(5,5) (45 generators), Spin(5,5), and Pin^odd(5,5)
    c_ann, c_dag, xq, yq, Gamma = build_cl55_car_generators()
    Id32 = Matrix{Float64}(I, 32, 32)
    quad_err = 0.0
    for i in 1:5
        quad_err = max(quad_err, norm(xq[i]^2 - Id32), norm(yq[i]^2 + Id32))
        for j in 1:5
            quad_err = max(quad_err, norm(xq[i] * yq[j] + yq[j] * xq[i]))
            if i != j
                quad_err = max(quad_err, norm(xq[i] * xq[j] + xq[j] * xq[i]),
                                         norm(yq[i] * yq[j] + yq[j] * yq[i]))
            end
        end
    end
    gamma_sq_err = norm(Gamma^2 - Id32)
    gamma_anti_err = maximum(max(norm(Gamma * xq[i] + xq[i] * Gamma), norm(Gamma * yq[i] + yq[i] * Gamma)) for i in 1:5)

    # 45 so(5,5) generators: 25 E_ij + 10 S^+_ij + 10 S^-_ij -> 10 su(2) quasispin triples
    E_gl = [c_dag[i] * c_ann[j] - (i == j ? 0.5 * Id32 : zeros(Float64, 32, 32)) for i in 1:5, j in 1:5]
    quasispin_err = 0.0
    n_pairs = 0
    gen_even = zeros(Float64, 32, 32)
    for i in 1:5, j in (i + 1):5
        n_pairs += 1
        Sp = c_dag[i] * c_dag[j]
        Sm = c_ann[j] * c_ann[i]
        Hpair = E_gl[i, i] + E_gl[j, j]
        quasispin_err = max(quasispin_err,
                            norm(comm(Sp, Sm) - Hpair),
                            norm(comm(Hpair, Sp) - 2.0 * Sp),
                            norm(comm(Hpair, Sm) + 2.0 * Sm))
        theta = 0.13 * i - 0.07 * j
        gen_even .+= theta .* (Sp - Sm)
    end
    # Also mix particle-hole E_ij generators into Spin(5,5)
    gen_even .+= 0.19 .* (E_gl[1, 3] - E_gl[3, 1]) .+ 0.11 .* (E_gl[2, 5] - E_gl[5, 2])
    @assert n_pairs == 10
    @assert 25 + 2 * n_pairs == 45

    P_plus  = 0.5 * (Id32 + Gamma)
    P_minus = 0.5 * (Id32 - Gamma)
    U_even = exp(gen_even)
    g_odd  = xq[1] * U_even

    spin_comm_err = norm(comm(U_even, Gamma))
    spin_leak_err = norm(P_minus * U_even * P_plus)
    pin_anti_err  = norm(g_odd * Gamma + Gamma * g_odd)
    pin_stay_err  = norm(P_plus * g_odd * P_plus)

    # Check twisted adjoint Ad'_{x_1}(v) = (Gamma x_1 Gamma) v x_1^-1 on R^{5,5} basis (x_1..x_5, y_1..y_5)
    basis_10 = vcat(xq, yq)
    # Orthogonalize metric sign: <u, v>_Cl = 1/32 Tr(u v) -> +1 on x_i, -1 on y_i
    R10 = zeros(Float64, 10, 10)
    alpha_x1 = Gamma * xq[1] * Gamma
    x1_inv = xq[1] # since x_1^2 = +I
    for b in 1:10
        img = alpha_x1 * basis_10[b] * x1_inv
        for a in 1:10
            sgn_a = a <= 5 ? 1.0 : -1.0
            R10[a, b] = sgn_a * tr(basis_10[a] * img) / 32.0
        end
    end
    det_R10 = det(R10)
    ref_R10_err = norm(R10 - Diagonal(vcat([-1.0], ones(Float64, 9))))

    @printf("  [4C] Cl(5,5) ~= M32(R): quad err = %.3e | Γ^2-I = %.3e | {Γ,v} = %.3e\n",
            quad_err, gamma_sq_err, gamma_anti_err)
    @printf("       so(5,5) (25 + 10 + 10 = 45 gens): 10 su(2) quasispin err = %.3e\n", quasispin_err)
    @printf("       Spin(5,5): ||[U,Γ]|| = %.3e | ||P_- U P_+|| = %.3e (preserves 16_+ / 16_-)\n",
            spin_comm_err, spin_leak_err)
    @printf("       Pin^odd(5,5): ||{g,Γ}|| = %.3e | ||P_+ g P_+|| = %.3e (swaps 16_+ <-> 16_-) | det(Ad'_x1) = %+.1f (err=%.3e)\n",
            pin_anti_err, pin_stay_err, det_R10, ref_R10_err)

    @assert quad_err < 1e-15 && gamma_sq_err < 1e-15 && gamma_anti_err < 1e-15
    @assert quasispin_err < 1e-14
    @assert spin_comm_err < 1e-14 && spin_leak_err < 1e-14
    @assert pin_anti_err < 1e-14 && pin_stay_err < 1e-14
    @assert abs(det_R10 - (-1.0)) < 1e-14 && ref_R10_err < 1e-14
end

main()
