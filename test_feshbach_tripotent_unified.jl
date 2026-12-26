#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
"""
Black-Box Acceptance & Regression Test Suite for FeshbachTripotentUnified
========================================================================

Independently verifies:
  1. Binary-free execution of `feshbach_tripotent_unified_gb10.jl` under empty `PATH`
     (no external TALYS / GEMINI++ / CCFULL binaries or C/Fortran shared libraries).
  2. Feshbach P+Q=1 Schur complement, Bruhat horizon sign flip of det(D_PP(E)) and
     det(H_eff(E) - E I_Q), Berezinian (E_thr - E)^(-2) double-pole scaling (no sign flip),
     exact index-1 Drazin inverse equations at E = E_thr, symmetric principal-value match
     of H_eff^Drazin(E_thr), Wigner cusp sqrt(E - E_thr) slope discontinuity, and
     Hermitian shift + PSD Dicke width splitting on the 5-graded TripotentFrame.
  3. Exact 4x4 rational matrix benchmark matching `FeshbachTripotentUnifiedTheory.lean`
     (< 1e-13).
  4. `gradeP1 * gradeP1 = gradeP2` CRC closure (< 1e-13 at G_int = 1), finite-propagator
     CRC interference sensitivity, (p,d)/(d,3He) pickup reciprocity, Macfarlane-French
     sum rules (1.0, 10.0), P12 = -1.00 forcing S(3He,p) = 0.0000 at 5.669 MeV in 66As,
     0g9/2 triaxial fragmentation matching Lean rational certificates (< 5e-5),
     Coulomb Wronskian (< 1e-11), partial decay widths Gamma_{p/n} >= 0, and
     preformation probabilities P_alpha in (0, 1].
  5. Schema/content checks on `runs/feshbach_talys_adapter_64ge.inp`,
     `runs/feshbach_gemini_adapter_64ge.json`,
     `runs/feshbach_agata_cascade_adapter_64ge.json`,
     `runs/feshbach_tripotent_unified_report.txt`, and
     `runs/epistemic_compile_manifest.json`, plus Lean source certificate cross-checks.
"""

using Test
using LinearAlgebra
using Printf

BLAS.set_num_threads(1)

const GE64_DIR = @__DIR__
const RUNS_DIR = joinpath(GE64_DIR, "runs")
const SOLVER_PATH = joinpath(GE64_DIR, "scripts", "experiments", "feshbach_tripotent_unified_gb10.jl")
const REPORT_PATH = joinpath(RUNS_DIR, "feshbach_tripotent_unified_report.txt")
const TALYS_INP_PATH = joinpath(RUNS_DIR, "feshbach_talys_adapter_64ge.inp")
const GEMINI_JSON_PATH = joinpath(RUNS_DIR, "feshbach_gemini_adapter_64ge.json")
const AGATA_JSON_PATH = joinpath(RUNS_DIR, "feshbach_agata_cascade_adapter_64ge.json")
const MANIFEST_JSON_PATH = joinpath(RUNS_DIR, "epistemic_compile_manifest.json")
const LEAN_THEORY_PATH = "/home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/Nuclear/FeshbachTripotentUnifiedTheory.lean"
const LEAN_ALL_PATH = "/home/goutev/repos/info-geometry-lean-v4.36.0/lean/InfoGeometry/All.lean"

include(joinpath(GE64_DIR, "scripts", "experiments", "five_graded_bohr_mottelson_transfer_gb10.jl"))
using .FiveGradedBMTransfer

# ---------------------------------------------------------------------------
# Minimal Pure-Julia JSON Parser (zero external package / binary dependency)
# ---------------------------------------------------------------------------

function parse_json_str(src::AbstractString)
    bytes = Vector{UInt8}(src)
    n = length(bytes)
    pos = Ref(1)

    function skip_ws!()
        while pos[] <= n && bytes[pos[]] in (0x20, 0x09, 0x0a, 0x0d)
            pos[] += 1
        end
    end

    function parse_string()
        bytes[pos[]] == 0x22 || error("Expected '\"' at byte $(pos[])")
        pos[] += 1
        buf = IOBuffer()
        while pos[] <= n
            b = bytes[pos[]]
            pos[] += 1
            if b == 0x22
                return String(take!(buf))
            elseif b == 0x5c
                pos[] <= n || error("Unterminated escape in JSON string")
                esc = bytes[pos[]]
                pos[] += 1
                if esc == 0x22 || esc == 0x5c || esc == 0x2f
                    write(buf, esc)
                elseif esc == 0x62
                    write(buf, UInt8('\b'))
                elseif esc == 0x66
                    write(buf, UInt8('\f'))
                elseif esc == 0x6e
                    write(buf, UInt8('\n'))
                elseif esc == 0x72
                    write(buf, UInt8('\r'))
                elseif esc == 0x74
                    write(buf, UInt8('\t'))
                elseif esc == 0x75
                    pos[] + 3 <= n || error("Bad \\u escape")
                    cp = parse(UInt32, String(bytes[pos[]:(pos[] + 3)]); base=16)
                    pos[] += 4
                    if 0xd800 <= cp <= 0xdbff && pos[] + 5 <= n && bytes[pos[]] == 0x5c && bytes[pos[] + 1] == 0x75
                        cp2 = parse(UInt32, String(bytes[(pos[] + 2):(pos[] + 5)]); base=16)
                        pos[] += 6
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (cp2 - 0xdc00)
                    end
                    print(buf, Char(cp))
                else
                    error("Invalid JSON escape byte $esc")
                end
            else
                write(buf, b)
            end
        end
        error("Unterminated JSON string")
    end

    function parse_number()
        start = pos[]
        if bytes[pos[]] == 0x2d
            pos[] += 1
        end
        is_float = false
        while pos[] <= n && 0x30 <= bytes[pos[]] <= 0x39
            pos[] += 1
        end
        if pos[] <= n && bytes[pos[]] == 0x2e
            is_float = true
            pos[] += 1
            while pos[] <= n && 0x30 <= bytes[pos[]] <= 0x39
                pos[] += 1
            end
        end
        if pos[] <= n && bytes[pos[]] in (0x65, 0x45)
            is_float = true
            pos[] += 1
            if pos[] <= n && bytes[pos[]] in (0x2b, 0x2d)
                pos[] += 1
            end
            while pos[] <= n && 0x30 <= bytes[pos[]] <= 0x39
                pos[] += 1
            end
        end
        num_str = String(bytes[start:(pos[] - 1)])
        return is_float ? parse(Float64, num_str) : parse(Int64, num_str)
    end

    function parse_value()
        skip_ws!()
        pos[] <= n || error("Unexpected EOF in JSON")
        b = bytes[pos[]]
        if b == 0x7b # '{'
            pos[] += 1
            skip_ws!()
            obj = Dict{String, Any}()
            if pos[] <= n && bytes[pos[]] == 0x7d
                pos[] += 1
                return obj
            end
            while true
                skip_ws!()
                k = parse_string()
                skip_ws!()
                bytes[pos[]] == 0x3a || error("Expected ':' after JSON key '$k'")
                pos[] += 1
                obj[k] = parse_value()
                skip_ws!()
                if bytes[pos[]] == 0x2c
                    pos[] += 1
                elseif bytes[pos[]] == 0x7d
                    pos[] += 1
                    return obj
                else
                    error("Expected ',' or '}' in JSON object at byte $(pos[])")
                end
            end
        elseif b == 0x5b # '['
            pos[] += 1
            skip_ws!()
            arr = Any[]
            if pos[] <= n && bytes[pos[]] == 0x5d
                pos[] += 1
                return arr
            end
            while true
                push!(arr, parse_value())
                skip_ws!()
                if bytes[pos[]] == 0x2c
                    pos[] += 1
                elseif bytes[pos[]] == 0x5d
                    pos[] += 1
                    return arr
                else
                    error("Expected ',' or ']' in JSON array at byte $(pos[])")
                end
            end
        elseif b == 0x22
            return parse_string()
        elseif b == 0x74 && pos[] + 3 <= n && String(bytes[pos[]:(pos[] + 3)]) == "true"
            pos[] += 4
            return true
        elseif b == 0x66 && pos[] + 4 <= n && String(bytes[pos[]:(pos[] + 4)]) == "false"
            pos[] += 5
            return false
        elseif b == 0x6e && pos[] + 3 <= n && String(bytes[pos[]:(pos[] + 3)]) == "null"
            pos[] += 4
            return nothing
        else
            return parse_number()
        end
    end

    val = parse_value()
    skip_ws!()
    pos[] == n + 1 || error("Trailing characters in JSON at byte $(pos[])")
    return val
end

function find_json_values(obj, key::String, out::Vector{Any}=Any[])
    if obj isa Dict
        for (k, v) in obj
            if k == key
                push!(out, v)
            end
            find_json_values(v, key, out)
        end
    elseif obj isa Vector
        for v in obj
            find_json_values(v, key, out)
        end
    end
    return out
end

function collect_numeric_leaves(obj, out::Vector{Float64}=Float64[])
    if obj isa Number && !(obj isa Bool)
        push!(out, Float64(obj))
    elseif obj isa Dict
        for v in values(obj)
            collect_numeric_leaves(v, out)
        end
    elseif obj isa Vector
        for v in obj
            collect_numeric_leaves(v, out)
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# Independent Pure-Julia Coulomb Wavefunction Evaluator (Steed / Lentz / RK)
# ---------------------------------------------------------------------------

function coulomb_sigma_l(l::Int, eta::Float64)
    eta == 0.0 && return 0.0
    N = 40
    z = ComplexF64(l + 1 + N, eta)
    im_lg = imag((z - 0.5) * log(z) - z + 0.5 * log(2π) +
                 1.0 / (12.0 * z) - 1.0 / (360.0 * z^3) + 1.0 / (1260.0 * z^5))
    for k in 0:(N - 1)
        im_lg -= angle(ComplexF64(l + 1 + k, eta))
    end
    return im_lg
end

function coulomb_wronskian_test_values(eta::Float64, l::Int, rho::Float64)
    # Independent pure-Julia Coulomb ODE integrator from asymptotic Hankel expansion
    rho_asym = max(45.0, 3.0 * eta + 25.0, rho + 15.0)
    sigma_l = coulomb_sigma_l(l, eta)
    # Compute G + iF via asymptotic series for H+(eta, rho_asym) = G + i F
    theta = rho_asym - eta * log(2.0 * rho_asym) - 0.5 * l * pi + sigma_l
    f_re, f_im = 1.0, 0.0
    q_re, q_im = 1.0 - eta / rho_asym, 0.0
    p_re, p_im = 1.0, 0.0
    for k in 0:30
        a_re = Float64(k)
        a_im = eta
        # (k + i*eta + l + 1)(k + i*eta - l) / (2*(k+1)*rho_asym) * (-i)
        c1_re = a_re + l + 1.0
        c1_im = a_im
        c2_re = a_re - l
        c2_im = a_im
        num_re = c1_re * c2_re - c1_im * c2_im
        num_im = c1_re * c2_im + c1_im * c2_re
        denom = 2.0 * Float64(k + 1) * rho_asym
        # multiply by -i / denom: (x + i y) * (-i) = y - i x
        fac_re = num_im / denom
        fac_im = -num_re / denom
        np_re = p_re * fac_re - p_im * fac_im
        np_im = p_re * fac_im + p_im * fac_re
        if hypot(np_re, np_im) < 1e-16
            break
        end
        p_re, p_im = np_re, np_im
        f_re += p_re
        f_im += p_im
        # derivative contribution for H+' / H+
        # term_q = p_k * (1 - eta/rho_asym + i*(k+1)/rho_asym)
        t_re = 1.0 - eta / rho_asym
        t_im = Float64(k + 1) / rho_asym
        q_re += p_re * t_re - p_im * t_im
        q_im += p_re * t_im + p_im * t_re
    end
    ei_re = cos(theta)
    ei_im = sin(theta)
    # H+ = exp(i*theta) * f
    Hp_re = ei_re * f_re - ei_im * f_im
    Hp_im = ei_re * f_im + ei_im * f_re
    # H+' = i * exp(i*theta) * q = (-ei_im + i*ei_re) * q
    dHp_re = -ei_im * q_re - ei_re * q_im
    dHp_im = ei_re * q_re - ei_im * q_im

    # Integrate d^2 y / dr^2 = (2*eta/r + l*(l+1)/r^2 - 1) * y backward to rho using RK4
    y = ComplexF64(Hp_re, Hp_im)
    dy = ComplexF64(dHp_re, dHp_im)
    nsteps = max(8000, ceil(Int, 500 * (rho_asym - rho)))
    h = (rho - rho_asym) / nsteps
    r = rho_asym
    @inline coul_k(rv) = (2.0 * eta / rv + l * (l + 1) / (rv * rv) - 1.0)
    for _ in 1:nsteps
        k1_y = dy
        k1_dy = coul_k(r) * y
        rm = r + 0.5 * h
        km = coul_k(rm)
        k2_y = dy + 0.5 * h * k1_dy
        k2_dy = km * (y + 0.5 * h * k1_y)
        k3_y = dy + 0.5 * h * k2_dy
        k3_dy = km * (y + 0.5 * h * k2_y)
        rn = r + h
        k4_y = dy + h * k3_dy
        k4_dy = coul_k(rn) * (y + h * k3_y)
        y += (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
        dy += (h / 6.0) * (k1_dy + 2.0 * k2_dy + 2.0 * k3_dy + k4_dy)
        r = rn
    end
    G = real(y)
    F = imag(y)
    Gp = real(dy)
    Fp = imag(dy)
    return (F=F, G=G, Fp=Fp, Gp=Gp, wronskian = Fp * G - F * Gp)
end

# ---------------------------------------------------------------------------
# Acceptance Test Suite
# ---------------------------------------------------------------------------

@testset "FeshbachTripotentUnified Black-Box Acceptance Suite" begin

    # =======================================================================
    # 1. Binary-Free Execution (Zero TALYS / GEMINI++ / CCFULL Binaries)
    # =======================================================================
    @testset "1. Binary-Free Execution with Empty PATH" begin
        @test isfile(SOLVER_PATH)
        src_txt = read(SOLVER_PATH, String)
        # Verify no calls to external reaction-code executables or C/Fortran shared libraries
        @test !occursin("libgemini", src_txt)
        @test !occursin("dlopen", src_txt)
        @test !occursin(r"\bccall\s*\(", src_txt)
        @test !occursin(r"run\s*\(\s*`[^`]*(talys|gemini|ccfull)", lowercase(src_txt))

        julia_exe = first(Base.julia_cmd())
        cmd = `$julia_exe --project=$GE64_DIR $SOLVER_PATH`
        out_buf = IOBuffer()
        err_buf = IOBuffer()
        ok = withenv("PATH" => "") do
            proc = run(pipeline(ignorestatus(cmd), stdout=out_buf, stderr=err_buf); wait=true)
            return proc.exitcode == 0
        end
        err_str = String(take!(err_buf))
        @test ok || (@warn "Subprocess stderr" err_str; false)
        @test ok
        stdout_str = String(take!(out_buf))
        @test occursin("ALL_FESHBACH_TRIPOTENT_UNIFIED_CHECKS_PASSED", stdout_str)
    end

    # =======================================================================
    # 2. Feshbach P+Q=1 Schur Complement, Bruhat Horizon, Berezinian & Drazin
    # =======================================================================
    @testset "2. Schur Complement, Bruhat Horizon, Berezinian Double Pole, Drazin & Wigner Cusp" begin
        # Exact 4x4 rational matrix benchmark matching Lean 4 certificate:
        # H_QQ = diag(1, 3), H_QP = diag(1, 0.5), H_PP = diag(2, 5), E_thr = 2.0
        H_QQ = [1.0 0.0; 0.0 3.0]
        H_QP = [1.0 0.0; 0.0 0.5]
        H_PQ = Matrix(H_QP')
        H_PP = [2.0 0.0; 0.0 5.0]
        H_tot = [H_QQ H_QP; H_PQ H_PP]
        IQ = Matrix{Float64}(I, 2, 2)
        IP = Matrix{Float64}(I, 2, 2)
        I4 = Matrix{Float64}(I, 4, 4)
        E_thr = 2.0

        # Exact rational check away from threshold (e.g. E = 0, 1, 3/2, 5/2, 4)
        for E in (0.0, 1.0, 1.5, 2.5, 4.0)
            D_PP = H_PP - E * IP
            H_eff = H_QQ - H_QP * inv(D_PP) * H_PQ
            M_E = H_tot - E * I4
            det_M = det(M_E)
            det_schur = det(H_eff - E * IQ) * det(D_PP)
            ber = det(H_eff - E * IQ) / det(D_PP)
            @test abs(det_M - det_schur) < 1e-13
            @test abs(ber * det(D_PP)^2 - det_M) < 1e-13
        end

        # Exact rational cross-check at E = 1 (H_eff(1) = diag(0, 3 - 1/16) = diag(0, 47/16))
        H_eff_1 = H_QQ - H_QP * inv(H_PP - 1.0 * IP) * H_PQ
        @test maximum(abs, H_eff_1 - [0.0 0.0; 0.0 (47.0 / 16.0)]) < 1e-13

        # Sign flip of det(D_PP(E)) and det(H_eff(E) - E I_Q) across simple threshold E_thr = 2.0,
        # alongside (E_thr - E)^(-2) Berezinian double-pole scaling (NO sign flip of Ber).
        deltas = [1e-1, 1e-2, 1e-3, 1e-4]
        M_thr = H_tot - E_thr * I4
        det_M_thr = det(M_thr)  # exact value = -11/4
        @test abs(det_M_thr - (-11.0 / 4.0)) < 1e-13
        # d/dE det(D_PP) at E_thr = 2 is -(5 - 2) = -3, so (det D_PP)^2 ~ 9 (E_thr - E)^2
        ber_asym_coeff = det_M_thr / 9.0  # -11/36

        for d in deltas
            E_minus = E_thr - d
            E_plus  = E_thr + d
            D_m = H_PP - E_minus * IP
            D_p = H_PP - E_plus * IP
            H_eff_m = H_QQ - H_QP * inv(D_m) * H_PQ
            H_eff_p = H_QQ - H_QP * inv(D_p) * H_PQ

            det_P_m = det(D_m)
            det_P_p = det(D_p)
            det_S_m = det(H_eff_m - E_minus * IQ)
            det_S_p = det(H_eff_p - E_plus * IQ)
            ber_m = det_S_m / det_P_m
            ber_p = det_S_p / det_P_p

            # Both det(D_PP) and det(H_eff - E I_Q) flip sign across E_thr
            @test det_P_m * det_P_p < 0.0
            @test det_S_m * det_S_p < 0.0
            # Berezinian has NO sign flip across E_thr and scales as (E_thr - E)^(-2)
            @test ber_m * ber_p > 0.0
            @test abs(ber_m * d^2 - ber_asym_coeff) < 5.0 * d
            @test abs(ber_p * d^2 - ber_asym_coeff) < 5.0 * d
        end

        # Exact index-1 Drazin inverse at E = E_thr = 2.0
        D_thr = H_PP - E_thr * IP
        D_thr_D = [0.0 0.0; 0.0 (1.0 / 3.0)]
        @test abs(det(D_thr)) < 1e-14
        @test norm(D_thr * D_thr_D * D_thr - D_thr) < 1e-13
        @test norm(D_thr_D * D_thr * D_thr_D - D_thr_D) < 1e-13
        @test norm(D_thr * D_thr_D - D_thr_D * D_thr) < 1e-13

        Pi_open = D_thr * D_thr_D
        Pi_thr = IP - Pi_open
        @test norm(Pi_open * Pi_open - Pi_open) < 1e-13
        @test norm(Pi_thr * Pi_thr - Pi_thr) < 1e-13
        @test norm(Pi_open * Pi_thr) < 1e-13
        @test norm(Pi_thr * Pi_open) < 1e-13
        @test norm(D_thr * Pi_thr) < 1e-13

        H_eff_drazin = H_QQ - H_QP * D_thr_D * H_PQ
        # Exact rational certificate: H_eff_drazin = diag(1, 3 - (0.5)^2 / 3) = diag(1, 35/12)
        @test maximum(abs, H_eff_drazin - [1.0 0.0; 0.0 (35.0 / 12.0)]) < 1e-13

        # Symmetric principal-value limit converges to H_eff_drazin
        pv_errs = Float64[]
        for d in (1e-2, 1e-3, 1e-4, 1e-5)
            H_m = H_QQ - H_QP * inv(H_PP - (E_thr - d) * IP) * H_PQ
            H_p = H_QQ - H_QP * inv(H_PP - (E_thr + d) * IP) * H_PQ
            H_pv = 0.5 .* (H_m + H_p)
            push!(pv_errs, norm(H_pv - H_eff_drazin))
        end
        @test pv_errs[end] < 1e-10
        @test pv_errs[end] < pv_errs[1]

        # Wigner cusp sqrt(E - E_thr) slope discontinuity in channel momentum / s-wave width
        mu_p_MeV = 938.27208816 * 64.0 / 65.0
        hbarc = 197.3269804
        wigner_k(E) = E > E_thr ? sqrt(Complex(2.0 * mu_p_MeV * (E - E_thr))) / hbarc :
                                  1im * sqrt(2.0 * mu_p_MeV * (E_thr - E)) / hbarc
        for d in (1e-2, 1e-4, 1e-6)
            @test abs(real(wigner_k(E_thr - d))) < 1e-15
            @test real(wigner_k(E_thr + d)) > 0.0
        end
        # Left derivative of Re(k) is 0; right finite-difference slope diverges as d^(-1/2)
        s_left = (real(wigner_k(E_thr)) - real(wigner_k(E_thr - 1e-4))) / 1e-4
        s_right_1 = (real(wigner_k(E_thr + 1e-2)) - real(wigner_k(E_thr))) / 1e-2
        s_right_2 = (real(wigner_k(E_thr + 1e-4)) - real(wigner_k(E_thr))) / 1e-4
        @test abs(s_left) < 1e-14
        @test s_right_2 > 9.0 * s_right_1  # exact 10x scaling for 100x smaller step

        # 5-Graded TripotentFrame P+Q=1 reduction & Hermitian shift + PSD Dicke width
        # Construct an explicit 5-graded tripotent frame on R^6 (Pp=2, P0=2, Pm=2)
        Pp = Diagonal([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) |> Matrix
        P0 = Diagonal([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]) |> Matrix
        Pm = Diagonal([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]) |> Matrix
        @test norm(Pp + P0 + Pm - Matrix{Float64}(I, 6, 6)) < 1e-14
        @test norm(Pp * P0) < 1e-14 && norm(P0 * Pm) < 1e-14 && norm(Pp * Pm) < 1e-14
        Q_F = P0
        P_F = Pp + Pm
        @test norm(Q_F + P_F - Matrix{Float64}(I, 6, 6)) < 1e-14
        H6 = [4.0 0.2 0.3 0.0 0.1 0.0;
              0.2 5.0 0.0 0.4 0.0 0.1;
              0.3 0.0 1.0 0.1 0.25 0.0;
              0.0 0.4 0.1 2.2 0.0 0.35;
              0.1 0.0 0.25 0.0 3.0 0.1;
              0.0 0.1 0.0 0.35 0.1 4.5]
        HQP6 = H6[3:4, [1, 2, 5, 6]]
        HPP6 = H6[[1, 2, 5, 6], [1, 2, 5, 6]]
        HQQ6 = H6[3:4, 3:4]
        E_open, eta_open = 3.5, 0.2
        R_P = inv(ComplexF64.(HPP6) .- (E_open + im * eta_open) * Matrix{ComplexF64}(I, 4, 4))
        G_im = -0.5im .* (R_P - R_P')  # Gamma_P / 2 > 0
        Gamma_P = 2.0 .* G_im
        Gamma_Q = HQP6 * Gamma_P * HQP6'
        eigs_GP = eigvals(Hermitian(0.5 .* (Gamma_P + Gamma_P')))
        eigs_GQ = eigvals(Hermitian(0.5 .* (Gamma_Q + Gamma_Q')))
        @test minimum(eigs_GP) > 0.0
        @test minimum(eigs_GQ) >= -1e-13
        H_eff_6 = ComplexF64.(HQQ6) .- ComplexF64.(HQP6) * R_P * ComplexF64.(HQP6')
        Delta_P = 0.5 .* (R_P + R_P')
        @test norm(H_eff_6 - (ComplexF64.(HQQ6) .- ComplexF64.(HQP6) * Delta_P * ComplexF64.(HQP6') .- 0.5im .* ComplexF64.(Gamma_Q))) < 1e-13
    end

    # =======================================================================
    # 3. Reaction Channels, CRC Closure, Sum Rules, Selection Rules & Lean Bridge
    # =======================================================================
    @testset "3. CRC Closure, Pickup Reciprocity, Sum Rules, P12 & Lean Certificates" begin
        pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)
        s0_core = solve_grade_m2_core(0, pGe)
        s2_core = solve_grade_m2_core(2, pGe)
        s92_m1  = solve_grade_pm1_oddA(4.5, -1, pGe)
        tr_0_to_92 = transfer_gradeP1_m2_to_m1(s0_core, 1, s92_m1)

        # Macfarlane-French sum rules: sum S(0+ -> 9/2+) == 1.0, sum G(2+ -> I_f) == 10.0
        @test abs(sum(tr_0_to_92.S_fac) - 1.0) < 1e-13
        sum_G_2 = sum(
            sum(transfer_gradeP1_m2_to_m1(s2_core, 1, solve_grade_pm1_oddA(If, -1, pGe)).G_str)
            for If in 2.5:1.0:6.5
        )
        @test abs(sum_G_2 - 10.0) < 1e-12

        # Detailed-balance pickup reciprocity (p,d)/(d,3He):
        # A_pick(I_f -> I_i) = sqrt((2I_f+1)/(2I_i+1)) * A_str(I_i -> I_f)
        # => (2I_i+1) S_pick = (2I_f+1) S_str = G_str
        Ii, If = 0.0, 4.5
        A_str = tr_0_to_92.amps
        A_pick = sqrt((2 * If + 1) / (2 * Ii + 1)) .* A_str
        S_pick = abs2.(A_pick)
        @test maximum(abs, (2 * Ii + 1) .* S_pick .- (2 * If + 1) .* tr_0_to_92.S_fac) < 1e-13
        @test maximum(abs, (2 * Ii + 1) .* S_pick .- tr_0_to_92.G_str) < 1e-13

        # gradeP1 * gradeP1 = gradeP2 CRC closure (< 1e-13 at G_int = 1)
        s0_ge66 = solve_grade_0_exact(0, pGe; channel = :pair_T1)
        tr_m1_to_ge66 = transfer_gradeP1_m1_to_0(s92_m1, s0_ge66)
        tr_p2_ge66    = transfer_gradeP2_direct(s0_core, 1, s0_ge66, 0)
        seq_ge66_id   = tr_m1_to_ge66.amps * tr_0_to_92.amps
        @test maximum(abs, seq_ge66_id .- tr_p2_ge66.amps) < 1e-13

        s9_as66 = solve_grade_0_exact(9, pGe; channel = :np_T0)
        tr_m1_to_as66 = transfer_gradeP1_m1_to_0(s92_m1, s9_as66)
        tr_p2_as66    = transfer_gradeP2_direct(s0_core, 1, s9_as66, 9)
        seq_as66_id   = tr_m1_to_as66.amps * tr_0_to_92.amps
        @test maximum(abs, seq_as66_id .- tr_p2_as66.amps) < 1e-13

        # Finite-propagator CRC interference sensitivity:
        # G_int,m(E) = w_CRC / (E - E_m + i*Gamma_m/2)
        E_m = s92_m1.energies .- s92_m1.energies[1]
        Gamma_m = fill(0.35, length(E_m))
        crc_amp(E, w) = tr_p2_as66.amps .+ tr_m1_to_as66.amps * ((w ./ (E .- E_m .+ 0.5im .* Gamma_m)) .* tr_0_to_92.amps)
        crc_interf(E, w) = 2.0 .* real.(conj.(tr_p2_as66.amps) .* (tr_m1_to_as66.amps * ((w ./ (E .- E_m .+ 0.5im .* Gamma_m)) .* tr_0_to_92.amps)))

        A_pos = crc_amp(2.8, +0.8)
        A_neg = crc_amp(2.8, -0.8)
        I_pos = crc_interf(2.8, +0.8)
        I_neg = crc_interf(2.8, -0.8)
        # Reversing propagator phase w -> -w reverses constructive/destructive interference sign
        @test maximum(abs, I_pos .+ I_neg) < 1e-13
        @test abs(I_pos[1]) > 1e-3
        @test abs(abs2(A_pos[1]) - abs2(A_neg[1])) > 1e-3
        # Energy sensitivity across intermediate doorway threshold
        @test norm(crc_amp(1.5, +0.8) - crc_amp(4.0, +0.8)) > 1e-2

        # P12 = -1.00 selection rule at 5.669 MeV (n=4, T=1) in 66As(9+)
        Ex_as66 = s9_as66.energies[1:4] .- s9_as66.energies[1]
        P12_as66 = [exchange_parity(s9_as66, n) for n in 1:4]
        S_as66 = tr_p2_as66.S_fac[1:4]
        @test abs(Ex_as66[4] - 5.669) < 5e-4
        @test abs(P12_as66[4] - (-1.0)) < 1e-12
        @test abs(S_as66[4]) < 1e-12
        @test all(P12_as66[1:3] .> 0.999999)

        # Cross-check exact rational certificates against FeshbachTripotentUnifiedTheory.lean
        @test isfile(LEAN_THEORY_PATH)
        lean_src = read(LEAN_THEORY_PATH, String)
        @test isfile(LEAN_ALL_PATH)
        all_lean_lines = [strip(l) for l in readlines(LEAN_ALL_PATH) if startswith(strip(l), "import ")]
        @test count(==("import InfoGeometry.Nuclear.FeshbachTripotentUnifiedTheory"), all_lean_lines) == 1

        # 0g9/2 triaxial fragmentation (65Ge 9/2+_{1..4}) & 66As (9+_{1..4}) Lean certificates
        Ex_ge65 = s92_m1.energies[1:4] .- s92_m1.energies[1]
        S_ge65  = tr_0_to_92.S_fac[1:4]
        ge65_S_cert = [4531 // 10000, 4 // 10000, 3525 // 10000, 208 // 10000]
        ge65_E_cert = [0 // 1000, 2601 // 1000, 3239 // 1000, 5471 // 1000]
        as66_S_cert = [3111 // 10000, 117 // 10000, 3405 // 10000, 0 // 1]
        as66_E_cert = [0 // 1000, 3865 // 1000, 4577 // 1000, 5669 // 1000]

        for i in 1:4
            @test abs(S_ge65[i] - Float64(ge65_S_cert[i])) < 5e-5
            @test abs(Ex_ge65[i] - Float64(ge65_E_cert[i])) < 5e-4
            @test abs(S_as66[i] - Float64(as66_S_cert[i])) < 5e-5
            @test abs(Ex_as66[i] - Float64(as66_E_cert[i])) < 5e-4
        end

        # Verify Lean file explicitly certifies these exact rationals
        for tok in ("4531", "3525", "208", "3111", "117", "3405", "5669")
            @test occursin(tok, lean_src)
        end

        # 66Ge(0+) (t,p) physical states (P12 = -1, T=1)
        ge66_phys = [n for n in 1:length(s0_ge66.energies) if exchange_parity(s0_ge66, n) < -0.5]
        S_tp_phys = [tr_p2_ge66.S_fac[n] for n in ge66_phys[1:4]]
        for (got, ref) in zip(S_tp_phys, (0.4614, 0.3142, 0.0003, 0.1241))
            @test abs(got - ref) < 5e-5
        end
    end

    # =======================================================================
    # 4. Coulomb Wronskian, Partial Widths, & Preformation Bounds
    # =======================================================================
    @testset "4. Coulomb Wronskian < 1e-11, Partial Widths >= 0, Preformation P_alpha in (0, 1]" begin
        for (eta, l, rho) in ((1.2, 0, 5.5), (2.8, 2, 7.0), (4.5, 4, 9.0))
            cw = coulomb_wronskian_test_values(eta, l, rho)
            @test abs(cw.wronskian - 1.0) < 1e-11
            P_l = rho / (cw.F^2 + cw.G^2)
            @test P_l > 0.0 && isfinite(P_l)
        end

        # Check FeshbachTripotentUnified module directly via exported API
        include(SOLVER_PATH)
        @test isdefined(Main, :FeshbachTripotentUnified)

        # 4a. Direct API vs independent Schur / Berezinian / Drazin reference
        H_QQ4 = [1.0 0.0; 0.0 3.0]
        H_QP4 = [1.0 0.0; 0.0 0.5]
        H_PQ4 = Matrix(H_QP4')
        H_PP4 = [2.0 0.0; 0.0 5.0]
        Heff_mod = FeshbachTripotentUnified.feshbach_effective_H(H_QQ4, H_QP4, H_PQ4, H_PP4, 1.5)
        Heff_ref = H_QQ4 - H_QP4 * inv(H_PP4 - 1.5 * Matrix{Float64}(I, 2, 2)) * H_PQ4
        @test norm(Heff_mod - Heff_ref) < 1e-13
        ber_mod = FeshbachTripotentUnified.berezinian_M(H_QQ4, H_QP4, H_PQ4, H_PP4, 1.5)
        ber_ref = det(Heff_ref - 1.5 * Matrix{Float64}(I, 2, 2)) / det(H_PP4 - 1.5 * Matrix{Float64}(I, 2, 2))
        @test abs(ber_mod - ber_ref) < 1e-13
        D_thr4 = H_PP4 - 2.0 * Matrix{Float64}(I, 2, 2)
        Dd_mod = FeshbachTripotentUnified.drazin_inverse_index1(D_thr4)
        @test norm(Dd_mod - [0.0 0.0; 0.0 (1.0 / 3.0)]) < 1e-13
        # Non-symmetric index-1 matrix check
        A_ns = [0.0 1.0; 0.0 2.0]
        A_ns_D = FeshbachTripotentUnified.drazin_inverse_index1(A_ns)
        @test norm(A_ns * A_ns_D * A_ns - A_ns) < 1e-12
        @test norm(A_ns_D * A_ns * A_ns_D - A_ns_D) < 1e-12
        @test norm(A_ns * A_ns_D - A_ns_D * A_ns) < 1e-12
        dz_mod = FeshbachTripotentUnified.feshbach_effective_H_drazin(H_QQ4, H_QP4, H_PQ4, H_PP4, 2.0)
        @test norm(dz_mod.H_eff_drazin - [1.0 0.0; 0.0 (35.0 / 12.0)]) < 1e-13

        # 4b. Direct API vs independent pure-Julia Coulomb RK4 evaluator & partial width
        for (eta, l, rho) in ((1.2, 0, 5.5), (2.8, 2, 7.0), (4.5, 4, 9.0))
            cw = coulomb_wronskian_test_values(eta, l, rho)
            F, Fp, G, Gp = FeshbachTripotentUnified.coulomb_FG(l, eta, rho)
            @test abs(Fp * G - F * Gp - 1.0) < 1e-11
            @test abs(F - cw.F) < 1e-10
            @test abs(G - cw.G) < 1e-10
        end
        wp = FeshbachTripotentUnified.partial_decay_width(8.5, 4, 0.4531; Z1=1, Z2=32, A1=1, A2=64)
        wn = FeshbachTripotentUnified.partial_decay_width(8.5, 4, 0.4531; Z1=0, Z2=32, A1=1, A2=64)
        @test wp.Gamma_MeV >= 0.0 && isfinite(wp.Gamma_MeV) && wp.wronskian_err < 1e-11
        @test wn.Gamma_MeV >= 0.0 && isfinite(wn.Gamma_MeV) && wn.wronskian_err < 1e-11
        @test abs(wp.Gamma_MeV - 2.0 * wp.P_l * wp.gamma_W_sq * 0.4531) < 1e-13
        @test abs(wn.Gamma_MeV - 2.0 * wn.P_l * wn.gamma_W_sq * 0.4531) < 1e-13

        # 4c. Direct API CRC/CCBA & gradeP2 alpha preformation vs independent reference
        pGe = CorePatchParams("64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)
        s0_core = solve_grade_m2_core(0, pGe)
        s92_m1  = solve_grade_pm1_oddA(4.5, -1, pGe)
        s0_ge66 = solve_grade_0_exact(0, pGe; channel = :pair_T1)
        s9_as66 = solve_grade_0_exact(9, pGe; channel = :np_T0)
        tr_dp   = transfer_gradeP1_m2_to_m1(s0_core, 1, s92_m1)
        tr_m1_as = transfer_gradeP1_m1_to_0(s92_m1, s9_as66)
        tr_p2_as = transfer_gradeP2_direct(s0_core, 1, s9_as66, 9)
        E_m = s92_m1.energies .- s92_m1.energies[1]
        Gamma_m = fill(0.35, length(E_m))
        crc_mod = FeshbachTripotentUnified.compute_crc_ccba_amplitude(
            tr_p2_as.amps[1], tr_dp.amps, tr_m1_as.amps[1, :], E_m, Gamma_m, 2.5; w_CRC=0.8)
        A_seq_ref = sum(tr_m1_as.amps[1, m] * (0.8 / ComplexF64(2.5 - E_m[m], 0.5 * Gamma_m[m])) * tr_dp.amps[m]
                        for m in eachindex(E_m))
        @test abs(crc_mod.A_seq - A_seq_ref) < 1e-13
        @test abs(crc_mod.A_crc - (tr_p2_as.amps[1] + A_seq_ref)) < 1e-13
        @test abs(crc_mod.prob_total - (crc_mod.prob_direct + crc_mod.prob_seq + crc_mod.I_int)) < 1e-13

        tr_p2_ge = transfer_gradeP2_direct(s0_core, 1, s0_ge66, 0)
        ge66_phys = [n for n in 1:length(s0_ge66.energies) if exchange_parity(s0_ge66, n) < -0.5]
        S_tp_phys = [tr_p2_ge.S_fac[n] for n in ge66_phys]
        pGe_mod = FeshbachTripotentUnified.FiveGradedBMTransfer.CorePatchParams(
            "64Ge_patch", 64, 0.0744, 25.9, 132.0, 4.5, 0.11, 0.25, 1.80, 54.0, 0.45, 3.5)
        alpha_mod = FeshbachTripotentUnified.compute_alpha_preformation(pGe_mod, S_tp_phys)
        @test 0.0 < alpha_mod.P_alpha <= 1.0
        @test abs(alpha_mod.P_alpha - alpha_mod.P_pp_T1 * alpha_mod.P_nn_T1 * alpha_mod.O_shape_sq) < 1e-14

        res4 = FeshbachTripotentUnified.verify_4x4_rational_bruhat_drazin()
        @test res4.max_det_err < 1e-13 && res4.drazin_exact_err < 1e-13 && res4.pv_match_err < 1e-13
        res_cusp = FeshbachTripotentUnified.verify_wigner_cusp()
        @test res_cusp.cusp_rel_err < 1e-12 && res_cusp.slope_jumps[end] > 10.0 * res_cusp.slope_jumps[1]

        # Verify report tokens & numerical bounds in runs/feshbach_tripotent_unified_report.txt
        @test isfile(REPORT_PATH)
        rep = read(REPORT_PATH, String)
        @test occursin("ALL_FESHBACH_TRIPOTENT_UNIFIED_CHECKS_PASSED", rep)
        @test occursin(r"Runtime:\s*[0-9.]+\s*s"i, rep)
    end

    # =======================================================================
    # 5. Generated Adapters & Epistemic Compile Manifest Schema Validation
    # =======================================================================
    @testset "5. Adapter Schemas & Epistemic Compile Manifest" begin
        # 5a. TALYS input deck
        @test isfile(TALYS_INP_PATH)
        talys_txt = read(TALYS_INP_PATH, String)
        @test !isempty(strip(talys_txt))
        talys_low = lowercase(talys_txt)
        for kw in ("projectile", "element", "mass", "energy")
            @test occursin(kw, talys_low)
        end

        # 5b. GEMINI++ JSON adapter
        @test isfile(GEMINI_JSON_PATH)
        gemini = parse_json_str(read(GEMINI_JSON_PATH, String))
        @test gemini isa Dict
        z_vals = find_json_values(gemini, "Z_cn")
        a_vals = find_json_values(gemini, "A_cn")
        ex_vals = find_json_values(gemini, "Ex_cn_MeV")
        @test !isempty(z_vals) && any(==(36), z_vals)
        @test !isempty(a_vals) && any(==(72), a_vals)
        @test !isempty(ex_vals) && all(x -> x isa Number && x > 0.0, ex_vals)

        pa_vals = collect_numeric_leaves(find_json_values(gemini, "P_alpha"))
        @test !isempty(pa_vals) && all(p -> 0.0 < p <= 1.0, pa_vals)
        # Strict non-empty schema & non-negativity checks on GEMINI++ channels
        gamma_vals = collect_numeric_leaves(find_json_values(gemini, "Gamma_MeV"))
        tl_vals = collect_numeric_leaves(find_json_values(gemini, "T_l"))
        br_vals = collect_numeric_leaves(find_json_values(gemini, "branching_ratio"))
        tot_br = collect_numeric_leaves(find_json_values(gemini, "total_branching_sum"))
        @test length(gamma_vals) == 3 && all(v -> isfinite(v) && v >= 0.0, gamma_vals)
        @test length(tl_vals) == 3 && all(v -> isfinite(v) && 0.0 <= v <= 1.0, tl_vals)
        @test length(br_vals) == 3 && all(v -> isfinite(v) && v >= 0.0, br_vals)
        @test abs(sum(br_vals) - 1.0) < 1e-6
        @test !isempty(tot_br) && abs(tot_br[1] - 1.0) < 1e-6

        # 5c. AGATA cascade JSON adapter
        @test isfile(AGATA_JSON_PATH)
        agata = parse_json_str(read(AGATA_JSON_PATH, String))
        @test agata isa Dict
        @test !isempty(agata)
        agata_nums = collect_numeric_leaves(agata)
        @test all(isfinite, agata_nums)
        ge65_ag = agata["ge65_9half_plus_fragmentation"]
        as66_ag = agata["as66_9plus_selection_levels"]
        ge66_ag = agata["ge66_0plus_pair_levels"]
        crc_ag  = agata["crc_ccba_coherence"]
        @test length(ge65_ag) == 4 && all(l -> l["Gamma_p_MeV"] >= 0.0 && l["Gamma_n_MeV"] >= 0.0, ge65_ag)
        @test length(as66_ag) == 4 && as66_ag[4]["P12"] == -1 && as66_ag[4]["S_3Hep"] < 1e-12
        @test length(ge66_ag) == 4 && all(l -> l["P12"] == -1, ge66_ag)
        @test crc_ag["closure_err_tp"] < 1e-13 && crc_ag["closure_err_3hep"] < 1e-13

        # 5d. epistemic_compile_manifest.json
        @test isfile(MANIFEST_JSON_PATH)
        manifest = parse_json_str(read(MANIFEST_JSON_PATH, String))
        @test manifest["overall_status"] == "PASS"
        @test manifest["all_lean_dup_count"] == 0
        @test isempty(manifest["hard_failures"])

        julia_reports = manifest["julia_reports"]
        ftu_reports = [r for r in julia_reports if r["name"] == "feshbach_tripotent_unified"]
        @test length(ftu_reports) == 1
        @test ftu_reports[1]["status"] == "PASS"

        # Verify Lean module is registered and PASS in manifest
        lean_rows = Any[]
        for (_, rows) in manifest["lanes"]
            append!(lean_rows, rows)
        end
        ftu_lean = [r for r in lean_rows if r["module"] == "InfoGeometry.Nuclear.FeshbachTripotentUnifiedTheory"]
        @test length(ftu_lean) == 1
        @test ftu_lean[1]["status"] == "PASS"
        @test ftu_lean[1]["in_All_lean"] == true
        @test ftu_lean[1]["olean_fresh"] == true
        @test isempty(ftu_lean[1]["bad_tokens"])
    end
end
