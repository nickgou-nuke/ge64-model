#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
tests/test_r4_berggren_gamow.jl
===============================
Acceptance & physics verification suite for R4: BerggrenGamow.jl.
=#

using Test
using LinearAlgebra

if !isdefined(@__MODULE__, :BerggrenGamow)
    include(joinpath(@__DIR__, "..", "src", "Continuum", "BerggrenGamow.jl"))
end
using .BerggrenGamow

# Independent real-axis Woods-Saxon Numerov bound-state solver (no Siegert/Hankel code shared)
function independent_real_numerov_bound(V_fn, l::Int, mu_mass::Float64,
                                          E_lo::Float64, E_hi::Float64;
                                          R_max::Float64=36.0, dr::Float64=0.02)::Float64
    hbar2_2mu = (197.3269804^2) / (2.0 * mu_mass)
    inv_h2_2mu = 1.0 / hbar2_2mu
    N = round(Int, R_max / dr)
    h = R_max / N
    r = [i * h for i in 0:N]
    ll1 = Float64(l * (l + 1))
    m_idx = round(Int, 4.0 / h) + 1

    function wronskian_mismatch(E::Float64)
        Q = zeros(Float64, N + 1)
        for i in 2:(N + 1)
            Q[i] = inv_h2_2mu * (E - V_fn(r[i])) - ll1 / (r[i]^2)
        end
        V0 = V_fn(1e-6)
        c0 = inv_h2_2mu * (E - V0) / (2.0 * (2 * l + 3))
        u_out = zeros(Float64, m_idx + 2)
        u_out[2] = (h^(l + 1)) * (1.0 - c0 * h^2)
        u_out[3] = ((2.0 * h)^(l + 1)) * (1.0 - c0 * (2.0 * h)^2)
        h2_12 = h * h / 12.0
        for i in 3:(m_idx + 1)
            u_out[i + 1] = (2.0 * (1.0 - 5.0 * h2_12 * Q[i]) * u_out[i] -
                            (1.0 + h2_12 * Q[i - 1]) * u_out[i - 1]) / (1.0 + h2_12 * Q[i + 1])
        end

        u_in = zeros(Float64, N + 1)
        u_in[N + 1] = 0.0
        u_in[N] = 1e-12
        for i in N:-1:(m_idx - 1)
            u_in[i - 1] = (2.0 * (1.0 - 5.0 * h2_12 * Q[i]) * u_in[i] -
                           (1.0 + h2_12 * Q[i + 1]) * u_in[i + 1]) / (1.0 + h2_12 * Q[i - 1])
            if abs(u_in[i - 1]) > 1e10
                u_in[(i - 1):(N + 1)] .*= 1e-10
            end
        end

        upo = (u_out[m_idx - 2] - 8.0 * u_out[m_idx - 1] + 8.0 * u_out[m_idx + 1] - u_out[m_idx + 2]) / (12.0 * h)
        upi = (u_in[m_idx - 2]  - 8.0 * u_in[m_idx - 1]  + 8.0 * u_in[m_idx + 1]  - u_in[m_idx + 2])  / (12.0 * h)
        return upo * u_in[m_idx] - u_out[m_idx] * upi
    end

    a, b = E_lo, E_hi
    fa = wronskian_mismatch(a)
    for _ in 1:80
        m = 0.5 * (a + b)
        fm = wronskian_mismatch(m)
        if fa * fm <= 0.0
            b = m
        else
            a = m
            fa = fm
        end
        abs(b - a) < 1e-13 && break
    end
    return 0.5 * (a + b)
end

@testset "R4: Berggren / Gamow Continuum Basis" begin
    mu_n = 939.56542052 * (16.0 / 17.0)
    hbar2_2mu = (197.3269804^2) / (2.0 * mu_n)

    @testset "1. Exact Reduced-Radial Siegert BC" begin
        k_test = 0.45 - 0.12im
        R_test = 12.0
        # For l=0, u'(R)/u(R) = i*k identically
        @test abs(hankel_h1_log_deriv(0, k_test, R_test) - 1.0im * k_test) < 1e-15

        # For l=1,2,3 verify against direct finite difference of r * h_l^{(1)}(k*r)
        for l in 1:3
            # r * h_l^{(1)}(k*r) = e^{ikr}/k * w_l(kr)
            function u_hankel(r_val)
                z = k_test * r_val
                # Explicit h_l^{(1)}(z) from upward recurrence on h_0, h_1
                h0 = exp(1.0im * z) / (1.0im * z)
                h1 = (-1.0 - 1.0im / z) * exp(1.0im * z) / z
                if l == 1
                    return r_val * h1
                end
                hp, hc = h0, h1
                for m in 1:(l - 1)
                    hn = ((2 * m + 1) / z) * hc - hp
                    hp, hc = hc, hn
                end
                return r_val * hc
            end
            dr = 1e-5
            fd_ld = (u_hankel(R_test + dr) - u_hankel(R_test - dr)) / (2.0 * dr * u_hankel(R_test))
            @test abs(hankel_h1_log_deriv(l, k_test, R_test) - fd_ld) < 1e-9
        end
    end

    @testset "2. Bound State Real-Axis Match & Siegert Pole Identities" begin
        V_ws(r, l, j2) = woods_saxon_potential(r, l, j2; V0=-54.0, R0=3.1, a0=0.65, Vso=6.0)
        poles_s = solve_gamow_siegert_poles(V_ws, 0, 1, mu_n;
                                            k_seeds=[0.35im, 1.2im], R_match=16.0, dr=0.02)
        @test length(poles_s) >= 2
        for p in poles_s
            @test p.kind == :bound
            @test abs(p.E - hbar2_2mu * p.k^2) < 1e-12
            @test abs(p.width_gamma - (-2.0 * imag(p.E))) < 1e-13
        end

        # Independent real-axis match for 1s1/2 and 2s1/2
        V_s(r) = V_ws(r, 0, 1)
        E_1s_real = independent_real_numerov_bound(V_s, 0, mu_n, -42.0, -25.0)
        E_2s_real = independent_real_numerov_bound(V_s, 0, mu_n, -10.0, -0.5)
        @test abs(real(poles_s[1].E) - E_1s_real) < 1e-8
        @test abs(real(poles_s[2].E) - E_2s_real) < 1e-8
    end

    @testset "3. Shallow Halo Extended RMS Radius (r_rms > 4.0 fm)" begin
        # 11Be-like shallow 2s1/2 neutron halo (E ~ -0.5 MeV)
        mu_11be = 939.56542052 * (10.0 / 11.0)
        V_halo(r, l, j2) = woods_saxon_potential(r, l, j2; V0=-58.5, R0=2.55, a0=0.65, Vso=0.0)
        poles_halo = solve_gamow_siegert_poles(V_halo, 0, 1, mu_11be;
                                               k_seeds=[0.16im], R_match=30.0, dr=0.025)
        halo_state = poles_halo[end]
        @test halo_state.kind == :bound
        @test -1.5 < real(halo_state.E) < -0.1
        r_vec = collect(range(0.0, 30.0, length=length(halo_state.u_r)))
        w_vec = fill(r_vec[2] - r_vec[1], length(r_vec))
        w_vec[1] *= 0.5; w_vec[end] *= 0.5
        r_rms = compute_rms_radius(r_vec, w_vec, halo_state.u_r)
        @test r_rms > 4.0
    end

    @testset "4. Gamow Resonance Pole (Gamma = -2 Im(E) > 0)" begin
        # 0d3/2 neutron resonance in 16O + n
        V_d32(r, l, j2) = woods_saxon_potential(r, l, j2; V0=-50.5, R0=3.1, a0=0.65, Vso=7.0)
        poles_res = solve_gamow_siegert_poles(V_d32, 2, 3, mu_n;
                                              k_seeds=[0.22 - 0.01im, 0.30 - 0.05im],
                                              R_match=16.0, dr=0.02)
        res_list = filter(p -> p.kind == :resonant, poles_res)
        @test !isempty(res_list)
        res = res_list[1]
        @test real(res.E) > 0.0
        @test res.width_gamma > 0.0
        @test abs(res.width_gamma - (-2.0 * imag(res.E))) < 1e-13
        @test abs(res.E - hbar2_2mu * res.k^2) < 1e-12
    end

    @testset "5. Complex-Symmetric Berggren Basis, V^T V = I & Monotonic L^2 Completeness" begin
        V_d32(r, l, j2) = woods_saxon_potential(r, l, j2; V0=-50.5, R0=3.1, a0=0.65, Vso=7.0)
        poles_siegert = solve_gamow_siegert_poles(V_d32, 2, 3, mu_n;
                                                  k_seeds=[0.22 - 0.01im], R_match=16.0, dr=0.02)
        E_siegert = poles_siegert[1].E

        # Contour enclosing the d3/2 resonance in the 4th quadrant
        k_peak = 0.30 - 0.16im
        k_mid  = 0.80 - 0.06im
        k_max  = 6.0

        errs = Float64[]
        n_segs = [(4, 4, 6), (8, 8, 12), (12, 12, 16), (18, 18, 24)]
        last_basis = nothing
        for ns in n_segs
            contour = build_berggren_contour(k_peak, k_mid, k_max; n_seg=ns)
            basis = build_berggren_basis_matrix(V_d32, 2, 3, contour;
                                                mu_mass=mu_n, ho_b=2.0, n_ho_test=4)
            push!(errs, basis.overlap_completeness_err)
            last_basis = basis

            # Complex symmetry H^T = H and biorthogonal V^T V = I
            @test norm(basis.H_complex - transpose(basis.H_complex)) < 1e-12
            V = basis.U_complex
            @test norm(transpose(V) * V - Matrix{ComplexF64}(I, size(V, 2), size(V, 2))) < 1e-11
        end

        # Non-tautological completeness < 1e-4 and monotonic convergence under refinement
        @test errs[end] < 1e-4
        for i in 2:length(errs)
            @test errs[i] <= errs[i - 1] + 1e-12
        end
        @test errs[end] < errs[1] * 1e-2

        # Resonant pole in basis matches Siegert pole
        @test !isempty(last_basis.resonant_states)
        min_pole_diff = minimum(abs(st.E - E_siegert) for st in last_basis.resonant_states)
        @test min_pole_diff < 1e-4

        # Removing resonant pole breaks L^2 completeness on a resonance-overlapping subspace
        r_vec, w_vec = BerggrenGamow._composite_gl_radial(25.0; n_panels=12, n_gl=16)
        Phi_L2 = ho_radial_basis(r_vec, 2, 4; b=2.0)
        P_scat_only = berggren_completeness_matrix(last_basis.scattering_states, w_vec, Phi_L2)
        err_scat_only = norm(P_scat_only - Matrix{ComplexF64}(I, 4, 4))
        @test err_scat_only > 0.1
    end
end
