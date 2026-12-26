#!/usr/bin/env julia
# SPDX-License-Identifier: Apache-2.0
#=
dirac_walecka_pu240_fission_barrier_gb10.jl

Heavy Actinide Stress Benchmark: 240Pu (Z=94, N=146) Double-Humped Fission Barrier &
Mass-Asymmetric Outer Saddle (NL3 + Cutoff-Free Tian-Ma-Ring RHB on NVIDIA GB10)

Stages:
  1. Unconstrained ground state (sym_mode = :omega_pi, N_sh=14, max_omega2=17, beta0=0.40).
  2. Constrained reflection-symmetric (:omega_pi) double-humped fission curve
     across beta2 in [0.00, 0.28, 0.48, 0.56, 0.72, 0.88, 1.02, 1.15] in one fixed basis.
  3. Mass-asymmetric octupole (:omega_only, beta3 != 0) outer barrier across
     beta2 in [0.88, 1.02, 1.15], verifying spontaneous beta3 & outer-barrier lowering.
  4. Live GB10 Ozaki-II CRT verification on the converged 240Pu :omega_only Omega=1/2 block.
=#

using CUDA
using LinearAlgebra
using Printf

CUDA.allowscalar(false)

include(joinpath(@__DIR__, "dirac_walecka_cylindrical_tmr_rhb_gb10.jl"))

const PU240_REPORT_PATH = joinpath(@__DIR__, "runs", "dirac_walecka_pu240_fission_barrier_report.txt")

function prepare_pu240_basis(Z::Int, N::Int;
                              N_sh::Int=14, max_omega2::Int=17,
                              sym_mode::Symbol=:omega_pi, beta0::Float64=0.40,
                              N_z::Int=34, N_r::Int=20, N_B::Int=16)
    A = Z + N
    Nz_sp = N_sh + 1
    Nr_sp = (N_sh ÷ 2) + 1
    L_max = (max_omega2 + 1) ÷ 2 + 1
    grid = build_aniso_cylindrical_grid(A; beta0=beta0, N_z=N_z, N_r=N_r,
                                        N_max=max(N_sh + 4, N_B + 2), L_max=L_max)
    bos = build_aniso_boson_helmholtz_2d(grid; N_B=N_B)
    blocks = build_symmetry_blocks(grid; N_sh=N_sh, max_omega2=max_omega2, sym_mode=sym_mode)
    Wz = build_tmr_z_table(Nz_sp, grid.b_z; a=A_TMR)
    Wp_tables = build_tmr_perp_table(Nr_sp, L_max, N_sh, grid.b_r; a=A_TMR)
    Q20_op = @. 2.0 * (grid.z_2d^2) - (grid.r_2d^2)
    Q30_op = @. 2.0 * (grid.z_2d^3) - 3.0 * grid.z_2d * (grid.r_2d^2)
    return (; Z, N, A, N_sh, Nz_sp, Nr_sp, sym_mode, grid, bos, blocks, Wz, Wp_tables, Q20_op, Q30_op)
end

function solve_constrained_cyl_nl3_tmr(name::String, basis;
                                       beta2_target::Union{Nothing,Float64}=nothing,
                                       c_q20::Float64=2.2e-5,
                                       beta2_seed::Float64=0.28,
                                       beta3_seed::Float64=0.0,
                                       field_init=nothing,
                                       lam_q20_init::Float64=0.0,
                                       max_iter::Int=180, tol::Float64=5e-6)
    Z, N, A = basis.Z, basis.N, basis.A
    grid, bos, blocks = basis.grid, basis.bos, basis.blocks
    Wz, Wp_tables = basis.Wz, basis.Wp_tables
    Nz_sp, Nr_sp = basis.Nz_sp, basis.Nr_sp
    Q20_op, Q30_op = basis.Q20_op, basis.Q30_op
    ng = grid.N_z * grid.N_r

    R0_A = 1.2 * A^(1.0 / 3.0)
    b2_to_q20 = (3.0 * A * R0_A^2) / sqrt(5.0 * pi)
    q20_target = beta2_target === nothing ? 0.0 : beta2_target * b2_to_q20

    if field_init === nothing
        R0 = 1.24 * A^(1.0 / 3.0)
        r_sph = sqrt.(grid.z_2d .^ 2 .+ grid.r_2d .^ 2)
        cos_t = grid.z_2d ./ max.(r_sph, 1e-8)
        P2 = 0.5 .* (3.0 .* cos_t .^ 2 .- 1.0)
        P3 = 0.5 .* (5.0 .* cos_t .^ 3 .- 3.0 .* cos_t)
        eff_b3 = basis.sym_mode == :omega_pi ? 0.0 : beta3_seed
        R_def = @. R0 * (1.0 + beta2_seed * sqrt(5.0 / (4.0 * pi)) * P2 + eff_b3 * sqrt(7.0 / (4.0 * pi)) * P3)
        ws = 1.0 ./ (1.0 .+ exp.((r_sph .- R_def) ./ 0.65))
        sig_t = (380.0 / (NL3.gsig * HBC)) .* ws
        ome_0 = (310.0 / (NL3.gome * HBC)) .* ws
        rho_0 = zeros(Float64, ng)
        V_C   = (1.15 * Z * E2_COUL / max(R0, 1.0)) .* ws
    else
        sig_t = copy(field_init.sig_t)
        ome_0 = copy(field_init.ome_0)
        rho_0 = copy(field_init.rho_0)
        V_C   = copy(field_init.V_C)
    end

    Ncm_z = size(Wz, 1)
    Ncm_p = size(Wp_tables[1], 1)
    Ncm_tot = Ncm_z * Ncm_p
    total_pos = sum(blk.nu for blk in blocks)
    C_buf = zeros(Float64, Nz_sp, Nr_sp)
    tmp_zn = zeros(Float64, Nz_sp, Nr_sp)
    M_z_buf = zeros(Float64, Ncm_z, Nr_sp * Nr_sp)
    m_nr_buf = zeros(Float64, Nr_sp, Nr_sp)
    W_blk_buf = zeros(Float64, Ncm_z, Ncm_p)
    W_pool = zeros(Float64, Ncm_tot, total_pos)

    last_deltas_p = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    last_deltas_n = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    last_lam_p = Ref{Union{Nothing, Float64}}(nothing)
    last_lam_n = Ref{Union{Nothing, Float64}}(nothing)

    # Pre-allocated buffers & DIIS history on [sig_t; ome_0; rho_0; V_C]
    diis_m = 6
    diis_X = Vector{Float64}[]
    diis_R = Vector{Float64}[]

    e_prev = 0.0; etot = 0.0; iters = 0
    q20_cur = beta2_target === nothing ? 0.0 : q20_target
    q30_cur = 0.0
    lam_q20 = lam_q20_init
    rho_s_3d = zeros(Float64, ng); rho_p_3d = zeros(Float64, ng); rho_n_3d = zeros(Float64, ng)
    delta_p = 0.0; delta_n = 0.0
    sea_min = Inf; max_schur = 0.0

    for it in 1:max_iter
        iters = it
        sea_min = Inf
        max_schur = 0.0
        Sr   = -NL3.gsig * HBC .* sig_t
        Vome =  NL3.gome * HBC .* ome_0
        Vrp  =  NL3.grho * HBC .* rho_0
        Vrn  = -Vrp
        lam_eff = beta2_target === nothing ? 0.0 : clamp(lam_q20 + c_q20 * (q20_cur - q20_target), -0.007, 0.007)
        Vq   = lam_eff .* Q20_op
        Vp_tot = Vome .+ Vrp .+ V_C .+ Vq
        Vn_tot = Vome .+ Vrn .+ Vq

        function solve_sp(V_field::Vector{Float64}, target_num::Int,
                          d_ref::Ref{Union{Nothing, Vector{Float64}}},
                          l_ref::Ref{Union{Nothing, Float64}}, check_schur::Bool)
            all_e = Float64[]
            meta = Tuple{AxialSymBlock, Vector{Float64}, Vector{Float64}}[]
            col_ptr = 0
            for blk in blocks
                Mp = NL3.M .+ Sr .+ V_field
                Mm = -(NL3.M .+ Sr) .+ V_field
                H_uu = zeros(Float64, blk.nu, blk.nu)
                blk.nu1 > 0 && (H_uu[1:blk.nu1, 1:blk.nu1] .= blk.U1_grid' * ((grid.w2d .* Mp) .* blk.U1_grid))
                blk.nu > blk.nu1 && (H_uu[(blk.nu1 + 1):blk.nu, (blk.nu1 + 1):blk.nu] .= blk.U2_grid' * ((grid.w2d .* Mp) .* blk.U2_grid))
                H_ll = zeros(Float64, blk.nl, blk.nl)
                blk.nl1 > 0 && (H_ll[1:blk.nl1, 1:blk.nl1] .= blk.L1_grid' * ((grid.w2d .* Mm) .* blk.L1_grid))
                blk.nl > blk.nl1 && (H_ll[(blk.nl1 + 1):blk.nl, (blk.nl1 + 1):blk.nl] .= blk.L2_grid' * ((grid.w2d .* Mm) .* blk.L2_grid))
                H = copy(blk.H_kin)
                H[1:blk.nu, 1:blk.nu] .+= 0.5 .* (H_uu .+ H_uu')
                H[(blk.nu + 1):end, (blk.nu + 1):end] .+= 0.5 .* (H_ll .+ H_ll')
                H = 0.5 .* (H .+ H')
                F = eigen(Symmetric(H))
                neg = 1:blk.nl
                !isempty(neg) && (sea_min = min(sea_min, minimum(abs.(F.values[neg]))))

                pos = (blk.nl + 1):(blk.nu + blk.nl)
                for idx in pos
                    ev = F.values[idx]
                    cu = F.vectors[1:blk.nu, idx]
                    cl = F.vectors[(blk.nu + 1):end, idx]
                    if check_schur
                        sres = norm(blk.T_lu * cu + (H_ll - ev * I) * cl)
                        max_schur = max(max_schur, sres)
                    end
                    col_ptr += 1
                    build_orbital_w_vec!(view(W_pool, :, col_ptr), cu, blk, Wz, Wp_tables, Nz_sp, Nr_sp,
                                         C_buf, tmp_zn, M_z_buf, m_nr_buf, W_blk_buf)
                    push!(all_e, ev - NL3.M)
                    push!(meta, (blk, cu, cl))
                end
            end
            W_mat = view(W_pool, :, 1:col_ptr)
            d_seed = (d_ref[] !== nothing && maximum(abs, d_ref[]) > 1e-4) ? d_ref[] : nothing
            bcs = solve_cyl_tmr_gap_equations(all_e, Matrix(W_mat), target_num;
                                              G_pair=G_TMR, deltas_init=d_seed, lam_init=l_ref[])
            d_ref[] = bcs.deltas
            l_ref[] = bcs.lambda

            # Group occupied orbitals by block for batched matrix-matrix grid evaluation
            blk_map = Dict{UInt64, Vector{Int}}()
            e_sp = 0.0
            @inbounds for i in eachindex(all_e)
                n_occ = 2.0 * bcs.occs[i]
                n_occ <= 1e-13 && continue
                e_sp += n_occ * all_e[i]
                bid = objectid(meta[i][1])
                lst = get!(blk_map, bid, Int[])
                push!(lst, i)
            end
            rs = zeros(Float64, ng); rv = zeros(Float64, ng)
            inv2pi = 1.0 / (2.0 * pi)
            for lst in values(blk_map)
                blk = meta[lst[1]][1]
                kcnt = length(lst)
                Cu = Matrix{Float64}(undef, blk.nu, kcnt)
                Cl = Matrix{Float64}(undef, blk.nl, kcnt)
                wfac = Vector{Float64}(undef, kcnt)
                @inbounds for (c, idx) in enumerate(lst)
                    Cu[:, c] .= meta[idx][2]
                    Cl[:, c] .= meta[idx][3]
                    wfac[c] = (2.0 * bcs.occs[idx]) * inv2pi
                end
                if blk.nu1 > 0
                    G = blk.U1_grid * view(Cu, 1:blk.nu1, :)
                    @inbounds for c in 1:kcnt, g in 1:ng
                        v = wfac[c] * G[g, c]^2
                        rs[g] += v; rv[g] += v
                    end
                end
                if blk.nu > blk.nu1
                    G = blk.U2_grid * view(Cu, (blk.nu1 + 1):blk.nu, :)
                    @inbounds for c in 1:kcnt, g in 1:ng
                        v = wfac[c] * G[g, c]^2
                        rs[g] += v; rv[g] += v
                    end
                end
                if blk.nl1 > 0
                    G = blk.L1_grid * view(Cl, 1:blk.nl1, :)
                    @inbounds for c in 1:kcnt, g in 1:ng
                        v = wfac[c] * G[g, c]^2
                        rs[g] -= v; rv[g] += v
                    end
                end
                if blk.nl > blk.nl1
                    G = blk.L2_grid * view(Cl, (blk.nl1 + 1):blk.nl, :)
                    @inbounds for c in 1:kcnt, g in 1:ng
                        v = wfac[c] * G[g, c]^2
                        rs[g] -= v; rv[g] += v
                    end
                end
            end
            return (rs=rs, rv=rv, e_sp=e_sp, delta=bcs.avg_gap, e_pair=bcs.e_pair)
        end

        do_schur = (it == max_iter)
        sp_p = solve_sp(Vp_tot, Z, last_deltas_p, last_lam_p, do_schur)
        sp_n = solve_sp(Vn_tot, N, last_deltas_n, last_lam_n, do_schur)
        delta_p = sp_p.delta; delta_n = sp_n.delta
        rho_p_3d .= sp_p.rv
        rho_n_3d .= sp_n.rv
        rho_s_3d .= sp_p.rs .+ sp_n.rs
        rho_v_3d = rho_p_3d .+ rho_n_3d

        q20_cur = 2.0 * pi * dot(grid.w2d, Q20_op .* rho_v_3d)
        q30_cur = 2.0 * pi * dot(grid.w2d, Q30_op .* rho_v_3d)
        if beta2_target !== nothing && it >= 2
            lam_q20 = clamp(lam_q20 + 0.40 * c_q20 * (q20_cur - q20_target), -0.007, 0.007)
        end

        src_sig = NL3.gsig .* rho_s_3d .+ NL3.g2 .* (sig_t .^ 2) .- NL3.g3 .* (sig_t .^ 3)
        sig_new = bos.inv_sig * src_sig
        ome_new = bos.inv_ome * (NL3.gome .* rho_v_3d)
        rho_new = bos.inv_rho * (NL3.grho .* (rho_p_3d .- rho_n_3d))
        VC_new  = grid.G_coul * rho_p_3d

        e_fields = -0.5 * 2.0 * pi * dot(grid.w2d, Sr .* rho_s_3d .+ Vome .* rho_v_3d .+
                                                   Vrp .* rho_p_3d .+ Vrn .* rho_n_3d .+
                                                   V_C .* rho_p_3d)
        e_nonlin = HBC * 2.0 * pi * dot(grid.w2d, (1.0 / 6.0) * NL3.g2 .* (sig_t .^ 3) .-
                                                  0.25 * NL3.g3 .* (sig_t .^ 4))
        e_cm = -0.75 * 41.0 * A^(-1.0 / 3.0)
        e_con = 2.0 * pi * dot(grid.w2d, Vq .* rho_v_3d)
        etot = (sp_p.e_sp + sp_n.e_sp - e_con) + sp_p.e_pair + sp_n.e_pair + e_fields + e_nonlin + e_cm

        fdiff = max(norm(sig_new .- sig_t, Inf), norm(ome_new .- ome_0, Inf), norm(rho_new .- rho_0, Inf))
        ediff = abs(etot - e_prev)
        b2_err = beta2_target === nothing ? 0.0 : abs(q20_cur / b2_to_q20 - beta2_target)

        if it > 12 && ediff < tol && fdiff < 8e-5 && b2_err < 2e-3
            # Final Schur verification on converged fields
            solve_sp(Vp_tot, Z, last_deltas_p, last_lam_p, true)
            solve_sp(Vn_tot, N, last_deltas_n, last_lam_n, true)
            break
        end

        x_cur = vcat(sig_t, ome_0, rho_0, V_C)
        r_cur = vcat(sig_new .- sig_t, ome_new .- ome_0, rho_new .- rho_0, VC_new .- V_C)
        push!(diis_X, x_cur); push!(diis_R, r_cur)
        if length(diis_X) > diis_m
            popfirst!(diis_X); popfirst!(diis_R)
        end

        if length(diis_X) >= 3 && (beta2_target === nothing || b2_err < 0.08)
            k_d = length(diis_X)
            B_d = zeros(Float64, k_d + 1, k_d + 1)
            for a in 1:k_d, b in a:k_d
                v = dot(diis_R[a], diis_R[b])
                B_d[a, b] = v; B_d[b, a] = v
            end
            for a in 1:k_d
                B_d[a, a] += 1e-10
                B_d[a, k_d + 1] = -1.0; B_d[k_d + 1, a] = -1.0
            end
            rhs_d = zeros(Float64, k_d + 1); rhs_d[k_d + 1] = -1.0
            c_d = B_d \ rhs_d
            x_next = zeros(Float64, 4 * ng)
            for a in 1:k_d
                x_next .+= c_d[a] .* (diis_X[a] .+ 0.5 .* diis_R[a])
            end
            sig_t .= view(x_next, 1:ng)
            ome_0 .= view(x_next, (ng + 1):(2 * ng))
            rho_0 .= view(x_next, (2 * ng + 1):(3 * ng))
            V_C   .= view(x_next, (3 * ng + 1):(4 * ng))
        else
            mix = it <= 6 ? 0.28 : 0.38
            @. sig_t = (1.0 - mix) * sig_t + mix * sig_new
            @. ome_0 = (1.0 - mix) * ome_0 + mix * ome_new
            @. rho_0 = (1.0 - mix) * rho_0 + mix * rho_new
            @. V_C   = (1.0 - mix) * V_C   + mix * VC_new
        end
        e_prev = etot
    end

    rho_v_3d = rho_p_3d .+ rho_n_3d
    int_rs = 2.0 * pi * dot(grid.w2d, rho_s_3d)
    int_rp = 2.0 * pi * dot(grid.w2d, rho_p_3d)
    int_rn = 2.0 * pi * dot(grid.w2d, rho_n_3d)
    beta2 = q20_cur / b2_to_q20
    beta3 = sqrt(7.0 * pi) / (3.0 * A * R0_A^3) * q30_cur
    return (; name, sym_mode=basis.sym_mode, iters, E_tot=etot, B_per_A=-etot / A,
              beta2, beta3, krein_ratio=int_rs / (int_rp + int_rn),
              int_rp, int_rn, delta_p, delta_n, max_schur, sea_min,
              lam_q20, sig_t, ome_0, rho_0, V_C, grid, blocks)
end

function run_pu240()
    lines = String[]
    logline(s::String) = (println(s); flush(stdout); push!(lines, s))

    t0 = time()
    logline("==================================================================================")
    logline("240Pu (Z=94, N=146) NL3 + Tian-Ma-Ring Double-Humped Fission Barrier (GB10)")
    logline("CUDA device: $(CUDA.name(CUDA.device()))")
    logline("Fixed stretched cylindrical basis: N_sh=14, max_omega2=17, beta0=0.40")
    logline("==================================================================================")

    # Warmup GPU Ozaki2CRT
    W0 = CUDA.randn(Float64, 256, 256); C0 = similar(W0)
    Ozaki2CRT.crt_dgemm!(C0, W0, W0; num_moduli=15); CUDA.synchronize()

    basis_sym = prepare_pu240_basis(94, 146; N_sh=14, max_omega2=17, sym_mode=:omega_pi, beta0=0.40)

    # Stage 1: Unconstrained ground state
    logline("\n--- STAGE 1: Unconstrained 240Pu Ground State (:omega_pi) ---")
    r_gs = solve_constrained_cyl_nl3_tmr("240Pu_GS", basis_sym; beta2_target=nothing, beta2_seed=0.28, max_iter=180)
    logline(@sprintf("  %-14s | it=%3d | E_tot=%11.3f MeV (B/A=%.3f) | beta2=%+.4f | Δp/Δn=%.3f/%.3f | SeaGap=%.1f | MaxSchur=%.2e",
                     r_gs.name, r_gs.iters, r_gs.E_tot, r_gs.B_per_A, r_gs.beta2,
                     r_gs.delta_p, r_gs.delta_n, r_gs.sea_min, r_gs.max_schur))
    @assert abs(r_gs.int_rp - 94.0) < 1e-4 && abs(r_gs.int_rn - 146.0) < 1e-4
    @assert r_gs.krein_ratio < 1.0 && r_gs.sea_min > 150.0 && r_gs.max_schur < 1e-10
    @assert 0.20 < r_gs.beta2 < 0.36 && -1860.0 < r_gs.E_tot < -1770.0

    # Stage 2: Constrained reflection-symmetric (:omega_pi) fission curve
    logline("\n--- STAGE 2: Constrained Reflection-Symmetric (:omega_pi) Fission Curve ---")
    logline("  Target   beta2_out   beta3_out   E_tot(MeV)    E_rel(MeV)   Δp/Δn(MeV)    SeaGap   MaxSchur")
    b2_grid = [0.00, 0.28, 0.38, 0.48, 0.56, 0.72, 0.88, 1.02, 1.15]
    sym_res = Dict{Float64,Any}()
    prev_f = r_gs
    prev_lam = 0.0
    for b2t in b2_grid
        seed_f = b2t == 0.00 ? nothing : prev_f
        seed_lam = b2t == 0.00 ? 0.0 : prev_lam
        c_step = b2t == 0.00 ? 1.8e-5 : 1.2e-5
        r = solve_constrained_cyl_nl3_tmr(@sprintf("sym_b%.2f", b2t), basis_sym;
                                          beta2_target=b2t, c_q20=c_step,
                                          beta2_seed=b2t, field_init=seed_f, lam_q20_init=seed_lam,
                                          max_iter=180, tol=6e-6)
        sym_res[b2t] = r
        if b2t != 0.00
            prev_f = r; prev_lam = r.lam_q20
        end
        erel = r.E_tot - r_gs.E_tot
        logline(@sprintf("  %5.2f    %+8.4f    %+8.4f    %11.3f   %+9.3f   %.3f/%.3f    %6.1f   %.2e",
                         b2t, r.beta2, r.beta3, r.E_tot, erel, r.delta_p, r.delta_n, r.sea_min, r.max_schur))
        @assert abs(r.beta2 - b2t) < 0.015 "Constrained beta2 mismatch at $b2t: $(r.beta2)"
        @assert abs(r.int_rp - 94.0) < 1e-4 && abs(r.int_rn - 146.0) < 1e-4 && r.max_schur < 1e-10
    end
    E_inner = max(sym_res[0.48].E_tot, sym_res[0.56].E_tot)
    B_A = E_inner - r_gs.E_tot
    E_iso_rel = sym_res[0.72].E_tot - r_gs.E_tot
    logline(@sprintf("  Summary Symmetric: Inner barrier B_A=%.2f MeV | Superdeformed isomer(b2=0.72) E_II=%.2f MeV",
                     B_A, E_iso_rel))
    @assert B_A > 2.0 "Expected inner fission barrier B_A > 2.0 MeV, got $B_A"
    @assert sym_res[0.72].E_tot < E_inner "Expected superdeformed isomer dip at beta2=0.72 below inner barrier!"

    # Stage 3: Mass-asymmetric octupole (:omega_only) outer barrier
    logline("\n--- STAGE 3: Mass-Asymmetric Octupole (:omega_only) Outer Barrier ---")
    logline("  Target   beta2_out   beta3_out   E_asym(MeV)   ΔE_oct(MeV)   Δp/Δn(MeV)    MaxSchur")
    basis_oct = prepare_pu240_basis(94, 146; N_sh=14, max_omega2=17, sym_mode=:omega_only, beta0=0.40)
    asym_res = Dict{Float64,Any}()
    # Seed sigma/omega/rho/VC with initial octupole kick from symmetric b2=0.88
    r88 = sym_res[0.88]
    g88 = r88.grid
    r_sph88 = sqrt.(g88.z_2d .^ 2 .+ g88.r_2d .^ 2)
    cos_t88 = g88.z_2d ./ max.(r_sph88, 1e-8)
    P3_88 = 0.5 .* (5.0 .* cos_t88 .^ 3 .- 3.0 .* cos_t88)
    kick88 = @. 1.0 + 0.06 * P3_88 * exp(-((r_sph88 - 8.5) / 3.0) ^ 2)
    oct_seed = (; r88..., sig_t=r88.sig_t .* kick88, ome_0=r88.ome_0 .* kick88,
                  rho_0=copy(r88.rho_0), V_C=copy(r88.V_C))
    prev_oct = oct_seed
    prev_lam_oct = r88.lam_q20
    for b2t in [0.88, 1.02, 1.15]
        # Build seeded octupole field if first point
        r = solve_constrained_cyl_nl3_tmr(@sprintf("oct_b%.2f", b2t), basis_oct;
                                          beta2_target=b2t, c_q20=1.2e-5,
                                          beta2_seed=b2t, beta3_seed=0.20,
                                          field_init=prev_oct, lam_q20_init=prev_lam_oct,
                                          max_iter=200, tol=6e-6)
        asym_res[b2t] = r
        prev_oct = r; prev_lam_oct = r.lam_q20
        de_oct = r.E_tot - sym_res[b2t].E_tot
        logline(@sprintf("  %5.2f    %+8.4f    %+8.4f    %11.3f    %+9.3f   %.3f/%.3f   %.2e",
                         b2t, r.beta2, r.beta3, r.E_tot, de_oct, r.delta_p, r.delta_n, r.max_schur))
        @assert abs(r.beta2 - b2t) < 0.015 && r.max_schur < 1e-10
    end
    max_b3 = maximum(abs(asym_res[b].beta3) for b in (0.88, 1.02, 1.15))
    min_de = minimum(asym_res[b].E_tot - sym_res[b].E_tot for b in (0.88, 1.02, 1.15))
    B_B_sym = maximum(sym_res[b].E_tot for b in (0.88, 1.02, 1.15)) - r_gs.E_tot
    B_B_asym = maximum(asym_res[b].E_tot for b in (0.88, 1.02, 1.15)) - r_gs.E_tot
    logline(@sprintf("  Summary Asymmetric: max|beta3|=%.4f | max octupole shift ΔE_oct=%.2f MeV | B_B: %.2f -> %.2f MeV",
                     max_b3, min_de, B_B_sym, B_B_asym))
    @assert max_b3 > 0.05 "Expected spontaneous octupole deformation beta3 > 0.05 on outer barrier!"
    @assert min_de < -0.5 "Expected asymmetric outer-barrier lowering < -0.5 MeV, got $min_de"

    # Stage 4: GB10 Ozaki-II CRT check on converged 240Pu asymmetric Omega=1/2 Dirac block
    verify_gb10_ozaki_on_block(asym_res[1.02], logline)

    elapsed = time() - t0
    logline(@sprintf("\nElapsed = %.2fs", elapsed))
    logline("ALL_PU240_FISSION_BARRIER_CHECKS_PASSED")
    mkpath(dirname(PU240_REPORT_PATH))
    write(PU240_REPORT_PATH, join(lines, "\n") * "\n")
end

run_pu240()
