# SPDX-License-Identifier: Apache-2.0
"""
    DopplerTomography

Clean-room pure-Julia 3D slowing-down & multi-angle Doppler tomography engine
for DSAM nuclear lifetime measurements:
  - Multi-layer target / backing / vacuum geometry (`TargetLayer`),
  - Event-by-event 3D recoil Monte Carlo with ZBL or SRIMTables stopping,
    nuclear energy-loss straggling, and screened-Coulomb angular scattering,
  - Exact relativistic Doppler forward operator `K_{(d,i), t}` across multiple
    detector angles `θ_d` with Legendre angular distribution `W(θ)` and
    bin-integrated Gaussian / HYPERMET detector response,
  - Model-independent Richardson–Lucy (Bregman KL) tomographic inversion and
    parametric Poisson Baker–Cousins `χ²_λ` DSAM lifetime fitting.
"""
module DopplerTomography

using LinearAlgebra
using Random
using Statistics

export TargetLayer,
       RecoilHistoryBatch,
       DetectorResponseSpec,
       MultiAngleSpectrum,
       simulate_3d_recoil_histories,
       build_tomography_kernel,
       invert_tomography_rl,
       fit_dsam_lifetime,
       legendre_angular_coefficients,
       load_multiangle_ascii_spectra,
       load_radware_spe_ascii,
       analyze_dsam_spectra,
       predict_dsam_theory_comparison,
       hypermet_bin_fraction,
       gaussian_bin_fraction

const _C_LIGHT_UM_PS = 299.792458
const _U_MEV = 931.49410242
const _NA_AVOGADRO = 6.02214076e23

struct TargetLayer
    Z2::Int
    A2::Float64
    rho_g_cm3::Float64
    thickness_um::Float64
end

struct RecoilHistoryBatch
    t_grid_ps::Vector{Float64}       # (n_t,) bin centers
    dt_ps::Float64
    # (n_t, n_traj) velocity components beta = v/c
    bx::Matrix{Float64}
    by::Matrix{Float64}
    bz::Matrix{Float64}
end

struct DetectorResponseSpec
    fwhm_keV::Float64
    tail_frac::Float64
    tail_slope_keV_inv::Float64
    tail_sigma_scale::Float64
end
DetectorResponseSpec(; fwhm_keV::Float64=2.2, tail_frac::Float64=0.0,
                     tail_slope_keV_inv::Float64=0.5, tail_sigma_scale::Float64=1.0) =
    DetectorResponseSpec(fwhm_keV, tail_frac, tail_slope_keV_inv, tail_sigma_scale)

# Abramowitz-Stegun erf / erfc in pure Julia (no SpecialFunctions dependency)
function _erf_approx(x::Float64)::Float64
    sgn = x < 0.0 ? -1.0 : 1.0
    ax = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return sgn * (1.0 - poly * exp(-ax * ax))
end
@inline _erfc_approx(x::Float64) = 1.0 - _erf_approx(x)

function gaussian_bin_fraction(E0::Float64, a::Float64, b::Float64, fwhm::Float64)::Float64
    b > a || return 0.0
    norm_f = 1.6651092223153954 / max(fwhm, 1e-6) # 2*sqrt(ln 2) / FWHM
    return 0.5 * (_erf_approx((b - E0) * norm_f) - _erf_approx((a - E0) * norm_f))
end

function hypermet_bin_fraction(E0::Float64, a::Float64, b::Float64, spec::DetectorResponseSpec)::Float64
    b > a || return 0.0
    fg = gaussian_bin_fraction(E0, a, b, spec.fwhm_keV)
    spec.tail_frac <= 1e-6 && return fg
    p2 = spec.tail_slope_keV_inv
    p3 = spec.tail_sigma_scale
    fw = spec.fwhm_keV
    sq2 = sqrt(2.0)
    E1 = a - E0
    E2 = b - E0
    sh = 0.5 * (sq2 - 1.0) * p2 * p3 * fw
    ft = 0.5 * (
        _erf_approx(E2 / (p3 * fw) + sh) - _erf_approx(E1 / (p3 * fw) + sh) +
        exp(-0.25 * p2^2 * (1.0 - 2.0 * sq2) * p3^2 * fw^2) * (
            exp(clamp(E2 * p2, -60.0, 60.0)) * _erfc_approx(E2 / (p3 * fw) + p2 * p3 * fw / sq2) -
            exp(clamp(E1 * p2, -60.0, 60.0)) * _erfc_approx(E1 / (p3 * fw) + p2 * p3 * fw / sq2)
        )
    )
    return (1.0 - spec.tail_frac) * fg + spec.tail_frac * max(0.0, ft)
end

# Built-in ZBL nuclear + LSS electronic stopping fallback when no SRIMTables provided
function _zbl_se_sn(E_MeV::Float64, Z1::Int, A1::Float64, Z2::Int, A2::Float64, rho::Float64)
    E_MeV > 0.0 || return (0.0, 0.0, 0.0)
    E_keV = 1000.0 * E_MeV
    z_sum = Float64(Z1)^0.23 + Float64(Z2)^0.23
    eps = 32.53 * A2 * E_keV / (Float64(Z1) * Float64(Z2) * (A1 + A2) * z_sum)
    sn_red = eps <= 30.0 ?
        log(1.0 + 1.1383 * eps) / (2.0 * (eps + 0.01321 * eps^0.21226 + 0.19593 * sqrt(eps))) :
        log(eps) / (2.0 * eps)
    xi_e = Float64(Z1)^(1.0 / 6.0)
    k_lss = 0.0793 * xi_e * sqrt(Float64(Z1) * Float64(Z2)) * ((A1 + A2)^1.5) /
            (((Float64(Z1)^(2.0 / 3.0) + Float64(Z2)^(2.0 / 3.0))^0.75) * (A1^1.5) * sqrt(A2))
    se_red = k_lss * sqrt(eps)
    conv = 8.462 * Float64(Z1) * Float64(Z2) * A1 / ((A1 + A2) * z_sum) *
           1.0e-15 * (rho * _NA_AVOGADRO / A2) * 1.0e-10
    return (se_red * conv, sn_red * conv, eps)
end

"""
    simulate_3d_recoil_histories(Z1, A1, E0_MeV, layers; ...) -> RecoilHistoryBatch

Simulates 3D slowing-down trajectories of recoils across multi-layer targets
(including nuclear energy-loss straggling and multiple-scattering angular deflection).
Accepts optional `stopping_fn(E_MeV, layer::TargetLayer) -> (se, sn, eps)`.
"""
function simulate_3d_recoil_histories(Z1::Int, A1::Float64, E0_MeV::Float64,
                                      layers::AbstractVector{TargetLayer};
                                      n_traj::Int=2000,
                                      t_max_ps::Float64=4.0,
                                      dt_ps::Float64=0.02,
                                      theta0_spread_rad::Float64=0.05,
                                      stopping_fn=nothing,
                                      rng::AbstractRNG=MersenneTwister(2026))::RecoilHistoryBatch
    n_t = round(Int, t_max_ps / dt_ps) + 1
    t_grid = Float64[(k - 0.5) * dt_ps for k in 1:n_t]
    bx = zeros(Float64, n_t, n_traj)
    by = zeros(Float64, n_t, n_traj)
    bz = zeros(Float64, n_t, n_traj)

    # Layer cumulative z boundaries in um
    z_bounds = cumsum([l.thickness_um for l in layers])
    m1_MeV = A1 * _U_MEV

    for j in 1:n_traj
        E = E0_MeV
        z = 0.0
        th0 = abs(theta0_spread_rad * randn(rng))
        ph0 = 2.0 * pi * rand(rng)
        ux = sin(th0) * cos(ph0)
        uy = sin(th0) * sin(ph0)
        uz = cos(th0)

        for k in 1:n_t
            beta = E > 1e-6 ? sqrt(clamp(1.0 - (m1_MeV / (E + m1_MeV))^2, 0.0, 1.0)) : 0.0
            bx[k, j] = beta * ux
            by[k, j] = beta * uy
            bz[k, j] = beta * uz

            E > 1e-5 || continue
            ds = beta * _C_LIGHT_UM_PS * dt_ps
            z += ds * uz
            li = searchsortedfirst(z_bounds, z)
            if li > length(layers)
                # Escaped into vacuum: coast at constant velocity
                continue
            end
            lay = layers[li]
            se, sn, eps = stopping_fn === nothing ?
                _zbl_se_sn(E, Z1, A1, lay.Z2, lay.A2, lay.rho_g_cm3) :
                stopping_fn(E, lay)

            # Nuclear energy-loss straggling
            sig_n = 4.0 * A1 * lay.A2 / ((A1 + lay.A2)^2 * (4.0 + 0.197 / max(eps, 1e-6)^2 + 6.584 / max(eps, 1e-6)))
            sn_eff = max(0.0, sn * (1.0 + sig_n * randn(rng)))
            dE = (se + sn_eff) * ds
            E = max(0.0, E - dE)

            # Multiple-scattering angular deflection proportional to nuclear energy loss
            if sn_eff > 0.0 && E > 1e-5
                rms_angle = sqrt(clamp((lay.A2 / A1) * (sn_eff * ds / max(E, 1e-4)), 0.0, 0.5))
                dth = rms_angle * abs(randn(rng))
                dph = 2.0 * pi * rand(rng)
                # Rotate unit vector (ux, uy, uz) by (dth, dph)
                s_th, c_th = sin(dth), cos(dth)
                perp1 = abs(uz) < 0.9 ? normalize(cross((ux, uy, uz), (0.0, 0.0, 1.0))) : normalize(cross((ux, uy, uz), (1.0, 0.0, 0.0)))
                perp2 = cross((ux, uy, uz), perp1)
                c_ph, s_ph = cos(dph), sin(dph)
                ux_n = c_th * ux + s_th * (c_ph * perp1[1] + s_ph * perp2[1])
                uy_n = c_th * uy + s_th * (c_ph * perp1[2] + s_ph * perp2[2])
                uz_n = c_th * uz + s_th * (c_ph * perp1[3] + s_ph * perp2[3])
                inv_n = 1.0 / sqrt(ux_n^2 + uy_n^2 + uz_n^2)
                ux = ux_n * inv_n; uy = uy_n * inv_n; uz = uz_n * inv_n
            end
        end
    end

    return RecoilHistoryBatch(t_grid, dt_ps, bx, by, bz)
end

@inline _cross(a, b) = (a[2]*b[3] - a[3]*b[2], a[3]*b[1] - a[1]*b[3], a[1]*b[2] - a[2]*b[1])
cross(a, b) = _cross(a, b)
normalize(a) = begin
    n = sqrt(a[1]^2 + a[2]^2 + a[3]^2)
    n > 0.0 ? (a[1]/n, a[2]/n, a[3]/n) : (0.0, 0.0, 1.0)
end

"""
    build_tomography_kernel(hist::RecoilHistoryBatch, E0_keV::Float64,
                            det_angles_deg::AbstractVector{<:Real},
                            E_edges_keV::AbstractVector{<:Real};
                            response::DetectorResponseSpec=DetectorResponseSpec(),
                            a2::Float64=0.0, a4::Float64=0.0)

Builds the multi-angle Doppler tomography forward matrix `K` of size
`(n_det * n_E_bins, n_t)` mapping time-decay probability `p(t)` to multi-angle
`γ`-ray spectra `Y = K * p`.
"""
function build_tomography_kernel(hist::RecoilHistoryBatch, E0_keV::Float64,
                                 det_angles_deg::AbstractVector{<:Real},
                                 E_edges_keV::AbstractVector{<:Real};
                                 response::DetectorResponseSpec=DetectorResponseSpec(),
                                 a2::Float64=0.0, a4::Float64=0.0)
    n_det = length(det_angles_deg)
    n_E = length(E_edges_keV) - 1
    n_t, n_traj = size(hist.bx)
    K = zeros(Float64, n_det * n_E, n_t)
    inv_traj = 1.0 / Float64(n_traj)

    for (d, th_deg) in enumerate(det_angles_deg)
        th_rad = deg2rad(Float64(th_deg))
        nx = sin(th_rad); ny = 0.0; nz = cos(th_rad)
        cos_d = cos(th_rad)
        P2 = 0.5 * (3.0 * cos_d^2 - 1.0)
        P4 = 0.125 * (35.0 * cos_d^4 - 30.0 * cos_d^2 + 3.0)
        W_ang = max(0.0, 1.0 + a2 * P2 + a4 * P4)
        row_off = (d - 1) * n_E

        for k in 1:n_t
            for j in 1:n_traj
                bx = hist.bx[k, j]; by = hist.by[k, j]; bz = hist.bz[k, j]
                b2 = bx^2 + by^2 + bz^2
                b_dot_n = bx * nx + by * ny + bz * nz
                E_shift = E0_keV * sqrt(max(0.0, 1.0 - b2)) / (1.0 - b_dot_n)
                # Restrict response evaluation to active window around E_shift
                e_lo = searchsortedfirst(E_edges_keV, E_shift - 6.0 * response.fwhm_keV) - 1
                e_hi = searchsortedlast(E_edges_keV, E_shift + 4.0 * response.fwhm_keV)
                i_lo = clamp(e_lo, 1, n_E)
                i_hi = clamp(e_hi, 1, n_E)
                for i in i_lo:i_hi
                    frac = hypermet_bin_fraction(E_shift, E_edges_keV[i], E_edges_keV[i + 1], response)
                    K[row_off + i, k] += W_ang * inv_traj * frac
                end
            end
        end
    end
    return K
end

"""
    invert_tomography_rl(K, Y; n_iter=60, eps=1e-12) -> (p_t, kl_div)

Model-independent non-negative Richardson–Lucy (Bregman KL) inversion of
multi-angle Doppler spectra `Y = K * p`.
"""
function invert_tomography_rl(K::AbstractMatrix{Float64}, Y::AbstractVector{Float64};
                              n_iter::Int=60, eps::Float64=1e-12)
    m, n = size(K)
    @assert length(Y) == m
    Kt = transpose(K)
    sens = vec(sum(K; dims=1)) .+ eps
    p = fill(sum(Y) / max(sum(sens), eps), n)
    for _ in 1:n_iter
        Y_hat = K * p .+ eps
        ratio = Y ./ Y_hat
        p .= max.(0.0, p .* ((Kt * ratio) ./ sens))
    end
    Y_hat = K * p .+ eps
    kl = sum(y > 0.0 ? (y * log(y / yh) - y + yh) : yh for (y, yh) in zip(Y, Y_hat))
    return (p_t = p, kl_div = kl)
end

"""
    fit_dsam_lifetime(K, Y, t_grid_ps, dt_ps; tau_grid_ps=...)

Fits an exponential decay lifetime `τ` (and total counts `N_0`) simultaneously across
all detector angles using Baker–Cousins Poisson likelihood `χ²_λ`.
"""
function fit_dsam_lifetime(K::AbstractMatrix{Float64}, Y::AbstractVector{Float64},
                           t_grid_ps::AbstractVector{Float64}, dt_ps::Float64;
                           tau_grid_ps::AbstractVector{Float64}=collect(range(0.05, 3.0; length=120)))
    n_t = length(t_grid_ps)
    t_edges = vcat([0.0], t_grid_ps .+ 0.5 * dt_ps)
    Y_tot = sum(Y)

    function eval_chi2_lambda(tau::Float64)
        # Exact bin-integrated exponential decay + stopped tail
        p = Vector{Float64}(undef, n_t)
        for k in 1:(n_t - 1)
            p[k] = exp(-t_edges[k] / tau) - exp(-t_edges[k + 1] / tau)
        end
        p[n_t] = exp(-t_edges[n_t] / tau)
        pred_raw = K * p
        s_pred = sum(pred_raw)
        N0 = s_pred > 0.0 ? (Y_tot / s_pred) : 1.0
        pred = N0 .* pred_raw
        chi2 = 0.0
        for (y, mu) in zip(Y, pred)
            mu_c = max(mu, 1e-12)
            chi2 += y > 0.0 ? 2.0 * (mu_c - y + y * log(y / mu_c)) : 2.0 * mu_c
        end
        return chi2, N0
    end

    best_tau = tau_grid_ps[1]
    best_chi2 = Inf
    best_N0 = 1.0
    for tau in tau_grid_ps
        c2, n0 = eval_chi2_lambda(tau)
        if c2 < best_chi2
            best_chi2 = c2; best_tau = tau; best_N0 = n0
        end
    end

    # Local golden-section refinement around best_tau
    lo = max(1e-3, best_tau * 0.85)
    hi = best_tau * 1.15
    gr = (sqrt(5.0) - 1.0) / 2.0
    for _ in 1:30
        m1 = hi - gr * (hi - lo)
        m2 = lo + gr * (hi - lo)
        c1, _ = eval_chi2_lambda(m1)
        c2, _ = eval_chi2_lambda(m2)
        if c1 < c2
            hi = m2
        else
            lo = m1
        end
    end
    tau_opt = 0.5 * (lo + hi)
    chi2_opt, n0_opt = eval_chi2_lambda(tau_opt)
    return (tau_ps = tau_opt, N0 = n0_opt, chi2_lambda = chi2_opt)
end

"""
    legendre_angular_coefficients(theta_deg, dsigma) -> (a2, a4)

Fits `W(θ) = a0 * (1 + a2 * P2(cos θ) + a4 * P4(cos θ))` by weighted least squares
to an angular differential cross section (e.g. from `ReactionDWBACurrents.compute_dwba_cross_section`).
"""
function legendre_angular_coefficients(theta_deg::AbstractVector{<:Real},
                                       dsigma::AbstractVector{<:Real})
    length(theta_deg) == length(dsigma) || throw(ArgumentError("theta_deg and dsigma lengths must match"))
    length(theta_deg) >= 3 || return (a2=0.0, a4=0.0)
    n = length(theta_deg)
    A = Matrix{Float64}(undef, n, 3)
    y = Float64.(dsigma)
    for i in 1:n
        c = cos(deg2rad(Float64(theta_deg[i])))
        A[i, 1] = 1.0
        A[i, 2] = 0.5 * (3.0 * c^2 - 1.0)
        A[i, 3] = 0.125 * (35.0 * c^4 - 30.0 * c^2 + 3.0)
    end
    coef = A \ y
    a0 = abs(coef[1]) > 1e-15 ? coef[1] : 1.0
    return (a2 = coef[2] / a0, a4 = coef[3] / a0)
end

"""
    MultiAngleSpectrum

Container for experimental multi-angle γ-ray Doppler spectra:
- `E_edges_keV`: bin edges of length `n_E + 1`
- `det_angles_deg`: detector polar angles in degrees (`n_det`)
- `counts`: `n_E × n_det` matrix of observed counts (whose `vec(counts)` aligns
  directly with `build_tomography_kernel`).
"""
struct MultiAngleSpectrum
    E_edges_keV::Vector{Float64}
    det_angles_deg::Vector{Float64}
    counts::Matrix{Float64}
end

function _bin_edges_from_centers(centers::Vector{Float64})::Vector{Float64}
    n = length(centers)
    n >= 2 || throw(ArgumentError("Need at least 2 energy bins to infer bin edges"))
    edges = Vector{Float64}(undef, n + 1)
    for i in 2:n
        edges[i] = 0.5 * (centers[i - 1] + centers[i])
    end
    edges[1] = centers[1] - 0.5 * (centers[2] - centers[1])
    edges[n + 1] = centers[n] + 0.5 * (centers[n] - centers[n - 1])
    return edges
end

"""
    load_multiangle_ascii_spectra(path; angles_deg=nothing) -> MultiAngleSpectrum

Parses a multi-column AGATA/EUCLIDES/Plunger ASCII or CSV spectrum export where
column 1 is bin-center energy `E_keV` and columns `2..(n_det+1)` are counts at
each detector angle. Angles can be passed explicitly or read from a `# angles:`
comment header line.
"""
function load_multiangle_ascii_spectra(path::AbstractString;
                                       angles_deg::Union{Nothing,AbstractVector{<:Real}}=nothing)::MultiAngleSpectrum
    parsed_angles = Float64[]
    E_centers = Float64[]
    rows = Vector{Vector{Float64}}()

    for raw in eachline(path)
        s = strip(raw)
        isempty(s) && continue
        if startswith(s, "#")
            m = match(r"angles\s*[:=]\s*(.+)$"i, s)
            if m !== nothing && isempty(parsed_angles)
                for tok in split(replace(m.captures[1], ',' => ' '))
                    v = tryparse(Float64, strip(tok))
                    v !== nothing && push!(parsed_angles, v)
                end
            end
            continue
        end
        toks = split(replace(s, ',' => ' ', ';' => ' '))
        vals = Float64[]
        ok = true
        for tok in toks
            v = tryparse(Float64, tok)
            if v === nothing
                ok = false
                break
            end
            push!(vals, v)
        end
        ok && length(vals) >= 2 || continue
        push!(E_centers, vals[1])
        push!(rows, vals[2:end])
    end

    isempty(rows) && throw(ArgumentError("No spectral rows parsed from $path"))
    n_det = length(rows[1])
    all(r -> length(r) == n_det, rows) || throw(ArgumentError("Inconsistent column counts in $path"))

    ang = angles_deg !== nothing ? Float64.(collect(angles_deg)) : parsed_angles
    length(ang) == n_det || throw(ArgumentError("Detector angle count ($(length(ang))) != spectrum columns ($n_det)"))

    n_E = length(E_centers)
    counts = Matrix{Float64}(undef, n_E, n_det)
    for i in 1:n_E, j in 1:n_det
        counts[i, j] = max(0.0, rows[i][j])
    end
    return MultiAngleSpectrum(_bin_edges_from_centers(E_centers), ang, counts)
end

"""
    load_radware_spe_ascii(paths, angles_deg; e0_keV=0.0, gain_keV_per_ch=1.0) -> MultiAngleSpectrum

Loads one ASCII histogram file per detector angle (1-column counts or 2-column
`E_keV counts`) and stacks them into a `MultiAngleSpectrum`.
"""
function load_radware_spe_ascii(paths::AbstractVector{<:AbstractString},
                                angles_deg::AbstractVector{<:Real};
                                e0_keV::Float64=0.0,
                                gain_keV_per_ch::Float64=1.0)::MultiAngleSpectrum
    length(paths) == length(angles_deg) || throw(ArgumentError("paths and angles_deg must have equal length"))
    isempty(paths) && throw(ArgumentError("paths cannot be empty"))

    cols = Vector{Vector{Float64}}()
    E_ref = Float64[]
    for (idx, p) in enumerate(paths)
        e_vec = Float64[]
        c_vec = Float64[]
        ch = 0
        for raw in eachline(p)
            s = strip(raw)
            (isempty(s) || startswith(s, "#")) && continue
            toks = split(replace(s, ',' => ' '))
            if length(toks) == 1
                v = tryparse(Float64, toks[1])
                v === nothing && continue
                push!(e_vec, e0_keV + (ch + 0.5) * gain_keV_per_ch)
                push!(c_vec, max(0.0, v))
                ch += 1
            else
                e = tryparse(Float64, toks[1])
                v = tryparse(Float64, toks[2])
                (e === nothing || v === nothing) && continue
                push!(e_vec, e)
                push!(c_vec, max(0.0, v))
            end
        end
        isempty(c_vec) && throw(ArgumentError("No counts parsed from $p"))
        if idx == 1
            E_ref = e_vec
        else
            length(c_vec) == length(E_ref) || throw(ArgumentError("Spectrum length mismatch in $p"))
        end
        push!(cols, c_vec)
    end

    counts = hcat(cols...)
    return MultiAngleSpectrum(_bin_edges_from_centers(E_ref), Float64.(collect(angles_deg)), counts)
end

"""
    analyze_dsam_spectra(spec, Z1, A1, E0_MeV, layers, E_gamma_keV; ...)

End-to-end DSAM analysis pipeline from an experimental `MultiAngleSpectrum`:
simulates 3D recoil histories (ZBL or `SRIMTables` callback), builds the multi-angle
Doppler kernel `K`, and runs both Baker–Cousins lifetime fitting (`fit_dsam_lifetime`)
and non-parametric Richardson–Lucy tomography (`invert_tomography_rl`).
"""
function analyze_dsam_spectra(
    spec::MultiAngleSpectrum,
    Z1::Int,
    A1::Float64,
    E0_MeV::Float64,
    layers::AbstractVector{TargetLayer},
    E_gamma_keV::Float64;
    response::DetectorResponseSpec=DetectorResponseSpec(),
    a2::Float64=0.0,
    a4::Float64=0.0,
    n_traj::Int=2000,
    t_max_ps::Float64=4.0,
    dt_ps::Float64=0.02,
    theta0_spread_rad::Float64=0.04,
    stopping_fn::Union{Nothing,Function}=nothing,
    tau_grid_ps::AbstractVector{Float64}=collect(range(0.05, 3.0; length=120)),
    rl_iter::Int=60,
    rng::AbstractRNG=MersenneTwister(2026),
)
    hist = simulate_3d_recoil_histories(
        Z1, A1, E0_MeV, layers;
        n_traj=n_traj, t_max_ps=t_max_ps, dt_ps=dt_ps,
        theta0_spread_rad=theta0_spread_rad, stopping_fn=stopping_fn, rng=rng,
    )
    K = build_tomography_kernel(
        hist, E_gamma_keV, spec.det_angles_deg, spec.E_edges_keV;
        response=response, a2=a2, a4=a4,
    )
    Y = vec(spec.counts)
    fit = fit_dsam_lifetime(K, Y, hist.t_grid_ps, hist.dt_ps; tau_grid_ps=tau_grid_ps)
    rl = invert_tomography_rl(K, Y; n_iter=rl_iter)
    return (hist=hist, K=K, fit=fit, rl=rl)
end

function _find_module_up(sym::Symbol)
    cur = @__MODULE__
    while true
        pm = parentmodule(cur)
        isdefined(pm, sym) && return getfield(pm, sym)
        if isdefined(pm, :InfoGeometryV2)
            ig = getfield(pm, :InfoGeometryV2)
            isdefined(ig, sym) && return getfield(ig, sym)
        end
        if isdefined(pm, :NuclearV2)
            nv = getfield(pm, :NuclearV2)
            isdefined(nv, sym) && return getfield(nv, sym)
        end
        pm === cur && return nothing
        cur = pm
    end
end

function _lifetime_from_branches_s(partial_rates_s_inv::AbstractVector{<:Real})::Float64
    em = _find_module_up(:EMTransitions)
    if em !== nothing && isdefined(em, :lifetime_from_branches)
        return Float64(em.lifetime_from_branches(partial_rates_s_inv))
    end
    tot = sum(Float64(r) for r in partial_rates_s_inv; init=0.0)
    return tot > 0.0 ? (1.0 / tot) : Inf
end

@inline function _legendre_angular_weight(th_deg::Real, a2::Float64, a4::Float64)::Float64
    c = cos(deg2rad(Float64(th_deg)))
    p2 = 0.5 * (3.0 * c^2 - 1.0)
    p4 = 0.125 * (35.0 * c^4 - 30.0 * c^2 + 3.0)
    return 1.0 + a2 * p2 + a4 * p4
end

"""
    predict_dsam_theory_comparison(spec, Z1, A1, E0_MeV, layers, E_gamma_keV; ...)

Closed-loop theory-experiment DSAM comparison combining:
1. Theoretical mean lifetime `tau_theory_ps` from `partial_rates_s_inv` (via `EMTransitions.lifetime_from_branches` when loaded, or pure-Julia fallback) or explicit `tau_theory_ps`,
2. Angular distribution `(a2, a4)` from `legendre_angular_coefficients(dwba_theta_deg, dwba_dsigma)` (or explicit `a2`/`a4`), uniformly rescaled if `min_d (1 + a2 P2 + a4 P4) <= 0` across `spec.det_angles_deg` so all detector weights remain strictly positive (`a2_raw`, `a4_raw` are also returned),
3. 3D recoil slowing-down simulation and multi-angle Doppler tomography forward model `Y_theory = N0(tau_theory) * K * p(tau_theory)`,
4. Baker–Cousins Poisson `χ²_λ` (`chi2_theory`), L1 relative lineshape residual (`lineshape_l1_rel_err`), fitted DSAM lifetime (`fit`), Richardson–Lucy inversion (`rl`), and zero-count-guarded per-angle centroids (`angle_centroids_obs_keV`, `angle_centroids_theory_keV`).
"""
function predict_dsam_theory_comparison(
    spec::MultiAngleSpectrum,
    Z1::Int,
    A1::Float64,
    E0_MeV::Float64,
    layers::AbstractVector{TargetLayer},
    E_gamma_keV::Float64;
    partial_rates_s_inv::Union{Nothing,AbstractVector{<:Real}}=nothing,
    tau_theory_ps::Union{Nothing,Real}=nothing,
    dwba_theta_deg::Union{Nothing,AbstractVector{<:Real}}=nothing,
    dwba_dsigma::Union{Nothing,AbstractVector{<:Real}}=nothing,
    a2::Union{Nothing,Real}=nothing,
    a4::Union{Nothing,Real}=nothing,
    stopping_fn::Union{Nothing,Function}=nothing,
    response::DetectorResponseSpec=DetectorResponseSpec(),
    n_traj::Int=1500,
    t_max_ps::Float64=4.0,
    dt_ps::Float64=0.02,
    theta0_spread_rad::Float64=0.03,
    tau_grid_ps::AbstractVector{Float64}=collect(range(0.05, 3.0; length=120)),
    rl_iter::Int=60,
    rng::AbstractRNG=MersenneTwister(2026),
)
    tau_th_ps = if partial_rates_s_inv !== nothing
        1.0e12 * _lifetime_from_branches_s(partial_rates_s_inv)
    elseif tau_theory_ps !== nothing
        Float64(tau_theory_ps)
    else
        throw(ArgumentError("Provide either partial_rates_s_inv or tau_theory_ps"))
    end
    (isfinite(tau_th_ps) && tau_th_ps > 0.0) ||
        throw(ArgumentError("Theoretical lifetime must be finite and positive, got $tau_th_ps ps"))

    a2_raw, a4_raw = if a2 !== nothing || a4 !== nothing
        (a2 === nothing ? 0.0 : Float64(a2), a4 === nothing ? 0.0 : Float64(a4))
    elseif dwba_theta_deg !== nothing && dwba_dsigma !== nothing
        leg = legendre_angular_coefficients(dwba_theta_deg, dwba_dsigma)
        (leg.a2, leg.a4)
    else
        (0.0, 0.0)
    end

    a2_eff = a2_raw
    a4_eff = a4_raw
    if !isempty(spec.det_angles_deg)
        w_min = minimum(_legendre_angular_weight(th, a2_raw, a4_raw) for th in spec.det_angles_deg)
        if w_min <= 0.0
            w_floor = 0.05
            scale = (1.0 - w_floor) / (1.0 - w_min)
            a2_eff = scale * a2_raw
            a4_eff = scale * a4_raw
        end
    end

    hist = simulate_3d_recoil_histories(
        Z1, A1, E0_MeV, layers;
        n_traj=n_traj, t_max_ps=t_max_ps, dt_ps=dt_ps,
        theta0_spread_rad=theta0_spread_rad, stopping_fn=stopping_fn, rng=rng,
    )
    K = build_tomography_kernel(
        hist, Float64(E_gamma_keV), spec.det_angles_deg, spec.E_edges_keV;
        response=response, a2=a2_eff, a4=a4_eff,
    )

    Y_obs = vec(spec.counts)
    Y_tot = sum(Y_obs)

    n_t = length(hist.t_grid_ps)
    t_edges = vcat([0.0], hist.t_grid_ps .+ 0.5 * hist.dt_ps)
    p_theory = Vector{Float64}(undef, n_t)
    for k in 1:(n_t - 1)
        p_theory[k] = exp(-t_edges[k] / tau_th_ps) - exp(-t_edges[k + 1] / tau_th_ps)
    end
    p_theory[n_t] = exp(-t_edges[n_t] / tau_th_ps)

    pred_raw = K * p_theory
    s_pred = sum(pred_raw)
    N0_theory = s_pred > 0.0 ? (Y_tot / s_pred) : 1.0
    Y_theory = N0_theory .* pred_raw

    chi2_theory = 0.0
    for (y, mu) in zip(Y_obs, Y_theory)
        mu_c = max(mu, 1e-12)
        chi2_theory += y > 0.0 ? 2.0 * (mu_c - y + y * log(y / mu_c)) : 2.0 * mu_c
    end

    lineshape_l1_rel_err = Y_tot > 0.0 ? sum(abs.(Y_theory .- Y_obs)) / Y_tot : 0.0

    fit = fit_dsam_lifetime(K, Y_obs, hist.t_grid_ps, hist.dt_ps; tau_grid_ps=tau_grid_ps)
    tau_fit_ps = fit.tau_ps
    rel_tau_err = abs(tau_fit_ps - tau_th_ps) / max(tau_th_ps, 1e-12)
    rl = invert_tomography_rl(K, Y_obs; n_iter=rl_iter)

    E_centers = 0.5 .* (spec.E_edges_keV[1:end-1] .+ spec.E_edges_keV[2:end])
    n_E = length(E_centers)
    n_det = length(spec.det_angles_deg)
    Y_th_mat = reshape(Y_theory, n_E, n_det)
    angle_centroids_obs_keV = Vector{Float64}(undef, n_det)
    angle_centroids_theory_keV = Vector{Float64}(undef, n_det)
    for d in 1:n_det
        col_obs = @view spec.counts[:, d]
        s_obs = sum(col_obs)
        angle_centroids_obs_keV[d] = s_obs > 0.0 ? sum(E_centers .* col_obs) / s_obs : Float64(E_gamma_keV)

        col_th = @view Y_th_mat[:, d]
        s_th = sum(col_th)
        angle_centroids_theory_keV[d] = s_th > 0.0 ? sum(E_centers .* col_th) / s_th : Float64(E_gamma_keV)
    end

    return (
        tau_theory_ps = tau_th_ps,
        tau_fit_ps = tau_fit_ps,
        rel_tau_err = rel_tau_err,
        a2 = a2_eff,
        a4 = a4_eff,
        chi2_theory = chi2_theory,
        fit = fit,
        rl = rl,
        Y_theory = Y_theory,
        lineshape_l1_rel_err = lineshape_l1_rel_err,
        angle_centroids_obs_keV = angle_centroids_obs_keV,
        angle_centroids_theory_keV = angle_centroids_theory_keV,
        a2_raw = a2_raw,
        a4_raw = a4_raw,
    )
end

end # module DopplerTomography
