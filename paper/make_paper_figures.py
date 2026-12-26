#!/usr/bin/env python3
"""
Generates publication-ready vector PDF figures for the Computer Physics Communications
manuscript (/home/goutev/ge64-model/paper/cpc_manuscript.tex) using exclusively
directly observed benchmarks from GB10, SO(88)/U(44) HFB, and 4-QN DMRG:
  - fig1_gb10_ozaki_scaling.pdf
  - fig2_cranked_hfb_alignment.pdf
  - fig3_dmrg_correlation_anatomy.pdf
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

OUT_DIR = "/home/goutev/ge64-model/paper/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def plot_fig1_gb10_scaling():
    N_vals = np.array([256, 512, 1024, 2048, 4096])

    # Exact values from sweep_ozaki_threshold.sh (task-2825.log)
    tflops_fp64 = np.array([0.26, 0.33, 0.35, 0.38, 0.40])
    tflops_s15 = np.array([0.91, 1.42, 1.91, 2.70, 4.31])
    tflops_s16 = np.array([0.62, 1.17, 1.82, 2.48, 4.17])
    rel_frob_s15 = np.array([5.754e-16, 7.828e-16, 1.089e-15, 1.527e-15, 2.147e-15])

    ms_blk_fp64 = np.array([0.038, 0.046, 0.206, 0.185, 0.632])
    ms_blk_s15 = np.array([0.019, 0.062, 0.177, 1.969, 4.872])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    ax1.plot(N_vals, tflops_s15, "o-", color="#005a9c", label="Ozaki-II CRT ($S=15$ moduli)")
    ax1.plot(N_vals, tflops_s16, "s--", color="#2b8cbe", label="Ozaki-II CRT ($S=16$ moduli)")
    ax1.plot(N_vals, tflops_fp64, "^-", color="#d95f02", label="Native cuBLAS FP64 (1:64 throttled)")

    ax1.annotate(
        "10.67$\\times$ speedup\n(4.31 vs. 0.40 TFLOPS)",
        xy=(4096, 4.31),
        xytext=(1350, 3.55),
        arrowprops=dict(arrowstyle="->", color="#005a9c", lw=1.1),
        fontsize=8.2,
        fontweight="bold",
        color="#003f6c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef7fc", ec="#005a9c", lw=0.7),
    )

    ax1.axvline(256, color="#666666", linestyle=":", lw=1.0)
    ax1.text(285, 2.20, "CRT Dispatch\nThreshold\n($N_{\\min}=256$)", fontsize=7.8, color="#444444")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(N_vals)
    ax1.set_xticklabels([str(n) for n in N_vals])
    ax1.set_xlabel("Matrix Dimension $N$ ($N \\times N$ Square Contraction)")
    ax1.set_ylabel("Effective Double-Precision Throughput (TFLOPS)")
    ax1.set_ylim(0.0, 4.85)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax1.set_title("(a) GB10 (sm_121) Dense GEMM Throughput")

    color_err = "#1b7837"
    ax2.plot(N_vals, rel_frob_s15, "D-", color=color_err, label="CRT ($S=15$) Rel. Frobenius Error")
    ax2.axhline(2.22e-16, color=color_err, linestyle=":", lw=1.0, label="IEEE binary64 $\\epsilon_{\\mathrm{mach}}$")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(N_vals)
    ax2.set_xticklabels([str(n) for n in N_vals])
    ax2.set_xlabel("Matrix Dimension $N$")
    ax2.set_ylabel(r"Relative Frobenius Error $\|C_{\mathrm{CRT}}-C_{\mathrm{ref}}\|_F/\|C_{\mathrm{ref}}\|_F$", color=color_err)
    ax2.tick_params(axis="y", labelcolor=color_err)
    ax2.set_ylim(1e-16, 1e-13)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.plot(N_vals, ms_blk_fp64, "v:", color="#7570b3", label="Block ($N\\times 4$) Native FP64 [ms]")
    ax2_r.plot(N_vals, ms_blk_s15, "x:", color="#e7298a", label="Block ($N\\times 4$) CRT $S=15$ [ms]")
    ax2_r.set_yscale("log")
    ax2_r.set_ylabel("Tall-Skinny Block Lanczos ($N\\times 4$) Time (ms)", color="#7570b3")
    ax2_r.tick_params(axis="y", labelcolor="#7570b3")
    ax2_r.set_ylim(1e-2, 2e1)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.5, frameon=True, framealpha=0.95)
    ax2.set_title("(b) IEEE-754 Fidelity & Tall-Skinny Routing")

    plt.tight_layout()
    out_pdf = os.path.join(OUT_DIR, "fig1_gb10_ozaki_scaling.pdf")
    plt.savefig(out_pdf)
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


def plot_fig2_cranked_hfb():
    # Exact values from ge64_hfb_grassmann.jl cranking sweep (task-2996.log)
    omega = np.array([0.00, 0.20, 0.40, 0.60, 0.80, 1.00, 1.20, 1.50])
    E_routh = np.array([-26.81982, -27.63886, -29.62548, -32.25721, -35.05295, -39.08990, -43.88990, -51.08990])
    Jx_tot = np.array([0.0000, 6.4769, 12.7226, 13.5678, 14.9015, 24.0000, 24.0000, 24.0000])
    Jx_g92 = np.array([0.0000, 4.4294, 8.9614, 8.9735, 9.5116, 16.0000, 16.0000, 16.0000])
    n_g92 = np.array([0.0000, 1.0000, 2.0000, 2.0000, 2.1540, 4.0000, 4.0000, 4.0000])
    delta_F = np.array([0.0000, 2.8389, 0.0000, 0.0000, 1.2170, 0.0000, 0.0000, 0.0000])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    ax1.plot(omega, Jx_tot, "o-", color="#005a9c", label=r"Total $\langle \hat{J}_x \rangle$ ($\hbar$)")
    ax1.plot(omega, Jx_g92, "s--", color="#2b8cbe", label=r"Intruder $\langle \hat{J}_x(0g_{9/2}) \rangle$ ($\hbar$)")
    ax1.axvspan(0.95, 1.55, color="#f0f0f0", alpha=0.8)
    ax1.text(1.01, 18.8, "Band Termination\n$J_{\\max} = 24\\,\\hbar$", fontsize=8.2, fontweight="bold", color="#333333")

    ax1_r = ax1.twinx()
    ax1_r.plot(omega, n_g92, "^-", color="#d95f02", label=r"Occupancy $\langle n(0g_{9/2}) \rangle$")
    ax1_r.set_ylabel(r"Intruder Occupancy $\langle n(0g_{9/2}) \rangle$", color="#d95f02")
    ax1_r.tick_params(axis="y", labelcolor="#d95f02")
    ax1_r.set_ylim(-0.2, 4.6)

    ax1.set_xlabel(r"Cranking Frequency $\hbar\omega$ (MeV)")
    ax1.set_ylabel(r"Aligned Angular Momentum ($\hbar$)", color="#005a9c")
    ax1.tick_params(axis="y", labelcolor="#005a9c")
    ax1.set_ylim(-1.0, 27.0)
    ax1.grid(True, linestyle="--", alpha=0.35)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.95)
    ax1.set_title(r"(a) Cranked $\mathrm{SO}(88)/\mathrm{U}(44)$ Spin Alignment")

    ax2.plot(omega, E_routh, "o-", color="#1b7837", label=r"Routhian $E'(\omega) = \langle \hat{H} - \omega\hat{J}_x \rangle$")
    om_tan = np.linspace(0.95, 1.52, 20)
    E_tan = -39.08990 - 24.0 * (om_tan - 1.00)
    ax2.plot(om_tan, E_tan, "k:", lw=1.4, label=r"Lean 4 Tangent: $dE'/d\omega = -24\,\hbar$")

    ax2_r = ax2.twinx()
    ax2_r.bar(omega, delta_F, width=0.06, alpha=0.35, color="#7570b3", edgecolor="#54278f", label=r"Pairing Norm $\|\Delta\|_F$ (MeV)")
    ax2_r.set_ylabel(r"Pairing Field Norm $\|\Delta\|_F$ (MeV)", color="#54278f")
    ax2_r.tick_params(axis="y", labelcolor="#54278f")
    ax2_r.set_ylim(0.0, 3.6)

    ax2.set_xlabel(r"Cranking Frequency $\hbar\omega$ (MeV)")
    ax2.set_ylabel("Cranked Routhian Energy $E'$ (MeV)", color="#1b7837")
    ax2.tick_params(axis="y", labelcolor="#1b7837")
    ax2.grid(True, linestyle="--", alpha=0.35)

    l1b, lb1b = ax2.get_legend_handles_labels()
    l2b, lb2b = ax2_r.get_legend_handles_labels()
    ax2.legend(l1b + l2b, lb1b + lb2b, loc="lower left", fontsize=7.8, frameon=True, framealpha=0.95)
    ax2.set_title("(b) Routhian Stationarity & Pairing Activation")

    plt.tight_layout()
    out_pdf = os.path.join(OUT_DIR, "fig2_cranked_hfb_alignment.pdf")
    plt.savefig(out_pdf)
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


def plot_fig3_dmrg_correlations():
    # Exact values from ge64_dmrg_qn4.jl (task-3083.log)
    chi_vals = np.array([32, 64, 128, 256, 384])
    E_0p = np.array([-26.68738, -27.72606, -28.84891, -29.58039, -30.05608])
    E_3m = np.array([-21.88201, -22.88356, -24.03549, -25.03915, -25.68643])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    ax1.plot(chi_vals, E_0p, "o-", color="#005a9c", label=r"4-QN DMRG $E(0^+_1)$ ($M=0,\pi=+$)")
    ax1.plot(chi_vals, E_3m, "s-", color="#d95f02", label=r"4-QN DMRG $E(3^-_1)$ ($M=3,\pi=-$)")
    ax1.axhline(-26.81982, color="#666666", linestyle="--", lw=1.1, label="Static HFB (-26.82 MeV)")
    ax1.axhline(-32.27321, color="#1b7837", linestyle=":", lw=1.3, label="Exact KSHELL $0^+_1$ (-32.27 MeV)")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(chi_vals)
    ax1.set_xticklabels([str(c) for c in chi_vals])
    ax1.set_xlabel(r"MPS Maximum Bond Dimension $\chi$")
    ax1.set_ylabel("Total Valence Energy (MeV)")
    ax1.set_ylim(-33.2, -20.8)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=7.6, frameon=True, framealpha=0.95)
    ax1.set_title(r"(a) 44-Orbital 4-QN DMRG Convergence ($^{64}\mathrm{Ge}$)")

    # Exact observed top I_ij pairs from task-3083.log (zero synthetic placeholders)
    labels = [
        r"$0^+_1$: $p1p_{3/2}\ (\pm\frac{1}{2})$ [time-rev]",
        r"$0^+_1$: $p0f_{5/2}\ (\pm\frac{5}{2})$ [time-rev]",
        r"$0^+_1$: $n1p_{3/2}\ (\pm\frac{3}{2})$ [time-rev]",
        r"$0^+_1$: $p1p_{3/2}$--$n1p_{3/2}$ [pn-fp]",
        r"$3^-_1$: $n1p_{3/2}\ (-\frac{3}{2},-\frac{1}{2})$ [same-tz]",
        r"$3^-_1$: $p1p_{3/2}\ (-\frac{3}{2},-\frac{1}{2})$ [same-tz]",
        r"$3^-_1$: $n0g_{9/2}\ (+\frac{5}{2},+\frac{3}{2})$ [same-tz]",
        r"$3^-_1$: $p0g_{9/2}\ (+\frac{5}{2})$--$n0g_{9/2}\ (+\frac{5}{2})$ [pn-oct]",
    ]
    vals = np.array([0.13702, 0.13697, 0.12669, 0.05749, 0.25397, 0.20099, 0.10952, 0.04726])
    colors = ["#005a9c", "#005a9c", "#005a9c", "#2b8cbe", "#d95f02", "#d95f02", "#d95f02", "#7570b3"]

    y = np.arange(len(labels))[::-1]
    ax2.barh(y, vals, color=colors, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlabel(r"Two-Orbital Mutual Information $I_{ij}$")
    ax2.set_xlim(0.0, 0.29)
    for yi, v in zip(y, vals):
        ax2.text(v + 0.004, yi, f"{v:.4f}", va="center", fontsize=7.4)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax2.set_title(r"(b) Top Observed $I_{ij}$: Kramers ($0^+_1$) $\to$ Aligned/Octupole ($3^-_1$)")

    plt.tight_layout()
    out_pdf = os.path.join(OUT_DIR, "fig3_dmrg_correlation_anatomy.pdf")
    plt.savefig(out_pdf)
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    plot_fig1_gb10_scaling()
    plot_fig2_cranked_hfb()
    plot_fig3_dmrg_correlations()
