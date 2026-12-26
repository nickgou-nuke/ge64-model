#!/usr/bin/env python3
"""
Generates the 3-panel RDDS Plunger decay, 5_1^- Bateman cascade, and distance-sensitivity
vector figure (/home/goutev/ge64-model/paper/fig_loi_rdds_bateman.pdf) for Ge64_AGATA_LOI_Revised.tex.

Uses exact CODATA/LOI kinematics:
  beta = 0.0407 => v = 12.2016 um/ps
  E_gamma(E3) = 2.970 MeV, b(E3) = 5/105
  Feeder 5_1^- lifetime: tau_f = 16.8 ps
  Models: VMI+Coriolis (7.72 ps, 21.8 W.u.), KSHELL 56Ni (18.05 ps, 9.32 W.u.),
          Gogny D1S SCCM (74.28 ps, 2.26 W.u.), E1-hindered M2 limit (110.0 ps).
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.1,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

OUT_PDF = "/home/goutev/ge64-model/paper/fig_loi_rdds_bateman.pdf"
V_UM_PS = 12.2016
TAU_FEED_PS = 16.8


def r_direct(d, tau):
    return np.exp(-d / (V_UM_PS * tau))


def r_bateman_fed(d, tau_i, tau_f=TAU_FEED_PS):
    if abs(tau_i - tau_f) < 1e-6:
        return (1.0 + d / (V_UM_PS * tau_i)) * np.exp(-d / (V_UM_PS * tau_i))
    return (tau_i * np.exp(-d / (V_UM_PS * tau_i)) - tau_f * np.exp(-d / (V_UM_PS * tau_f))) / (tau_i - tau_f)


def sensitivity_dR_dlntau(d, tau_i):
    x = d / (V_UM_PS * tau_i)
    return x * np.exp(-x)


def make_figure():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.85))
    d_grid = np.linspace(0.0, 1400.0, 700)
    d_opt = np.array([50.0, 150.0, 300.0, 600.0, 1200.0])

    models = [
        ("VMI+Coriolis ($21.8\\,\\mathrm{W.u.}$, $7.72\\,\\mathrm{ps}$)", 7.72, "#d95f02", ":"),
        ("KSHELL $^{56}$Ni ($9.32\\,\\mathrm{W.u.}$, $18.05\\,\\mathrm{ps}$)", 18.05, "#005a9c", "-"),
        ("Gogny D1S SCCM ($2.26\\,\\mathrm{W.u.}$, $74.28\\,\\mathrm{ps}$)", 74.28, "#1b9e77", "--"),
        ("$E1$-hindered upper ($110.0\\,\\mathrm{ps}$)", 110.0, "#7570b3", "-."),
    ]

    # ------------------------------------------------------------------
    # Panel (a): Direct / Gate-from-Above (747 keV gate)
    # ------------------------------------------------------------------
    for lbl, tau_i, col, ls in models:
        ax1.plot(d_grid, r_direct(d_grid, tau_i), color=col, linestyle=ls, label=lbl)

    r_ksh = r_direct(d_grid, 18.05)
    sig_gate75 = np.sqrt(np.clip(r_ksh * (1.0 - r_ksh) / 75.0, 0.0, None))
    ax1.fill_between(d_grid, np.clip(r_ksh - sig_gate75, 0.0, 1.0), np.clip(r_ksh + sig_gate75, 0.0, 1.0),
                     color="#005a9c", alpha=0.16, label=r"$\pm 1\sigma$ ($747\,\mathrm{keV}$ gate, $75\,\mathrm{cts/d}$)")

    r_pts = r_direct(d_opt, 18.05)
    sig_singles = np.sqrt(r_pts * (1.0 - r_pts) / 4500.0)
    ax1.errorbar(d_opt, r_pts, yerr=sig_singles, fmt="o", color="#005a9c",
                 markersize=4.5, capsize=2.5, elinewidth=1.1, zorder=5,
                 label=r"$\alpha$-singles ($4500\,\mathrm{cts/d}$)")

    for dm in d_opt:
        ax1.axvline(dm, color="#cccccc", linestyle=":", linewidth=0.75, zorder=0)
    ax1.set_xlim(0.0, 1400.0)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_xlabel(r"Plunger distance $d$ ($\mu\mathrm{m}$)")
    ax1.set_ylabel(r"Unshifted fraction $R_{\mathrm{dir}}(d)$")
    ax1.set_title(r"(a) Gate-from-Above ($747\,\mathrm{keV}$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax1.grid(alpha=0.22, linewidth=0.5)

    # ------------------------------------------------------------------
    # Panel (b): 5_1^- Feeder Bateman Cascade (tau_f = 16.8 ps)
    # ------------------------------------------------------------------
    for _, tau_i, col, ls in models:
        ax2.plot(d_grid, r_bateman_fed(d_grid, tau_i), color=col, linestyle=ls)

    ax2.plot(d_grid, r_direct(d_grid, 18.05), color="#005a9c", linestyle=":", linewidth=1.2, alpha=0.75,
             label=r"Direct $R_{\mathrm{dir}}$ ($18.05\,\mathrm{ps}$)")
    ax2.plot(d_grid, r_bateman_fed(d_grid, 18.05), color="#005a9c", linestyle="-", linewidth=1.9,
             label=r"Fed $R_{\mathrm{fed}}$ ($\tau_f=16.8\approx\tau_i$)")

    ax2.annotate(
        "Feeding shoulder\n($\\tau_f = 16.8\\,\\mathrm{ps} \\approx \\tau_i$)",
        xy=(220.0, r_bateman_fed(220.0, 18.05)),
        xytext=(460.0, 0.56),
        arrowprops=dict(arrowstyle="->", color="#005a9c", lw=1.0),
        fontsize=7.5, color="#005a9c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    for dm in d_opt:
        ax2.axvline(dm, color="#cccccc", linestyle=":", linewidth=0.75, zorder=0)
    ax2.set_xlim(0.0, 1400.0)
    ax2.set_ylim(0.0, 1.04)
    ax2.set_xlabel(r"Plunger distance $d$ ($\mu\mathrm{m}$)")
    ax2.set_ylabel(r"Unshifted fraction $R_{\mathrm{fed}}(d)$")
    ax2.set_title(r"(b) $5_1^-$-Fed Singles Bateman Cascade")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax2.grid(alpha=0.22, linewidth=0.5)

    # ------------------------------------------------------------------
    # Panel (c): Sensitivity |dR/d ln tau| vs. d with 5 optimal distances
    # ------------------------------------------------------------------
    for lbl, tau_i, col, ls in models:
        ax3.plot(d_grid, sensitivity_dR_dlntau(d_grid, tau_i), color=col, linestyle=ls)
        d_pk = V_UM_PS * tau_i
        if d_pk <= 1360.0:
            ax3.plot([d_pk], [np.exp(-1.0)], marker="v", color=col, markersize=4.5)

    for dm in d_opt:
        ax3.axvline(dm, color="#666666", linestyle="--", linewidth=0.85, zorder=1)
        ax3.text(dm + 12.0, 0.422, f"{int(dm)}", fontsize=7.0, color="#333333", ha="left")

    ax3.text(94.0, 0.378, r"$94$", fontsize=7.2, color="#d95f02", ha="center")
    ax3.text(235.0, 0.378, r"$220$", fontsize=7.2, color="#005a9c", ha="center")
    ax3.text(906.0, 0.378, r"$906\,\mu\mathrm{m}$", fontsize=7.2, color="#1b9e77", ha="center")

    ax3.set_xlim(0.0, 1400.0)
    ax3.set_ylim(0.0, 0.455)
    ax3.set_xlabel(r"Plunger distance $d$ ($\mu\mathrm{m}$)")
    ax3.set_ylabel(r"Sensitivity $|\partial R_{\mathrm{dir}} / \partial \ln\tau|$")
    ax3.set_title(r"(c) Optimal Distance Sensitivity")
    ax3.grid(alpha=0.22, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(OUT_PDF)
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    make_figure()
