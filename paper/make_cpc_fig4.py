#!/usr/bin/env python3
"""
Generate Fig. 4 (figures/fig4_bruhat_horizon_and_phase.pdf) for cpc_manuscript.tex
using exclusively directly observed data from unified_framework_report.md and ge_chain_tz_loisupport.jl.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.05]})

# --- Panel (a): Kato lambda_min(Upsilon) and 80Br Chiral Order Parameter ---
w_5 = np.array([0.00, 0.20, 0.40, 0.60, 0.80])
se68_56 = np.array([1.0, 7.7727e-02, 6.9982e-02, 8.6892e-07, 4.9146e-07])
se68_40 = np.array([1.0, 9.9466e-01, 9.7920e-01, 9.5301e-01, 9.1597e-01])
kr72_co = np.array([1.0, 9.2049e-01, 4.0907e-05, 6.3747e-03, 2.3965e-05])
kr72_yr = np.array([1.0, 9.9248e-01, 9.6874e-01, 9.2476e-01, 8.5108e-01])

w_br = np.array([0.00, 0.40, 0.80])
br80_pa = np.array([0.874074, 0.007379, 0.005276])

ax1.semilogy(w_5, se68_56, "o-",  color="#d95f02", lw=1.9, ms=5, label=r"$^{68}\mathrm{Se}/^{56}\mathrm{Ni}$ coexist ($\Upsilon(\omega)$)")
ax1.semilogy(w_5, se68_40, "s--", color="#7570b3", lw=1.6, ms=4.5, label=r"$^{68}\mathrm{Se}/^{40}\mathrm{Ca}$ oblate ($\Upsilon(\omega)$)")
ax1.semilogy(w_5, kr72_co, "^-",  color="#1b9e77", lw=2.0, ms=5.5, label=r"$^{72}\mathrm{Kr}/^{56}\mathrm{Ni}$ prolate ($\Upsilon(\omega)$)")
ax1.semilogy(w_5, kr72_yr, "v--", color="#386cb0", lw=1.6, ms=4.5, label=r"$^{72}\mathrm{Kr}/^{56}\mathrm{Ni}$ yrast oblate")
ax1.semilogy(w_br, br80_pa, "D-", color="#b2182b", lw=2.1, ms=5.5, label=r"$^{80}\mathrm{Br}$ PA chiral $\max_k\lambda_{\min}(\Upsilon_{\chi_k})$")

ax1.set_xlabel(r"Cranking frequency $\hbar\omega$ (MeV)")
ax1.set_ylabel(r"Kato horizon invariant $\lambda_{\min}(\Upsilon)$")
ax1.set_title(r"(a) Thouless/Bruhat Crossings & $^{80}\mathrm{Br}$ Chiral Suppression")
ax1.set_xlim(-0.03, 0.84)
ax1.set_ylim(1e-7, 2.2)
ax1.grid(True, which="both", linestyle=":", alpha=0.4)
ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

# --- Panel (b): Full-HO (Q_full, gamma_full) across A = 64--72 ---
# N = Z chain
nz_pts = [
    (24.75, 19.72, r"$^{64}\mathrm{Ge}$ ($0g_{9/2}^0$)", (4, 5)),
    (39.33, 34.53, r"$^{68}\mathrm{Se}$ ($0g_{9/2}^4$)", (-18, 7)),
    (45.48, 60.00, r"$^{72}\mathrm{Kr}$ g.s.", (-48, -12)),
    (42.41, 23.97, r"$^{72}\mathrm{Kr}$ ($0g_{9/2}^6$)", (-52, -13)),
]
# Tz > 0 points
tz_pts = [
    (22.31, 0.00,  r"$^{64}\mathrm{Zn}$ ($T_z=+2$)", (-10, 8)),
    (32.97, 29.87, r"$^{66}\mathrm{Ge}$ ($+1$)", (-45, 5)),
    (33.35, 25.17, r"$^{68}\mathrm{Ge}$ ($+2$)", (5, -10)),
    (40.71, 39.62, r"$^{70}\mathrm{Se}$ min.1", (-18, 8)),
    (40.27, 60.00, r"$^{70}\mathrm{Se}$ min.2", (-52, -12)),
]

# Connect N=Z g.s. trajectory 64Ge -> 68Se -> 72Kr g.s.
ax2.plot([24.75, 39.33, 45.48], [19.72, 34.53, 60.00], "-", color="#1f4e79", lw=1.7, alpha=0.75, label=r"$N=Z$ g.s. path ($64\to 68\to 72$)")
# Connect 64Ge -> 66Ge -> 68Ge
ax2.plot([24.75, 32.97, 33.35], [19.72, 29.87, 25.17], "--", color="#d95f02", lw=1.4, alpha=0.75, label=r"Ge chain ($T_z = 0\to +1\to +2$)")

ax2.scatter([p[0] for p in nz_pts], [p[1] for p in nz_pts], s=58, c="#1f4e79", marker="o", edgecolor="black", zorder=5, label=r"$N=Z$ minima")
ax2.scatter([p[0] for p in tz_pts], [p[1] for p in tz_pts], s=58, c="#d95f02", marker="s", edgecolor="black", zorder=5, label=r"$T_z=+1,+2$ minima")

for qv, gv, txt, off in nz_pts:
    ax2.annotate(txt, (qv, gv), xytext=off, textcoords="offset points", fontsize=8.0, color="#123250", fontweight="bold")
for qv, gv, txt, off in tz_pts:
    ax2.annotate(txt, (qv, gv), xytext=off, textcoords="offset points", fontsize=8.0, color="#8c3b00")

ax2.axhline(30.0, color="gray", ls=":", lw=0.9, alpha=0.6)
ax2.text(20.6, 31.2, r"Max.\ triaxiality ($\gamma=30^\circ$)", fontsize=7.5, color="gray")
ax2.set_xlabel(r"Full-HO quadrupole magnitude $Q_{\mathrm{full}}$ ($b^2$ units)")
ax2.set_ylabel(r"Bohr triaxiality $\gamma_{\mathrm{full}}$ (deg)")
ax2.set_title(r"(b) Full-HO ($r^2 Y_{2\mu}$) Shape Map ($^{56}\mathrm{Ni}$ core)")
ax2.set_xlim(20.0, 48.0)
ax2.set_ylim(-5.0, 66.0)
ax2.grid(True, linestyle=":", alpha=0.4)
ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

fig.tight_layout(pad=1.0)
out_pdf = "/home/goutev/ge64-model/paper/figures/fig4_bruhat_horizon_and_phase.pdf"
fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
print(f"Wrote {out_pdf}")
