#!/usr/bin/env python3
"""Privacy-utility curves vs nMSE for the matched-perturbation sweep (+ sanitizer operating point).
python scripts/plot_noise_sweep.py results/noise_sweep_band_matched.json [out_prefix]"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/noise_sweep_band_matched.json"
prefix = sys.argv[2] if len(sys.argv) > 2 else "figures/fig4_noise_sweep"
D = json.load(open(src, encoding="utf-8"))
grid = sorted(D["grid"], key=float)
x = np.array([float(g) for g in grid])
san = D.get("sanitizer_reference")

ATT = [("id_eegnet", "EEGNet", "C0"), ("id_shallow", "ShallowConvNet", "C1"),
       ("id_bp_lda", "BP-LDA", "C2"), ("id_cov_lda", "Cov-LDA", "C3")]
def curve(k):
    m = np.array([D["grid"][g]["summary"][k]["mean"] for g in grid])
    s = np.array([D["grid"][g]["summary"][k]["std"] for g in grid])
    return m, s

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), dpi=300)
for k, lab, c in ATT:
    m, s = curve(k)
    ax[0].errorbar(x, m, yerr=s, marker="o", ms=4, lw=1.5, capsize=2, color=c, label=f"{lab} (noise)")
    if san and k in san:
        ax[0].scatter([san["nmse"]["mean"]], [san[k]["mean"]], marker="*", s=130, color=c, edgecolor="k", zorder=5)
ax[0].axhline(100 / 106, ls=":", color="gray", lw=1)
ax[0].set_xscale("log"); ax[0].set_ylim(-2, 104)
ax[0].set_xlabel("per-trial nMSE (log scale)"); ax[0].set_ylabel("identification accuracy (%)")
ax[0].set_title("(a) Attacker accuracy vs. nMSE"); ax[0].grid(alpha=.3)
m, s = curve("mi_posthoc")
ax[1].errorbar(x, m, yerr=s, marker="o", ms=4, lw=1.5, capsize=2, color="k", label="EA + noise")
if san and "mi_posthoc" in san:
    ax[1].scatter([san["nmse"]["mean"]], [san["mi_posthoc"]["mean"]], marker="*", s=130, color="k", edgecolor="w", zorder=5, label="EA + Multi-Adv")
ax[1].axhline(50, ls=":", color="gray", lw=1)
ax[1].set_xscale("log"); ax[1].set_ylim(45, 90)
ax[1].set_xlabel("per-trial nMSE (log scale)"); ax[1].set_ylabel("MI utility (%)")
ax[1].set_title("(b) MI utility vs. nMSE"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
h, l = ax[0].get_legend_handles_labels()
star = plt.Line2D([], [], marker="*", ls="", color="gray", mec="k", ms=10, label="EA + Multi-Adv (λ=2.0)")
ax[0].legend(h + [star], l + [star.get_label()], fontsize=7, loc="lower left")
fig.tight_layout()
import os; os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
fig.savefig(prefix + ".png", dpi=300); fig.savefig(prefix + ".pdf")
print("saved", prefix + ".png/.pdf")
