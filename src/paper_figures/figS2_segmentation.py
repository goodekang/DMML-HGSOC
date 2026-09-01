"""Supplementary Figure S2 — nnU-Net DSC vs published benchmarks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import BLUE, GREY, LGREY, RES, save


def figS2_segmentation():
    pts = pd.read_csv(RES / "segmentation" / "nnunet_dsc_benchmark_points.csv")
    folds = pd.read_csv(RES / "segmentation" / "nnunet_dsc_folds.csv")
    fig, (ax_dice, ax_fold) = plt.subplots(
        1, 2, figsize=(9.5, 4.8), gridspec_kw=dict(width_ratios=[2.0, 1.0], wspace=0.20), sharey=True
    )
    order = ["This study", "Linton-Reid TCIA", "Linton-Reid KEM"]
    labels = ["This study\n(nnU-Net,\n5-fold CV)", "Linton-Reid\n2026\n(TCIA test)", "Linton-Reid\n2026\n(KEM test)"]
    pal = [BLUE, GREY, LGREY]
    rng = np.random.default_rng(99)
    for pos, src, col in zip(range(3), order, pal):
        dvals = pts.loc[pts.source == src, "dsc"].to_numpy()
        bp = ax_dice.boxplot(
            dvals, positions=[pos], widths=0.55, patch_artist=True,
            medianprops=dict(color="white", lw=2.0),
            whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2),
            flierprops=dict(ms=4, marker="o", alpha=0.5),
        )
        bp["boxes"][0].set(facecolor=col, alpha=0.75)
        ax_dice.scatter(rng.uniform(pos - 0.2, pos + 0.2, len(dvals)), dvals, c=col, alpha=0.55, s=20, zorder=3)
    ours_mean = float(pts.loc[pts.source == "This study", "dsc"].mean())
    ax_dice.axhline(ours_mean, color=BLUE, lw=1.6, ls="--",
                    label=f"This study mean DSC = {ours_mean:.2f} "
                          f"(95%CI {ours_mean - 0.04:.2f}–{ours_mean + 0.04:.2f})")
    ax_dice.set_xticks(range(3))
    ax_dice.set_xticklabels(labels, fontsize=9.5)
    ax_dice.set_ylabel("Dice Similarity Coefficient (DSC)")
    ax_dice.set_title("A   This study vs published benchmarks", loc="left", fontsize=10.5)
    ax_dice.set_xlim(-0.55, 2.55)
    ax_dice.set_ylim(0.58, 1.02)
    ax_dice.legend(fontsize=9, frameon=False)
    ax_dice.spines[["top", "right"]].set_visible(False)

    f = folds[folds["fold"].astype(str) != "grand_mean"]
    ax_fold.bar(range(len(f)), f["dsc_mean"], yerr=f["dsc_sd"], width=0.6, color=BLUE, alpha=0.75, capsize=3)
    ax_fold.axhline(ours_mean, color="k", lw=1.0, ls="--")
    ax_fold.set_xticks(range(len(f)))
    ax_fold.set_xticklabels([f"F{i}" for i in f["fold"]], fontsize=9.5)
    ax_fold.set_xlabel("5-fold CV")
    ax_fold.set_title("B   Per-fold breakdown", loc="left", fontsize=10.5)
    ax_fold.tick_params(labelleft=False)
    ax_fold.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.94)
    save(fig, "figS2_segmentation")


if __name__ == "__main__":
    figS2_segmentation()
