"""Supplementary Figure S4 — institutional transportability (2×2)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import BLUE, GREEN, GREY, LGREY, ORANGE, PURPLE, RED, RES, TEAL, save


def figS4_institutional():
    inst = RES / "institutional"
    dsc = pd.read_csv(inst / "dsc_per_study.csv")
    icc = pd.read_csv(inst / "icc_features.csv")
    conc = pd.read_csv(inst / "concordance.csv")
    bench = pd.read_csv(RES / "segmentation" / "nnunet_dsc_benchmark_points.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6))
    ax_dsc, ax_icc, ax_til, ax_des = axes.ravel()

    ok = dsc.loc[dsc["completed"] == 1, "dice"].to_numpy()
    groups = [
        (f"Institutional\ncohort\n(n={len(ok)})", ok, BLUE),
        ("This study\nTCIA hold-out\n(Table S2)", bench.loc[bench.source == "This study", "dsc"].to_numpy(), GREY),
        ("Linton-Reid 2026\nKEM test\n(n=323)", bench.loc[bench.source == "Linton-Reid KEM", "dsc"].to_numpy(), LGREY),
    ]
    rng = np.random.default_rng(20260815)
    for pos, (lbl, vals, col) in enumerate(groups):
        bp = ax_dsc.boxplot(
            vals, positions=[pos], widths=0.55, patch_artist=True,
            medianprops=dict(color="white", lw=2.0),
            whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2),
            flierprops=dict(ms=4, marker="o", alpha=0.5),
        )
        bp["boxes"][0].set(facecolor=col, alpha=0.75)
        ax_dsc.scatter(rng.uniform(pos - 0.20, pos + 0.20, len(vals)), vals, c=col, alpha=0.55, s=22, zorder=3)
    n_ct, n_ok = int(dsc.shape[0]), int(len(ok))
    ax_dsc.axhline(ok.mean(), color=BLUE, lw=1.6, ls="--", label=f"Institutional mean DSC = {ok.mean():.2f}")
    ax_dsc.set_xticks(range(3))
    ax_dsc.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax_dsc.set_ylabel("Dice Similarity Coefficient (DSC)")
    ax_dsc.set_ylim(0.55, 1.02)
    ax_dsc.set_title(
        f"A   Frozen nnU-Net transferred without fine-tuning ({n_ok}/{n_ct} completed)",
        loc="left", fontsize=10.5,
    )
    ax_dsc.legend(fontsize=9, frameon=False, loc="lower left")
    ax_dsc.spines[["top", "right"]].set_visible(False)

    icc = icc.sort_values("icc")
    cols = [GREEN if v >= 0.75 else ORANGE for v in icc["icc"]]
    ax_icc.barh(np.arange(len(icc)), icc["icc"], color=cols, alpha=0.82, height=0.68)
    n_pass = int((icc["icc"] >= 0.75).sum())
    ax_icc.axvline(0.75, color=RED, lw=1.5, ls="--", label=f"ICC = 0.75 ({n_pass}/{len(icc)} above)")
    ax_icc.set_yticks(np.arange(len(icc)))
    ax_icc.set_yticklabels(icc["feature"], fontsize=7.8)
    ax_icc.set_xlabel("ICC(2,1), automated vs reference segmentation")
    ax_icc.set_xlim(0.0, 1.22)
    ax_icc.set_xticks(np.arange(0.0, 1.01, 0.2))
    ax_icc.set_title(
        "B   Radiomic feature reproducibility under a change of\n"
        "     segmentation source and scanner fleet",
        loc="left", fontsize=10.5,
    )
    ax_icc.legend(fontsize=9, frameon=False, loc="lower right")
    ax_icc.spines[["top", "right"]].set_visible(False)

    for ax, key, ylab, title, col in [
        (ax_til, "til", "TIL-rich tile attention fraction",
         "C   Radiology--pathology concordance: immune infiltration", TEAL),
        (ax_des, "desmo", "Desmoplastic tile attention fraction",
         "D   Radiology--pathology concordance: desmoplastic stroma", PURPLE),
    ]:
        sub = conc.loc[conc["axis"] == key]
        ax.scatter(sub["rad_risk"], sub["attn_frac"], s=46, c=col, alpha=0.75, edgecolor="white", lw=0.8, zorder=3)
        if len(sub) >= 2:
            slope, intercept = np.polyfit(sub["rad_risk"], sub["attn_frac"], 1)
            xs = np.linspace(sub["rad_risk"].min(), sub["rad_risk"].max(), 50)
            ax.plot(xs, slope * xs + intercept, color=col, lw=1.8, zorder=2)
        rho = float(sub["rho"].iloc[0]) if len(sub) else float("nan")
        pval = float(sub["p"].iloc[0]) if len(sub) else float("nan")
        ax.text(
            0.03, 0.95,
            f"Spearman $\\rho$ = {rho:+.2f}\n$p$ = {pval:.3f}   $n$ = {len(sub)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=LGREY, alpha=0.9),
        )
        ax.set_xlabel("Frozen radiomics risk score")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=(0, 0.025, 1, 1))
    save(fig, "figS4_institutional")


if __name__ == "__main__":
    figS4_institutional()
