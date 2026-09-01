"""Supplementary Figure S3 — heads×layers heatmap + hyperparameter bars."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .style import BLUE, ORANGE, RED, RES, save


def figS3_ablation():
    grid = pd.read_csv(RES / "ablation" / "heads_layers_grid.csv")
    fig, (ax_heat, ax_sens) = plt.subplots(1, 2, figsize=(11, 5))
    pivot = grid.pivot(index="n_heads", columns="n_layers", values="auc_cv").loc[[4, 8, 16], [1, 2, 3]]
    if "selected" in grid.columns and (grid["selected"] == 1).any():
        sel = grid.loc[grid["selected"] == 1].iloc[0]
    else:
        sel = grid.loc[grid["auc_cv"].idxmax()]
    sel_heads, sel_layers, sel_auc = int(sel["n_heads"]), int(sel["n_layers"]), float(sel["auc_cv"])
    vmin = float(pivot.values.min()) - 0.006
    vmax = float(pivot.values.max()) + 0.005
    im = ax_heat.imshow(pivot.values, cmap="YlOrRd", vmin=vmin, vmax=vmax, aspect="auto")
    ax_heat.set_xticks(range(3))
    ax_heat.set_xticklabels(["1 layer", "2 layers", "3 layers"], fontsize=10)
    ax_heat.set_yticks(range(3))
    ax_heat.set_yticklabels(["4 heads", "8 heads", "16 heads"], fontsize=10)
    ax_heat.set_xlabel("Transformer layers")
    ax_heat.set_ylabel("Attention heads")
    ax_heat.set_title("A   Ablation: AUC across transformer configurations", loc="left", fontsize=10.5)
    for i in range(3):
        for j in range(3):
            val = pivot.values[i, j]
            is_sel = int(pivot.index[i]) == sel_heads and int(pivot.columns[j]) == sel_layers
            txt = ("★ " if is_sel else "") + f"{val:.3f}"
            ax_heat.text(
                j, i, txt, ha="center", va="center", fontsize=10.5,
                fontweight="bold" if is_sel else "normal",
                color="white" if val > (sel_auc - 0.006) else "black",
            )
    fig.colorbar(im, ax=ax_heat, shrink=0.72, label="Mean AUC (5-fold CV)")

    sens = pd.read_csv(RES / "ablation" / "hyperparam_sensitivity.csv")
    order = [
        ("lr", "1e-3", "LR=1e-3", False),
        ("lr", "1e-4", "LR=1e-4\n(✓)", True),
        ("lr", "5e-5", "LR=5e-5", False),
        ("n_feat", "10", "10 feat.", False),
        ("n_feat", "18", "18 feat.\n(✓)", True),
        ("n_feat", "25", "25 feat.", False),
        ("dropout", "0.05", "Drop=0.05", False),
        ("dropout", "0.15", "Drop=0.15\n(✓)", True),
        ("dropout", "0.30", "Drop=0.30", False),
    ]
    best = {
        dim: str(sens.loc[sens.dimension == dim].sort_values("auc_cv").iloc[-1]["setting"])
        for dim in ("lr", "n_feat", "dropout")
    }
    categories, aucs_s, is_sel = [], [], []
    for dim, setting, lab, _preset in order:
        hit = sens.loc[(sens.dimension == dim) & (sens.setting.astype(str) == setting)]
        if hit.empty:
            continue
        categories.append(lab)
        aucs_s.append(float(hit["auc_cv"].iloc[0]))
        is_sel.append(setting == best[dim])
    floor = min(aucs_s) - 0.006
    bar_cols = [BLUE if s else (RED if a < sel_auc - 0.008 else ORANGE) for s, a in zip(is_sel, aucs_s)]
    bars = ax_sens.bar(range(len(categories)), [a - floor for a in aucs_s], bottom=floor, color=bar_cols, alpha=0.82, width=0.68)
    ax_sens.axhline(sel_auc, color=BLUE, lw=1.6, ls="--", label=f"Selected config (AUC={sel_auc:.3f})")
    ax_sens.set_xticks(range(len(categories)))
    ax_sens.set_xticklabels(categories, fontsize=9, rotation=30, ha="right")
    ax_sens.set_ylabel("Training-set 5-fold CV AUC")
    ax_sens.set_ylim(floor - 0.002, max(aucs_s) + 0.009)
    ax_sens.set_title("B   Hyperparameter sensitivity analysis", loc="left", fontsize=10.5)
    ax_sens.legend(fontsize=9, frameon=False)
    ax_sens.spines[["top", "right"]].set_visible(False)
    for bar_, a_, sel in zip(bars, aucs_s, is_sel):
        ax_sens.text(bar_.get_x() + bar_.get_width() / 2, a_ + 0.0004, f"{a_:.3f}", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold" if sel else "normal")
    for x_sep in [2.5, 5.5]:
        ax_sens.axvline(x_sep, color="#DDD", lw=1, ls=":")
    for xc, lbl in [(1.0, "Learning rate"), (4.0, "LASSO features"), (7.0, "Dropout rate")]:
        ax_sens.text(xc, -0.22, lbl, ha="center", fontsize=8.5, color="#666", style="italic",
                     transform=ax_sens.get_xaxis_transform())
    fig.tight_layout()
    save(fig, "figS3_ablation")


if __name__ == "__main__":
    figS3_ablation()
