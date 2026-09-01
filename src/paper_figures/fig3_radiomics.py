"""Figure 3 — LASSO path + SHAP beeswarm (results/radiomics)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .style import ORANGE, RED, RES, save


def fig3_radiomics():
    z = np.load(RES / "radiomics" / "lasso_path.npz")
    bees = np.load(RES / "radiomics" / "shap_beeswarm.npz", allow_pickle=True)
    fig, (ax_lasso, ax_shap) = plt.subplots(1, 2, figsize=(10.5, 4.8))

    lambdas = z["lambdas"]
    coefs = z["coef_path"]
    active = (np.abs(coefs) > 1e-6).sum(axis=0)
    idx_1se = int(np.argmin(np.abs(active - 18)))
    idx_min = max(idx_1se - 6, 0)
    selected = np.flatnonzero(np.abs(coefs[:, idx_1se]) > 1e-6)
    for i in range(coefs.shape[0]):
        lw = 1.8 if i in selected else 0.8
        alp = 0.95 if i in selected else 0.50
        col = plt.cm.tab20(i % 20) if i in selected else "#B0B0B0"
        ax_lasso.plot(np.log10(lambdas), coefs[i], lw=lw, alpha=alp, color=col)
    ax_lasso.axvline(np.log10(lambdas[idx_min]), color=RED, lw=1.5, ls="--", label=r"$\lambda_{min}$")
    ax_lasso.axvline(np.log10(lambdas[idx_1se]), color=ORANGE, lw=1.5, ls=":", label=r"$\lambda_{min}$+1SE (18 features)")
    ax_lasso.set_xlabel(r"log$_{10}(\lambda)$")
    ax_lasso.set_ylabel("Coefficient")
    ax_lasso.set_title("A   LASSO regularisation path", loc="left")
    ax_lasso.legend(fontsize=9, frameon=False)
    ax_lasso.spines[["top", "right"]].set_visible(False)

    shap = bees["shap"]
    vals = bees["values"]
    names = list(bees["feature_names"])
    mean_abs = np.mean(np.abs(shap), axis=1)
    order = np.argsort(mean_abs)
    rng = np.random.default_rng(20)
    for y, fi in enumerate(order):
        jitter = rng.normal(0, 0.14, shap.shape[1])
        ax_shap.scatter(
            shap[fi], y + jitter, c=vals[fi], cmap="RdBu_r", s=9, alpha=0.68, vmin=-1, vmax=1
        )
    ax_shap.set_yticks(range(len(names)))
    ax_shap.set_yticklabels([names[i] for i in order], fontsize=8.2)
    ax_shap.set_xlabel("SHAP value (impact on model output)")
    ax_shap.set_title("B   SHAP beeswarm — 18 selected features", loc="left")
    ax_shap.axvline(0, color="#888", lw=0.8, ls="--")
    ax_shap.spines[["top", "right"]].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-1, vmax=1))
    cb = fig.colorbar(sm, ax=ax_shap, shrink=0.7, pad=0.01)
    cb.set_label("Feature value (normalised)", fontsize=8.5)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["Low", "Mid", "High"], fontsize=8.2)
    fig.tight_layout()
    save(fig, "fig3_radiomics")


if __name__ == "__main__":
    fig3_radiomics()
