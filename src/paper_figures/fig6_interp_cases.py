"""Figure 6 — UMAP, TIL attention, paired TCIA-overlap case panels."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from PIL import Image

from .style import AUX, BLUE, LGREY, RED, RES, save


def _load_case_bundle(patient_id: str):
    path = RES / "embeddings" / "case_overlays" / f"{patient_id}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _load_jpg(name: str, side: int = 320):
    path = AUX / name
    if not path.exists():
        return None
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255.0
    h, w = arr.shape[:2]
    side0 = min(h, w)
    y0, x0 = (h - side0) // 2, (w - side0) // 2
    crop = arr[y0 : y0 + side0, x0 : x0 + side0]
    return np.asarray(Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8)).resize((side, side))) / 255.0


def _case_panel(ax, letter, label, border_col, bundle, p_resistant, fallback_he, fallback_ct):
    ax.axis("off")
    ax.set_title(f"{letter}   {label}", loc="left", fontsize=10.5, fontweight="semibold", pad=4)
    if bundle is not None:
        histology = bundle["he"]
        ct_image = bundle["ct"]
        he_sal = bundle["he_sal"]
        ct_sal = bundle["ct_sal"]
        ct_contour = bundle["ct_contour"]
    else:
        histology, ct_image = fallback_he, fallback_ct
        he_sal = ct_sal = ct_contour = None
        if histology is None or ct_image is None:
            ax.text(0.5, 0.5, "case assets missing", ha="center", va="center")
            return

    pane_y, pane_h, pane_w = 0.16, 0.76, 0.46
    ax_wsi = ax.inset_axes([0.0, pane_y, pane_w, pane_h])
    ax_wsi.imshow(histology, aspect="auto")
    if he_sal is not None:
        ax_wsi.imshow(he_sal, cmap="inferno", aspect="auto", alpha=np.clip(0.62 * he_sal, 0, 0.68), vmin=0, vmax=1)
    ax_wsi.set_xticks([])
    ax_wsi.set_yticks([])
    ax_wsi.set_title("H&E attention", fontsize=9)
    for sp in ax_wsi.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(2)

    ax_ct = ax.inset_axes([0.52, pane_y, pane_w, pane_h])
    ax_ct.imshow(ct_image, aspect="auto")
    if ct_sal is not None:
        ax_ct.imshow(ct_sal, cmap="magma", aspect="auto", alpha=np.clip(0.40 * ct_sal, 0, 0.48), vmin=0, vmax=1)
        ax_ct.contour(ct_contour.astype(float), levels=[0.5], colors=["#27AE60"], linewidths=[1.2], alpha=0.85)
    ax_ct.set_xticks([])
    ax_ct.set_yticks([])
    ax_ct.set_title("CE-CT overlay", fontsize=9)
    for sp in ax_ct.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(2)

    if np.isfinite(p_resistant):
        ax.text(
            0.5,
            0.035,
            f"P(resistant) = {p_resistant:.2f}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#333333",
            bbox=dict(fc="#F7F7F7", ec=border_col, lw=1.0, boxstyle="round,pad=0.25"),
        )


def fig6_interp_cases():
    fig = plt.figure(figsize=(11, 8.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.05], hspace=0.24, wspace=0.28)

    ax_umap = fig.add_subplot(gs[0, 0])
    umap = pd.read_csv(RES / "embeddings" / "patient_umap_response.csv")
    for lab, color in [("Sensitive", BLUE), ("Resistant", RED)]:
        sub = umap[umap["response"] == lab]
        ax_umap.scatter(
            sub["umap_x"], sub["umap_y"], c=color, s=13, alpha=0.58, label=f"Platinum-{lab.lower()}", edgecolors="none"
        )
    if "phenotype" in umap.columns:
        titles = {0: "C1: TIL-rich / papillary", 1: "C2: Desmoplastic / solid", 2: "C3: Necrosis-rich"}
        span = np.ptp(umap[["umap_x", "umap_y"]].to_numpy(), axis=0) + 1e-9
        offsets = {0: (0.00, 0.12), 1: (0.00, -0.14), 2: (0.12, 0.10)}
        for g, title in titles.items():
            idx = umap["phenotype"] == g
            if not idx.any():
                continue
            peak = umap.loc[idx, ["umap_x", "umap_y"]].median().to_numpy() + np.array(offsets[g]) * span
            resp = umap.loc[idx, "response"]
            if g == 0:
                note = f"{title}\n{100 * (resp == 'Sensitive').mean():.1f}% sensitive"
            elif g == 1:
                note = f"{title}\n{100 * (resp == 'Resistant').mean():.1f}% resistant"
            else:
                note = f"{title}\nmixed (~{100 * (resp == 'Sensitive').mean():.0f}% sens.)"
            ax_umap.text(
                peak[0], peak[1], note, ha="center", va="center", fontsize=8.0, color="#222",
                bbox=dict(fc="white", ec="none", alpha=0.62, pad=0.2),
            )
    ax_umap.set_xlabel("UMAP 1")
    ax_umap.set_ylabel("UMAP 2")
    ax_umap.set_title("A   UNI patient embeddings (n=533)", loc="left")
    ax_umap.legend(fontsize=9, markerscale=1.5, frameon=False, loc="lower right")
    ax_umap.spines[["top", "right"]].set_visible(False)

    ax_viol = fig.add_subplot(gs[0, 1])
    attn = pd.read_csv(RES / "embeddings" / "til_attention_scores.csv")
    rich = attn.loc[attn.group == "TIL-rich", "attn"].to_numpy() * 1e3
    poor = attn.loc[attn.group == "TIL-poor", "attn"].to_numpy() * 1e3
    parts = ax_viol.violinplot([rich, poor], positions=range(2), showmedians=True, showextrema=True)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor([BLUE, LGREY][i])
        pc.set_alpha(0.68)
    for part in ["cmedians", "cmins", "cmaxes", "cbars"]:
        parts[part].set_edgecolor("#333")
    ax_viol.set_xticks(range(2))
    ax_viol.set_xticklabels(["TIL-rich", "TIL-poor"])
    ax_viol.set_xlim(-0.65, 1.65)
    ax_viol.set_ylabel("Mean attention $a_k$ (×10⁻³)")
    ax_viol.set_title("B   Attention in platinum-sensitive slides", loc="left")
    bracket_y = max(rich.max(), poor.max()) + 0.35
    ax_viol.plot([0, 0, 1, 1], [bracket_y - 0.12, bracket_y, bracket_y, bracket_y - 0.12], color="#333", lw=1.0)
    ax_viol.text(0.5, bracket_y + 0.08, "***", ha="center", va="bottom", fontsize=10)
    ax_viol.set_ylim(top=bracket_y + 0.65)
    ax_viol.spines[["top", "right"]].set_visible(False)

    scores = pd.read_csv(RES / "embeddings" / "case_demo_scores.csv")
    cases = [
        ("C", "Platinum-sensitive case", BLUE, "sensitive", "he_sensitive.jpg", "ct_sensitive.jpg"),
        ("D", "Platinum-resistant case", RED, "resistant", "he_resistant.jpg", "ct_resistant.jpg"),
    ]
    for col, (letter, label, border, role, he_name, ct_name) in enumerate(cases):
        ax = fig.add_subplot(gs[1, col])
        hit = scores.loc[scores["role"] == role]
        pid = str(hit.iloc[0]["patient_id"]) if len(hit) else role
        p_res = float(hit.iloc[0]["p_resistant"]) if len(hit) else float("nan")
        _case_panel(
            ax, letter, label, border,
            _load_case_bundle(pid), p_res,
            _load_jpg(he_name), _load_jpg(ct_name),
        )

    save(fig, "fig6_interp_cases")


if __name__ == "__main__":
    fig6_interp_cases()
