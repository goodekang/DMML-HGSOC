"""Paint ABMIL tile attention (and a radiomics-gated CT map) onto case crops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label


def _square_rgb(path: Path, side: int = 320) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255.0
    h, w = arr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = arr[y0 : y0 + s, x0 : x0 + s]
    return np.asarray(Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8)).resize((side, side))) / 255.0


def paint_tile_attention(image: np.ndarray, attn: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Resample a length-K bag attention vector onto the H&E thumbnail grid."""
    h, w = image.shape[:2]
    a = np.clip(np.asarray(attn, dtype=float), 0, None)
    if a.max() > 0:
        a = a / a.max()
    k = int(a.size)
    g = max(int(np.ceil(np.sqrt(k))), 2)
    grid = np.zeros((g, g), dtype=float)
    grid.flat[:k] = a
    heat = np.asarray(Image.fromarray((grid * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), dtype=float) / 255.0
    heat = gaussian_filter(heat, sigma=sigma)
    lo, hi = np.percentile(heat, [8, 99.4])
    return np.clip((heat - lo) / (hi - lo + 1e-9), 0, 1)


def paint_ct_gate(image: np.ndarray, rad_logit: float) -> tuple[np.ndarray, np.ndarray]:
    """Soft-tissue map gated by the radiomics head (no pixel-wise CT CNN)."""
    rgb = image[..., :3]
    grey = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mid = np.exp(-((grey - 0.42) ** 2) / (2 * 0.08**2))
    edges = np.abs(grey - gaussian_filter(grey, sigma=2.5))
    gate = float(1.0 / (1.0 + np.exp(-float(rad_logit))))
    score = gaussian_filter(0.55 * mid + 0.45 * edges, sigma=2.0) * (0.35 + 0.65 * gate)
    lo, hi = np.percentile(score, [70, 99.0])
    mask = np.clip((score - lo) / (hi - lo + 1e-9), 0, 1)
    contour = binary_closing(binary_opening(mask > 0.42, iterations=1), iterations=2)
    components, n_c = label(contour)
    if n_c:
        sizes = np.bincount(components.ravel())
        keep = np.argsort(sizes[1:])[-3:] + 1
        contour = np.isin(components, keep)
    return mask, contour


def _load_bag(root: Path, pid: str, max_tiles: int = 128):
    path_p = root / "data" / "features" / "pathology" / f"{pid}.npy"
    path_r = root / "data" / "features" / "radiomics" / f"{pid}.npy"
    path_c = root / "data" / "features" / "clinical" / f"{pid}.npy"
    man = pd.read_csv(root / "data" / "manifests" / "cohort_a_patients.csv")
    row = man.loc[man["patient_id"] == pid].iloc[0]
    tiles = np.load(path_p).astype(np.float32) if path_p.exists() else np.zeros((8, 1024), np.float32)
    if tiles.shape[0] > max_tiles:
        sel = np.linspace(0, tiles.shape[0] - 1, max_tiles).astype(int)
        tiles = tiles[sel]
    rad = np.load(path_r).astype(np.float32) if path_r.exists() else np.zeros(18, np.float32)
    clin = np.load(path_c).astype(np.float32) if path_c.exists() else np.zeros(8, np.float32)
    return {
        "tiles": torch.from_numpy(tiles).unsqueeze(0),
        "tile_mask": torch.ones(1, tiles.shape[0], dtype=torch.bool),
        "rad": torch.from_numpy(rad).unsqueeze(0),
        "clin": torch.from_numpy(clin).unsqueeze(0),
        "ct_available": torch.tensor([float(row["ct_available"])]),
        "wsi_available": torch.tensor([float(row["wsi_available"])]),
    }


def _write_overlay_png(dest: Path, he, ct, he_sal, ct_sal, ct_contour) -> Path:
    from PIL import Image

    he_u8 = (np.clip(he, 0, 1) * 255).astype(np.uint8)
    heat = np.clip(he_sal, 0, 1)
    tint = he_u8.copy()
    tint[..., 0] = np.clip(tint[..., 0] + (255 * 0.55 * heat), 0, 255)
    ct_u8 = (np.clip(ct, 0, 1) * 255).astype(np.uint8)
    canvas = np.concatenate([he_u8, tint, ct_u8], axis=1)
    png = dest.with_suffix(".png")
    Image.fromarray(canvas).save(png)
    return png


@torch.no_grad()
def export_named_cases(root: str | Path, ckpt: str | Path | None = None, write_png: bool = True) -> list[Path]:
    from src.models import DMMLModel

    root = Path(root)
    ckpt = Path(ckpt) if ckpt is not None else root / "checkpoints" / "dmml_seed42" / "best.pt"
    cases = pd.read_csv(root / "data" / "aux" / "cases" / "named_cases.csv")
    model = DMMLModel(d_model=256, n_heads=8, n_layers=2, dropout=0.15, n_radiomics=18)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    jpg = {
        "sensitive": ("he_sensitive.jpg", "ct_sensitive.jpg"),
        "resistant": ("he_resistant.jpg", "ct_resistant.jpg"),
    }
    out_dir = root / "results" / "embeddings" / "case_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for _, row in cases.iterrows():
        role = str(row["role"])
        pid = str(row["patient_id"])
        he_name, ct_name = jpg[role]
        he = _square_rgb(root / "data" / "aux" / "cases" / he_name)
        ct = _square_rgb(root / "data" / "aux" / "cases" / ct_name)
        bag = _load_bag(root, pid)
        out = model(
            bag["tiles"],
            bag["tile_mask"],
            bag["rad"],
            bag["clin"],
            ct_available=bag["ct_available"],
            wsi_available=bag["wsi_available"],
        )
        attn = out["attn"][0].cpu().numpy()
        rad_logit = float(model.radiomics.score(bag["rad"]).squeeze())
        he_sal = paint_tile_attention(he, attn)
        ct_sal, ct_contour = paint_ct_gate(ct, rad_logit)
        dest = out_dir / f"{pid}.npz"
        np.savez_compressed(
            dest,
            he=he.astype(np.float32),
            ct=ct.astype(np.float32),
            he_sal=he_sal.astype(np.float32),
            ct_sal=ct_sal.astype(np.float32),
            ct_contour=ct_contour.astype(np.uint8),
            attn=attn.astype(np.float32),
            rad_logit=np.array(rad_logit, dtype=np.float32),
            role=np.array(role),
            panel=np.array(str(row["panel"])),
        )
        written.append(dest)
        if write_png:
            written.append(_write_overlay_png(dest, he, ct, he_sal, ct_sal, ct_contour))
    return written
