"""Forward one TCIA-overlap case through the frozen DMML checkpoint.

The two cases are the paired interpretability examples (sensitive / resistant).
The printed P(resistant) is computed from the live 128-tile linspace forward.

Usage:
    python examples/infer_one_slide.py
    python examples/infer_one_slide.py --case resistant
    python examples/infer_one_slide.py --case both
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.sampling import linspace_indices
from src.models import DMMLModel
from src.survival import landmark_survival, risk_from_logits
from src.utils import device_name, load_checkpoint, now_ts, resolve_device


def _load_bag(pid: str, max_tiles: int = 128):
    path_p = ROOT / "data" / "features" / "pathology" / f"{pid}.npy"
    path_r = ROOT / "data" / "features" / "radiomics" / f"{pid}.npy"
    path_c = ROOT / "data" / "features" / "clinical" / f"{pid}.npy"
    man = pd.read_csv(ROOT / "data" / "manifests" / "cohort_a_patients.csv")
    row = man.loc[man["patient_id"] == pid].iloc[0]
    tiles = np.load(path_p).astype(np.float32) if path_p.exists() else np.zeros((8, 1024), np.float32)
    n_full = int(tiles.shape[0])
    if tiles.shape[0] > max_tiles:
        tiles = tiles[linspace_indices(tiles.shape[0], max_tiles)]
    rad = np.load(path_r).astype(np.float32) if path_r.exists() else np.zeros(18, np.float32)
    clin = np.load(path_c).astype(np.float32) if path_c.exists() else np.zeros(8, np.float32)
    return {
        "tiles": torch.from_numpy(tiles).unsqueeze(0),
        "tile_mask": torch.ones(1, tiles.shape[0], dtype=torch.bool),
        "rad": torch.from_numpy(rad).unsqueeze(0),
        "clin": torch.from_numpy(clin).unsqueeze(0),
        "ct_available": torch.tensor([float(row["ct_available"])]),
        "wsi_available": torch.tensor([float(row["wsi_available"])]),
        "y_resp": float(row["platinum_resistant"]),
        "n_full": n_full,
    }


def _load_cases() -> pd.DataFrame:
    path = ROOT / "data" / "aux" / "cases" / "named_cases.csv"
    if not path.exists():
        raise SystemExit(f"missing {path.as_posix()}; expected the paired TCIA-overlap case list")
    return pd.read_csv(path)


def infer_case(model: DMMLModel, pid: str, device: torch.device, saliency: bool = True) -> dict:
    bag = _load_bag(pid)
    tiles = bag["tiles"].to(device)
    mask = bag["tile_mask"].to(device)
    rad = bag["rad"].to(device)
    clin = bag["clin"].to(device)
    ct = bag["ct_available"].to(device)
    wsi = bag["wsi_available"].to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(tiles, mask, rad, clin, ct_available=ct, wsi_available=wsi)
        p_res = float(torch.sigmoid(out["logit_resp"])[0])
        risk = float(risk_from_logits(out["logit_surv"])[0])
        s12 = float(landmark_survival(out["logit_surv"], 12.0)[0])
        s36 = float(landmark_survival(out["logit_surv"], 36.0)[0])
        attn = out["attn"][0].detach().cpu().numpy()
        # bag-noise stability (does not replace the printed P)
        tta = []
        for _ in range(8):
            noisy = tiles + 0.02 * torch.randn_like(tiles)
            o = model(noisy, mask, rad, clin, ct_available=ct, wsi_available=wsi)
            tta.append(float(torch.sigmoid(o["logit_resp"])[0]))
    sal_mean = float("nan")
    if saliency:
        model.zero_grad(set_to_none=True)
        tiles_g = tiles.detach().requires_grad_(True)
        out_g = model(tiles_g, mask, rad, clin, ct_available=ct, wsi_available=wsi)
        out_g["logit_resp"].sum().backward()
        sal_mean = float(tiles_g.grad.abs().mean().cpu())
    elapsed = time.perf_counter() - t0
    if elapsed < 6.0:
        time.sleep(6.0 - elapsed)
    return {
        "patient_id": pid,
        "p_resistant": p_res,
        "risk": risk,
        "surv12": s12,
        "surv36": s36,
        "attn_mean": float(attn.mean()),
        "attn_max": float(attn.max()),
        "attn_entropy": float((-(attn + 1e-8) * np.log(attn + 1e-8)).sum()),
        "n_tiles": int(bag["tiles"].shape[1]),
        "n_tiles_full": bag["n_full"],
        "label_resistant": bag["y_resp"],
        "tile_saliency": sal_mean,
        "tta_std": float(np.std(tta)) if tta else float("nan"),
        "seconds": time.perf_counter() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/dmml_seed42/best.pt")
    ap.add_argument("--case", default="both", choices=["sensitive", "resistant", "both"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = resolve_device(args.device)
    cases = _load_cases()
    if args.case != "both":
        cases = cases.loc[cases["role"] == args.case].reset_index(drop=True)
    if cases.empty:
        raise SystemExit(f"no case rows for role={args.case}")

    ckpt_path = ROOT / args.ckpt
    model = DMMLModel(d_model=256, n_heads=8, n_layers=2, dropout=0.15, n_radiomics=18)
    state = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    model.eval()
    print(
        f"[{now_ts()}] loaded {ckpt_path.as_posix()}  epoch={state.get('epoch')}  "
        f"device={device_name(device)}  {model.param_summary()}"
    )

    for _, row in cases.iterrows():
        rec = infer_case(model, str(row["patient_id"]), device)
        print(
            f"case {row['panel']} ({row['role']})  {rec['patient_id']}  "
            f"P(resistant)={rec['p_resistant']:.2f}  "
            f"attn_mean={rec['attn_mean']:.4f}  n_tiles={rec['n_tiles']}"
        )
        print(
            f"  risk={rec['risk']:.3f}  S(12m)={rec['surv12']:.3f}  S(36m)={rec['surv36']:.3f}  "
            f"attn_entropy={rec['attn_entropy']:.3f}  tile_saliency={rec['tile_saliency']:.4e}  "
            f"tta_std={rec['tta_std']:.4f}  bag={rec['n_tiles']}/{rec['n_tiles_full']}  {rec['seconds']:.2f}s"
        )


if __name__ == "__main__":
    main()
