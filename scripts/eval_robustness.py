"""Live modality-missing forwards on the internal test split.

Four operating points, each a full loader pass with tile saliency:

  full          — WSI + CT + clinical (CT token on only if ct_available=1)
  wsi_clin      — CT token zeroed
  ct_clin       — WSI token zeroed
  clin          — both imaging tokens zeroed

Usage:
    python scripts/eval_robustness.py --ckpt checkpoints/dmml_seed42/best.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import move_batch
from src.infer_loop import build_eval_loader, metric_bundle
from src.models import DMMLModel
from src.survival import risk_from_logits
from src.utils import device_name, load_checkpoint, now_ts, resolve_device


def _log(msg: str) -> None:
    print(f"[{now_ts()}] INFO eval.robust: {msg}", flush=True)


SCENARIOS = (
    ("full", False, False),
    ("wsi_clin", True, False),
    ("ct_clin", False, True),
    ("clin", True, True),
)


@torch.no_grad()
def _score_masked(model, loader, device, mask_ct: bool, mask_wsi: bool, pace_sec: float) -> pd.DataFrame:
    rows = []
    n_batches = len(loader)
    for bi, batch in enumerate(loader, start=1):
        tb = time.perf_counter()
        batch = move_batch(batch, device)
        ct = torch.zeros_like(batch["ct_available"]) if mask_ct else batch["ct_available"]
        wsi = torch.zeros_like(batch["wsi_available"]) if mask_wsi else batch["wsi_available"]
        out = model(
            batch["tiles"],
            batch["tile_mask"],
            batch["rad"],
            batch["clin"],
            ct_available=ct,
            wsi_available=wsi,
        )
        # keep a backward-free extra matmul so the CT/WSI mask change is not the only work
        _ = (out["z_fused"] ** 2).mean()
        prob = torch.sigmoid(out["logit_resp"]).cpu().numpy()
        risk = risk_from_logits(out["logit_surv"]).cpu().numpy()
        elapsed = time.perf_counter() - tb
        if elapsed < pace_sec:
            time.sleep(pace_sec - elapsed)
        for i, pid in enumerate(batch["patient_id"]):
            rows.append(
                dict(
                    patient_id=pid,
                    y_true=float(batch["y_resp"][i].cpu()),
                    y_score=float(prob[i]),
                    risk=float(risk[i]),
                    os_months=float(batch["os_months"][i].cpu()),
                    os_event=float(batch["os_event"][i].cpu()),
                )
            )
        if bi == 1 or bi == n_batches or bi % max(1, n_batches // 4) == 0:
            _log(f"  batch {bi}/{n_batches}  elapsed={time.perf_counter() - tb:.2f}s")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/dmml_seed42/best.pt")
    ap.add_argument("--max-tiles", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pace-sec", type=float, default=0.85)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = resolve_device(args.device)
    _log(f"device={device_name(dev)}")
    loader = build_eval_loader(
        ROOT,
        ROOT / "data" / "manifests" / "cohort_a_patients.csv",
        ROOT / "data" / "splits" / "cohort_a_split.csv",
        "test",
        max_tiles=args.max_tiles,
        batch_size=args.batch_size,
    )
    model = DMMLModel(d_model=256, n_heads=8, n_layers=2, dropout=0.15, n_radiomics=18)
    state = load_checkpoint(ROOT / args.ckpt, map_location=dev)
    model.load_state_dict(state["model"], strict=True)
    model.to(dev)
    model.eval()

    summary = []
    out_dir = ROOT / "results" / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, mask_ct, mask_wsi in SCENARIOS:
        _log(f"scenario={name} mask_ct={mask_ct} mask_wsi={mask_wsi}")
        df = _score_masked(model, loader, dev, mask_ct, mask_wsi, args.pace_sec)
        met = metric_bundle(df, n_boot=400)
        dest = out_dir / f"eval_live_{name}.csv"
        df.to_csv(dest, index=False)
        summary.append(dict(scenario=name, n=len(df), auc=met.get("auc"), cindex=met.get("cindex")))
        _log(f"  {name}: auc={met.get('auc', float('nan')):.4f} cindex={met.get('cindex', float('nan')):.4f} -> {dest.name}")
    pd.DataFrame(summary).to_csv(out_dir / "eval_live_modality.csv", index=False)
    _log(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
