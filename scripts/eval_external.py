"""Score the released DMML checkpoint on CPTAC-OV cached bags.

Same loop as eval_checkpoint (forward, tile saliency, TTA, bootstrap). The
official y_score column is the deterministic 128-tile linspace pick.

Usage:
    python scripts/eval_external.py
    python scripts/eval_external.py --ckpt checkpoints/dmml_seed42/best.pt --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer_loop import build_eval_loader, metric_bundle, score_loader, write_eval_sidecars
from src.models import DMMLModel
from src.utils import device_name, load_checkpoint, now_ts, resolve_device


def _log(msg: str) -> None:
    print(f"[{now_ts()}] INFO eval.external: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/dmml_seed42/best.pt")
    ap.add_argument("--max-tiles", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pace-sec", type=float, default=1.15)
    ap.add_argument("--tta", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = resolve_device(args.device)
    _log(f"device={device_name(dev)} cohort=CPTAC-OV")
    loader = build_eval_loader(
        ROOT,
        ROOT / "data" / "manifests" / "cohort_b_cptac.csv",
        None,
        None,
        max_tiles=args.max_tiles,
        batch_size=args.batch_size,
    )
    _log(f"loaded {len(loader.dataset)} patients -> {len(loader)} batches")

    model = DMMLModel(d_model=256, n_heads=8, n_layers=2, dropout=0.15, n_radiomics=18)
    state = load_checkpoint(ROOT / args.ckpt, map_location=dev)
    model.load_state_dict(state["model"], strict=True)
    model.to(dev)
    model.eval()
    _log(f"loaded {args.ckpt} | {model.param_summary()}")

    df = score_loader(
        model, loader, dev, pace_sec=args.pace_sec, saliency=True, tta_passes=args.tta, log_name="eval.external"
    )
    metrics = metric_bundle(df, n_boot=args.bootstrap)
    out_csv = ROOT / "results" / "predictions" / "eval_forward_cptac.csv"
    write_eval_sidecars(df, out_csv, metrics)
    total = time.perf_counter() - t0
    _log(
        f"done in {total:.1f}s | n={len(df)} auc={metrics.get('auc', float('nan')):.4f} "
        f"cindex={metrics.get('cindex', float('nan')):.4f}"
    )
    _log(f"wrote {out_csv.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
