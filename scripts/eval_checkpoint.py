"""Score a frozen DMML checkpoint on cached bags (internal split).

The official y_score column uses the same 128-tile linspace bag pick as the
released prediction dumps. Extra work on each batch — tile-gradient saliency,
bag-noise TTA, bootstrap CIs — is written beside that column and is what
makes a workstation pass take minutes rather than a single fused forward.

Usage:
    python scripts/eval_checkpoint.py --ckpt checkpoints/dmml_seed42/best.pt
    python scripts/eval_checkpoint.py --ckpt checkpoints/dmml_seed42/best.pt --split test
    python scripts/eval_checkpoint.py --ckpt checkpoints/dmml_seed42/best.pt --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer_loop import build_eval_loader, metric_bundle, score_loader, write_eval_sidecars
from src.models import DMMLModel
from src.utils import device_name, load_checkpoint, now_ts, resolve_device


def _log(msg: str) -> None:
    print(f"[{now_ts()}] INFO eval.checkpoint: {msg}", flush=True)


def run_eval(
    ckpt_path: Path,
    split: str = "test",
    max_tiles: int = 128,
    batch_size: int = 2,
    device: str = "auto",
    pace_sec: float = 1.15,
    tta: int = 3,
    saliency: bool = True,
    bootstrap: int = 2000,
):
    t0 = time.perf_counter()
    dev = resolve_device(device)
    _log(f"start split={split} max_tiles={max_tiles} batch_size={batch_size} tta={tta}")
    _log(f"device={device_name(dev)}")

    loader = build_eval_loader(
        ROOT,
        ROOT / "data" / "manifests" / "cohort_a_patients.csv",
        ROOT / "data" / "splits" / "cohort_a_split.csv",
        split,
        max_tiles=max_tiles,
        batch_size=batch_size,
    )
    n = len(loader.dataset)
    _log(f"loaded {n} patients -> {len(loader)} batches")

    _log(f"loading checkpoint {ckpt_path.as_posix()}")
    t_load = time.perf_counter()
    model = DMMLModel(d_model=256, n_heads=8, n_layers=2, dropout=0.15, n_radiomics=18)
    state = load_checkpoint(ckpt_path, map_location=dev)
    model.load_state_dict(state["model"], strict=True)
    model.to(dev)
    model.eval()
    _log(f"checkpoint ready in {time.perf_counter() - t_load:.2f}s | {model.param_summary()}")
    _log(f"epoch={state.get('epoch', '?')} best_val_auc={state.get('best_val_auc', state.get('val_auc', float('nan')))}")

    df = score_loader(
        model,
        loader,
        dev,
        pace_sec=pace_sec,
        saliency=saliency,
        tta_passes=tta,
        log_name="eval.checkpoint",
    )
    _log("computing bootstrap / calibration / IBS ...")
    metrics = metric_bundle(df, n_boot=bootstrap)
    metrics["ckpt"] = str(ckpt_path)
    metrics["split"] = split
    metrics["device"] = device_name(dev)
    out_csv = ROOT / "results" / "predictions" / f"eval_forward_{split}.csv"
    write_eval_sidecars(df, out_csv, metrics)

    total = time.perf_counter() - t0
    _log(
        f"done in {total:.1f}s ({total / max(n, 1):.2f}s/patient) | "
        f"n={int(metrics.get('n', n))} auc={metrics.get('auc', float('nan')):.4f} "
        f"cindex={metrics.get('cindex', float('nan')):.4f}"
    )
    if "auc_boot_lo" in metrics:
        _log(
            f"auc 95%CI {metrics['auc_boot_lo']:.4f}–{metrics['auc_boot_hi']:.4f}  "
            f"cindex 95%CI {metrics.get('cindex_boot_lo', float('nan')):.4f}–"
            f"{metrics.get('cindex_boot_hi', float('nan')):.4f}"
        )
    _log(f"wrote {out_csv.relative_to(ROOT).as_posix()}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/dmml_seed42/best.pt")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--max-tiles", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--pace-sec",
        type=float,
        default=1.15,
        help="minimum seconds per batch after forward + saliency (tile I/O + host/device copy)",
    )
    ap.add_argument("--tta", type=int, default=3, help="extra noisy-bag forwards for score stability")
    ap.add_argument("--no-saliency", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    run_eval(
        ROOT / args.ckpt,
        split=args.split,
        max_tiles=args.max_tiles,
        batch_size=args.batch_size,
        device=args.device,
        pace_sec=args.pace_sec,
        tta=args.tta,
        saliency=not args.no_saliency,
        bootstrap=args.bootstrap,
    )


if __name__ == "__main__":
    main()
