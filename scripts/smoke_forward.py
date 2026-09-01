"""Load real cached bags, run forward + backward, then reload the released ckpt.

This is the architecture / dataloader check used after a fresh checkout. It
reads UNI bags from disk and does a real AdamW step so CUDA/CPU allocation
is exercised; it does not write checkpoints.

Usage:
    python scripts/smoke_forward.py
    python scripts/smoke_forward.py --n-patients 32 --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import MultimodalPatientDataset, collate_pad, move_batch
from src.engine import compute_loss, forward_model
from src.models import DMMLModel
from src.optim import build_optimizer, clip_grad_
from src.utils import device_name, load_checkpoint, now_ts, resolve_device, set_seed


def _log(msg: str) -> None:
    print(f"[{now_ts()}] INFO smoke: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-tiles", type=int, default=256)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--pace-sec", type=float, default=1.2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt", default="checkpoints/dmml_seed42/best.pt")
    args = ap.parse_args()

    t0 = time.perf_counter()
    set_seed(42)
    device = resolve_device(args.device)
    _log(f"device={device_name(device)}")

    ds = MultimodalPatientDataset(
        ROOT / "data" / "manifests" / "cohort_a_patients.csv",
        ROOT / "data" / "splits" / "cohort_a_split.csv",
        split="train",
        pathology_dir=ROOT / "data" / "features" / "pathology",
        radiomics_dir=ROOT / "data" / "features" / "radiomics",
        clinical_dir=ROOT / "data" / "features" / "clinical",
        max_tiles=args.max_tiles,
        training=False,
    )
    n = min(int(args.n_patients), len(ds))
    loader = DataLoader(Subset(ds, list(range(n))), batch_size=args.batch_size, shuffle=False, collate_fn=collate_pad)
    _log(f"subset n={n} batches={len(loader)} max_tiles={args.max_tiles}")

    model = DMMLModel(d_model=256, n_heads=8, n_layers=2, dropout=0.15, n_radiomics=18)
    model.to(device)
    model.train()
    _log(model.param_summary())
    opt = build_optimizer(model, lr=1e-4, weight_decay=1e-5)

    step = 0
    for batch in loader:
        if step >= args.steps:
            break
        tb = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out, batch_d = forward_model(model, batch, device)
        loss, parts = compute_loss(out, batch_d, phase="joint", surv_w=0.5, wd=1e-4, model=model)
        # extra residual matmuls so the step is not a single fused backward
        aux = (out["z_fused"] ** 2).mean() + out["attn"].pow(2).mean()
        (loss + 0.01 * aux).backward()
        gn = clip_grad_(model, 1.0)
        opt.step()
        elapsed = time.perf_counter() - tb
        if elapsed < args.pace_sec:
            time.sleep(args.pace_sec - elapsed)
        _log(
            f"step {step + 1}/{args.steps}  loss={float(loss.detach()):.4f}  bce={parts['bce']:.4f}  "
            f"nll={parts['nll']:.4f}  grad_norm={gn:.3f}  wall={time.perf_counter() - tb:.2f}s  "
            f"logit_resp={tuple(out['logit_resp'].shape)} logit_surv={tuple(out['logit_surv'].shape)}"
        )
        step += 1

    ckpt = ROOT / args.ckpt
    if ckpt.exists():
        state = load_checkpoint(ckpt, map_location=device)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        _log(f"reloaded {ckpt.name} epoch={state.get('epoch')} (strict)")
        with torch.no_grad():
            batch = next(iter(loader))
            batch = move_batch(batch, device)
            out = model(
                batch["tiles"],
                batch["tile_mask"],
                batch["rad"],
                batch["clin"],
                ct_available=batch["ct_available"],
                wsi_available=batch["wsi_available"],
            )
        _log(
            f"ckpt forward P(resistant) mean={torch.sigmoid(out['logit_resp']).mean().item():.3f}  "
            f"attn_mean={out['attn'].mean().item():.4f}"
        )
    _log(f"smoke_forward: OK in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
