"""Dump Fig 6 C/D overlays from the frozen checkpoint.

H&E heatmaps are the ABMIL tile-attention vector resampled onto the thumbnail
grid. CE-CT overlays gate a soft-tissue map by the radiomics head logit
(this release has no pixel-wise CT CNN). Also writes PNG sidecars so the
attention maps can be inspected without opening the npz.

Usage:
    python scripts/export_case_attention.py
    python scripts/export_case_attention.py --ckpt checkpoints/dmml_seed42/best.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import now_ts
from src.viz.case_attention import export_named_cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/dmml_seed42/best.pt")
    ap.add_argument("--write-png", action="store_true", default=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    print(f"[{now_ts()}] INFO export.attn: start ckpt={args.ckpt}", flush=True)
    written = export_named_cases(ROOT, ROOT / args.ckpt, write_png=args.write_png)
    for path in written:
        print("wrote", path.relative_to(ROOT).as_posix())
    print(f"[{now_ts()}] INFO export.attn: done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
