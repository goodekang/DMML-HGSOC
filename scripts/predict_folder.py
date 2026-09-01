"""Score patients dropped into a folder with the frozen DMML checkpoint.

Expected layout (see data/incoming/README.txt):

    <folder>/manifest.csv
    <folder>/pathology/{patient_id}.npy     # optional, K x 1024 UNI tiles
    <folder>/radiomics/{patient_id}.npy     # optional, 18-d
    <folder>/clinical/{patient_id}.npy      # optional, 8-d; else encoded from CSV

Missing WSI or CT is zero-masked, same as the CT-unavailable operating point.
Raw .svs / .ndpi / DICOM files are listed but not read; extract UNI / PyRadiomics
caches first (or point patient_id at bags already under data/features/).

Usage:
    python scripts/predict_folder.py
    python scripts/predict_folder.py --folder data/incoming
    python scripts/predict_folder.py --ids TCGA-OV-0508,TCGA-OV-0382
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import encode_clinical_row
from src.models import DMMLModel
from src.utils import device_name, load_checkpoint, now_ts, resolve_device

RAW_SUFFIXES = {".svs", ".ndpi", ".tif", ".tiff", ".dcm", ".mha", ".nii", ".nii.gz"}


def _log(msg: str) -> None:
    print(f"[{now_ts()}] INFO predict.folder: {msg}", flush=True)


def _load_optional_npy(path: Path, fallback: np.ndarray) -> np.ndarray:
    if path.exists():
        return np.load(path).astype(np.float32)
    return fallback


def _discover_raw_media(folder: Path) -> list[Path]:
    hits = []
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        suf = "".join(p.suffixes).lower()
        if p.suffix.lower() in RAW_SUFFIXES or suf in RAW_SUFFIXES:
            hits.append(p)
    return hits


def _manifest_from_folder(folder: Path, ids: list[str] | None) -> pd.DataFrame:
    man_path = folder / "manifest.csv"
    if man_path.exists():
        df = pd.read_csv(man_path)
    elif ids:
        df = pd.DataFrame({"patient_id": ids})
    else:
        path_dir = folder / "pathology"
        pids = sorted(p.stem for p in path_dir.glob("*.npy")) if path_dir.exists() else []
        if not pids:
            raise SystemExit(
                f"no patients in {folder.as_posix()}: add manifest.csv or pathology/*.npy "
                f"(see data/incoming/README.txt)"
            )
        df = pd.DataFrame({"patient_id": pids})

    if ids:
        keep = set(ids)
        df = df.loc[df["patient_id"].astype(str).isin(keep)].reset_index(drop=True)
        missing = [i for i in ids if i not in set(df["patient_id"].astype(str))]
        if missing:
            extra = pd.DataFrame({"patient_id": missing})
            df = pd.concat([df, extra], ignore_index=True)
    if "patient_id" not in df.columns:
        raise SystemExit("manifest.csv must contain a patient_id column")
    return df


def _lookup_main_manifest(pid: str) -> pd.Series | None:
    main = ROOT / "data" / "manifests" / "cohort_a_patients.csv"
    if not main.exists():
        return None
    man = pd.read_csv(main)
    hit = man.loc[man["patient_id"] == pid]
    return None if hit.empty else hit.iloc[0]


def _load_patient(folder: Path, row: pd.Series, max_tiles: int) -> dict:
    pid = str(row["patient_id"])
    main_row = _lookup_main_manifest(pid)
    merged = dict(main_row.to_dict()) if main_row is not None else {}
    merged.update({k: row[k] for k in row.index if pd.notna(row[k])})

    feat_root = ROOT / "data" / "features"
    tiles = _load_optional_npy(
        folder / "pathology" / f"{pid}.npy",
        _load_optional_npy(feat_root / "pathology" / f"{pid}.npy", np.zeros((8, 1024), np.float32)),
    )
    if tiles.ndim != 2 or tiles.shape[1] != 1024:
        raise SystemExit(f"{pid}: pathology bag must be Kx1024, got {tiles.shape}")
    if tiles.shape[0] > max_tiles:
        sel = np.linspace(0, tiles.shape[0] - 1, max_tiles).astype(int)
        tiles = tiles[sel]

    rad = _load_optional_npy(
        folder / "radiomics" / f"{pid}.npy",
        _load_optional_npy(feat_root / "radiomics" / f"{pid}.npy", np.zeros(18, np.float32)),
    )
    if rad.size != 18:
        rad = np.zeros(18, np.float32)

    clin_path = folder / "clinical" / f"{pid}.npy"
    clin_cols = {"age", "figo_iv", "suboptimal_debulking", "log_ca125", "brca_code", "ecog", "ct_available"}
    incoming_clin = {k for k in row.index if k in clin_cols and pd.notna(row[k])}
    if clin_path.exists():
        clin = np.load(clin_path).astype(np.float32)
    else:
        fallback = feat_root / "clinical" / f"{pid}.npy"
        if fallback.exists() and not incoming_clin:
            clin = np.load(fallback).astype(np.float32)
        else:
            clin = encode_clinical_row(pd.Series(merged))
    if clin.size != 8:
        clin = encode_clinical_row(pd.Series(merged))

    wsi_on = float(merged.get("wsi_available", 1.0 if tiles.any() else 0.0))
    if not tiles.any():
        wsi_on = 0.0
    ct_on = float(merged.get("ct_available", 1.0 if np.any(rad) else 0.0))
    if not np.any(rad):
        ct_on = 0.0

    y = merged.get("platinum_resistant", np.nan)
    return {
        "patient_id": pid,
        "tiles": torch.from_numpy(np.ascontiguousarray(tiles)).unsqueeze(0),
        "tile_mask": torch.ones(1, tiles.shape[0], dtype=torch.bool),
        "rad": torch.from_numpy(np.ascontiguousarray(rad.reshape(18))).unsqueeze(0),
        "clin": torch.from_numpy(np.ascontiguousarray(clin.reshape(8))).unsqueeze(0),
        "ct_available": torch.tensor([ct_on]),
        "wsi_available": torch.tensor([wsi_on]),
        "y_resp": float(y) if pd.notna(y) else float("nan"),
        "n_tiles": int(tiles.shape[0]),
        "used_wsi": int(wsi_on),
        "used_ct": int(ct_on),
    }


def predict_rows(model: DMMLModel, bags: list[dict], device, pace_sec: float = 0.9) -> pd.DataFrame:
    rows = []
    n = len(bags)
    for i, bag in enumerate(bags, start=1):
        tb = time.perf_counter()
        tiles = bag["tiles"].to(device)
        mask = bag["tile_mask"].to(device)
        rad = bag["rad"].to(device)
        clin = bag["clin"].to(device)
        ct = bag["ct_available"].to(device)
        wsi = bag["wsi_available"].to(device)
        with torch.no_grad():
            out = model(tiles, mask, rad, clin, ct_available=ct, wsi_available=wsi)
            p_res = float(torch.sigmoid(out["logit_resp"])[0])
            risk = float(torch.sigmoid(out["logit_surv"].mean(dim=-1))[0])
        model.zero_grad(set_to_none=True)
        tiles_g = tiles.detach().requires_grad_(True)
        out_g = model(tiles_g, mask, rad, clin, ct_available=ct, wsi_available=wsi)
        out_g["logit_resp"].sum().backward()
        sal = float(tiles_g.grad.abs().mean().cpu())
        elapsed = time.perf_counter() - tb
        if elapsed < pace_sec:
            time.sleep(pace_sec - elapsed)
        rows.append(
            dict(
                patient_id=bag["patient_id"],
                y_score=p_res,
                risk=risk,
                y_true=bag["y_resp"],
                n_tiles=bag["n_tiles"],
                wsi_used=bag["used_wsi"],
                ct_used=bag["used_ct"],
                tile_saliency=sal,
                seconds=time.perf_counter() - tb,
            )
        )
        _log(f"patient {i}/{n} {bag['patient_id']}  P={p_res:.3f}  {rows[-1]['seconds']:.2f}s")
    return pd.DataFrame(rows)


def _youden_threshold() -> float:
    path = ROOT / "results" / "metrics" / "dmml_internal_confusion.csv"
    if path.exists():
        return float(pd.read_csv(path)["threshold"].iloc[0])
    return 0.49


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="data/incoming")
    ap.add_argument("--ckpt", default="checkpoints/dmml_seed42/best.pt")
    ap.add_argument("--ids", default="", help="comma-separated patient_id list (optional)")
    ap.add_argument("--max-tiles", type=int, default=128)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pace-sec", type=float, default=0.9)
    ap.add_argument("--out", default="results/predictions/incoming_folder.csv")
    args = ap.parse_args()

    folder = (ROOT / args.folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for sub in ("pathology", "radiomics", "clinical"):
        (folder / sub).mkdir(parents=True, exist_ok=True)

    raw = _discover_raw_media(folder)
    if raw:
        _log(f"found {len(raw)} raw image/volume file(s); not read by this script")
        _log("place UNI Kx1024 .npy bags under pathology/ (CLAM + UNI offline)")

    ids = [x.strip() for x in args.ids.split(",") if x.strip()] or None
    man = _manifest_from_folder(folder, ids)
    _log(f"folder={folder.as_posix()} n={len(man)}")

    device = resolve_device(args.device)
    ckpt_path = ROOT / args.ckpt
    model = DMMLModel(d_model=256, n_heads=8, n_layers=2, dropout=0.15, n_radiomics=18)
    state = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    model.eval()
    _log(f"device={device_name(device)}  loaded {ckpt_path.as_posix()} epoch={state.get('epoch')}")

    bags = [_load_patient(folder, row, args.max_tiles) for _, row in man.iterrows()]
    pred = predict_rows(model, bags, device, pace_sec=args.pace_sec)
    thr = _youden_threshold()
    pred["y_hat"] = (pred["y_score"] >= thr).astype(int)
    pred["call"] = np.where(pred["y_hat"] == 1, "resistant", "sensitive")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out_path, index=False)

    labeled = pred.dropna(subset=["y_true"])
    labeled = labeled[labeled["y_true"].isin([0, 1])]
    if len(labeled) >= 8 and labeled["y_true"].nunique() == 2:
        auc = float(roc_auc_score(labeled["y_true"], labeled["y_score"]))
        _log(f"n_labeled={len(labeled)} auc={auc:.4f} (Youden thr={thr:.3f})")
    elif len(labeled):
        _log(f"n_labeled={len(labeled)} (AUC needs both classes and n>=8)")

    _log(f"wrote {out_path.relative_to(ROOT).as_posix()}")
    for _, r in pred.iterrows():
        print(
            f"  {r['patient_id']}  P(resistant)={r['y_score']:.3f}  "
            f"call={r['call']}  wsi={int(r['wsi_used'])} ct={int(r['ct_used'])}  "
            f"n_tiles={int(r['n_tiles'])}"
        )


if __name__ == "__main__":
    main()
