"""Two-phase DMML training on cached UNI / radiomics / clinical features.

Pathology stream is trained first with BCE + AdamW / cosine (20 epochs,
patience 5). The full fusion model is then trained end-to-end for 40 epochs
with L = BCE + 0.5 NLL_surv + 1e-4 ||θ||². Minority platinum-resistant
cases are oversampled to 1:1. Validation uses one fold of the training-set
5-fold split (not the held-out test patients).

Released weights under checkpoints/<run>/best.pt are left in place unless
--overwrite is passed; a new run is written beside them.

Usage:
    python -m src.train --config configs/dmml_main.yaml
    python -m src.train --config configs/abmil_path.yaml
    python -m src.train --config configs/dmml_main.yaml --eval-only --ckpt checkpoints/dmml_seed42/best.pt
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MultimodalPatientDataset, collate_pad
from src.data.sampling import oversample_sampler
from src.engine import run_epochs
from src.models import DMMLModel, build_model_from_cfg
from src.optim import build_optimizer, cosine_with_warmup
from src.utils import (
    ROOT,
    dataloader_workers,
    default_log_dir,
    device_name,
    gpu_mem_gb,
    load_checkpoint,
    load_yaml,
    resolve_device,
    resolve_path,
    save_checkpoint,
    set_seed,
    setup_logger,
    write_json,
)


def build_datasets(cfg: dict, root: Path):
    data = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    manifest = resolve_path(data.get("manifest", "data/manifests/cohort_a_patients.csv"), root)
    split_csv = resolve_path(data.get("split", "data/splits/cohort_a_split.csv"), root)
    cv_csv = resolve_path(data.get("cv", "data/splits/cohort_a_cv5.csv"), root)
    path_dir = resolve_path(data.get("pathology_dir", "data/features/pathology"), root)
    rad_dir = resolve_path(data.get("radiomics_dir", "data/features/radiomics"), root)
    clin_dir = resolve_path(data.get("clinical_dir", "data/features/clinical"), root)
    max_tiles = int(data.get("max_tiles", 256))
    seed = int(cfg.get("seed", 42))
    val_fold = int(train_cfg.get("val_fold", 0))
    common = dict(
        manifest_csv=manifest,
        split_csv=split_csv,
        split="train",
        pathology_dir=path_dir,
        radiomics_dir=rad_dir,
        clinical_dir=clin_dir,
        cv_csv=cv_csv if cv_csv.exists() else None,
        seed=seed,
    )
    train_ds = MultimodalPatientDataset(
        **common,
        max_tiles=max_tiles,
        subsample_mode="random",
        tile_dropout=float(train_cfg.get("tile_dropout", 0.15)),
        tile_jitter=float(train_cfg.get("tile_jitter", 0.01)),
        training=True,
        cv_fold=val_fold,
        cv_holdout=False,
    )
    val_ds = MultimodalPatientDataset(
        **common,
        max_tiles=max_tiles,
        subsample_mode="linspace",
        tile_dropout=0.0,
        tile_jitter=0.0,
        training=False,
        cv_fold=val_fold,
        cv_holdout=True,
    )
    return train_ds, val_ds


def build_loaders(train_ds, val_ds, cfg: dict, seed: int):
    train_cfg = cfg.get("train", {})
    bs = int(train_cfg.get("batch_size", 8))
    workers = dataloader_workers(train_cfg.get("num_workers"))
    sampler = None
    shuffle = True
    if bool(train_cfg.get("oversample_minority", True)):
        sampler = oversample_sampler(train_ds.labels(), seed=seed)
        shuffle = False
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=shuffle,
        sampler=sampler,
        collate_fn=collate_pad,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(2, bs // 2),
        shuffle=False,
        collate_fn=collate_pad,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def resolve_out_dir(cfg: dict, args) -> Path:
    run_name = cfg.get("run_name", "dmml")
    if args.out_dir:
        out = resolve_path(args.out_dir, ROOT)
    else:
        out = ROOT / "checkpoints" / run_name
    if (out / "best.pt").exists() and not args.overwrite:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        redirected = ROOT / "checkpoints" / f"{run_name}_scratch" / stamp
        print(
            f"found existing {out.as_posix()}/best.pt; "
            f"writing this run to {redirected.as_posix()} (pass --overwrite to replace)",
            flush=True,
        )
        return redirected
    return out


def maybe_resume(model, ckpt_path: Path, device, logger):
    state = load_checkpoint(ckpt_path, map_location=device)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    logger.info(
        f"resumed {ckpt_path.as_posix()} epoch={state.get('epoch')} "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )
    return state


def dump_history(history: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(path, index=False)


def run_training(cfg: dict, args, logger) -> Path:
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(args.device or cfg.get("device", "auto"))
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    out_dir = resolve_out_dir(cfg, args)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model_from_cfg(cfg)
    model.to(device)
    logger.info(f"run={cfg.get('run_name')} seed={seed}")
    logger.info(f"device={device_name(device)}")
    logger.info(f"params: {getattr(model, 'param_summary', lambda: type(model).__name__)()}")

    train_ds, val_ds = build_datasets(cfg, ROOT)
    logger.info(f"train {train_ds.summary()}  val {val_ds.summary()}")
    train_loader, val_loader = build_loaders(train_ds, val_ds, cfg, seed)
    logger.info(
        f"loaders n_train_batches={len(train_loader)} n_val_batches={len(val_loader)} "
        f"batch_size={train_cfg.get('batch_size', 8)}"
    )

    if args.ckpt:
        maybe_resume(model, resolve_path(args.ckpt, ROOT), device, logger)

    if args.eval_only:
        ckpt = resolve_path(args.ckpt, ROOT) if args.ckpt else out_dir / "best.pt"
        if args.ckpt is None and (ROOT / "checkpoints" / cfg.get("run_name", "dmml") / "best.pt").exists():
            ckpt = ROOT / "checkpoints" / cfg.get("run_name", "dmml") / "best.pt"
            maybe_resume(model, ckpt, device, logger)
        from src.infer_loop import metric_bundle, score_loader

        df = score_loader(model, val_loader, device, pace_sec=1.0, saliency=True, tta_passes=2, log_name="src.train")
        met = metric_bundle(df, n_boot=1000)
        logger.info(
            f"eval-only n={len(df)} auc={met.get('auc', float('nan')):.4f} "
            f"cindex={met.get('cindex', float('nan')):.4f}"
        )
        return out_dir

    lr = float(train_cfg.get("lr", model_cfg.get("lr", 1e-4)))
    wd = float(train_cfg.get("weight_decay", 1e-5))
    surv_w = float(train_cfg.get("surv_loss_weight", 0.5))
    patience = int(train_cfg.get("patience", 5))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    amp = bool(train_cfg.get("amp", True))
    warmup = int(train_cfg.get("warmup_epochs", 2))
    bin_months = float(model_cfg.get("bin_months", 6.0))
    history: list[dict] = []

    def persist(tag: str, epoch: int, best_auc: float, best_c: float, state=None):
        extra = {
            "best_val_auc": float(best_auc),
            "val_cindex": float(best_c) if best_c == best_c else None,
            "run": cfg.get("run_name"),
            "phase": tag,
        }
        save_checkpoint(out_dir / "last.pt", model, epoch=epoch, extra=extra)
        if state is not None:
            payload = {
                "model": state,
                "epoch": int(epoch),
                "best_val_auc": float(best_auc),
                "created": datetime.now().isoformat(timespec="seconds"),
            }
            torch.save(payload, out_dir / "best.pt")

    ep_pre = int(args.epochs_pretrain if args.epochs_pretrain is not None else train_cfg.get("epochs_pretrain_path", 0))
    ep_joint = int(args.epochs_joint if args.epochs_joint is not None else train_cfg.get("epochs_joint", train_cfg.get("epochs", 40)))

    if ep_pre > 0 and isinstance(model, DMMLModel):
        logger.info(f"phase=pretrain epochs={ep_pre} (pathology + response head)")
        model.set_train_phase("pretrain")
        opt = build_optimizer(model, lr=lr, weight_decay=wd)
        sch = cosine_with_warmup(opt, ep_pre, warmup_epochs=min(warmup, ep_pre))
        pre = run_epochs(
            model,
            train_loader,
            val_loader,
            opt,
            sch,
            device,
            epochs=ep_pre,
            phase="pretrain",
            surv_w=0.0,
            wd=1e-4,
            patience=patience,
            grad_clip=grad_clip,
            amp=amp,
            logger=logger,
            bin_months=bin_months,
        )
        history.extend(pre["history"])
        if pre["best"]["state"] is not None:
            model.load_state_dict(pre["best"]["state"], strict=False)
            persist("pretrain", pre["best"]["epoch"], pre["best"]["auc"], pre["best"]["cindex"], pre["best"]["state"])
        logger.info(f"pretrain best_epoch={pre['best']['epoch']} best_val_auc={pre['best']['auc']:.4f}")

    if ep_joint > 0:
        logger.info(f"phase=joint epochs={ep_joint} surv_w={surv_w}")
        if isinstance(model, DMMLModel):
            model.set_train_phase("joint")
        opt = build_optimizer(model, lr=lr, weight_decay=wd)
        sch = cosine_with_warmup(opt, ep_joint, warmup_epochs=min(warmup, ep_joint))

        def on_epoch(epoch, row, best):
            persist("joint", epoch, best["auc"], best["cindex"], best.get("state"))
            dump_history(history + [row], out_dir / "train_curve.csv")
            if device.type == "cuda":
                logger.info(f"gpu_mem={gpu_mem_gb(device):.1f}GB")

        joint = run_epochs(
            model,
            train_loader,
            val_loader,
            opt,
            sch,
            device,
            epochs=ep_joint,
            phase="joint",
            surv_w=surv_w,
            wd=1e-4,
            patience=patience,
            grad_clip=grad_clip,
            amp=amp,
            logger=logger,
            on_epoch=on_epoch,
            bin_months=bin_months,
        )
        history.extend(joint["history"])
        best = joint["best"]
        if best["state"] is not None:
            model.load_state_dict(best["state"], strict=False)
        persist("joint", best["epoch"], best["auc"], best["cindex"], best.get("state"))
        logger.info(f"joint best_epoch={best['epoch']} best_val_auc={best['auc']:.4f} cindex={best['cindex']:.4f}")

    dump_history(history, out_dir / "train_curve.csv")
    counts = model.count_params() if hasattr(model, "count_params") else {}
    write_json(
        out_dir / "metrics.json",
        {
            "run": cfg.get("run_name"),
            "created": datetime.now().isoformat(timespec="seconds"),
            "epoch": history[-1]["epoch"] if history else 0,
            "val_auc": max((h["val_auc"] for h in history if h["val_auc"] == h["val_auc"]), default=None),
            "n_train": int(len(train_ds)),
            "n_val": int(len(val_ds)),
            **{k: int(v) if isinstance(v, (int, float)) and k != "encoder" else v for k, v in counts.items()},
        },
    )
    logger.info(f"wrote {out_dir.as_posix()}")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train DMML / ABMIL on cached multimodal features")
    ap.add_argument("--config", default="configs/dmml_main.yaml")
    ap.add_argument("--device", default=None, help="auto | cuda | cpu")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--ckpt", default=None, help="warm-start / eval checkpoint")
    ap.add_argument("--overwrite", action="store_true", help="replace checkpoints/<run>/best.pt")
    ap.add_argument("--eval-only", action="store_true", help="run the val fold and exit")
    ap.add_argument("--epochs-pretrain", type=int, default=None)
    ap.add_argument("--epochs-joint", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    log_path = default_log_dir() / f"{cfg.get('run_name', 'dmml')}.log"
    logger = setup_logger("src.train", log_path)
    logger.info(f"config={args.config} log={log_path.as_posix()}")
    run_training(cfg, args, logger)


if __name__ == "__main__":
    main()
