"""v2 training of one fold (CLI), one process per GPU. Design: docs/design.md.

python knee2_train.py --fold F --epochs 10 --cache_dir <K01-v2 output> --code_dir <knee-code-v2>
    --pretrained <convnext_tiny safetensors> --out_dir /kaggle/working [--smoke] [--bench] [--parity_n N]

--fold -1 trains on all non-gold studies (no validation fold; gold only).
Gold studies (is_gold == 1) never enter training; they are scored by every fold model.
Outputs (out_dir): fold{F}_log.csv, fold{F}_ema.pt (fp32 EMA weights), fold{F}_ckpt.pt (resume state), fold{F}_oof.csv,
fold{F}_config.json, fold{F}_result.json, and in smoke mode overfit / bench / parity json.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SEED = 42
DEFAULT_BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"


def parse_args(argv=None):
    """Command line arguments; the defaults are the settings of the submitted models."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="-1 = all non-gold studies")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--k_train", type=int, default=6)
    ap.add_argument("--k_val", type=int, default=8, help="windows per slot in the per-epoch evaluation")
    ap.add_argument("--k_infer", type=int, default=16, help="windows per slot in the final OOF")
    ap.add_argument("--res", type=int, default=320)
    ap.add_argument("--crop", type=float, default=0.92)
    ap.add_argument("--slots", default="SAG_FS,SAG_NFS,COR_FS,COR_NFS,AX_FS")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--pretrained", default="", help="timm safetensors file of the backbone")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--code_dir", required=True)
    ap.add_argument("--labels_file", default="labels_report_with_gold.csv")
    ap.add_argument("--out_dir", default="/kaggle/working")
    ap.add_argument("--comp_dir", default="")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr_backbone", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_epochs", type=float, default=1.0)
    ap.add_argument("--ema_half_life", type=float, default=0.5, help="EMA half-life in epochs (0 = no EMA)")
    ap.add_argument("--slot_drop", type=float, default=0.1)
    # The cache is canonicalised by knee side (medial is always on the right / at the end of the sagittal stack).
    # A mirrored study therefore shows an anatomy that never occurs at test time; the medial<->lateral label swap
    # does not make it equivalent. Mirroring stays off unless explicitly allowed for an experiment.
    ap.add_argument("--mirror_p", type=float, default=0.0, help="experimental, needs --allow_mirror")
    ap.add_argument("--allow_mirror", action="store_true")
    ap.add_argument("--resume", default="", help="fold{F}_ckpt.pt of an interrupted run of the same fold")
    ap.add_argument("--stop_after_epoch", type=int, default=0, help="debug: exit after this epoch (tests resume)")
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--max_train_studies", type=int, default=0)
    ap.add_argument("--max_steps_per_epoch", type=int, default=0)
    ap.add_argument("--time_budget_h", type=float, default=0.0, help="stop starting new epochs after this")
    ap.add_argument("--plateau_guard", action="store_true")
    ap.add_argument("--guard_val_loss", type=float, default=0.0,
                    help="exit 4 if the epoch-2 val loss is not below this (baseline of the same fold)")
    ap.add_argument("--guard_epoch_min", type=float, default=0.0, help="exit 5 if epoch 1 takes longer (minutes)")
    ap.add_argument("--guard_wait", type=float, default=0.0, help="exit 5 if epoch-1 loader wait fraction is above")
    ap.add_argument("--stop_file", default="", help="exit 6 at the end of an epoch if this file exists")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit_only", action="store_true", help="smoke: stop after the overfit test (and bench)")
    ap.add_argument("--overfit_n", type=int, default=32)
    ap.add_argument("--overfit_steps", type=int, default=400)
    ap.add_argument("--overfit_lr", type=float, default=3e-4)
    ap.add_argument("--overfit_bb_mult", type=float, default=0.2)
    ap.add_argument("--bench", default="", help="comma list backbone@res for the speed benchmark")
    ap.add_argument("--parity_n", type=int, default=0)
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- small helpers

def auc_by_label(y_true: np.ndarray, p: np.ndarray, labels: list[str]) -> dict[str, float]:
    """ROC-AUC per label; NaN where y_true has only one class."""
    from sklearn.metrics import roc_auc_score
    out = {}
    for j, name in enumerate(labels):
        yt = y_true[:, j]
        out[name] = float(roc_auc_score(yt, p[:, j])) if len(yt) and 0 < yt.sum() < len(yt) else float("nan")
    return out


def macro(d: dict[str, float]) -> float:
    """Mean over the labels that have a value."""
    v = [x for x in d.values() if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def bce_masked(logits, y, ym):
    """Binary cross-entropy averaged over the labels that are present (ym = 1)."""
    per_label = nn.functional.binary_cross_entropy_with_logits(logits.float(), y, reduction="none") * ym
    return per_label.sum() / ym.sum().clamp(min=1)


def lr_at(base: float, step: int, warmup: int, total: int, min_lr: float = 1e-7) -> float:
    """Linear warm-up, then cosine decay to min_lr."""
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + (base - min_lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def param_groups(model, lr_bb, lr_head, wd):
    """Own learning rates for backbone and head; no weight decay for biases and normalisation layers."""
    groups: dict[str, list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nodecay = p.ndim <= 1 or name.endswith(".bias")
        key = ("bb" if name.startswith("enc.") else "hd") + ("_nd" if nodecay else "_d")
        groups.setdefault(key, []).append(p)
    return [{"params": v, "lr": lr_bb if k.startswith("bb") else lr_head, "weight_decay": 0.0 if k.endswith("_nd") else wd}
            for k, v in groups.items()]


class EMA:
    """Exponential moving average of the weights (fp32 copy on the same device)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Move the average towards the current weights; the decay is smaller during the first updates."""
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, m in zip(self.module.parameters(), model.parameters()):
            e.lerp_(m.detach(), 1.0 - d)
        for e, m in zip(self.module.buffers(), model.buffers()):
            e.copy_(m)


def make_loader(ds, batch, workers, shuffle, seed, drop_last=False):
    """DataLoader whose order depends only on `seed`; a stuck worker raises an error after 10 minutes."""
    from knee2_data import worker_init_fn
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=worker_init_fn, generator=g,
                      drop_last=drop_last, prefetch_factor=2 if workers > 0 else None,
                      timeout=600 if workers > 0 else 0)


@torch.no_grad()
def predict(model, loader, device, amp=True, mirror_tta=False):
    """Returns uids, probs [N,12], mean masked BCE (if labels), seconds. Mirror TTA averages the
    swapped mirrored view for all findings except MCL and Baker's (plain view only)."""
    from knee2_data import MIRROR_UNDEFINED, swap_labels
    model.eval()
    uids, probs, losses = [], [], []
    t0 = time.perf_counter()
    use_amp = amp and device.type == "cuda"
    for b in loader:
        x, m, pos = b["x"].to(device, non_blocking=True), b["slot_mask"].to(device), b["pos"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x, m, pos).float()
        p = torch.sigmoid(logits).cpu().numpy()
        if mirror_tta and "x_m" in b:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lm = model(b["x_m"].to(device), m, b["pos_m"].to(device)).float()
            pm = swap_labels(torch.sigmoid(lm).cpu().numpy())
            pm[:, MIRROR_UNDEFINED] = p[:, MIRROR_UNDEFINED]
            p = (p + pm) / 2
        probs.append(p)
        y, ym = b["y"].to(device), b["y_mask"].to(device)
        if float(ym.sum()) > 0:
            losses.append(float(bce_masked(logits, y, ym)))
        uids += list(b["study_uid"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (uids, np.concatenate(probs) if probs else np.zeros((0, 12)),
            float(np.mean(losses)) if losses else float("nan"), time.perf_counter() - t0)


def build_model(args, prior=None, pretrained=True):
    """KneeMIL with the settings of the command line."""
    import knee2_model
    return knee2_model.KneeMIL(args.backbone, n_slots=len(args.slots.split(",")), dim=args.dim, depth=args.depth,
                               drop=args.drop, drop_path=args.drop_path,
                               pretrained_file=(args.pretrained or None) if pretrained else None,
                               res=args.res, crop=args.crop, prior=prior, grad_ckpt=args.grad_ckpt, chunk=96)


def model_kwargs(args) -> dict:
    """Architecture settings that are stored next to the weights and are enough to rebuild the model."""
    return {"backbone": args.backbone, "n_slots": len(args.slots.split(",")), "dim": args.dim, "depth": args.depth,
            "drop": args.drop, "drop_path": args.drop_path, "res": args.res, "crop": args.crop}


# --------------------------------------------------------------------------- smoke parts

def run_overfit(args, ctx) -> dict:
    """overfit_n studies, deterministic windows, no augmentation, hard targets: loss must fall below 0.1."""
    import knee2_data
    from knee_common import seed_everything, write_json
    seed_everything(SEED)
    device = ctx["device"]
    pool = ctx["train_uids"] + [u for u in ctx["val_uids"] if u not in set(ctx["train_uids"])]
    uids = pool[: args.overfit_n]
    ds = knee2_data.KneeCacheDatasetV2(ctx["index"], ctx["labels"], ctx["slots"], args.k_train, False,
                                       args.cache_dir, uids=uids, hard_labels=True, img=ctx["img"])
    loader = make_loader(ds, args.batch, args.workers, True, SEED)
    a = copy.copy(args)
    a.drop, a.drop_path = 0.0, 0.0
    model = build_model(a).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": args.overfit_lr * args.overfit_bb_mult},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("enc.")], "lr": args.overfit_lr}],
        weight_decay=0.0)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    model.train()
    losses, step, t0 = [], 0, time.perf_counter()
    while step < args.overfit_steps:
        for b in loader:
            x, m, pos = b["x"].to(device), b["slot_mask"].to(device), b["pos"].to(device)
            y, ym = b["y"].to(device), b["y_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x, m, pos, aug=False)
            loss = bce_masked(logits, y, ym)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
            step += 1
            if step % 25 == 0:
                print(f"[overfit] step {step} loss {np.mean(losses[-4:]):.4f}", flush=True)
            if step >= args.overfit_steps:
                break
    final = float(np.mean(losses[-4:]))
    res = {"n_studies": len(uids), "steps": step, "loss_first4": float(np.mean(losses[:4])), "loss_last4": final,
           "passed": bool(np.isfinite(final) and final < 0.1), "seconds": round(time.perf_counter() - t0, 1),
           "lr": args.overfit_lr, "bb_mult": args.overfit_bb_mult, "k": args.k_train, "amp": amp}
    pd.DataFrame({"step": np.arange(1, len(losses) + 1), "loss": losses}).to_csv(
        Path(args.out_dir) / f"fold{args.fold}_overfit_log.csv", index=False)
    write_json(res, Path(args.out_dir) / f"fold{args.fold}_overfit.json")
    print(f"[overfit] {res}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_bench(args, ctx) -> list[dict]:
    """Pure GPU speed / memory of fwd+bwd+AdamW on synthetic uint8 studies (no data loader)."""
    import knee2_model
    from knee_common import write_json
    device = ctx["device"]
    s_n, img = len(ctx["slots"]), ctx["img"]
    rows = []
    for spec in [s for s in args.bench.split(",") if s]:
        name, res = spec.split("@")
        res = int(res)
        for batch, k, mode in ((1, args.k_train, "train"), (2, args.k_train, "train"), (2, args.k_infer, "infer")):
            row = {"backbone": name, "res": res, "batch": batch, "k": k, "mode": mode, "images": batch * s_n * k}
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                model = knee2_model.KneeMIL(name, n_slots=s_n, res=res, crop=args.crop, chunk=96).to(device)
                model = model.to(memory_format=torch.channels_last)
                x = torch.randint(0, 255, (batch, s_n, k, 3, img, img), dtype=torch.uint8, device=device)
                m = torch.ones(batch, s_n, device=device)
                pos = torch.rand(batch, s_n, k, device=device)
                y = torch.rand(batch, 12, device=device)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
                scaler = torch.amp.GradScaler("cuda")
                n_warm, n_time = 3, 8
                for i in range(n_warm + n_time):
                    if i == n_warm:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                    if mode == "train":
                        model.train()
                        with torch.autocast("cuda", dtype=torch.float16):
                            loss = bce_masked(model(x, m, pos, aug=True), y, torch.ones_like(y))
                        opt.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    else:
                        model.eval()
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                            model(x, m, pos)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                row.update(img_s=round(row["images"] * n_time / dt, 1), s_per_step=round(dt / n_time, 3),
                           peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                           reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2), status="ok")
            except torch.cuda.OutOfMemoryError:
                row.update(status="oom")
            except Exception as exc:  # noqa: BLE001
                row.update(status=f"error: {type(exc).__name__}: {exc}"[:200])
            finally:
                model = opt = x = loss = None  # noqa: F841 - free GPU memory before the next config
                torch.cuda.empty_cache()
            print(f"[bench] {row}", flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(Path(args.out_dir) / "bench.csv", index=False)
    write_json(rows, Path(args.out_dir) / "bench.json")
    return rows


def run_parity(args, ctx, model) -> dict:
    """The same studies through the cache and through raw DICOM + knee2_pre: tensors and predictions must match."""
    import knee2_data
    from knee_common import write_json
    comp = Path(args.comp_dir)
    series_csv = comp / "train_series.csv"
    pool = ctx["val_uids"] + ctx["gold_uids"]
    uids = pool[: args.parity_n]
    ds_c = knee2_data.KneeCacheDatasetV2(ctx["index"], None, ctx["slots"], args.k_infer, False, args.cache_dir,
                                         uids=uids, mirror_tta=True, img=ctx["img"])
    ds_d = knee2_data.KneeDicomDatasetV2(series_csv, comp / "train_series", list(ds_c.uids), ctx["slots"],
                                         args.k_infer, jpeg_q=ctx["jpeg_q"], mirror_tta=True, img=ctx["img"],
                                         fov_mm=ctx["fov_mm"])
    same, t_load = [], []
    for i in range(len(ds_c)):
        a, b = ds_c[i], ds_d[i]
        t_load.append(b["t_load"])
        same.append(bool(all(torch.equal(a[k], b[k]) for k in ("x", "slot_mask", "pos", "x_m", "pos_m"))))
    out = {}
    for tag, amp in (("fp16", True), ("fp32", False)):
        la = DataLoader(ds_c, batch_size=2, num_workers=0)
        lb = DataLoader(ds_d, batch_size=2, num_workers=0)
        _, pa, _, _ = predict(model, la, ctx["device"], amp=amp, mirror_tta=True)
        _, pb, _, _ = predict(model, lb, ctx["device"], amp=amp, mirror_tta=True)
        out[tag] = np.abs(pa - pb).max(axis=1)
    df = pd.DataFrame({"StudyInstanceUID": list(ds_c.uids), "x_identical": same,
                       "max_abs_dp_fp16": out["fp16"], "max_abs_dp_fp32": out["fp32"], "dicom_load_s": t_load})
    df.to_csv(Path(args.out_dir) / f"fold{args.fold}_parity.csv", index=False)
    res = {"n": len(df), "x_identical_all": bool(all(same)), "max_abs_dp_fp16": float(out["fp16"].max()),
           "max_abs_dp_fp32": float(out["fp32"].max()),
           "dicom_load_s_mean": float(np.mean(t_load)), "dicom_load_s_max": float(np.max(t_load))}
    write_json(res, Path(args.out_dir) / f"fold{args.fold}_parity.json")
    print(f"[parity] {res}", flush=True)
    return res


# --------------------------------------------------------------------------- main

def main(argv=None):
    """Train one fold, score its validation studies and the gold studies, write weights, log and config."""
    args = parse_args(argv)
    if args.mirror_p > 0 and not args.allow_mirror:
        raise SystemExit("--mirror_p > 0 needs --allow_mirror: the cache is side-canonicalised, see parse_args")
    code_dir = Path(args.code_dir)
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import knee2_data
    from knee_common import (
        LABELS,
        env_report,
        file_sha256,
        label_priors,
        load_folds,
        load_labels,
        read_json,
        seed_everything,
        write_json,
    )

    seed_everything(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = args.slots.split(",")
    cache_dir = Path(args.cache_dir)
    t_start = time.perf_counter()

    manifest = read_json(cache_dir / "manifest.json")
    hashes = {n: file_sha256(code_dir / n) for n in ("knee_pre.py", "knee2_pre.py")}
    if manifest.get("hashes") != hashes:
        raise RuntimeError(f"cache was built by different preprocessing code: {manifest.get('hashes')} vs {hashes}")
    index = pd.read_parquet(cache_dir / "index.parquet")
    labels = load_labels(code_dir / args.labels_file)
    folds = load_folds(code_dir / "folds.csv")

    in_cache = set(index["study_uid"])
    gold = set(labels.loc[labels["is_gold"] == 1, "StudyInstanceUID"])
    fold_of = dict(zip(folds["StudyInstanceUID"], folds["fold"]))
    if args.fold >= 0:
        train_uids = sorted(u for u in in_cache if u not in gold and fold_of.get(u, -1) not in (-1, args.fold))
        val_uids = sorted(u for u in in_cache if u not in gold and fold_of.get(u, -1) == args.fold)
    else:
        train_uids = sorted(u for u in in_cache if u not in gold and u in fold_of)
        val_uids = []
    if args.max_train_studies:
        train_uids = train_uids[: args.max_train_studies]
    gold_uids = sorted(u for u in in_cache if u in gold)
    gold_infold = {u for u in gold_uids if fold_of.get(u) == args.fold}
    assert not (set(train_uids) & gold), "gold studies leaked into training"
    assert not (set(train_uids) & set(val_uids)), "train / val overlap"
    print(f"[data] fold {args.fold}: train {len(train_uids)}, val {len(val_uids)}, gold {len(gold_uids)} "
          f"(in fold {len(gold_infold)}), cache {len(in_cache)}, device {device}", flush=True)
    ctx = {"device": device, "index": index, "labels": labels, "slots": slots, "img": int(manifest["img"]),
           "jpeg_q": int(manifest["jpeg_q"]), "fov_mm": float(manifest["fov_mm"]),
           "train_uids": train_uids, "val_uids": val_uids, "gold_uids": gold_uids}
    result: dict = {"fold": args.fold}

    if args.smoke:
        result["overfit"] = run_overfit(args, ctx)
    if args.bench and device.type == "cuda":
        result["bench"] = run_bench(args, ctx)
    if args.overfit_only:
        result["wall_s"] = time.perf_counter() - t_start
        write_json(result, out_dir / f"fold{args.fold}_result.json")
        return result

    # --- data
    lab_idx = labels.set_index("StudyInstanceUID")[LABELS]
    tr_t = lab_idx.reindex(train_uids).to_numpy(np.float64)
    prior = np.clip(np.nanmean(tr_t, axis=0), 1e-4, 1 - 1e-4)
    prior_loss = float(np.nanmean(-(tr_t * np.log(prior) + (1 - tr_t) * np.log(1 - prior))))
    ds_train = knee2_data.KneeCacheDatasetV2(index, labels, slots, args.k_train, True, cache_dir, uids=train_uids,
                                             slot_drop=args.slot_drop, mirror_p=args.mirror_p, img=ctx["img"])
    eval_uids = sorted(set(val_uids) | set(gold_uids))
    ds_val = knee2_data.KneeCacheDatasetV2(index, labels, slots, args.k_val, False, cache_dir, uids=eval_uids,
                                           img=ctx["img"])

    model = build_model(args, prior=prior.tolist()).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(param_groups(model, args.lr_backbone, args.lr_head, args.weight_decay))
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n_batches = math.ceil(len(ds_train) / args.batch)
    if args.max_steps_per_epoch:
        n_batches = min(n_batches, args.max_steps_per_epoch * args.accum)
    steps_per_epoch = math.ceil(n_batches / args.accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(round(args.warmup_epochs * steps_per_epoch)))
    ema = None
    if args.ema_half_life > 0:
        decay = 0.5 ** (1.0 / max(1.0, args.ema_half_life * steps_per_epoch))
        ema = EMA(model, decay)
    print(f"[train] steps/epoch {steps_per_epoch}, total {total_steps}, warmup {warmup}, "
          f"ema decay {ema.decay if ema else None}, params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, "
          f"prior loss {prior_loss:.4f}", flush=True)

    def evaluate(net, k, mirror=False):
        ds_val.k = k
        ds_val.mirror_tta = mirror
        loader = make_loader(ds_val, max(1, args.batch), args.workers, False, SEED)
        uids, probs, vloss, secs = predict(net, loader, device, amp=amp, mirror_tta=mirror)
        tgt = lab_idx.reindex(uids).to_numpy()
        vs = set(val_uids)
        is_val = np.array([u in vs for u in uids], dtype=bool)
        is_g = np.array([u in gold for u in uids], dtype=bool)
        is_gi = np.array([u in gold_infold for u in uids], dtype=bool)
        va = auc_by_label((tgt[is_val] >= 0.5).astype(int), probs[is_val], LABELS) if is_val.any() else {}
        ga = auc_by_label((tgt[is_g] >= 0.5).astype(int), probs[is_g], LABELS) if is_g.any() else {}
        gi = auc_by_label((tgt[is_gi] >= 0.5).astype(int), probs[is_gi], LABELS) if is_gi.any() else {}
        return {"uids": uids, "probs": probs, "loss": vloss, "secs": secs, "val_auc": va, "gold_auc": ga,
                "gold_in_auc": gi}

    def write_config(epochs_done: int, complete: bool) -> None:
        write_json({"model_kwargs": model_kwargs(args), "slots": slots, "k_infer": args.k_infer,
                    "img": ctx["img"], "fov_mm": manifest.get("fov_mm"), "jpeg_q": ctx["jpeg_q"], "hashes": hashes,
                    "preproc2_version": manifest.get("preproc2_version"), "label_priors": label_priors(labels),
                    "folds_trained": [args.fold], "seed": SEED, "epochs": args.epochs, "epochs_done": epochs_done,
                    "complete": complete, "weights_dtype": "fp32", "smoke": bool(args.smoke),
                    "lr_backbone": args.lr_backbone, "lr_head": args.lr_head, "ema_half_life": args.ema_half_life,
                    "mirror_p": args.mirror_p, "k_train": args.k_train, "batch": args.batch, "accum": args.accum,
                    "env": env_report()}, out_dir / f"fold{args.fold}_config.json")

    log_rows, step, start_epoch = [], 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ck["fold"] != args.fold or ck["epochs"] != args.epochs:
            raise RuntimeError(f"resume checkpoint is for fold {ck['fold']} / {ck['epochs']} epochs")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if ema:
            ema.module.load_state_dict(ck["ema"])
            ema.n = ck["ema_n"]
        step, start_epoch, log_rows = ck["step"], ck["epoch"], list(ck["log_rows"])
        print(f"[resume] from epoch {start_epoch}, step {step}", flush=True)
    write_config(len(log_rows), False)
    epoch_times = []
    for epoch in range(start_epoch, args.epochs):
        el_h = (time.perf_counter() - t_start) / 3600
        if args.time_budget_h and epoch_times and el_h + 1.15 * np.mean(epoch_times) / 3600 > args.time_budget_h:
            print(f"[budget] stop before epoch {epoch + 1}: elapsed {el_h:.2f} h", flush=True)
            result["stopped_early_at_epoch"] = epoch
            break
        ds_train.set_epoch(epoch)
        loader = make_loader(ds_train, args.batch, args.workers, True, SEED + epoch, drop_last=False)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_ep = time.perf_counter()
        n_img, losses, pending, t_wait, t_comp = 0, [], [], 0.0, 0.0
        t_fetch = time.perf_counter()
        for it, b in enumerate(loader):
            if it >= n_batches:
                break
            t_wait += time.perf_counter() - t_fetch
            t0 = time.perf_counter()
            x, m, pos = b["x"].to(device, non_blocking=True), b["slot_mask"].to(device), b["pos"].to(device)
            y, ym = b["y"].to(device), b["y_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x, m, pos, aug=True)
            loss = bce_masked(logits, y, ym)
            scaler.scale(loss / args.accum).backward()
            if (it + 1) % args.accum == 0 or it + 1 == n_batches:
                for g, base in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr_at(base, step, warmup, total_steps)
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema:
                    ema.update(model)
                step += 1
            if device.type == "cuda" and it % 20 == 0:
                torch.cuda.synchronize()
            t_comp += time.perf_counter() - t0
            n_img += int(b["slot_mask"].sum()) * x.shape[2]
            pending.append(loss.detach())
            if len(pending) >= 20:
                losses += torch.stack(pending).float().cpu().tolist()
                pending = []
            if it % 200 == 0 and losses:
                print(f"[ep {epoch + 1} it {it}/{n_batches}] loss {np.mean(losses[-50:]):.4f} "
                      f"{n_img / max(1e-9, time.perf_counter() - t_ep):.0f} img/s", flush=True)
            t_fetch = time.perf_counter()
        if pending:
            losses += torch.stack(pending).float().cpu().tolist()
        t_train = time.perf_counter() - t_ep
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "img_s_wall": n_img / max(t_train, 1e-9),
               "loader_wait_frac": t_wait / max(t_train, 1e-9), "train_s": t_train,
               "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
               "lr_bb": opt.param_groups[0]["lr"]}
        last = epoch + 1 == args.epochs
        if (epoch + 1) % args.eval_every == 0 or last:
            ev = evaluate(ema.module if ema else model, args.k_val)
            row.update(val_loss=ev["loss"], val_auc_macro=macro(ev["val_auc"]), gold_auc_macro=macro(ev["gold_auc"]),
                       gold_auc_infold_macro=macro(ev["gold_in_auc"]), eval_s=ev["secs"],
                       eval_s_per_study=ev["secs"] / max(1, len(ev["uids"])),
                       **{f"val_auc_{k}": v for k, v in ev["val_auc"].items()})
        row["epoch_s"] = time.perf_counter() - t_ep
        epoch_times.append(row["epoch_s"])
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(out_dir / f"fold{args.fold}_log.csv", index=False)
        print(f"[epoch {epoch + 1}/{args.epochs}] train {row['train_loss']:.4f} val {row.get('val_loss', float('nan')):.4f} "
              f"valAUC {row.get('val_auc_macro', float('nan')):.4f} goldAUC {row.get('gold_auc_macro', float('nan')):.4f} "
              f"{row['img_s_wall']:.0f} img/s wait {row['loader_wait_frac']:.2f} mem {row['max_mem_gb']:.2f} GB "
              f"epoch {row['epoch_s']:.0f}s", flush=True)
        net = ema.module if ema else model
        torch.save(net.state_dict(), out_dir / f"fold{args.fold}_ema.pt")
        torch.save({"fold": args.fold, "epochs": args.epochs, "epoch": epoch + 1, "step": step,
                    "model": model.state_dict(), "ema": ema.module.state_dict() if ema else None,
                    "ema_n": ema.n if ema else 0, "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "log_rows": log_rows}, out_dir / f"fold{args.fold}_ckpt.tmp")
        os.replace(out_dir / f"fold{args.fold}_ckpt.tmp", out_dir / f"fold{args.fold}_ckpt.pt")
        write_config(len(log_rows), False)
        if args.stop_after_epoch and epoch + 1 >= args.stop_after_epoch:
            print(f"[debug] stop after epoch {epoch + 1}", flush=True)
            return {"fold": args.fold, "stopped_after_epoch": epoch + 1}
        if args.plateau_guard and epoch == 1 and row["train_loss"] > prior_loss:
            print(f"[guard] train loss {row['train_loss']:.4f} > prior loss {prior_loss:.4f} after 2 epochs", flush=True)
            sys.exit(3)
        if epoch == 0 and ((args.guard_epoch_min and row["epoch_s"] > 60 * args.guard_epoch_min)
                           or (args.guard_wait and row["loader_wait_frac"] > args.guard_wait)):
            print(f"[guard] epoch 1: {row['epoch_s'] / 60:.1f} min, loader wait {row['loader_wait_frac']:.2f}", flush=True)
            sys.exit(5)
        if epoch == 1 and args.guard_val_loss and not row.get("val_loss", 0.0) < args.guard_val_loss:
            print(f"[guard] epoch-2 val loss {row.get('val_loss')} is not below baseline {args.guard_val_loss}", flush=True)
            sys.exit(4)
        if args.stop_file and Path(args.stop_file).exists():
            print(f"[stop] {args.stop_file} exists", flush=True)
            sys.exit(6)

    # --- final: EMA with k_infer (OOF + all gold); raw model at k_val for comparison
    final_net = ema.module if ema else model
    fin = evaluate(final_net, args.k_infer)
    oof = pd.DataFrame(fin["probs"], columns=LABELS)
    oof.insert(0, "StudyInstanceUID", fin["uids"])
    oof["is_gold"] = [int(u in gold) for u in fin["uids"]]
    oof["in_fold"] = [int(fold_of.get(u, -9) == args.fold) for u in fin["uids"]]
    oof["fold_model"] = args.fold
    oof.to_csv(out_dir / f"fold{args.fold}_oof.csv", index=False)
    result["final_ema_kinfer"] = {"val_auc_macro": macro(fin["val_auc"]), "gold_auc_macro": macro(fin["gold_auc"]),
                                  "gold_auc_infold_macro": macro(fin["gold_in_auc"]), "val_loss": fin["loss"],
                                  "eval_s_per_study": fin["secs"] / max(1, len(fin["uids"])),
                                  "val_auc": fin["val_auc"], "gold_auc": fin["gold_auc"]}
    if ema:
        raw = evaluate(model, args.k_val)
        result["final_raw_kval"] = {"val_auc_macro": macro(raw["val_auc"]), "gold_auc_macro": macro(raw["gold_auc"])}
    torch.save(final_net.state_dict(), out_dir / f"fold{args.fold}_ema.pt")
    write_config(len(log_rows), "stopped_early_at_epoch" not in result)
    if args.parity_n > 0 and args.comp_dir:
        result["parity"] = run_parity(args, ctx, final_net)
    result["log_last"] = log_rows[-1] if log_rows else None
    result["wall_s"] = time.perf_counter() - t_start
    write_json(result, out_dir / f"fold{args.fold}_result.json")
    print(f"[done] fold {args.fold} in {result['wall_s'] / 60:.1f} min", flush=True)
    return result


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
