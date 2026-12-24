"""Training of one fold (CLI). Launched by the K02 notebook as a subprocess, one per GPU.

python knee_train.py --fold F --epochs 10 --k_train 8 --k_infer 16 --img 256
   --slots SAG_FS,COR_FS,AX_FS --backbone convnext_nano.in12k_ft_in1k
   --cache_dir <path> --code_dir <path> --out_dir /kaggle/working [--smoke] [--overfit_test]

Gold studies (is_gold == 1) never enter training. They are used only for the gold AUC.
"""
from __future__ import annotations

import argparse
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

SEED = 42


def parse_args(argv=None):
    """Command line arguments; the K02 notebook passes the settings of each run explicitly."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--k_train", type=int, default=8)
    ap.add_argument("--k_infer", type=int, default=16)
    ap.add_argument("--img", type=int, default=256)
    ap.add_argument("--slots", default="SAG_FS,COR_FS,AX_FS")
    ap.add_argument("--backbone", default="convnext_nano.in12k_ft_in1k")
    ap.add_argument("--pretrained", default="", help="path to timm safetensors file")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--code_dir", required=True)
    ap.add_argument("--out_dir", default="/kaggle/working")
    ap.add_argument("--comp_dir", default="", help="competition folder, needed for --parity_n")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--lr_backbone", type=float, default=2e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--smoke", action="store_true", help="overfit test, then short training, then parity")
    ap.add_argument("--overfit_test", action="store_true", help="only the overfit test")
    ap.add_argument("--overfit_n", type=int, default=16)
    ap.add_argument("--overfit_steps", type=int, default=100)
    ap.add_argument("--overfit_lr", type=float, default=3e-4)
    ap.add_argument("--overfit_k", type=int, default=0, help="slices per slot in the overfit test (0 = k_train)")
    ap.add_argument("--no_amp", action="store_true", help="fp32 in the overfit test (debugging)")
    ap.add_argument("--tag", default="", help="suffix of the overfit output files")
    ap.add_argument("--overfit_backbone_lr_mult", type=float, default=0.2,
                    help="multiplier of overfit_lr for the backbone (0.2 = same ratio as in real training)")
    ap.add_argument("--parity_n", type=int, default=0)
    ap.add_argument("--plateau_guard", action="store_true",
                    help="exit with code 3 if after epoch 2 the train loss is above the constant-prior loss "
                         "(nothing learned)")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- metrics

def auc_by_label(y_true: np.ndarray, p: np.ndarray, labels: list[str]) -> dict[str, float]:
    """AUC per label; labels with a single class in y_true give NaN and are skipped by the macro mean."""
    out = {}
    for j, name in enumerate(labels):
        yt = y_true[:, j]
        if len(yt) and 0 < yt.sum() < len(yt):
            out[name] = float(roc_auc_score(yt, p[:, j]))
        else:
            out[name] = float("nan")
    return out


def macro(d: dict[str, float]) -> float:
    """Mean over the labels that have a value."""
    vals = [v for v in d.values() if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- helpers

def set_lr(opt, base_lrs, step, warmup, total, min_lr=1e-6):
    """Set the learning rates of this step: linear warm-up, then cosine decay to min_lr."""
    for g, base in zip(opt.param_groups, base_lrs):
        if step < warmup:
            lr = base * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, total - warmup)
            lr = min_lr + (base - min_lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
        g["lr"] = lr


def make_param_groups(model, lr_bb, lr_head, wd):
    """Own learning rates for backbone and head; no weight decay for biases and normalisation layers."""
    groups = {"bb_decay": [], "bb_nodecay": [], "hd_decay": [], "hd_nodecay": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nodecay = p.ndim <= 1 or name.endswith(".bias")
        key = ("bb_" if name.startswith("backbone.") else "hd_") + ("nodecay" if nodecay else "decay")
        groups[key].append(p)
    out = []
    for key, params in groups.items():
        if params:
            out.append({"params": params, "lr": lr_bb if key.startswith("bb_") else lr_head,
                        "weight_decay": 0.0 if key.endswith("nodecay") else wd})
    return out


@torch.no_grad()
def predict(model, loader, device, use_amp=True, labels_t=None):
    """Returns uids, probs [N,12], mean loss (if y is given), seconds."""
    model.eval()
    uids, probs, losses = [], [], []
    t0 = time.perf_counter()
    for b in loader:
        x = b["x"].to(device, non_blocking=True)
        m = b["slot_mask"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            logits = model(x, m)
        logits = logits.float()
        probs.append(torch.sigmoid(logits).cpu().numpy())
        y, ym = b["y"].to(device), b["y_mask"].to(device)
        per_label = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none") * ym
        losses.append((per_label.sum() / ym.sum().clamp(min=1)).item())
        uids += list(b["study_uid"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    return uids, np.concatenate(probs), float(np.mean(losses)) if losses else float("nan"), time.perf_counter() - t0


def make_loader(ds, batch, workers, shuffle, seed, drop_last=False):
    """DataLoader whose order depends only on `seed`."""
    from knee_data import worker_init_fn
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=worker_init_fn, generator=g, drop_last=drop_last,
                      persistent_workers=False, prefetch_factor=2 if workers > 0 else None)


def bce_masked(logits, y, ym):
    """Binary cross-entropy averaged over the labels that are present (ym = 1)."""
    per_label = nn.functional.binary_cross_entropy_with_logits(logits.float(), y, reduction="none") * ym
    return per_label.sum() / ym.sum().clamp(min=1)


# --------------------------------------------------------------------------- main

def run_overfit(args, ctx) -> dict:
    """16 studies, no augmentation, hard targets, head lr 3e-4 (backbone x0.2), 100 steps. Train loss must drop below 0.1."""
    import knee_data
    import knee_model
    from knee_common import LABELS, seed_everything
    seed_everything(SEED)
    device = ctx["device"]
    uids = ctx["train_uids"][: args.overfit_n]
    lab = ctx["labels"].copy()
    lab[LABELS] = (lab[LABELS] >= 0.5).astype(float)
    ds = knee_data.KneeCacheDataset(ctx["index"], ctx["meta"], lab, ctx["slots"], args.overfit_k or args.k_train,
                                    train=False, cache_dir=args.cache_dir, uids=uids)
    loader = make_loader(ds, args.batch, args.workers, True, SEED, drop_last=False)
    model = knee_model.KneeNet(args.backbone, len(ctx["slots"]), pretrained_file=args.pretrained or None,
                               drop_path=0.0, head_drop=0.0).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.overfit_lr * args.overfit_backbone_lr_mult},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")], "lr": args.overfit_lr}],
        weight_decay=0.0)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    model.train()
    step, losses = 0, []
    t0 = time.perf_counter()
    while step < args.overfit_steps:
        for b in loader:
            x, m = b["x"].to(device), b["slot_mask"].to(device)
            y, ym = b["y"].to(device), b["y_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x, m)
            loss = bce_masked(logits, y, ym)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
            step += 1
            if step % 10 == 0:
                print(f"[overfit] step {step} loss {np.mean(losses[-4:]):.4f}", flush=True)
            if step >= args.overfit_steps:
                break
    final = float(np.mean(losses[-4:]))
    res = {"variant": {"lr": args.overfit_lr, "bb_mult": args.overfit_backbone_lr_mult, "k": args.overfit_k or args.k_train,
                       "amp": amp}, "n_studies": len(uids), "steps": step,
           "loss_first4": float(np.mean(losses[:4])), "loss_last4": final,
           "passed": bool(final < 0.1 and np.isfinite(final)), "seconds": time.perf_counter() - t0}
    pd.DataFrame({"step": np.arange(1, len(losses) + 1), "loss": losses}).to_csv(
        Path(args.out_dir) / f"fold{args.fold}_overfit{args.tag}_log.csv", index=False)
    from knee_common import write_json
    write_json(res, Path(args.out_dir) / f"fold{args.fold}_overfit{args.tag}.json")
    print(f"[overfit] {res}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return res


def main(argv=None):
    """Train one fold, score its validation studies and the gold studies, write weights, log and config."""
    args = parse_args(argv)
    sys.path.insert(0, args.code_dir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import knee_data
    import knee_model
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = args.slots.split(",")
    cache_dir = Path(args.cache_dir)
    code_dir = Path(args.code_dir)

    # --- the cache must have been built by the same preprocessing code
    manifest = read_json(cache_dir / "manifest.json")
    cur_sha = file_sha256(code_dir / "knee_pre.py")
    if manifest.get("preproc_sha256") != cur_sha:
        raise RuntimeError("cache was built by a different knee_pre.py: rebuild K01 "
                           f"(cache {manifest.get('preproc_sha256')} vs code {cur_sha})")
    index = pd.read_parquet(cache_dir / "index.parquet")
    meta = pd.read_parquet(cache_dir / "series_meta.parquet")
    labels = load_labels(code_dir / "labels_report_with_gold.csv")
    folds = load_folds(code_dir / "folds.csv")

    in_cache = set(index["study_uid"])
    gold = set(labels.loc[labels["is_gold"] == 1, "StudyInstanceUID"])
    fold_of = dict(zip(folds["StudyInstanceUID"], folds["fold"]))
    train_uids = sorted(u for u in in_cache if u not in gold and fold_of.get(u, -1) not in (-1, args.fold))
    val_uids = sorted(u for u in in_cache if u not in gold and fold_of.get(u, -1) == args.fold)
    gold_uids = sorted(u for u in in_cache if u in gold)
    gold_infold = {u for u in gold_uids if fold_of.get(u) == args.fold}
    assert not (set(train_uids) & gold), "gold studies leaked into training"
    print(f"[data] fold {args.fold}: train {len(train_uids)}, val {len(val_uids)}, gold {len(gold_uids)} "
          f"(in fold {len(gold_infold)}), cache studies {len(in_cache)}", flush=True)
    ctx = {"device": device, "index": index, "meta": meta, "labels": labels, "slots": slots,
           "train_uids": train_uids, "gold_uids": gold_uids}

    result = {"fold": args.fold}
    if args.smoke or args.overfit_test:
        result["overfit"] = run_overfit(args, ctx)
        if args.overfit_test and not args.smoke:
            return result

    # --- datasets
    ds_train = knee_data.KneeCacheDataset(index, meta, labels, slots, args.k_train, True,
                                          cache_dir=cache_dir, uids=train_uids)
    eval_uids = sorted(set(val_uids) | set(gold_uids))
    ds_eval = knee_data.KneeCacheDataset(index, meta, labels, slots, args.k_infer, False,
                                         cache_dir=cache_dir, uids=eval_uids)
    train_loader_kw = dict(batch=args.batch, workers=args.workers)
    eval_loader = make_loader(ds_eval, args.batch * 2, args.workers, False, SEED)

    model = knee_model.KneeNet(args.backbone, len(slots), pretrained_file=args.pretrained or None)
    model = model.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(make_param_groups(model, args.lr_backbone, args.lr_head, args.weight_decay))
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    steps_per_epoch = math.ceil(math.ceil(len(ds_train) / args.batch) / args.accum)
    total_steps, warmup = steps_per_epoch * args.epochs, steps_per_epoch
    print(f"[train] steps/epoch {steps_per_epoch}, total {total_steps}, params "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, device {device}", flush=True)

    lab_idx = labels.set_index("StudyInstanceUID")[LABELS]
    tr_t = lab_idx.reindex(train_uids).to_numpy(np.float64)
    pri = np.clip(np.nanmean(tr_t, axis=0), 1e-6, 1 - 1e-6)
    prior_loss = float(np.nanmean(-(tr_t * np.log(pri) + (1 - tr_t) * np.log(1 - pri))))
    print(f"[train] loss of constant priors on the training labels: {prior_loss:.4f}", flush=True)
    log_rows, step = [], 0
    for epoch in range(args.epochs):
        ds_train.set_epoch(epoch)
        loader = make_loader(ds_train, train_loader_kw["batch"], train_loader_kw["workers"], True, SEED + epoch)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_ep = time.perf_counter()
        n_img, tr_losses = 0, []
        t_train = 0.0
        for it, b in enumerate(loader):
            t0 = time.perf_counter()
            x, m = b["x"].to(device, non_blocking=True), b["slot_mask"].to(device)
            y, ym = b["y"].to(device), b["y_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x, m)
            loss = bce_masked(logits, y, ym)
            scaler.scale(loss / args.accum).backward()
            if (it + 1) % args.accum == 0 or it + 1 == len(loader):
                set_lr(opt, base_lrs, step, warmup, total_steps)
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train += time.perf_counter() - t0
            n_img += int(np.prod(x.shape[:3]))
            tr_losses.append(float(loss.item()))
        # --- evaluation
        uids, probs, val_loss, t_val = predict(model, eval_loader, device)
        pdf = pd.DataFrame(probs, columns=LABELS)
        pdf.insert(0, "StudyInstanceUID", uids)
        pdf["is_gold"] = [int(u in gold) for u in uids]
        tgt = lab_idx.reindex(uids).to_numpy()
        val_set = set(val_uids)
        is_val = np.array([u in val_set for u in uids])
        is_g = pdf["is_gold"].to_numpy() == 1
        val_auc = auc_by_label((tgt[is_val] >= 0.5).astype(int), probs[is_val], LABELS)
        gold_auc = auc_by_label((tgt[is_g] >= 0.5).astype(int), probs[is_g], LABELS)
        g_in = np.array([u in gold_infold for u in uids])
        gold_in_auc = auc_by_label((tgt[g_in] >= 0.5).astype(int), probs[g_in], LABELS)
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(tr_losses)), "val_loss": val_loss,
               "val_auc_macro": macro(val_auc), **{f"val_auc_{k}": v for k, v in val_auc.items()},
               "gold_auc_macro": macro(gold_auc), "gold_auc_infold_macro": macro(gold_in_auc),
               "n_val_labels_valid": int(sum(not math.isnan(v) for v in val_auc.values())),
               "img_s": n_img / max(t_train, 1e-9),
               "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
               "epoch_s": time.perf_counter() - t_ep, "eval_s": t_val, "eval_s_per_study": t_val / max(1, len(uids)),
               **{f"gold_auc_{k}": v for k, v in gold_auc.items()}}
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(out_dir / f"fold{args.fold}_log.csv", index=False)
        print(f"[epoch {epoch + 1}/{args.epochs}] train {row['train_loss']:.4f} val {val_loss:.4f} "
              f"valAUC {row['val_auc_macro']:.4f} goldAUC {row['gold_auc_macro']:.4f} "
              f"{row['img_s']:.0f} img/s mem {row['max_mem_gb']:.2f} GB epoch {row['epoch_s']:.0f}s", flush=True)
        torch.save(model.state_dict(), out_dir / f"fold{args.fold}_last.pt")
        if args.plateau_guard and epoch == 1 and row["train_loss"] > prior_loss:
            print(f"[guard] train loss {row['train_loss']:.4f} is above constant-prior loss {prior_loss:.4f} "
                  f"after 2 epochs: lower the learning rates", flush=True)
            sys.exit(3)

    # --- out-of-fold predictions of the last epoch, then the config of this fold
    oof = pdf[[("StudyInstanceUID"), *LABELS, "is_gold"]].copy()
    oof = oof[[u in val_set or u in gold_infold for u in oof["StudyInstanceUID"]]]
    oof.to_csv(out_dir / f"fold{args.fold}_oof.csv", index=False)
    write_json({"backbone": args.backbone, "img": args.img, "slots": slots, "k_infer": args.k_infer,
                "preproc_sha256": cur_sha, "preproc_version": manifest.get("preproc_version"),
                "label_priors": label_priors(labels), "folds_trained": [args.fold], "seed": SEED,
                "epochs": args.epochs, "smoke": bool(args.smoke), "lr_backbone": args.lr_backbone,
                "lr_head": args.lr_head, "env": env_report()},
               out_dir / f"fold{args.fold}_config.json")
    result["final"] = log_rows[-1]

    if args.parity_n > 0:
        result["parity"] = run_parity(args, ctx, model, device, slots, val_uids, cache_dir)
    return result


def run_parity(args, ctx, model, device, slots, val_uids, cache_dir) -> dict:
    """Same studies through (a) the cache and (b) raw DICOM + knee_pre. Predictions must match."""
    import knee_data
    comp = Path(args.comp_dir)
    uids = (list(val_uids) + [u for u in ctx["gold_uids"] if u not in set(val_uids)])[: args.parity_n]
    ds_c = knee_data.KneeCacheDataset(ctx["index"], ctx["meta"], None, slots, args.k_infer, False,
                                      cache_dir=cache_dir, uids=uids)
    ds_d = knee_data.KneeDicomDataset(None, comp / "train_series.csv", comp / "train_series", slots, args.k_infer,
                                      uids=list(ds_c.uids))
    x_equal = []
    t_load = []
    for i in range(len(ds_c)):
        a, b = ds_c[i], ds_d[i]
        t_load.append(b["t_load"])
        x_equal.append(bool(torch.equal(a["x"], b["x"]) and torch.equal(a["slot_mask"], b["slot_mask"])))
    out = {}
    for tag, amp in (("fp16", True), ("fp32", False)):
        la = DataLoader(ds_c, batch_size=2, shuffle=False, num_workers=0)
        lb = DataLoader(ds_d, batch_size=2, shuffle=False, num_workers=0)
        _, pa, _, _ = predict(model, la, device, use_amp=amp)
        _, pb, _, t_d = predict(model, lb, device, use_amp=amp)
        out[tag] = np.abs(pa - pb).max(axis=1)
    df = pd.DataFrame({"StudyInstanceUID": list(ds_c.uids), "x_identical": x_equal,
                       "max_abs_dp_fp16": out["fp16"], "max_abs_dp_fp32": out["fp32"]})
    df.to_csv(Path(args.out_dir) / "parity.csv", index=False)
    res = {"n": len(df), "x_identical_all": bool(all(x_equal)), "max_abs_dp_fp16": float(out["fp16"].max()),
           "max_abs_dp_fp32": float(out["fp32"].max()),
           "dicom_load_s_per_study_mean": float(np.mean(t_load)), "dicom_load_s_per_study_max": float(np.max(t_load))}
    from knee_common import write_json
    write_json(res, Path(args.out_dir) / "parity.json")
    print(f"[parity] {res}", flush=True)
    return res


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
