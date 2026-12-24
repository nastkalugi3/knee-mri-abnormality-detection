"""Out-of-fold check of test-time augmentation by slice-position shift (CLI, one fold, one GPU).

python knee_tta_eval.py --fold 1 --weights_dir <dir with fold1_last.pt, config.json> --cache_dir <K01 cache>
    --code_dir <knee-code> --out_dir /kaggle/working

The model of fold F predicts the validation studies of fold F (and the gold studies of that fold), which it never saw
in training. The same studies are predicted with the standard slice positions and with shifted ones; averages over
view sets are compared by macro AUC against the labels from reports (val) and against the gold labels (gold in-fold).
The paired bootstrap over studies gives the spread of the difference. Nothing is submitted, nothing leaves the fold.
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

DEFAULT_SHIFTS = (-0.5, -0.33, -0.25, 0.25, 0.33, 0.5)
# view sets compared with the baseline (the standard view 0.0 is always included)
DEFAULT_SETS = {
    "tta_pm0.25": (-0.25, 0.25),
    "tta_pm0.33": (-0.33, 0.33),
    "tta_pm0.5": (-0.5, 0.5),
    "tta_pm0.33_pm0.5": (-0.5, -0.33, 0.33, 0.5),
    "tta_all": DEFAULT_SHIFTS,
}


def parse_args(argv=None):
    """Command line arguments."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--weights_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--code_dir", required=True)
    ap.add_argument("--out_dir", default="/kaggle/working")
    ap.add_argument("--shifts", default=",".join(str(x) for x in DEFAULT_SHIFTS))
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N studies")
    ap.add_argument("--n_boot", type=int, default=300)
    return ap.parse_args(argv)


def macro_auc(y: np.ndarray, p: np.ndarray, labels: list[str], knee_train) -> float:
    """Mean ROC-AUC over the labels that have both classes."""
    return knee_train.macro(knee_train.auc_by_label(y, p, labels))


def paired_bootstrap(y, p_base, p_new, labels, knee_train, n_boot: int, seed: int = 0) -> dict:
    """Difference of macro AUC (new minus base) over resampled studies. Labels without both classes are skipped."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = macro_auc(y[idx], p_base[idx], labels, knee_train)
        b = macro_auc(y[idx], p_new[idx], labels, knee_train)
        if not (math.isnan(a) or math.isnan(b)):
            diffs.append(b - a)
    d = np.array(diffs)
    if not len(d):
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_better": float("nan")}
    return {"mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_better": float((d > 0).mean())}


@torch.no_grad()
def predict_views_all(model, loader, device, n_shifts: int):
    """Returns uids and probs [V,N,12]; view 0 = standard positions, views 1.. = shifts in the dataset's order."""
    model.eval()
    uids, chunks = [], [[] for _ in range(n_shifts + 1)]
    for b in loader:
        m = b["slot_mask"].to(device)
        views = [b["x"]] + [b["x_tta"][:, v] for v in range(n_shifts)]
        for v, x in enumerate(views):
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x, m)
            chunks[v].append(torch.sigmoid(logits.float()).cpu().numpy())
        uids += list(b["study_uid"])
    return uids, np.stack([np.concatenate(c) for c in chunks])


def main(argv=None) -> dict:
    """Compare the plain view with averages over shifted views on the held-out studies of one fold."""
    args = parse_args(argv)
    sys.path.insert(0, args.code_dir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import knee_data
    import knee_model
    import knee_train
    from knee_common import LABELS, load_folds, load_labels, read_json, seed_everything, write_json

    seed_everything(42)
    shifts = tuple(float(x) for x in args.shifts.split(",") if x)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wdir = Path(args.weights_dir)
    cfg = read_json(wdir / "config.json")
    slots = cfg["slots"]
    index = pd.read_parquet(Path(args.cache_dir) / "index.parquet")
    meta = pd.read_parquet(Path(args.cache_dir) / "series_meta.parquet")
    labels = load_labels(Path(args.code_dir) / "labels_report_with_gold.csv")
    folds = load_folds(Path(args.code_dir) / "folds.csv")
    fold_of = dict(zip(folds["StudyInstanceUID"], folds["fold"]))
    in_cache = set(index["study_uid"])
    gold = set(labels.loc[labels["is_gold"] == 1, "StudyInstanceUID"])
    val_uids = sorted(u for u in in_cache if u not in gold and fold_of.get(u, -1) == args.fold)
    gold_in = sorted(u for u in in_cache if u in gold and fold_of.get(u, -1) == args.fold)
    uids = val_uids + gold_in
    if args.limit:
        uids = uids[: args.limit]
    print(f"[tta] fold {args.fold}: val {len(val_uids)}, gold in fold {len(gold_in)}, shifts {shifts}", flush=True)

    ds = knee_data.KneeCacheDataset(index, meta, labels, slots, cfg["k_infer"], False, cache_dir=args.cache_dir,
                                    uids=uids, tta_shifts=shifts)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                         worker_init_fn=knee_data.worker_init_fn)
    model = knee_model.KneeNet(cfg["backbone"], len(slots), pretrained_file=None)
    model.load_state_dict(torch.load(wdir / f"fold{args.fold}_last.pt", map_location="cpu", weights_only=True))
    model = model.to(device).to(memory_format=torch.channels_last)
    t0 = time.perf_counter()
    got, probs = predict_views_all(model, loader, device, len(shifts))
    secs = time.perf_counter() - t0
    print(f"[tta] predicted {len(got)} studies x {probs.shape[0]} views in {secs:.0f} s", flush=True)

    lab = labels.set_index("StudyInstanceUID")[LABELS].reindex(got).to_numpy()
    val_set = set(val_uids)
    is_val = np.array([u in val_set for u in got])
    is_gold = ~is_val
    y_val = (lab[is_val] >= 0.5).astype(int)
    y_gold = (lab[is_gold] >= 0.5).astype(int)
    view_of = {0.0: 0, **{sh: i + 1 for i, sh in enumerate(shifts)}}

    def mean_of(shift_set, rows):
        ids = [0] + [view_of[s] for s in shift_set]
        return probs[ids][:, rows].mean(axis=0)

    results = {"fold": args.fold, "epochs": cfg.get("epochs"), "n_val": int(is_val.sum()),
               "n_gold_infold": int(is_gold.sum()), "shifts": list(shifts), "seconds": secs, "sets": {}}
    sets = {"baseline": ()}
    sets.update({f"single_{s:+}": (s,) for s in shifts})
    sets.update({k: v for k, v in DEFAULT_SETS.items() if all(s in view_of for s in v)})
    base_val = mean_of((), is_val)
    for name, shift_set in sets.items():
        pv, pg = mean_of(shift_set, is_val), mean_of(shift_set, is_gold)
        row = {"shifts": list(shift_set), "val_macro": macro_auc(y_val, pv, LABELS, knee_train),
               "gold_infold_macro": macro_auc(y_gold, pg, LABELS, knee_train) if is_gold.sum() > 1 else float("nan")}
        row["val_per_label"] = knee_train.auc_by_label(y_val, pv, LABELS)
        if name != "baseline":
            row["val_delta_boot"] = paired_bootstrap(y_val, base_val, pv, LABELS, knee_train, args.n_boot)
        results["sets"][name] = row
        print(f"[tta] {name:18s} val {row['val_macro']:.4f} gold_infold {row['gold_infold_macro']:.4f}", flush=True)
    # mean absolute difference between the views: how different the shifted views really are
    results["mean_abs_diff_view_vs_base"] = {f"{s:+}": float(np.abs(probs[view_of[s]] - probs[0]).mean()) for s in shifts}
    write_json(results, out / f"tta_fold{args.fold}.json")
    pd.DataFrame({"StudyInstanceUID": got, "is_val": is_val}).to_csv(out / f"tta_fold{args.fold}_uids.csv", index=False)
    np.save(out / f"tta_fold{args.fold}_probs.npy", probs.astype(np.float32))
    return results


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
