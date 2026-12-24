"""OOF check of mirror TTA for v2: the fold model scores its own validation studies (plus gold) from the cache,
plain and mirrored view in one pass. Writes fold{F}_tta.csv with columns <label> (plain) and m_<label>
(mirrored view, labels swapped back, MCL / Baker's copied from the plain view). AUC is computed offline.

python knee2_tta_eval.py --fold 0 --weights_dir W --cache_dir C --code_dir D --out_dir O [--k 16]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch


def main(argv=None) -> Path:
    """Score the held-out studies of one fold with the plain and the mirrored view. Returns the csv path."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--weights_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--code_dir", required=True, help="folder with knee2_*.py, folds.csv, labels csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_studies", type=int, default=0, help="tests only")
    ap.add_argument("--allow_smoke", action="store_true")
    a = ap.parse_args(argv)
    code = Path(a.code_dir)
    sys.path.insert(0, str(code))
    import knee2_data
    import knee2_infer
    import knee2_train
    from knee_common import LABELS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = Path(a.weights_dir)
    models, cfgs = knee2_infer.load_models(w, [code], dev, allow_smoke=a.allow_smoke)
    by_fold = {c["folds_trained"][0]: m for m, c in zip(models, cfgs)}
    model, cfg = by_fold[a.fold], cfgs[[c["folds_trained"][0] for c in cfgs].index(a.fold)]
    folds = pd.read_csv(code / "folds.csv")
    labels = pd.read_csv(code / "labels_report_with_gold.csv")
    gold = set(labels.loc[labels["is_gold"] == 1, "StudyInstanceUID"])
    in_fold = set(folds.loc[folds["fold"] == a.fold, "StudyInstanceUID"])
    index = pd.read_parquet(Path(a.cache_dir) / "index.parquet")
    uids = sorted((in_fold | gold) & set(index["study_uid"]))
    if a.max_studies:
        uids = uids[: a.max_studies]
    ds = knee2_data.KneeCacheDatasetV2(index, None, cfg["slots"], a.k, False, a.cache_dir, uids=uids,
                                       mirror_tta=True, img=int(cfg["img"]))
    loader = knee2_train.make_loader(ds, a.batch, a.workers, False, knee2_train.SEED)
    amp = dev.type == "cuda"
    rows, t0 = [], time.perf_counter()
    with torch.no_grad():
        for b in loader:
            m = b["slot_mask"].to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                lp = model(b["x"].to(dev), m, b["pos"].to(dev)).float()
                lm = model(b["x_m"].to(dev), m, b["pos_m"].to(dev)).float()
            p = torch.sigmoid(lp).cpu().numpy()
            pm = knee2_data.swap_labels(torch.sigmoid(lm).cpu().numpy())
            pm[:, knee2_data.MIRROR_UNDEFINED] = p[:, knee2_data.MIRROR_UNDEFINED]
            for i, u in enumerate(b["study_uid"]):
                rows.append({"StudyInstanceUID": u, **dict(zip(LABELS, p[i])),
                             **{f"m_{k}": v for k, v in zip(LABELS, pm[i])}})
    df = pd.DataFrame(rows)
    df["is_gold"] = df["StudyInstanceUID"].isin(gold).astype(int)
    df["in_fold"] = df["StudyInstanceUID"].isin(in_fold).astype(int)
    df["fold_model"] = a.fold
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fold{a.fold}_tta.csv"
    df.to_csv(path, index=False)
    print(f"[tta] fold {a.fold}: {len(df)} studies in {time.perf_counter() - t0:.0f} s -> {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
