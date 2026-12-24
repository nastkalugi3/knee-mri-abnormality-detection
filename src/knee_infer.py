"""Inference helpers for the submission notebook (K03).

This module and K03 never read the training table or the report text. Priors come from
config.json (written at training time) or from knee_common.FALLBACK_PRIORS.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from knee_common import FALLBACK_PRIORS, LABELS


def load_models(weights_dir: Path, cfg: dict, device) -> list[torch.nn.Module]:
    """Load every fold*_last.pt found in weights_dir. state_dict only, weights_only=True."""
    import knee_model
    models = []
    for p in sorted(Path(weights_dir).glob("fold*_last.pt")):
        m = knee_model.KneeNet(cfg["backbone"], len(cfg["slots"]), pretrained_file=None)
        state = torch.load(p, map_location="cpu", weights_only=True)
        m.load_state_dict(state)
        m = m.to(device).eval().to(memory_format=torch.channels_last)
        models.append(m)
    if not models:
        raise RuntimeError(f"no fold*_last.pt in {weights_dir}")
    return models


def predict_views(models, views: list[torch.Tensor], m: torch.Tensor, device) -> torch.Tensor:
    """Mean of sigmoid outputs over all models and all views (view 0 = the standard slice positions,
    the others = shifted positions of TTA). Every view goes through every model."""
    acc, n = None, 0
    with torch.no_grad():
        for x in views:
            x = x.to(device, non_blocking=True)
            for model in models:
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    p = torch.sigmoid(model(x, m).float())
                acc = p if acc is None else acc + p
                n += 1
    return acc / n


def _predict_batch(models, batch, device, rows: list) -> None:
    m = batch["slot_mask"].to(device)
    views = [batch["x"]]
    if "x_tta" in batch:                      # [B,V,S,K,3,H,W] -> V extra views [B,S,K,3,H,W]
        views += [batch["x_tta"][:, v] for v in range(batch["x_tta"].shape[1])]
    t0 = time.perf_counter()
    probs = predict_views(models, views, m, device).cpu().numpy()
    t_gpu = time.perf_counter() - t0
    for i, uid in enumerate(batch["study_uid"]):
        rows.append({"StudyInstanceUID": uid, "status": batch["status"][i], "n_err": int(batch["n_err"][i]),
                     "n_views": len(views),
                     "t_load": float(batch["t_load"][i]), "t_gpu": t_gpu / len(batch["study_uid"]),
                     "err_text": batch["err_text"][i], **dict(zip(LABELS, probs[i].tolist()))})


def _child(fn, conn) -> None:
    try:
        conn.send(("ok", fn()))
    except BaseException as exc:  # noqa: BLE001 - report everything to the parent
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _to_plain(obj):
    """Tensors -> numpy so that the result can cross a pipe without torch shared-memory handles."""
    if isinstance(obj, torch.Tensor):
        return ("__tensor__", obj.numpy())
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    return obj


def _from_plain(obj):
    if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__tensor__":
        return torch.from_numpy(obj[1])
    if isinstance(obj, dict):
        return {k: _from_plain(v) for k, v in obj.items()}
    return obj


def call_with_timeout(fn, timeout_s: float):
    """Runs fn() in a forked child process and returns its result; kills the child after timeout_s seconds.

    A hung read or decoder in the main process cannot be interrupted, so the work is done in a child that can be killed.
    Raises TimeoutError on timeout and RuntimeError if the child fails or dies."""
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(lambda: _to_plain(fn()), child), daemon=True)
    proc.start()
    child.close()
    try:
        if not parent.poll(timeout_s):
            raise TimeoutError(f"no result after {timeout_s:.0f} s")
        try:
            status, value = parent.recv()
        except EOFError as exc:
            raise RuntimeError("worker process died") from exc
        if status != "ok":
            raise RuntimeError(value)
        return _from_plain(value)
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        parent.close()


def predict_loader(models, loader, deadline_ts: float, device=None, rows: list | None = None,
                   study_timeout_s: float = 300.0) -> pd.DataFrame:
    """Mean of sigmoid outputs over models. Never loses finished predictions.

    Predictions are collected in `rows` (pass your own list to keep them even if this call dies).
    A failure while iterating the loader (dead worker, timeout) is caught; the studies that are
    still missing are then processed one by one, each in its own child process with a hard timeout
    `study_timeout_s` (0 = no child, run in the main process). Studies that fail or time out again are left
    out and get priors in make_submission. After the deadline nothing new starts.
    """
    device = device or next(models[0].parameters()).device
    rows = rows if rows is not None else []
    done: set[str] = set()

    def run(iterable, tag):
        try:
            for batch in iterable:
                if time.time() > deadline_ts:
                    print("[infer] deadline reached, the remaining studies get priors", flush=True)
                    return "deadline"
                try:
                    _predict_batch(models, batch, device, rows)
                    done.update(batch["study_uid"])
                except Exception as exc:  # noqa: BLE001 - one bad batch must not kill the run
                    print(f"[infer] {tag}: batch failed: {type(exc).__name__}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001 - worker died or timed out
            print(f"[infer] {tag}: loader failed: {type(exc).__name__}: {exc}", flush=True)
            return "loader_failed"
        return "ok"

    state = run(loader, "main")
    if state == "loader_failed":
        ds = loader.dataset
        left = [i for i, u in enumerate(ds.uids) if u not in done]
        print(f"[infer] retrying {len(left)} studies in the main process", flush=True)
        from torch.utils.data import default_collate

        def one_by_one():
            for i in left:
                if time.time() > deadline_ts:
                    return
                try:
                    item = call_with_timeout(lambda i=i: ds[i], study_timeout_s) if study_timeout_s > 0 else ds[i]
                    yield default_collate([item])
                except Exception as exc:  # noqa: BLE001 - this study gets priors (TimeoutError included)
                    print(f"[infer] retry: study {ds.uids[i]} failed: {type(exc).__name__}: {exc}", flush=True)

        run(one_by_one(), "retry")
    cols = ["StudyInstanceUID", "status", "n_err", "n_views", "t_load", "t_gpu", "err_text", *LABELS]
    return pd.DataFrame(rows, columns=cols)


def submission_order(test_uids: list[str], sample_path: Path | str | None) -> tuple[list[str], list[str]]:
    """Row order for the submission: sample_submission.csv if it exists and has the same UIDs, else test.csv.

    Returns (order, problems). Duplicates or different UID sets are reported, never raised."""
    problems = []
    if len(set(test_uids)) != len(test_uids):
        problems.append("duplicate UIDs in test.csv")
    if sample_path and Path(sample_path).exists():
        sample = pd.read_csv(sample_path, usecols=["StudyInstanceUID"])["StudyInstanceUID"].tolist()
        if len(set(sample)) != len(sample):
            problems.append("duplicate UIDs in sample_submission.csv")
        if set(sample) == set(test_uids):
            return sample, problems
        problems.append("UID set of sample_submission.csv differs from test.csv; using test.csv order")
    return list(test_uids), problems


def make_submission(test_uids: list[str], preds: pd.DataFrame | None, priors: dict[str, float] | None) -> pd.DataFrame:
    """Rows strictly in test.csv order. No prediction or status == failed -> priors. NaN -> priors. Clipped to [0, 1]."""
    priors = priors or FALLBACK_PRIORS
    base = pd.DataFrame({"StudyInstanceUID": list(test_uids)})
    for k in LABELS:
        base[k] = float(priors[k])
    if preds is not None and len(preds):
        good = preds[preds["status"] != "failed"].drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
        known = base["StudyInstanceUID"].isin(good.index).to_numpy()
        for k in LABELS:
            vals = base["StudyInstanceUID"].map(good[k])
            base.loc[known, k] = vals[known]
    base[LABELS] = base[LABELS].astype(float)
    for k in LABELS:
        base[k] = base[k].fillna(priors[k])
    base[LABELS] = base[LABELS].clip(0.0, 1.0)
    return base[["StudyInstanceUID", *LABELS]]


def validate_submission(df: pd.DataFrame, test_uids: list[str] | None = None,
                        sample_path: Path | str | None = None) -> None:
    """Raise ValueError unless the columns, the row order, the UIDs and the values are what the competition expects."""
    if test_uids is None:
        test_uids = list(df["StudyInstanceUID"])
    cols = ["StudyInstanceUID", *LABELS]
    if sample_path and Path(sample_path).exists():
        sample_cols = list(pd.read_csv(sample_path, nrows=1).columns)
        if sample_cols != cols:
            raise ValueError(f"LABELS differ from sample_submission columns: {sample_cols} vs {cols}")
    if sample_path and Path(sample_path).exists():
        sample_uids = pd.read_csv(sample_path, usecols=["StudyInstanceUID"])["StudyInstanceUID"].tolist()
        if set(sample_uids) != set(test_uids) or len(sample_uids) != len(set(sample_uids)):
            raise ValueError("UIDs of sample_submission.csv and the expected order differ (set or duplicates)")
    if len(set(test_uids)) != len(test_uids) or df["StudyInstanceUID"].duplicated().any():
        raise ValueError("duplicate UIDs")
    if list(df.columns) != cols:
        raise ValueError(f"wrong columns: {list(df.columns)}")
    if len(df) != len(test_uids) or list(df["StudyInstanceUID"]) != list(test_uids):
        raise ValueError("rows do not match test.csv (count or order)")
    vals = df[LABELS].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("NaN or inf in submission")
    if vals.min() < 0 or vals.max() > 1:
        raise ValueError("values outside [0, 1]")


def write_submission(df: pd.DataFrame, path: Path | str = "/kaggle/working/submission.csv") -> None:
    """Atomic write: temp file, then os.replace."""
    validate_submission(df)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
