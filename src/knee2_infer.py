"""v2 inference from raw DICOM: knee2_pre -> windows -> fold models (EMA weights) -> mean probability.

Used by the submission notebook of the second model (K03-v2). Robustness follows
v1 (knee_infer): finished predictions are never lost, a broken loader is replaced by one-by-one
processing with a hard per-study timeout in a child process, nothing starts after the deadline,
studies without a prediction get the label priors (knee_infer.make_submission does that).
Mirror TTA is off by default: the inputs are side-canonicalised (see knee2_train.parse_args).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from knee_common import LABELS, file_sha256, read_json

ROW_COLS = ["StudyInstanceUID", "status", "n_err", "n_views", "t_load", "t_gpu", "err_text", *LABELS]


def _find(name: str, dirs) -> Path:
    for d in dirs:
        if (Path(d) / name).exists():
            return Path(d) / name
    raise FileNotFoundError(f"{name} not found in {list(map(str, dirs))}")


def code_hashes(code_dirs) -> dict:
    """sha256 of the two preprocessing modules; code_dirs is one folder or a list (v1 knee-code + v2 lean)."""
    dirs = [code_dirs] if isinstance(code_dirs, (str, Path)) else list(code_dirs)
    return {n: file_sha256(_find(n, dirs)) for n in ("knee_pre.py", "knee2_pre.py")}


def load_models(weights_dir: str | Path, code_dirs, device, strict_hashes: bool = True,
                allow_partial: bool = False, allow_smoke: bool = False):
    """All fold{F}_config.json + fold{F}_ema.pt pairs in weights_dir. Returns (models, configs)."""
    import knee2_model
    weights_dir = Path(weights_dir)
    cfg_paths = sorted(weights_dir.glob("fold*_config.json"))
    if not cfg_paths:
        raise FileNotFoundError(f"no fold*_config.json in {weights_dir}")
    hashes = code_hashes(code_dirs)
    models, cfgs = [], []
    for cp in cfg_paths:
        cfg = read_json(cp)
        fold = cfg["folds_trained"][0]
        if not cfg.get("complete", False) and not allow_partial:
            raise RuntimeError(f"{cp.name}: training of fold {fold} is not complete ({cfg.get('epochs_done')} epochs)")
        if cfg.get("smoke") and not allow_smoke:
            raise RuntimeError(f"{cp.name}: smoke weights")
        wp = weights_dir / f"fold{fold}_ema.pt"
        if not wp.exists():
            raise FileNotFoundError(f"{wp} is missing for {cp.name}")
        if strict_hashes and cfg["hashes"] != hashes:
            raise RuntimeError(f"{cp.name}: preprocessing code differs from the weights ({cfg['hashes']} vs {hashes})")
        mk = dict(cfg["model_kwargs"])
        model = knee2_model.KneeMIL(mk.pop("backbone"), pretrained_file=None, chunk=96, **mk)
        sd = torch.load(wp, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        models.append(model.to(device).to(memory_format=torch.channels_last).eval())
        cfgs.append(cfg)
    for c in cfgs[1:]:
        for k in ("slots", "k_infer", "img", "jpeg_q", "fov_mm", "hashes"):
            if c[k] != cfgs[0][k]:
                raise RuntimeError(f"fold configs disagree on {k}: {c[k]} vs {cfgs[0][k]}")
    return models, cfgs


def make_dataset(series_csv, root, uids, cfg: dict, k: int | None = None, mirror_tta: bool = False):
    """Test data set with the slots, window count, image size and JPEG quality stored next to the weights."""
    import knee2_data
    return knee2_data.KneeDicomDatasetV2(series_csv, root, uids, cfg["slots"], k or int(cfg["k_infer"]),
                                         jpeg_q=int(cfg["jpeg_q"]), mirror_tta=mirror_tta, img=int(cfg["img"]),
                                         fov_mm=float(cfg["fov_mm"]))


@torch.no_grad()
def _predict_batch(models, b, device, rows: list, mirror_tta: bool) -> None:
    from knee2_data import MIRROR_UNDEFINED, swap_labels
    amp = device.type == "cuda"
    t0 = time.perf_counter()
    x, m, pos = b["x"].to(device, non_blocking=True), b["slot_mask"].to(device), b["pos"].to(device)
    ps = []
    for model in models:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            p = torch.sigmoid(model(x, m, pos).float()).cpu().numpy()
        if mirror_tta:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                lm = model(b["x_m"].to(device), m, b["pos_m"].to(device)).float()
            pm = swap_labels(torch.sigmoid(lm).cpu().numpy())
            pm[:, MIRROR_UNDEFINED] = p[:, MIRROR_UNDEFINED]
            p = (p + pm) / 2
        ps.append(p)
    probs = np.mean(ps, axis=0)
    t_gpu = time.perf_counter() - t0
    n = len(b["study_uid"])
    for i, uid in enumerate(b["study_uid"]):
        rows.append({"StudyInstanceUID": uid, "status": b["status"][i], "n_err": int(b["n_err"][i]),
                     "n_views": 2 if mirror_tta else 1, "t_load": float(b["t_load"][i]), "t_gpu": t_gpu / n,
                     "err_text": b["err_text"][i], **dict(zip(LABELS, probs[i].tolist()))})


def predict_loader(models, loader, deadline_ts: float, device, rows: list | None = None,
                   study_timeout_s: float = 300.0, mirror_tta: bool = False) -> pd.DataFrame:
    """Same contract as knee_infer.predict_loader (v1): rows survive, loader failure -> one-by-one retry
    with a hard per-study timeout, nothing new after the deadline. status == failed rows get priors later."""
    rows = rows if rows is not None else []
    done: set[str] = set()

    def run(iterable, tag):
        try:
            for batch in iterable:
                if time.time() > deadline_ts:
                    print("[infer2] deadline reached, the remaining studies get priors", flush=True)
                    return "deadline"
                try:
                    _predict_batch(models, batch, device, rows, mirror_tta)
                    done.update(batch["study_uid"])
                except Exception as exc:  # noqa: BLE001 - one bad batch must not kill the run
                    print(f"[infer2] {tag}: batch failed: {type(exc).__name__}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001 - worker died or timed out
            print(f"[infer2] {tag}: loader failed: {type(exc).__name__}: {exc}", flush=True)
            return "loader_failed"
        return "ok"

    state = run(loader, "main")
    if state == "loader_failed":
        from torch.utils.data import default_collate

        from knee_infer import call_with_timeout
        ds = loader.dataset
        left = [i for i, u in enumerate(ds.uids) if u not in done]
        print(f"[infer2] retrying {len(left)} studies one by one", flush=True)

        def one_by_one():
            for i in left:
                if time.time() > deadline_ts:
                    return
                try:
                    item = call_with_timeout(lambda i=i: ds[i], study_timeout_s) if study_timeout_s > 0 else ds[i]
                    yield default_collate([item])
                except Exception as exc:  # noqa: BLE001 - this study gets priors
                    print(f"[infer2] retry: study {ds.uids[i]} failed: {type(exc).__name__}: {exc}", flush=True)
        run(one_by_one(), "retry")
    return pd.DataFrame(rows, columns=ROW_COLS)


def predict_dicom(series_csv: str | Path, root: str | Path, uids: list[str], weights_dir: str | Path,
                  code_dirs, mirror_tta: bool = False, k: int | None = None, batch: int = 2,
                  workers: int = 4, device=None, time_budget_s: float = 0.0,
                  study_timeout_s: float = 300.0, allow_smoke: bool = False) -> tuple[pd.DataFrame, dict]:
    """Convenience wrapper: one row per uid (in order), priors for missing or failed studies."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, cfgs = load_models(weights_dir, code_dirs, device, allow_smoke=allow_smoke)
    c0 = cfgs[0]
    priors = np.array([c0["label_priors"][n] for n in LABELS], dtype=np.float64)
    ds = make_dataset(series_csv, root, uids, c0, k, mirror_tta)
    loader = DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False, timeout=600 if workers else 0,
                        prefetch_factor=2 if workers else None)
    t0 = time.perf_counter()
    deadline = time.time() + time_budget_s if time_budget_s else float("inf")
    preds = predict_loader(models, loader, deadline, device, study_timeout_s=study_timeout_s, mirror_tta=mirror_tta)
    good = preds[preds["status"] != "failed"].drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
    out = np.stack([good.loc[u, LABELS].to_numpy(float) if u in good.index else priors for u in uids]) \
        if uids else np.zeros((0, len(LABELS)))
    df = pd.DataFrame(out, columns=LABELS)
    df.insert(0, "StudyInstanceUID", list(uids))
    stats = {"n": len(uids), "failed": int((preds["status"] == "failed").sum()),
             "partial": int((preds["status"] == "partial").sum()),
             "fell_back_to_priors": int(sum(u not in good.index for u in uids)),
             "seconds": time.perf_counter() - t0, "n_models": len(models)}
    stats["s_per_study"] = stats["seconds"] / max(1, len(uids))
    return df, stats
