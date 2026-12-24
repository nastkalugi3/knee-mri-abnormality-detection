"""K01 logic: tag audit, cache build (blob files + parquet index), canonicalisation grid.

Kept in a module (not in the notebook) so that it can be tested locally with synthetic DICOM.
The preprocessing itself lives in knee_pre.preprocess_study, shared with the submission notebook.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

import knee_pre
from knee_common import file_sha256, write_json

BLOB_LIMIT = 2 * 1024 ** 3
_G: dict = {}


# --------------------------------------------------------------------------- audit

def _audit_one(args):
    study, series, plane_csv, series_path = args
    row = {"study_uid": study, "series_uid": series, "plane_csv": plane_csv, "n_files": 0, "error": ""}
    try:
        files = sorted(os.listdir(series_path))
        row["n_files"] = len(files)
        ds = pydicom.dcmread(Path(series_path) / files[0], stop_before_pixels=True)
        ts = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
        iop = ds.get("ImageOrientationPatient", None)
        plane_geom = None
        if iop is not None and len(iop) == 6:
            n = np.cross([float(v) for v in iop[:3]], [float(v) for v in iop[3:]])
            plane_geom = knee_pre.PLANES[int(np.argmax(np.abs(n)))]
        ps = ds.get("PixelSpacing", None)
        row.update({
            "transfer_syntax": str(ts) if ts is not None else "",
            "rows": int(ds.get("Rows", 0) or 0), "cols": int(ds.get("Columns", 0) or 0),
            "ps_r": float(ps[0]) if ps is not None else np.nan, "ps_c": float(ps[1]) if ps is not None else np.nan,
            "slice_thickness": float(ds.get("SliceThickness", np.nan) or np.nan),
            "has_laterality": ds.get("Laterality", None) is not None,
            "has_image_laterality": ds.get("ImageLaterality", None) is not None,
            "laterality": str(ds.get("Laterality", ds.get("ImageLaterality", "")) or ""),
            "manufacturer": str(ds.get("Manufacturer", "") or ""),
            "model": str(ds.get("ManufacturerModelName", "") or ""),
            "field_strength": str(ds.get("MagneticFieldStrength", "") or ""),
            "has_iop": iop is not None, "has_ipp": ds.get("ImagePositionPatient", None) is not None,
            "plane_geom": plane_geom,
            "plane_match": (plane_geom == plane_csv) if plane_geom else None,
            "photometric": str(ds.get("PhotometricInterpretation", "")),
            "bits_stored": int(ds.get("BitsStored", 0) or 0),
            "n_tags": len(ds),
        })
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


def audit_tags(series_df: pd.DataFrame, root: Path, nproc: int) -> pd.DataFrame:
    """One header per series (all series of the CSV)."""
    jobs = [(r.StudyInstanceUID, r.SeriesInstanceUID, r.Anatomical_Plane,
             str(Path(root) / r.StudyInstanceUID / r.SeriesInstanceUID)) for r in series_df.itertuples()]
    with mp.Pool(max(1, nproc)) as pool:
        rows = pool.map(_audit_one, jobs, chunksize=64)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- cache

def _init(series_df, root, jpeg_q):
    _G["series"] = {u: g for u, g in series_df.groupby("StudyInstanceUID")}
    _G["empty"] = series_df.iloc[:0]
    _G["root"], _G["q"] = Path(root), jpeg_q


def _work(uid: str):
    t0 = time.perf_counter()
    res = knee_pre.preprocess_study(uid, _G["series"].get(uid, _G["empty"]), _G["root"],
                                    slots=knee_pre.SLOTS_ALL, jpeg_q=_G["q"])
    for s in res["slots"].values():
        s.pop("u8", None)      # the parent only needs the JPEG bytes
    res["uid"], res["seconds"] = uid, time.perf_counter() - t0
    return res


def build_cache(uids: list[str], series_df: pd.DataFrame, root: Path, out_dir: Path, nproc: int,
                jpeg_q: int = knee_pre.JPEG_Q, mode: str = "full", log_every: int = 50) -> dict:
    """Preprocess studies in a process pool and write blobs + parquet + errors. Returns the manifest dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows, meta_rows, err_rows, timings = [], [], [], []
    blob_id, blob_f, blob_off, total_bytes = 0, None, 0, 0

    def open_blob():
        nonlocal blob_f, blob_off
        if blob_f:
            blob_f.close()
        blob_f = open(out_dir / f"blobs_{blob_id:03d}.bin", "wb")
        blob_off = 0

    open_blob()
    t0 = time.perf_counter()
    with mp.Pool(max(1, nproc), initializer=_init, initargs=(series_df, root, jpeg_q)) as pool:
        for n, res in enumerate(pool.imap(_work, uids, chunksize=1), 1):
            uid = res["uid"]
            timings.append(res["seconds"])
            for e in res["errors"]:
                err_rows.append(e)
            for slot, s in res["slots"].items():
                meta = s["meta"]
                if not s["jpeg"]:
                    continue
                if blob_off > BLOB_LIMIT:
                    blob_id += 1
                    open_blob()
                for z, b in enumerate(s["jpeg"]):
                    blob_f.write(b)
                    index_rows.append((uid, slot, meta["series_uid"], z, f"blobs_{blob_id:03d}.bin", blob_off, len(b)))
                    blob_off += len(b)
                    total_bytes += len(b)
                meta_rows.append({"study_uid": uid, "slot": slot, "side": res["side"],
                                  "side_source": res["side_source"], **meta})
            if n % log_every == 0 or n == len(uids):
                el = time.perf_counter() - t0
                print(f"[cache] {n}/{len(uids)} studies, {el:.0f}s, {total_bytes / 2**30:.2f} GB, "
                      f"eta {el / n * (len(uids) - n):.0f}s", flush=True)
    blob_f.close()
    index = pd.DataFrame(index_rows, columns=["study_uid", "slot", "series_uid", "z", "blob", "offset", "length"])
    meta_df = pd.DataFrame(meta_rows)
    index.to_parquet(out_dir / "index.parquet", index=False)
    meta_df.to_parquet(out_dir / "series_meta.parquet", index=False)
    err_df = pd.DataFrame(err_rows, columns=["study", "slot", "series", "path", "transfer_syntax", "error"])
    err_df.to_csv(out_dir / "errors.csv", index=False)

    n_series_wanted = sum(1 for _ in meta_df.itertuples())
    n_files_total = int(meta_df["n_files"].sum()) if len(meta_df) else 0
    n_slice_errors = int(meta_df["n_errors"].sum()) if len(meta_df) else 0
    slots_empty = int(sum(1 for _ in uids) * len(knee_pre.SLOTS_ALL) - n_series_wanted)
    manifest = {
        "preproc_sha256": file_sha256(Path(knee_pre.__file__)),
        "preproc_version": knee_pre.PREPROC_VERSION,
        "jpeg_q": jpeg_q, "img": knee_pre.IMG, "mode": mode,
        "n_studies": len(uids), "n_series_stored": n_series_wanted, "n_slices_stored": len(index),
        "slots_empty_or_failed": slots_empty,
        "n_error_rows": len(err_df),
        "series_with_errors_pct": round(100 * float((meta_df["n_errors"] > 0).mean()), 3) if len(meta_df) else None,
        "slice_error_pct": round(100 * n_slice_errors / max(1, n_files_total), 3),
        "studies_without_any_slot": int(len(set(uids) - set(index["study_uid"]))),
        "bytes": int(total_bytes), "gb": round(total_bytes / 2**30, 3),
        "seconds": round(time.perf_counter() - t0, 1),
        "sec_per_study_mean": round(float(np.mean(timings)), 3) if timings else None,
        "sec_per_study_p95": round(float(np.percentile(timings, 95)), 3) if timings else None,
        "nproc": nproc, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(manifest, out_dir / "manifest.json")
    return manifest


def decode_slice(cache_dir: Path, row) -> np.ndarray:
    """Decode one JPEG slice; `row` is a row of index.parquet (blob, offset, length)."""
    import cv2
    mm = np.memmap(Path(cache_dir) / row.blob, dtype=np.uint8, mode="r")
    return cv2.imdecode(np.asarray(mm[row.offset:row.offset + row.length]), cv2.IMREAD_GRAYSCALE)


def canon_grid(cache_dir: Path, out_png: Path, n_studies: int = 16, seed: int = 42) -> list[str]:
    """Centre slice of each stored slot for random studies, titled with the knee side. Returns the study list."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cache_dir = Path(cache_dir)
    index = pd.read_parquet(cache_dir / "index.parquet")
    meta = pd.read_parquet(cache_dir / "series_meta.parquet")
    studies = sorted(index["study_uid"].unique())
    rng = np.random.default_rng(seed)
    pick = list(rng.choice(studies, size=min(n_studies, len(studies)), replace=False))
    slots = knee_pre.SLOTS_ALL
    fig, axes = plt.subplots(len(pick), len(slots), figsize=(2.2 * len(slots), 2.2 * len(pick)))
    axes = np.atleast_2d(axes)
    for i, uid in enumerate(pick):
        sub = meta[meta["study_uid"] == uid]
        for j, slot in enumerate(slots):
            ax = axes[i, j]
            ax.axis("off")
            idx = index[(index["study_uid"] == uid) & (index["slot"] == slot)].sort_values("z")
            if idx.empty:
                ax.set_title(f"{slot}: empty", fontsize=6)
                continue
            row = idx.iloc[len(idx) // 2]
            ax.imshow(decode_slice(cache_dir, row), cmap="gray", vmin=0, vmax=255)
            m = sub[sub["slot"] == slot].iloc[0]
            ax.set_title(f"{slot} side={m['side']}({m['side_source']}) n={m['n_stored']}", fontsize=6)
    fig.suptitle("Canonical grid: centre slice per slot, medial side must be on the right "
                 "(coronal/axial) and anterior on the left (sagittal)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)
    return [str(u) for u in pick]


def smoke_uids(labels: pd.DataFrame, n_random: int = 42, seed: int = 42) -> list[str]:
    """All gold studies plus n_random random non-gold ones (random_state = 42)."""
    gold = labels.loc[labels["is_gold"] == 1, "StudyInstanceUID"].tolist()
    rest = labels.loc[labels["is_gold"] == 0, "StudyInstanceUID"].sample(n_random, random_state=seed).tolist()
    return sorted(gold + rest)
