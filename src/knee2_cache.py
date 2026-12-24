"""K01-v2 logic: build the 5-slot, 384 px, physical-scale cache (blob files + parquet index).

Layout is the v1 one (blobs_XXX.bin, index.parquet, series_meta.parquet, errors.csv, manifest.json).
Alias slots get their own index rows that point to the owner's bytes, so pixels are stored once.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

import knee2_pre
import knee_pre
from knee_common import file_sha256, write_json

BLOB_LIMIT = 2 * 1024 ** 3
_G: dict = {}


def code_hashes() -> dict:
    """sha256 of the two preprocessing modules; the cache and the weights must carry the same."""
    return {"knee_pre.py": file_sha256(Path(knee_pre.__file__)),
            "knee2_pre.py": file_sha256(Path(knee2_pre.__file__))}


def _init(series_df, root, jpeg_q):
    _G["series"] = {u: g for u, g in series_df.groupby("StudyInstanceUID")}
    _G["empty"] = series_df.iloc[:0]
    _G["root"], _G["q"] = Path(root), jpeg_q


def _work(uid: str):
    t0 = time.perf_counter()
    res = knee2_pre.preprocess_study_v2(uid, _G["series"].get(uid, _G["empty"]), _G["root"], jpeg_q=_G["q"])
    for s in res["slots"].values():
        s.pop("u8", None)
    res["uid"], res["seconds"] = uid, time.perf_counter() - t0
    return res


def build_cache_v2(uids: list[str], series_df: pd.DataFrame, root: Path, out_dir: Path, nproc: int,
                   jpeg_q: int = knee2_pre.JPEG_Q, mode: str = "full", log_every: int = 100) -> dict:
    """Preprocess the studies in `nproc` processes; write blobs, index, metadata, errors and the manifest."""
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
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    with ctx.Pool(max(1, nproc), initializer=_init, initargs=(series_df, root, jpeg_q)) as pool:
        for n, res in enumerate(pool.imap(_work, uids, chunksize=1), 1):
            uid = res["uid"]
            timings.append(res["seconds"])
            err_rows += res["errors"]
            written: dict[str, list[tuple]] = {}
            order = sorted(knee2_pre.SLOTS5, key=lambda k: res["slots"][k]["meta"].get("alias") is not None)
            for slot in order:
                s = res["slots"][slot]
                meta = s["meta"]
                if not s["jpeg"]:
                    continue
                alias = meta.get("alias")
                if alias and alias in written:
                    rows = [(uid, slot, *r[2:]) for r in written[alias]]
                else:
                    if blob_off > BLOB_LIMIT:
                        blob_id += 1
                        open_blob()
                    rows = []
                    for z, b in enumerate(s["jpeg"]):
                        blob_f.write(b)
                        rows.append((uid, slot, meta["series_uid"], z, f"blobs_{blob_id:03d}.bin", blob_off, len(b)))
                        blob_off += len(b)
                        total_bytes += len(b)
                written[slot] = rows
                index_rows += rows
                meta_rows.append({"study_uid": uid, "slot": slot, "side": res["side"],
                                  "side_source": res["side_source"], **meta})
            if n % log_every == 0 or n == len(uids):
                el = time.perf_counter() - t0
                print(f"[cache2] {n}/{len(uids)} studies, {el:.0f}s, {total_bytes / 2**30:.2f} GB, "
                      f"eta {el / n * (len(uids) - n):.0f}s", flush=True)
    blob_f.close()
    index = pd.DataFrame(index_rows, columns=["study_uid", "slot", "series_uid", "z", "blob", "offset", "length"])
    meta_df = pd.DataFrame(meta_rows)
    index.to_parquet(out_dir / "index.parquet", index=False)
    meta_df.to_parquet(out_dir / "series_meta.parquet", index=False)
    err_df = pd.DataFrame(err_rows, columns=["study", "slot", "series", "path", "transfer_syntax", "error"])
    err_df.to_csv(out_dir / "errors.csv", index=False)

    owners = meta_df[meta_df["alias"].isna()] if len(meta_df) else meta_df
    n_files_total = int(owners["n_files"].sum()) if len(owners) else 0
    n_slice_errors = int(owners["n_errors"].sum()) if len(owners) else 0
    n_unique = int(index.groupby(["blob", "offset"]).ngroups) if len(index) else 0
    manifest = {
        "kind": "knee-cache-v2",
        "hashes": code_hashes(),
        "preproc_sha256": file_sha256(Path(knee_pre.__file__)),
        "preproc2_version": knee2_pre.PREPROC2_VERSION,
        "slots": knee2_pre.SLOTS5, "img": knee2_pre.IMG, "fov_mm": knee2_pre.FOV_MM,
        "max_slices": knee2_pre.MAX_SLICES, "jpeg_q": jpeg_q, "mode": mode,
        "n_studies": len(uids), "n_slot_rows": len(meta_df),
        "n_alias_slots": int(meta_df["alias"].notna().sum()) if len(meta_df) else 0,
        "slots_filled_pct": {s: round(100 * float((meta_df["slot"] == s).sum()) / max(1, len(uids)), 2)
                             for s in knee2_pre.SLOTS5} if len(meta_df) else {},
        "phys_ok_pct": round(100 * float(owners["phys_ok"].mean()), 2) if len(owners) else None,
        "n_index_rows": len(index), "n_slices_stored": n_unique,
        "n_error_rows": len(err_df),
        "slice_error_pct": round(100 * n_slice_errors / max(1, n_files_total), 3),
        "studies_without_any_slot": int(len(set(uids) - set(index["study_uid"]))),
        "bytes": int(total_bytes), "gb": round(total_bytes / 2**30, 3),
        "kb_per_slice": round(total_bytes / 1024 / max(1, n_unique), 2),
        "seconds": round(time.perf_counter() - t0, 1),
        "sec_per_study_mean": round(float(np.mean(timings)), 3) if timings else None,
        "sec_per_study_p95": round(float(np.percentile(timings, 95)), 3) if timings else None,
        "nproc": nproc, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(manifest, out_dir / "manifest.json")
    return manifest


def canon_grid_v2(cache_dir: Path, out_png: Path, n_studies: int = 12, seed: int = 42) -> list[str]:
    """Centre slice of each of the 5 slots for random studies (orientation and scale check)."""
    import matplotlib
    matplotlib.use("Agg")
    import cv2
    import matplotlib.pyplot as plt
    cache_dir = Path(cache_dir)
    index = pd.read_parquet(cache_dir / "index.parquet")
    meta = pd.read_parquet(cache_dir / "series_meta.parquet")
    studies = sorted(index["study_uid"].unique())
    rng = np.random.default_rng(seed)
    pick = list(rng.choice(studies, size=min(n_studies, len(studies)), replace=False))
    slots = knee2_pre.SLOTS5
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
            mm = np.memmap(cache_dir / row.blob, dtype=np.uint8, mode="r")
            im = cv2.imdecode(np.asarray(mm[row.offset:row.offset + row.length]), cv2.IMREAD_GRAYSCALE)
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            m = sub[sub["slot"] == slot].iloc[0]
            ax.set_title(f"{slot} L{m['fallback_level']} {m['side']} n={m['n_stored']}", fontsize=6)
    fig.suptitle("v2 cache: 153.6 mm box, 0.4 mm/px; medial right on COR/AX, anterior left on SAG", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)
    return [str(u) for u in pick]
