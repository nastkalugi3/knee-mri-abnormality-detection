"""Single preprocessing module for the RSNA knee pipeline (cache build and test inference).

The same preprocess_study() is used by K01 (cache) and K03 (submission), including the
JPEG round trip, so the model sees identical pixels in training and in inference.
Design: 04_baseline_design.md, section 2. Bump PREPROC_VERSION when the logic changes.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

PREPROC_VERSION = "pre-v1"
IMG = 320
MAX_SLICES = 32
JPEG_Q = 92
SLOTS_ALL = ["SAG_FS", "COR_FS", "AX_FS", "SAG_NFS"]

# Candidates per slot: fallback level 0, 1 -> (plane, fluid_sensitive). Level 2 = empty slot.
SLOT_CANDIDATES = {
    "SAG_FS": [("Sagittal", 1), ("Sagittal", 0)],
    "COR_FS": [("Coronal", 1), ("Coronal", 0)],
    "AX_FS": [("Axial", 1), ("Axial", 0)],
    "SAG_NFS": [("Sagittal", 0), ("Coronal", 0)],
}
PLANES = ["Sagittal", "Coronal", "Axial"]
DEDUP_MM = 0.01
SIDE_THRESHOLD_MM = 20.0


# --------------------------------------------------------------------------- selection

def _count_files(series_path: Path) -> int:
    try:
        return len(os.listdir(series_path))
    except OSError:
        return 0


def _pick(cands: list[tuple[str, int]]) -> str:
    """cands: (series_uid, n_files). Prefer 12..80 files, then the largest, then smallest uid."""
    in_range = [c for c in cands if 12 <= c[1] <= 80]
    if in_range:
        in_range.sort(key=lambda c: (-c[1], c[0]))
        return in_range[0][0]

    def dist(n: int) -> int:
        return 12 - n if n < 12 else n - 80

    ordered = sorted(cands, key=lambda c: (dist(c[1]), -c[1], c[0]))
    return ordered[0][0]


def select_series(series_df: pd.DataFrame, study_uid: str,
                  series_dir: Path) -> dict[str, tuple[str | None, int]]:
    """Choose one series per slot. Returns {slot: (series_uid | None, fallback_level)}.

    Plane and fluid type come from the CSV (the test set has nothing else).
    A series is used in one slot only. Level 2 means the slot stays empty.
    """
    rows = series_df[series_df["StudyInstanceUID"] == study_uid]
    used: set[str] = set()
    result: dict[str, tuple[str | None, int]] = {}
    for slot in SLOTS_ALL:
        chosen: tuple[str | None, int] = (None, 2)
        for level, (plane, fluid) in enumerate(SLOT_CANDIDATES[slot]):
            sub = rows[(rows["Anatomical_Plane"] == plane) & (rows["Fluid_Sensitive"] == fluid)]
            cands = []
            for uid in sub["SeriesInstanceUID"]:
                if uid in used:
                    continue
                n = _count_files(Path(series_dir) / study_uid / uid)
                if n > 0:
                    cands.append((uid, n))
            if cands:
                chosen = (_pick(cands), level)
                used.add(chosen[0])
                break
        result[slot] = chosen
    return result


# --------------------------------------------------------------------------- reading

def _tag_str(ds, name: str):
    v = ds.get(name, None)
    return None if v is None else str(v)


def _read_header(path: Path):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    ts = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
    ipp = ds.get("ImagePositionPatient", None)
    iop = ds.get("ImageOrientationPatient", None)
    ps = ds.get("PixelSpacing", None)
    lat = None
    for tag in ("Laterality", "ImageLaterality"):
        v = _tag_str(ds, tag)
        if v and v.strip().upper() in ("R", "L"):
            lat = v.strip().upper()
            break
    return {
        "path": path,
        "ts": str(ts) if ts is not None else "",
        "inst": int(ds.get("InstanceNumber", 0) or 0),
        "ipp": np.array([float(v) for v in ipp], dtype=np.float64) if ipp is not None and len(ipp) == 3 else None,
        "iop": np.array([float(v) for v in iop], dtype=np.float64) if iop is not None and len(iop) == 6 else None,
        "rows": int(ds.get("Rows", 0) or 0),
        "cols": int(ds.get("Columns", 0) or 0),
        "ps": (float(ps[0]), float(ps[1])) if ps is not None and len(ps) == 2 else (np.nan, np.nan),
        "thick": float(ds.get("SliceThickness", np.nan) or np.nan),
        "lat": lat,
        "manufacturer": _tag_str(ds, "Manufacturer"),
        "model": _tag_str(ds, "ManufacturerModelName"),
        "field": _tag_str(ds, "MagneticFieldStrength"),
    }


def _gray(arr: np.ndarray) -> np.ndarray:
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1) if arr.shape[-1] in (3, 4) else arr[0]
    return arr


def _decode_pixels(path: Path) -> tuple[np.ndarray, str]:
    """Decode one file with the chain of decoders (04, section 2.2). Returns (float32 image, decoder)."""
    errors = []
    ds = pydicom.dcmread(path)
    arr, used = None, ""
    try:
        arr, used = ds.pixel_array, "default"
    except Exception as exc:  # noqa: BLE001
        errors.append(f"default: {type(exc).__name__}: {exc}")
    if arr is None:
        from pydicom.pixels import pixel_array as pa_func
        for plugin in ("gdcm", "pylibjpeg", "pillow"):
            try:
                arr, used = pa_func(path, decoding_plugin=plugin), plugin
                break
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{plugin}: {type(exc).__name__}: {exc}")
    if arr is None:
        try:
            import SimpleITK as sitk
            arr, used = sitk.GetArrayFromImage(sitk.ReadImage(str(path))), "sitk"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"sitk: {type(exc).__name__}: {exc}")
    if arr is None:
        raise RuntimeError(" | ".join(errors)[:600])
    arr = _gray(np.asarray(arr)).astype(np.float32)
    if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        bits = int(ds.get("BitsStored", 0) or 0)
        arr = (float(2 ** bits - 1) - arr) if bits else (arr.max() + arr.min() - arr)
    slope = float(ds.get("RescaleSlope", 1.0) or 1.0)
    inter = float(ds.get("RescaleIntercept", 0.0) or 0.0)
    if slope != 1.0 or inter != 0.0:
        arr = arr * slope + inter
    return arr, used


def _plane_from_normal(n: np.ndarray) -> int:
    return int(np.argmax(np.abs(n)))


def load_series(series_dir: Path) -> tuple[np.ndarray, dict]:
    """Read one series. Returns (float32 [N,H,W], meta).

    Slices are sorted along the slice normal, positions closer than 0.01 mm are merged
    (lower InstanceNumber wins), slices with a non-modal size are dropped. Unreadable
    slices are skipped and listed in meta["errors"]. Raises only if nothing is readable.
    """
    series_dir = Path(series_dir)
    files = sorted(p for p in series_dir.iterdir() if p.is_file())
    errors: list[dict] = []
    heads = []
    for p in files:
        try:
            heads.append(_read_header(p))
        except Exception as exc:  # noqa: BLE001
            errors.append({"path": str(p), "transfer_syntax": "", "error": f"header: {type(exc).__name__}: {exc}"[:300]})
    if not heads:
        raise RuntimeError(f"no readable DICOM files in {series_dir}")

    # modal size
    sizes = pd.Series([(h["rows"], h["cols"]) for h in heads]).value_counts()
    modal = sizes.index[0]
    heads = [h for h in heads if (h["rows"], h["cols"]) == modal]

    # geometry
    iop = next((h["iop"] for h in heads if h["iop"] is not None), None)
    geom_ok = iop is not None and all(h["ipp"] is not None for h in heads)
    n_vec = None
    if geom_ok:
        r, c = iop[:3], iop[3:]
        n_vec = np.cross(r, c)
        norm = np.linalg.norm(n_vec)
        if np.linalg.norm(r) < 0.9 or np.linalg.norm(c) < 0.9 or norm < 0.5:
            geom_ok = False
        else:
            n_vec = n_vec / norm
    if geom_ok:
        pos = np.array([float(np.dot(h["ipp"], n_vec)) for h in heads])
        order = sorted(range(len(heads)), key=lambda i: (pos[i], heads[i]["inst"], str(heads[i]["path"])))
        kept, last = [], None
        for i in order:
            if last is None or pos[i] - last >= DEDUP_MM:
                kept.append(i)
                last = pos[i]
        heads = [heads[i] for i in kept]
    else:
        heads.sort(key=lambda h: (h["inst"], str(h["path"])))
    n_dedup_headers = len(heads)

    imgs, ok_heads, decoders = [], [], set()
    for h in heads:
        try:
            arr, dec = _decode_pixels(h["path"])
            if arr.shape != modal:
                raise RuntimeError(f"decoded shape {arr.shape} != header size {modal}")
            imgs.append(arr)
            ok_heads.append(h)
            decoders.add(dec)
        except Exception as exc:  # noqa: BLE001
            errors.append({"path": str(h["path"]), "transfer_syntax": h["ts"], "error": f"pixels: {exc}"[:300]})
    if not imgs:
        raise RuntimeError(f"no decodable slices in {series_dir}: {errors[:2]}")
    vol = np.stack(imgs).astype(np.float32)
    h0 = ok_heads[0]
    ipp = np.stack([h["ipp"] for h in ok_heads]) if geom_ok else None
    x_center = np.nan
    if geom_ok:
        ps_r, ps_c = h0["ps"]
        r, c = iop[:3], iop[3:]
        x_center = float(ipp[:, 0].mean() + r[0] * modal[1] * ps_c / 2 + c[0] * modal[0] * ps_r / 2)
    lat_votes = [h["lat"] for h in ok_heads if h["lat"]]
    meta = {
        "n_files": len(files),
        "n_dedup": n_dedup_headers,
        "n_read": len(imgs),
        "rows": int(modal[0]), "cols": int(modal[1]),
        "ps_r": h0["ps"][0], "ps_c": h0["ps"][1],
        "slice_thickness": h0["thick"],
        "transfer_syntax": h0["ts"],
        "decoders": sorted(decoders),
        "laterality": max(set(lat_votes), key=lat_votes.count) if lat_votes else None,
        "manufacturer": h0["manufacturer"], "model": h0["model"], "field_strength": h0["field"],
        "geom_ok": bool(geom_ok),
        "plane_geom": PLANES[_plane_from_normal(n_vec)] if geom_ok else None,
        "x_center": x_center,
        "n_errors": len(errors),
        "errors": errors,
        "iop": iop.tolist() if iop is not None else None,
        "ipp": ipp,
        "transposed": False, "flip_lr": False, "flip_ud": False, "reversed": False,
    }
    return vol, meta


# --------------------------------------------------------------------------- orientation

def study_side(metas: list[dict]) -> tuple[str, str]:
    """Knee side of the study: (R | L, tag | geom | unknown). Unknown is treated as R."""
    tags = [m.get("laterality") for m in metas if m.get("laterality")]
    if tags:
        r, l = tags.count("R"), tags.count("L")
        if r != l:
            return ("R" if r > l else "L"), "tag"
    votes = []
    for m in metas:
        xc = m.get("x_center")
        if m.get("geom_ok") and xc is not None and np.isfinite(xc):
            if xc < -SIDE_THRESHOLD_MM:
                votes.append("R")
            elif xc > SIDE_THRESHOLD_MM:
                votes.append("L")
    if votes and votes.count("R") != votes.count("L"):
        return ("R" if votes.count("R") > votes.count("L") else "L"), "geom"
    return "R", "unknown"


def _target_axes(plane: int, side: str):
    m = np.array([1.0, 0, 0]) if side == "R" else np.array([-1.0, 0, 0])
    y = np.array([0, 1.0, 0])
    z = np.array([0, 0, 1.0])
    if plane == 0:      # sagittal: columns posterior, rows down, slices lateral -> medial
        return y, -z, m
    if plane == 1:      # coronal: columns medial, rows down, slices anterior -> posterior
        return m, -z, y
    return m, y, -z     # axial: columns medial, rows posterior, slices top -> bottom


def canonicalize(vol: np.ndarray, meta: dict, side: str) -> tuple[np.ndarray, dict]:
    """Bring a series to the canonical layout of 04, section 2.3. No-op when geometry is missing."""
    meta = dict(meta)
    meta.update(transposed=False, flip_lr=False, flip_ud=False, reversed=False)
    if not meta.get("geom_ok") or meta.get("ipp") is None or meta.get("iop") is None:
        return vol, meta
    iop = np.asarray(meta["iop"], dtype=np.float64)
    r, c = iop[:3].copy(), iop[3:].copy()
    plane = _plane_from_normal(np.cross(r, c))
    h, v, d = _target_axes(plane, side)
    ipp = np.asarray(meta["ipp"])
    if abs(np.dot(r, h)) < abs(np.dot(c, h)):
        vol = np.ascontiguousarray(vol.transpose(0, 2, 1))
        r, c = c, r
        meta["transposed"] = True
        meta["rows"], meta["cols"] = meta["cols"], meta["rows"]
        meta["ps_r"], meta["ps_c"] = meta["ps_c"], meta["ps_r"]
    if np.dot(r, h) < 0:
        vol = vol[:, :, ::-1]
        meta["flip_lr"] = True
    if np.dot(c, v) < 0:
        vol = vol[:, ::-1, :]
        meta["flip_ud"] = True
    key = ipp @ d
    order = np.argsort(key, kind="stable")
    meta["reversed"] = bool(len(key) > 1 and key[0] > key[-1])
    vol = np.ascontiguousarray(vol[order])
    meta["ipp"] = ipp[order]
    meta["plane_canon"] = PLANES[plane]
    return vol, meta


# --------------------------------------------------------------------------- pixels

def to_uint8_320(vol: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Pad to square, resize to 320x320, clip by series percentiles 0.5 / 99.5, scale to uint8."""
    n, h, w = vol.shape
    s = max(h, w)
    out = np.zeros((n, IMG, IMG), dtype=np.float32)
    interp = cv2.INTER_AREA if s > IMG else cv2.INTER_LINEAR
    top, left = (s - h) // 2, (s - w) // 2
    for i in range(n):
        sq = np.zeros((s, s), dtype=np.float32)
        sq[top:top + h, left:left + w] = vol[i]
        out[i] = cv2.resize(sq, (IMG, IMG), interpolation=interp)
    lo = float(np.percentile(out, 0.5))
    hi = float(np.percentile(out, 99.5))
    u8 = (np.clip((out - lo) / (hi - lo + 1e-6), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return u8, lo, hi


def subsample(u8: np.ndarray, max_n: int = MAX_SLICES) -> np.ndarray:
    n = u8.shape[0]
    if n <= max_n:
        return u8
    idx = np.round(np.linspace(0, n - 1, max_n)).astype(int)
    return u8[idx]


def jpeg_roundtrip(u8: np.ndarray, q: int = JPEG_Q) -> tuple[np.ndarray, list[bytes]]:
    """Encode each slice as JPEG and decode it back. Returns (decoded uint8, jpeg bytes)."""
    blobs, dec = [], []
    for sl in u8:
        ok, buf = cv2.imencode(".jpg", sl, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        if not ok:
            raise RuntimeError("cv2.imencode failed")
        b = buf.tobytes()
        blobs.append(b)
        dec.append(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE))
    return np.stack(dec), blobs


# --------------------------------------------------------------------------- study level

_SCALAR_KEYS = (
    "n_files", "n_dedup", "n_read", "rows", "cols", "ps_r", "ps_c", "slice_thickness",
    "transfer_syntax", "laterality", "manufacturer", "model", "field_strength", "geom_ok",
    "plane_geom", "x_center", "n_errors", "transposed", "flip_lr", "flip_ud", "reversed",
)


def scalar_meta(meta: dict) -> dict:
    return {k: meta.get(k) for k in _SCALAR_KEYS}


def preprocess_study(study_uid: str, series_df: pd.DataFrame, root: Path,
                     slots=SLOTS_ALL, jpeg_q: int | None = JPEG_Q) -> dict:
    """Full preprocessing of a study. Never raises because of a single series.

    Returns {"slots": {slot: {"u8", "jpeg", "meta"}}, "side", "side_source", "errors"}.
    "u8" is the JPEG-decoded stack when jpeg_q is set (exactly what the cache holds).
    """
    errors: list[dict] = []
    out_slots = {s: {"u8": None, "jpeg": None, "meta": {"series_uid": None, "fallback_level": 2}} for s in slots}
    try:
        selection = select_series(series_df, study_uid, root)
    except Exception as exc:  # noqa: BLE001
        errors.append({"study": study_uid, "slot": "*", "error": f"select: {type(exc).__name__}: {exc}"[:300]})
        return {"slots": out_slots, "side": "R", "side_source": "unknown", "errors": errors}

    plane_csv = {}
    if len(series_df):
        sub = series_df[series_df["StudyInstanceUID"] == study_uid]
        plane_csv = dict(zip(sub["SeriesInstanceUID"], sub["Anatomical_Plane"]))

    loaded: dict[str, tuple[np.ndarray, dict]] = {}
    for slot in slots:
        uid, level = selection[slot]
        out_slots[slot]["meta"] = {"series_uid": uid, "fallback_level": level}
        if uid is None:
            continue
        try:
            vol, meta = load_series(Path(root) / study_uid / uid)
            loaded[slot] = (vol, meta)
            for e in meta["errors"]:
                errors.append({"study": study_uid, "slot": slot, "series": uid, **e})
        except Exception as exc:  # noqa: BLE001
            errors.append({"study": study_uid, "slot": slot, "series": uid, "path": "", "transfer_syntax": "",
                           "error": f"load_series: {exc}"[:300]})

    try:
        side, side_src = study_side([m for _, m in loaded.values()])
    except Exception as exc:  # noqa: BLE001
        side, side_src = "R", "unknown"
        errors.append({"study": study_uid, "slot": "*", "error": f"side: {exc}"[:300]})

    for slot, (vol, meta) in loaded.items():
        uid = selection[slot][0]
        try:
            vol, meta = canonicalize(vol, meta, side)
            u8, lo, hi = to_uint8_320(vol)
            u8 = subsample(u8)
            blobs = None
            if jpeg_q is not None:
                u8, blobs = jpeg_roundtrip(u8, jpeg_q)
            sm = scalar_meta(meta)
            plane_csv_val = plane_csv.get(uid)
            sm.update(series_uid=uid, fallback_level=selection[slot][1], plane_csv=plane_csv_val, lo=lo, hi=hi,
                      n_stored=int(u8.shape[0]), plane_mismatch=bool(
                          meta.get("plane_geom") and plane_csv_val and meta["plane_geom"] != plane_csv_val))
            out_slots[slot] = {"u8": u8, "jpeg": blobs, "meta": sm}
        except Exception as exc:  # noqa: BLE001
            errors.append({"study": study_uid, "slot": slot, "series": uid, "path": "", "transfer_syntax": "",
                           "error": f"process: {type(exc).__name__}: {exc}"[:300]})
    return {"slots": out_slots, "side": side, "side_source": side_src, "errors": errors}
