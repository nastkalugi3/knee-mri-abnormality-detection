"""v2 preprocessing: 5 series slots, physical pixel size, 384 px, JPEG round trip.

Reading, slice sorting and orientation are reused unchanged from knee_pre (v1):
load_series -> study_side -> canonicalize. What is new here:
  * 5 slots: SAG_FS, SAG_NFS, COR_FS, COR_NFS, AX_FS. A missing fat-sat / non-fat-sat
    series is substituted by the other type of the same plane (the slot becomes an alias
    of the other slot, so the cache stores the pixels once).
  * fixed physical scale: centre crop of FOV_MM x FOV_MM mm, resampled to IMG x IMG
    (0.4 mm per pixel), zero padding when the image is smaller than the box.
  * intensity window from series percentiles 0.5 / 99.5 of the pixels inside the image
    (padding excluded).
The same preprocess_study_v2() feeds the cache (K01-v2) and test inference, including
the JPEG round trip, so training and inference see identical pixels.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import knee_pre

PREPROC2_VERSION = "pre2-v1"
IMG = 384
FOV_MM = 153.6               # 0.4 mm per pixel at 384 px
MAX_SLICES = 32
JPEG_Q = 90
SLOTS5 = ["SAG_FS", "SAG_NFS", "COR_FS", "COR_NFS", "AX_FS"]
# slot -> (plane, preferred fluid flag, substitute fluid flag or None)
SLOT_SPEC = {
    "SAG_FS": ("Sagittal", 1, 0),
    "SAG_NFS": ("Sagittal", 0, 1),
    "COR_FS": ("Coronal", 1, 0),
    "COR_NFS": ("Coronal", 0, 1),
    "AX_FS": ("Axial", 1, 0),
}


# --------------------------------------------------------------------------- selection

def select_series_v2(series_df: pd.DataFrame, study_uid: str, series_dir: Path) -> dict[str, dict]:
    """Pick one series per slot. Returns {slot: {"uid", "level", "alias"}}.

    level 0: preferred fluid type; level 1: substituted by the other type of the same plane;
    level 2: empty. "alias" is the slot that already holds the same series (pixels shared).
    Inside one (plane, fluid) group the choice rule of v1 is used (12..80 files, the largest,
    then the smallest uid). The two slots of one plane get different series when the plane
    has two series of the same type and none of the other type.
    """
    rows = series_df[series_df["StudyInstanceUID"] == study_uid]
    counts: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for uid, plane, fluid in zip(rows["SeriesInstanceUID"], rows["Anatomical_Plane"], rows["Fluid_Sensitive"]):
        n = knee_pre._count_files(Path(series_dir) / study_uid / uid)
        if n > 0:
            counts.setdefault((plane, int(fluid)), []).append((uid, n))
    out: dict[str, dict] = {}
    owner: dict[str, str] = {}
    # preferred type first for every slot, then substitutes; this keeps level-0 picks stable
    for slot in SLOTS5:
        plane, pref, _ = SLOT_SPEC[slot]
        cands = counts.get((plane, pref), [])
        if cands:
            uid = knee_pre._pick(cands)
            out[slot] = {"uid": uid, "level": 0, "alias": owner.get(uid)}
            owner.setdefault(uid, slot)
    for slot in SLOTS5:
        if slot in out:
            continue
        plane, _, sub = SLOT_SPEC[slot]
        cands = counts.get((plane, sub), []) if sub is not None else []
        if not cands:
            out[slot] = {"uid": None, "level": 2, "alias": None}
            continue
        free = [c for c in cands if c[0] not in owner]
        uid = knee_pre._pick(free) if free else knee_pre._pick(cands)
        out[slot] = {"uid": uid, "level": 1, "alias": owner.get(uid)}
        owner.setdefault(uid, slot)
    return {s: out[s] for s in SLOTS5}


# --------------------------------------------------------------------------- pixels

def physical_box(h: int, w: int, ps_r: float, ps_c: float, img: int | None = None, fov_mm: float | None = None):
    """Geometry of the centre crop and its placement. Returns dict or None when spacing is unusable."""
    img, fov_mm = img or IMG, fov_mm or FOV_MM
    if not (np.isfinite(ps_r) and np.isfinite(ps_c)) or ps_r <= 0 or ps_c <= 0:
        return None
    mm_px = fov_mm / img
    ch = min(h, int(round(fov_mm / ps_r)))
    cw = min(w, int(round(fov_mm / ps_c)))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    nh = max(1, min(img, int(round(ch * ps_r / mm_px))))
    nw = max(1, min(img, int(round(cw * ps_c / mm_px))))
    oy, ox = (img - nh) // 2, (img - nw) // 2
    return {"y0": y0, "x0": x0, "ch": ch, "cw": cw, "nh": nh, "nw": nw, "oy": oy, "ox": ox}


def to_uint8_phys(vol: np.ndarray, ps_r: float, ps_c: float, img: int | None = None,
                  fov_mm: float | None = None) -> tuple[np.ndarray, dict]:
    """[N,H,W] float -> [N,img,img] uint8 at fov_mm/img mm per pixel.

    Falls back to v1-style pad-to-square + resize when the pixel spacing is missing (phys_ok=False).
    """
    img, fov_mm = img or IMG, fov_mm or FOV_MM
    n, h, w = vol.shape
    box = physical_box(h, w, ps_r, ps_c, img, fov_mm)
    out = np.zeros((n, img, img), dtype=np.float32)
    content = np.zeros((img, img), dtype=bool)
    if box is None:
        s = max(h, w)
        top, left = (s - h) // 2, (s - w) // 2
        interp = cv2.INTER_AREA if s > img else cv2.INTER_LINEAR
        for i in range(n):
            sq = np.zeros((s, s), dtype=np.float32)
            sq[top:top + h, left:left + w] = vol[i]
            out[i] = cv2.resize(sq, (img, img), interpolation=interp)
        content[:] = True
        info = {"phys_ok": False, "mm_px": float("nan")}
    else:
        b = box
        interp = cv2.INTER_AREA if (b["nh"] < b["ch"] or b["nw"] < b["cw"]) else cv2.INTER_LINEAR
        for i in range(n):
            crop = np.ascontiguousarray(vol[i, b["y0"]:b["y0"] + b["ch"], b["x0"]:b["x0"] + b["cw"]])
            out[i, b["oy"]:b["oy"] + b["nh"], b["ox"]:b["ox"] + b["nw"]] = cv2.resize(
                crop, (b["nw"], b["nh"]), interpolation=interp)
        content[b["oy"]:b["oy"] + b["nh"], b["ox"]:b["ox"] + b["nw"]] = True
        info = {"phys_ok": True, "mm_px": fov_mm / img, **{f"box_{k}": int(v) for k, v in b.items()}}
    vals = out[:, content]
    lo = float(np.percentile(vals, 0.5))
    hi = float(np.percentile(vals, 99.5))
    u8 = (np.clip((out - lo) / (hi - lo + 1e-6), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    u8[:, ~content] = 0
    info.update(lo=lo, hi=hi, content_frac=float(content.mean()))
    return u8, info


# --------------------------------------------------------------------------- study level

def preprocess_study_v2(study_uid: str, series_df: pd.DataFrame, root: Path,
                        jpeg_q: int | None = JPEG_Q, img: int | None = None, fov_mm: float | None = None,
                        max_slices: int | None = None) -> dict:
    """Full v2 preprocessing of one study. Never raises because of a single series.

    Returns {"slots": {slot: {"u8", "jpeg", "meta"}}, "side", "side_source", "errors"}.
    Alias slots point to the same arrays / JPEG bytes as their owner (meta["alias"] is set).
    """
    img, fov_mm, max_slices = img or IMG, fov_mm or FOV_MM, max_slices or MAX_SLICES
    errors: list[dict] = []
    empty_meta = {"series_uid": None, "fallback_level": 2, "alias": None}
    out_slots = {s: {"u8": None, "jpeg": None, "meta": dict(empty_meta)} for s in SLOTS5}
    try:
        sel = select_series_v2(series_df, study_uid, root)
    except Exception as exc:  # noqa: BLE001
        errors.append({"study": study_uid, "slot": "*", "error": f"select: {type(exc).__name__}: {exc}"[:300]})
        return {"slots": out_slots, "side": "R", "side_source": "unknown", "errors": errors}

    plane_csv = {}
    if len(series_df):
        sub = series_df[series_df["StudyInstanceUID"] == study_uid]
        plane_csv = dict(zip(sub["SeriesInstanceUID"], sub["Anatomical_Plane"]))

    loaded: dict[str, tuple[np.ndarray, dict]] = {}
    for slot in SLOTS5:
        s = sel[slot]
        out_slots[slot]["meta"] = {"series_uid": s["uid"], "fallback_level": s["level"], "alias": s["alias"]}
        if s["uid"] is None or s["alias"] is not None:
            continue
        try:
            vol, meta = knee_pre.load_series(Path(root) / study_uid / s["uid"])
            loaded[slot] = (vol, meta)
            for e in meta["errors"]:
                errors.append({"study": study_uid, "slot": slot, "series": s["uid"], **e})
        except Exception as exc:  # noqa: BLE001
            errors.append({"study": study_uid, "slot": slot, "series": s["uid"], "path": "", "transfer_syntax": "",
                           "error": f"load_series: {exc}"[:300]})

    try:
        side, side_src = knee_pre.study_side([m for _, m in loaded.values()])
    except Exception as exc:  # noqa: BLE001
        side, side_src = "R", "unknown"
        errors.append({"study": study_uid, "slot": "*", "error": f"side: {exc}"[:300]})

    for slot, (vol, meta) in loaded.items():
        uid = sel[slot]["uid"]
        try:
            vol, meta = knee_pre.canonicalize(vol, meta, side)
            u8, info = to_uint8_phys(vol, float(meta.get("ps_r", np.nan)), float(meta.get("ps_c", np.nan)),
                                     img=img, fov_mm=fov_mm)
            u8 = knee_pre.subsample(u8, max_slices)
            blobs = None
            if jpeg_q is not None:
                u8, blobs = knee_pre.jpeg_roundtrip(u8, jpeg_q)
            sm = knee_pre.scalar_meta(meta)
            pc = plane_csv.get(uid)
            sm.update(series_uid=uid, fallback_level=sel[slot]["level"], alias=None, plane_csv=pc,
                      n_stored=int(u8.shape[0]), **info,
                      plane_mismatch=bool(meta.get("plane_geom") and pc and meta["plane_geom"] != pc))
            out_slots[slot] = {"u8": u8, "jpeg": blobs, "meta": sm}
        except Exception as exc:  # noqa: BLE001
            errors.append({"study": study_uid, "slot": slot, "series": uid, "path": "", "transfer_syntax": "",
                           "error": f"process: {type(exc).__name__}: {exc}"[:300]})

    # alias slots share the owner's pixels
    for slot in SLOTS5:
        owner = sel[slot]["alias"]
        if owner is None:
            continue
        src = out_slots[owner]
        if src["u8"] is not None:
            m = dict(src["meta"])
            m.update(fallback_level=sel[slot]["level"], alias=owner)
            out_slots[slot] = {"u8": src["u8"], "jpeg": src["jpeg"], "meta": m}
    return {"slots": out_slots, "side": side, "side_source": side_src, "errors": errors}
