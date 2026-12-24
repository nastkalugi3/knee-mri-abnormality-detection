"""v2 datasets: 5 slots, K windows of 3 neighbouring slices per slot, relative slice positions.

Both the cache dataset (training / validation) and the DICOM dataset (test) go through the same
build_windows(), so they differ only in where the uint8 [n,384,384] stacks come from.
Item: {"x": uint8 [S,K,3,H,W], "slot_mask": float [S], "pos": float [S,K], "y": float [12],
       "y_mask": float [12], "study_uid": str, "status": ok | partial | failed}
plus "x_m"/"pos_m" (mirrored view) when mirror_tta=True.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from knee_common import LABELS, SEED

cv2.setNumThreads(1)
SLOTS5 = ["SAG_FS", "SAG_NFS", "COR_FS", "COR_NFS", "AX_FS"]
SAGITTAL = ("SAG_FS", "SAG_NFS")
# medial <-> lateral label pairs under a left-right mirror; MCL and Baker's have no mirrored label
MIRROR_SWAP = [(LABELS.index("Medial Meniscus"), LABELS.index("Lateral Meniscus")),
               (LABELS.index("Medial OA"), LABELS.index("Lateral OA"))]
MIRROR_UNDEFINED = [LABELS.index("MCL"), LABELS.index("Baker's")]

_MEMMAPS: dict[str, np.memmap] = {}


def _blob(path: str) -> np.memmap:
    mm = _MEMMAPS.get(path)
    if mm is None:
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        _MEMMAPS[path] = mm
    return mm


def worker_init_fn(worker_id: int) -> None:
    """Reset memmap handles in the worker and seed it with SEED + worker_id."""
    _MEMMAPS.clear()
    np.random.seed(SEED + worker_id)
    torch.manual_seed(SEED + worker_id)


def window_centres(n: int, k: int, train: bool, rng: np.random.Generator,
                   lo: float = 0.04, hi: float = 0.96) -> np.ndarray:
    """k centre indices of 3-slice windows spread over [lo, hi] of the stack (stratified random in training)."""
    if n <= 2:
        return np.full(k, n // 2 if n else 0, dtype=int)
    a, b = max(1.0, lo * (n - 1)), min(n - 2.0, hi * (n - 1))
    if b < a:
        a = b = (n - 1) / 2
    if train:
        edges = np.linspace(a, b, k + 1)
        c = edges[:-1] + rng.random(k) * (edges[1:] - edges[:-1])
    else:
        c = np.linspace(a, b, k)
    return np.clip(np.round(c).astype(int), 1, n - 2)


def swap_labels(v: np.ndarray) -> np.ndarray:
    """Medial <-> lateral swap along the last axis (labels or probabilities)."""
    v = v.copy()
    for i, j in MIRROR_SWAP:
        v[..., [i, j]] = v[..., [j, i]]
    return v


class _Stack:
    """Lazy slice access with optional mirror; decoded slices are shared through `memo`."""

    def __init__(self, n: int, get, mirror_axis: str | None):
        self.n, self._get, self.mirror_axis = n, get, mirror_axis

    def __len__(self):
        return self.n

    def slice(self, j: int) -> np.ndarray:
        j = min(max(j, 0), self.n - 1)
        if self.mirror_axis == "z":
            return self._get(self.n - 1 - j)
        im = self._get(j)
        return np.ascontiguousarray(im[:, ::-1]) if self.mirror_axis == "x" else im


def array_stack(arr: np.ndarray, slot: str, mirror: bool) -> _Stack:
    """Slices of a decoded [n,H,W] array; a mirror reverses the slice order (sagittal) or the columns (others)."""
    return _Stack(len(arr), lambda j: arr[j], ("z" if slot in SAGITTAL else "x") if mirror else None)


def build_windows(stacks: dict, slots: list[str], k: int, train: bool, rng: np.random.Generator,
                  slot_drop: float = 0.0, img: int = 384) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """stacks: slot -> _Stack or None. Returns x uint8 [S,K,3,img,img], mask [S], pos [S,K]."""
    present = [i for i, s in enumerate(slots) if stacks.get(s) is not None and len(stacks[s]) > 0]
    x = np.zeros((len(slots), k, 3, img, img), dtype=np.uint8)
    mask = np.zeros(len(slots), dtype=np.float32)
    pos = np.zeros((len(slots), k), dtype=np.float32)
    drop = set()
    if train and slot_drop > 0 and len(present) > 1 and rng.random() < slot_drop:
        drop = {int(rng.choice(present))}
    for i in present:
        if i in drop:
            continue
        st = stacks[slots[i]]
        n = len(st)
        c = window_centres(n, k, train, rng)
        for t, z in enumerate(c):
            x[i, t, 0], x[i, t, 1], x[i, t, 2] = st.slice(z - 1), st.slice(z), st.slice(z + 1)
        pos[i] = c / max(n - 1, 1)
        mask[i] = 1.0
    return x, mask, pos


def _status(mask: np.ndarray) -> str:
    return "failed" if mask.sum() == 0 else ("ok" if mask.sum() == len(mask) else "partial")


def _pack(x, mask, pos, y, ym, uid) -> dict:
    return {"x": torch.from_numpy(x), "slot_mask": torch.from_numpy(mask), "pos": torch.from_numpy(pos),
            "y": torch.from_numpy(y), "y_mask": torch.from_numpy(ym), "study_uid": uid, "status": _status(mask)}


class KneeCacheDatasetV2(Dataset):
    """Reads the K01-v2 cache. In training: random windows, slot dropout, optional mirror with label swap."""

    def __init__(self, index: pd.DataFrame, labels: pd.DataFrame | None, slots: list[str], k: int, train: bool,
                 cache_dir: str | Path, uids: list[str] | None = None, seed: int = SEED, slot_drop: float = 0.1,
                 mirror_p: float = 0.0, mirror_tta: bool = False, hard_labels: bool = False, img: int = 384):
        self.slots, self.k, self.train, self.seed, self.img = list(slots), k, train, seed, img
        self.slot_drop = slot_drop if train else 0.0
        self.mirror_p = mirror_p if train else 0.0
        self.mirror_tta = mirror_tta and not train
        self.cache_dir = Path(cache_dir)
        idx = index.sort_values(["study_uid", "slot", "z"])
        self.groups: dict[tuple[str, str], tuple] = {}
        for (u, s), g in idx.groupby(["study_uid", "slot"], sort=False):
            self.groups[(u, s)] = (g["blob"].to_numpy(), g["offset"].to_numpy(np.int64), g["length"].to_numpy(np.int64))
        have = sorted({u for u, _ in self.groups})
        have_set = set(have)
        self.uids = [u for u in (uids if uids is not None else have) if u in have_set]
        self.labels = None
        if labels is not None:
            lab = labels.set_index("StudyInstanceUID")[LABELS].reindex(self.uids)
            if hard_labels:
                lab = (lab >= 0.5).astype(float).where(lab.notna())
            self.labels = lab
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.uids)

    def set_epoch(self, epoch: int) -> None:
        """Give the next epoch its own random windows and slot dropout."""
        self.epoch = epoch

    def _stacks(self, uid: str, mirror: bool, memo: dict) -> dict:
        out = {}
        for s in self.slots:
            g = self.groups.get((uid, s))
            if g is None:
                out[s] = None
                continue
            blobs, offs, lens = g

            def get(j, blobs=blobs, offs=offs, lens=lens):
                key = (blobs[j], int(offs[j]))
                im = memo.get(key)
                if im is None:
                    mm = _blob(str(self.cache_dir / blobs[j]))
                    im = cv2.imdecode(np.asarray(mm[offs[j]:offs[j] + lens[j]]), cv2.IMREAD_GRAYSCALE)
                    memo[key] = im
                return im
            out[s] = _Stack(len(offs), get, ("z" if s in SAGITTAL else "x") if mirror else None)
        return out

    def __getitem__(self, i: int) -> dict:
        uid = self.uids[i]
        rng = np.random.default_rng([self.seed, self.epoch, i])
        mirror = bool(self.mirror_p > 0 and rng.random() < self.mirror_p)
        memo: dict = {}
        x, mask, pos = build_windows(self._stacks(uid, mirror, memo), self.slots, self.k, self.train, rng, self.slot_drop,
                                     img=self.img)
        if self.labels is not None:
            row = self.labels.iloc[i].to_numpy(np.float64)
            ym = (~np.isnan(row)).astype(np.float32)
            y = np.nan_to_num(row).astype(np.float32)
        else:
            y, ym = np.zeros(len(LABELS), np.float32), np.zeros(len(LABELS), np.float32)
        if mirror:
            y, ym = swap_labels(y), swap_labels(ym)
            ym[MIRROR_UNDEFINED] = 0.0
        item = _pack(x, mask, pos, y, ym, uid)
        if self.mirror_tta:
            xm, _, pm = build_windows(self._stacks(uid, True, memo), self.slots, self.k, False, rng, img=self.img)
            item["x_m"], item["pos_m"] = torch.from_numpy(xm), torch.from_numpy(pm)
        return item


class KneeDicomDatasetV2(Dataset):
    """Raw DICOM -> knee2_pre.preprocess_study_v2 (with JPEG round trip) -> windows. Never raises."""

    def __init__(self, series_csv: str | Path, root: str | Path, uids: list[str], slots: list[str], k: int,
                 jpeg_q: int, mirror_tta: bool = False, img: int | None = None, fov_mm: float | None = None):
        import knee2_pre
        self.uids, self.slots, self.k, self.jpeg_q = list(uids), list(slots), k, jpeg_q
        self.img = img or knee2_pre.IMG
        self.fov_mm = fov_mm or knee2_pre.FOV_MM
        self.mirror_tta = mirror_tta
        series = pd.read_csv(series_csv)
        self.series = {u: g.reset_index(drop=True) for u, g in series.groupby("StudyInstanceUID")}
        self.root = Path(root)

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, i: int) -> dict:
        import time

        import knee2_pre
        uid = self.uids[i]
        t0 = time.perf_counter()
        n_err, err = 0, ""
        rng = np.random.default_rng([SEED, 0, i])
        try:
            sdf = self.series.get(uid, pd.DataFrame(columns=["StudyInstanceUID", "SeriesInstanceUID", "Fluid_Sensitive",
                                                             "Fat_Suppression", "Anatomical_Plane"]))
            res = knee2_pre.preprocess_study_v2(uid, sdf, self.root, jpeg_q=self.jpeg_q, img=self.img,
                                                 fov_mm=self.fov_mm)
            n_err = len(res["errors"])
            err = str(res["errors"][0].get("error", ""))[:200] if res["errors"] else ""
            arrs = {s: res["slots"][s]["u8"] for s in self.slots}
            st = {s: (array_stack(a, s, False) if a is not None else None) for s, a in arrs.items()}
            x, mask, pos = build_windows(st, self.slots, self.k, False, rng, img=self.img)
            item = _pack(x, mask, pos, np.zeros(len(LABELS), np.float32), np.zeros(len(LABELS), np.float32), uid)
            if self.mirror_tta:
                stm = {s: (array_stack(a, s, True) if a is not None else None) for s, a in arrs.items()}
                xm, _, pm = build_windows(stm, self.slots, self.k, False, rng, img=self.img)
                item["x_m"], item["pos_m"] = torch.from_numpy(xm), torch.from_numpy(pm)
        except Exception as exc:  # noqa: BLE001 - never kill the loader
            err = f"{type(exc).__name__}: {exc}"[:200]
            n_err = 1
            x = np.zeros((len(self.slots), self.k, 3, self.img, self.img), np.uint8)
            mask = np.zeros(len(self.slots), np.float32)
            pos = np.zeros((len(self.slots), self.k), np.float32)
            item = _pack(x, mask, pos, np.zeros(len(LABELS), np.float32), np.zeros(len(LABELS), np.float32), uid)
            if self.mirror_tta:
                item["x_m"], item["pos_m"] = item["x"].clone(), item["pos"].clone()
        item["n_err"], item["err_text"], item["t_load"] = n_err, err, time.perf_counter() - t0
        return item
