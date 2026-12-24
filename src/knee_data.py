"""Datasets: cache-backed (training / validation) and raw-DICOM-backed (test inference).

Both return {"x": uint8[S,K,3,256,256], "slot_mask": float[S], "y": float[12],
"y_mask": float[12], "study_uid": str, "status": "ok" | "partial" | "failed"}.
Both use the same function build_x(), so the cache path and the DICOM path differ only in
where the 320-px uint8 stacks come from.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from knee_common import LABELS, SEED

OUT = 256
SLOTS_BASE = ["SAG_FS", "COR_FS", "AX_FS"]
cv2.setNumThreads(1)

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
    seed = SEED + worker_id
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_positions(n: int, k: int, train: bool, rng: np.random.Generator, shift: float = 0.0) -> np.ndarray:
    """K slice positions out of n. Train: random index inside each of k equal bins.
    Validation / test: centres of the bins, floor((i + 0.5 + shift) * n / k).
    `shift` (in bin widths, test-time augmentation only) moves all positions together along the slice axis;
    shift = 0.0 gives exactly the original positions. It is ignored in training."""
    i = np.arange(k)
    if train:
        lo = np.floor(i * n / k).astype(int)
        hi = np.maximum(lo + 1, np.floor((i + 1) * n / k).astype(int))
        pos = lo + (rng.random(k) * (hi - lo)).astype(int)
    else:
        pos = np.floor((i + 0.5 + shift) * n / k).astype(int)
    return np.clip(pos, 0, n - 1)


def _augment_params(rng: np.random.Generator) -> dict:
    """One set of parameters per slot, shared by all K slices and 3 channels."""
    p = {"affine": None, "bright": 0.0, "contrast": 1.0, "gamma": 1.0}
    if rng.random() < 0.8:
        p["affine"] = (rng.uniform(-10, 10), rng.uniform(0.9, 1.1),
                       rng.uniform(-0.05, 0.05) * OUT, rng.uniform(-0.05, 0.05) * OUT)
    if rng.random() < 0.5:
        p["bright"] = rng.uniform(-0.1, 0.1)
        p["contrast"] = rng.uniform(0.85, 1.15)
        p["gamma"] = rng.uniform(0.8, 1.25)
    return p


def _apply_aug(img: np.ndarray, p: dict) -> np.ndarray:
    if p["affine"] is not None:
        ang, sc, tx, ty = p["affine"]
        m = cv2.getRotationMatrix2D((OUT / 2, OUT / 2), ang, sc)
        m[:, 2] += (tx, ty)
        img = cv2.warpAffine(img, m, (OUT, OUT), flags=cv2.INTER_LINEAR, borderValue=0)
    if p["bright"] != 0.0 or p["contrast"] != 1.0 or p["gamma"] != 1.0:
        f = img.astype(np.float32) / 255.0
        f = np.clip((f - 0.5) * p["contrast"] + 0.5 + p["bright"], 0, 1) ** p["gamma"]
        img = (f * 255.0).round().astype(np.uint8)
    return img


def build_x(stacks: dict[str, np.ndarray | None], slots: list[str], k: int, train: bool,
            rng: np.random.Generator, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """stacks: slot -> uint8 [n,320,320] or None. Returns x uint8 [S,K,3,256,256] and slot_mask [S].
    `shift` is the slice-position shift of test-time augmentation (see sample_positions); never used in training."""
    x = np.zeros((len(slots), k, 3, OUT, OUT), dtype=np.uint8)
    mask = np.zeros(len(slots), dtype=np.float32)
    present = [i for i, s in enumerate(slots) if stacks.get(s) is not None and len(stacks[s]) > 0]
    drop = set()
    if train and present:
        rolls = [i for i in present if rng.random() < 0.1]
        if len(rolls) > 1:
            rolls = [int(rng.choice(rolls))]
        drop = set(rolls)
    for i in present:
        if i in drop:
            continue
        st = stacks[slots[i]]
        n = st.shape[0]
        pos = sample_positions(n, k, train, rng, shift)
        params = _augment_params(rng) if train else None
        cache: dict[int, np.ndarray] = {}

        def get(j: int) -> np.ndarray:
            j = min(max(j, 0), n - 1)
            if j not in cache:
                im = cv2.resize(st[j], (OUT, OUT), interpolation=cv2.INTER_AREA)
                cache[j] = _apply_aug(im, params) if params else im
            return cache[j]

        for t, z in enumerate(pos):
            x[i, t, 0], x[i, t, 1], x[i, t, 2] = get(z - 1), get(z), get(z + 1)
        mask[i] = 1.0
    return x, mask


def _item(x, mask, y, ymask, uid):
    status = "failed" if mask.sum() == 0 else ("ok" if mask.sum() == len(mask) else "partial")
    return {"x": torch.from_numpy(x), "slot_mask": torch.from_numpy(mask), "y": torch.from_numpy(y),
            "y_mask": torch.from_numpy(ymask), "study_uid": uid, "status": status}


def _add_tta(item: dict, stacks, slots: list[str], k: int, tta_shifts: tuple[float, ...]) -> None:
    """Adds item["x_tta"] uint8 [V,S,K,3,256,256], one view per shift (same study, shifted slice positions).
    Does nothing without shifts, so the item is then identical to the one without TTA.
    Studies without any slice still get a (zero) x_tta, otherwise default_collate would fail on mixed batches."""
    if not tta_shifts:
        return
    views = [build_x(stacks or {}, slots, k, False, np.random.default_rng(SEED), shift=float(sh))[0] for sh in tta_shifts]
    item["x_tta"] = torch.from_numpy(np.stack(views))


class _CacheStack:
    """Lazy stack of JPEG slices stored in blob files; decodes only the requested slices."""

    def __init__(self, cache_dir: Path, blobs: np.ndarray, offsets: np.ndarray, lengths: np.ndarray):
        self.cache_dir, self.blobs, self.offsets, self.lengths = cache_dir, blobs, offsets, lengths
        self.shape = (len(offsets), 320, 320)

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, j: int) -> np.ndarray:
        mm = _blob(str(self.cache_dir / self.blobs[j]))
        buf = np.asarray(mm[self.offsets[j]:self.offsets[j] + self.lengths[j]])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


class KneeCacheDataset(Dataset):
    """Reads JPEG blobs of the K01 cache. `index` and `meta` are index.parquet / series_meta.parquet."""

    def __init__(self, index: pd.DataFrame, meta: pd.DataFrame, labels: pd.DataFrame | None,
                 slots: list[str], k: int, train: bool, cache_dir: str | Path, uids: list[str] | None = None,
                 seed: int = SEED, tta_shifts: tuple[float, ...] = ()):
        self.slots, self.k, self.train, self.seed = list(slots), k, train, seed
        self.tta_shifts = tuple(tta_shifts) if not train else ()
        self.cache_dir = Path(cache_dir)
        idx = index.sort_values(["study_uid", "slot", "z"])
        self.groups: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for (u, s), g in idx.groupby(["study_uid", "slot"], sort=False):
            self.groups[(u, s)] = (g["blob"].to_numpy(), g["offset"].to_numpy(np.int64),
                                   g["length"].to_numpy(np.int64))
        have = sorted({u for u, _ in self.groups})
        have_set = set(have)
        self.uids = [u for u in (uids if uids is not None else have) if u in have_set]
        self.labels = None
        if labels is not None:
            lab = labels.set_index("StudyInstanceUID")[LABELS]
            self.labels = lab.reindex(self.uids)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.uids)

    def set_epoch(self, epoch: int) -> None:
        """Give the next epoch its own random slices, slot dropout and augmentation."""
        self.epoch = epoch

    def _stack(self, uid: str, slot: str):
        g = self.groups.get((uid, slot))
        return None if g is None else _CacheStack(self.cache_dir, *g)

    def __getitem__(self, i: int) -> dict:
        uid = self.uids[i]
        rng = np.random.default_rng([self.seed, self.epoch, i])
        stacks = {s: self._stack(uid, s) for s in self.slots}
        x, mask = build_x(stacks, self.slots, self.k, self.train, rng)
        if self.labels is not None:
            row = self.labels.iloc[i].to_numpy(np.float64)
            ymask = (~np.isnan(row)).astype(np.float32)
            y = np.nan_to_num(row).astype(np.float32)
        else:
            y, ymask = np.zeros(len(LABELS), np.float32), np.zeros(len(LABELS), np.float32)
        item = _item(x, mask, y, ymask, uid)
        _add_tta(item, stacks, self.slots, self.k, self.tta_shifts)
        return item


class KneeDicomDataset(Dataset):
    """Raw DICOM -> knee_pre.preprocess_study (with JPEG round trip) -> tensors. Used for test inference."""

    def __init__(self, test_csv: str | Path, series_csv: str | Path, root: str | Path, slots: list[str], k: int,
                 uids: list[str] | None = None, tta_shifts: tuple[float, ...] = ()):
        self.tta_shifts = tuple(tta_shifts)
        self.uids = list(uids) if uids is not None else pd.read_csv(test_csv)["StudyInstanceUID"].tolist()
        series = pd.read_csv(series_csv)
        self.series = {u: g.reset_index(drop=True) for u, g in series.groupby("StudyInstanceUID")}
        self.root, self.slots, self.k = Path(root), list(slots), k

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, i: int) -> dict:
        import time

        import knee_pre
        uid = self.uids[i]
        t0 = time.perf_counter()
        n_err, status_extra = 0, ""
        try:
            sdf = self.series.get(uid, pd.DataFrame(columns=["StudyInstanceUID", "SeriesInstanceUID", "Fluid_Sensitive",
                                                             "Fat_Suppression", "Anatomical_Plane"]))
            res = knee_pre.preprocess_study(uid, sdf, self.root, slots=self.slots, jpeg_q=knee_pre.JPEG_Q)
            n_err = len(res["errors"])
            if res["errors"]:
                status_extra = str(res["errors"][0].get("error", ""))[:200]
            stacks = {s: res["slots"][s]["u8"] for s in self.slots}
            x, mask = build_x(stacks, self.slots, self.k, False, np.random.default_rng(SEED))
            item = _item(x, mask, np.zeros(len(LABELS), np.float32), np.zeros(len(LABELS), np.float32), uid)
            _add_tta(item, stacks, self.slots, self.k, self.tta_shifts)
        except Exception as exc:  # noqa: BLE001 - level 1/2 protection: never kill the loader
            status_extra = f"{type(exc).__name__}: {exc}"[:200]
            item = _item(np.zeros((len(self.slots), self.k, 3, OUT, OUT), np.uint8),
                         np.zeros(len(self.slots), np.float32), np.zeros(len(LABELS), np.float32),
                         np.zeros(len(LABELS), np.float32), uid)
            _add_tta(item, None, self.slots, self.k, self.tta_shifts)
            n_err = 1
        item["n_err"] = n_err
        item["t_load"] = time.perf_counter() - t0
        item["err_text"] = status_extra
        return item
