"""Common helpers for the RSNA knee pipeline: paths, constants, environment checks.

This module must not import torch at import time, so that CPU notebooks and
quick tools stay light. Everything heavy is imported lazily inside functions.
"""
from __future__ import annotations

import fnmatch
import hashlib
import importlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
    "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture",
]
SLOTS_ALL = ["SAG_FS", "COR_FS", "AX_FS", "SAG_NFS"]
SEED = 42
COMP_SLUG = "rsna-knee-abnormality-detection"
KAGGLE_INPUT = Path("/kaggle/input")

# Mean of labels_report_with_gold.csv over non-gold rows (rounded to 4 digits).
# A pytest compares this dict with label_priors(); keep them in sync.
FALLBACK_PRIORS = {
    "ACL": 0.2212, "MCL": 0.1489, "Medial Meniscus": 0.4498, "Lateral Meniscus": 0.2173,
    "Medial OA": 0.3456, "Lateral OA": 0.2532, "PF OA": 0.4016, "Effusion": 0.4451,
    "Synovitis": 0.3018, "Baker's": 0.2758, "Contusion": 0.2522, "Fracture": 0.141,
}

# Folders with hundreds of thousands of DICOM files are never searched.
_PRUNE_DIRS = {"train_series", "test_series", "train_images", "test_images"}


def _scan(root: Path, marker: str, kind: str, max_depth: int) -> list[Path]:
    """Return paths below root whose name matches marker (glob); kind is file or dir."""
    found: list[Path] = []
    stack = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        try:
            entries = list(os.scandir(cur))
        except OSError:
            continue
        for e in entries:
            is_dir = e.is_dir(follow_symlinks=True)
            if fnmatch.fnmatch(e.name, marker) and ((kind == "dir") == is_dir):
                found.append(Path(e.path))
            if is_dir and e.name not in _PRUNE_DIRS and depth + 1 < max_depth:
                stack.append((Path(e.path), depth + 1))
    return sorted(found)


def find_input(marker: str, kind: str = "file", root: Path | str = KAGGLE_INPUT,
               max_depth: int = 4) -> Path:
    """Find the folder that holds `marker` under /kaggle/input.

    kind="file": returns the folder containing the matching file(s).
    kind="dir": returns the matching directory itself.
    Raises RuntimeError with the list of candidates when there are 0 or >1 folders.
    """
    root = Path(root)
    hits = _scan(root, marker, kind, max_depth)
    folders = sorted({h.parent if kind == "file" else h for h in hits})
    if len(folders) != 1:
        raise RuntimeError(
            f"find_input({marker!r}, kind={kind!r}): expected exactly 1 folder under {root}, "
            f"found {len(folders)}: {[str(f) for f in folders][:10]}"
        )
    return folders[0]


def comp_root() -> Path:
    """Folder with test.csv / test_series.csv / train_series.csv of the competition."""
    return find_input("test_series.csv")


def add_code_to_path() -> Path:
    """Put the folder with knee_pre.py (dataset knee-code) on sys.path."""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    code_dir = find_input("knee_pre.py")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    return code_dir


def install_wheels_offline(pkgs: list[str]) -> dict:
    """pip install --no-index from the knee-wheels dataset. Never raises."""
    out: dict = {"pkgs": list(pkgs)}
    try:
        wheel_dir = find_input("*.whl")
        out["wheel_dir"] = str(wheel_dir)
        cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--find-links",
               str(wheel_dir), "--disable-pip-version-check", "-q", *pkgs]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        out["returncode"] = res.returncode
        out["stdout_tail"] = res.stdout[-1500:]
        out["stderr_tail"] = res.stderr[-1500:]
    except Exception as exc:  # noqa: BLE001 - report instead of failing the notebook
        out["returncode"] = -1
        out["error"] = f"{type(exc).__name__}: {exc}"
    importlib.invalidate_caches()
    versions = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    out["versions"] = versions
    return out


def file_sha256(path: Path | str) -> str:
    """sha256 of a file as a hex string."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprint(code_dir: Path | str | None = None) -> dict:
    """sha256 of every knee_*.py in the code folder."""
    code_dir = Path(code_dir) if code_dir else Path(__file__).resolve().parent
    return {p.name: file_sha256(p) for p in sorted(code_dir.glob("knee_*.py"))}


def seed_everything(seed: int = SEED) -> None:
    """Seed Python, NumPy and, if it is already imported, torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if "torch" in sys.modules:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def env_report() -> dict:
    """Versions of key packages, CPU count, GPU info."""
    rep: dict = {
        "python": sys.version.replace("\n", " "),
        "nproc": os.cpu_count(),
        "packages": {n: _pkg_version(n) for n in [
            "torch", "timm", "opencv-python", "opencv-python-headless", "pillow", "pydicom",
            "numpy", "pandas", "pyarrow", "scikit-learn", "safetensors", "pylibjpeg",
            "pylibjpeg-libjpeg", "pylibjpeg-openjpeg", "python-gdcm", "SimpleITK"]},
    }
    try:
        from PIL import features
        rep["pil_jpg_2000"] = bool(features.check("jpg_2000"))
    except Exception as exc:  # noqa: BLE001
        rep["pil_jpg_2000"] = f"error: {exc}"
    try:
        import torch
        rep["torch_cuda_available"] = bool(torch.cuda.is_available())
        rep["torch_cuda_version"] = torch.version.cuda
        rep["torch_arch_list"] = list(torch.cuda.get_arch_list())
        rep["gpus"] = [
            {"name": torch.cuda.get_device_name(i),
             "capability": list(torch.cuda.get_device_capability(i)),
             "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2)}
            for i in range(torch.cuda.device_count())]
    except Exception as exc:  # noqa: BLE001
        rep["torch_error"] = f"{type(exc).__name__}: {exc}"
    return rep


def assert_t4_ok(min_gpus: int = 1) -> dict:
    """Fail early when the notebook did not get a T4 (sm_75) with a working torch build."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available: the notebook did not get a GPU (check kernel-metadata)")
    arch = list(torch.cuda.get_arch_list())
    if "sm_75" not in arch:
        raise RuntimeError(f"torch build has no sm_75 kernels: {arch}")
    n = torch.cuda.device_count()
    caps = [tuple(torch.cuda.get_device_capability(i)) for i in range(n)]
    if n < min_gpus or any(c != (7, 5) for c in caps):
        raise RuntimeError(f"expected >= {min_gpus} T4 (capability 7.5), got {n} GPU with capability {caps}")
    return {"n_gpu": n, "names": [torch.cuda.get_device_name(i) for i in range(n)]}


def is_rerun() -> bool:
    """True when running as the competition re-run (env var is not officially documented)."""
    return bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))


def load_labels(path: Path | str) -> pd.DataFrame:
    """Read the label table; check its columns and that every study occurs once."""
    df = pd.read_csv(path)
    need = ["StudyInstanceUID", *LABELS, "is_gold"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"labels file misses columns: {missing}")
    if df["StudyInstanceUID"].duplicated().any():
        raise ValueError("duplicated StudyInstanceUID in labels")
    return df


def load_folds(path: Path | str) -> pd.DataFrame:
    """Read the fold table; check its columns and that every study occurs once."""
    df = pd.read_csv(path)
    need = ["StudyInstanceUID", "fold", "group"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"folds file misses columns: {missing}")
    if df["StudyInstanceUID"].duplicated().any():
        raise ValueError("duplicated StudyInstanceUID in folds")
    return df


def label_priors(labels_df: pd.DataFrame) -> dict[str, float]:
    """Mean of each label over non-gold rows."""
    sub = labels_df[labels_df["is_gold"] == 0]
    return {k: round(float(sub[k].mean()), 4) for k in LABELS}


def write_json(obj, path: Path | str) -> None:
    """Write indented JSON; objects that json does not know are stored as strings."""
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def read_json(path: Path | str):
    """Read a JSON file."""
    return json.loads(Path(path).read_text())


class Timer:
    """Context manager: Timer(store, "name") adds elapsed seconds to store["name"]."""

    def __init__(self, store: dict | None = None, key: str = "t"):
        self.store = store if store is not None else {}
        self.key = key
        self.elapsed = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0
        self.store[self.key] = self.store.get(self.key, 0.0) + self.elapsed
        return False
