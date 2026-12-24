"""Run the whole pipeline on synthetic DICOM files: no competition data, no GPU, about two minutes.

The competition images may not be shared, so this script draws its own "knees": an ellipsoid with a
striped patch for every finding the study is labelled with. Each finding has its own place and its own
direction and width of the stripes, and the stripes of medial and lateral findings mirror each other.
Left and right knees are mixed, and the series are written with random slice order, flipped image axes
and four DICOM compressions, so the network can tell medial from lateral only if the orientation code
works.

    python scripts/demo_synthetic.py --model v2
    python scripts/demo_synthetic.py --model v1

Steps: DICOM -> JPEG cache -> training of one fold -> prediction from raw DICOM -> submission.csv.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pydicom.uid import generate_uid  # noqa: E402

import knee_synth  # noqa: E402
from knee_common import LABELS, read_json, seed_everything  # noqa: E402

log = logging.getLogger("demo")
TINY_BACKBONE = "test_resnet.r160_in1k"  # 0.5 M parameters, random weights: nothing to download

# finding -> centre of the patch and stripe direction, both as (medial, posterior, up), and stripe width in mm
FINDINGS = {
    "ACL": ((0, 5, 0), (0, 0, 1), 12),
    "MCL": ((48, 0, 0), (1, 0, 0), 12),
    "Medial Meniscus": ((28, 14, -8), (1, 1, 1), 12),
    "Lateral Meniscus": ((-28, 14, -8), (-1, 1, 1), 12),
    "Medial OA": ((28, -12, 14), (1, 1, 1), 24),
    "Lateral OA": ((-28, -12, 14), (-1, 1, 1), 24),
    "PF OA": ((0, -44, 18), (0, 1, 0), 12),
    "Effusion": ((0, -30, 50), (0, 0, 1), 24),
    "Synovitis": ((0, 32, 44), (0, 1, 0), 24),
    "Baker's": ((16, 48, -14), (1, -1, 1), 12),
    "Contusion": ((-26, 0, -46), (1, -1, 1), 24),
    "Fracture": ((26, 0, -46), (1, 0, 0), 24),
}
PATCH_MM = 22.0
# name -> (plane, fluid-sensitive flag, column direction, row direction), patient axes are LPS
SERIES = {
    "SAG_FS": ("Sagittal", 1, (0, 1, 0), (0, 0, -1)),
    "SAG_NFS": ("Sagittal", 0, (0, 1, 0), (0, 0, -1)),
    "COR_FS": ("Coronal", 1, (1, 0, 0), (0, 0, -1)),
    "COR_NFS": ("Coronal", 0, (1, 0, 0), (0, 0, -1)),
    "AX_FS": ("Axial", 1, (1, 0, 0), (0, 1, 0)),
}


def draw(points: np.ndarray, findings: np.ndarray, fluid: int, rng: np.random.Generator) -> np.ndarray:
    """Image values at `points` [..., 3] given in (medial, posterior, up) mm from the knee centre."""
    radius = np.sqrt(((points / np.array([62.0, 62.0, 90.0])) ** 2).sum(-1))
    value = 300.0 * (radius < 1) + 25.0 * rng.standard_normal(points.shape[:-1])
    for has_it, (centre, direction, width) in zip(findings, FINDINGS.values(), strict=True):
        if has_it:
            patch = np.exp(-((points - np.array(centre)) ** 2).sum(-1) / (2 * PATCH_MM**2))
            unit = np.array(direction) / np.linalg.norm(direction)
            stripes = 0.5 + 0.5 * np.cos(2 * np.pi * (points @ unit) / width)
            value += (900.0 if fluid else 450.0) * patch * stripes
    return np.clip(value, 0, 4000).astype(np.uint16)


def write_series(folder: Path, spec: tuple, side: str, findings: np.ndarray, rng: np.random.Generator,
                 syntax: str, n: int, px: int, uids: tuple[str, str]) -> None:
    """Write one series with a random slice order and randomly flipped image axes."""
    _, fluid, col_dir, row_dir = spec
    col = np.array(col_dir, dtype=float) * rng.choice([-1, 1])
    row = np.array(row_dir, dtype=float) * rng.choice([-1, 1])
    normal = np.cross(col, row)
    spacing, step = 153.6 / px, 110.0 / n
    centre = np.array([-85.0 if side == "R" else 85.0, 0.0, 0.0])  # the scanner's zero is between the legs
    to_medial = 1.0 if side == "R" else -1.0
    grid = (np.arange(px) - (px - 1) / 2) * spacing
    order = rng.permutation(n)
    for z in range(n):
        offset = normal * (z - (n - 1) / 2) * step
        rel = offset + grid[None, :, None] * col + grid[:, None, None] * row  # [rows, cols, 3] in LPS
        points = np.stack([rel[..., 0] * to_medial, rel[..., 1], rel[..., 2]], axis=-1)
        corner = centre + offset + grid[0] * col + grid[0] * row
        knee_synth.write_slice(folder / f"{order[z]:03d}.dcm", draw(points, findings, fluid, rng), corner,
                               [*col, *row], instance=int(order[z]) + 1, ps=(spacing, spacing), thickness=step,
                               syntax=syntax, laterality=side if rng.random() < 0.5 else None,
                               series_uid=uids[1], study_uid=uids[0])


def make_dataset(root: Path, n_train: int, n_test: int, seed: int = 42, n_slices: int = 10, px: int = 96,
                 n_gold: int = 6) -> dict[str, Path]:
    """Write a folder with the layout of the competition plus a labels and a folds table."""
    rng = np.random.default_rng(seed)
    code = root / "code"
    code.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list] = {"train": [], "test": []}
    labels = []
    for part, count in (("train", n_train), ("test", n_test)):
        for _ in range(count):
            study, side = generate_uid(), str(rng.choice(["R", "L"]))
            findings = (rng.random(len(LABELS)) < 0.4).astype(int)
            labels.append((part, study, findings))
            for spec in SERIES.values():
                if spec[1] == 0 and rng.random() < 0.3:
                    continue  # some studies have no series without fat saturation
                series = generate_uid()
                write_series(root / f"{part}_series" / study / series, spec, side, findings, rng,
                             str(rng.choice(knee_synth.SYNTAXES)), n_slices, px, (study, series))
                tables[part].append((study, series, spec[1], spec[1], spec[0]))
    columns = ["StudyInstanceUID", "SeriesInstanceUID", "Fluid_Sensitive", "Fat_Suppression", "Anatomical_Plane"]
    for part, rows in tables.items():
        pd.DataFrame(rows, columns=columns).to_csv(root / f"{part}_series.csv", index=False)
    frame = pd.DataFrame([(u, *f) for p, u, f in labels if p == "train"], columns=["StudyInstanceUID", *LABELS])
    frame["is_gold"] = (np.arange(len(frame)) < n_gold).astype(int)
    frame.to_csv(code / "labels_report_with_gold.csv", index=False)
    folds = pd.DataFrame({"StudyInstanceUID": frame["StudyInstanceUID"], "fold": np.arange(len(frame)) % 4,
                          "group": np.arange(len(frame))})
    folds.to_csv(code / "folds.csv", index=False)
    truth = pd.DataFrame([(u, *f) for p, u, f in labels if p == "test"], columns=["StudyInstanceUID", *LABELS])
    truth.to_csv(root / "test_truth.csv", index=False)
    truth[["StudyInstanceUID"]].to_csv(root / "test.csv", index=False)
    truth[["StudyInstanceUID"]].assign(**{c: 0.5 for c in LABELS}).to_csv(root / "sample_submission.csv", index=False)
    for module in (ROOT / "src").glob("*.py"):  # the training scripts read code, labels and folds from one folder
        shutil.copy(module, code / module.name)
    return {"root": root, "code": code, "cache": root / "cache", "out": root / "out"}


def train_and_predict(paths: dict[str, Path], model: str, epochs: int, workers: int = 2,
                      backbone: str = TINY_BACKBONE) -> tuple[pd.DataFrame, dict]:
    """Cache -> training of fold 0 -> prediction of the test studies from raw DICOM -> checked submission."""
    import torch

    import knee_infer

    root, code, cache, out = paths["root"], paths["code"], paths["cache"], paths["out"]
    series = pd.read_csv(root / "train_series.csv")
    studies = sorted(series["StudyInstanceUID"].unique())
    test_uids = pd.read_csv(root / "test.csv")["StudyInstanceUID"].tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    common = ["--fold", "0", "--epochs", str(epochs), "--backbone", backbone, "--cache_dir", str(cache),
              "--code_dir", str(code), "--out_dir", str(out), "--comp_dir", str(root), "--workers", str(workers),
              "--parity_n", "4", "--batch", "8", "--accum", "1", "--lr_backbone", "2e-3", "--lr_head", "2e-3"]
    if model == "v1":
        import knee_cache
        import knee_data
        import knee_train

        knee_cache.build_cache(studies, series, root / "train_series", cache, nproc=max(1, workers))
        result = knee_train.main([*common, "--k_train", "3", "--k_infer", "5"])
        cfg = read_json(out / "fold0_config.json")
        data = knee_data.KneeDicomDataset(root / "test.csv", root / "test_series.csv", root / "test_series",
                                          cfg["slots"], cfg["k_infer"])
        loader = torch.utils.data.DataLoader(data, batch_size=2, num_workers=workers)
        preds = knee_infer.predict_loader(knee_infer.load_models(out, cfg, device), loader, time.time() + 600,
                                          device=device)
        priors = cfg["label_priors"]
    else:
        import knee2_cache
        import knee2_infer
        import knee2_train

        knee2_cache.build_cache_v2(studies, series, root / "train_series", cache, nproc=max(1, workers))
        result = knee2_train.main([*common, "--k_train", "3", "--k_val", "3", "--k_infer", "5", "--res", "64",
                                   "--dim", "64", "--drop", "0", "--drop_path", "0", "--eval_every", "5"])
        preds, _ = knee2_infer.predict_dicom(root / "test_series.csv", root / "test_series", test_uids, out, code,
                                             workers=workers, device=device)
        preds["status"], priors = "ok", None  # predict_dicom has already filled the gaps with label frequencies
    submission = knee_infer.make_submission(test_uids, preds, priors)
    knee_infer.validate_submission(submission, test_uids, root / "sample_submission.csv")
    knee_infer.write_submission(submission, out / "submission.csv")
    return submission, result


def auc_per_finding(submission: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    """ROC-AUC of every finding on the synthetic test studies."""
    from knee_train import auc_by_label

    truth = truth.set_index("StudyInstanceUID").loc[submission["StudyInstanceUID"]]
    return auc_by_label(truth[LABELS].to_numpy(), submission[LABELS].to_numpy(), LABELS)


def main(argv: list[str] | None = None) -> float:
    """Command line entry point. Returns the macro ROC-AUC on the synthetic test studies."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["v1", "v2"], default="v2")
    parser.add_argument("--train", type=int, default=64, help="number of training studies")
    parser.add_argument("--test", type=int, default=24, help="number of test studies")
    parser.add_argument("--epochs", type=int, default=0, help="default: 20 for v2, 8 for v1 (larger images)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--keep", default="", help="folder to keep the files in (default: a temporary folder)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)  # the JPEG 2000 encoder logs every slice at INFO
    seed_everything(42)
    epochs = args.epochs or {"v1": 8, "v2": 20}[args.model]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(args.keep or tmp)
        paths = make_dataset(root, args.train, args.test)
        log.info("wrote %d training and %d test studies as DICOM", args.train, args.test)
        submission, result = train_and_predict(paths, args.model, epochs, args.workers)
        auc = auc_per_finding(submission, pd.read_csv(root / "test_truth.csv"))
    macro = float(np.nanmean(list(auc.values())))
    parity = result.get("parity", {})
    log.info("cache and raw DICOM give identical inputs: %s", parity.get("x_identical_all"))
    for name, value in auc.items():
        log.info("  %-17s AUC %.2f", name, value)
    log.info("macro ROC-AUC on synthetic test studies: %.3f (0.5 = guessing)", macro)
    return macro


if __name__ == "__main__":
    main()
