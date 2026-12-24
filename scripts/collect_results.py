"""Collect the results of the Kaggle notebooks into three tables.

    python scripts/collect_results.py OUTPUT_FOLDER

OUTPUT_FOLDER holds the outputs of the notebooks, one folder per version: knee-train_v8/fold0_log.csv.
Only averages over many studies are read: fold*_log.csv (every epoch), for v2 also fold*_result.json (the final
evaluation with 16 windows per series; the epochs are scored with 8), and tta_fold*.json (averaging of shifted
views). Predictions for single studies stay on Kaggle.

Writes training_curves.csv, findings.csv and shift_tta.csv into reports/metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "metrics"
sys.path.insert(0, str(ROOT / "src"))

from knee_common import LABELS  # noqa: E402

log = logging.getLogger("collect")
# notebook version -> model, epochs, folds; fold -1 is the model trained on all studies
RUNS: dict[str, tuple[str, int, list[int]]] = {
    "knee-train_v5": ("v1", 10, [0]),  # fold 1 was stopped by the plateau guard and repeated in version 6
    "knee-train_v6": ("v1", 10, [1, 2]),
    "knee-train_v7": ("v1", 10, [3, 4]),
    "knee-train_v8": ("v1", 16, [0, 1]),
    "knee-train_v9": ("v1", 16, [2, 3]),
    "knee-train_v10": ("v1", 16, [4]),
    "knee-train-v2_v3": ("v2", 10, [0, 1]),
    "knee-train-v2_v4": ("v2", 10, [2, 3]),
    "knee-train-v2_v5": ("v2", 10, [4, -1]),
    "knee-train-nf_v1": ("v2_nfnet", 10, [0, 1]),
}
VIEWS: dict[str, tuple[str, list[int]]] = {"knee-tta-eval_v2": ("v1", [1, 2]), "knee-tta-eval_v3": ("v1", [0, 1])}
COLUMNS = {"epoch": "epoch", "train_loss": "train_loss", "val_loss": "val_loss", "val_auc_macro": "val_auc",
           "gold_auc_macro": "gold_auc", "img_s": "images_per_s", "img_s_wall": "images_per_s",
           "max_mem_gb": "gpu_memory_gb", "epoch_s": "minutes"}
DIGITS = {"train_loss": 4, "val_loss": 4, "val_auc": 4, "gold_auc": 4, "images_per_s": 0, "gpu_memory_gb": 2, "minutes": 1}


def read_run(folder: Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training curve and final ROC-AUC per finding of one fold."""
    epochs = pd.read_csv(folder / f"fold{fold}_log.csv")
    curve = epochs[[c for c in COLUMNS if c in epochs]].rename(columns=COLUMNS)
    curve["minutes"] /= 60
    result = folder / f"fold{fold}_result.json"
    if result.exists():
        final = json.loads(result.read_text())["final_ema_kinfer"]
        val, gold = final["val_auc"], final["gold_auc"]
    else:  # v1 scores every epoch with all windows, so its last epoch is the final evaluation
        last = epochs.iloc[-1]
        val, gold = ({name: last[f"{part}_auc_{name}"] for name in LABELS} for part in ("val", "gold"))
    findings = pd.DataFrame({"finding": LABELS, "val_auc": [val.get(name, float("nan")) for name in LABELS],
                             "gold_auc": [gold[name] for name in LABELS]})
    return curve.round(DIGITS), findings.round(4)


def collect(folder: Path, runs: dict[str, tuple[str, int, list[int]]] = RUNS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curves and findings of all runs; the model trained on all studies has the fold "all"."""
    parts: tuple[list, list] = ([], [])
    for name, (model, epochs, folds) in runs.items():
        for fold in folds:
            for table, kind in zip(read_run(folder / name, fold), parts, strict=True):
                table.insert(0, "fold", "all" if fold < 0 else str(fold))
                table.insert(0, "epochs", epochs)
                table.insert(0, "model", model)
                kind.append(table)
    curves, findings = (pd.concat(kind, ignore_index=True) for kind in parts)
    return curves, findings


def collect_views(folder: Path, runs: dict[str, tuple[str, list[int]]] = VIEWS) -> pd.DataFrame:
    """Change of ROC-AUC when views with shifted slice positions are averaged with the standard one.

    low and high are the 95 % interval of the paired bootstrap over the studies of the fold.
    """
    rows = []
    for name, (model, folds) in runs.items():
        for fold in folds:
            result = json.loads((folder / name / f"tta_fold{fold}.json").read_text())
            base = result["sets"]["baseline"]
            for views in result["sets"].values():
                if views["shifts"]:
                    spread = views["val_delta_boot"]
                    rows.append({"model": model, "epochs": result["epochs"], "fold": fold, "n_val": result["n_val"],
                                 "n_gold": result["n_gold_infold"], "shifts": " ".join(f"{s:+}" for s in views["shifts"]),
                                 "d_val_auc": views["val_macro"] - base["val_macro"], "low": spread["lo"],
                                 "high": spread["hi"],
                                 "d_gold_auc": views["gold_infold_macro"] - base["gold_infold_macro"]})
    return pd.DataFrame(rows).round(6)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=METRICS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    curves, findings = collect(args.folder)
    curves["images_per_s"] = curves["images_per_s"].astype(int)
    curves.to_csv(args.out / "training_curves.csv", index=False)
    findings.to_csv(args.out / "findings.csv", index=False)
    collect_views(args.folder).to_csv(args.out / "shift_tta.csv", index=False)
    log.info("%d epochs and %d scores per finding from %d notebooks -> %s", len(curves), len(findings), len(RUNS), args.out)


if __name__ == "__main__":
    main()
