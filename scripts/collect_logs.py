"""Collect the training curves from the logs of the Kaggle training notebooks.

    python scripts/collect_logs.py LOG_FOLDER

LOG_FOLDER holds one text log per notebook version (`knee-train_v8.txt`). The raw logs are not in this
repository because they contain study identifiers; the result, reports/metrics/training_curves.csv, is.
The notebooks print the last line of every training process every half a minute to two minutes, so an epoch
usually appears many times; a few epochs of v2 were never on the last line and are missing.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("collect")
# notebook version -> model, planned epochs, folds to leave out
RUNS: dict[str, tuple[str, int, set[str]]] = {
    "knee-train_v5": ("v1", 10, {"1"}),  # stopped after two epochs by the plateau guard, repeated in version 6
    "knee-train_v6": ("v1", 10, set()),
    "knee-train_v7": ("v1", 10, set()),
    "knee-train_v8": ("v1", 16, set()),
    "knee-train_v9": ("v1", 16, set()),
    "knee-train_v10": ("v1", 16, set()),
    "knee-train-v2_v3": ("v2", 10, set()),
    "knee-train-v2_v4": ("v2", 10, set()),
    "knee-train-v2_v5": ("v2", 10, set()),
    "knee-train-nf_v1": ("v2_nfnet", 10, set()),
}
VALUE = r"([\d.]+|nan)"
EPOCH = re.compile(rf"\[epoch (\d+)/\d+\] train {VALUE} val {VALUE} valAUC {VALUE} goldAUC {VALUE} (\d+) img/s"
                   r"(?: wait [\d.]+)? mem ([\d.]+) GB epoch (\d+)s")
FOLD = re.compile(r"\bf(-?\d): |fold (-?\d) running")
COLUMNS = ["model", "epochs", "fold", "epoch", "train_loss", "val_loss", "val_auc", "gold_auc", "images_per_s",
           "gpu_memory_gb", "minutes"]


def parse_log(text: str) -> dict[tuple[str, int], list[str]]:
    """One record per (fold, epoch); the fold is the last one named before the epoch message."""
    found = {}
    for line in text.splitlines():
        for match in EPOCH.finditer(line):
            folds = [a or b for a, b in FOLD.findall(line[: match.start()])]
            if folds:
                found[folds[-1], int(match[1])] = list(match.groups()[1:])
    return found


def collect(folder: Path) -> pd.DataFrame:
    """All complete runs as one table; fold -1, the model trained on everything, is called "all"."""
    rows = []
    for name, (model, epochs, skip) in RUNS.items():
        records = parse_log((folder / f"{name}.txt").read_text())
        for (fold, epoch), (train, val, auc, gold, speed, memory, seconds) in records.items():
            if fold in skip:
                continue
            whole = fold == "-1"
            rows.append([model, epochs, "all" if whole else fold, epoch, train, "" if whole else val, auc, gold, speed,
                         memory, round(int(seconds) / 60, 1)])
    table = pd.DataFrame(rows, columns=COLUMNS).replace("nan", "")
    return table.sort_values(["model", "epochs", "fold", "epoch"], ignore_index=True)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "metrics" / "training_curves.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table = collect(args.folder)
    table.to_csv(args.out, index=False)
    log.info("%d epochs of %d training runs -> %s", len(table), table.groupby(["model", "epochs", "fold"]).ngroups, args.out)


if __name__ == "__main__":
    main()
