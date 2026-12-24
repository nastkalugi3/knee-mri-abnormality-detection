"""Put the code into the folders that Kaggle notebooks attach as offline datasets.

    python scripts/build_kaggle_dataset.py v1 --labels LABELS.csv --folds FOLDS.csv --out build/knee-code
    python scripts/build_kaggle_dataset.py v2 --labels LABELS.csv --folds FOLDS.csv --out build/knee-code-v2

A scored Kaggle notebook has no internet, so the modules travel as a dataset together with the table of
labels and the table of folds. code_manifest.json stores the sha256 of every file: the notebooks compare
it with what they received and refuse to run with an old upload. The two tables contain study identifiers,
so the result must stay a private dataset. The submission notebook of v2 needs both folders, because
knee2_infer reuses the safeguards of knee_infer.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from knee_common import file_sha256, load_folds, load_labels  # noqa: E402

log = logging.getLogger("dataset")
MODULES = {
    "v1": ["knee_cache", "knee_common", "knee_data", "knee_infer", "knee_model", "knee_pre", "knee_synth", "knee_train",
           "knee_tta_eval"],
    "v2": ["knee2_cache", "knee2_data", "knee2_infer", "knee2_model", "knee2_pre", "knee2_train", "knee2_tta_eval",
           "knee_common", "knee_pre", "knee_synth"],
}
PREPROCESSING = {"v1": ["knee_pre.py"], "v2": ["knee_pre.py", "knee2_pre.py"]}


def build(model: str, labels: Path, folds: Path, out: Path) -> dict:
    """Copy the modules and both tables into `out`, write code_manifest.json and return its content."""
    label_uids, fold_uids = set(load_labels(labels)["StudyInstanceUID"]), set(load_folds(folds)["StudyInstanceUID"])
    if label_uids != fold_uids:
        raise ValueError(f"labels and folds describe different studies ({len(label_uids ^ fold_uids)} without a pair)")
    out.mkdir(parents=True, exist_ok=False)
    for module in MODULES[model]:
        shutil.copy(SRC / f"{module}.py", out)
    shutil.copy(labels, out / "labels_report_with_gold.csv")
    shutil.copy(folds, out / "folds.csv")
    files = {path.name: file_sha256(path) for path in sorted(out.iterdir())}
    if model == "v1":
        import knee_pre

        manifest = {"preproc_sha256": files["knee_pre.py"], "preproc_version": knee_pre.PREPROC_VERSION}
    else:
        manifest = {"hashes": {name: files[name] for name in PREPROCESSING[model]}}
    manifest |= {"files": files, "staged_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / "code_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=sorted(MODULES))
    parser.add_argument("--labels", type=Path, required=True, help="StudyInstanceUID, 12 findings in 0..1, is_gold")
    parser.add_argument("--folds", type=Path, required=True, help="StudyInstanceUID, fold, group")
    parser.add_argument("--out", type=Path, required=True, help="new folder, for example build/knee-code")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest = build(args.model, args.labels, args.folds, args.out)
    log.info("%d files in %s; upload the folder as a private Kaggle dataset", len(manifest["files"]) + 1, args.out)


if __name__ == "__main__":
    main()
