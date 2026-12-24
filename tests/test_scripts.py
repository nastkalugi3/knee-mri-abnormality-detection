"""The scripts around the models: Kaggle dataset folder, log parser, generated tables."""

import json

import pandas as pd
import pytest

import build_kaggle_dataset
import collect_results
import make_tables
from knee_common import LABELS, file_sha256


@pytest.fixture
def tables(tmp_path):
    uids = pd.DataFrame({"StudyInstanceUID": [f"study{i}" for i in range(4)]})
    uids.assign(**dict.fromkeys(LABELS, 0.5), is_gold=0).to_csv(tmp_path / "l.csv", index=False)
    uids.assign(fold=[0, 1, 2, 3], group=0).to_csv(tmp_path / "f.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("model", ["v1", "v2"])
def test_kaggle_folder_holds_what_the_notebooks_import_and_a_matching_manifest(tables, model):
    out = tables / "out"
    build_kaggle_dataset.build(model, tables / "l.csv", tables / "f.csv", out)
    manifest = json.loads((out / "code_manifest.json").read_text())
    assert manifest["files"] == {p.name: file_sha256(p) for p in out.iterdir() if p.name != "code_manifest.json"}
    local = {p.stem for p in build_kaggle_dataset.SRC.glob("*.py")}
    for module in out.glob("*.py"):
        lines = [line.split() for line in module.read_text().splitlines()]
        imported = {words[1] for words in lines if words and words[0] in ("import", "from")}
        missing = (imported & local) - {p.stem for p in out.glob("*.py")}
        assert missing == ({"knee_infer"} if module.name == "knee2_infer.py" else set())  # comes with the v1 folder
    if model == "v1":
        assert manifest["preproc_sha256"] == manifest["files"]["knee_pre.py"]
    else:
        assert set(manifest["hashes"]) == {"knee_pre.py", "knee2_pre.py"}


def test_kaggle_folder_is_not_built_from_tables_of_different_studies(tables):
    pd.read_csv(tables / "f.csv").iloc[:3].to_csv(tables / "f.csv", index=False)
    with pytest.raises(ValueError, match="1 without a pair"):
        build_kaggle_dataset.build("v1", tables / "l.csv", tables / "f.csv", tables / "out")


def test_results_are_read_from_both_kinds_of_notebook_output(tmp_path):
    epochs = pd.DataFrame({"epoch": [1, 2], "train_loss": [0.6, 0.5], "val_loss": [0.6, 0.55], "epoch_s": [600, 450],
                           "max_mem_gb": 5.0, "val_auc_macro": [0.7, 0.8], "gold_auc_macro": [0.7, 0.9]})
    for name in LABELS:
        epochs[f"val_auc_{name}"], epochs[f"gold_auc_{name}"] = [0.7, 0.8], [0.7, 0.9]
    for folder in ("first", "second"):
        (tmp_path / folder).mkdir()
    epochs.assign(img_s=250.4).to_csv(tmp_path / "first" / "fold0_log.csv", index=False)
    epochs.assign(img_s_wall=100.6).to_csv(tmp_path / "second" / "fold-1_log.csv", index=False)
    final = {"final_ema_kinfer": {"val_auc": {}, "gold_auc": dict.fromkeys(LABELS, 0.95)}}
    (tmp_path / "second" / "fold-1_result.json").write_text(json.dumps(final))
    curves, findings = collect_results.collect(tmp_path, {"first": ("v1", 2, [0]), "second": ("v2", 2, [-1])})
    assert curves["fold"].tolist() == ["0", "0", "all", "all"]
    assert curves["images_per_s"].tolist() == [250, 250, 101, 101] and curves["minutes"].tolist() == [10, 7.5, 10, 7.5]
    v1, v2 = findings[findings["model"] == "v1"], findings[findings["model"] == "v2"]
    assert v1["finding"].tolist() == LABELS and set(v1["val_auc"]) == {0.8} and set(v1["gold_auc"]) == {0.9}
    assert v2["val_auc"].isna().all() and set(v2["gold_auc"]) == {0.95}  # trained on everything: no held-out fold


def test_gain_of_shifted_views_is_counted_from_the_standard_view(tmp_path):
    def views(shifts, val, gold):
        return {"shifts": shifts, "val_macro": val, "gold_infold_macro": gold, "val_delta_boot": {"lo": -0.01, "hi": 0.03}}

    sets = {"baseline": views([], 0.80, 0.90), "tta_pm0.5": views([-0.5, 0.5], 0.81, 0.88)}
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "tta_fold3.json").write_text(
        json.dumps({"epochs": 10, "n_val": 100, "n_gold_infold": 12, "sets": sets}))
    table = collect_results.collect_views(tmp_path, {"run": ("v1", [3])})
    assert table.to_dict("records") == [{"model": "v1", "epochs": 10, "fold": 3, "n_val": 100, "n_gold": 12,
                                         "shifts": "-0.5 +0.5", "d_val_auc": 0.01, "low": -0.01, "high": 0.03,
                                         "d_gold_auc": -0.02}]


def test_result_files_agree_with_each_other():
    key = ["model", "epochs", "fold"]
    scores = pd.read_csv(make_tables.METRICS / "cv_results.csv", dtype={"fold": str}).set_index(key).sort_index()
    findings = pd.read_csv(make_tables.METRICS / "findings.csv", dtype={"fold": str})
    assert findings.groupby(key)["finding"].agg(lambda names: names.tolist() == LABELS).all()
    means = findings.groupby(key)[["val_auc", "gold_auc"]].mean()
    assert means.index.equals(scores.index)
    pd.testing.assert_frame_equal(means, scores[["val_auc", "gold_auc"]], atol=1.01e-4, rtol=0)
    curves = pd.read_csv(make_tables.METRICS / "training_curves.csv", dtype={"fold": str})
    assert (curves.groupby(key)["epoch"].agg(list).map(len) == scores.index.get_level_values("epochs")).all()
    experts = pd.read_csv(make_tables.METRICS / "expert_labels.csv", index_col="finding")
    assert experts.index.tolist() == LABELS and set(experts["studies"]) == {58} and experts["positive"].sum() == 240


def test_documents_show_the_numbers_of_the_result_files():
    assert make_tables.main(["--check"]) == 0


def test_numbers_are_written_the_way_each_language_writes_them():
    assert make_tables.number(-0.00004, 3, "en") == "0.000"
    assert make_tables.number(-0.0024, 3, "ru") == "−0,002"
    assert make_tables.number(0.0112, 3, "ru", sign=True) == "+0,011"
