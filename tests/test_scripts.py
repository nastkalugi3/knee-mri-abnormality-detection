"""The scripts around the models: Kaggle dataset folder, log parser, generated tables."""

import json

import pandas as pd
import pytest

import build_kaggle_dataset
import collect_logs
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


def test_log_parser_assigns_every_epoch_to_its_fold():
    first = "[epoch 2/10] train 0.5607 val 0.5835 valAUC 0.7219 goldAUC 0.7341 258 img/s mem 5.02 GB epoch 450s"
    second = "[epoch 1/10] train 0.4 val nan valAUC nan goldAUC 0.8 101 img/s wait 0.00 mem 7.9 GB epoch 1100s"
    log = f"[ 1080s] fold 1 running=False: {first} | [guard] stop\n[ 40.0 min] GPU0: f3: [train] | f-1: {second}"
    found = collect_logs.parse_log(log)
    assert found == {("1", 2): ["0.5607", "0.5835", "0.7219", "0.7341", "258", "5.02", "450"],
                     ("-1", 1): ["0.4", "nan", "nan", "0.8", "101", "7.9", "1100"]}


def test_documents_show_the_numbers_of_the_result_files():
    assert make_tables.main(["--check"]) == 0


def test_numbers_are_written_the_way_each_language_writes_them():
    assert make_tables.number(-0.00004, 3, "en") == "0.000"
    assert make_tables.number(-0.0024, 3, "ru") == "−0,002"
    assert make_tables.number(0.0112, 3, "ru", sign=True) == "+0,011"
