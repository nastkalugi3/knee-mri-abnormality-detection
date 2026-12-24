"""The whole path on synthetic studies: cache, one epoch of training, prediction from raw DICOM."""

import json

import pandas as pd
import pytest

import demo_synthetic
import knee2_cache
import knee2_train
import knee_cache
import knee_data
import knee_train


def run_folder(dataset, tmp_path, name):
    """Same studies and labels, but an own cache and an own output folder."""
    return {**dataset, "cache": tmp_path / f"cache_{name}", "out": tmp_path / f"out_{name}"}


@pytest.mark.parametrize("model", ["v1", "v2"])
def test_training_and_test_time_see_identical_pixels(dataset, tmp_path, capsys, model):
    paths = run_folder(dataset, tmp_path, model)
    submission, result = demo_synthetic.train_and_predict(paths, model, epochs=1, workers=0)
    assert result["parity"]["x_identical_all"] and result["parity"]["max_abs_dp_fp32"] < 1e-6
    assert len(submission) == 3 and (paths["out"] / "submission.csv").exists()
    # 12 studies, 3 of them labelled by "experts": 9 are left for training and validation
    assert "fold 0: train 7, val 2, gold 3" in capsys.readouterr().out
    scored = pd.read_csv(paths["out"] / "fold0_oof.csv")["StudyInstanceUID"]
    folds = pd.read_csv(paths["code"] / "folds.csv").set_index("StudyInstanceUID")["fold"]
    gold = pd.read_csv(paths["code"] / "labels_report_with_gold.csv").set_index("StudyInstanceUID")["is_gold"]
    assert all(folds[u] == 0 or gold[u] == 1 for u in scored), "a training study among the out-of-fold predictions"


@pytest.mark.parametrize("train", [knee_train.main, knee2_train.main], ids=["v1", "v2"])
def test_training_refuses_a_cache_built_by_other_preprocessing_code(dataset, train_series, tmp_path, train):
    studies = sorted(train_series["StudyInstanceUID"].unique())[:2]
    build = knee_cache.build_cache if train is knee_train.main else knee2_cache.build_cache_v2
    build(studies, train_series, dataset["root"] / "train_series", tmp_path / "cache", nproc=1)
    manifest = json.loads((tmp_path / "cache" / "manifest.json").read_text())
    manifest["preproc_sha256"] = "0" * 64
    if "hashes" in manifest:
        manifest["hashes"]["knee_pre.py"] = "0" * 64
    (tmp_path / "cache" / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="different"):
        train(["--fold", "0", "--cache_dir", str(tmp_path / "cache"), "--code_dir", str(dataset["code"]),
               "--out_dir", str(tmp_path / "out"), "--backbone", demo_synthetic.TINY_BACKBONE])


def test_an_interrupted_run_continues_from_the_last_epoch(dataset, train_series, tmp_path):
    studies = sorted(train_series["StudyInstanceUID"].unique())
    knee2_cache.build_cache_v2(studies, train_series, dataset["root"] / "train_series", tmp_path / "cache", nproc=2)
    base = ["--fold", "0", "--epochs", "2", "--cache_dir", str(tmp_path / "cache"), "--code_dir", str(dataset["code"]),
            "--out_dir", str(tmp_path / "out"), "--backbone", demo_synthetic.TINY_BACKBONE, "--res", "64", "--dim", "32",
            "--k_train", "2", "--k_val", "2", "--k_infer", "2", "--workers", "0"]
    stopped = knee2_train.main([*base, "--stop_after_epoch", "1"])
    assert stopped["stopped_after_epoch"] == 1
    config = json.loads((tmp_path / "out" / "fold0_config.json").read_text())
    assert not config["complete"], "weights of an unfinished run must not pass for finished ones"
    knee2_train.main([*base, "--resume", str(tmp_path / "out" / "fold0_ckpt.pt")])
    log = pd.read_csv(tmp_path / "out" / "fold0_log.csv")
    assert list(log["epoch"]) == [1, 2]
    assert json.loads((tmp_path / "out" / "fold0_config.json").read_text())["complete"]


def test_shifted_views_change_the_slices_and_the_plain_view_stays_the_same(dataset, train_series, tmp_path):
    studies = sorted(train_series["StudyInstanceUID"].unique())[:1]
    knee_cache.build_cache(studies, train_series, dataset["root"] / "train_series", tmp_path, nproc=1)
    index, meta = pd.read_parquet(tmp_path / "index.parquet"), pd.read_parquet(tmp_path / "series_meta.parquet")
    args = (index, meta, None, knee_data.SLOTS_BASE, 3, False)
    plain = knee_data.KneeCacheDataset(*args, cache_dir=tmp_path)[0]
    views = knee_data.KneeCacheDataset(*args, cache_dir=tmp_path, tta_shifts=(-0.5, 0.5))[0]
    assert (plain["x"] == views["x"]).all()
    assert (views["x_tta"][0] != views["x"]).any() and (views["x_tta"][1] != views["x_tta"][0]).any()
