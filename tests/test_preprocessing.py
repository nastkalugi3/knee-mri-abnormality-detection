"""Reading, ordering, orientation and scaling of DICOM series."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import demo_synthetic
import knee2_pre
import knee_pre
import knee_synth

SRC = Path(knee_pre.__file__).parent
# The trained weights and the image cache store these hashes and refuse to work with other code.
FROZEN = {
    "knee_pre.py": "88931a6b741b76ff3a2023ca0bc7c6549b57d624cc26eaa480a253fc7e1087a3",
    "knee2_pre.py": "da77e0e9e64ab73155e74866aad32cf6f980d80bde733eada681f9f582997175",
}


@pytest.mark.parametrize("name", FROZEN)
def test_preprocessing_is_byte_identical_to_the_code_behind_the_weights(name):
    assert hashlib.sha256((SRC / name).read_bytes()).hexdigest() == FROZEN[name]


@pytest.mark.parametrize("syntax", knee_synth.SYNTAXES)
def test_every_dicom_compression_is_read_without_loss(tmp_path, syntax):
    made = knee_synth.make_series(tmp_path, n=5, syntax=syntax, seed=1)
    volume, meta = knee_pre.load_series(tmp_path)
    assert meta["n_errors"] == 0
    # slices are sorted along the slice normal, the files were written in that order
    np.testing.assert_array_equal(volume, np.stack(made["arrays"]).astype(np.float32))


def test_a_repeated_slice_position_is_kept_once(tmp_path):
    knee_synth.make_series(tmp_path, n=5, duplicate_first=True)
    volume, meta = knee_pre.load_series(tmp_path)
    assert len(volume) == 5 and meta["n_files"] == 6


def test_a_broken_file_is_reported_and_the_rest_is_read(tmp_path):
    made = knee_synth.make_series(tmp_path, n=5)
    made["files"][2].write_bytes(b"not a dicom file")
    volume, meta = knee_pre.load_series(tmp_path)
    assert len(volume) == 4 and meta["n_errors"] == 1


def phantom(folder: Path, side: str, spec: str, finding: str, seed: int):
    """One series of a knee with a single finding; the image axes and slice order are random."""
    findings = np.array([name == finding for name in demo_synthetic.FINDINGS], dtype=int)
    demo_synthetic.write_series(folder, demo_synthetic.SERIES[spec], side, findings, np.random.default_rng(seed),
                                "explicit", n=11, px=96, uids=("1.2.3", f"1.2.3.{seed}"))
    volume, meta = knee_pre.load_series(folder)
    return knee_pre.canonicalize(volume, meta, knee_pre.study_side([meta])[0])


@pytest.mark.parametrize("spec", ["COR_FS", "AX_FS"])
@pytest.mark.parametrize("side", ["R", "L"])
@pytest.mark.parametrize("seed", range(4))
def test_medial_side_is_on_the_right_for_both_knees(tmp_path, spec, side, seed):
    medial, _ = phantom(tmp_path / "m", side, spec, "MCL", seed)
    column = np.unravel_index(medial.argmax(), medial.shape)[2]
    assert column > medial.shape[2] * 0.6


@pytest.mark.parametrize("side", ["R", "L"])
@pytest.mark.parametrize("seed", range(4))
def test_sagittal_slices_run_from_lateral_to_medial(tmp_path, side, seed):
    medial, _ = phantom(tmp_path / "m", side, "SAG_FS", "Fracture", seed)
    lateral, _ = phantom(tmp_path / "l", side, "SAG_FS", "Contusion", seed)
    assert medial.max(axis=(1, 2)).argmax() > 5 > lateral.max(axis=(1, 2)).argmax()
    behind, _ = phantom(tmp_path / "b", side, "SAG_FS", "Baker's", seed)
    assert np.unravel_index(behind.argmax(), behind.shape)[2] > behind.shape[2] * 0.6  # posterior on the right


def test_the_side_comes_from_the_tag_and_then_from_the_position():
    far_left = {"geom_ok": True, "x_center": 85.0, "laterality": None}
    assert knee_pre.study_side([far_left]) == ("L", "geom")
    assert knee_pre.study_side([{**far_left, "laterality": "R"}]) == ("R", "tag")
    assert knee_pre.study_side([{**far_left, "x_center": 5.0}]) == ("R", "unknown")


@pytest.mark.parametrize("spacing", [0.3, 0.4, 0.8])
def test_second_model_sees_the_same_size_in_millimetres(spacing):
    """A 40 mm square has to cover 100 pixels at 0.4 mm per pixel, whatever the scanner used."""
    side = int(round(160 / spacing))
    volume = np.zeros((3, side, side), np.float32)
    half = int(round(20 / spacing))
    volume[:, side // 2 - half:side // 2 + half, side // 2 - half:side // 2 + half] = 100.0
    pixels, info = knee2_pre.to_uint8_phys(volume, spacing, spacing)
    width = (pixels[1, 192] > 127).sum()
    assert info["phys_ok"] and abs(int(width) - 100) <= 3


def test_a_missing_series_type_is_replaced_by_the_other_type_of_the_same_plane(dataset, train_series):
    study = next(u for u, g in train_series.groupby("StudyInstanceUID")
                 if not ((g["Anatomical_Plane"] == "Coronal") & (g["Fluid_Sensitive"] == 0)).any())
    result = knee2_pre.preprocess_study_v2(study, train_series, dataset["root"] / "train_series")
    slots = result["slots"]
    assert slots["COR_NFS"]["meta"]["alias"] == "COR_FS" and slots["COR_NFS"]["u8"] is slots["COR_FS"]["u8"]
    assert not result["errors"]


def test_a_study_without_files_gives_empty_slots_and_no_exception(tmp_path, train_series):
    result = knee_pre.preprocess_study("9.9.9", train_series, tmp_path)
    assert all(slot["u8"] is None for slot in result["slots"].values())
