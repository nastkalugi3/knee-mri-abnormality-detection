"""Shared fixtures: a small synthetic data set written once per test session."""

import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import demo_synthetic  # noqa: E402

logging.getLogger().setLevel(logging.WARNING)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """12 training and 3 test studies as DICOM, with label and fold tables."""
    root = tmp_path_factory.mktemp("synthetic")
    return demo_synthetic.make_dataset(root, n_train=12, n_test=3, seed=7, n_slices=6, px=64, n_gold=3)


@pytest.fixture(scope="session")
def train_series(dataset):
    """Table of training series, as in the competition."""
    return pd.read_csv(dataset["root"] / "train_series.csv")
