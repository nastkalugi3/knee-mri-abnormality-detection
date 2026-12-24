"""A submission must be valid whatever breaks: broken files, dead workers, hung reads, no time left."""

import time

import numpy as np
import pandas as pd
import pytest
import torch

import knee_infer
from knee_common import FALLBACK_PRIORS, LABELS


def predictions(uids, value=0.9, status="ok"):
    return pd.DataFrame([{"StudyInstanceUID": u, "status": status, **dict.fromkeys(LABELS, value)} for u in uids])


def test_failed_missing_and_nan_predictions_become_label_frequencies():
    preds = pd.concat([predictions(["a"]), predictions(["b"], status="failed"), predictions(["d"])])
    preds.loc[preds["StudyInstanceUID"] == "d", "ACL"] = np.nan
    out = knee_infer.make_submission(["c", "b", "a", "d"], preds, None).set_index("StudyInstanceUID")
    assert list(out.index) == ["c", "b", "a", "d"]
    assert (out.loc["a"] == 0.9).all()
    assert out.loc["b"].to_dict() == out.loc["c"].to_dict() == FALLBACK_PRIORS
    assert out.loc["d", "ACL"] == FALLBACK_PRIORS["ACL"] and out.loc["d", "MCL"] == 0.9


@pytest.mark.parametrize("damage", [
    lambda d: d.iloc[:-1],
    lambda d: d.iloc[::-1],
    lambda d: d.assign(ACL=np.nan),
    lambda d: d.assign(ACL=1.2),
    lambda d: d[[*d.columns[::-1]]],
    lambda d: pd.concat([d.iloc[:1], d.iloc[:1], d.iloc[2:]]),
], ids=["row missing", "wrong order", "nan", "out of range", "wrong columns", "duplicate"])
def test_a_damaged_submission_is_rejected(damage):
    uids = ["a", "b", "c"]
    good = knee_infer.make_submission(uids, predictions(uids), None)
    knee_infer.validate_submission(good, uids)
    with pytest.raises(ValueError):
        knee_infer.validate_submission(damage(good), uids)


def test_a_hung_read_is_killed():
    start = time.perf_counter()
    with pytest.raises(TimeoutError):
        knee_infer.call_with_timeout(lambda: time.sleep(60), 0.5)
    assert time.perf_counter() - start < 10


class Studies(torch.utils.data.Dataset):
    """Three studies; reading the second one kills the loader the first time it is touched."""

    uids = ["a", "b", "c"]

    def __len__(self):
        return 3

    def __getitem__(self, i):
        if i == 1:
            raise OSError("unreadable")
        return {"x": torch.zeros(1, 1, 3, 8, 8), "slot_mask": torch.ones(1), "study_uid": self.uids[i], "status": "ok",
                "n_err": 0, "t_load": 0.0, "err_text": ""}


class Constant(torch.nn.Module):
    """Predicts 0.5 for everything."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, mask):
        return torch.zeros(len(x), 12)


@pytest.mark.parametrize("workers", [0, 2])
def test_one_unreadable_study_does_not_cost_the_others(workers):
    loader = torch.utils.data.DataLoader(Studies(), batch_size=1, num_workers=workers)
    preds = knee_infer.predict_loader([Constant()], loader, time.time() + 60, study_timeout_s=10)
    assert sorted(preds["StudyInstanceUID"]) == ["a", "c"]


def test_nothing_new_starts_after_the_deadline():
    loader = torch.utils.data.DataLoader(Studies(), batch_size=1)
    assert knee_infer.predict_loader([Constant()], loader, time.time() - 1).empty
