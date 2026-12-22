import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import validation as v  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return v.load_onshore(ROOT / "data")


@pytest.mark.parametrize("scheme", v.CHRONOLOGICAL_SCHEMES)
def test_training_rows_come_before_test_rows(data, scheme):
    """Holds for the reconstructed dates, the only ones the files allow."""
    folds = list(v.splits(data, scheme))
    assert folds
    for label, train, test in folds:
        assert len(train) and len(test), label
        assert data.loc[train, "date_time"].max() < data.loc[test, "date_time"].min(), label


@pytest.mark.parametrize("scheme", v.CHRONOLOGICAL_SCHEMES)
def test_no_instant_is_in_training_and_test(data, scheme):
    """The twin turbine must not carry the test month into training."""
    for label, train, test in v.splits(data, scheme):
        assert v.shared_readings_pct(data, train, test) == 0, label


@pytest.mark.parametrize("scheme", ["expanding_window", "sliding_window", "gap_window"])
def test_windows_share_the_same_test_rows(data, scheme):
    expected = [data.index[data["period"] == month] for month in v.WINDOW_TEST_MONTHS]
    actual = [test for _, _, test in v.splits(data, scheme)]
    assert len(actual) == 10
    for want, got in zip(expected, actual):
        assert list(want) == list(got)


def test_window_training_months(data):
    def months(scheme):
        return {
            label: sorted(data.loc[train, "period"].astype(str).unique())
            for label, train, _ in v.splits(data, scheme)
        }

    assert months("expanding_window")["2010-07"] == ["2010-04", "2010-05", "2010-06"]
    assert len(months("expanding_window")["2011-04"]) == 12
    assert months("sliding_window")["2011-01"] == ["2010-12"]
    assert months("gap_window")["2010-07"] == ["2010-04", "2010-05"]
    assert months("gap_window")["2011-01"] == ["2010-11"]


def test_random_5_fold_tests_every_row_once(data):
    tested = pd.concat(pd.Series(test) for _, _, test in v.splits(data, "random_5_fold"))
    assert sorted(tested) == list(range(len(data)))


def test_window_months_select_the_rows_the_windows_test(data):
    """The shuffled 5-fold is compared with the windows on exactly these rows."""
    selected = data.index[v.in_window_months(data["date_time"])]
    tested = pd.concat(pd.Series(test) for _, _, test in v.splits(data, "expanding_window"))
    assert sorted(tested) == list(selected)
