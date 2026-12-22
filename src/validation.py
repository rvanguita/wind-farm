"""Data loading, validation schemes and metrics for the onshore turbines (WT3 and WT4).

Periods are compared as year-month. The series crosses the year boundary (2010-04-30 to
2011-05), so comparing the month number alone would train on 2011 to predict 2010.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split

SEED = 42
START_DATE = pd.Timestamp("2010-04-30")
TIME_STEP = pd.Timedelta(minutes=10)

DATA_FILES = {
    "WT3": "Inland Wind Farm Dataset1(WT3).csv",
    "WT4": "Inland Wind Farm Dataset1(WT4).csv",
}
COLUMN_NAMES = {
    "V": "wind_speed",
    "D": "wind_direction",
    "air density": "air_density",
    "I": "turbulence_intensity",
    "S_b": "wind_below_shear",
    "y (% relative to rated power)": "rated_power",
}
SENSORS = [
    "wind_speed",
    "wind_direction",
    "air_density",
    "turbulence_intensity",
    "wind_below_shear",
]
FEATURES = SENSORS + ["month"]
TARGET = "rated_power"

# Found by an Optuna search scored on the test part of the random split (see main.ipynb).
BEST_PARAMS = {
    "learning_rate": 0.010965526038866571,
    "max_depth": 9,
    "subsample": 0.9293444263457029,
    "colsample_bytree": 0.9016279029144538,
    "min_child_weight": 10,
    "objective": "reg:squarederror",
    "n_estimators": 5000,
    "seed": SEED,
    "verbosity": 0,
    "gamma": 0,
    "reg_alpha": 0,
    "reg_lambda": 0,
}

HOLDOUT_START = pd.Period("2011-01", freq="M")
# The three windows share these test months, so their results are comparable.
WINDOW_TEST_MONTHS = pd.period_range("2010-07", "2011-04", freq="M")
FIRST_FULL_MONTH = pd.Period("2010-05", freq="M")

RANDOM_SCHEMES = ("random_split", "random_5_fold")
CHRONOLOGICAL_SCHEMES = (
    "chronological_holdout",
    "expanding_window",
    "sliding_window",
    "gap_window",
)
SCHEMES = RANDOM_SCHEMES + CHRONOLOGICAL_SCHEMES


def positions_on(reference, frame):
    """Row positions of `frame` on the clock of `reference`, through the mast they share.

    WT3 and WT4 hang on the same met mast, so one instant has the same five readings in both
    files. WT4 skips rows that WT3 keeps: counting rows alone leaves its dates up to 37 days
    behind, and a test month of one turbine then sits in the training months of the other.
    Rows without a match in `reference` are placed between their neighbours.
    """
    ours = reference[SENSORS].assign(position=np.arange(len(reference)))
    theirs = frame[SENSORS].assign(row=np.arange(len(frame)))
    shared = theirs.merge(ours, on=SENSORS, validate="one_to_one").sort_values("row")
    if not shared["position"].is_monotonic_increasing:
        raise ValueError("the shared readings are not in the same order in both files")
    return np.floor(np.interp(theirs["row"], shared["row"], shared["position"])).astype(int)


def load_onshore(data_dir="data"):
    """Read WT3 and WT4 on one clock: 10 minutes per WT3 row, from START_DATE.

    The files have no timestamps, so rows missing from WT3 still shift every later date.
    """
    frames = []
    for turbine, filename in DATA_FILES.items():
        frame = pd.read_csv(Path(data_dir) / filename).rename(columns=COLUMN_NAMES)
        frame = frame.drop(columns="Sequence No.")
        position = positions_on(frames[0], frame) if frames else frame.index
        frame["date_time"] = START_DATE + position * TIME_STEP
        frame["month"] = frame["date_time"].dt.month
        frame["turbine"] = turbine
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["period"] = data["date_time"].dt.to_period("M")
    return data


def splits(data, scheme):
    """Yield (label, train_positions, test_positions) for one validation scheme."""
    positions = np.arange(len(data))
    period = data["period"]

    if scheme == "random_split":
        train, test = train_test_split(positions, random_state=SEED)
        yield "random_split", train, test
    elif scheme == "random_5_fold":
        folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
        for number, (train, test) in enumerate(folds.split(positions), start=1):
            yield f"fold_{number}", train, test
    elif scheme == "chronological_holdout":
        is_test = (period >= HOLDOUT_START).to_numpy()
        yield "2011-01_onwards", positions[~is_test], positions[is_test]
    elif scheme in ("expanding_window", "sliding_window", "gap_window"):
        # 2010-04 has a single day, which is grouped with May.
        train_period = period.where(period >= FIRST_FULL_MONTH, FIRST_FULL_MONTH)
        for month in WINDOW_TEST_MONTHS:
            if scheme == "expanding_window":
                is_train = train_period < month
            elif scheme == "sliding_window":
                is_train = train_period == month - 1
            else:
                is_train = train_period == month - 2
            is_test = period == month
            yield str(month), positions[is_train.to_numpy()], positions[is_test.to_numpy()]
    else:
        raise ValueError(f"unknown scheme: {scheme}")


def score(actual, predicted):
    """R2, RMSE, MAE and WMAPE (%), without rounding.

    MAPE is left out: rows with zero power make it divide by (almost) zero.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "r2": float(r2_score(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "wmape": float(100 * np.abs(actual - predicted).sum() / np.abs(actual).sum()),
    }


def build_model(n_jobs=4, **overrides):
    import xgboost as xgb

    params = {**BEST_PARAMS, "tree_method": "hist", "n_jobs": n_jobs, **overrides}
    return xgb.XGBRegressor(**params)


def in_window_months(dates):
    """Mask of the dates that fall in the months tested by the three windows."""
    return dates.dt.to_period("M").isin(WINDOW_TEST_MONTHS).to_numpy()


def shared_readings_pct(data, train, test):
    """Share of test rows whose exact sensor reading also appears in the training rows.

    WT3 and WT4 share one met mast, so the same instant appears once per turbine. Random
    splits separate the pair; the chronological schemes never do.
    """
    keys = pd.util.hash_pandas_object(data[SENSORS], index=False).to_numpy()
    return float(100 * np.isin(keys[test], keys[train]).mean())
