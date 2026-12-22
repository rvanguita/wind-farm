"""Measure every validation scheme and write results/metrics.json.

Usage: python scripts/evaluate.py [--schemes NAME ...] [--output PATH] [--resume]

Each finished scheme is saved to <output>.partial/, and --resume reuses those files.
"""

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import validation as v  # noqa: E402

METRICS = ("r2", "rmse", "mae", "wmape")


def evaluate_scheme(data, scheme, threads):
    folds, actual, predicted, dates = [], [], [], []
    started = time.perf_counter()
    for label, train, test in v.splits(data, scheme):
        fold_started = time.perf_counter()
        model = v.build_model(n_jobs=threads)
        model.fit(data.loc[train, v.FEATURES], data.loc[train, v.TARGET])
        fold_actual = data.loc[test, v.TARGET].to_numpy()
        fold_predicted = model.predict(data.loc[test, v.FEATURES])
        actual.append(fold_actual)
        predicted.append(fold_predicted)
        train_dates = data.loc[train, "date_time"]
        test_dates = data.loc[test, "date_time"]
        dates.append(test_dates)
        fold = {
            "label": label,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_start": train_dates.min().isoformat(),
            "train_end": train_dates.max().isoformat(),
            "test_start": test_dates.min().isoformat(),
            "test_end": test_dates.max().isoformat(),
            "shared_sensor_readings_pct": v.shared_readings_pct(data, train, test),
            **v.score(fold_actual, fold_predicted),
        }
        folds.append(fold)
        print(
            f"{scheme} {label}: r2={fold['r2']:.4f} rmse={fold['rmse']:.4f} "
            f"({time.perf_counter() - fold_started:.1f}s)",
            flush=True,
        )
    result = {"folds": folds}
    if len(folds) > 1:
        table = pd.DataFrame(folds)[list(METRICS)]
        result["mean"] = {m: float(table[m].mean()) for m in METRICS}
        result["std"] = {m: float(table[m].std(ddof=1)) for m in METRICS}
    actual, predicted = np.concatenate(actual), np.concatenate(predicted)
    result["pooled"] = v.score(actual, predicted)
    same_months = v.in_window_months(pd.concat(dates))
    result["pooled_window_months"] = {
        "rows": int(same_months.sum()),
        **v.score(actual[same_months], predicted[same_months]),
    }
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--schemes", nargs="+", choices=v.SCHEMES, default=list(v.SCHEMES))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "metrics.json")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if set(args.schemes) != set(v.SCHEMES) and args.output == parser.get_default("output"):
        parser.error("a partial run would overwrite results/metrics.json: choose another --output")

    partial_dir = args.output.with_name(args.output.name + ".partial")
    if partial_dir.exists() and not args.resume:
        shutil.rmtree(partial_dir)
    partial_dir.mkdir(parents=True, exist_ok=True)

    data = v.load_onshore(ROOT / "data")
    results = {}
    for scheme in args.schemes:
        partial = partial_dir / f"{scheme}.json"
        if partial.exists():
            results[scheme] = json.loads(partial.read_text())
            continue
        results[scheme] = evaluate_scheme(data, scheme, args.threads)
        partial.write_text(json.dumps(results[scheme], indent=2) + "\n")

    turbines = data.groupby("turbine")["date_time"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "seed": v.SEED,
        "threads": args.threads,
        "dataset": {
            "turbines": {
                name: {
                    "rows": int(len(dates)),
                    "start": dates.min().isoformat(),
                    "end": dates.max().isoformat(),
                }
                for name, dates in turbines
            },
            "rows": len(data),
            "date_source": "WT3 row number, 10-minute step from 2010-04-30; WT4 aligned to WT3 through the shared mast readings",
        },
        "features": v.FEATURES,
        "target": "rated_power (% of rated power)",
        "model_params": {**v.BEST_PARAMS, "tree_method": "hist"},
        "window_test_months": [str(m) for m in v.WINDOW_TEST_MONTHS],
        "metric_notes": {
            "r2": "fraction, not percent",
            "rmse_mae": "percentage points of rated power",
            "wmape": "percent: 100 * sum(|error|) / sum(|actual|)",
            "std": "sample standard deviation across folds (ddof=1)",
            "pooled": "computed once over the predictions of all folds",
            "pooled_window_months": "the same, only for test rows of window_test_months: random_5_fold and the three windows then cover exactly the same rows",
            "shared_sensor_readings_pct": "test rows whose exact sensor reading is also in training",
        },
        "schemes": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    shutil.rmtree(partial_dir)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
