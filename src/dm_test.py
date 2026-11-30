"""Diebold-Mariano tests between pairs of models on the test set.

Reads results/predictions_test_all.parquet (one column per model) and writes
results/dm_tests.csv. The loss differential d_t = L(e_A) - L(e_B) is tested for
zero mean with a long-run variance built from the first h - 1 autocovariances
(equal weights, as in the original test), plus the small-sample correction of
Harvey, Leybourne and Newbold (1997). A negative statistic means model A has
the smaller loss.

    uv run python src/dm_test.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
HORIZON = 24

PAIRS = [
    ("LightGBM", "XGBoost"),
    ("LightGBM", "Random Forest"),
    ("XGBoost", "Random Forest"),
    ("Random Forest", "Ridge"),
    ("Ridge", "Lasso"),
    ("Ridge", "Seasonal naive (t-168h)"),
    ("Seasonal naive (t-168h)", "Naive (t-24h)"),
    ("LightGBM", "TSO forecast (reference)"),
]
LOSSES = {"abs": 1, "sq": 2}


def dm_test(e_a: np.ndarray, e_b: np.ndarray, power: int, h: int = HORIZON) -> tuple[float, float, float]:
    """Return (mean loss differential, HLN-corrected DM statistic, two-sided p-value)."""
    d = np.abs(e_a) ** power - np.abs(e_b) ** power
    n = len(d)
    dc = d - d.mean()
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    stat = d.mean() / np.sqrt(var)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(d.mean()), float(stat), float(p)


def main() -> None:
    preds = pd.read_parquet(RESULTS_DIR / "predictions_test_all.parquet")
    y = preds["actual"].to_numpy()
    rows = []
    for a, b in PAIRS:
        e_a, e_b = y - preds[a].to_numpy(), y - preds[b].to_numpy()
        row = {"model_a": a, "model_b": b, "n": len(y)}
        for name, power in LOSSES.items():
            diff, stat, p = dm_test(e_a, e_b, power)
            row |= {f"mean_diff_{name}": diff, f"dm_{name}": stat, f"p_{name}": p}
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "dm_tests.csv", index=False, float_format="%.6g")
    print(out[["model_a", "model_b", "mean_diff_abs", "dm_abs", "p_abs", "dm_sq", "p_sq"]].to_string(index=False))


if __name__ == "__main__":
    main()
