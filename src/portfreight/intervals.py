"""Rolling split-conformal prediction intervals from backtest errors.

For a forecast made at origin T for horizon h, the interval half-width (in log space) is the
conformal quantile of |log1p(actual) - log1p(forecast)| over the most recent WINDOW earlier forecasts
of the same series, model and horizon whose target quarter is <= T, so it only uses errors already
known at T. Negative forecasts (possible after reconciliation) are scored as 0.
"""
import numpy as np
import pandas as pd

LEVEL = 0.8
MIN_SCORES = 12  # no interval until at least this many past errors exist
WINDOW = 40  # rolling: last 10 years of errors, so old regimes don't keep intervals wide


def conformal_quantile(scores: np.ndarray, level: float = LEVEL) -> float:
    """The ceil((n+1) * level)-th smallest score; inf if there are too few scores for that rank."""
    n = len(scores)
    k = int(np.ceil((n + 1) * level))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


def add_intervals(fc: pd.DataFrame, level: float = LEVEL) -> pd.DataFrame:
    """Adds lower/upper columns to forecast rows (series, model, origin, target, h, actual, forecast)."""
    fc = fc.copy()
    logf_all = np.log1p(fc["forecast"].clip(lower=0))
    fc["score"] = (np.log1p(fc["actual"]) - logf_all).abs()
    fc["lower"] = fc["upper"] = np.nan
    for _, g in fc.groupby(["series", "model", "h"]):
        known = g.dropna(subset=["score"]).sort_values("target")
        for origin, idx in g.groupby("origin").groups.items():
            scores = known.loc[known["target"] <= origin, "score"].to_numpy()[-WINDOW:]
            if len(scores) < MIN_SCORES:
                continue
            q = conformal_quantile(scores, level)
            logf = logf_all[idx]
            fc.loc[idx, "lower"] = np.expm1(logf - q)
            fc.loc[idx, "upper"] = np.expm1(logf + q)
    return fc.drop(columns="score")


def coverage(fc: pd.DataFrame) -> pd.DataFrame:
    """Share of actuals inside [lower, upper], per series, model and horizon."""
    ok = fc.dropna(subset=["lower", "actual"])
    inside = (ok["actual"] >= ok["lower"]) & (ok["actual"] <= ok["upper"])
    return (ok.assign(inside=inside).groupby(["series", "model", "h"])
              .agg(n=("inside", "size"), coverage=("inside", "mean")).reset_index())
