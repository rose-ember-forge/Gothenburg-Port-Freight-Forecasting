"""Forecast reconciliation for Gothenburg's cargo hierarchy: total = sum of the five cargo types.

Base forecasts for all six series are made independently, so they don't add up. Reconciliation
projects them onto forecasts that do:  y_tilde = S P y_hat,  P = (S' W^-1 S)^-1 S' W^-1.
  - bottom_up: ignore the total forecast, add up the parts
  - ols:       W = identity
  - mint:      W = shrinkage estimate of the forecast-error covariance (Wickramasuriya et al. 2019),
               from errors of earlier forecasts whose target quarter is already known at the origin
"""
import numpy as np
import pandas as pd

PARTS = ["liquid_bulk", "dry_bulk", "containers_t", "roro_t", "other_t"]
ORDER = ["total"] + PARTS
S = np.vstack([np.ones(len(PARTS)), np.eye(len(PARTS))])  # rows follow ORDER
MIN_RESIDUALS = 12  # below this, MinT falls back to OLS


def projection(W: np.ndarray) -> np.ndarray:
    Wi = np.linalg.inv(W)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)


def shrink_cov(E: np.ndarray) -> np.ndarray:
    """Schafer-Strimmer shrinkage of the error covariance towards its diagonal (as in R's hts)."""
    n = E.shape[0]
    cov = E.T @ E / n
    xs = E / np.sqrt(np.diag(cov))
    v = (1 / (n * (n - 1))) * ((xs**2).T @ (xs**2) - (xs.T @ xs) ** 2 / n)
    corm = xs.T @ xs / n
    np.fill_diagonal(v, 0)
    np.fill_diagonal(corm, 0)
    lam = float(np.clip(v.sum() / (corm**2).sum(), 0, 1))
    return lam * np.diag(np.diag(cov)) + (1 - lam) * cov


def reconcile(base: pd.DataFrame) -> pd.DataFrame:
    """`base`: Gothenburg base forecasts with columns origin, target, h, series, actual, forecast
    for all six ORDER series. Returns the same rows for models bottom_up, ols and mint."""
    wide = base.pivot_table(index=["origin", "target", "h"], columns="series",
                            values=["forecast", "actual"])[["forecast", "actual"]]
    f, a = wide["forecast"][ORDER], wide["actual"][ORDER]
    f = f[f.notna().all(axis=1)]
    out = {"bottom_up": [], "ols": [], "mint": []}
    P_bu = np.hstack([np.zeros((len(PARTS), 1)), np.eye(len(PARTS))])
    P_ols = projection(np.eye(len(ORDER)))
    for (origin, target, h), row in f.iterrows():
        yhat = row.to_numpy()
        # errors from earlier forecasts at the same horizon whose target is already observed
        past = f.index.get_level_values("h") == h
        past &= f.index.get_level_values("target") <= origin
        E = (a.loc[f.index[past]] - f[past]).dropna().to_numpy()
        P_mint = projection(shrink_cov(E)) if len(E) >= MIN_RESIDUALS else P_ols
        for name, P in [("bottom_up", P_bu), ("ols", P_ols), ("mint", P_mint)]:
            out[name].append(pd.Series(S @ P @ yhat, index=ORDER, name=(origin, target, h)))
    rows = []
    for name, series in out.items():
        df = pd.DataFrame(series)
        df.index = pd.MultiIndex.from_tuples(df.index, names=["origin", "target", "h"])
        df.columns.name = "series"
        rows.append(df.stack().rename("forecast").reset_index().assign(model=name))
    rec = pd.concat(rows, ignore_index=True)
    a.columns.name = "series"
    act = a.stack().rename("actual").reset_index()
    return rec.merge(act, on=["origin", "target", "h", "series"], how="left")
