"""Global LightGBM model: one model per series type, trained across all ports in the panel.

Target: log growth vs the same quarter last year at the target quarter,
    log1p(y[t+h]) - log1p(y[t+h-4]),
so a prediction of 0 is exactly the seasonal naive forecast. One model per horizon h = 1..4 (direct).

No leakage: at origin T a model trains only on rows whose target quarter t+h <= T, and every feature
of row t uses data up to quarter t. Event flags enter only as "event active at the origin quarter"
(known at forecast time); future event dates are never used.

Run from src/:  python -m portfreight.global_model
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from portfreight.data import PROCESSED, load_panel
from portfreight.events import load_events, quarter_flags

TONNE_PARTS = ["liquid_bulk", "dry_bulk", "containers_t", "roro_t", "other_t"]
SERIES = ["teu", "total"] + TONNE_PARTS
FIRST_ORIGIN = pd.Period("2010Q4")
H = 4
PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4)


def grid(panel: pd.DataFrame, series: str) -> pd.DataFrame:
    """Quarter x port levels on a full quarterly grid.
    Cargo-type gaps where the port's total is reported are true zeros: Eurostat omits rows that round
    to 0 thousand tonnes (checked: Gothenburg total = sum of parts in every quarter)."""
    q = pd.period_range(panel["quarter"].min(), panel["quarter"].max(), freq="Q")
    ports = sorted(panel["port"].unique())
    wide = lambda s: (panel[panel["series"] == s].pivot(index="quarter", columns="port", values="value")
                      .reindex(index=q, columns=ports).astype(float))
    w = wide(series)
    if series in TONNE_PARTS:
        w = w.mask(w.isna() & wide("total").notna(), 0.0)
    return w


def feature_table(w: pd.DataFrame) -> pd.DataFrame:
    """Long table indexed by (port, quarter) with features known at that quarter."""
    log = np.log1p(w)
    g = log - log.shift(4)  # growth vs same quarter last year
    d = log - log.shift(1)  # growth vs previous quarter
    feats = {f"g_lag{k}": g.shift(k) for k in range(8)}
    feats |= {f"d_lag{k}": d.shift(k) for k in range(4)}
    feats |= {"g_roll4": g.rolling(4, min_periods=2).mean(), "g_roll8": g.rolling(8, min_periods=4).mean(),
              "scale": np.log1p(w.rolling(4, min_periods=1).mean())}
    long = pd.concat({k: v.unstack() for k, v in feats.items()}, axis=1)
    long.index.names = ["port", "quarter"]
    events = load_events()
    flags = pd.concat({p: quarter_flags(w.index, p, events) for p in w.columns}).fillna(0)
    flags.index.names = ["port", "quarter"]
    return long.join(flags.add_prefix("event_"))


def horizon_table(w: pd.DataFrame, feats: pd.DataFrame, h: int) -> pd.DataFrame:
    """Features + target + base level for horizon h. Rows indexed by (port, origin quarter t)."""
    log = np.log1p(w)
    extra = pd.concat({"target": (log.shift(-h) - log.shift(4 - h)).unstack(),
                       "base": log.shift(4 - h).unstack(),         # log level at t+h-4, known at t
                       "actual": w.shift(-h).unstack(),
                       "observed": w.notna().unstack()}, axis=1)  # port reported the origin quarter
    extra.index.names = ["port", "quarter"]
    t = feats.join(extra).reset_index()
    t["target_q"] = t["quarter"] + h
    t["target_quarter_of_year"] = t["target_q"].dt.quarter
    t["port_cat"] = pd.Categorical(t["port"], categories=sorted(w.columns))
    return t


def feature_columns(t: pd.DataFrame) -> list[str]:
    drop = {"port", "quarter", "target", "base", "actual", "target_q", "observed"}
    return [c for c in t.columns if c not in drop]


def backtest_global(panel: pd.DataFrame, series: str, origins=None) -> pd.DataFrame:
    """Rows: series, port, model, origin, target, h, actual, forecast (all ports, every origin).
    Also emits the seasonal naive forecast (prediction 0) from the same grid."""
    w = grid(panel, series)
    feats = feature_table(w)
    if origins is None:
        origins = w.index[w.index >= FIRST_ORIGIN]
    out = []
    for h in range(1, H + 1):
        t = horizon_table(w, feats, h)
        cols = feature_columns(t)
        for origin in origins:
            train = t[(t["target_q"] <= origin) & t["target"].notna()]
            pred = t[(t["quarter"] == origin) & t["base"].notna() & t["observed"]]
            if pred.empty:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = lgb.train(PARAMS, lgb.Dataset(train[cols], train["target"]))
            growth = model.predict(pred[cols])
            base = pred[["port", "quarter", "target_q", "actual"]].assign(h=h)
            out.append(base.assign(model="lgbm", forecast=np.expm1(pred["base"].to_numpy() + growth)))
            out.append(base.assign(model="seasonal_naive", forecast=np.expm1(pred["base"].to_numpy())))
    fc = pd.concat(out, ignore_index=True).rename(columns={"quarter": "origin", "target_q": "target"})
    return fc.assign(series=series)[["series", "port", "model", "origin", "target", "h", "actual", "forecast"]]


def run():
    panel = load_panel()
    fc = []
    for s in SERIES:
        fc.append(backtest_global(panel, s))
        print("done", s)
    fc = pd.concat(fc, ignore_index=True)
    fc.to_parquet(PROCESSED / "global_forecasts.parquet", index=False)
    return fc


if __name__ == "__main__":
    run()
