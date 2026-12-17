"""Rolling-origin backtest of baseline forecasts for Gothenburg quarterly series.

At each origin (2010Q4, 2011Q1, ...) every model is refit on data up to and including the origin
(expanding window) and forecasts h = 1..4 quarters ahead. Models work on log values; errors are
measured in original units.

Run:  python -m portfreight.backtest   (from src/)  ->  data/processed/backtest_*.{parquet,csv}
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from portfreight.data import PROCESSED, ROOT, load_panel
from portfreight.events import quarter_flags

REPORTS = ROOT / "reports"
GOT = "SE_2SEGOT"
SERIES = ["teu", "total", "containers_t", "roro_t", "liquid_bulk"]  # dry_bulk skipped: 5 gaps
FIRST_ORIGIN = pd.Period("2010Q4")
H = 4
EVENTS = ["apmt_conflict_2016_17", "apmt_lockout_2017", "covid_2020"]
STRIKE = "port_strike_2025"


# --- models: (log train series, h, exog for train, exog for the h future quarters) -> h log forecasts
def naive(y, h, *_):
    return np.repeat(y.iat[-1], h)


def seasonal_naive(y, h, *_):
    return np.array([y.iat[-4 + (i % 4)] for i in range(h)])


def ets(y, h, *_):
    fit = ExponentialSmoothing(y.to_numpy(), trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=4).fit()
    return fit.forecast(h)


def sarima(y, h, x=None, x_future=None):
    if x is not None:
        keep = x.columns[x.nunique() > 1]  # an event never seen in training can't be estimated
        x, x_future = (x[keep], x_future[keep]) if len(keep) else (None, None)
    # Airline model: one regular and one seasonal difference, MA(1) terms.
    fit = SARIMAX(y.to_numpy(), exog=None if x is None else x.to_numpy(), order=(0, 1, 1),
                  seasonal_order=(0, 1, 1, 4)).fit(disp=False)
    return fit.forecast(h, exog=None if x_future is None else x_future.to_numpy())


# name -> (function, event columns used as exog or None)
MODELS = {
    "naive": (naive, None),
    "seasonal_naive": (seasonal_naive, None),
    "ets": (ets, None),
    "sarima": (sarima, None),
    "sarima_events": (sarima, EVENTS),
    "sarima_events_strike": (sarima, EVENTS + [STRIKE]),
}


def gothenburg_series(panel, series) -> pd.Series:
    s = panel.query("port == @GOT and series == @series").set_index("quarter")["value"].sort_index()
    return s.astype(float)


def backtest(y: pd.Series, models=MODELS, first_origin=FIRST_ORIGIN, h=H, flags=None) -> pd.DataFrame:
    """Forecast rows: model, origin, target, h, actual, forecast. `y` is in levels, Period-indexed."""
    if flags is None:
        flags = quarter_flags(pd.period_range(y.index.min(), y.index.max() + h, freq="Q"), GOT)
    logy = np.log(y)
    rows = []
    for origin in y.index[(y.index >= first_origin) & (y.index < y.index.max())]:
        train = logy[logy.index <= origin]
        targets = pd.period_range(origin + 1, periods=h, freq="Q")
        for name, (fn, exog) in models.items():
            x = x_future = None
            if exog:
                x, x_future = flags.loc[train.index, exog], flags.loc[targets, exog]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # statsmodels convergence chatter on short windows
                fc = np.exp(fn(train, h, x, x_future))
            for i, t in enumerate(targets):
                if t in y.index:
                    rows.append((name, origin, t, i + 1, y[t], fc[i]))
    return pd.DataFrame(rows, columns=["model", "origin", "target", "h", "actual", "forecast"])


def mase_scale(y: pd.Series) -> pd.Series:
    """Per origin: in-sample MAE of the seasonal naive (|y_t - y_{t-4}|) on data up to that origin."""
    y = y.reindex(pd.period_range(y.index.min(), y.index.max(), freq="Q"))  # diff(4) = same quarter
    return y.diff(4).abs().expanding().mean()


def dm_test(e_model, e_base, h) -> tuple[float, float]:
    """Diebold-Mariano test on absolute errors with the Harvey-Leybourne-Newbold correction.
    Negative stat = model better than base. Returns (stat, two-sided p-value)."""
    d = np.abs(e_model) - np.abs(e_base)
    n = len(d)
    if n < 8 or np.allclose(d, 0):
        return np.nan, np.nan
    dc = d - d.mean()
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)


def metrics(fc: pd.DataFrame, y: pd.Series, base_model: str = "seasonal_naive") -> pd.DataFrame:
    """MAE, MASE and DM test vs `base_model`, per model and horizon."""
    fc = fc.assign(error=fc["forecast"] - fc["actual"],
                   scale=fc["origin"].map(mase_scale(y)))
    base = fc[fc["model"] == base_model].set_index(["target", "h"])["error"]
    out = []
    for (model, h), g in fc.groupby(["model", "h"]):
        g = g.set_index(["target", "h"])
        stat, p = dm_test(g["error"].to_numpy(), base.loc[g.index].to_numpy(), h)
        out.append({"model": model, "h": h, "n": len(g), "mae": g["error"].abs().mean(),
                    "mase": (g["error"].abs() / g["scale"]).mean(), "dm_stat": stat, "dm_p": p})
    return pd.DataFrame(out)


def strike_comparison(fc: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error with vs without the 2025 strike flag, for three windows of forecasts."""
    fc = fc[fc["model"].isin(["sarima_events", "sarima_events_strike"])]
    fc = fc.assign(ae=(fc["forecast"] - fc["actual"]).abs())
    windows = {
        "targets 2025Q2-Q3": fc["target"].isin(pd.period_range("2025Q2", "2025Q3", freq="Q")),
        "origins from 2025Q2 (strike in training)": fc["origin"] >= pd.Period("2025Q2"),
        "all forecasts": pd.Series(True, index=fc.index),
    }
    out = []
    for name, mask in windows.items():
        t = fc[mask].pivot_table(index="series", columns="model", values="ae", aggfunc=["mean", "size"])
        out.append(pd.DataFrame({
            "window": name, "n": t[("size", "sarima_events")],
            "mae_without": t[("mean", "sarima_events")], "mae_with": t[("mean", "sarima_events_strike")],
        }).reset_index())
    out = pd.concat(out)
    return out.assign(change_pct=100 * (out["mae_with"] / out["mae_without"] - 1))


def summary(m: pd.DataFrame) -> pd.DataFrame:
    """Bar to beat per series and horizon: seasonal naive MASE vs the best other model."""
    rows = []
    for (s, h), g in m.groupby(["series", "h"]):
        sn = g[g["model"] == "seasonal_naive"].iloc[0]
        best = g[g["model"] != "seasonal_naive"].nsmallest(1, "mase").iloc[0]
        rows.append({"series": s, "h": h, "seasonal_naive_mae": sn["mae"], "seasonal_naive_mase": sn["mase"],
                     "best_model": best["model"], "best_mase": best["mase"], "best_dm_p": best["dm_p"]})
    return pd.DataFrame(rows)


def run():
    panel = load_panel()
    all_fc, all_m = [], []
    for s in SERIES:
        y = gothenburg_series(panel, s)
        fc = backtest(y).assign(series=s)
        all_fc.append(fc)
        all_m.append(metrics(fc, y).assign(series=s))
        print("done", s)
    fc, m = pd.concat(all_fc), pd.concat(all_m)
    fc.to_parquet(PROCESSED / "backtest_forecasts.parquet", index=False)
    m = m[["series", "model", "h", "n", "mae", "mase", "dm_stat", "dm_p"]]
    m.to_csv(PROCESSED / "backtest_baselines.csv", index=False)
    write_report(fc, m)
    return fc, m


def write_report(fc, m):
    REPORTS.mkdir(exist_ok=True)
    text = ["# Baseline backtest summary", "",
            "Rolling-origin backtest, expanding window, origins 2010Q4 onwards, Gothenburg quarterly series.",
            "MASE below 1 beats the in-sample seasonal naive; `best_dm_p` is the Diebold-Mariano p-value of the",
            "best model against seasonal naive (below 0.05 = significantly different).", "",
            "## Bar to beat", "", "```", summary(m).round(3).to_string(index=False), "```", "",
            "## 2025 strike flag: forecast error with vs without", "",
            "```", strike_comparison(fc).round(1).to_string(index=False), "```", ""]
    (REPORTS / "baselines_summary.md").write_text("\n".join(text), encoding="utf-8")


def report_from_saved():
    """Rewrite the summary from the saved backtest without refitting anything."""
    write_report(pd.read_parquet(PROCESSED / "backtest_forecasts.parquet"),
                 pd.read_csv(PROCESSED / "backtest_baselines.csv"))


if __name__ == "__main__":
    run()
