"""Milestone 4 evaluation for Gothenburg: LightGBM global model, LightGBM+ETS ensemble and reconciled
cargo hierarchy against the milestone 3 baselines, plus conformal 80% intervals.

Needs data/processed/backtest_forecasts.parquet (python -m portfreight.backtest) and
global_forecasts.parquet (python -m portfreight.global_model). Run from src/:
    python -m portfreight.compare
"""
import warnings

import numpy as np
import pandas as pd

from portfreight.backtest import GOT, REPORTS, ets, metrics
from portfreight.data import PROCESSED, load_panel
from portfreight.global_model import SERIES, grid
from portfreight.intervals import add_intervals, coverage
from portfreight.reconcile import ORDER, reconcile

COLS = ["series", "model", "origin", "target", "h", "actual", "forecast"]
BASELINES = ["ets", "sarima", "sarima_events"]  # candidates for "best baseline" per series and horizon
INTERVAL_MODELS = ["seasonal_naive", "ets", "lgbm", "lgbm_ets", "lgbm_mint"]


def gothenburg_levels(panel) -> dict[str, pd.Series]:
    """Gothenburg series on the full grid, cargo-type zeros filled (see global_model.grid)."""
    return {s: grid(panel, s)[GOT].dropna() for s in SERIES}


def final_ets(levels, origin, h=4) -> pd.DataFrame:
    """ETS forecasts from the last data quarter, so the ensemble also has a real-future forecast."""
    rows = []
    for s, y in levels.items():
        y = y[y.index <= origin]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = np.exp(ets(np.log(y), h))  # same log transform as milestone 3
        rows += [(s, "ets", origin, origin + i + 1, i + 1, np.nan, fc[i]) for i in range(h)]
    return pd.DataFrame(rows, columns=COLS)


def build_forecasts(panel) -> pd.DataFrame:
    levels = gothenburg_levels(panel)
    base = pd.read_parquet(PROCESSED / "backtest_forecasts.parquet")[COLS]
    glob = pd.read_parquet(PROCESSED / "global_forecasts.parquet").query("port == @GOT")[COLS]
    last = glob["origin"].max()
    # milestone 3 covered five series; seasonal naive for the other two comes from the global grid
    glob = glob[(glob["model"] == "lgbm") | ~glob["series"].isin(base["series"].unique())]
    fc = pd.concat([base, glob, final_ets({s: levels[s] for s in base["series"].unique()}, last)])

    # Ensemble: geometric mean of LightGBM and ETS (average in log space).
    pair = fc[fc["model"].isin(["lgbm", "ets"])].pivot_table(
        index=["series", "origin", "target", "h"], columns="model", values="forecast").dropna()
    ens = np.expm1((np.log1p(pair["lgbm"]) + np.log1p(pair["ets"])) / 2).rename("forecast").reset_index()
    ens["model"] = "lgbm_ets"

    # Reconciled cargo hierarchy, from LightGBM base forecasts.
    rec = reconcile(glob[(glob["model"] == "lgbm") & glob["series"].isin(ORDER)])
    rec["model"] = "lgbm_" + rec["model"].replace({"bottom_up": "bu"})

    fc = pd.concat([fc, ens, rec[COLS[:1] + ["model"] + COLS[2:]]], ignore_index=True)
    # one actual per (series, target): from the zero-filled Gothenburg grid
    actual = pd.concat({s: y for s, y in levels.items()}).rename("actual")
    actual.index.names = ["series", "target"]
    fc = fc.drop(columns="actual").join(actual, on=["series", "target"])
    return fc[COLS].sort_values(["series", "model", "origin", "h"], ignore_index=True)


def all_metrics(fc, levels) -> pd.DataFrame:
    """Per series, model, horizon: MAE, MASE, DM vs seasonal naive and vs the best baseline."""
    scored = fc.dropna(subset=["actual"])
    out = []
    for s, g in scored.groupby("series"):
        m = metrics(g, levels[s]).assign(series=s)
        cands = m[m["model"].isin(BASELINES)]
        for h, mh in m.groupby("h"):
            best = cands[cands["h"] == h].nsmallest(1, "mase")
            if best.empty:
                continue
            bm = best["model"].iat[0]
            vs = metrics(g[g["h"] == h], levels[s], base_model=bm).set_index("model")
            m.loc[mh.index, "best_baseline"] = bm
            m.loc[mh.index, "dm_p_vs_best"] = mh["model"].map(vs["dm_p"]).to_numpy()
            m.loc[mh.index, "dm_stat_vs_best"] = mh["model"].map(vs["dm_stat"]).to_numpy()
        out.append(m)
    return pd.concat(out, ignore_index=True)


def cross_port_summary(glob) -> pd.DataFrame:
    """LightGBM vs seasonal naive MAE ratio per port, for TEU and total (all ports in the panel)."""
    g = glob.dropna(subset=["actual"]).query("series in ['teu', 'total']")
    mae = (g.assign(ae=(g["forecast"] - g["actual"]).abs())
             .pivot_table(index=["series", "h", "port"], columns="model", values="ae", aggfunc="mean"))
    ratio = (mae["lgbm"] / mae["seasonal_naive"]).rename("ratio").reset_index()
    return (ratio.groupby(["series", "h"])["ratio"]
                 .agg(ports="size", median_ratio="median", ports_lgbm_better=lambda r: int((r < 1).sum()))
                 .reset_index())


def run():
    panel = load_panel()
    levels = gothenburg_levels(panel)
    fc = add_intervals(build_forecasts(panel))
    m = all_metrics(fc, levels)
    cov = coverage(fc[fc["model"].isin(INTERVAL_MODELS)])
    ports = cross_port_summary(pd.read_parquet(PROCESSED / "global_forecasts.parquet"))
    fc.to_parquet(PROCESSED / "gothenburg_m4_forecasts.parquet", index=False)
    m.to_csv(PROCESSED / "global_model_metrics.csv", index=False)
    cov.to_csv(PROCESSED / "interval_coverage.csv", index=False)
    ports.to_csv(PROCESSED / "cross_port_summary.csv", index=False)
    write_report(m, cov, ports)
    return fc, m, cov, ports


def write_report(m, cov, ports):
    block = lambda df: ["```", df.to_string(index=False), "```", ""]
    keep = ["seasonal_naive", "ets", "sarima_events", "lgbm", "lgbm_ets", "lgbm_bu", "lgbm_mint", "lgbm_ols"]
    mase = m[m["model"].isin(keep)].pivot_table(index=["series", "model"], columns="h", values="mase")
    focus = m[m["model"].isin(["lgbm", "lgbm_ets", "lgbm_mint"]) & m["series"].isin(["teu", "total"])]
    covw = cov.pivot_table(index=["series", "model"], columns="h", values="coverage")
    text = ["# Global model, reconciliation and intervals", "",
            "Gothenburg, rolling-origin backtest from 2010Q4 (expanding window, refit every quarter).",
            "lgbm = global LightGBM across all panel ports; lgbm_ets = geometric mean of lgbm and ETS;",
            "lgbm_bu / lgbm_ols / lgbm_mint = lgbm base forecasts reconciled so total = sum of cargo types.", "",
            "## MASE by horizon (lower is better)", "", *block(mase.round(2).reset_index()),
            "## Significance for TEU and total", "",
            "dm_p: Diebold-Mariano vs seasonal naive; dm_p_vs_best vs the best of ETS/SARIMA for that horizon",
            "(negative stat = our model better).", "",
            *block(focus[["series", "model", "h", "mase", "dm_p", "best_baseline", "dm_stat_vs_best",
                          "dm_p_vs_best"]].round(3)),
            "## 80% conformal interval coverage (target 0.80)", "", *block(covw.round(2).reset_index()),
            "## LightGBM vs seasonal naive across all ports", "",
            "MAE ratio per port (below 1 = LightGBM better); median across ports.", "",
            *block(ports.round(2))]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "global_model_summary.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    run()
