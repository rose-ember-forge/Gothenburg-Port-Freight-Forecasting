"""Exploration charts. Each function draws one figure, saves it to notebooks/figures and returns it."""
import matplotlib.pyplot as plt
import pandas as pd

from portfreight.data import ROOT
from portfreight.events import load_events

FIGURES = ROOT / "notebooks/figures"
GOT = "SE_2SEGOT"
NORDIC_RIVALS = ["DK_0DKAAR", "DK_0DKCPH", "SE_1SEHEL", "SE_1SEGVX", "NO_0NOOSL", "SE_1SESTO",
                 "FI_0FIHEL", "FI_0FI002"]
CARGO_LABELS = {"containers_t": "Containers", "roro_t": "Ro-ro", "liquid_bulk": "Liquid bulk",
                "dry_bulk": "Dry bulk", "other_t": "Other"}
CARGO_COLORS = ["#1f4e79", "#4f9bd9", "#c0504d", "#9c7a3c", "#a6a6a6"]
SOURCE = "Source: Eurostat (mar_go_qmc, mar_go_qm_c*)"


def _series(panel, port, series) -> pd.Series:
    s = panel.query("port == @port and series == @series").set_index("quarter")["value"]
    return s.set_axis(s.index.to_timestamp() + pd.Timedelta(days=45))  # plot at mid-quarter


def _finish(fig, ax, name):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.99, 0.01, SOURCE, ha="right", fontsize=8, color="grey")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=150)
    return fig


def cargo_mix(panel):
    """Gothenburg tonnes by cargo type, stacked, as 4-quarter rolling sums (annual totals)."""
    wide = pd.DataFrame({lab: _series(panel, GOT, s) for s, lab in CARGO_LABELS.items()})
    annual = wide.fillna(0).rolling(4).sum().dropna() / 1000  # thousand t -> million t
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(annual.index, annual.T.values, labels=annual.columns, colors=CARGO_COLORS, alpha=0.9)
    ax.set(title="Port of Gothenburg: cargo handled by type (rolling 12 months)", ylabel="Million tonnes")
    ax.legend(frameon=False, loc="upper left", ncol=5)
    return _finish(fig, ax, "segot_cargo_mix")


def seasonality(panel):
    """Average quarter profile per series: each quarter as % of that year's quarterly mean."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for s, label in {**CARGO_LABELS, "teu": "TEU", "total": "All cargo"}.items():
        v = panel.query("port == @GOT and series == @s and quarter.dt.year >= 2000 "
                        "and quarter.dt.year <= 2025")
        v = v.assign(year=v["quarter"].dt.year, q=v["quarter"].dt.quarter)
        v = v[v.groupby("year")["q"].transform("count") == 4]  # complete years only
        idx = 100 * v["value"] / v.groupby("year")["value"].transform("mean")
        profile = idx.groupby(v["q"]).mean()
        bold = s in ("teu", "total")
        ax.plot(profile.index, profile.values, marker="o", lw=2.4 if bold else 1.2,
                color="black" if s == "total" else None, label=label)
    ax.axhline(100, color="grey", lw=0.8)
    ax.set(title="Gothenburg seasonality (2000-2025): quarter vs yearly average",
           ylabel="Index (year average = 100)", xticks=[1, 2, 3, 4], xticklabels=["Q1", "Q2", "Q3", "Q4"])
    ax.legend(frameon=False, ncol=2, fontsize=9)
    return _finish(fig, ax, "segot_seasonality")


def teu_vs_rivals(panel):
    """TEU indexed to 2015 = 100, 4-quarter rolling sums to remove seasonality."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    labels = []
    for port in NORDIC_RIVALS + [GOT]:
        s = _series(panel, port, "teu").rolling(4).sum().dropna()
        base = s[s.index.year == 2015]
        if base.empty or s.index.min().year > 2015:
            continue
        s = 100 * s / base.mean()
        s = s[s.index.year >= 2005]
        is_got = port == GOT
        name = panel.loc[panel["port"] == port, "port_name"].iat[0]
        ax.plot(s.index, s.values, color="#1f4e79" if is_got else "#b0b0b0", lw=2.6 if is_got else 1.1,
                zorder=3 if is_got else 2)
        labels.append([s.iat[-1], s.index[-1], name, is_got])
    # Spread end labels so none sit closer than 5 index points.
    labels.sort()
    for prev, cur in zip(labels, labels[1:]):
        cur[0] = max(cur[0], prev[0] + 5)
    last_x = max(x for _, x, _, _ in labels)
    for y, _, name, is_got in labels:
        ax.annotate(name, (last_x, y), xytext=(8, 0), textcoords="offset points", fontsize=8.5,
                    va="center", color="#1f4e79" if is_got else "#707070",
                    fontweight="bold" if is_got else "normal")
    ax.axhline(100, color="grey", lw=0.8)
    ax.set(title="Container volumes: Gothenburg vs Nordic ports (TEU, rolling 12 months, 2015 = 100)",
           ylabel="Index")
    ax.set_xlim(right=last_x + pd.Timedelta(days=500))  # room for the end labels
    return _finish(fig, ax, "teu_vs_nordic_rivals")


def conflict_zoom(panel):
    """Gothenburg TEU 2014-2019 with the labour-conflict events shaded."""
    s = _series(panel, GOT, "teu")
    s = s[(s.index.year >= 2014) & (s.index.year <= 2019)] / 1000
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ev = load_events().query("event.str.startswith('apmt')")
    for e, color in zip(ev.itertuples(), ["#f2c4c4", "#c0504d"]):
        ax.axvspan(e.start, e.end, color=color, alpha=0.5, label=e.note.split(";")[0])
    ax.plot(s.index, s.values, marker="o", color="#1f4e79", lw=1.8)
    ax.set(title="Gothenburg TEU through the 2016-17 APM Terminals conflict", ylabel="Thousand TEU per quarter")
    ax.legend(frameon=False, loc="lower left")
    return _finish(fig, ax, "segot_conflict_zoom")


def all_charts(panel):
    return [f(panel) for f in (cargo_mix, seasonality, teu_vs_rivals, conflict_zoom)]


MODEL_COLORS = {"seasonal_naive": "black", "naive": "#a6a6a6", "ets": "#e69f00", "sarima": "#4f9bd9",
                "sarima_events": "#1f4e79", "sarima_events_strike": "#c0504d", "lgbm": "#2ca02c",
                "lgbm_ets": "#9467bd", "lgbm_bu": "#17becf", "lgbm_mint": "#8c564b"}
BASELINE_MODELS = ["seasonal_naive", "naive", "ets", "sarima", "sarima_events", "sarima_events_strike"]


def mase_by_horizon(metrics, models=BASELINE_MODELS, name="baselines_mase_by_horizon",
                    title="Gothenburg baseline forecasts: backtest error by horizon, origins 2010Q4 onwards"):
    """MASE per horizon and model for TEU and total tonnes (lower is better; 1 = in-sample seasonal naive)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, s in zip(axes, ["teu", "total"]):
        m = metrics[metrics["series"] == s]
        for model in models:
            g = m[m["model"] == model].sort_values("h")
            if g.empty:
                continue
            ax.plot(g["h"], g["mase"], marker="o", color=MODEL_COLORS[model], label=model,
                    lw=2.4 if model == "seasonal_naive" else 1.4)
        ax.set(title={"teu": "Containers (TEU)", "total": "All cargo (tonnes)"}[s], xlabel="Horizon (quarters ahead)",
               xticks=[1, 2, 3, 4])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("MASE (lower is better)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle(title)
    fig.text(0.99, 0.01, "Rolling-origin backtest, expanding window", ha="right", fontsize=8, color="grey")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / f"{name}.png", dpi=150)
    return fig


def h1_forecasts(forecasts, models=("seasonal_naive", "sarima_events")):
    """One-quarter-ahead backtest forecasts vs actual Gothenburg TEU."""
    f = forecasts.query("series == 'teu' and h == 1")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    actual = f.drop_duplicates("target").set_index("target")["actual"].sort_index()
    x = actual.index.to_timestamp() + pd.Timedelta(days=45)
    ax.plot(x, actual / 1000, color="black", lw=2.4, label="Actual")
    for model in models:
        g = f[f["model"] == model].set_index("target")["forecast"].sort_index()
        ax.plot(g.index.to_timestamp() + pd.Timedelta(days=45), g / 1000, lw=1.3, ls="--",
                color="#8c8c8c" if model == "seasonal_naive" else MODEL_COLORS[model],
                label=f"{model} (1 quarter ahead)")
    ax.set(title="Gothenburg TEU: one-quarter-ahead backtest forecasts vs actual", ylabel="Thousand TEU")
    ax.legend(frameon=False, loc="lower left")
    return _finish(fig, ax, "baselines_h1_teu")


def fan_chart(forecasts, model="lgbm_ets", history_from="2019Q1"):
    """Next four quarters from the latest origin, with 80% conformal intervals, for TEU and total."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, s, unit, div in zip(axes, ["teu", "total"], ["Thousand TEU", "Million tonnes"], [1000, 1000]):
        f = forecasts[(forecasts["series"] == s) & (forecasts["model"] == model)]
        origin = f["origin"].max()
        fut = f[f["origin"] == origin].sort_values("target")
        hist = (f.drop_duplicates("target").dropna(subset=["actual"]).set_index("target")["actual"]
                 .sort_index().loc[pd.Period(history_from):])
        mid = lambda idx: idx.to_timestamp() + pd.Timedelta(days=45)
        ax.plot(mid(hist.index), hist / div, color="black", lw=2, label="Actual")
        x = mid(pd.PeriodIndex(fut["target"]))
        # join the forecast line to the last actual so the fan starts from known data
        xj = [mid(pd.PeriodIndex([origin]))[0], *x]
        last = hist.get(origin, float("nan")) / div
        ax.plot(xj, [last, *(fut["forecast"] / div)], color=MODEL_COLORS[model], lw=2, marker="o",
                label=f"Forecast ({model})")
        ax.fill_between(xj, [last, *(fut["lower"] / div)], [last, *(fut["upper"] / div)],
                        color=MODEL_COLORS[model], alpha=0.2, label="80% interval")
        ax.set(title={"teu": "Containers (TEU)", "total": "All cargo (tonnes)"}[s] + f": forecast from {origin}",
               ylabel=unit)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, loc="lower left")
    fig.text(0.99, 0.01, "Intervals: rolling conformal on backtest errors", ha="right", fontsize=8, color="grey")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "forecast_fan_teu_total.png", dpi=150)
    return fig
