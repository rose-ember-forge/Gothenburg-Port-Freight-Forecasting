import numpy as np
import pandas as pd
import pytest

from portfreight.data import load_panel
from portfreight.global_model import backtest_global, grid
from portfreight.intervals import add_intervals, conformal_quantile, coverage
from portfreight.reconcile import ORDER, PARTS, reconcile, shrink_cov

ORIGIN = pd.Period("2015Q2")


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def test_global_model_ignores_the_future(panel):
    """Scrambling every value after the origin must not change the forecasts made at the origin."""
    scrambled = panel.copy()
    future = scrambled["quarter"] > ORIGIN
    scrambled.loc[future, "value"] = scrambled.loc[future, "value"] * 3 + 7
    a = backtest_global(panel, "teu", origins=[ORIGIN])
    b = backtest_global(scrambled, "teu", origins=[ORIGIN])
    pd.testing.assert_series_equal(a["forecast"], b["forecast"])
    assert (a["target"] == a["origin"] + a["h"]).all() and set(a["h"]) == {1, 2, 3, 4}


def test_seasonal_naive_from_grid_is_last_year(panel):
    fc = backtest_global(panel, "total", origins=[ORIGIN]).query("port == 'SE_2SEGOT' and model == 'seasonal_naive'")
    y = grid(panel, "total")["SE_2SEGOT"]
    for r in fc.itertuples():
        assert r.forecast == pytest.approx(y[r.target - 4])


def test_cargo_gaps_are_zero_filled(panel):
    dry = grid(panel, "dry_bulk")["SE_2SEGOT"]
    assert dry[pd.Period("2018Q1")] == 0 and dry.loc["1997Q1":"2026Q2"].notna().all()


def _base(n_origins=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, origin in enumerate(pd.period_range("2010Q1", periods=n_origins, freq="Q")):
        for h in (1, 2):
            parts = rng.uniform(10, 100, len(PARTS))
            actual = dict(zip(ORDER, [parts.sum(), *parts]))
            for s in ORDER:
                rows.append((origin, origin + h, h, s, actual[s], actual[s] * rng.uniform(0.8, 1.2)))
    return pd.DataFrame(rows, columns=["origin", "target", "h", "series", "actual", "forecast"])


def test_reconciled_forecasts_add_up():
    rec = reconcile(_base())
    wide = rec.pivot_table(index=["model", "origin", "h"], columns="series", values="forecast")
    assert np.allclose(wide["total"], wide[PARTS].sum(axis=1))
    assert set(rec["model"]) == {"bottom_up", "ols", "mint"}


def test_bottom_up_keeps_the_part_forecasts():
    base = _base()
    rec = reconcile(base).query("model == 'bottom_up' and series != 'total'")
    merged = rec.merge(base, on=["origin", "target", "h", "series"], suffixes=("", "_base"))
    assert np.allclose(merged["forecast"], merged["forecast_base"])


def test_shrink_cov_is_positive_definite():
    E = np.random.default_rng(1).normal(size=(15, 6))
    assert np.all(np.linalg.eigvalsh(shrink_cov(E)) > 0)


def test_conformal_quantile_rank():
    assert conformal_quantile(np.arange(1, 10.0), 0.8) == 8  # ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(np.array([1.0, 2.0]), 0.8) == np.inf


def test_intervals_use_only_past_errors_and_coverage():
    q = pd.period_range("2000Q1", periods=40, freq="Q")
    fc = pd.DataFrame({"series": "x", "model": "m", "origin": q, "target": q + 1, "h": 1,
                       "actual": 100.0, "forecast": 100.0})
    fc.loc[30:, "forecast"] = 50.0  # big errors late on must not widen earlier intervals
    out = add_intervals(fc)
    assert out.loc[:10, "lower"].isna().all()  # fewer than 12 past errors: no interval
    early = out.loc[12:28]
    assert np.allclose(early["lower"], 100) and np.allclose(early["upper"], 100)
    cov = coverage(out)
    inside = ((out["actual"] >= out["lower"]) & (out["actual"] <= out["upper"]))[out["lower"].notna()]
    assert cov["coverage"].iat[0] == pytest.approx(inside.mean())


def test_only_forecasts_from_quarters_the_port_reported(panel):
    fc = backtest_global(panel, "teu", origins=[pd.Period("2026Q3")])
    assert "SE_2SEGOT" not in set(fc["port"])  # Gothenburg has no 2026Q3 data yet


def test_interval_window_forgets_old_errors():
    q = pd.period_range("1990Q1", periods=80, freq="Q")
    fc = pd.DataFrame({"series": "x", "model": "m", "origin": q, "target": q + 1, "h": 1,
                       "actual": 100.0, "forecast": 100.0})
    fc.loc[:20, "forecast"] = 10.0  # huge early errors
    out = add_intervals(fc)
    assert np.isclose(out["lower"].iat[-1], 100)  # last 40 errors are all zero
