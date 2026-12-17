import numpy as np
import pandas as pd

from portfreight.backtest import backtest, dm_test, mase_scale, metrics, seasonal_naive

Q = pd.period_range("2000Q1", "2012Q4", freq="Q")
Y = pd.Series(100 + np.arange(len(Q)) + 10 * (Q.quarter == 3), index=Q, dtype=float)
FLAGS = pd.DataFrame(index=pd.period_range("2000Q1", "2013Q4", freq="Q"))


def test_no_leakage_and_horizons():
    seen = []

    def spy(y, h, *_):
        seen.append(y.index.max())
        return np.repeat(y.iat[-1], h)

    fc = backtest(Y, {"spy": (spy, None)}, first_origin=pd.Period("2010Q4"), flags=FLAGS)
    # every forecast is for a quarter strictly after the last training quarter
    assert (fc["target"] > fc["origin"]).all()
    assert (fc["target"] == fc["origin"] + fc["h"]).all()
    assert seen == list(Q[(Q >= pd.Period("2010Q4")) & (Q < Q.max())])
    assert set(fc["h"]) == {1, 2, 3, 4}
    # the last origin can only score h=1 because the data ends
    assert fc.loc[fc["origin"] == Q[-2], "h"].tolist() == [1]


def test_seasonal_naive_repeats_last_year():
    y = pd.Series([1.0, 2, 3, 4, 5, 6, 7, 8])
    assert seasonal_naive(y, 4).tolist() == [5, 6, 7, 8]


def test_seasonal_naive_is_exact_on_pure_seasonal_series():
    y = pd.Series(np.tile([10.0, 20, 30, 40], 12), index=Q[:48])
    m = metrics(backtest(y, {"seasonal_naive": (seasonal_naive, None)},
                         first_origin=Q[20], flags=FLAGS), y)
    assert np.allclose(m["mae"], 0)


def test_mase_scale_is_mean_abs_seasonal_diff():
    y = pd.Series([1.0, 2, 3, 4, 3, 2, 5, 4], index=Q[:8])
    assert mase_scale(y).iat[-1] == np.mean([2, 0, 2, 0])


def test_dm_detects_clearly_better_model():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 2, 60)
    stat, p = dm_test(base * 0.3, base, h=1)
    assert stat < 0 and p < 0.01
    assert np.isnan(dm_test(base, base, h=1)[0])  # identical errors: no test
