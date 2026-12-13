import pandas as pd
import pytest

from portfreight.data import KNOWN_ENDS, SERIES, load_panel
from portfreight.events import load_events, quarter_flags

GOT = "SE_2SEGOT"
GOT_LAST = pd.Period("2026Q2")
# Quarters Eurostat simply doesn't report for Gothenburg dry bulk (checked in milestone 1).
GOT_DRY_BULK_GAPS = {pd.Period(q) for q in ["2001Q1", "2009Q1", "2011Q1", "2013Q2", "2018Q1"]}
TONNES_PER_TEU = (4, 20)  # plausible gross cargo weight per TEU, empties included


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def test_keys_unique(panel):
    assert not panel.duplicated(["port", "quarter", "series"]).any()


def test_values_non_negative(panel):
    assert (panel["value"] >= 0).all()


@pytest.mark.parametrize("series", SERIES)
def test_gothenburg_complete(panel, series):
    got = set(panel.query("port == @GOT and series == @series")["quarter"])
    expected = set(pd.period_range("1997Q1", GOT_LAST, freq="Q"))
    gaps = GOT_DRY_BULK_GAPS if series == "dry_bulk" else set()
    assert expected - got == gaps


@pytest.mark.parametrize("port", ["BE_0BE003", "FI_0FI002"])
def test_merged_ports_continuous(panel, port):
    for series in ["total", "teu"]:
        q = panel.query("port == @port and series == @series")["quarter"]
        assert q.min() == pd.Period("1997Q1")
        assert len(q) == len(pd.period_range(q.min(), q.max(), freq="Q")), f"{port} {series} has gaps"


def test_merger_has_no_level_jump(panel):
    # Antwerp+Zeebrugge (2021) vs Antwerp-Bruges (2022): within 20% means the old ports were summed.
    s = panel.query("port == 'BE_0BE003' and series == 'total'").set_index("quarter")["value"]
    y2021 = s[s.index.year == 2021].sum()
    y2022 = s[s.index.year == 2022].sum()
    assert 0.8 < y2022 / y2021 < 1.2


@pytest.mark.parametrize("port,last", KNOWN_ENDS.items())
def test_known_series_ends(panel, port, last):
    assert panel.query("port == @port")["quarter"].max() == last


def test_tonnes_per_teu_plausible(panel):
    wide = panel.pivot_table(index=["port_name", "quarter"], columns="series", values="value")
    ratio = (wide["containers_t"] * 1000 / wide["teu"]).dropna()
    ratio = ratio[wide.loc[ratio.index, "teu"] > 1000]  # tiny volumes give noisy ratios
    outliers = ratio[(ratio < TONNES_PER_TEU[0]) | (ratio > TONNES_PER_TEU[1])]
    if len(outliers):
        print("\ntonnes/TEU outliers:\n", outliers.round(1).to_string())
    assert len(outliers) / len(ratio) < 0.05


def test_event_flags():
    q = pd.period_range("2016Q1", "2017Q4", freq="Q")
    flags = quarter_flags(q, GOT)
    assert flags.loc[pd.Period("2017Q2"), "apmt_lockout_2017"] == 1
    assert flags["apmt_lockout_2017"].sum() == 1
    assert "port_strike_2025" in flags and flags["port_strike_2025"].sum() == 0
    assert "apmt_conflict_2016_17" not in quarter_flags(q, "DK_0DKAAR")
    assert set(load_events()["use"]) <= {"model", "test"}
