"""Milestone 1: download Eurostat quarterly port tables and check data coverage.

Run from the project root:  .venv/Scripts/python src/eurostat_check.py
Outputs: data/raw/*.csv.gz, data/processed/coverage.csv, notebooks/figures/segot_overview.png
"""

import matplotlib.pyplot as plt
import pandas as pd

from portfreight.data import PORTS, PROCESSED, ROOT, TEU_TABLES, download, read_raw

FIGURES = ROOT / "notebooks/figures"
CARGO_NAMES = {"TOTAL": "all cargo", "LBK": "liquid bulk", "DBK": "dry bulk",
               "LCNT": "large containers", "RO_TOT": "ro-ro units", "OTH": "other cargo", "UNK": "unknown"}


def coverage(df: pd.DataFrame, series_col: str, unit: str) -> pd.DataFrame:
    """One row per (port, series): first/last quarter, missing quarters in between, flags."""
    rows = []
    for (port, series), g in df.groupby(["rep_mar", series_col]):
        has = g.dropna(subset=["OBS_VALUE"])
        if has.empty:
            continue
        q = pd.PeriodIndex(has["TIME_PERIOD"].str.replace("-", ""), freq="Q")
        expected = pd.period_range(q.min(), q.max(), freq="Q")
        rows.append({
            "port_code": port, "port": PORTS[port], "series": CARGO_NAMES.get(series, series), "unit": unit,
            "first_quarter": str(q.min()), "last_quarter": str(q.max()),
            "n_quarters": q.nunique(), "missing_quarters": len(expected) - q.nunique(),
            "flagged_values": int(g["OBS_FLAG"].notna().sum()),
            "confidential_values": int(g["CONF_STATUS"].notna().sum()),
        })
    return pd.DataFrame(rows)


def main():
    for d in (PROCESSED, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    tonnes = read_raw("mar_go_qmc", direct="TOTAL")
    teu = pd.concat([read_raw(c, direct="TOTAL", cargo="TOTAL", loadstat="TOTAL", par_mar="TOTAL") for c in TEU_TABLES])
    # The 2-year files can overlap; keep one value per port and quarter.
    teu = teu.drop_duplicates(["rep_mar", "TIME_PERIOD"], keep="last")
    download("mar_go_qm_se")  # kept raw for later ro-ro detail work; not part of this coverage check

    cov = pd.concat([coverage(tonnes, "cargo", "THS_T"), coverage(teu, "unit", "TEU")])
    cov.to_csv(PROCESSED / "coverage.csv", index=False)
    print(cov.to_string(index=False))

    # Chart: Gothenburg quarterly TEU with the two labour disputes marked.
    s = teu[teu["rep_mar"] == "SE_2SEGOT"].assign(
        q=lambda d: pd.PeriodIndex(d["TIME_PERIOD"].str.replace("-", ""), freq="Q").to_timestamp()
    ).sort_values("q")
    assert not s.empty, "no Gothenburg TEU rows found"
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(s["q"], s["OBS_VALUE"] / 1000, color="#1f4e79", lw=1.6)
    ax.axvspan(pd.Timestamp("2016-04-01"), pd.Timestamp("2017-12-31"), color="#c0504d", alpha=0.15,
               label="2016-17 port labour conflict")
    ax.axvspan(pd.Timestamp("2025-04-01"), pd.Timestamp("2025-06-30"), color="#e69f00", alpha=0.35,
               label="Q2 2025 strike")
    ax.set(title="Port of Gothenburg: containers handled per quarter",
           ylabel="Thousand TEU", xlabel=None)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    ax.text(1, -0.12, "Source: Eurostat mar_go_qm_c* tables", transform=ax.transAxes, ha="right",
            fontsize=8, color="grey")
    fig.tight_layout()
    fig.savefig(FIGURES / "segot_overview.png", dpi=150)
    print("chart saved")


if __name__ == "__main__":
    main()
