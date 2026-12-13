"""Download Eurostat quarterly port tables and build one tidy panel.

Panel columns: port, port_name, quarter (pandas Period), series, value, flag.
Tonnes are in thousand tonnes; teu is in TEU.
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW, PROCESSED = ROOT / "data/raw", ROOT / "data/processed"
PANEL_PATH = PROCESSED / "panel.parquet"
API = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/{code}?format=SDMX-CSV&compressed=true"

TONNE_TABLE = "mar_go_qmc"
# Container TEU by port comes in 2-year files; c1999 holds the earliest years.
TEU_TABLES = ["mar_go_qm_c1999", "mar_go_qm_c2002", "mar_go_qm_c2004"] + [
    f"mar_go_qm_c{y}" for y in range(2006, 2027, 2)
]

# Eurostat port code -> readable name, for every code we read.
PORTS = {
    "SE_2SEGOT": "Gothenburg",
    "DK_0DKAAR": "Aarhus",
    "DK_0DKCPH": "Copenhagen",
    "SE_1SEMMA": "Malmo",  # stops after 2020Q4 in Eurostat; kept as its own port
    "SE_1SEHEL": "Helsingborg",
    "SE_1SEGVX": "Gavle",
    "NO_0NOOSL": "Oslo",
    "SE_1SETRG": "Trelleborg",
    "SE_1SESTO": "Stockholm",
    "SE_1SENYN": "Nynashamn",  # Norvik's port; stops after 2009 in Eurostat
    "PL_0PLGDY": "Gdynia",
    "PL_0PLGDN": "Gdansk",
    "DE_1DEHAM": "Hamburg",
    "DE_1DEBRV": "Bremerhaven",
    "DE_1DEBRE": "Bremen",
    "NL_0NLRTM": "Rotterdam",
    "BE_0BEANR": "Antwerp",
    "BE_0BEZEE": "Zeebrugge",
    "BE_0BE003": "Antwerp-Bruges",
    "FI_0FIHEL": "Helsinki",
    "FI_0FIKTK": "Kotka",
    "FI_0FIHMN": "Hamina",
    "FI_0FI002": "HaminaKotka",
}

# Ports that later merged: old code -> merged code. Old values are summed into the merged port,
# so the merged series runs back to 1997 without a jump at the merger.
MERGERS = {
    "BE_0BEANR": "BE_0BE003",  # Antwerp + Zeebrugge became Antwerp-Bruges in 2022
    "BE_0BEZEE": "BE_0BE003",
    "FI_0FIKTK": "FI_0FI002",  # Kotka + Hamina became HaminaKotka in 2011
    "FI_0FIHMN": "FI_0FI002",
}

# Series that are known to end early, so tests and plots don't mistake them for bugs.
KNOWN_ENDS = {"SE_1SEMMA": pd.Period("2020Q4"), "SE_1SENYN": pd.Period("2009Q4")}

CARGO_SERIES = {"TOTAL": "total", "LBK": "liquid_bulk", "DBK": "dry_bulk", "LCNT": "containers_t",
                "RO_TOT": "roro_t", "OTH": "other_t"}  # UNK (pre-2000 German ports only) is dropped
SERIES = list(CARGO_SERIES.values()) + ["teu"]


def download(code: str) -> Path:
    """Save a Eurostat table as gzipped SDMX-CSV in data/raw; skip it if already there."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{code}.csv.gz"
    if not path.exists():
        print(f"downloading {code} ...")
        r = requests.get(API.format(code=code), timeout=900)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def read_raw(code: str, **filters) -> pd.DataFrame:
    """Quarterly rows of one raw table for our ports, after filtering columns to values."""
    df = pd.read_csv(download(code), low_memory=False)
    df = df[df["rep_mar"].isin(PORTS) & (df["freq"] == "Q")]
    for col, val in filters.items():
        df = df[df[col] == val]
    return df


def load_tonnes() -> pd.DataFrame:
    df = read_raw(TONNE_TABLE, direct="TOTAL", unit="THS_T")
    df = df[df["cargo"].isin(CARGO_SERIES)]
    return df.assign(series=df["cargo"].map(CARGO_SERIES))


def load_teu() -> pd.DataFrame:
    df = pd.concat([read_raw(c, direct="TOTAL", cargo="TOTAL", loadstat="TOTAL", par_mar="TOTAL")
                    for c in TEU_TABLES])
    # The 2-year files can overlap; the newer file wins.
    return df.drop_duplicates(["rep_mar", "TIME_PERIOD"], keep="last").assign(series="teu")


def build_panel() -> pd.DataFrame:
    raw = pd.concat([load_tonnes(), load_teu()]).dropna(subset=["OBS_VALUE"])
    raw = raw.assign(
        port=raw["rep_mar"].replace(MERGERS),
        quarter=pd.PeriodIndex(raw["TIME_PERIOD"].str.replace("-", ""), freq="Q"),
        flag=raw["OBS_FLAG"].astype("string").fillna(""),
    )
    panel = (raw.groupby(["port", "quarter", "series"], as_index=False)
                .agg(value=("OBS_VALUE", "sum"), flag=("flag", lambda f: ",".join(sorted(set(f) - {""})))))
    panel["port_name"] = panel["port"].map(PORTS)
    return panel[["port", "port_name", "quarter", "series", "value", "flag"]].sort_values(
        ["port", "series", "quarter"], ignore_index=True)


def load_panel() -> pd.DataFrame:
    """Read the saved panel, building it first if it doesn't exist yet."""
    if not PANEL_PATH.exists():
        save_panel()
    return pd.read_parquet(PANEL_PATH)


def save_panel() -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    build_panel().to_parquet(PANEL_PATH, index=False)
    return PANEL_PATH


if __name__ == "__main__":
    print("saved", save_panel())
