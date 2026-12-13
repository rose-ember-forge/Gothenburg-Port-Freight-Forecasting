"""Known disruptions (data/events.csv) and quarterly dummy flags built from them."""
import pandas as pd

from portfreight.data import ROOT

EVENTS_PATH = ROOT / "data/events.csv"


def load_events() -> pd.DataFrame:
    return pd.read_csv(EVENTS_PATH, parse_dates=["start", "end"])


def quarter_flags(quarters: pd.PeriodIndex, port: str, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """One 0/1 column per event: 1 if the event overlaps that quarter and applies to `port`."""
    events = load_events() if events is None else events
    out = pd.DataFrame(index=quarters)
    for e in events.itertuples():
        if e.ports not in ("all", port):
            continue
        in_event = (quarters.end_time >= e.start) & (quarters.start_time <= e.end)
        out[e.event] = in_event.astype(int)
    return out
