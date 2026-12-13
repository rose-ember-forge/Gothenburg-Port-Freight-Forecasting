# Gothenburg Port Freight Forecasting

Forecasting quarterly freight volumes at the Port of Gothenburg, Scandinavia's largest port, using
Eurostat maritime statistics from 1997 onwards, with Nordic and North Sea rival ports as context.

**Status:** data pipeline and exploration done; forecasting baselines next.

![Gothenburg TEU vs Nordic ports](notebooks/figures/teu_vs_nordic_rivals.png)

## Data

- Eurostat `mar_go_qmc`: tonnes handled per main port and quarter, by cargo type
- Eurostat `mar_go_qm_c*`: containers (TEU) per main port and quarter
- `data/events.csv`: known disruptions (2016-17 APM Terminals conflict, 2025 port strike, COVID, supply chain crunch)

Port mergers are joined so series run back to 1997: Antwerp + Zeebrugge = Antwerp-Bruges (2022),
Kotka + Hamina = HaminaKotka (2011). Malmo (after 2020) and Nynashamn/Norvik (after 2009) are not
reported by Eurostat.

## Project layout

```
src/portfreight/   data.py (download + tidy panel), events.py, plots.py
src/eurostat_check.py   coverage check of the raw tables
tests/             data quality tests
notebooks/         01_exploration.ipynb and figures/
data/              raw/ (downloaded, not committed), processed/panel.parquet, events.csv
```

## Run it

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/portfreight/data.py  # downloads ~120 MB from Eurostat and builds the panel
pytest
```
