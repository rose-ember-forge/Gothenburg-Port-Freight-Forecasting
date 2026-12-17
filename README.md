# Gothenburg Port Freight Forecasting

Forecasting quarterly freight volumes at the Port of Gothenburg, Scandinavia's largest port, using
Eurostat maritime statistics from 1997 onwards, with Nordic and North Sea rival ports as context.

**Status:** data pipeline, exploration, baselines and a global LightGBM model with reconciliation and
prediction intervals done. Next: models with economic drivers.

**Baseline result:** for container volumes (TEU) no baseline model beats "same quarter last year" significantly. For total tonnes, ETS and SARIMA cut one-quarter-ahead error by about a third (Diebold-Mariano p < 0.001). See [reports/baselines_summary.md](reports/baselines_summary.md).

**Global model result:** a LightGBM model trained on all 19 ports beats seasonal naive one quarter ahead at every
port (median error ratio 0.70 for TEU), but for Gothenburg it doesn't beat ETS/SARIMA. A LightGBM + ETS ensemble gives
the best one-quarter-ahead total tonnage forecast. Bottom-up reconciliation makes the cargo forecasts add up and
improves the total; rolling conformal 80% intervals cover 76-93% of outcomes.
See [reports/global_model_summary.md](reports/global_model_summary.md).

![Forecast with 80% intervals](notebooks/figures/forecast_fan_teu_total.png)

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
src/portfreight/   data.py (download + tidy panel), events.py, plots.py, backtest.py (baselines),
                   global_model.py (LightGBM), reconcile.py, intervals.py, compare.py
src/eurostat_check.py   coverage check of the raw tables
tests/             data quality tests
notebooks/         01_exploration.ipynb, 02_baselines.ipynb, 03_global_model.ipynb and figures/
reports/           baselines_summary.md, global_model_summary.md
data/              raw/ (downloaded, not committed), processed/panel.parquet, events.csv
```

## Run it

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/portfreight/data.py  # downloads ~120 MB from Eurostat and builds the panel
pytest
cd src
python -m portfreight.backtest       # ~5 min: baseline backtest
python -m portfreight.global_model   # ~3 min: LightGBM backtest across all ports
python -m portfreight.compare        # reconciliation, intervals, metrics, report
```
