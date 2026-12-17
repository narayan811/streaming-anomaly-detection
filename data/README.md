# Data

`raw/` holds two real sensor series from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), copied unchanged from `data/realKnownCause/`, plus their labelled anomaly windows from `labels/combined_windows.json`. NAB is MIT licensed (see `raw/NAB_LICENSE.txt`).

| File | Readings | Interval | Labelled failures |
|---|---|---|---|
| `machine_temperature_system_failure.csv` | 22,695 | 5 min | 4 (one is a planned shutdown, the rest are failures; the last is a catastrophic failure) |
| `ambient_temperature_system_failure.csv` | 7,267 | 1 hour | 2 |

The synthetic streams with exact labels are generated in code (`src/streamad/synthetic.py`), so they are not stored here.
