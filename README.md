# Streaming Anomaly Detection

An anomaly detector for sensor data that reads **one value at a time** and never stores the whole stream. Constant-time sliding-window statistics (monotonic deques and running sums) feed a small autoencoder. A min-heap reservoir sampler keeps a representative sample of the unbounded stream so the model can be retrained and the alert threshold kept up to date in bounded memory.

It is tested on simulated streams with exact fault labels and on real industrial sensor data from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB).

![NAB machine temperature](figures/nab_machine_temperature.png)

## Results at a glance

| | Autoencoder + reservoir retraining | Autoencoder, trained once | Rolling z-score | Static z-score |
|---|---|---|---|---|
| **Simulated streams** (10 held-out streams, 150 faults): recall | **0.99** | 0.77 | 0.65 | 0.50 |
| precision | 0.90 | 0.93 | **0.99** | 0.90 |
| F1 | **0.94** | 0.84 | 0.78 | 0.64 |
| **NAB machine temperature** (3 scored failures): detected | **3 / 3** | 2 / 3 | 3 / 3 | 2 / 3 |
| false alerts | 5 | 3 | 35 | **0** |
| **NAB ambient temperature** (2 failures): detected | 0 / 2 | 0 / 2 | 2 / 2 | 2 / 2 |
| false alerts | 0 | 0 | 27 | 6 |

* Processing cost: about **83 µs per reading** in pure Python/NumPy on one CPU core, including the periodic retraining.
* Sliding-window max/min stays at about **0.27 µs per update** whatever the window size, while recomputing `max()` over a 2,048-reading window takes 19 µs.

The detector is strongest on simulated faults and on the machine-temperature series. On the hourly ambient-temperature series it raises no alerts at the default threshold. That limitation is discussed [below](#limitations).

## How it works

```
reading x_t ──► short window (1 h) ─┐   O(1) mean, std     (running sums)
            └─► long window (1 day) ┴─► O(1) min, max      (monotonic deques)
                                        │
                                        ▼
                         10 window features (level, deviation from daily mean,
                         log short-term std, ranges, slope)
                                        │
                     ┌──────────────────┴───────────────────┐
                     ▼                                      ▼
          autoencoder reconstruction error        feature reservoir (min-heap, k=2,000)
                     │                                      │  only normal-looking vectors
                     ▼                                      │
          smoothed score > threshold? ──► ALERT              └─► weekly retrain of the autoencoder
                     ▲
          threshold = median + 3.5·MAD of log scores,
          from a score reservoir (min-heap, k=3,000)
```

1. **Sliding windows** (`src/streamad/structures.py`). `SlidingWindow` keeps a running sum and sum of squares for mean and standard deviation, and two `MonotonicDeque`s for the window max and min. A monotonic deque only holds values that could still become the max, so every reading is pushed and popped at most once: **amortised O(1)** per update.
2. **Features** (`src/streamad/detector.py`). Ten numbers per reading from a 1-hour and a 1-day window: the value, the daily mean, the deviation from it, the short-minus-long mean, the log of the short-term std (this is what catches a *stuck* sensor, whose std drops to zero), the long-term std, the short-term range, the distance to the daily max and min, and the hourly slope.
3. **Autoencoder** (`src/streamad/autoencoder.py`). A 10 → 16 → 3 → 16 → 10 dense network with tanh layers, 461 parameters, written directly in NumPy with Adam. It learns to compress normal feature vectors. The reconstruction error is the anomaly score.
4. **Reservoir sampling.** `ReservoirSampler` gives every reading a random key `u^(1/w)` and keeps the `k` largest keys in a **min-heap**, so a new reading only has to beat the root (O(1) to reject, O(log k) to insert). With `w = 1` every reading so far is kept with equal probability `k/n`; with `w = e^(λt)` recent readings are favoured so the sample follows slow drift.
   * The **feature reservoir** is the training set. Only vectors that scored below the threshold go in, and the autoencoder is refreshed on it every week of data.
   * The **score reservoir** sets the threshold. A plain 99th percentile broke down once real anomalies made up a few percent of recent scores, so the threshold is a robust median + 3.5 × MAD on log scores, computed from the reservoir.
5. **Alerts.** The score is averaged over 6 readings, an alert fires when it crosses the threshold, and further alerts are muted for one day.

![Reservoir sampling](figures/reservoir_sampling.png)
![Window max complexity](figures/window_max_complexity.png)

## Evaluation

### Simulated sensor streams (exact labels)

`src/streamad/synthetic.py` simulates 60 days of 5-minute readings from a temperature sensor (a daily cycle, AR(1) noise, slow drift) and injects 15 faults per stream, three of each kind: **spike**, **level shift**, **noise burst**, **stuck sensor** and **slow ramp**. A fault counts as caught if an alert lands between its start and 3 hours after its end. Every alert outside those windows is a false alert.

Thresholds for all four methods were chosen on streams with seeds 0 to 2. The numbers above are from 10 different streams (seeds 10 to 19) that were not used for tuning.

![Simulated stream](figures/synthetic_stream.png)
![Detection by fault type](figures/synthetic_by_fault_type.png)

* Z-scores can't see a **stuck sensor** at all, because a frozen reading is perfectly normal in level. The log-std feature lets the autoencoder catch all 30.
* **Retraining from the reservoir** lifts recall from 0.77 to 0.99. The model trained once on the first week slowly falls out of date as the simulated sensor drifts.

### NAB real sensor data

Two series from NAB's `realKnownCause` set, with NAB's labelled failure windows. Following NAB, the first 15% of each series is a probationary period, used here as warm-up for training, and windows inside it are not scored. The same detector settings are used, with the windows rescaled for the hourly ambient series.

**Machine temperature** (an industrial machine, 5-minute readings). The autoencoder catches all three scored failures, including the catastrophic failure in February. It alerted at 96% of the way through that window, which is late. It raised 5 false alerts over about 9 weeks, most of them on sharp dips that look much like the labelled ones. The rolling z-score also catches all three but with 35 false alerts. The static z-score has no false alerts but misses the January failure.

**Ambient temperature** (an office, hourly readings). Here both autoencoder variants raised no alerts, and the simple z-scores caught both events with 6 and 27 false alerts. See below.

## Limitations

* **Threshold sensitivity on real data.** With hourly data and few readings per window, the log-score distribution is wide and median + 3.5·MAD sits above the score of both ambient-temperature failures. Lowering it helps here: at 3·MAD the detector catches 1 of 2 failures and at 2.5·MAD both, with no false alerts in either case. The 3.5 setting was fixed on the simulated data before looking at NAB, so the table reports that and not the setting that happens to suit this series. A practical fix would be to calibrate `mad_k` per sensor on a short labelled history.
* **Not the official NAB score.** The scoring here counts detected windows and false alerts. NAB's own scorer also rewards early detection with a sigmoid and is not reproduced.
* **"Running percentiles in O(1)".** The monotonic deques give the window **min and max** (the 0th and 100th percentiles) in amortised O(1). The median and MAD used for the threshold come from the reservoir and cost O(k), so they are recomputed every 50 readings, not on every reading.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                 # 15 tests: deque vs brute force, reservoir uniformity, AE, detector
python scripts/run_experiments.py   # ~30 s, writes results/metrics.json
python scripts/make_figures.py      # writes figures/
```

Use the detector on your own stream:

```python
from streamad import DetectorConfig, StreamingDetector

det = StreamingDetector(DetectorConfig(warmup=2000))
for x in sensor_readings:          # any iterable, even an endless generator
    if det.update(x):
        print("anomaly at step", det.t)
```

## Repository layout

```
src/streamad/
  structures.py     MonotonicDeque, SlidingWindow, ReservoirSampler
  autoencoder.py    NumPy autoencoder (Adam, MSE)
  detector.py       StreamingDetector: features, scoring, threshold, retraining
  synthetic.py      simulated sensor with labelled faults
  evaluate.py       NAB loader, z-score baselines, event-level scoring
scripts/            run_experiments.py, make_figures.py
tests/              pytest suite
data/raw/           NAB series and labels (MIT licence)
results/            metrics.json (summary) and raw_results.json (traces for figures)
figures/            README figures
```

## Data and licence

NAB data © Numenta, MIT licence, see `data/raw/NAB_LICENSE.txt`. Code in this repository is MIT licensed.
