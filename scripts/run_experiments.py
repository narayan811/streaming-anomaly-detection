"""Run every experiment and write results/ and figures/.

    python scripts/run_experiments.py

1. Data-structure benchmark: monotonic deque vs brute-force window max.
2. Reservoir check: uniform vs recency-weighted sampling.
3. Synthetic streams: tune thresholds on seeds 0-2, report on held-out seeds 10-19.
4. NAB real sensor data: same settings, NAB's 15% probationary period as warm-up.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamad.detector import DetectorConfig, StreamingDetector  # noqa: E402
from streamad.evaluate import load_nab, rolling_zscore, score_events, static_zscore  # noqa: E402
from streamad.structures import MonotonicDeque, ReservoirSampler  # noqa: E402
from streamad.synthetic import KINDS, make_stream  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
TUNE_SEEDS = [0, 1, 2]
TEST_SEEDS = list(range(10, 20))
WARMUP = 2016


def bench_structures():
    rng = np.random.default_rng(0)
    xs = rng.normal(size=20_000).tolist()
    rows = []
    for w in [8, 32, 128, 512, 2048]:
        dq = MonotonicDeque(w, "max")
        t = time.perf_counter()
        for x in xs:
            dq.push(x)
        t_dq = (time.perf_counter() - t) / len(xs) * 1e6
        buf: deque = deque(maxlen=w)
        t = time.perf_counter()
        for x in xs:
            buf.append(x)
            max(buf)
        t_bf = (time.perf_counter() - t) / len(xs) * 1e6
        rows.append({"window": w, "deque_us": t_dq, "brute_force_us": t_bf})
    return rows


def reservoir_check():
    n, k, runs = 10_000, 200, 300
    uni, rec = [], []
    for s in range(runs):
        r = ReservoirSampler(k, seed=s)
        r.extend(range(n))
        uni += r.items()
        r = ReservoirSampler(k, decay=3e-4, seed=s)
        r.extend(range(n))
        rec += r.items()
    return {"n": n, "k": k, "runs": runs, "uniform": uni, "recency": rec}


def eval_methods(values, windows, warm, cfg, base_k):
    out = {}
    det = StreamingDetector(cfg)
    t = time.perf_counter()
    tr = det.run(values)
    us = (time.perf_counter() - t) / len(values) * 1e6
    out["Autoencoder + reservoir retraining"] = (score_events(tr.alerts, windows, warm), tr.alerts)
    tr0 = StreamingDetector(replace(cfg, retrain_every=0)).run(values)
    out["Autoencoder, trained once"] = (score_events(tr0.alerts, windows, warm), tr0.alerts)
    a = rolling_zscore(values, warm, window=cfg.long_window, k=base_k["rolling"], cooldown=cfg.cooldown)
    out["Rolling z-score"] = (score_events(a, windows, warm), a)
    a = static_zscore(values, warm, k=base_k["static"], cooldown=cfg.cooldown)
    out["Static z-score"] = (score_events(a, windows, warm), a)
    return out, tr, us


def summarise(results):
    det = sum(r.detected for r in results)
    ev = sum(r.n_events for r in results)
    al = sum(r.n_alerts for r in results)
    fa = sum(r.false_alerts for r in results)
    rec = det / ev
    prec = (al - fa) / al if al else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"events": ev, "detected": det, "alerts": al, "false_alerts": fa,
            "recall": round(rec, 3), "precision": round(prec, 3), "f1": round(f1, 3)}


def tune_baselines():
    streams = [make_stream(seed=s, warmup=WARMUP) for s in TUNE_SEEDS]
    best = {}
    for name, fn in [("static", static_zscore), ("rolling", rolling_zscore)]:
        scores = {}
        for k in [2.5, 3.0, 3.5, 4.0, 5.0]:
            res = [score_events(fn(st.values, WARMUP, k=k), st.windows, WARMUP) for st in streams]
            scores[k] = summarise(res)["f1"]
        best[name] = max(scores, key=scores.get)
    return best


def main():
    out = {}
    print("benchmarking structures ...")
    out["bench"] = bench_structures()
    out["reservoir"] = reservoir_check()

    print("tuning baselines on seeds", TUNE_SEEDS)
    base_k = tune_baselines()
    out["baseline_k"] = base_k

    print("synthetic held-out seeds", TEST_SEEDS)
    cfg = DetectorConfig(warmup=WARMUP)
    per_method: dict = {}
    by_kind = {m: Counter() for m in ["Autoencoder + reservoir retraining", "Rolling z-score", "Static z-score",
                                      "Autoencoder, trained once"]}
    tot_kind = Counter()
    lat = []
    for s in TEST_SEEDS:
        st = make_stream(seed=s, warmup=WARMUP)
        res, tr, us = eval_methods(st.values, st.windows, WARMUP, cfg, base_k)
        lat.append(us)
        for m, (r, _) in res.items():
            per_method.setdefault(m, []).append(r)
            for kind, h in zip(st.kinds, r.first_hit):
                by_kind[m][kind] += int(not np.isnan(h))
        for kind in st.kinds:
            tot_kind[kind] += 1
        if s == TEST_SEEDS[0]:
            out["synthetic_example"] = {"values": st.values.tolist(), "windows": st.windows, "kinds": st.kinds,
                                        "score": tr.score, "threshold": tr.threshold, "alerts": tr.alerts,
                                        "methods": {m: a for m, (_, a) in res.items()}}
    out["synthetic"] = {m: summarise(r) for m, r in per_method.items()}
    out["synthetic_by_kind"] = {m: {k: f"{by_kind[m][k]}/{tot_kind[k]}" for k in KINDS} for m in by_kind}
    out["latency_us_per_update"] = round(float(np.mean(lat)), 1)

    print("NAB")
    nab_cfgs = {
        "machine_temperature_system_failure": {},
        "ambient_temperature_system_failure": dict(short_window=12, long_window=168, cooldown=72,
                                                   retrain_every=168 * 4, calibration=168),
    }
    out["nab"] = {}
    for name, kw in nab_cfgs.items():
        df, wins = load_nab(name)
        v = df["value"].to_numpy()
        warm = int(0.15 * len(v))
        cfg = DetectorConfig(warmup=warm, **kw)
        res, tr, _ = eval_methods(v, wins, warm, cfg, base_k)
        out["nab"][name] = {
            "warmup": warm, "windows": wins,
            "methods": {m: {**summarise([r]), "alerts": a,
                            "first_hit": [None if np.isnan(x) else round(x, 2) for x in r.first_hit]}
                        for m, (r, a) in res.items()},
            "trace": {"score": tr.score, "threshold": tr.threshold},
        }

    (RES / "raw_results.json").write_text(json.dumps(out, default=float))
    small = {k: v for k, v in out.items() if k not in ("reservoir", "synthetic_example")}
    small["nab"] = {n: {k: v for k, v in d.items() if k != "trace"} for n, d in out["nab"].items()}
    (RES / "metrics.json").write_text(json.dumps(small, indent=2, default=float))
    print(json.dumps({k: small[k] for k in ["baseline_k", "synthetic", "synthetic_by_kind", "latency_us_per_update"]}, indent=1))
    for n, d in small["nab"].items():
        print(n, "warm-up", d["warmup"])
        for m, r in d["methods"].items():
            print(f"   {m:38s} {r['detected']}/{r['events']} detected, {r['false_alerts']} false of {r['alerts']} alerts, {r['first_hit']}")


if __name__ == "__main__":
    main()
