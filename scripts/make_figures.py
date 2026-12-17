"""Draw the README figures from results/raw_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
R = json.loads((ROOT / "results" / "raw_results.json").read_text())

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#e9e9e9"
METHODS = ["Autoencoder + reservoir retraining", "Autoencoder, trained once", "Rolling z-score", "Static z-score"]
MCOL = dict(zip(METHODS, [BLUE, ORANGE, AQUA, YELLOW]))

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. NAB machine temperature ---------------------------------------------------
name = "machine_temperature_system_failure"
nab = R["nab"][name]
df = pd.read_csv(ROOT / "data" / "raw" / f"{name}.csv", parse_dates=["timestamp"])
ts, v = df["timestamp"], df["value"].to_numpy()
alerts = nab["methods"][METHODS[0]]["alerts"]
fig, ax = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
for j, a in enumerate(ax):
    for i, (s, e) in enumerate(nab["windows"]):
        a.axvspan(ts[s], ts[e], color=BAND, zorder=0, label="Labelled failure window" if i == 0 and j == 0 else None)
    a.axvspan(ts[0], ts[nab["warmup"]], color="#f5f5f5", zorder=0)
ax[0].plot(ts, v, color=BLUE, lw=0.7, label="Machine temperature")
ax[0].scatter(ts[alerts], v[alerts], marker="v", s=60, color=ORANGE, edgecolor="white", linewidth=1.5,
              zorder=5, label="Alert")
ax[0].text(ts[nab["warmup"] // 2], 8, "warm-up\n(15%)", ha="center", color=TEXT2, fontsize=9)
ax[0].set_ylabel("Temperature")
ax[0].set_title("NAB machine temperature: alerts from the streaming autoencoder")
ax[0].legend(loc="lower right", ncol=3)
sc, th = np.array(nab["trace"]["score"], float), np.array(nab["trace"]["threshold"], float)
ax[1].semilogy(ts, sc, color=BLUE, lw=0.6, label="Anomaly score (smoothed)")
ax[1].semilogy(ts, th, color=ORANGE, lw=2, label="Adaptive threshold")
ax[1].set_ylabel("Reconstruction error")
ax[1].legend(loc="upper left", ncol=2)
save(fig, "nab_machine_temperature.png")

# 2. Synthetic example ---------------------------------------------------------
ex = R["synthetic_example"]
v = np.array(ex["values"])
lo, hi = 2016, 9000
fig, ax = plt.subplots(figsize=(12, 3.8))
for i, ((s, e), k) in enumerate(zip(ex["windows"], ex["kinds"])):
    if s < hi:
        ax.axvspan(s, e, color=BAND, zorder=0, label="Injected fault (+3 h tolerance)" if i == 0 else None)
        ax.text((s + e) / 2, v[lo:hi].max() + 1.5, k.replace("_", " "), ha="center", fontsize=8.5, color=TEXT2)
ax.plot(np.arange(lo, hi), v[lo:hi], color=BLUE, lw=0.6, label="Simulated sensor")
al = [a for a in ex["alerts"] if lo <= a < hi]
ax.scatter(al, v[al], marker="v", s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=5, label="Alert")
ax.set_xlim(lo, hi)
ax.set_ylim(None, v[lo:hi].max() + 4)
ax.set_xlabel("Time step (5-minute readings)")
ax.set_ylabel("Reading")
ax.set_title("Simulated stream: one of each fault type, all caught")
ax.legend(loc="lower left", ncol=3)
save(fig, "synthetic_stream.png")

# 3. Detection by fault type ---------------------------------------------------
kinds = ["spike", "level_shift", "noise_burst", "stuck", "ramp"]
fig, ax = plt.subplots(figsize=(10, 4))
w = 0.2
x = np.arange(len(kinds))
for j, m in enumerate(METHODS):
    vals = [int(R["synthetic_by_kind"][m][k].split("/")[0]) for k in kinds]
    f1 = R["synthetic"][m]["f1"]
    ax.bar(x + (j - 1.5) * w, vals, w - 0.03, color=MCOL[m], label=f"{m} (F1 {f1:.2f})")
ax.set_xticks(x, [k.replace("_", " ") for k in kinds])
ax.set_ylabel("Faults detected (of 30)")
ax.set_ylim(0, 33)
ax.set_title("Held-out simulated streams: faults detected by type")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax.grid(axis="x", visible=False)
save(fig, "synthetic_by_fault_type.png")

# 4. Complexity ----------------------------------------------------------------
b = pd.DataFrame(R["bench"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(b.window, b.brute_force_us, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2)
ax.plot(b.window, b.deque_us, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.text(b.window.iloc[-1] * 1.15, b.brute_force_us.iloc[-1], "max() over the window\nO(w) per update",
        va="center", color=TEXT, fontsize=9)
ax.text(b.window.iloc[-1] * 1.15, b.deque_us.iloc[-1], "Monotonic deque\namortised O(1)", va="center",
        color=TEXT, fontsize=9)
ax.set_xlim(b.window.iloc[0] / 1.5, b.window.iloc[-1] * 6)
ax.set_xlabel("Window size (readings)")
ax.set_ylabel("Time per update (µs)")
ax.set_title("Sliding-window max: cost per new reading")
save(fig, "window_max_complexity.png")

# 5. Reservoir -----------------------------------------------------------------
rs = R["reservoir"]
n, k, runs = rs["n"], rs["k"], rs["runs"]
bins = np.linspace(0, n, 21)
fig, ax = plt.subplots(figsize=(7, 4))
for key, col, lab in [("uniform", BLUE, "Uniform (weight 1)"), ("recency", ORANGE, "Recency-weighted (decay 3e-4)")]:
    h, _ = np.histogram(rs[key], bins=bins)
    ax.stairs(h / (runs * len(h[:1]) * (n / 20)), bins, color=col, lw=2, label=lab)
ax.axhline(k / n, color=TEXT2, lw=1, ls="--")
ax.text(n * 0.02, k / n * 1.08, f"k/n = {k / n:.0%}", color=TEXT2, fontsize=9)
ax.set_xlabel("Position of the item in the stream")
ax.set_ylabel("Chance the item is in the reservoir")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_title(f"Min-heap reservoir sampling, k = {k} from n = {n:,} ({runs} runs)")
ax.legend(loc="upper left")
save(fig, "reservoir_sampling.png")
print("figures written to", FIG)
