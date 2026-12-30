# %% [markdown]
# # Task 3 - Implied-volatility innovation modelling
#
# Structural, ridge and neural-gated regressions for `DSIGMA = IV(t+1) - IV(t)`, on the 84 rolling
# windows of Task 1 and with the six features of the brief. Two experiments are kept apart:
#
# * `forecast` (main): every input is known at the close of `t`.
# * `response`: every model also sees the move of the index over the same interval as the target.
#
# Gains of one experiment must not be compared with gains of the other: the second one conditions
# on information that does not exist when a forecast is issued. Tables and figures go to
# `results/task3/`.

# %%
import sys

import matplotlib

if "ipykernel" not in sys.modules:  # plain script: no windows, figures go to disk
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ivhedge import config as cfg
from ivhedge import innovation as iv
from ivhedge.data import load_panel
from ivhedge.plotting import BLUE, INK_MUTED, ORANGE, save_figure, use_style
from ivhedge.splits import check_no_lookahead, rolling_windows

use_style()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

OUT = cfg.RESULTS_DIR / "task3"
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Rolling estimation
#
# The run takes about half an hour on four cores, so the forecasts are cached: delete
# `data/processed/innovation_forecasts.parquet` after changing the models or the panel.

# %%
panel, _ = load_panel()
windows = rolling_windows(panel)
check_no_lookahead(panel, windows)
router = pd.read_csv(cfg.RESULTS_DIR / "task2" / "router_params.csv", header=[0, 1], index_col=0)["main"]

if not cfg.INNOVATION_PATH.exists():
    forecasts, parameters = iv.run_rolling(panel, windows, router)
    parameters.to_csv(OUT / "parameters.csv", index=False)
    forecasts.to_parquet(cfg.INNOVATION_PATH, index=False)
forecasts = pd.read_parquet(cfg.INNOVATION_PATH)
parameters = pd.read_csv(OUT / "parameters.csv")
print(f"{len(forecasts):,} forecasts, {forecasts['test_month'].nunique()} test months")

# %% [markdown]
# ## 2. Constants fitted in each window

# %%
shown = ["a", "b", "c", "huber_threshold", "ridge_alpha", "constant_gate", "epochs_free", "epochs_residual", "epochs_gated"]
print(parameters.groupby(["experiment", "cp"])[shown].median().round(3).to_string())

# %% [markdown]
# ## 3. Gains
#
# The two gains of the papers, both built on `1 - SSE(model) / SSE(benchmark)`: `gain_hw` sums the
# squared errors of all the test months before taking the ratio, `gain_mean` averages the ratios of
# the single months. Each is computed against two benchmarks: the static surface (a forecast of
# zero) and the structural model of the same experiment.

# %%
MODELS = {
    "forecast": ["structural", "ridge", "free", "residual", "gated", "gated_vov_weight", "constant_blend", "regime_blend"],
    "response": ["structural", "structural_hw", "ridge", "free", "residual", "gated", "constant_blend"],
}
SAMPLES = {
    "call": lambda f: f["CP"] == 1,
    "put": lambda f: f["CP"] == -1,
    "all": lambda f: f["CP"] != 0,
    "all, |delta| 0.30-0.70": lambda f: f["ABS_DELTA"].between(0.30, 0.70),
    "all, calm days": lambda f: ~f["turbulent_day"],
    "all, turbulent days": lambda f: f["turbulent_day"],
}

tables = []
for experiment, models in MODELS.items():
    frame = forecasts[forecasts["experiment"] == experiment]
    for sample, keep in SAMPLES.items():
        for benchmark in (None, "structural"):
            table = iv.gain_table(frame[keep(frame)], models, benchmark)
            tables.append(table.assign(experiment=experiment, sample=sample, benchmark=benchmark or "zero"))
gains = pd.concat(tables)[
    ["experiment", "sample", "benchmark", "model", "gain_hw", "gain_mean", "positive_months", "mean_negative_month"]
]
gains.to_csv(OUT / "gains.csv", index=False)
for (experiment, benchmark), g in gains.groupby(["experiment", "benchmark"]):
    print(f"\n{experiment}, gain against {benchmark} (Gain_HW | Gain_mean)")
    wide = g.pivot(index="model", columns="sample", values=["gain_hw", "gain_mean"]).loc[MODELS[experiment]]
    print((100 * wide).round(1).to_string())

# %% [markdown]
# ## 4. Significance
#
# About 200 options share each day, so the errors are summed by day and blocks of 21 consecutive
# trading days are resampled; 5 and 63 days check the sensitivity to the block length. The
# difference is in `gain_hw` against zero.

# %%
PAIRS = {
    "forecast": [
        ("gated", None),
        ("gated", "structural"),
        ("gated", "ridge"),
        ("gated", "free"),
        ("gated", "constant_blend"),
        ("gated_vov_weight", "gated"),
        ("regime_blend", "free"),
        ("ridge", None),
    ],
    "response": [
        ("structural", None),
        ("gated", "structural"),
        ("gated", "ridge"),
        ("gated", "free"),
        ("gated", "constant_blend"),
        ("residual", "structural"),
        ("residual", "gated"),
    ],
}
rows = []
for experiment, pairs in PAIRS.items():
    frame = forecasts[forecasts["experiment"] == experiment]
    for sample in ("call", "put", "all"):
        part = frame[SAMPLES[sample](frame)]
        for model, rival in pairs:
            for block in (5, 21, 63):
                test = iv.block_bootstrap(part, model, rival, block=block)
                rows.append({"experiment": experiment, "sample": sample, "model": model, "rival": rival or "zero", "block": block, **test})
significance = pd.DataFrame(rows)
significance.to_csv(OUT / "significance.csv", index=False)
print(significance[(significance["block"] == 21) & (significance["sample"] == "all")].round(4).to_string(index=False))

# %% [markdown]
# `gain_hw` is dominated by a few violent days. The table recomputes it without the five test
# days on which the static surface has the largest squared error (chosen on the benchmark, not on
# the models), to see how much of each advantage survives.

# %%
trimmed = []
for experiment, models in MODELS.items():
    frame = forecasts[forecasts["experiment"] == experiment]
    worst = (frame["DSIGMA"] ** 2).groupby(frame["NEXT_DATE"]).sum().nlargest(5).index
    rest = frame[~frame["NEXT_DATE"].isin(worst)]
    table = iv.gain_table(rest, models).merge(iv.gain_table(frame, models), on="model", suffixes=("", "_all_days"))
    trimmed.append(table.assign(experiment=experiment)[["experiment", "model", "gain_hw_all_days", "gain_hw", "gain_mean"]])
print("Five worst days:", ", ".join(f"{d:%Y-%m-%d}" for d in sorted(worst)))
trimmed = pd.concat(trimmed)
trimmed.to_csv(OUT / "gains_without_worst_days.csv", index=False)
print(trimmed.round(4).to_string(index=False))
for experiment in MODELS:
    part = forecasts[(forecasts["experiment"] == experiment) & ~forecasts["NEXT_DATE"].isin(worst)]
    test = iv.block_bootstrap(part, "gated", "structural", block=21)
    print(f"{experiment}, gated against structural without those days: " + ", ".join(f"{k} {v:.4f}" for k, v in test.items()))

# %% [markdown]
# ## 5. What the gate does
#
# The gate is an average over the seeds. A gate that hardly moves is a constant blend.

# %%
gate = forecasts.assign(type=np.where(forecasts["CP"] == 1, "call", "put"), regime=np.where(forecasts["turbulent_day"], "turbulent", "calm"))
gate_table = gate.groupby(["experiment", "type", "regime"])["gate"].describe(percentiles=[0.05, 0.5, 0.95]).drop(columns="count")
gate_table.to_csv(OUT / "gate.csv")
print(gate_table.round(3).to_string())

seed_columns = [c for c in forecasts.columns if c.startswith("gated_seed")]
seeds = pd.concat(
    [iv.gain_table(f, [*seed_columns, "gated"]).assign(experiment=e) for e, f in forecasts.groupby("experiment")]
)
seeds.to_csv(OUT / "seeds.csv", index=False)
print(seeds.round(4).to_string(index=False))

# %%
NAMES = {"forecast": "Forecast: inputs known at t", "response": "Response: same-interval index move"}
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
for ax, (experiment, title) in zip(axes, NAMES.items()):
    f = forecasts[forecasts["experiment"] == experiment]
    y, day = f["DSIGMA"], f["NEXT_DATE"]
    total = (y**2).sum()
    for model, colour, label in (("structural", ORANGE, "structural"), ("gated", BLUE, "neural-gated")):
        curve = (y**2 - (y - f[model]) ** 2).groupby(day).sum().cumsum() / total * 100
        ax.plot(curve, color=colour, label=label)
        ax.annotate(f"{curve.iloc[-1]:.1f}%", (curve.index[-1], curve.iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center")
    ax.axhline(0, color=INK_MUTED, lw=0.8)
    ax.set_title(title)
    ax.set_ylabel("% of the total SSE")
axes[0].legend(loc="upper left")
fig.suptitle("Squared error removed so far, relative to a forecast of zero", x=0.01, ha="left", fontsize=11)
save_figure(fig, OUT / "cumulative_gain.png")
