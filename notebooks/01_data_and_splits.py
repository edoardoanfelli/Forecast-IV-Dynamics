# %% [markdown]
# # Task 1 - Data preprocessing, feature engineering and chronological splitting
#
# This script builds the modelling panel from the raw SPY option file, constructs the feature
# vector and sets up the rolling evaluation protocol (36 months of training, the following month
# out of sample, 84 times). Run it cell by cell in VS Code or as a plain script; tables and figures
# are written to `results/task1/`.

# %%
import sys

import matplotlib

if "ipykernel" not in sys.modules:  # plain script: no windows, figures go to disk
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from ivhedge import config as cfg
from ivhedge.data import build_panel, load_raw, pairing_rates, save_panel, validate_panel
from ivhedge.features import standardize
from ivhedge.plotting import AXIS, BLUE, INK_SECONDARY, ORANGE, SURFACE, save_figure, use_style
from ivhedge.splits import check_no_lookahead, chronological_split, rolling_windows

use_style()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

OUT = cfg.RESULTS_DIR / "task1"
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Raw panel
#
# One row is one option on one trading day `t`. All the columns are observed at the close of `t`,
# except the innovation published with the file, which looks one day ahead.

# %%
raw = load_raw()
print(f"{len(raw):,} rows, {raw['OPTION_ID'].nunique():,} options, {raw['DATE'].nunique():,} days")
print(f"from {raw['DATE'].min():%Y-%m-%d} to {raw['DATE'].max():%Y-%m-%d}")
raw.head()

# %% [markdown]
# ## 2. Filters and pairing
#
# Each row is paired with the same option on the next trading day, which gives the innovation of
# the implied volatility, the move of the underlying and the move of the option price over the
# same interval. The filters apply to the first day of the pair:
#
# * days on which the exchange was closed are dropped (stale quotes, no VIX);
# * near-expiry contracts are excluded (`DTE > 14`);
# * moneyness is restricted to the liquid core (`0.05 <= |delta| <= 0.95`);
# * no NYSE session may be missing from the file between the two days of the pair;
# * the move of the underlying must agree with the official one-day index return, because a few
#   underlying quotes in the file are off.

# %%
panel, daily, filter_log = build_panel(raw)
validate_panel(panel)
save_panel(panel, daily)  # refresh the cache read by the other tasks

filter_log.to_csv(OUT / "filter_log.csv", index=False)
print(filter_log.to_string(index=False))

# %%
rejected = daily[~daily["STEP_OK"] & daily["NEXT_DATE"].notna()]
rejected = rejected[["NEXT_DATE", "SKIPPED", "STEP_ERR"]].astype({"SKIPPED": int})
rejected = rejected.rename(columns={"SKIPPED": "MISSING_SESSIONS", "STEP_ERR": "ABS_RETURN_GAP"})
rejected.to_csv(OUT / "rejected_steps.csv")
n_holes = (rejected["MISSING_SESSIONS"] > 0).sum()
print(f"{len(rejected)} of {len(daily) - 1} daily steps rejected: {n_holes} skip a session, "
      f"{len(rejected) - n_holes} disagree with the index return")  # fmt: skip
print(rejected.assign(ABS_RETURN_GAP=rejected["ABS_RETURN_GAP"].round(4)).to_string())

# %%
monthly = panel.groupby(["YM", "CP"]).size().unstack("CP").rename(columns={1: "calls", -1: "puts"})
monthly.index = pd.PeriodIndex(monthly.index, freq="M").to_timestamp()

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.bar(monthly.index, monthly["calls"], width=24, color=BLUE, label="Calls", edgecolor=SURFACE, linewidth=0.6)
ax.bar(monthly.index, monthly["puts"], width=24, bottom=monthly["calls"], color=ORANGE, label="Puts",
       edgecolor=SURFACE, linewidth=0.6)  # fmt: skip
first_test = pd.Timestamp("2013-01-01")
ax.axvline(first_test - pd.Timedelta(days=15), color=AXIS, linewidth=1)
ax.annotate("first test month", (first_test, monthly.sum(axis=1).max()), xytext=(4, -2), textcoords="offset points",
            color=INK_SECONDARY, va="top")  # fmt: skip
ax.set_title("Observations per month in the modelling panel")
ax.set_ylabel("option-day pairs")
ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncols=2)
save_figure(fig, OUT / "observations_per_month.png")

# %% [markdown]
# ### Sample selection
#
# The features never look ahead, but the existence of a row does: the option has to be in the file
# on the next session as well, and the file drops an option on the days on which its absolute delta
# is outside 0.15-0.85 or its volume is outside 21-999 contracts. Near the delta bounds the share
# of rows that survive the pairing therefore depends on the move of the index, which is part of the
# outcome: the calls that lose most when the index falls are precisely the ones that leave the
# sample. Between 0.30 and 0.70 the share is nearly flat.

# %%
selection = pairing_rates(raw)
selection.to_csv(OUT / "pairing_rates.csv", index=False)
print("Share of the rows paired with the next session, by |delta| and index move:")
print(selection.pivot(index=["type", "abs_delta"], columns="index_move", values="paired_share").round(2).to_string())
print(f"\nvolume in the file: {raw['VOLUME'].min():.0f} to {raw['VOLUME'].max():.0f} contracts, "
      f"relative spread up to {raw['SPREAD'].max():.0%}, "
      f"|delta| from {raw['DELTA'].abs().min():.2f} to {raw['DELTA'].abs().max():.2f}")  # fmt: skip

# %% [markdown]
# ## 3. Features
#
# The feature vector of a row dated `t` is the `X_{t-1}` of the brief: the index log return
# already observed, the absolute delta and its square (direction-invariant for calls and puts),
# the days to expiry, the VIX and the rolling volatility-of-volatility. The latter is the standard
# deviation, over the last 21 trading days, of the average innovation of the implied volatility
# across the panel; each innovation enters on the day it is realised.

# %%
summary = panel[[*cfg.FEATURES, "DSIGMA", "DS", "DF", "VEGA"]].describe(percentiles=[0.01, 0.5, 0.99]).T
summary.to_csv(OUT / "summary_statistics.csv")
print(summary.round(5).to_string())

# %%
titles = {
    "RET": "Index log return (lagged)",
    "ABS_DELTA": "Absolute delta",
    "DELTA_SQ": "Squared delta",
    "DTE": "Days to expiry",
    "VIX": "VIX",
    "VOV": "Volatility-of-volatility",
    "DSIGMA": "IV innovation (target)",
}
fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
for ax, (col, title) in zip(axes.flat, titles.items()):
    values = panel[col]
    lo, hi = values.quantile([0.001, 0.999])
    ax.hist(values.clip(lo, hi), bins=60, color=BLUE)
    ax.set_title(title, fontsize=9.5)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.set_yticks([])
    ax.grid(visible=False)
    ax.spines["left"].set_visible(False)
axes.flat[-1].set_visible(False)
fig.suptitle("Distribution of the features and of the target (tails clipped at 0.1%)", x=0.01, ha="left",
             fontsize=11, fontweight="bold")  # fmt: skip
fig.tight_layout()
save_figure(fig, OUT / "feature_distributions.png")

# %%
market = daily.loc[panel["DATE"].min() : panel["DATE"].max()]
share_turbulent = (market["VOV"] > 0.005).mean()

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
top.plot(market.index, market["VIX"], color=BLUE, linewidth=1.3)
top.set_title("VIX")
bottom.plot(market.index, market["VOV"], color=BLUE, linewidth=1.3)
bottom.axhline(0.005, color=INK_SECONDARY, linewidth=1)
bottom.set_title(f"Rolling volatility-of-volatility (21 trading days): above 0.005 on {share_turbulent:.0%} of the days")
for ax in (top, bottom):
    ax.grid(axis="x", visible=False)
fig.tight_layout()
save_figure(fig, OUT / "vol_of_vol.png")

print(market[["VIX", "VOV", "VOV_VIX"]].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).T.round(5).to_string())
print(market[["VIX", "VOV", "VOV_VIX"]].corr().round(2).to_string())

# %% [markdown]
# ## 4. Rolling evaluation protocol
#
# The model used in a test month is estimated on the 36 calendar months before it. The sample has
# 120 months, which gives 84 test months, from January 2013 to December 2019.

# %%
windows = rolling_windows(panel, train_months=cfg.TRAIN_MONTHS, n_test=cfg.N_TEST_MONTHS)
check_no_lookahead(panel, windows)

schedule = pd.DataFrame(
    {
        "test_month": [str(w.test_month) for w in windows],
        "train_from": [str(w.train_first) for w in windows],
        "train_to": [str(w.train_last) for w in windows],
        "n_train": [w.n_train for w in windows],
        "n_test": [w.n_test for w in windows],
    }
)
schedule.to_csv(OUT / "rolling_windows.csv", index=False)
print(f"{len(windows)} windows, {schedule['n_test'].sum():,} out-of-sample observations")
print(pd.concat([schedule.head(3), schedule.tail(3)]).to_string(index=False))

# The generator of the brief walks through the same windows.
assert sum(1 for _ in chronological_split(panel)) == len(windows)

# %%
months = pd.PeriodIndex(schedule["test_month"], freq="M").to_timestamp()
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
top.bar(months, schedule["n_train"], width=22, color=BLUE)
top.set_title("Training observations (previous 36 months)")
bottom.bar(months, schedule["n_test"], width=22, color=BLUE)
bottom.set_title("Out-of-sample observations (test month)")
for ax in (top, bottom):
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
    ax.grid(axis="x", visible=False)
fig.tight_layout()
save_figure(fig, OUT / "rolling_windows.png")

# %% [markdown]
# ## 5. Standardisation with training statistics only
#
# Each feature is centred on the median of the training window and divided by its standard
# deviation, as in Bloch and Jafarov (2026b), and the same transformation is applied unchanged to
# the test month. The training statistics move a lot from one window to the next, which is why a
# single scaler fitted on the whole sample would leak information from the future.

# %%
rows = []
for w in windows:
    x_train, x_test, scaler = standardize(panel.iloc[w.train], panel.iloc[w.test])
    rows.append(
        {"test_month": str(w.test_month)}
        | {f"median_{c}": m for c, m in zip(cfg.FEATURES, scaler.center_)}
        | {f"std_{c}": s for c, s in zip(cfg.FEATURES, scaler.scale_)}
        | {f"test_z_{c}": z for c, z in zip(cfg.FEATURES, np.median(x_test, axis=0))}
    )
scaling = pd.DataFrame(rows).set_index("test_month")
scaling.to_csv(OUT / "scaling_statistics.csv")

print("Training median of each feature, first and last window:")
print(scaling.filter(like="median_").iloc[[0, -1]].T.round(5).to_string())
print("\nMedian of the standardised test features (0 would mean no drift), quantiles across the 84 months:")
print(scaling.filter(like="test_z_").quantile([0.05, 0.5, 0.95]).T.round(2).to_string())
