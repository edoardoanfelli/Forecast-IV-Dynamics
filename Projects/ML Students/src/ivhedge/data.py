"""Task 1 - ingestion of the raw option panel and construction of the modelling panel.

One row of the raw file is one option on one trading day ``t``; everything in the row is known at
the close of ``t``. The modelling panel pairs it with the same option on the next trading day, so
that the three quantities needed downstream are measured over the same interval:

    DSIGMA = IV(t+1)  - IV(t)     implied-volatility innovation (the regression target)
    DS     = S(t+1)   - S(t)      move of the underlying
    DF     = MID(t+1) - MID(t)    move of the option price (needed by the hedging tasks)

The features of a row never look ahead, but whether the row exists does: the option must be in the
file on the next session too. ``pairing_rates`` measures how much that selection depends on the
move of the index.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config as cfg
from .features import add_features, add_vol_of_vol
from .sessions import nyse_sessions

TARGETS = ["DSIGMA", "DS", "DF"]

PANEL_COLUMNS = [
    # identification
    "DATE", "YM", "NEXT_DATE", "GAP_DAYS", "OPTION_ID", "CP", "EXPIRY", "STRIKE",
    # state at the close of DATE
    "S", "IV", "DELTA", "MID", "T", "VEGA", "SPREAD", "VOLUME", "R1Y",
    # features
    "RET", "ABS_DELTA", "DELTA_SQ", "DTE", "VIX", "VOV", "VOV_VIX", "IS_CALL",
    # realised between DATE and NEXT_DATE
    "DSIGMA", "DS", "DF",
    # innovation published with the source file, kept as a cross-check
    "IV_DELTA_RAW",
]  # fmt: skip


def load_raw(path: str | Path = cfg.RAW_PATH) -> pd.DataFrame:
    """Read the raw parquet file and return it with tidy column names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: download it as described in the project README")
    raw = pd.read_parquet(path)
    ids = raw["option_id"].astype("category")
    is_call = np.asarray(ids.cat.categories.str.startswith("C"), dtype=bool)[ids.cat.codes]
    return pd.DataFrame(
        {
            "DATE": pd.to_datetime(raw["QUOTE_DATE"]),
            "OPTION_ID": ids,
            "CP": np.where(is_call, 1, -1).astype("int8"),
            "EXPIRY": pd.to_datetime(raw["EXPIRE_UNIX"], unit="s").dt.normalize(),
            "STRIKE": raw["STRIKE"],
            "IV": raw["IV"],
            "DELTA": raw["DELTA"],
            "DTE": raw["DTE"],
            "MID": raw["MID"],
            "S": raw["UNDERLYING_LAST"],
            "SPREAD": raw["BidAskSpread"],
            "VOLUME": raw["VOLUME"],
            "VIX": raw["VIX"],
            "R1Y": raw["1Y_US"] / 100.0,
            "RET": raw["SPY_LOG_RET"],
            "IV_DELTA_RAW": raw["IV_DELTA"],
        }
    )


def drop_closed_days(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the days on which the exchange was closed: stale quotes, no VIX and no index return."""
    return df[df["VIX"].notna() & df["RET"].notna()]


def market_calendar(df: pd.DataFrame, step_tol: float = cfg.STEP_TOL) -> pd.DataFrame:
    """One row per trading day, with the next trading day in the file and two checks on the step.

    ``CONSECUTIVE`` is true when no NYSE session is missing from the file between the two dates.
    ``STEP_OK`` also requires the return implied by the two underlying quotes to agree, within
    ``step_tol``, with the official one-day index return published for the second date, because a
    few underlying quotes in the source are off.
    """
    daily = df.groupby("DATE", sort=True).agg(
        S=("S", "first"),
        VIX=("VIX", "first"),
        R1Y=("R1Y", "first"),
        RET=("RET", "first"),
        N_OBS=("IV", "size"),
    )
    # The bond market is closed on a few trading days: carry the last published yield forward.
    daily["R1Y"] = daily["R1Y"].ffill()

    sessions = nyse_sessions(daily.index[0], daily.index[-1])
    unknown = daily.index.difference(sessions)
    if len(unknown):
        raise ValueError(f"dates that are not NYSE sessions: {[str(d.date()) for d in unknown]}")
    position = pd.Series(np.arange(len(sessions)), index=sessions)

    dates = daily.index.to_series()
    daily["NEXT_DATE"] = dates.shift(-1)
    daily["GAP_DAYS"] = (daily["NEXT_DATE"] - dates).dt.days
    daily["SKIPPED"] = daily["NEXT_DATE"].map(position) - position.loc[daily.index] - 1
    daily["S_NEXT"] = daily["S"].shift(-1)
    quoted_step = np.log(daily["S_NEXT"] / daily["S"])
    daily["STEP_ERR"] = (quoted_step - daily["RET"].shift(-1)).abs()
    daily["CONSECUTIVE"] = daily["SKIPPED"] == 0
    daily["STEP_OK"] = daily["CONSECUTIVE"] & (daily["STEP_ERR"] <= step_tol)
    return daily


def pair_next_day(df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Attach to every row the quote of the same option on the next trading day in the file."""
    day_columns = ["R1Y", "NEXT_DATE", "GAP_DAYS", "S_NEXT", "CONSECUTIVE", "STEP_OK"]
    out = df.drop(columns="R1Y").join(daily[day_columns], on="DATE")
    nxt = df[["OPTION_ID", "DATE", "IV", "MID"]].rename(
        columns={"DATE": "NEXT_DATE", "IV": "IV_NEXT", "MID": "MID_NEXT"}
    )
    out = out.merge(nxt, on=["OPTION_ID", "NEXT_DATE"], how="left", validate="one_to_one")
    return out.assign(
        HAS_PAIR=out["MID_NEXT"].notna(),
        DSIGMA=out["IV_NEXT"] - out["IV"],
        DS=out["S_NEXT"] - out["S"],
        DF=out["MID_NEXT"] - out["MID"],
    )


def add_option_terms(df: pd.DataFrame) -> pd.DataFrame:
    """Time to maturity in years and Black-Scholes vega recovered from the quoted delta.

    For a small dividend yield, ``vega = S * sqrt(T) * phi(N^{-1}(|delta|))`` (Hull and White,
    2017, footnote 11), which needs no assumption on the interest rate or on the dividend yield.
    """
    t = df["DTE"] / cfg.DAYS_PER_YEAR
    d1 = norm.ppf(df["DELTA"].abs().clip(1e-6, 1 - 1e-6))
    return df.assign(T=t, VEGA=df["S"] * np.sqrt(t) * norm.pdf(d1))


def build_panel(
    raw: pd.DataFrame | None = None,
    *,
    min_dte: float = cfg.MIN_DTE,
    delta_min: float = cfg.DELTA_MIN,
    delta_max: float = cfg.DELTA_MAX,
    step_tol: float = cfg.STEP_TOL,
    vov_window: int = cfg.VOV_WINDOW,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the modelling panel from the raw file.

    Returns ``(panel, daily, filter_log)``: the panel sorted by date, the daily market table and
    the number of rows left after each filter.
    """
    df = load_raw() if raw is None else raw
    log: list[dict] = []

    def record(step: str, frame: pd.DataFrame) -> None:
        calls = int((frame["CP"] == 1).sum())
        log.append({"step": step, "rows": len(frame), "calls": calls, "puts": len(frame) - calls})

    record("raw file", df)

    df = drop_closed_days(df)
    record("market open (VIX and index return published)", df)

    # Pair before filtering: the filters apply to the first day of the pair, as in Hull and White.
    daily = market_calendar(df, step_tol=step_tol)
    df = pair_next_day(df, daily)

    df = df[df["DTE"] > min_dte]
    record(f"DTE > {min_dte}", df)

    abs_delta = df["DELTA"].abs()
    df = df[(abs_delta >= delta_min) & (abs_delta <= delta_max)]
    record(f"{delta_min} <= |delta| <= {delta_max}", df)

    df = df[df["HAS_PAIR"]]
    record("same option quoted on the next day in the file", df)

    df = df[df["CONSECUTIVE"]]
    record("no trading session missing in between", df)

    df = df[df["STEP_OK"]]
    record("move of the underlying agrees with the index return", df)

    daily = add_vol_of_vol(daily, df, window=vov_window)
    df = add_features(add_option_terms(df), daily)
    df = df.dropna(subset=[*cfg.FEATURES, *TARGETS, "VEGA"])
    record("features available (vol-of-vol warm-up)", df)

    df = df.sort_values(["DATE", "OPTION_ID"], kind="stable").reset_index(drop=True)
    df["YM"] = df["DATE"].dt.strftime("%Y-%m")
    df["GAP_DAYS"] = df["GAP_DAYS"].astype("int16")
    df["OPTION_ID"] = df["OPTION_ID"].cat.remove_unused_categories()
    panel = df[PANEL_COLUMNS]

    filter_log = pd.DataFrame(log)
    filter_log["removed"] = (-filter_log["rows"].diff()).fillna(0).astype(int)
    return panel, daily, filter_log


def pairing_rates(
    raw: pd.DataFrame | None = None,
    *,
    min_dte: float = cfg.MIN_DTE,
    step_tol: float = cfg.STEP_TOL,
) -> pd.DataFrame:
    """Share of the rows whose option is quoted again on the next session, by delta and index move.

    The source keeps an option on a given day only while its absolute delta is between 0.15 and
    0.85, so a contract near either bound leaves the file when the index pushes it across. The
    share paired therefore depends on the move of the index, which is part of the outcome.
    """
    df = drop_closed_days(load_raw() if raw is None else raw)
    df = pair_next_day(df, market_calendar(df, step_tol=step_tol))
    df = df[(df["DTE"] > min_dte) & df["STEP_OK"]]
    move = np.log(df["S_NEXT"] / df["S"])
    groups = {
        "type": np.where(df["CP"] == 1, "call", "put"),
        "abs_delta": pd.cut(df["DELTA"].abs(), cfg.DELTA_BINS),
        "index_move": pd.cut(move, cfg.MOVE_BINS, labels=cfg.MOVE_LABELS),
    }
    table = df.assign(**groups).groupby(list(groups), observed=True)["HAS_PAIR"].agg(["size", "mean"])
    return table.rename(columns={"size": "rows", "mean": "paired_share"}).reset_index()


def validate_panel(
    panel: pd.DataFrame,
    *,
    min_dte: float = cfg.MIN_DTE,
    delta_min: float = cfg.DELTA_MIN,
    delta_max: float = cfg.DELTA_MAX,
) -> None:
    """Raise ``AssertionError`` if the panel breaks one of the Task 1 guarantees."""
    assert panel["DATE"].is_monotonic_increasing, "the panel must be sorted by date"
    assert not panel.duplicated(["OPTION_ID", "DATE"]).any(), "one row per option and day"
    assert (panel["DTE"] > min_dte).all(), "near-expiry contracts left in the panel"
    assert panel["ABS_DELTA"].between(delta_min, delta_max).all(), "moneyness outside the liquid core"
    assert (np.sign(panel["DELTA"]) == panel["CP"]).all(), "calls must have positive delta, puts negative"
    assert panel[[*cfg.FEATURES, *TARGETS, "VEGA", "R1Y"]].notna().all().all(), "missing values in the panel"

    # The target is realised on the session right after the features, never later.
    sessions = nyse_sessions(panel["DATE"].iloc[0], panel["NEXT_DATE"].max())
    following = pd.Series(sessions[1:], index=sessions[:-1])
    steps = panel[["DATE", "NEXT_DATE"]].drop_duplicates()
    assert (steps["DATE"].map(following) == steps["NEXT_DATE"]).all(), "a step skips a trading session"

    # The source computed its innovation against the stale quotes of the two days on which the
    # exchange was closed (30 October 2012 and 5 December 2018); everywhere else the two agree.
    agree = np.isclose(panel["DSIGMA"], panel["IV_DELTA_RAW"], atol=1e-6).mean()
    assert agree > 0.998, f"innovation differs from the source file on {1 - agree:.2%} of the rows"


def save_panel(panel: pd.DataFrame, daily: pd.DataFrame) -> None:
    """Write the panel and the daily table to the cache read by ``load_panel``."""
    cfg.PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cfg.PANEL_PATH, index=False)
    daily.to_parquet(cfg.DAILY_PATH)


def load_panel(rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(panel, daily)`` from the cache, building it with the default settings if needed.

    The cache does not follow changes to the code or to the settings: after one, run the Task 1
    script again or pass ``rebuild=True``.
    """
    if rebuild or not (cfg.PANEL_PATH.exists() and cfg.DAILY_PATH.exists()):
        panel, daily, _ = build_panel()
        validate_panel(panel)
        save_panel(panel, daily)
    return pd.read_parquet(cfg.PANEL_PATH), pd.read_parquet(cfg.DAILY_PATH)
