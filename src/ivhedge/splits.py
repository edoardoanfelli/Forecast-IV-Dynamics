"""Task 1 - chronological rolling-window protocol.

Each row is assigned to the month in which its target is realised (``NEXT_DATE``), not to the month
of its features. The model of test month ``m`` is therefore frozen at the close of the last trading
day of month ``m - 1``: it is estimated only on targets realised by then, over the ``train_months``
calendar months that precede ``m``. From that close it forecasts every innovation realised in month
``m``: the first test row has its features on the last day of ``m - 1`` and its target on the first
day of ``m``. The window then rolls forward by one month. Rows are never shuffled, and all the
options quoted on the same day always fall on the same side of the split.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as cfg


@dataclass(frozen=True)
class Window:
    """One step of the protocol: positional slices into the date-sorted panel."""

    index: int
    train_first: pd.Period
    train_last: pd.Period
    test_month: pd.Period
    train: slice
    test: slice

    @property
    def n_train(self) -> int:
        return self.train.stop - self.train.start

    @property
    def n_test(self) -> int:
        return self.test.stop - self.test.start


def _month_number(dates: pd.Series) -> np.ndarray:
    return (dates.dt.year * 12 + dates.dt.month - 1).to_numpy()


def _to_period(month_number: int) -> pd.Period:
    return pd.Period(year=int(month_number) // 12, month=int(month_number) % 12 + 1, freq="M")


def rolling_windows(
    panel: pd.DataFrame,
    train_months: int = cfg.TRAIN_MONTHS,
    n_test: int | None = None,
) -> list[Window]:
    """Rolling windows over a panel sorted by ``DATE``.

    Rows are grouped by the calendar month of ``NEXT_DATE``, the day on which their target is
    realised, between the first and the last such month of the panel. By default every
    month that has ``train_months`` months of history is a test month; ``n_test`` keeps the last
    ``n_test`` of them.
    """
    dates = panel["DATE"]
    if not dates.is_monotonic_increasing:
        raise ValueError("the panel must be sorted by date")

    # Month of the realised target; NEXT_DATE is increasing in DATE, so the slices stay contiguous.
    row_month = _month_number(panel["NEXT_DATE"])
    months = np.arange(row_month[0], row_month[-1] + 1)
    starts = np.searchsorted(row_month, months, side="left")
    ends = np.searchsorted(row_month, months, side="right")

    first = train_months if n_test is None else len(months) - n_test
    if first < train_months:
        raise ValueError(f"{len(months)} months cannot hold {train_months} of training and {n_test} of test")

    return [
        Window(
            index=k,
            train_first=_to_period(months[i - train_months]),
            train_last=_to_period(months[i - 1]),
            test_month=_to_period(months[i]),
            train=slice(int(starts[i - train_months]), int(ends[i - 1])),
            test=slice(int(starts[i]), int(ends[i])),
        )
        for k, i in enumerate(range(first, len(months)))
    ]


def chronological_split(
    df: pd.DataFrame,
    train_months: int = cfg.TRAIN_MONTHS,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield ``(train_set, test_set)`` month after month, as in the brief."""
    for window in rolling_windows(df, train_months=train_months):
        yield df.iloc[window.train], df.iloc[window.test]


def check_no_lookahead(panel: pd.DataFrame, windows: list[Window]) -> None:
    """Raise ``AssertionError`` if a window could see the future.

    The model of a test month is frozen at the close of the last trading day before it: every
    training target must be realised by then, i.e. strictly before the first test target, and no
    later than the day of the first test features. Every test target is realised in the test month.
    """
    dates, realised = panel["DATE"], panel["NEXT_DATE"]
    for previous, window in zip([None, *windows[:-1]], windows):
        train_dates, test_dates = dates.iloc[window.train], dates.iloc[window.test]
        train_real, test_real = realised.iloc[window.train], realised.iloc[window.test]
        assert len(train_dates) and len(test_dates), f"empty window for {window.test_month}"
        assert train_dates.iloc[-1] < test_dates.iloc[0], f"training overlaps the test month {window.test_month}"
        assert train_real.max() < test_real.min(), f"label from the future in {window.test_month}"
        assert train_real.max() <= test_dates.iloc[0], f"model not frozen before the first forecast in {window.test_month}"
        assert train_real.min().to_period("M") >= window.train_first
        assert test_real.min().to_period("M") == test_real.max().to_period("M") == window.test_month
        # The first forecast is issued at the close of the previous month, unless that step was
        # rejected in Task 1 (a missing session or a bad underlying quote).
        assert test_dates.iloc[0].to_period("M") in (window.test_month - 1, window.test_month)
        if previous is not None:
            assert window.test_month == previous.test_month + 1, "windows must roll one month at a time"
