"""Task 1 - feature engineering.

Every feature of a row dated ``t`` uses information available at the close of ``t`` only, so the
feature vector is the ``X_{t-1}`` of the brief when the target is the innovation realised at ``t+1``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as cfg


@dataclass(frozen=True)
class WindowScaler:
    """Location and scale of each feature, estimated on one training window.

    Features are centred on the training median and divided by the training standard deviation,
    as in Bloch and Jafarov (2026b); the median keeps the centre stable under heavy tails.
    """

    center_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> WindowScaler:
        scale = x.std(axis=0, ddof=1)
        return cls(center_=np.median(x, axis=0), scale_=np.where(scale > 0, scale, 1.0))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.center_) / self.scale_).astype(np.float32)


def add_vol_of_vol(
    daily: pd.DataFrame,
    pairs: pd.DataFrame,
    window: int = cfg.VOV_WINDOW,
    min_periods: int = cfg.VOV_MIN_PERIODS,
) -> pd.DataFrame:
    """Add the rolling volatility-of-volatility to the daily table.

    ``DSIGMA_BAR(d)`` is the cross-sectional mean of the implied-volatility innovations realised
    on day ``d``, i.e. between the previous close and the close of ``d``. ``VOV(d)`` is its
    standard deviation over the last ``window`` trading days, hence known at the close of ``d``.

    ``VOV_VIX`` is the same statistic computed on daily VIX changes (in decimals). It is kept as
    an alternative definition and is not part of the default feature set.
    """
    out = daily.copy()
    out["DSIGMA_BAR"] = pairs.groupby("NEXT_DATE")["DSIGMA"].mean().reindex(out.index)
    out["VOV"] = out["DSIGMA_BAR"].rolling(window, min_periods=min_periods).std()
    out["VOV_VIX"] = (out["VIX"].diff() / 100.0).rolling(window, min_periods=min_periods).std()
    return out


def add_features(df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Add the direction-invariant moneyness terms and the daily volatility-of-volatility.

    ``RET`` (lagged index log return), ``DTE`` and ``VIX`` are already columns of the panel.
    """
    out = df.join(daily[["VOV", "VOV_VIX"]], on="DATE")
    return out.assign(
        ABS_DELTA=out["DELTA"].abs(),
        DELTA_SQ=out["DELTA"] ** 2,
        IS_CALL=(out["CP"] == 1).astype("int8"),
    )


def standardize(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str] = cfg.FEATURES,
) -> tuple[np.ndarray, np.ndarray, WindowScaler]:
    """Standardise the features with the statistics of the training window only.

    The test month is transformed with the training median and standard deviation, so nothing
    from the evaluation period leaks into the inputs.
    """
    cols = list(features)
    scaler = WindowScaler.fit(train[cols].to_numpy(dtype=np.float64))
    x_train = scaler.transform(train[cols].to_numpy(dtype=np.float64))
    x_test = scaler.transform(test[cols].to_numpy(dtype=np.float64))
    return x_train, x_test, scaler
