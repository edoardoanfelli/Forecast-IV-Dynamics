"""Task 3 - regression models for the innovation of the implied volatility.

The target is ``DSIGMA = IV(t+1) - IV(t)`` and the structural forecast is the Hull-White quadratic

    struct = x / sqrt(T) * (a + b * delta + c * delta^2),

where ``x`` is a relative move of the index. Two experiments answer two different questions and
are never compared with each other:

* ``forecast``: everything is known at the close of ``t``; ``x`` is the return already observed at
  ``t``. This is a genuine one-day-ahead forecast.
* ``response``: ``x = DS / S`` is the move over the same interval as the target, and every model
  sees it. It measures how the implied volatility reacts to the index (what the hedge needs), not
  how well it can be predicted.

Calls and puts are always estimated separately. Everything a model needs (coefficients, scalers,
hyper-parameters, number of epochs, blend weights) comes from the training window only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch import nn

from . import config as cfg
from .features import WindowScaler
from .regimes import routing_weight
from .splits import Window

EXPERIMENTS = ("forecast", "response")
OPTION_TYPES = {"call": 1, "put": -1}

# --- structural model ----------------------------------------------------------


def index_move(panel: pd.DataFrame, experiment: str) -> np.ndarray:
    """Relative move of the index used by the structural term of each experiment."""
    if experiment == "forecast":
        return panel["RET"].to_numpy(dtype=float)
    if experiment == "response":
        return (panel["DS"] / panel["S"]).to_numpy(dtype=float)
    raise ValueError(f"unknown experiment: {experiment}")


def structural_design(move: np.ndarray, delta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Regressors of the Hull-White quadratic: ``move / sqrt(T) * [1, delta, delta^2]``."""
    return (move / np.sqrt(t))[:, None] * np.column_stack([np.ones_like(delta), delta, delta**2])


def least_squares(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS without intercept."""
    return np.linalg.lstsq(z, y, rcond=None)[0]


# --- ridge ---------------------------------------------------------------------


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Coefficients (intercept first, not penalised) of ``mean squared error + alpha * |b|^2``."""
    mean_x, mean_y = x.mean(axis=0), y.mean()
    xc = x - mean_x
    b = np.linalg.solve(xc.T @ xc / len(x) + alpha * np.eye(x.shape[1]), xc.T @ (y - mean_y) / len(x))
    return np.concatenate([[mean_y - mean_x @ b], b])


def predict_linear(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    return coef[0] + x @ coef[1:]


# --- networks ------------------------------------------------------------------


class InnovationNetwork(nn.Module):
    """Snippet of the brief: shared trunk, ML head and optional sigmoid gate.

    The trunk and the gate only see the state ``x`` known at ``t``. ``move`` holds the inputs of the
    ``response`` experiment that are not known at ``t``; they enter the ML head after the trunk, so
    the gate can never use them. It has zero columns in the ``forecast`` experiment.

    ``kind`` selects the output: ``free`` is the unconstrained forecast, ``residual`` adds the
    network to the structural forecast (the network then learns zeta), ``gated`` returns
    ``struct + G(x) * (ml - struct)`` with ``G`` in (0, 1).
    """

    def __init__(self, n_state: int, n_move: int, kind: str, width: int = cfg.NN_WIDTH) -> None:
        super().__init__()
        if kind not in ("free", "residual", "gated"):
            raise ValueError(f"unknown network: {kind}")
        self.kind = kind
        self.trunk = nn.Sequential(nn.Linear(n_state, width), nn.ELU(), nn.Linear(width, width), nn.ELU())
        if n_move:
            self.ml_head = nn.Sequential(nn.Linear(width + n_move, width), nn.ELU(), nn.Linear(width, 1))
        else:
            self.ml_head = nn.Linear(width, 1)
        self.gate_head = nn.Linear(width, 1) if kind == "gated" else None

    def forward(
        self, x: torch.Tensor, move: torch.Tensor, struct: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Forecast, unconstrained ML forecast and gate, each of shape ``(n,)``."""
        h = self.trunk(x)
        ml = self.ml_head(torch.cat([h, move], dim=1)).squeeze(1)
        if self.kind == "free":
            return ml, ml, None
        if self.kind == "residual":
            return struct + ml, struct + ml, None
        gate = torch.sigmoid(self.gate_head(h)).squeeze(1)
        return struct + gate * (ml - struct), ml, gate


def huber(error: torch.Tensor, threshold: float) -> torch.Tensor:
    a = error.abs()
    return torch.where(a <= threshold, 0.5 * a**2, threshold * (a - 0.5 * threshold))


def day_weights(day: np.ndarray, turbulent: np.ndarray | None = None) -> np.ndarray:
    """Weights that give every day the same total, whatever its number of options (mean one).

    With ``turbulent`` the days of that regime count ``cfg.TURBULENT_WEIGHT`` times as much.
    """
    _, inverse, count = np.unique(day, return_inverse=True, return_counts=True)
    w = 1.0 / count[inverse]
    if turbulent is not None:
        w = w * np.where(turbulent, cfg.TURBULENT_WEIGHT, 1.0)
    return w / w.mean()


@dataclass(frozen=True)
class Batch:
    """Tensors of one sample, in units of the training standard deviation of the target."""

    x: torch.Tensor
    move: torch.Tensor
    struct: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor

    def take(self, rows: torch.Tensor | slice) -> Batch:
        return Batch(self.x[rows], self.move[rows], self.struct[rows], self.y[rows], self.w[rows])


def _loss(net: InnovationNetwork, batch: Batch, threshold: float) -> torch.Tensor:
    return (batch.w * huber(net(batch.x, batch.move, batch.struct)[0] - batch.y, threshold)).sum() / batch.w.sum()


def train_network(
    kind: str,
    train: Batch,
    threshold: float,
    seed: int,
    *,
    valid: Batch | None = None,
    epochs: int = cfg.NN_MAX_EPOCHS,
) -> tuple[InnovationNetwork, int]:
    """Adam on the weighted Huber loss; returns the network and the number of epochs used.

    With ``valid`` the training stops early and the best epoch is restored; without it the network
    runs for exactly ``epochs`` epochs (refit on the whole window).
    """
    torch.manual_seed(seed)
    net = InnovationNetwork(train.x.shape[1], train.move.shape[1], kind)
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.NN_LR, weight_decay=cfg.NN_WEIGHT_DECAY)
    best, best_epoch, best_state = np.inf, 1, None
    for epoch in range(1, epochs + 1):
        shuffled = train.take(torch.randperm(len(train.y)))
        for start in range(0, len(train.y), cfg.NN_BATCH):
            optimiser.zero_grad(set_to_none=True)
            _loss(net, shuffled.take(slice(start, start + cfg.NN_BATCH)), threshold).backward()
            optimiser.step()
        if valid is None:
            continue
        with torch.no_grad():
            value = _loss(net, valid, threshold).item()
        if value < best:
            best, best_epoch = value, epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= cfg.NN_PATIENCE:
            break
    if valid is None:
        return net, epochs
    net.load_state_dict(best_state)
    return net, best_epoch


# --- one window ----------------------------------------------------------------


def inner_split(window_dates: np.ndarray, realised: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chronological fit/validation masks inside a training window.

    The last ``cfg.NN_VALID_SHARE`` of the days validate. The rule is the one of the outer split:
    every fitting target is realised by the close at which the first validation forecast is issued.
    """
    days = np.unique(window_dates)
    first_valid = days[int(round(len(days) * (1 - cfg.NN_VALID_SHARE)))]
    valid = window_dates >= first_valid
    fit = realised <= first_valid
    assert not (fit & valid).any()
    return fit, valid


def _blend_weight(struct: np.ndarray, ml: np.ndarray, y: np.ndarray) -> float:
    """Constant ``g`` in [0, 1] minimising the squared error of ``struct + g (ml - struct)``."""
    d = ml - struct
    return float(np.clip(d @ (y - struct) / max(d @ d, 1e-30), 0.0, 1.0))


def fit_predict_window(
    panel: pd.DataFrame,
    window: Window,
    experiment: str,
    cp: int,
    tau: float,
    s: float,
    seeds: Sequence[int] = cfg.NN_SEEDS,
) -> tuple[pd.DataFrame, dict]:
    """Fit every model on one training window for one option type and forecast the test month.

    ``tau`` and ``s`` are the router constants that Task 2 estimated on the same window.
    Returns the forecasts, one row per test option, and the fitted constants.
    """
    torch.set_num_threads(1)
    train = panel.iloc[window.train]
    test = panel.iloc[window.test]
    train, test = train[train["CP"] == cp], test[test["CP"] == cp]
    both = pd.concat([train, test])
    n = len(train)
    is_train = np.arange(len(both)) < n

    y = both["DSIGMA"].to_numpy(dtype=float)
    move = index_move(both, experiment)
    delta, t = both["DELTA"].to_numpy(dtype=float), both["T"].to_numpy(dtype=float)
    z = structural_design(move, delta, t)
    vov = both["VOV"].to_numpy(dtype=float)
    day = both["DATE"].to_numpy()

    fit_rows, valid_rows = (np.flatnonzero(m) for m in inner_split(day[:n], train["NEXT_DATE"].to_numpy()))
    all_rows, test_rows = np.arange(n), np.flatnonzero(~is_train)
    # Regime of Task 2: VOV above its 80% quantile over the days of the training window.
    quantile = train.groupby("DATE")["VOV"].first().quantile(cfg.REGIME_QUANTILE)
    turbulent = vov > quantile

    out = pd.DataFrame(index=test.index)
    info: dict = {"test_month": str(window.test_month), "experiment": experiment, "cp": cp, "vov_quantile": quantile}

    # Everything estimated on `rows` is grouped here, so that the same code serves the fitting part
    # (to choose hyper-parameters on the validation part) and the whole window (final models).
    state = both[cfg.FEATURES].to_numpy(dtype=float)
    extra = np.column_stack([move, move / np.sqrt(t)]) if experiment == "response" else np.empty((len(both), 0))

    def prepare(rows: np.ndarray) -> dict:
        coef = least_squares(z[rows], y[rows])
        struct = z @ coef
        scale_y = y[rows].std()
        x = WindowScaler.fit(state[rows]).transform(state)
        m = WindowScaler.fit(extra[rows]).transform(extra) if extra.shape[1] else extra.astype(np.float32)
        residual = (y[rows] - struct[rows]) / scale_y
        mad = np.median(np.abs(residual - np.median(residual)))
        return {"coef": coef, "struct": struct, "scale": scale_y, "x": x, "move": m, "threshold": 1.345 * 1.4826 * mad}

    def batch(prep: dict, rows: np.ndarray, up_weight: bool = False) -> Batch:
        w = day_weights(day[rows], turbulent[rows] if up_weight else None)
        return Batch(
            torch.from_numpy(prep["x"][rows]),
            torch.from_numpy(prep["move"][rows]),
            torch.from_numpy((prep["struct"][rows] / prep["scale"]).astype(np.float32)),
            torch.from_numpy((y[rows] / prep["scale"]).astype(np.float32)),
            torch.from_numpy(w.astype(np.float32)),
        )

    def evaluate(net: InnovationNetwork, prep: dict, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        b = batch(prep, rows)
        with torch.no_grad():
            pred, ml, gate = net(b.x, b.move, b.struct)
        k = prep["scale"]
        return pred.double().numpy() * k, ml.double().numpy() * k, None if gate is None else gate.double().numpy()

    inner, full = prepare(fit_rows), prepare(all_rows)
    info.update(dict(zip(["a", "b", "c"], full["coef"])), huber_threshold=full["threshold"])
    out["structural"] = full["struct"][test_rows]

    # Hull and White estimate a, b, c on the hedging error: kept as a reference where it applies.
    if experiment == "response":
        vega = both["VEGA"].to_numpy(dtype=float)
        hedge_error = (both["DF"] - both["DELTA"] * both["DS"]).to_numpy(dtype=float)
        coef = least_squares(vega[:n, None] * z[:n], hedge_error[:n])
        out["structural_hw"] = z[test_rows] @ coef
        info.update(dict(zip(["a_hw", "b_hw", "c_hw"], coef)))

    # Ridge on the state, plus the structural regressors in the response experiment.
    linear = np.column_stack([state, z]) if experiment == "response" else state

    def ridge_inputs(rows: np.ndarray) -> np.ndarray:
        return WindowScaler.fit(linear[rows]).transform(linear).astype(float)

    x_inner, x_full = ridge_inputs(fit_rows), ridge_inputs(all_rows)
    errors = []
    for alpha in cfg.RIDGE_ALPHAS:
        coef = fit_ridge(x_inner[fit_rows], y[fit_rows], alpha)
        errors.append(((y[valid_rows] - predict_linear(coef, x_inner[valid_rows])) ** 2).sum())
    info["ridge_alpha"] = cfg.RIDGE_ALPHAS[int(np.argmin(errors))]
    coef = fit_ridge(x_full[:n], y[:n], info["ridge_alpha"])
    out["ridge"] = predict_linear(coef, x_full[test_rows])

    def ensemble(kind: str, *, up_weight: bool = False, regime: bool | None = None) -> dict:
        """Early stopping on the validation part, refit on the whole window, average of the seeds."""
        keep = np.ones(len(both), dtype=bool) if regime is None else turbulent == regime
        fit_, valid_, all_ = (r[keep[r]] for r in (fit_rows, valid_rows, all_rows))
        if len(np.unique(day[valid_])) < cfg.NN_MIN_VALID_DAYS:  # regime absent from the validation part
            valid_ = valid_rows
        preds, gates, valid_preds, epochs = [], [], [], []
        for seed in seeds:
            net, best = train_network(
                kind, batch(inner, fit_, up_weight), inner["threshold"], seed, valid=batch(inner, valid_, up_weight)
            )
            valid_preds.append(evaluate(net, inner, valid_rows)[0])
            net, _ = train_network(kind, batch(full, all_, up_weight), full["threshold"], seed, epochs=best)
            pred, ml, gate = evaluate(net, full, test_rows)
            if gate is not None:
                lo, hi = np.minimum(ml, out["structural"]), np.maximum(ml, out["structural"])
                assert ((pred >= lo - 1e-7) & (pred <= hi + 1e-7)).all(), "gated forecast outside the convex hull"
                gates.append(gate)
            preds.append(pred)
            epochs.append(best)
        return {
            "pred": np.mean(preds, axis=0),
            "valid": np.mean(valid_preds, axis=0),
            "gate": np.mean(gates, axis=0) if gates else None,
            "epochs": float(np.mean(epochs)),
            "seeds": preds,
        }

    networks = {"free": {"kind": "free"}, "residual": {"kind": "residual"}, "gated": {"kind": "gated"}}
    if experiment == "forecast":
        networks |= {
            "gated_vov_weight": {"kind": "gated", "up_weight": True},
            "quiet": {"kind": "free", "regime": False},
            "turbulent": {"kind": "free", "regime": True},
        }
    fitted = {name: ensemble(**spec) for name, spec in networks.items()}
    for name, res in fitted.items():
        out[name] = res["pred"]
        info[f"epochs_{name}"] = res["epochs"]
    out["gate"] = fitted["gated"]["gate"]
    for k, pred in enumerate(fitted["gated"]["seeds"]):
        out[f"gated_seed{k}"] = pred

    # Is the gate worth more than one constant weight? Same end points, weight chosen on validation.
    g = _blend_weight(inner["struct"][valid_rows], fitted["free"]["valid"], y[valid_rows])
    info["constant_gate"] = g
    out["constant_blend"] = out["structural"] + g * (out["free"] - out["structural"])

    # Task 2 router between the quiet and the turbulent network.
    if experiment == "forecast":
        rho = routing_weight(vov[test_rows], tau, s)
        out["regime_blend"] = (1 - rho) * out["quiet"] + rho * out["turbulent"]
        out["rho"] = rho
    out["turbulent_day"] = turbulent[test_rows]
    return out, info


def run_rolling(
    panel: pd.DataFrame, windows: Sequence[Window], router: pd.DataFrame, n_jobs: int = -1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run both experiments, for calls and puts, on every window.

    ``router`` holds the Task 2 constants ``router_tau`` and ``router_s``, indexed by test month.
    Returns the out-of-sample forecasts of both experiments and the constants fitted per window.
    """
    jobs = [(w, e, cp) for w in windows for e in EXPERIMENTS for cp in OPTION_TYPES.values()]
    done = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(fit_predict_window)(panel, w, e, cp, *router.loc[str(w.test_month), ["router_tau", "router_s"]])
        for w, e, cp in jobs
    )
    keys = ["DATE", "NEXT_DATE", "OPTION_ID", "CP", "ABS_DELTA", "DSIGMA"]
    frames = [
        panel.loc[pred.index, keys].join(pred).assign(experiment=e, test_month=str(w.test_month))
        for (pred, _), (w, e, _) in zip(done, jobs)
    ]
    return pd.concat(frames, ignore_index=True), pd.DataFrame([info for _, info in done])


# --- evaluation ----------------------------------------------------------------


def monthly_sse(y: np.ndarray, pred: np.ndarray, month: np.ndarray) -> pd.Series:
    return pd.Series((y - pred) ** 2).groupby(month).sum()


def gain_mean(sse_model: pd.Series, sse_benchmark: pd.Series) -> float:
    """Macro-averaged monthly gain, ``mean_t(1 - SSE_model,t / SSE_benchmark,t)``.

    Every test month has the same weight: it measures how steady the improvement is over time.
    Both inputs are squared errors summed by month. Bloch and Jafarov (2026b), eq. 2.4.
    """
    return float((1 - sse_model / sse_benchmark).mean())


def gain_hw(sse_model: pd.Series, sse_benchmark: pd.Series) -> float:
    """Pooled Hull-White gain, ``1 - sum_t SSE_model,t / sum_t SSE_benchmark,t``.

    Equal to the average of the monthly gains weighted by the benchmark's squared error, so the
    violent months dominate it. Bloch and Jafarov (2026b), eq. 2.5; Hull and White (2017), eq. 3.
    """
    return float(1 - sse_model.sum() / sse_benchmark.sum())


def gain_table(frame: pd.DataFrame, models: Sequence[str], benchmark: str | None = None) -> pd.DataFrame:
    """``gain_hw``, ``gain_mean`` and share of positive months of each model against ``benchmark``.

    Without a benchmark the reference is the static surface, i.e. a forecast of zero.
    """
    y, month = frame["DSIGMA"].to_numpy(), frame["test_month"].to_numpy()
    base = monthly_sse(y, np.zeros_like(y) if benchmark is None else frame[benchmark].to_numpy(), month)
    rows = []
    for model in models:
        sse = monthly_sse(y, frame[model].to_numpy(), month)
        gains = 1 - sse / base
        rows.append(
            {
                "model": model,
                "gain_hw": gain_hw(sse, base),
                "gain_mean": gain_mean(sse, base),
                "positive_months": (gains > 0).mean(),
                "mean_negative_month": gains[gains < 0].mean(),
            }
        )
    return pd.DataFrame(rows)


def block_bootstrap(
    frame: pd.DataFrame, model: str, rival: str | None, *, block: int, reps: int = 2000, seed: int = cfg.SEED
) -> dict:
    """Bootstrap of the difference in ``gain_hw`` (vs zero) between two models, by blocks of days.

    The options of a day move together, so the errors are summed by day and contiguous blocks of
    ``block`` trading days are resampled (circular block bootstrap). ``rival=None`` is the zero
    forecast. Returns the difference, its 95% interval and the share of draws below zero.
    """
    y = frame["DSIGMA"].to_numpy()
    other = np.zeros_like(y) if rival is None else frame[rival].to_numpy()
    by_day = (
        pd.DataFrame({"d": (y - other) ** 2 - (y - frame[model].to_numpy()) ** 2, "z": y**2})
        .groupby(frame["DATE"].to_numpy())
        .sum()
        .to_numpy()
    )
    n = len(by_day)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    rows = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    sums = by_day[rows].sum(axis=1)
    draws = sums[:, 0] / sums[:, 1]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "difference": by_day[:, 0].sum() / by_day[:, 1].sum(),
        "ci_low": lo,
        "ci_high": hi,
        "share_below_zero": (draws < 0).mean(),
    }
