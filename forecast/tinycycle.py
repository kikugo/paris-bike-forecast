"""TinyCycle: at most 31 fitted numbers, shared by every counter and every hour.

The recent past is cut into Q blocks of P hours. The next block is a weighted sum of those blocks,
hour by hour, with one weight per block; it joins the history and the step repeats until the horizon
is covered. One more number, the gain, carries over part of how unusual the last known hour was.
Both are solved in closed form. No weather, calendar or counter id goes in.

Written from the equations in arXiv 2612.30439 (section 5 and appendix B).

How the settings are chosen, fixed before any test fold was scored. For a fold with cutoff C:

1. The validation weeks are the 52 weeks before C, each forecast from its Monday at C's clock time.
   A full year, so August, the school breaks and ordinary weeks all count.
2. Every candidate (P and Q from CYCLES, LAMBDAS, TAUS, mean correction on or off) is fitted on the
   hours before those 52 weeks only.
3. The lowest MAE in raw counts over the known hours of those weeks wins; ties go to the first.
4. The winner is fitted again on every hour before C and makes the forecast.

Differences from the paper: it selects on squared error and does not refit, and forecasts below zero
become zero here, as for LightGBM.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast.data import HOUR, clock_grid, fill_history, from_wall_clock, wall_steps

WEEK_HOURS = 168
CYCLES = {24: (7, 14, 21, 28), 168: (1, 2, 4, 8, 16, 30)}
LAMBDAS = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000)
TAUS = (1, 3, 7, 14, 28)
VALIDATION_WEEKS = 52
MAX_POINTS = 4096  # evenly spaced target hours for the weights, and origins for the gain
CHUNK = 64  # windows held in memory at once


@dataclass(frozen=True)
class Settings:
    period: int  # P, hours in a block
    blocks: int  # Q, how many past blocks are weighted
    lam: float  # how strongly older blocks are pulled to a common weight
    tau: float  # how fast the boundary term fades, in blocks
    mean_correction: bool


@dataclass(frozen=True)
class Fit:
    weights: np.ndarray  # newest block first
    gain: float


@dataclass(frozen=True)
class Panel:
    """Paris clock hours x counters. `values` has gaps filled; `observed` marks the hours that were
    counted."""

    counters: list[str]
    start: pd.Timestamp
    values: np.ndarray
    observed: np.ndarray

    def before(self, hours: int) -> "Panel":
        return Panel(self.counters, self.start, self.values[:hours], self.observed[:hours])


def to_panel(history: pd.DataFrame, cutoff: pd.Timestamp) -> Panel:
    grid = clock_grid(history, cutoff)
    known = grid.pivot(index="ds", columns="unique_id", values="y")
    filled = fill_history(grid).pivot(index="ds", columns="unique_id", values="y")
    return Panel(list(known.columns), known.index[0], filled.to_numpy(), known.notna().to_numpy())


def scale(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Each counter's mean and standard deviation over its counted hours."""
    known = np.where(panel.observed, panel.values, np.nan)
    return np.nanmean(known, axis=0), np.maximum(np.nanstd(known, axis=0, ddof=1), 1e-4)


def standardise(values: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Hours before a counter's first record have no value and sit at its mean, 0."""
    return np.nan_to_num((values - mean) / sd, nan=0.0)


def spaced(first: int, last: int, at_most: int) -> np.ndarray:
    """Every position from first to last, or `at_most` evenly spaced ones."""
    if last - first + 1 <= at_most:
        return np.arange(first, last + 1)
    return np.unique(np.rint(np.linspace(first, last, at_most)).astype(int))


# Stage 1: the weights


def penalty(blocks: int) -> np.ndarray:
    """R_Q: differences between weights cost more the older the two blocks are."""
    if blocks == 1:
        return np.zeros((1, 1))
    age = (np.arange(1, blocks + 1) / blocks) ** 2
    D = age.sum() * np.diag(age) - np.outer(age, age)
    return D / max(np.trace(D) / blocks, 1e-12)


def normal_equations(
    x: np.ndarray, observed: np.ndarray, period: int, blocks: int, first: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """G and b for predicting an hour from the same hour in each earlier block.

    Only counted hours are targets. `x` is standardised, so every counter already has weight one.
    For fewer blocks and the same `first`, take the leading rows and columns.
    """
    t = spaced(period * blocks if first is None else first, len(x) - 1, MAX_POINTS)
    keep = observed[t]
    lags = np.stack([x[t - (i + 1) * period][keep] for i in range(blocks)], axis=1)
    return lags.T @ lags, lags.T @ x[t][keep]


def solve_weights(G: np.ndarray, b: np.ndarray, lam: float) -> np.ndarray:
    rho = max(np.trace(G) / len(b), 1e-12)
    A = G + lam * rho * penalty(len(b))
    if np.linalg.cond(A) > 1e12:
        return np.linalg.pinv(A, hermitian=True) @ b
    return np.linalg.solve(A, b)


# The forecast


def windows(
    x: np.ndarray, origins: np.ndarray, period: int, blocks: int
) -> np.ndarray:
    """The blocks before each origin: origin x block (newest first) x hour in block x counter."""
    age = (np.arange(blocks) + 1)[:, None] * period
    return x[origins[:, None, None] - age + np.arange(period)]


def unroll(weights: np.ndarray, steps: int) -> np.ndarray:
    """What each forecast block puts on each known block once the recursion is written out."""
    window, rows = np.eye(len(weights)), []
    for _ in range(steps):
        rows.append(weights @ window)
        window = np.vstack([rows[-1], window[:-1]])
    return np.array(rows)


def base_forecast(
    blocks: np.ndarray, kernel: np.ndarray, mean_correction: bool, horizon: int
) -> np.ndarray:
    """Forecast without the boundary term: origin x hour ahead x counter."""
    out = np.moveaxis(np.tensordot(kernel, blocks, axes=(1, 1)), 0, 1)
    if mean_correction:
        missing = 1 - kernel.sum(axis=1)
        out = out + missing[None, :, None, None] * blocks.mean(axis=(1, 2))[:, None, None, :]
    return out.reshape(len(blocks), -1, blocks.shape[-1])[:, :horizon]


def last_deviation(blocks: np.ndarray) -> np.ndarray:
    """The last known hour minus the mean of that hour over the blocks: origin x counter."""
    return blocks[:, 0, -1] - blocks[:, :, -1].mean(axis=1)


def fade(period: int, tau: float, horizon: int) -> np.ndarray:
    return np.exp(-np.arange(1, horizon + 1) / (tau * period))


def boundary(blocks: np.ndarray, period: int, tau: float, horizon: int) -> np.ndarray:
    """The boundary term before the gain is applied."""
    return last_deviation(blocks)[:, None, :] * fade(period, tau, horizon)[None, :, None]


# Stage 2: the gain


@dataclass(frozen=True)
class GainStatistics:
    """Sums that give the gain for any weights, so candidates can share one pass over the data."""

    future: float
    blocks: np.ndarray  # forecast step x known block
    mean: np.ndarray  # forecast step
    square: float

    def __add__(self, other: "GainStatistics") -> "GainStatistics":
        return GainStatistics(
            self.future + other.future,
            self.blocks + other.blocks,
            self.mean + other.mean,
            self.square + other.square,
        )


def gain_statistics(
    blocks: np.ndarray, future: np.ndarray, known: np.ndarray, period: int, tau: float
) -> GainStatistics:
    n, horizon, counters = future.shape
    steps = -(-horizon // period)
    phi = np.zeros((n, steps * period, counters))
    phi[:, :horizon] = boundary(blocks, period, tau, horizon) * known
    by_step = phi.reshape(n, steps, period, counters)
    return GainStatistics(
        future=float(np.sum(phi[:, :horizon] * future)),
        blocks=np.tensordot(by_step, blocks, axes=((0, 2, 3), (0, 2, 3))),
        mean=np.einsum("nrpj,nj->r", by_step, blocks.mean(axis=(1, 2))),
        square=float(np.sum(phi**2)),
    )


def solve_gain(stats: GainStatistics, kernel: np.ndarray, mean_correction: bool) -> float:
    if stats.square <= 1e-30:
        return 0.0
    explained = np.sum(kernel * stats.blocks)
    if mean_correction:
        explained += (1 - kernel.sum(axis=1)) @ stats.mean
    return float(np.clip((stats.future - explained) / stats.square, 0, 1))


def training_windows(
    x: np.ndarray, observed: np.ndarray, period: int, blocks: int, first: int, horizon: int
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    origins = spaced(first, len(x) - horizon, MAX_POINTS)
    for i in range(0, len(origins), CHUNK):
        chunk = origins[i : i + CHUNK]
        ahead = chunk[:, None] + np.arange(horizon)
        yield windows(x, chunk, period, blocks), x[ahead], observed[ahead]


# Fitting and choosing settings


def fit(panel: Panel, settings: Settings, horizon: int, max_blocks: int) -> Fit:
    """Both stages on the whole panel. `max_blocks` keeps the first target the same for every Q."""
    mean, sd = scale(panel)
    x = standardise(panel.values, mean, sd)
    P, Q = settings.period, settings.blocks
    first = P * max_blocks
    weights = solve_weights(*normal_equations(x, panel.observed, P, Q, first), settings.lam)
    parts = [
        gain_statistics(blocks, future, known, P, settings.tau)
        for blocks, future, known in training_windows(x, panel.observed, P, Q, first, horizon)
    ]
    stats = sum(parts[1:], start=parts[0])
    kernel = unroll(weights, -(-horizon // P))
    return Fit(weights, solve_gain(stats, kernel, settings.mean_correction))


def choose_settings(
    panel: Panel, horizon: int, cycles: dict[int, tuple[int, ...]], validation_weeks: int
) -> tuple[Settings, float]:
    """The candidate with the lowest MAE over the last `validation_weeks`, and that MAE."""
    first_week = len(panel.values) - validation_weeks * WEEK_HOURS
    longest = max(P * max(Qs) for P, Qs in cycles.items())
    if first_week < longest + horizon + 1:
        raise ValueError(
            f"TinyCycle needs {longest + horizon + 1} hours of history before its {validation_weeks} "
            f"validation weeks, got {max(first_week, 0)}"
        )
    train = panel.before(first_week)
    mean, sd = scale(train)
    x = standardise(panel.values, mean, sd)
    zero = -mean / sd  # a count of zero in standardised units
    origins = first_week + WEEK_HOURS * np.arange(validation_weeks)
    ahead = origins[:, None] + np.arange(horizon)
    actual, known = x[ahead], panel.observed[ahead]
    error_weight = known * sd / known.sum()

    best, best_mae = None, np.inf
    for P, Qs in cycles.items():
        first, most, steps = P * max(Qs), max(Qs), -(-horizon // P)
        x_train = x[:first_week]
        G, b = normal_equations(x_train, train.observed, P, most, first)
        stats: dict[tuple[int, float], GainStatistics] = {}
        for blocks, future, counted in training_windows(x_train, train.observed, P, most, first, horizon):
            for Q in Qs:
                for tau in TAUS:
                    part = gain_statistics(blocks[:, :Q], future, counted, P, tau)
                    stats[Q, tau] = stats[Q, tau] + part if (Q, tau) in stats else part
        recent = windows(x, origins, P, most)
        for Q in Qs:
            blocks = recent[:, :Q]
            phi = {tau: boundary(blocks, P, tau, horizon) for tau in TAUS}
            for lam in LAMBDAS:
                kernel = unroll(solve_weights(G[:Q, :Q], b[:Q], lam), steps)
                for mean_correction in (False, True):
                    base = base_forecast(blocks, kernel, mean_correction, horizon)
                    for tau in TAUS:
                        gain = solve_gain(stats[Q, tau], kernel, mean_correction)
                        forecast = np.maximum(base + gain * phi[tau], zero)
                        mae = float(np.sum(np.abs(actual - forecast) * error_weight))
                        if mae < best_mae:
                            best, best_mae = Settings(P, Q, lam, tau, mean_correction), mae
    return best, best_mae


def predict(panel: Panel, settings: Settings, fitted: Fit, horizon: int) -> pd.DataFrame:
    """Forecast the clock hours right after the panel, in counts, never below zero."""
    mean, sd = scale(panel)
    x = standardise(panel.values, mean, sd)
    P = settings.period
    blocks = windows(x, np.array([len(x)]), P, settings.blocks)
    kernel = unroll(fitted.weights, -(-horizon // P))
    out = base_forecast(blocks, kernel, settings.mean_correction, horizon)
    out = out + fitted.gain * boundary(blocks, P, settings.tau, horizon)
    counts = np.maximum(mean + sd * out[0], 0)
    hours = pd.date_range(panel.start + len(x) * HOUR, periods=horizon, freq="h")
    return pd.DataFrame(
        {
            "unique_id": np.repeat(panel.counters, horizon),
            "ds": np.tile(hours, len(panel.counters)),
            "yhat": counts.T.ravel(),
        }
    )


def weight_by_week(weights: list[float], period: int, horizon: int = WEEK_HOURS) -> pd.DataFrame:
    """Where a forecast's weight sits, averaged over the horizon with the recursion written out.

    One row per week before the cutoff (1 is the last week), split into the forecast hour's own
    weekday and the other days.
    """
    kernel = unroll(np.asarray(weights, dtype=float), -(-horizon // period))
    step, block = np.indices(kernel.shape)
    lag = (step + block + 1) * period
    table = pd.DataFrame(
        {
            "week": (block * period // WEEK_HOURS + 1).ravel(),
            "own": (lag % WEEK_HOURS == 0).ravel(),
            "weight": (kernel / len(kernel)).ravel(),
        }
    )
    out = table.pivot_table(index="week", columns="own", values="weight", aggfunc="sum", fill_value=0.0)
    out = out.reindex(columns=[True, False], fill_value=0.0)
    out.columns = ["same_weekday", "other_days"]
    return out


class TinyCycle:
    name = "tinycycle"
    label = "TinyCycle (at most 31 numbers)"

    def __init__(
        self,
        cycles: dict[int, tuple[int, ...]] | None = None,
        validation_weeks: int = VALIDATION_WEEKS,
    ):
        self.cycles = cycles or CYCLES
        self.validation_weeks = validation_weeks
        self.fitted: dict = {}  # what the last fit_predict chose and fitted; the backtest stores it

    def fit_predict(
        self, history: pd.DataFrame, cutoff: pd.Timestamp, horizon: int, exog: dict | None = None
    ) -> pd.DataFrame:
        panel = to_panel(history, cutoff)
        settings, validation_mae = choose_settings(panel, horizon, self.cycles, self.validation_weeks)
        result = fit(panel, settings, horizon, max(self.cycles[settings.period]))
        self.fitted = {
            "period": settings.period,
            "blocks": settings.blocks,
            "lambda": settings.lam,
            "tau": settings.tau,
            "mean_correction": settings.mean_correction,
            "numbers": len(result.weights) + 1,
            "weights": [round(float(w), 4) for w in result.weights],
            "gain": round(result.gain, 4),
            "validation_mae": round(validation_mae, 4),
        }
        fc = predict(panel, settings, result, wall_steps(cutoff, horizon))
        return from_wall_clock(fc, cutoff, horizon)


MODELS = {"tinycycle": TinyCycle}
