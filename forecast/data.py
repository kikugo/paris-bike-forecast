"""Panel helpers shared by every model.

Inside `forecast/` the panel uses statsforecast's long format: `unique_id` (counter id),
`ds` (hour, naive UTC) and `y` (count, NaN when missing).

Traffic follows the clock on the wall, so models look back in Paris clock time: `to_wall_clock`
before reading past hours by position, `from_wall_clock` to return to real hours. Cutoffs, the
horizon and scoring stay in UTC.
"""

import pandas as pd

HOUR = pd.Timedelta(hours=1)
TZ = "Europe/Paris"


def wall_clock(ds) -> pd.DatetimeIndex:
    """Naive UTC hours as naive Paris clock time."""
    return pd.DatetimeIndex(ds).tz_localize("UTC").tz_convert(TZ).tz_localize(None)


def to_wall_clock(df: pd.DataFrame) -> pd.DataFrame:
    """The panel with `ds` in Paris clock time, so 24 or 168 rows back is the same time of day.

    In autumn 02:00 happens twice and takes the mean of the two counts. In spring it does not
    happen, and `to_grid` leaves it as a gap.
    """
    local = df.assign(ds=wall_clock(df["ds"]))
    return local.groupby(["unique_id", "ds"], as_index=False)["y"].mean()


def wall_steps(cutoff: pd.Timestamp, horizon: int) -> int:
    """Clock hours from the cutoff to the end of the horizon: one more or less than `horizon` in a
    week with a clock change."""
    first, last = wall_clock([cutoff, cutoff + (horizon - 1) * HOUR])
    return int((last - first) / HOUR) + 1


def from_wall_clock(fc: pd.DataFrame, cutoff: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Forecasts by Paris clock time, back to one row per real (UTC) hour after the cutoff."""
    hours = pd.date_range(cutoff, periods=horizon, freq="h")
    clock = pd.DataFrame({"utc": hours, "ds": wall_clock(hours)})
    out = clock.merge(fc, on="ds", how="left").drop(columns="ds").rename(columns={"utc": "ds"})
    return out.sort_values(["unique_id", "ds"]).reset_index(drop=True)[fc.columns]


def clock_grid(history: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Everything before the cutoff on a full grid of Paris clock hours, gaps left as NaN."""
    past = to_wall_clock(history[history["ds"] < cutoff])
    return to_grid(past, end=wall_clock([cutoff])[0] - HOUR)


def to_grid(df: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Reindex each counter to every hour from its first row up to `end` (inclusive).

    Seasonal models read rows by position, so a missing row would shift the season; here every
    absent hour becomes a row with y = NaN instead.
    """
    parts = []
    for uid, g in df.groupby("unique_id", sort=True):
        hours = pd.date_range(g["ds"].min(), end, freq="h")
        part = g.set_index("ds")["y"].reindex(hours).rename_axis("ds").reset_index()
        part.insert(0, "unique_id", uid)
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["unique_id", "ds", "y"])
    return pd.concat(parts, ignore_index=True)


def fill_history(grid: pd.DataFrame) -> pd.DataFrame:
    """Impute missing training hours using earlier data only.

    First the value at the same hour of an earlier week (latest available), then the counter's
    median over its observed history. Only ever applied to history before a cutoff.
    """
    out = grid.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    hour_of_week = out["ds"].dt.day_of_week * 24 + out["ds"].dt.hour
    filled = out.groupby([out["unique_id"], hour_of_week])["y"].ffill()
    median = out.groupby("unique_id")["y"].transform("median")
    out["y"] = filled.fillna(median).fillna(0.0)
    return out
