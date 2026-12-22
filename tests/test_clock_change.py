"""Past hours are matched by Paris clock time, so a clock change must not shift a forecast.

In 2026 Paris clocks go forward on Sunday 29 March and back on Sunday 25 October, at 01:00 UTC.
"""

import numpy as np
import pandas as pd
import pytest

from forecast import baselines, features
from forecast.backtest import forecast_unchanged_after_deletion
from forecast.data import from_wall_clock, to_wall_clock, wall_clock, wall_steps
from forecast.lgbm import LightGBMQuantile
from forecast.tinycycle import TinyCycle

# The week that contains each change, and the week after it.
CUTOFFS = [pd.Timestamp(d) for d in ("2026-03-23", "2026-03-30", "2026-10-19", "2026-10-26")]
SPRING, AFTER_SPRING = CUTOFFS[:2]


def _clock_panel(cutoff, by_weekday=True):
    """Two counters that follow the Paris clock exactly, from ten weeks before the cutoff to a week after."""
    ds = pd.date_range(cutoff - pd.Timedelta(weeks=10), periods=11 * 168, freq="h")
    local = ds.tz_localize("UTC").tz_convert("Europe/Paris")
    y = 10.0 + np.asarray(local.hour) ** 1.5
    if by_weekday:
        y = y + 20.0 * np.asarray(local.dayofweek)
    return pd.concat(
        [pd.DataFrame({"unique_id": f"c{k}", "ds": ds, "y": k * y}) for k in (1, 2)], ignore_index=True
    )


def _is_the_missing_hour(df):
    """Rows at 02:00 Paris time, the clock hour that did not happen on 29 March."""
    return wall_clock(df["ds"]).hour == 2


def _small_tinycycle():
    return TinyCycle(cycles={24: (7,), 168: (1, 2)}, validation_weeks=2)


MODELS = {**baselines.MODELS, "tinycycle": _small_tinycycle}


@pytest.mark.parametrize("cutoff", CUTOFFS, ids=lambda c: str(c.date()))
@pytest.mark.parametrize("name", sorted(MODELS))
def test_a_clock_pattern_is_forecast_exactly_around_a_change(name, cutoff):
    data = _clock_panel(cutoff)
    fc = MODELS[name]().fit_predict(data[data.ds < cutoff], cutoff, 168)
    both = data[data.ds >= cutoff].merge(fc, on=["unique_id", "ds"])
    assert len(both) == len(fc) == 2 * 168
    assert np.allclose(both["y"], both["yhat"], atol=1e-6)


@pytest.mark.parametrize("cutoff", CUTOFFS, ids=lambda c: str(c.date()))
def test_lightgbm_lags_match_the_clock_around_a_change(cutoff):
    """A lag is empty only where it points at the spring hour that did not happen, like any gap."""
    df = features.build(_clock_panel(cutoff), [cutoff], horizon=168)
    assert np.allclose(df["mean_same_hour_of_week_4w"], df["y"])
    sunday = wall_clock(df["ds"]).dayofweek == 6
    empty = _is_the_missing_hour(df) & sunday & (cutoff == AFTER_SPRING)
    assert (df["lag_168"].isna() == empty).all()
    assert np.allclose(df["lag_168"][~empty], df["y"][~empty])
    daily = features.build(_clock_panel(cutoff, by_weekday=False), [cutoff], horizon=168)
    empty = _is_the_missing_hour(daily) & (cutoff == AFTER_SPRING)
    assert (daily["last_day_same_hour"].isna() == empty).all()
    assert np.allclose(daily["last_day_same_hour"][~empty], daily["y"][~empty])


@pytest.mark.parametrize("cutoff", CUTOFFS, ids=lambda c: str(c.date()))
def test_lags_stay_before_the_cutoff_around_a_change(cutoff):
    """Counts are the hour number, so a lag's value says exactly which hour it read."""
    ds = pd.date_range(cutoff - pd.Timedelta(weeks=6), periods=7 * 168, freq="h")
    data = pd.DataFrame({"unique_id": "a", "ds": ds, "y": np.arange(len(ds), dtype=float)})
    first_unknown = 6 * 168
    df = features.build(data, [cutoff], horizon=168)
    for column in ("lag_168", "last_day_same_hour", "mean_same_hour_of_week_4w"):
        assert df[column].max() < first_unknown
    if cutoff == SPRING:  # one clock week back from the last hour is the cutoff itself
        assert df.loc[df.lead_hours == 167, "lag_168"].item() == first_unknown - 168


@pytest.mark.parametrize("cutoff", CUTOFFS, ids=lambda c: str(c.date()))
@pytest.mark.parametrize("name", [*sorted(MODELS), "lightgbm"])
def test_no_model_looks_past_the_cutoff_around_a_change(name, cutoff):
    data = _clock_panel(cutoff)
    data["y"] += np.random.default_rng(0).normal(0, 2, len(data))
    data.loc[data.ds >= cutoff, "y"] = 1e6
    small = {"n_estimators": 10, "min_child_samples": 5}
    model = LightGBMQuantile(params=small) if name == "lightgbm" else MODELS[name]()
    assert forecast_unchanged_after_deletion(model, data, cutoff)


def test_the_repeated_autumn_hour_is_averaged():
    ds = pd.date_range("2026-10-24 23:00", periods=4, freq="h")  # 01:00, 02:00, 02:00 again, 03:00
    df = pd.DataFrame({"unique_id": "a", "ds": ds, "y": [1.0, 10.0, 20.0, 5.0]})
    local = to_wall_clock(df)
    assert local["ds"].dt.hour.tolist() == [1, 2, 3]
    assert local["y"].tolist() == [1.0, 15.0, 5.0]
    df.loc[2, "y"] = np.nan  # one of the two is unknown
    assert to_wall_clock(df)["y"].tolist() == [1.0, 10.0, 5.0]


def test_the_missing_spring_hour_is_left_out():
    ds = pd.date_range("2026-03-29 00:00", periods=2, freq="h")
    assert wall_clock(ds).hour.tolist() == [1, 3]


@pytest.mark.parametrize(("cutoff", "steps"), [("2026-03-23", 169), ("2026-10-19", 167), ("2026-10-26", 168)])
def test_forecasts_return_to_one_row_per_real_hour(cutoff, steps):
    cutoff = pd.Timestamp(cutoff)
    assert wall_steps(cutoff, 168) == steps
    hours = pd.date_range(wall_clock([cutoff])[0], periods=steps, freq="h")
    fc = pd.DataFrame({"unique_id": "a", "ds": hours, "yhat": np.arange(steps, dtype=float)})
    out = from_wall_clock(fc, cutoff, 168)
    assert out["ds"].tolist() == list(pd.date_range(cutoff, periods=168, freq="h"))
    assert out["yhat"].notna().all()
    repeated = out["yhat"].duplicated().sum()
    assert repeated == (1 if steps == 167 else 0)
