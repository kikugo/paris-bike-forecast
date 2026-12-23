import numpy as np
import pandas as pd
import pytest

from forecast import backtest, baselines, tinycycle
from forecast.data import from_wall_clock
from forecast.tinycycle import Fit, Settings, TinyCycle
from tests.forecast_fixtures import START, weekly_panel

SMALL = {"cycles": {24: (7,), 168: (1, 2)}, "validation_weeks": 2}


def _gappy_panel(weeks=8):
    data = weekly_panel(weeks=weeks, noise=3.0)
    data.loc[data.sample(frac=0.03, random_state=2).index, "y"] = np.nan
    return data


@pytest.mark.parametrize(
    ("baseline", "weights"),
    [("seasonal_naive", [1.0, 0.0, 0.0, 0.0]), ("seasonal_naive_4w", [0.25] * 4)],
)
def test_fixed_weekly_weights_reproduce_the_baselines(baseline, weights):
    data = _gappy_panel()
    cutoff = START + pd.Timedelta(weeks=7)
    panel = tinycycle.to_panel(data, cutoff)
    settings = Settings(period=168, blocks=4, lam=0, tau=1, mean_correction=False)
    fc = from_wall_clock(tinycycle.predict(panel, settings, Fit(np.array(weights), 0.0), 168), cutoff, 168)
    expected = baselines.MODELS[baseline]().fit_predict(data, cutoff, 168)
    both = expected.merge(fc, on=["unique_id", "ds"], suffixes=("_base", "_tiny"))
    assert len(both) == len(expected) == len(fc)
    assert np.allclose(both["yhat_base"], both["yhat_tiny"], rtol=0, atol=1e-9)


def test_known_weights_are_recovered():
    """Data built as x_t = sum w_i x_(t - 24(i+1)) + small noise gives w back."""
    true = np.array([0.5, 0.2, -0.1, 0.35])
    rng = np.random.default_rng(3)
    x = np.zeros((24 * 200, 5))
    x[: 24 * 4] = rng.normal(size=(24 * 4, 5))
    for t in range(24 * 4, len(x)):
        x[t] = true @ x[t - 24 * np.arange(1, 5)] + rng.normal(0, 0.05, 5)
    G, b = tinycycle.normal_equations(x, np.ones_like(x, dtype=bool), period=24, blocks=4)
    assert np.allclose(tinycycle.solve_weights(G, b, lam=0), true, atol=0.02)


def test_filled_hours_are_never_targets():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(24 * 30, 2))
    observed = np.ones_like(x, dtype=bool)
    observed[-24:] = False  # the newest day is a target only, never a lag of a later target
    before = tinycycle.normal_equations(x, observed, period=24, blocks=3)
    x[-24:] = 1e6
    after = tinycycle.normal_equations(x, observed, period=24, blocks=3)
    assert all(np.array_equal(p, q) for p, q in zip(before, after, strict=True))


@pytest.mark.parametrize("blocks", [2, 4, 30])
def test_penalty_matches_its_definition(blocks):
    a = [((i + 1) / blocks) ** 2 for i in range(blocks)]
    R = tinycycle.penalty(blocks)
    assert np.trace(R) / blocks == pytest.approx(1)
    D = np.diag([sum(a) * v for v in a]) - np.outer(a, a)
    w = np.random.default_rng(blocks).normal(size=blocks)
    pairs = sum(a[i] * a[k] * (w[i] - w[k]) ** 2 for i in range(blocks) for k in range(i + 1, blocks))
    assert w @ R @ w == pytest.approx(pairs / (np.trace(D) / blocks))
    assert np.allclose(R @ np.ones(blocks), 0)  # equal weights cost nothing


def test_penalty_is_zero_for_one_block():
    assert np.array_equal(tinycycle.penalty(1), [[0.0]])


def test_strong_sharing_makes_the_weights_equal():
    rng = np.random.default_rng(5)
    U = rng.normal(size=(500, 4))
    G, b = U.T @ U, U.T @ (U @ [1.0, 0, 0, 0])
    w = tinycycle.solve_weights(G, b, lam=1e6)
    assert np.allclose(w, w.mean(), atol=1e-4)


def test_singular_system_uses_the_pseudoinverse():
    U = np.ones((50, 3))  # three identical lags
    w = tinycycle.solve_weights(U.T @ U, U.T @ np.ones(50), lam=0)
    assert np.allclose(w, 1 / 3)


def test_unrolled_kernel_matches_the_recursion():
    w = np.array([0.6, 0.3, -0.2])
    history = [3.0, 1.0, 2.0]  # newest first
    kernel = tinycycle.unroll(w, 5)
    window, expected = list(history), []
    for _ in range(5):
        expected.append(float(w @ window))
        window = [expected[-1], *window[:-1]]
    assert np.allclose(kernel @ history, expected)


def _windows(level_shift=0.0, seed=6):
    rng = np.random.default_rng(seed)
    blocks = rng.normal(size=(40, 2, 24, 3))
    kernel = tinycycle.unroll(np.array([0.7, 0.2]), 2)
    settings = Settings(period=24, blocks=2, lam=0, tau=1, mean_correction=True)
    base = tinycycle.base_forecast(blocks, kernel, settings.mean_correction, 36)
    return blocks, kernel, settings, base


def test_gain_is_recovered_and_clipped():
    blocks, kernel, settings, base = _windows()
    phi = tinycycle.boundary(blocks, settings.period, settings.tau, 36)
    known = np.ones(base.shape, dtype=bool)
    known[:5, :, 0] = False
    for true, expected in [(0.4, 0.4), (1.7, 1.0), (-0.5, 0.0)]:
        future = np.where(known, base + true * phi, 1e9)  # unknown hours must not count
        stats = tinycycle.gain_statistics(blocks, future, known, settings.period, settings.tau)
        assert tinycycle.solve_gain(stats, kernel, settings.mean_correction) == pytest.approx(expected)


def test_mean_correction_equals_forecasting_the_centred_window():
    blocks, kernel, _, base = _windows()
    mu = blocks.mean(axis=(1, 2), keepdims=True)
    centred = tinycycle.base_forecast(blocks - mu, kernel, False, 36) + mu[:, 0]
    assert np.allclose(base, centred)


def test_boundary_term_starts_at_the_last_deviation_and_decays():
    blocks = np.zeros((1, 2, 24, 1))
    blocks[0, 0, -1, 0] = 4.0  # last hour is 4, the mean over both blocks at that hour is 2
    phi = tinycycle.boundary(blocks, period=24, tau=3, horizon=48)[0, :, 0]
    assert np.allclose(phi, 2.0 * np.exp(-np.arange(1, 49) / 72))


def test_forecast_covers_the_horizon_and_reports_what_was_fitted():
    data = _gappy_panel(weeks=8)
    cutoff = START + pd.Timedelta(weeks=7)
    model = TinyCycle(**SMALL)
    fc = model.fit_predict(data, cutoff, 168)
    assert len(fc) == 3 * 168
    assert fc["yhat"].notna().all() and (fc["yhat"] >= 0).all()
    assert fc["ds"].min() == cutoff
    fitted = model.fitted
    assert fitted["numbers"] == len(fitted["weights"]) + 1 == fitted["blocks"] + 1


def test_default_search_never_fits_more_than_31_numbers():
    assert max(q for qs in tinycycle.CYCLES.values() for q in qs) + 1 <= 31


def test_candidates_are_fitted_before_the_validation_weeks_only(monkeypatch):
    """Both fitting stages see hours up to the first validation week and nothing later."""
    panel = tinycycle.to_panel(_gappy_panel(weeks=8), START + pd.Timedelta(weeks=8))
    seen = []
    for stage in ("normal_equations", "training_windows"):
        original = getattr(tinycycle, stage)

        def spy(x, observed, *args, original=original):
            seen.append((len(x), len(observed)))
            return original(x, observed, *args)

        monkeypatch.setattr(tinycycle, stage, spy)
    tinycycle.choose_settings(panel, 168, SMALL["cycles"], SMALL["validation_weeks"])
    before = 6 * 168
    assert seen and set(seen) == {(before, before)}


def test_too_little_history_is_an_error():
    data = weekly_panel(weeks=4)
    with pytest.raises(ValueError, match="history"):
        TinyCycle().fit_predict(data, START + pd.Timedelta(weeks=4), 168)


def test_backtest_keeps_the_fitted_numbers_beside_the_scores():
    data = _gappy_panel(weeks=8)
    cuts = backtest.fold_cutoffs(data.ds.max(), n_folds=2)
    models = [baselines.seasonal_naive(), TinyCycle(**SMALL)]
    result = backtest.run(models, data, cuts)
    for fold in result["folds"]:
        assert set(fold["models"]) == {"seasonal_naive", "tinycycle"}
        assert set(fold["fitted"]) == {"tinycycle"}
        assert fold["fitted"]["tinycycle"]["period"] in SMALL["cycles"]
    assert result["folds"][0]["fitted"]["tinycycle"] is not result["folds"][1]["fitted"]["tinycycle"]


def test_weight_by_week_for_weekly_blocks_is_the_weights():
    table = tinycycle.weight_by_week([0.6, 0.3, 0.1], period=168)
    assert table["same_weekday"].tolist() == pytest.approx([0.6, 0.3, 0.1])
    assert (table["other_days"] == 0).all()


def test_weight_by_week_for_daily_blocks_splits_weekdays():
    copy_last_week = np.eye(14)[6]  # all weight on seven days ago
    table = tinycycle.weight_by_week(copy_last_week, period=24)
    assert table["same_weekday"].tolist() == pytest.approx([1.0, 0.0])
    copy_yesterday = np.eye(14)[0]  # repeats the last day; it is the right weekday once in seven
    table = tinycycle.weight_by_week(copy_yesterday, period=24)
    assert table.loc[1].tolist() == pytest.approx([1 / 7, 6 / 7])
