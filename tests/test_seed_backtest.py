import pandas as pd
from sqlalchemy import select

from forecast import seed_backtest
from ingest import db, schema


def test_rows_keep_only_lightgbm_with_the_fold_cutoff_as_origin():
    cutoff = pd.Timestamp("2026-10-26")
    preds = pd.DataFrame(
        {"unique_id": ["a", "a"], "ds": [cutoff, cutoff], "yhat": [1.0, 2.0], "q10": [0.5, None],
         "q50": [1.0, None], "q90": [2.0, None], "model": ["lightgbm", "seasonal_naive"], "cutoff": [cutoff, cutoff]}
    )
    out = seed_backtest.rows(preds)
    assert len(out) == 1
    row = out.iloc[0]
    assert row.source == "backtest" and row.model_version == "backtest-lightgbm"
    assert row.origin == pd.Timestamp("2026-10-26", tz="UTC") == row.issued_at


def test_seeding_again_replaces_forecasts_and_drops_their_old_scores(tmp_path):
    engine = db.get_engine(f"sqlite:///{tmp_path / 'bikes.db'}")
    db.init_db(engine)
    cutoff = pd.Timestamp("2026-10-26")
    preds = pd.DataFrame(
        {"unique_id": ["a"], "ds": [cutoff], "yhat": [1.0], "q10": [0.5], "q50": [1.0], "q90": [2.0],
         "model": ["lightgbm"], "cutoff": [cutoff]}
    )
    scores = pd.DataFrame(
        {"day": [cutoff.date()] * 2, "source": ["backtest", "live"], "model_version": ["v", "v"], "rows": [1, 1],
         "mae": [9.0, 9.0], "coverage_80": [0.5, 0.5], "interval_width": [1.0, 1.0],
         "scored_at": [pd.Timestamp("2026-11-01", tz="UTC")] * 2}
    )
    db.upsert(engine, schema.forecast_scores, scores, ["day", "source", "model_version"])
    seed_backtest.seed(engine, preds)
    assert seed_backtest.seed(engine, preds.assign(q50=1.5)) == 1
    with engine.connect() as conn:
        assert conn.execute(select(schema.forecasts.c.q50)).scalars().all() == [1.5]
        # Monitoring only scores days without a score, so stale ones must go; live scores stay.
        assert conn.execute(select(schema.forecast_scores.c.source)).scalars().all() == ["live"]
