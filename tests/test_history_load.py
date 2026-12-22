"""Loading a yearly history file end to end, with the city's API and the database faked."""

import io
import zipfile

import httpx
import pandas as pd
import pytest
from sqlalchemy import select

from ingest import config, db, pipeline, schema
from ingest.expectations import DataQualityError
from tests.test_paris_counters import HEADER

SITE = "Totem 64 Rue de Rivoli"
BIG, SMALL = "100050876-102050876", "100050876-104050876"


def _zip(rows):
    lines = [HEADER] + [
        f"{cid};{SITE} O-E;100050876;{SITE};{count};{ts};2018-06-27;https://x/1.jpg;48.86,2.35"
        for cid, ts, count in rows
    ]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("2025.csv", "\n".join(lines) + "\n")
    return out.getvalue()


@pytest.fixture
def engine(tmp_path, monkeypatch):
    content = _zip([
        (BIG, "2025-01-01T01:00:00+01:00", 200),
        (BIG, "2025-01-01T03:00:00+01:00", 300),
        (SMALL, "2025-01-01T01:00:00+01:00", 20),
        (SMALL, "2025-01-01T02:00:00+01:00", 25),
        (SMALL, "2025-01-01T03:00:00+01:00", 30),
    ])
    live = [{"id_compteur": SMALL, "nom_compteur": f"{SITE} O-E", "id": "100050876", "name": SITE, "rows": 1}]
    attachment = {"metas": {"title": "2025-comptage-velo-donnees-compteurs.zip", "url": "https://files/2025.zip"}}

    def answer(request):
        if request.url.path.endswith("/attachments"):
            return httpx.Response(200, json={"attachments": [attachment]})
        if request.url.host == "files":
            return httpx.Response(200, content=content)
        return httpx.Response(200, json=live)

    monkeypatch.setattr(pipeline, "_client", lambda: httpx.Client(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    engine = db.get_engine(f"sqlite:///{tmp_path / 'bikes.db'}")
    db.init_db(engine)
    return engine


def _counts(engine):
    with engine.connect() as conn:
        rows = conn.execute(select(schema.counts_hourly).order_by("counter_id", "ts")).all()
    return [(r.counter_id, r.ts.isoformat(), r.count) for r in rows]


EXPECTED = [(SMALL, "2025-01-01T00:00:00", 220), (SMALL, "2025-01-01T02:00:00", 330)]


def test_split_counters_are_stored_once_as_their_total(engine):
    assert pipeline.load_history_year(engine, 2025) == 2
    assert _counts(engine) == EXPECTED
    with engine.connect() as conn:
        assert conn.execute(select(schema.counters.c.counter_id)).scalars().all() == [SMALL]
    assert pipeline.load_history_year(engine, 2025) == 0  # already loaded


def test_a_reload_replaces_rows_stored_before_ids_were_added_up(engine):
    hours = pd.date_range("2025-01-01T00:00Z", periods=3, freq="h")
    before = pd.concat([
        pd.DataFrame({"counter_id": BIG, "ts": hours[[0, 2]], "count": [200, 300]}),
        pd.DataFrame({"counter_id": SMALL, "ts": hours, "count": [20, 25, 30]}),
        # Outside the file's hours: loaded from the live dataset, must survive.
        pd.DataFrame({"counter_id": SMALL, "ts": [pd.Timestamp("2026-01-05T00:00Z")], "count": [240]}),
    ])
    db.upsert(engine, schema.counts_hourly, before, ["counter_id", "ts"])
    db.upsert(engine, schema.counters, pd.DataFrame({"counter_id": [BIG, SMALL]}), ["counter_id"])
    db.log_ingest(engine, "counters_history", "2025", 5)  # as the old loader left it

    pipeline.load_history_year(engine, 2025)

    assert _counts(engine) == [*EXPECTED, (SMALL, "2026-01-05T00:00:00", 240)]
    with engine.connect() as conn:
        assert conn.execute(select(schema.counters.c.counter_id)).scalars().all() == [SMALL]


def test_a_bad_file_fails_before_anything_is_stored(engine, monkeypatch):
    hour = "2025-01-01T01:00:00+01:00"
    monkeypatch.setattr(
        pipeline.paris_counters, "download",
        lambda client, url, dest: dest.write_bytes(_zip([(BIG, hour, 200), (BIG, hour, 201)])) and dest,
    )
    with pytest.raises(DataQualityError):
        pipeline.load_history_year(engine, 2025)
    assert _counts(engine) == []
    assert not db.already_loaded(engine, pipeline.HISTORY_LOG, "2025")
