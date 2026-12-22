import io

import httpx
import pandas as pd

from ingest.sources import paris_counters as pc

HEADER = (
    "Identifiant du compteur;Nom du compteur;Identifiant du site de comptage;"
    "Nom du site de comptage;Comptage horaire;Date et heure de comptage;"
    "Date d'installation du site de comptage;Lien vers photo du site de comptage;"
    "Coordonnées géographiques"
)

# 2023 style: UTF-8 with BOM, ';', ISO timestamps with offset.
FILE_2023 = (
    "﻿" + HEADER + "\n"
    "100003096-353242251;97 avenue Denfert Rochereau SO-NE;100003096;97 avenue Denfert Rochereau;"
    "4;2023-01-01T07:00:00+01:00;2012-02-22;https://x/1.jpg;48.83504,2.33314\n"
).encode("utf-8")

# 2024 style: quoted, ';', float counts, offset after a space.
FILE_2024 = (
    '"' + HEADER.replace(";", '";"') + '"\n'
    '"100044493-101044493";"67 boulevard Voltaire SE-NO";"100044493";"67 boulevard Voltaire";'
    "155.0;2024-01-02 19:00:00.000 +0100;2018-06-27 00:00:00.000;{'https://x/2.jpg'};"
    '"48.86, 2.37"\n'
).encode("utf-8")

# 2025 style: cp1252, ',', the DST fall-back hour appears twice in local time.
FILE_2025 = (
    '"' + HEADER.replace(";", '","') + '"\n'
    '"100003096-101003096","97 avenue Denfert Rochereau SO-NE","100003096","Denfert",'
    "3,2025-10-26 02:00:00.000 +0200,2012-02-22 00:00:00.000,\"['https://x/3.jpg']\",\"48.83504, 2.33314\"\n"
    '"100003096-101003096","97 avenue Denfert Rochereau SO-NE","100003096","Denfert",'
    "2,2025-10-26 02:00:00.000 +0100,2012-02-22 00:00:00.000,\"['https://x/3.jpg']\",\"48.83504, 2.33314\"\n"
).encode("cp1252")


def _read(content: bytes) -> pd.DataFrame:
    return pd.concat(pc.read_history_csv(io.BytesIO(content)))


def test_reads_2023_format():
    df = _read(FILE_2023)
    row = df.iloc[0]
    assert row.counter_id == "100003096-353242251"
    assert row.ts == pd.Timestamp("2023-01-01T06:00:00Z")
    assert row["count"] == 4
    assert (row.lat, row.lon) == (48.83504, 2.33314)
    assert str(row.installed_on) == "2012-02-22"


def test_reads_2024_format():
    df = _read(FILE_2024)
    row = df.iloc[0]
    assert row.ts == pd.Timestamp("2024-01-02T18:00:00Z")
    assert row["count"] == 155
    assert row.lat == 48.86


def test_reads_cp1252_and_keeps_both_dst_hours():
    df = _read(FILE_2025)
    assert list(df.ts) == [pd.Timestamp("2025-10-26T00:00:00Z"), pd.Timestamp("2025-10-26T01:00:00Z")]
    assert df.counter_name.iloc[0] == "97 avenue Denfert Rochereau SO-NE"


def test_live_csv():
    content = (
        b"id_compteur;nom_compteur;id;name;sum_counts;date;installation_date;coordinates\n"
        b"100050132-101050132;243 bd Saint Germain NO-SE;100050132;243 bd Saint Germain;40.0;"
        b"2026-10-31T00:00:00+00:00;2018-12-12;48.86179, 2.32014\n"
    )
    df = pc.parse_live_csv(content)
    assert df.ts.iloc[0] == pd.Timestamp("2026-10-31T00:00:00Z")
    assert df.site_id.iloc[0] == "100050132"
    assert df.lon.iloc[0] == 2.32014


def test_split_filters_window_drops_empty_counts_and_rounds():
    df = pd.DataFrame(
        {
            "counter_id": ["a", "a", "a"],
            "counter_name": ["A"] * 3,
            "site_id": ["1"] * 3,
            "site_name": ["S"] * 3,
            "installed_on": [None] * 3,
            "lat": [48.8] * 3,
            "lon": [2.3] * 3,
            "count": [5.0, None, 7.0],
            "ts": pd.to_datetime(
                ["2022-12-31T23:00Z", "2023-01-01T00:00Z", "2023-01-01T01:00Z"], utc=True
            ),
        }
    )
    counts, meta = pc.split(df, pd.Timestamp("2023-01-01").date())
    assert counts["count"].tolist() == [7]
    assert counts["count"].dtype == "int64"
    assert meta.counter_id.tolist() == ["a"]


def test_split_drops_rows_without_counter_id():
    df = pd.DataFrame(
        {
            "counter_id": ["a", None],
            "counter_name": ["A", None],
            "site_id": ["1", None],
            "site_name": ["S", None],
            "installed_on": [None, None],
            "lat": [48.8, None],
            "lon": [2.3, None],
            "count": [5.0, 2048.0],
            "ts": pd.to_datetime(["2024-11-03T19:00Z"] * 2, utc=True),
        }
    )
    counts, meta = pc.split(df)
    assert counts.counter_id.tolist() == ["a"]
    assert meta.counter_id.tolist() == ["a"]


def _history(**ids):
    """counts and metadata for `id=(site, name, start, counts)`; None is an hour without a row."""
    rows, meta = [], []
    for counter_id, (site, name, start, values) in ids.items():
        hours = pd.date_range(start, periods=len(values), freq="h")
        rows += [(counter_id, ts, v) for ts, v in zip(hours, values, strict=True) if v is not None]
        meta.append((counter_id, name, site))
    counts = pd.DataFrame(rows, columns=["counter_id", "ts", "count"])
    return counts, pd.DataFrame(meta, columns=["counter_id", "counter_name", "site_id"])


NEW_YEAR = "2025-01-01T00:00Z"


def test_ids_of_one_counter_are_added_up_under_the_live_id():
    counts, meta = _history(
        big=("1", "Rivoli O-E", NEW_YEAR, [200, 300]),
        small=("1", "Rivoli O-E", NEW_YEAR, [20, 30]),
        other_way=("1", "Rivoli E-O", NEW_YEAR, [7, 8]),
        same_name_elsewhere=("2", "Rivoli O-E", NEW_YEAR, [1, 2]),
    )
    out = pc.add_up_ids(counts, meta, {("1", "Rivoli O-E"): "small", ("1", "Rivoli E-O"): "other_way"})
    got = {k: g["count"].tolist() for k, g in out.counts.groupby("counter_id")}
    assert got == {"small": [220, 330], "other_way": [7, 8], "same_name_elsewhere": [1, 2]}
    assert out.folded == ["big"]
    assert out.partial.empty
    assert list(out.counts.columns) == pc.COUNT_COLUMNS and out.counts["count"].dtype == "int64"


def test_an_hour_with_a_part_missing_is_a_gap():
    counts, meta = _history(
        a=("1", "N", NEW_YEAR, [10, None, 30, 40]), b=("1", "N", NEW_YEAR, [1, 2, 3, 4])
    )
    out = pc.add_up_ids(counts, meta, {("1", "N"): "a"})
    assert out.counts["count"].tolist() == [11, 33, 44]
    assert out.partial[["counter_id", "ts"]].values.tolist() == [["a", pd.Timestamp("2025-01-01T01:00Z")]]


def test_an_id_that_replaces_another_continues_its_series():
    counts, meta = _history(
        old=("1", "N", NEW_YEAR, [5, 6]), new=("1", "N", "2025-01-01T02:00Z", [7, 8])
    )
    out = pc.add_up_ids(counts, meta, {("1", "N"): "new"})
    assert out.counts["counter_id"].unique().tolist() == ["new"]
    assert out.counts["count"].tolist() == [5, 6, 7, 8]
    assert out.partial.empty


def test_a_renamed_id_moves_to_the_live_id():
    counts, meta = _history(old=("1", "N", NEW_YEAR, [5, 6]))
    out = pc.add_up_ids(counts, meta, {("1", "N"): "new"})
    assert out.counts["counter_id"].unique().tolist() == ["new"]
    assert out.folded == ["old"]


def test_counters_the_live_dataset_does_not_name():
    counts, meta = _history(
        z=("1", "Old spelling", NEW_YEAR, [1]), y=("1", "Old spelling", NEW_YEAR, [2]),
        d=("3", "Closed", NEW_YEAR, [3]), c=("3", "Closed", NEW_YEAR, [4]),
    )
    # The name changed but the id is still live: keep it. Otherwise take the first id.
    out = pc.add_up_ids(counts, meta, {("1", "New spelling"): "z"})
    assert out.counts.set_index("counter_id")["count"].to_dict() == {"z": 3, "c": 7}


def test_live_ids():
    rows = [{"id_compteur": "1-103", "nom_compteur": "Rivoli O-E", "id": 1, "name": "Rivoli", "rows": 9}]
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=rows))) as client:
        assert pc.live_ids(client) == {("1", "Rivoli O-E"): "1-103"}
