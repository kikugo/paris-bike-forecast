# Paris bike forecast

Hourly forecasts of bike traffic at the City of Paris permanent bike counters, evaluated with
rolling-origin backtests against seasonal-naive baselines, with quantile intervals and drift
monitoring.

This is my own rewrite of a bike-demand forecasting project I did as coursework. The original
course repo lives under a classmate's account and nothing here is copied from it: the data
source, pipeline, models and evaluation were rebuilt from scratch.

![CI](https://github.com/kikugo/paris-bike-forecast/actions/workflows/ci.yml/badge.svg)

Work in progress. Results are added phase by phase.

## Results

![Seven-day forecast for the busiest counter in the last backtest fold: LightGBM median, 80% interval and observed counts](docs/images/forecast-week.webp)

<!-- BACKTEST:START -->
| Fold | Week from | Counters | Seasonal naive MAE | 4-week average MAE | TinyCycle MAE | LightGBM MAE | LightGBM 80% coverage | Interval width |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-09-07 | 105 | 16.67 | 41.10 | 26.26 | 17.51 | 80% | 65.3 |
| 2 | 2026-09-14 | 105 | 14.72 | 30.48 | 24.54 | 14.46 | 86% | 63.6 |
| 3 | 2026-09-21 | 105 | 17.92 | 20.24 | 22.92 | 21.50 | 80% | 62.6 |
| 4 | 2026-09-28 | 105 | 22.32 | 17.30 | 21.76 | 24.99 | 78% | 67.9 |
| 5 | 2026-10-05 | 105 | 20.22 | 18.40 | 16.68 | 16.08 | 85% | 63.9 |
| 6 | 2026-10-12 | 105 | 20.26 | 18.33 | 18.07 | 16.26 | 77% | 45.2 |
| 7 | 2026-10-19 | 105 | 35.32 | 37.64 | 26.69 | 18.53 | 71% | 46.9 |
| 8 | 2026-10-26 | 104 | 20.18 | 21.57 | 14.77 | 16.97 | 66% | 43.4 |
| **All folds** |  |  | **20.68** | **25.64** | **21.33** | **18.10** | **78%** | **57.3** |

8 rolling-origin folds, each trained on every hour before its cutoff and scored on the next 168 hours. Data snapshot 2024-01-01 to 2026-11-06, 105 counters. Scores pool every counter-hour with a known count.
<!-- BACKTEST:END -->

<!-- OVERALL:START -->
| Model | MAE | RMSE | sMAPE % | MAE vs seasonal naive |
| --- | --- | --- | --- | --- |
| Seasonal naive (same hour last week) | 20.68 | 41.21 | 32.0 |  |
| Seasonal naive, 4-week average | 25.64 | 49.80 | 33.1 | +24.0% |
| TinyCycle (at most 31 numbers) | 21.33 | 40.09 | 30.1 | +3.1% |
| LightGBM (median) | 18.10 | 36.08 | 28.6 | -12.5% |
<!-- OVERALL:END -->

<!-- CHAMPION:START -->
Last training run: model version 4, backtest MAE 18.10, promoted to champion (matches the champion's settings on newer data). Previous champion: version 3, MAE 18.10.
<!-- CHAMPION:END -->

The LightGBM interval holds close to its 80% target in ordinary weeks and falls short in both
Toussaint school-holiday weeks (see Limitations).

## Architecture

```
opendata.paris.fr ─┐                                                    ┌─> FastAPI /forecast
Open-Meteo ────────┼─> Airflow ingest DAGs ─> Great Expectations ─> Postgres
calendrier / école ┘                                                │   └─> Grafana (data quality,
                                                                    │        model monitoring, alerts)
        snapshot ─> backtest ─> MLflow (runs, registry, champion) ──┤
                                                                    │
        forecast_weekly DAG: champion -> forecasts table ───────────┤
        score_daily DAG: forecasts vs counts -> scores, PSI drift ──┘
```

- `counters_backfill` (manual): yearly history files, then the live dataset, then the gap report.
- `counters_daily`: the last days from the live dataset, then the gap report.
- `weather_hourly`: one-off archive backfill, a daily archive refresh, and the latest hours.
- `holidays_yearly`: public holidays for metropolitan France.

Each load is validated before it is written: no negative or missing counts, no duplicate
counter-hour, timestamps on the hour, weather values in physical ranges. Results land in the
`dq_results` table and on the Grafana "Data quality" dashboard.

## How it's evaluated

- `forecast/snapshot.py` freezes the clean counts, weather and holidays from Postgres into
  parquet files and records their range and a content hash in `results/snapshot.json`, so a rerun
  scores exactly the same data.
- `forecast/backtest.py` runs a rolling-origin backtest: weekly cutoffs on Mondays, each fold
  trains on all data before its cutoff and forecasts the next week hour by hour.
- Metrics are MAE, RMSE and sMAPE. Plain MAPE is undefined here because counts hit zero at night;
  sMAPE counts an hour where both the actual and the forecast are zero as a perfect hour.
- Missing hours in the training history are filled from the same hour of an earlier week, so the
  weekly season never shifts. Missing actuals are not scored.
- "The same hour last week" means the same time on a Paris clock (`forecast/data.py`). Counting back 168
  hours instead is an hour off in the week after a clock change, and fold 8 starts the day after one.
- `tests/test_leakage.py` checks every model: a forecast made at a cutoff must not change when all
  data after the cutoff is deleted, counts and issued weather forecasts alike.

## The model

One LightGBM model for all counters (`forecast/lgbm.py`), trained on one example per Monday in
the history: features are built as of that Monday and the targets are the following week's hours.
Three quantile models (0.1, 0.5, 0.9) give the median forecast and an 80% interval.

Every feature is known at the forecast cutoff (`forecast/features.py`):

- counts: the same hour one week earlier, the same hour on the last day before the cutoff, the mean
  of the same hour over the last four weeks, and the means of the last day and the last week;
- calendar in Paris local time: hour, day of week, month, public holiday, day before and after,
  and Paris school holidays (the national school calendar, published years ahead);
- weather **forecasts as they were issued** before the cutoff (Open-Meteo Previous Runs API, one to
  seven days ahead), never the weather that was later observed;
- the counter id.

`forecast/train.py` logs each run to MLflow (parameters, per-fold and overall metrics, the backtest
file), fits the final model on the whole snapshot, registers it, and moves the `champion` alias only
when the new version beats the current champion's backtest MAE on the same snapshot. When the data has
changed since the champion was trained, its settings are scored again on the new snapshot, and a tie is
enough for the new version to take over.

## TinyCycle: how far do about 30 numbers get?

`forecast/tinycycle.py` is a very small forecaster from [a paper](https://arxiv.org/abs/2612.30439),
written here from its equations. It cuts the recent past into blocks of a day or a week and forecasts
the next block as a weighted sum of the past ones. That forecast then counts as the newest block, and
the step repeats until the week is covered. There is one weight per block, shared by all counters,
plus one number (the gain) that carries over part of how unusual the last known hour was. It gets no
weather, no calendar and no counter id. All it knows about a single counter is its recent counts and
its long-run average.

It is here for comparison only: the champion rule looks at LightGBM alone.

<!-- TINYCYCLE:START -->
Over all folds its MAE is 21.33: 17.8% above LightGBM (18.10) and 3.1% above seasonal naive (20.68). It beats LightGBM in folds 4 and 8 and seasonal naive in folds 4, 5, 6, 7 and 8.

| Fold | Week from | Block | Blocks used | Numbers fitted | λ | τ | Mean correction | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-09-07 | 168 h | 30 | 31 | 3 | 28 | no | 0.156 |
| 2 | 2026-09-14 | 168 h | 30 | 31 | 10 | 28 | no | 0.165 |
| 3 | 2026-09-21 | 168 h | 30 | 31 | 10 | 28 | no | 0.160 |
| 4 | 2026-09-28 | 168 h | 30 | 31 | 1 | 28 | yes | 0.144 |
| 5 | 2026-10-05 | 168 h | 30 | 31 | 3 | 28 | no | 0.149 |
| 6 | 2026-10-12 | 168 h | 30 | 31 | 3 | 28 | no | 0.158 |
| 7 | 2026-10-19 | 168 h | 30 | 31 | 3 | 28 | no | 0.147 |
| 8 | 2026-10-26 | 168 h | 30 | 31 | 3 | 28 | no | 0.158 |

Share of the forecast that comes from each earlier week, averaged over the seven forecast days:

| Weeks before the forecast | 168 h blocks, same weekday |
| --- | --- |
| 1 | 40% |
| 2 | 10% |
| 3 | 4% |
| 4 | 2% |
| 5 and older | 43% |
| All | 99% |
<!-- TINYCYCLE:END -->

λ pulls the weights of older blocks towards each other, τ sets how fast the last-hour term fades (in
blocks), and mean correction makes the forecast lean on the recent average instead of the long-run one.

What happens in each stretch:

- Folds 1 to 4 come after the quiet weeks of summer. TinyCycle still gives those weeks a lot of weight
  and forecasts too low, while seasonal naive only looks at last week and catches up at once. It still
  beats LightGBM in fold 4, where LightGBM forecast too high.
- Folds 7 and 8 are the Toussaint school holidays. TinyCycle has no calendar, so in fold 7 it expects
  ordinary weeks and lands far too high; a windy, wet Friday and Saturday made that worse. By fold 8
  last week was a holiday week too, so copying the recent past works again, and it beats every other
  model.

It could choose daily or weekly blocks, and every fold chose weekly blocks reaching as far back as
allowed. Last week gets by far the largest single weight. The rest is spread thinly over many older
weeks, which steadies the forecast in ordinary weeks and slows it down when the season turns.

The settings (block length, number of blocks, λ, τ, mean correction) are chosen again for each fold.
Every candidate is fitted on data that stops 52 weeks before the cutoff, then scored on those 52 weeks,
and the lowest MAE wins. The winner is fitted again on everything before the cutoff. This rule was
written down before any test week was scored and has not changed since. Two other things did change
after the first scores, for every model: past hours are matched by Paris clock time, because in fold 8
forecasts arrived an hour early, and the counter history was corrected (see Data).

## Serving and monitoring

The model was trained and backtested as a weekly forecast made on Monday at 00:00 UTC for the next
168 hours, so that is how it is served:

- `forecast_weekly` (Mondays, after the morning data load) loads the MLflow `champion`, builds the
  features for that Monday from Postgres with the weather forecast available at that moment, and
  writes the 0.1 / 0.5 / 0.9 quantiles for every counter and hour of the week to `forecasts`.
  It refuses a week the champion was trained on, so a model is never scored on its own training
  data.
- The API (`api/main.py`) reads that table: `GET /forecast/{counter_id}?hours=24` returns the next
  hours from now with the interval, the model version and when it was issued.
- `score_daily` scores every day with known counts: MAE and 80% coverage per source and model
  version go to `forecast_scores`. It also computes PSI for the model's inputs (hourly counts and
  the day-ahead weather forecasts), comparing the last 28 days with the same weeks in earlier years.
- Grafana's "Model monitoring" dashboard shows daily MAE, coverage and PSI. Two provisioned alert
  rules fire when any input's PSI goes above 0.2 or when live coverage over a week drops below 0.7.

The backtest folds' forecasts are loaded into the same table as `backtest` rows, so the dashboard
has out-of-sample history from the start. The first live week was issued by a model retrained on
data before that Monday (`forecast.live --retrain`), because the champion at the time had already seen
part of that week. That model was trained before the counter history was corrected (see Data).

<!-- MONITORING:START -->
| Forecasts | Days scored | From | To | MAE | 80% coverage |
| --- | --- | --- | --- | --- | --- |
| Backtest folds (out of sample) | 56 | 2026-09-07 | 2026-11-01 | 18.10 | 78% |
| Live, issued weekly | 5 | 2026-11-02 | 2026-11-06 | 18.16 | 73% |

Feature drift on 2026-11-06 (PSI, alert above 0.2):

| Input | PSI |
| --- | --- |
| count | 0.008 |
| weather_cloud_cover | 0.203 (above threshold) |
| weather_precipitation | 0.000 |
| weather_relative_humidity_2m | 0.271 (above threshold) |
| weather_temperature_2m | 0.100 |
| weather_wind_speed_10m | 0.114 |
<!-- MONITORING:END -->

The weather inputs drift through autumn 2026, which has been unusually warm and dry in Paris. The
observed weather archive shows the same, so the alert reflects a real change in the inputs, not a
data fault.

## Limitations

- The Toussaint school holidays are still poorly covered, and the model has seen only two earlier
  Toussaint breaks. Most of the misses fall on Friday and Saturday of the first week, which were windy
  and wet, and from Friday to Sunday of the second, when "last week" was that bad weekend.
- LightGBM forecasts too high in late September 2026 (folds 3 and 4). It has learned that traffic
  grows in September, and in 2026 that growth had already stopped. Dropping the month, adding last
  week's weather, or both did no better on the year before the test weeks, so the model is unchanged.
- Folds cover September to early November only. Summer and winter behaviour is trained on but not
  scored.
- One weather point for the whole city.
- Live monitoring has only started; the live scores cover a handful of days so far.
- The API serves the weekly forecast, so a forecast issued on Monday is up to a week old by Sunday.
  The model was never trained to update mid-week.

## Data

<!-- DATA:START -->
| Source | Licence | Coverage | Notes |
| --- | --- | --- | --- |
| [Comptage vélo - Données compteurs (13 rolling months)](https://opendata.paris.fr/explore/dataset/comptage-velo-donnees-compteurs/information/) | Open Database License (ODbL) | 2025-10-06 to 2026-11-05 | 113 counters, 1,036,142 hourly rows |
| [Comptage vélo - Historique (yearly files)](https://opendata.paris.fr/explore/dataset/comptage-velo-historique-donnees-compteurs/information/) | Open Database License (ODbL) | 2016-01-01 to 2025-12-31 | 10 yearly files |
| [Open-Meteo historical weather API](https://open-meteo.com/en/licence) | CC BY 4.0 | 1940-01-01 to yesterday |  |
| [Jours fériés, metropolitan France (calendrier.api.gouv.fr)](https://www.data.gouv.fr/datasets/jours-feries-en-france) | Licence Ouverte / Open Licence version 2.0 | 2006-01-01 to 2031-12-25 |  |
| [Calendrier scolaire, Paris (Zone C)](https://data.education.gouv.fr/explore/dataset/fr-en-calendrier-scolaire/information/) | Licence Ouverte v2.0 (Etalab) | 2017-10-21 to 2028-05-28 |  |

Checked 2026-11-06 by `ingest/sources_report.py`. This project ingests from 2024-01-01 onwards.
<!-- DATA:END -->

Weather data by [Open-Meteo.com](https://open-meteo.com/). Bike counter data © Ville de Paris,
under the ODbL.

### Counters kept after the gap rule

<!-- GAPS:START -->
| Window | Hours | Counters | Kept | Excluded |
| --- | --- | --- | --- | --- |
| 2024-01-01 to 2026-11-06 | 24,983 | 128 | 105 | 23 |

A counter is excluded when more than 10% of its hours are missing (no row, or inside a run of at least 24 zero hours).
<!-- GAPS:END -->

The yearly files split some counters over two ids with the same name, while the live dataset reports
their sum. The loader adds them up under the live id, and leaves out an hour when one part is missing.

Counters break and get replaced, so a long run of zeros is treated as missing data rather than
as zero demand. Night-time zeros are kept.

## Run it

```bash
cp .env.example .env          # set local passwords
uv sync
uv run pytest
docker compose up -d --build  # Airflow, Postgres, MLflow, Grafana (ports in docker-compose.yml)
```

Trigger `holidays_yearly`, `weather_hourly` and `counters_backfill` once from the Airflow UI,
then refresh the generated parts of this README:

```bash
uv run python -m ingest.sources_report
uv run python -m scripts.render_readme
```

The API runs at the port in docker-compose.yml, for example
`curl localhost:8090/forecast/<counter_id>`; `curl localhost:8090/counters` lists the ids.

Backtest (with the stack running):

```bash
uv run python -m forecast.snapshot
uv run python -m forecast.backtest   # baselines, TinyCycle and LightGBM, about 13 minutes
uv run python -m forecast.train      # MLflow run, registry and champion decision
uv run python -m forecast.seed_backtest
uv run python -m forecast.monitor    # scores and drift, writes results/monitoring.json
uv run python -m scripts.render_readme
```
