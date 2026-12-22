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
| 1 | 2026-09-07 | 95 | 16.73 | 41.52 | 27.37 | 17.14 | 82% | 72.4 |
| 2 | 2026-09-14 | 95 | 14.76 | 30.89 | 23.56 | 14.85 | 87% | 70.6 |
| 3 | 2026-09-21 | 95 | 17.94 | 20.22 | 19.65 | 21.51 | 84% | 70.7 |
| 4 | 2026-09-28 | 95 | 22.37 | 17.45 | 19.00 | 26.31 | 82% | 77.9 |
| 5 | 2026-10-05 | 95 | 20.47 | 18.63 | 18.76 | 17.17 | 85% | 68.3 |
| 6 | 2026-10-12 | 95 | 20.69 | 18.77 | 17.61 | 16.82 | 79% | 50.4 |
| 7 | 2026-10-19 | 95 | 35.64 | 38.12 | 27.98 | 20.48 | 70% | 50.0 |
| 8 | 2026-10-26 | 94 | 20.48 | 21.78 | 14.53 | 17.69 | 71% | 50.4 |
| **All folds** |  |  | **20.86** | **25.93** | **20.98** | **18.78** | **80%** | **63.7** |

8 rolling-origin folds, each trained on every hour before its cutoff and scored on the next 168 hours. Data snapshot 2024-01-01 to 2026-11-05, 95 counters. Scores pool every counter-hour with a known count.
<!-- BACKTEST:END -->

<!-- OVERALL:START -->
| Model | MAE | RMSE | sMAPE % | MAE vs seasonal naive |
| --- | --- | --- | --- | --- |
| Seasonal naive (same hour last week) | 20.86 | 41.85 | 32.2 |  |
| Seasonal naive, 4-week average | 25.93 | 50.67 | 33.4 | +24.3% |
| TinyCycle (at most 31 numbers) | 20.98 | 40.53 | 31.5 | +0.6% |
| LightGBM (median) | 18.78 | 37.49 | 29.4 | -10.0% |
<!-- OVERALL:END -->

<!-- CHAMPION:START -->
Last training run: model version 3, backtest MAE 19.16, promoted to champion (beats the champion). Previous champion: version 1, MAE 19.80.
<!-- CHAMPION:END -->

The LightGBM interval holds close to its 80% target in ordinary weeks and falls short in both
Toussaint school-holiday weeks (see Limitations).

The backtest tables match past hours by Paris clock time. The picture, the champion line and the
monitoring table further down still come from a model trained before that change.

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
when the new version beats the current champion's backtest MAE on the same snapshot.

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
Over all folds its MAE is 20.98: 11.7% above LightGBM (18.78) and 0.6% above seasonal naive (20.86). It beats LightGBM in folds 3, 4 and 8 and seasonal naive in folds 4, 5, 6, 7 and 8.

| Fold | Week from | Block | Blocks used | Numbers fitted | λ | τ | Mean correction | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-09-07 | 24 h | 28 | 29 | 0 | 28 | no | 0.041 |
| 2 | 2026-09-14 | 24 h | 28 | 29 | 0 | 28 | no | 0.047 |
| 3 | 2026-09-21 | 24 h | 28 | 29 | 0 | 28 | no | 0.044 |
| 4 | 2026-09-28 | 24 h | 28 | 29 | 0 | 28 | no | 0.042 |
| 5 | 2026-10-05 | 24 h | 28 | 29 | 0 | 28 | no | 0.034 |
| 6 | 2026-10-12 | 168 h | 30 | 31 | 3 | 28 | no | 0.158 |
| 7 | 2026-10-19 | 168 h | 30 | 31 | 10 | 28 | no | 0.159 |
| 8 | 2026-10-26 | 168 h | 30 | 31 | 30 | 28 | yes | 0.200 |

Share of the forecast that comes from each earlier week, averaged over the seven forecast days:

| Weeks before the forecast | 24 h blocks, same weekday | 24 h blocks, other days | 168 h blocks, same weekday |
| --- | --- | --- | --- |
| 1 | 32% | 46% | 40% |
| 2 | 16% | -13% | 11% |
| 3 | 14% | -11% | 4% |
| 4 | 12% | 0% | 3% |
| 5 and older | 0% | 0% | 43% |
| All | 75% | 22% | 101% |
<!-- TINYCYCLE:END -->

λ pulls the weights of older blocks towards each other, τ sets how fast the last-hour term fades (in
blocks), and mean correction makes the forecast lean on the recent average instead of the long-run one.

What happens in each stretch:

- Folds 1 and 2 follow the quiet weeks of August. TinyCycle still gives those weeks some weight and
  forecasts too low, while seasonal naive only looks at last week and catches up at once.
- In folds 3 and 4 it beats LightGBM, which forecast too high in both weeks.
- Folds 7 and 8 are the Toussaint school holidays. TinyCycle has no calendar, so in fold 7 it expects
  ordinary weeks and lands far too high; a windy, wet Friday and Saturday made that worse. By fold 8
  last week was a holiday week too, so copying the recent past works again, and it beats every other
  model.

Last week counts most. With daily blocks, the other days add weight for last week and take it away for
the two weeks before, so the forecast moves up or down with how busy last week was compared with those
weeks. With weekly blocks, last week gets the largest single weight and the rest is spread thinly over the
older weeks.

The settings (block length, number of blocks, λ, τ, mean correction) are chosen again for each fold.
Every candidate is fitted on data that stops 52 weeks before the cutoff, then scored on those 52 weeks,
and the lowest MAE wins. The winner is fitted again on everything before the cutoff. This rule was
written down before any test week was scored and has not changed since. One other thing did change
after the first scores: in fold 8 forecasts arrived an hour early, so all models moved from UTC hours
to Paris clock time.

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
data before that Monday (`forecast.live --retrain`), because the current champion had already seen
part of that week.

<!-- MONITORING:START -->
| Forecasts | Days scored | From | To | MAE | 80% coverage |
| --- | --- | --- | --- | --- | --- |
| Backtest folds (out of sample) | 56 | 2026-09-07 | 2026-11-01 | 19.16 | 79% |
| Live, issued weekly | 4 | 2026-11-02 | 2026-11-05 | 17.16 | 72% |

Feature drift on 2026-11-05 (PSI, alert above 0.2):

| Input | PSI |
| --- | --- |
| count | 0.085 |
| weather_cloud_cover | 0.207 (above threshold) |
| weather_precipitation | 0.000 |
| weather_relative_humidity_2m | 0.294 (above threshold) |
| weather_temperature_2m | 0.091 |
| weather_wind_speed_10m | 0.128 |
<!-- MONITORING:END -->

The weather inputs drift through autumn 2026, which has been unusually warm and dry in Paris. The
observed weather archive shows the same, so the alert reflects a real change in the inputs, not a
data fault.

## Limitations

- The Toussaint school holidays are still poorly covered, and the model has seen only two earlier
  Toussaint breaks. Most of the misses fall on Friday and Saturday of the first week, which were windy
  and wet, and from Friday to Sunday of the second, when "last week" was that bad weekend.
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
| 2024-01-01 to 2026-11-05 | 24,959 | 187 | 95 | 92 |

A counter is excluded when more than 10% of its hours are missing (no row, or inside a run of at least 24 zero hours).
<!-- GAPS:END -->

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
uv run python -m forecast.backtest   # baselines, TinyCycle and LightGBM, about 12 minutes
uv run python -m forecast.train      # MLflow run, registry and champion decision
uv run python -m forecast.seed_backtest
uv run python -m forecast.monitor    # scores and drift, writes results/monitoring.json
uv run python -m scripts.render_readme
```
