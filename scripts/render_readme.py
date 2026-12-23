"""Fill the generated blocks of README.md from results/*.json.

Every number in the README comes from here; nothing between the markers is edited by hand.
Run: uv run python -m scripts.render_readme
"""

import json
import re
from pathlib import Path

from forecast.tinycycle import weight_by_week

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "results"


def _load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def data_table(sources: dict) -> str:
    rows = [
        "| Source | Licence | Coverage | Notes |",
        "| --- | --- | --- | --- |",
    ]
    for s in sources["sources"].values():
        notes = []
        if "counters" in s:
            notes.append(f"{s['counters']} counters, {s['rows']:,} hourly rows")
        if "files" in s:
            notes.append(f"{s['files']} yearly files")
        rows.append(
            f"| [{s['name']}]({s['page']}) | {s['licence']} | {s['first']} to {s['last']} | {'; '.join(notes)} |"
        )
    rows.append("")
    rows.append(
        f"Checked {sources['checked_at'][:10]} by `ingest/sources_report.py`. "
        f"This project ingests from {sources['window_start']} onwards."
    )
    return "\n".join(rows)


def gap_table(report: dict) -> str:
    rule = report["rule"]
    return "\n".join(
        [
            "| Window | Hours | Counters | Kept | Excluded |",
            "| --- | --- | --- | --- | --- |",
            (f"| {report['window_start'][:10]} to {report['window_end'][:10]} | {report['hours_in_window']:,} "
            f"| {report['counters_total']} | {report['counters_kept']} | {report['counters_excluded']} |"),
            "",
            (f"A counter is excluded when more than {rule['max_missing_share']:.0%} of its hours are missing "
            f"(no row, or inside a run of at least {rule['zero_run_hours']} zero hours)."),
        ]
    )


SHORT = {
    "seasonal_naive": "Seasonal naive",
    "seasonal_naive_4w": "4-week average",
    "tinycycle": "TinyCycle",
    "lightgbm": "LightGBM",
}


def _short(name: str, result: dict) -> str:
    return SHORT.get(name, result["models"][name])


def backtest_table(result: dict) -> str:
    """Per-fold MAE for every model, plus interval coverage and width for quantile models."""
    names = list(result["models"])
    interval = [n for n in names if "coverage_80" in result["overall"][n]]
    header = ["Fold", "Week from", "Counters"] + [f"{_short(n, result)} MAE" for n in names]
    for n in interval:
        header += [f"{_short(n, result)} 80% coverage", "Interval width"]
    rows = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]

    def cells(scores: dict, bold: bool = False) -> list[str]:
        out = [f"{scores[n]['mae']:.2f}" for n in names]
        for n in interval:
            out += [f"{scores[n]['coverage_80']:.0%}", f"{scores[n]['interval_width']:.1f}"]
        return [f"**{c}**" for c in out] if bold else out

    for fold in result["folds"]:
        rows.append("| " + " | ".join([str(fold["fold"]), fold["cutoff"][:10], str(fold["counters"])] + cells(fold["models"])) + " |")
    rows.append("| " + " | ".join(["**All folds**", "", ""] + cells(result["overall"], bold=True)) + " |")
    snap = result["snapshot"]
    note = (
        f"{len(result['folds'])} rolling-origin folds, each trained on every hour before its cutoff "
        f"and scored on the next {result['horizon_hours']} hours. Data snapshot "
        f"{snap['start'][:10]} to {snap['end'][:10]}, {snap['counters']} counters. "
        "Scores pool every counter-hour with a known count."
    )
    return "\n".join([*rows, "", note])


def overall_table(result: dict) -> str:
    """MAE, RMSE and sMAPE over all folds, and each model's MAE change against seasonal naive."""
    names = list(result["models"])
    base = result["overall"].get("seasonal_naive")
    rows = [
        "| Model | MAE | RMSE | sMAPE % | MAE vs seasonal naive |",
        "| --- | --- | --- | --- | --- |",
    ]
    for n in names:
        s = result["overall"][n]
        change = "" if base is None or n == "seasonal_naive" else f"{(s['mae'] - base['mae']) / base['mae']:+.1%}"
        rows.append(f"| {result['models'][n]} | {s['mae']:.2f} | {s['rmse']:.2f} | {s['smape']:.1f} | {change} |")
    return "\n".join(rows)


def _change(mae: float, other: float) -> float:
    return (mae - other) / other


def _against(mae: float, other: float, name: str) -> str:
    change = _change(mae, other)
    return f"{abs(change):.1%} {'above' if change > 0 else 'below'} {name} ({other:.2f})"


def _fold_list(folds: list[int]) -> str:
    if not folds:
        return "no fold"
    if len(folds) == 1:
        return f"fold {folds[0]}"
    return f"folds {', '.join(map(str, folds[:-1]))} and {folds[-1]}"


def tinycycle_block(result: dict) -> str:
    """TinyCycle against LightGBM and seasonal naive, what each fold chose, and where the weight sits."""
    rivals = ("lightgbm", "seasonal_naive")
    overall = {n: result["overall"][n]["mae"] for n in ("tinycycle", *rivals)}
    wins = {
        n: _fold_list([f["fold"] for f in result["folds"]
                       if f["models"]["tinycycle"]["mae"] < f["models"][n]["mae"]])
        for n in rivals
    }
    mae = overall["tinycycle"]
    rows = [
        (f"Over all folds its MAE is {mae:.2f}: {_against(mae, overall['lightgbm'], 'LightGBM')} and "
         f"{_against(mae, overall['seasonal_naive'], 'seasonal naive')}. "
         f"It beats LightGBM in {wins['lightgbm']} and seasonal naive in {wins['seasonal_naive']}."),
        "",
        "| Fold | Week from | Block | Blocks used | Numbers fitted | λ | τ | Mean correction | Gain |",
        "|" + " --- |" * 9,
    ]
    for fold in result["folds"]:
        fit = fold["fitted"]["tinycycle"]
        cells = [fold["fold"], fold["cutoff"][:10], f"{fit['period']} h", fit["blocks"], fit["numbers"],
                 f"{fit['lambda']:g}", f"{fit['tau']:g}", "yes" if fit["mean_correction"] else "no",
                 f"{fit['gain']:.3f}"]
        rows.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join([*rows, "", *_weight_rows(result)])


def _weight_rows(result: dict) -> list[str]:
    """Weight by age of the data, one group of columns per block length, averaged over its folds."""
    fits = [f["fitted"]["tinycycle"] for f in result["folds"]]
    columns = {}
    for period in sorted({f["period"] for f in fits}):
        tables = [weight_by_week(f["weights"], period, result["horizon_hours"])
                  for f in fits if f["period"] == period]
        mean = sum(t.reindex(range(1, 32), fill_value=0.0) for t in tables) / len(tables)
        mean = mean.groupby(mean.index.where(mean.index <= 4, 5)).sum()
        columns[f"{period} h blocks, same weekday"] = mean["same_weekday"]
        if period % 168:
            columns[f"{period} h blocks, other days"] = mean["other_days"]
    rows = ["Share of the forecast that comes from each earlier week, averaged over the seven forecast days:", "",
            "| Weeks before the forecast | " + " | ".join(columns) + " |", "|" + " --- |" * (len(columns) + 1)]
    for week in range(1, 6):
        rows.append(f"| {week if week < 5 else '5 and older'} | "
                    + " | ".join(_percent(c[week]) for c in columns.values()) + " |")
    rows.append("| All | " + " | ".join(_percent(c.sum()) for c in columns.values()) + " |")
    return rows


def _percent(share: float) -> str:
    return f"{round(100 * share) + 0}%"


def champion_line(decision: dict) -> str:
    verdict = "promoted to champion" if decision["promote"] else "not promoted"
    line = (
        f"Last training run: model version {decision['candidate_version']}, backtest MAE "
        f"{decision['candidate_mae']:.2f}, {verdict} ({decision['reason']})."
    )
    if "champion_version" in decision:
        role = "Previous champion" if decision["promote"] else "Champion"
        line += f" {role}: version {decision['champion_version']}, MAE {decision['champion_mae']:.2f}."
    return line


def monitoring_table(summary: dict) -> str:
    rows = ["| Forecasts | Days scored | From | To | MAE | 80% coverage |", "| --- | --- | --- | --- | --- | --- |"]
    labels = {"backtest": "Backtest folds (out of sample)", "live": "Live, issued weekly"}
    for source, s in sorted(summary["scores"].items()):
        rows.append(
            f"| {labels.get(source, source)} | {s['days']} | {s['first_day']} | {s['last_day']} "
            f"| {s['mae']:.2f} | {s['coverage_80']:.0%} |"
        )
    drift = summary.get("drift")
    if drift:
        rows += ["", f"Feature drift on {drift['day']} (PSI, alert above {drift['alert_threshold']}):", "",
                 "| Input | PSI |", "| --- | --- |"]
        for feature, value in sorted(drift["psi"].items()):
            flag = " (above threshold)" if value > drift["alert_threshold"] else ""
            rows.append(f"| {feature} | {value:.3f}{flag} |")
    return "\n".join(rows)


def replace_block(text: str, name: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:START -->\n).*?(<!-- {name}:END -->)", re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"README has no {name} block")
    return pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def render(text: str) -> str:
    sources = _load("data_sources.json")
    if sources:
        text = replace_block(text, "DATA", data_table(sources))
    backtest = _load("backtest.json")
    if backtest:
        text = replace_block(text, "BACKTEST", backtest_table(backtest))
        text = replace_block(text, "OVERALL", overall_table(backtest))
        text = replace_block(text, "TINYCYCLE", tinycycle_block(backtest))
    monitoring = _load("monitoring.json")
    if monitoring:
        text = replace_block(text, "MONITORING", monitoring_table(monitoring))
    champion = _load("champion.json")
    if champion:
        text = replace_block(text, "CHAMPION", champion_line(champion))
    gaps = _load("gap_report.json")
    if gaps:
        text = replace_block(text, "GAPS", gap_table(gaps))
    return text


def main() -> None:
    README.write_text(render(README.read_text()))
    print(f"updated {README}")


if __name__ == "__main__":
    main()
