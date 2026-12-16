"""Write the results section of docs/ml_architecture.md from reports/ml/*.json, then the PDF.

    python -m ml.report          (host venv: needs `markdown` and Edge/Chrome for the PDF)

The section sits between the RESULTS markers, so re-running replaces it.
"""
from __future__ import annotations

import json
import subprocess
import sys

from common.config import ROOT

DOC = ROOT / "docs" / "ml_architecture.md"
RESULTS = ROOT / "reports" / "ml"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
NICE = {"last_value_lag_1": "Last value (15 min ago)", "last_value_lag_4": "Last value (60 min ago)",
        "same_slot_last_week": "Same slot last week", "zone_dow_slot_mean": "Zone x weekday x slot mean",
        "zone_pair_mean": "Zone-pair mean", "zone_pair_hour_mean": "Zone-pair x hour mean",
        "distance_at_city_speed": "Distance at city median speed"}


def load(name: str) -> dict | None:
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def demand_section(r: dict) -> str:
    h = r["horizon_minutes"]
    reg = r.get("registry", {})
    rows = [f"| **Model: {r['algorithm']}** | **{r['test']['mae']:.3f}** | {r['test']['wape']:.1%} | "
            f"{r['test']['rmse']:.3f} | {r['test']['bias']:+.3f} |"]
    for b, s in sorted(r["baselines"]["test"].items(), key=lambda kv: kv[1]["mae"]):
        rows.append(f"| {NICE.get(b, b)} | {s['mae']:.3f} | {s['wape']:.1%} | {s['rmse']:.3f} | {s['bias']:+.3f} |")
    cand = ", ".join(f"{a} {m:.4f}" for a, m in r["candidates_val_mae"].items())
    airport = r["test_wape_by_airport"]
    hours = r["test_wape_by_hour"]
    worst = sorted(hours.items(), key=lambda kv: -kv[1])[:3]
    top = list(r["importance"].items())[:6]
    return f"""### Demand, {h} minutes ahead (`{r['model_name']}`)

Test window Mar 16-31, {r['rows']['test']:,} zone-slots. MAE in ride requests per zone per 15-min slot.

| Predictor | Test MAE | WAPE | RMSE | Bias |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

- **{r['gain_vs_baseline_test']:+.1%} MAE vs the best baseline** ({NICE.get(r['best_baseline'], r['best_baseline'])}).
- Validation MAE by algorithm: {cand}; the lower one was kept.
- WAPE airport zones {airport.get('1', float('nan')):.1%}, other zones {airport.get('0', float('nan')):.1%}.
  Hardest hours (highest WAPE): {', '.join(f'{k}:00 ({v:.0%})' for k, v in worst)}, the quiet night hours.
- Top features (share of total gain): {', '.join(f'`{k}` {v:.0%}' for k, v in top)}.
- Registry: **v{reg.get('version', '?')}, {reg.get('decision', 'n/a')}**.
"""


def eta_section(r: dict) -> str:
    reg = r.get("registry", {})
    rows = [f"| **Model: xgboost** | **{r['test']['mae']:.0f} s ({r['test']['mae'] / 60:.1f} min)** | "
            f"{r['test']['wape']:.1%} | {r['test']['p90_abs_err']:.0f} s | {r['test']['bias']:+.0f} s |"]
    for b, s in sorted(r["baselines"]["test"].items(), key=lambda kv: kv[1]["mae"]):
        rows.append(f"| {NICE.get(b, b)} | {s['mae']:.0f} s ({s['mae'] / 60:.1f} min) | {s['wape']:.1%} | "
                    f"{s['p90_abs_err']:.0f} s | {s['bias']:+.0f} s |")
    length = r["test_wape_by_trip_length"]
    order = ["<10 min", "10-20 min", "20-40 min", "40+ min"]
    top = list(r["importance"].items())[:6]
    return f"""### ETA: trip duration (`eta`)

Test window Mar 16-31, {r['rows']['test']:,} sampled trips (train {r['rows']['train']:,}, val {r['rows']['val']:,}).

| Predictor | Test MAE | WAPE | p90 abs error | Bias |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

- **{r['gain_vs_baseline_test']:+.1%} MAE vs the best baseline** ({NICE.get(r['best_baseline'], r['best_baseline'])}); MAPE {r['test_mape']:.1%}.
- WAPE by trip length: {', '.join(f'{k} {length[k]:.0%}' for k in order if k in length)}.
- Top features: {', '.join(f'`{k}` {v:.0%}' for k, v in top)}.
- Registry: **v{reg.get('version', '?')}, {reg.get('decision', 'n/a')}**.
"""


def backtest_section(results: list[dict]) -> str:
    out = ["### Backtest: demand, 6 weekly folds",
           "",
           "Re-trained at each cutoff on all earlier data, then predicted the next 7 days. The backtest uses the XGBoost settings (fixed tree count, no early stopping on future data); the champions are LightGBM, which scored within 0.3% of XGBoost on validation.",
           ""]
    for b in results:
        out += [f"**{b['model_name']}** ({b['trees']} trees): MAE {b['mae_mean']:.3f} ± {b['mae_std']:.3f}; "
                f"beats the best baseline in **{b['folds_beating_baseline']} of {b['n_folds']}** folds, "
                f"mean gain {b['gain_mean']:+.1%}, worst fold {b['gain_min']:+.1%}.",
                "",
                "| Test week | Model MAE | Same slot last week | Zone x weekday x slot mean | Gain |",
                "|---|---:|---:|---:|---:|"]
        for f in b["folds"]:
            out.append(f"| {f['test_days']} | {f['model']['mae']:.3f} | {f['same_slot_last_week']['mae']:.3f} | "
                       f"{f['zone_dow_slot_mean']['mae']:.3f} | {f['gain_vs_best_baseline']:+.1%} |")
        out.append("")
    return "\n".join(out)


def build() -> str:
    parts = ["## 6. Results (Q1 2025)", ""]
    for name in ("demand_h1", "demand_h4"):
        if (r := load(name)):
            parts.append(demand_section(r))
    if (r := load("eta")):
        parts.append(eta_section(r))
    bts = [b for n in ("backtest_demand_h1", "backtest_demand_h4") if (b := load(n))]
    if bts:
        parts.append(backtest_section(bts))
    return "\n".join(parts)


def main() -> None:
    doc = DOC.read_text(encoding="utf-8")
    section = f"{START}\n{build()}\n{END}"
    if START in doc:
        doc = doc[:doc.index(START)] + section + doc[doc.index(END) + len(END):]
    else:
        doc = doc.replace("RESULTS_PLACEHOLDER", section)
    DOC.write_text(doc, encoding="utf-8")
    print(f"updated {DOC}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "docs" / "md_to_pdf.py"), str(DOC)], check=True)


if __name__ == "__main__":
    main()
