"""Serving model registry: Neon meta.model_registry + model files in Neon Object Storage.

MLflow (local) records every experiment. This registry is what the API (Week 4) reads:
one champion per model name, with its metrics and the object key of its files.

Promotion rule (configs/ml.yaml `promotion`): a new version becomes champion only if
  1. its test MAE beats the best simple baseline by at least `min_gain_vs_baseline`, and
  2. there is no champion yet, or the champion was scored on the same test window and the
     new test MAE is not worse than the champion's (`max_regression_vs_champion`).
Otherwise it is stored as a challenger, with the reason in `decision`.

    python -m ml.registry            list every version
"""
from __future__ import annotations

import pathlib

from psycopg.types.json import Jsonb

from common import neon
from ml.features import cfg


def champion(model_name: str) -> dict | None:
    with neon.connect() as conn:
        cur = conn.execute(
            """SELECT version, algorithm, metrics, params, train_window, artifact_key FROM meta.model_registry
               WHERE model_name = %s AND stage = 'champion'""", (model_name,))
        row = cur.fetchone()
    keys = ["version", "algorithm", "metrics", "params", "train_window", "artifact_key"]
    return None if row is None else dict(zip(keys, row))


def decide(model_name: str, test_mae: float, baseline_mae: float, train_window: dict) -> tuple[bool, str]:
    rule = cfg()["promotion"]
    gain = 1 - test_mae / baseline_mae
    if gain < rule["min_gain_vs_baseline"]:
        return False, f"challenger: {gain:.1%} below baseline, needs {rule['min_gain_vs_baseline']:.0%}"
    current = champion(model_name)
    if current is None:
        return True, f"champion: first version, {gain:.1%} better than baseline"
    same_window = current["train_window"].get("test") == train_window.get("test")
    champ_mae = current["metrics"]["test"]["mae"]
    if same_window and test_mae > champ_mae * (1 + rule["max_regression_vs_champion"]):
        return False, f"challenger: test MAE {test_mae:.4f} worse than champion v{current['version']} ({champ_mae:.4f})"
    return True, (f"champion: test MAE {test_mae:.4f} vs champion v{current['version']} {champ_mae:.4f}"
                  if same_window else f"champion: new test window, {gain:.1%} better than baseline")


def register(*, model_name: str, algorithm: str, files: list[pathlib.Path], metrics: dict, params: dict,
             features: dict, train_window: dict, mlflow_run_id: str | None,
             test_mae: float, baseline_mae: float) -> dict:
    promote, decision = decide(model_name, test_mae, baseline_mae, train_window)
    with neon.connect() as conn:
        version = conn.execute("SELECT coalesce(max(version), 0) + 1 FROM meta.model_registry WHERE model_name = %s",
                               (model_name,)).fetchone()[0]
    prefix = f"models/{model_name}/v{version}"
    for f in files:
        neon.publish_artifact(f, f"{prefix}/{f.name}", kind="model")
    artifact_key = f"{prefix}/{files[0].name}"

    with neon.connect() as conn, conn.transaction():
        if promote:
            conn.execute("UPDATE meta.model_registry SET stage = 'archived' WHERE model_name = %s AND stage = 'champion'",
                         (model_name,))
        conn.execute(
            """INSERT INTO meta.model_registry (model_name, version, stage, algorithm, metrics, params, features,
                                               train_window, artifact_key, mlflow_run_id, decision)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (model_name, version, "champion" if promote else "challenger", algorithm, Jsonb(metrics), Jsonb(params),
             Jsonb(features), Jsonb(train_window), artifact_key, mlflow_run_id, decision))
    print(f"registry {model_name} v{version}: {decision}")
    return {"version": version, "promoted": promote, "decision": decision, "artifact_key": artifact_key}


def main() -> None:
    with neon.connect() as conn:
        rows = conn.execute(
            """SELECT model_name, version, stage, algorithm, (metrics->'test'->>'mae')::float, decision, trained_at
               FROM meta.model_registry ORDER BY model_name, version""").fetchall()
    for r in rows:
        print(f"{r[0]:10} v{r[1]:<3} {r[2]:10} {r[3]:8} test MAE {r[4]:.4f}  {r[6]:%Y-%m-%d %H:%M}  {r[5]}")


if __name__ == "__main__":
    main()
