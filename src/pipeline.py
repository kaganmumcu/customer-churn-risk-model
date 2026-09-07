"""Run the full synthetic churn modeling workflow and persist its outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import validate_dataset, write_synthetic_dataset
from .modeling import ExperimentResult, run_experiment
from .visualize import build_all_charts


def _round_records(frame: pd.DataFrame, digits: int = 6) -> list[dict]:
    return json.loads(frame.round(digits).to_json(orient="records"))


def serialize_result(result: ExperimentResult) -> dict:
    return {
        "data_quality": result.quality,
        "split_sizes": result.split_sizes,
        "selected_model": result.selected_model,
        "decision_threshold": round(result.decision_threshold, 4),
        "test_metrics": {
            key: round(value, 6) if isinstance(value, float) else value
            for key, value in result.test_metrics.items()
        },
        "model_comparison": _round_records(result.comparison),
        "risk_deciles": _round_records(result.risk_deciles),
        "segment_performance": _round_records(result.segment_performance),
        "top_features": _round_records(result.feature_importance.head(15)),
    }


def run_pipeline(project_root: Path, seed: int = 42) -> ExperimentResult:
    data_path = project_root / "data" / "synthetic_customer_churn.csv"
    data = write_synthetic_dataset(data_path, n_customers=4_000, seed=seed)
    quality = validate_dataset(data)
    result = run_experiment(data, quality=quality, seed=seed)

    outputs_dir = project_root / "outputs"
    charts_dir = outputs_dir / "charts"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    build_all_charts(result, charts_dir)
    result.predictions.to_csv(outputs_dir / "test_predictions.csv", index=False)
    (outputs_dir / "metrics.json").write_text(
        json.dumps(serialize_result(result), indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_pipeline(args.project_root.resolve(), seed=args.seed)
    metrics = result.test_metrics
    print(
        f"Selected {result.selected_model} | threshold={result.decision_threshold:.2f} | "
        f"ROC-AUC={metrics['roc_auc']:.3f} | PR-AUC={metrics['pr_auc']:.3f} | "
        f"recall={metrics['recall']:.3f}"
    )


if __name__ == "__main__":
    main()
