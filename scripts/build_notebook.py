"""Build the reader-facing notebook from the latest executed pipeline results."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "customer_churn_risk_model.ipynb"


def percent(value: float) -> str:
    return f"{value:.1%}"


def build_notebook() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    test = metrics["test_metrics"]
    top_decile = metrics["risk_deciles"][0]

    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    }
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(
            f"""# Customer Churn Risk Model

## tl;dr

- A **{metrics['selected_model']}** reached **{test['roc_auc']:.3f} ROC-AUC** and **{test['pr_auc']:.3f} PR-AUC** on a held-out test set.
- The validation-selected threshold of **{metrics['decision_threshold']:.2f}** captured **{percent(test['recall'])}** of churners with **{percent(test['precision'])}** precision.
- The highest-risk decile had a **{percent(top_decile['churn_rate'])}** observed churn rate, or **{top_decile['lift_vs_average']:.1f}×** the test-set average.

> **Scope:** This is a deterministic, synthetic portfolio dataset. Results demonstrate a reproducible modeling workflow; they are not evidence about real customers."""
        ),
        nbf.v4.new_markdown_cell(
            """## Context & Methods

The goal is to rank customers for a limited retention outreach program. We compare a no-skill baseline, logistic regression, and random forest. Model selection uses validation PR-AUC because churn is imbalanced; the operating threshold is chosen on validation data to capture at least 75% of churners while maximizing precision.

### Key Assumptions

- Each row represents one active customer at a shared scoring date.
- `churned = 1` means the customer left during the following observation window.
- No causal claim is made: model coefficients describe predictive association only.
- A real deployment would require cost-sensitive thresholding, temporal validation, drift monitoring, and privacy/fairness review."""
        ),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import sys
import pandas as pd
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_pipeline

SEED = 42
result = run_pipeline(PROJECT_ROOT, seed=SEED)
pd.set_option("display.max_columns", 20)"""
        ),
        nbf.v4.new_markdown_cell(
            """## Data

The generator creates 4,000 customer-level records with contract, service, billing, support, usage, and satisfaction signals. The fixed seed makes the dataset and results fully reproducible."""
        ),
        nbf.v4.new_code_cell(
            """quality_summary = pd.Series(result.quality, name="value").to_frame()
quality_summary"""
        ),
        nbf.v4.new_code_cell(
            """data = pd.read_csv(PROJECT_ROOT / "data" / "synthetic_customer_churn.csv")
data.head()"""
        ),
        nbf.v4.new_markdown_cell(
            """## Results

### 1. Compare candidate models"""
        ),
        nbf.v4.new_code_cell(
            """comparison = result.comparison.copy()
comparison[["roc_auc", "pr_auc", "brier_score"]] = comparison[["roc_auc", "pr_auc", "brier_score"]].round(3)
comparison"""
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=PROJECT_ROOT / 'outputs/charts/model_comparison.png', width=760))"
        ),
        nbf.v4.new_markdown_cell(
            """### 2. Select a retention threshold

The threshold is tuned only on validation data. Test-set metrics below are therefore an honest final check rather than an in-sample score."""
        ),
        nbf.v4.new_code_cell(
            """pd.Series({
    "selected_model": result.selected_model,
    "decision_threshold": result.decision_threshold,
    **result.test_metrics,
}, name="test_result").to_frame()"""
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=PROJECT_ROOT / 'outputs/charts/confusion_matrix.png', width=520))"
        ),
        nbf.v4.new_markdown_cell(
            """### 3. Check ranking value

Risk deciles test whether the model meaningfully concentrates churners at the top of an outreach list."""
        ),
        nbf.v4.new_code_cell("result.risk_deciles.round(3)"),
        nbf.v4.new_code_cell(
            "display(Image(filename=PROJECT_ROOT / 'outputs/charts/risk_deciles.png', width=760))"
        ),
        nbf.v4.new_markdown_cell(
            """### 4. Interpret predictive signals

Coefficients are associations after preprocessing, not causal effects. Positive values increase predicted risk; negative values reduce it."""
        ),
        nbf.v4.new_code_cell("result.feature_importance.head(12).round(3)"),
        nbf.v4.new_code_cell(
            "display(Image(filename=PROJECT_ROOT / 'outputs/charts/feature_importance.png', width=820))"
        ),
        nbf.v4.new_markdown_cell(
            """### 5. Inspect segment performance

A model can look strong overall while missing churners in a business-relevant segment. This slice is a compact diagnostic, not a fairness audit."""
        ),
        nbf.v4.new_code_cell("result.segment_performance.round(3)"),
        nbf.v4.new_markdown_cell(
            """## Takeaways

1. The model creates a useful ranking for outreach, but the chosen threshold intentionally trades precision for recall.
2. Contract commitment, customer tenure, service experience, payment behavior, and engagement should be investigated as retention signals—not treated as proven causes.
3. Before production use, replace the synthetic dataset, use a time-based split, attach intervention costs and benefits, calibrate probabilities, and monitor performance by customer segment."""
        ),
    ]
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK_PATH)


if __name__ == "__main__":
    build_notebook()
