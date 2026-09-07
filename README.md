# Customer Churn Risk Model

A compact, end-to-end machine learning project that ranks customers for retention outreach using a deterministic synthetic dataset.

![Observed churn by predicted-risk decile](outputs/charts/risk_deciles.png)

## Results at a glance

| Metric | Held-out test result |
|---|---:|
| ROC-AUC | **0.744** |
| PR-AUC | **0.424** |
| Recall | **80.3%** |
| Precision | **26.8%** |
| Highest-risk decile churn rate | **50.0%** |
| Highest-risk decile lift | **2.9×** |

The selected logistic regression model finds roughly four out of five churners at a validation-tuned threshold of `0.125`. This operating point favors coverage over precision: many flagged customers will not churn, so outreach cost and capacity should determine the production threshold.

> **Data note:** All customer records in this repository are synthetic. The project demonstrates methodology and software quality; it does not describe real customers or business performance.

## What this project demonstrates

- Reproducible synthetic data generation and explicit data-quality checks
- Leakage-aware 60/20/20 train, validation, and test separation
- Mixed numeric/categorical preprocessing with scikit-learn pipelines
- Comparison against a no-skill baseline and a non-linear model
- Model selection that favors interpretability when performance is effectively tied
- Business-aware threshold tuning with a minimum recall target
- Test-set evaluation, risk-decile lift, feature interpretation, and segment diagnostics
- Executed notebook, reusable Python modules, generated artifacts, and automated tests

```mermaid
flowchart LR
    A[Synthetic customers] --> B[Quality checks]
    B --> C[60/20/20 split]
    C --> D[Preprocessing]
    D --> E[Model comparison]
    E --> F[Validation threshold]
    F --> G[Final test]
    G --> H[Risk ranking and interpretation]
```

## Model comparison

![Validation PR-AUC by model](outputs/charts/model_comparison.png)

Random forest achieved `0.341` validation PR-AUC and logistic regression achieved `0.333`. Because the difference was below the predefined `0.01` simplicity tolerance, logistic regression was selected for its clearer feature-level interpretation. The test set was used only once for the final evaluation.

## Interpreting the model

![Most influential model features](outputs/charts/feature_importance.png)

The strongest predictive associations include contract commitment, tenure, monthly charges, satisfaction, usage, and payment behavior. Coefficients are associations after preprocessing—not evidence that changing a feature will cause retention.

## Repository structure

```text
.
├── data/                       # Deterministic synthetic customer data
├── notebooks/                  # Executed, reader-facing analysis
├── outputs/                    # Metrics, predictions, and charts
├── scripts/                    # Notebook builder
├── src/                        # Data, modeling, visualization, pipeline
├── tests/                      # Data and modeling checks
├── MODEL_CARD.md               # Intended use, limitations, governance
└── requirements.txt
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
python -m unittest discover -s tests -v
jupyter nbconvert --execute --to notebook --inplace notebooks/customer_churn_risk_model.ipynb
```

Open [`notebooks/customer_churn_risk_model.ipynb`](notebooks/customer_churn_risk_model.ipynb) for the full narrative and executed outputs.

## Evaluation design

- **Primary ranking metric:** PR-AUC, appropriate for the 17.2% churn class.
- **Secondary metrics:** ROC-AUC, Brier score, precision, recall, F1, and accuracy.
- **Selection:** Validation PR-AUC, with a documented preference for logistic regression within `0.01` of the best candidate.
- **Threshold:** Highest-precision validation threshold that retains at least 75% recall.
- **Final check:** A stratified test set of 800 customers, untouched during model and threshold selection.

## Limitations and next steps

This portfolio model is not production-ready. A real implementation should use a time-based holdout, verify label timing and feature availability, tune the threshold with intervention economics, calibrate probabilities, evaluate protected-group fairness, monitor drift, and run a randomized retention experiment before claiming business impact. See [MODEL_CARD.md](MODEL_CARD.md) for details.

## License

[MIT](LICENSE)
