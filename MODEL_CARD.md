# Model Card: Customer Churn Risk Model

## Model details

- **Model:** Logistic regression with median imputation, standard scaling, and one-hot encoding
- **Task:** Binary classification and customer risk ranking
- **Version:** 1.0 portfolio demo
- **Data:** 4,000 deterministic synthetic customer records
- **Target:** `churned`, a simulated future-period outcome

## Intended use

The model is designed to demonstrate an auditable churn modeling workflow and to prioritize a limited set of customers for hypothetical retention outreach. It is appropriate for education, portfolio review, and experimentation with evaluation methods.

It is not intended for real customer decisions, automated eligibility, pricing, credit, employment, insurance, or other high-impact uses.

## Training and evaluation

The data is split with target stratification into 2,400 training, 800 validation, and 800 test records. Candidate models are compared on validation PR-AUC. The classification threshold is also chosen on validation data, targeting at least 75% recall. Final metrics are computed once on the held-out test set.

| Metric | Test value |
|---|---:|
| ROC-AUC | 0.744 |
| PR-AUC | 0.424 |
| Brier score | 0.124 |
| Accuracy | 59.1% |
| Precision | 26.8% |
| Recall | 80.3% |
| F1 | 40.2% |

At the selected `0.125` threshold, the model correctly flags 110 of 137 churners and misses 27. It also flags 300 non-churners. The highest-risk decile has a 50.0% observed churn rate versus a 17.1% test-set average, producing 2.9× lift.

## Model selection rationale

Random forest scored 0.341 validation PR-AUC, compared with 0.333 for logistic regression. Logistic regression was selected because the gap was within the predefined 0.01 simplicity tolerance and the linear model provides more direct feature-level interpretation.

## Limitations

- The data-generating process is synthetic and intentionally learnable.
- Random stratified splitting does not test future-period generalization.
- Feature relationships are predictive, not causal.
- The threshold ignores real contact costs, offer costs, capacity, and saved-customer value.
- The data excludes protected demographic attributes, so group fairness cannot be assessed.
- Segment metrics have unequal sample sizes; the two-year-contract slice is especially small.
- Probability calibration is summarized only with Brier score and should be examined more deeply before operational use.

## Responsible-use checklist for a real deployment

1. Confirm that every feature exists before the churn observation window and remove leakage.
2. Replace the random split with rolling, time-based validation.
3. Define the cost of false positives and false negatives with business owners.
4. Test probability calibration and choose a threshold from expected value and outreach capacity.
5. Audit performance across legally and ethically relevant customer groups.
6. Run a controlled retention experiment; do not equate model lift with intervention lift.
7. Monitor data drift, calibration, ranking performance, contact outcomes, and complaint rates.
8. Provide human review and a clear path to suppress inappropriate outreach.

## Reproducibility

The random seed is fixed at `42`. The pipeline regenerates the dataset, model results, predictions, metrics, and all charts from source. The executed notebook records the outputs used in this model card.
