"""Generate and validate a deterministic synthetic customer churn dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets_90d",
    "late_payments_12m",
    "weekly_usage_hours",
    "satisfaction_score",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "payment_method",
    "autopay",
    "paperless_billing",
    "region",
]

TARGET = "churned"
ID_COLUMN = "customer_id"


def generate_synthetic_customers(n_customers: int = 4_000, seed: int = 42) -> pd.DataFrame:
    """Return reproducible customer records with a probabilistic churn outcome."""
    if n_customers < 100:
        raise ValueError("n_customers must be at least 100")

    rng = np.random.default_rng(seed)
    contract_type = rng.choice(
        ["Monthly", "One year", "Two year"], n_customers, p=[0.56, 0.27, 0.17]
    )
    internet_service = rng.choice(
        ["Fiber", "DSL", "None"], n_customers, p=[0.51, 0.38, 0.11]
    )
    payment_method = rng.choice(
        ["Card", "Bank transfer", "Electronic check"],
        n_customers,
        p=[0.42, 0.33, 0.25],
    )
    region = rng.choice(["Marmara", "Aegean", "Central", "Mediterranean"], n_customers)

    tenure_months = np.clip(
        rng.gamma(shape=2.1, scale=15.5, size=n_customers), 1, 72
    ).round().astype(int)
    autopay = np.where(rng.random(n_customers) < 0.58, "Yes", "No")
    paperless = np.where(rng.random(n_customers) < 0.68, "Yes", "No")

    service_charge = np.select(
        [internet_service == "Fiber", internet_service == "DSL"],
        [76.0, 48.0],
        default=25.0,
    )
    monthly_charges = np.clip(
        service_charge + rng.normal(0, 11, n_customers), 18, 125
    ).round(2)
    support_tickets = np.clip(
        rng.poisson(0.7 + (internet_service == "Fiber") * 0.35), 0, 7
    )
    late_payments = np.clip(rng.poisson(0.65 + (autopay == "No") * 0.7), 0, 8)
    weekly_usage = np.clip(
        rng.normal(
            9.8
            + (internet_service == "Fiber") * 2.4
            - (internet_service == "None") * 6.5,
            4.0,
            n_customers,
        ),
        0,
        32,
    ).round(1)
    satisfaction = np.clip(
        4.3
        - support_tickets * 0.35
        - late_payments * 0.08
        + rng.normal(0, 0.65, n_customers),
        1,
        5,
    ).round(1)

    log_odds = (
        -1.25
        + 1.05 * (contract_type == "Monthly")
        + 0.25 * (contract_type == "One year")
        - 0.75 * (contract_type == "Two year")
        - 0.035 * tenure_months
        + 0.011 * (monthly_charges - 60)
        + 0.36 * support_tickets
        + 0.24 * late_payments
        - 0.48 * (satisfaction - 3)
        - 0.055 * (weekly_usage - 9)
        - 0.38 * (autopay == "Yes")
        + 0.22 * (payment_method == "Electronic check")
        + rng.normal(0, 0.25, n_customers)
    )
    churn_probability = 1 / (1 + np.exp(-log_odds))
    churned = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            ID_COLUMN: [f"CUS-{index:05d}" for index in range(1, n_customers + 1)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "autopay": autopay,
            "paperless_billing": paperless,
            "support_tickets_90d": support_tickets,
            "late_payments_12m": late_payments,
            "weekly_usage_hours": weekly_usage,
            "satisfaction_score": satisfaction,
            "region": region,
            TARGET: churned,
        }
    )


def validate_dataset(data: pd.DataFrame) -> dict[str, float | int]:
    """Fail fast on material data issues and return compact quality statistics."""
    required = {ID_COLUMN, TARGET, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES}
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    if data[ID_COLUMN].duplicated().any():
        raise ValueError("customer_id must be unique")
    if data[list(required)].isna().any().any():
        raise ValueError("Required columns cannot contain null values")
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("churned must be binary")
    if not data["satisfaction_score"].between(1, 5).all():
        raise ValueError("satisfaction_score must be between 1 and 5")

    return {
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "duplicate_customers": int(data[ID_COLUMN].duplicated().sum()),
        "missing_values": int(data[list(required)].isna().sum().sum()),
        "churn_rate": float(data[TARGET].mean()),
    }


def write_synthetic_dataset(
    path: Path, n_customers: int = 4_000, seed: int = 42
) -> pd.DataFrame:
    """Create, validate, and save the demo dataset."""
    data = generate_synthetic_customers(n_customers=n_customers, seed=seed)
    validate_dataset(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return data
