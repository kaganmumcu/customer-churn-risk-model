"""Customer churn risk modeling package."""

from .data import generate_synthetic_customers, validate_dataset
from .modeling import run_experiment

__all__ = ["generate_synthetic_customers", "validate_dataset", "run_experiment"]
