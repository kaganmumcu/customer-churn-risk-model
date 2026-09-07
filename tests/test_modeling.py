from __future__ import annotations

import unittest

import numpy as np

from src.data import generate_synthetic_customers, validate_dataset
from src.modeling import choose_threshold, run_experiment, split_data


class ChurnModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = generate_synthetic_customers(n_customers=500, seed=7)

    def test_generation_is_deterministic(self) -> None:
        again = generate_synthetic_customers(n_customers=500, seed=7)
        self.assertTrue(self.data.equals(again))

    def test_dataset_quality_contract(self) -> None:
        quality = validate_dataset(self.data)
        self.assertEqual(quality["rows"], 500)
        self.assertEqual(quality["duplicate_customers"], 0)
        self.assertEqual(quality["missing_values"], 0)
        self.assertGreater(quality["churn_rate"], 0)
        self.assertLess(quality["churn_rate"], 1)

    def test_split_is_disjoint_and_complete(self) -> None:
        train, validation, test = split_data(self.data, seed=7)
        train_ids = set(train["customer_id"])
        validation_ids = set(validation["customer_id"])
        test_ids = set(test["customer_id"])
        self.assertFalse(train_ids & validation_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(validation_ids & test_ids)
        self.assertEqual(len(train) + len(validation) + len(test), len(self.data))

    def test_threshold_targets_recall(self) -> None:
        truth = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        probability = np.array([0.9, 0.8, 0.6, 0.4, 0.7, 0.3, 0.2, 0.1])
        threshold = choose_threshold(truth, probability, minimum_recall=0.75)
        recall = ((probability >= threshold) & (truth == 1)).sum() / (
            truth == 1
        ).sum()
        self.assertGreaterEqual(recall, 0.75)

    def test_end_to_end_experiment_outputs_probabilities(self) -> None:
        quality = validate_dataset(self.data)
        result = run_experiment(self.data, quality=quality, seed=7)
        self.assertTrue(
            result.predictions["churn_probability"].between(0, 1).all()
        )
        self.assertEqual(len(result.risk_deciles), 10)
        self.assertGreater(result.test_metrics["roc_auc"], 0.5)


if __name__ == "__main__":
    unittest.main()
