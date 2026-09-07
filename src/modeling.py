"""Train, compare, interpret, and evaluate churn classifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, ID_COLUMN, NUMERIC_FEATURES, TARGET


@dataclass
class ExperimentResult:
    quality: dict[str, float | int]
    split_sizes: dict[str, int]
    comparison: pd.DataFrame
    selected_model: str
    decision_threshold: float
    test_metrics: dict[str, float | int]
    confusion: np.ndarray
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame
    risk_deciles: pd.DataFrame
    segment_performance: pd.DataFrame
    model: Pipeline


def split_data(
    data: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic 60/20/20 stratified train, validation, and test sets."""
    train, remainder = train_test_split(
        data, test_size=0.4, random_state=seed, stratify=data[TARGET]
    )
    validation, test = train_test_split(
        remainder, test_size=0.5, random_state=seed, stratify=remainder[TARGET]
    )
    return train.copy(), validation.copy(), test.copy()


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def candidate_models(seed: int = 42) -> dict[str, Pipeline]:
    """Return a baseline and two defensible, portfolio-sized candidates."""
    return {
        "Dummy baseline": Pipeline(
            [("preprocess", build_preprocessor()), ("model", DummyClassifier(strategy="prior"))]
        ),
        "Logistic regression": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(max_iter=2_000, random_state=seed),
                ),
            ]
        ),
        "Random forest": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=8,
                        min_samples_leaf=8,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def probability_metrics(
    y_true: pd.Series | np.ndarray, probability: np.ndarray
) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
    }


def classification_metrics(
    y_true: pd.Series | np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, float | int]:
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        **probability_metrics(y_true, probability),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def choose_threshold(
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
    minimum_recall: float = 0.75,
) -> float:
    """Maximize precision while capturing at least minimum_recall of churners."""
    candidates: list[tuple[float, float, float]] = []
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = (probability >= threshold).astype(int)
        recall = recall_score(y_true, predicted, zero_division=0)
        precision = precision_score(y_true, predicted, zero_division=0)
        if recall >= minimum_recall:
            candidates.append((precision, recall, float(threshold)))
    if candidates:
        return max(candidates, key=lambda item: (item[0], item[1], item[2]))[2]

    fallback_scores = []
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = (probability >= threshold).astype(int)
        fallback_scores.append(
            (f1_score(y_true, predicted, zero_division=0), float(threshold))
        )
    return max(fallback_scores)[1]


def select_model(comparison: pd.DataFrame, simplicity_tolerance: float = 0.01) -> str:
    """Prefer interpretable logistic regression when performance is effectively tied."""
    eligible = comparison[comparison["model"] != "Dummy baseline"].copy()
    best_pr_auc = float(eligible["pr_auc"].max())
    logistic_score = float(
        eligible.loc[eligible["model"] == "Logistic regression", "pr_auc"].iloc[0]
    )
    if best_pr_auc - logistic_score <= simplicity_tolerance:
        return "Logistic regression"
    return str(eligible.sort_values("pr_auc", ascending=False).iloc[0]["model"])


def extract_feature_importance(model: Pipeline) -> pd.DataFrame:
    names = model.named_steps["preprocess"].get_feature_names_out()
    estimator = model.named_steps["model"]
    if hasattr(estimator, "coef_"):
        importance = estimator.coef_[0]
        measure = "coefficient"
    else:
        importance = estimator.feature_importances_
        measure = "importance"
    cleaned_names = [
        name.replace("numeric__", "").replace("categorical__", "") for name in names
    ]
    frame = pd.DataFrame({"feature": cleaned_names, measure: importance})
    frame["absolute_importance"] = frame[measure].abs()
    return frame.sort_values("absolute_importance", ascending=False).reset_index(drop=True)


def build_risk_deciles(predictions: pd.DataFrame) -> pd.DataFrame:
    ranked = predictions.copy()
    ranked["risk_decile"] = pd.qcut(
        ranked["churn_probability"].rank(method="first", ascending=False),
        q=10,
        labels=range(1, 11),
    ).astype(int)
    summary = (
        ranked.groupby("risk_decile", observed=True)
        .agg(
            customers=(TARGET, "size"),
            churners=(TARGET, "sum"),
            churn_rate=(TARGET, "mean"),
        )
        .reset_index()
        .sort_values("risk_decile")
    )
    base_rate = float(ranked[TARGET].mean())
    summary["lift_vs_average"] = summary["churn_rate"] / base_rate
    return summary


def segment_metrics(predictions: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    for contract, group in predictions.groupby("contract_type"):
        metrics = classification_metrics(
            group[TARGET], group["churn_probability"].to_numpy(), threshold
        )
        rows.append(
            {
                "contract_type": contract,
                "customers": len(group),
                "churn_rate": float(group[TARGET].mean()),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
            }
        )
    return pd.DataFrame(rows).sort_values("contract_type").reset_index(drop=True)


def run_experiment(
    data: pd.DataFrame, quality: dict[str, float | int], seed: int = 42
) -> ExperimentResult:
    train, validation, test = split_data(data, seed=seed)
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    trained_models: dict[str, Pipeline] = {}
    comparison_rows = []

    for name, model in candidate_models(seed=seed).items():
        model.fit(train[feature_columns], train[TARGET])
        validation_probability = model.predict_proba(validation[feature_columns])[:, 1]
        comparison_rows.append(
            {"model": name, **probability_metrics(validation[TARGET], validation_probability)}
        )
        trained_models[name] = model

    comparison = (
        pd.DataFrame(comparison_rows)
        .sort_values("pr_auc", ascending=False)
        .reset_index(drop=True)
    )
    selected_name = select_model(comparison)
    selected_model = trained_models[selected_name]
    validation_probability = selected_model.predict_proba(validation[feature_columns])[:, 1]
    threshold = choose_threshold(
        validation[TARGET], validation_probability, minimum_recall=0.75
    )

    test_probability = selected_model.predict_proba(test[feature_columns])[:, 1]
    test_metrics = classification_metrics(test[TARGET], test_probability, threshold)
    predicted = (test_probability >= threshold).astype(int)
    confusion = confusion_matrix(test[TARGET], predicted, labels=[0, 1])
    predictions = test[[ID_COLUMN, TARGET, "contract_type", "region"]].copy()
    predictions["churn_probability"] = test_probability
    predictions["predicted_churn"] = predicted
    predictions = predictions.sort_values(
        "churn_probability", ascending=False
    ).reset_index(drop=True)

    return ExperimentResult(
        quality=quality,
        split_sizes={"train": len(train), "validation": len(validation), "test": len(test)},
        comparison=comparison,
        selected_model=selected_name,
        decision_threshold=threshold,
        test_metrics=test_metrics,
        confusion=confusion,
        predictions=predictions,
        feature_importance=extract_feature_importance(selected_model),
        risk_deciles=build_risk_deciles(predictions),
        segment_performance=segment_metrics(predictions, threshold),
        model=selected_model,
    )
