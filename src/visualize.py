"""Create portfolio-ready, reproducible model evaluation charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INK = "#17212B"
BLUE = "#2878B5"
BLUE_LIGHT = "#9CC6E3"
GOLD = "#D9A441"
GRID = "#D9E1E8"
BACKGROUND = "#FAFBFC"


def _style_axis(axis: plt.Axes) -> None:
    axis.set_facecolor(BACKGROUND)
    axis.tick_params(colors=INK, labelsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)


def _save(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_dir / f"{stem}.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        output_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white"
    )
    plt.close(figure)


def plot_model_comparison(comparison: pd.DataFrame, output_dir: Path) -> None:
    ordered = comparison.sort_values("pr_auc")
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    colors = [
        BLUE if model != "Dummy baseline" else BLUE_LIGHT for model in ordered["model"]
    ]
    bars = axis.barh(
        ordered["model"],
        ordered["pr_auc"],
        color=colors,
        edgecolor=INK,
        linewidth=0.5,
    )
    axis.bar_label(bars, fmt="%.3f", padding=4, color=INK, fontsize=9)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Validation PR-AUC", color=INK)
    axis.set_title(
        "Model comparison", loc="left", color=INK, weight="bold", pad=28
    )
    axis.text(
        0,
        1.01,
        "Held-out validation set; higher is better",
        transform=axis.transAxes,
        color="#52606D",
        fontsize=9,
    )
    axis.xaxis.grid(True, color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    _style_axis(axis)
    _save(figure, output_dir, "model_comparison")


def plot_confusion_matrix(confusion: np.ndarray, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(4.8, 4.1))
    axis.imshow(confusion, cmap="Blues", vmin=0)
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{confusion[row, column]:,}",
                ha="center",
                va="center",
                color=INK,
                weight="bold",
            )
    axis.set_xticks([0, 1], ["Stay", "Churn"])
    axis.set_yticks([0, 1], ["Stay", "Churn"])
    axis.set_xlabel("Predicted label", color=INK)
    axis.set_ylabel("Actual label", color=INK)
    axis.set_title(
        "Test-set confusion matrix", loc="left", color=INK, weight="bold", pad=28
    )
    axis.text(
        0,
        1.01,
        "Threshold selected on validation data",
        transform=axis.transAxes,
        color="#52606D",
        fontsize=9,
    )
    _style_axis(axis)
    _save(figure, output_dir, "confusion_matrix")


def plot_risk_deciles(
    risk_deciles: pd.DataFrame, base_rate: float, output_dir: Path
) -> None:
    figure, axis = plt.subplots(figsize=(7.4, 4.2))
    bars = axis.bar(
        risk_deciles["risk_decile"].astype(str),
        risk_deciles["churn_rate"],
        color=BLUE,
        edgecolor=INK,
        linewidth=0.5,
    )
    axis.axhline(
        base_rate,
        color=INK,
        linestyle="--",
        linewidth=1.2,
        label=f"Average: {base_rate:.1%}",
    )
    axis.bar_label(
        bars,
        labels=[f"{value:.0%}" for value in risk_deciles["churn_rate"]],
        padding=3,
        fontsize=8,
        color=INK,
    )
    axis.set_ylim(
        0, max(risk_deciles["churn_rate"].max() * 1.2, base_rate * 1.4)
    )
    axis.set_xlabel("Risk decile (1 = highest predicted risk)", color=INK)
    axis.set_ylabel("Observed churn rate", color=INK)
    axis.set_title(
        "Observed churn by predicted-risk decile",
        loc="left",
        color=INK,
        weight="bold",
        pad=28,
    )
    axis.text(
        0,
        1.01,
        "Held-out test customers; 80 customers per decile",
        transform=axis.transAxes,
        color="#52606D",
        fontsize=9,
    )
    axis.legend(frameon=False, loc="upper right")
    axis.yaxis.grid(True, color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    _style_axis(axis)
    _save(figure, output_dir, "risk_deciles")


def plot_feature_importance(
    feature_importance: pd.DataFrame, output_dir: Path, top_n: int = 12
) -> None:
    value_column = (
        "coefficient" if "coefficient" in feature_importance.columns else "importance"
    )
    selected = feature_importance.head(top_n).sort_values(value_column)
    values = selected[value_column]
    colors = [GOLD if value < 0 else BLUE for value in values]
    figure, axis = plt.subplots(figsize=(8.2, 5.0))
    bars = axis.barh(
        selected["feature"], values, color=colors, edgecolor=INK, linewidth=0.5
    )
    axis.axvline(0, color=INK, linewidth=0.9)
    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color=INK)
    axis.set_xlabel(
        "Standardized model coefficient"
        if value_column == "coefficient"
        else "Feature importance",
        color=INK,
    )
    axis.set_title(
        "Most influential model features",
        loc="left",
        color=INK,
        weight="bold",
        pad=28,
    )
    subtitle = (
        "Positive values increase predicted risk; negative values reduce it"
        if value_column == "coefficient"
        else "Larger values contribute more to model decisions"
    )
    axis.text(
        0,
        1.01,
        subtitle,
        transform=axis.transAxes,
        color="#52606D",
        fontsize=9,
    )
    axis.xaxis.grid(True, color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    _style_axis(axis)
    _save(figure, output_dir, "feature_importance")


def build_all_charts(result, output_dir: Path) -> None:
    plot_model_comparison(result.comparison, output_dir)
    plot_confusion_matrix(result.confusion, output_dir)
    plot_risk_deciles(
        result.risk_deciles, float(result.predictions["churned"].mean()), output_dir
    )
    plot_feature_importance(result.feature_importance, output_dir)
