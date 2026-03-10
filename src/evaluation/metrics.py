"""
Evaluation metrics utilities.
Unified evaluation for all 5 approaches.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from src.utils import get_logger, ensure_dir

logger = get_logger("Evaluation")


def compute_metrics(y_true, y_pred, label_names=None):
    """
    Compute all evaluation metrics.

    Returns:
        dict with accuracy, f1_macro, f1_weighted, per-class metrics
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro")),
    }

    # Per-class metrics
    if label_names:
        report = classification_report(
            y_true, y_pred, target_names=label_names, output_dict=True
        )
        for name in label_names:
            metrics[f"{name}_f1"] = report[name]["f1-score"]
            metrics[f"{name}_precision"] = report[name]["precision"]
            metrics[f"{name}_recall"] = report[name]["recall"]

    return metrics


def plot_confusion_matrix(y_true, y_pred, label_names, save_path, model_name="Model"):
    """Generate and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{model_name} — Confusion Matrix (Counts)")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Normalized
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=axes[1],
    )
    axes[1].set_title(f"{model_name} — Confusion Matrix (Normalized)")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved: {save_path}")


def evaluate_and_save(y_true, y_pred, model_name, results_dir, label_names):
    """
    Full evaluation pipeline:
    1. Compute metrics
    2. Print classification report
    3. Save metrics JSON
    4. Save confusion matrix plot
    """
    ensure_dir(results_dir)

    # Compute & print
    metrics = compute_metrics(y_true, y_pred, label_names)

    logger.info(f"\n{'='*50}")
    logger.info(f"  {model_name.upper()} — TEST RESULTS")
    logger.info(f"{'='*50}")
    logger.info(f"  Accuracy:    {metrics['accuracy']:.4f}")
    logger.info(f"  F1 (macro):  {metrics['f1_macro']:.4f}")
    logger.info(f"  F1 (weight): {metrics['f1_weighted']:.4f}")
    logger.info(f"{'='*50}")

    print(f"\n{model_name.upper()} Classification Report:")
    print(classification_report(y_true, y_pred, target_names=label_names))

    # Save metrics JSON
    metrics_path = os.path.join(results_dir, f"{model_name}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved: {metrics_path}")

    # Save confusion matrix
    cm_path = os.path.join(results_dir, f"{model_name}_confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, label_names, cm_path, model_name)

    return metrics
