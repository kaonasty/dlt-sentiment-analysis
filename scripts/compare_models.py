"""
Compare Models — Generate comparison table and charts.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils import load_config, get_logger, ensure_dir

logger = get_logger("Compare")


def load_all_metrics(results_dir: str) -> dict:
    """Load metrics JSONs from all models."""
    model_names = ["tfidf_logreg", "lstm", "bert", "llm_zeroshot"]
    all_metrics = {}

    for name in model_names:
        path = os.path.join(results_dir, f"{name}_metrics.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                all_metrics[name] = json.load(f)
            logger.info(f"Loaded metrics: {name}")
        else:
            logger.warning(f"Metrics not found: {path}")

    return all_metrics


def compare_models(config: dict = None):
    """Generate comparison table and charts."""
    if config is None:
        config = load_config()

    results_dir = config["results_dir"]
    ensure_dir(results_dir)

    all_metrics = load_all_metrics(results_dir)

    if not all_metrics:
        logger.error("No metrics found! Run the models first.")
        return

    # ── Comparison Table ─────────────────────────────────────
    display_names = {
        "tfidf_logreg": "TF-IDF + LogReg",
        "lstm": "LSTM (scratch)",
        "bert": "BERT (fine-tuned)",
        "llm_zeroshot": "BART Zero-Shot",
    }

    rows = []
    for name, metrics in all_metrics.items():
        rows.append(
            {
                "Model": display_names.get(name, name),
                "Accuracy": f"{metrics['accuracy']:.4f}",
                "F1 (Macro)": f"{metrics['f1_macro']:.4f}",
                "F1 (Weighted)": f"{metrics['f1_weighted']:.4f}",
                "Precision": f"{metrics['precision_macro']:.4f}",
                "Recall": f"{metrics['recall_macro']:.4f}",
            }
        )

    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("  MODEL COMPARISON — MARKET DIRECTION SENTIMENT")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)

    # Save as CSV
    csv_path = os.path.join(results_dir, "model_comparison.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Comparison table saved: {csv_path}")

    # ── Bar Chart ────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    metric_keys = ["accuracy", "f1_macro", "f1_weighted"]
    metric_titles = ["Accuracy", "F1 Score (Macro)", "F1 Score (Weighted)"]
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]

    for ax, key, title in zip(axes, metric_keys, metric_titles):
        model_names = list(all_metrics.keys())
        values = [all_metrics[m][key] for m in model_names]
        display = [display_names.get(m, m) for m in model_names]

        bars = ax.bar(display, values, color=colors[: len(model_names)], edgecolor="white")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )

        ax.tick_params(axis="x", rotation=15)

    plt.suptitle(
        "Sentiment Analysis Model Comparison — Market Direction",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    chart_path = os.path.join(results_dir, "model_comparison_chart.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Comparison chart saved: {chart_path}")

    # ── Per-Class F1 Comparison ──────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))

    classes = ["bullish", "bearish", "neutral"]
    x = np.arange(len(classes))
    width = 0.2

    for i, (name, metrics) in enumerate(all_metrics.items()):
        f1_values = [metrics.get(f"{c}_f1", 0) for c in classes]
        ax.bar(
            x + i * width,
            f1_values,
            width,
            label=display_names.get(name, name),
            color=colors[i],
        )

    ax.set_xlabel("Sentiment Class")
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * (len(all_metrics) - 1) / 2)
    ax.set_xticklabels([c.capitalize() for c in classes])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1)

    per_class_path = os.path.join(results_dir, "per_class_f1_comparison.png")
    plt.tight_layout()
    plt.savefig(per_class_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Per-class chart saved: {per_class_path}")


if __name__ == "__main__":
    compare_models()
