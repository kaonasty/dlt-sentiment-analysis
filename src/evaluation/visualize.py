"""
Approach 5: PCA / t-SNE / UMAP Embedding Visualization
========================================================
Visualize how well each model separates sentiment classes in 2D/3D space.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.utils import load_config, get_logger, ensure_dir

logger = get_logger("Visualization")

# Color palette for 3 classes
COLORS = {0: "#2ecc71", 1: "#e74c3c", 2: "#3498db"}  # bullish=green, bearish=red, neutral=blue
LABEL_NAMES = {0: "bullish", 1: "bearish", 2: "neutral"}


def load_embeddings(results_dir: str, model_name: str):
    """Load saved embeddings, labels, and predictions for a model."""
    emb_path = os.path.join(results_dir, f"{model_name}_embeddings.npy")
    lab_path = os.path.join(results_dir, f"{model_name}_labels.npy")
    pred_path = os.path.join(results_dir, f"{model_name}_preds.npy")

    if not os.path.exists(emb_path):
        logger.warning(f"Embeddings not found: {emb_path}")
        return None, None, None

    embeddings = np.load(emb_path)
    labels = np.load(lab_path)
    preds = np.load(pred_path)

    logger.info(f"Loaded {model_name} embeddings: {embeddings.shape}")
    return embeddings, labels, preds


def plot_2d(
    reduced: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: str,
    method: str = "PCA",
):
    """Create a 2D scatter plot colored by label."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for label_id in sorted(np.unique(labels)):
        mask = labels == label_id
        ax.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            c=COLORS[label_id],
            label=LABEL_NAMES[label_id],
            alpha=0.5,
            s=15,
            edgecolors="none",
        )

    ax.set_xlabel(f"{method} Component 1")
    ax.set_ylabel(f"{method} Component 2")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=12, markerscale=3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_3d(
    reduced: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: str,
    method: str = "PCA",
):
    """Create a 3D scatter plot colored by label."""
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    for label_id in sorted(np.unique(labels)):
        mask = labels == label_id
        ax.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            reduced[mask, 2],
            c=COLORS[label_id],
            label=LABEL_NAMES[label_id],
            alpha=0.5,
            s=10,
        )

    ax.set_xlabel(f"{method} 1")
    ax.set_ylabel(f"{method} 2")
    ax.set_zlabel(f"{method} 3")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, markerscale=3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {save_path}")


def plot_comparison_grid(all_reduced: dict, method: str, save_path: str):
    """
    Side-by-side 2D comparison of all models.

    Args:
        all_reduced: dict of {model_name: (reduced_2d, labels)}
        method: "PCA" or "t-SNE"
    """
    n_models = len(all_reduced)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    for idx, (model_name, (reduced, labels)) in enumerate(all_reduced.items()):
        ax = axes[idx]
        for label_id in sorted(np.unique(labels)):
            mask = labels == label_id
            ax.scatter(
                reduced[mask, 0],
                reduced[mask, 1],
                c=COLORS[label_id],
                label=LABEL_NAMES[label_id],
                alpha=0.5,
                s=10,
                edgecolors="none",
            )
        ax.set_title(model_name.upper(), fontsize=13, fontweight="bold")
        ax.set_xlabel(f"{method} 1")
        ax.set_ylabel(f"{method} 2")
        ax.legend(fontsize=9, markerscale=2)
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"{method} Embedding Visualization — Class Separation Comparison",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved comparison grid: {save_path}")


def visualize_all(config: dict = None):
    """
    Run PCA and t-SNE on embeddings from all available models.
    Generates individual plots and a comparison grid.
    """
    if config is None:
        config = load_config()

    results_dir = config["results_dir"]
    viz_cfg = config["visualization"]
    ensure_dir(results_dir)

    model_names = ["tfidf", "lstm", "bert", "llm_zeroshot"]
    max_samples = viz_cfg["max_samples_viz"]

    all_pca_2d = {}
    all_tsne_2d = {}

    for model_name in model_names:
        embeddings, labels, preds = load_embeddings(results_dir, model_name)
        if embeddings is None:
            continue

        # Subsample for speed
        if len(embeddings) > max_samples:
            idx = np.random.choice(len(embeddings), max_samples, replace=False)
            embeddings = embeddings[idx]
            labels = labels[idx]
            preds = preds[idx]

        logger.info(f"\n--- {model_name.upper()} ---")
        logger.info(f"Embedding shape: {embeddings.shape}")

        # ── PCA 2D ───────────────────────────────────────────
        pca_2d = PCA(n_components=2)
        reduced_2d = pca_2d.fit_transform(embeddings)
        explained = pca_2d.explained_variance_ratio_
        logger.info(
            f"PCA 2D explained variance: {explained[0]:.3f}, {explained[1]:.3f} "
            f"(total: {sum(explained):.3f})"
        )

        plot_2d(
            reduced_2d,
            labels,
            f"{model_name.upper()} — PCA 2D (True Labels)",
            os.path.join(results_dir, f"{model_name}_pca_2d.png"),
            method="PCA",
        )

        # Also plot by predicted labels
        plot_2d(
            reduced_2d,
            preds,
            f"{model_name.upper()} — PCA 2D (Predicted Labels)",
            os.path.join(results_dir, f"{model_name}_pca_2d_preds.png"),
            method="PCA",
        )

        all_pca_2d[model_name] = (reduced_2d, labels)

        # ── PCA 3D ───────────────────────────────────────────
        pca_3d = PCA(n_components=3)
        reduced_3d = pca_3d.fit_transform(embeddings)

        plot_3d(
            reduced_3d,
            labels,
            f"{model_name.upper()} — PCA 3D (True Labels)",
            os.path.join(results_dir, f"{model_name}_pca_3d.png"),
            method="PCA",
        )

        # ── t-SNE 2D ────────────────────────────────────────
        logger.info("Running t-SNE (this may take a minute)...")
        tsne = TSNE(
            n_components=2,
            perplexity=min(viz_cfg["tsne_perplexity"], len(embeddings) - 1),
            n_iter=viz_cfg["tsne_n_iter"],
            random_state=42,
        )
        reduced_tsne = tsne.fit_transform(embeddings)

        plot_2d(
            reduced_tsne,
            labels,
            f"{model_name.upper()} — t-SNE 2D (True Labels)",
            os.path.join(results_dir, f"{model_name}_tsne_2d.png"),
            method="t-SNE",
        )

        all_tsne_2d[model_name] = (reduced_tsne, labels)

    # ── Comparison Grids ─────────────────────────────────────
    if all_pca_2d:
        plot_comparison_grid(
            all_pca_2d, "PCA", os.path.join(results_dir, "comparison_pca_2d.png")
        )
    if all_tsne_2d:
        plot_comparison_grid(
            all_tsne_2d, "t-SNE", os.path.join(results_dir, "comparison_tsne_2d.png")
        )

    logger.info("\n✅ All visualizations complete!")


if __name__ == "__main__":
    visualize_all()
