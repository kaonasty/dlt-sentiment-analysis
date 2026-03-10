"""
Approach 1: TF-IDF + Logistic Regression
========================================
Classical ML baseline for sentiment classification.
"""

import os
import json
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from src.utils import load_config, set_seed, get_logger, ensure_dir
from src.data.preprocess import preprocess_and_split
from src.evaluation.metrics import evaluate_and_save

logger = get_logger("TF-IDF+LogReg")


def train_tfidf_logreg(config: dict = None):
    """Train TF-IDF + Logistic Regression pipeline."""
    if config is None:
        config = load_config()

    set_seed(config["seed"])
    results_dir = config["results_dir"]
    ensure_dir(results_dir)

    tfidf_cfg = config["tfidf"]

    # ── Load & preprocess data ───────────────────────────────
    logger.info("Loading and preprocessing data...")
    train_df, val_df, test_df = preprocess_and_split(config)

    X_train = train_df["clean_text"].values
    y_train = train_df["label"].values
    X_val = val_df["clean_text"].values
    y_val = val_df["label"].values
    X_test = test_df["clean_text"].values
    y_test = test_df["label"].values

    # ── TF-IDF Vectorization ────────────────────────────────
    logger.info(
        f"Fitting TF-IDF (max_features={tfidf_cfg['max_features']}, "
        f"ngram_range={tuple(tfidf_cfg['ngram_range'])})..."
    )
    vectorizer = TfidfVectorizer(
        max_features=tfidf_cfg["max_features"],
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        sublinear_tf=True,
        strip_accents="unicode",
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    X_test_tfidf = vectorizer.transform(X_test)

    logger.info(f"TF-IDF matrix shape: {X_train_tfidf.shape}")

    # ── Logistic Regression ──────────────────────────────────
    logger.info("Training Logistic Regression...")
    model = LogisticRegression(
        max_iter=tfidf_cfg["max_iter"],
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=config["seed"],
    )
    model.fit(X_train_tfidf, y_train)

    # ── Evaluate ─────────────────────────────────────────────
    y_val_pred = model.predict(X_val_tfidf)
    y_test_pred = model.predict(X_test_tfidf)

    logger.info("=== Validation Results ===")
    print(classification_report(y_val, y_val_pred, target_names=["bullish", "bearish", "neutral"]))

    logger.info("=== Test Results ===")
    print(classification_report(y_test, y_test_pred, target_names=["bullish", "bearish", "neutral"]))

    # Save metrics
    evaluate_and_save(
        y_true=y_test,
        y_pred=y_test_pred,
        model_name="tfidf_logreg",
        results_dir=results_dir,
        label_names=["bullish", "bearish", "neutral"],
    )

    # ── Save model & vectorizer ──────────────────────────────
    joblib.dump(model, os.path.join(results_dir, "tfidf_logreg_model.joblib"))
    joblib.dump(vectorizer, os.path.join(results_dir, "tfidf_vectorizer.joblib"))
    logger.info("Model and vectorizer saved.")

    # ── Save embeddings for PCA visualization ────────────────
    test_embeddings = X_test_tfidf.toarray()
    np.save(os.path.join(results_dir, "tfidf_embeddings.npy"), test_embeddings)
    np.save(os.path.join(results_dir, "tfidf_labels.npy"), y_test)
    np.save(os.path.join(results_dir, "tfidf_preds.npy"), y_test_pred)
    logger.info(f"Saved TF-IDF embeddings: {test_embeddings.shape}")

    return model, vectorizer


if __name__ == "__main__":
    train_tfidf_logreg()
