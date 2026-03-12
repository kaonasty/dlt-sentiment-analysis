"""
Preprocessing: text cleaning, label encoding, temporal train/val/test split.
"""

import re
import pandas as pd
import numpy as np

from src.utils import load_config, get_logger
from src.data.load_data import load_dlt_dataset

logger = get_logger(__name__)


# ── Text Cleaning ───────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Clean a single text string.
    - Lowercase
    - Remove URLs
    - Normalize whitespace
    - Preserve crypto tickers (e.g., $BTC, #ETH)
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)       # remove URLs
    text = re.sub(r"[^a-z0-9\s$#@.,!?'-]", " ", text)  # keep useful chars
    text = re.sub(r"\s+", " ", text).strip()             # normalize whitespace
    return text


# ── Label Encoding ──────────────────────────────────────────────
def encode_labels(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Map string labels to integers."""
    label_map = config["label_map"]
    target = config["target_column"]

    df = df.copy()
    if df[target].dtype == object or pd.api.types.is_string_dtype(df[target]):
        df["label"] = df[target].str.lower().map(label_map)
    else:
        # If it's already integer, just use it (assuming it matches the intended encoding)
        df["label"] = df[target]

    # Drop rows with unmapped labels
    n_before = len(df)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    n_after = len(df)

    if n_before != n_after:
        logger.warning(f"Dropped {n_before - n_after} rows with unknown labels")

    logger.info(
        f"Label distribution:\n{df['label'].value_counts().sort_index().to_string()}"
    )
    return df


# ── Temporal Split ──────────────────────────────────────────────
def temporal_split(
    df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically by timestamp to avoid data leakage.

    Returns:
        (train_df, val_df, test_df)
    """
    train_ratio = config["train_ratio"]
    val_ratio = config["val_ratio"]

    # Parse timestamp and sort
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    logger.info(
        f"Temporal split — Train: {len(train_df)} "
        f"({train_df['timestamp'].min().date()} → {train_df['timestamp'].max().date()}) | "
        f"Val: {len(val_df)} "
        f"({val_df['timestamp'].min().date()} → {val_df['timestamp'].max().date()}) | "
        f"Test: {len(test_df)} "
        f"({test_df['timestamp'].min().date()} → {test_df['timestamp'].max().date()})"
    )
    return train_df, val_df, test_df


# ── Main Pipeline ───────────────────────────────────────────────
def preprocess_and_split(
    config: dict = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full preprocessing pipeline:
    1. Load dataset
    2. Clean text
    3. Encode labels
    4. Temporal split
    """
    if config is None:
        config = load_config()

    text_col = config["text_column"]

    # Load
    df = load_dlt_dataset(config)

    # Clean text
    logger.info("Cleaning text...")
    df["clean_text"] = df[text_col].apply(clean_text)

    # Encode labels
    df = encode_labels(df, config)

    # Split
    train_df, val_df, test_df = temporal_split(df, config)

    return train_df, val_df, test_df


if __name__ == "__main__":
    train_df, val_df, test_df = preprocess_and_split()
    print(f"\nTrain: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"\nTrain label dist:\n{train_df['label'].value_counts().sort_index()}")
    print(f"\nSample clean text: {train_df['clean_text'].iloc[0]}")
