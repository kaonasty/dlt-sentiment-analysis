"""
Load the DLT-Sentiment-News dataset from HuggingFace.
"""

import os
import pandas as pd
from datasets import load_dataset

from src.utils import load_config, get_logger

logger = get_logger(__name__)


def load_dlt_dataset(config: dict = None) -> pd.DataFrame:
    """
    Download & cache the DLT-Sentiment-News dataset.

    Returns:
        pd.DataFrame with all columns from the dataset.
    """
    if config is None:
        config = load_config()

    dataset_name = config["dataset_name"]
    cache_dir = config["data_cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)

    logger.info(f"Loading dataset: {dataset_name}")
    ds = load_dataset(dataset_name, cache_dir=cache_dir)

    # The dataset has a single 'train' split (no predefined splits)
    if "train" in ds:
        df = ds["train"].to_pandas()
    else:
        # Fallback: take the first available split
        first_split = list(ds.keys())[0]
        df = ds[first_split].to_pandas()

    logger.info(f"Loaded {len(df)} rows with columns: {df.columns.tolist()}")
    return df


if __name__ == "__main__":
    config = load_config()
    df = load_dlt_dataset(config)
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nSample:\n{df.head(3)}")
    print(f"\nmarket_direction distribution:\n{df['market_direction'].value_counts()}")
