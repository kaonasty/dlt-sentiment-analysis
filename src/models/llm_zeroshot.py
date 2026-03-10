"""
Approach 4: LLM Zero-Shot Classification
==========================================
Use facebook/bart-large-mnli for zero-shot sentiment classification.
No training required — runs inference only.
"""

import os
import numpy as np
from tqdm import tqdm
from transformers import pipeline, AutoModel, AutoTokenizer
import torch

from src.utils import load_config, set_seed, get_device, get_logger, ensure_dir
from src.data.preprocess import preprocess_and_split
from src.evaluation.metrics import evaluate_and_save

logger = get_logger("LLM-ZeroShot")


def run_zeroshot(config: dict = None):
    """Run zero-shot classification on test data."""
    if config is None:
        config = load_config()

    set_seed(config["seed"])
    device = get_device()
    results_dir = config["results_dir"]
    ensure_dir(results_dir)
    zs_cfg = config["llm_zeroshot"]

    # ── Data ─────────────────────────────────────────────────
    logger.info("Loading and preprocessing data...")
    _, _, test_df = preprocess_and_split(config)

    # Limit samples (zero-shot is slow)
    max_samples = zs_cfg["max_samples"]
    if len(test_df) > max_samples:
        logger.info(f"Limiting test set to {max_samples} samples (from {len(test_df)})")
        test_df = test_df.sample(n=max_samples, random_state=config["seed"]).reset_index(drop=True)

    texts = test_df["clean_text"].values
    y_test = test_df["label"].values

    # ── Zero-Shot Pipeline ───────────────────────────────────
    model_name = zs_cfg["model_name"]
    candidate_labels = zs_cfg["candidate_labels"]
    label_map = config["label_map"]

    logger.info(f"Loading zero-shot pipeline: {model_name}")
    device_id = 0 if torch.cuda.is_available() else -1
    classifier = pipeline(
        "zero-shot-classification",
        model=model_name,
        device=device_id,
    )

    # ── Inference ────────────────────────────────────────────
    logger.info(f"Running zero-shot inference on {len(texts)} samples...")
    y_pred = []
    batch_size = zs_cfg["batch_size"]

    for i in tqdm(range(0, len(texts), batch_size), desc="Zero-Shot"):
        batch_texts = texts[i : i + batch_size].tolist()
        results = classifier(batch_texts, candidate_labels, multi_label=False)

        if not isinstance(results, list):
            results = [results]

        for result in results:
            top_label = result["labels"][0]
            y_pred.append(label_map[top_label])

    y_pred = np.array(y_pred)

    # ── Evaluate ─────────────────────────────────────────────
    evaluate_and_save(
        y_true=y_test,
        y_pred=y_pred,
        model_name="llm_zeroshot",
        results_dir=results_dir,
        label_names=["bullish", "bearish", "neutral"],
    )

    # ── Extract embeddings for visualization ─────────────────
    logger.info("Extracting model embeddings for visualization...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModel.from_pretrained(model_name).to(device)
    base_model.eval()

    embeddings_list = []
    emb_batch_size = batch_size * 2

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), emb_batch_size), desc="Embeddings"):
            batch_texts = texts[i : i + emb_batch_size].tolist()
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128,
            ).to(device)
            outputs = base_model(**inputs)
            # Use mean pooling of last hidden state
            emb = outputs.last_hidden_state.mean(dim=1)
            embeddings_list.append(emb.cpu().numpy())

    test_embeddings = np.concatenate(embeddings_list, axis=0)
    np.save(os.path.join(results_dir, "llm_zeroshot_embeddings.npy"), test_embeddings)
    np.save(os.path.join(results_dir, "llm_zeroshot_labels.npy"), y_test)
    np.save(os.path.join(results_dir, "llm_zeroshot_preds.npy"), y_pred)
    logger.info(f"Saved zero-shot embeddings: {test_embeddings.shape}")

    return y_pred


if __name__ == "__main__":
    run_zeroshot()
