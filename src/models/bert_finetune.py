"""
Approach 3: Fine-tuned BERT
============================
Fine-tune bert-base-uncased for 3-class sentiment classification.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    AutoModel,
)
from sklearn.metrics import accuracy_score, f1_score

from src.utils import load_config, set_seed, get_device, get_logger, ensure_dir
from src.data.preprocess import preprocess_and_split
from src.evaluation.metrics import evaluate_and_save

logger = get_logger("BERT")


# ── Dataset ─────────────────────────────────────────────────────
class BertSentimentDataset(Dataset):
    """Tokenized dataset for BERT."""

    def __init__(self, texts, labels, tokenizer, max_len: int = 128):
        self.encodings = tokenizer(
            texts.tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ── Metrics for Trainer ─────────────────────────────────────────
def compute_metrics(eval_pred):
    """Compute metrics for HuggingFace Trainer."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


# ── Training ────────────────────────────────────────────────────
def train_bert(config: dict = None):
    """Fine-tune BERT for sentiment classification."""
    if config is None:
        config = load_config()

    set_seed(config["seed"])
    device = get_device()
    results_dir = config["results_dir"]
    ensure_dir(results_dir)
    bert_cfg = config["bert"]

    # ── Data ─────────────────────────────────────────────────
    logger.info("Loading and preprocessing data...")
    train_df, val_df, test_df = preprocess_and_split(config)

    # ── Tokenizer & Datasets ─────────────────────────────────
    logger.info(f"Loading tokenizer & model: {bert_cfg['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(bert_cfg["model_name"])

    train_ds = BertSentimentDataset(
        train_df["clean_text"].values,
        train_df["label"].values,
        tokenizer,
        bert_cfg["max_len"],
    )
    val_ds = BertSentimentDataset(
        val_df["clean_text"].values,
        val_df["label"].values,
        tokenizer,
        bert_cfg["max_len"],
    )
    test_ds = BertSentimentDataset(
        test_df["clean_text"].values,
        test_df["label"].values,
        tokenizer,
        bert_cfg["max_len"],
    )

    # ── Model ────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        bert_cfg["model_name"],
        num_labels=3,
        id2label={0: "bullish", 1: "bearish", 2: "neutral"},
        label2id={"bullish": 0, "bearish": 1, "neutral": 2},
    )

    # ── Class-weighted loss ──────────────────────────────────
    class_counts = np.bincount(train_df["label"].values)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    weights_tensor = torch.FloatTensor(class_weights).to(device)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fn = torch.nn.CrossEntropyLoss(weight=weights_tensor)
            loss = loss_fn(logits, labels)
            return (loss, outputs) if return_outputs else loss

    # ── Training Arguments ───────────────────────────────────
    output_dir = os.path.join(results_dir, "bert_checkpoints")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=bert_cfg["epochs"],
        per_device_train_batch_size=bert_cfg["batch_size"],
        per_device_eval_batch_size=bert_cfg["batch_size"] * 2,
        learning_rate=bert_cfg["learning_rate"],
        warmup_ratio=bert_cfg["warmup_ratio"],
        weight_decay=bert_cfg["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        save_total_limit=2,
        seed=config["seed"],
        report_to="none",
    )

    # ── Train ────────────────────────────────────────────────
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting BERT fine-tuning...")
    trainer.train()

    # ── Evaluate on test set ─────────────────────────────────
    logger.info("Evaluating on test set...")
    test_output = trainer.predict(test_ds)
    y_test = test_df["label"].values
    y_pred = np.argmax(test_output.predictions, axis=1)

    evaluate_and_save(
        y_true=y_test,
        y_pred=y_pred,
        model_name="bert",
        results_dir=results_dir,
        label_names=["bullish", "bearish", "neutral"],
    )

    # ── Extract [CLS] embeddings for visualization ───────────
    logger.info("Extracting BERT [CLS] embeddings for visualization...")
    base_model = AutoModel.from_pretrained(bert_cfg["model_name"])
    base_model.load_state_dict(model.base_model.state_dict())
    base_model = base_model.to(device)
    base_model.eval()

    embeddings_list = []
    batch_size = bert_cfg["batch_size"] * 2

    with torch.no_grad():
        for i in range(0, len(test_ds), batch_size):
            batch = {
                key: val[i : i + batch_size].to(device)
                for key, val in test_ds.encodings.items()
            }
            outputs = base_model(**batch)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  # [CLS] token
            embeddings_list.append(cls_embeddings.cpu().numpy())

    test_embeddings = np.concatenate(embeddings_list, axis=0)
    np.save(os.path.join(results_dir, "bert_embeddings.npy"), test_embeddings)
    np.save(os.path.join(results_dir, "bert_labels.npy"), y_test)
    np.save(os.path.join(results_dir, "bert_preds.npy"), y_pred)
    logger.info(f"Saved BERT embeddings: {test_embeddings.shape}")

    # Save fine-tuned model
    model.save_pretrained(os.path.join(results_dir, "bert_finetuned"))
    tokenizer.save_pretrained(os.path.join(results_dir, "bert_finetuned"))
    logger.info("BERT model saved.")

    return model


if __name__ == "__main__":
    train_bert()
