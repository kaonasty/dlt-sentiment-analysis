"""
Approach 2: LSTM from Scratch
==============================
Embedding → BiLSTM → Dense sentiment classifier, trained from scratch.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from tqdm import tqdm

from src.utils import load_config, set_seed, get_device, get_logger, ensure_dir
from src.data.preprocess import preprocess_and_split
from src.evaluation.metrics import evaluate_and_save

logger = get_logger("LSTM")


# ── Vocabulary Builder ──────────────────────────────────────────
class Vocabulary:
    """Build a word-level vocabulary from training texts."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_size: int = 20000):
        self.max_size = max_size
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}

    def build(self, texts: list[str]):
        """Build vocabulary from list of texts."""
        counter = Counter()
        for text in texts:
            counter.update(text.split())

        for word, _ in counter.most_common(self.max_size - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        logger.info(f"Vocabulary size: {len(self.word2idx)}")
        return self

    def encode(self, text: str, max_len: int = 128) -> list[int]:
        """Encode text to list of token indices."""
        tokens = text.split()[:max_len]
        indices = [self.word2idx.get(t, 1) for t in tokens]  # 1 = UNK
        # Pad
        indices += [0] * (max_len - len(indices))
        return indices

    def __len__(self):
        return len(self.word2idx)


# ── Dataset ─────────────────────────────────────────────────────
class SentimentDataset(Dataset):
    """PyTorch dataset for text sentiment."""

    def __init__(self, texts, labels, vocab: Vocabulary, max_len: int = 128):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.vocab.encode(self.texts[idx], self.max_len)
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


# ── LSTM Model ──────────────────────────────────────────────────
class LSTMClassifier(nn.Module):
    """Bidirectional LSTM text classifier."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )
        direction_factor = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * direction_factor, num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)          # (batch, seq_len, embed_dim)
        _, (hidden, _) = self.lstm(embedded)  # hidden: (layers*dirs, batch, hidden)

        # Concatenate last forward & backward hidden states
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]

        hidden = self.dropout(hidden)
        logits = self.fc(hidden)              # (batch, num_classes)
        return logits

    def get_embeddings(self, x):
        """Extract hidden representations for visualization."""
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        return hidden


# ── Training Loop ───────────────────────────────────────────────
def train_lstm(config: dict = None):
    """Train LSTM classifier from scratch."""
    if config is None:
        config = load_config()

    set_seed(config["seed"])
    device = get_device()
    results_dir = config["results_dir"]
    ensure_dir(results_dir)
    lstm_cfg = config["lstm"]

    # ── Data ─────────────────────────────────────────────────
    logger.info("Loading and preprocessing data...")
    train_df, val_df, test_df = preprocess_and_split(config)

    # Build vocab from training data
    vocab = Vocabulary(max_size=lstm_cfg["vocab_size"])
    vocab.build(train_df["clean_text"].tolist())

    # Datasets
    train_ds = SentimentDataset(
        train_df["clean_text"].values,
        train_df["label"].values,
        vocab,
        lstm_cfg["max_len"],
    )
    val_ds = SentimentDataset(
        val_df["clean_text"].values,
        val_df["label"].values,
        vocab,
        lstm_cfg["max_len"],
    )
    test_ds = SentimentDataset(
        test_df["clean_text"].values,
        test_df["label"].values,
        vocab,
        lstm_cfg["max_len"],
    )

    train_loader = DataLoader(train_ds, batch_size=lstm_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=lstm_cfg["batch_size"])
    test_loader = DataLoader(test_ds, batch_size=lstm_cfg["batch_size"])

    # ── Model ────────────────────────────────────────────────
    model = LSTMClassifier(
        vocab_size=len(vocab),
        embedding_dim=lstm_cfg["embedding_dim"],
        hidden_dim=lstm_cfg["hidden_dim"],
        num_layers=lstm_cfg["num_layers"],
        num_classes=3,
        dropout=lstm_cfg["dropout"],
        bidirectional=lstm_cfg["bidirectional"],
    ).to(device)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Device: {device}")

    # Class weights for imbalanced data
    class_counts = np.bincount(train_df["label"].values)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    weights_tensor = torch.FloatTensor(class_weights).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lstm_cfg["learning_rate"])

    # ── Training ─────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(lstm_cfg["epochs"]):
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{lstm_cfg['epochs']}")
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            preds = logits.argmax(dim=1)
            train_correct += (preds == batch_y).sum().item()
            train_total += len(batch_y)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_acc = train_correct / train_total

        # Validate
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss += loss.item()
                preds = logits.argmax(dim=1)
                val_correct += (preds == batch_y).sum().item()
                val_total += len(batch_y)

        val_acc = val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)

        logger.info(
            f"Epoch {epoch+1} — Train Loss: {train_loss/len(train_loader):.4f}, "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(results_dir, "lstm_best.pt"))
            logger.info("  ✓ Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= lstm_cfg["patience"]:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    # ── Load best & evaluate on test ─────────────────────────
    model.load_state_dict(torch.load(os.path.join(results_dir, "lstm_best.pt"), weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []
    all_embeddings = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            preds = logits.argmax(dim=1)
            embeddings = model.get_embeddings(batch_x)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            all_embeddings.append(embeddings.cpu().numpy())

    y_test = np.array(all_labels)
    y_pred = np.array(all_preds)
    test_embeddings = np.concatenate(all_embeddings, axis=0)

    # Save metrics
    evaluate_and_save(
        y_true=y_test,
        y_pred=y_pred,
        model_name="lstm",
        results_dir=results_dir,
        label_names=["bullish", "bearish", "neutral"],
    )

    # Save embeddings for visualization
    np.save(os.path.join(results_dir, "lstm_embeddings.npy"), test_embeddings)
    np.save(os.path.join(results_dir, "lstm_labels.npy"), y_test)
    np.save(os.path.join(results_dir, "lstm_preds.npy"), y_pred)
    logger.info(f"Saved LSTM embeddings: {test_embeddings.shape}")

    return model


if __name__ == "__main__":
    train_lstm()
