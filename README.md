# DLT Sentiment Analysis

Comparing **5 approaches** for sentiment analysis on crypto/DLT news using the [DLT-Sentiment-News](https://huggingface.co/datasets/ExponentialScience/DLT-Sentiment-News) dataset.

## Dataset

- **23,301** crypto news articles (Jan 2021 – May 2025)
- **Target**: `market_direction` → bullish / bearish / neutral
- Crowdsourced labels from CryptoPanic community
- Temporal train/val/test split (70/15/15) to prevent data leakage

## 5 Modeling Approaches

| # | Approach | Type | Description |
|---|---|---|---|
| 1 | **TF-IDF + Logistic Regression** | Classical ML | TF-IDF vectorization → Logistic Regression baseline |
| 2 | **LSTM from Scratch** | Deep Learning | Embedding → BiLSTM → Dense, trained from scratch |
| 3 | **Fine-tuned BERT** | Transfer Learning | `bert-base-uncased` fine-tuned with HuggingFace Trainer |
| 4 | **BART Zero-Shot** | LLM | `facebook/bart-large-mnli` zero-shot classification |
| 5 | **PCA/t-SNE Visualization** | Analysis | Embedding visualization comparing class separation |

## Project Structure

```
├── configs/config.yaml          # All hyperparameters
├── notebooks/01_eda.ipynb       # Exploratory Data Analysis
├── src/
│   ├── data/
│   │   ├── load_data.py         # HuggingFace dataset loader
│   │   └── preprocess.py        # Cleaning, encoding, splitting
│   ├── models/
│   │   ├── tfidf_logreg.py      # Approach 1
│   │   ├── lstm_model.py        # Approach 2
│   │   ├── bert_finetune.py     # Approach 3
│   │   └── llm_zeroshot.py      # Approach 4
│   ├── evaluation/
│   │   ├── metrics.py           # Accuracy, F1, confusion matrix
│   │   └── visualize.py         # Approach 5: PCA/t-SNE
│   └── utils.py                 # Config, seeding, logging
├── scripts/
│   ├── run_all.py               # Master orchestrator
│   └── compare_models.py        # Generate comparison charts
├── results/                     # Saved models, metrics, plots
└── requirements.txt
```

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all models
python scripts/run_all.py

# Or run individually:
python scripts/run_all.py --model tfidf     # Approach 1
python scripts/run_all.py --model lstm      # Approach 2
python scripts/run_all.py --model bert      # Approach 3
python scripts/run_all.py --model zeroshot  # Approach 4
python scripts/run_all.py --model viz       # Approach 5 (visualization)
python scripts/run_all.py --model compare   # Generate comparison
```

## Results

After running all models, check the `results/` directory for:
- `model_comparison.csv` — metric comparison table
- `model_comparison_chart.png` — bar chart comparing models
- `per_class_f1_comparison.png` — per-class F1 breakdown
- `*_confusion_matrix.png` — confusion matrices per model
- `comparison_pca_2d.png` — side-by-side PCA visualization
- `comparison_tsne_2d.png` — side-by-side t-SNE visualization
