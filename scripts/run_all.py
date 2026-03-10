"""
Run All Models — Master orchestrator script.
Trains/evaluates all models and generates final comparison.

Usage:
    python scripts/run_all.py              # run everything
    python scripts/run_all.py --model tfidf   # run specific model
    python scripts/run_all.py --model lstm
    python scripts/run_all.py --model bert
    python scripts/run_all.py --model zeroshot
    python scripts/run_all.py --model viz     # visualization only
    python scripts/run_all.py --model compare # comparison only
"""

import sys
import os
import argparse
import time

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_config, set_seed, get_logger

logger = get_logger("RunAll")


def run_tfidf(config):
    """Run Approach 1: TF-IDF + Logistic Regression."""
    logger.info("\n" + "=" * 60)
    logger.info("  APPROACH 1: TF-IDF + LOGISTIC REGRESSION")
    logger.info("=" * 60)
    from src.models.tfidf_logreg import train_tfidf_logreg
    train_tfidf_logreg(config)


def run_lstm(config):
    """Run Approach 2: LSTM from scratch."""
    logger.info("\n" + "=" * 60)
    logger.info("  APPROACH 2: LSTM FROM SCRATCH")
    logger.info("=" * 60)
    from src.models.lstm_model import train_lstm
    train_lstm(config)


def run_bert(config):
    """Run Approach 3: Fine-tuned BERT."""
    logger.info("\n" + "=" * 60)
    logger.info("  APPROACH 3: FINE-TUNED BERT")
    logger.info("=" * 60)
    from src.models.bert_finetune import train_bert
    train_bert(config)


def run_zeroshot(config):
    """Run Approach 4: LLM Zero-Shot."""
    logger.info("\n" + "=" * 60)
    logger.info("  APPROACH 4: LLM ZERO-SHOT (BART-MNLI)")
    logger.info("=" * 60)
    from src.models.llm_zeroshot import run_zeroshot as _run_zeroshot
    _run_zeroshot(config)


def run_visualization(config):
    """Run Approach 5: PCA/t-SNE Visualization."""
    logger.info("\n" + "=" * 60)
    logger.info("  APPROACH 5: EMBEDDING VISUALIZATION")
    logger.info("=" * 60)
    from src.evaluation.visualize import visualize_all
    visualize_all(config)


def run_comparison(config):
    """Run model comparison."""
    logger.info("\n" + "=" * 60)
    logger.info("  MODEL COMPARISON")
    logger.info("=" * 60)
    from scripts.compare_models import compare_models
    compare_models(config)


def main():
    parser = argparse.ArgumentParser(description="DLT Sentiment Analysis Pipeline")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "tfidf", "lstm", "bert", "zeroshot", "viz", "compare"],
        help="Which model/step to run",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])

    start_time = time.time()

    runners = {
        "tfidf": run_tfidf,
        "lstm": run_lstm,
        "bert": run_bert,
        "zeroshot": run_zeroshot,
        "viz": run_visualization,
        "compare": run_comparison,
    }

    if args.model == "all":
        for name, runner in runners.items():
            step_start = time.time()
            logger.info(f"\n>>> Starting: {name}")
            try:
                runner(config)
                elapsed = time.time() - step_start
                logger.info(f">>> Completed {name} in {elapsed:.1f}s")
            except Exception as e:
                logger.error(f">>> FAILED {name}: {e}")
                import traceback
                traceback.print_exc()
    else:
        runners[args.model](config)

    total_time = time.time() - start_time
    logger.info(f"\n{'='*60}")
    logger.info(f"  TOTAL TIME: {total_time:.1f}s ({total_time/60:.1f} min)")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
