from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config
from src.data import load_few_shot_dataset
from src.mlp import MLP
from src.pipeline import confusion_matrix, format_confusion
from src.plotting import plot_confusion_matrix, plot_training_curves
from src.trainer import best_epoch, first_epoch_reaching, log_history, train

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "results" / "logs"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"

TRAIN_TARGET = 1.0  # assignment-1 stop rule: train until 100% train accuracy


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    data = load_few_shot_dataset()

    model = MLP(
        input_size=config.INPUT_SIZE,
        hidden_sizes=config.HIDDEN_SIZES,
        num_classes=config.NUM_CLASSES,
        activations=config.ACTIVATION,
        learning_rate=config.LEARNING_RATE,
        random_state=arguments.seed,
    )
    print(f"scenario 1 - training on {data['x_train'].shape[1]:,} samples")
    history = train(
        model,
        data["x_train"],
        data["y_train"],
        data["x_val"],
        data["y_val"],
        epochs=arguments.max_epochs,
        batch_size=config.BATCH_SIZE,
        stop_at_train_accuracy=TRAIN_TARGET,
    )

    test_predictions = model.predict(data["x_test"])
    test_accuracy = float(np.mean(test_predictions == data["y_test"]))
    test_confusion = confusion_matrix(
        data["y_test"], test_predictions, data["num_classes"]
    )
    peak = best_epoch(history)
    first_full = first_epoch_reaching(history, TRAIN_TARGET)
    minutes = sum(stats.seconds for stats in history) / 60.0

    header = [
        "exp_scenario1.py - assignment 2, scenario 1 (assignment-1 winner on 50,000 samples)",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"architecture: {model}",
        f"activation={config.ACTIVATION}, lr={config.LEARNING_RATE:g}, "
        f"batch_size={config.BATCH_SIZE}, seed={arguments.seed}",
        f"stop criterion: training accuracy >= {TRAIN_TARGET:.0%} "
        f"(cap {arguments.max_epochs} epochs)",
        "",
    ]
    log_history(history, LOG_DIR / "scenario1_train.txt", header)

    plot_training_curves(
        history,
        FIGURE_DIR / "scenario1_curves.png",
        title="Scenario 1: 784-256-64 ReLU, lr=0.1, 50k training samples",
    )
    plot_confusion_matrix(
        test_confusion,
        data["class_names"],
        FIGURE_DIR / "scenario1_confusion_test.png",
        title=f"Scenario 1 - test accuracy {test_accuracy:.2%}",
    )

    summary = [
        "Assignment 2 - scenario 1 summary",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"model: {model}",
        f"samples: train={data['x_train'].shape[1]:,}  "
        f"validation={data['x_val'].shape[1]:,}  test={data['x_test'].shape[1]:,}",
        f"epochs run: {len(history)}  (first epoch with 100% train accuracy: "
        f"{first_full if first_full is not None else '-'})",
        f"best validation accuracy: {peak.val_accuracy:.4f} at epoch {peak.epoch}",
        f"final training accuracy: {history[-1].train_accuracy:.4f}",
        f"final validation accuracy: {history[-1].val_accuracy:.4f}",
        f"TEST accuracy: {test_accuracy:.4f}",
        f"training time: {minutes:.1f} minutes",
        "",
        f"test set ({data['x_test'].shape[1]:,} samples)",
        *format_confusion(test_confusion, data["class_names"]),
        "",
    ]
    summary_path = LOG_DIR / "scenario1_summary.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    print("\n".join(summary))
    print(f"log files : {LOG_DIR / 'scenario1_train.txt'}, {summary_path}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
