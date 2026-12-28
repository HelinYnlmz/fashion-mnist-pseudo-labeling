from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config
from src.data import load_few_shot_dataset
from src.mlp import MLP
from src.pca_model import PCA
from src.pipeline import (
    cluster_pseudo_labels,
    format_confusion,
    pseudo_label_accuracy,
    train_pipeline_mlp,
)
from src.plotting import plot_confusion_matrix, plot_training_curves
from src.trainer import log_history

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "results" / "logs"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--components", type=int, default=None,
        help="PCA özellik sayısı (varsayılan: config.SELECTED_PCA_COMPONENTS)",
    )
    parser.add_argument("--clusters", type=int, default=50, help="K-Means küme sayısı")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--kmeans-restarts", type=int, default=3)
    parser.add_argument("--kmeans-max-iter", type=int, default=300)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args(argv)


def resolve_components(argument: int | None) -> int:
    """Use the CLI value, else config.SELECTED_PCA_COMPONENTS."""
    components = argument if argument is not None else config.SELECTED_PCA_COMPONENTS
    if components is None:
        raise SystemExit(
            "PCA component count is not set: set config.SELECTED_PCA_COMPONENTS or pass --components"
        )
    return int(components)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    components = resolve_components(arguments.components)
    data = load_few_shot_dataset()

    print(f"fitting PCA on {data['x_train'].shape[1]:,} training images ...")
    pca = PCA().fit(data["x_train"])
    cumulative = float(pca.cumulative_explained_variance()[components - 1])
    x_train = pca.transform(data["x_train"], components)
    x_val = pca.transform(data["x_val"], components)
    x_test = pca.transform(data["x_test"], components)

    labeling = cluster_pseudo_labels(
        x_train,
        data["y_train"],
        n_clusters=arguments.clusters,
        seed=arguments.seed,
        n_init=arguments.kmeans_restarts,
        max_iter=arguments.kmeans_max_iter,
    )
    result = train_pipeline_mlp(
        labeling,
        x_train,
        x_val,
        data["y_val"],
        x_test,
        data["y_test"],
        max_epochs=arguments.max_epochs,
        patience=arguments.patience,
        seed=arguments.seed,
    )

    model_repr = MLP(
        input_size=components,
        hidden_sizes=config.HIDDEN_SIZES,
        num_classes=config.NUM_CLASSES,
        activations=config.ACTIVATION,
        learning_rate=config.LEARNING_RATE,
        random_state=arguments.seed,
    )
    revealed_counts = np.bincount(labeling.cluster_labels, minlength=config.NUM_CLASSES)
    pseudo_counts = np.bincount(labeling.pseudo_labels, minlength=config.NUM_CLASSES)
    pseudo_acc = pseudo_label_accuracy(labeling, data["y_train"])

    header = [
        "exp_alt1_k50.py - assignment 2, alt senaryo 1 (k = 50)",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"pca components={components} (cumulative explained variance {cumulative:.4f}), seed={arguments.seed}",
        f"clusters={arguments.clusters}, kmeans n_init={arguments.kmeans_restarts}, "
        f"max_iter={arguments.kmeans_max_iter}",
        f"kmeans result: inertia={labeling.inertia:.2f}, iterations={labeling.kmeans_iterations}, "
        f"distinct revealed classes={labeling.distinct_labels}",
        f"mlp: {model_repr}",
        f"early stopping: patience={arguments.patience}, best validation checkpoint restored",
        "",
    ]
    log_history(result.history, LOG_DIR / "alt1_k50_train.txt", header)

    plot_training_curves(
        result.history,
        FIGURE_DIR / "alt1_k50_curves.png",
        title=f"Alt Senaryo 1: k=50, PCA p={components} - few-label pipeline training",
    )
    plot_confusion_matrix(
        result.val_confusion,
        data["class_names"],
        FIGURE_DIR / "alt1_k50_confusion_val.png",
        title=f"Alt Senaryo 1 (k=50) - validation accuracy {result.val_accuracy:.2%}",
    )
    plot_confusion_matrix(
        result.test_confusion,
        data["class_names"],
        FIGURE_DIR / "alt1_k50_confusion_test.png",
        title=f"Alt Senaryo 1 (k=50) - test accuracy {result.test_accuracy:.2%}",
    )

    summary = [
        "Assignment 2 - alt senaryo 1 (k = 50) summary",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"pca components: {components} (cumulative explained variance {cumulative:.4f})",
        f"clusters k={arguments.clusters} (KMeans n_init={arguments.kmeans_restarts}, "
        f"seed={arguments.seed}): inertia={labeling.inertia:.2f}, "
        f"iterations={labeling.kmeans_iterations}, distinct revealed classes={labeling.distinct_labels}",
        "revealed labels of the nearest image of every cluster (cluster order): "
        + labeling.cluster_labels.tolist().__str__(),
        "class counts among the revealed 50 labels: "
        + revealed_counts.tolist().__str__(),
        "pseudo-label class counts over the 50,000 training samples: "
        + pseudo_counts.tolist().__str__(),
        f"pseudo-label accuracy vs true training labels (diagnostic only): {pseudo_acc:.4f}",
        f"mlp: {model_repr}",
        f"epochs run: {result.epochs_run} (best validation epoch: {result.best_val_epoch})",
        f"training accuracy on pseudo-labels: {result.train_accuracy:.4f}",
        f"VALIDATION accuracy: {result.val_accuracy:.4f}",
        f"TEST accuracy: {result.test_accuracy:.4f}",
        f"training time: {result.minutes:.1f} minutes",
        "",
        f"validation set ({data['x_val'].shape[1]:,} samples)",
        *format_confusion(result.val_confusion, data["class_names"]),
        "",
        f"test set ({data['x_test'].shape[1]:,} samples)",
        *format_confusion(result.test_confusion, data["class_names"]),
        "",
    ]
    summary_path = LOG_DIR / "alt1_k50_summary.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    print("\n".join(summary))
    print(f"log files : {LOG_DIR / 'alt1_k50_train.txt'}, {summary_path}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
