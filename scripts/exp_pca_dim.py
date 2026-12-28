from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from src import config
from src.data import load_few_shot_dataset
from src.pca_model import PCA
from src.pipeline import cluster_pseudo_labels, format_confusion, train_pipeline_mlp
from src.plotting import (
    plot_accuracy_vs_setting,
    plot_confusion_grid,
    plot_confusion_matrix,
    plot_explained_variance,
    plot_training_curves,
)
from src.trainer import log_history

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "results" / "logs"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--components", nargs="+", type=int, default=[20, 50, 100, 500],
        help="denenecek PCA özellik sayıları",
    )
    parser.add_argument("--clusters", type=int, default=50, help="K-Means küme sayısı")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--kmeans-restarts", type=int, default=3)
    parser.add_argument("--kmeans-max-iter", type=int, default=300)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args(argv)


def run_condition(
    p: int, pca: PCA, data: dict, arguments: argparse.Namespace
) -> dict:
    """Evaluate the k = 50 pipeline for one PCA component count ``p``."""
    print(f"\n=== PCA components = {p} ===")
    x_train = pca.transform(data["x_train"], p)
    x_val = pca.transform(data["x_val"], p)
    x_test = pca.transform(data["x_test"], p)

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

    header = [
        "exp_pca_dim.py - PCA component sweep (alt senaryo 1 pipeline, k=%d)" % arguments.clusters,
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"components={p}, clusters={arguments.clusters}, seed={arguments.seed}",
        f"kmeans: n_init={arguments.kmeans_restarts}, max_iter={arguments.kmeans_max_iter}, "
        f"inertia={labeling.inertia:.2f}, iterations={labeling.kmeans_iterations}, "
        f"distinct revealed labels={labeling.distinct_labels}",
        f"mlp: hidden={config.HIDDEN_SIZES}, activation={config.ACTIVATION}, "
        f"lr={config.LEARNING_RATE:g}, batch={config.BATCH_SIZE}",
        f"early stopping: patience={arguments.patience}, best validation checkpoint restored",
        "",
    ]
    log_history(result.history, LOG_DIR / f"pca_p{p}_train.txt", header)
    plot_training_curves(
        result.history,
        FIGURE_DIR / f"pca_p{p}_curves.png",
        title=f"PCA p={p}: few-label pipeline training (k={arguments.clusters})",
    )
    plot_confusion_matrix(
        result.val_confusion,
        data["class_names"],
        FIGURE_DIR / f"pca_p{p}_confusion_val.png",
        title=f"PCA p={p}: validation accuracy {result.val_accuracy:.2%}",
    )
    plot_confusion_matrix(
        result.test_confusion,
        data["class_names"],
        FIGURE_DIR / f"pca_p{p}_confusion_test.png",
        title=f"PCA p={p}: test accuracy {result.test_accuracy:.2%}",
    )

    return {
        "components": p,
        "cumulative_variance": float(pca.cumulative_explained_variance()[p - 1]),
        "inertia": labeling.inertia,
        "kmeans_iterations": labeling.kmeans_iterations,
        "distinct_labels": labeling.distinct_labels,
        "epochs_run": result.epochs_run,
        "best_val_epoch": result.best_val_epoch,
        "train_accuracy": result.train_accuracy,
        "val_accuracy": result.val_accuracy,
        "test_accuracy": result.test_accuracy,
        "val_confusion": result.val_confusion,
        "test_confusion": result.test_confusion,
        "minutes": result.minutes,
    }


def format_table(rows: list[dict]) -> list[str]:
    lines = [
        " components  cum_var  kmeans_iter  distinct  epochs  best_epoch  "
        "train_acc  val_acc  test_acc  minutes",
        "-----------  -------  -----------  --------  ------  ----------  "
        "---------  -------  --------  -------",
    ]
    for row in rows:
        lines.append(
            f"{row['components']:11d}  {row['cumulative_variance']:7.4f}  "
            f"{row['kmeans_iterations']:11d}  {row['distinct_labels']:8d}  "
            f"{row['epochs_run']:6d}  {row['best_val_epoch']:10d}  "
            f"{row['train_accuracy']:9.4f}  {row['val_accuracy']:7.4f}  "
            f"{row['test_accuracy']:8.4f}  {row['minutes']:7.1f}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    data = load_few_shot_dataset()

    print(f"fitting PCA on {data['x_train'].shape[1]:,} training images ...")
    pca = PCA().fit(data["x_train"])
    cumulative = pca.cumulative_explained_variance()

    rows = [run_condition(p, pca, data, arguments) for p in arguments.components]
    table = format_table(rows)

    best = max(rows, key=lambda row: row["val_accuracy"])
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = LOG_DIR / f"pca_sweep_summary_{timestamp}.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_lines = [
        "PCA component sweep - assignment 2, scenario 2 preprocessing",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"pca fit on: {data['x_train'].shape[1]:,} training images (784 features), seed={arguments.seed}",
        f"pipeline per condition: kmeans k={arguments.clusters} "
        f"(n_init={arguments.kmeans_restarts}) -> nearest sample per cluster -> "
        f"pseudo-labels -> MLP {config.HIDDEN_SIZES} {config.ACTIVATION} lr={config.LEARNING_RATE:g} "
        f"batch={config.BATCH_SIZE} (max {arguments.max_epochs} epochs, patience {arguments.patience})",
        "val_acc selects the feature count; test_acc is reported for information only",
        "",
        *table,
        "",
        f"selected components (best validation accuracy): {best['components']} "
        f"(cum_var={best['cumulative_variance']:.4f}, val_acc={best['val_accuracy']:.4f}, "
        f"test_acc={best['test_accuracy']:.4f})",
        "",
        "per-condition confusion matrices (rows = true class, cols = predicted)",
    ]
    for row in rows:
        summary_lines.append(
            f"--- p = {row['components']} "
            f"(val_acc={row['val_accuracy']:.4f}, test_acc={row['test_accuracy']:.4f}) ---"
        )
        summary_lines.append(
            f"validation set ({data['x_val'].shape[1]:,} samples)"
        )
        summary_lines.extend(
            format_confusion(row["val_confusion"], data["class_names"])
        )
        summary_lines.append("")
        summary_lines.append(f"test set ({data['x_test'].shape[1]:,} samples)")
        summary_lines.extend(
            format_confusion(row["test_confusion"], data["class_names"])
        )
        summary_lines.append("")
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    components = [row["components"] for row in rows]
    plot_accuracy_vs_setting(
        components,
        [row["val_accuracy"] for row in rows],
        [row["test_accuracy"] for row in rows],
        FIGURE_DIR / "pca_sweep.png",
        x_label="number of PCA components",
        title="PCA component sweep - few-label pipeline accuracy",
        highlight=best["components"],
    )
    plot_explained_variance(
        cumulative,
        FIGURE_DIR / "pca_explained_variance.png",
        marks=tuple(components),
    )
    plot_confusion_grid(
        [
            (f"p = {row['components']} - test accuracy {row['test_accuracy']:.2%}",
             row["test_confusion"])
            for row in rows
        ],
        data["class_names"],
        FIGURE_DIR / "pca_confusion_test_grid.png",
        title="PCA component sweep - test confusion matrices",
    )

    print("\nPCA component sweep")
    print("\n".join(table))
    print(
        f"\nselected components (best validation accuracy): {best['components']}\n"
        f"summary file: {summary_path}\n"
        "figures: pca_sweep.png, pca_explained_variance.png, pca_p<p>_curves.png,\n"
        "pca_p<p>_confusion_{val,test}.png, pca_confusion_test_grid.png"
    )
    return 0

if __name__ == "__main__":
    sys.exit(main())
