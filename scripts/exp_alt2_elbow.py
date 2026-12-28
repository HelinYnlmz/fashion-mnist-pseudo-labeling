from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config
from src.data import load_few_shot_dataset
from src.kmeans import KMeans
from src.pca_model import PCA
from src.pipeline import (
    cluster_pseudo_labels,
    format_confusion,
    pseudo_label_accuracy,
    train_pipeline_mlp,
)
from src.plotting import (
    plot_accuracy_vs_setting,
    plot_confusion_matrix,
    plot_elbow,
    plot_training_curves,
)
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
    parser.add_argument(
        "--candidate-k", nargs="+", type=int, default=[10, 20, 30, 40, 50, 60, 80, 100],
        help="sınıflandırma taramasındaki küme sayıları",
    )
    parser.add_argument(
        "--elbow-k", nargs="+", type=int, default=[5, 10, 15, 20, 30, 40, 50, 60, 80, 100],
        help="elbow eğrisinin çizileceği küme sayıları",
    )
    parser.add_argument("--elbow-restarts", type=int, default=1)
    parser.add_argument("--kmeans-restarts", type=int, default=3)
    parser.add_argument("--kmeans-max-iter", type=int, default=300)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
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


def geometric_elbow(k_values: list[int], inertias: list[float]) -> int:
    """Index of the point farthest from the chord of the normalised curve."""
    k = np.asarray(k_values, dtype=np.float64)
    inertia = np.asarray(inertias, dtype=np.float64)
    x = (k - k[0]) / (k[-1] - k[0])
    y = (inertia - inertia[0]) / (inertia[-1] - inertia[0])
    return int(np.argmax(y - x))


def format_table(rows: list[dict]) -> list[str]:
    lines = [
        "        k  inertia  kmeans_iter  distinct  pseudo_acc  epochs  best_epoch  "
        "train_acc  val_acc  test_acc  minutes",
        "---------  -------  -----------  --------  ----------  ------  ----------  "
        "---------  -------  --------  -------",
    ]
    for row in rows:
        lines.append(
            f"{row['k']:9d}  {row['inertia']:7.1f}  {row['kmeans_iterations']:11d}  "
            f"{row['distinct_labels']:8d}  {row['pseudo_accuracy']:10.4f}  "
            f"{row['epochs_run']:6d}  {row['best_val_epoch']:10d}  "
            f"{row['train_accuracy']:9.4f}  {row['val_accuracy']:7.4f}  "
            f"{row['test_accuracy']:8.4f}  {row['minutes']:7.1f}"
        )
    return lines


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
    features = x_train.T  # (N, p) rows for KMeans

    # ------------------------------------------------------------------
    # Stage 1: elbow curve (inertia vs k)
    # ------------------------------------------------------------------
    print(f"\n=== elbow curve: k = {arguments.elbow_k} ===")
    elbow_rows: list[tuple[int, float, int, float]] = []
    for k in arguments.elbow_k:
        started = time.perf_counter()
        kmeans = KMeans(
            n_clusters=k,
            n_init=arguments.elbow_restarts,
            max_iter=arguments.kmeans_max_iter,
            random_state=arguments.seed,
        ).fit(features)
        minutes = (time.perf_counter() - started) / 60.0
        elbow_rows.append((k, kmeans.inertia_, kmeans.n_iter_, minutes))
        print(
            f"  k={k:3d}  inertia={kmeans.inertia_:12.1f}  "
            f"iterations={kmeans.n_iter_:3d}  ({minutes:.1f} min)"
        )

    elbow_ks = [row[0] for row in elbow_rows]
    elbow_inertias = [row[1] for row in elbow_rows]
    elbow_index = geometric_elbow(elbow_ks, elbow_inertias)
    suggested_k = elbow_ks[elbow_index]
    print(f"geometric elbow suggestion: k = {suggested_k}")

    elbow_log = [
        "elbow inertia - assignment 2, alt senaryo 2",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"pca components={components}, kmeans n_init={arguments.elbow_restarts}, "
        f"max_iter={arguments.kmeans_max_iter}, seed={arguments.seed}",
        "",
        "   k       inertia  iterations  minutes",
        "----  ------------  ----------  -------",
    ]
    elbow_log += [
        f"{k:4d}  {inertia:12.1f}  {iterations:10d}  {minutes:7.1f}"
        for k, inertia, iterations, minutes in elbow_rows
    ]
    elbow_log += ["", f"geometric elbow suggestion: k = {suggested_k}", ""]
    elbow_log_path = LOG_DIR / "elbow_inertia.txt"
    elbow_log_path.parent.mkdir(parents=True, exist_ok=True)
    elbow_log_path.write_text("\n".join(elbow_log), encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage 2: classification sweep over the candidate k values
    # ------------------------------------------------------------------
    rows: list[dict] = []
    for k in arguments.candidate_k:
        print(f"\n=== classification sweep: k = {k} ===")
        labeling = cluster_pseudo_labels(
            x_train,
            data["y_train"],
            n_clusters=k,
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
            f"exp_alt2_elbow.py - assignment 2, alt senaryo 2 (k = {k})",
            f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
            f"pca components={components}, clusters={k}, seed={arguments.seed}",
            f"kmeans: n_init={arguments.kmeans_restarts}, max_iter={arguments.kmeans_max_iter}, "
            f"inertia={labeling.inertia:.2f}, iterations={labeling.kmeans_iterations}, "
            f"distinct revealed labels={labeling.distinct_labels}",
            f"mlp: hidden={config.HIDDEN_SIZES}, activation={config.ACTIVATION}, "
            f"lr={config.LEARNING_RATE:g}, batch={config.BATCH_SIZE}",
            f"early stopping: patience={arguments.patience}, best validation checkpoint restored",
            "",
        ]
        log_history(result.history, LOG_DIR / f"alt2_k{k}_train.txt", header)
        plot_training_curves(
            result.history,
            FIGURE_DIR / f"alt2_k{k}_curves.png",
            title=f"Alt Senaryo 2: k={k}, PCA p={components} - few-label pipeline training",
        )
        plot_confusion_matrix(
            result.test_confusion,
            data["class_names"],
            FIGURE_DIR / f"alt2_confusion_test_k{k}.png",
            title=f"Alt Senaryo 2: k={k} - test accuracy {result.test_accuracy:.2%}",
        )

        rows.append(
            {
                "k": k,
                "inertia": labeling.inertia,
                "kmeans_iterations": labeling.kmeans_iterations,
                "distinct_labels": labeling.distinct_labels,
                "pseudo_accuracy": pseudo_label_accuracy(labeling, data["y_train"]),
                "epochs_run": result.epochs_run,
                "best_val_epoch": result.best_val_epoch,
                "train_accuracy": result.train_accuracy,
                "val_accuracy": result.val_accuracy,
                "test_accuracy": result.test_accuracy,
                "minutes": result.minutes,
                "test_confusion": result.test_confusion,
            }
        )

    best = max(rows, key=lambda row: row["val_accuracy"])
    table = format_table(rows)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = LOG_DIR / f"alt2_sweep_summary_{timestamp}.txt"
    summary_lines = [
        "Assignment 2 - alt senaryo 2 sweep summary (elbow + k taraması)",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"pca components={components} (cumulative explained variance {cumulative:.4f}), "
        f"seed={arguments.seed}",
        f"pipeline per k: kmeans n_init={arguments.kmeans_restarts} -> nearest sample per cluster -> "
        f"pseudo-labels -> MLP {config.HIDDEN_SIZES} {config.ACTIVATION} lr={config.LEARNING_RATE:g} "
        f"batch={config.BATCH_SIZE} (max {arguments.max_epochs} epochs, patience {arguments.patience})",
        "val_acc selects the k; test_acc and test confusion matrices are reported for every k",
        "pseudo_acc = share of pseudo-labels matching the true training labels (diagnostic only)",
        "",
        "elbow curve (inertia, n_init=%d)" % arguments.elbow_restarts,
        "   k       inertia  iterations",
        "----  ------------  ----------",
        *[f"{k:4d}  {inertia:12.1f}  {iterations:10d}" for k, inertia, iterations, _ in elbow_rows],
        f"geometric elbow suggestion: k = {suggested_k}",
        "",
        "classification sweep",
        *table,
        "",
        f"best k by validation accuracy: k = {best['k']} "
        f"(val_acc={best['val_accuracy']:.4f}, test_acc={best['test_accuracy']:.4f}, "
        f"inertia={best['inertia']:.1f})",
        "",
    ]
    for row in rows:
        summary_lines += [
            f"test confusion matrix - k = {row['k']} (test_acc={row['test_accuracy']:.4f})",
            *format_confusion(row["test_confusion"], data["class_names"]),
            "",
        ]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    candidate_ks = [row["k"] for row in rows]
    plot_elbow(
        elbow_ks,
        elbow_inertias,
        FIGURE_DIR / "elbow_inertia.png",
        title=f"K-Means elbow curve (PCA p={components}) - highlighted: best k",
        highlight_k=best["k"],
    )
    plot_accuracy_vs_setting(
        candidate_ks,
        [row["val_accuracy"] for row in rows],
        [row["test_accuracy"] for row in rows],
        FIGURE_DIR / "alt2_accuracy_vs_k.png",
        x_label="number of clusters (k)",
        title="Alt Senaryo 2 - few-label pipeline accuracy vs k",
        highlight=best["k"],
    )

    print("\nclassification sweep")
    print("\n".join(table))
    print(
        f"\ngeometric elbow suggestion: k = {suggested_k}\n"
        f"best k by validation accuracy: k = {best['k']} "
        f"(val_acc={best['val_accuracy']:.4f}, test_acc={best['test_accuracy']:.4f})\n"
        f"log files : {elbow_log_path}, {summary_path}\n"
        "figures: elbow_inertia.png, alt2_accuracy_vs_k.png, "
        "alt2_confusion_test_k<k>.png, alt2_k<k>_curves.png"
    )
    return 0

if __name__ == "__main__":
    sys.exit(main())
