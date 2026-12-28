from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.trainer import EpochStats


def plot_training_curves(
    history: Sequence[EpochStats],
    path: Path,
    title: str | None = None,
) -> None:
    """Save loss and accuracy curves (train vs validation) as one PNG."""
    epochs = [stats.epoch for stats in history]
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(11, 4.2))

    loss_axis.plot(epochs, [stats.train_loss for stats in history], label="train")
    loss_axis.plot(epochs, [stats.val_loss for stats in history], label="validation")
    loss_axis.set_xlabel("epoch")
    loss_axis.set_ylabel("cross-entropy loss")
    loss_axis.set_title("Loss")
    loss_axis.grid(alpha=0.3)

    accuracy_axis.plot(
        epochs, [stats.train_accuracy for stats in history], label="train"
    )
    accuracy_axis.plot(
        epochs, [stats.val_accuracy for stats in history], label="validation"
    )
    accuracy_axis.set_xlabel("epoch")
    accuracy_axis.set_ylabel("accuracy")
    accuracy_axis.set_ylim(0.0, 1.02)
    accuracy_axis.set_title("Accuracy")
    accuracy_axis.grid(alpha=0.3)

    for axis in (loss_axis, accuracy_axis):
        axis.legend()

    figure.suptitle(title or "MLP training history")
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    path: Path,
    title: str = "Confusion matrix",
) -> None:
    """Save a 10x10 confusion matrix with annotated counts as a PNG."""
    matrix = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(7.4, 6.2))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    positions = np.arange(len(class_names))
    axis.set_xticks(positions, class_names, rotation=45, ha="right")
    axis.set_yticks(positions, class_names)
    axis.set_xlabel("predicted class")
    axis.set_ylabel("true class")
    axis.set_title(title)

    threshold = matrix.max() / 2.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:d}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion_grid(
    matrices: Sequence[tuple[str, np.ndarray]],
    class_names: Sequence[str],
    path: Path,
    title: str = "Confusion matrices",
) -> None:
    """Save several confusion matrices as one grid figure (two columns)."""
    matrices = list(matrices)
    ncols = 2
    nrows = (len(matrices) + ncols - 1) // ncols
    figure, axes = plt.subplots(nrows, ncols, figsize=(7.4 * ncols, 6.2 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for index, (panel_title, matrix) in enumerate(matrices):
        matrix = np.asarray(matrix)
        axis = axes[index]
        image = axis.imshow(matrix, cmap="Blues")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        positions = np.arange(len(class_names))
        axis.set_xticks(positions, class_names, rotation=45, ha="right")
        axis.set_yticks(positions, class_names)
        axis.set_xlabel("predicted class")
        axis.set_ylabel("true class")
        axis.set_title(panel_title, fontsize=9)
        threshold = matrix.max() / 2.0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:d}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if matrix[row, column] > threshold else "black",
                )

    for index in range(len(matrices), len(axes)):
        axes[index].axis("off")

    figure.suptitle(title)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_elbow(
    k_values: Sequence[int],
    inertias: Sequence[float],
    path: Path,
    title: str = "K-Means elbow curve",
    highlight_k: int | None = None,
) -> None:
    """Save the inertia-vs-k curve used by the elbow method (Alt Senaryo 2)."""
    k_list = list(k_values)
    inertia_list = list(inertias)
    figure, axis = plt.subplots(figsize=(7.4, 4.6))
    axis.plot(k_list, inertia_list, marker="o", linewidth=1.6, label="inertia")
    if highlight_k is not None and highlight_k in k_list:
        position = k_list.index(highlight_k)
        axis.scatter(
            [k_list[position]],
            [inertia_list[position]],
            s=90,
            color="tab:red",
            zorder=3,
            label=f"chosen k = {highlight_k}",
        )
    axis.set_xlabel("number of clusters (k)")
    axis.set_ylabel("inertia (within-cluster SSE)")
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_accuracy_vs_setting(
    values: Sequence[int],
    validation_accuracy: Sequence[float],
    test_accuracy: Sequence[float],
    path: Path,
    x_label: str,
    title: str,
    highlight: int | None = None,
) -> None:
    """Save validation/test accuracy curves against a discrete setting."""
    value_list = list(values)
    positions = np.arange(len(value_list))
    figure, axis = plt.subplots(figsize=(7.4, 4.6))
    axis.plot(positions, validation_accuracy, marker="o", label="validation accuracy")
    axis.plot(positions, test_accuracy, marker="s", label="test accuracy")
    if highlight is not None and highlight in value_list:
        axis.axvline(
            value_list.index(highlight), color="tab:red", linestyle="--", alpha=0.6
        )
    axis.set_xticks(positions, [str(value) for value in value_list])
    axis.set_xlabel(x_label)
    axis.set_ylabel("accuracy")
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_explained_variance(
    cumulative_ratio: np.ndarray,
    path: Path,
    marks: Sequence[int] = (),
    title: str = "PCA cumulative explained variance",
) -> None:
    """Save the cumulative explained-variance curve of the full PCA fit."""
    cumulative_ratio = np.asarray(cumulative_ratio)
    figure, axis = plt.subplots(figsize=(7.4, 4.6))
    components = np.arange(1, len(cumulative_ratio) + 1)
    axis.plot(components, cumulative_ratio, linewidth=1.6)
    for mark in marks:
        if 1 <= mark <= len(cumulative_ratio):
            axis.axvline(mark, color="tab:gray", linestyle=":", alpha=0.7)
            axis.scatter(
                [mark], [cumulative_ratio[mark - 1]], color="tab:red", s=40, zorder=3
            )
            axis.annotate(
                f"{mark}: {cumulative_ratio[mark - 1]:.3f}",
                (mark, cumulative_ratio[mark - 1]),
                textcoords="offset points",
                xytext=(6, -12),
                fontsize=8,
            )
    axis.set_xlabel("number of components")
    axis.set_ylabel("cumulative explained variance ratio")
    axis.set_title(title)
    axis.set_ylim(0.0, 1.02)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
