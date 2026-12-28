from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src import config
from src.kmeans import KMeans
from src.mlp import MLP
from src.trainer import EpochStats, train

@dataclass


class ClusterLabeling:
    """Result of steps 1-3 for one (PCA dimension, k) condition."""

    n_clusters: int
    centroids: np.ndarray            # (k, p) centroids in the PCA space
    cluster_assignments: np.ndarray  # (N,) cluster index of every training sample
    selected_indices: np.ndarray     # (k,) training sample nearest to each centroid
    cluster_labels: np.ndarray       # (k,) revealed label of the selected sample
    pseudo_labels: np.ndarray        # (N,) cluster label of every training sample
    inertia: float
    kmeans_iterations: int

    @property
    def distinct_labels(self) -> int:
        """Number of different classes among the k revealed labels."""
        return int(np.unique(self.cluster_labels).size)

@dataclass


class ConditionResult:
    """Everything measured for one (PCA dimension, k) condition."""

    labeling: ClusterLabeling
    history: list[EpochStats]
    epochs_run: int
    best_val_epoch: int
    train_accuracy: float            # accuracy on the pseudo-labels
    val_accuracy: float              # accuracy on the true validation labels
    test_accuracy: float             # accuracy on the true test labels
    val_confusion: np.ndarray
    test_confusion: np.ndarray
    minutes: float


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = config.NUM_CLASSES
) -> np.ndarray:
    """Confusion matrix with rows = true class, columns = predicted class."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def format_confusion(matrix: np.ndarray, class_names: Sequence[str]) -> list[str]:
    """Text rendering of a confusion matrix plus per-class recall."""
    recalls = matrix.diagonal() / matrix.sum(axis=1)
    lines = [
        "confusion matrix (rows = true, cols = predicted)",
        "        " + "  ".join(f"{name[:6]:>6s}" for name in class_names),
    ]
    for name, row in zip(class_names, matrix):
        lines.append(f"{name[:6]:>6s}  " + "  ".join(f"{value:6d}" for value in row))
    lines.append(
        "per-class recall: "
        + ", ".join(
            f"{name[:6]}={value:.3f}" for name, value in zip(class_names, recalls)
        )
    )
    return lines


def nearest_sample_per_cluster(
    features: np.ndarray, assignments: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    """Index of the training sample nearest to each centroid, inside its cluster."""
    selected = np.empty(centroids.shape[0], dtype=np.int64)
    for cluster in range(centroids.shape[0]):
        members = np.flatnonzero(assignments == cluster)
        if members.size == 0:
            raise ValueError(f"cluster {cluster} has no members")
        distances = np.sum((features[members] - centroids[cluster]) ** 2, axis=1)
        selected[cluster] = members[np.argmin(distances)]
    return selected


def cluster_pseudo_labels(
    x_train_features: np.ndarray,
    y_train: np.ndarray,
    n_clusters: int,
    seed: int = config.SEED,
    n_init: int = 3,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> ClusterLabeling:
    """Steps 1-3: K-Means on the reduced features and cluster-level labels."""
    features = x_train_features.T  # (N, p): one sample per row for KMeans
    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        random_state=seed,
    ).fit(features)

    selected = nearest_sample_per_cluster(
        features, kmeans.labels_, kmeans.cluster_centers_
    )
    cluster_labels = y_train[selected]  # sadece seçilen k örneğin etiketi kullanılır
    pseudo_labels = cluster_labels[kmeans.labels_]

    return ClusterLabeling(
        n_clusters=n_clusters,
        centroids=kmeans.cluster_centers_,
        cluster_assignments=kmeans.labels_,
        selected_indices=selected,
        cluster_labels=cluster_labels,
        pseudo_labels=pseudo_labels,
        inertia=kmeans.inertia_,
        kmeans_iterations=kmeans.n_iter_,
    )


def pseudo_label_accuracy(labeling: ClusterLabeling, y_train: np.ndarray) -> float:
    """Share of pseudo-labels that coincide with the true training label."""
    return float(np.mean(labeling.pseudo_labels == y_train))


def train_pipeline_mlp(
    labeling: ClusterLabeling,
    x_train_features: np.ndarray,
    x_val_features: np.ndarray,
    y_val: np.ndarray,
    x_test_features: np.ndarray,
    y_test: np.ndarray,
    max_epochs: int = 120,
    patience: int | None = 10,
    seed: int = config.SEED,
    verbose: bool = True,
) -> ConditionResult:
    """Step 4: train the scenario-1 MLP on pseudo-labels and evaluate it."""
    model = MLP(
        input_size=x_train_features.shape[0],
        hidden_sizes=config.HIDDEN_SIZES,
        num_classes=config.NUM_CLASSES,
        activations=config.ACTIVATION,
        learning_rate=config.LEARNING_RATE,
        random_state=seed,
    )
    history = train(
        model,
        x_train_features,
        labeling.pseudo_labels,
        x_val_features,
        y_val,
        epochs=max_epochs,
        batch_size=config.BATCH_SIZE,
        patience=patience,
        restore_best=True,
        verbose=verbose,
    )

    val_predictions = model.predict(x_val_features)
    test_predictions = model.predict(x_test_features)
    best = max(history, key=lambda stats: stats.val_accuracy)

    return ConditionResult(
        labeling=labeling,
        history=history,
        epochs_run=len(history),
        best_val_epoch=best.epoch,
        train_accuracy=float(
            np.mean(model.predict(x_train_features) == labeling.pseudo_labels)
        ),
        val_accuracy=float(np.mean(val_predictions == y_val)),
        test_accuracy=float(np.mean(test_predictions == y_test)),
        val_confusion=confusion_matrix(y_val, val_predictions),
        test_confusion=confusion_matrix(y_test, test_predictions),
        minutes=sum(stats.seconds for stats in history) / 60.0,
    )
