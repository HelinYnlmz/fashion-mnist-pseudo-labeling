from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from src.data import to_one_hot
from src.mlp import MLP

HISTORY_COLUMNS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds")

@dataclass


class EpochStats:
    """Performance measured at the end of one training epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    seconds: float


def iter_minibatches(
    n_samples: int, batch_size: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Yield index arrays for one epoch, visiting samples in random order."""
    order = rng.permutation(n_samples)
    for start in range(0, n_samples, batch_size):
        yield order[start : start + batch_size]


def train(
    model: MLP,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int = 64,
    stop_at_train_accuracy: float | None = None,
    patience: int | None = None,
    restore_best: bool = False,
    rng: np.random.Generator | None = None,
    verbose: bool = True,
) -> list[EpochStats]:
    """Train ``model`` for ``epochs`` epochs and return the per-epoch history."""
    rng = np.random.default_rng(0) if rng is None else rng
    y_train_one_hot = to_one_hot(y_train, model.num_classes)
    y_val_one_hot = to_one_hot(y_val, model.num_classes)

    n_samples = x_train.shape[1]
    history: list[EpochStats] = []

    best_val_accuracy = -1.0
    best_val_epoch = 0
    stale_epochs = 0
    best_weights: list[np.ndarray] | None = None
    best_biases: list[np.ndarray] | None = None

    if verbose:
        print(model)
        print(
            f"training on {n_samples:,} samples, validating on {x_val.shape[1]:,} "
            f"samples, batch_size={batch_size}, epochs={epochs}"
        )
        print("epoch | train_loss | train_acc | val_loss | val_acc | time")

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        total_loss = 0.0
        seen = 0
        for indices in iter_minibatches(n_samples, batch_size, rng):
            batch_loss = model.train_on_batch(
                x_train[:, indices], y_train_one_hot[:, indices]
            )
            total_loss += batch_loss * indices.size
            seen += indices.size

        stats = EpochStats(
            epoch=epoch,
            train_loss=total_loss / seen,
            train_accuracy=model.accuracy(x_train, y_train),
            val_loss=model.loss(x_val, y_val_one_hot),
            val_accuracy=model.accuracy(x_val, y_val),
            seconds=time.perf_counter() - started,
        )
        history.append(stats)
        if verbose:
            print(
                f"{stats.epoch:5d} | {stats.train_loss:10.4f} | "
                f"{stats.train_accuracy:9.4f} | {stats.val_loss:8.4f} | "
                f"{stats.val_accuracy:7.4f} | {stats.seconds:4.1f}s"
            )
        if stats.val_accuracy > best_val_accuracy:
            best_val_accuracy = stats.val_accuracy
            best_val_epoch = stats.epoch
            stale_epochs = 0
            if restore_best:
                best_weights = [weight.copy() for weight in model.weights]
                best_biases = [bias.copy() for bias in model.biases]
        else:
            stale_epochs += 1
        # ödev (d): istenen eğitim doğruluğuna ulaşınca eğitimi kes
        if (
            stop_at_train_accuracy is not None
            and stats.train_accuracy >= stop_at_train_accuracy
        ):
            if verbose:
                print(
                    f"stop: training accuracy reached "
                    f"{stats.train_accuracy:.4f} at epoch {stats.epoch}"
                )
            break
        # doğrulama başarısı iyileşmezse erken durdur
        if patience is not None and stale_epochs >= patience:
            if verbose:
                print(
                    f"early stop: validation accuracy did not improve for "
                    f"{stale_epochs} epochs (best {best_val_accuracy:.4f} "
                    f"at epoch {best_val_epoch})"
                )
            break
    if restore_best and best_weights is not None and best_biases is not None:
        model.weights = best_weights
        model.biases = best_biases
    return history


def first_epoch_reaching(
    history: Sequence[EpochStats], target: float = 1.0, key: str = "train_accuracy"
) -> int | None:
    """First epoch whose ``key`` metric reaches ``target`` (None if never)."""
    for stats in history:
        if getattr(stats, key) >= target:
            return stats.epoch
    return None


def best_epoch(history: Sequence[EpochStats], key: str = "val_accuracy") -> EpochStats:
    """Return the epoch with the highest value of ``key``."""
    return max(history, key=lambda stats: getattr(stats, key))


def log_history(
    history: Sequence[EpochStats],
    path: Path,
    header_lines: Sequence[str] = (),
) -> None:
    """Write the per-epoch numbers plus a small summary to a UTF-8 text file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as log:
        for line in header_lines:
            log.write(line + "\n")
        log.write("\t".join(HISTORY_COLUMNS) + "\n")
        for stats in history:
            log.write(
                f"{stats.epoch}\t{stats.train_loss:.6f}\t{stats.train_accuracy:.6f}\t"
                f"{stats.val_loss:.6f}\t{stats.val_accuracy:.6f}\t{stats.seconds:.2f}\n"
            )
        reached = first_epoch_reaching(history)
        peak = best_epoch(history)
        log.write("\nsummary\n")
        log.write(f"first epoch with 100% train accuracy: {reached}\n")
        log.write(f"best validation accuracy: {peak.val_accuracy:.4f} at epoch {peak.epoch}\n")
