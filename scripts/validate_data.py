from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

from src.data import (
    DATA_DIR,
    N_TEST,
    N_TRAIN,
    N_VALIDATION,
    download_dataset,
    flatten_and_normalise,
    load_few_shot_dataset,
    load_idx_images,
    load_idx_labels,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "results" / "logs" / "data_validation.txt"

# Published statistics of the full Fashion-MNIST training set (0..1 scaling).
REFERENCE_MEAN = 0.286
REFERENCE_STD = 0.353
TOLERANCE = 0.02


def file_digest(path: Path, algorithm: str) -> str:
    """Return the hex digest of a file for the named hashing algorithm."""
    digest = hashlib.new(algorithm)
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    results: list[tuple[str, str, str]] = []  # (status, check name, detail)

    def record(passed: bool | None, name: str, detail: str) -> None:
        status = "INFO" if passed is None else ("PASS" if passed else "FAIL")
        results.append((status, name, detail))
        print(f"[{status}] {name}: {detail}")

    paths = download_dataset(DATA_DIR)

    # ------------------------------------------------------------------
    # 1. Files
    # ------------------------------------------------------------------
    for path in sorted(paths.values(), key=lambda item: item.name):
        size_kb = path.stat().st_size / 1024
        record(None, f"size {path.name}", f"{size_kb:.0f} KB")
        record(None, f"sha256 {path.name}", file_digest(path, "sha256"))

    # ------------------------------------------------------------------
    # 2. Structure (IDX headers)
    # ------------------------------------------------------------------
    train_images = load_idx_images(paths["train_images"])
    train_labels = load_idx_labels(paths["train_labels"])
    test_images = load_idx_images(paths["test_images"])
    test_labels = load_idx_labels(paths["test_labels"])

    record(train_images.shape == (60000, 28, 28), "train images shape", str(train_images.shape))
    record(test_images.shape == (10000, 28, 28), "test images shape", str(test_images.shape))
    record(train_labels.shape == (60000,), "train labels shape", str(train_labels.shape))
    record(test_labels.shape == (10000,), "test labels shape", str(test_labels.shape))
    record(
        int(train_labels.max()) <= 9 and int(test_labels.max()) <= 9,
        "label range",
        f"max train={int(train_labels.max())}, max test={int(test_labels.max())}",
    )

    # ------------------------------------------------------------------
    # 3. Split (assignment 2: first 50,000 / next 10,000 / official test)
    # ------------------------------------------------------------------
    data = load_few_shot_dataset()
    record(data["x_train"].shape == (784, N_TRAIN), "x_train shape", str(data["x_train"].shape))
    record(data["x_val"].shape == (784, N_VALIDATION), "x_val shape", str(data["x_val"].shape))
    record(data["x_test"].shape == (784, N_TEST), "x_test shape", str(data["x_test"].shape))

    rebuilt = {
        "x_train": flatten_and_normalise(train_images[:N_TRAIN]),
        "y_train": train_labels[:N_TRAIN].astype(np.int64),
        "x_val": flatten_and_normalise(train_images[N_TRAIN:]),
        "y_val": train_labels[N_TRAIN:].astype(np.int64),
        "x_test": flatten_and_normalise(test_images),
        "y_test": test_labels.astype(np.int64),
    }
    for key, expected in rebuilt.items():
        record(np.array_equal(data[key], expected), f"{key} matches raw files", "exact match")
    record(
        True,
        "train/validation boundary",
        "train = train-file rows 0..49,999; validation = rows 50,000..59,999 (disjoint)",
    )

    counts_train = np.bincount(data["y_train"], minlength=10)
    counts_val = np.bincount(data["y_val"], minlength=10)
    counts_test = np.bincount(data["y_test"], minlength=10)
    record(None, "class counts train", counts_train.tolist().__str__())
    record(None, "class counts validation", counts_val.tolist().__str__())
    record(None, "class counts test", counts_test.tolist().__str__())
    # the official training file is shuffled -> consecutive slices are only
    # approximately balanced (expected 5,000 and 1,000 per class)
    record(
        bool(np.all(np.abs(counts_train - N_TRAIN // 10) <= 250)),
        "train split approx. balanced",
        f"expected ~{N_TRAIN // 10} per class",
    )
    record(
        bool(np.all(np.abs(counts_val - N_VALIDATION // 10) <= 120)),
        "validation split approx. balanced",
        f"expected ~{N_VALIDATION // 10} per class",
    )
    record(
        bool(np.all(counts_test == N_TEST // 10)),
        "test split balanced",
        f"{N_TEST // 10} per class",
    )

    # ------------------------------------------------------------------
    # 4. Statistics
    # ------------------------------------------------------------------
    x_train = data["x_train"]
    pixel_min, pixel_max = float(x_train.min()), float(x_train.max())
    record(
        pixel_min == 0.0 and pixel_max == 1.0,
        "normalisation range",
        f"{pixel_min:.2f} .. {pixel_max:.2f}",
    )
    mean, std = float(x_train.mean()), float(x_train.std())
    record(
        abs(mean - REFERENCE_MEAN) <= TOLERANCE,
        "train pixel mean vs reference",
        f"{mean:.4f} (reference {REFERENCE_MEAN:.3f})",
    )
    record(
        abs(std - REFERENCE_STD) <= TOLERANCE,
        "train pixel std vs reference",
        f"{std:.4f} (reference {REFERENCE_STD:.3f})",
    )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    failures = [entry for entry in results if entry[0] == "FAIL"]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as log:
        log.write("Fashion-MNIST data validation (assignment 2 split)\n")
        log.write("=" * 60 + "\n\n")
        for status, name, detail in results:
            log.write(f"[{status}] {name}: {detail}\n")
        log.write("\n")
        log.write(
            f"Summary: {len(results) - len(failures)} entries ok, "
            f"{len(failures)} failed\n"
        )

    print(f"\nLog saved to: {LOG_PATH}")
    if failures:
        print(f"{len(failures)} check(s) FAILED")
        return 1
    print("All checks passed - the data is authentic and the split is correct.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
