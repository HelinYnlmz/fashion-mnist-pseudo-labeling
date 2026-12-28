from __future__ import annotations

import gzip
import struct
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "fashion-mnist"

# Official file locations (Zalando repository, with S3 mirror as fallback).
MIRRORS = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
)

IDX_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

N_TRAIN = 50_000
N_VALIDATION = 10_000
N_TEST = 10_000


def download_dataset(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Download the four IDX files into ``data_dir`` unless already present."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, filename in IDX_FILES.items():
        destination = data_dir / filename
        if not destination.exists():
            _download_with_mirrors(filename, destination)
        paths[key] = destination
    return paths


def _download_with_mirrors(filename: str, destination: Path) -> None:
    """Try each mirror in order; clean up partial files on failure."""
    errors = []
    for base_url in MIRRORS:
        url = base_url + filename
        try:
            print(f"Downloading {filename} from {base_url} ...")
            urlretrieve(url, destination)
            size_kb = destination.stat().st_size / 1024
            print(f"  saved {destination.name} ({size_kb:.0f} KB)")
            return
        except (URLError, OSError) as error:
            errors.append(f"{url}: {error}")
            if destination.exists():
                destination.unlink()
    raise RuntimeError(
        f"Could not download {filename} from any mirror:\n" + "\n".join(errors)
    )


def load_idx_images(path: Path) -> np.ndarray:
    """Parse an IDX image file into a ``(N, 28, 28)`` uint8 array."""
    with gzip.open(path, "rb") as file:
        magic, n_images, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file (magic={magic})")
        buffer = file.read()
    return np.frombuffer(buffer, dtype=np.uint8).reshape(n_images, rows, cols)


def load_idx_labels(path: Path) -> np.ndarray:
    """Parse an IDX label file into an ``(N,)`` uint8 array."""
    with gzip.open(path, "rb") as file:
        magic, n_labels = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file (magic={magic})")
        buffer = file.read()
    return np.frombuffer(buffer, dtype=np.uint8).copy()


def flatten_and_normalise(images: np.ndarray) -> np.ndarray:
    """Convert ``(N, 28, 28)`` uint8 images to a ``(784, N)`` matrix in [0, 1]."""
    return images.reshape(len(images), -1).T.astype(np.float64) / 255.0


def to_one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Convert integer labels to a ``(num_classes, N)`` one-hot matrix."""
    one_hot = np.zeros((num_classes, labels.size), dtype=np.float64)
    one_hot[labels, np.arange(labels.size)] = 1.0
    return one_hot


def load_few_shot_dataset(data_dir: Path = DATA_DIR) -> dict[str, np.ndarray]:
    """Load Fashion-MNIST with the assignment-2 split (50k / 10k / 10k)."""
    paths = download_dataset(data_dir)
    train_images = load_idx_images(paths["train_images"])
    train_labels = load_idx_labels(paths["train_labels"])
    test_images = load_idx_images(paths["test_images"])
    test_labels = load_idx_labels(paths["test_labels"])

    if len(train_images) != N_TRAIN + N_VALIDATION:
        raise ValueError(
            f"expected {N_TRAIN + N_VALIDATION} training images, got {len(train_images)}"
        )

    # assigned by the assignment: first 50,000 rows = train, rest = validation
    return {
        "x_train": flatten_and_normalise(train_images[:N_TRAIN]),
        "y_train": train_labels[:N_TRAIN].astype(np.int64),
        "x_val": flatten_and_normalise(train_images[N_TRAIN:]),
        "y_val": train_labels[N_TRAIN:].astype(np.int64),
        "x_test": flatten_and_normalise(test_images),
        "y_test": test_labels.astype(np.int64),
        "class_names": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES),
    }
