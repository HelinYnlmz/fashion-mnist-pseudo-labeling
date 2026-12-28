from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.data import load_idx_images, flatten_and_normalise, download_dataset, DATA_DIR
from src.pca_model import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "results" / "logs" / "pca_tests.txt"


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append((name, passed, detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # synthetic 20 x 200 matrix with a known low-rank structure + noise
    rng = np.random.default_rng(0)
    factors = rng.normal(size=(3, 200))
    X = np.vstack(
        [
            rng.normal(size=(20, 3)) @ factors + 0.05 * rng.normal(size=(20, 200)),
        ]
    )
    pca = PCA(n_components=10).fit(X)
    all_components = pca.components_ if pca.n_components_ == 20 else pca._eigenvectors

    gram = all_components.T @ all_components
    orthonormal = np.allclose(gram, np.eye(gram.shape[0]), atol=1e-10)
    record("orthonormal components (full basis)", orthonormal, f"max |C^T C - I| = {np.abs(gram - np.eye(20)).max():.2e}")

    eigenvalues = pca.all_explained_variance_
    sorted_desc = bool(np.all(np.diff(eigenvalues) <= 1e-12))
    non_negative = bool(np.all(eigenvalues >= 0.0))
    record("eigenvalues sorted / non-negative", sorted_desc and non_negative, f"first={eigenvalues[0]:.3f}, last={eigenvalues[-1]:.3e}")

    total_ratio = float(pca.cumulative_explained_variance()[-1])
    record("explained variance ratios sum to 1", abs(total_ratio - 1.0) < 1e-10, f"sum={total_ratio:.6f}")

    projected = pca.transform(X, 20)  # full projection
    reconstructed = pca._eigenvectors @ projected + pca.mean_
    error = float(np.max(np.abs(reconstructed - X)))
    record("full projection reconstructs X", error < 1e-10, f"max abs error={error:.2e}")

    projected10 = pca.transform(X, 10)
    projected_centered = projected10 - projected10.mean(axis=1, keepdims=True)
    projections_cov = projected_centered @ projected_centered.T / (X.shape[1] - 1)
    off_diagonal = projections_cov - np.diag(np.diag(projections_cov))
    diagonal_ok = np.allclose(np.diag(projections_cov), pca.all_explained_variance_[:10], rtol=1e-8, atol=1e-10)
    record("projection covariance diagonal = eigenvalues", diagonal_ok and np.abs(off_diagonal).max() < 1e-8, f"max off-diagonal={np.abs(off_diagonal).max():.2e}")

    cumulative = pca.cumulative_explained_variance()
    expected = np.cumsum(eigenvalues) / eigenvalues.sum()
    record("cumulative explained variance curve", np.allclose(cumulative, expected, atol=1e-12), "matches cumsum(eigenvalues)/sum")

    # real images: 784 features, the studied 500 components keep a large share
    paths = download_dataset(DATA_DIR)
    images = load_idx_images(paths["train_images"])[:2000]
    X_real = flatten_and_normalise(images)
    pca_real = PCA().fit(X_real)
    ratio_500 = float(pca_real.cumulative_explained_variance()[499])
    record("real images: 500 components explain most variance", 0.85 < ratio_500 < 1.0, f"ratio(500)={ratio_500:.4f}")

    failures = sum(1 for _, passed, _ in checks if not passed)
    lines = ["PCA unit tests (src.pca_model.PCA)", "=" * 60]
    lines += [f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}" for name, passed, detail in checks]
    lines += ["", f"Summary: {len(checks) - failures} passed, {failures} failed"]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nLog saved to: {LOG_PATH}")
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())
