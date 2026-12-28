from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.kmeans import KMeans

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "results" / "logs" / "kmeans_tests.txt"


def check_blob_recovery() -> tuple[bool, str]:
    """Four gaussian blobs must be split into four pure clusters."""
    rng = np.random.default_rng(7)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    truth = np.repeat(np.arange(4), 200)
    X = centers[truth] + rng.normal(0.0, 0.5, size=(800, 2))

    model = KMeans(n_clusters=4, n_init=3, random_state=0).fit(X)
    purity = 0.0
    for cluster in range(4):
        members = model.labels_ == cluster
        if members.any():
            purity += np.bincount(truth[members], minlength=4).max()
    purity /= len(X)

    sorted_centers = model.cluster_centers_[np.lexsort(model.cluster_centers_.T[::-1])]
    center_error = float(np.max(np.abs(sorted_centers - centers[np.lexsort(centers.T[::-1])])))
    passed = purity == 1.0 and center_error < 0.2
    return passed, f"purity={purity:.3f}, max centre error={center_error:.3f}"


def check_reproducibility() -> tuple[bool, str]:
    """Same seed must reproduce the identical clustering."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 5)) + np.repeat([[0, 0, 0, 0, 0], [3, 3, 3, 3, 3]], [150, 150], axis=0)
    first = KMeans(n_clusters=2, n_init=3, random_state=42).fit(X)
    second = KMeans(n_clusters=2, n_init=3, random_state=42).fit(X)
    passed = (
        np.array_equal(first.labels_, second.labels_)
        and np.array_equal(first.cluster_centers_, second.cluster_centers_)
        and first.inertia_ == second.inertia_
    )
    return passed, f"inertia={first.inertia_:.6f}"


def check_fixed_point() -> tuple[bool, str]:
    """After fit: each point in its nearest cluster, each centre is a mean."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(350, 6)) + rng.integers(0, 3, size=(350, 1)) * 4.0
    model = KMeans(n_clusters=7, n_init=2, random_state=3).fit(X)

    nearest = model.predict(X)
    assignment_ok = np.array_equal(nearest, model.labels_)

    max_mean_error = 0.0
    for cluster in range(7):
        members = model.labels_ == cluster
        if members.any():
            error = float(np.max(np.abs(X[members].mean(axis=0) - model.cluster_centers_[cluster])))
            max_mean_error = max(max_mean_error, error)
    passed = assignment_ok and max_mean_error < 1e-9
    return passed, f"nearest-centre assignment={assignment_ok}, max mean error={max_mean_error:.2e}"


def check_inertia_curve() -> tuple[bool, str]:
    """Inertia must fall with k and equal total SSE for k = 1."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(400, 3))
    inertias = [
        KMeans(n_clusters=k, n_init=2, random_state=0).fit(X).inertia_
        for k in range(1, 6)
    ]
    total_sse = float(np.sum((X - X.mean(axis=0)) ** 2))
    monotone = all(earlier >= later for earlier, later in zip(inertias, inertias[1:]))
    k1_ok = abs(inertias[0] - total_sse) < 1e-8
    passed = monotone and k1_ok
    return passed, "inertia(k=1..5)=" + ", ".join(f"{value:.2f}" for value in inertias)


def check_empty_clusters() -> tuple[bool, str]:
    """k larger than the number of distinct points must not crash."""
    X = np.vstack([np.zeros((50, 2)), np.ones((50, 2))])
    model = KMeans(n_clusters=3, n_init=2, max_iter=50, random_state=5).fit(X)
    passed = (
        model.labels_.shape == (100,)
        and model.cluster_centers_.shape == (3, 2)
        and model.inertia_ >= 0.0
        and np.isfinite(model.cluster_centers_).all()
    )
    return passed, f"inertia={model.inertia_:.4f}, iterations={model.n_iter_}"


def check_plus_plus_init() -> tuple[bool, str]:
    """k-means++ must pick existing, distinct samples as initial centres."""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 4))
    model = KMeans(n_clusters=5, n_init=1, random_state=0)
    centers = model._init_plus_plus(X, np.random.default_rng(0))

    existing = all(np.any(np.all(np.isclose(X, center), axis=1)) for center in centers)
    distinct = np.unique(centers, axis=0).shape[0] == 5
    passed = existing and distinct
    return passed, f"existing samples={existing}, distinct centres={distinct}"


def main() -> int:
    checks = (
        ("blob recovery", check_blob_recovery),
        ("reproducibility (same seed)", check_reproducibility),
        ("Lloyd fixed point", check_fixed_point),
        ("inertia curve k = 1..5", check_inertia_curve),
        ("empty clusters", check_empty_clusters),
        ("k-means++ initialisation", check_plus_plus_init),
    )

    lines: list[str] = ["K-Means unit tests (src.kmeans.KMeans)", "=" * 60]
    failures = 0
    for name, function in checks:
        passed, detail = function()
        status = "PASS" if passed else "FAIL"
        failures += 0 if passed else 1
        line = f"[{status}] {name}: {detail}"
        print(line)
        lines.append(line)

    lines.append("")
    lines.append(f"Summary: {len(checks) - failures} passed, {failures} failed")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nLog saved to: {LOG_PATH}")
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())
