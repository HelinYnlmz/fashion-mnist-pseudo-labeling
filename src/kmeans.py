from __future__ import annotations

import numpy as np


class KMeans:
    """Lloyd's K-Means with k-means++ initialisation (NumPy only)."""

    def __init__(
        self,
        n_clusters: int = 50,
        n_init: int = 1,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray) -> "KMeans":
        """Run the k-means++ restarts and keep the solution with lowest inertia."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a (n_samples, n_features) matrix")
        n_samples = X.shape[0]
        if not 1 <= self.n_clusters <= n_samples:
            raise ValueError(
                f"n_clusters must be in [1, {n_samples}], got {self.n_clusters}"
            )
        if self.n_init < 1:
            raise ValueError("n_init must be at least 1")

        rng = np.random.default_rng(self.random_state)
        best_result = None
        for _ in range(self.n_init):
            centers = self._init_plus_plus(X, rng)
            labels, centers, inertia, n_iter = self._lloyd(X, centers)
            if best_result is None or inertia < best_result[2]:
                best_result = (labels, centers, inertia, n_iter)

        self.labels_, self.cluster_centers_, self.inertia_, self.n_iter_ = best_result
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit on ``X`` and return the cluster index of every sample."""
        return self.fit(X).labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign every row of ``X`` to its nearest final centroid."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("KMeans must be fitted before predict")
        return self._assign(np.asarray(X, dtype=np.float64), self.cluster_centers_)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _init_plus_plus(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """k-means++ seeding: D^2-weighted sampling of the starting centres."""
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features), dtype=np.float64)
        centers[0] = X[rng.integers(n_samples)]
        closest_sq = _squared_distances(X, centers[0])

        for index in range(1, self.n_clusters):
            total = closest_sq.sum()
            if total <= 0.0:  # every point coincides with an existing centre
                chosen = int(rng.integers(n_samples))
            else:
                probabilities = closest_sq / total
                chosen = int(rng.choice(n_samples, p=probabilities))
            centers[index] = X[chosen]
            closest_sq = np.minimum(closest_sq, _squared_distances(X, centers[index]))
        return centers

    # ------------------------------------------------------------------
    # Lloyd iterations
    # ------------------------------------------------------------------
    @staticmethod
    def _assign(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Index of the nearest centroid for every row of ``X``."""
        x_sq = np.einsum("ij,ij->i", X, X)[:, None]
        c_sq = np.einsum("ij,ij->i", centers, centers)[None, :]
        distances = x_sq - 2.0 * (X @ centers.T) + c_sq
        return np.argmin(distances, axis=1)

    def _lloyd(
        self, X: np.ndarray, centers: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Run Lloyd iterations until convergence; returns labels, centres, ..."""
        n_samples = X.shape[0]
        n_clusters = centers.shape[0]
        labels = np.full(n_samples, -1, dtype=np.int64)
        n_iter = 0

        for iteration in range(1, self.max_iter + 1):
            n_iter = iteration
            new_labels = self._assign(X, centers)

            new_centers = np.empty_like(centers)
            empty_clusters: list[int] = []
            for cluster in range(n_clusters):
                members = new_labels == cluster
                if members.any():
                    new_centers[cluster] = X[members].mean(axis=0)
                else:
                    empty_clusters.append(cluster)

            if empty_clusters:
                # boş küme: kendi merkezine en uzak örnekleri yeni merkez yap
                own_sq = np.sum((X - centers[new_labels]) ** 2, axis=1)
                farthest = np.argsort(own_sq)[::-1]
                for position, cluster in enumerate(empty_clusters):
                    new_centers[cluster] = X[farthest[position]]

            shift = float(np.linalg.norm(new_centers - centers))
            converged = np.array_equal(new_labels, labels) or shift <= self.tol
            labels = new_labels
            centers = new_centers
            if converged:
                break

        # inertia computed directly from the final centroids (no rounding debt)
        inertia = 0.0
        for cluster in range(n_clusters):
            members = X[labels == cluster]
            if members.size:
                inertia += float(np.sum((members - centers[cluster]) ** 2))
        return labels, centers, inertia, n_iter


def _squared_distances(X: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every row of ``X`` and ``point``."""
    return np.sum((X - point) ** 2, axis=1)
