from __future__ import annotations

import numpy as np


class PCA:
    """PCA fitted on the training samples, projectable to any component count."""

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components

    def fit(self, X: np.ndarray) -> "PCA":
        """Estimate mean, covariance and the full eigenbasis from ``X``."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a (n_features, n_samples) matrix")
        n_features, n_samples = X.shape
        if n_samples < 2:
            raise ValueError("at least two samples are required to fit PCA")

        self.mean_ = X.mean(axis=1, keepdims=True)
        centered = X - self.mean_
        covariance = centered @ centered.T / (n_samples - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)  # ascending order
        order = np.argsort(eigenvalues)[::-1]
        # zero-variance directions can come out as tiny negative values
        eigenvalues = np.clip(eigenvalues[order], 0.0, None)
        self.all_explained_variance_ = eigenvalues
        self._eigenvectors = eigenvectors[:, order]  # (n_features, n_features)

        total_variance = eigenvalues.sum()
        self._cumulative_ratio = np.cumsum(eigenvalues) / total_variance

        k = n_features if self.n_components is None else int(self.n_components)
        if not 1 <= k <= n_features:
            raise ValueError(f"n_components must be in [1, {n_features}], got {k}")
        self.n_components_ = k
        return self

    @property
    def components_(self) -> np.ndarray:
        """Kept eigenvectors as columns, shape ``(n_features, n_components_)``."""
        return self._eigenvectors[:, : self.n_components_]

    @property
    def explained_variance_(self) -> np.ndarray:
        """Variance carried by every kept component (descending)."""
        return self.all_explained_variance_[: self.n_components_]

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        """Share of the total variance carried by every kept component."""
        return self.explained_variance_ / self.all_explained_variance_.sum()

    def transform(self, X: np.ndarray, n_components: int | None = None) -> np.ndarray:
        """Project ``X`` to ``(k, n_samples)`` coordinates."""
        if not hasattr(self, "mean_"):
            raise RuntimeError("PCA must be fitted before transform")
        k = self.n_components_ if n_components is None else int(n_components)
        if not 1 <= k <= self._eigenvectors.shape[1]:
            raise ValueError(
                f"n_components must be in [1, {self._eigenvectors.shape[1]}], got {k}"
            )
        X = np.asarray(X, dtype=np.float64)
        return self._eigenvectors[:, :k].T @ (X - self.mean_)

    def fit_transform(self, X: np.ndarray, n_components: int | None = None) -> np.ndarray:
        """Fit on ``X`` and return its projection in one call."""
        self.fit(X)
        return self.transform(X, n_components)

    def cumulative_explained_variance(self) -> np.ndarray:
        """Cumulative variance ratio for every component count 1..n_features."""
        return self._cumulative_ratio.copy()
