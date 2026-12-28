from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from src.activations import get_activation, softmax

ActivationArgument = Union[str, Sequence[str]]


class MLP:
    """A configurable multilayer perceptron trained with mini-batch SGD."""

    def __init__(
        self,
        input_size: int = 784,
        hidden_sizes: Sequence[int] = (256, 64),
        num_classes: int = 10,
        activations: ActivationArgument = "sigmoid",
        learning_rate: float = 0.1,
        weight_init: str | None = None,
        random_state: int = 42,
    ) -> None:
        self.input_size = int(input_size)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.num_classes = int(num_classes)
        self.learning_rate = float(learning_rate)

        if isinstance(activations, str):
            names = (activations,) * len(self.hidden_sizes)
        else:
            names = tuple(activations)
        if len(names) != len(self.hidden_sizes):
            raise ValueError(
                f"Got {len(names)} activation name(s) for "
                f"{len(self.hidden_sizes)} hidden layer(s)"
            )
        self.activation_names = tuple(name.lower() for name in names)
        self.activations = tuple(get_activation(name) for name in self.activation_names)
        self.weight_init = weight_init

        self.weights, self.biases = self._init_parameters(random_state)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _init_parameters(
        self, random_state: int
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Create the weight matrices and bias vectors layer by layer."""
        rng = np.random.default_rng(random_state)
        layer_sizes = [self.input_size, *self.hidden_sizes, self.num_classes]
        weights, biases = [], []
        for layer, (fan_in, fan_out) in enumerate(
            zip(layer_sizes[:-1], layer_sizes[1:])
        ):
            if self.weight_init is not None:
                strategy = self.weight_init.lower()
            else:
                activation = (
                    self.activation_names[layer]
                    if layer < len(self.activation_names)
                    else "sigmoid"
                )
                strategy = "he" if activation == "relu" else "xavier"
            if strategy == "he":
                scale = np.sqrt(2.0 / fan_in)
            elif strategy == "xavier":
                scale = np.sqrt(1.0 / fan_in)
            else:
                raise ValueError("weight_init must be 'he', 'xavier' or None")
            weights.append(rng.standard_normal((fan_out, fan_in)) * scale)
            biases.append(np.zeros((fan_out, 1)))
        return weights, biases

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------
    def forward(self, X: np.ndarray, cache: bool = False):
        """Compute class probabilities for ``X`` (features x samples)."""
        A = np.asarray(X, dtype=np.float64)
        step_cache = []
        for layer in range(len(self.weights) - 1):
            A_previous = A
            Z = self.weights[layer] @ A_previous + self.biases[layer]
            A = self.activations[layer][0](Z)
            if cache:
                step_cache.append((A_previous, A))
        Z_output = self.weights[-1] @ A + self.biases[-1]
        probabilities = softmax(Z_output, axis=0)
        if cache:
            step_cache.append((A, probabilities))
            return probabilities, step_cache
        return probabilities

    @staticmethod
    def compute_loss(probabilities: np.ndarray, Y: np.ndarray) -> float:
        """Mean cross-entropy over the batch columns."""
        return float(-np.mean(np.sum(Y * np.log(probabilities + 1e-12), axis=0)))

    def loss(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Cross-entropy of ``X`` against one-hot targets ``Y`` (no gradients)."""
        return self.compute_loss(self.forward(X), Y)

    def gradients(
        self, X: np.ndarray, Y: np.ndarray
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Return ``(loss, grad_W, grad_b)`` for one mini-batch."""
        probabilities, step_cache = self.forward(X, cache=True)
        loss = self.compute_loss(probabilities, Y)
        batch_size = Y.shape[1]

        delta = (probabilities - Y) / batch_size  # softmax + CE'nin birleşik türevi
        grad_W = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)

        A_previous = step_cache[-1][0]
        grad_W[-1] = delta @ A_previous.T
        grad_b[-1] = delta.sum(axis=1, keepdims=True)

        for layer in range(len(self.weights) - 2, -1, -1):
            A_previous, A_output = step_cache[layer]
            delta = (self.weights[layer + 1].T @ delta) * self.activations[layer][1](
                A_output
            )
            grad_W[layer] = delta @ A_previous.T
            grad_b[layer] = delta.sum(axis=1, keepdims=True)
        return loss, grad_W, grad_b

    def train_on_batch(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        learning_rate: float | None = None,
    ) -> float:
        """One forward pass + backward pass + SGD update; returns batch loss."""
        loss, grad_W, grad_b = self.gradients(X, Y)
        rate = self.learning_rate if learning_rate is None else float(learning_rate)
        for weight, bias, weight_grad, bias_grad in zip(
            self.weights, self.biases, grad_W, grad_b
        ):
            weight -= rate * weight_grad
            bias -= rate * bias_grad
        return loss

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the most likely class index for every column of ``X``."""
        return np.argmax(self.forward(X), axis=0)

    def accuracy(self, X: np.ndarray, labels: np.ndarray) -> float:
        """Fraction of columns whose predicted class equals ``labels``."""
        return float(np.mean(self.predict(X) == labels))

    @property
    def param_count(self) -> int:
        """Total number of trainable parameters (weights + biases)."""
        return sum(weight.size + bias.size for weight, bias in zip(self.weights, self.biases))

    def __repr__(self) -> str:
        layers = "-".join(
            [str(self.input_size)]
            + [
                f"{size}({name})"
                for size, name in zip(self.hidden_sizes, self.activation_names)
            ]
            + [str(self.num_classes)]
        )
        return (
            f"MLP({layers}, lr={self.learning_rate}, "
            f"params={self.param_count:,})"
        )
