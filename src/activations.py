from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

ActivationPair = Tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid ``1 / (1 + exp(-z))``."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    non_negative = z >= 0.0
    out[non_negative] = 1.0 / (1.0 + np.exp(-z[non_negative]))
    exp_z = np.exp(z[~non_negative])
    out[~non_negative] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
    """Derivative of the sigmoid given its output ``a = sigmoid(z)``."""
    return a * (1.0 - a)


def tanh(z: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent; squashes inputs into ``(-1, 1)`` and is zero-centred."""
    return np.tanh(np.asarray(z, dtype=np.float64))


def tanh_derivative(a: np.ndarray) -> np.ndarray:
    """Derivative of tanh given its output ``a = tanh(z)``: ``1 - a**2``."""
    return 1.0 - a * a


def relu(z: np.ndarray) -> np.ndarray:
    """Rectified linear unit ``max(0, z)``; no saturation for positive inputs."""
    return np.maximum(0.0, np.asarray(z, dtype=np.float64))


def relu_derivative(a: np.ndarray) -> np.ndarray:
    """Derivative of ReLU given its output ``a = relu(z)``."""
    return (a > 0.0).astype(np.float64)


def softmax(z: np.ndarray, axis: int = 0) -> np.ndarray:
    """Numerically stable softmax along ``axis``."""
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)

ACTIVATIONS: Dict[str, ActivationPair] = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "relu": (relu, relu_derivative),
}


def get_activation(name: str) -> ActivationPair:
    """Return the ``(forward, derivative)`` pair registered under ``name``."""
    try:
        return ACTIVATIONS[name.lower()]
    except KeyError:
        available = ", ".join(sorted(ACTIVATIONS))
        raise ValueError(
            f"Unknown activation {name!r}. Available: {available}"
        ) from None
