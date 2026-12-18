from __future__ import annotations


import numpy as np
import scipy.sparse as sp


def stable_l2_norm(value: np.ndarray) -> float:

    array = np.asarray(value)
    if array.size == 0:
        return 0.0
    absolute = np.abs(array).ravel()
    scale = float(np.max(absolute))
    if scale == 0.0:
        return 0.0
    return float(scale * np.sqrt(np.sum((absolute / scale) ** 2)))


def relative_residual(A: sp.spmatrix, x: np.ndarray, b: np.ndarray) -> float:
    numerator = stable_l2_norm(np.asarray(A @ x - b))
    rhs_norm = stable_l2_norm(np.asarray(b))
    denominator = rhs_norm if rhs_norm > 0.0 else 1e-30
    return float(numerator / denominator)


def relative_error(x: np.ndarray, x_true: np.ndarray) -> float:
    true_norm = stable_l2_norm(np.asarray(x_true))
    denominator = true_norm if true_norm > 0.0 else 1e-30
    return float(stable_l2_norm(np.asarray(x - x_true)) / denominator)
