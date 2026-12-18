from __future__ import annotations


import numpy as np
import scipy.sparse as sp


def operator_image_rhs(matrix: sp.spmatrix, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_true = rng.standard_normal(matrix.shape[1]).astype(float)
    b = np.asarray(matrix @ x_true, dtype=float).reshape(-1)
    return b, x_true
