"""Four compact matrix views, with shared numeric statistics in every arm.

Natural/RCM structure uses one shared log-count scale. Signed magnitude
panels use one shared 12-decade log scale. Black means empty, white means
largest; sign is indicated by panel, not hue. Pixels aggregate bins, not
individual coefficients, so images neither certify SPD nor predict fill.

HYPRE 3.1.0 ILU exposes local reordering 0=none, 1=RCM (not AMD/ND).
RCM here uses the Boolean union of A and A.T, never numeric A+A.T: opposite
signs must not erase graph edges. SciPy/HYPRE can choose different RCM start
nodes, so this view is evidence of reorderability, not an exact worker trace.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from PIL import Image
from scipy.sparse.csgraph import reverse_cuthill_mckee

RENDERER_VERSION = "atsolver-render-v2"
_CLIP_DECADES = 12.0


def _to_png(grid: np.ndarray, resolution: int) -> bytes:
    image = Image.fromarray(grid).resize(
        (resolution, resolution), resample=Image.Resampling.NEAREST,
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def _log_normalize(grid: np.ndarray, lo_log10: float, hi_log10: float) -> np.ndarray:
    out = np.zeros_like(grid, dtype=np.uint8)
    mask = grid > 0.0
    if hi_log10 > lo_log10 and np.any(mask):
        clipped = np.clip(np.log10(grid[mask]), lo_log10, hi_log10)
        # 1..255 so that an occupied bin is always distinguishable from empty (0)
        out[mask] = (1.0 + 254.0 * (clipped - lo_log10) / (hi_log10 - lo_log10)).astype(np.uint8)
    return out


@dataclass(frozen=True)
class RenderedViews:
    structure_png: bytes
    structure_rcm_png: bytes
    positive_png: bytes
    negative_png: bytes
    stats: dict[str, object]


def render_views(matrix: sp.csr_matrix, bins: int = 128, resolution: int = 512) -> RenderedViews:
    if bins < 1 or resolution < 1:
        raise ValueError("bins and resolution must be positive")
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols or n_rows == 0:
        raise ValueError("matrix views require a nonempty square matrix")
    if not np.all(np.isfinite(matrix.data)) or np.iscomplexobj(matrix.data):
        raise ValueError("matrix views require finite real coefficients")
    coo = matrix.tocoo()
    row_bins = (coo.row * bins // max(n_rows, 1)).astype(np.int64)
    col_bins = (coo.col * bins // max(n_cols, 1)).astype(np.int64)

    counts = np.zeros((bins, bins), dtype=np.float64)
    pos_max = np.zeros((bins, bins), dtype=np.float64)
    neg_max = np.zeros((bins, bins), dtype=np.float64)
    np.add.at(counts, (row_bins, col_bins), 1.0)
    positive = coo.data > 0.0
    negative = coo.data < 0.0
    np.maximum.at(pos_max, (row_bins[positive], col_bins[positive]), coo.data[positive])
    np.maximum.at(neg_max, (row_bins[negative], col_bins[negative]), -coo.data[negative])

    graph = matrix.astype(bool)
    graph = graph.maximum(graph.T).tocsr()
    permutation = reverse_cuthill_mckee(graph, symmetric_mode=True)
    reordered = matrix[permutation, :][:, permutation].tocoo()
    rcm_counts = np.zeros_like(counts)
    np.add.at(rcm_counts, (reordered.row * bins // n_rows,
                          reordered.col * bins // n_cols), 1.0)

    max_count = float(max(counts.max(), rcm_counts.max()))

    def structure_grid(values: np.ndarray) -> np.ndarray:
        result = np.zeros((bins, bins), dtype=np.uint8)
        if max_count > 0:
            occupied = values > 0
            result[occupied] = (
                1.0 + 254.0 * np.log1p(values[occupied]) / np.log1p(max_count)
            ).astype(np.uint8)
        return result

    abs_data = np.abs(coo.data)
    global_max = float(abs_data.max()) if abs_data.size else 0.0
    hi = np.log10(global_max) if global_max > 0.0 else 0.0
    lo = hi - _CLIP_DECADES
    positive_grid = _log_normalize(pos_max, lo, hi)
    negative_grid = _log_normalize(neg_max, lo, hi)

    structure_png = _to_png(structure_grid(counts), resolution)
    structure_rcm_png = _to_png(structure_grid(rcm_counts), resolution)
    positive_png = _to_png(positive_grid, resolution)
    negative_png = _to_png(negative_grid, resolution)

    nonzero_abs = abs_data[abs_data > 0.0]
    stats: dict[str, object] = {
        "renderer_version": RENDERER_VERSION,
        "bins": bins,
        "resolution": resolution,
        "orientation": "row0_top_col0_left; magnitude_natural; structure_natural_or_rcm",
        "colormap": "grayscale; 0=empty; 1..255=occupied, darker=smaller",
        "structure_scale": "log1p(count), shared natural/RCM normalization",
        "structure_max_bin_count": max_count,
        "magnitude_aggregation": "per-bin maximum, positive and absolute-negative panels",
        "magnitude_log10_min": float(lo),
        "magnitude_log10_max": float(hi),
        "clip_decades": _CLIP_DECADES,
        "global_max_abs": global_max,
        "global_min_nonzero_abs": float(nonzero_abs.min()) if nonzero_abs.size else 0.0,
        "positive_entry_count": int(np.count_nonzero(positive)),
        "negative_entry_count": int(np.count_nonzero(negative)),
        "occupied_bin_fraction": float(np.mean(counts > 0.0)),
        "bandwidth_natural": int(np.max(np.abs(coo.row - coo.col))) if coo.nnz else 0,
        "bandwidth_rcm": (
            int(np.max(np.abs(reordered.row - reordered.col))) if reordered.nnz else 0
        ),
    }
    return RenderedViews(
        structure_png=structure_png,
        structure_rcm_png=structure_rcm_png,
        positive_png=positive_png,
        negative_png=negative_png,
        stats=stats,
    )
