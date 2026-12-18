from __future__ import annotations

import os

NUMERICAL_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def numeric_environment_snapshot() -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in NUMERICAL_THREAD_ENV}
