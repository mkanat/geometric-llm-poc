from __future__ import annotations

import os

if os.environ.get("PYTEST_XDIST_WORKER"):
    _ = os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    _ = os.environ.setdefault("GOMP_SPINCOUNT", "0")
    _ = os.environ.setdefault("OMP_NUM_THREADS", "1")
    _ = os.environ.setdefault("MKL_NUM_THREADS", "1")
    _ = os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def pytest_configure() -> None:
    if os.environ.get("PYTEST_XDIST_WORKER"):
        import torch  # noqa: PLC0415

        torch.set_num_threads(1)
