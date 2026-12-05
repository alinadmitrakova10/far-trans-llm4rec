"""Capture the numeric runtime without importing optional algorithms."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform

import numpy
import scipy
import threadpoolctl


def build_blas(config):
    info = config["Build Dependencies"]["blas"]
    return {key: info.get(key) for key in ("name", "version", "openblas configuration")}


def capture_environment():
    try:
        implicit = version("implicit")
    except PackageNotFoundError:
        implicit = None
    numpy_config = numpy.show_config(mode="dicts")
    scipy_config = scipy.show_config(mode="dicts")
    pools = threadpoolctl.threadpool_info()
    for pool in pools:
        pool["filepath"] = Path(pool["filepath"]).name
    blas_pools = [
        {key: pool.get(key) for key in ("internal_api", "version", "threading_layer", "architecture")}
        for pool in pools if pool["user_api"] == "blas"
    ]
    return {
        "os": platform.platform(), "architecture": platform.machine(),
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "threadpoolctl": threadpoolctl.__version__, "implicit": implicit},
        "blas": {"numpy_build": build_blas(numpy_config), "scipy_build": build_blas(scipy_config),
                 "runtime": sorted(blas_pools, key=lambda item: tuple(str(v) for v in item.values()))},
        "threadpool_info": pools,
    }
