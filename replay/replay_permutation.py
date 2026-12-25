"""Offline peak-allocation and result comparison for NVIDIA-NeMo/Evaluator#1209."""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
import tracemalloc
import warnings
from dataclasses import asdict
from itertools import product
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

LOG = logging.getLogger(__name__)
SIZES = (128, 500, 1000, 10000)
SOURCE = "src/nemo_evaluator/metrics/paired_tests.py"
BASE = "6ccc01c7a7a3c1031e058da94cb2d59f61b83d3b"
PR = "c5c31322361fe7610c4c894e35fc7f6f0e61925f"
SHA256 = {
    BASE: "70b2cd99b5352bd403dae3336e774e213bf52ee6e63b7c1f90b31f33efa46938",
    PR: "1003deadc503cba79dc86e140520fc5ebe71e9281adc34814974c832a48abf34",
}


def load(repo: Path, commit: str) -> ModuleType:
    """Import the verified stats module without the rest of the evaluator."""
    source = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(repo), "cat-file", "blob", f"{commit}:{SOURCE}"],
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=""),
    )
    if hashlib.sha256(source).hexdigest() != SHA256[commit]:
        raise ValueError(f"Unexpected contents at {commit}:{SOURCE}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "paired_tests.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location(f"paired_{commit}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


def measure(module: ModuleType, deltas: list[float]) -> tuple[dict, float]:
    """Keep input generation and reporting outside the traced interval."""
    tracemalloc.start()
    try:
        result = asdict(module.permutation_test(deltas))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak / (1 << 20)


def peaks(base: ModuleType, pr: ModuleType, pairs: int) -> None:
    # Advance through preceding inputs to preserve the original seeded stream.
    rng = np.random.default_rng(71)
    for n in SIZES:
        deltas = rng.choice([-0.2, 0.2, 0.0, 0.23, -0.24], size=n).tolist()
        if n == pairs:
            break
    # The old 10,000-by-10,000 calculation would allocate two arrays of ~763 MiB each.
    if pairs == 10000:
        after, new_peak = measure(pr, deltas)
        LOG.info("%d pairs: base skipped, PR %.2f MiB, p=%.6f", pairs, new_peak, after["p_value"])
    else:
        before, old_peak = measure(base, deltas)
        after, new_peak = measure(pr, deltas)
        if before != after:
            raise ValueError(f"Different results for {pairs} pairs")
        LOG.info("%d pairs: base %.2f MiB, PR %.2f MiB, p=%.6f", pairs, old_peak, new_peak, after["p_value"])


def parity(base: ModuleType, pr: ModuleType) -> None:
    rng = np.random.default_rng(2104)
    total = 0
    for n, permutations, seed in product((1, 2, 3, 7, 12, 32, 93), (0, 1, 17, 100, 513), (42, 11, 17, 118)):
        inputs = (rng.choice([0.0, 0.75, -1.0, 0.3], size=n).tolist(), rng.normal(size=n).tolist(), [0.0] * n)
        for deltas in inputs:
            expected = json.dumps(asdict(base.permutation_test(deltas, permutations, seed)), allow_nan=False)
            for cells in (5, 95, 2900, 1_000_000):
                with patch.object(pr, "_MAX_PERMUTATION_CELLS", cells):
                    actual = json.dumps(asdict(pr.permutation_test(deltas, permutations, seed)), allow_nan=False)
                if actual != expected:
                    raise ValueError(f"Mismatch at {n=}, {permutations=}, {seed=}, {cells=}, {deltas=}")
                total += 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if pr.permutation_test([]).p_value != 1:
            raise ValueError("Unexpected empty-input result")
    LOG.info("%d identical serialized reports. Empty input returned p=1 without warnings.", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="local Git repository containing both revisions")
    parser.add_argument("case", choices=["parity", *map(str, SIZES)], help="one check per process")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    LOG.info(
        "Python %s, NumPy %s, %s %s", platform.python_version(), np.__version__, platform.system(), platform.machine()
    )
    original, updated = load(args.repo, BASE), load(args.repo, PR)
    if args.case == "parity":
        parity(original, updated)
    else:
        peaks(original, updated, int(args.case))
