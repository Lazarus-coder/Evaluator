# Replaying the paired permutation benchmark

[NVIDIA-NeMo/Evaluator #1209](https://github.com/NVIDIA-NeMo/Evaluator/pull/1209) batches the sign draws in `permutation_test`. With 1,000 paired deltas and 10,000 permutations, the peak allocation traced by Python fell from **152.72 MiB to 15.40 MiB**. All 1,680 serialized result comparisons matched on the test grid below.

## Prepare once with network access

Run these commands beside `replay_permutation.py`. If a local clone already has both commits, skip the Git commands and pass its path in place of `Evaluator.git`.

```sh
git init --bare -q Evaluator.git
git -C Evaluator.git fetch --no-tags --depth=2 https://github.com/NVIDIA-NeMo/Evaluator.git \
  c5c31322361fe7610c4c894e35fc7f6f0e61925f
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.5
```

## Run offline

```sh
(
  set -e
  for check in 128 500 1000 10000 parity; do
    .venv/bin/python -I -B replay_permutation.py Evaluator.git "$check"
  done
)
```

Each size runs in a fresh process so earlier allocations cannot stay resident. The script checks the SHA-256 of the [base](https://github.com/NVIDIA-NeMo/Evaluator/blob/6ccc01c7a7a3c1031e058da94cb2d59f61b83d3b/src/nemo_evaluator/metrics/paired_tests.py) and [patched](https://github.com/NVIDIA-NeMo/Evaluator/blob/c5c31322361fe7610c4c894e35fc7f6f0e61925f/src/nemo_evaluator/metrics/paired_tests.py) statistics modules before importing them from local Git objects. It needs no model, dataset, or full evaluator installation.

| Paired deltas | Base peak (MiB) | Patched peak (MiB) | p-value |
|---:|---:|---:|---:|
| 128 | 19.66 | 15.39 | 0.522348 |
| 500 | 76.42 | 15.40 | 0.638936 |
| 1,000 | 152.72 | 15.40 | 0.097290 |
| 10,000 | Skipped | 15.40 | 0.736826 |

These readings used CPython 3.12.16 and NumPy 2.5.5 on macOS arm64. The script starts `tracemalloc` after constructing the input and stops after converting the result to a dictionary. Whole-process resident memory also includes the interpreter, libraries and retained allocations. Expect some variation across systems.

The input generator uses seed 71 and advances through the listed sizes in order. Each call uses the evaluator defaults of 10,000 permutations and seed 42. The first three rows check every result field. The last row extends the same input stream for the patched version alone. The base would require roughly 1.49 GiB for two full 64-bit matrices.

The `parity` check uses seed 2104 for discrete, normal and all-zero inputs. It compares all dataclass fields as strict JSON across 7 lengths, 5 permutation counts, 4 sign seeds, 3 input families and 4 batch limits. A separate check treats warnings as errors and verifies that an empty input returns p=1.

Prepared with Codex.
