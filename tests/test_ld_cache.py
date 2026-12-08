#!/usr/bin/env python3
"""regularize_ld_cached must be bit-identical to regularize_ld, hit or miss.

    python tests/test_ld_cache.py            # device from BEATRICE_DEVICE

Covers both of regularize_ld's paths: the Cholesky fast path (the small
preset's AR(1) LD is positive definite) and the eigendecomposition (the
medium preset's panel LD is rank-deficient). Also checks that a changed
matrix misses, and that a cache entry is reused rather than recomputed.
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.convert_to_cpu import cpu                                     # noqa: E402
from scripts.convert_to_gpu import gpu                                     # noqa: E402
from scripts.joint_trainer import read_ld                                  # noqa: E402
from scripts.ld_regularisation import regularize_ld, regularize_ld_cached  # noqa: E402


def ld_file(preset, region):
    data = os.path.join(REPO, {"small": "examples/data", "medium": "examples/data_medium"}[preset])
    if not os.path.exists(os.path.join(data, "manifest.tsv")):
        subprocess.run([sys.executable, os.path.join(REPO, "examples", "make_example_data.py"),
                        "--preset", preset], check=True, stdout=subprocess.DEVNULL)
    npy = os.path.join(data, f"region{region}.npy")
    return npy if os.path.exists(npy) else os.path.join(data, f"region{region}.ld")


def same(a, b):
    a, b = cpu(a).data.numpy(), cpu(b).data.numpy()
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def check(preset, region, cache):
    raw = read_ld(ld_file(preset, region))
    ok = True

    t = time.perf_counter()
    want = regularize_ld(gpu(torch.from_numpy(raw.copy())))
    t_plain = time.perf_counter() - t

    n0 = len(os.listdir(cache))
    miss = regularize_ld_cached(raw, cache)
    if len(os.listdir(cache)) != n0 + 1:
        print(f"  FAIL {preset} r{region}: a miss did not write exactly one entry"); ok = False
    t = time.perf_counter()
    hit = regularize_ld_cached(raw, cache)
    t_hit = time.perf_counter() - t
    if len(os.listdir(cache)) != n0 + 1:
        print(f"  FAIL {preset} r{region}: a hit wrote a new entry"); ok = False

    for name, got in (("miss", miss), ("hit", hit)):
        if not same(want, got):
            print(f"  FAIL {preset} r{region}: cached ({name}) differs from regularize_ld"); ok = False
        if got.device != want.device:
            print(f"  FAIL {preset} r{region}: {name} on {got.device}, want {want.device}"); ok = False

    changed = raw.copy()
    changed[0, 1] = changed[1, 0] = changed[0, 1] * 0.5
    regularize_ld_cached(changed, cache)
    if len(os.listdir(cache)) != n0 + 2:
        print(f"  FAIL {preset} r{region}: a changed matrix did not miss"); ok = False

    path = "eigh" if not same(want, (gpu(torch.from_numpy(raw)) + gpu(torch.from_numpy(raw)).T) / 2) else "fast"
    print(f"  {preset} region{region} (p={raw.shape[0]}, {path} path): bit-identical, "
          f"regularize {t_plain:.2f}s -> cache hit {t_hit:.3f}s" + ("" if ok else "  <- FAIL"))
    return ok


def main():
    print(f"device: {gpu(torch.zeros(1)).device}")
    with tempfile.TemporaryDirectory() as cache:
        ok = all([check("small", 1, cache), check("medium", 6, cache), check("medium", 5, cache)])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
