#!/usr/bin/env python3
"""Component test: vectorised `add` against the original `add_loop`.

    python tests/test_credible_add.py            # device from BEATRICE_DEVICE
    BEATRICE_DEVICE=cuda python tests/test_credible_add.py

`add` must write exactly the memo keys `add_loop` writes, in the same order,
leave pre-existing keys alone, and agree on every value. The old path runs
in float32 and I + w R_AA (w = n_sub * sigma_sq ~ 4,500) is badly conditioned
for near-collinear sets, so both are also compared against a float64
evaluation of the original formula: `add` should be at least as close to it
as `add_loop` is.

Values are posterior weights exp(log BF - mean_memo). Only their size
relative to the largest matters to a PIP, so agreement is measured in log
space on weights above 1e-12 of the largest; smaller ones cannot move a PIP.

Uses the medium preset's panel LD (rank-deficient, so it goes through the
eigh projection, like real LD) and the small preset's AR(1) LD.
"""
import math
import os
import subprocess
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.convert_to_gpu import gpu                     # noqa: E402
from scripts.ld_regularisation import regularize_ld        # noqa: E402
import scripts.generate_credible_sets as gc                # noqa: E402

N_SUB, SIGMA_SQ = 50_000, 0.0899
LOG_TOL = 1e-3      # max |log w_new - log w_old| on weights that matter
REL_FLOOR = 1e-12   # weights below this fraction of the max are ignored


def load(preset, region):
    data = os.path.join(REPO, {"small": "examples/data", "medium": "examples/data_medium"}[preset])
    if not os.path.exists(os.path.join(data, "manifest.tsv")):
        subprocess.run([sys.executable, os.path.join(REPO, "examples", "make_example_data.py"),
                        "--preset", preset], check=True, stdout=subprocess.DEVNULL)
    z = np.loadtxt(os.path.join(data, f"region{region}.z"), usecols=1)
    ld_path = os.path.join(data, f"region{region}.npy")
    ld = np.load(ld_path) if os.path.exists(ld_path) else np.loadtxt(
        os.path.join(data, f"region{region}.ld"))
    LD = regularize_ld(gpu(torch.from_numpy(ld.astype(np.float32))))
    Z = gpu(torch.from_numpy(z.astype(np.float32)))
    S = torch.linalg.solve(LD, Z.unsqueeze(1))
    return Z, LD, S


def make_p0(p, rng):
    # Spread like the learned prior in the medium run's log: ~1e-4 to ~4e-2.
    return gpu(torch.from_numpy(np.exp(rng.uniform(np.log(1e-4), np.log(4e-2), p)).astype(np.float32)))


def ref_log_bf(Z, LD, S, p0, ind, mean_memo):
    """The original abf formula, verbatim, in float64. Log space, unclamped."""
    w = N_SUB * SIGMA_SQ
    ld = LD.double(); z = Z.double().unsqueeze(1); s = S.double(); p0 = p0.double()
    VU = ld[ind][:, ind] * w
    zU = (z[ind].squeeze(-1) * w).unsqueeze(0)
    VS = ld[ind, :] @ s
    sig = torch.eye(len(ind), dtype=torch.float64, device=ld.device) + VU
    q = (zU @ torch.linalg.solve(sig, VS)) / 2
    prior = 1 - p0
    prior[ind] = p0[ind]
    return float(-torch.logdet(sig) / 2 + q + torch.log(prior).sum()) - mean_memo


def sets_to_test(Z, LD, rng):
    """Sizes 0..9: leads by |z|, their tight-LD neighbours, and random picks."""
    p = len(Z)
    order = np.argsort(-np.abs(Z.cpu().numpy()))
    ld = LD.cpu().numpy()
    lead = int(order[0])
    tag = int(np.argsort(-np.abs(ld[lead]))[1])          # most collinear with the lead
    out = [[], [lead], [lead, tag], sorted(order[:3].tolist())]
    for k in (5, 9):
        out.append(sorted(rng.choice(p, k, replace=False).tolist()))
    out.append(sorted(set(order[:4].tolist()) | {tag}))
    return out


def check(preset, region, rng):
    Z, LD, S = load(preset, region)
    p = len(Z)
    p0 = make_p0(p, rng)
    # A realistic offset: reformat_memo uses the max log BF, so take it over
    # the singletons, where most of the weight in these regions sits.
    mean_memo = max(ref_log_bf(Z, LD, S, p0, [j], 0.0)
                    for j in np.argsort(-np.abs(Z.cpu().numpy()))[:5])
    sig = torch.tensor(SIGMA_SQ)
    worst_new_old, worst_new_ref, worst_old_ref = 0.0, 0.0, 0.0
    ok = True
    for A in sets_to_test(Z, LD, rng):
        # A pre-existing entry that `add` must not overwrite.
        seed_key = tuple(sorted(set(A) | {int(rng.integers(p))}))
        base = {(): 0.123, seed_key: 4.56}
        m_old, m_new = dict(base), dict(base)
        gc.add_loop(m_old, mean_memo, Z, LD, N_SUB, sig, p0, S, list(A), range(p))
        gc.add(m_new, mean_memo, Z, LD, N_SUB, sig, p0, S, list(A), range(p))

        if list(m_old) != list(m_new):
            print(f"  FAIL {preset} r{region} A={A}: keys or their order differ "
                  f"({len(m_old)} vs {len(m_new)})")
            ok = False
            continue
        if m_new[seed_key] != 4.56 or m_new[()] != 0.123:
            print(f"  FAIL {preset} r{region} A={A}: overwrote a pre-existing key")
            ok = False

        keys = [k for k in m_old if k not in base]
        old = np.array([m_old[k] for k in keys])
        new = np.array([m_new[k] for k in keys])
        top = max(old.max(), new.max())
        live = (old > REL_FLOOR * top) | (new > REL_FLOOR * top)
        d_no = float(np.abs(np.log(new[live]) - np.log(old[live])).max()) if live.any() else 0.0
        worst_new_old = max(worst_new_old, d_no)

        # float64 reference on the weightiest keys (and the set itself).
        heavy = [keys[i] for i in np.argsort(-old)[:20]]
        for key in heavy:
            r = min(ref_log_bf(Z, LD, S, p0, list(key), mean_memo), math.log(1e15))
            if math.exp(r) < REL_FLOOR * top:
                continue
            worst_new_ref = max(worst_new_ref, abs(math.log(m_new[key]) - r))
            worst_old_ref = max(worst_old_ref, abs(math.log(m_old[key]) - r))
        if d_no > LOG_TOL:
            print(f"  FAIL {preset} r{region} |A|={len(A)}: max |log w_new - log w_old| "
                  f"{d_no:.2e} > {LOG_TOL:.0e}")
            ok = False
    print(f"  {preset} region{region} (p={p}): max |dlog w| new-old {worst_new_old:.2e}, "
          f"new-ref64 {worst_new_ref:.2e}, old-ref64 {worst_old_ref:.2e}"
          + ("" if ok else "  <- FAIL"))
    if worst_new_ref > max(10 * worst_old_ref, 1e-6):
        print("  FAIL: add is further from the float64 reference than add_loop")
        ok = False
    return ok


def main():
    rng = np.random.default_rng(0)
    print(f"device: {gpu(torch.zeros(1)).device}")
    ok = all([check("small", 1, rng), check("small", 2, rng),
              check("medium", 6, rng), check("medium", 3, rng)])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
