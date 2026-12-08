#!/usr/bin/env python3
"""Score Functional BEATRICE's output on simulated data against the known truth.

    python examples/check_results.py examples/results_joint
    python examples/check_results.py examples/results_medium examples/data_medium

The second argument is the data directory written by make_example_data.py
(default examples/data). Its meta.json says which annotation columns are
informative and which regions are null; without one, the original toy's
settings are assumed (columns 0 and 1 of 10, no null regions).

Reads each region's pip.csv, credible_set.txt and feature_importance.csv and
reports, per region, whether the causal variants were found and whether the
prior head selected the annotations that actually drove causality.

Only numpy and pandas are needed.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# The original toy, for data directories that predate meta.json.
TOY_META = {"informative_columns": [0, 1], "n_annot": 10, "null_regions": []}

# Above this many regions, print one line per region instead of a block.
COMPACT_ABOVE = 5


def read_sets(results_dir):
    cs_path = os.path.join(results_dir, "credible_set.txt")
    sets = []
    if os.path.exists(cs_path):
        for line in open(cs_path):
            idx = [int(t) for t in line.split()]
            if idx:
                sets.append(idx)
    return sets


def score_region(region, results_dir, truth, compact):
    pip = pd.read_csv(os.path.join(results_dir, "pip.csv"))
    causal = sorted(truth.loc[truth.is_causal == 1, "variant_index"])
    p = len(pip)

    ranked = pip.sort_values("pip", ascending=False)
    rank_of = {int(v): i + 1 for i, v in enumerate(ranked.variant_index)}
    pip_of = dict(zip(pip.variant_index, pip.pip))
    sets = read_sets(results_dir)
    top = int(ranked.variant_index.iloc[0])

    stats = {"p": p, "ranks": [rank_of[c] for c in causal], "n_sets": len(sets),
             "true_sets": sum(1 for s in sets if any(c in s for c in causal)),
             "captured": sum(1 for c in causal if any(c in s for s in sets)),
             "n_causal": len(causal), "sum_pip": float(pip.pip.sum())}

    if compact:
        if causal:
            print(f"  {region:<10} p={p:<6} causal ranks {stats['ranks']}, "
                  f"captured {stats['captured']}/{len(causal)}, "
                  f"sets {stats['true_sets']}/{len(sets)} true, sum PIP {stats['sum_pip']:.2f}")
        else:
            print(f"  {region:<10} p={p:<6} null: {len(sets)} sets (all false), "
                  f"max PIP {ranked.pip.iloc[0]:.3f}, sum PIP {stats['sum_pip']:.2f}")
        return stats

    print(f"  {region}  (p={p})")
    if not causal:
        print("    null region (no causal variants)")
        print(f"    max PIP {ranked.pip.iloc[0]:.3f}, sum PIP {stats['sum_pip']:.2f}, "
              f"credible sets {len(sets)} (all false)")
        return stats
    print(f"    causal variants      {causal}")
    print("    their PIPs           " +
          ", ".join(f"{c}:{pip_of[c]:.3f} (rank {rank_of[c]})" for c in causal))
    print(f"    top-ranked variant   {top} (PIP {ranked.pip.iloc[0]:.3f})"
          f"{'  <- causal' if top in causal else ''}")
    if sets:
        print(f"    credible sets        {sets}")
        print(f"    sets containing a causal variant   {stats['true_sets']}/{len(sets)}")
        print(f"    causal variants captured by a set  {stats['captured']}/{len(causal)}")
    else:
        print("    credible sets        none reported")
    return stats


def score_annotations(results_dir, meta):
    path = os.path.join(results_dir, "feature_importance.csv")
    if not os.path.exists(path):
        return
    n_annot = meta["n_annot"]
    informative = meta["informative_columns"]
    n_inf = len(informative)
    fi = pd.read_csv(path).sort_values("importance", ascending=False)
    ranks = {int(a): i + 1 for i, a in enumerate(fi.annotation_index)}
    got = [ranks[a] for a in informative]
    n_zero = int((fi.importance == 0).sum())

    print("\n  Annotation selection (the shared prior head)")
    print(f"    informative columns  {informative} of 0..{n_annot - 1}")
    print("    their ranks          " +
          ", ".join(f"col {a}: rank {r} of {n_annot}" for a, r in zip(informative, got)))
    print(f"    columns driven to exactly zero by the L1 penalty  {n_zero}/{n_annot}")
    hits = sum(1 for r in got if r <= n_inf)
    # Under a random ranking each informative column lands in the top n_inf
    # slots with probability n_inf / n_annot.
    print(f"    informative columns in the top {n_inf}: {hits}/{n_inf} "
          f"(expected {n_inf * n_inf / n_annot:.1f} by chance)")
    zeroed_inf = sum(1 for a in informative
                     if float(fi.loc[fi.annotation_index == a, "importance"].iloc[0]) == 0)
    if n_zero:
        print(f"    of the zeroed columns, informative: {zeroed_inf}, noise: {n_zero - zeroed_inf}")


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_joint")
    data = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "data")
    truth_path = os.path.join(data, "truth.tsv")
    meta_path = os.path.join(data, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else TOY_META
    truth = pd.read_csv(truth_path, sep="\t")

    print(f"Scoring {results} against {truth_path}\n")
    regions = sorted((r for r in truth.region.unique()
                      if os.path.isdir(os.path.join(results, r))),
                     key=lambda r: int(r.removeprefix("region")) if r.removeprefix("region").isdigit() else r)
    if not regions:
        sys.exit(f"no region subdirectories found under {results}")

    compact = len(regions) > COMPACT_ABOVE
    stats = []
    for region in regions:
        stats.append(score_region(region, os.path.join(results, region),
                                  truth[truth.region == region], compact))
        if not compact:
            print()

    # The prior head is shared, so any region's copy is the same file.
    score_annotations(os.path.join(results, regions[0]), meta)

    signal = [s for s in stats if s["n_causal"]]
    null = [s for s in stats if not s["n_causal"]]
    ranks = [r for s in signal for r in s["ranks"]]
    rel = [r / s["p"] for s in signal for r in s["ranks"]]

    print("\n  Overall")
    if ranks:
        print(f"    causal variants ranked first in their region   "
              f"{sum(1 for r in ranks if r == 1)}/{len(ranks)}")
        print(f"    ranked in the top 5                            "
              f"{sum(1 for r in ranks if r <= 5)}/{len(ranks)}")
        print(f"    median rank of a causal variant                {int(np.median(ranks))} "
              f"(median {100 * np.median(rel):.2f}% of its region)")
        n_sets = sum(s["n_sets"] for s in signal)
        print(f"    causal variants captured by a credible set     "
              f"{sum(s['captured'] for s in signal)}/{len(ranks)}")
        print(f"    credible sets in signal regions that are true  "
              f"{sum(s['true_sets'] for s in signal)}/{n_sets}")
    if null:
        print(f"    null regions: credible sets {sum(s['n_sets'] for s in null)} "
              f"(all false), mean sum PIP {np.mean([s['sum_pip'] for s in null]):.2f}")


if __name__ == "__main__":
    main()
