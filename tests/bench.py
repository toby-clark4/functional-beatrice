#!/usr/bin/env python3
"""Time beatrice_joint stage by stage, and gate a change against a baseline.

One tool for both jobs in OPTIMISATIONS.md: section 0's regression gate and
section 1's "where does the time go". Each seed runs in its own subprocess, so
peak memory is per run and nothing leaks between seeds.

    # baseline, on the code as it is now
    python tests/bench.py record --preset small  --seeds 1,2,3
    python tests/bench.py record --preset medium --seeds 1 --device cuda

    # after a change: time it and gate it against that baseline
    python tests/bench.py check --preset small                  # strict (exact refactors)
    python tests/bench.py check --preset small --mode dist      # RNG-changing fixes
    python tests/bench.py check --preset medium --no-gate       # timings only

    # just run and time, no baseline involved
    python tests/bench.py run --preset medium --seeds 1 --device cuda

Extra beatrice_joint flags go after `--`, and become part of the recorded
configuration, which `check` then replays exactly:

    python tests/bench.py record --preset small --name small_completion -- \
        --posterior_completion 1e-3

Stages (seconds; CUDA is synchronised at every boundary):
    load     reading z/LD/annot + regularize_ld, summed over regions (part of setup);
             run and check cache the regularised LD (--ld_cache, default on;
             off for record), so after the first run this is mostly reading
    setup    run_joint entry -> first training step: load, model build
    train    the joint training loop
    credsets generate_credible_sets.main, summed over regions
    post     everything after training that is not credsets (memo, saving)
    total    run_joint, end to end (excludes interpreter start-up and CUDA init)

Stages are measured by wrapping the training loop's tqdm iterator,
generate_credible_sets.main and joint_trainer._load_region from outside, so
the package is not edited. If a refactor removes one of those seams, that
stage reports null and `total` still holds.

Gates
    strict  per region max|PIP diff| <= --pip_tol, identical credible sets, and
            max|feature importance diff| <= --fi_tol, seed by seed.
    dist    for changes that alter the random-number stream OR reorder float
            operations (most refactors - see below): summed over seeds,
            causal variants captured by a credible set must not fall, and
            false credible sets must not rise, by more than --slack of the
            baseline. Use several seeds, and medium rather than small, for
            power. Re-record afterwards so the next change is gated against
            the new code.

Strict only suits changes that are bit-identical in floating point (removing
syncs, I/O, dead code). The optimiser is chaotic: on `small`, running the same
seed on GPU instead of CPU moved PIPs by up to 0.16 (r 0.993), as much as
changing the seed does. A refactor that is exact algebraically but reorders
float operations (one Cholesky instead of inverse + logdet, dropping the
solve) will fail strict for the same reason and should be gated with dist,
plus a component test of the changed function on fixed inputs.

Baselines are per device: record one for each device you will check on.

Baselines live in tests/bench_runs/<name>/ (ignored); scratch runs in
tests/bench_runs/ (ignored).
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(REPO, "tests", "baseline")
RUNS = os.path.join(REPO, "tests", "bench_runs")
STAGES = ("load", "setup", "train", "credsets", "post", "total")
DATA_DIRS = {"small": "examples/data", "medium": "examples/data_medium",
             "large": "examples/data_large"}


# =============================================================================
# One seed, in a child process
# =============================================================================
def child(argv):
    """`bench.py _child <manifest> <out> <seed> -- <beatrice_joint flags>`."""
    manifest, out, seed = argv[0], argv[1], argv[2]
    flags = argv[4:] if len(argv) > 3 and argv[3] == "--" else []
    os.environ["FB_SEED"] = seed
    sys.path.insert(0, REPO)
    os.chdir(REPO)

    t_start = time.perf_counter()
    import torch
    from scripts.device import get_device
    device = get_device()
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    # Pay CUDA context creation and cuBLAS initialisation before the clock.
    if cuda:
        a = torch.randn(256, 256, device=device)
        (a @ a).sum().item()
        torch.linalg.cholesky(a @ a.T + 256 * torch.eye(256, device=device))
        sync()
        torch.cuda.reset_peak_memory_stats()
    t_init = time.perf_counter() - t_start

    import tqdm.auto
    import scripts.joint_trainer as jt
    import scripts.generate_credible_sets as gen_cred
    import beatrice_joint as bj

    marks = {"load": 0.0, "credsets": 0.0, "n_load": 0, "n_credsets": 0}

    def timed(name, fn):
        def wrapper(*a, **k):
            sync()
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                sync()
                marks[name] += time.perf_counter() - t
                marks["n_" + name] += 1
        return wrapper

    jt._load_region = timed("load", jt._load_region)
    gen_cred.main = timed("credsets", gen_cred.main)

    real_tqdm = tqdm.auto.tqdm

    def tqdm_spy(iterable, *a, **k):
        if k.get("desc") != "joint":
            return real_tqdm(iterable, *a, **k)

        def gen():
            sync()
            marks["train_start"] = time.perf_counter()
            for x in real_tqdm(iterable, *a, **k):
                yield x
            sync()
            marks["train_end"] = time.perf_counter()
        return gen()

    tqdm.auto.tqdm = tqdm_spy

    real_run_joint = jt.run_joint

    def run_joint_spy(options):
        sync()
        marks["run_start"] = time.perf_counter()
        real_run_joint(options)
        sync()
        marks["run_end"] = time.perf_counter()

    jt.run_joint = run_joint_spy

    bj.FLAGS(["beatrice_joint.py", f"--manifest={manifest}", *flags])
    bj.main(["beatrice_joint.py"])

    def span(a, b):
        return (marks[b] - marks[a]) if a in marks and b in marks else None

    stages = {
        "load": marks["load"] if marks["n_load"] else None,
        "setup": span("run_start", "train_start"),
        "train": span("train_start", "train_end"),
        "credsets": marks["credsets"] if marks["n_credsets"] else None,
        "total": span("run_start", "run_end"),
    }
    post = span("train_end", "run_end")
    stages["post"] = (post - (stages["credsets"] or 0.0)) if post is not None else None

    import resource
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing = {
        "seed": int(seed),
        "stages": stages,
        "init_s": t_init,
        "peak_rss_gb": rss_kb / 1e6,
        "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 1e9) if cuda else None,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if cuda else platform.processor(),
        "torch": torch.__version__,
    }
    with open(os.path.join(out, "timing.json"), "w") as f:
        json.dump(timing, f, indent=2)


# =============================================================================
# Parent: data, runs, comparison
# =============================================================================
def git_state():
    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            # Baselines are rewritten by `record` itself, so they do not count.
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no",
                              "--", ".", ":!tests/baseline"))}


def ensure_data(preset):
    data = os.path.join(REPO, DATA_DIRS[preset])
    if not os.path.exists(os.path.join(data, "manifest.tsv")):
        print(f"[bench] generating the {preset} data in {data}")
        subprocess.run([sys.executable, os.path.join(REPO, "examples", "make_example_data.py"),
                        "--preset", preset], check=True, stdout=subprocess.DEVNULL)
    return data


def rewrite_manifest(data, run_dir):
    """The data's manifest with absolute inputs and targets inside run_dir."""
    rows = open(os.path.join(data, "manifest.tsv")).read().splitlines()
    out = [rows[0]]
    for row in rows[1:]:
        if not row.strip():
            continue
        z, ld, annot, target, *rest = row.split("\t")
        abs_ = lambda p: p if os.path.isabs(p) else os.path.join(REPO, p)
        out.append("\t".join([abs_(z), abs_(ld), abs_(annot),
                              os.path.join(run_dir, os.path.basename(target)), *rest]))
    path = os.path.join(run_dir, "manifest.tsv")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    return path


def run_seeds(cfg, root, ld_cache=None):
    """Run every seed of `cfg` into root/seed<k>/; return their timings.

    `ld_cache` (a directory, or None) is passed as --ld_cache but kept out of
    `cfg`: a cache hit is bit-identical, so it changes timings, never results,
    and a baseline recorded without it still gates a run with it."""
    data = ensure_data(cfg["preset"])
    timings = []
    for seed in cfg["seeds"]:
        run_dir = os.path.join(root, f"seed{seed}")
        shutil.rmtree(run_dir, ignore_errors=True)
        os.makedirs(run_dir)
        manifest = rewrite_manifest(data, run_dir)
        flags = [f"--max_iter={cfg['max_iter']}",
                 f"--save_prior_weights={os.path.join(run_dir, 'prior_head.pt')}",
                 *cfg["flags"]]
        if ld_cache:
            flags.append(f"--ld_cache={ld_cache}")
        env = dict(os.environ, BEATRICE_DEVICE=cfg["device"])
        env.pop("FB_LD_CACHE", None)        # only the explicit choice above counts
        log = os.path.join(run_dir, "log.txt")
        print(f"[bench] {cfg['name']} seed {seed} on {cfg['device']} ... ", end="", flush=True)
        t = time.perf_counter()
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, os.path.abspath(__file__), "_child",
                                 manifest, run_dir, str(seed), "--", *flags],
                                env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            sys.exit(f"failed (exit {rc}); see {log}")
        timing = json.load(open(os.path.join(run_dir, "timing.json")))
        timing["ld_cache"] = ld_cache
        timings.append(timing)
        print(f"{timing['stages']['total']:.1f}s (wall {time.perf_counter() - t:.1f}s)")
    return timings


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def summarise(timings):
    s = {k: median([t["stages"][k] for t in timings]) for k in STAGES}
    s["peak_rss_gb"] = median([t["peak_rss_gb"] for t in timings])
    s["peak_gpu_gb"] = median([t["peak_gpu_gb"] for t in timings])
    return s


def print_timings(new, base=None):
    cols = list(STAGES) + ["peak_rss_gb", "peak_gpu_gb"]
    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"\n  {'':12}{'this run':>12}" + (f"{'baseline':>12}{'speedup':>10}" if base else ""))
    for k in cols:
        line = f"  {k:12}{fmt(new.get(k)):>12}"
        if base:
            b, n = base.get(k), new.get(k)
            sp = (f"{b / n:.2f}x" if (b and n and not k.startswith("peak")) else
                  (f"{n / b:.2f}x mem" if (b and n) else "-"))
            line += f"{fmt(b):>12}{sp:>10}"
        print(line)
    print("  (median over seeds; stage times in seconds, memory in GB)")


# --- reading outputs ---------------------------------------------------------
def read_region(d):
    import pandas as pd
    pip = pd.read_csv(os.path.join(d, "pip.csv")).sort_values("variant_index")
    sets = []
    cs = os.path.join(d, "credible_set.txt")
    if os.path.exists(cs):
        sets = [tuple(sorted(int(t) for t in ln.split())) for ln in open(cs) if ln.split()]
    fi = None
    fp = os.path.join(d, "feature_importance.csv")
    if os.path.exists(fp):
        fi = pd.read_csv(fp).sort_values("annotation_index").importance.to_numpy()
    return pip.pip.to_numpy(), sorted(sets), fi


def regions_of(seed_dir):
    return sorted((r for r in os.listdir(seed_dir)
                   if os.path.isfile(os.path.join(seed_dir, r, "pip.csv"))),
                  key=lambda r: int(r.removeprefix("region")) if r.removeprefix("region").isdigit() else r)


def accuracy(seed_dir, data):
    """Accuracy against the simulated truth, summed over regions.

    captured     causal variants that land in some credible set
    false_sets   credible sets containing no causal variant (null regions included)
    sets         all credible sets
    """
    import pandas as pd
    truth = pd.read_csv(os.path.join(data, "truth.tsv"), sep="\t")
    acc = {"captured": 0, "false_sets": 0, "sets": 0}
    for r in regions_of(seed_dir):
        causal = set(truth.loc[(truth.region == r) & (truth.is_causal == 1), "variant_index"])
        _, sets, _ = read_region(os.path.join(seed_dir, r))
        acc["captured"] += sum(1 for c in causal if any(c in s for s in sets))
        acc["false_sets"] += sum(1 for s in sets if not causal & set(s))
        acc["sets"] += len(sets)
    return acc


def gate_strict(cfg, new_root, gold_root, args):
    import numpy as np
    ok = True
    worst_pip, worst_fi = 0.0, 0.0
    for seed in cfg["seeds"]:
        nd, gd = os.path.join(new_root, f"seed{seed}"), os.path.join(gold_root, f"seed{seed}")
        if regions_of(nd) != regions_of(gd):
            print(f"  FAIL seed {seed}: regions differ"); ok = False; continue
        for r in regions_of(gd):
            p1, s1, f1 = read_region(os.path.join(nd, r))
            p0, s0, f0 = read_region(os.path.join(gd, r))
            d = float(np.max(np.abs(p1 - p0))) if len(p1) == len(p0) else float("inf")
            worst_pip = max(worst_pip, d)
            if d > args.pip_tol:
                print(f"  FAIL seed {seed} {r}: max|PIP diff| {d:.2e} > {args.pip_tol:.0e}")
                ok = False
            if s1 != s0:
                print(f"  FAIL seed {seed} {r}: credible sets differ\n"
                      f"        baseline {s0}\n        this run {s1}")
                ok = False
            if f0 is not None:
                dfi = float(np.max(np.abs(f1 - f0))) if f1 is not None else float("inf")
                worst_fi = max(worst_fi, dfi)
        if worst_fi > args.fi_tol:
            print(f"  FAIL seed {seed}: max|feature importance diff| {worst_fi:.2e} > {args.fi_tol:.0e}")
            ok = False
    print(f"  strict gate: worst max|PIP diff| {worst_pip:.2e} (tol {args.pip_tol:.0e}), "
          f"worst max|importance diff| {worst_fi:.2e} (tol {args.fi_tol:.0e}) -> "
          + ("PASS" if ok else "FAIL"))
    return ok


def gate_dist(cfg, new_root, gold_root, args):
    """Accuracy against the truth, summed over seeds, must not get worse.

    Not a per-seed PIP comparison: the variational optimiser is chaotic, so a
    change that only reorders floating-point operations moves PIPs about as
    much as changing the seed does (on `small`, CPU vs GPU gave PIP r 0.993;
    seed 1 vs seed 2 on the same device, 0.994). PIP r is printed for
    information and gated only if --min_r is given.
    """
    import numpy as np
    data = os.path.join(REPO, DATA_DIRS[cfg["preset"]])
    ok = True
    rs = []
    new = {"captured": 0, "false_sets": 0, "sets": 0}
    old = dict(new)
    for seed in cfg["seeds"]:
        nd, gd = os.path.join(new_root, f"seed{seed}"), os.path.join(gold_root, f"seed{seed}")
        p_new = np.concatenate([read_region(os.path.join(nd, r))[0] for r in regions_of(gd)])
        p_old = np.concatenate([read_region(os.path.join(gd, r))[0] for r in regions_of(gd)])
        rs.append(float(np.corrcoef(p_new, p_old)[0, 1]))
        for acc, d in ((new, nd), (old, gd)):
            for k, v in accuracy(d, data).items():
                acc[k] += v
    if args.min_r is not None and min(rs) < args.min_r:
        print(f"  FAIL PIP correlation {min(rs):.4f} < {args.min_r}")
        ok = False
    slack_cap = max(1, round(args.slack * old["captured"]))
    slack_false = max(1, round(args.slack * old["sets"]))
    if new["captured"] < old["captured"] - slack_cap:
        print(f"  FAIL causal variants captured: {new['captured']} vs baseline "
              f"{old['captured']} (allowed drop {slack_cap})")
        ok = False
    if new["false_sets"] > old["false_sets"] + slack_false:
        print(f"  FAIL false credible sets: {new['false_sets']} vs baseline "
              f"{old['false_sets']} (allowed rise {slack_false})")
        ok = False
    print(f"  dist gate over {len(cfg['seeds'])} seeds: causal captured {new['captured']} "
          f"(baseline {old['captured']}), false sets {new['false_sets']}/{new['sets']} "
          f"(baseline {old['false_sets']}/{old['sets']}); "
          f"PIP r per seed {[round(x, 3) for x in rs]} (info) -> " + ("PASS" if ok else "FAIL"))
    return ok


# =============================================================================
# Commands
# =============================================================================
def cache_dir(args):
    return os.path.join(RUNS, "ld_cache") if args.ld_cache == "on" else None


def build_cfg(args):
    return {"name": args.name or args.preset, "preset": args.preset,
            "seeds": [int(s) for s in args.seeds.split(",")],
            "device": args.device, "max_iter": args.max_iter, "flags": args.flags}


def cmd_run(args):
    cfg = build_cfg(args)
    root = os.path.join(RUNS, cfg["name"])
    print_timings(summarise(run_seeds(cfg, root, cache_dir(args))))
    print(f"\n  outputs in {root}")


def cmd_record(args):
    cfg = build_cfg(args)
    gold = os.path.join(BASELINE, cfg["name"])
    if os.path.exists(gold) and not args.force:
        sys.exit(f"{gold} exists; pass --force to re-record it")
    tmp = gold + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    timings = run_seeds(cfg, tmp, cache_dir(args))
    # Keep what the gates read; drop the pickled memos and PDFs.
    for seed in cfg["seeds"]:
        sd = os.path.join(tmp, f"seed{seed}")
        for r in regions_of(sd):
            for fn in os.listdir(os.path.join(sd, r)):
                if fn not in ("pip.csv", "credible_set.txt", "feature_importance.csv"):
                    os.remove(os.path.join(sd, r, fn))
        for fn in ("manifest.tsv", "prior_head.pt"):
            if os.path.exists(os.path.join(sd, fn)):
                os.remove(os.path.join(sd, fn))
    meta = {**cfg, "git": git_state(), "recorded": time.strftime("%Y-%m-%d %H:%M"),
            "summary": summarise(timings), "timings": timings}
    with open(os.path.join(tmp, "baseline.json"), "w") as f:
        json.dump(meta, f, indent=2)
    shutil.rmtree(gold, ignore_errors=True)
    os.rename(tmp, gold)
    print_timings(meta["summary"])
    print(f"\n  recorded baseline {gold} at {meta['git']['commit']}"
          + (" (+ uncommitted changes)" if meta["git"]["dirty"] else ""))


def cmd_check(args):
    name = args.name or args.preset
    gold = os.path.join(BASELINE, name)
    if not os.path.exists(os.path.join(gold, "baseline.json")):
        sys.exit(f"no baseline at {gold}; run `record` first")
    base = json.load(open(os.path.join(gold, "baseline.json")))
    cfg = {k: base[k] for k in ("name", "preset", "seeds", "device", "max_iter", "flags")}
    if args.seeds:
        cfg["seeds"] = [int(s) for s in args.seeds.split(",")]
        missing = set(cfg["seeds"]) - set(base["seeds"])
        if missing and not args.no_gate:
            sys.exit(f"seeds {sorted(missing)} are not in the baseline {base['seeds']}")
    if args.device and args.device != base["device"]:
        print(f"[bench] NOTE: running on {args.device}, baseline was {base['device']}: "
              "timings are not comparable, and the strict gate may see device noise")
        cfg["device"] = args.device
    root = os.path.join(RUNS, name)
    timings = run_seeds(cfg, root, cache_dir(args))
    print_timings(summarise(timings), base["summary"])
    if cache_dir(args) and not any(t.get("ld_cache") for t in base["timings"]):
        print("  (LD regularisation cached in this run, not in the baseline: "
              "`load` compares cached against computed)")
    print(f"  baseline: {base['git']['commit']}"
          + ("+dirty" if base["git"]["dirty"] else "") + f", recorded {base['recorded']}; "
          f"this run: {git_state()['commit']}" + ("+dirty" if git_state()["dirty"] else ""))
    if args.no_gate:
        return
    print()
    gate = gate_strict if args.mode == "strict" else gate_dist
    sys.exit(0 if gate(cfg, root, gold, args) else 1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        return child(sys.argv[2:])

    argv = sys.argv[1:]
    flags = []
    if "--" in argv:
        i = argv.index("--")
        argv, flags = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring for the stages and gates.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "record", "check"):
        p = sub.add_parser(name)
        p.add_argument("--preset", choices=DATA_DIRS, default="small")
        p.add_argument("--name", help="baseline name (default: the preset)")
        p.add_argument("--ld_cache", choices=("on", "off"),
                       default="off" if name == "record" else "on",
                       help="cache regularised LD in tests/bench_runs/ld_cache "
                            "(default: on, except off for record so a baseline "
                            "times the real regularisation cost)")
        if name == "check":
            p.add_argument("--seeds", help="subset of the baseline's seeds")
            p.add_argument("--device", help="override the baseline's device")
            p.add_argument("--mode", choices=("strict", "dist"), default="strict")
            p.add_argument("--no-gate", action="store_true", help="time only")
            p.add_argument("--pip_tol", type=float, default=1e-5)
            p.add_argument("--fi_tol", type=float, default=1e-5)
            p.add_argument("--min_r", type=float, default=None,
                           help="dist: also gate on per-seed PIP r (off by default; see gate_dist)")
            p.add_argument("--slack", type=float, default=0.05,
                           help="dist: allowed worsening, as a fraction of the baseline's "
                                "captured variants / credible sets (at least 1)")
        else:
            p.add_argument("--seeds", default="1")
            p.add_argument("--device", default="cpu", help="BEATRICE_DEVICE (cpu, cuda, ...)")
            p.add_argument("--max_iter", type=int, default=500)
        if name == "record":
            p.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    args.flags = flags
    {"run": cmd_run, "record": cmd_record, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
