#!/usr/bin/env python3
"""Paired bootstrap on the new-day validation sentences saved by newday_adapt.py.

  python scripts/new_days/newday_bootstrap.py --reference nd_scratch logs/newday/boot/*_zero_prev.json --out logs/newday/boot/zero_prev.json

Sentences are resampled within each day, with the same draw for every model. PER is the mean over days.
"""

import argparse
import json
import os
import re

import numpy as np


def load(path, stage):
    r = json.load(open(path))
    rows = r["sentences"][stage]
    days = sorted({d for _, d, _, _ in rows})
    by_day = {d: sorted([(i, e, n) for i, dd, e, n in rows if dd == d]) for d in days}
    return r, by_day


def macro(by_day, picks):
    return float(np.mean([100.0 * by_day[d][1][picks[d]].sum() / by_day[d][2][picks[d]].sum() for d in by_day]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "files",
        nargs="+",
        help="newday_adapt.py json files (zero mode); name = file name without _zero_prev / _zero_stage",
    )
    ap.add_argument("--stage", default="final", help="'final' = last stage of each file")
    ap.add_argument("--reference", required=True, help="model name used as the reference")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    models = {}
    for f in args.files:
        name = re.sub(r"_zero_(prev|stage)$", "", os.path.basename(f)[: -len(".json")])
        r = json.load(open(f))
        stage = list(r["stages"])[-1] if args.stage == "final" else args.stage
        _, by_day = load(f, stage)
        models[name] = {
            d: (np.array([i for i, _, _ in v]), np.array([e for _, e, _ in v]), np.array([n for _, _, n in v]))
            for d, v in by_day.items()
        }
        stored = r["stages"][stage]["mean"]
        full = macro(models[name], {d: np.arange(len(v[0])) for d, v in models[name].items()})
        assert abs(full - stored) < 1e-6, (name, full, stored)  # must match what newday_adapt.py reported
    ref = models[args.reference]
    for name, m in models.items():  # same sentences in the same order
        assert m.keys() == ref.keys() and all((m[d][0] == ref[d][0]).all() for d in ref), name

    rng = np.random.default_rng(args.seed)
    draws = [{d: rng.integers(0, len(v[0]), len(v[0])) for d, v in ref.items()} for _ in range(args.n)]
    full = {d: np.arange(len(v[0])) for d, v in ref.items()}
    out = {"reference": args.reference, "n": args.n, "days": {d: int(len(v[0])) for d, v in ref.items()}, "models": {}}
    ref_boot = np.array([macro(ref, p) for p in draws])
    for name, m in models.items():
        per = macro(m, full)
        diff = np.array([macro(m, p) for p in draws]) - ref_boot
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out["models"][name] = {
            "per": per,
            "per_by_day": {d: macro({d: m[d]}, {d: full[d]}) for d in m},
            "diff": per - macro(ref, full),
            "ci95": [float(lo), float(hi)],
            "p_worse_or_equal": float(np.mean(diff >= 0)),
        }
        print(
            f"{name:16s} PER {per:5.1f}  vs {args.reference}: {per - macro(ref, full):+5.1f} "
            f"[{lo:+5.1f}, {hi:+5.1f}]  by day {[round(v, 1) for v in out['models'][name]['per_by_day'].values()]}"
        )
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
