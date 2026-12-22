#!/usr/bin/env python3
"""New days over fine-tuning seeds: PER mean +- sd and a paired bootstrap on seed-averaged edits.

  python scripts/new_days/newday_seeds.py --out logs/newday/seeds/summary.json

Seed 42 is read from logs/newday/boot and logs/newday, seeds 1-4 from logs/newday/seeds (run_seeds.sh).
Missing files are skipped and the seed count is reported.
"""

import argparse
import json
import os

import numpy as np

TAGS = {
    "gru": "nd_gru",
    "scratch": "nd_scratch",
    "supervised": "nd_sup",
    "lejepa": "nd_lejepa",
    "lejepa_ctc": "nd_lejepa_ctc",
}
MODES = ("zero_prev", "zero_stage", "sup_k10_s0")
SEEDS = (42, 1, 2, 3, 4)


def path(tag, seed, mode):
    if seed == 42:
        return f"logs/newday/boot/{tag}_{mode}.json" if mode.startswith("zero") else f"logs/newday/{tag}_{mode}.json"
    return f"logs/newday/seeds/{tag}_s{seed}_{mode}.json"


def load(f):
    r = json.load(open(f))
    stage = list(r["stages"])[-1]
    rows = r.get("sentences", {}).get(stage)
    sent = None
    if rows:
        sent = {
            d: np.array(sorted([(i, e, n) for i, dd, e, n in rows if dd == d]), float)
            for d in sorted({d for _, d, _, _ in rows})
        }
        full = np.mean([100 * v[:, 1].sum() / v[:, 2].sum() for v in sent.values()])
        assert abs(full - r["stages"][stage]["mean"]) < 1e-6, (f, full)  # must match what newday_adapt.py reported
    days = {d: v for d, v in r["stages"][stage].items() if d != "mean"}
    return {"per": r["stages"][stage]["mean"], "days": days, "sent": sent}


def macro(e, n, picks):  # e, n: day -> arrays
    return float(np.mean([100 * e[d][picks[d]].sum() / n[d][picks[d]].sum() for d in e]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--references", default="scratch,supervised,lejepa,gru")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", default="logs/newday/seeds/summary.json")
    args = ap.parse_args()
    out = {}
    for mode in MODES:
        res, avg = {}, {}
        for name, tag in TAGS.items():
            runs = {s: load(path(tag, s, mode)) for s in SEEDS if os.path.exists(path(tag, s, mode))}
            if not runs:
                continue
            pers = [r["per"] for r in runs.values()]
            days = sorted(next(iter(runs.values()))["days"])
            res[name] = {
                "seeds": list(runs),
                "per": pers,
                "mean": float(np.mean(pers)),
                "sd": float(np.std(pers, ddof=1)) if len(pers) > 1 else 0.0,
                "by_day": {d: float(np.mean([r["days"][d] for r in runs.values()])) for d in days},
            }
            if all(r["sent"] is not None for r in runs.values()):  # edits averaged over seeds
                first = next(iter(runs.values()))["sent"]
                for r in runs.values():
                    assert all((r["sent"][d][:, [0, 2]] == first[d][:, [0, 2]]).all() for d in first), (name, mode)
                avg[name] = (
                    {d: np.mean([r["sent"][d][:, 1] for r in runs.values()], 0) for d in first},
                    {d: first[d][:, 2] for d in first},
                    {d: first[d][:, 0] for d in first},
                )
        rng = np.random.default_rng(0)
        if avg:
            n0 = next(iter(avg.values()))[1]
            draws = [{d: rng.integers(0, len(v), len(v)) for d, v in n0.items()} for _ in range(args.n)]
            full = {d: np.arange(len(v)) for d, v in n0.items()}
        for ref in [r for r in args.references.split(",") if r in avg]:
            e_r, n_r, i_r = avg[ref]
            boot_r = np.array([macro(e_r, n_r, p) for p in draws])
            for name, (e, n, i) in avg.items():
                if name == ref:
                    continue
                assert all((i[d] == i_r[d]).all() and (n[d] == n_r[d]).all() for d in i), (name, ref)
                diff = np.array([macro(e, n, p) for p in draws]) - boot_r
                lo, hi = np.percentile(diff, [2.5, 97.5])
                wins = (
                    sum(a < b for a, b in zip(res[name]["per"], res[ref]["per"]))
                    if res[name]["seeds"] == res[ref]["seeds"]
                    else None
                )
                res[name].setdefault("vs", {})[ref] = {
                    "delta": macro(e, n, full) - macro(e_r, n_r, full),
                    "ci95": [float(lo), float(hi)],
                    "seeds_better": wins,
                    "n_seeds": len(res[name]["seeds"]),
                }
        out[mode] = res
        print(f"== {mode}")
        for name, r in res.items():
            vs = "  ".join(
                f"vs {k} {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]"
                f" ({v['seeds_better']}/{v['n_seeds']} seeds lower)"
                for k, v in r.get("vs", {}).items()
            )
            print(
                f"   {name:11s} {r['mean']:5.1f} +- {r['sd']:4.1f} ({len(r['seeds'])} seeds)  "
                f"days {[round(v, 1) for v in r['by_day'].values()]}  {vs}"
            )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
