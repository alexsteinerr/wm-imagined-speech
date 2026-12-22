#!/usr/bin/env python
"""2-fold cross-validation over the held-out days for the pseudo-label rotation (pre-registered).

Each fold's (reg, step) is chosen on the other fold's days; a step is the end of a pseudo-label round.
Same design as fewrot_stats.py.

  python scripts/zero_shot/pseudorot_stats.py logs/pseudorot
"""

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from scripts.zero_shot.newday_ens import paired

N_FLIP = 10000
PRIMARY, CONTROL = "card_anchored_swap", "card_swap"


def macro_per(err, lens, days):
    err, lens, days = np.asarray(err, float), np.asarray(lens, float), np.asarray(days)
    return float(np.mean([100 * err[days == d].sum() / lens[days == d].sum() for d in dict.fromkeys(days)]))


def main(d, primary=None, control=None, baseline=None):
    """primary / control are decoder names in the run files. baseline is a run json whose start errors
    are the reference for the primary rule; by default the primary's own start.
    """
    global PRIMARY, CONTROL
    PRIMARY, CONTROL = primary or PRIMARY, control or CONTROL
    runs = {}  # (dec, reg, draw) -> {step: trace entry}
    for f in sorted(glob.glob(f"{d}/held_*_reg*_d*.json")):
        m = re.search(r"held_(.+)_reg([0-9.e-]+)_d(\d+)\.json$", f)
        o = json.load(open(f))
        assert not o["standin"] and o["args"]["method"] == "pseudo" and o["args"]["lm"] and o["args"]["param"] == "orth"
        runs[(m.group(1), float(m.group(2)), int(m.group(3)))] = {0: o["start"], **{t["step"]: t for t in o["trace"]}}
        days, lens = o["days"], o["start"]["ref_lens"]
    decs = sorted({k[0] for k in runs})
    regs = sorted({k[1] for k in runs})
    draws = sorted({k[2] for k in runs})
    assert set(decs) == {PRIMARY, CONTROL} and len(runs) == len(decs) * len(regs) * len(draws), "missing runs"
    steps = sorted(set.intersection(*[set(v) for v in runs.values()]))
    order = sorted(dict.fromkeys(days), key=lambda s: s.split(":")[1])
    folds = {"A": order[0::2], "B": order[1::2]}

    def score(cfg, fold_days):  # mean per-day PER over both decoders and all draws
        reg, step = cfg
        reg = regs[0] if step == 0 else reg  # step 0 is the same in every run
        return float(
            np.mean(
                [
                    runs[(dec, reg, dr)][step]["per_by_day"][s]  # grids without r = 0 have no such key
                    for dec in decs
                    for dr in draws
                    for s in fold_days
                ]
            )
        )

    cands = [(0.0, 0)] + [(r, s) for r in regs for s in steps if s > 0]
    chosen = {}
    for f, other in (("A", "B"), ("B", "A")):
        sc = {c: score(c, folds[other]) for c in cands}
        best = min(sc, key=lambda c: (round(sc[c] / 0.05), -c[0], c[1]))
        chosen[f] = {
            "reg": best[0],
            "steps": best[1],
            "tuning_days": folds[other],
            "tuning_per": sc[best],
            "tuning_no_calibration": sc[(0.0, 0)],
        }
        print(
            f"fold {f} ({len(folds[f])} days): chosen on fold {other}: reg {best[0]:g}, steps {best[1]} "
            f"(tuning PER {sc[best]:.2f} vs no calibration {sc[(0.0, 0)]:.2f})"
        )
    fold_of = {s: f for f, v in folds.items() for s in v}
    out = {"folds": folds, "chosen": chosen}
    E = {}
    for dec in decs:
        start = np.asarray(runs[(dec, regs[0], draws[0])][0]["errors"], float)
        per_draw = []
        for dr in draws:
            e = np.array(
                [
                    runs[(dec, chosen[fold_of[s]]["reg"] if chosen[fold_of[s]]["steps"] else regs[0], dr)][
                        chosen[fold_of[s]]["steps"]
                    ]["errors"][i]
                    for i, s in enumerate(days)
                ],
                float,
            )
            per_draw.append(e)
        mean = np.mean(per_draw, 0)
        E[dec] = (start, mean)
        pr = paired(start, mean, lens, days, N_FLIP)
        out[dec] = {
            "start": macro_per(start, lens, days),
            "per": macro_per(mean, lens, days),
            "per_draws": [macro_per(e, lens, days) for e in per_draw],
            "vs_start": pr,
        }
        print(
            f"{dec:18s}: no calibration {out[dec]['start']:.1f} -> {out[dec]['per']:.1f} (draws "
            f"{', '.join(f'{v:.1f}' for v in out[dec]['per_draws'])}): gain {pr['gain']:+.2f}, p {pr['p_value']:.4f}"
        )
    g = out[PRIMARY]
    test = g["vs_start"]
    if baseline:
        b = json.load(open(baseline))
        assert b["days"] == days, "baseline sentences differ"
        b0 = np.asarray(b["start"]["errors"], float)
        test = paired(b0, E[PRIMARY][1], lens, days, N_FLIP)
        g["vs_baseline"] = {**test, "baseline": baseline, "baseline_per": macro_per(b0, lens, days)}
        print(
            f"primary against the baseline {baseline} (start {g['vs_baseline']['baseline_per']:.1f}): "
            f"gain {test['gain']:+.2f}, p {test['p_value']:.4f}"
        )
    met = g["per"] <= 33.3 and test["p_value"] < 0.01
    g["primary_met"], g["strong"] = met, g["per"] <= 30.6
    print(
        f"primary: {PRIMARY} {g['per']:.1f} (rule <= 33.3, p < 0.01): {'met' if met else 'not met'}"
        f"{' (strong)' if g['strong'] else ''}"
    )
    (l0, l1), (s0, s1) = E[PRIMARY], E[CONTROL]
    at = paired(l0 - l1, s0 - s1, lens, days, N_FLIP)  # positive = LeJEPA gains more
    out["attribution"] = {**at, "met": met and at["gain"] >= 2 and at["p_value"] < 0.05}
    print(
        f"attribution (LeJEPA gain - scratch gain, rule >= 2, p < 0.05, only if the primary is met): "
        f"{at['gain']:+.2f}, p {at['p_value']:.4f} -> {'met' if out['attribution']['met'] else 'not met'}"
    )
    tab = {f"reg {r:g}": {s: score((r, s), order) for s in steps} for r in regs}
    out["all_days_table_for_reference"] = tab
    json.dump(out, open(f"{d}/stats.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
