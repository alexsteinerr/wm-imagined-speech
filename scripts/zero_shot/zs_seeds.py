"""Layer-swap models over five fine-tuning seeds. The analysis was fixed before any run.

Reads scores only and writes logs/zs_seeds/summary.json. Two two-sided tests: a paired sign-flip on
seed-averaged sentence errors, and an exact permutation of the run PERs. "Reliable" needs p < 0.05 in both.
"""

import argparse
import itertools
import json
import os

import numpy as np

A, T = "logs/zs_seeds", "logs/zs_test"
MODELS = {"scratch": "card_swap", "lejepa_ctc": "card_anchored_swap"}
SEEDS = (42, 1, 2, 3, 4)
ENS = {"scratch": f"{T}/test_ens_scratch_ensrot.json", "lejepa_ctc": f"{T}/test_ens_lejepa_ensrot.json"}


def path(split, tag, seed):
    if split == "val":
        return f"{A}/val_{tag}_s{seed}_zero.json"
    return f"{T}/test_{tag}_sup_layer.json" if seed == 42 else f"{A}/test_{tag}_s{seed}_sup_layer.json"


def day_per(err, lens, days):
    return float(np.mean([100 * err[days == d].sum() / lens[days == d].sum() for d in dict.fromkeys(days)]))


def flip_p(e_a, e_b, lens, days, n=10000, seed=0):
    """Two-sided paired sign-flip p for PER(a) - PER(b)."""
    d, rng = e_a - e_b, np.random.default_rng(seed)
    obs = day_per(d, lens, days)
    null = np.array([day_per(d * rng.choice([-1.0, 1.0], size=d.size), lens, days) for _ in range(n)])
    return obs, float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (1 + n))


def perm_p(a, b):
    """Exact two-sided permutation p of the difference of means."""
    x, k = np.array(list(a) + list(b)), len(a)
    obs = abs(np.mean(a) - np.mean(b))
    hits = [
        abs(x[list(c)].mean() - np.delete(x, list(c)).mean()) >= obs - 1e-12
        for c in itertools.combinations(range(len(x)), k)
    ]
    return float(np.mean(hits))


def compare(runs, seeds, lens, days):
    e = {m: np.mean([runs[m][s]["errors"] for s in seeds], axis=0) for m in MODELS}
    g, p_sent = flip_p(e["scratch"], e["lejepa_ctc"], lens, days)
    per = {m: [runs[m][s]["per"] for s in seeds] for m in MODELS}
    p_seed = perm_p(per["scratch"], per["lejepa_ctc"])
    return {
        "gain": g,
        "p_sentences": p_sent,
        "p_seeds": p_seed,
        "reliable": p_sent < 0.05 and p_seed < 0.05,
        "seeds": list(seeds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{A}/summary.json")
    args = ap.parse_args()
    out = {}
    for split in ("val", "test"):
        seeds = [s for s in SEEDS if all(os.path.exists(path(split, t, s)) for t in MODELS.values())]
        if not seeds:
            continue
        files = {m: {s: json.load(open(path(split, t, s))) for s in seeds} for m, t in MODELS.items()}
        runs = {m: {s: f["start"] for s, f in fs.items()} for m, fs in files.items()}
        ref = files["scratch"][seeds[0]]
        lens, days = np.array(ref["start"]["ref_lens"], float), np.array(ref["days"])
        for fs in files.values():
            for f in fs.values():  # every run must hold the same sentences in the same order
                assert f["days"] == ref["days"] and f["start"]["ref_lens"] == ref["start"]["ref_lens"]
        for m in MODELS:
            for r in runs[m].values():
                r["errors"] = np.array(r["errors"], float)
                assert abs(day_per(r["errors"], lens, days) - r["per"]) < 0.01
        res = {"n_sentences": len(days), "complete": len(seeds) == len(SEEDS), "models": {}}
        for m in MODELS:
            per = [runs[m][s]["per"] for s in seeds]
            row = {
                "per": dict(zip(map(str, seeds), per)),
                "mean": float(np.mean(per)),
                "sd": float(np.std(per, ddof=1)) if len(per) > 1 else None,
            }
            if split == "test":
                bound = [files[m][s]["final"]["per"] for s in seeds]
                row.update(
                    bound=dict(zip(map(str, seeds), bound)),
                    bound_mean=float(np.mean(bound)),
                    bound_sd=float(np.std(bound, ddof=1)) if len(bound) > 1 else None,
                )
                ens = json.load(open(ENS[m]))
                assert ens["days"] == ref["days"] and ens["final"]["ref_lens"] == ref["start"]["ref_lens"]
                g, p = flip_p(
                    np.mean([runs[m][s]["errors"] for s in seeds], axis=0),
                    np.array(ens["final"]["errors"], float),
                    lens,
                    days,
                )
                row["ensemble"] = {
                    "per": ens["final"]["per"],
                    "gain": g,
                    "p_sentences": p,
                    "below_every_seed": ens["final"]["per"] < min(per),
                    "beyond_spread": ens["final"]["per"] < min(per) and g > 0 and p < 0.05,
                }
            res["models"][m] = row
        res["lejepa_gain"] = compare(runs, seeds, lens, days)
        new = [s for s in seeds if s != 42]
        if new:
            res["lejepa_gain_new_seeds"] = compare(runs, new, lens, days)
        g, ok = res["lejepa_gain"]["gain"], res["lejepa_gain"]["reliable"]
        res["z1"] = ("adds" if g >= 2 else "small" if g > 0 else "worse") if ok else "none"
        out[split] = res
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
