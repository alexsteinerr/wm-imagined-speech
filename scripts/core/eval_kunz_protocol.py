#!/usr/bin/env python3
"""PER per configuration (mean +- sd over seeds) and a paired bootstrap against --reference.

  python scripts/core/eval_kunz_protocol.py --split val --run scratch=<dirs> --run lejepa=<dirs> --reference scratch
  python scripts/core/eval_kunz_protocol.py --split test --final ...

Test scoring needs --final and refuses runs already listed in logs/test_scored.json.
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import src.data.datasets as datasets_mod
from src.data.datasets import FinetuneDataset, collate_fn
from src.models.jepa.monitor import ctc_collapse, edit_distance, find_sil_id
from scripts.core.finetune_ctc import Labelled, build_samba_cfg, make_model, REGION_KEY

GUARD = "logs/test_scored.json"
PROTOCOL = None  # default: the protocol each run was trained with


def expand(spec):
    name, _, dirs = spec.partition("=")
    out = []
    for pat in dirs.split(","):
        hits = sorted(glob.glob(pat.strip()))
        if not hits:
            raise SystemExit(f"--run {name}: nothing matches {pat}")
        out += [h for h in hits if os.path.exists(os.path.join(h, "best_per.pt"))]
    return name, out


@torch.no_grad()
def decode_run(run_dir, split, tasks, device, sil_id):
    a = json.load(open(os.path.join(run_dir, "run_config.json")))["args"]
    key = REGION_KEY[a.get("region", "i6v")]
    cache_dir, splits_csv = a.get("cache_dir", "cache"), a.get("splits_csv", "cache/splits.csv")
    protocol = PROTOCOL or a.get("protocol", "kunz")
    ds = Labelled(
        FinetuneDataset(
            split, cache_dir=cache_dir, splits_csv=splits_csv, regions=(key,), protocol=protocol, tasks=tasks
        ),
        a.get("smooth_sigma", 0.0) or 0.0,
    )
    counts = datasets_mod.session_channel_counts(cache_dir, splits_csv, key)
    model = make_model(a, build_samba_cfg(), counts)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_per.pt"), map_location="cpu")["model"])
    model.to(device).eval()
    sweep = os.path.join(run_dir, "decode_sweep.json")
    bp_val = json.load(open(sweep))["chosen"] if os.path.exists(sweep) else 0.0
    out = {"greedy": [], "val_bp": []}
    for b in DataLoader(ds, 16, shuffle=False, collate_fn=collate_fn):
        x = b[datasets_mod.X_KEY[key]].transpose(1, 2).contiguous().to(device)
        logits, flen = model(x, b["lengths"].to(device), b["session_ids"].to(device))
        lp = F.log_softmax(logits.float(), -1).cpu()
        for i in range(lp.size(0)):
            ref = b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist()
            for name, bp in (("greedy", 0.0), ("val_bp", bp_val)):
                q = lp[i, : int(flen[i])].clone()
                q[:, 0] -= bp
                out[name].append(
                    dict(
                        text=b["text"][i],
                        task=b["task"][i],
                        pid=int(b["participant_ids"][i]),
                        hyp=ctc_collapse(q.argmax(-1).tolist(), 0),
                        ref=ref,
                    )
                )
    return out, bp_val


def per_table(trials, sil_id, names):
    def strip(s):
        return [t for t in s if t != sil_id]

    res = {}
    for variant, f in (("PER", lambda s: s), ("PER_noSIL", strip)):
        e = np.array([edit_distance(f(t["hyp"]), f(t["ref"])) for t in trials], float)
        n = np.array([len(f(t["ref"])) for t in trials], float)
        pids = np.array([t["pid"] for t in trials])
        per_p = {names.get(p, f"p{p}"): 100 * e[pids == p].sum() / n[pids == p].sum() for p in np.unique(pids)}
        res[variant] = {
            "macro": float(np.mean(list(per_p.values()))),
            "micro": float(100 * e.sum() / n.sum()),
            "by_participant": per_p,
        }
    return res


def sentence_errors(trials):
    return (
        np.array([edit_distance(t["hyp"], t["ref"]) for t in trials], float),
        np.array([len(t["ref"]) for t in trials], float),
        np.array([t["pid"] for t in trials]),
    )


def bootstrap_diff(e_a, e_b, n, pids, B=10000, seed=0):
    """Macro PER(a) - PER(b), sentences resampled within participant."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(pids == p) for p in np.unique(pids)]
    d = np.empty(B)
    for k in range(B):
        vals = []
        for g in groups:
            s = rng.choice(g, len(g), replace=True)
            vals.append(100 * (e_a[s].sum() - e_b[s].sum()) / n[s].sum())
        d[k] = np.mean(vals)
    point = np.mean([100 * (e_a[g].sum() - e_b[g].sum()) / n[g].sum() for g in groups])
    return float(point), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=dir[,dir...] (globs ok): seeds of one config")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--force", action="store_true", help="allow re-scoring a run already scored on test")
    ap.add_argument("--tasks", default="50word")
    ap.add_argument(
        "--protocol",
        choices=["kunz", "bit"],
        default=None,
        help="split to score (default: the one each run was trained with)",
    )
    ap.add_argument("--reference", default=None, help="comma list of configurations to bootstrap against")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    global PROTOCOL
    PROTOCOL = args.protocol
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    runs = dict(expand(s) for s in args.run)

    if args.split == "test":
        if not args.final:
            raise SystemExit("--split test needs --final: the test split is scored once, for final configurations")
        scored = json.load(open(GUARD)) if os.path.exists(GUARD) else {}
        again = [d for ds in runs.values() for d in ds if os.path.abspath(d) in scored]
        if again and not args.force:
            raise SystemExit(f"already scored on test: {again} (see {GUARD}); --force to override")

    names = {int(v): k for k, v in getattr(datasets_mod, "PARTICIPANTS", {}).items()}
    sil_id = find_sil_id(getattr(datasets_mod, "text_to_ids", None))
    report, per_sentence = {}, {}
    for cfg, dirs in runs.items():
        seeds = []
        for d in dirs:
            dec, bp = decode_run(d, args.split, tasks, args.device, sil_id)
            seeds.append(
                {
                    "dir": d,
                    "val_blank_penalty": bp,
                    **{v: per_table(dec[v], sil_id, names) for v in ("greedy", "val_bp")},
                }
            )
            e, n, pids = sentence_errors(dec["greedy"])
            per_sentence.setdefault(cfg, []).append((e, n, pids, [t["text"] for t in dec["greedy"]]))
        summ = {}
        for v in ("greedy", "val_bp"):
            for metric in ("PER", "PER_noSIL"):
                vals = [s[v][metric]["macro"] for s in seeds]
                summ[f"{v}/{metric}"] = {
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "seeds": vals,
                }
        report[cfg] = {"n_seeds": len(seeds), "summary": summ, "seeds": seeds}
        print(f"== {cfg} ({len(seeds)} seeds, {args.split}, tasks {'+'.join(tasks)})")
        for k, s in summ.items():
            print(f"   {k:20s} {s['mean']:.1f} +- {s['sd']:.1f}   seeds {[round(x, 1) for x in s['seeds']]}")

    for cfg, rows in per_sentence.items():  # saved so any pair can be bootstrapped later
        report[cfg]["sentences"] = {
            "n": rows[0][1].tolist(),
            "pid": rows[0][2].tolist(),
            "edits": [r[0].tolist() for r in rows],
        }
    refs = [r.strip() for r in (args.reference or "").split(",") if r.strip()]
    for k, rname in enumerate(refs):
        ref = per_sentence[rname]
        e_r = np.mean([r[0] for r in ref], 0)
        for cfg, rows in per_sentence.items():
            if cfg == rname:
                continue
            if rows[0][3] != ref[0][3]:
                raise SystemExit(f"{cfg} and {rname} were not scored on the same sentences")
            point, lo, hi = bootstrap_diff(
                np.mean([r[0] for r in rows], 0), e_r, rows[0][1], rows[0][2], args.bootstrap
            )
            entry = {"reference": rname, "delta_PER": point, "ci95": [lo, hi]}
            if k == 0:
                report[cfg]["vs_reference"] = entry
            report[cfg].setdefault("vs", {})[rname] = entry
            print(f"   {cfg} - {rname}: {point:+.1f} PER, 95% CI [{lo:+.1f}, {hi:+.1f}] (greedy, macro)")

    out = args.out or f"logs/eval_kunz_{args.split}_{datetime.now():%Y%m%d_%H%M%S}.json"
    json.dump(report, open(out, "w"), indent=1)
    print("wrote", out)
    if args.split == "test":
        scored = json.load(open(GUARD)) if os.path.exists(GUARD) else {}
        for cfg, dirs in runs.items():
            for d in dirs:
                scored[os.path.abspath(d)] = {"config": cfg, "when": f"{datetime.now():%Y-%m-%d %H:%M}", "report": out}
        json.dump(scored, open(GUARD, "w"), indent=1)


if __name__ == "__main__":
    main()
