#!/usr/bin/env python
"""Decode imagined sentences with a stage-1 model's attempted-speech phoneme head, before any fine-tuning.

  python scripts/core/zero_label.py --run supervised=<run>/last.pt --run lejepa_ctc=<run>/last.pt --out logs/zero_label/val_ms0.json

Greedy CTC on the Kunz validation sentences of the known days; stage 1 saw neither these texts nor any
imagined-speech label. The control scores the same outputs against the wrong sentence (references permuted
within participant and task) and gives a one-sided p-value.
--protocol card scores the Card held-out days instead, --split test --final the test sentences.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.chdir(ROOT)
import scripts.core.finetune_ctc as ft
from src.data.datasets import FinetuneDataset, collate_fn
from src.models.jepa.monitor import ctc_collapse, edit_distance

HELD = "kunz:t15.2025.01.05,kunz:t16.2024.12.18"


@torch.no_grad()
def decode(model, loader, key, device):
    hyps, refs, pids, tasks = [], [], [], []
    for b in loader:
        x, lengths, sid, Y, yl = ft.batch_tensors(b, key, device)
        logits, flen = model(x, lengths, sid)
        best = logits.float().argmax(-1).cpu()
        for i in range(best.size(0)):
            hyps.append(ctc_collapse(best[i, : int(flen[i])].tolist(), 0))
            refs.append(Y[i, : int(yl[i])].tolist())
            pids.append(int(b["participant_ids"][i]))
            tasks.append(b["task"][i] if "task" in b else "all")
    return hyps, refs, pids, tasks


def macro_per(err, lens, pids, sel=None):
    """PER per participant, then the mean over participants."""
    sel = range(len(pids)) if sel is None else sel
    e, n = {}, {}
    for i in sel:
        e[pids[i]] = e.get(pids[i], 0) + err[i]
        n[pids[i]] = n.get(pids[i], 0) + lens[i]
    per = {p: 100.0 * e[p] / max(n[p], 1) for p in sorted(e)}
    return float(np.mean(list(per.values()))), per


def derangement(n, rng):
    if n < 2:
        return np.arange(n)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="name=stage-1 checkpoint with a ctc_head")
    ap.add_argument("--region", default="i6v")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--splits-csv", default="cache/splits.csv")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for --split test (once; refuses an existing --out)")
    ap.add_argument("--tasks", default="50word,125k", help="test: 50word, as scripts/core/eval_kunz_protocol.py")
    ap.add_argument("--exclude-sessions", default=HELD, help="left out of the evaluation (the new-day sessions)")
    ap.add_argument(
        "--protocol",
        choices=["kunz", "card"],
        default="kunz",
        help="split of the evaluated sentences (card: Card et al. T15, label-scarce test)",
    )
    ap.add_argument(
        "--only-sessions", default="", help="comma list of sessions to score; empty = all except --exclude-sessions"
    )
    ap.add_argument("--model-smooth", type=float, default=0.0, help="input smoothing sigma (stage 1: none)")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument(
        "--group",
        choices=["participant", "session"],
        default="participant",
        help="permute references within participant (default) or within session (adds a null per session)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.split == "test" and (not args.final or os.path.exists(args.out)):
        raise SystemExit("--split test needs --final and a new --out (test is scored once)")

    device = torch.device(args.device)
    key = ft.REGION_KEY[args.region]
    fkw = dict(
        cache_dir=args.cache_dir,
        splits_csv=args.splits_csv,
        regions=(key,),
        protocol=args.protocol,
        tasks=tuple(t.strip() for t in args.tasks.split(",") if t.strip()),
    )
    val_full = FinetuneDataset(args.split, **fkw)
    excluded = {s.strip() for s in args.exclude_sessions.split(",") if s.strip()}
    only = {s.strip() for s in args.only_sessions.split(",") if s.strip()}
    keep = [
        i
        for i in range(len(val_full))
        if val_full.meta.session.iloc[i] not in excluded and (not only or val_full.meta.session.iloc[i] in only)
    ]
    if only and set(val_full.meta.session.iloc[keep]) != only - excluded:
        raise SystemExit(
            f"--only-sessions without {args.split} sentences: "
            f"{sorted(only - excluded - set(val_full.meta.session.iloc[keep]))}"
        )
    sessions = [str(val_full.meta.session.iloc[i]) for i in keep]
    loader = DataLoader(ft.Labelled(val_full, 0.0, keep), 32, shuffle=False, collate_fn=collate_fn)
    channel_counts = ft.datasets_mod.session_channel_counts(args.cache_dir, args.splits_csv, key)
    names = {int(v): k for k, v in getattr(ft.datasets_mod, "PARTICIPANTS", {}).items()}
    cfg = ft.build_samba_cfg()
    print(f"{args.split} sentences: {len(keep)} (excluded sessions: {sorted(excluded)})", flush=True)

    out = {
        "split": args.split,
        "protocol": args.protocol,
        "tasks": args.tasks,
        "n_sentences": len(keep),
        "only_sessions": sorted(only),
        "excluded_sessions": sorted(excluded),
        "model_smooth": args.model_smooth,
        "decoding": "greedy CTC, no blank penalty",
        "n_perm": args.n_perm,
        "control": "references permuted within participant and task (no fixed points)",
        "runs": {},
    }
    for spec in args.run:
        name, _, path = spec.partition("=")
        if args.protocol == "card" or only:  # stage 1 must not have used the scored days' labels or the Card eval texts
            s1 = json.load(open(os.path.join(os.path.dirname(path), "run_config.json")))["args"]
            held_s1 = {x.strip() for x in (s1.get("ctc_exclude_sessions") or "").split(",") if x.strip()}
            if not set(sessions) <= held_s1 or (
                args.protocol == "card"
                and not str(s1.get("exclude_texts_file") or "").endswith("card_t15_evaltexts.txt")
            ):
                raise SystemExit(
                    f"{path}: stage 1 must exclude every scored day's labels (and, for card, the Card " "eval texts)"
                )
        torch.manual_seed(args.seed)
        model = ft.make_model({"model_smooth": args.model_smooth, "n_classes": 41}, cfg, channel_counts)
        ft.load_pretrained(model, path, cfg, channel_counts, True)
        model.to(device).eval()
        hyps, refs, pids, tasks = decode(model, loader, key, device)
        lens = [len(r) for r in refs]
        err = [edit_distance(h, r) for h, r in zip(hyps, refs)]
        per, per_p = macro_per(err, lens, pids)

        by_task = {
            t: macro_per(err, lens, pids, [i for i, x in enumerate(tasks) if x == t])[0] for t in sorted(set(tasks))
        }
        by_sess = {}
        for s in sorted(set(sessions)):
            sel = [i for i, x in enumerate(sessions) if x == s]
            by_sess[s] = {"n": len(sel), "per": 100.0 * sum(err[i] for i in sel) / max(1, sum(lens[i] for i in sel))}

        # wrong-sentence control: one distance matrix, then permutations are lookups
        n = len(hyps)
        D = np.array([[edit_distance(hyps[i], refs[j]) for j in range(n)] for i in range(n)])
        groups = {}
        unit = sessions if args.group == "session" else pids
        for i, (p, t) in enumerate(zip(unit, tasks)):
            groups.setdefault((p, t), []).append(i)
        rng = np.random.default_rng(args.seed)
        null, null_s = [], {s: [] for s in by_sess}
        for _ in range(args.n_perm):
            j = np.arange(n)
            for idx in groups.values():
                idx = np.array(idx)
                j[idx] = idx[derangement(len(idx), rng)]
            null.append(macro_per([D[i, j[i]] for i in range(n)], [lens[j[i]] for i in range(n)], pids)[0])
            if args.group == "session":  # permute within sessions
                for s in by_sess:
                    sel = [i for i in range(n) if sessions[i] == s]
                    null_s[s].append(100.0 * sum(D[i, j[i]] for i in sel) / max(1, sum(lens[j[i]] for i in sel)))
        null = np.array(null)
        if args.group == "session":
            for s, v in by_sess.items():
                v["wrong_sentence_per"] = float(np.mean(null_s[s]))
                v["p_value"] = float((1 + np.sum(np.array(null_s[s]) <= v["per"])) / (1 + len(null_s[s])))
        res = {
            "checkpoint": path,
            "per": per,
            "per_by_participant": {names.get(p, f"p{p}"): v for p, v in per_p.items()},
            "per_by_task": by_task,
            "per_by_session": by_sess,
            "len_ratio": sum(map(len, hyps)) / max(1, sum(lens)),
            "mismatched_per_mean": float(null.mean()),
            "mismatched_per_2.5_97.5": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
            "p_value": float((1 + np.sum(null <= per)) / (1 + len(null))),
        }
        if args.group == "session":  # mean over days, as in newday_control.py
            res["per_mean_over_sessions"] = float(np.mean([v["per"] for v in by_sess.values()]))
            res["wrong_sentence_per_mean_over_sessions"] = float(
                np.mean([v["wrong_sentence_per"] for v in by_sess.values()])
            )
        out["runs"][name] = res
        print(
            f"{name:12s} PER {per:5.1f} ({', '.join(f'{names.get(p, p)} {v:.1f}' for p, v in per_p.items())}) | "
            f"by task {', '.join(f'{t} {v:.1f}' for t, v in by_task.items())} | len {res['len_ratio']:.2f} | "
            f"mismatched {null.mean():.1f} [{res['mismatched_per_2.5_97.5'][0]:.1f}, "
            f"{res['mismatched_per_2.5_97.5'][1]:.1f}] | p {res['p_value']:.4f}",
            flush=True,
        )
        for s, v in by_sess.items():
            extra = (
                (
                    f" | wrong sentence {v['wrong_sentence_per']:5.1f} | gap {v['wrong_sentence_per'] - v['per']:+5.1f}"
                    f" | p {v['p_value']:.4f}"
                )
                if "p_value" in v
                else ""
            )
            print(f"    {s:24s} n={v['n']:3d}  PER {v['per']:5.1f}{extra}", flush=True)
        if "per_mean_over_sessions" in res:
            print(
                f"    mean over days: PER {res['per_mean_over_sessions']:5.1f} | wrong sentence "
                f"{res['wrong_sentence_per_mean_over_sessions']:5.1f}",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
