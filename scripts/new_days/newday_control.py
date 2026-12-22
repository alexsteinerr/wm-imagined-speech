#!/usr/bin/env python3
"""Is zero-shot decoding of a new day above chance?

  python scripts/new_days/newday_control.py --run lejepa=checkpoints/ft_... [--run ...] --out logs/newday/control_val.json

Decodes the held-out days' validation sentences without adaptation, as newday_adapt.py --mode zero, and scores
the same outputs against the wrong sentence (references permuted within day and task).
Days from --unlabelled-sessions are neither scored nor used as a previous day.
--allow-next lets a day without an earlier labelled day use the next one.
--layers name=path adds the layers refitted by newday_s1.py. This needs a run with frozen input layers
(--session-input-lr-mult 0), which is checked.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.chdir(ROOT)
import src.data.datasets as D
from src.models.jepa.monitor import ctc_collapse, edit_distance
from scripts.core.finetune_ctc import (
    REGION_KEY,
    Labelled,
    _session_date,
    build_samba_cfg,
    load_pretrained,
    make_model,
    session_input_layers,
)


def derangement(n, rng):
    if n < 2:
        return np.arange(n)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


@torch.no_grad()
def decode(model, ds, idx, key):
    model.eval()
    hyps, refs = [], []
    for s in range(0, len(idx), 8):
        b = D.collate_fn([ds[i] for i in idx[s : s + 8]])
        x = b[D.X_KEY[key]].transpose(1, 2).contiguous()
        logits, flen = model(x, b["lengths"], b["session_ids"])
        best = logits.float().argmax(-1)
        for i in range(best.size(0)):
            hyps.append(ctc_collapse(best[i, : int(flen[i])].tolist(), 0))
            refs.append(b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist())
    return hyps, refs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="name=stage-2 run directory (held-out days excluded)")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument(
        "--allow-next",
        action="store_true",
        help="use the next labelled day if a held-out day has no earlier one (default: skip the day)",
    )
    ap.add_argument(
        "--layers",
        action="append",
        default=[],
        help="name=path: also decode through the layers newday_s1.py refitted without labels (arm 'adapt')",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    layer_files = dict(x.split("=", 1) for x in args.layers)
    torch.manual_seed(0)
    out = {"split": "val (held-out days)", "control": "references permuted within day and task", "runs": {}}
    cache = {}
    for spec in args.run:
        name, _, base = spec.partition("=")
        a = json.load(open(os.path.join(base, "run_config.json")))["args"]
        held = [
            s.strip()
            for s in ((a.get("exclude_sessions") or "") + "," + (a.get("exclude_is_sessions") or "")).split(",")
            if s.strip()
        ]  # days left out completely, or only their imagined speech
        unlab = {
            s.strip() for s in (a.get("unlabelled_sessions") or "").split(",") if s.strip()
        }  # never scored, never a previous day
        key = REGION_KEY[a["region"]]
        fkw = dict(
            cache_dir=a["cache_dir"],
            splits_csv=a["splits_csv"],
            regions=(key,),
            protocol=a["protocol"],
            tasks=tuple(t for t in a["tasks"].split(",") if t),
        )
        sm = a.get("smooth_sigma") or 0.0
        ck = (json.dumps(fkw, sort_keys=True), sm)
        if ck not in cache:
            tr = D.FinetuneDataset("train", **fkw)
            va = Labelled(D.FinetuneDataset("val", **fkw), sm)
            cache[ck] = (tr.meta.groupby("session").participant.first().to_dict(), va)
        part, val = cache[ck]
        idx = [i for i in range(len(val)) if val.ds.meta.session.iloc[i] in held]
        days = [str(val.ds.meta.session.iloc[i]) for i in idx]
        tasks = [str(val.ds.task[i]) if hasattr(val.ds, "task") else "all" for i in idx]
        smap = json.load(open(Path(a["splits_csv"]).parent / "session_map.json"))
        counts = D.session_channel_counts(a["cache_dir"], a["splits_csv"], key)
        out["runs"][name] = {"base": base}
        for init in ("prev", "stage") + (("adapt",) if name in layer_files else ()):
            model = make_model(a, build_samba_cfg(), counts)
            model.load_state_dict(torch.load(os.path.join(base, "best_per.pt"), map_location="cpu")["model"])
            use = list(held)  # days with an earlier imagined-sentence day
            if init == "prev":
                _, s_mod = session_input_layers(model.encoder, len(smap))
                layer = (
                    (lambda sid: s_mod[sid])
                    if isinstance(s_mod, torch.nn.ModuleList)
                    else (lambda sid: s_mod[str(sid)])
                )
                use, nbs = [], {}
                for s in held:
                    cands = [
                        t
                        for t in smap
                        if t not in held
                        and t not in unlab
                        and t.split(":")[0] == s.split(":")[0]
                        and part.get(t) == part.get(s)
                        and _session_date(t)
                        and _session_date(s)
                        and counts[smap[t]] == counts[smap[s]]
                    ]
                    earlier = [t for t in cands if _session_date(t) < _session_date(s)]
                    later = [t for t in cands if _session_date(t) > _session_date(s)] if args.allow_next else []
                    nb = (
                        max(earlier, key=_session_date)
                        if earlier
                        else (min(later, key=_session_date) if later else None)
                    )
                    if nb:
                        layer(smap[s]).load_state_dict(layer(smap[nb]).state_dict())
                        use.append(s)
                        nbs[s] = nb
                    else:
                        print(f"{name:14s} prev  {s}: no earlier imagined-sentence day of this participant, skipped")
                if not use:
                    continue
                out["runs"][name]["prev_neighbour"] = nbs
            if init == "adapt":  # label-free refit, in the stage-1 frame
                if float(a.get("session_input_lr_mult", 1.0)) != 0:
                    raise SystemExit(f"{name}: --layers needs a run fine-tuned with --session-input-lr-mult 0")
                sv = torch.load(layer_files[name], map_location="cpu")
                nbs = out["runs"][name].get("prev_neighbour", {})
                if sv["previous_days"] != nbs:
                    raise SystemExit(f"{name}: the refit started from other neighbours: {sv['previous_days']} vs {nbs}")
                _, s_mod = session_input_layers(model.encoder, len(smap))
                layer = (
                    (lambda sid: s_mod[sid])
                    if isinstance(s_mod, torch.nn.ModuleList)
                    else (lambda sid: s_mod[str(sid)])
                )
                ref = make_model(a, build_samba_cfg(), counts)
                load_pretrained(ref, sv["checkpoint"], build_samba_cfg(), counts, False)
                _, r_mod = session_input_layers(ref.encoder, len(smap))
                rlayer = (
                    (lambda sid: r_mod[sid])
                    if isinstance(r_mod, torch.nn.ModuleList)
                    else (lambda sid: r_mod[str(sid)])
                )
                diff = max(
                    float((v - rlayer(smap[t]).state_dict()[k]).abs().max())
                    for t in set(nbs.values()) | set(held)
                    for k, v in layer(smap[t]).state_dict().items()
                )
                out["runs"][name]["layers_frozen_max_abs_diff"] = diff
                print(
                    f"{name:14s} adapt: neighbours' and held-out days' layers vs stage 1, max |diff| {diff:.2e}"
                    f"{'' if diff == 0 else '  (NOT frozen: the adapt arm is not in the decoder frame)'}",
                    flush=True,
                )
                for s in held:
                    layer(smap[s]).load_state_dict(sv["layers"][s])
                use = [s for s in held if s in nbs]
                out["runs"][name]["adapt_layers"] = layer_files[name]
            sel = [k for k, d in enumerate(days) if d in use]
            d_use, t_use = [days[k] for k in sel], [tasks[k] for k in sel]
            hyps, refs = decode(model, val, [idx[k] for k in sel], key)
            n = len(hyps)
            D_ = np.array([[edit_distance(hyps[i], refs[j]) for j in range(n)] for i in range(n)])
            lens = np.array([len(r) for r in refs])

            def per_day(j, d):
                return (
                    100.0
                    * sum(D_[i, j[i]] for i in range(n) if d_use[i] == d)
                    / sum(lens[j[i]] for i in range(n) if d_use[i] == d)
                )

            def per_mean(j):
                return float(np.mean([per_day(j, d) for d in use]))

            true = per_mean(np.arange(n))
            groups = {}
            for i, g in enumerate(zip(d_use, t_use)):
                groups.setdefault(g, []).append(i)
            rng = np.random.default_rng(0)
            null, null_d = [], {d: [] for d in use}
            for _ in range(args.n_perm):
                j = np.arange(n)
                for g in groups.values():
                    g = np.array(g)
                    j[g] = g[derangement(len(g), rng)]
                null.append(per_mean(j))
                for d in use:
                    null_d[d].append(per_day(j, d))
            null = np.array(null)
            by_day = {}
            for d in use:
                pd_, nd_ = per_day(np.arange(n), d), np.array(null_d[d])
                by_day[d] = {
                    "per": pd_,
                    "wrong_sentence_per": float(nd_.mean()),
                    "p_value": float((1 + np.sum(nd_ <= pd_)) / (1 + len(nd_))),
                    "n": sum(1 for x in d_use if x == d),
                }
            r = {
                "days": use,
                "per": true,
                "wrong_sentence_per": float(null.mean()),
                "wrong_2.5_97.5": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
                "p_value": float((1 + np.sum(null <= true)) / (1 + len(null))),
                "len_ratio": float(sum(map(len, hyps)) / max(1, lens.sum())),
                "n": n,
                "by_day": by_day,
            }
            out["runs"][name][init] = r
            print(
                f"{name:14s} {init:5s} PER {true:5.1f} | wrong sentence {r['wrong_sentence_per']:5.1f} "
                f"[{r['wrong_2.5_97.5'][0]:.1f}, {r['wrong_2.5_97.5'][1]:.1f}] | gap {r['wrong_sentence_per'] - true:+5.1f}"
                f" | p {r['p_value']:.4f} | len {r['len_ratio']:.2f} | n {n}",
                flush=True,
            )
            for d, v in by_day.items():
                print(
                    f"{'':14s} {init:5s}   {d:22s} PER {v['per']:5.1f} | wrong {v['wrong_sentence_per']:5.1f} | "
                    f"gap {v['wrong_sentence_per'] - v['per']:+5.1f} | p {v['p_value']:.4f} | n {v['n']}",
                    flush=True,
                )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print("->", args.out)


if __name__ == "__main__":
    main()
