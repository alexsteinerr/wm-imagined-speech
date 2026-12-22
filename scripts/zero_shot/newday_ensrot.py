#!/usr/bin/env python
"""Pseudo-label rotation with an ensemble of decoders (pre-registered).

  python scripts/zero_shot/newday_ensrot.py --bases a=dir,b=dir,c=dir --reg 0.3 --out logs/ensrot/held_ens_lejepa_reg0.3_d0.json

Each member reads a new day through its previous day's layer and its own channel rotation. Members propose
hypotheses and the one with the highest summed CTC log-likelihood wins. In every round the most confident half of
the unlabelled trials is decoded this way, corrected by the word LM, and used as CTC targets to fit the rotations,
with a pull reg * mean_k ||M_k - I||^2.

Averaging log-probabilities frame by frame was dropped before any main result, because the members spike on
different frames (42.4 PER, length ratio 0.72).
The output has the format of newday_align.py, so pseudorot_stats.py can read it.
"""

import argparse
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
    make_model,
    session_input_layers,
)
from scripts.zero_shot.newday_align import DayMaps, batch, derangement, features, fmt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bases", required=True, help="name=stage-2 run dir, comma list (the ensemble)")
    ap.add_argument("--reg", type=float, default=0.3)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lm-workers", type=int, default=6)
    ap.add_argument("--lm-alphas", default="0.25,0.5,1,1.5,2,3,4")
    ap.add_argument("--lm-betas", default="-2,-1,0,1,2,3")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.split == "test" and (not args.final or os.path.exists(args.out)):
        raise SystemExit("--split test needs --final and a new --out (test is scored once)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    import multiprocessing as mp
    import scripts.zero_shot.lm125k as LM

    lam = json.load(open(os.path.join(LM.LM_DIR, "lm_info.json")))["lambda"]
    pool = mp.get_context("fork").Pool(args.lm_workers, initializer=LM._init, initargs=(lam,))  # before CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bases = [tuple(v.split("=", 1)) for v in args.bases.split(",") if v.strip()]
    cfgs = {n: json.load(open(os.path.join(d, "run_config.json")))["args"] for n, d in bases}
    a = cfgs[bases[0][0]]
    held = [s.strip() for s in (a.get("exclude_sessions") or "").split(",") if s.strip()]
    for n, c in cfgs.items():
        same = {k: c.get(k) for k in ("exclude_sessions", "region", "protocol", "tasks", "splits_csv", "smooth_sigma")}
        if same != {k: a.get(k) for k in same} or (c.get("unlabelled_sessions") or ""):
            raise SystemExit(f"{n}: held-out days or data differ from {bases[0][0]}")
    key = REGION_KEY[a["region"]]
    fkw = dict(
        cache_dir=a["cache_dir"],
        splits_csv=a["splits_csv"],
        regions=(key,),
        protocol=a["protocol"],
        tasks=tuple(t for t in a["tasks"].split(",") if t),
    )
    sm = a.get("smooth_sigma") or 0.0
    train = Labelled(D.FinetuneDataset("train", **fkw), sm)
    ev = Labelled(D.FinetuneDataset(args.split, **fkw), sm)
    tune_ds = ev if args.split == "val" else Labelled(D.FinetuneDataset("val", **fkw), sm)
    smap = json.load(open(Path(a["splits_csv"]).parent / "session_map.json"))
    counts = D.session_channel_counts(a["cache_dir"], a["splits_csv"], key)
    part = train.ds.meta.groupby("session").participant.first().to_dict()

    def earlier(s, excl):
        c = [
            t
            for t in smap
            if t not in excl
            and t != s
            and t.split(":")[0] == s.split(":")[0]
            and part.get(t) == part.get(s)
            and _session_date(t)
            and _session_date(s)
            and counts[smap[t]] == counts[smap[s]]
            and _session_date(t) < _session_date(s)
        ]
        return max(c, key=_session_date) if c else None

    prev = {s: earlier(s, set(held)) for s in held}
    if any(v is None for v in prev.values()):
        raise SystemExit("a held-out day has no earlier labelled day")
    stand = {p: earlier(p, set(held)) for p in set(prev.values())}
    stand = {p: q for p, q in stand.items() if q}
    tr = {s: [i for i in range(len(train)) if train.ds.meta.session.iloc[i] == s] for s in held}
    ev_idx = [i for i in range(len(ev)) if ev.ds.meta.session.iloc[i] in held]
    days = [str(ev.ds.meta.session.iloc[i]) for i in ev_idx]
    tasks = [str(ev.ds.task[i]) for i in ev_idx]
    print(
        f"ensemble {[n for n, _ in bases]}; held-out days {held}; previous days {prev}; {args.split} sentences "
        f"{len(ev_idx)}",
        flush=True,
    )

    models, maps = [], []
    for n, d in bases:
        m = make_model(cfgs[n], build_samba_cfg(), counts)
        m.load_state_dict(torch.load(os.path.join(d, "best_per.pt"), map_location="cpu")["model"])
        _, s_mod = session_input_layers(m.encoder, len(smap))
        lay = (
            (lambda sid, s_mod=s_mod: s_mod[sid])
            if isinstance(s_mod, torch.nn.ModuleList)
            else (lambda sid, s_mod=s_mod: s_mod[str(sid)])
        )
        orig = {t: {k: v.clone() for k, v in lay(smap[t]).state_dict().items()} for t in set(prev.values())}
        for s in held:
            lay(smap[s]).load_state_dict(orig[prev[s]])
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
        maps.append(DayMaps([smap[s] for s in held], counts[smap[held[0]]], orth=True).to(device))
    C = counts[smap[held[0]]]

    def member_lps(x, lengths, sid, rotate=True, sid_run=None):
        """Each member's log-softmax output [B, N, V], and the frame lengths."""
        lps, flen = [], None
        for m, mp_ in zip(models, maps):
            xm = mp_(x, sid.tolist()) if rotate else x
            h, flen = features(m, xm.transpose(1, 2).contiguous(), lengths, sid if sid_run is None else sid_run)
            lps.append(F.log_softmax(m.head(h).float(), -1))
        return lps, flen

    def choose(lp_rows, cands):
        """The candidate with the highest summed CTC log-likelihood; an empty one only if all are empty.
        lp_rows holds each member's [n, V] log-probs of one trial.
        """
        cands = list(dict.fromkeys(tuple(c) for c in cands if c))
        if not cands:
            return []
        if len(cands) == 1:
            return list(cands[0])
        n = lp_rows[0].size(0)
        best, best_s = None, -float("inf")
        for c in cands:
            if len(c) > n:
                continue
            tgt = torch.tensor([c], dtype=torch.long)
            sc = 0.0
            for lp in lp_rows:
                sc -= float(
                    F.ctc_loss(
                        lp[:, None, :].float().cpu(),
                        tgt,
                        torch.tensor([n]),
                        torch.tensor([len(c)]),
                        blank=0,
                        reduction="sum",
                        zero_infinity=True,
                    )
                )
            if sc > best_s:
                best, best_s = c, sc
        return list(best if best is not None else cands[0])

    def evaluate():
        hyps, refs = [], []
        with torch.no_grad():
            for s in range(0, len(ev_idx), 8):
                x, lengths, sid, b = batch(ev, ev_idx[s : s + 8], key, device)
                lps, flen = member_lps(x, lengths, sid)
                for i in range(x.size(0)):
                    n_f = int(flen[i])
                    rows_i = [lp[i, :n_f] for lp in lps]
                    cands = [ctc_collapse(r.argmax(-1).tolist(), 0) for r in rows_i]
                    hyps.append(choose(rows_i, cands))
                    refs.append(b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist())
        n = len(hyps)
        Dm = np.array([[edit_distance(hyps[i], refs[j]) for j in range(n)] for i in range(n)])
        lens = np.array([len(r) for r in refs])

        def per_days(j):
            return {
                d: 100.0
                * sum(Dm[i, j[i]] for i in range(n) if days[i] == d)
                / sum(lens[j[i]] for i in range(n) if days[i] == d)
                for d in held
            }

        pd_ = per_days(np.arange(n))
        groups = {}
        for i, g in enumerate(zip(days, tasks)):
            groups.setdefault(g, []).append(i)
        rng = np.random.default_rng(0)
        null = []
        for _ in range(args.n_perm):
            j = np.arange(n)
            for g in groups.values():
                g = np.array(g)
                j[g] = g[derangement(len(g), rng)]
            null.append(per_days(j))
        out = {
            "per": float(np.mean(list(pd_.values()))),
            "per_by_day": pd_,
            "len_ratio": float(sum(map(len, hyps)) / max(1, lens.sum())),
            "n": n,
            "errors": Dm.diagonal().astype(float).tolist(),
            "ref_lens": lens.astype(float).tolist(),
        }
        nm = np.array([np.mean(list(v.values())) for v in null])
        out["wrong_sentence_per"] = float(nm.mean())
        out["gap"] = out["wrong_sentence_per"] - out["per"]
        out["p_value"] = float((1 + np.sum(nm <= out["per"])) / (1 + len(nm)))
        out["gap_by_day"] = {d: float(np.mean([v[d] for v in null]) - pd_[d]) for d in held}
        return out

    def per_of(hyps, refs):
        return 100.0 * sum(edit_distance(h, r) for h, r in zip(hyps, refs)) / max(1, sum(map(len, refs)))

    res = {
        "args": {**vars(args), "method": "pseudo", "lm": True, "param": "orth", "k": 0, "ensemble": True},
        "bases": dict(bases),
        "prev": prev,
        "trace": [],
        "standin": False,
        "days": days,
    }
    r0 = evaluate()
    res["start"] = r0
    print(f"start (ensemble, identity) | {fmt(r0)}", flush=True)

    # LM weight and bonus on the previous days, each read through its earlier day's layer
    t0 = time.time()
    rows = []
    with torch.no_grad():
        for p, q in stand.items():
            idx = [i for i in range(len(tune_ds)) if tune_ds.ds.meta.session.iloc[i] == p]
            for st in range(0, len(idx), 8):
                x, lengths, sid, b = batch(tune_ds, idx[st : st + 8], key, device)
                lps, flen = member_lps(x, lengths, sid, rotate=False, sid_run=torch.full_like(sid, smap[q]))
                for i in range(x.size(0)):
                    n_f = int(flen[i])
                    rows.append(
                        ([lp[i, :n_f].cpu() for lp in lps], b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist())
                    )
    refs = [r for _, r in rows]
    g_per = per_of([choose(lr, [ctc_collapse(l.argmax(-1).tolist(), 0) for l in lr]) for lr, _ in rows], refs)
    grid = {}
    K = len(models)
    for al, be in itertools.product(
        [float(v) for v in args.lm_alphas.split(",")], [float(v) for v in args.lm_betas.split(",")]
    ):
        outs = pool.map(LM._spell, [(l.numpy(), al, be) for lr, _ in rows for l in lr], chunksize=4)
        outs = [LM.spell_ids(o) for o in outs]
        grid[f"{al}/{be}"] = per_of([choose(lr, outs[K * j : K * j + K]) for j, (lr, _) in enumerate(rows)], refs)
    best_ab = min(grid, key=grid.get)
    lm_al, lm_be = map(float, best_ab.split("/"))
    res["lm"] = {
        "alpha": lm_al,
        "beta": lm_be,
        "stand_in_days": stand,
        "stand_in_sentences": len(rows),
        "stand_in_per_greedy": g_per,
        "stand_in_per_lm": grid[best_ab],
        "seconds": time.time() - t0,
    }
    print(
        f"LM on {len(rows)} stand-in sentences: PER greedy {g_per:.1f} -> LM {grid[best_ab]:.1f} "
        f"(alpha {lm_al}, beta {lm_be})",
        flush=True,
    )

    params = [p for mp_ in maps for p in mp_.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=args.lr)
    rng = random.Random(args.seed)
    for rnd in range(1, args.rounds + 1):
        pseudo, diag = {}, {"greedy": [[], []], "target": [[], []]}
        with torch.no_grad():
            for s in held:
                cand = []
                for st in range(0, len(tr[s]), 8):
                    ids = tr[s][st : st + 8]
                    x, lengths, sid, b = batch(train, ids, key, device)
                    lps, flen = member_lps(x, lengths, sid)
                    for i, j in enumerate(ids):
                        n_f = int(flen[i])
                        rows_i = [lp[i, :n_f].cpu() for lp in lps]
                        y = choose(rows_i, [ctc_collapse(r.argmax(-1).tolist(), 0) for r in rows_i])
                        if y:
                            conf = float(np.mean([float(r.max(-1).values.mean()) for r in rows_i]))
                            cand.append((conf, j, y, rows_i, b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist()))
                cand.sort(key=lambda c: -c[0])
                kept = cand[: max(1, int(round(args.keep * len(cand))))]
                K = len(models)
                outs = pool.map(LM._spell, [(r.numpy(), lm_al, lm_be) for c in kept for r in c[3]], chunksize=4)
                outs = [LM.spell_ids(o) for o in outs]
                tgt_ = [choose(c[3], outs[K * q : K * q + K]) for q, c in enumerate(kept)]
                pseudo[s] = {c[1]: y for c, y in zip(kept, tgt_) if y}
                diag["greedy"][0] += [c[2] for c in kept]  # logged only, never used for training or choices
                diag["target"][0] += tgt_
                diag["greedy"][1] += [c[4] for c in kept]
                diag["target"][1] += [c[4] for c in kept]
        diag = {k: per_of(*v) for k, v in diag.items()}
        print(
            f"round {rnd}: pseudo-labelled "
            + ", ".join(f"{s.split(':')[1]} {len(v)}/{len(tr[s])}" for s, v in pseudo.items())
            + f" | diagnostic PER of the targets: greedy {diag['greedy']:.1f}, used {diag['target']:.1f}",
            flush=True,
        )
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for s in held:
                if not pseudo[s]:
                    continue
                pick = rng.sample(sorted(pseudo[s]), min(args.batch, len(pseudo[s])))
                x, lengths, sid, _ = batch(train, pick, key, device)
                ys = [pseudo[s][j] for j in pick]
                tgt = torch.zeros(len(ys), max(map(len, ys)), dtype=torch.long)
                for i, y in enumerate(ys):
                    tgt[i, : len(y)] = torch.tensor(y)
                for m, mp_ in zip(models, maps):  # every member is fitted to the same targets
                    xm = mp_(x, sid.tolist())
                    h, flen = features(m, xm.transpose(1, 2).contiguous(), lengths, sid)
                    lp = F.log_softmax(m.head(h).float(), -1).transpose(0, 1)
                    l_s = F.ctc_loss(
                        lp, tgt.to(device), flen.cpu(), torch.tensor([len(y) for y in ys]), blank=0, zero_infinity=True
                    ) / len(models)
                    l_s.backward()
                    loss += float(l_s.detach())
                    del h, xm, l_s
            if args.reg > 0:
                l_r = (
                    args.reg * sum((mp_.mats() - torch.eye(C, device=device)).pow(2).sum() for mp_ in maps) / len(maps)
                )
                l_r.backward()
                loss += float(l_r)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        r = evaluate()
        r.update(
            round=rnd,
            step=rnd * args.steps,
            loss=loss,
            n_pseudo={s: len(v) for s, v in pseudo.items()},
            target_per_diagnostic=diag,
        )
        res["trace"].append(r)
        print(f"round {rnd} | loss {loss:.4f} | {fmt(r)}", flush=True)
    pool.close()
    pool.join()
    res["final"] = res["trace"][-1] if res["trace"] else r0
    from scripts.zero_shot.newday_ens import paired

    res["final_vs_start"] = paired(r0["errors"], res["final"]["errors"], r0["ref_lens"], days, 10000)
    print(
        f"final vs start: PER {r0['per']:.1f} -> {res['final']['per']:.1f}, gain {res['final_vs_start']['gain']:+.2f}, "
        f"one-sided p {res['final_vs_start']['p_value']:.4f}",
        flush=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("->", args.out)


if __name__ == "__main__":
    main()
