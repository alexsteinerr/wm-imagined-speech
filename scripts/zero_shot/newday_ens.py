#!/usr/bin/env python3
"""Layer ensemble for a new day, and the paired sign-flip test used by the other scripts.

  python scripts/zero_shot/newday_ens.py --run card_swap=checkpoints/ft_... --out logs/wide/ens_card_swap.json
  python scripts/zero_shot/newday_ens.py --compare A.json:run:K B.json:run:K --out logs/wide/cmp.json

Each held-out day is decoded through the input layers of its K most recent training days and the posteriors are
averaged. K is chosen on stand-in days (each held-out day's previous training day, without its own layer).
--compare tests one-sided whether B has the lower PER.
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
from scripts.core.finetune_ctc import REGION_KEY, Labelled, _session_date, build_samba_cfg, make_model


def derangement(n, rng):
    if n < 2:
        return np.arange(n)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def day_per(err, lens, days, order):
    """Mean over days of 100 * errors / reference phonemes."""
    return float(np.mean([100.0 * err[days == d].sum() / lens[days == d].sum() for d in order]))


def score(hyps, refs, days, tasks, n_perm):
    days, order = np.array(days), list(dict.fromkeys(days))
    err = np.array([edit_distance(h, r) for h, r in zip(hyps, refs)], dtype=float)
    lens = np.array([len(r) for r in refs], dtype=float)
    out = {
        "per": day_per(err, lens, days, order),
        "per_by_day": {d: 100.0 * err[days == d].sum() / lens[days == d].sum() for d in order},
        "len_ratio": float(sum(map(len, hyps)) / max(1.0, lens.sum())),
        "n": len(hyps),
        "errors": err.tolist(),
        "ref_lens": lens.tolist(),
    }
    groups = {}
    for i, g in enumerate(zip(days, tasks)):
        groups.setdefault(g, []).append(i)
    Dm = np.zeros((len(hyps), len(hyps)))  # permutations only need distances within a (day, task) group
    for g in groups.values():
        for i in g:
            for j in g:
                Dm[i, j] = edit_distance(hyps[i], refs[j])
    rng, null = np.random.default_rng(0), []
    for _ in range(n_perm):
        j = np.arange(len(hyps))
        for g in groups.values():
            g = np.array(g)
            j[g] = g[derangement(len(g), rng)]
        null.append(day_per(Dm[np.arange(len(hyps)), j], lens[j], days, order))
    null = np.array(null)
    out["wrong_sentence_per"] = float(null.mean())
    out["p_value"] = float((1 + np.sum(null <= out["per"])) / (1 + len(null)))
    return out


def paired(e_a, e_b, lens, days, n_flip, seed=0):
    """One-sided sign-flip test that B has fewer errors than A on the same sentences."""
    days, order = np.array(days), list(dict.fromkeys(days))
    d = np.asarray(e_a, float) - np.asarray(e_b, float)
    lens = np.asarray(lens, float)
    obs = day_per(d, lens, days, order)
    rng = np.random.default_rng(seed)
    null = np.array([day_per(d * rng.choice([-1.0, 1.0], size=d.size), lens, days, order) for _ in range(n_flip)])
    return {"gain": obs, "p_value": float((1 + np.sum(null >= obs)) / (1 + n_flip)), "n_flip": n_flip}


@torch.no_grad()
def decode_ens(model, ds, idx, key, layer_sids, ks, device):
    """Greedy hypotheses for every K in ks, from the mean posterior over the first K layers."""
    model.eval()
    hyps, refs = {k: [] for k in ks}, []
    caps = {k: min(k, len(layer_sids)) for k in ks}
    for s in range(0, len(idx), 8):
        b = D.collate_fn([ds[i] for i in idx[s : s + 8]])
        x = b[D.X_KEY[key]].transpose(1, 2).contiguous().to(device)
        lengths = b["lengths"].to(device)
        run, flen = None, None
        for n, L in enumerate(layer_sids, 1):
            sid = torch.full_like(b["session_ids"], L).to(device)
            logits, fl = model(x, lengths, sid)
            p = logits.float().softmax(-1)
            run = p if run is None else run + p
            flen = fl if flen is None else flen
            for k in ks:
                if caps[k] == n:
                    best = run.argmax(-1).cpu()
                    for i in range(best.size(0)):
                        hyps[k].append(ctc_collapse(best[i, : int(flen[i])].tolist(), 0))
        for i in range(x.size(0)):
            refs.append(b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist())
    return hyps, refs


def compare(args):
    (fa, ra, ka), (fb, rb, kb) = [c.rsplit(":", 2) for c in args.compare]
    A = json.load(open(fa))["runs"][ra]["heldout"][ka]
    B = json.load(open(fb))["runs"][rb]["heldout"][kb]
    if A["keys"] != B["keys"]:
        raise SystemExit("the two arms were not scored on the same sentences in the same order")
    res = paired(A["errors"], B["errors"], A["ref_lens"], A["days"], args.n_flip)
    res.update({"a": args.compare[0], "b": args.compare[1], "per_a": A["per"], "per_b": B["per"]})
    print(
        f"{args.compare[0]} PER {A['per']:.1f} -> {args.compare[1]} PER {B['per']:.1f}: "
        f"gain {res['gain']:+.2f}, one-sided p {res['p_value']:.4f}"
    )
    json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], help="name=stage-2 run directory (held-out days excluded)")
    ap.add_argument("--ks", default="1,2,3,5,8,all", help="ensemble sizes; 'all' = every earlier training day")
    ap.add_argument("--n-perm", type=int, default=2000, help="wrong-sentence permutations")
    ap.add_argument("--n-flip", type=int, default=10000, help="sign flips of the paired test")
    ap.add_argument("--compare", nargs=2, metavar="FILE:RUN:K", help="paired test of two saved arms; no decoding")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.compare:
        return compare(args)
    if not args.run:
        ap.error("--run or --compare")
    ks = [10**6 if k == "all" else int(k) for k in args.ks.split(",")]
    kname = {k: ("all" if k == 10**6 else str(k)) for k in ks}
    if 1 not in ks:
        raise SystemExit("--ks must include 1 (the prev arm)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    out = {"split": "val", "ks": [kname[k] for k in ks], "rule": "K* on stand-in days; posterior mean", "runs": {}}
    cache = {}
    for spec in args.run:
        name, _, base = spec.partition("=")
        a = json.load(open(os.path.join(base, "run_config.json")))["args"]
        if a.get("exclude_is_sessions"):
            raise SystemExit("whole held-out days only (--exclude-sessions)")
        held = [s.strip() for s in (a.get("exclude_sessions") or "").split(",") if s.strip()]
        unlab = {s.strip() for s in (a.get("unlabelled_sessions") or "").split(",") if s.strip()}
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
            cache[ck] = (tr.meta.groupby("session").participant.first().to_dict(), set(tr.meta.session), va)
        part, tr_sessions, val = cache[ck]
        smap = json.load(open(Path(a["splits_csv"]).parent / "session_map.json"))
        counts = D.session_channel_counts(a["cache_dir"], a["splits_csv"], key)
        trained = {t for t in tr_sessions if t not in held and t not in unlab}

        def earlier(s):
            c = [
                t
                for t in trained
                if t.split(":")[0] == s.split(":")[0]
                and part.get(t) == part.get(s)
                and _session_date(t)
                and _session_date(s)
                and _session_date(t) < _session_date(s)
                and counts[smap[t]] == counts[smap[s]]
            ]
            return sorted(c, key=_session_date, reverse=True)

        model = make_model(a, build_samba_cfg(), counts)
        model.load_state_dict(torch.load(os.path.join(base, "best_per.pt"), map_location="cpu")["model"])
        model.to(device).eval()
        R = out["runs"][name] = {"base": base, "prev": {}, "standin": {}, "heldout": {}}
        sess = val.ds.meta.session

        # stand-in days
        stand = []
        for s in held:
            e = earlier(s)
            if not e:
                raise SystemExit(f"{s}: no earlier training day")
            R["prev"][s] = e[0]
            if e[0] not in stand and earlier(e[0]):
                stand.append(e[0])
        st_res = {k: {"hyps": [], "refs": [], "days": []} for k in ks}
        for t in stand:
            idx = [i for i in range(len(val)) if sess.iloc[i] == t]
            if not idx:
                continue
            hy, rf = decode_ens(model, val, idx, key, [smap[u] for u in earlier(t)], ks, device)
            for k in ks:
                st_res[k]["hyps"] += hy[k]
                st_res[k]["refs"] += rf
                st_res[k]["days"] += [t] * len(rf)
        for k in ks:
            r = st_res[k]
            dd, order = np.array(r["days"]), list(dict.fromkeys(r["days"]))
            err = np.array([edit_distance(h, f) for h, f in zip(r["hyps"], r["refs"])], dtype=float)
            lens = np.array([len(f) for f in r["refs"]], dtype=float)
            R["standin"][kname[k]] = {"per": day_per(err, lens, dd, order), "n": len(err), "days": order}
            print(
                f"{name:14s} stand-in K={kname[k]:>3s}: PER {R['standin'][kname[k]]['per']:5.1f} "
                f"({len(order)} days, {len(err)} sentences)",
                flush=True,
            )
        best = min(ks, key=lambda k: (round(R["standin"][kname[k]]["per"], 6), ks.index(k)))
        R["k_star"] = kname[best]
        print(f"{name:14s} K* = {kname[best]} (chosen on the stand-in days)", flush=True)

        # held-out days
        idx_all, days, tasks, hy_all, rf_all = [], [], [], {k: [] for k in ks}, []
        for s in held:
            idx = [i for i in range(len(val)) if sess.iloc[i] == s]
            hy, rf = decode_ens(model, val, idx, key, [smap[u] for u in earlier(s)], ks, device)
            idx_all += idx
            days += [s] * len(idx)
            tasks += [str(val.ds.task[i]) if hasattr(val.ds, "task") else "all" for i in idx]
            for k in ks:
                hy_all[k] += hy[k]
            rf_all += rf
        keys = [str(val.ds.meta.key.iloc[i]) for i in idx_all]
        for k in ks:
            r = score(hy_all[k], rf_all, days, tasks, args.n_perm)
            r.update({"keys": keys, "days": days})
            R["heldout"][kname[k]] = r
            print(
                f"{name:14s} held-out K={kname[k]:>3s}: PER {r['per']:5.1f} | wrong {r['wrong_sentence_per']:5.1f} "
                f"| p {r['p_value']:.4f} | len {r['len_ratio']:.2f} | "
                + ", ".join(f"{d.split('.', 1)[1]} {v:.1f}" for d, v in r["per_by_day"].items()),
                flush=True,
            )
        A, B = R["heldout"]["1"], R["heldout"][kname[best]]
        R["kstar_vs_prev"] = paired(A["errors"], B["errors"], A["ref_lens"], days, args.n_flip)
        print(
            f"{name:14s} K* = {kname[best]} vs prev: PER {A['per']:.1f} -> {B['per']:.1f}, gain "
            f"{R['kstar_vs_prev']['gain']:+.2f}, one-sided p {R['kstar_vs_prev']['p_value']:.4f}",
            flush=True,
        )
        json.dump(out, open(args.out, "w"), indent=1)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
