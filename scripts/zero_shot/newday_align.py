#!/usr/bin/env python3
"""Align a new recording day to a decoder trained without it.

Each held-out day is decoded with the previous day's input layer after a map of its channels, x -> x A + b,
which starts at the identity. The base model stays frozen.

--method zero     identity
         coral    match channel mean and covariance to the previous day's (Ledoit-Wolf)
         pca      like coral, but principal axes are paired by rank, signs by the third moment
         mmd      match the encoder outputs of the two days (squared MMD, RBF kernels)
         tie      match mean and lagged covariances of the encoder outputs
         pseudo   self-training on the --keep most confident greedy outputs, for --rounds rounds;
                  --lm corrects the targets with the word LM of lm125k.py first
         sup      CTC on labelled sentences of the new day: the upper bound, or calibration with --k
--param  layer    train the day's whole input layer instead of A, b
         orth     rotation only, A = exp(S - S^T), no offset

Only sup trains on labels of a held-out day. For --lm, alpha and beta are chosen on the previous days, which are
training days; the held-out labels are only read for a logged diagnostic.

--standin selects hyperparameters on the previous days instead, each read through its own previous day's layer.
The base model was trained on those days, so they are easier than a real new day.
Days from --unlabelled-sessions are never used as a previous day; --allow-next falls back to the next day.

Scored by greedy PER on the validation sentences, with the wrong-sentence control of newday_control.py.
--split test --final scores the test sentences.
"""

import argparse
import itertools
import json
import math
import os
import random
import sys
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


def derangement(n, rng):
    if n < 2:
        return np.arange(n)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def features(model, x, lengths, sid):
    """CTCModel.forward without the head: (B, C, T) -> (B, N, d), frame lengths."""
    if model.smooth_sigma > 0:
        C, r = x.size(1), model.smooth_k.size(-1) // 2
        x = F.conv1d(F.pad(x.float(), (r, r), mode="replicate"), model.smooth_k.expand(C, 1, -1), groups=C)
        x = x * (torch.arange(x.size(-1), device=x.device)[None] < lengths.to(x.device)[:, None])[:, None]
    h, flen, _ = model.encoder(x, lengths, session_ids=sid)
    return h, flen


class DayMaps(torch.nn.Module):
    def __init__(self, days, C, orth=False):
        super().__init__()
        self.idx = {s: i for i, s in enumerate(days)}
        self.orth = orth
        if orth:  # A = exp(S - S^T), no offset
            self.S = torch.nn.Parameter(torch.zeros(len(days), C, C))
            self.register_buffer("b", torch.zeros(len(days), C))
        else:
            self.A = torch.nn.Parameter(torch.eye(C).repeat(len(days), 1, 1))
            self.b = torch.nn.Parameter(torch.zeros(len(days), C))

    def mats(self):
        return torch.linalg.matrix_exp(self.S - self.S.transpose(1, 2)) if self.orth else self.A

    def forward(self, x, sids):  # x (B, T, C)
        out = x.clone()
        A = self.mats()
        for i, s in enumerate(sids):
            if s in self.idx:
                k = self.idx[s]
                out[i] = x[i] @ A[k] + self.b[k]
        return out

    def set(self, s, A, b):
        if self.orth:
            raise ValueError("a rotation-only map cannot be set in closed form")
        with torch.no_grad():
            self.A[self.idx[s]] = torch.as_tensor(A, dtype=torch.float32)
            self.b[self.idx[s]] = torch.as_tensor(b, dtype=torch.float32)


def batch(ds, idx, key, device):
    b = D.collate_fn([ds[i] for i in idx])
    x = b[D.X_KEY[key]].to(device)
    return x, b["lengths"].to(device), b["session_ids"].to(device), b


def mask_frames(h, flen):
    keep = torch.arange(h.size(1), device=h.device)[None] < flen.to(h.device)[:, None]
    return h[keep]


def seq_stats(seqs, lags):
    """Mean and lagged covariances of a list of (L_i, d) sequences."""
    mu = torch.cat(seqs).mean(0)
    out = [mu]
    for tau in lags:
        X = torch.cat([q[: len(q) - tau] - mu for q in seqs if len(q) > tau])
        Y = torch.cat([q[tau:] - mu for q in seqs if len(q) > tau])
        out.append(X.t() @ Y / X.size(0))
    return out


def mmd2(a, b, scales):
    """Biased squared MMD with a sum of RBF kernels."""
    xy = torch.cat([a, b])
    d2 = torch.cdist(xy, xy).pow(2)
    k = sum(torch.exp(-d2 / (2 * s * s)) for s in scales)
    n = a.size(0)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


@torch.no_grad()
def evaluate(model, maps, ds, idx, days, tasks, key, device, n_perm, held):
    model.eval()
    hyps, refs = [], []
    for s in range(0, len(idx), 8):
        x, lengths, sid, b = batch(ds, idx[s : s + 8], key, device)
        x = maps(x, sid.tolist())
        h, flen = features(model, x.transpose(1, 2).contiguous(), lengths, sid)
        best = model.head(h).float().argmax(-1).cpu()
        for i in range(best.size(0)):
            hyps.append(ctc_collapse(best[i, : int(flen[i])].tolist(), 0))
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
    for _ in range(n_perm):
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


def fmt(r):
    by_day = ", ".join(f"{d.split(':')[1]} {v:.1f}" for d, v in r["per_by_day"].items())
    return (
        f"PER {r['per']:5.1f} ({by_day}) | "
        f"wrong {r['wrong_sentence_per']:5.1f} | gap {r['gap']:+5.1f} "
        f"({', '.join(f'{v:+.1f}' for v in r['gap_by_day'].values())}) | p {r['p_value']:.4f} | len {r['len_ratio']:.2f}"
    )


def pca_match(A, B, Ca, Cb):
    """Map centred day-A channels onto day B's: whiten in A's principal axes, colour in B's.
    Axes are paired by eigenvalue rank, with signs from the third moments.
    """
    va, Ua = np.linalg.eigh(Ca)
    vb, Ub = np.linalg.eigh(Cb)
    oa, ob = np.argsort(va)[::-1], np.argsort(vb)[::-1]
    va, Ua, vb, Ub = np.clip(va[oa], 1e-8, None), Ua[:, oa], np.clip(vb[ob], 1e-8, None), Ub[:, ob]
    sk_a, sk_b = ((A @ Ua) ** 3).mean(0), ((B @ Ub) ** 3).mean(0)
    sign = np.where(np.sign(sk_a) * np.sign(sk_b) < 0, -1.0, 1.0)
    return (Ua * va**-0.5) @ np.diag(sign) @ (Ub * vb**0.5).T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="stage-2 run directory trained with --exclude-sessions")
    ap.add_argument("--method", choices=["zero", "coral", "pca", "mmd", "sup", "pseudo", "tie"], required=True)
    ap.add_argument("--tie-lags", default="0,1,2,4,8", help="tie: lags of the matched covariances, in tokens")
    ap.add_argument(
        "--param",
        choices=["chan", "orth", "layer"],
        default="chan",
        help="chan: affine map of the channels; orth: rotation of the channels only; layer: the day's layer",
    )
    ap.add_argument("--k", type=int, default=0, help="sup: labelled training sentences per held-out day (0 = all)")
    ap.add_argument("--draw", type=int, default=0, help="sup --k: which random choice of the k sentences")
    ap.add_argument("--init", choices=["identity", "coral"], default="identity", help="start of mmd / sup")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=0.0, help="weight of |A - I|^2 (mmd, sup, tie, pseudo)")
    ap.add_argument("--frames", type=int, default=2048, help="frames per side in each MMD estimate")
    ap.add_argument("--batch", type=int, default=8, help="trials per held-out day per step")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3, help="pseudo: decode / train rounds (--steps each)")
    ap.add_argument("--keep", type=float, default=0.5, help="pseudo: fraction of a day's trials kept as targets")
    ap.add_argument(
        "--lm", action="store_true", help="pseudo: correct the targets with the word LM (scripts/zero_shot/lm125k.py)"
    )
    ap.add_argument("--lm-workers", type=int, default=6, help="--lm: CPU processes for the beam search")
    ap.add_argument("--lm-alphas", default="0.25,0.5,1,1.5,2,3,4", help="--lm: LM weights tried on the stand-in days")
    ap.add_argument("--lm-betas", default="-2,-1,0,1,2,3", help="--lm: word bonuses tried on the stand-in days")
    ap.add_argument(
        "--standin",
        action="store_true",
        help="select hyperparameters on stand-in new days (the held-out days' previous labelled days)",
    )
    ap.add_argument(
        "--train-pairs",
        action="store_true",
        help="score every training day through its previous day's layer; held-out days are not touched",
    )
    ap.add_argument("--save-maps", action="store_true", help="write the fitted channel maps to <out>_maps.npz")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--allow-next",
        action="store_true",
        help="use the next labelled day if a held-out day has no earlier one (default: an error)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.train_pairs and (args.standin or args.split == "test"):
        raise SystemExit("--train-pairs is for training days on val only")
    if args.standin and args.split == "test":
        raise SystemExit("--standin is for hyperparameter selection on val only")
    if args.split == "test" and (not args.final or os.path.exists(args.out)):
        raise SystemExit("--split test needs --final and a new --out (test is scored once)")
    if args.param == "orth" and (args.init == "coral" or args.method in ("coral", "pca")):
        raise SystemExit("--param orth starts from the identity (no closed-form CORAL rotation)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    pool = None
    if args.lm:
        if args.method != "pseudo":
            raise SystemExit("--lm is for --method pseudo")
        import multiprocessing as mp
        import scripts.zero_shot.lm125k as LM

        info = os.path.join(LM.LM_DIR, "lm_info.json")
        if not os.path.exists(info):
            raise SystemExit(f"no language model ({info}): python scripts/zero_shot/lm125k.py corpus; ... build")
        lam = json.load(open(info))["lambda"]
        # fork before CUDA and the data exist; the KenLM files are mmap-ed
        pool = mp.get_context("fork").Pool(args.lm_workers, initializer=LM._init, initargs=(lam,))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    a = json.load(open(os.path.join(args.base, "run_config.json")))["args"]
    if a.get("arch", "samba") != "samba":
        raise SystemExit("Samba runs only")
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
    train = Labelled(D.FinetuneDataset("train", **fkw), a.get("smooth_sigma") or 0.0)
    ev = Labelled(D.FinetuneDataset(args.split, **fkw), a.get("smooth_sigma") or 0.0)
    smap = json.load(open(Path(a["splits_csv"]).parent / "session_map.json"))
    counts = D.session_channel_counts(a["cache_dir"], a["splits_csv"], key)
    part = train.ds.meta.groupby("session").participant.first().to_dict()
    prev = {}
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
        if not earlier and not later:
            raise SystemExit(f"{s}: no earlier labelled day of its participant (--allow-next takes the next one)")
        prev[s] = max(earlier, key=_session_date) if earlier else min(later, key=_session_date)
    if args.standin:  # the previous days act as new days, with their own previous day
        real_held = set(held)
        st_prev = {}
        for p in sorted(set(prev.values())):
            earlier = [
                t
                for t in smap
                if t not in real_held
                and t not in unlab
                and t != p
                and t.split(":")[0] == p.split(":")[0]
                and part.get(t) == part.get(p)
                and _session_date(t)
                and _session_date(p)
                and counts[smap[t]] == counts[smap[p]]
                and _session_date(t) < _session_date(p)
            ]
            if earlier:
                st_prev[p] = max(earlier, key=_session_date)
        held, prev = sorted(st_prev), st_prev
        print(f"STAND-IN days (training days, for hyperparameter selection only): {prev}", flush=True)
    if args.train_pairs:  # labelled drift between consecutive training days
        real_held = set(held)
        trn = sorted(
            [
                t
                for t in smap
                if t not in real_held
                and t not in unlab
                and t.split(":")[0] == held[0].split(":")[0]
                and part.get(t) == part.get(held[0])
                and _session_date(t)
                and counts[smap[t]] == counts[smap[held[0]]]
            ],
            key=_session_date,
        )
        prev = {d: e for e, d in zip(trn[:-1], trn[1:])}
        held = sorted(prev, key=_session_date)
        print(f"TRAINING-DAY PAIRS (labelled drift; held-out days untouched): {len(held)} pairs", flush=True)
    tr = {s: [i for i in range(len(train)) if train.ds.meta.session.iloc[i] == s] for s in held + list(prev.values())}
    ev_idx = [i for i in range(len(ev)) if ev.ds.meta.session.iloc[i] in held]
    days = [str(ev.ds.meta.session.iloc[i]) for i in ev_idx]
    tasks = [str(ev.ds.task[i]) for i in ev_idx]
    print(
        f"held-out days {held}, previous days {prev}; unlabelled train trials "
        f"{ {s: len(v) for s, v in tr.items()} }; {args.split} sentences {len(ev_idx)}",
        flush=True,
    )

    model = make_model(a, build_samba_cfg(), counts)
    model.load_state_dict(torch.load(os.path.join(args.base, "best_per.pt"), map_location="cpu")["model"])
    _, s_mod = session_input_layers(model.encoder, len(smap))
    layer = (lambda sid: s_mod[sid]) if isinstance(s_mod, torch.nn.ModuleList) else (lambda sid: s_mod[str(sid)])
    orig = {t: {k: v.clone() for k, v in layer(smap[t]).state_dict().items()} for t in set(prev.values())}
    for s in held:  # copy from the original layers, since with --train-pairs a day can be both
        layer(smap[s]).load_state_dict(orig[prev[s]])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    C = counts[smap[held[0]]]
    maps = DayMaps([smap[s] for s in held], C, orth=args.param == "orth").to(device)

    def raw(day):
        return [train[i][D.X_KEY[key]].numpy() for i in tr[day]]

    if args.method in ("coral", "pca") or args.init == "coral":
        from sklearn.covariance import LedoitWolf

        for s in held:
            A_, B_ = np.concatenate(raw(s)), np.concatenate(raw(prev[s]))
            mu_a, mu_b = A_.mean(0), B_.mean(0)
            Ca, Cb = LedoitWolf().fit(A_).covariance_, LedoitWolf().fit(B_).covariance_

            def pw(Cm, e):
                v, U = np.linalg.eigh(Cm)
                return (U * np.clip(v, 1e-8, None) ** e) @ U.T

            if args.method == "pca":
                M = pca_match(A_ - mu_a, B_ - mu_b, Ca, Cb)
            else:
                M = pw(Ca, -0.5) @ pw(Cb, 0.5)
            maps.set(smap[s], M, mu_b - mu_a @ M)

    res = {
        "args": vars(args),
        "base": args.base,
        "prev": prev,
        "trace": [],
        "standin": bool(args.standin),
        "days": days,
    }
    r0 = evaluate(model, maps, ev, ev_idx, days, tasks, key, device, args.n_perm, held)
    print(f"start ({args.method if args.method in ('zero', 'coral', 'pca') else args.init}) | {fmt(r0)}", flush=True)
    res["start"] = r0

    if args.method in ("mmd", "sup", "tie"):
        params = list(maps.parameters())
        tr_fit = tr
        if args.k > 0:  # the same sentences for every model
            if args.method != "sup":
                raise SystemExit("--k is for --method sup")
            tr_fit = {s: sorted(random.Random(f"{s}|{args.draw}").sample(tr[s], min(args.k, len(tr[s])))) for s in held}
            res["labelled"] = {s: [str(train.ds.meta.key.iloc[i]) for i in v] for s, v in tr_fit.items()}
            print(f"k = {args.k} labelled sentences per held-out day (draw {args.draw})", flush=True)
        if args.param == "layer":
            if args.method != "sup":
                raise SystemExit("--param layer is for the sup oracle")
            params = [p for s in held for p in layer(smap[s]).parameters()]
            for p in params:
                p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=args.lr)
        ref = {}
        if args.method == "mmd":  # reference: encoder outputs of the previous day
            with torch.no_grad():
                for s in held:
                    hs = []
                    for st in range(0, len(tr[prev[s]]), 8):
                        x, lengths, sid, _ = batch(train, tr[prev[s]][st : st + 8], key, device)
                        h, flen = features(model, x.transpose(1, 2).contiguous(), lengths, sid)
                        hs.append(mask_frames(h, flen))
                    hs = torch.cat(hs)
                    sub = hs[torch.randperm(hs.size(0), device=device)[:4096]]
                    med = torch.cdist(sub, sub).median()
                    ref[s] = (hs, [float(med) * f for f in (0.25, 0.5, 1.0, 2.0, 4.0)])
                    print(f"reference {prev[s]}: {hs.size(0)} frames, median distance {float(med):.2f}", flush=True)
        if args.method == "tie":  # reference: temporal statistics of the previous day
            lags = [int(v) for v in args.tie_lags.split(",") if v.strip()]
            with torch.no_grad():
                for s in held:
                    hs = []
                    for st in range(0, len(tr[prev[s]]), 8):
                        x, lengths, sid, _ = batch(train, tr[prev[s]][st : st + 8], key, device)
                        h, flen = features(model, x.transpose(1, 2).contiguous(), lengths, sid)
                        hs += [h[i, : int(flen[i])].float() for i in range(h.size(0))]
                    R = seq_stats(hs, lags)
                    ref[s] = (R, sum(float(t.square().mean()) for t in R) / len(R))
                    print(f"reference {prev[s]}: {len(hs)} trials, {sum(len(h) for h in hs)} frames", flush=True)
        rng = random.Random(args.seed)
        for step in range(1, args.steps + 1):
            # One held-out day per backward: 9 days of 8 long trials in one graph
            # do not fit on a 24 GB GPU.
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for s in held:
                pick = rng.sample(tr_fit[s], min(args.batch, len(tr_fit[s])))
                x, lengths, sid, b = batch(train, pick, key, device)
                x = maps(x, sid.tolist())
                h, flen = features(model, x.transpose(1, 2).contiguous(), lengths, sid)
                if args.method == "sup":
                    lp = F.log_softmax(model.head(h).float(), -1).transpose(0, 1)
                    l_s = F.ctc_loss(
                        lp,
                        b["phonemes"].long().to(device),
                        flen.cpu(),
                        b["phoneme_lengths"].long(),
                        blank=0,
                        zero_infinity=True,
                    )
                elif args.method == "tie":
                    S = seq_stats([h[i, : int(flen[i])].float() for i in range(h.size(0))], lags)
                    R, scale = ref[s]
                    l_s = sum((a - b).square().mean() for a, b in zip(S, R)) / (len(R) * scale)
                else:
                    hn = mask_frames(h, flen)
                    hn = hn[torch.randperm(hn.size(0), device=device)[: args.frames]]
                    hr, scales = ref[s]
                    hr = hr[torch.randperm(hr.size(0), device=device)[: args.frames]]
                    l_s = mmd2(hn, hr, scales)
                l_s.backward()
                loss += float(l_s)
                del h, x, l_s
            if args.reg > 0:
                l_r = args.reg * (maps.mats() - torch.eye(C, device=device)).pow(2).sum()
                l_r.backward()
                loss += float(l_r)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % args.eval_every == 0 or step == args.steps:
                r = evaluate(model, maps, ev, ev_idx, days, tasks, key, device, args.n_perm, held)
                dA = float((maps.mats() - torch.eye(C, device=device)).norm() / math.sqrt(len(held)))
                r.update(step=step, loss=float(loss), dA=dA)
                res["trace"].append(r)
                print(f"step {step:5d} | loss {float(loss):.4f} | |A-I| {dA:.2f} | {fmt(r)}", flush=True)
    if args.method == "pseudo":
        params = list(maps.parameters())
        if args.param == "layer":
            params = [p for s in held for p in layer(smap[s]).parameters()]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=args.lr)
        rng = random.Random(args.seed)

        def per_of(hyps, refs):
            return 100.0 * sum(edit_distance(h, r) for h, r in zip(hyps, refs)) / max(1, sum(map(len, refs)))

        if pool is not None:  # alpha / beta on the previous days, which are training days
            import time

            t0 = time.time()
            sm = a.get("smooth_sigma") or 0.0
            tune_ds = ev if args.split == "val" else Labelled(D.FinetuneDataset("val", **fkw), sm)
            stand = {}
            for s in held:
                p = prev[s]
                cands = [
                    t
                    for t in smap
                    if t not in held
                    and t not in unlab
                    and t != p
                    and t.split(":")[0] == p.split(":")[0]
                    and part.get(t) == part.get(p)
                    and _session_date(t)
                    and _session_date(t) < _session_date(p)
                    and counts[smap[t]] == counts[smap[p]]
                ]
                if cands:
                    stand[p] = max(cands, key=_session_date)
            rows = []  # (log-probs, reference phonemes)
            with torch.no_grad():
                for p, q in stand.items():
                    idx = [i for i in range(len(tune_ds)) if tune_ds.ds.meta.session.iloc[i] == p]
                    for st in range(0, len(idx), 8):
                        x, lengths, sid, b = batch(tune_ds, idx[st : st + 8], key, device)
                        h, flen = features(
                            model, x.transpose(1, 2).contiguous(), lengths, torch.full_like(sid, smap[q])
                        )  # the earlier training day's layer
                        lpb = F.log_softmax(model.head(h).float(), -1).cpu()
                        for i in range(lpb.size(0)):
                            rows.append(
                                (
                                    lpb[i, : int(flen[i])].numpy(),
                                    b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist(),
                                )
                            )
            refs = [r for _, r in rows]
            g_per = per_of([ctc_collapse(lp.argmax(-1).tolist(), 0) for lp, _ in rows], refs)
            grid = {}
            for al, be in itertools.product(
                [float(v) for v in args.lm_alphas.split(",")], [float(v) for v in args.lm_betas.split(",")]
            ):
                outs = pool.map(LM._spell, [(lp, al, be) for lp, _ in rows], chunksize=2)
                grid[f"{al}/{be}"] = per_of([LM.spell_ids(o) for o in outs], refs)
                print(f"  LM alpha {al} beta {be}: stand-in PER {grid[f'{al}/{be}']:.1f}", flush=True)
            best_ab = min(grid, key=grid.get)
            lm_al, lm_be = map(float, best_ab.split("/"))
            res["lm"] = {
                "lambda": lam,
                "beam": LM.BEAM,
                "alpha": lm_al,
                "beta": lm_be,
                "stand_in_days": stand,
                "stand_in_sentences": len(rows),
                "stand_in_per_greedy": g_per,
                "stand_in_per_lm": grid[best_ab],
                "grid": grid,
                "seconds": time.time() - t0,
            }
            print(
                f"LM on {len(rows)} stand-in sentences ({len(stand)} days, earlier day's layer): PER greedy "
                f"{g_per:.1f} -> LM {grid[best_ab]:.1f} (alpha {lm_al}, beta {lm_be}; {time.time() - t0:.0f} s)",
                flush=True,
            )
        for rnd in range(1, args.rounds + 1):
            pseudo, diag = {}, {"greedy": [[], []], "target": [[], []]}
            with torch.no_grad():  # targets are the model's own outputs
                for s in held:
                    cand = []
                    for st in range(0, len(tr[s]), 8):
                        ids = tr[s][st : st + 8]
                        x, lengths, sid, b = batch(train, ids, key, device)
                        x = maps(x, sid.tolist())
                        h, flen = features(model, x.transpose(1, 2).contiguous(), lengths, sid)
                        lpb = F.log_softmax(model.head(h).float(), -1)
                        conf, best = lpb.max(-1)
                        for i, j in enumerate(ids):
                            n_f = int(flen[i])
                            y = ctc_collapse(best[i, :n_f].tolist(), 0)
                            if y:  # a greedy path is always a feasible alignment of y
                                cand.append(
                                    (
                                        float(conf[i, :n_f].mean()),
                                        j,
                                        y,
                                        lpb[i, :n_f].cpu().numpy() if pool is not None else None,
                                        b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist(),
                                    )
                                )
                    cand.sort(key=lambda c: -c[0])
                    kept = cand[: max(1, int(round(args.keep * len(cand))))]
                    tgt_ = [c[2] for c in kept]
                    if pool is not None:  # same trials, targets corrected by the LM
                        tgt_ = [
                            LM.spell_ids(o)
                            for o in pool.map(LM._spell, [(c[3], lm_al, lm_be) for c in kept], chunksize=2)
                        ]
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
                for s in held:  # one day per backward
                    if not pseudo[s]:
                        continue
                    pick = rng.sample(sorted(pseudo[s]), min(args.batch, len(pseudo[s])))
                    x, lengths, sid, _ = batch(train, pick, key, device)
                    x = maps(x, sid.tolist())
                    h, flen = features(model, x.transpose(1, 2).contiguous(), lengths, sid)
                    lp = F.log_softmax(model.head(h).float(), -1).transpose(0, 1)
                    ys = [pseudo[s][j] for j in pick]
                    tgt = torch.zeros(len(ys), max(map(len, ys)), dtype=torch.long)
                    for i, y in enumerate(ys):
                        tgt[i, : len(y)] = torch.tensor(y)
                    l_s = F.ctc_loss(
                        lp, tgt.to(device), flen.cpu(), torch.tensor([len(y) for y in ys]), blank=0, zero_infinity=True
                    )
                    l_s.backward()
                    loss += float(l_s.detach())
                    del h, x, l_s
                if args.reg > 0 and args.param != "layer":  # pull towards the identity
                    l_r = args.reg * (maps.mats() - torch.eye(C, device=device)).pow(2).sum()
                    l_r.backward()
                    loss += float(l_r)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            r = evaluate(model, maps, ev, ev_idx, days, tasks, key, device, args.n_perm, held)
            r.update(
                round=rnd,
                step=rnd * args.steps,
                loss=loss,
                n_pseudo={s: len(v) for s, v in pseudo.items()},
                target_per_diagnostic=diag,
            )
            res["trace"].append(r)
            print(f"round {rnd} | loss {loss:.4f} | {fmt(r)}", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    res["final"] = res["trace"][-1] if res["trace"] else r0
    if res["trace"]:  # paired sign-flip test, final against start
        from scripts.zero_shot.newday_ens import paired

        res["final_vs_start"] = paired(r0["errors"], res["final"]["errors"], r0["ref_lens"], days, 10000)
        print(
            f"final vs start: PER {r0['per']:.1f} -> {res['final']['per']:.1f}, gain "
            f"{res['final_vs_start']['gain']:+.2f}, one-sided p {res['final_vs_start']['p_value']:.4f}",
            flush=True,
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.save_maps:
        with torch.no_grad():
            M = maps.mats().detach().cpu().double().numpy()
            bb = maps.b.detach().cpu().double().numpy() if hasattr(maps, "b") else np.zeros((len(held), M.shape[1]))
        np.savez(
            args.out.replace(".json", "") + "_maps.npz",
            days=np.array(held),
            prev=np.array([prev[s] for s in held]),
            M=M,
            b=bb,
        )
    json.dump(res, open(args.out, "w"), indent=2)
    print("->", args.out)


if __name__ == "__main__":
    main()
