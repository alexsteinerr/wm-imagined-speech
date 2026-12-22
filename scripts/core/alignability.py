#!/usr/bin/env python3
"""Rotation-gain alignability of encoder embeddings on the seven-word task.

  python scripts/core/alignability.py --enc raw --enc random --enc lejepa=<run>/encoder_only.pt

Maps between per-(word, time segment) means are fitted leave-one-word-out. The ceiling comes from
split halves of one condition, the null from shuffled words: A = (null - rot) / (null - ceil).
"""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.config import CONFIG
from src.data.datasets import NeuralDataset
from src.data.helper import _read_meta, _read_session_map
from src.models.samba.samba import SambaConfig
from src.models.samba.session_samba import SessionSambaEncoder


def build_cfg():
    kw = {k: CONFIG[f"samba_{k}"] for k in SambaConfig.__dataclass_fields__ if f"samba_{k}" in CONFIG}
    return SambaConfig(**kw)


def load_words(splits_csv, cache_dir, keys=None):
    m = _read_meta(splits_csv)
    m = m[
        (m.feature == "sbp")
        & m.corpus.eq("word")
        & m.has_v.astype(bool)
        & m.text.str.lower().ne("rest")
        & m.split.isin(["train", "aux"])
        & m.text.ne("")
    ]
    if keys is not None:  # e.g. the evaluation half of the word trials
        m = m[m.key.isin(keys)]
    ds = NeuralDataset(m, cache_dir, _read_session_map(splits_csv), ("v",), None, train=False)
    return ds


def segment_means(a, K):
    return np.stack([c.mean(0) for c in np.array_split(a, K)])  # [K, d]


@torch.no_grad()
def embed(ds, enc, K, bs=64, threads=8):
    torch.set_num_threads(threads)
    out = [None] * len(ds)
    if enc is None:  # raw SBP bins
        for i in range(len(ds)):
            out[i] = segment_means(ds.arrays[i][0].astype(np.float32), K)
        return out
    enc.eval()
    order = np.argsort([len(ds.arrays[i][0]) for i in range(len(ds))])
    for s in range(0, len(order), bs):
        idx = order[s : s + bs]
        xs = [torch.from_numpy(ds.arrays[i][0].astype(np.float32)) for i in idx]
        L = torch.tensor([len(x) for x in xs])
        x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).transpose(1, 2).contiguous()
        sid = torch.as_tensor(ds.session_ids[idx], dtype=torch.long)
        h, flen, _ = enc(x, L, session_ids=sid)
        for j, i in enumerate(idx):
            out[i] = segment_means(h[j, : int(flen[j])].float().numpy(), K)
    return out


def procrustes_gain(Z1, Z2):
    U, S, Vt = np.linalg.svd(Z2.T @ Z1)
    R = U @ Vt
    return (S.sum() / max((Z2**2).sum(), 1e-12)) * R


def ridge(Z1, Z2, lam_frac=0.1):
    k = Z2.shape[1]
    lam = lam_frac * (Z2**2).sum() / k
    return np.linalg.solve(Z2.T @ Z2 + lam * np.eye(k), Z2.T @ Z1)


CENTER = "segment"


def rho_lowo(M1, M2, k):
    """M1, M2 [W, K, d] -> (rho_rot, rho_lin), leave-one-word-out.
    CENTER "segment" subtracts the mean over the fit words per time segment, "global" one mean over all rows.
    """
    W = M1.shape[0]
    num_r = num_l = den = 0.0
    for w in range(W):
        fit = [v for v in range(W) if v != w]
        if CENTER == "segment":
            mu1, mu2 = M1[fit].mean(0), M2[fit].mean(0)  # [K, d]
        else:
            mu1 = M1[fit].reshape(-1, M1.shape[-1]).mean(0)
            mu2 = M2[fit].reshape(-1, M2.shape[-1]).mean(0)
        F1 = (M1[fit] - mu1).reshape(-1, M1.shape[-1])
        F2 = (M2[fit] - mu2).reshape(-1, M2.shape[-1])
        P1 = np.linalg.svd(F1, full_matrices=False)[2][:k].T  # [d, k]
        P2 = np.linalg.svd(F2, full_matrices=False)[2][:k].T
        Z1, Z2 = F1 @ P1, F2 @ P2
        H1, H2 = (M1[w] - mu1) @ P1, (M2[w] - mu2) @ P2
        T_rot, T_lin = procrustes_gain(Z1, Z2), ridge(Z1, Z2)
        num_r += ((H1 - H2 @ T_rot) ** 2).sum()
        num_l += ((H1 - H2 @ T_lin) ** 2).sum()
        den += (H1**2).sum()
    return num_r / den, num_l / den


def rho_id(M1, M2):
    """Residual in the same coordinates, with only a scalar gain fitted (leave-one-word-out)."""
    W, d = M1.shape[0], M1.shape[-1]
    num = den = 0.0
    for w in range(W):
        fit = [v for v in range(W) if v != w]
        if CENTER == "segment":
            mu1, mu2 = M1[fit].mean(0), M2[fit].mean(0)
        else:
            mu1, mu2 = M1[fit].reshape(-1, d).mean(0), M2[fit].reshape(-1, d).mean(0)
        F1, F2 = (M1[fit] - mu1).reshape(-1, d), (M2[fit] - mu2).reshape(-1, d)
        g = (F1 * F2).sum() / max((F2**2).sum(), 1e-12)
        H1, H2 = M1[w] - mu1, M2[w] - mu2
        num += ((H1 - g * H2) ** 2).sum()
        den += (H1**2).sum()
    return num / den


IDENTITY = False


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def condition_halves(E, meta, cond, words, rng):
    """[2, W, K, d]: means of a random half split of each word's trials."""
    sel = meta[(meta.session == cond[0]) & (meta.behaviour == cond[1])]
    out = np.zeros((2, len(words)) + E[0].shape)
    for wi, w in enumerate(words):
        idx = rng.permutation(sel.index[sel.text == w].to_numpy())
        if len(idx) < 4:
            return None
        h = len(idx) // 2
        out[0, wi] = np.mean([E[i] for i in idx[:h]], 0)
        out[1, wi] = np.mean([E[i] for i in idx[h:]], 0)
    return out


def pair_scores(E, meta, c1, c2, words, k, n_splits, n_null, seed):
    rows = []
    for sp in range(n_splits):
        rng = np.random.default_rng(seed + sp)
        H1, H2 = condition_halves(E, meta, c1, words, rng), condition_halves(E, meta, c2, words, rng)
        if H1 is None or H2 is None:
            return None
        rot, lin = rho_lowo(H1[0], H2[1], k)
        ceil = 0.5 * (rho_lowo(H1[0], H1[1], k)[0] + rho_lowo(H2[0], H2[1], k)[0])
        null = np.mean([rho_lowo(H1[0], H2[1][derangement(len(words), rng)], k)[0] for _ in range(n_null)])
        row = (rot, lin, ceil, null)
        if IDENTITY:
            ri = rho_id(H1[0], H2[1])
            ci = 0.5 * (rho_id(H1[0], H1[1]) + rho_id(H2[0], H2[1]))
            ni = np.mean([rho_id(H1[0], H2[1][derangement(len(words), rng)]) for _ in range(n_null)])
            row = row + (ri, ci, ni)
        rows.append(row)
    m = np.mean(rows, 0)
    rot, lin, ceil, null = m[:4]
    out = {
        "rho_rot": rot,
        "rho_lin": lin,
        "rho_ceil": ceil,
        "rho_null": null,
        "Gamma": rot - lin,
        "A": (null - rot) / max(null - ceil, 1e-9),
    }
    if IDENTITY:
        ri, ci, ni = m[4:]
        out.update({"A_id": (ni - ri) / max(ni - ci, 1e-9), "rho_id": ri, "rho_id_ceil": ci, "rho_id_null": ni})
    return out


def pairs_for(meta):
    conds = sorted(set(zip(meta.session, meta.behaviour)))
    part = meta.groupby("session").participant.first().to_dict()
    out = []
    for (s1, b1), (s2, b2) in itertools.combinations(conds, 2):
        if s1 == s2 and b1 != b2:
            out.append(("cross-behaviour", f"{part[s1]} {b1}-{b2}", (s1, b1), (s2, b2)))
        elif s1 != s2 and b1 == b2 and part[s1] == part[s2]:
            out.append(("cross-session", f"{part[s1]} {b1}", (s1, b1), (s2, b2)))
        elif part[s1] != part[s2] and b1 == b2 and b1 in ("AS", "IS"):
            out.append(("cross-participant", f"{part[s1]}-{part[s2]} {b1}", (s1, b1), (s2, b2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--enc",
        action="append",
        required=True,
        help="raw | random | name=path (stage-1 encoder_only.pt / last.pt / best_model.pt)",
    )
    ap.add_argument("--segments", type=int, default=10)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--nulls", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="logs/alignability.json")
    ap.add_argument("--cache-dir", default=CONFIG.get("cache_dir", "cache"))
    ap.add_argument("--splits-csv", default=CONFIG.get("splits_csv", "cache/splits.csv"))
    ap.add_argument(
        "--center",
        choices=["segment", "global"],
        default="segment",
        help="segment: remove the across-word mean of each time segment (word-specific structure)",
    )
    ap.add_argument(
        "--keys",
        default="",
        help="file of trial keys to score (one per line), e.g. the word trials stage 1 never paired",
    )
    ap.add_argument(
        "--identity",
        action="store_true",
        help="also A_id: alignability with the same coordinates (one gain, no rotation), shared basis",
    )
    args = ap.parse_args()
    global CENTER, IDENTITY
    CENTER, IDENTITY = args.center, args.identity

    keys = {l.strip() for l in open(args.keys) if l.strip()} if args.keys else None
    ds = load_words(args.splits_csv, args.cache_dir, keys)
    meta = ds.meta
    words = sorted(meta.text.unique())
    pairs = pairs_for(meta)
    n_sess = len(_read_session_map(args.splits_csv))
    print(f"{len(ds)} word trials, words {words}, {len(pairs)} condition pairs", flush=True)

    results = {}
    for spec in args.enc:
        name, _, path = spec.partition("=")
        if name == "raw":
            enc = None
        else:
            torch.manual_seed(42)
            enc = SessionSambaEncoder([64] * n_sess, build_cfg())
            if name != "random":
                ck = torch.load(path, map_location="cpu")
                enc.load_state_dict(ck["encoder"], strict=True)
        E = embed(ds, enc, args.segments, threads=args.threads)
        res = {}
        for kind, label, c1, c2 in pairs:
            r = pair_scores(E, meta, c1, c2, words, args.k, args.splits, args.nulls, args.seed)
            if r is not None:
                res[f"{kind} | {label} | {c1[0]} vs {c2[0]}"] = r
        results[name] = res
        summ = pd.DataFrame(res).T.assign(kind=[k.split(" | ")[0] for k in res]).groupby("kind").mean()
        print(f"== {name}\n{summ.round(3).to_string()}", flush=True)
    json.dump(results, open(args.out, "w"), indent=1)

    rows = []
    for name, res in results.items():
        for key, r in res.items():
            kind, label, sess = key.split(" | ")
            rows.append({"encoder": name, "kind": kind, "pair": label, "sessions": sess, **r})
    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out).with_suffix(".csv"), index=False)
    print("\nMean A by pair type:\n", df.pivot_table(index="kind", columns="encoder", values="A").round(3).to_string())
    asis = df[df.pair.str.contains("AS-IS")]
    print("\nAS-IS A:\n", asis.pivot_table(index="pair", columns="encoder", values="A").round(3).to_string())
    if args.identity:
        for v in ("A_id",):
            print(
                f"\nMean {v} by pair type:\n",
                df.pivot_table(index="kind", columns="encoder", values=v).round(3).to_string(),
            )


if __name__ == "__main__":
    main()
