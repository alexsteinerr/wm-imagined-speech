#!/usr/bin/env python3
"""Decode imagined words across days: T15 2024-04-07 -> 06-14 and T16 2024-03-04 -> 07-17.

A decoder is fitted on the source day's labels and applied to the target day. Fixed before any result:
  features    means of 10 time segments of the encoder output (or raw SBP), flattened
  decoder     standardise, PCA (50), shrinkage LDA, all fitted on the source day
  layer       own = the target day's stage-1 layer, src = the source day's layer
  adaptation  none, center (subtract the day's mean) or coral (also match the covariance)
  primary     own layer, center, forward in time
The ceiling is 5-fold accuracy within the target day, chance is 1/7. The own layer of the anchored and supervised
models also used the day's attempted-speech labels in stage 1.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from scripts.core.alignability import build_cfg, load_words, segment_means
from src.data.helper import _read_session_map
from src.models.samba.session_samba import SessionSambaEncoder

PAIRS = [("kunz:t15.2024.04.07", "kunz:t15.2024.06.14"), ("kunz:t16.2024.03.04", "kunz:t16.2024.07.17")]


@torch.no_grad()
def embed(ds, idx, enc, K, sid, bs=64):
    """sid is the session whose input layer is used (None = each trial's own)."""
    if enc is None:
        return np.stack([segment_means(ds.arrays[i][0].astype(np.float32), K).ravel() for i in idx])
    enc.eval()
    out = {}
    order = sorted(idx, key=lambda i: len(ds.arrays[i][0]))
    for s in range(0, len(order), bs):
        b = order[s : s + bs]
        xs = [torch.from_numpy(ds.arrays[i][0].astype(np.float32)) for i in b]
        L = torch.tensor([len(x) for x in xs])
        x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).transpose(1, 2).contiguous()
        sids = torch.as_tensor([ds.session_ids[i] if sid is None else sid for i in b], dtype=torch.long)
        h, flen, _ = enc(x, L, session_ids=sids)
        for j, i in enumerate(b):
            out[i] = segment_means(h[j, : int(flen[j])].float().numpy(), K).ravel()
    return np.stack([out[i] for i in idx])


class Decoder:
    def __init__(self, n_pca=50):
        self.n_pca = n_pca

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.pca = PCA(min(self.n_pca, Z.shape[0] - 1, Z.shape[1]), random_state=0).fit(Z)
        P = self.pca.transform(Z)
        self.mu, self.cov = P.mean(0), LedoitWolf().fit(P).covariance_
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(P, y)
        return self

    def project(self, X):
        return self.pca.transform(self.sc.transform(X))

    def predict(self, X, adapt="none"):
        P = self.project(X)
        if adapt == "coral":  # whiten the target, colour with the source covariance
            ct = LedoitWolf().fit(P).covariance_
            w, V = np.linalg.eigh(ct)
            ws, Vs = np.linalg.eigh(self.cov)
            A = (V / np.sqrt(np.maximum(w, 1e-9))) @ V.T @ (Vs * np.sqrt(np.maximum(ws, 0))) @ Vs.T
            P = (P - P.mean(0)) @ A + self.mu
        return self.lda.predict(P)


def centered(X):
    return X - X.mean(0)


def cv_acc(X, y, seed=0):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    hit = 0
    for tr, te in skf.split(X, y):
        hit += (Decoder().fit(X[tr], y[tr]).predict(X[te]) == y[te]).sum()
    return hit / len(y)


def summary(pred, y, n_words):
    k, n = int((pred == y).sum()), len(y)
    return {"acc": k / n, "n": n, "p_vs_chance": float(binomtest(k, n, 1 / n_words, alternative="greater").pvalue)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enc", action="append", required=True, help="raw | random | name=path (stage-1 last.pt)")
    ap.add_argument("--behaviours", default="IS,AS", help="IS is primary; AS for reference")
    ap.add_argument("--segments", type=int, default=10)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--splits-csv", default="cache/splits.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ds = load_words(args.splits_csv, args.cache_dir)
    meta = ds.meta.reset_index(drop=True)
    words = sorted(meta.text.str.lower().unique())
    wid = {w: i for i, w in enumerate(words)}
    y_all = meta.text.str.lower().map(wid).to_numpy()
    smap = _read_session_map(args.splits_csv)
    n_sess = len(smap)
    behs = [b.strip() for b in args.behaviours.split(",") if b.strip()]
    print(f"{len(ds)} word trials, {len(words)} words: {words}", flush=True)

    res = {"words": words, "pairs": {}, "design": __doc__}
    for spec in args.enc:
        name, _, path = spec.partition("=")
        enc = None
        if name != "raw":
            torch.manual_seed(42)
            enc = SessionSambaEncoder([64] * n_sess, build_cfg())
            if name != "random":
                enc.load_state_dict(torch.load(path, map_location="cpu")["encoder"], strict=True)
        for beh in behs:
            for a, b in PAIRS + [(q, p) for p, q in PAIRS]:
                direction = "forward" if (a, b) in PAIRS else "backward"
                ia = np.flatnonzero((meta.session == a) & (meta.behaviour == beh))
                ib = np.flatnonzero((meta.session == b) & (meta.behaviour == beh))
                if len(ia) < 20 or len(ib) < 20:
                    continue
                ya, yb = y_all[ia], y_all[ib]
                Xa = embed(ds, ia, enc, args.segments, None)
                Xb_own = embed(ds, ib, enc, args.segments, None)
                layers = (
                    {"own": Xb_own}
                    if enc is None
                    else {"own": Xb_own, "src": embed(ds, ib, enc, args.segments, smap[a])}
                )
                r = {"source_cv": cv_acc(Xa, ya), "target_ceiling_cv": cv_acc(Xb_own, yb), "n_source": len(ia)}
                dec, dec_c = Decoder().fit(Xa, ya), Decoder().fit(centered(Xa), ya)
                for lay, Xb in layers.items():
                    r[f"{lay}/none"] = summary(dec.predict(Xb), yb, len(words))
                    r[f"{lay}/center"] = summary(dec_c.predict(centered(Xb)), yb, len(words))
                    r[f"{lay}/coral"] = summary(dec.predict(Xb, "coral"), yb, len(words))
                key = f"{name} | {beh} | {a} -> {b} | {direction}"
                res["pairs"][key] = r
                print(
                    f"{key}: ceiling {100 * r['target_ceiling_cv']:.1f}  source {100 * r['source_cv']:.1f} | "
                    + "  ".join(f"{k} {100 * v['acc']:.1f}" for k, v in r.items() if isinstance(v, dict)),
                    flush=True,
                )
        json.dump(res, open(args.out, "w"), indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
