#!/usr/bin/env python
"""Labelled day-to-day drift on the Card training days (pre-registered).

  python scripts/zero_shot_attempts/drift_stats.py logs/drift/sup_scratch logs/drift/sup_anchored --out logs/drift

Input: newday_align.py --train-pairs --method sup --param orth --save-maps, one run per decoder. Each map is the
rotation with which the previous day's layer reads a day. Reports rotation sizes, PER before and after, agreement
between decoders, and a PCA of the generators. The family is the smallest k <= 16 whose leave-one-pair-out median
share is >= 0.5; its basis is saved for newday_wm.py --family.
"""

import argparse
import json
import math
import os

import numpy as np
from scipy.linalg import logm

KMAX = 16


def gens(prefix):
    z = np.load(prefix + "_maps.npz")
    C = z["M"].shape[1]
    iu = np.triu_indices(C, 1)
    G = []
    for M in z["M"]:
        A = np.real(logm(M))
        A = 0.5 * (A - A.T)
        G.append(math.sqrt(2) * A[iu])  # so ||vec|| = ||A||_F
    return [str(d) for d in z["days"]], np.stack(G), C


def loo_share(G, k):
    fr = []
    for i in range(len(G)):
        rest = np.delete(G, i, 0)
        _, _, Vt = np.linalg.svd(rest - 0.0, full_matrices=False)
        P = Vt[:k]
        fr.append(float(np.sum((P @ G[i]) ** 2) / max(np.sum(G[i] ** 2), 1e-30)))
    return float(np.median(fr))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="output prefixes of newday_align --train-pairs runs (first = family)")
    ap.add_argument("--out", required=True, help="directory for stats.json, family.npz, decision.txt")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {"runs": {}}
    allG = {}
    for pre in args.runs:
        days, G, C = gens(pre)
        r = json.load(open(pre + ".json"))
        st, fi = r["start"], r["final"]
        sizes = np.degrees(np.linalg.norm(G, axis=1))
        s = np.linalg.svd(G, compute_uv=False)
        energy = np.cumsum(s**2) / np.sum(s**2)
        loo = {k: loo_share(G, k) for k in (1, 2, 4, 8, 16)}
        res["runs"][pre] = {
            "n_pairs": len(days),
            "size_deg_median": float(np.median(sizes)),
            "size_deg_range": [float(sizes.min()), float(sizes.max())],
            "per_start": st["per"],
            "per_final": fi["per"],
            "gain_p": r.get("final_vs_start", {}).get("p_value"),
            "pca_energy": {k: float(energy[k - 1]) for k in (1, 2, 4, 8, 16) if k <= len(energy)},
            "loo_share_median": loo,
        }
        allG[pre] = (days, G)
        print(
            f"{os.path.basename(pre)}: {len(days)} pairs | rotation size median {np.median(sizes):.1f} deg "
            f"(range {sizes.min():.1f}-{sizes.max():.1f}) | val PER through the previous day's layer {st['per']:.1f} "
            f"-> {fi['per']:.1f} with the fitted rotation | PCA energy "
            + ", ".join(f"k={k} {v:.2f}" for k, v in res["runs"][pre]["pca_energy"].items())
            + " | leave-one-pair-out share "
            + ", ".join(f"k={k} {v:.2f}" for k, v in loo.items()),
            flush=True,
        )
    if len(args.runs) > 1:  # do the two decoders see the same drift?
        (d1, G1), (d2, G2) = allG[args.runs[0]], allG[args.runs[1]]
        common = [d for d in d1 if d in d2]
        cos = [
            float(
                G1[d1.index(d)] @ G2[d2.index(d)] / (np.linalg.norm(G1[d1.index(d)]) * np.linalg.norm(G2[d2.index(d)]))
            )
            for d in common
        ]
        res["decoder_agreement_cosine_median"] = float(np.median(cos))
        print(
            f"agreement of the two decoders' drift per pair: median cosine {np.median(cos):.2f} "
            f"(range {min(cos):.2f}-{max(cos):.2f}; random directions in 2016 dims ~0.02)",
            flush=True,
        )
    days, G = allG[args.runs[0]]
    k_star = next((k for k in range(1, KMAX + 1) if loo_share(G, k) >= 0.5), None)
    res["family_k"] = k_star
    sizes = np.degrees(np.linalg.norm(G, axis=1))
    res["family_size_deg_median"] = float(np.median(sizes))
    _, _, Vt = np.linalg.svd(G, full_matrices=False)
    C = int(round((1 + math.sqrt(1 + 8 * G.shape[1])) / 2))
    iu = np.triu_indices(C, 1)
    basis = np.zeros((min(KMAX, len(Vt)), C, C))
    for i in range(len(basis)):
        A = np.zeros((C, C))
        A[iu] = Vt[i] / math.sqrt(2)
        basis[i] = A - A.T  # orthonormal, ||B_i||_F = 1
    np.savez(os.path.join(args.out, "family.npz"), basis=basis)
    with open(os.path.join(args.out, "decision.txt"), "w") as f:
        f.write(f"{k_star if k_star else 'none'} {np.median(sizes):.2f}\n")
    print(
        f"drift family (rule: smallest k <= {KMAX} with leave-one-pair-out median share >= 0.5): "
        f"{k_star if k_star else 'none'}; median drift {np.median(sizes):.1f} deg",
        flush=True,
    )
    json.dump(res, open(os.path.join(args.out, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
