#!/usr/bin/env python
"""How much one day of recording says about its channel rotation, and whether days differ by a rotation at all.

  python scripts/zero_shot_attempts/info_rotation.py --selftest
  python scripts/zero_shot_attempts/info_rotation.py --out logs/info/info.json

A new day is modelled as x' = x Q with Q = exp(A), A skew, so S'(f) = Q^T S(f) Q. Whittle's likelihood gives the
Fisher information per bin at Q = I,
    J_ij = 1/2 * mean_f Re tr(S^-1 [S, A_i] S^-1 [S, A_j]),
and N bins bound the rotation size ||log Q||_F by sqrt(tr(J_P^-1) / N) for a family with orthonormal basis P.
Families: all 2016 directions, the top-k Fisher directions, random k-subspaces, and the drift subspace.

Frames: "raw" is the decoder's input, "zca" whitens each day with its own shrunk covariance.

Drift: for consecutive training days, the channel map with which one day's labelled layer reproduces the next
day's output, its polar rotation, and a PCA of the generators.

Invariant test: a rotation leaves the eigenvalues of Re S(f) and i Im S(f) unchanged. The distance to the training
reference is divided by the split-half noise level; about 1 means a rotation plus noise, much more means it is not.

Held-out days are only used unlabelled, and validation and test sentences are not read.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
C = 64


def welch(trials, L=64, hop=32):
    """Cross-spectra S [L//2 + 1, C, C] of (T, C) trials: Hann window, each trial's mean removed.
    S(f) = E[X(f)^H X(f)] for row vectors, so x -> x R gives R^T S R.
    """
    w = np.hanning(L)[:, None]
    S, n = 0.0, 0
    for x in trials:
        x = x - x.mean(0)
        for st in range(0, len(x) - L + 1, hop):
            X = np.fft.rfft(x[st : st + L] * w, axis=0)
            S = S + np.einsum("ka,kb->kab", X.conj(), X)
            n += 1
    if n == 0:
        raise ValueError("no segment")
    return S / (n * np.sum(w**2)), n


def rfft_weights(L):
    w = np.full(L // 2 + 1, 2.0)
    w[0] = 1.0
    if L % 2 == 0:
        w[-1] = 1.0
    return w / L  # sums to 1 over the full DFT grid


def skew_basis(C):
    iu = np.triu_indices(C, 1)
    B = np.zeros((len(iu[0]), C, C))
    B[np.arange(len(iu[0])), iu[0], iu[1]] = 1 / math.sqrt(2)
    B[np.arange(len(iu[0])), iu[1], iu[0]] = -1 / math.sqrt(2)
    return B  # orthonormal in Frobenius norm


def fisher(S, L, fmax_bin=None, basis=None, ridge=1e-9):
    """Per-bin Fisher information for the skew directions in basis (default: all of them)."""
    K, Cc, _ = S.shape
    pairs = np.triu_indices(Cc, 1) if basis is None else None
    basis = skew_basis(Cc) if basis is None else basis
    wts = rfft_weights(L)
    J = 0.0
    for k in range(K if fmax_bin is None else min(K, fmax_bin + 1)):
        Sk = 0.5 * (S[k] + S[k].conj().T)
        lam, U = np.linalg.eigh(Sk)
        lam = np.maximum(lam, ridge * lam.max())
        c = (lam[:, None] - lam[None, :]) ** 2 / (lam[:, None] * lam[None, :])
        if pairs is not None:  # A_p = (E_ij - E_ji) / sqrt(2) has a closed form
            Ui, Uj = U[pairs[0]], U[pairs[1]]
            At = (Ui.conj()[:, :, None] * Uj[:, None, :] - Uj.conj()[:, :, None] * Ui[:, None, :]) / math.sqrt(2)
        else:
            At = np.einsum("ia,pij,jb->pab", U.conj(), basis, U, optimize=True)  # U^H A_p U
        V = At * np.sqrt(c)[None]
        Vf = V.reshape(len(basis), -1)
        J = J + wts[k] * np.real(Vf.conj() @ Vf.T)
    return 0.5 * J


def crb_size_deg(J, N, P=None):
    """sqrt(tr((N J_P)^-1)) in degrees: the bound for a family with basis P [n, k]."""
    Jp = J if P is None else P.T @ J @ P
    ev = np.linalg.eigvalsh(0.5 * (Jp + Jp.T))
    ev = np.maximum(ev, 1e-12)
    return float(np.degrees(math.sqrt(np.sum(1.0 / ev) / N)))


def zca(trials, shrink=0.05):
    X = np.concatenate([t - t.mean(0) for t in trials])
    C0 = X.T @ X / len(X)
    C0 = (1 - shrink) * C0 + shrink * np.trace(C0) / len(C0) * np.eye(len(C0))
    lam, U = np.linalg.eigh(C0)
    W = U @ np.diag(lam**-0.5) @ U.T
    return [t @ W for t in trials]


def inv_spectra(S):
    re = np.stack([np.linalg.eigvalsh(np.real(Sk)) for Sk in S])
    im = np.stack([np.linalg.eigvalsh(1j * np.imag(Sk)) for Sk in S])
    return re, im


def inv_dist(a, b):
    return float(np.sum((a[0] - b[0]) ** 2) + np.sum((a[1] - b[1]) ** 2))


def var_spectrum(Phi, Sig, L):
    """Spectrum of the row-vector VAR(1) x_t = x_{t-1} Phi + e_t on the rfft grid."""
    Cc = len(Phi)
    out = []
    for k in range(L // 2 + 1):
        wk = 2 * math.pi * k / L
        H = np.linalg.inv(np.eye(Cc) - Phi * np.exp(-1j * wk))  # X(w) = E(w) H
        out.append(H.conj().T @ Sig @ H)
    return np.stack(out)


def selftest():
    rng = np.random.default_rng(0)
    Cc, L = 6, 256
    M = rng.normal(size=(Cc, Cc))
    Phi = 0.9 * M / np.max(np.abs(np.linalg.eigvals(M)))  # stable and non-normal
    Sig = np.diag(rng.uniform(0.5, 2.0, Cc))
    S_true = var_spectrum(Phi, Sig, L)
    basis = skew_basis(Cc)
    J = fisher(S_true, L, basis=basis)
    # analytic Fisher information of a 1-D family against the spread of simulated Whittle MLEs
    a = basis[3]
    N, reps = 4096, 120
    thetas = np.linspace(-0.25, 0.25, 101)
    from scipy.linalg import expm

    Sinv_grid = [
        np.linalg.inv(np.einsum("ji,kjl,lm->kim", expm(t * a), var_spectrum(Phi, Sig, N), expm(t * a))) for t in thetas
    ]
    est = []
    for r in range(reps):
        e = rng.multivariate_normal(np.zeros(Cc), Sig, size=N + 200)
        x = np.zeros_like(e)
        for t in range(1, len(e)):
            x[t] = x[t - 1] @ Phi + e[t]
        x = x[200:]
        X = np.fft.fft(x, axis=0)[: N // 2 + 1]
        I = np.einsum("ka,kb->kab", X.conj(), X) / N
        wq = np.full(N // 2 + 1, 2.0)
        wq[0] = 1
        wq[-1] = 1
        nll = [np.sum(wq * np.real(np.einsum("kab,kba->k", Si, I))) for Si in Sinv_grid]
        est.append(thetas[int(np.argmin(nll))])
    var_mc = float(np.var(est))
    var_crb = 1.0 / (N * J[3, 3])
    print(
        f"selftest 1: Var(theta_hat) Monte Carlo {var_mc:.3e} vs Cramer-Rao 1/(N J) {var_crb:.3e} "
        f"(ratio {var_mc / var_crb:.2f}; ~1 expected for an efficient estimator)"
    )
    ok1 = 0.6 < var_mc / var_crb < 1.6
    # Welch estimate of J against the analytic J
    e = rng.multivariate_normal(np.zeros(Cc), Sig, size=200_000)
    x = np.zeros_like(e)
    for t in range(1, len(e)):
        x[t] = x[t - 1] @ Phi + e[t]
    S_hat, _ = welch([x[i : i + 2000] for i in range(0, len(x), 2000)], L=64, hop=32)
    J_hat = fisher(S_hat, 64, basis=basis)
    J64 = fisher(var_spectrum(Phi, Sig, 64), 64, basis=basis)
    rel = float(np.linalg.norm(J_hat - J64) / np.linalg.norm(J64))
    print(f"selftest 2: Welch-estimated J against the analytic J: relative error {rel:.3f}")
    ok2 = rel < 0.15
    # white noise carries no information, and rotations leave the invariant spectra alone
    Jw = fisher(np.stack([np.eye(Cc, dtype=complex)] * 33), 64, basis=basis)
    R = expm(0.7 * basis[0] + 0.4 * basis[5])
    Sr = np.einsum("ji,kjl,lm->kim", R, S_true, R)
    d = inv_dist(inv_spectra(S_true), inv_spectra(Sr))
    print(f"selftest 3: white-noise information {np.abs(Jw).max():.1e}; invariant distance under a rotation {d:.1e}")
    ok3 = np.abs(Jw).max() < 1e-9 and d < 1e-9
    print("selftest", "ok" if ok1 and ok2 and ok3 else "FAILED")
    return ok1 and ok2 and ok3


def load_days(args):
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    os.chdir(ROOT)
    import src.data.datasets as D
    from scripts.core.finetune_ctc import REGION_KEY, Labelled, _session_date

    cfg = json.load(open(os.path.join(args.decoder, "run_config.json")))["args"]
    held = [s.strip() for s in (cfg.get("exclude_sessions") or "").split(",") if s.strip()]
    key = REGION_KEY[cfg["region"]]
    fkw = dict(
        cache_dir=cfg["cache_dir"],
        splits_csv=cfg["splits_csv"],
        regions=(key,),
        protocol=cfg["protocol"],
        tasks=tuple(t for t in cfg["tasks"].split(",") if t),
    )
    train = Labelled(D.FinetuneDataset("train", **fkw), cfg.get("smooth_sigma") or 0.0)
    smap = json.load(open(Path(cfg["splits_csv"]).parent / "session_map.json"))
    meta = train.ds.meta
    days = {}
    for i in range(len(train)):
        s = str(meta.session.iloc[i])
        if not s.startswith("card:"):
            continue
        x = train[i][D.X_KEY[key]]
        x = (x.numpy() if hasattr(x, "numpy") else np.asarray(x)).astype(np.float64)
        if x.shape[1] != C:
            continue
        days.setdefault(s, []).append(x)
    order = sorted(days, key=_session_date)
    return days, order, held, smap, cfg


def channel_map(U, Wd, bd, We, be, ridge=1e-3):
    """Channel map G (C x C) with which layer e reproduces layer d on frames U [n, C, F], by ridge regression.
    Also returns its polar rotation Q and the relative residuals with the identity, Q and G.
    """
    n, Cc, F = U.shape
    Uf = U.reshape(n, Cc * F)
    H = Uf @ Wd.reshape(len(Wd), Cc * F).T + bd - be
    Wf = We.reshape(len(We), Cc * F)
    Cuu = (Uf.T @ Uf).reshape(Cc, F, Cc, F).transpose(1, 3, 0, 2)  # [f, g, a, b]
    Cww = (Wf.T @ Wf).reshape(Cc, F, Cc, F).transpose(1, 3, 0, 2)  # [f, g, c, d]
    Gram = np.zeros((Cc * Cc, Cc * Cc))
    for f in range(F):
        for g in range(F):
            Gram += np.kron(Cuu[f, g], Cww[f, g])  # [(a, c), (b, d)]
    Gram = 0.5 * (Gram + Gram.T)
    HW = (H @ Wf).reshape(n, Cc, F)  # sum_o H[n,o] We[o,c,f]
    rhs = np.tensordot(U, HW, axes=([0, 2], [0, 2])).reshape(-1)  # [a, c]
    lam = ridge * np.trace(Gram) / len(Gram)
    G = np.linalg.solve(Gram + lam * np.eye(len(Gram)), rhs).reshape(Cc, Cc)
    Uu, sv, Vt = np.linalg.svd(G)
    if np.linalg.det(Uu @ Vt) < 0:
        Uu[:, -1] *= -1
    Q = Uu @ Vt
    hh = float(np.sum(H**2))

    def resid(M):
        v = M.reshape(-1)
        return float(np.sqrt(max(v @ Gram @ v - 2 * v @ rhs + hh, 0.0) / hh))

    from scipy.linalg import logm

    A = np.real(logm(Q))
    A = 0.5 * (A - A.T)
    return {
        "G": G,
        "Q": Q,
        "A": A,
        "sv": sv,
        "resid_identity": resid(np.eye(Cc)),
        "resid_rotation": resid(Q),
        "resid_linear": resid(G),
    }


def drift(days, order, held, smap, decoder, F=8, hop=4):
    """Labelled drift between consecutive training days, through the stage-2 input layers."""
    import torch

    sd = torch.load(os.path.join(decoder, "best_per.pt"), map_location="cpu")["model"]
    W = lambda s: sd[f"encoder.embed.layers.{smap[s]}.weight"].double().numpy().reshape(256, C, F)
    bvec = lambda s: sd[f"encoder.embed.layers.{smap[s]}.bias"].double().numpy()
    trn = [s for s in order if s not in held]
    pairs, gens = [], []
    iu = np.triu_indices(C, 1)
    for e, d in zip(trn[:-1], trn[1:]):  # map day d's channels into day e's layer
        U = np.concatenate([np.lib.stride_tricks.sliding_window_view(x, F, axis=0)[::hop] for x in days[d]])
        r = channel_map(U, W(d), bvec(d), W(e), bvec(e))
        pairs.append(
            {
                "from": d,
                "to": e,
                "size_deg": float(np.degrees(np.linalg.norm(r["A"]))),
                "resid_identity": r["resid_identity"],
                "resid_rotation": r["resid_rotation"],
                "resid_linear": r["resid_linear"],
                "linear_singular_values": [float(r["sv"].min()), float(np.median(r["sv"])), float(r["sv"].max())],
            }
        )
        gens.append(math.sqrt(2) * r["A"][iu])
    return pairs, np.stack(gens)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument(
        "--decoder",
        default="checkpoints/ft_i6v_cellA_card_scratch_cardsplit_ms2_heldout_do0.4_s42_" "20261210_105519",
        help="stage-2 run: data settings, and its layers for drift",
    )
    ap.add_argument("--seg", type=int, default=64, help="Welch segment (bins of 20 ms)")
    ap.add_argument("--shrink", type=float, default=0.05)
    ap.add_argument("--ks", default="8,32,128,512")
    ap.add_argument("--out", default="logs/info/info.json")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    days, order, held, smap, cfg = load_days(args)
    trn = [s for s in order if s not in held]
    hel = [s for s in order if s in held]
    N = {s: int(sum(len(x) for x in days[s])) for s in order}
    print(
        f"{len(trn)} training days, {len(hel)} held-out days; bins per held-out day (train split, unlabelled): "
        f"median {int(np.median([N[s] for s in hel]))} (range {min(N[s] for s in hel)}-{max(N[s] for s in hel)})",
        flush=True,
    )
    out = {"args": vars(args), "training_days": trn, "held_out_days": hel, "bins": N}
    L = args.seg
    ks = [int(k) for k in args.ks.split(",")]
    rng = np.random.default_rng(0)
    basis = skew_basis(C)
    n_dir = len(basis)

    # drift subspace from the training days' labelled layers
    pairs, Gd = drift(days, order, held, smap, args.decoder)
    sizes = np.array([p["size_deg"] for p in pairs])
    _, sv, Vt_drift = np.linalg.svd(Gd, full_matrices=False)
    energy = np.cumsum(sv**2) / np.sum(sv**2)
    out["drift"] = {
        "pairs": pairs,
        "size_deg_median": float(np.median(sizes)),
        "size_deg_range": [float(sizes.min()), float(sizes.max())],
        "resid_median": {
            k: float(np.median([p[k] for p in pairs])) for k in ("resid_identity", "resid_rotation", "resid_linear")
        },
        "pca_energy": {k: float(energy[min(k, len(energy)) - 1]) for k in [1, 2, 4, 8, 16, 32]},
    }
    print(
        f"drift ({len(pairs)} consecutive training pairs, labelled layers): size median {np.median(sizes):.1f} deg "
        f"(range {sizes.min():.1f}-{sizes.max():.1f}); residual of day d's layer output: identity "
        f"{out['drift']['resid_median']['resid_identity']:.3f}, rotation {out['drift']['resid_median']['resid_rotation']:.3f}"
        f", linear {out['drift']['resid_median']['resid_linear']:.3f}; PCA energy "
        + ", ".join(f"k={k} {v:.2f}" for k, v in out["drift"]["pca_energy"].items()),
        flush=True,
    )

    for frame in ("raw", "zca"):
        tr = {s: (zca(days[s], args.shrink) if frame == "zca" else days[s]) for s in order}
        Sd = {}
        for s in order:
            Sd[s], _ = welch(tr[s], L, L // 2)
        S_ref = np.mean([Sd[s] for s in trn], axis=0)
        J = fisher(S_ref, L)
        ev, V = np.linalg.eigh(J)
        res = {
            "fisher_eig": {"min": float(ev.min()), "median": float(np.median(ev)), "max": float(ev.max())},
            "fisher_diag_median": float(np.median(np.diag(J))),
        }
        Nmed = int(np.median([N[s] for s in hel]))
        crb = {"full": crb_size_deg(J, Nmed)}
        for k in ks:
            top = V[:, ::-1][:, :k]
            rnd = [crb_size_deg(J, Nmed, np.linalg.qr(rng.normal(size=(n_dir, k)))[0]) for _ in range(5)]
            row = {"top_fisher": crb_size_deg(J, Nmed, top), "random_median": float(np.median(rnd))}
            if k <= Vt_drift.shape[0]:
                row["drift_pca"] = crb_size_deg(J, Nmed, Vt_drift[:k].T)
            crb[str(k)] = row
        res["crb_deg_at_median_day"] = crb
        res["N_median"] = Nmed
        # invariant test
        inv = {}
        spec = {s: inv_spectra(Sd[s]) for s in order}
        for s in order:
            ref_days = [t for t in trn if t != s]
            ref = inv_spectra(np.mean([Sd[t] for t in ref_days], axis=0))
            h1, _ = welch(tr[s][0::2], L, L // 2)
            h2, _ = welch(tr[s][1::2], L, L // 2)
            noise = inv_dist(inv_spectra(h1), inv_spectra(h2)) / 4
            inv[s] = {"held_out": s in held, "ratio": inv_dist(spec[s], ref) / max(noise, 1e-30)}
        res["invariant"] = inv
        rt = [v["ratio"] for s, v in inv.items() if not v["held_out"]]
        rh = [v["ratio"] for s, v in inv.items() if v["held_out"]]
        res["invariant_summary"] = {
            "training_median": float(np.median(rt)),
            "held_out_median": float(np.median(rh)),
            "training_range": [float(min(rt)), float(max(rt))],
            "held_out_range": [float(min(rh)), float(max(rh))],
        }
        out[frame] = res
        print(
            f"[{frame}] Fisher per bin: eigenvalues min {ev.min():.3g}, median {np.median(ev):.3g}, max "
            f"{ev.max():.3g}; CRB on ||log Q||_F at N = {Nmed} bins: full {crb['full']:.1f} deg; "
            + "; ".join(
                f"k={k}: top {crb[str(k)]['top_fisher']:.2f}, random {crb[str(k)]['random_median']:.2f}"
                + (f", drift {crb[str(k)]['drift_pca']:.2f}" if "drift_pca" in crb[str(k)] else "")
                for k in ks
            )
            + " deg",
            flush=True,
        )
        print(
            f"[{frame}] invariant test (distance / noise): training days median {np.median(rt):.1f} "
            f"(range {min(rt):.1f}-{max(rt):.1f}), held-out days median {np.median(rh):.1f} "
            f"(range {min(rh):.1f}-{max(rh):.1f})",
            flush=True,
        )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
