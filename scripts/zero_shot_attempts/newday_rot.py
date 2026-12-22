#!/usr/bin/env python
"""Rotate LeJEPA's own input layer for a new day into the decoder's frame, without labels (pre-registered).

  python scripts/zero_shot_attempts/newday_rot.py --out logs/rot/rot.json
  python scripts/zero_shot_attempts/newday_rot.py --selftest

LeJEPA's loss leaves the orientation of a day's layer free (Proposition 2), so it has to come from elsewhere:
  rot_data        (primary) Procrustes to the previous day's stage-2 layer, on the new day's unlabelled frames
  rot_weight      Procrustes between the layer weights
  dsreg           DSReg (Zheng et al. 2026): sparsest loadings on each layer, axes matched across days (Hungarian)
  control_random  rot_data applied to a random layer instead of LeJEPA's
  prev, own       the previous day's stage-2 layer, and LeJEPA's layer as it is
  recenter<k>     previous day's layer, outputs recentred and whitened/coloured in its top-k principal subspace
  wp<k>           recenter<k> plus a rotation from Wasserstein-Procrustes (Grave et al. 2019)

The gate runs the same maps between known days, where they should cost little.
Held-out labels are only used for scoring; test is never read.
"""

import argparse
import json
import math
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.chdir(ROOT)

S1 = "checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt"
DECODERS = (
    "card_anchored_swap=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_"
    "20261211_101319,"
    "card_anchored=checkpoints/ft_i6v_cellC_card_anchored_cardsplit_ms2_heldout_do0.4_s42_20261210_190441,"
    "card_swap=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238,"
    "card_scratch=checkpoints/ft_i6v_cellA_card_scratch_cardsplit_ms2_heldout_do0.4_s42_20261210_105519"
)
ARMS = ("prev", "own", "rot_data", "rot_weight", "dsreg", "control_random")


def procrustes(src, dst):
    """Orthogonal T (d x d) minimising ||src T - dst||_F, rows are samples."""
    u, _, vt = torch.linalg.svd(src.T @ dst)
    return u @ vt


def sym_pow(S, p, eps):
    w, V = torch.linalg.eigh(S)
    w = w.clamp_min(eps)
    return (V * w.pow(p)) @ V.T


def sparse_rotation(B, steps=400, lr=0.01, starts=3, seed=0):
    """R in O(d) minimising ||R B||_1 for loadings B (d x p). Returns R and the loss."""
    d = B.size(0)
    Bn = B / B.norm()
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = (None, float("inf"))
    for k in range(starts):
        R0 = (
            torch.eye(d, dtype=B.dtype, device=B.device)
            if k == 0
            else torch.linalg.qr(torch.randn(d, d, generator=g, dtype=B.dtype).to(B.device))[0]
        )
        S = torch.zeros(d, d, dtype=B.dtype, device=B.device, requires_grad=True)
        opt = torch.optim.Adam([S], lr=lr)
        for _ in range(steps):
            loss = (torch.linalg.matrix_exp(S - S.T) @ R0 @ Bn).abs().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            R = torch.linalg.matrix_exp(S - S.T) @ R0
            loss = float((R @ Bn).abs().sum())
        if loss < best[1]:
            best = (R.detach(), loss)
    return best


def canon(W, b, f, steps, seed):
    """DSReg's canonical frame of a linear layer u = f W^T + b on frames f (n x p)."""
    u = f @ W.T + b
    mu = u.mean(0)
    S = torch.cov((u - mu).T)
    eps = 1e-6 * float(torch.diagonal(S).mean())
    Sm, Sp = sym_pow(S, -0.5, eps), sym_pow(S, 0.5, eps)
    z = (u - mu) @ Sm
    B = torch.linalg.lstsq(z, f - f.mean(0)).solution  # d x p: how the frames depend on the whitened axes
    R, loss = sparse_rotation(B, steps=steps, seed=seed)
    return {"mu": mu, "Sm": Sm, "Sp": Sp, "R": R, "load": R @ B, "l1": loss}


def match(load_own, load_ref):
    """Signed permutation P with c_own @ P ~ c_ref, from the axes' loadings."""
    a = load_own - load_own.mean(1, keepdim=True)
    r = load_ref - load_ref.mean(1, keepdim=True)
    a = a / (a.norm(dim=1, keepdim=True) + 1e-12)
    r = r / (r.norm(dim=1, keepdim=True) + 1e-12)
    C = (a @ r.T).cpu().numpy()
    i, j = linear_sum_assignment(-np.abs(C))
    P = torch.zeros(C.shape, dtype=load_own.dtype, device=load_own.device)
    P[torch.as_tensor(i), torch.as_tensor(j)] = torch.as_tensor(
        np.sign(C[i, j]), dtype=load_own.dtype, device=load_own.device
    )
    return P, float(np.abs(C[i, j]).mean())


def polar(M):
    u, _, vt = torch.linalg.svd(M)
    return u @ vt


def sinkhorn_log(C, eps, iters=80):
    """Entropic OT coupling between uniform weights, log domain."""
    n, m = C.shape
    la, lb = -math.log(n), -math.log(m)
    f, g = torch.zeros(n, dtype=C.dtype, device=C.device), torch.zeros(m, dtype=C.dtype, device=C.device)
    for _ in range(iters):
        f = eps * (la - torch.logsumexp((g[None] - C) / eps, 1))
        g = eps * (lb - torch.logsumexp((f[:, None] - C) / eps, 0))
    return torch.exp((f[:, None] + g[None] - C) / eps)


def wp_map(un, ur, k, rotate=True, n_frames=4096, alt=20, eps_rel=0.05, seed=0):
    """Map new-day outputs un (n x d) onto reference outputs ur (m x d) in ur's top-k principal subspace.
    Returns G (d x d), mu_n, mu_r, info; mapped = (u - mu_n) G + mu_r.
    """
    d = un.size(1)
    mu_n, mu_r = un.mean(0), ur.mean(0)
    w, V = torch.linalg.eigh(torch.cov((ur - mu_r).T))
    P = V[:, -k:]
    an, ar = (un - mu_n) @ P, (ur - mu_r) @ P
    Cn, Cr = torch.cov(an.T), torch.cov(ar.T)
    eps = 1e-6 * float(torch.diagonal(Cr).mean())
    Wn, Wr, Sr = sym_pow(Cn, -0.5, eps), sym_pow(Cr, -0.5, eps), sym_pow(Cr, 0.5, eps)
    Q = torch.eye(k, dtype=un.dtype, device=un.device)
    info = {"k": k, "var_share_ref": float(w[-k:].sum() / w.sum())}
    if rotate:
        g = torch.Generator().manual_seed(seed)
        xi = torch.randperm(an.size(0), generator=g)[:n_frames].to(un.device)
        zi = torch.randperm(ar.size(0), generator=g)[:n_frames].to(un.device)
        X, Z = an[xi] @ Wn, ar[zi] @ Wr

        def cost(Qm):
            Cst = torch.cdist(X @ Qm, Z) ** 2
            Pm = sinkhorn_log(Cst, eps_rel * float(Cst.mean()))
            return Pm, float((Pm * Cst).sum())

        _, c0 = cost(Q)
        for _ in range(alt):
            Pm, _ = cost(Q)
            Q = polar(X.T @ Pm @ Z)
        _, c1 = cost(Q)
        info.update(
            {
                "ot_cost_identity": c0,
                "ot_cost_final": c1,
                "rotation_dist": float((Q - torch.eye(k, dtype=Q.dtype, device=Q.device)).norm() / math.sqrt(2 * k)),
            }
        )
    G = torch.eye(d, dtype=un.dtype, device=un.device) - P @ P.T + P @ (Wn @ Q @ Sr) @ P.T
    return G, mu_n, mu_r, info


def layer_rot(W, b, Tt):
    """u T for u = f W^T + b -> (W', b')."""
    return Tt.T @ W, b @ Tt


def layer_affine(W, b, G, mu_o, mu_r):
    """(u - mu_o) G + mu_r for u = f W^T + b -> (W', b')."""
    return G.T @ W, (b - mu_o) @ G + mu_r


def dsreg_map(Wo, bo, fo, Wr, br, fr, steps, seed):
    co, cr = canon(Wo, bo, fo, steps, seed), canon(Wr, br, fr, steps, seed + 1)
    P, mcorr = match(co["load"], cr["load"])
    G = co["Sm"] @ co["R"].T @ P @ cr["R"] @ cr["Sp"]
    W, b = layer_affine(Wo, bo, G, co["mu"], cr["mu"])
    return W, b, {"match_mean_abs_corr": mcorr, "l1_own": co["l1"], "l1_ref": cr["l1"]}


def selftest():
    """Check the closed forms and DSReg on a synthetic layer pair."""
    torch.manual_seed(0)
    dd = torch.float64
    n, p, d = 4000, 48, 12
    z = torch.randn(n, d, dtype=dd)
    L = torch.zeros(d, p, dtype=dd)  # sparse footprints
    for k in range(d):
        L[k, torch.randperm(p)[:8]] = torch.randn(8, dtype=dd)
    f = z @ L + 0.05 * torch.randn(n, p, dtype=dd)
    Wr = torch.linalg.lstsq(f, z).solution.T  # reference layer: f -> z
    br = torch.zeros(d, dtype=dd)
    Q = torch.linalg.qr(torch.randn(d, d, dtype=dd))[0]
    Wo, bo = Q @ Wr, torch.randn(d, dtype=dd) * 0.0  # own layer = the reference, rotated
    ur = f @ Wr.T + br
    Tt = procrustes(f @ Wo.T + bo, ur)
    W1, b1 = layer_rot(Wo, bo, Tt)
    e1 = float(((f @ W1.T + b1) - ur).norm() / ur.norm())
    A_o, A_r = torch.cat([Wo, bo[:, None]], 1), torch.cat([Wr, br[:, None]], 1)
    W2, b2 = layer_rot(Wo, bo, procrustes(A_o.T, A_r.T))
    e2 = float(((f @ W2.T + b2) - ur).norm() / ur.norm())
    W3, b3, info = dsreg_map(Wo, bo, f, Wr, br, f, steps=600, seed=0)
    e3 = float(((f @ W3.T + b3) - ur).norm() / ur.norm())
    G = torch.randn(d, d, dtype=dd)
    mo, mr = torch.randn(d, dtype=dd), torch.randn(d, dtype=dd)
    W4, b4 = layer_affine(Wo, bo, G, mo, mr)
    e4 = float(((f @ W4.T + b4) - ((f @ Wo.T + bo - mo) @ G + mr)).abs().max())
    print(
        f"selftest: rot_data rel err {e1:.2e} | rot_weight {e2:.2e} | dsreg {e3:.3f} (match |corr| "
        f"{info['match_mean_abs_corr']:.3f}) | affine fold {e4:.1e}"
    )
    # wp: 40 clusters with Zipf weights, an unknown linear change, 8 noise dimensions
    g = torch.Generator().manual_seed(1)
    kk, C = 16, 40
    mu = torch.randn(C, kk, generator=g, dtype=dd) * 1.5
    wts = 1.0 / torch.arange(1, C + 1, dtype=dd) ** 0.8

    def samp(m_):
        c = torch.multinomial(wts / wts.sum(), m_, replacement=True, generator=g)
        z_ = mu[c] + torch.randn(m_, kk, generator=g, dtype=dd)
        return torch.cat([z_, 0.1 * torch.randn(m_, 8, generator=g, dtype=dd)], 1), c

    zr, _ = samp(3000)
    zn, cn = samp(3000)
    A = torch.eye(kk + 8, dtype=dd) + 0.8 * torch.randn(kk + 8, kk + 8, generator=g, dtype=dd) / math.sqrt(kk)
    un = zn @ A + 0.3

    def acc(u):
        return float((torch.cdist(u[:, :kk], mu).argmin(1) == cn).double().mean())

    G0, m0, m1, _ = wp_map(un, zr, kk, rotate=False, n_frames=2000)
    G1, m0, m1, inf1 = wp_map(un, zr, kk, rotate=True, n_frames=2000)
    a_prev, a_rec, a_wp, a_true = acc(un), acc((un - m0) @ G0 + m1), acc((un - m0) @ G1 + m1), acc(zn)
    print(
        f"selftest wp: frame accuracy prev {a_prev:.3f} | recenter {a_rec:.3f} | wp {a_wp:.3f} | true {a_true:.3f} "
        f"(OT cost {inf1['ot_cost_identity']:.2f} -> {inf1['ot_cost_final']:.2f})"
    )
    ok = (
        e1 < 1e-6
        and e2 < 1e-6
        and e3 < 0.1
        and e4 < 1e-9
        and (a_wp - max(a_prev, a_rec)) >= 0.5 * (a_true - max(a_prev, a_rec))
    )  # closes half the gap
    print("selftest", "ok" if ok else "FAILED")
    return ok


class _Double(dict):
    def __getitem__(self, k):
        return dict.__getitem__(self, k).double()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s1", default=S1)
    ap.add_argument("--decoders", default=DECODERS, help="name=stage-2 run dir, comma list (the first is primary)")
    ap.add_argument("--dsreg-steps", type=int, default=400)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-flip", type=int, default=10000)
    ap.add_argument("--max-trials", type=int, default=0, help="smoke test: cap trials per day (0 = all)")
    ap.add_argument(
        "--arms", default=",".join(ARMS), help="held-out arms to score (prev only = a plain zero-shot readout)"
    )
    ap.add_argument("--skip-gate", action="store_true", help="no known-day gate")
    ap.add_argument(
        "--gate-arms",
        default="own_layer,rot_data,dsreg",
        help="known-day gate arms (own_layer, rot_data, dsreg, wp<k>, recenter<k>)",
    )
    ap.add_argument("--wp-frames", type=int, default=4096, help="frames per day for the OT coupling (wp<k>)")
    ap.add_argument("--wp-alt", type=int, default=20, help="OT / Procrustes alternations (wp<k>)")
    ap.add_argument("--wp-eps", type=float, default=0.05, help="entropic regularisation / mean cost (wp<k>)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    if not args.out:
        raise SystemExit("--out is required")
    arms_run = [a_ for a_ in ARMS if a_ in args.arms.split(",")] + [
        a_ for a_ in args.arms.split(",") if re.fullmatch(r"(wp|recenter)\d+", a_)
    ]
    if "prev" not in arms_run:
        raise SystemExit("--arms must include prev (the baseline every arm is tested against)")

    import src.data.datasets as D
    from src.models.jepa.jepa import JEPAConfig, RegionJEPA
    from scripts.core.finetune_ctc import (
        ARCH_KEYS,
        REGION_KEY,
        Labelled,
        _session_date,
        build_samba_cfg,
        make_model,
        session_input_layers,
    )
    from scripts.zero_shot.newday_align import batch, evaluate, features
    from scripts.zero_shot.newday_ens import paired

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decs = [tuple(v.split("=", 1)) for v in args.decoders.split(",") if v.strip()]
    cfgs = {n: json.load(open(os.path.join(d, "run_config.json")))["args"] for n, d in decs}
    a = cfgs[decs[0][0]]
    held = [s.strip() for s in (a.get("exclude_sessions") or "").split(",") if s.strip()]
    for n, c in cfgs.items():
        same = {k: c.get(k) for k in ("exclude_sessions", "region", "protocol", "tasks", "splits_csv", "smooth_sigma")}
        if same != {k: a.get(k) for k in same} or (c.get("unlabelled_sessions") or ""):
            raise SystemExit(f"{n}: held-out days or data differ from {decs[0][0]}")
    s1 = json.load(open(os.path.join(os.path.dirname(args.s1), "run_config.json")))["args"]
    held_s1 = {x.strip() for x in (s1.get("ctc_exclude_sessions") or "").split(",") if x.strip()}
    if not set(held) <= held_s1 or not str(s1.get("exclude_texts_file") or "").endswith("card_t15_evaltexts.txt"):
        raise SystemExit("stage 1 must exclude every held-out day's labels and the Card eval texts")
    key = REGION_KEY[a["region"]]
    fkw = dict(
        cache_dir=a["cache_dir"],
        splits_csv=a["splits_csv"],
        regions=(key,),
        protocol=a["protocol"],
        tasks=tuple(t for t in a["tasks"].split(",") if t),
    )
    train = Labelled(D.FinetuneDataset("train", **fkw), a.get("smooth_sigma") or 0.0)
    ev = Labelled(D.FinetuneDataset("val", **fkw), a.get("smooth_sigma") or 0.0)
    smap = json.load(open(Path(a["splits_csv"]).parent / "session_map.json"))
    counts = D.session_channel_counts(a["cache_dir"], a["splits_csv"], key)
    part = train.ds.meta.groupby("session").participant.first().to_dict()

    def earlier_labelled(s):
        cands = [
            t
            for t in smap
            if t not in held
            and t.split(":")[0] == s.split(":")[0]
            and part.get(t) == part.get(s)
            and _session_date(t)
            and _session_date(s)
            and counts[smap[t]] == counts[smap[s]]
            and _session_date(t) < _session_date(s)
        ]
        return max(cands, key=_session_date) if cands else None

    prev = {s: earlier_labelled(s) for s in held}
    if any(v is None for v in prev.values()):
        raise SystemExit(f"no earlier labelled day for {[s for s, v in prev.items() if v is None]}")
    if set(prev.values()) & held_s1:
        raise SystemExit("a previous day's labels were hidden from stage 1")
    pprev = {p: earlier_labelled(p) for p in sorted(set(prev.values()))}
    gate_days = [p for p, q in pprev.items() if q is not None]
    need = set(held) | set(prev.values()) | {q for q in pprev.values() if q}

    def trials(ds, s):
        idx = [i for i in range(len(ds)) if ds.ds.meta.session.iloc[i] == s]
        return idx[: args.max_trials] if args.max_trials else idx

    tr = {s: trials(train, s) for s in need}
    ev_held = [i for i in range(len(ev)) if ev.ds.meta.session.iloc[i] in held]
    ev_gate = [i for i in range(len(ev)) if ev.ds.meta.session.iloc[i] in gate_days]
    if args.max_trials:

        def few(ix):  # smoke test: 3 sentences per day
            seen = {}
            return [
                i
                for i in ix
                if seen.setdefault(ev.ds.meta.session.iloc[i], []).append(i)
                or len(seen[ev.ds.meta.session.iloc[i]]) <= 3
            ]

        ev_held, ev_gate = few(ev_held), few(ev_gate)
    print(
        f"held-out days {held}\nprevious {prev}\ngate pairs {pprev}\nunlabelled train trials "
        f"{ {s: len(v) for s, v in tr.items()} }\nval sentences held {len(ev_held)}, gate {len(ev_gate)}",
        flush=True,
    )

    # LeJEPA's own layers for the held-out days
    ck = torch.load(args.s1, map_location="cpu", weights_only=False)
    cfg = build_samba_cfg()
    diff = {k: (ck["cfg"].get(k), getattr(cfg, k)) for k in ARCH_KEYS if ck["cfg"].get(k) != getattr(cfg, k)}
    if diff or list(ck["channel_counts"]) != list(counts):
        raise SystemExit(f"architecture or session map differs from the checkpoint: {diff}")
    fields = JEPAConfig.__dataclass_fields__
    jc = {k: v for k, v in ck["jepa_cfg"].items() if k in fields and v is not None}
    jc["pred_depths"] = tuple(jc.get("pred_depths", ()))
    jepa = RegionJEPA(a["region"], counts, cfg, JEPAConfig(**jc))
    jepa.load_state_dict(ck["model"], strict=True)
    del ck
    _, j_mod = session_input_layers(jepa.encoder, len(smap))
    jlay = (lambda sid: j_mod[sid]) if isinstance(j_mod, torch.nn.ModuleList) else (lambda sid: j_mod[str(sid)])
    own = {
        s: (jlay(smap[s]).weight.detach().double().to(device), jlay(smap[s]).bias.detach().double().to(device))
        for s in held
    }
    del jepa
    torch.manual_seed(0)
    rnd = torch.nn.Linear(own[held[0]][0].size(1), own[held[0]][0].size(0))
    rand_layer = (rnd.weight.detach().double().to(device), rnd.bias.detach().double().to(device))

    out = {"s1": args.s1, "held": held, "prev": prev, "gate_pairs": pprev, "decoders": dict(decs), "runs": {}}
    for n, dpath in decs:
        m = make_model(cfgs[n], build_samba_cfg(), counts)
        m.load_state_dict(torch.load(os.path.join(dpath, "best_per.pt"), map_location="cpu")["model"])
        m.to(device).eval()
        for prm in m.parameters():
            prm.requires_grad_(False)
        _, s_mod = session_input_layers(m.encoder, len(smap))
        lay = (
            (lambda sid, s_mod=s_mod: s_mod[sid])
            if isinstance(s_mod, torch.nn.ModuleList)
            else (lambda sid, s_mod=s_mod: s_mod[str(sid)])
        )
        orig = {
            s: (lay(smap[s]).weight.detach().double().clone(), lay(smap[s]).bias.detach().double().clone())
            for s in need
        }
        res = {"own_vs_decoder_held_layer_max_abs_diff": max(float((own[s][0] - orig[s][0]).abs().max()) for s in held)}

        @torch.no_grad()
        def frames(s):
            """Valid input frames of day s, as this decoder's session layer sees them."""
            mod, got, rows = lay(smap[s]), [], []
            hk = mod.register_forward_hook(lambda _m, inp, _o: got.append(inp[0].detach()))
            try:
                for k in range(0, len(tr[s]), 8):
                    got.clear()
                    x, lengths, sid, _ = batch(train, tr[s][k : k + 8], key, device)
                    _, flen = features(m, x.transpose(1, 2).contiguous(), lengths, sid)
                    u = got[0]
                    for i in range(u.size(0)):
                        rows.append(u[i, : int(flen[i])].float())
            finally:
                hk.remove()
            return torch.cat(rows)

        def set_layer(s, W, b):
            with torch.no_grad():
                lay(smap[s]).weight.copy_(W.to(lay(smap[s]).weight.dtype))
                lay(smap[s]).bias.copy_(b.to(lay(smap[s]).bias.dtype))

        def restore():
            for s in need:
                set_layer(s, *orig[s])

        fit_arms = set(arms_run) - {"prev", "own"}
        F = _Double(
            {s: frames(s) for s in need} if (fit_arms or not args.skip_gate) else {}
        )  # stored as float32, used as float64
        res["frames"] = {s: int(v.size(0)) for s, v in F.items()}

        # gate: known days mapped into their previous day's frame
        gate = {}

        def wp_arm(arm, Wo, bo, fo, Wr, br, fr):
            kind, k = re.fullmatch(r"(wp|recenter)(\d+)", arm).groups()
            G, mu_o, mu_r, inf = wp_map(
                fo @ Wo.T + bo,
                fr @ Wr.T + br,
                int(k),
                rotate=kind == "wp",
                n_frames=args.wp_frames,
                alt=args.wp_alt,
                eps_rel=args.wp_eps,
            )
            return (*layer_affine(Wo, bo, G, mu_o, mu_r), inf)

        gate_arms = [a_ for a_ in args.gate_arms.split(",") if a_]
        if gate_arms and gate_arms[0] != "own_layer":
            raise SystemExit("--gate-arms must start with own_layer (the reference every gate arm is scored against)")
        for arm in (() if args.skip_gate else gate_arms):
            restore()
            info = {}
            for p in gate_days:
                q = pprev[p]
                Wo, bo = orig[p]
                Wr, br = orig[q]
                if arm == "rot_data":
                    W, b = layer_rot(Wo, bo, procrustes(F[p] @ Wo.T + bo, F[p] @ Wr.T + br))
                elif arm == "dsreg":
                    W, b, info[p] = dsreg_map(Wo, bo, F[p], Wr, br, F[q], args.dsreg_steps, 0)
                elif re.fullmatch(r"(wp|recenter)\d+", arm):
                    W, b, info[p] = wp_arm(arm, Wo, bo, F[p], Wr, br, F[q])
                else:
                    W, b = Wo, bo
                set_layer(p, W, b)
            r = evaluate(
                m,
                lambda x, _s: x,
                ev,
                ev_gate,
                [str(ev.ds.meta.session.iloc[i]) for i in ev_gate],
                [str(ev.ds.task[i]) for i in ev_gate],
                key,
                device,
                args.n_perm,
                gate_days,
            )
            r["info"] = info
            gate[arm] = r
            print(
                f"{n:18s} gate {arm:9s} PER {r['per']:5.1f} | wrong {r['wrong_sentence_per']:5.1f} | "
                f"len {r['len_ratio']:.2f}",
                flush=True,
            )
        for arm in (() if args.skip_gate else gate_arms[1:]):
            gate[arm]["cost_vs_own_layer"] = gate[arm]["per"] - gate["own_layer"]["per"]
        res["gate"] = gate

        # held-out days
        arms = {}
        days = [str(ev.ds.meta.session.iloc[i]) for i in ev_held]
        tasks = [str(ev.ds.task[i]) for i in ev_held]
        for arm in arms_run:
            restore()
            info = {}
            for s in held:
                Wp, bp = orig[prev[s]]
                Wo, bo = rand_layer if arm == "control_random" else own[s]
                if arm == "prev":
                    W, b = Wp, bp
                elif arm == "own":
                    W, b = Wo, bo
                elif arm in ("rot_data", "control_random"):
                    W, b = layer_rot(Wo, bo, procrustes(F[s] @ Wo.T + bo, F[s] @ Wp.T + bp))
                elif re.fullmatch(r"(wp|recenter)\d+", arm):
                    W, b, info[s] = wp_arm(arm, Wp, bp, F[s], Wp, bp, F[prev[s]])
                elif arm == "rot_weight":
                    A_o, A_p = torch.cat([Wo, bo[:, None]], 1), torch.cat([Wp, bp[:, None]], 1)
                    W, b = layer_rot(Wo, bo, procrustes(A_o.T, A_p.T))
                else:
                    W, b, info[s] = dsreg_map(Wo, bo, F[s], Wp, bp, F[prev[s]], args.dsreg_steps, 0)
                set_layer(s, W, b)
            r = evaluate(m, lambda x, _s: x, ev, ev_held, days, tasks, key, device, args.n_perm, held)
            r["info"] = info
            arms[arm] = r
            print(
                f"{n:18s} held {arm:14s} PER {r['per']:5.1f} | wrong {r['wrong_sentence_per']:5.1f} | "
                f"p {r['p_value']:.4f} | len {r['len_ratio']:.2f}",
                flush=True,
            )
        for arm in arms_run[1:]:
            arms[arm]["vs_prev"] = paired(
                arms["prev"]["errors"], arms[arm]["errors"], arms["prev"]["ref_lens"], days, args.n_flip
            )
            print(
                f"{n:18s} {arm:14s} vs prev: gain {arms[arm]['vs_prev']['gain']:+.2f}, "
                f"p {arms[arm]['vs_prev']['p_value']:.4f}",
                flush=True,
            )
        if {"rot_data", "control_random"} <= set(arms_run):
            arms["rot_data"]["vs_control_random"] = paired(
                arms["control_random"]["errors"],
                arms["rot_data"]["errors"],
                arms["prev"]["ref_lens"],
                days,
                args.n_flip,
            )
        res["held"] = arms
        out["held_days"] = days
        restore()
        out["runs"][n] = res
        del m
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    pr = decs[0][0]
    h = out["runs"][pr]["held"]
    if "rot_data" not in h or args.skip_gate:
        print("->", args.out)
        return
    met = h["rot_data"]["per"] <= h["prev"]["per"] - 1 and h["rot_data"]["vs_prev"]["p_value"] < 0.01
    print(
        f"{pr}: rot_data {h['rot_data']['per']:.1f} vs prev {h['prev']['per']:.1f} "
        f"(gain {h['rot_data']['vs_prev']['gain']:+.2f}, p {h['rot_data']['vs_prev']['p_value']:.4f}) -> primary "
        f"{'met' if met else 'not met'}; gate costs rot_data {out['runs'][pr]['gate']['rot_data']['cost_vs_own_layer']:+.1f}, "
        f"dsreg {out['runs'][pr]['gate']['dsreg']['cost_vs_own_layer']:+.1f}"
    )
    print("->", args.out)


if __name__ == "__main__":
    main()
