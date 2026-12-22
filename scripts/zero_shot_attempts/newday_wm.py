#!/usr/bin/env python
"""Align a new day with the prediction loss of the frozen stage-1 model (pre-registered).

  python scripts/zero_shot_attempts/newday_wm.py --mode gate --out logs/wm_align/gate.json
  python scripts/zero_shot_attempts/newday_wm.py --mode align --loss pred --out logs/wm_align/align_pred.json

SIGReg is blind to rotations of the embedding, but a trained predictor generally is not, so its loss could fix the
frame of a new day (Proposition 3). Maps act on the 64 input channels, x -> x M + b, so one fit serves every decoder.

  gate   known days: apply a random rotation Q, refit M = Q A from A = I with each loss (full, pred, sigreg, ...).
         Reports the loss at I and Q, the residual |Q A - I| / |Q - I|, and each decoder's PER.
  align  held-out days: fit M on the unlabelled training trials through the previous day's stage-1 layer, score
         with the previous day's stage-2 layer, paired sign-flip test against the start.
Held-out labels are only used for scoring; test is never read.
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.chdir(ROOT)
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
from scripts.zero_shot.newday_align import DayMaps, batch, evaluate, fmt
from scripts.zero_shot.newday_ens import paired
from scripts.zero_shot_attempts.newday_s1 import crop, small_rotation

S1 = "checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt"
DECODERS = (
    "card_swap=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238,"
    "card_anchored_swap=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_"
    "20261211_101319,"
    "card_scratch=checkpoints/ft_i6v_cellA_card_scratch_cardsplit_ms2_heldout_do0.4_s42_20261210_105519,"
    "card_anchored=checkpoints/ft_i6v_cellC_card_anchored_cardsplit_ms2_heldout_do0.4_s42_20261210_190441"
)
LAMB = {"pred": 0.0, "sigreg": 1.0, "recon": 0.0}  # full uses the checkpoint's own lamb
VARIANTS = ("full", "pred", "sigreg", "pred_orth", "sigreg_orth", "recon_orth")  # *_orth: rotation only
# recon: the stage-1 reconstruction of the masked frames in input space, on its own.
# Under an orthogonal map its minimum is within the predictor's excess risk
# of the true frame.


class Maps(torch.nn.Module):
    """x -> x (Q A) + b per day, with Q fixed and A, b trained from the identity.
    orth: A = exp(S - S^T) and b = 0, so a prediction-only loss cannot shrink the input (added to the
    pre-registration as an amendment).
    """

    def __init__(self, n, C, Q=None, orth=False, basis=None):
        super().__init__()
        self.orth = orth
        if basis is None:
            self.register_buffer("basis", None)
        if basis is not None:  # restricted family: A = exp(sum_i c_i B_i)
            if not orth:
                raise ValueError("a family needs a rotation-only map")
            self.register_buffer("basis", basis.clone())
            self.c = torch.nn.Parameter(torch.zeros(n, basis.size(0)))
            self.register_buffer("b", torch.zeros(n, C))
        elif orth:
            self.S = torch.nn.Parameter(torch.zeros(n, C, C))
            self.register_buffer("b", torch.zeros(n, C))
        else:
            self.A_ = torch.nn.Parameter(torch.eye(C).repeat(n, 1, 1))
            self.b = torch.nn.Parameter(torch.zeros(n, C))
        self.register_buffer("Q", torch.eye(C).repeat(n, 1, 1) if Q is None else Q.clone())

    @property
    def A(self):
        if self.basis is not None:
            return torch.linalg.matrix_exp(torch.einsum("nk,kij->nij", self.c, self.basis))
        return torch.linalg.matrix_exp(self.S - self.S.transpose(1, 2)) if self.orth else self.A_

    def params(self):
        if self.basis is not None:
            return [self.c]
        return [self.S] if self.orth else [self.A_, self.b]

    def M(self, k):
        return self.Q[k] @ self.A[k]

    @torch.no_grad()
    def residual(self):
        eye = torch.eye(self.A.size(1), device=self.A.device)
        r = [float((self.M(k) - eye).norm() / (self.Q[k] - eye).norm().clamp(min=1e-12)) for k in range(self.A.size(0))]
        return float(np.mean(r)), r

    @torch.no_grad()
    def dA(self):
        eye = torch.eye(self.A.size(1), device=self.A.device)
        return float((self.A - eye).norm() / math.sqrt(self.A.size(0)))


def to_daymaps(sids, C, Ms, bs, device):
    dm = DayMaps(sids, C).to(device)
    for s, M, b in zip(sids, Ms, bs):
        dm.set(s, M.detach().cpu(), b.detach().cpu())
    return dm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["gate", "align"], required=True)
    ap.add_argument("--s1", default=S1, help="stage-1 checkpoint (its loss is the aligner)")
    ap.add_argument("--decoders", default=DECODERS, help="name=stage-2 run dir, comma list (the first is primary)")
    ap.add_argument("--losses", default="full,pred,sigreg,pred_orth,sigreg_orth", help="gate: loss variants")
    ap.add_argument("--loss", default="full", choices=list(VARIANTS), help="align: loss variant")
    ap.add_argument("--angles", default="0.3,1.0", help="gate: rotation angles (S ~ N(0, ang^2 / C), Q = exp(S - S^T))")
    ap.add_argument("--steps", type=int, default=None, help="refit steps (gate 300, align 600)")
    ap.add_argument(
        "--family", default=None, help="npz with an orthonormal skew 'basis' [K, C, C] that restricts the *_orth maps"
    )
    ap.add_argument("--family-k", type=int, default=0)
    ap.add_argument(
        "--family-sizes",
        default="",
        help="gate with --family: rotation sizes in degrees, inside the family (replaces --angles)",
    )
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16, help="unlabelled trials per day and step")
    ap.add_argument("--max-bins", type=int, default=600, help="crop, as stage 1")
    ap.add_argument("--tokens", type=int, default=4096, help="SIGReg tokens per day and step (as newday_s1.py)")
    ap.add_argument("--eval-every", type=int, default=100, help="align: trace of the primary decoder")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    steps = args.steps or (300 if args.mode == "gate" else 600)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decs = [tuple(v.split("=", 1)) for v in args.decoders.split(",") if v.strip()]
    basis = None
    if args.family:
        B = np.load(args.family)["basis"][: args.family_k]
        if args.family_k < 1 or len(B) < args.family_k:
            raise SystemExit("--family-k must be between 1 and the basis size")
        if not np.allclose(B, -B.transpose(0, 2, 1), atol=1e-6):
            raise SystemExit("the family basis must be skew-symmetric")
        basis = torch.tensor(B, dtype=torch.float32, device=device)
        print(f"restricted family: {args.family}, k = {args.family_k}", flush=True)

    # held-out days and their previous labelled days; every decoder must agree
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
    prev = {}
    for s in held:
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
        if not cands:
            raise SystemExit(f"{s}: no earlier labelled day")
        prev[s] = max(cands, key=_session_date)
        if prev[s] in held_s1:
            raise SystemExit(f"{prev[s]}: its labels were hidden from stage 1")
    days_fit = held if args.mode == "align" else sorted(set(prev.values()))
    tr = {s: [i for i in range(len(train)) if train.ds.meta.session.iloc[i] == s] for s in days_fit}
    ev_idx = [i for i in range(len(ev)) if ev.ds.meta.session.iloc[i] in days_fit]
    ev_days = [str(ev.ds.meta.session.iloc[i]) for i in ev_idx]
    ev_tasks = [str(ev.ds.task[i]) for i in ev_idx]
    print(
        f"mode {args.mode}; fitted days {days_fit}; previous days {prev}; unlabelled train trials "
        f"{ {s: len(v) for s, v in tr.items()} }; val sentences {len(ev_idx)}",
        flush=True,
    )

    # the frozen stage-1 model gives the loss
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
    jepa.jcfg.recon_weight = 0.0  # no session-specific reconstruction heads
    pred_weight0 = float(jepa.jcfg.pred_weight)
    jepa.sigreg.max_tokens = args.tokens
    lamb_full = float(jepa.jcfg.lamb)
    jepa.to(device).eval()
    for p in jepa.parameters():
        p.requires_grad_(False)
    print(
        f"stage 1 {args.s1}: lamb {lamb_full}, pred_weight {jepa.jcfg.pred_weight}, pred_depths "
        f"{jepa.jcfg.pred_depths}, stop_grad {jepa.jcfg.stop_grad}, mv_weight {jepa.jcfg.mv_weight}",
        flush=True,
    )

    # the stage-2 decoders score the result
    models = {}
    for n, d in decs:
        m = make_model(cfgs[n], build_samba_cfg(), counts)
        m.load_state_dict(torch.load(os.path.join(d, "best_per.pt"), map_location="cpu")["model"])
        _, s_mod = session_input_layers(m.encoder, len(smap))
        lay = (
            (lambda sid, s_mod=s_mod: s_mod[sid])
            if isinstance(s_mod, torch.nn.ModuleList)
            else (lambda sid, s_mod=s_mod: s_mod[str(sid)])
        )
        for s in held:
            lay(smap[s]).load_state_dict(lay(smap[prev[s]]).state_dict())
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models[n] = m
    primary = decs[0][0]

    sids = [smap[s] for s in days_fit]
    C = counts[sids[0]]
    if any(counts[x] != C for x in sids):
        raise SystemExit("fitted days differ in channel count")

    def score(maps, n_perm=None, which=None):
        dm = to_daymaps(sids, C, [maps.M(k) for k in range(len(sids))], list(maps.b), device)
        return {
            n: evaluate(models[n], dm, ev, ev_idx, ev_days, ev_tasks, key, device, n_perm or args.n_perm, days_fit)
            for n in (which or models)
        }

    def jepa_loss(maps, k, s, x, lengths, sid, variant):
        v = variant.replace("_orth", "")
        jepa.jcfg.lamb = lamb_full if v == "full" else LAMB[v]
        jepa.jcfg.pred_weight, jepa.jcfg.recon_weight = (0.0, 1.0) if v == "recon" else (pred_weight0, 0.0)
        xm = x @ maps.M(k) + maps.b[k]
        run_sid = sid if args.mode == "gate" else torch.full_like(sid, smap[prev[s]])
        o = jepa(xm.transpose(1, 2).contiguous(), lengths, run_sid, torch.zeros_like(sid))  # one stratum: the day
        return o

    def batches(seed, n_batches=4):  # fixed unlabelled batches per day, for the loss probes
        g, r = torch.Generator().manual_seed(seed), random.Random(seed)
        out = {}
        for s in days_fit:
            out[s] = []
            for _ in range(n_batches):
                x, lengths, sid, _ = batch(train, r.sample(tr[s], min(args.batch, len(tr[s]))), key, device)
                x, lengths = crop(x, lengths, args.max_bins, g)
                out[s].append((x, lengths, sid))
        return out

    @torch.no_grad()
    def probe(maps, fixed, variant="full"):
        tot = {"loss": 0.0, "pred": 0.0, "sigreg": 0.0, "pred_skill": 0.0, "recon": 0.0}
        n = 0
        for k, s in enumerate(days_fit):
            for x, lengths, sid in fixed[s]:
                torch.manual_seed(1234 + n)  # same token masks for every map
                o = jepa_loss(maps, k, s, x, lengths, sid, variant)
                for q in tot:
                    tot[q] += float(o[q])
                n += 1
        return {q: v / n for q, v in tot.items()}

    def fit(maps, variant, n_steps, trace_cb=None):
        params = maps.params()
        opt = torch.optim.Adam(params, lr=args.lr)
        gen, rng = torch.Generator().manual_seed(args.seed), random.Random(args.seed)
        for step in range(1, n_steps + 1):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for k, s in enumerate(days_fit):  # one day per backward, to save memory
                x, lengths, sid, _ = batch(train, rng.sample(tr[s], min(args.batch, len(tr[s]))), key, device)
                x, lengths = crop(x, lengths, args.max_bins, gen)
                o = jepa_loss(maps, k, s, x, lengths, sid, variant)
                o["loss"].backward()
                tot += float(o["loss"]) / len(days_fit)
                del o, x
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if trace_cb and (step % args.eval_every == 0 or step == n_steps):
                trace_cb(step, tot)
        return maps

    out = {
        "mode": args.mode,
        "args": vars(args),
        "s1": args.s1,
        "lamb_full": lamb_full,
        "prev": prev,
        "days": days_fit,
        "decoders": dict(decs),
    }
    fixed = batches(10_000)

    if args.mode == "gate":
        ident = Maps(len(sids), C).to(device)
        out["unrotated"] = score(ident)
        out["loss_identity"] = {
            v: probe(ident, fixed, v)
            for v in ("full", "pred", "sigreg") + (("recon",) if "recon" in args.losses else ())
        }
        print("unrotated | " + " | ".join(f"{n} {r['per']:.1f}" for n, r in out["unrotated"].items()), flush=True)
        print(f"loss at M = I: {json.dumps(out['loss_identity'])}", flush=True)
        out["angles"] = {}
        sizes = [float(v) for v in args.family_sizes.split(",") if v.strip()] if basis is not None else []
        for ang in sizes or [float(v) for v in args.angles.split(",") if v.strip()]:
            if sizes:  # a rotation of ang degrees inside the family
                Q = []
                for k in range(len(sids)):
                    u = torch.randn(basis.size(0), generator=torch.Generator().manual_seed(100 + k)).to(device)
                    u = u / u.norm()
                    Q.append(torch.linalg.matrix_exp(math.radians(ang) * torch.einsum("k,kij->ij", u, basis)))
                Q = torch.stack(Q)
            else:
                Q = torch.stack([small_rotation(C, ang, 100 + k) for k in range(len(sids))]).to(device)
            rot = Maps(len(sids), C, Q).to(device)
            res = {
                "rotated": score(rot),
                "loss_rotated": {
                    v: probe(rot, fixed, v)
                    for v in ("full", "pred", "sigreg") + (("recon",) if "recon" in args.losses else ())
                },
                "q_minus_i": float(
                    np.mean([float((Q[k] - torch.eye(C, device=device)).norm()) for k in range(len(sids))])
                ),
                "refit": {},
            }
            print(
                f"angle {ang}: |Q - I| {res['q_minus_i']:.2f} | rotated | "
                + " | ".join(f"{n} {r['per']:.1f}" for n, r in res["rotated"].items()),
                flush=True,
            )
            print(f"angle {ang}: loss at M = Q: {json.dumps(res['loss_rotated'])}", flush=True)
            for v in [w.strip() for w in args.losses.split(",") if w.strip()]:
                m = fit(
                    Maps(len(sids), C, Q, orth=v.endswith("_orth"), basis=basis if v.endswith("_orth") else None).to(
                        device
                    ),
                    v,
                    steps,
                )
                r_mean, r_days = m.residual()
                sc = score(m)
                rec = {}
                for n in models:
                    dmg = res["rotated"][n]["per"] - out["unrotated"][n]["per"]
                    rec[n] = (res["rotated"][n]["per"] - sc[n]["per"]) / dmg if abs(dmg) > 1e-9 else float("nan")
                res["refit"][v] = {
                    "residual": r_mean,
                    "residual_by_day": r_days,
                    "dA": m.dA(),
                    "scores": sc,
                    "recovered_fraction": rec,
                    "loss_after": probe(m, fixed, v),
                }
                print(
                    f"angle {ang} refit {v:6s}: residual {r_mean:.2f} | |A - I| {m.dA():.2f} | "
                    + " | ".join(f"{n} {sc[n]['per']:.1f} (recovered {rec[n]:+.2f})" for n in models),
                    flush=True,
                )
            out["angles"][str(ang)] = res
    else:
        maps = Maps(
            len(sids), C, orth=args.loss.endswith("_orth"), basis=basis if args.loss.endswith("_orth") else None
        ).to(device)
        out["start"] = score(maps)
        for n, r in out["start"].items():
            print(f"start {n:20s} | {fmt(r)}", flush=True)
        out["loss_start"] = probe(maps, fixed, args.loss)
        out["trace"] = []

        def cb(step, tot):
            r = score(maps, n_perm=200, which=[primary])[primary]
            r.update(step=step, loss=tot, dA=maps.dA())
            out["trace"].append({k: r[k] for k in ("step", "loss", "dA", "per", "per_by_day", "len_ratio", "gap")})
            print(f"step {step:5d} | loss {tot:.4f} | |A - I| {maps.dA():.2f} | {primary} {fmt(r)}", flush=True)

        fit(maps, args.loss, steps, cb)
        out["loss_final"] = probe(maps, fixed, args.loss)
        out["final"] = score(maps)
        out["final_vs_start"] = {}
        for n in models:
            st, fi = out["start"][n], out["final"][n]
            pr = paired(st["errors"], fi["errors"], st["ref_lens"], ev_days, 10_000)
            out["final_vs_start"][n] = pr
            print(f"final {n:20s} | {fmt(fi)}", flush=True)
            print(
                f"{n}: final vs start: PER {st['per']:.1f} -> {fi['per']:.1f}, gain {pr['gain']:+.2f}, one-sided p "
                f"{pr['p_value']:.4f}",
                flush=True,
            )
        print(f"loss start {json.dumps(out['loss_start'])} -> final {json.dumps(out['loss_final'])}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
