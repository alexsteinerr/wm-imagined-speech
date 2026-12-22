#!/usr/bin/env python
"""Refit a new day's input layer with LeJEPA's own loss, scored with the stage-1 phoneme head (pre-registered).

  python scripts/zero_shot_attempts/newday_s1.py --ckpt checkpoints/jepa_..._tr_anchor_cardho_lap_.../last.pt --name lap --out logs/lap/s1_lap.json

LeJEPA's Gaussian target is blind to rotations, the Laplace target is not (--sigreg-target laplace), so a refit
from the neighbouring day's layer should pull towards the right orientation. Held-out validation sentences are
decoded greedily through:
  own    the day's own stage-1 layer
  prev   the previous labelled day's layer (--allow-next: the next one if there is none)
  adapt  prev, refitted on the unlabelled training trials with prediction + SIGReg; only the day's layer trains
  bound  prev, trained with CTC on the day's labelled sentences (reads labels, upper bound)
The checkpoint must not have used the held-out days' labels, which is checked.

Also reports the training days' PER through their own layers, and how much SIGReg changes under a small rotation.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.chdir(ROOT)
import src.data.datasets as D
from src.models.jepa.jepa import JEPAConfig, RegionJEPA
from src.models.jepa.monitor import ctc_collapse, edit_distance
from src.models.jepa.sigreg import SIGReg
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

CARD_HELD = (
    "card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,"
    "card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13"
)


def crop(x, lengths, max_bins, gen):
    """Random window of max_bins bins per trial, x (B, T, C)."""
    if x.size(1) <= max_bins:
        return x, lengths
    out, L = x.new_zeros(x.size(0), max_bins, x.size(2)), lengths.clone()
    for i in range(x.size(0)):
        n = int(lengths[i])
        st = int(torch.randint(0, n - max_bins + 1, (1,), generator=gen)) if n > max_bins else 0
        seg = x[i, st : st + max_bins]
        out[i, : seg.size(0)] = seg
        L[i] = min(n, max_bins)
    return out, L


def small_rotation(K, ang, seed):
    g = torch.Generator().manual_seed(seed)
    S = torch.randn(K, K, generator=g) * ang / K**0.5
    return torch.linalg.matrix_exp(S - S.t())


@torch.no_grad()
def tokens(jepa, ds, idx, key, device, limit=8192):
    """Projected tokens of the given trials, through their own layers."""
    es = []
    for st in range(0, len(idx), 16):
        x, lengths, sid, _ = batch(ds, idx[st : st + 16], key, device)
        h, flen, _ = jepa.encoder(x.transpose(1, 2).contiguous(), lengths, session_ids=sid)
        e = jepa.projector(h)
        valid = torch.arange(e.size(1), device=device)[None] < flen.to(device)[:, None]
        es.append(e[valid].float())
    e = torch.cat(es)
    g = torch.Generator().manual_seed(0)
    return e[torch.randperm(e.size(0), generator=g)[:limit].to(device)]


@torch.no_grad()
def symmetry_probe(jepa, e, reps=20):
    """Change of the SIGReg statistic when the embedding is rotated a little (0 = blind to rotations)."""
    Q = small_rotation(e.size(1), 0.3, 0).to(e.device)
    out = {}
    for name, sig in (
        ("own_target", jepa.sigreg),
        (
            "laplace_target",
            SIGReg(
                jepa.jcfg.num_slices,
                jepa.jcfg.knots,
                3.0,
                jepa.jcfg.sigreg_scale_by_n,
                jepa.jcfg.m_min,
                jepa.jcfg.max_tokens_per_stratum,
                "laplace",
                jepa.jcfg.sigreg_axis_frac,
            ).to(e.device),
        ),
    ):
        vals = []
        for y in (e, e @ Q):
            torch.manual_seed(0)
            vals.append(float(np.mean([float(sig(y)) for _ in range(reps)])))
        out[name] = {"as_is": vals[0], "rotated_0.3": vals[1]}
    z = (e - e.mean(0)) / e.std(0).clamp(min=1e-6)
    out["excess_kurtosis_axes"] = float((z.pow(4).mean(0) - 3).mean())
    zr = z @ small_rotation(e.size(1), 3.0, 1).to(e.device)  # dense directions, for comparison
    zr = (zr - zr.mean(0)) / zr.std(0).clamp(min=1e-6)
    out["excess_kurtosis_random_dirs"] = float((zr.pow(4).mean(0) - 3).mean())
    out["axis_std_mean"] = float(e.std(0).mean())
    return out


@torch.no_grad()
def known_per(model, ds, idx, key, device):
    err = n = 0
    for st in range(0, len(idx), 16):
        x, lengths, sid, b = batch(ds, idx[st : st + 16], key, device)
        logits, flen = model(x.transpose(1, 2).contiguous(), lengths, sid)
        best = logits.float().argmax(-1).cpu()
        for i in range(best.size(0)):
            ref = b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist()
            err += edit_distance(ctc_collapse(best[i, : int(flen[i])].tolist(), 0), ref)
            n += len(ref)
    return 100.0 * err / max(n, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="stage-1 checkpoint (last.pt) with a CTC head")
    ap.add_argument("--name", required=True)
    ap.add_argument("--region", default="i6v")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--splits-csv", default="cache/splits.csv")
    ap.add_argument("--protocol", choices=["card", "kunz"], default="card")
    ap.add_argument("--tasks", default="50word,125k")
    ap.add_argument("--held", default=CARD_HELD, help="new days (comma list); their labels must be outside stage 1")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--steps", type=int, default=600, help="bound: CTC steps (as newday_align.py sup)")
    ap.add_argument(
        "--adapt-steps",
        type=int,
        default=1500,
        help="adapt: LeJEPA-loss steps (1500: in the synthetic check, 400 steps undid little)",
    )
    ap.add_argument("--adapt-tokens", type=int, default=4096, help="adapt: SIGReg tokens per day and step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32, help="adapt: unlabelled trials per day and step")
    ap.add_argument("--max-bins", type=int, default=600, help="adapt: crop, as stage 1")
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-next", action="store_true")
    ap.add_argument("--skip-bound", action="store_true", help="smoke tests only")
    ap.add_argument(
        "--probe-only",
        action="store_true",
        help="stop after the known-day PER and the symmetry probe (pilot runs of the Laplace retry)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.split == "test" and (not args.final or os.path.exists(args.out)):
        raise SystemExit("--split test needs --final and a new --out (test is scored once)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    held = [s.strip() for s in args.held.split(",") if s.strip()]

    # stage 1 must not have used a held-out day's labels or the Card eval texts
    s1 = json.load(open(os.path.join(os.path.dirname(args.ckpt), "run_config.json")))["args"]
    held_s1 = {x.strip() for x in (s1.get("ctc_exclude_sessions") or "").split(",") if x.strip()}
    if not set(held) <= held_s1 or (
        args.protocol == "card" and not str(s1.get("exclude_texts_file") or "").endswith("card_t15_evaltexts.txt")
    ):
        raise SystemExit(
            f"{args.ckpt}: stage 1 must exclude every held-out day's labels (and, for card, the Card eval " "texts)"
        )

    key = REGION_KEY[args.region]
    fkw = dict(
        cache_dir=args.cache_dir,
        splits_csv=args.splits_csv,
        regions=(key,),
        protocol=args.protocol,
        tasks=tuple(t.strip() for t in args.tasks.split(",") if t.strip()),
    )
    train = Labelled(D.FinetuneDataset("train", **fkw), 0.0)
    ev = Labelled(D.FinetuneDataset(args.split, **fkw), 0.0)
    smap = json.load(open(Path(args.splits_csv).parent / "session_map.json"))
    counts = D.session_channel_counts(args.cache_dir, args.splits_csv, key)
    part = {
        **ev.ds.meta.groupby("session").participant.first().to_dict(),
        **train.ds.meta.groupby("session").participant.first().to_dict(),
    }
    prev = {}
    for s in held:
        cands = [
            t
            for t in smap
            if t not in held_s1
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
    tr = {s: [i for i in range(len(train)) if train.ds.meta.session.iloc[i] == s] for s in held}
    ev_idx = [i for i in range(len(ev)) if ev.ds.meta.session.iloc[i] in held]
    days = [str(ev.ds.meta.session.iloc[i]) for i in ev_idx]
    tasks = [str(ev.ds.task[i]) for i in ev_idx]
    known_days = sorted(set(prev.values()))
    kn_idx = [i for i in range(len(ev)) if ev.ds.meta.session.iloc[i] in known_days]
    print(
        f"held-out days {held}; previous days {prev}; unlabelled train trials { {s: len(v) for s, v in tr.items()} }"
        f"; {args.split} sentences {len(ev_idx)}; known-day ({len(known_days)} previous days) sentences "
        f"{len(kn_idx)}",
        flush=True,
    )

    # stage-1 model, and the CTC model that shares its encoder
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = build_samba_cfg()
    diff = {k: (ck["cfg"].get(k), getattr(cfg, k)) for k in ARCH_KEYS if ck["cfg"].get(k) != getattr(cfg, k)}
    if diff or list(ck["channel_counts"]) != list(counts):
        raise SystemExit(f"architecture or session map differs from the checkpoint: {diff}")
    fields = JEPAConfig.__dataclass_fields__
    jc = {k: v for k, v in ck["jepa_cfg"].items() if k in fields and v is not None}
    jc["pred_depths"] = tuple(jc.get("pred_depths", ()))
    jepa = RegionJEPA(args.region, counts, cfg, JEPAConfig(**jc))
    jepa.load_state_dict(ck["model"], strict=True)
    if jepa.ctc_head is None:
        raise SystemExit("no stage-1 CTC head (not an anchored run)")
    jepa.jcfg.recon_weight = 0.0  # prediction + SIGReg only
    jepa.to(device).eval()
    model = make_model({"model_smooth": 0.0, "n_classes": jepa.jcfg.ctc_classes}, cfg, counts)
    model.encoder = jepa.encoder
    model.head.load_state_dict(jepa.ctc_head.state_dict())
    model.to(device).eval()
    for p in jepa.parameters():
        p.requires_grad_(False)
    _, s_mod = session_input_layers(jepa.encoder, len(smap))
    layer = (lambda sid: s_mod[sid]) if isinstance(s_mod, torch.nn.ModuleList) else (lambda sid: s_mod[str(sid)])
    own_state = {s: {k: v.clone() for k, v in layer(smap[s]).state_dict().items()} for s in held}

    def set_layers(src):  # "own" or "prev"
        for s in held:
            layer(smap[s]).load_state_dict(own_state[s] if src == "own" else layer(smap[prev[s]]).state_dict())

    C = counts[smap[held[0]]]
    maps = DayMaps([smap[s] for s in held], C).to(device)  # identity, the day's layer does all the work
    out = {
        "name": args.name,
        "checkpoint": args.ckpt,
        "sigreg_target": jepa.jcfg.sigreg_target,
        "split": args.split,
        "held": held,
        "previous_days": prev,
        "args": vars(args),
        "arms": {},
    }

    def score(arm, **extra):
        r = evaluate(model, maps, ev, ev_idx, days, tasks, key, device, args.n_perm, held)
        r.update(extra)
        print(f"{args.name:8s} {arm:6s} | {fmt(r)}", flush=True)
        return r

    # training days through their own layers, and the symmetry probe
    out["known_day_per"] = known_per(model, ev, kn_idx, key, device)
    print(
        f"{args.name:8s} known days ({len(kn_idx)} val sentences, own layers): PER {out['known_day_per']:.1f}",
        flush=True,
    )
    out["symmetry_probe"] = symmetry_probe(jepa, tokens(jepa, ev, kn_idx, key, device))
    print(f"{args.name:8s} symmetry probe: {json.dumps(out['symmetry_probe'])}", flush=True)
    if args.probe_only:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"-> {args.out} (probe only)")
        return

    set_layers("own")
    out["arms"]["own"] = score("own")
    set_layers("prev")
    out["arms"]["prev"] = score("prev")

    # adapt
    params = [p for s in held for p in layer(smap[s]).parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=args.lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / args.adapt_steps)))
    jepa.sigreg.max_tokens = args.adapt_tokens
    gen, rng = torch.Generator().manual_seed(args.seed), random.Random(args.seed)
    trace = []
    for step in range(1, args.adapt_steps + 1):
        opt.zero_grad()
        tot = {"loss": 0.0, "pred": 0.0, "sigreg": 0.0}
        for s in held:
            x, lengths, sid, _ = batch(train, rng.sample(tr[s], min(args.batch, len(tr[s]))), key, device)
            x, lengths = crop(x, lengths, args.max_bins, gen)
            o = jepa(x.transpose(1, 2).contiguous(), lengths, sid, torch.zeros_like(sid))  # one stratum: the day
            o["loss"].backward()
            for k in tot:
                tot[k] += float(o[k]) / len(held)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        if step % args.eval_every == 0 or step == args.adapt_steps:
            r = score(f"a{step}", step=step, **tot)
            trace.append(r)
            print(
                f"         step {step} | loss {tot['loss']:.4f} pred {tot['pred']:.4f} sigreg {tot['sigreg']:.4f}",
                flush=True,
            )
    out["arms"]["adapt"] = trace[-1]
    out["adapt_trace"] = trace
    for p in params:
        p.requires_grad_(False)
    # saved for newday_control.py --layers
    lay_path = os.path.splitext(args.out)[0] + "_adapt_layers.pt"
    os.makedirs(os.path.dirname(os.path.abspath(lay_path)), exist_ok=True)
    torch.save(
        {
            "layers": {s: {k: v.detach().cpu().clone() for k, v in layer(smap[s]).state_dict().items()} for s in held},
            "previous_days": prev,
            "checkpoint": args.ckpt,
            "adapt_steps": args.adapt_steps,
        },
        lay_path,
    )
    out["adapt_layers"] = lay_path
    print(f"         adapted layers -> {lay_path}", flush=True)

    # bound (reads labels)
    if not args.skip_bound:
        set_layers("prev")
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=args.lr)
        rng = random.Random(args.seed)
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            for s in held:
                x, lengths, sid, b = batch(train, rng.sample(tr[s], min(8, len(tr[s]))), key, device)
                logits, flen = model(x.transpose(1, 2).contiguous(), lengths, sid)
                lp = F.log_softmax(logits.float(), -1).transpose(0, 1)
                F.ctc_loss(
                    lp,
                    b["phonemes"].long().to(device),
                    flen.cpu(),
                    b["phoneme_lengths"].long(),
                    blank=0,
                    zero_infinity=True,
                ).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        out["arms"]["bound"] = score("bound", step=args.steps)

    a = out["arms"]
    if "bound" in a:
        best = min(("prev", "adapt", "own"), key=lambda k: a[k]["per"])
        out["summary"] = {k: a[k]["per"] for k in a}
        out["summary"].update(
            adapt_gain=a["prev"]["per"] - a["adapt"]["per"],
            best_label_free=best,
            best_label_free_minus_bound=a[best]["per"] - a["bound"]["per"],
        )
        print(f"{args.name:8s} summary: {json.dumps(out['summary'])}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
