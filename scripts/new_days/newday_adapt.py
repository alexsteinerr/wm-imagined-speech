#!/usr/bin/env python3
"""Adapt a stage-2 run to days left out of its training (finetune_ctc.py --exclude-sessions).

  python scripts/new_days/newday_adapt.py --base checkpoints/<ft run> --sessions kunz:t15.2025.01.05,kunz:t16.2024.12.18 --mode sup --k 10 --seed 0 --out logs/newday/<name>.json

Only day-specific modules are trained. Scored by greedy PER on the days' validation sentences.

--init prev     start from the previous day's input layer (default)
       stage    keep the layer in the checkpoint
--mode zero     no adaptation
       sup      CTC on k labelled sentences per day (--k 0: all)
       ssl      stage-1 loss on the unlabelled trials. The shared heads are first refit on the other days,
                then only the new days' input layers and reconstruction heads are trained.
       ssl+sup  ssl, then sup
"""

import argparse
import dataclasses
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import src.data.datasets as D
from src.models.jepa.monitor import ctc_collapse, edit_distance
from scripts.core.finetune_ctc import (
    REGION_KEY,
    Labelled,
    _session_date,
    augment,
    build_samba_cfg,
    make_model,
    session_input_layers,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("newday")


@torch.no_grad()
def score(model, ds, idx, key, device, amp):
    """Greedy PER per session, and per sentence [index, session id, edits, reference length]."""
    model.eval()
    per_sess, sent = {}, []
    for s in range(0, len(idx), 8):
        b = D.collate_fn([ds[i] for i in idx[s : s + 8]])
        x = b[D.X_KEY[key]].transpose(1, 2).contiguous().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits, flen = model(x, b["lengths"].to(device), b["session_ids"].to(device))
        best = logits.float().argmax(-1).cpu()
        for i in range(best.size(0)):
            ref = b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist()
            a = per_sess.setdefault(int(b["session_ids"][i]), [0, 0])
            e = edit_distance(ctc_collapse(best[i, : int(flen[i])].tolist(), 0), ref)
            a[0] += e
            a[1] += len(ref)
            sent.append([int(idx[s + i]), int(b["session_ids"][i]), int(e), len(ref)])
    return {s: 100.0 * e / n for s, (e, n) in per_sess.items()}, sent


def forever(loader):
    while True:
        yield from loader


def ssl_phase(jepa, params, batches, key, steps, lr, device, amp, what):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    jepa.train()
    jepa.encoder.eval()  # stage 1 had no dropout, and the encoder is frozen
    hist = []
    for step in range(steps):
        ub = next(batches)
        x = ub[D.X_KEY[key]].transpose(1, 2).contiguous().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out = jepa(x, ub["lengths"].to(device), ub["session_ids"].to(device), ub["stratum_ids"].to(device))
        loss = out["loss"].float()
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(float(loss))
        if (step + 1) % 100 == 0:
            log.info("%s step %d | SSL loss %.4f", what, step + 1, float(np.mean(hist[-100:])))
    return float(np.mean(hist[-50:])) if hist else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="stage-2 run directory trained with --exclude-sessions")
    ap.add_argument("--sessions", required=True, help="comma list of held-out sessions")
    ap.add_argument("--mode", choices=["zero", "sup", "ssl", "ssl+sup"], required=True)
    ap.add_argument("--init", choices=["prev", "stage"], default="prev")
    ap.add_argument("--k", type=int, default=10, help="labelled sentences per held-out day (0 = all)")
    ap.add_argument("--ssl-ckpt", default=None, help="stage-1 last.pt / best_model.pt (heads and JEPAConfig)")
    ap.add_argument("--head-steps", type=int, default=300)
    ap.add_argument("--ssl-steps", type=int, default=300)
    ap.add_argument("--sup-steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ssl-max-bins", type=int, default=1500, help="crop of the unlabelled trials (= stage 1)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    a = json.load(open(os.path.join(args.base, "run_config.json")))["args"]
    held = [s.strip() for s in args.sessions.split(",") if s.strip()]
    if sorted(held) != sorted(s.strip() for s in (a.get("exclude_sessions") or "").split(",") if s.strip()):
        raise SystemExit(f"{args.base} was not trained with --exclude-sessions {','.join(held)}")
    key = REGION_KEY[a["region"]]
    fkw = dict(
        cache_dir=a["cache_dir"],
        splits_csv=a["splits_csv"],
        regions=(key,),
        protocol=a["protocol"],
        tasks=tuple(t for t in a["tasks"].split(",") if t),
    )
    smap = json.load(open(Path(a["splits_csv"]).parent / "session_map.json"))
    inv = {v: k for k, v in smap.items()}
    sids = [smap[s] for s in held]
    train = Labelled(D.FinetuneDataset("train", **fkw), a.get("smooth_sigma") or 0.0)
    val = Labelled(D.FinetuneDataset("val", **fkw), a.get("smooth_sigma") or 0.0)
    tr_idx = {s: [i for i in range(len(train)) if train.ds.meta.session.iloc[i] == s] for s in held}
    va_idx = [i for i in range(len(val)) if val.ds.meta.session.iloc[i] in held]
    log.info("held-out days %s: train %s | val %d sentences", held, {s: len(v) for s, v in tr_idx.items()}, len(va_idx))

    cfg = build_samba_cfg()
    if a.get("dropout") is not None:
        cfg = dataclasses.replace(cfg, dropout=a["dropout"])
    counts = D.session_channel_counts(a["cache_dir"], a["splits_csv"], key)
    model = make_model(a, cfg, counts)
    base_ck = torch.load(os.path.join(args.base, "best_per.pt"), map_location="cpu")
    model.load_state_dict(base_ck["model"])
    model.to(device)
    if args.mode.startswith("ssl") and "ssl_heads" not in base_ck and not args.ssl_ckpt:
        raise SystemExit("--mode ssl needs --ssl-ckpt (the base run has no stage-2 SSL heads)")
    for p in model.parameters():
        p.requires_grad_(False)
    _, s_mod = session_input_layers(model.encoder, len(smap))
    layer = lambda sid: s_mod[sid] if isinstance(s_mod, torch.nn.ModuleList) else s_mod[str(sid)]

    prev = {}
    if args.init == "prev":  # nearest earlier day of the same participant and dataset
        part = train.ds.meta.groupby("session").participant.first().to_dict()
        for s in held:
            cands = [
                t
                for t in smap
                if t not in held
                and t.split(":")[0] == s.split(":")[0]
                and part.get(t) == part.get(s)
                and _session_date(t)
                and _session_date(t) < _session_date(s)
                and counts[smap[t]] == counts[smap[s]]
            ]
            if not cands:
                raise SystemExit(f"no earlier day of {s} to initialise from")
            prev[s] = max(cands, key=_session_date)
            layer(smap[s]).load_state_dict(layer(smap[prev[s]]).state_dict())
            log.info(
                "input layer of %s <- %s (%d days earlier)",
                s,
                prev[s],
                (_session_date(s) - _session_date(prev[s])).days,
            )
    params = [p for sid in sids for p in layer(sid).parameters()]

    res = {
        "base": args.base,
        "mode": args.mode,
        "init": args.init,
        "prev": prev,
        "k": args.k,
        "seed": args.seed,
        "lr": args.lr,
        "n_val": len(va_idx),
        "stages": {},
    }

    def record(name):
        per, sent = score(model, val, va_idx, key, device, amp)
        res["stages"][name] = {inv[s]: v for s, v in per.items()} | {"mean": float(np.mean(list(per.values())))}
        res.setdefault("sentences", {})[name] = [
            [i, inv[sid], e, n] for i, sid, e, n in sent
        ]  # for the paired bootstraps
        log.info("%s | PER %s", name, {k: round(v, 1) for k, v in res["stages"][name].items()})

    record("start")

    if args.mode in ("ssl", "ssl+sup"):
        from src.models.jepa.jepa import JEPAConfig, RegionJEPA

        if "ssl_heads" in base_ck:  # heads trained in stage 2 (--ssl-weight > 0)
            heads_sd, jc, res["ssl_heads"] = base_ck["ssl_heads"], dict(base_ck["jepa_cfg"]), "base run"
        else:
            ck = torch.load(args.ssl_ckpt, map_location="cpu")
            heads_sd = {k: v for k, v in ck["model"].items() if not k.startswith(("encoder.", "ctc_head."))}
            jc, res["ssl_heads"] = dict(ck["jepa_cfg"]), args.ssl_ckpt
        jc = {k: v for k, v in jc.items() if k in JEPAConfig.__dataclass_fields__ and v is not None}
        jc.update(ctc_weight=0.0, mv_weight=0.0, pred_depths=tuple(jc.get("pred_depths", ())))
        jcfg = JEPAConfig(**jc)
        if jcfg.lamb == 0 and jcfg.pred_weight == 0 and jcfg.recon_weight == 0:
            raise SystemExit(f"{res['ssl_heads']}: no self-supervised term (ctc_only run?)")
        with torch.random.fork_rng():
            jepa = RegionJEPA(a["region"], counts, cfg, jcfg)
        jepa.encoder = model.encoder
        jepa.load_state_dict(heads_sd, strict=False)
        jepa.to(device)
        for p in jepa.parameters():
            p.requires_grad_(False)

        known = set(train.ds.meta.session) - set(held)  # days the encoder was tuned on
        read_meta = D._read_meta

        def only_these_sessions(path):  # val/test rows stay, they are needed for the text exclusion
            m = read_meta(path)
            m.loc[m.split.isin(["train", "aux"]) & ~m.session.isin(known | set(held)), "split"] = "unused"
            return m

        D._read_meta = only_these_sessions
        try:
            pool = D.PretrainDataset(
                "train",
                cache_dir=a["cache_dir"],
                splits_csv=a["splits_csv"],
                corpus="P3",
                regions=(key,),
                max_bins=args.ssl_max_bins,
            )
        finally:
            D._read_meta = read_meta

        def batches(sessions, seed):
            idx = np.flatnonzero(pool.meta.session.isin(sessions).to_numpy()).tolist()
            if not idx:
                raise SystemExit(f"no unlabelled trials for {sorted(sessions)}")
            dl = DataLoader(
                Subset(pool, idx),
                min(8, len(idx)),
                shuffle=True,
                drop_last=True,
                collate_fn=D.collate_fn,
                generator=torch.Generator().manual_seed(seed),
            )
            return forever(dl), len(idx)

        it, n = batches(known, args.seed)
        heads = [
            p
            for n_, p in jepa.named_parameters()
            if not n_.startswith("encoder.") and not any(n_.startswith(f"recon_heads.{sid}.") for sid in sids)
        ]
        for p in heads:
            p.requires_grad_(True)
        log.info("refitting the shared SSL heads on %d unlabelled trials of %d known days", n, len(known))
        res["head_loss"] = ssl_phase(jepa, heads, it, key, args.head_steps, args.lr, device, amp, "heads")
        for p in heads:
            p.requires_grad_(False)
        for s, t in prev.items():  # held-out recon heads start from the previous day's
            jepa.recon_heads[str(smap[s])].load_state_dict(jepa.recon_heads[str(smap[t])].state_dict())

        it, n = batches(set(held), args.seed + 1)
        own = params + [p for sid in sids for p in jepa.recon_heads[str(sid)].parameters()]
        for p in own:
            p.requires_grad_(True)
        log.info("SSL adaptation on %d unlabelled trials of the held-out days", n)
        res["ssl_loss"] = ssl_phase(jepa, own, it, key, args.ssl_steps, args.lr, device, amp, "adapt")
        for p in own:
            p.requires_grad_(False)
        record("after_ssl")

    if args.mode in ("sup", "ssl+sup"):
        rs = np.random.default_rng(args.seed)  # same subset for every base model
        lab = []
        for s in held:
            pick = tr_idx[s] if args.k <= 0 else rs.choice(tr_idx[s], min(args.k, len(tr_idx[s])), replace=False)
            lab += [int(i) for i in pick]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        rng = random.Random(args.seed)
        for step in range(args.sup_steps):
            model.train()
            b = D.collate_fn([train[i] for i in rng.sample(lab, min(args.batch_size, len(lab)))])
            x = b[D.X_KEY[key]].transpose(1, 2).contiguous().to(device)
            x = augment(
                x,
                b["lengths"],
                rng,
                a.get("time_mask", 0.0),
                a.get("mask_min", 8),
                a.get("mask_max", 40),
                a.get("noise_std", 0.0),
                a.get("offset_std", 0.0),
            )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits, flen = model(x, b["lengths"].to(device), b["session_ids"].to(device))
            lp = F.log_softmax(logits.float(), -1).transpose(0, 1)
            loss = F.ctc_loss(
                lp,
                b["phonemes"].long().to(device),
                flen.cpu(),
                b["phoneme_lengths"].long(),
                blank=0,
                zero_infinity=True,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if (step + 1) % 50 == 0:
                log.info("sup step %d | CTC %.3f", step + 1, float(loss))
        res["n_labelled"] = len(lab)
        record("after_sup")

    res["final"] = res["stages"][list(res["stages"])[-1]]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log.info("final PER %.1f (start %.1f) -> %s", res["final"]["mean"], res["stages"]["start"]["mean"], args.out)


if __name__ == "__main__":
    main()
