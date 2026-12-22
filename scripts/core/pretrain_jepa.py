#!/usr/bin/env python3
"""Stage 1: LeJEPA pre-training of one region's encoder on the pooled corpus.

  python scripts/core/pretrain_jepa.py --region i6v --corpus P3
  python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset ctc_only   # supervised only

Val/test sentence texts of either split are never used. Explicit flags override the preset.
An epoch is --steps-per-epoch stratified draws, not a pass over the data.
"""

import argparse
import csv
import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from config.config import CONFIG
import src.data.datasets as datasets_mod
from src.data.datasets import FinetuneDataset, PretrainDataset, collate_fn
from src.models.jepa.jepa import JEPAConfig, RegionJEPA
from src.models.jepa.monitor import PretrainMonitor, find_sil_id
from src.data.pretrain_labels import WithPhonemeLabels, make_collate
from src.models.samba.samba import SambaConfig


class _C:  # terminal colours
    RESET, BOLD = "\033[0m", "\033[1m"
    GREEN, YELLOW, BLUE = "\033[32m", "\033[33m", "\033[34m"


os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f"logs/pretrain_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# region -> dataset key
REGION_KEY = {"i6v": "v", "s6v": "d"}
REGIONS = tuple(REGION_KEY)

METRICS = (
    "loss",
    "pred",
    "pred_base",
    "pred_skill",
    "pred_skill_trial",
    "depth",
    "recon",
    "sigreg",
    "ctc",
    "erank",
    "emb_std",
    "feat_std",
    "cov_off",
)
OPT_METRICS = (
    "strata_active",
    "strata_present",
    "pred_base_trial",
    "ctc_frac",  # CSV only
    "mv",
    "mv_skill",
    "mv_groups",
    "mv_aligned",
    "tie_stat",
    "tie_days",
    "tie_scale",
)

PRESETS = {
    "none": {},
    "mae": {"recon_source": "encoder", "recon_weight": 1.0, "pred_depths": ()},
    "anchored": {"recon_source": "encoder", "recon_weight": 1.0, "pred_depths": (), "ctc_weight": 1.0},
    "ctc_only": {"ctc_weight": 1.0, "pred_weight": 0.0, "recon_weight": 0.0, "lamb": 0.0, "pred_depths": ()},
}
ALL_METRICS = METRICS + OPT_METRICS
BASE_CSV_FIELDS = (
    ["epoch", "lr", "skipped", "grad_norm_mean", "grad_norm_max"]
    + [f"train_{k}" for k in ALL_METRICS]
    + [f"val_{k}" for k in ALL_METRICS]
)

# metric -> (key in the epoch values, sign); lower is better
SELECT = {
    "val_loss": ("val_loss", 1.0),
    "probe_nll": ("probe_val_nll", 1.0),
    "probe_phon_nll": ("probe_phon_val_nll", 1.0),
    "anchor_is_per": ("anchor_ISval_zeroshot_per", 1.0),  # attempted-speech head on imagined val
    "probe_per": ("probe_per_mean", 1.0),
    "pred_skill_trial": ("val_pred_skill_trial", -1.0),
}


def _bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported()
    except AttributeError:
        major, _ = torch.cuda.get_device_capability()
        return major >= 8


def _amp_enabled(device: torch.device) -> bool:
    return device.type == "cuda" and _bf16_supported() and bool(CONFIG.get("amp", True))


def _release_cuda_cache(device: torch.device) -> None:
    """Free cached probe memory; under WSL2 it spills into system RAM and slows training."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def stratum_sampler(strata, tau, num_samples, seed=0):
    """Draw a stratum with p ~ n^tau, then a trial inside it."""
    strata = np.asarray(strata)
    _, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
    w = counts[inv].astype(np.float64) ** (tau - 1.0)
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.from_numpy(w), num_samples, replacement=True, generator=gen)


def build_samba_cfg():
    kw = {k: CONFIG[f"samba_{k}"] for k in SambaConfig.__dataclass_fields__ if f"samba_{k}" in CONFIG}
    return SambaConfig(**kw)


def _parse_value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def build_jepa_cfg(args):
    fields = JEPAConfig.__dataclass_fields__
    kw = {k: CONFIG[f"jepa_{k}"] for k in fields if f"jepa_{k}" in CONFIG}
    if "pred_depths" in kw:
        kw["pred_depths"] = tuple(kw["pred_depths"])
    if args.mask_ratio is not None:
        kw["mask_ratio"] = args.mask_ratio
    if args.recon_weight is not None:
        kw["recon_weight"] = args.recon_weight
    if args.pred_depths is not None:
        kw["pred_depths"] = tuple(int(x) for x in args.pred_depths.split(",") if x.strip())
    if args.no_structured_mask:
        kw["structured_mask"] = False
    if args.stop_grad:
        kw["stop_grad"] = True
    for k, v in PRESETS[args.preset].items():
        if k in fields:
            kw[k] = v
    if args.ctc_weight is not None:
        kw["ctc_weight"] = args.ctc_weight
    if args.sigreg_target is not None:
        kw["sigreg_target"] = args.sigreg_target
    if args.sigreg_lamb is not None:  # (1 - lamb) * prediction + lamb * SIGReg
        kw["lamb"] = args.sigreg_lamb
    if args.tie_ratio > 0:
        kw["tie_ratio"] = args.tie_ratio
    if args.recon_source is not None:
        kw["recon_source"] = args.recon_source
    if args.pred_weight is not None:
        kw["pred_weight"] = args.pred_weight
    if args.pred_depths is not None:
        kw["pred_depths"] = tuple(int(x) for x in args.pred_depths.split(",") if x.strip())
    if args.recon_weight is not None:
        kw["recon_weight"] = args.recon_weight
    if args.mv_weight is not None:
        kw["mv_weight"] = args.mv_weight
    if args.mv_segments is not None:
        kw["mv_segments"] = args.mv_segments
    if args.mv_align is not None:
        kw["mv_align"] = args.mv_align
    kw["input_layer"] = args.session_input
    if args.mv_align_warmup is not None:
        kw["mv_align_warmup"] = args.mv_align_warmup
    kw.setdefault("stratified_sigreg", True)
    if args.pooled_sigreg:
        kw["stratified_sigreg"] = False
    if args.m_min is not None:
        name = next(
            (n for n in ("m_min", "min_tokens", "sigreg_min_tokens", "min_stratum_tokens") if n in fields), None
        )
        if name:
            kw[name] = args.m_min
        else:
            logger.warning(
                "JEPAConfig has no field for M_min: the per-stratum skip is NOT applied. "
                "Add one to jepa.py (see the notes) or pass --jset <field>=<value>."
            )
    for item in args.jset:
        k, _, v = item.partition("=")
        if k not in fields:
            raise SystemExit(f"--jset {k}: not a JEPAConfig field. Fields: {sorted(fields)}")
        kw[k] = _parse_value(v)
    return JEPAConfig(**kw)


def to_inputs(batch, device, key):
    x = batch[datasets_mod.X_KEY[key]].to(device).permute(0, 2, 1).contiguous()
    out = {
        "x": x,
        "lengths": batch["lengths"].to(device),
        "session_ids": batch["session_ids"].to(device),
        "strata": batch["stratum_ids"].to(device),
    }  # participant * 4 + behaviour
    if "ctc_ok" in batch:
        out.update(
            phonemes=batch["phonemes"].to(device),
            phoneme_lengths=batch["phoneme_lengths"].to(device),
            ctc_ok=batch["ctc_ok"].to(device),
        )
    if "mv_groups" in batch:
        out["mv_groups"] = batch["mv_groups"].to(device)
    return out


def get_optimizer_and_scheduler(model, lr, wd, warmup_steps, steps):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or n.endswith(("A_log", ".D")) else decay).append(p)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    kw = dict(lr=lr, eps=1e-8, betas=(0.9, 0.95))
    try:
        opt = AdamW(groups, fused=True, **kw)
    except (TypeError, RuntimeError):
        opt = AdamW(groups, **kw)
    return opt, get_cosine_schedule_with_warmup(opt, warmup_steps, steps)


def ctc_head_state(model):
    head = getattr(model, "ctc_head", None)
    return None if head is None else {k: v.detach().cpu() for k, v in head.state_dict().items()}


def checkpoint_dict(model, args, extra_meta, **extra):
    return {
        "model": model.state_dict(),
        "encoder": model.encoder_state_dict(),  # read by stage 2
        "ctc_head": ctc_head_state(model),  # for --init-ctc-head
        "region": model.region,
        "cfg": dataclasses.asdict(model.cfg),
        "jepa_cfg": dataclasses.asdict(model.jcfg),
        "channel_counts": getattr(model, "channel_counts", None),
        **extra_meta,
        **extra,
    }


def assert_no_leak(ds, splits_csv):
    """No val/test sentence of either split may be in the stage-1 train set."""
    s = pd.read_csv(splits_csv, keep_default_na=False)
    held = set(s[s.split.isin(["val", "test"])].text)
    if "split_kunz" in s:
        held |= set(s[s.split_kunz.isin(["val", "test"])].text)
    held.discard("")
    train_sent = set(ds.meta[ds.meta.corpus == "sentence"].text)
    leak = train_sent & held
    assert not leak, f"{len(leak)} held-out sentences leak into stage 1, e.g. {sorted(leak)[:3]}"
    logger.info("Leakage check passed: %d training sentence texts, none held out in either protocol.", len(train_sent))


def report_strata(ds, tau, bs):
    m = ds.meta.assign(hours=ds.meta.n_bins * 0.02 / 3600)
    g = m.groupby(["participant", "behaviour"]).agg(trials=("key", "size"), hours=("hours", "sum"))
    p = g.trials.astype(float) ** (1.0 if tau is None else tau)
    g["draw_share"] = (p / p.sum()).round(3)
    g["trials_per_batch"] = (g.draw_share * bs).round(1)
    logger.info("Strata (tau=%s):\n%s", tau, g.round(2).to_string())
    logger.info("Total %.1f h, %d trials, %d strata.", g.hours.sum(), g.trials.sum(), len(g))


def _accumulate(sums, cnts, out, keys):
    for k in keys:
        if k in out:
            sums[k] += float(out[k].detach().float() if torch.is_tensor(out[k]) else out[k])
            cnts[k] += 1


def _means(sums, cnts):
    return {k: (sums[k] / cnts[k] if cnts[k] else float("nan")) for k in ALL_METRICS}


def rotate_channels(x, session_ids, channel_counts, ang, seed):
    """Mix the first c channels of each trial with a random rotation (one per channel count). x [B, C, T]."""
    out = x.clone()
    cc = channel_counts[session_ids]
    for c in cc.unique().tolist():
        if c == 0:
            continue
        g = torch.Generator().manual_seed(int(seed) + int(c))
        S = torch.randn(c, c, generator=g) * ang / c**0.5
        Q = torch.linalg.matrix_exp(S - S.t()).to(device=x.device, dtype=x.dtype)
        rows = (cc == c).nonzero(as_tuple=True)[0]
        out[rows, :c] = torch.einsum("bct,cd->bdt", x[rows, :c], Q)
    return out


def rotation_generators(counts, ang, seed):
    """{c: S - S^T}: the generators of the rotations in rotate_channels."""
    out = {}
    for c in counts:
        g = torch.Generator().manual_seed(int(seed) + int(c))
        S = torch.randn(c, c, generator=g) * ang / c**0.5
        out[int(c)] = S - S.t()
    return out


def apply_rotations(x, session_ids, channel_counts, gens):
    """Rotate each trial's first c channels by exp(gens[c]); differentiable in gens."""
    out = x.clone()
    cc = channel_counts[session_ids]
    for c, A in gens.items():
        rows = (cc == c).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        Q = torch.linalg.matrix_exp(A.float()).to(dtype=x.dtype)
        out[rows, :c] = torch.einsum("bct,cd->bdt", x[rows, :c], Q).to(out.dtype)
    return out


def adversarial_generators(loss_fn, gens0, k_steps, theta):
    """Search for the rotation the predictor handles best, at a fixed rotation size.

    k_steps of steepest descent on loss_fn(gens), each a great-circle step of theta rad on the sphere
    |A_c|_F = |A0_c|_F. Returns the detached generators and the starting loss.
    """
    gens = {c: A.detach() for c, A in gens0.items()}
    radius = {c: float(A.norm()) for c, A in gens.items()}
    l_start = None
    for _ in range(k_steps):
        As = {c: A.clone().requires_grad_(True) for c, A in gens.items()}
        lp = loss_fn(As)
        if l_start is None:
            l_start = float(lp.detach())
        grads = torch.autograd.grad(lp, list(As.values()), allow_unused=True)
        del lp
        for (c, A), G in zip(As.items(), grads):
            A, r = A.detach(), radius[c]
            if G is None or r <= 0:
                continue
            G = G.float()
            G = 0.5 * (G - G.t())  # keep it skew-symmetric
            Gt = G - (G * A).sum() / r**2 * A  # tangent to the sphere
            n = float(Gt.norm())
            if not math.isfinite(n) or n < 1e-12:
                continue
            gens[c] = math.cos(theta) * A - math.sin(theta) * r / n * Gt
    return gens, l_start


def train_epoch(model, loader, opt, sch, device, epoch, key, xday=None, fm=None):
    """xday = (swap_to, generator, p) for --xday-swap.
    fm = (weight, c, ang_lo, ang_hi, generator, channel_counts[, adv_steps, adv_theta]) for --frame-margin.
    """
    model.train()
    sums, cnts, skipped, consec, gns = defaultdict(float), defaultdict(int), 0, 0, []
    fm_log = defaultdict(list)
    clip = CONFIG.get("grad_clip", 1.0)
    use_amp = _amp_enabled(device)
    pbar = tqdm(loader, desc=f"Epoch {epoch + 1} Train", unit="batch")
    for batch in pbar:
        opt.zero_grad(set_to_none=True)
        inp = to_inputs(batch, device, key)
        if xday is not None:  # separate RNG, so runs without it stay comparable
            swap_to, gen, p_swap = xday
            sid = inp["session_ids"]
            hit = (torch.rand(sid.size(0), generator=gen) < p_swap).to(sid.device)
            inp["target_session_ids"] = torch.where(hit, swap_to[sid], sid)
        rng_state = torch.get_rng_state() if fm is not None else None
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(**inp)
            loss = out["loss"]
        if not torch.isfinite(loss):
            skipped, consec = skipped + 1, consec + 1
            logger.warning("Skipping batch with non-finite loss (%d so far).", skipped)
            if consec >= 20:
                raise RuntimeError("20 consecutive non-finite losses; aborting.")
            continue
        tie_g = None
        if out.get("tie_sur") is not None:  # the tie only updates the input layers
            in_params = [p for p in model.encoder.embed.layers.parameters() if p.requires_grad]
            tie_g = torch.autograd.grad(out["tie_sur"], in_params, retain_graph=True, allow_unused=True)
        loss.backward()
        if tie_g is not None:
            gm = math.sqrt(sum(float(p.grad.float().square().sum()) for p in in_params if p.grad is not None))
            gt = math.sqrt(sum(float(g.float().square().sum()) for g in tie_g if g is not None))
            scale = model.jcfg.tie_ratio * gm / gt if gt > 0 else 0.0
            for p, g in zip(in_params, tie_g):
                if g is not None:
                    p.grad = g * scale if p.grad is None else p.grad.add_(g, alpha=scale)
            out["tie_scale"] = scale
        if fm is not None:  # a rotated day must predict worse; separate backward
            w_fm, c_fm, lo, hi, gen, ccount = fm[:6]  # so only one graph is in memory
            k_adv, th_adv = (fm[6], fm[7]) if len(fm) > 6 else (0, 0.0)
            l0 = out["pred_grad"].detach().float().clamp(min=1e-8)
            del out["pred_grad"]
            ang = lo + (hi - lo) * float(torch.rand(1, generator=gen))
            seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen))
            after = torch.get_rng_state()
            if k_adv > 0:  # search for the worst rotation of this size
                counts = [int(c) for c in ccount[inp["session_ids"]].unique().tolist() if c > 0]
                gens0 = {c: A.to(inp["x"].device) for c, A in rotation_generators(counts, ang, seed).items()}

                def _lp(As):
                    x_a = apply_rotations(inp["x"], inp["session_ids"], ccount, As)  # float32, as in rotate_channels
                    torch.set_rng_state(rng_state)  # same token masks as the clean pass
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                        o_ = model(x=x_a, lengths=inp["lengths"], session_ids=inp["session_ids"], strata=inp["strata"])
                    return o_["pred_grad"].float()

                gens_adv, l_start = adversarial_generators(_lp, gens0, k_adv, th_adv)
                fm_log["rel_start"].append((l_start - float(l0)) / float(l0))
                x_rot = apply_rotations(inp["x"], inp["session_ids"], ccount, gens_adv)
            else:
                x_rot = rotate_channels(inp["x"], inp["session_ids"], ccount, ang, seed)
            torch.set_rng_state(rng_state)  # same token masks as the clean pass
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                o_rot = model(x=x_rot, lengths=inp["lengths"], session_ids=inp["session_ids"], strata=inp["strata"])
                rel = (o_rot["pred_grad"].float() - l0) / l0
                hinge = torch.relu(c_fm * ang**2 - rel)
            torch.set_rng_state(after)  # continue the main stream where the clean pass left it
            if torch.isfinite(hinge) and float(hinge) > 0:
                (w_fm * hinge).backward()
            fm_log["ang"].append(ang)
            fm_log["rel"].append(float(rel))
            fm_log["hinge"].append(float(hinge))
            del o_rot, x_rot
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip))
        if not np.isfinite(gn):
            skipped, consec = skipped + 1, consec + 1
            opt.zero_grad(set_to_none=True)
            if consec >= 20:
                raise RuntimeError("20 consecutive non-finite gradients; aborting.")
            continue
        consec = 0
        opt.step()
        sch.step()
        gns.append(gn)
        _accumulate(sums, cnts, out, ALL_METRICS)
        pbar.set_postfix(
            loss=f"{loss.item():.3f}",
            pred=f"{out['pred'].item():.3f}",
            sig=f"{out['sigreg'].item():.3f}",
            erank=f"{out['erank'].item():.0f}",
        )

    m = _means(sums, cnts)
    if fm_log:
        a_, r_ = np.array(fm_log["ang"]), np.array(fm_log["rel"])
        lowa = a_ < np.median(a_)
        m.update(
            fm_hinge=float(np.mean(fm_log["hinge"])),
            fm_rel=float(np.mean(r_)),
            fm_rel_small=float(np.mean(r_[lowa])) if lowa.any() else float("nan"),
            fm_rel_large=float(np.mean(r_[~lowa])) if (~lowa).any() else float("nan"),
            fm_ang=float(np.mean(a_)),
            fm_satisfied=float(np.mean(np.array(fm_log["hinge"]) == 0)),
        )
        if fm_log["rel_start"]:
            m.update(fm_rel_start=float(np.mean(fm_log["rel_start"])))
    m.update(
        skipped=skipped,
        grad_norm_mean=float(np.mean(gns)) if gns else float("nan"),
        grad_norm_max=float(np.max(gns)) if gns else float("nan"),
    )
    return m


@torch.no_grad()
def evaluate(model, loader, device, key, desc="Eval"):
    """Fixed RNG, so val values are comparable across epochs."""
    was_training = model.training
    model.eval()
    sums, cnts = defaultdict(float), defaultdict(int)
    use_amp = _amp_enabled(device)
    cuda = [torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(CONFIG.get("seed", 42))
            for batch in tqdm(loader, desc=desc, unit="batch", leave=False):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out = model(**to_inputs(batch, device, key))
                _accumulate(sums, cnts, out, ALL_METRICS)
        return _means(sums, cnts)
    finally:
        model.train(was_training)


def append_csv(path, row, fields):
    """Append a row; keys missing from the header are dropped."""
    exists = os.path.exists(path)
    if exists:  # resumed run: keep the column order
        with open(path, newline="", encoding="utf-8") as f:
            fields = next(csv.reader(f), None) or fields
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def build_monitor(args, key, train_ds, val_ds, device, anchor_sets=None):
    """Eval-mode statistics and a frozen linear CTC probe on the stage-2 sentences."""
    fkw = dict(cache_dir=args.cache_dir, splits_csv=args.splits_csv, regions=(key,), features=args.feats)
    probe_train, probe_val = FinetuneDataset("train", **fkw), FinetuneDataset("val", **fkw)
    names = {int(v): k for k, v in getattr(datasets_mod, "PARTICIPANTS", {}).items()}
    return PretrainMonitor(
        val_ds=val_ds,
        train_ds=train_ds,
        probe_train_ds=probe_train,
        probe_val_ds=probe_val,
        collate_fn=collate_fn,
        device=device,
        x_key=datasets_mod.X_KEY[key],
        probe_every=args.probe_every,
        amp=_amp_enabled(device),
        seed=args.seed,
        participant_names=names,
        sil_id=find_sil_id(getattr(datasets_mod, "text_to_ids", None)),
        anchor_sets=anchor_sets,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=REGIONS, required=True, help="i6v | s6v (spike band power)")
    ap.add_argument("--corpus", choices=["P1", "P2", "P3", "P3noIS"], default="P3")
    ap.add_argument(
        "--exclude-participants",
        type=str,
        default="",
        help="comma list left out of stage 1 entirely (subject transfer), e.g. T16",
    )
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--cache-dir", type=str, default=CONFIG.get("cache_dir", "cache"))
    ap.add_argument("--splits-csv", type=str, default=CONFIG.get("splits_csv", "cache/splits.csv"))
    ap.add_argument("--max-bins", type=int, default=600, help="random crop (train) / first window (val), in 20 ms bins")
    ap.add_argument("--recon-weight", type=float, default=None)
    ap.add_argument("--pred-depths", type=str, default=None, help='e.g. "2,3" or "" (final layer only)')
    ap.add_argument("--no-structured-mask", action="store_true")
    ap.add_argument("--stop-grad", action="store_true")
    ap.add_argument("--pooled-sigreg", action="store_true", help="single-stratum SIGReg (ablation)")
    ap.add_argument("--mask-ratio", type=float, default=None)
    ap.add_argument("--m-min", type=int, default=96, help="skip a stratum in a step if it has fewer valid tokens")
    ap.add_argument("--tau", type=float, default=0.3, help="pi_g ~ n_g^tau; negative = uniform over trials")
    ap.add_argument("--jset", action="append", default=[], help="JEPAConfig override name=value (repeatable)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=250)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument(
        "--patience",
        type=int,
        default=8,
        help="selection checks without improvement (epochs for val_loss, probe rounds for probe_per)",
    )
    ap.add_argument("--seed", type=int, default=CONFIG.get("seed", 42))
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="start from this checkpoint's weights (new optimiser and schedule, new folder)",
    )
    ap.add_argument(
        "--frame-margin",
        type=float,
        default=0.0,
        help="weight of the frame margin relu(c ang^2 - (L_rot - L) / L), where L_rot is the prediction loss after a random channel rotation of size ang (0 = off)",
    )
    ap.add_argument("--frame-margin-c", type=float, default=1.0, help="c: required relative increase at ang = 1")
    ap.add_argument("--frame-angles", type=str, default="0.1,1.0", help="ang ~ U(lo, hi)")
    ap.add_argument(
        "--frame-margin-adv",
        type=int,
        default=0,
        help="steepest-descent steps that search for the worst rotation of that size (0 = off)",
    )
    ap.add_argument(
        "--frame-margin-adv-step",
        type=float,
        default=0.5,
        help="each search step's great-circle angle (rad) on the fixed-size sphere",
    )
    ap.add_argument("--skip-final", action="store_true")
    ap.add_argument(
        "--dropout",
        type=float,
        default=CONFIG.get("pretrain_samba_dropout", 0.0),
        help="stage-1 encoder dropout (stage 2 keeps CONFIG['samba_dropout'])",
    )
    ap.add_argument("--no-monitor", action="store_true", help="skip eval-mode stats and the CTC probe")
    ap.add_argument(
        "--probe-every",
        type=int,
        default=CONFIG.get("pretrain_probe_every", 5),
        help="frozen linear CTC probe every N epochs (and at epoch 0); 0 = off",
    )
    ap.add_argument(
        "--select",
        choices=sorted(SELECT),
        default=None,
        help="checkpoint selection; default probe_phon_nll if the probe is on, else val_loss",
    )
    ap.add_argument("--preset", choices=sorted(PRESETS), default="none", help="objective preset (see top)")
    ap.add_argument("--ctc-weight", type=float, default=None, help="weight of the attempted-speech CTC anchor")
    ap.add_argument("--ctc-behaviours", type=str, default="AS", help="comma list of labelled behaviours")
    ap.add_argument(
        "--ctc-exclude-sessions",
        type=str,
        default="",
        help="comma list or @file of sessions whose labels the CTC term never uses; their trials stay in unlabelled",
    )
    ap.add_argument(
        "--exclude-texts-file",
        type=str,
        default="",
        help="sentence texts (one per line) removed from stage 1, labelled or not",
    )
    ap.add_argument(
        "--ctc-holdout",
        type=float,
        default=0.02,
        help="fraction of labelled Willett / Card trials whose labels are hidden, to monitor the anchor",
    )
    ap.add_argument("--recon-source", choices=["predictor", "encoder"], default=None)
    ap.add_argument("--pred-weight", type=float, default=None, help="weight of the latent JEPA prediction")
    ap.add_argument("--features", type=str, default="sbp", help="sbp only (threshold crossings are not used)")
    ap.add_argument(
        "--xday-swap",
        type=float,
        default=0.0,
        help="fraction of trials whose unmasked view goes through the input layer of the nearest earlier day (0 = off)",
    )
    ap.add_argument(
        "--sigreg-target",
        choices=["gaussian", "laplace"],
        default=None,
        help="gaussian = LeJEPA's N(0, I); laplace = independent Laplace marginals (run name gets _lap)",
    )
    ap.add_argument(
        "--tie-ratio",
        type=float,
        default=0.0,
        help="temporal tie across days, as a fraction of the main loss's gradient norm on the input layers (0 = off; run name gets _tie<value>)",
    )
    ap.add_argument(
        "--sigreg-lamb",
        type=float,
        default=None,
        help="lamb in (1 - lamb) * prediction + lamb * SIGReg (default from the config / preset; run name gets _lam<value>)",
    )
    ap.add_argument(
        "--mv-weight",
        type=float,
        default=None,
        help="multi-view LeJEPA term: pull trials with the same text (other behaviour / session) together",
    )
    ap.add_argument("--mv-segments", type=int, default=None, help="time segments per trial for the multi-view term")
    ap.add_argument("--mv-behaviours", type=str, default="AS,IS", help="behaviours that can be views")
    ap.add_argument(
        "--mv-corpus",
        choices=["all", "sentence", "word"],
        default="all",
        help="texts that can form views (scope global); sentence keeps the word tasks held out",
    )
    ap.add_argument(
        "--mv-scope",
        choices=["participant", "global"],
        default="participant",
        help="participant: same-text groups per participant | global: balanced pairs of three kinds",
    )
    ap.add_argument(
        "--mv-kinds", type=str, default="behaviour,session,participant", help="pair kinds for --mv-scope global"
    )
    ap.add_argument(
        "--mv-align",
        choices=["segments", "ctc"],
        default=None,
        help="compare views by time segments or phoneme by phoneme (CTC forced alignment)",
    )
    ap.add_argument("--mv-align-warmup", type=int, default=None, help="steps of segment views before ctc alignment")
    ap.add_argument(
        "--mv-exclude-sessions",
        type=str,
        default="",
        help="sessions whose trials never form views (e.g. the held-out new days; scope global)",
    )
    ap.add_argument(
        "--mv-exclude-keys", type=str, default="", help="trial keys (one per line) that never form views; scope global"
    )
    ap.add_argument(
        "--mv-balance-corpus", action="store_true", help="scope global: draw pairs evenly over (kind, corpus)"
    )
    ap.add_argument(
        "--session-input",
        choices=["linear", "day"],
        default="linear",
        help="linear: per-session C*F->d | day: per-session C->C_max + shared projection",
    )
    ap.add_argument("--mv-groups-per-batch", type=int, default=8, help="groups (scope participant) / pairs (global)")
    ap.add_argument("--mv-views", type=int, default=2, help="views drawn per group (distinct session/behaviour)")
    ap.add_argument(
        "--mv-behaviour-share",
        type=float,
        default=0.5,
        help="share of group draws for cross-behaviour groups (rest: cross-session); negative = uniform",
    )
    args = ap.parse_args()
    if "cache_full" in f"{args.cache_dir} {args.splits_csv}":
        raise SystemExit("the full input (cache_full/: TX + every array) is not used; spike band power only")
    args.feats = tuple(f.strip() for f in args.features.split(",") if f.strip())
    if args.feats != ("sbp",):
        raise SystemExit("threshold crossings are not used: --features sbp only")
    probe_on = not args.no_monitor and args.probe_every > 0
    if args.select is None:
        args.select = "probe_phon_nll" if probe_on else "val_loss"
    if args.select.startswith("probe_") and not probe_on:
        raise SystemExit(f"--select {args.select} needs the probe (--probe-every > 0 and no --no-monitor)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = REGION_KEY[args.region]
    tau = None if args.tau < 0 else args.tau

    # data
    dkw = dict(
        exclude_participants=tuple(p.strip() for p in args.exclude_participants.split(",") if p.strip()),
        cache_dir=args.cache_dir,
        splits_csv=args.splits_csv,
        corpus=args.corpus,
        regions=(key,),
        max_bins=args.max_bins,
        features=args.feats,
    )
    if args.exclude_texts_file:  # e.g. the Card T15 val/test texts
        with open(args.exclude_texts_file) as f:
            dkw["exclude_texts"] = frozenset(" ".join(line.lower().split()) for line in f if line.strip())
    ctc_xs = args.ctc_exclude_sessions
    if ctc_xs.startswith("@"):
        with open(ctc_xs[1:]) as f:
            ctc_xs = ",".join(line.strip() for line in f if line.strip())
    ctc_xs = tuple(x.strip() for x in ctc_xs.split(",") if x.strip())
    args.ctc_exclude_sessions = ",".join(ctc_xs)  # store the resolved list in run_config.json
    train_ds, val_ds = PretrainDataset("train", **dkw), PretrainDataset("val", **dkw)
    assert_no_leak(train_ds, args.splits_csv)
    report_strata(train_ds, tau, args.batch_size)
    session_map = json.load(open(Path(args.splits_csv).parent / "session_map.json"))
    n_sessions = len(session_map)  # global ids, so stage 2 can reuse them
    splits_hash = hashlib.md5(open(args.splits_csv, "rb").read()).hexdigest()[:12]
    logger.info(
        "Train %d | Val %d | corpus %s | region %s | features %s | sessions %d | amp=%s | splits %s",
        len(train_ds),
        len(val_ds),
        args.corpus,
        args.region,
        "+".join(args.feats),
        n_sessions,
        _amp_enabled(device),
        splits_hash,
    )

    cfg, jcfg = dataclasses.replace(build_samba_cfg(), dropout=args.dropout), build_jepa_cfg(args)

    # phoneme labels for the CTC term
    tr_items, va_items, coll = train_ds, val_ds, collate_fn
    if jcfg.ctc_weight > 0:
        t2i = getattr(datasets_mod, "text_to_ids", None)
        if t2i is None:
            raise SystemExit("ctc_weight > 0 needs text_to_ids from src.data.datasets / helper")
        behaviours = tuple(b.strip() for b in args.ctc_behaviours.split(",") if b.strip())
        if "IS" in behaviours:
            logger.warning(
                "Inner speech is labelled in stage 1: stage 2 then fine-tunes on data the encoder "
                "already saw WITH labels, which confounds the scratch vs pre-trained comparison."
            )
        lkw = dict(
            behaviours=behaviours,
            frame_len=cfg.frame_len,
            hop=cfg.frame_hop,
            n_classes=jcfg.ctc_classes,
            blank=jcfg.ctc_blank,
        )
        tr_items = WithPhonemeLabels(
            train_ds, t2i, name="train", holdout_frac=args.ctc_holdout, seed=args.seed, exclude_sessions=ctc_xs, **lkw
        )
        va_items = WithPhonemeLabels(val_ds, t2i, name="val (monitoring only)", **lkw)
        coll = make_collate(collate_fn)

    n_samples = args.steps_per_epoch * args.batch_size
    opts = {
        "batch_size": args.batch_size,
        "num_workers": CONFIG.get("num_workers", 4),
        "pin_memory": device.type == "cuda",
        "collate_fn": coll,
    }
    if jcfg.mv_weight > 0:
        from src.data.multiview import (
            MultiViewBatchSampler,
            MultiViewPairSampler,
            WithViewGroups,
            balanced_group_probs,
            build_view_groups,
            build_view_pairs,
            with_group_collate,
        )

        full_bins = [len(v if v is not None else d) for v, d in train_ds.arrays]
        mv_beh = tuple(b.strip() for b in args.mv_behaviours.split(",") if b.strip())
        if args.mv_scope == "global":
            eligible = None
            if jcfg.mv_align == "ctc":  # views need a visible phoneme label
                hidden = getattr(tr_items, "_hidden", set())
                eligible = np.array([y is not None and i not in hidden for i, y in enumerate(tr_items.labels)])
            excl = {s.strip() for s in args.mv_exclude_sessions.split(",") if s.strip()}
            if excl:  # trials of these sessions stay unpaired
                keep = ~train_ds.meta.session.isin(excl).to_numpy()
                eligible = keep if eligible is None else (eligible & keep)
                logger.info("Multi-view: %d trials of %s never form views", int((~keep).sum()), sorted(excl))
            if args.mv_exclude_keys:  # e.g. the evaluation half of the word trials
                with open(args.mv_exclude_keys) as f:
                    xkeys = {line.strip() for line in f if line.strip()}
                keep = ~train_ds.meta.key.isin(xkeys).to_numpy()
                eligible = keep if eligible is None else (eligible & keep)
                logger.info(
                    "Multi-view: %d trials listed in %s never form views (%d keys in the file)",
                    int((~keep).sum()),
                    args.mv_exclude_keys,
                    len(xkeys),
                )
            kinds = tuple(k.strip() for k in args.mv_kinds.split(",") if k.strip())
            corpora = None if args.mv_corpus == "all" else (args.mv_corpus,)
            group_of, groups, pairs = build_view_pairs(
                train_ds.meta, full_bins, mv_beh, args.max_bins, eligible, kinds, corpora
            )
            group_corpus = None
            if args.mv_balance_corpus:
                first = [next(iter(g.values()))[0] for g in groups]  # one text per group, so any member will do
                group_corpus = [
                    "word" if len(str(train_ds.meta.text.iat[i]).split()) == 1 else "sentence" for i in first
                ]
            bsampler = MultiViewPairSampler(
                train_ds.stratum,
                tau,
                groups,
                pairs,
                args.batch_size,
                args.steps_per_epoch,
                args.mv_groups_per_batch,
                seed=args.seed,
                group_corpus=group_corpus,
            )
            desc = f"{args.mv_groups_per_batch} pairs (kinds {'/'.join(bsampler.kinds)}, balanced)"
        else:
            group_of, groups, cross_beh = build_view_groups(
                train_ds.meta, full_bins, mv_beh, args.max_bins, args.mv_scope
            )
            probs = balanced_group_probs(cross_beh, args.mv_behaviour_share) if args.mv_behaviour_share >= 0 else None
            bsampler = MultiViewBatchSampler(
                train_ds.stratum,
                tau,
                groups,
                args.batch_size,
                args.steps_per_epoch,
                args.mv_groups_per_batch,
                args.mv_views,
                seed=args.seed,
                group_probs=probs,
            )
            desc = f"{args.mv_groups_per_batch} groups x {args.mv_views} views"
        train_loader = DataLoader(
            WithViewGroups(tr_items, group_of),
            batch_sampler=bsampler,
            num_workers=opts["num_workers"],
            pin_memory=opts["pin_memory"],
            collate_fn=with_group_collate(coll),
        )
        logger.info(
            "Multi-view term: weight %.2f, views by %s (%s), %s per batch of %d",
            jcfg.mv_weight,
            jcfg.mv_align,
            (
                f"{jcfg.mv_segments} segments"
                if jcfg.mv_align == "segments"
                else f"phoneme tokens after {jcfg.mv_align_warmup} steps"
            ),
            desc,
            args.batch_size,
        )
    else:
        sampler = stratum_sampler(train_ds.stratum, tau, n_samples, seed=args.seed) if tau is not None else None
        train_loader = DataLoader(tr_items, shuffle=sampler is None, sampler=sampler, drop_last=True, **opts)
    val_loader = DataLoader(
        va_items, args.batch_size, collate_fn=coll, sampler=list(np.random.default_rng(0).permutation(len(val_ds)))
    )

    # model
    channel_counts = datasets_mod.session_channel_counts(args.cache_dir, args.splits_csv, key, len(args.feats))
    assert len(channel_counts) == n_sessions
    model = RegionJEPA(args.region, channel_counts, cfg, jcfg).to(device)
    xday = None
    if args.xday_swap > 0:  # same neighbour rule as --layer-swap in finetune_ctc.py
        import re

        def _date(s):
            m = re.search(r"(\d{4})\.(\d{2})\.(\d{2})", s)
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None

        tr_sess = sorted(set(train_ds.meta.session))
        tr_part = train_ds.meta.groupby("session").participant.first().to_dict()
        swap_to = torch.arange(n_sessions)
        for s_ in tr_sess:
            cands = [
                t
                for t in tr_sess
                if t != s_
                and tr_part[t] == tr_part[s_]
                and t.split(":")[0] == s_.split(":")[0]
                and _date(t)
                and _date(s_)
                and channel_counts[session_map[t]] == channel_counts[session_map[s_]]
            ]
            if not cands:
                continue
            earlier = [t for t in cands if _date(t) < _date(s_)]
            nb = max(earlier, key=_date) if earlier else min(cands, key=_date)
            swap_to[session_map[s_]] = session_map[nb]
        n_nb = int((swap_to != torch.arange(n_sessions)).sum())
        xday = (swap_to.to(device), torch.Generator().manual_seed(args.seed + 7), args.xday_swap)
        logger.info(
            "Cross-day views p=%.2f: %d of %d stage-1 sessions have a neighbour day (label-free: masked view "
            "and CTC anchor keep their own layer)",
            args.xday_swap,
            n_nb,
            len(tr_sess),
        )
    logger.info(
        "Parameters: %.1fM | stage-1 encoder dropout %.2f | select on %s",
        sum(p.numel() for p in model.parameters()) / 1e6,
        cfg.dropout,
        args.select,
    )

    anchor_sets = None
    if jcfg.ctc_weight > 0:
        anchor_sets = {"kunzAS_val": (Subset(va_items, va_items.labelled_indices()), coll)}
        shown = tr_items.revealed()
        for dset, idx in tr_items.holdout.items():
            anchor_sets[f"{dset}AS_hold"] = (Subset(shown, idx), coll)
    monitor = None if args.no_monitor else build_monitor(args, key, train_ds, val_ds, device, anchor_sets)
    csv_fields = BASE_CSV_FIELDS + (monitor.fields if monitor else []) + ["epoch_min"]
    sel_key, sel_sign = SELECT[args.select]

    steps = len(train_loader) * args.epochs
    opt, sch = get_optimizer_and_scheduler(model, args.lr, args.weight_decay, args.warmup_steps, steps)
    meta = {
        "session_map": session_map,
        "corpus": args.corpus,
        "regions": [key],
        "splits_hash": splits_hash,
        "features": list(args.feats),
    }

    start, best, bad, best_epoch = 0, float("inf"), 0, None
    if args.init_from:
        if args.resume:
            raise SystemExit("--init-from and --resume are exclusive")
        st_ = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(st_["model"], strict=True)
        logger.info("Initialised from %s (epoch %s); new optimiser and schedule", args.init_from, st_.get("epoch"))
        del st_
    fm = None
    if args.frame_margin > 0:
        lo_, hi_ = (float(v) for v in args.frame_angles.split(","))
        fm = (
            args.frame_margin,
            args.frame_margin_c,
            lo_,
            hi_,
            torch.Generator().manual_seed(args.seed + 21),
            torch.as_tensor(list(channel_counts), device=device),
        )
        logger.info("Frame margin: w %g, c %g, angles U(%g, %g)", args.frame_margin, args.frame_margin_c, lo_, hi_)
        if args.frame_margin_adv > 0:
            fm = fm + (args.frame_margin_adv, args.frame_margin_adv_step)
            logger.info(
                "Frame margin adversarial: %d search steps of %g rad", args.frame_margin_adv, args.frame_margin_adv_step
            )
    elif args.frame_margin_adv > 0:
        raise SystemExit("--frame-margin-adv needs --frame-margin > 0")
    if args.resume:
        st = torch.load(args.resume, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sch.load_state_dict(st["scheduler"])
        start, bad = st["epoch"] + 1, st["patience_counter"]
        if st.get("select", "val_loss") == args.select:
            best = st.get("best_score", st["best_val_loss"])
        else:
            logger.warning(
                "Resuming with --select %s (checkpoint used %s): best score reset.",
                args.select,
                st.get("select", "val_loss"),
            )
            bad = 0
        save_dir = os.path.dirname(os.path.abspath(args.resume))
    else:
        name = f"jepa_{args.region}_{args.corpus}_{'pooled' if args.pooled_sigreg else 'strat'}{('_' + args.tag) if args.tag else ''}"
        name += f"_xday{args.xday_swap:g}" if args.xday_swap > 0 else ""
        name += "_lap" if jcfg.sigreg_target == "laplace" else ""
        name += f"_lam{args.sigreg_lamb:g}" if args.sigreg_lamb is not None else ""
        name += f"_tie{args.tie_ratio:g}" if args.tie_ratio > 0 else ""
        name += f"_fm{args.frame_margin:g}" if args.frame_margin > 0 else ""
        name += f"_adv{args.frame_margin_adv}" if args.frame_margin > 0 and args.frame_margin_adv > 0 else ""
        name += "_" + "".join(args.feats) if args.feats != ("sbp",) else ""
        name += "_no" + args.exclude_participants.replace(",", "") if args.exclude_participants else ""
        save_dir = os.path.join(CONFIG.get("save_dir", "./checkpoints/"), f"{name}_{datetime.now():%Y%m%d_%H%M%S}")
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "samba": dataclasses.asdict(cfg),
                    "jepa": dataclasses.asdict(jcfg),
                    "args": vars(args),
                    "tau": tau,
                    "steps_total": steps,
                    "n_train": len(train_ds),
                    "n_val": len(val_ds),
                    "splits_hash": splits_hash,
                    "config": CONFIG,
                },
                f,
                indent=2,
                default=str,
            )

    best_path, last_path = os.path.join(save_dir, "best_model.pt"), os.path.join(save_dir, "last.pt")
    encoder_only_path, csv_path = os.path.join(save_dir, "encoder_only.pt"), os.path.join(save_dir, "metrics.csv")
    logger.info("Saving to %s", save_dir)

    if monitor and start == 0:  # reference rows: raw frames and random encoder
        append_csv(csv_path, {"epoch": 0, **monitor.run(model, 0)}, csv_fields)
        _release_cuda_cache(device)

    for epoch in range(start, args.epochs):
        t0 = time.time()
        logger.info(f"{_C.BOLD}{_C.BLUE}Epoch {epoch + 1}/{args.epochs} ({args.steps_per_epoch} steps){_C.RESET}")
        tm = train_epoch(model, train_loader, opt, sch, device, epoch, key, xday, fm)
        if fm is not None:
            fml = {
                k: tm[k]
                for k in (
                    "fm_hinge",
                    "fm_rel",
                    "fm_rel_small",
                    "fm_rel_large",
                    "fm_ang",
                    "fm_satisfied",
                    "fm_rel_start",
                )
                if k in tm
            }
            logger.info("Frame margin: " + "  ".join(f"{k} {v:.4f}" for k, v in fml.items()))
            with open(os.path.join(save_dir, "frame_margin.jsonl"), "a") as f_:
                f_.write(json.dumps({"epoch": epoch + 1, **fml}) + "\n")
        logger.info(
            "Train "
            + "  ".join(f"{k} {tm[k]:.4f}" for k in METRICS)
            + f"  active {tm['strata_active']:.1f}/{tm['strata_present']:.1f}"
            + f"  gn {tm['grad_norm_mean']:.2f}/{tm['grad_norm_max']:.2f}  skipped {tm['skipped']}"
            + (f"  ctc_frac {tm['ctc_frac']:.2f}" if jcfg.ctc_weight > 0 else "")
            + (
                f"  mv {tm['mv']:.4f} mv_skill {tm['mv_skill']:.3f} mv_groups {tm['mv_groups']:.1f}"
                f" mv_aligned {tm['mv_aligned']:.2f}"
                if jcfg.mv_weight > 0
                else ""
            )
        )
        row = {
            "epoch": epoch + 1,
            "lr": sch.get_last_lr()[0],
            "skipped": tm["skipped"],
            "grad_norm_mean": tm["grad_norm_mean"],
            "grad_norm_max": tm["grad_norm_max"],
        }
        row.update({f"train_{k}": tm[k] for k in ALL_METRICS})

        vm = evaluate(model, val_loader, device, key, f"Epoch {epoch + 1} Val")
        logger.info("Val   " + "  ".join(f"{k} {vm[k]:.4f}" for k in METRICS))
        row.update({f"val_{k}": vm[k] for k in ALL_METRICS})
        mm = monitor.run(model, epoch + 1) if monitor else {}
        _release_cuda_cache(device)
        row.update(mm)

        # checkpoint selection, on epochs where the metric exists
        values = {"val_loss": vm["loss"], "val_pred_skill_trial": vm["pred_skill_trial"], **mm}
        v, stop = values.get(sel_key), False
        if v is not None and math.isfinite(v):
            if sel_sign * v < best:
                best, bad, best_epoch = sel_sign * v, 0, epoch + 1
                torch.save(
                    checkpoint_dict(
                        model,
                        args,
                        meta,
                        epoch=epoch,
                        best_val_loss=best,
                        best_score=best,
                        select=args.select,
                        monitor=mm,
                    ),
                    best_path,
                )
                torch.save(
                    {
                        "encoder": model.encoder_state_dict(),
                        "region": model.region,
                        "cfg": dataclasses.asdict(model.cfg),
                        "ctc_head": ctc_head_state(model),
                        "channel_counts": model.channel_counts,
                        "epoch": epoch,
                        "select": args.select,
                        sel_key: v,
                        **meta,
                    },
                    encoder_only_path,
                )
                logger.info(f"{_C.GREEN}Saved best model ({sel_key} {v:.4f}) -> {best_path}{_C.RESET}")
            else:
                bad += 1
                logger.info(
                    f"{_C.YELLOW}No improvement in {sel_key} ({v:.4f}): patience {bad}/{args.patience}{_C.RESET}"
                )
                stop = bad >= args.patience

        row["epoch_min"] = (time.time() - t0) / 60
        torch.save(
            checkpoint_dict(
                model,
                args,
                meta,
                optimizer=opt.state_dict(),
                scheduler=sch.state_dict(),
                epoch=epoch,
                best_val_loss=best,
                best_score=best,
                select=args.select,
                patience_counter=bad,
            ),
            last_path,
        )
        append_csv(csv_path, row, csv_fields)
        if stop:
            logger.info("Early stopping triggered.")
            break

    logger.info(
        "Pre-training complete. Best %s: %s at epoch %s.",
        sel_key,
        "-" if not math.isfinite(best) else f"{sel_sign * best:.4f}",
        best_epoch or "(see best_model.pt)",
    )
    if args.skip_final or not os.path.exists(best_path):
        return
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    final = evaluate(model, val_loader, device, key, "Final val")
    with open(os.path.join(save_dir, "val_results.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)


if __name__ == "__main__":
    main()
