#!/usr/bin/env python3
"""Stage 2: CTC fine-tuning on labelled imagined sentences.

  python scripts/core/finetune_ctc.py --cell A                                   # from scratch
  python scripts/core/finetune_ctc.py --cell C --pretrained <stage-1 run>/last.pt
  python scripts/core/finetune_ctc.py --cell A --arch gru                        # RNN baseline

Keeps the checkpoint with the best val PER, then picks a blank penalty on val.
--eval-test also scores the test split.
"""

import argparse
import csv
import dataclasses
import json
import logging
import math
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from config.config import CONFIG
import src.data.datasets as datasets_mod
from src.data.datasets import FinetuneDataset, collate_fn
from src.models.jepa.monitor import ctc_collapse, edit_distance, find_sil_id, per_by_participant
from src.models.samba.samba import SambaConfig
from src.models.samba.session_samba import SessionSambaEncoder

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f"logs/finetune_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

REGION_KEY = {"i6v": "v", "s6v": "d"}  # spike band power only
CELLS = {"A": (False, 0), "B": (True, 3), "C": (True, 0)}  # (pre-trained encoder?, frozen epochs)
ARCH_KEYS = (
    "d_model",
    "n_enc_layers",
    "n_dec_layers",
    "d_state",
    "n_heads",
    "window",
    "causal_attn",
    "use_mamba_ssm",
    "mlp_ratio",
    "frame_len",
    "frame_hop",
)
CSV_FIELDS = [
    "epoch",
    "lr",
    "train_ctc",
    "val_ctc",
    "val_per",
    "val_per_micro",
    "val_per_nosil",
    "val_per_50word",
    "val_per_125k",
    "val_len_ratio",
    "encoder_frozen",
    "epoch_min",
]
SSL_FIELDS = ["train_ssl", "train_ssl_pred", "train_ssl_recon", "train_ssl_sigreg", "train_ssl_skill_trial"]
ADV_FIELDS = ["train_adv", "adv_acc_src", "adv_acc_tgt", "adv_alpha", "adv_feat_rms"]
BLANK_PENALTIES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)


def gaussian_smooth(x, sigma):
    """Gaussian smoothing over time, x [T, C]."""
    if sigma <= 0 or x.size(0) == 0:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1).repeat(x.size(1), 1, 1)
    y = F.pad(x.t().unsqueeze(0).float(), (r, r), mode="replicate")
    return F.conv1d(y, k, groups=x.size(1)).squeeze(0).t().contiguous().to(x.dtype)


class Labelled(Dataset):
    """FinetuneDataset items with phonemes, text and task, optionally smoothed."""

    def __init__(self, ds, smooth_sigma=0.0, indices=None):
        self.ds, self.smooth_sigma = ds, smooth_sigma
        self.idx = list(range(len(ds))) if indices is None else list(indices)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        i = self.idx[i]
        item = self.ds[i]
        if "phonemes" not in item:
            item["phonemes"] = self.ds.phonemes[i]
        if "text" not in item:
            item["text"] = self.ds.text[i]
        if "task" not in item and hasattr(self.ds, "task"):
            item["task"] = self.ds.task[i]
        if self.smooth_sigma > 0:
            for k in ("x_v", "x_d", "x_a"):
                if k in item:
                    item[k] = gaussian_smooth(item[k], self.smooth_sigma)
        return item


class Unlabelled(Dataset):
    """The same items without any label: target trials for --adv-weight."""

    def __init__(self, ds, smooth_sigma=0.0, indices=None):
        self.inner = Labelled(ds, smooth_sigma, indices)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, i):
        item = dict(self.inner[i])
        for k in ("phonemes", "text", "task", "phoneme_ids", "phoneme_lengths"):
            item.pop(k, None)
        return item


class _GradReverse(torch.autograd.Function):
    """Gradient reversal (Ganin & Lempitsky 2015)."""

    @staticmethod
    def forward(ctx, x, coef):
        ctx.coef = float(coef)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.coef * g, None


def grad_reverse(x, coef):
    return _GradReverse.apply(x, coef)


def align_alpha(kappa, omega):
    """Gradient-reversal schedule of ALIGN (Zhang et al. 2026), kappa in [0, 1]."""
    kappa = min(max(float(kappa), 0.0), 1.0)
    return 0.5 + 0.5 * math.sin(omega * math.pi * kappa - math.pi / 2)


class DomainHeads(nn.Module):
    """ALIGN's domain classifier: one small MLP per labelled training day.
    A source frame is scored by its own day's head (label 1), a target frame by every head (label 0).
    """

    def __init__(self, n_heads, d, hidden=256, dropout=0.1, norm=False):
        super().__init__()
        self.norm = norm  # layer-normalise every input frame

        def lin(*shape, fan_in):
            return nn.Parameter(torch.empty(*shape).uniform_(-1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in)))

        self.W1, self.b1 = lin(n_heads, d, hidden, fan_in=d), lin(n_heads, hidden, fan_in=d)
        self.W2, self.b2 = lin(n_heads, hidden, hidden, fan_in=hidden), lin(n_heads, hidden, fan_in=hidden)
        self.w3, self.b3 = lin(n_heads, hidden, fan_in=hidden), lin(n_heads, fan_in=hidden)
        self.drop = nn.Dropout(dropout)

    def _in(self, f):
        return F.layer_norm(f, f.shape[-1:]) if self.norm else f

    def head(self, f, k):  # (n, d) -> (n,)
        f = self._in(f)
        h = self.drop(F.relu(f @ self.W1[k] + self.b1[k]))
        h = self.drop(F.relu(h @ self.W2[k] + self.b2[k]))
        return h @ self.w3[k] + self.b3[k]

    def all_heads(self, f):  # (n, d) -> (H, n)
        f = self._in(f)
        h = self.drop(F.relu(torch.einsum("nd,hdk->hnk", f, self.W1) + self.b1[:, None]))
        h = self.drop(F.relu(torch.einsum("hnk,hkj->hnj", h, self.W2) + self.b2[:, None]))
        return torch.einsum("hnj,hj->hn", h, self.w3) + self.b3[:, None]

    def loss(self, f_src, head_src, f_tgt):
        """Source + target loss and the two accuracies."""
        l_src, n_ok, n = f_src.new_zeros(()), 0, 0
        for k in head_src.unique().tolist():
            sel = head_src == k
            z = self.head(f_src[sel], k)
            l_src = l_src + F.binary_cross_entropy_with_logits(z, torch.ones_like(z), reduction="sum")
            n_ok += int((z > 0).sum())
            n += z.numel()
        l_src = l_src / max(1, n)
        zt = self.all_heads(f_tgt)
        l_tgt = F.binary_cross_entropy_with_logits(zt, torch.zeros_like(zt))
        return l_src + l_tgt, n_ok / max(1, n), float((zt < 0).float().mean())


def valid_frames(feat, flen, n_max, gen):
    """Sample up to n_max valid frames; returns them and their row indices."""
    keep = torch.arange(feat.size(1), device=feat.device)[None] < flen.to(feat.device)[:, None]
    rows = keep.nonzero(as_tuple=False)
    if rows.size(0) > n_max:
        rows = rows[torch.randperm(rows.size(0), generator=gen)[:n_max].to(rows.device)]
    return feat[rows[:, 0], rows[:, 1]], rows[:, 0]


def augment(x, lengths, rng, mask_frac, min_w, max_w, noise_std, offset_std):
    """Time masking, white noise and a constant offset per channel. x [B, C, T]."""
    B, C, T = x.shape
    if mask_frac > 0:
        keep = torch.ones(B, T, dtype=torch.bool)
        for i in range(B):
            L = int(lengths[i])
            target, covered, guard = int(mask_frac * L), 0, 0
            while covered < target and guard < 200:
                w = rng.randint(min_w, max_w)
                s = rng.randint(0, max(0, L - w))
                keep[i, s : s + w] = False
                covered, guard = int((~keep[i, :L]).sum()), guard + 1
        x = x * keep.to(x.device)[:, None, :]
    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x)
    if offset_std > 0:
        x = x + offset_std * torch.randn(B, C, 1, device=x.device)
    valid = torch.arange(T, device=x.device)[None] < lengths.to(x.device)[:, None]
    return x * valid[:, None, :]


def _gauss_kernel(sigma):
    if sigma <= 0:
        return torch.ones(1, 1, 1)
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    return (k / k.sum()).view(1, 1, -1)


class CTCModel(nn.Module):
    """Samba encoder + linear CTC head. smooth_sigma > 0 smooths the input after augmentation."""

    def __init__(self, channel_counts, cfg: SambaConfig, n_classes, input_layer="linear", smooth_sigma=0.0):
        super().__init__()
        self.encoder = SessionSambaEncoder(channel_counts, cfg, input_layer)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.d_model, n_classes)
        self.smooth_sigma = smooth_sigma
        self.register_buffer("smooth_k", _gauss_kernel(smooth_sigma), persistent=False)

    def forward(self, x, lengths, session_ids, return_block=None):
        """return_block (1-based) also returns the output of that encoder block."""
        if self.smooth_sigma > 0:
            C, r = x.size(1), self.smooth_k.size(-1) // 2
            x = F.conv1d(F.pad(x.float(), (r, r), mode="replicate"), self.smooth_k.expand(C, 1, -1), groups=C)
            x = x * (torch.arange(x.size(-1), device=x.device)[None] < lengths.to(x.device)[:, None])[:, None]
        if return_block:
            h, flen, _, inter = self.encoder(x, lengths, return_intermediate=True, session_ids=session_ids)
            return self.head(self.drop(h)), flen, inter[return_block - 1]
        h, flen, _ = self.encoder(x, lengths, session_ids=session_ids)
        return self.head(self.drop(h)), flen


class GRUCTCModel(nn.Module):
    """RNN baseline (Willett et al. 2023)."""

    def __init__(
        self,
        channel_counts,
        n_classes,
        units=1024,
        layers=5,
        kernel=32,
        stride=4,
        bidirectional=False,
        dropout=0.4,
        smooth_sigma=2.0,
    ):
        super().__init__()
        self.channel_counts, self.K, self.S = list(channel_counts), kernel, stride
        D = self.D = max(channel_counts)
        self.encoder = nn.Module()
        self.encoder.day = nn.ModuleDict()
        for s, c in enumerate(channel_counts):
            if c > 0:
                lin = nn.Linear(c, D)
                with torch.no_grad():
                    lin.weight.copy_(torch.eye(D, c))
                    lin.bias.zero_()
                self.encoder.day[str(s)] = lin
        self.encoder.gru = nn.GRU(
            D * kernel, units, layers, batch_first=True, dropout=dropout, bidirectional=bidirectional
        )
        self.head = nn.Linear(units * (2 if bidirectional else 1), n_classes)
        r = max(1, int(math.ceil(3 * smooth_sigma))) if smooth_sigma > 0 else 0
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / max(smooth_sigma, 1e-6)) ** 2)
        self.register_buffer("smooth_k", (k / k.sum()).view(1, 1, -1), persistent=False)

    def forward(self, x, lengths, session_ids):
        B, C, T = x.shape
        x = x.float()
        r = self.smooth_k.size(-1) // 2
        if r:
            x = F.conv1d(F.pad(x, (r, r), mode="replicate"), self.smooth_k.expand(C, 1, -1), groups=C)
        h = x.new_zeros(B, self.D, T)
        for s in session_ids.unique().tolist():
            idx = (session_ids == s).nonzero(as_tuple=True)[0]
            c = self.channel_counts[s]
            h[idx] = self.encoder.day[str(s)](x[idx, :c].transpose(1, 2)).transpose(1, 2)
        h = F.softsign(h)
        valid = torch.arange(T, device=x.device)[None] < lengths.to(x.device)[:, None]
        h = h * valid[:, None]
        if T < self.K:
            h = F.pad(h, (0, self.K - T))
        fr = h.unfold(-1, self.K, self.S).permute(0, 2, 1, 3).reshape(B, -1, self.D * self.K)  # [B, N, D*K]
        flen = ((lengths.to(x.device) - self.K) // self.S + 1).clamp(min=1, max=fr.size(1))
        with torch.autocast(device_type=x.device.type, enabled=False):  # cuDNN RNNs have no bf16
            packed = nn.utils.rnn.pack_padded_sequence(fr.float(), flen.cpu(), batch_first=True, enforce_sorted=False)
            y, _ = self.encoder.gru(packed)
            y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=fr.size(1))
            return self.head(y), flen


def make_model(args, cfg, channel_counts):
    """args is a namespace or a saved args dict."""
    g = (lambda k, d=None: args.get(k, d)) if isinstance(args, dict) else (lambda k, d=None: getattr(args, k, d))
    if g("arch", "samba") == "gru":
        dropout = g("dropout")
        return GRUCTCModel(
            channel_counts,
            g("n_classes", 41),
            g("gru_units", 1024),
            g("gru_layers", 5),
            g("gru_kernel", 32),
            g("gru_stride", 4),
            bool(g("gru_bidirectional", False)),
            0.4 if dropout is None else dropout,
            g("gru_smooth", 2.0),
        )
    return CTCModel(
        channel_counts, cfg, g("n_classes", 41), g("session_input", "linear") or "linear", g("model_smooth", 0.0) or 0.0
    )


def session_input_layers(encoder, n_sessions):
    """(name, module) of the ModuleList / ModuleDict with one entry per session."""
    found = [
        (n, m)
        for n, m in encoder.named_modules()
        if isinstance(m, (nn.ModuleList, nn.ModuleDict)) and len(m) == n_sessions
    ]
    if len(found) != 1:
        lists = [(n, len(m)) for n, m in encoder.named_modules() if isinstance(m, (nn.ModuleList, nn.ModuleDict))]
        raise SystemExit(
            f"expected one ModuleList with {n_sessions} entries in the encoder, found {len(found)}; "
            f"module lists: {lists}"
        )
    return found[0]


def _session_date(s):
    m = re.search(r"(\d{4})\.(\d{2})\.(\d{2})", s)
    return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def stage1_trained_sessions(splits_csv, behaviours):
    """Sessions whose labels stage 1 could use."""
    m = pd.read_csv(splits_csv, keep_default_na=False)
    if "feature" in m.columns:
        m = m[m.feature == "sbp"]
    lab = m.behaviour.isin(behaviours) & m.split.isin(["train", "aux"]) & m.text.ne("") & m.text.str.lower().ne("rest")
    return set(m.loc[lab, "session"]), m.groupby("session").participant.first().to_dict()


def build_samba_cfg():
    kw = {k: CONFIG[f"samba_{k}"] for k in SambaConfig.__dataclass_fields__ if f"samba_{k}" in CONFIG}
    return SambaConfig(**kw)


def load_pretrained(model, path, cfg, channel_counts, init_head):
    ck = torch.load(path, map_location="cpu")
    if "encoder" not in ck:
        raise SystemExit(f"{path}: no 'encoder' entry (keys: {sorted(ck)})")
    if "cfg" in ck:
        diff = {k: (ck["cfg"].get(k), getattr(cfg, k)) for k in ARCH_KEYS if ck["cfg"].get(k) != getattr(cfg, k)}
        if diff:
            raise SystemExit(f"encoder architecture differs from CONFIG (checkpoint, CONFIG): {diff}")
    if ck.get("channel_counts") is not None and list(ck["channel_counts"]) != list(channel_counts):
        raise SystemExit("channel_counts differ between the checkpoint and this run's session map")
    model.encoder.load_state_dict(ck["encoder"], strict=True)
    logger.info("Loaded pre-trained encoder from %s (stage-1 epoch %s)", path, ck.get("epoch", "?"))
    if init_head:
        if ck.get("ctc_head") is None:
            raise SystemExit("--init-ctc-head: this checkpoint has no stage-1 phoneme head (not an anchored run)")
        model.head.load_state_dict(ck["ctc_head"], strict=True)
        logger.info("Initialised the CTC head from the stage-1 attempted-speech phoneme head")


def build_ssl(args, cfg, channel_counts, encoder, used_sessions, key, device):
    """Stage-1 loss on the shared encoder, and a loader of unlabelled trials."""
    from src.data.datasets import PretrainDataset
    from src.models.jepa.jepa import JEPAConfig, RegionJEPA

    path = args.ssl_ckpt or args.pretrained
    if not path:
        raise SystemExit("--ssl-weight > 0 needs --ssl-ckpt (or --pretrained) with a stage-1 'model' entry")
    ck = torch.load(path, map_location="cpu")
    if "model" not in ck or "jepa_cfg" not in ck:
        raise SystemExit(f"{path}: needs 'model' and 'jepa_cfg' (use best_model.pt / last.pt, not encoder_only.pt)")
    fields = JEPAConfig.__dataclass_fields__
    jc = {k: v for k, v in ck["jepa_cfg"].items() if k in fields}
    for item in args.ssl_jset:
        k, _, v = item.partition("=")
        if k not in fields:
            raise SystemExit(f"--ssl-jset {k}: not a JEPAConfig field")
        try:
            jc[k] = json.loads(v)
        except json.JSONDecodeError:
            jc[k] = v
    jc = {k: v for k, v in jc.items() if v is not None}  # older checkpoints store None for later fields
    jc["pred_depths"] = tuple(jc.get("pred_depths", ()))
    jc["ctc_weight"] = 0.0  # CTC comes from the stage-2 head
    jcfg = JEPAConfig(**jc)
    if jcfg.lamb == 0 and jcfg.pred_weight == 0 and jcfg.recon_weight == 0 and not jcfg.pred_depths:
        raise SystemExit(f"{path}: its JEPAConfig has no SSL term (ctc_only?); set them with --ssl-jset")
    with torch.random.fork_rng():  # leave the global RNG stream untouched
        jepa = RegionJEPA(args.region, channel_counts, cfg, jcfg)
    jepa.encoder = encoder  # shared with the CTC model
    sd = {k: v for k, v in ck["model"].items() if not k.startswith(("encoder.", "ctc_head."))}
    missing, unexpected = jepa.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("encoder.")]
    if missing or unexpected:
        logger.warning(
            "SSL heads from %s: missing (random init) %s | unexpected (ignored) %s",
            path,
            missing[:6] + (["..."] if len(missing) > 6 else []),
            unexpected[:6],
        )
    if args.pretrained and os.path.abspath(path) != os.path.abspath(args.pretrained):
        logger.warning("SSL heads come from %s but the encoder from %s", path, args.pretrained)
    jepa.to(device)
    logger.info(
        "SSL aux loss: weight %g, heads from %s (stage-1 epoch %s), lamb %.2f pred %.2f recon %.2f[%s] "
        "depths %s, mask ratio %.2f",
        args.ssl_weight,
        path,
        ck.get("epoch", "?"),
        jcfg.lamb,
        jcfg.pred_weight,
        jcfg.recon_weight,
        jcfg.recon_source,
        jcfg.pred_depths,
        jcfg.mask_ratio,
    )

    unlab = None
    if args.ssl_unlab_batch > 0:
        excluded = {s.strip() for s in args.exclude_sessions.split(",") if s.strip()}
        used = set(used_sessions) - excluded
        meta = pd.read_csv(args.splits_csv, keep_default_na=False)
        if args.ssl_unlab_scope == "sessions":
            scope = used
        else:
            scope = (
                set(meta.loc[meta.participant.isin(set(meta.loc[meta.session.isin(used), "participant"])), "session"])
                - excluded
            )
        read_meta = datasets_mod._read_meta

        def in_scope(path):  # val/test rows stay, they are needed for the text exclusion
            m = read_meta(path)
            m.loc[m.split.isin(["train", "aux"]) & ~m.session.isin(scope), "split"] = "unused"
            return m

        datasets_mod._read_meta = in_scope
        try:
            pool = PretrainDataset(
                "train",
                cache_dir=args.cache_dir,
                splits_csv=args.splits_csv,
                corpus="P3",
                regions=(key,),
                max_bins=args.ssl_max_bins,
            )
        finally:
            datasets_mod._read_meta = read_meta
        m = pool.meta
        idx = np.flatnonzero(m.session.isin(scope).to_numpy())
        if len(idx) == 0:
            raise SystemExit("no unlabelled trials in scope")
        logger.info(
            "SSL unlabelled trials (%s scope, crop %d bins): %d [%s]",
            args.ssl_unlab_scope,
            args.ssl_max_bins,
            len(idx),
            ", ".join(f"{b} {n}" for b, n in m.iloc[idx].groupby("behaviour").size().items()),
        )
        from torch.utils.data import Subset

        gen = torch.Generator().manual_seed(args.seed + 1)
        loader = DataLoader(
            Subset(pool, idx.tolist()),
            args.ssl_unlab_batch,
            shuffle=True,
            generator=gen,
            collate_fn=collate_fn,
            drop_last=True,
            num_workers=CONFIG.get("num_workers", 0),
        )

        def forever():
            while True:
                yield from loader

        unlab = forever()
    return jepa, unlab


def batch_tensors(b, key, device):
    x = b[datasets_mod.X_KEY[key]].transpose(1, 2).contiguous().to(device)
    return (x, b["lengths"].to(device), b["session_ids"].to(device), b["phonemes"].long(), b["phoneme_lengths"].long())


@torch.no_grad()
def evaluate(model, loader, key, device, amp, names, sil_id, desc="Val", blank_penalty=0.0):
    model.eval()
    ctc = nn.CTCLoss(blank=0, reduction="none", zero_infinity=False)
    hyps, refs, pids, tasks, tot, n = [], [], [], [], 0.0, 0
    for b in tqdm(loader, desc=desc, unit="batch", leave=False):
        x, lengths, sid, Y, yl = batch_tensors(b, key, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits, flen = model(x, lengths, sid)
        logp = F.log_softmax(logits.float(), dim=-1)
        nll = ctc(logp.transpose(0, 1), Y.to(device), flen.cpu(), yl) / yl.clamp(min=1).to(device)
        fin = torch.isfinite(nll)
        tot, n = tot + float(nll[fin].sum()), n + int(fin.sum())
        dec = logp
        if blank_penalty:  # decoding only, the NLL above is unchanged
            dec = logp.clone()
            dec[..., 0] -= blank_penalty
        best = dec.argmax(-1).cpu()
        for i in range(best.size(0)):
            hyps.append(ctc_collapse(best[i, : int(flen[i])].tolist(), 0))
            refs.append(Y[i, : int(yl[i])].tolist())
            pids.append(int(b["participant_ids"][i]))
            tasks.append(b["task"][i] if "task" in b else "all")
    per = per_by_participant(hyps, refs, pids)
    res = {
        "ctc": tot / n if n else float("nan"),
        "per": float(np.mean(list(per.values()))),  # macro over participants
        "per_micro": 100.0 * sum(edit_distance(h, r) for h, r in zip(hyps, refs)) / max(1, sum(map(len, refs))),
        "len_ratio": sum(map(len, hyps)) / max(1, sum(map(len, refs))),
        "per_by_participant": {names.get(p, f"p{p}"): v for p, v in per.items()},
        "per_by_task": {},
        "n_by_task": {},
        "blank_penalty": blank_penalty,
    }
    for t in sorted(set(tasks)):
        sel = [i for i, tk in enumerate(tasks) if tk == t]
        pt = per_by_participant([hyps[i] for i in sel], [refs[i] for i in sel], [pids[i] for i in sel])
        res["per_by_task"][t] = float(np.mean(list(pt.values())))
        res["per_by_task_participant"] = {
            **res.get("per_by_task_participant", {}),
            t: {names.get(p, f"p{p}"): v for p, v in pt.items()},
        }
        res["n_by_task"][t] = len(sel)
    if sil_id is not None:
        strip = lambda s: [t for t in s if t != sil_id]
        res["per_nosil"] = float(
            np.mean(list(per_by_participant([strip(h) for h in hyps], [strip(r) for r in refs], pids).values()))
        )
    trials = [
        {"participant": names.get(p, f"p{p}"), "task": t, "err": edit_distance(h, r), "len": len(r)}
        for h, r, p, t in zip(hyps, refs, pids, tasks)
    ]
    return res, trials


def sweep_blank_penalty(model, loader, key, device, amp, names, sil_id):
    """Val PER for every blank penalty -> (best penalty, its result, table)."""
    table = []
    for bp in BLANK_PENALTIES:
        res, _ = evaluate(model, loader, key, device, amp, names, sil_id, desc=f"Val bp={bp}", blank_penalty=bp)
        table.append(res)
        logger.info("blank penalty %.1f | %s", bp, fmt(res))
    best = min(table, key=lambda r: r["per"])
    return (
        best["blank_penalty"],
        best,
        [
            {
                "blank_penalty": r["blank_penalty"],
                "per": r["per"],
                "per_by_task": r["per_by_task"],
                "len_ratio": r["len_ratio"],
            }
            for r in table
        ],
    )


def fmt(res):
    parts = "  ".join(f"{k} {v:.1f}" for k, v in res["per_by_participant"].items())
    by_task = res.get("per_by_task", {})
    tasks = ""
    if len(by_task) > 1 or "all" not in by_task:
        tasks = " | by task " + "  ".join(
            f"{t} {v:.1f} (" + " ".join(f"{p} {q:.1f}" for p, q in res["per_by_task_participant"][t].items()) + ")"
            for t, v in by_task.items()
        )
    return (
        f"CTC {res['ctc']:.3f} | PER {res['per']:.1f} ({parts}){tasks} | micro {res['per_micro']:.1f} | "
        f"no-SIL {res.get('per_nosil', float('nan')):.1f} | hyp/ref length {res['len_ratio']:.2f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=sorted(CELLS), default="A")
    ap.add_argument("--pretrained", default=None, help="stage-1 encoder_only.pt / best_model.pt / last.pt")
    ap.add_argument("--region", choices=sorted(REGION_KEY), default="i6v")
    ap.add_argument("--warmup-epochs", type=int, default=None, help="frozen-encoder epochs (overrides the cell)")
    ap.add_argument("--init-ctc-head", action="store_true")
    ap.add_argument("--encoder-lr-mult", type=float, default=1.0)
    ap.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="stage-2 dropout of the encoder blocks, input layer and head (default CONFIG samba_dropout)",
    )
    ap.add_argument("--epochs", type=int, default=CONFIG.get("epochs", 150))
    ap.add_argument("--lr", type=float, default=CONFIG.get("lr", 3e-4))
    ap.add_argument("--weight-decay", type=float, default=CONFIG.get("weight_decay", 1e-2))
    ap.add_argument("--batch-size", type=int, default=CONFIG.get("batch_size", 16))
    ap.add_argument("--patience", type=int, default=CONFIG.get("early_stop_patience", 30))
    ap.add_argument(
        "--min-epochs",
        type=int,
        default=0,
        help="no checkpoint selection or early stopping before this epoch (0 = off)",
    )
    ap.add_argument(
        "--val-every",
        type=int,
        default=1,
        help="validate every N epochs and on the last one (patience stays in epochs; 1 = every epoch)",
    )
    ap.add_argument("--time-mask", type=float, default=0.4, help="fraction of each trial zeroed (0 = off)")
    ap.add_argument("--mask-min", type=int, default=8, help="min masked span, bins (20 ms)")
    ap.add_argument("--mask-max", type=int, default=40, help="max masked span, bins")
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--offset-std", type=float, default=0.0)
    ap.add_argument(
        "--layer-swap",
        type=float,
        default=0.0,
        help="probability that a training trial goes through a neighbouring day's input layer (0 = off)",
    )
    ap.add_argument(
        "--swap-partner",
        choices=["nearest", "any"],
        default="nearest",
        help="nearest = nearest earlier training day, else nearest later; any = a random other training day",
    )
    ap.add_argument("--n-classes", type=int, default=41)
    ap.add_argument("--seed", type=int, default=CONFIG.get("seed", 42))
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--cache-dir", type=str, default=CONFIG.get("cache_dir", "cache"))
    ap.add_argument("--splits-csv", type=str, default=CONFIG.get("splits_csv", "cache/splits.csv"))
    ap.add_argument(
        "--protocol",
        choices=["main", "kunz", "bit", "card"],
        default="main",
        help="main | kunz | bit (needs cache_full/splits_bit.csv) | card (splits/card_t15.csv)",
    )
    ap.add_argument(
        "--allow-bit-pretrained",
        action="store_true",
        help="permit --protocol bit with a stage-1 encoder (stage 1 saw some BIT val/test texts: leaks)",
    )
    ap.add_argument(
        "--arch",
        choices=["samba", "gru"],
        default="samba",
        help="gru: the Willett et al. / Kunz et al. RNN decoder (B2T benchmark baseline), scratch only",
    )
    ap.add_argument("--gru-units", type=int, default=1024)
    ap.add_argument("--gru-layers", type=int, default=5)
    ap.add_argument("--gru-kernel", type=int, default=32, help="bins stacked per GRU input step (Willett: 32)")
    ap.add_argument("--gru-stride", type=int, default=4, help="bins between GRU steps (Willett: 4 = 80 ms)")
    ap.add_argument("--gru-bidirectional", action="store_true")
    ap.add_argument(
        "--gru-smooth",
        type=float,
        default=2.0,
        help="Gaussian smoothing sigma (bins) inside the GRU model, after the noise augmentation",
    )
    ap.add_argument("--adam-eps", type=float, default=1e-8, help="AdamW eps (the Willett GRU recipe uses 0.1)")
    ap.add_argument(
        "--session-input",
        choices=["linear", "day"],
        default="linear",
        help="linear: per-session C*F->d | day: per-session C->C_max + shared projection",
    )
    ap.add_argument(
        "--model-smooth",
        type=float,
        default=0.0,
        help="Gaussian smoothing sigma (bins) inside the Samba model, after the noise augmentation",
    )
    ap.add_argument("--tasks", type=str, default="50word,125k", help="inner-speech sentence sets to train / evaluate")
    ap.add_argument(
        "--session-input-lr-mult",
        type=float,
        default=1.0,
        help="lr multiplier of the stage-1-trained per-session input layers (0 = frozen)",
    )
    ap.add_argument(
        "--init-untrained-sessions",
        action="store_true",
        help="copy the nearest stage-1-trained session of the same participant into untrained ones",
    )
    ap.add_argument(
        "--stage1-ctc-behaviours",
        type=str,
        default="AS",
        help="behaviours whose labelled trials trained input layers in stage 1 (ctc_only: AS)",
    )
    ap.add_argument("--train-frac", type=float, default=1.0, help="fraction of training sentences (per session)")
    ap.add_argument("--frac-seed", type=int, default=0, help="seed of the training subset (same for every model)")
    ap.add_argument(
        "--train-behaviours",
        type=str,
        default="IS",
        help="IS, or AS,IS to add attempted speech; validation stays imagined speech",
    )
    ap.add_argument(
        "--exclude-is-sessions",
        type=str,
        default="",
        help="sessions whose imagined trials are left out; their attempted speech still trains",
    )
    ap.add_argument(
        "--exclude-sessions",
        type=str,
        default="",
        help="comma list of sessions left out of stage-2 training and validation (new-day experiment)",
    )
    ap.add_argument(
        "--unlabelled-sessions",
        type=str,
        default="",
        help="training days whose labels are never used, and which are not scored as new days",
    )
    ap.add_argument(
        "--smooth-sigma", type=float, default=0.0, help="Gaussian input smoothing over time, bins (0 = off)"
    )
    ap.add_argument(
        "--eval-only",
        type=str,
        default=None,
        help="best_per.pt of a finished run: only the blank-penalty sweep and scoring",
    )
    ap.add_argument(
        "--ssl-weight",
        type=float,
        default=0.0,
        help="weight of the RegionJEPA self-supervised aux loss during fine-tuning (0 = off)",
    )
    ap.add_argument(
        "--ssl-ckpt", type=str, default=None, help="stage-1 checkpoint with the SSL heads (default: --pretrained)"
    )
    ap.add_argument("--ssl-jset", action="append", default=[], help="JEPAConfig override for the SSL loss, name=value")
    ap.add_argument("--ssl-unlab-batch", type=int, default=16, help="unlabelled trials per step (0 = labelled only)")
    ap.add_argument(
        "--ssl-unlab-scope",
        choices=["sessions", "participants"],
        default="sessions",
        help="unlabelled trials from the stage-2 sessions or from all sessions of their participants",
    )
    ap.add_argument("--ssl-max-bins", type=int, default=1500, help="crop of the unlabelled trials, bins")
    ap.add_argument("--adv-weight", type=float, default=0.0, help="weight of ALIGN's domain-adversarial term (0 = off)")
    ap.add_argument(
        "--adv-sessions",
        type=str,
        default="",
        help="target days (default: the --exclude-sessions days); must be held-out days, labels never read",
    )
    ap.add_argument("--adv-block", type=int, default=2, help="encoder block (1-based) whose output the heads see")
    ap.add_argument("--adv-omega", type=float, default=16.0, help="frequency of ALIGN's alpha schedule")
    ap.add_argument("--adv-batch", type=int, default=32, help="target trials per step")
    ap.add_argument("--adv-frames", type=int, default=2048, help="valid frames sampled per domain and step")
    ap.add_argument("--adv-hidden", type=int, default=256)
    ap.add_argument("--adv-dropout", type=float, default=0.1)
    ap.add_argument("--adv-lr-mult", type=float, default=0.6, help="discriminator lr multiplier (ALIGN: 0.6)")
    ap.add_argument(
        "--adv-norm", action="store_true", help="layer-normalise the discriminator input; without it training diverged"
    )
    args = ap.parse_args()
    if args.adv_weight > 0 and args.arch != "samba":
        ap.error("--adv-weight needs --arch samba")
    if args.swap_partner != "nearest" and args.layer_swap <= 0:
        ap.error("--swap-partner needs --layer-swap > 0")
    if args.ssl_weight > 0 and args.smooth_sigma > 0:
        raise SystemExit("--ssl-weight with --smooth-sigma is not supported (unlabelled trials are not smoothed)")
    if args.eval_only:  # use the settings of the run that made the checkpoint
        saved = torch.load(args.eval_only, map_location="cpu").get("args", {})
        for k in (
            "region",
            "protocol",
            "tasks",
            "cache_dir",
            "splits_csv",
            "n_classes",
            "smooth_sigma",
            "cell",
            "batch_size",
            "arch",
            "gru_units",
            "gru_layers",
            "gru_kernel",
            "gru_stride",
            "gru_bidirectional",
            "gru_smooth",
            "dropout",
            "session_input",
            "model_smooth",
        ):
            if k in saved:
                setattr(args, k, saved[k])
        args.smooth_sigma = saved.get("smooth_sigma", 0.0)
    if "cache_full" in f"{args.cache_dir} {args.splits_csv}":
        raise SystemExit("the full input (cache_full/: TX + every array) is not used; spike band power only")
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())

    pretrained, warm = CELLS[args.cell]
    warm = args.warmup_epochs if args.warmup_epochs is not None else warm
    if pretrained and not args.pretrained and not args.eval_only:
        raise SystemExit(f"cell {args.cell} needs --pretrained")
    if not pretrained and (args.pretrained or args.init_ctc_head):
        raise SystemExit("cell A is the scratch baseline: drop --pretrained / --init-ctc-head")
    if pretrained and args.pretrained and not args.eval_only:  # the input layer must match the stage-1 encoder
        enc_keys = torch.load(args.pretrained, map_location="cpu")["encoder"].keys()
        ck_input = "day" if any(k.startswith("embed.shared.") for k in enc_keys) else "linear"
        if ck_input != args.session_input:
            raise SystemExit(f"{args.pretrained} has the '{ck_input}' input layer: pass --session-input {ck_input}")
    if args.arch == "gru" and (pretrained or args.ssl_weight > 0):
        raise SystemExit("--arch gru is the from-scratch RNN baseline: cell A, no --ssl-weight")
    if args.protocol == "card" and pretrained and args.pretrained and not args.eval_only:
        # stage 1 must not have seen the Card val/test texts or the held-out days' labels
        s1 = json.load(open(os.path.join(os.path.dirname(args.pretrained), "run_config.json")))["args"]
        held_s1 = {x.strip() for x in (s1.get("ctc_exclude_sessions") or "").split(",") if x.strip()}
        held_s2 = {x.strip() for x in (args.exclude_sessions + "," + args.unlabelled_sessions).split(",") if x.strip()}
        if not str(s1.get("exclude_texts_file") or "").endswith("card_t15_evaltexts.txt") or not held_s2 <= held_s1:
            raise SystemExit(
                "--protocol card with a stage-1 encoder leaks unless stage 1 ran with --exclude-texts-file "
                "splits/card_t15_evaltexts.txt and --ctc-exclude-sessions covering --exclude-sessions "
                "and --unlabelled-sessions"
            )
    if args.protocol == "bit" and pretrained and not args.allow_bit_pretrained and not args.eval_only:
        raise SystemExit(
            "--protocol bit with a stage-1 encoder leaks: stage 1 saw some BIT val/test sentence texts "
            "(PretrainDataset only excludes main / Kunz val+test texts). Use cell A, or --allow-bit-pretrained"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and bool(CONFIG.get("amp", True))
    key = REGION_KEY[args.region]

    # data
    fkw = dict(
        cache_dir=args.cache_dir, splits_csv=args.splits_csv, regions=(key,), protocol=args.protocol, tasks=tasks
    )
    sm = args.smooth_sigma
    train_beh = tuple(sorted(b.strip() for b in args.train_behaviours.split(",") if b.strip()))
    if args.protocol != "card" and (not set(train_beh) <= {"AS", "IS"} or "IS" not in train_beh):
        raise SystemExit(f"--train-behaviours {args.train_behaviours}: expected IS or AS,IS")
    train_full = FinetuneDataset("train", **fkw, behaviours=train_beh)
    keep = None
    if args.train_frac < 1:
        rng_f = np.random.default_rng(args.frac_seed)
        keep, per = [], []
        for s_, g in pd.Series(range(len(train_full))).groupby(train_full.meta.session.to_numpy()):
            k = max(1, int(round(args.train_frac * len(g))))
            keep += sorted(rng_f.choice(g.to_numpy(), k, replace=False).tolist())
            per.append(f"{s_} {k}/{len(g)}")
        logger.info(
            "Label fraction %.2f (frac seed %d): %d/%d training sentences [%s]",
            args.train_frac,
            args.frac_seed,
            len(keep),
            len(train_full),
            ", ".join(per),
        )
    val_full, val_keep = FinetuneDataset("val", **fkw), None
    excluded = [s.strip() for s in (args.exclude_sessions + "," + args.unlabelled_sessions).split(",") if s.strip()]
    if excluded:  # held-out days: no training, no selection
        tr_idx = keep if keep is not None else list(range(len(train_full)))
        keep = [i for i in tr_idx if train_full.meta.session.iloc[i] not in excluded]
        val_keep = [i for i in range(len(val_full)) if val_full.meta.session.iloc[i] not in excluded]
        logger.info("Excluded sessions %s: %d train / %d val sentences left", excluded, len(keep), len(val_keep))
    zs = [s.strip() for s in args.exclude_is_sessions.split(",") if s.strip()]
    if zs:  # the day's imagined speech never trains or selects
        tr_idx = keep if keep is not None else list(range(len(train_full)))
        mt = train_full.meta
        keep = [i for i in tr_idx if not (mt.session.iloc[i] in zs and mt.behaviour.iloc[i] == "IS")]
        vi = val_keep if val_keep is not None else list(range(len(val_full)))
        val_keep = [i for i in vi if val_full.meta.session.iloc[i] not in zs]
        n_as = sum(1 for i in keep if mt.session.iloc[i] in zs and mt.behaviour.iloc[i] == "AS")
        logger.info(
            "Inner speech of %s left out of training and validation (attempted speech kept: %d trials): "
            "%d train / %d val left",
            zs,
            n_as,
            len(keep),
            len(val_keep),
        )
    if "AS" in train_beh:
        nb = train_full.meta.behaviour.iloc[keep if keep is not None else slice(None)].value_counts().to_dict()
        logger.info("Stage-2 training behaviours %s: %s", "+".join(train_beh), nb)
    train_ds, val_ds = Labelled(train_full, sm, keep), Labelled(val_full, sm, val_keep)
    labels = [p for p in train_ds.ds.phonemes if p.numel()]
    lo, hi = min(int(p.min()) for p in labels), max(int(p.max()) for p in labels)
    if lo < 1 or hi >= args.n_classes:
        raise SystemExit(f"phoneme ids span [{lo}, {hi}]; expected [1, {args.n_classes - 1}] with blank 0")
    names = {int(v): k for k, v in getattr(datasets_mod, "PARTICIPANTS", {}).items()}
    sil_id = find_sil_id(getattr(datasets_mod, "text_to_ids", None))
    session_map = json.load(open(Path(args.splits_csv).parent / "session_map.json"))
    channel_counts = datasets_mod.session_channel_counts(args.cache_dir, args.splits_csv, key)

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        args.batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_fn,
        num_workers=CONFIG.get("num_workers", 0),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=CONFIG.get("num_workers", 0)
    )
    logger.info(
        "Train %d | Val %d inner-speech sentences | %s protocol | tasks %s | region %s | "
        "sessions %d | SIL id %s | smoothing sigma %.1f | amp=%s",
        len(train_ds),
        len(val_ds),
        args.protocol,
        "+".join(tasks),
        args.region,
        len(session_map),
        sil_id,
        sm,
        amp,
    )

    # model (every cell draws the same random numbers, so the head init matches for a given seed)
    cfg = build_samba_cfg()
    if args.dropout is not None:
        cfg = dataclasses.replace(cfg, dropout=args.dropout)
    model = make_model(args, cfg, channel_counts)
    if pretrained and not args.eval_only:
        load_pretrained(model, args.pretrained, cfg, channel_counts, args.init_ctc_head)
    model.to(device)

    def decode_and_report(save_dir):
        """Sweep the blank penalty on val, then score val (and test with --eval-test)."""
        bp, best, table = sweep_blank_penalty(model, val_loader, key, device, amp, names, sil_id)
        logger.info("Chosen on val: blank penalty %.1f (PER %.1f; plain greedy %.1f)", bp, best["per"], table[0]["per"])
        with open(os.path.join(save_dir, "decode_sweep.json"), "w", encoding="utf-8") as f:
            json.dump({"chosen": bp, "table": table}, f, indent=2)
        if args.eval_test:
            test_loader = DataLoader(
                Labelled(FinetuneDataset("test", **fkw), sm),
                args.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=CONFIG.get("num_workers", 0),
            )
            for name, pen in (("greedy", 0.0), ("bp", bp)):
                test, trials = evaluate(
                    model, test_loader, key, device, amp, names, sil_id, desc="Test", blank_penalty=pen
                )
                suffix = "" if name == "greedy" else "_bp"
                with open(os.path.join(save_dir, f"test_results{suffix}.json"), "w", encoding="utf-8") as f:
                    json.dump(test, f, indent=2)
                with open(os.path.join(save_dir, f"test_trials{suffix}.json"), "w", encoding="utf-8") as f:
                    json.dump(trials, f)
                logger.info("Test (%s, blank penalty %.1f) | %s", name, pen, fmt(test))

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device)
        model.load_state_dict(ck["model"])
        logger.info(
            "Evaluating %s (epoch %s) | %s protocol | tasks %s | smoothing sigma %.1f",
            args.eval_only,
            ck.get("epoch"),
            args.protocol,
            "+".join(tasks),
            sm,
        )
        decode_and_report(os.path.dirname(os.path.abspath(args.eval_only)))
        return

    enc_ids = {id(p) for p in model.encoder.parameters()}
    s_name, s_mod = session_input_layers(model.encoder, len(session_map))
    layer = (
        (lambda s: s_mod[session_map[s]])
        if isinstance(s_mod, nn.ModuleList)
        else (lambda s: s_mod[str(session_map[s])])
    )
    logger.info(
        "Per-session input layers: encoder.%s (%d sessions, %.2fM parameters)",
        s_name,
        len(s_mod),
        sum(p.numel() for p in s_mod.parameters()) / 1e6,
    )

    used = sorted(set(train_ds.ds.meta.session) | set(val_ds.ds.meta.session))
    if pretrained:
        trained, part = stage1_trained_sessions(args.splits_csv, args.stage1_ctc_behaviours.split(","))
        untrained = [s for s in used if s not in trained]
    else:
        untrained, part = list(used), {}
    if pretrained:
        logger.info(
            "Stage-2 sessions: %d; without stage-1 training (random input layer): %s",
            len(used),
            ", ".join(untrained) or "none",
        )
    if pretrained and args.init_untrained_sessions:
        for s in untrained:
            cands = [
                t
                for t in trained
                if t in session_map
                and part.get(t) == part.get(s)
                and t.split(":")[0] == s.split(":")[0]
                and _session_date(t)
                and _session_date(s)
            ]
            if not cands:
                logger.warning("no stage-1-trained session of %s to copy into %s: left random", part.get(s), s)
                continue
            src = min(cands, key=lambda t: abs((_session_date(t) - _session_date(s)).days))
            layer(s).load_state_dict(layer(src).state_dict())
            logger.info(
                "Input layer of %s <- %s (%d days apart)", s, src, abs((_session_date(src) - _session_date(s)).days)
            )
    # layers trained in stage 1 use --session-input-lr-mult, the others the full rate
    fresh_ids = {id(p) for s in untrained for p in layer(s).parameters()}
    sess_params = [p for p in s_mod.parameters() if id(p) not in fresh_ids]
    sess_ids = {id(p) for p in sess_params}
    if args.session_input_lr_mult != 1 and not pretrained:
        raise SystemExit("--session-input-lr-mult applies to stage-1-trained input layers: only with --pretrained")
    logger.info("lr multiplier %g for the stage-1-trained input layers", args.session_input_lr_mult)
    if args.session_input_lr_mult == 0:
        for p in sess_params:
            p.requires_grad_(False)
    groups = []
    for is_enc in (True, False):
        for is_sess in (True, False):
            for decay in (True, False):
                ps = [
                    p
                    for n, p in model.named_parameters()
                    if (id(p) in enc_ids) == is_enc
                    and (id(p) in sess_ids) == is_sess
                    and (p.ndim >= 2 and not n.endswith(("A_log", ".D"))) == decay
                ]
                if is_sess and args.session_input_lr_mult == 0:
                    ps = []
                if ps:
                    mult = (args.encoder_lr_mult if is_enc else 1.0) * (args.session_input_lr_mult if is_sess else 1.0)
                    groups.append(
                        {"params": ps, "weight_decay": args.weight_decay if decay else 0.0, "lr": args.lr * mult}
                    )
    jepa, unlab = None, None
    clip_params = list(model.parameters())
    if args.ssl_weight > 0:
        jepa, unlab = build_ssl(args, cfg, channel_counts, model.encoder, used, key, device)
        aux = [(n, p) for n, p in jepa.named_parameters() if not n.startswith("encoder.")]
        for decay in (True, False):
            ps = [p for n, p in aux if (p.ndim >= 2) == decay]
            if ps:
                groups.append({"params": ps, "weight_decay": args.weight_decay if decay else 0.0, "lr": args.lr})
        clip_params += [p for _, p in aux]
        logger.info("SSL heads: %.2fM trainable parameters", sum(p.numel() for _, p in aux) / 1e6)
    heads, tgt_iter, tgt_map, head_of, adv_gen, adv_rng = None, None, None, None, None, None
    if args.adv_weight > 0:  # the target is the held-out days' unlabelled training trials
        held_all = {s.strip() for s in args.exclude_sessions.split(",") if s.strip()}
        tgt_days = [s.strip() for s in (args.adv_sessions or args.exclude_sessions).split(",") if s.strip()]
        if not tgt_days or not set(tgt_days) <= held_all:
            raise SystemExit("--adv-weight: target days must be --exclude-sessions days (held out of stage 2)")
        tr_days = sorted(set(train_ds.ds.meta.session.iloc[train_ds.idx]))
        part_a = train_full.meta.groupby("session").participant.first().to_dict()
        tgt_map = torch.arange(len(session_map))
        for s in tgt_days:
            cands = [
                t
                for t in tr_days
                if part_a.get(t) == part_a.get(s)
                and t.split(":")[0] == s.split(":")[0]
                and _session_date(t)
                and _session_date(s)
                and _session_date(t) < _session_date(s)
                and channel_counts[session_map[t]] == channel_counts[session_map[s]]
            ]
            if not cands:
                raise SystemExit(f"--adv-weight: {s} has no earlier labelled training day")
            tgt_map[session_map[s]] = session_map[max(cands, key=_session_date)]
        head_of = torch.full((len(session_map),), -1, dtype=torch.long)
        for k, s in enumerate(tr_days):
            head_of[session_map[s]] = k
        tgt_idx = [i for i in range(len(train_full)) if train_full.meta.session.iloc[i] in set(tgt_days)]
        tgt_loader = DataLoader(
            Unlabelled(train_full, sm, tgt_idx),
            args.adv_batch,
            shuffle=True,
            generator=torch.Generator().manual_seed(args.seed + 11),
            collate_fn=collate_fn,
            drop_last=True,
            num_workers=CONFIG.get("num_workers", 0),
        )

        def _forever(loader):
            while True:
                yield from loader

        tgt_iter = _forever(tgt_loader)
        with torch.random.fork_rng(devices=[]):  # leave the global RNG stream untouched
            torch.manual_seed(args.seed + 12)
            heads = DomainHeads(len(tr_days), cfg.d_model, args.adv_hidden, args.adv_dropout, norm=args.adv_norm).to(
                device
            )
        groups.append({"params": list(heads.parameters()), "weight_decay": 0.0, "lr": args.lr * args.adv_lr_mult})
        clip_params += list(heads.parameters())
        adv_gen = torch.Generator().manual_seed(args.seed + 13)
        adv_rng = random.Random(args.seed + 14)  # separate RNG, so the source augmentation does not change
        tgt_map, head_of = tgt_map.to(device), head_of.to(device)
        logger.info(
            "ALIGN adversarial term%s: lambda %.2f, block %d, omega %g, %d heads (labelled days), %d target "
            "trials from %d held-out days (labels never read) through their previous day's layer: %s",
            " (normalised features)" if args.adv_norm else "",
            args.adv_weight,
            args.adv_block,
            args.adv_omega,
            len(tr_days),
            len(tgt_idx),
            len(tgt_days),
            {s: [t for t, v in session_map.items() if v == int(tgt_map[session_map[s]])][0] for s in tgt_days},
        )
    opt = AdamW(groups, lr=args.lr, eps=args.adam_eps, betas=(0.9, 0.999))
    steps = len(train_loader) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(CONFIG.get("warmup_ratio", 0.05) * steps), steps)

    tag = ("_" + args.tag) if args.tag else ""
    tag += {"kunz": "_kunzsplit", "bit": "_bitsplit", "card": "_cardsplit"}.get(args.protocol, "")
    tag = ("_gru" if args.arch == "gru" else "") + tag
    tag += "_dayin" if args.session_input == "day" else ""
    tag += f"_ms{args.model_smooth:g}" if args.model_smooth > 0 else ""
    tag += "_" + "".join(tasks) if tasks != ("50word", "125k") else ""
    tag += f"_sm{args.smooth_sigma:g}" if args.smooth_sigma > 0 else ""
    tag += "_copyinit" if args.init_untrained_sessions else ""
    tag += f"_frac{args.train_frac:g}" if args.train_frac < 1 else ""
    tag += "_trAS" if "AS" in train_beh else ""
    tag += "_zsIS" if args.exclude_is_sessions.strip() else ""
    tag += "_heldout" if args.exclude_sessions.strip() else ""
    n_unlab = len([s for s in args.unlabelled_sessions.split(",") if s.strip()])
    tag += f"_unlab{n_unlab}" if n_unlab else ""
    tag += f"_sinlr{args.session_input_lr_mult:g}" if args.session_input_lr_mult != 1 else ""
    tag += f"_swap{'any' if args.swap_partner == 'any' else ''}{args.layer_swap:g}" if args.layer_swap > 0 else ""
    tag += f"_do{args.dropout:g}" if args.dropout is not None else ""
    tag += f"_ssl{args.ssl_weight:g}" if args.ssl_weight > 0 else ""
    tag += (f"_adv{args.adv_weight:g}" + ("n" if args.adv_norm else "")) if args.adv_weight > 0 else ""
    save_dir = os.path.join(
        CONFIG.get("save_dir", "./checkpoints/"),
        f"ft_{args.region}_cell{args.cell}{tag}_s{args.seed}_{datetime.now():%Y%m%d_%H%M%S}",
    )
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "samba": dataclasses.asdict(cfg),
                "warmup_epochs": warm,
                "n_train": len(train_ds),
                "n_val": len(val_ds),
            },
            f,
            indent=2,
            default=str,
        )
    best_path, last_path = os.path.join(save_dir, "best_per.pt"), os.path.join(save_dir, "last.pt")
    csv_path = os.path.join(save_dir, "metrics.csv")
    logger.info(
        "Saving to %s | cell %s | frozen-encoder epochs %d | time mask %.2f", save_dir, args.cell, warm, args.time_mask
    )

    res0, _ = evaluate(model, val_loader, key, device, amp, names, sil_id, desc="Epoch 0 Val")
    logger.info("Epoch 0 (before fine-tuning) | %s", fmt(res0))

    rng = random.Random(args.seed)
    swap_to, swap_gen, swap_cand, swap_n = None, None, None, None
    if args.layer_swap > 0:  # separate RNG, so runs without it stay comparable
        tr_sess = sorted(set(train_ds.ds.meta.session.iloc[train_ds.idx]))  # training rows only, no held-out day
        tr_part = train_ds.ds.meta.groupby("session").participant.first().to_dict()
        swap_to = torch.arange(len(session_map))
        any_cands = {}
        for s in tr_sess:
            cands = [
                t
                for t in tr_sess
                if t != s
                and tr_part[t] == tr_part[s]
                and t.split(":")[0] == s.split(":")[0]
                and _session_date(t)
                and _session_date(s)
                and channel_counts[session_map[t]] == channel_counts[session_map[s]]
            ]
            if not cands:
                continue
            earlier = [t for t in cands if _session_date(t) < _session_date(s)]
            nb = max(earlier, key=_session_date) if earlier else min(cands, key=_session_date)
            swap_to[session_map[s]] = session_map[nb]
            if args.swap_partner == "any":
                any_cands[session_map[s]] = [session_map[t] for t in cands]
        swap_to = swap_to.to(device)
        if args.swap_partner == "any":  # days without a candidate map to themselves
            width = max([len(v) for v in any_cands.values()] + [1])
            swap_cand = torch.arange(len(session_map))[:, None].repeat(1, width)
            swap_n = torch.ones(len(session_map), dtype=torch.long)
            for i, v in any_cands.items():
                swap_cand[i, : len(v)] = torch.tensor(v)
                swap_n[i] = len(v)
            logger.info(
                "Wide layer swap: partners drawn from %.1f training days on average",
                float(np.mean([len(v) for v in any_cands.values()])) if any_cands else 0.0,
            )
        swap_gen = torch.Generator().manual_seed(args.seed + 7)
        logger.info(
            "Layer swap p=%.2f: %d of %d training days have a neighbour day",
            args.layer_swap,
            int((swap_to.cpu() != torch.arange(len(session_map))).sum()),
            len(tr_sess),
        )
    clip = CONFIG.get("grad_clip", 1.0)
    if args.min_epochs > args.epochs:
        raise SystemExit(f"--min-epochs {args.min_epochs} is past --epochs {args.epochs}: no checkpoint would be kept")
    best_per, best_epoch, bad = float("inf"), 0, 0
    losses_all = []  # one entry per step, for ALIGN's schedule
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        frozen = epoch <= warm
        for p in model.encoder.parameters():
            p.requires_grad_(not frozen)
        if args.session_input_lr_mult == 0:
            for p in sess_params:
                p.requires_grad_(False)
        model.train()
        if jepa is not None:
            jepa.train()
        losses, ssl_log = [], {k: [] for k in SSL_FIELDS}
        adv_log = {k: [] for k in ADV_FIELDS}
        for b in tqdm(train_loader, desc=f"Epoch {epoch} Train", unit="batch", leave=False):
            x, lengths, sid, Y, yl = batch_tensors(b, key, device)
            sid_own = sid  # the trial's own day, before any swap
            if swap_to is not None:
                hit = (torch.rand(sid.size(0), generator=swap_gen) < args.layer_swap).to(device)
                if swap_cand is None:
                    sid = torch.where(hit, swap_to[sid], sid)
                else:  # a random other training day
                    s_cpu = sid.cpu()
                    j = (
                        (torch.rand(sid.size(0), generator=swap_gen) * swap_n[s_cpu])
                        .long()
                        .clamp(max=swap_cand.size(1) - 1)
                    )
                    sid = torch.where(hit, swap_cand[s_cpu, j].to(device), sid)
            x_raw = x
            x = augment(x, lengths, rng, args.time_mask, args.mask_min, args.mask_max, args.noise_std, args.offset_std)
            use_adv = heads is not None and not frozen
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                if use_adv:
                    logits, flen, feat = model(x, lengths, sid, return_block=args.adv_block)
                else:
                    logits, flen = model(x, lengths, sid)
            logp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(logp, Y.to(device), flen.cpu(), yl, blank=0, reduction="mean", zero_infinity=True)
            if not torch.isfinite(loss):
                continue
            ctc_value = loss.item()
            if use_adv:
                tb = next(tgt_iter)
                xt = tb[datasets_mod.X_KEY[key]].transpose(1, 2).contiguous().to(device)
                lt, st = tb["lengths"].to(device), tgt_map[tb["session_ids"].to(device)]
                xt = augment(
                    xt, lt, adv_rng, args.time_mask, args.mask_min, args.mask_max, args.noise_std, args.offset_std
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    _, flen_t, feat_t = model(xt, lt, st, return_block=args.adv_block)
                alpha = align_alpha(len(losses_all) / max(1, steps), args.adv_omega)
                f_s, r_s = valid_frames(feat.float(), flen, args.adv_frames, adv_gen)
                f_t, _ = valid_frames(feat_t.float(), flen_t, args.adv_frames, adv_gen)
                l_adv, acc_s, acc_t = heads.loss(
                    grad_reverse(f_s, alpha), head_of[sid_own[r_s]], grad_reverse(f_t, alpha)
                )
                if torch.isfinite(l_adv):
                    loss = loss + args.adv_weight * l_adv
                    rms = float(f_s.detach().pow(2).mean().sqrt())
                    for k_, v_ in zip(ADV_FIELDS, (float(l_adv), acc_s, acc_t, alpha, rms)):
                        adv_log[k_].append(v_)
            losses_all.append(1)
            if jepa is not None and not frozen:
                outs = []
                strata = (b["participant_ids"] * 4 + b["behaviour_ids"]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    outs.append(jepa(x_raw, lengths, sid, strata))
                    if unlab is not None:
                        ub = next(unlab)
                        xu = ub[datasets_mod.X_KEY[key]].transpose(1, 2).contiguous().to(device)
                        outs.append(
                            jepa(
                                xu, ub["lengths"].to(device), ub["session_ids"].to(device), ub["stratum_ids"].to(device)
                            )
                        )
                l_ssl = sum(o["loss"].float() for o in outs) / len(outs)
                if torch.isfinite(l_ssl):
                    loss = loss + args.ssl_weight * l_ssl
                    for k, src in (
                        ("train_ssl", None),
                        ("train_ssl_pred", "pred"),
                        ("train_ssl_recon", "recon"),
                        ("train_ssl_sigreg", "sigreg"),
                        ("train_ssl_skill_trial", "pred_skill_trial"),
                    ):
                        ssl_log[k].append(
                            float(l_ssl) if src is None else float(np.mean([float(o[src]) for o in outs]))
                        )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip_params, max_norm=clip)
            opt.step()
            sch.step()
            losses.append(ctc_value)

        if args.val_every > 1 and epoch % args.val_every and epoch != args.epochs:
            continue
        res, _ = evaluate(model, val_loader, key, device, amp, names, sil_id, desc=f"Epoch {epoch} Val")
        counted = epoch >= args.min_epochs  # earlier epochs are neither selected nor counted
        improved = counted and res["per"] < best_per
        if improved:
            best_per, best_epoch, bad = res["per"], epoch, 0
            ck = {"model": model.state_dict(), "epoch": epoch, "val": res, "args": vars(args)}
            if jepa is not None:  # used by newday_adapt.py
                ck["ssl_heads"] = {k: v for k, v in jepa.state_dict().items() if not k.startswith("encoder.")}
                ck["jepa_cfg"] = dataclasses.asdict(jepa.jcfg)
            torch.save(ck, best_path)
        elif counted:
            bad += max(1, args.val_every)
        ssl_means = {k: float(np.mean(v)) for k, v in ssl_log.items() if v}
        ssl_txt = (
            (" | SSL %.3f (pred %.3f recon %.3f sigreg %.3f skill %.3f)" % tuple(ssl_means[k] for k in SSL_FIELDS))
            if len(ssl_means) == len(SSL_FIELDS)
            else ""
        )
        adv_means = {k: float(np.mean(v)) for k, v in adv_log.items() if v}
        if len(adv_means) == len(ADV_FIELDS):
            ssl_txt += " | adv %.3f (acc src %.2f tgt %.2f, alpha %.2f, rms %.3g)" % tuple(
                adv_means[k] for k in ADV_FIELDS
            )
        logger.info(
            "Epoch %d | train CTC %.3f%s | val %s%s%s",
            epoch,
            float(np.mean(losses)) if losses else math.nan,
            ssl_txt,
            fmt(res),
            "  [frozen encoder]" if frozen else "",
            "  *best*" if improved else "",
        )
        row = {
            **ssl_means,
            **adv_means,
            **{f"val_per_{t}": v for t, v in res["per_by_task"].items()},
            "epoch": epoch,
            "lr": sch.get_last_lr()[0],
            "train_ctc": float(np.mean(losses)) if losses else "",
            "val_ctc": res["ctc"],
            "val_per": res["per"],
            "val_per_micro": res["per_micro"],
            "val_per_nosil": res.get("per_nosil", ""),
            "val_len_ratio": res["len_ratio"],
            "encoder_frozen": int(frozen),
            "epoch_min": (time.time() - t0) / 60,
        }
        exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=CSV_FIELDS
                + (SSL_FIELDS if jepa is not None else [])
                + (ADV_FIELDS if heads is not None else []),
                extrasaction="ignore",
            )
            if not exists:
                w.writeheader()
            w.writerow(row)
        torch.save({"model": model.state_dict(), "epoch": epoch}, last_path)
        if not frozen and bad >= args.patience:
            logger.info("Early stopping: no PER improvement for %d epochs.", args.patience)
            break

    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    final, _ = evaluate(model, val_loader, key, device, amp, names, sil_id, desc="Final val")
    final["best_epoch"] = best_epoch
    with open(os.path.join(save_dir, "val_results.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    logger.info("Best val (epoch %d) | %s", best_epoch, fmt(final))
    decode_and_report(save_dir)


if __name__ == "__main__":
    main()
