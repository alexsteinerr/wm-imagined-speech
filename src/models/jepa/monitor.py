"""Stage-1 monitor.

Every epoch: effective rank and SIGReg on val and a fixed train subset, and greedy PER of the CTC head if there is one.
Every `probe_every` epochs: a linear CTC probe on frozen features, trained on the stage-2 train split and scored on
val, with raw input frames as the reference. Uses its own RNG, so it does not change the training run.
"""

import logging
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset

log = logging.getLogger(__name__)


def erank(h):
    """exp of the entropy of the normalised singular values."""
    h = h.double()
    sv = torch.linalg.svdvals(h - h.mean(0))
    p = sv / sv.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


def ctc_collapse(ids, blank=0):
    """Merge repeats, then drop blanks."""
    out, prev = [], blank
    for s in ids:
        if s != blank and s != prev:
            out.append(s)
        prev = s
    return out


def edit_distance(a, b):
    """Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for jj, y in enumerate(b, 1):
            cur[jj] = min(prev[jj] + 1, cur[jj - 1] + 1, prev[jj - 1] + (x != y))
        prev = cur
    return prev[-1]


def per_by_participant(hyps, refs, pids):
    """PER (%) per participant: total edits / total reference length."""
    edits, lens = {}, {}
    for h, r, p in zip(hyps, refs, pids):
        edits[p] = edits.get(p, 0) + edit_distance(h, r)
        lens[p] = lens.get(p, 0) + len(r)
    return {p: 100.0 * edits[p] / max(lens[p], 1) for p in sorted(edits)}


def stratified_subset(strata, per_stratum, seed):
    """Up to `per_stratum` indices per stratum, fixed by `seed`."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    idx = []
    for g in np.unique(strata):
        members = np.flatnonzero(strata == g)
        idx.extend(rng.choice(members, min(per_stratum, len(members)), replace=False).tolist())
    return sorted(int(i) for i in idx)


def find_sil_id(text_to_ids):
    """Id of the silence token between words, read off the dataset's text_to_ids, or None."""
    if text_to_ids is None:
        return None
    for text in ("the cat", "THE CAT", "The cat"):
        try:
            a, b = text_to_ids(text, True), text_to_ids(text, False)
        except Exception:
            continue
        if a is None or b is None:
            continue
        a, b = [int(x) for x in a], [int(x) for x in b]
        if len(a) != len(b) + 1:
            continue
        i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), len(b))
        return a[i]
    return None


class _Labelled(Dataset):
    """Adds `phonemes` / `text` to FinetuneDataset items if they are missing."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        if "phonemes" not in item:
            item["phonemes"] = self.ds.phonemes[i]
        if "text" not in item:
            item["text"] = self.ds.text[i]
        return item


class PretrainMonitor:
    STAT_KEYS = ("erank", "erank_proj", "feat_std", "emb_std", "sigreg_fixedM")
    PROBE_KEYS = (
        "probe_val_nll",
        "probe_phon_val_nll",
        "probe_per_mean",
        "probe_per_nosil_mean",
        "probe_phon_per_mean",
        "probe_len_ratio",
        "probe_best_epoch",
        "probe_lift",
        "probe_nll_lift",
        "probe_phon_nll_lift",
        "probe_raw_per_mean",
        "probe_raw_val_nll",
        "probe_raw_phon_val_nll",
        "probe_hold_nll",
        "probe_phon_hold_nll",
        "probe_raw_phon_hold_nll",
        "probe_phon_best_epoch",
        "probe_train_ctc_first",
        "probe_train_ctc",
    )

    def __init__(
        self,
        *,
        val_ds,
        train_ds,
        probe_train_ds,
        probe_val_ds,
        collate_fn,
        device,
        x_key="x_v",
        batch_size=32,
        train_eval_per_stratum=48,
        max_erank_tokens=8192,
        sig_tokens=256,
        sig_draws=4,
        probe_every=5,
        probe_epochs=300,
        probe_lr=1e-2,
        probe_wd=1e-4,
        probe_batch=32,
        probe_holdout=0.15,
        probe_patience=20,
        probe_feat_batch=8,
        n_classes=None,
        blank=0,
        sil_id=None,
        amp=True,
        seed=0,
        participant_names=None,
        anchor_sets=None,
    ):
        """anchor_sets: {name: (dataset, collate_fn)}, decoded with the CTC head every epoch.
        Probe sentences are uncropped, so probe_feat_batch is small.
        """
        self.device = torch.device(device)
        self.x_key, self.amp, self.seed = x_key, amp, seed
        self.max_erank_tokens, self.sig_tokens, self.sig_draws = max_erank_tokens, sig_tokens, sig_draws
        self.probe_every, self.probe_epochs = probe_every, probe_epochs
        self.probe_lr, self.probe_wd, self.probe_batch = probe_lr, probe_wd, probe_batch
        self.probe_holdout, self.probe_patience = probe_holdout, probe_patience
        self.blank, self.sil_id = blank, sil_id
        self.names = participant_names or {}
        self._raw = None  # raw-frame probe result, computed once

        labels = [p for p in getattr(probe_train_ds, "phonemes", []) if p.numel()]
        if not labels:
            raise ValueError("probe_train_ds has no phoneme labels (expected FinetuneDataset.phonemes)")
        lo, hi = min(int(p.min()) for p in labels), max(int(p.max()) for p in labels)
        if lo <= blank:
            raise ValueError(f"phoneme ids reach {lo}, but id {blank} is the CTC blank")
        self.n_classes = n_classes or hi + 1
        if hi >= self.n_classes:
            raise ValueError(f"phoneme ids reach {hi} but n_classes={self.n_classes}")

        def mk(ds, bs=batch_size):
            return DataLoader(ds, bs, shuffle=False, collate_fn=collate_fn, num_workers=0)

        self.val_loader = mk(val_ds) if val_ds is not None else None
        sub = stratified_subset(train_ds.stratum, train_eval_per_stratum, seed) if train_ds is not None else []
        self.train_eval_loader = mk(Subset(train_ds, sub)) if train_ds is not None else None
        self.probe_train_loader = mk(_Labelled(probe_train_ds), probe_feat_batch)
        self.probe_val_loader = mk(_Labelled(probe_val_ds), probe_feat_batch)

        self.anchor_loaders = {}
        if anchor_sets is not None:
            for name, (ds, coll) in anchor_sets.items():
                self.anchor_loaders[name] = DataLoader(
                    ds, probe_feat_batch, shuffle=False, collate_fn=coll, num_workers=0
                )
            self.anchor_loaders["ISval_zeroshot"] = self.probe_val_loader
        pids = sorted(int(p) for p in np.unique(getattr(probe_val_ds, "participant_ids", [])))
        self.fields = (
            [f"mon_{s}_{k}" for s in ("val", "treval") for k in self.STAT_KEYS]
            + [f"probe_per_{self._name(p)}" for p in pids]
            + list(self.PROBE_KEYS)
            + [f"anchor_{n}_{k}" for n in self.anchor_loaders for k in ("per", "nll")]
        )
        log.info(
            "Monitor: val %s trials, train(eval) subset %d trials | probe train %d (%.0f%% held out for "
            "early stopping) / val %d sentences, %d CTC classes, SIL id %s | probe every %s epochs "
            "(max %d epochs, patience %d, lr %g)",
            len(val_ds) if val_ds is not None else "-",
            len(sub),
            len(probe_train_ds),
            100 * probe_holdout,
            len(probe_val_ds),
            self.n_classes,
            sil_id,
            probe_every if probe_every > 0 else "- (off)",
            probe_epochs,
            probe_patience,
            probe_lr,
        )

    def run(self, model, epoch, probe=None):
        """All monitors for this epoch as a flat dict. probe=None follows probe_every, True/False forces it."""
        do_probe = probe if probe is not None else (self.probe_every > 0 and epoch % self.probe_every == 0)
        cuda = self.device.type == "cuda"
        devs = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if cuda else []
        was_training = model.training
        model.eval()
        try:
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(self.seed)
                m = self._stats(model)
                m.update(self._anchor(model))
                if do_probe:
                    m.update(self._probe(model))
        finally:
            model.train(was_training)
            if cuda:  # give the cached blocks back,
                torch.cuda.empty_cache()  # or training runs short of memory
        self._log(epoch, m)
        return m

    @staticmethod
    def alloc_retries():
        """CUDA allocator retries. If this grows every epoch, training is short of memory."""
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.memory_stats().get("num_alloc_retries", 0))

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp and self.device.type == "cuda"
        )

    def _inputs(self, b):
        x = b[self.x_key].transpose(1, 2).contiguous().to(self.device)
        return x, b["lengths"].to(self.device), b["session_ids"].to(self.device)

    def _name(self, p):
        return self.names.get(p, f"p{p}")

    @torch.no_grad()
    def _collect(self, model, loader):
        """Valid tokens, their projections and strata, over the whole loader."""
        hs, es, gs = [], [], []
        for b in loader:
            x, lengths, sid = self._inputs(b)
            with self._autocast():
                h, _, pad = model.encoder(x, lengths, session_ids=sid)
                e = model.projector(h)
            valid = ~pad
            st = b["stratum_ids"].to(self.device)[:, None].expand_as(valid)
            hs.append(h[valid].float().cpu())
            es.append(e[valid].float().cpu())
            gs.append(st[valid].cpu())
        return torch.cat(hs), torch.cat(es), torch.cat(gs)

    @torch.no_grad()
    def _space_stats(self, model, h, e, g, A, gen):
        out = {}
        sub = torch.randperm(h.size(0), generator=gen)[: self.max_erank_tokens]
        out["erank"] = erank(h[sub])
        out["erank_proj"] = erank(e[sub])
        out["feat_std"] = float(h.std(0).mean())
        out["emb_std"] = float(e.std(0).mean())
        vals = []
        for s in g.unique():
            eg = e[g == s]
            if eg.size(0) < self.sig_tokens:
                continue
            for _ in range(self.sig_draws):
                pick = torch.randperm(eg.size(0), generator=gen)[: self.sig_tokens]
                vals.append(float(model.sigreg._one(eg[pick].to(self.device), A)))
        out["sigreg_fixedM"] = float(np.mean(vals)) if vals else float("nan")
        return out

    def _stats(self, model):
        gen = torch.Generator().manual_seed(self.seed)
        A = torch.randn(model.jcfg.d_proj, model.sigreg.num_slices, generator=gen)
        A = (A / A.norm(dim=0, keepdim=True)).to(self.device)  # same directions every epoch
        m = {}
        for name, loader in (("val", self.val_loader), ("treval", self.train_eval_loader)):
            if loader is None:
                continue
            h, e, g = self._collect(model, loader)
            for k, v in self._space_stats(model, h, e, g, A, gen).items():
                m[f"mon_{name}_{k}"] = v
        return m

    @torch.no_grad()
    def _anchor(self, model):
        head = getattr(model, "ctc_head", None)
        if head is None or not self.anchor_loaders:
            return {}
        ctc = nn.CTCLoss(blank=self.blank, reduction="none", zero_infinity=False)
        out = {}
        for name, loader in self.anchor_loaders.items():
            hyps, refs, pids, tot, n = [], [], [], 0.0, 0
            for b in loader:
                ok = b["ctc_ok"] if "ctc_ok" in b else torch.ones(b["lengths"].numel(), dtype=torch.bool)
                if not bool(ok.any()):
                    continue
                rows = ok.nonzero(as_tuple=True)[0]
                x, lengths, sid = self._inputs(b)
                with self._autocast():
                    h, flen, _ = model.encoder(x, lengths, session_ids=sid)
                    logits = head(h)
                logp = F.log_softmax(logits.float(), dim=-1)[rows.to(self.device)]
                yl = b["phoneme_lengths"][rows].long()
                Y = b["phonemes"][rows].long().to(self.device)
                fl = flen[rows.to(flen.device)].long().cpu()
                nll = ctc(logp.transpose(0, 1), Y, fl, yl) / yl.clamp(min=1).to(self.device)
                fin = torch.isfinite(nll)
                tot, n = tot + float(nll[fin].sum()), n + int(fin.sum())
                best = logp.argmax(-1).cpu()
                for k, r in enumerate(rows.tolist()):
                    hyps.append(ctc_collapse(best[k, : int(fl[k])].tolist(), self.blank))
                    refs.append(b["phonemes"][r, : int(b["phoneme_lengths"][r])].tolist())
                    pids.append(int(b["participant_ids"][r]))
            if not refs:
                continue
            per = per_by_participant(hyps, refs, pids)
            out[f"anchor_{name}_per"] = float(np.mean(list(per.values())))
            out[f"anchor_{name}_nll"] = tot / n if n else float("nan")
            out[f"anchor_{name}_n"] = float(len(refs))
            for p, v in per.items():
                out[f"anchor_{name}_per_{self._name(p)}"] = v
        return out

    @torch.no_grad()
    def _probe_features(self, model, loader, raw):
        Fl, H = model.cfg.frame_len, model.cfg.frame_hop
        feats, labels, pids = [], [], []
        for b in loader:
            x, lengths, sid = self._inputs(b)
            if raw:
                fr = x.unfold(-1, Fl, H)
                B, C, N, _ = fr.shape
                h = fr.permute(0, 2, 1, 3).reshape(B, N, C * Fl)  # same stacking as FrameEmbed
                flen = ((lengths - Fl) // H + 1).clamp(1, N)
                # pad sessions of different width (--region all) to one probe input,
                # with the zeros where collate_fn puts them
                width = max(getattr(model, "channel_counts", [C])) * Fl
                if h.size(-1) < width:
                    h = F.pad(h, (0, width - h.size(-1)))
            else:
                with self._autocast():
                    h, flen, _ = model.encoder(x, lengths, session_ids=sid)
            h, flen = h.float().cpu(), flen.cpu()
            for i in range(h.size(0)):
                feats.append(h[i, : int(flen[i])].clone())
                labels.append(b["phonemes"][i, : int(b["phoneme_lengths"][i])].long().clone())
                pids.append(int(b["participant_ids"][i]))
        return feats, labels, pids

    def _batch(self, feats, labels, idx, mu, sd):
        dev = self.device
        X = pad_sequence([feats[i] for i in idx], batch_first=True).to(dev)
        Y = pad_sequence([labels[i] for i in idx], batch_first=True, padding_value=self.blank).to(dev)
        xl = torch.tensor([feats[i].size(0) for i in idx], dtype=torch.long)
        yl = torch.tensor([labels[i].numel() for i in idx], dtype=torch.long)
        return (X - mu) / sd, Y, xl, yl

    @torch.no_grad()
    def _nll(self, head, feats, labels, mu, sd):
        """Mean CTC NLL per reference phoneme; sentences CTC cannot align are skipped."""
        ctc = nn.CTCLoss(blank=self.blank, reduction="none", zero_infinity=False)
        tot, n = 0.0, 0
        for i in range(0, len(feats), self.probe_batch):
            idx = list(range(i, min(i + self.probe_batch, len(feats))))
            X, Y, xl, yl = self._batch(feats, labels, idx, mu, sd)
            logp = F.log_softmax(head(X).float(), dim=-1).transpose(0, 1)
            nll = ctc(logp, Y, xl, yl) / yl.to(logp.device).clamp(min=1)
            ok = torch.isfinite(nll)
            tot, n = tot + float(nll[ok].sum()), n + int(ok.sum())
        return tot / n if n else float("nan")

    @torch.no_grad()
    def _decode(self, head, feats, mu, sd):
        hyps = []
        for i in range(0, len(feats), self.probe_batch):
            fs = feats[i : i + self.probe_batch]
            best = head((pad_sequence(fs, batch_first=True).to(self.device) - mu) / sd).argmax(-1).cpu()
            hyps += [ctc_collapse(best[k, : f.size(0)].tolist(), self.blank) for k, f in enumerate(fs)]
        return hyps

    def _fit_probe(self, train, val):
        """Linear CTC head on frozen features, early-stopped on held-out train sentences."""
        trf, trl, _ = train
        vaf, val_labels, vap = val
        dev = self.device
        order = torch.randperm(len(trf), generator=torch.Generator().manual_seed(self.seed + 2)).tolist()
        n_hold = int(round(self.probe_holdout * len(trf))) if self.probe_holdout > 0 else 0
        hold, fit = order[:n_hold], order[n_hold:]
        allf = torch.cat([trf[i] for i in fit])
        mu, sd = allf.mean(0).to(dev), allf.std(0).clamp(min=1e-4).to(dev)
        fit_f, fit_l = [trf[i].to(dev) for i in fit], [trl[i].to(dev) for i in fit]
        hold_f, hold_l = [trf[i].to(dev) for i in hold], [trl[i].to(dev) for i in hold]

        torch.manual_seed(self.seed + 1)  # same head init at every probe
        gen = torch.Generator().manual_seed(self.seed)
        head = nn.Linear(allf.size(1), self.n_classes).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=self.probe_lr, weight_decay=self.probe_wd)
        ctc = nn.CTCLoss(blank=self.blank, zero_infinity=True)
        best_nll, best_state, best_ep, bad, first, last, ep = math.inf, None, 0, 0, math.nan, math.nan, 0
        with torch.enable_grad():
            for ep in range(1, self.probe_epochs + 1):
                losses = []
                for chunk in torch.randperm(len(fit_f), generator=gen).split(self.probe_batch):
                    X, Y, xl, yl = self._batch(fit_f, fit_l, chunk.tolist(), mu, sd)
                    loss = ctc(F.log_softmax(head(X).float(), dim=-1).transpose(0, 1), Y, xl, yl)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                last = float(np.mean(losses))
                first = last if ep == 1 else first
                if not hold_f:
                    continue
                nll = self._nll(head, hold_f, hold_l, mu, sd)
                if nll < best_nll - 1e-4:
                    best_nll, best_ep, bad = nll, ep, 0
                    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.probe_patience:
                        break
        if best_state is not None:
            head.load_state_dict(best_state)
        else:
            best_ep = ep

        hyps = self._decode(head, vaf, mu, sd)
        refs = [r.tolist() for r in val_labels]
        per = per_by_participant(hyps, refs, vap)
        res = {
            "per": per,
            "per_mean": float(np.mean(list(per.values()))),
            "val_nll": self._nll(head, vaf, val_labels, mu, sd),
            "best_epoch": best_ep,
            "ctc": (first, last),
            "len_ratio": sum(map(len, hyps)) / max(sum(map(len, refs)), 1),
            "per_nosil_mean": math.nan,
            "hold_nll": best_nll if math.isfinite(best_nll) else math.nan,
        }
        if self.sil_id is not None:
            strip = lambda s: [t for t in s if t != self.sil_id]
            per_ns = per_by_participant([strip(h) for h in hyps], [strip(r) for r in refs], vap)
            res["per_nosil_mean"] = float(np.mean(list(per_ns.values())))
        return res

    def _strip_sil(self, data):
        """Remove SIL from every label sequence and drop empty sentences."""
        feats, labels, pids = data
        keep = [i for i, y in enumerate(labels) if bool((y != self.sil_id).any())]
        return ([feats[i] for i in keep], [labels[i][labels[i] != self.sil_id] for i in keep], [pids[i] for i in keep])

    def _fit_both(self, tr, va):
        """Probe with the stage-2 targets and with phoneme-only targets.
        The second shows whether a gain is phoneme content or just the word gaps.
        """
        r = self._fit_probe(tr, va)
        r["phon"] = self._fit_probe(self._strip_sil(tr), self._strip_sil(va)) if self.sil_id is not None else None
        return r

    def _probe(self, model):
        if self._raw is None:  # the reference row, once
            self._raw = r = self._fit_both(
                self._probe_features(model, self.probe_train_loader, True),
                self._probe_features(model, self.probe_val_loader, True),
            )
            log.info(
                "Probe raw SBP frames | val NLL %.3f | phoneme-only val NLL %s | PER %.1f (%s) | no-SIL PER %.1f "
                "| hyp/ref length %.2f | stopped at probe epoch %d | train CTC %.3f -> %.3f",
                r["val_nll"],
                "%.3f" % r["phon"]["val_nll"] if r["phon"] else "-",
                r["per_mean"],
                self._parts(r["per"]),
                r["per_nosil_mean"],
                r["len_ratio"],
                r["best_epoch"],
                *r["ctc"],
            )
            if r["phon"]:
                log.info(
                    "Probe raw SBP frames phoneme-only | held-out train sentences NLL %.3f -> val NLL %.3f "
                    "| stopped at probe epoch %d",
                    r["phon"]["hold_nll"],
                    r["phon"]["val_nll"],
                    r["phon"]["best_epoch"],
                )
        r = self._fit_both(
            self._probe_features(model, self.probe_train_loader, False),
            self._probe_features(model, self.probe_val_loader, False),
        )
        out = {f"probe_per_{self._name(p)}": v for p, v in r["per"].items()}
        out.update(
            probe_val_nll=r["val_nll"],
            probe_per_mean=r["per_mean"],
            probe_per_nosil_mean=r["per_nosil_mean"],
            probe_len_ratio=r["len_ratio"],
            probe_best_epoch=float(r["best_epoch"]),
            probe_lift=self._raw["per_mean"] - r["per_mean"],
            probe_nll_lift=self._raw["val_nll"] - r["val_nll"],
            probe_raw_per_mean=self._raw["per_mean"],
            probe_raw_val_nll=self._raw["val_nll"],
            probe_train_ctc_first=r["ctc"][0],
            probe_train_ctc=r["ctc"][1],
            probe_hold_nll=r["hold_nll"],
        )
        if r["phon"] is not None:
            out.update(
                probe_phon_val_nll=r["phon"]["val_nll"],
                probe_phon_per_mean=r["phon"]["per_mean"],
                probe_raw_phon_val_nll=self._raw["phon"]["val_nll"],
                probe_phon_hold_nll=r["phon"]["hold_nll"],
                probe_raw_phon_hold_nll=self._raw["phon"]["hold_nll"],
                probe_phon_best_epoch=float(r["phon"]["best_epoch"]),
                probe_phon_nll_lift=self._raw["phon"]["val_nll"] - r["phon"]["val_nll"],
            )
        return out

    def _parts(self, per):
        return "  ".join(f"{self._name(p)} {v:.1f}" for p, v in per.items())

    def _log(self, epoch, m):
        def f(k, fmt):
            v = m.get(k)
            return fmt % v if v is not None and math.isfinite(v) else "-"

        if any(k.startswith("mon_") for k in m):
            log.info(
                "Monitor ep %d | erank val %s / train(eval) %s | erank_proj val %s / train(eval) %s | "
                "SIGReg@%d val %s / train(eval) %s | CUDA alloc retries %d",
                epoch,
                f("mon_val_erank", "%.1f"),
                f("mon_treval_erank", "%.1f"),
                f("mon_val_erank_proj", "%.1f"),
                f("mon_treval_erank_proj", "%.1f"),
                self.sig_tokens,
                f("mon_val_sigreg_fixedM", "%.2f"),
                f("mon_treval_sigreg_fixedM", "%.2f"),
                self.alloc_retries(),
            )
        names = [k[len("anchor_") : -len("_per")] for k in m if k.startswith("anchor_") and k.endswith("_per")]
        if names:
            chunks = []
            for nm in names:
                pp = "  ".join(
                    f"{k.rsplit('_', 1)[-1]} {v:.1f}" for k, v in m.items() if k.startswith(f"anchor_{nm}_per_")
                )
                chunks.append(
                    f"{nm} PER {m[f'anchor_{nm}_per']:.1f} ({pp}) NLL {m[f'anchor_{nm}_nll']:.3f} "
                    f"n={int(m[f'anchor_{nm}_n'])}"
                )
            log.info("Anchor ep %d | %s", epoch, " | ".join(chunks))
        if "probe_per_mean" in m:
            parts = "  ".join(
                f"{k[len('probe_per_'):]} {v:.1f}"
                for k, v in m.items()
                if k.startswith("probe_per_") and k not in ("probe_per_mean", "probe_per_nosil_mean")
            )
            log.info(
                "Probe ep %d | val NLL %s (raw %s, lift %s) | phoneme-only val NLL %s (raw %s, lift %s) | "
                "PER %s (%s) | lift %s | no-SIL PER %s | "
                "hyp/ref length %s | stopped at probe epoch %s | train CTC %s -> %s%s",
                epoch,
                f("probe_val_nll", "%.3f"),
                f("probe_raw_val_nll", "%.3f"),
                f("probe_nll_lift", "%.3f"),
                f("probe_phon_val_nll", "%.3f"),
                f("probe_raw_phon_val_nll", "%.3f"),
                f("probe_phon_nll_lift", "%.3f"),
                f("probe_per_mean", "%.1f"),
                parts,
                f("probe_lift", "%.1f"),
                f("probe_per_nosil_mean", "%.1f"),
                f("probe_len_ratio", "%.2f"),
                f("probe_best_epoch", "%.0f"),
                f("probe_train_ctc_first", "%.3f"),
                f("probe_train_ctc", "%.3f"),
                "  [random encoder]" if epoch == 0 else "",
            )
            if "probe_phon_val_nll" in m:
                log.info(
                    "Probe ep %d phoneme-only | held-out train sentences NLL %s -> val NLL %s "
                    "(raw frames: %s -> %s) | stopped at probe epoch %s",
                    epoch,
                    f("probe_phon_hold_nll", "%.3f"),
                    f("probe_phon_val_nll", "%.3f"),
                    f("probe_raw_phon_hold_nll", "%.3f"),
                    f("probe_raw_phon_val_nll", "%.3f"),
                    f("probe_phon_best_epoch", "%.0f"),
                )
