"""Phoneme labels for stage 1.

A label is used only if the trial was not cropped and CTC can align it. `holdout_frac` hides a fixed fraction of the
Willett / Card labels so the CTC head can be monitored on them.
"""

import copy
import logging
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)


def ctc_feasible(n_bins, labels, frame_len=8, hop=4):
    n_frames = (n_bins - frame_len) // hop + 1
    repeats = sum(int(a == b) for a, b in zip(labels[:-1], labels[1:]))
    return n_frames >= len(labels) + repeats


class WithPhonemeLabels(Dataset):
    def __init__(
        self,
        ds,
        text_to_ids,
        behaviours=("AS",),
        frame_len=8,
        hop=4,
        n_classes=41,
        blank=0,
        sil_between_words=True,
        name="train",
        holdout_frac=0.0,
        holdout_datasets=("willett", "card"),
        seed=0,
        exclude_sessions=(),
    ):
        self.ds, self.frame_len, self.hop = ds, frame_len, hop
        self.stratum = getattr(ds, "stratum", None)
        self.meta = ds.meta
        meta = ds.meta
        behaviours = set(behaviours)
        self.labels = [None] * len(ds)
        seen, got = Counter(), Counter()
        excl = set(exclude_sessions)  # their trials stay in, unlabelled
        skip = meta.session.isin(excl).to_numpy() if excl else np.zeros(len(meta), dtype=bool)
        for i, (b, t) in enumerate(zip(meta.behaviour, meta.text)):
            if b not in behaviours or not isinstance(t, str) or not t.strip() or t.strip().lower() == "rest":
                continue
            if skip[i]:
                continue
            key = (meta.dataset.iloc[i] if "dataset" in meta else "?", b)
            seen[key] += 1
            ids = text_to_ids(t, sil_between_words)
            if ids is None or len(ids) == 0:
                continue
            y = torch.as_tensor([int(v) for v in ids], dtype=torch.long)
            if int(y.min()) <= blank or int(y.max()) >= n_classes:
                raise ValueError(
                    f"phoneme ids of {t!r} span [{int(y.min())}, {int(y.max())}], "
                    f"expected [{blank + 1}, {n_classes - 1}]"
                )
            self.labels[i] = y
            got[key] += 1
        self.n_labelled = sum(got.values())
        if excl:
            log.info(
                "Phoneme labels (%s): labels of %d trials of %d held-out sessions never used",
                name,
                int(skip.sum()),
                len(excl),
            )
        self.reveal, self.holdout = False, {}
        if holdout_frac > 0 and "dataset" in meta:
            rng = np.random.default_rng(seed)
            for dset in holdout_datasets:
                cand = [i for i, y in enumerate(self.labels) if y is not None and meta.dataset.iloc[i] == dset]
                k = int(round(holdout_frac * len(cand)))
                if k:
                    self.holdout[dset] = sorted(int(v) for v in rng.choice(cand, k, replace=False))
        self._hidden = {i for v in self.holdout.values() for i in v}
        if self.holdout:
            log.info(
                "Phoneme labels (%s): labels hidden from the CTC loss for a monitoring holdout: %s",
                name,
                ", ".join(f"{d} {len(v)}" for d, v in self.holdout.items()),
            )
        parts = ", ".join(f"{d}/{b} {got[(d, b)]}/{seen[(d, b)]}" for d, b in sorted(seen))
        log.info(
            "Phoneme labels (%s, behaviours %s): %d trials labelled [%s]; trials longer than the crop "
            "or too short for CTC are skipped at load time (see ctc_frac in the epoch log).",
            name,
            "/".join(sorted(behaviours)),
            self.n_labelled,
            parts or "none",
        )
        crop = getattr(ds, "max_bins", None)
        if crop:  # a cropped trial loses its label
            fit = Counter()
            for i, y in enumerate(self.labels):
                if y is not None and self._full_bins(i) <= crop:
                    fit[(meta.dataset.iloc[i] if "dataset" in meta else "?", meta.behaviour.iloc[i])] += 1
            log.info(
                "Phoneme labels (%s) that fit the crop of %d bins: %s",
                name,
                crop,
                ", ".join(
                    f"{d}/{b} {fit[(d, b)]}/{got[(d, b)]} ({100 * fit[(d, b)] / max(1, got[(d, b)]):.1f}%)"
                    for d, b in sorted(got)
                )
                or "none",
            )

    def __len__(self):
        return len(self.ds)

    def _full_bins(self, i):
        x_v, x_d = self.ds.arrays[i]
        return len(x_v if x_v is not None else x_d)

    def __getitem__(self, i):
        item = self.ds[i]
        y = self.labels[i] if (self.reveal or i not in self._hidden) else None
        n_bins = item["x_v"].size(0)
        ok = (
            y is not None
            and n_bins >= self._full_bins(i)
            and ctc_feasible(n_bins, y.tolist(), self.frame_len, self.hop)
        )
        item["phonemes"] = y if ok else torch.zeros(0, dtype=torch.long)
        item["text"] = str(self.meta.text.iloc[i]) if ok else ""
        item["ctc_ok"] = bool(ok)
        return item

    def revealed(self):
        """The same dataset with the hidden labels visible, for evaluation."""
        other = copy.copy(self)
        other.reveal = True
        return other

    def labelled_indices(self):
        return [i for i, y in enumerate(self.labels) if y is not None]


def make_collate(base_collate):
    """Base collate_fn plus the ctc_ok flags."""

    def collate(batch):
        out = base_collate(batch)
        if "ctc_ok" in batch[0]:
            out["ctc_ok"] = torch.tensor([b["ctc_ok"] for b in batch], dtype=torch.bool)
        return out

    return collate
