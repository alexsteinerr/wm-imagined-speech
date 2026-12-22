"""Positive views for the multi-view term: uncropped train trials with the same text in another
behaviour, session or participant.
"""

import itertools
import logging
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

log = logging.getLogger(__name__)


def build_view_groups(meta, full_bins, behaviours=("AS", "IS"), max_bins=None, scope="participant"):
    """(group_of [n], -1 = none; groups: list of {label: [indices]})."""
    behaviours = set(behaviours)
    buckets = defaultdict(lambda: defaultdict(list))
    for i, (p, s, b, t) in enumerate(zip(meta.participant, meta.session, meta.behaviour, meta.text)):
        if b not in behaviours or not isinstance(t, str):
            continue
        t = " ".join(t.lower().split())
        if not t or t == "rest" or (max_bins and full_bins[i] > max_bins):
            continue
        key = (p, t) if scope == "participant" else t
        buckets[key][(s, b)].append(i)
    group_of = np.full(len(meta), -1, dtype=np.int64)
    groups, kinds, cross_beh = [], defaultdict(int), []
    for key, views in buckets.items():
        if len(views) < 2:
            continue
        gid = len(groups)
        groups.append(dict(views))
        for idx in views.values():
            group_of[idx] = gid
        labels = list(views)
        same_sess = any(a[0] == b[0] for a in labels for b in labels if a != b)
        cross_sess = any(a[0] != b[0] for a in labels for b in labels if a != b)
        text = key[1] if scope == "participant" else key
        corpus = "word" if len(text.split()) == 1 else "sentence"
        kinds[(corpus, "cross-behaviour" if same_sess else "", "cross-session" if cross_sess else "")] += 1
        cross_beh.append(len({b for _, b in labels}) > 1)
    log.info(
        "Multi-view groups (scope %s, behaviours %s, crop %s): %d groups, %d member trials; %s",
        scope,
        "/".join(sorted(behaviours)),
        max_bins,
        len(groups),
        int((group_of >= 0).sum()),
        ", ".join(f"{c} {'+'.join(x for x in k if x)} {n}" for (c, *k), n in sorted(kinds.items())),
    )
    return group_of, groups, np.asarray(cross_beh, dtype=bool)


def balanced_group_probs(cross_beh, beh_share=0.5):
    """Cross-behaviour groups get `beh_share` of the draws, the others the rest."""
    p = np.zeros(len(cross_beh))
    nb, ns = int(cross_beh.sum()), int((~cross_beh).sum())
    if nb == 0 or ns == 0:
        return np.full(len(cross_beh), 1.0 / len(cross_beh))
    p[cross_beh], p[~cross_beh] = beh_share / nb, (1 - beh_share) / ns
    return p


KINDS = ("behaviour", "session", "participant")


def _pair_kind(a, b):
    """Kind of a pair of (participant, session, behaviour) labels, or None."""
    if a[0] != b[0]:
        return "participant"
    if a[1] == b[1]:
        return "behaviour" if a[2] != b[2] else None
    return "session" if a[2] == b[2] else None


def build_view_pairs(meta, full_bins, behaviours=("AS", "IS"), max_bins=None, eligible=None, kinds=KINDS, corpora=None):
    """group_of (-1 = none), groups [{label: [idx]}], pairs {kind: {gid: [(la, lb)]}}.
    corpora limits the texts, e.g. ("sentence",) keeps the word tasks held out.
    """
    behaviours = set(behaviours)
    buckets = defaultdict(lambda: defaultdict(list))
    for i, (p, s, b, t) in enumerate(zip(meta.participant, meta.session, meta.behaviour, meta.text)):
        if b not in behaviours or not isinstance(t, str) or (eligible is not None and not eligible[i]):
            continue
        t = " ".join(t.lower().split())
        if not t or t == "rest" or (max_bins and full_bins[i] > max_bins):
            continue
        buckets[t][(p, s, b)].append(i)
    group_of = np.full(len(meta), -1, dtype=np.int64)
    groups, pairs = [], {k: {} for k in kinds}
    stats = defaultdict(lambda: [0, 0])  # (kind, corpus) -> [groups, pairs]
    for t, views in buckets.items():
        if corpora is not None and ("word" if len(t.split()) == 1 else "sentence") not in corpora:
            continue
        labels = sorted(views)
        found = defaultdict(list)
        for a, b in itertools.combinations(labels, 2):
            k = _pair_kind(a, b)
            if k in pairs:
                found[k].append((a, b))
        if not found:
            continue
        gid = len(groups)
        groups.append(dict(views))
        for idx in views.values():
            group_of[idx] = gid
        corpus = "word" if len(t.split()) == 1 else "sentence"
        for k, lst in found.items():
            pairs[k][gid] = lst
            stats[(k, corpus)][0] += 1
            stats[(k, corpus)][1] += len(lst)
    log.info(
        "Multi-view pairs (behaviours %s, crop %s): %d text groups, %d member trials; %s",
        "/".join(sorted(behaviours)),
        max_bins,
        len(groups),
        int((group_of >= 0).sum()),
        ", ".join(f"{k} {c}: {g} groups / {n} label pairs" for (k, c), (g, n) in sorted(stats.items())),
    )
    return group_of, groups, pairs


class MultiViewPairSampler(Sampler):
    """Each batch: batch_size - 2P stratified draws + P positive pairs."""

    def __init__(self, strata, tau, groups, pairs, batch_size, steps, pairs_per_batch=8, seed=0, group_corpus=None):
        """With group_corpus ('word' / 'sentence' per group), pairs are drawn evenly over (kind, corpus),
        so the few word groups get as many draws as the sentences.
        """
        strata = np.asarray(strata)
        _, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
        w = counts[inv].astype(np.float64) ** (tau - 1.0) if tau is not None else np.ones(len(strata))
        self.w = torch.from_numpy(w / w.sum())
        self.groups, self.pairs = groups, {k: v for k, v in pairs.items() if v}
        self.kinds = sorted(self.pairs)
        if not self.kinds:
            raise ValueError("no positive pairs of any enabled kind")
        if group_corpus is None:
            self.strata = [(k, k) for k in self.kinds]  # (draw stratum, kind)
            self.gids = {k: sorted(v) for k, v in self.pairs.items()}
        else:
            self.strata, self.gids = [], {}
            for k, v in self.pairs.items():
                for c in sorted({group_corpus[g] for g in v}):
                    self.strata.append(((k, c), k))
                    self.gids[(k, c)] = sorted(g for g in v if group_corpus[g] == c)
            self.strata.sort()
        self.P, self.steps = pairs_per_batch, steps
        self.n_rand = batch_size - 2 * pairs_per_batch
        if self.n_rand < 0:
            raise ValueError("2 * pairs_per_batch > batch_size")
        self.seed, self.epoch = seed, 0
        self.kind_counts = defaultdict(int)

    def __len__(self):
        return self.steps

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + 1000 * self.epoch)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        self.epoch += 1
        for _ in range(self.steps):
            idx = torch.multinomial(self.w, self.n_rand, replacement=True, generator=gen).tolist()
            for _ in range(self.P):
                s, k = self.strata[rng.integers(len(self.strata))]
                g = self.gids[s][rng.integers(len(self.gids[s]))]
                la, lb = self.pairs[k][g][rng.integers(len(self.pairs[k][g]))]
                for lab in (la, lb):
                    members = self.groups[g][lab]
                    idx.append(int(members[rng.integers(len(members))]))
                self.kind_counts[k] += 1
            yield idx


class WithViewGroups(Dataset):
    """Adds item['mv_group'] (group id or -1) to the items of `ds`."""

    def __init__(self, ds, group_of):
        self.ds, self.group_of = ds, group_of

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        item["mv_group"] = int(self.group_of[i])
        return item


def with_group_collate(base_collate):
    def collate(batch):
        out = base_collate(batch)
        out["mv_groups"] = torch.tensor([b.get("mv_group", -1) for b in batch], dtype=torch.long)
        return out

    return collate


class MultiViewBatchSampler(Sampler):
    def __init__(self, strata, tau, groups, batch_size, steps, groups_per_batch=8, views=2, seed=0, group_probs=None):
        self.p = None if group_probs is None else np.asarray(group_probs, dtype=np.float64)
        strata = np.asarray(strata)
        _, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
        w = counts[inv].astype(np.float64) ** (tau - 1.0) if tau is not None else np.ones(len(strata))
        self.w = torch.from_numpy(w / w.sum())
        self.groups, self.bs, self.steps = groups, batch_size, steps
        self.G, self.V = groups_per_batch, views
        self.n_rand = batch_size - groups_per_batch * views
        if self.n_rand < 0:
            raise ValueError("groups_per_batch * views > batch_size")
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return self.steps

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + 1000 * self.epoch)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        self.epoch += 1
        for _ in range(self.steps):
            idx = torch.multinomial(self.w, self.n_rand, replacement=True, generator=gen).tolist()
            for g in rng.choice(len(self.groups), self.G, replace=False, p=self.p):
                views = self.groups[g]
                labels = list(views)
                for li in rng.choice(len(labels), min(self.V, len(labels)), replace=False):
                    members = views[labels[li]]
                    idx.append(int(members[rng.integers(len(members))]))
            yield idx
