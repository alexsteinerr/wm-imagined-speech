import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .helper import (
    BEHAVIOURS,
    BLANK_ID,
    N_DORSAL_CHANNELS,
    N_VENTRAL_CHANNELS,
    PARTICIPANTS,
    PRETRAIN_SETS,
    _read_meta,
    _read_session_map,
    _region_mask,
    text_to_ids,
)

log = logging.getLogger(__name__)

# Every (trial, feature) is a row of splits.csv. With several features, the rows of
# a trial are paired and stacked along channels.

# identify a trial
TRIAL_ID_COLS = (
    "dataset",
    "participant",
    "session",
    "block",
    "block_id",
    "block_num",
    "trial",
    "trial_id",
    "trial_idx",
    "trial_index",
    "trial_num",
    "behaviour",
    "corpus",
    "task",
    "text",
    "n_bins",
)
# must agree between paired rows
MUST_AGREE = ("dataset", "participant", "session", "behaviour", "text", "n_bins", "split", "split_kunz")


def _split_key(keys: pd.Series):
    parts = keys.str.rsplit("#", n=1)
    return parts.str[0], parts.str[1].astype(int)


def _pair_by_file_name(primary: pd.DataFrame, other: pd.DataFrame, p: str, f: str) -> pd.Series:
    """Partner key by file name: x_sbp.pkl#5 -> x_tx.pkl#5."""
    okeys = set(other.key)
    fname, idx = _split_key(primary.key)
    cand = fname.str.replace(p, f, regex=False) + "#" + idx.astype(str)
    cand[~fname.str.contains(p, regex=False)] = None
    return cand.where(cand.isin(okeys))


def _pair_by_metadata(primary: pd.DataFrame, all_primary: pd.DataFrame, other: pd.DataFrame) -> pd.Series:
    """Partner key by trial metadata. Ties are resolved by order in the cache files, ranked over all rows,
    and only if both features have the same number of tied rows.
    """
    cols = [c for c in TRIAL_ID_COLS if c in all_primary.columns and c in other.columns]

    def ranked(df):
        fname, idx = _split_key(df.key)
        d = df[cols + ["key"]].assign(_f=fname.to_numpy(), _i=idx.to_numpy())
        d = d.sort_values(["_f", "_i"], kind="stable")
        g = d.groupby(cols, sort=False)
        return d.assign(_r=g.cumcount(), _n=g.key.transform("size"))

    a, b = ranked(all_primary), ranked(other)
    m = a.merge(b[cols + ["_r", "_n", "key"]], on=cols + ["_r"], how="left", suffixes=("", "_o"))
    m.loc[m._n != m._n_o, "key_o"] = None
    lookup = dict(zip(m.key, m.key_o))
    return pd.Series([lookup.get(k) for k in primary.key], index=primary.index, dtype=object)


def _validated(primary: pd.DataFrame, other: pd.DataFrame, partner: pd.Series) -> tuple[pd.Series, dict]:
    """Keep a pair only if the partner is used once and describes the same trial."""
    ok = partner.notna()
    dup = partner[ok].duplicated(keep=False)
    ok[dup[dup].index] = False
    o, why = other.set_index("key"), {}
    for c in MUST_AGREE:
        if c in primary.columns and c in o.columns and ok.any():
            theirs = o[c].reindex(partner[ok].to_numpy()).to_numpy()
            bad = primary.loc[ok, c].to_numpy() != theirs
            if bad.any():
                why[c] = int(bad.sum())
                ok[ok[ok].index[bad]] = False
    return ok, why


def attach_feature_keys(primary: pd.DataFrame, meta: pd.DataFrame, features, name: str = "") -> pd.DataFrame:
    """Add a column key_<f> with the key of the same trial's row for every other feature f.
    Pairs by file name where possible, else by metadata; trials without a partner are dropped.
    """
    features = tuple(features)
    if len(features) <= 1:
        return primary
    avail = sorted(meta.feature.unique()) if "feature" in meta else []
    p, out = features[0], primary.copy()
    for f in features[1:]:
        if f not in avail:
            raise ValueError(f"feature {f!r} is not in splits.csv (available: {avail})")
        other = meta[meta.feature.eq(f)]
        by_name = _pair_by_file_name(out, other, p, f)
        ok_name, _ = _validated(out, other, by_name)
        by_meta = _pair_by_metadata(out, meta[meta.feature.eq(p)], other)
        ok_meta, _ = _validated(out, other, by_meta)
        partner = by_name.where(ok_name, by_meta.where(ok_meta))
        partner[~ok_name & partner.isin(set(by_name[ok_name]))] = None  # a partner row is used once
        ok, why = _validated(out, other, partner)
        lost = out.loc[~ok].groupby("dataset").size().to_dict() if "dataset" in out else int((~ok).sum())
        log.info(
            "%s features %s+%s: paired %d/%d trials (valid by file name %d, by metadata %d); "
            "rejected pairs %s; unpaired, dropped: %s",
            name,
            p,
            f,
            int(ok.sum()),
            len(out),
            int(ok_name.sum()),
            int(ok_meta.sum()),
            why or "none",
            lost or "none",
        )
        if ok.sum() < 0.5 * len(out):
            raise ValueError(
                f"{name}: only {int(ok.sum())}/{len(out)} {p} trials have a {f} partner; "
                "check how the cache stores the features"
            )
        out = out.loc[ok].copy()
        out[f"key_{f}"] = partner[ok].to_numpy()
    return out


class NeuralDataset(Dataset):
    """Loads the trials of an already filtered `meta`; base of the stage-1 and stage-2 datasets."""

    def __init__(
        self,
        meta: pd.DataFrame,
        cache_dir: str,
        session_map: dict,
        regions: tuple[str, ...],
        max_bins: int | None,
        train: bool,
        features: tuple[str, ...] = ("sbp",),
    ):
        self.meta = meta.reset_index(drop=True)
        self.features = tuple(features)
        self.regions = tuple(regions)
        # region 'a' (cache_full/): x_a = [TX | SBP] of all arrays, stored as (x_a, None)
        self.all_arrays = "a" in self.regions
        if self.all_arrays and (len(self.regions) > 1 or self.features != ("sbp",)):
            raise ValueError("region 'a' already holds TX + SBP of all arrays: use regions=('a',), features=('sbp',)")
        self.arrays = self._load_arrays(cache_dir)
        self.max_bins = max_bins
        self.train = train

        self.session_ids = self.meta.session.map(session_map).to_numpy()
        self.participant_ids = self.meta.participant.map(PARTICIPANTS).to_numpy()
        self.behaviour_ids = self.meta.behaviour.map(BEHAVIOURS).to_numpy()

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int) -> dict:
        return self.read_trial(idx)

    def _load_arrays(self, cache_dir: str) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        """Read each pickle once; returns float16 (x_v, x_d) aligned with the rows of self.meta."""
        cols = ["key"] + [f"key_{f}" for f in self.features[1:]]
        per = [[None] * len(self.meta) for _ in cols]
        by_file: dict[str, list[tuple[int, int, int]]] = {}
        for j, c in enumerate(cols):
            for pos, key in enumerate(self.meta[c]):
                fname, idx = key.rsplit("#", 1)
                by_file.setdefault(fname, []).append((j, pos, int(idx)))

        to16 = lambda a: None if a is None else np.asarray(a, np.float16)
        for fname, items in by_file.items():
            with open(Path(cache_dir) / fname, "rb") as fh:
                trials = pickle.load(fh)
            for j, pos, i in items:
                t = trials[i]
                if self.all_arrays:
                    if t.get("x_a") is None:
                        raise ValueError(f"{fname}: no x_a; region 'a' needs --cache-dir cache_full")
                    per[j][pos] = (to16(t["x_a"]), None)
                else:
                    per[j][pos] = (to16(t.get("x_v")), to16(t.get("x_d")))

        self.d_ch = [None if d is None else d.shape[1] for _, d in per[0]]
        if len(cols) == 1:
            return per[0]

        out, n_trim = [], 0
        for pos, parts in enumerate(zip(*per)):
            vs, ds = [v for v, _ in parts], [d for _, d in parts]
            lens = {len(a) for a in vs + ds if a is not None}
            T = min(lens)
            if max(lens) - T > 2:
                raise ValueError(f"trial {self.meta.key[pos]}: features {self.features} have lengths {sorted(lens)}")
            n_trim += int(max(lens) != T)
            v = None if any(a is None for a in vs) else np.concatenate([a[:T] for a in vs], axis=1)
            if any(a is None for a in ds) or len({a.shape[1] for a in ds}) > 1:
                d, self.d_ch[pos] = None, None
            else:
                d = np.concatenate([np.pad(a[:T], ((0, 0), (0, N_DORSAL_CHANNELS - a.shape[1]))) for a in ds], axis=1)
            out.append((v, d))
        if n_trim:
            log.info("features %s: %d trials trimmed by <= 2 bins to a common length", "+".join(self.features), n_trim)
        return out

    def read_trial(self, idx: int) -> dict:
        """Crop one trial to `max_bins` and build its tensors and channel masks."""
        x_v, x_d = self.arrays[idx]
        T = len(x_v if x_v is not None else x_d)
        nf = len(self.features)

        start, end = 0, T
        if self.max_bins and T > self.max_bins:
            start = int(torch.randint(0, T - self.max_bins + 1, (1,))) if self.train else 0
            end = start + self.max_bins
        L = end - start

        if self.all_arrays:  # [L, 2 * C_s], padded per batch in collate_fn
            return dict(
                x_a=torch.from_numpy(x_v[start:end].astype(np.float32)),
                x_v=torch.zeros(L, 0),
                x_d=torch.zeros(L, 0),
                chan_mask_d=torch.zeros(0, dtype=torch.bool),
                mu_v=1.0,
                mu_d=0.0,
                session_id=int(self.session_ids[idx]),
                participant_id=int(self.participant_ids[idx]),
                behaviour_id=int(self.behaviour_ids[idx]),
            )

        v = torch.zeros(L, N_VENTRAL_CHANNELS * nf)
        d = torch.zeros(L, N_DORSAL_CHANNELS * nf)
        chan_mask_d = torch.zeros(N_DORSAL_CHANNELS * nf, dtype=torch.bool)

        use_v = "v" in self.regions and x_v is not None
        use_d = "d" in self.regions and x_d is not None

        if use_v:
            assert x_v.shape[1] == N_VENTRAL_CHANNELS * nf, x_v.shape
            v = torch.from_numpy(x_v[start:end].astype(np.float32))
        if use_d:
            if nf == 1:
                c = x_d.shape[1]
                d[:, :c] = torch.from_numpy(x_d[start:end].astype(np.float32))
                chan_mask_d[:c] = True
            else:  # already padded to 128 per feature
                c = self.d_ch[idx]
                d = torch.from_numpy(x_d[start:end].astype(np.float32))
                for k in range(nf):
                    chan_mask_d[k * N_DORSAL_CHANNELS : k * N_DORSAL_CHANNELS + c] = True

        return dict(
            x_v=v,
            x_d=d,
            chan_mask_d=chan_mask_d,
            mu_v=float(use_v),
            mu_d=float(use_d),
            session_id=int(self.session_ids[idx]),
            participant_id=int(self.participant_ids[idx]),
            behaviour_id=int(self.behaviour_ids[idx]),
        )


def _feature_filter(meta: pd.DataFrame, features) -> np.ndarray:
    """Rows of the primary feature, so every trial is one row."""
    if "feature" not in meta.columns:
        if tuple(features) != ("sbp",):
            raise ValueError("splits.csv has no 'feature' column, so only features=('sbp',) is possible")
        return np.ones(len(meta), dtype=bool)
    return meta.feature.eq(features[0]).to_numpy()


class PretrainDataset(NeuralDataset):
    """Stage-1 trials. train: Kunz train sentences + all auxiliary trials; val: Kunz val sentences.
    A text that is val/test in either split is removed from train.
    """

    def __init__(
        self,
        split: str,
        cache_dir: str = "cache",
        splits_csv: str = "cache/splits.csv",
        corpus: str = "P3",
        regions: tuple[str, ...] = ("v",),
        max_bins: int = 600,
        exclude_rest: bool = False,
        features: tuple[str, ...] = ("sbp",),
        exclude_participants: tuple[str, ...] = (),
        exclude_texts: frozenset = frozenset(),
    ):
        """exclude_texts are removed from both splits, labelled or not (e.g. the Card T15 val/test texts)."""
        if split not in {"train", "val"}:
            raise ValueError(f"Invalid split: {split}")
        if corpus not in PRETRAIN_SETS:
            raise ValueError(f"Unknown corpus: {corpus!r}")

        meta = _read_meta(splits_csv)
        spec = PRETRAIN_SETS[corpus]

        keep = meta.behaviour.isin(spec["behaviours"]) & meta.dataset.isin(spec["datasets"])
        keep &= ~meta.participant.isin(tuple(exclude_participants))  # in every dataset
        keep &= meta.split.isin(["train", "aux"]) if split == "train" else meta.split.eq("val")
        keep &= _region_mask(meta, regions)
        keep &= _feature_filter(meta, features)
        if exclude_rest:
            keep &= meta.text.ne("rest")
        if exclude_texts:
            xt = keep & meta.text.map(lambda t: " ".join(str(t).lower().split())).isin(exclude_texts)
            log.info(
                "pretrain %s %s: excluding %d trials whose text is in the %d excluded texts",
                split,
                corpus,
                int(xt.sum()),
                len(exclude_texts),
            )
            keep &= ~xt

        # by text, because a text can be train in one split and val in the other
        if split == "train":
            held = set(meta.loc[meta.split.isin(["val", "test"]), "text"])
            if "split_kunz" in meta.columns:
                held |= set(meta.loc[meta.split_kunz.isin(["val", "test"]), "text"])
            held.discard("")
            drop = keep & meta.corpus.eq("sentence") & meta.text.isin(held)
            if drop.any():
                log.info(
                    "pretrain train %s: excluding %d sentence rows (%d unique texts) "
                    "held out by the main or Kunz-offline protocol",
                    corpus,
                    int(drop.sum()),
                    int(meta.loc[drop, "text"].nunique()),
                )
            keep &= ~(meta.corpus.eq("sentence") & meta.text.isin(held))

        sel = attach_feature_keys(meta[keep], meta, features, name=f"pretrain {split}")
        super().__init__(
            sel,
            cache_dir,
            _read_session_map(splits_csv),
            regions,
            max_bins,
            train=(split == "train"),
            features=features,
        )
        # strata: (participant, behaviour)
        self.stratum = self.participant_ids * 4 + self.behaviour_ids

        log.info(
            "pretrain %s %s (features %s): %d trials, %d strata",
            split,
            corpus,
            "+".join(self.features),
            len(self),
            len(np.unique(self.stratum)),
        )

    def __getitem__(self, idx: int) -> dict:
        item = super().__getitem__(idx)
        item["stratum_id"] = int(self.stratum[idx])
        return item


# split_bit only exists in cache_full/splits_bit.csv
SPLIT_COLUMN = {"main": "split", "kunz": "split_kunz", "bit": "split_bit", "card": "split_card"}
# 'card': Card T15 attempted speech split by text (scripts/zero_shot/make_card_split.py),
# merged on the trial key
CARD_SPLIT_CSV = Path(__file__).resolve().parents[2] / "splits" / "card_t15.csv"


class FinetuneDataset(NeuralDataset):
    """Stage-2 labelled imagined sentences, for the split named by `protocol`."""

    def __init__(
        self,
        split: str,
        cache_dir: str = "cache",
        splits_csv: str = "cache/splits.csv",
        regions: tuple[str, ...] = ("v",),
        tasks: tuple[str, ...] = ("50word", "125k"),
        participants: list[str] | None = None,
        max_bins: int | None = None,
        sil_between_words: bool = True,
        drop_infeasible: bool = True,
        features: tuple[str, ...] = ("sbp",),
        protocol: str = "main",
        behaviours: tuple[str, ...] = ("IS",),
    ):
        """behaviours ('AS', 'IS') adds the attempted sentences of the same split."""
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")
        if protocol not in SPLIT_COLUMN:
            raise ValueError(f"Invalid protocol: {protocol!r} (expected one of {sorted(SPLIT_COLUMN)})")

        meta = _read_meta(splits_csv)
        split_col = SPLIT_COLUMN[protocol]
        dataset = "kunz"
        if protocol == "card":
            extra = pd.read_csv(CARD_SPLIT_CSV, keep_default_na=False)
            meta = meta.merge(extra, on="key", how="left")
            meta[split_col] = meta[split_col].fillna("drop")
            meta["task"] = np.where(meta.dataset.eq("card"), "card", meta.task)
            dataset, behaviours, tasks = "card", ("AS",), ("card",)
        if split_col not in meta.columns:
            raise ValueError(f"protocol {protocol!r} needs column {split_col!r} in {splits_csv}")
        keep = (
            meta.dataset.eq(dataset)
            & meta.corpus.eq("sentence")
            & meta.behaviour.isin(behaviours)
            & meta[split_col].eq(split)
            & meta.task.isin(tasks)
        )
        if participants:
            keep &= meta.participant.isin(participants)
        keep &= _region_mask(meta, regions)
        keep &= _feature_filter(meta, features)
        meta = attach_feature_keys(meta[keep], meta, features, name=f"finetune {split}")

        # drop sentences with OOV words
        phonemes = [text_to_ids(t, sil_between_words) for t in meta.text]
        bad = np.array([p is None for p in phonemes])
        if bad.any():
            log.warning("dropping %d/%d sentences with OOV words", bad.sum(), len(bad))
        meta = meta[~bad].copy()
        phonemes = [p for p in phonemes if p is not None]

        # drop training sentences CTC cannot align: T_out >= U + repeats
        if drop_infeasible and split == "train":
            T_out = (meta.n_bins.to_numpy() - 8) // 4 + 1  # frame length 8, hop 4
            need = np.array([len(p) + sum(a == b for a, b in zip(p, p[1:])) for p in phonemes])
            ok = T_out >= need
            if (~ok).any():
                log.warning("dropping %d training sentences too short for CTC", (~ok).sum())
            meta = meta[ok].copy()
            phonemes = [p for p, k in zip(phonemes, ok) if k]

        if len(meta) == 0:
            raise ValueError(f"finetune {split} ({protocol} protocol, tasks {tasks}): no sentences")
        self.phonemes = [torch.tensor(p, dtype=torch.long) for p in phonemes]
        self.text = meta.text.tolist()
        self.task = meta.task.tolist()

        super().__init__(
            meta, cache_dir, _read_session_map(splits_csv), regions, max_bins, train=False, features=features
        )
        counts = meta.groupby(["participant", "task"]).size()
        log.info(
            "finetune %s (%s protocol, features %s): %d sentences [%s]",
            split,
            protocol,
            "+".join(self.features),
            len(self),
            ", ".join(f"{p} {t} {n}" for (p, t), n in counts.items()),
        )


X_KEY = {"v": "x_v", "d": "x_d", "a": "x_a"}


def session_channel_counts(cache_dir: str, splits_csv: str, region: str, n_features: int = 1) -> list[int]:
    """Input width of each session, indexed by session_map id. 'v' / 'd': 64 / 128 per feature.
    'a' (cache_full/): 2 * electrodes, from cache_full/file_features.json.
    """
    session_map = _read_session_map(splits_csv)
    if region != "a":
        return [{"v": N_VENTRAL_CHANNELS, "d": N_DORSAL_CHANNELS}[region] * n_features] * len(session_map)
    import json

    widths = json.load(open(Path(cache_dir) / "file_features.json"))
    meta = _read_meta(splits_csv)
    per: dict[str, set] = {}
    for f, s in zip(meta.key.str.rsplit("#", n=1).str[0], meta.session):
        if f in widths:
            per.setdefault(s, set()).add(int(widths[f]))
    counts = [0] * len(session_map)
    for s, i in session_map.items():
        w = per.get(s, set())
        if len(w) > 1:
            raise ValueError(f"session {s}: files with different input widths {sorted(w)}")
        counts[i] = w.pop() if w else 0
    return counts


def collate_fn(batch: list[dict]) -> dict:
    out = dict(
        x_v=pad_sequence([b["x_v"] for b in batch], batch_first=True),
        x_d=pad_sequence([b["x_d"] for b in batch], batch_first=True),
        lengths=torch.tensor([b["x_v"].size(0) for b in batch]),
        chan_mask_d=torch.stack([b["chan_mask_d"] for b in batch]),
        mu_v=torch.tensor([b["mu_v"] for b in batch]),
        mu_d=torch.tensor([b["mu_d"] for b in batch]),
        session_ids=torch.tensor([b["session_id"] for b in batch]),
        participant_ids=torch.tensor([b["participant_id"] for b in batch]),
        behaviour_ids=torch.tensor([b["behaviour_id"] for b in batch]),
    )
    if "x_a" in batch[0]:  # pad channels to the batch max
        C = max(b["x_a"].size(1) for b in batch)
        out["x_a"] = pad_sequence(
            [torch.nn.functional.pad(b["x_a"], (0, C - b["x_a"].size(1))) for b in batch], batch_first=True
        )
        out["lengths"] = torch.tensor([b["x_a"].size(0) for b in batch])
    if "stratum_id" in batch[0]:
        out["stratum_ids"] = torch.tensor([b["stratum_id"] for b in batch])
    if "phonemes" in batch[0]:
        out["phonemes"] = pad_sequence([b["phonemes"] for b in batch], batch_first=True, padding_value=BLANK_ID)
        out["phoneme_lengths"] = torch.tensor([len(b["phonemes"]) for b in batch])
        out["text"] = [b["text"] for b in batch]
    if "task" in batch[0]:
        out["task"] = [b["task"] for b in batch]
    return out
