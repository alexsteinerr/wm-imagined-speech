#!/usr/bin/env python3
"""Word error rate on the 125k-word imagined sentences with a large-vocabulary word LM.

The LM mixes two KenLM 4-grams: one on the Willett, Card and Kunz training texts, one on the LibriSpeech LM text
(openslr.org/11). Every val/test text and everything said on a held-out day is removed from both. The mixing
weight minimises perplexity on 10% of the in-domain texts. Decoding is a CTC prefix beam search over
phoneme-spelled CMUdict words; homophones are resolved by the LM afterwards.
alpha and beta are tuned on the known T15 day. The new days are only scored.

  python scripts/zero_shot/lm125k.py corpus
  python scripts/zero_shot/lm125k.py build         # lmplz / build_binary from $KENLM_BIN
  python scripts/zero_shot/lm125k.py dump --run scratch=<dirs> ...
  python scripts/zero_shot/lm125k.py tune --run ...
  python scripts/zero_shot/lm125k.py score --run ... --reference scratch,supervised

Dump variants: seen (known day), prev (new days, previous day's layer), stage (new days, the checkpoint's layer),
coral (prev after matching the input covariance to the previous day's, no labels).
Texts and models go to $LM125K_DIR (default ~/lm125k), results to logs/lm125k.
"""

import argparse
import dataclasses
import glob
import gzip
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from scripts.core.lm_decode import CHARS, labels, norm, spell, wedits
from src.data.helper import BLANK_ID, PHONEME_TO_ID, SIL_ID, _get_cmudict

LM_DIR = os.environ.get("LM125K_DIR", os.path.expanduser("~/lm125k"))
KENLM_BIN = os.environ.get("KENLM_BIN", os.path.join(LM_DIR, "kenlm-src", "build", "bin"))
LIBRI = os.path.join(LM_DIR, "librispeech-lm-norm.txt.gz")
OUT = os.environ.get("LM125K_OUT", "logs/lm125k")  # tune.json, lm_info.json, newday_wer.json
DUMPS = os.path.join("logs", "lm125k", "dumps")
HELD = ("kunz:t15.2025.01.05", "kunz:t16.2024.12.18")  # left out of fine-tuning
CARD_EVAL = "splits/card_t15_evaltexts.txt"  # Card T15 val/test texts
CARD_HELD = "splits/card_t15_heldout.txt"  # Card T15 days left out of fine-tuning
SEEN = "kunz:t15.2024.12.15"  # the known day with 125k-word sentences
ALPHAS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
BETAS = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
BEAM = 100
ORDER = 4


def held_sessions():
    """Days left out of fine-tuning in either protocol."""
    return set(HELD) | {l.strip() for l in open(CARD_HELD) if l.strip()}


def excluded_texts(splits_csv="cache/splits.csv"):
    """Texts no LM may see: val/test of every split, and everything said on a held-out day."""
    import pandas as pd

    d = pd.read_csv(splits_csv, keep_default_na=False)
    bad = d.split.isin(["val", "test"]) | d.split_kunz.isin(["val", "test"]) | d.session.isin(held_sessions())
    excl = {" ".join(norm(t)) for t in d.loc[bad, "text"] if t}
    excl |= {" ".join(norm(t)) for t in open(CARD_EVAL) if norm(t)}
    return excl, d


def cmd_corpus(args):
    os.makedirs(LM_DIR, exist_ok=True)
    excl, d = excluded_texts()
    sents = sorted(
        {" ".join(norm(t)) for t in d.loc[(d.corpus == "sentence") & ~d.session.isin(held_sessions()), "text"] if t}
    )
    sents = [s for s in sents if s and s not in excl]
    is_tune = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 10 == 0
    tune = [s for s in sents if is_tune(s)]
    train = [s for s in sents if not is_tune(s)]
    for name, rows in (("indomain_train.txt", train), ("indomain_tune.txt", tune)):
        with open(os.path.join(LM_DIR, name), "w") as f:
            f.write("\n".join(rows) + "\n")
    drop = excl | set(tune)
    n_in = n_out = n_drop = n_words = 0
    t0 = time.time()
    with gzip.open(LIBRI, "rt", encoding="utf-8", errors="replace") as fi, open(
        os.path.join(LM_DIR, "libri.txt"), "w"
    ) as fo:
        for line in fi:
            n_in += 1
            w = norm(line)
            if not w:
                continue
            s = " ".join(w)
            if s in drop:
                n_drop += 1
                continue
            fo.write(s + "\n")
            n_out += 1
            n_words += len(w)
            if n_in % 5_000_000 == 0:
                print(f"  {n_in / 1e6:.0f}M lines, {time.time() - t0:.0f} s", flush=True)
    info = {
        "indomain_train": len(train),
        "indomain_tune": len(tune),
        "excluded_texts": len(excl),
        "held_sessions": sorted(held_sessions()),
        "libri_lines_in": n_in,
        "libri_lines_out": n_out,
        "libri_lines_dropped_excluded": n_drop,
        "libri_words": n_words,
    }
    json.dump(info, open(os.path.join(LM_DIR, "corpus_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


def cmd_build(args):
    import kenlm

    tmp = os.path.join(LM_DIR, "tmp")
    os.makedirs(tmp, exist_ok=True)
    jobs = [
        ("indomain", "indomain_train.txt", ["--discount_fallback"], ["probing"]),
        ("libri", "libri.txt", ["--prune", "0", "1", "1", "1"], ["-S", args.memory, "-q", "8", "-b", "8", "trie"]),
    ]
    # build_binary would take 80% of RAM, and the box also runs GPU jobs
    for name, txt, opts, bopts in jobs:
        arpa, binf = (os.path.join(LM_DIR, f"{name}{ORDER}.{e}") for e in ("arpa", "bin"))
        if os.path.exists(binf) and not args.force:
            print(f"{binf} exists")
            continue
        t0 = time.time()
        with open(os.path.join(LM_DIR, txt)) as fi, open(arpa, "w") as fo:
            subprocess.run(
                [os.path.join(KENLM_BIN, "lmplz"), "-o", str(ORDER), "-S", args.memory, "-T", tmp] + opts,
                stdin=fi,
                stdout=fo,
                check=True,
            )
        subprocess.run([os.path.join(KENLM_BIN, "build_binary")] + bopts[:-1] + [bopts[-1], arpa, binf], check=True)
        os.remove(arpa)
        print(f"{name}: {binf} ({os.path.getsize(binf) / 1e9:.2f} GB, {time.time() - t0:.0f} s)", flush=True)
    # mixing weight by perplexity on the held-out in-domain texts
    m_in, m_gen = (kenlm.Model(os.path.join(LM_DIR, f"{n}{ORDER}.bin")) for n in ("indomain", "libri"))
    tune = [l.split() for l in open(os.path.join(LM_DIR, "indomain_tune.txt")) if l.strip()]
    rows = []
    for s in tune:  # log10 p of each token under both models (None if OOV in-domain)
        si, sg = kenlm.State(), kenlm.State()
        m_in.BeginSentenceWrite(si)
        m_gen.BeginSentenceWrite(sg)
        for w in s + ["</s>"]:
            oi, og = kenlm.State(), kenlm.State()
            a = m_in.BaseScore(si, w, oi)
            b = m_gen.BaseScore(sg, w, og)
            if w == "</s>" or w in m_gen:  # OOV words are left out and reported as a rate
                rows.append((a if (w == "</s>" or w in m_in) else None, b))
            si, sg = oi, og
    ppl = {}
    for lam in np.round(np.arange(0.05, 1.0, 0.05), 2):
        lp = [
            math.log10(lam * 10**a + (1 - lam) * 10**b) if a is not None else math.log10((1 - lam) * 10**b)
            for a, b in rows
        ]
        ppl[float(lam)] = float(10 ** (-np.mean(lp)))
    lam = min(ppl, key=ppl.get)
    n_tok = sum(len(s) + 1 for s in tune)
    info = {
        "order": ORDER,
        "lambda": lam,
        "ppl_mix": ppl[lam],
        "ppl_grid": ppl,
        "ppl_general_only": float(10 ** (-np.mean([b for _, b in rows]))),
        "tune_sentences": len(tune),
        "tune_tokens": n_tok,
        "tune_oov_rate": 1 - len(rows) / n_tok,
        "kenlm_commit": (
            open(os.path.join(LM_DIR, "kenlm_commit.txt")).read().strip()
            if os.path.exists(os.path.join(LM_DIR, "kenlm_commit.txt"))
            else None
        ),
    }
    info |= json.load(open(os.path.join(LM_DIR, "corpus_info.json")))
    json.dump(info, open(os.path.join(LM_DIR, "lm_info.json"), "w"), indent=1)
    os.makedirs(OUT, exist_ok=True)
    json.dump(info, open(os.path.join(OUT, "lm_info.json"), "w"), indent=1)
    print(f"mixing weight {lam}: perplexity {ppl[lam]:.1f} (general model alone {info['ppl_general_only']:.1f})")


def lexicon():
    """spelling -> words with that first pronunciation, most frequent first."""
    out = {}
    for w, prons in _get_cmudict().items():
        if prons:
            try:
                ids = tuple(PHONEME_TO_ID[p.rstrip("012")] for p in prons[0])
            except KeyError:
                continue
            out.setdefault(spell(ids), []).append(w)
    return out


class Mix:
    """Linear mix of two KenLM models. Words unknown to the in-domain model get probability 0 from it."""

    def __init__(self, lam):
        import kenlm

        self.kenlm = kenlm
        self.m = [kenlm.Model(os.path.join(LM_DIR, f"{n}{ORDER}.bin")) for n in ("indomain", "libri")]
        self.lam = lam
        self.order = max(m.order for m in self.m)

    def start(self):
        s = (self.kenlm.State(), self.kenlm.State())
        self.m[0].BeginSentenceWrite(s[0])
        self.m[1].BeginSentenceWrite(s[1])
        return s

    def score(self, state, w):
        """log10 p(w | state) and the next state."""
        o = (self.kenlm.State(), self.kenlm.State())
        a = self.m[0].BaseScore(state[0], w, o[0])
        b = self.m[1].BaseScore(state[1], w, o[1])
        p = (1 - self.lam) * 10**b + (self.lam * 10 ** a if (w == "</s>" or w in self.m[0]) else 0.0)
        return math.log10(p) if p > 0 else -99.0, o

    def known(self, w):
        return w in self.m[1] or w in self.m[0]


def make_decoder(lam):
    from pyctcdecode.alphabet import Alphabet
    from pyctcdecode.constants import AVG_TOKEN_LEN, DEFAULT_UNK_LOGP_OFFSET, LOG_BASE_CHANGE_FACTOR
    from pyctcdecode.decoder import BeamSearchDecoderCTC
    from pyctcdecode.language_model import AbstractLanguageModel
    from pygtrie import CharTrie

    lex = lexicon()
    mix = Mix(lam)

    class LexiconLM(AbstractLanguageModel):
        """Scores a spelling by the summed probability of its homophones; the state follows the likeliest one."""

        def __init__(self):
            self.alpha, self.beta, self.unk_score_offset = 0.5, 1.0, DEFAULT_UNK_LOGP_OFFSET
            self._trie = CharTrie.fromkeys(lex)

        @property
        def order(self):
            return mix.order

        def get_start_state(self):
            return mix.start()

        def score_partial_token(self, partial_token):
            unk = self.unk_score_offset * int(self._trie.has_node(partial_token) == 0)
            return unk * len(partial_token) / AVG_TOKEN_LEN if len(partial_token) > AVG_TOKEN_LEN else unk

        def score(self, prev_state, word, is_last_word=False):
            cands = [w for w in lex.get(word, ()) if mix.known(w)]
            if cands:
                sc = [mix.score(prev_state, w) for w in cands]
                k = int(np.argmax([s for s, _ in sc]))
                lp, state = math.log10(sum(10**s for s, _ in sc)), sc[k][1]
            else:  # not in the lexicon, or unknown to both LMs
                lp, state = mix.score(prev_state, "<unk>")
                lp += self.unk_score_offset
            if is_last_word:
                lp += mix.score(state, "</s>")[0]
            return self.alpha * lp * LOG_BASE_CHANGE_FACTOR + self.beta, state

        def reset_params(self, **params):
            for k in ("alpha", "beta"):
                if params.get(k) is not None:
                    setattr(self, k, float(params[k]))

    dec = BeamSearchDecoderCTC(Alphabet.build_alphabet(labels()), LexiconLM())

    def words_of(spellings, beam=8):
        """Pick the words of a decoded spelling sequence with a beam search over homophones."""
        hyps = [(0.0, mix.start(), [])]
        for sp in spellings:
            cands = lex.get(sp) or ["<oov>"]
            new = []
            for lp, st, ws in hyps:
                for w in cands:
                    s, o = mix.score(st, w) if w != "<oov>" else (-99.0, st)
                    new.append((lp + s, o, ws + [w]))
            hyps = sorted(new, key=lambda h: -h[0])[:beam]
        return max(hyps, key=lambda h: h[0] + mix.score(h[1], "</s>")[0])[2] if hyps else []

    return dec, words_of, lex


_W = {}


def _init(lam):
    _W["dec"], _W["words_of"], _W["lex"] = make_decoder(lam)


def _decode(job):
    """(log-probs, alpha, beta) -> words."""
    lp, al, be = job
    d = _W["dec"]
    d.reset_params(alpha=al, beta=be)
    return _W["words_of"](d.decode(lp, beam_width=BEAM).split())


def _spell(job):
    """(log-probs, alpha, beta) -> phoneme spellings, homophones unresolved. Used by newday_align.py --lm."""
    lp, al, be = job
    d = _W["dec"]
    d.reset_params(alpha=al, beta=be)
    return d.decode(lp, beam_width=BEAM)


def spell_ids(text):
    """Spellings -> phoneme ids with SIL after every word, as in text_to_ids."""
    out = []
    for tok in text.split():
        out += [CHARS.index(c) + 1 for c in tok] + [SIL_ID]
    return out


def greedy_words(lp, lex):
    """Greedy path split at SIL; a spelling becomes the first CMUdict word with it."""
    best, prev, out, cur = lp.argmax(-1), None, [], []
    for t in list(best) + [SIL_ID]:
        t = int(t)
        if t != prev and t != BLANK_ID:
            if t == SIL_ID:
                if cur:
                    out.append((lex.get(spell(cur)) or ["<oov>"])[0])
                cur = []
            else:
                cur.append(t)
        prev = t
    return out


def greedy_per(lp, ref):
    best, prev, hyp = lp.argmax(-1), None, []
    for t in best:
        t = int(t)
        if t != prev and t != BLANK_ID:
            hyp.append(t)
        prev = t
    return wedits(hyp, list(ref)), len(ref)


def pool(lam, n):
    import multiprocessing as mp

    return mp.get_context("fork").Pool(n, initializer=_init, initargs=(lam,))


def expand(spec):
    name, _, dirs = spec.partition("=")
    out = []
    for pat in dirs.split(","):
        out += [h for h in sorted(glob.glob(pat.strip())) if os.path.exists(os.path.join(h, "val_results.json"))]
    if not out:
        raise SystemExit(f"--run {name}: no finished run matches {dirs}")
    return name, out


def dump_path(run_dir, variant):
    return os.path.join(DUMPS, f"{os.path.basename(run_dir.rstrip('/'))}_{variant}.pt")


def _coral(xs_new, xs_prev):
    """Match mean and covariance to the previous day's (Ledoit-Wolf over all bins)."""
    from sklearn.covariance import LedoitWolf

    A, B = np.concatenate(xs_new), np.concatenate(xs_prev)
    mu_a, mu_b = A.mean(0), B.mean(0)
    Ca, Cb = LedoitWolf().fit(A).covariance_, LedoitWolf().fit(B).covariance_

    def pw(C, e):
        v, U = np.linalg.eigh(C)
        return (U * np.clip(v, 1e-8, None) ** e) @ U.T

    return mu_a, pw(Ca, -0.5) @ pw(Cb, 0.5), mu_b


def cmd_dump(args, runs):
    import torch
    import torch.nn.functional as F
    import src.data.datasets as D
    from scripts.core.finetune_ctc import (
        REGION_KEY,
        Labelled,
        _session_date,
        build_samba_cfg,
        make_model,
        session_input_layers,
    )

    torch.set_num_threads(args.threads)
    os.makedirs(DUMPS, exist_ok=True)
    variants = args.variants.split(",")
    data = {}
    for name, dirs in runs.items():
        for d in dirs:
            todo = [v for v in variants if args.force or not os.path.exists(dump_path(d, v))]
            if not todo:
                continue
            a = json.load(open(os.path.join(d, "run_config.json")))["args"]
            held = sorted(s.strip() for s in (a.get("exclude_sessions") or "").split(",") if s.strip())
            if held != sorted(HELD):
                raise SystemExit(f"{d} was not trained with --exclude-sessions {','.join(HELD)}")
            key = REGION_KEY[a["region"]]
            fkw = dict(
                cache_dir=a["cache_dir"],
                splits_csv=a["splits_csv"],
                regions=(key,),
                protocol=a["protocol"],
                participants=["T15", "T16"],
            )
            tasks = tuple(t for t in a["tasks"].split(",") if t)
            sig = (a["cache_dir"], a["splits_csv"], key, a["protocol"], tasks, a.get("smooth_sigma") or 0.0)
            if sig not in data:  # T15 / T16 only, small enough for the CPU
                sm = a.get("smooth_sigma") or 0.0
                data = {
                    sig: dict(
                        val=Labelled(D.FinetuneDataset("val", tasks=("125k",), **fkw), sm),
                        train=Labelled(D.FinetuneDataset("train", tasks=tasks, **fkw), sm),
                    )
                }
            val, train = data[sig]["val"], data[sig]["train"]
            smap = json.load(open(os.path.join(os.path.dirname(a["splits_csv"]), "session_map.json")))
            cfg = build_samba_cfg()
            if a.get("dropout") is not None:
                cfg = dataclasses.replace(cfg, dropout=a["dropout"])
            counts = D.session_channel_counts(a["cache_dir"], a["splits_csv"], key)
            base = torch.load(os.path.join(d, "best_per.pt"), map_location="cpu")["model"]
            part = train.ds.meta.groupby("session").participant.first().to_dict()
            prev = {}
            for s in HELD:  # as newday_adapt.py --init prev
                cands = [
                    t
                    for t in smap
                    if t not in HELD
                    and t.split(":")[0] == s.split(":")[0]
                    and part.get(t) == part.get(s)
                    and _session_date(t)
                    and _session_date(t) < _session_date(s)
                    and counts[smap[t]] == counts[smap[s]]
                ]
                prev[s] = max(cands, key=_session_date)
            for v in todo:
                model = make_model(a, cfg, counts)
                model.load_state_dict(base)
                model.eval()
                _, s_mod = session_input_layers(model.encoder, len(smap))
                layer = lambda sid: s_mod[sid] if isinstance(s_mod, torch.nn.ModuleList) else s_mod[str(sid)]
                if v in ("prev", "coral"):
                    for s in HELD:
                        layer(smap[s]).load_state_dict(layer(smap[prev[s]]).state_dict())
                sess = [SEEN] if v == "seen" else list(HELD)
                idx = [i for i in range(len(val)) if val.ds.meta.session.iloc[i] in sess]
                tf = {}
                if v == "coral":  # unlabelled training trials of both days
                    for s in HELD:
                        xs = lambda day: [
                            train[i][D.X_KEY[key]].numpy()
                            for i in range(len(train))
                            if train.ds.meta.session.iloc[i] == day
                        ]
                        tf[smap[s]] = _coral(xs(s), xs(prev[s]))
                trials = []
                with torch.no_grad():
                    for st in range(0, len(idx), 8):
                        b = D.collate_fn([val[i] for i in idx[st : st + 8]])
                        x = b[D.X_KEY[key]]
                        if tf:
                            x = x.clone()
                            for i, sid in enumerate(b["session_ids"].tolist()):
                                mu_a, M, mu_b = tf[sid]
                                n = int(b["lengths"][i])
                                x[i, :n] = torch.from_numpy(((x[i, :n].numpy() - mu_a) @ M + mu_b).astype(np.float32))
                        logits, flen = model(x.transpose(1, 2).contiguous(), b["lengths"], b["session_ids"])
                        lp = F.log_softmax(logits.float(), -1)
                        for i in range(lp.size(0)):
                            trials.append(
                                dict(
                                    lp=lp[i, : int(flen[i])].numpy().astype(np.float32),
                                    text=b["text"][i],
                                    session={v_: k_ for k_, v_ in smap.items()}[int(b["session_ids"][i])],
                                    ref=b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist(),
                                )
                            )
                torch.save({"trials": trials, "prev": prev if v != "seen" else None, "variant": v}, dump_path(d, v))
                pe = {}
                for t in trials:
                    e, n = greedy_per(t["lp"], t["ref"])
                    pe.setdefault(t["session"], [0, 0])
                    pe[t["session"]][0] += e
                    pe[t["session"]][1] += n
                per = {s: round(100 * e / n, 1) for s, (e, n) in pe.items()}
                print(
                    f"{os.path.basename(d)} {v}: {len(trials)} sentences, greedy PER {per}"
                    + (f", previous days {prev}" if v != "seen" else ""),
                    flush=True,
                )


def load(d, v):
    import torch

    return torch.load(dump_path(d, v), weights_only=False)["trials"]


def lm_info():
    return json.load(open(os.path.join(OUT, "lm_info.json")))


def wer_rows(trials, hyps):
    """(session, word edits, reference words) per sentence."""
    return [(t["session"], wedits(h, norm(t["text"])), len(norm(t["text"]))) for t, h in zip(trials, hyps)]


def macro(rows):
    by = {}
    for s, e, n in rows:
        by.setdefault(s, [0, 0])
        by[s][0] += e
        by[s][1] += n
    days = {s: 100 * e / n for s, (e, n) in by.items()}
    return float(np.mean(list(days.values()))), days


def cmd_tune(args, runs):
    lam = lm_info()["lambda"]
    dirs = [d for ds in runs.values() for d in ds]
    trials = [t for d in dirs for t in load(d, "seen")]
    grid = {}
    with pool(lam, args.workers) as p:
        for al, be in itertools.product(ALPHAS, BETAS):
            hyps = p.map(_decode, [(t["lp"], al, be) for t in trials], chunksize=4)
            grid[f"{al}/{be}"] = macro(wer_rows(trials, hyps))[0]
            print(f"  alpha {al} beta {be}: WER {grid[f'{al}/{be}']:.1f}", flush=True)
    best = min(grid, key=grid.get)
    al, be = map(float, best.split("/"))
    lex = lexicon()
    greedy = macro(wer_rows(trials, [greedy_words(t["lp"], lex) for t in trials]))[0]
    res = {
        "alpha": al,
        "beta": be,
        "lambda": lam,
        "beam": BEAM,
        "val_wer_lm": grid[best],
        "val_wer_greedy": greedy,
        "runs": dirs,
        "n_sentences": len(trials),
        "grid": grid,
    }
    json.dump(res, open(os.path.join(OUT, "tune.json"), "w"), indent=1)
    print(
        f"known day ({len(dirs)} runs, {len(trials)} sentences): WER greedy {greedy:.1f}, LM {grid[best]:.1f} "
        f"(alpha {al}, beta {be})"
    )


def bootstrap(ea, eb, n, day, B=10000, seed=0):
    """Paired bootstrap of macro WER(a) - WER(b), sentences resampled within day."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(day == q) for q in np.unique(day)]
    f = lambda pk: np.mean([100 * (ea[g].sum() - eb[g].sum()) / n[g].sum() for g in pk])
    d = [f([rng.choice(g, len(g)) for g in groups]) for _ in range(B)]
    return float(f(groups)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cmd_score(args, runs):
    tune = json.load(open(os.path.join(OUT, "tune.json")))
    al, be, lam = tune["alpha"], tune["beta"], tune["lambda"]
    lex = lexicon()
    rep = {
        "alpha": al,
        "beta": be,
        "lambda": lam,
        "beam": BEAM,
        "tuned_on": f"{SEEN} validation sentences (variant seen: the same sentences, so not held out)",
        "variants": {},
    }
    with pool(lam, args.workers) as p:
        for v in args.variants.split(","):
            res, errs = {}, {}
            for name, dirs in runs.items():
                seeds, sets = [], []
                for d in dirs:
                    tr = load(d, v)
                    rows = wer_rows(tr, p.map(_decode, [(t["lp"], al, be) for t in tr], chunksize=2))
                    g = macro(wer_rows(tr, [greedy_words(t["lp"], lex) for t in tr]))[0]
                    pe = {}
                    for t in tr:
                        e, n = greedy_per(t["lp"], t["ref"])
                        pe.setdefault(t["session"], [0, 0])
                        pe[t["session"]][0] += e
                        pe[t["session"]][1] += n
                    m, days = macro(rows)
                    seeds.append(
                        {
                            "dir": d,
                            "wer_lm": m,
                            "days": days,
                            "wer_greedy": g,
                            "per": float(np.mean([100 * e / n for e, n in pe.values()])),
                        }
                    )
                    sets.append(rows)
                    keys = [(t["session"], t["text"]) for t in tr]
                    assert keys == [(t["session"], t["text"]) for t in load(dirs[0], v)], "sentences differ"
                errs[name] = (
                    np.mean([[e for _, e, _ in r] for r in sets], 0),
                    np.array([n for _, _, n in sets[0]]),
                    np.array([s for s, _, _ in sets[0]]),
                )
                ens = None
                if len(dirs) > 1:  # ensemble: average the seeds' probabilities, decode once
                    tr0 = load(dirs[0], v)
                    lps = [[t["lp"] for t in load(d, v)] for d in dirs]
                    mean_lp = [
                        np.log(np.mean([np.exp(l[i]) for l in lps], 0) + 1e-12).astype(np.float32)
                        for i in range(len(tr0))
                    ]
                    erows = wer_rows(tr0, p.map(_decode, [(l, al, be) for l in mean_lp], chunksize=2))
                    pe = {}
                    for t, l in zip(tr0, mean_lp):
                        e, n = greedy_per(l, t["ref"])
                        pe.setdefault(t["session"], [0, 0])
                        pe[t["session"]][0] += e
                        pe[t["session"]][1] += n
                    ens = {
                        "wer_lm": macro(erows)[0],
                        "days": macro(erows)[1],
                        "per": float(np.mean([100 * e / n for e, n in pe.values()])),
                    }
                w = [s["wer_lm"] for s in seeds]
                res[name] = {
                    "seeds": seeds,
                    "wer_lm": {"mean": float(np.mean(w)), "sd": float(np.std(w, ddof=1)) if len(w) > 1 else None},
                    "wer_greedy": float(np.mean([s["wer_greedy"] for s in seeds])),
                    "per": float(np.mean([s["per"] for s in seeds])),
                    "by_day": {k: float(np.mean([s["days"][k] for s in seeds])) for k in seeds[0]["days"]},
                    "ensemble": ens,
                }
                print(
                    f"{v:6s} {name:12s} WER LM {np.mean(w):5.1f} (greedy words {res[name]['wer_greedy']:5.1f}, "
                    f"PER {res[name]['per']:5.1f}; {len(dirs)} seeds)"
                    + (f" | ensemble WER {ens['wer_lm']:5.1f} PER {ens['per']:5.1f}" if ens else ""),
                    flush=True,
                )
            for ref in [r.strip() for r in (args.reference or "").split(",") if r.strip()]:
                for name in errs:
                    if name != ref and ref in errs:
                        pt, lo, hi = bootstrap(errs[name][0], errs[ref][0], errs[ref][1], errs[ref][2])
                        res[name].setdefault("vs", {})[ref] = {"delta_wer": pt, "ci95": [lo, hi]}
                        print(f"   {name} - {ref}: {pt:+.1f} WER [{lo:+.1f}, {hi:+.1f}]")
            rep["variants"][v] = res
    json.dump(rep, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["corpus", "build", "dump", "tune", "score"])
    ap.add_argument("--run", action="append", default=[], help="name=dir[,dir...] (globs ok): seeds of one model")
    ap.add_argument("--variants", default="seen,prev,stage,coral")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads for dump")
    ap.add_argument("--memory", default="4G", help="lmplz memory")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUT, "newday_wer.json"))
    args = ap.parse_args()
    runs = dict(expand(s) for s in args.run)
    {"corpus": cmd_corpus, "build": cmd_build}.get(args.cmd, lambda a: None)(args)
    if args.cmd in ("dump", "tune", "score"):
        if not runs:
            raise SystemExit("--run is required")
        {"dump": cmd_dump, "tune": cmd_tune, "score": cmd_score}[args.cmd](args, runs)


if __name__ == "__main__":
    main()
