#!/usr/bin/env python3
"""Word error rate with a word trigram LM (Kunz offline split, 50-word sentences).

The LM is trained on the Card, Kunz and Willett sentences that only use the 50-word vocabulary, without any
val/test text of either split. Decoding is a CTC prefix beam search over phoneme-spelled words, with SIL as
the word boundary. alpha and beta are chosen on val.

  python scripts/core/lm_decode.py dump --split val --run scratch=<dirs> ...
  python scripts/core/lm_decode.py tune --run scratch=<dirs> ...
  python scripts/core/lm_decode.py score --split test --reference scratch --run ...

Test dumps need --final and are refused for runs already in logs/test_scored_lm.json.
"""

import argparse
import glob
import itertools
import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data.helper import PHONEMES, PHONEME_TO_ID, SIL_ID, BLANK_ID, PARTICIPANTS, _get_cmudict

OUT = "logs/lm"
GUARD = "logs/test_scored_lm.json"
NAMES = {v: k for k, v in PARTICIPANTS.items()}
ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
BETAS = (-1.0, 0.0, 1.0, 2.0, 3.0)


def norm(t):
    return re.sub(r"[^a-z' ]", " ", str(t).lower()).split()


def corpus(splits_csv="cache/splits.csv"):
    """(vocabulary, training sentences); the vocabulary is that of the Kunz 50-word training set."""
    import pandas as pd

    d = pd.read_csv(splits_csv, keep_default_na=False)
    held = d.split.isin(["val", "test"]) | d.split_kunz.isin(["val", "test"])
    held_texts = {" ".join(norm(t)) for t in d.loc[held, "text"] if t}
    vocab = sorted(
        {
            w
            for t in d.loc[(d.dataset == "kunz") & (d.task == "50word") & (d.split_kunz == "train"), "text"]
            for w in norm(t)
        }
    )
    sents = sorted({" ".join(norm(t)) for t in d.loc[d.corpus == "sentence", "text"] if t})
    train = [s for s in sents if s and s not in held_texts and all(w in vocab for w in s.split())]
    return vocab, train


def lexicon(vocab):
    cmu = _get_cmudict()
    pron = {w: tuple(PHONEME_TO_ID[re.sub(r"\d", "", p)] for p in cmu[w][0]) for w in vocab}
    assert len(set(pron.values())) == len(pron), "homophones in the vocabulary"
    return pron


CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLM"  # one character per phoneme id 1..39
assert len(CHARS) == len(PHONEMES)


def spell(ids):
    return "".join(CHARS[i - 1] for i in ids)


def labels():
    lab = [""] * (SIL_ID + 1)  # 0 blank, 1..39 phonemes, 40 SIL
    for i in range(1, SIL_ID):
        lab[i] = CHARS[i - 1]
    lab[SIL_ID] = " "
    return lab


def write_arpa(sents, path, rename=lambda w: w, order=3):
    """Interpolated absolute discounting in backoff form."""
    toks = [["<s>"] + s.split() + ["</s>"] for s in sents]
    counts = [Counter() for _ in range(order + 1)]
    for t in toks:
        for n in range(1, order + 1):
            for i in range(len(t) - n + 1):
                g = tuple(t[i : i + n])
                if g != ("<s>",):
                    counts[n][g] += 1
    vocab = sorted({w for t in toks for w in t[1:]}) + ["<unk>"]
    n_tok = sum(counts[1].values())
    p = {1: {(w,): (counts[1][(w,)] + 0.5) / (n_tok + 0.5 * len(vocab)) for w in vocab}}
    lam = {}

    def prob(g):
        if len(g) == 1:
            return p[1].get(g, p[1][("<unk>",)])
        if g in p[len(g)]:
            return p[len(g)][g]
        return lam.get(g[:-1], 1.0) * prob(g[1:])

    for n in range(2, order + 1):
        n1 = sum(1 for c in counts[n].values() if c == 1)
        n2 = sum(1 for c in counts[n].values() if c == 2)
        D = min(max(n1 / (n1 + 2 * n2) if n1 + n2 else 0.5, 0.1), 0.9)
        ctx, types = Counter(), Counter()
        for g, c in counts[n].items():
            ctx[g[:-1]] += c
            types[g[:-1]] += 1
        for h in ctx:
            lam[h] = D * types[h] / ctx[h]

        p[n] = {g: max(c - D, 0) / ctx[g[:-1]] + lam[g[:-1]] * prob(g[1:]) for g, c in counts[n].items()}

    with open(path, "w") as f:
        f.write("\\data\\\n")
        f.write(f"ngram 1={len(p[1]) + 1}\n")
        for n in range(2, order + 1):
            f.write(f"ngram {n}={len(p[n])}\n")
        for n in range(1, order + 1):
            f.write(f"\n\\{n}-grams:\n")
            rows = list(p[n].items()) + ([(("<s>",), None)] if n == 1 else [])
            for g, pr in sorted(rows, key=lambda x: x[0]):
                lp = -99.0 if pr is None else math.log10(pr)
                line = f"{lp:.6f}\t{' '.join(rename(w) for w in g)}"
                if n < order and g in lam:
                    line += f"\t{math.log10(lam[g]):.6f}"
                f.write(line + "\n")
        f.write("\n\\end\\\n")
    return {"sentences": len(sents), "tokens": n_tok, "ngrams": {n: len(p[n]) for n in p}}


_DEC = {}


def decoder():
    """Beam search decoder, built once per process."""
    if "d" not in _DEC:
        import kenlm
        from pyctcdecode.alphabet import Alphabet
        from pyctcdecode.decoder import BeamSearchDecoderCTC
        from pyctcdecode.language_model import LanguageModel

        vocab, train = corpus()
        pron = lexicon(vocab)
        os.makedirs(OUT, exist_ok=True)
        arpa = os.path.join(OUT, "lm50_3gram_phonemespelled.arpa")
        info = write_arpa(train, arpa, rename=lambda w: spell(pron[w]) if w in pron else w)
        json.dump(info | {"vocab": vocab}, open(os.path.join(OUT, "lm50_info.json"), "w"), indent=1)
        lm = LanguageModel(kenlm.Model(arpa), unigrams=[spell(v) for v in pron.values()], alpha=0.5, beta=1.0)
        _DEC["d"] = BeamSearchDecoderCTC(Alphabet.build_alphabet(labels()), lm)
        _DEC["word"] = {spell(v): w for w, v in pron.items()}
        _DEC["pron"] = {v: w for w, v in pron.items()}
    return _DEC["d"]


def words_greedy(lp):
    """Greedy path split at SIL, each word looked up in the lexicon."""
    decoder()
    best, prev, out, cur = lp.argmax(-1), None, [], []
    for t in best.tolist():
        if t != prev and t != BLANK_ID:
            if t == SIL_ID:
                if cur:
                    out.append(_DEC["pron"].get(tuple(cur), "<oov>"))
                cur = []
            else:
                cur.append(t)
        prev = t
    if cur:
        out.append(_DEC["pron"].get(tuple(cur), "<oov>"))
    return out


def words_lm(lp, alpha, beta, beam=100):
    d = decoder()
    d.reset_params(alpha=alpha, beta=beta)
    return [_DEC["word"].get(w, "<oov>") for w in d.decode(lp, beam_width=beam).split()]


def wedits(h, r):
    dp = list(range(len(r) + 1))
    for i in range(1, len(h) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(r) + 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (h[i - 1] != r[j - 1]))
    return dp[-1]


def wer_table(trials, hyps):
    e = np.array([wedits(h, norm(t["text"])) for t, h in zip(trials, hyps)], float)
    n = np.array([len(norm(t["text"])) for t in trials], float)
    pid = np.array([t["pid"] for t in trials])
    by = {NAMES.get(int(q), str(q)): float(100 * e[pid == q].sum() / n[pid == q].sum()) for q in np.unique(pid)}
    return (
        {"macro": float(np.mean(list(by.values()))), "micro": float(100 * e.sum() / n.sum()), "by_participant": by},
        e,
        n,
        pid,
    )


def bootstrap(e_a, e_b, n, pid, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(pid == q) for q in np.unique(pid)]
    d = np.empty(B)
    for k in range(B):
        d[k] = np.mean(
            [
                100 * (e_a[s].sum() - e_b[s].sum()) / n[s].sum()
                for s in (rng.choice(g, len(g), replace=True) for g in groups)
            ]
        )
    pt = np.mean([100 * (e_a[g].sum() - e_b[g].sum()) / n[g].sum() for g in groups])
    return float(pt), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def expand(spec):
    name, _, dirs = spec.partition("=")
    out = []
    for pat in dirs.split(","):
        out += [h for h in sorted(glob.glob(pat.strip())) if os.path.exists(os.path.join(h, "best_per.pt"))]
    if not out:
        raise SystemExit(f"--run {name}: no finished run matches {dirs}")
    return name, out


def dump_path(run_dir, split):
    return os.path.join(OUT, "dumps", f"{os.path.basename(run_dir.rstrip('/'))}_{split}.pt")


def cmd_dump(args, runs):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    import src.data.datasets as D
    from scripts.core.finetune_ctc import Labelled, build_samba_cfg, make_model, REGION_KEY

    dirs = [d for ds in runs.values() for d in ds]
    if args.split == "test":
        if not args.final:
            raise SystemExit("--split test needs --final: test WER is scored once, for final configurations")
        done = json.load(open(GUARD)) if os.path.exists(GUARD) else {}
        again = [d for d in dirs if os.path.abspath(d) in done]
        if again and not args.force:
            raise SystemExit(f"already scored on test with the LM: {again} (see {GUARD})")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(OUT, "dumps"), exist_ok=True)
    for d in dirs:
        a = json.load(open(os.path.join(d, "run_config.json")))["args"]
        key = REGION_KEY[a.get("region", "i6v")]
        cache_dir, splits_csv = a.get("cache_dir", "cache"), a.get("splits_csv", "cache/splits.csv")
        ds = Labelled(
            D.FinetuneDataset(
                args.split,
                cache_dir=cache_dir,
                splits_csv=splits_csv,
                regions=(key,),
                protocol=a.get("protocol", "kunz"),
                tasks=("50word",),
            ),
            a.get("smooth_sigma", 0.0) or 0.0,
        )
        model = make_model(a, build_samba_cfg(), D.session_channel_counts(cache_dir, splits_csv, key))
        model.load_state_dict(torch.load(os.path.join(d, "best_per.pt"), map_location="cpu")["model"])
        model.to(device).eval()
        trials = []
        with torch.no_grad():
            for b in DataLoader(ds, 16, shuffle=False, collate_fn=D.collate_fn):
                x = b[D.X_KEY[key]].transpose(1, 2).contiguous().to(device)
                logits, flen = model(x, b["lengths"].to(device), b["session_ids"].to(device))
                lp = F.log_softmax(logits.float(), -1).cpu()
                for i in range(lp.size(0)):
                    trials.append(
                        dict(
                            lp=lp[i, : int(flen[i])].numpy().astype(np.float32),
                            text=b["text"][i],
                            pid=int(b["participant_ids"][i]),
                            ref=b["phonemes"][i, : int(b["phoneme_lengths"][i])].tolist(),
                        )
                    )
        torch.save(trials, dump_path(d, args.split))
        print(f"{d}: {len(trials)} {args.split} sentences -> {dump_path(d, args.split)}", flush=True)
        if args.split == "test":
            done = json.load(open(GUARD)) if os.path.exists(GUARD) else {}
            done[os.path.abspath(d)] = {"split": "test", "what": "lm dump"}
            json.dump(done, open(GUARD, "w"), indent=1)


def load_dump(d, split):
    import torch

    return torch.load(dump_path(d, split), weights_only=False)


def cmd_tune(args, runs):
    res = {}
    for name, dirs in runs.items():
        trials = [t for d in dirs for t in load_dump(d, "val")]
        grid = {}
        for al, be in itertools.product(ALPHAS, BETAS):
            grid[f"{al}/{be}"] = wer_table(trials, [words_lm(t["lp"], al, be) for t in trials])[0]["macro"]
        best = min(grid, key=grid.get)
        greedy = wer_table(trials, [words_greedy(t["lp"]) for t in trials])[0]["macro"]
        al, be = map(float, best.split("/"))
        res[name] = {
            "runs": dirs,
            "alpha": al,
            "beta": be,
            "val_wer_lm": grid[best],
            "val_wer_greedy": greedy,
            "grid": grid,
        }
        print(f"{name:14s} val WER greedy {greedy:5.1f}  LM {grid[best]:5.1f} (alpha {al}, beta {be})", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(args.out or os.path.join(OUT, "tune_val.json"), "w"), indent=1)


def cmd_score(args, runs):
    tune = json.load(open(args.tune))
    rep, errs = {}, {}
    for name, dirs in runs.items():
        al, be = tune[name]["alpha"], tune[name]["beta"]
        per_seed = []
        for d in dirs:
            trials = load_dump(d, args.split)
            lm_tab, e, n, pid = wer_table(trials, [words_lm(t["lp"], al, be) for t in trials])
            gr_tab, _, _, _ = wer_table(trials, [words_greedy(t["lp"]) for t in trials])
            per_seed.append({"dir": d, "wer_lm": lm_tab, "wer_greedy": gr_tab})
            errs.setdefault(name, []).append((e, n, pid))
        m = [s["wer_lm"]["macro"] for s in per_seed]
        g = [s["wer_greedy"]["macro"] for s in per_seed]
        rep[name] = {
            "alpha": al,
            "beta": be,
            "wer_lm": {"mean": float(np.mean(m)), "sd": float(np.std(m)), "seeds": m},
            "wer_greedy": {"mean": float(np.mean(g)), "sd": float(np.std(g)), "seeds": g},
            "seeds": per_seed,
        }
        print(
            f"{name:14s} {args.split} WER greedy {np.mean(g):5.1f}  LM {np.mean(m):5.1f} +- {np.std(m):.1f} "
            f"({len(m)} seeds)",
            flush=True,
        )
    for k, ref in enumerate(r.strip() for r in (args.reference or "").split(",") if r.strip()):
        e_r = np.mean([x[0] for x in errs[ref]], 0)
        n, pid = errs[ref][0][1], errs[ref][0][2]
        for name in errs:
            if name != ref:
                pt, lo, hi = bootstrap(np.mean([x[0] for x in errs[name]], 0), e_r, n, pid)
                entry = {"reference": ref, "delta_wer": pt, "ci95": [lo, hi]}
                if k == 0:
                    rep[name]["vs_reference"] = entry
                rep[name].setdefault("vs", {})[ref] = entry
                print(f"   {name} - {ref}: {pt:+.1f} WER [{lo:+.1f}, {hi:+.1f}]")
    json.dump(rep, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "tune", "score"])
    ap.add_argument("--run", action="append", required=True, help="name=dir[,dir...] (globs ok): seeds of one config")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reference", default=None, help="comma-separated; the first is stored as vs_reference")
    ap.add_argument("--tune", default=os.path.join(OUT, "tune_val.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs = dict(expand(s) for s in args.run)
    if args.cmd == "dump":
        cmd_dump(args, runs)
    elif args.cmd == "tune":
        cmd_tune(args, runs)
    else:
        args.out = args.out or os.path.join(OUT, f"wer_{args.split}.json")
        cmd_score(args, runs)


if __name__ == "__main__":
    main()
