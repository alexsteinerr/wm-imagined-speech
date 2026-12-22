# Helpers shared by the adapters, and the Kunz word tasks.
import re
from collections import Counter
from pathlib import Path
import numpy as np, scipy.io as sio
from config import CLIP, DORSAL, FINE2COARSE, INTERLEAVED_L_WINDOW, K_MAD, PASSIVE_WINDOW, VENTRAL, WORDS


def _scalar(a):
    return int(np.ravel(a)[0])


def _str(c):
    return str(np.ravel(c)[0]) if np.size(c) else ""


def rebin20(x, bin_ms):
    """Average 10 ms bins in pairs, dropping an odd last bin."""
    if bin_ms == 20:
        return x
    assert bin_ms == 10, bin_ms
    T = len(x) // 2 * 2
    return x[:T].reshape(-1, 2, x.shape[1]).mean(1)


def stats_from(xlog):
    """Clip bounds at +-K_MAD MADs, then mean/sd of the clipped log data.
    Falls back to the sd when the MAD is 0, which happens with count data.
    """
    med = np.median(xlog, 0)
    mad = 1.4826 * np.median(np.abs(xlog - med), 0)
    mad = np.where(mad < 1e-3, xlog.std(0), mad) + 1e-6
    lo, hi = med - K_MAD * mad, med + K_MAD * mad
    xc = np.clip(xlog, lo, hi)
    return dict(lo=lo, hi=hi, mu=xc.mean(0), sd=np.maximum(xc.std(0), 1e-6))


def apply_stats(x, st):
    """log1p, clip, z-score, clip again."""
    x = np.log1p(np.maximum(x, 0))
    return np.clip((np.clip(x, st["lo"], st["hi"]) - st["mu"]) / st["sd"], -CLIP, CLIP).astype(np.float32)


def session_stats(all_path):
    """Session-wide statistics from the allBehaviors file."""
    m = sio.loadmat(all_path)
    x = rebin20(m["spikePow"].astype(np.float64), _scalar(m["binSize"]))
    return stats_from(np.log1p(np.maximum(x, 0)))


def robust_norm_blocks(x, blocks):
    """Robust z-score of (T, C) raw power, per block and channel."""
    out = np.empty(x.shape, np.float32)
    for b in np.unique(blocks):
        m = blocks == b
        out[m] = apply_stats(x[m], stats_from(np.log1p(np.maximum(x[m], 0))))
    return out


def parse_sets(m):
    """Concatenate the ventral and the dorsal arrays (T17 has two dorsal arrays, so 128 columns)."""
    names = [_str(a) for a in np.ravel(m["chanSetNames"])]
    sets = [np.ravel(a).astype(int) - 1 for a in np.ravel(m["chanSets"])]
    cat = lambda L: np.concatenate(L) if L else None
    return (cat([s for n, s in zip(names, sets) if n in VENTRAL]), cat([s for n, s in zip(names, sets) if n in DORSAL]))


def cue_word(c):
    """Isolated task cues: 'ban', 'ban-attempted', 'DO_NOTHING', '  ' (blank reading cue)."""
    head = _str(c).strip().lower().split("-")[0].strip()
    if head in WORDS:
        return head
    if head in ("", "do_nothing"):
        return "rest"
    return None


def parse_inter(c):
    """Interleaved cue -> (word, coarse behaviour, fine label). The format differs per participant:
    T12: 'ban\n(attempted)$1', 'ban\n(imagined)$1', 'ban$0'  ($0 = listening, inferred)
    T15, T17: 'ban (attempted)', 'ban (imaginedlistening)', 'ban (passivelistening)'
    T16: 'ban,(imagined)', 'ban,(mimed)', 'ban,listen'
    """
    s = _str(c).lower()
    flag = s.partition("$")[2]
    word = next((w for w in WORDS if re.search(rf"\b{w}\b", s)), None)
    if word is None:
        return ("rest", "rest", "rest") if re.search(r"do_?nothing", s) else (None, "unk", "unparsed")
    if "passivelisten" in s or re.search(r"\blisten\b", s):
        return word, "L", "passivelistening"
    if "imaginedlisten" in s:
        return word, "IS", "imaginedlistening"
    if "imagin" in s:
        return word, "IS", "imagined"
    if "attempt" in s:
        return word, "AS", "attempted"
    if "mimed" in s or "mouthed" in s:
        return word, "AS", "mimed"
    if flag == "0":
        return word, "L", "listening_flag0"
    return word, "unk", "unparsed"


def load_words(path, stats=None):
    m = sio.loadmat(path)
    stem = Path(path).stem
    kind = "interleaved" if "interleaved" in stem.lower() else "isolated"
    sess = stem.split("_")[0]
    part = sess.split(".")[0].upper()
    fine_file = None if kind == "interleaved" else stem.split("_")[1]
    # T12 interleaved: spikePow is a copy of binnedTX (8-bit threshold crossings), so skip it
    feature = "tx" if np.array_equal(m["spikePow"], m["binnedTX"]) else "sbp"
    if feature == "tx":
        print(f"NOTE {stem}: spikePow is identical to binnedTX; tagged feature='tx' (never pooled with SBP)")
    bs = _scalar(m["binSize"])
    sp = m["spikePow"].astype(np.float64)
    if stats is None:  # interleaved: every behaviour in every block
        stats = stats_from(np.log1p(np.maximum(rebin20(sp, bs), 0)))
    iv, idd = parse_sets(m)
    blk = np.ravel(m["blockNum"])
    cues = np.ravel(m["trialCues"]).astype(int)
    cl = np.ravel(m["cueList"])
    go = np.asarray(m["goTrialEpochs"], dtype=np.int64)
    delay = np.asarray(m["delayTrialEpochs"], dtype=np.int64)
    skipped = Counter()
    for i, (s, e) in enumerate(go):
        if kind == "isolated":
            word, coarse, f = cue_word(cl[cues[i] - 1]), FINE2COARSE[fine_file], fine_file
            if word is None:
                skipped["unparsed"] += 1
                continue
            if word == "rest":
                skipped["rest"] += 1
                continue
        else:
            word, coarse, f = parse_inter(cl[cues[i] - 1])
            if coarse in ("unk", "rest"):
                skipped[coarse] += 1
                continue
        if coarse in ("L", "SR"):
            win = PASSIVE_WINDOW["isolated"] if kind == "isolated" else INTERLEAVED_L_WINDOW[part]
            if win == "delay_go":
                s = int(delay[i, 0])  # stimulus comes before the go period
        seg = apply_stats(rebin20(sp[s - 1 : e], bs), stats)  # epochs are 1-indexed, inclusive
        yield dict(
            dataset="kunz",
            participant=part,
            session=sess,
            block=int(blk[s - 1]),
            behaviour=coarse,
            behaviour_fine=f,
            task=f"word_{kind}",
            corpus="word",
            text=word,
            feature=feature,
            x_v=None if iv is None else seg[:, iv],
            x_d=None if idd is None else seg[:, idd],
        )
    if skipped:
        print(f"  {stem}: skipped {dict(skipped)}")
