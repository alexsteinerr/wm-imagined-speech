# Loaders for the Kunz sentences, Card and Willett.
from pathlib import Path
import h5py, numpy as np, scipy.io as sio
from config import CARD_D, CARD_SBP, CARD_TRANSFORM, CARD_V, CLIP, WILLETT_D, WILLETT_V
from adapters_words import _scalar, rebin20, stats_from, apply_stats, robust_norm_blocks, parse_sets


def _txt(c):
    if isinstance(c, bytes):
        c = c.decode("utf-8", "ignore")
    return " ".join(str(np.ravel(c)[0] if np.size(c) else "").split())  # also collapses padding spaces


def kunz_session_stats(files):
    """Statistics pooled over all sentence files of one day."""
    xs = []
    for f in files:
        m = sio.loadmat(f)
        xs.append(np.log1p(np.maximum(rebin20(m["spikePow"].astype(np.float64), _scalar(m["binSize"])), 0)))
    return stats_from(np.concatenate(xs))


def load_kunz(path, stats=None):
    """Cut the continuous recording at goTrialEpochs (1-indexed, inclusive).
    Without stats the file is normalised per block.
    """
    m = sio.loadmat(path)
    bs = _scalar(m["binSize"])
    f = 2 if bs == 10 else 1
    sp = m["spikePow"].astype(np.float64)
    blk = np.ravel(m["blockNum"])
    if f == 2:
        T = len(sp) // 2 * 2
        sp, blk = sp[:T].reshape(-1, 2, sp.shape[1]).mean(1), blk[:T:2]
    x = robust_norm_blocks(sp, blk) if stats is None else apply_stats(sp, stats)
    iv, idd = parse_sets(m)
    stem = Path(path).stem
    beh = "AS" if "attempted" in stem else "IS"
    task = "125k" if "125k" in stem else "50word"
    go = np.asarray(m["goTrialEpochs"], dtype=np.int64)
    for i, (s, e) in enumerate(go):
        s20, e20 = (s - 1) // f, -(-e // f)  # to 20 ms bins, rounding the end up
        yield dict(
            dataset="kunz",
            participant=stem.split(".")[0].upper(),
            session=stem,
            block=int(blk[s20]),
            behaviour=beh,
            behaviour_fine=beh,
            task=task,
            corpus="sentence",
            text=_txt(m["sentenceText"][i, 0]),
            x_v=None if iv is None else x[s20:e20][:, iv],
            x_d=None if idd is None else x[s20:e20][:, idd],
        )


def _card_tf(x):
    if CARD_TRANSFORM is None:
        return x
    name, mu, sd = CARD_TRANSFORM
    f = {"asinh": np.arcsinh, "clip4": lambda v: np.minimum(v, 4.0), "clip3": lambda v: np.minimum(v, 3.0)}[name]
    return ((f(x) - mu) / sd).astype(np.float32)


def load_card(path):
    """Card features are already z-scored and clipped at 10, so they are used as released."""
    sess = Path(path).parent.name  # e.g. t15.2023.08.11
    with h5py.File(path) as h:
        for k in h:
            g = h[k]
            sbp = np.clip(g["input_features"][:, CARD_SBP].astype(np.float32), -CLIP, CLIP)
            lab = g.attrs.get("sentence_label", "")
            yield dict(
                dataset="card",
                participant="T15",
                session=sess,
                block=int(g.attrs["block_num"]),
                behaviour="AS",
                behaviour_fine="AS",
                task="sentence",
                corpus="sentence",
                text=_txt(lab),
                x_v=_card_tf(sbp[:, CARD_V]),
                x_d=_card_tf(sbp[:, CARD_D]),
            )


def load_willett(path):
    """Per-sentence cell format only: spikePow is (1, N) cells of (T, 256), plus sentenceText and blockIdx."""
    m = sio.loadmat(path)
    sp = m["spikePow"]
    if not (sp.dtype == object and sp.shape[0] == 1):
        raise NotImplementedError(
            f"{Path(path).name}: spikePow is {sp.shape} {sp.dtype}, i.e. the continuous format. "
            "Run inspect_willett.py and paste the keys/shapes so the loader can be written."
        )
    n = sp.shape[1]
    sent = [sp[0, i].astype(np.float64) for i in range(n)]
    blk = np.concatenate([np.full(len(s), m["blockIdx"][i, 0]) for i, s in enumerate(sent)])
    x = robust_norm_blocks(np.concatenate(sent), blk)
    stem, off = Path(path).stem, 0
    for i, s in enumerate(sent):
        seg = x[off : off + len(s)]
        off += len(s)
        t = _txt(m["sentenceText"][i])
        if not t or t.upper() == "HELD OUT":
            continue  # unlabelled competition trials
        yield dict(
            dataset="willett",
            participant="T12",
            session=stem,
            block=int(m["blockIdx"][i, 0]),
            behaviour="AS",
            behaviour_fine="AS",
            task="sentence",
            corpus="sentence",
            text=t,
            x_v=seg[:, WILLETT_V],
            x_d=seg[:, WILLETT_D],
        )
