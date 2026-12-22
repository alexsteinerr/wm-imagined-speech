# One pickle per source file + manifest.csv. Delete cache/*.pkl after changing the adapters.
import glob, pickle, csv, re, traceback
from collections import defaultdict
from pathlib import Path
from config import CACHE, NORM_SENTENCES
from adapters import load_kunz, load_card, load_willett, kunz_session_stats
from adapters_words import load_words, session_stats

ISO, INT = "data/kunz/isolatedVerbalBehaviors", "data/kunz/interleavedVerbalBehaviors"
CACHE.mkdir(exist_ok=True)
day = lambda p: re.search(r"t\d+\.\d{4}\.\d{2}\.\d{2}", Path(p).name).group(0)


def jobs():
    # Kunz sentences (the *_eval files are closed-loop blocks)
    sfiles = sorted(glob.glob("data/kunz/train/*.mat") + glob.glob("data/kunz/test/*.mat"))
    groups = defaultdict(list)
    for p in sfiles:
        groups[day(p)].append(p)
    for d, ps in groups.items():
        st = kunz_session_stats(ps) if NORM_SENTENCES == "session" else None
        for p in ps:
            yield p, (lambda p=p, st=st: load_kunz(p, st))
    # isolated words: stats from allBehaviors, trials from the six per-behaviour files
    for allf in sorted(glob.glob(f"{ISO}/*_allBehaviors_raw.mat")):
        st = session_stats(allf)
        for f in sorted(glob.glob(allf.replace("allBehaviors", "*"))):
            if "allBehaviors" not in f:
                yield f, (lambda f=f, st=st: load_words(f, st))
    # interleaved words
    for f in sorted(glob.glob(f"{INT}/*_raw.mat")):
        yield f, (lambda f=f: load_words(f))
    # Card test files have no labels
    for f in sorted(glob.glob("data/card/*/data_train.hdf5") + glob.glob("data/card/*/data_val.hdf5")):
        yield f, (lambda f=f: load_card(f))
    # Willett, without the unlabelled competitionHoldOut
    for f in sorted(glob.glob("data/willett/**/*.mat", recursive=True)):
        if "holdout" not in f.lower():
            yield f, (lambda f=f: load_willett(f))


def check(t0):
    for k, ok in (("x_v", (64,)), ("x_d", (64, 128))):
        a = t0[k]
        assert a is None or a.shape[1] in ok, f"{k} has {a.shape[1]} channels"


rows, failed = [], []
for path, make in jobs():
    out = CACHE / (re.sub(r"[^\w.-]", "_", path) + ".pkl")
    try:
        if out.exists():
            trials = pickle.load(open(out, "rb"))
        else:
            trials = list(make())
            if trials:
                pickle.dump(trials, open(out, "wb"))
        if trials:
            check(trials[0])
    except Exception:
        print("FAILED:", path)
        traceback.print_exc()
        failed.append(path)
        continue
    if not trials:
        print("EMPTY:", path)
        continue
    t0 = trials[0]
    rows.append(
        dict(
            file=path,
            dataset=t0["dataset"],
            participant=t0["participant"],
            corpus=t0["corpus"],
            behaviour=t0["behaviour"],
            n_trials=len(trials),
            n_labelled=sum(bool(t["text"]) for t in trials),
            c_v=None if t0["x_v"] is None else t0["x_v"].shape[1],
            c_d=None if t0["x_d"] is None else t0["x_d"].shape[1],
        )
    )
    print(f"ok  {len(trials):5d}  {path}")

if rows:
    with open(CACHE / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
print(f"\n{len(rows)} files cached, {len(failed)} failed")
