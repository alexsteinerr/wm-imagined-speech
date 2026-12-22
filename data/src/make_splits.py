# 70/15/15 split over all datasets, grouped by sentence text.
import json, pickle, re
from pathlib import Path
import numpy as np, pandas as pd

CACHE = Path("cache")
SEED, FRACS = 42, (0.70, 0.15, 0.15)


def session_of(s):
    m = re.search(r"t\d+\.\d{4}\.\d{2}\.\d{2}", str(s))
    return m.group(0) if m else str(s)


def norm_text(t):
    t = re.sub(r"[^a-z0-9' ]+", " ", str(t).lower())
    return re.sub(r"\s+", " ", t).strip()


def index_cache():
    rows = []
    for p in sorted(CACHE.glob("*.pkl")):
        if "data_test" in p.name:  # no labels
            continue
        for i, t in enumerate(pickle.load(open(p, "rb"))):
            xv, xd = t.get("x_v"), t.get("x_d")
            rows.append(
                dict(
                    key=f"{p.name}#{i}",
                    dataset=t["dataset"],
                    participant=t["participant"],
                    session=f'{t["dataset"]}:{session_of(t["session"])}',
                    behaviour=t["behaviour"],
                    behaviour_fine=t.get("behaviour_fine", t["behaviour"]),
                    task=t.get("task", ""),
                    corpus=t.get("corpus", "sentence"),
                    feature=t.get("feature", "sbp"),
                    text=norm_text(t.get("text", "")),
                    has_v=xv is not None,
                    has_d=xd is not None,
                    n_bins=len(xv if xv is not None else xd),
                )
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("cache/ has no usable .pkl files. Run build_cache.py first.")
    return df


def build(df, seed=SEED, fracs=FRACS):
    df = df.copy()
    df["split"] = "drop"
    lab = (df.dataset == "kunz") & (df.corpus == "sentence") & (df.text != "")
    counts = df[lab].groupby("text").size()
    texts = counts.index.to_numpy().copy()
    np.random.default_rng(seed).shuffle(texts)  # all trials with the same text move together
    c = counts.loc[texts].to_numpy(float)
    before = (np.cumsum(c) - c) / c.sum()
    lbl = np.where(before < fracs[0], "train", np.where(before < fracs[0] + fracs[1], "val", "test"))
    t2s = dict(zip(texts, lbl))
    df.loc[lab, "split"] = df.loc[lab, "text"].map(t2s)
    held = {t for t, s in t2s.items() if s in ("val", "test")}
    df.loc[(df.dataset == "kunz") & (df.corpus == "word"), "split"] = "aux"
    ext = df.dataset.isin(["willett", "card"])
    n_match = int((ext & df.text.isin(held)).sum())
    df.loc[ext & ~df.text.isin(held), "split"] = "aux"
    print(f"dropped {n_match} Willett/Card trials whose text matches a held-out Kunz sentence")
    return df, held


if __name__ == "__main__":
    df, held = build(index_cache())
    k = df[df.split.isin(["train", "val", "test"])]
    assert (k.groupby("text").split.nunique() <= 1).all(), "a sentence is in two splits"
    assert not (set(df[df.dataset.isin(["willett", "card"]) & (df.split == "aux")].text) & held)
    df.to_csv(CACHE / "splits.csv", index=False)
    json.dump(
        {s: i for i, s in enumerate(sorted(df.session.unique()))}, open(CACHE / "session_map.json", "w"), indent=1
    )
    print(df.groupby(["dataset", "corpus", "behaviour", "split"]).size().unstack(fill_value=0))
    print("\nKunz IS sentences by participant and split:")
    print(
        df[(df.dataset == "kunz") & (df.corpus == "sentence") & (df.behaviour == "IS")]
        .groupby(["participant", "task", "split"])
        .size()
        .unstack(fill_value=0)
    )
