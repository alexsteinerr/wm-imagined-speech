# Run after make_splits.py. Adds split_kunz and pretrain_ok to cache/splits.csv.
import pickle
from pathlib import Path
import numpy as np, pandas as pd

CACHE, N_TEST, SEED, VAL_FRAC = Path("cache"), 30, 42, 0.15
df = pd.read_csv(CACHE / "splits.csv", keep_default_na=False)

# imagined 50-word trials in chronological order: (block, index within file)
rows = []
for p in sorted(CACHE.glob("*.pkl")):
    if "50words" in p.name and "imagined" in p.name:
        for i, t in enumerate(pickle.load(open(p, "rb"))):
            rows.append(dict(key=f"{p.name}#{i}", participant=t["participant"], block=int(t["block"]), idx=i))
o = pd.DataFrame(rows).sort_values(["participant", "block", "idx"])
test_keys = set(o.groupby("participant").tail(N_TEST).key)
test_texts = set(df[df.key.isin(test_keys)].text)

sent = (df.dataset == "kunz") & (df.corpus == "sentence") & (df.text != "")
df["split_kunz"] = "drop"
cand = sent & ~df.text.isin(test_texts)  # no trial may share a text with the test set
df.loc[df.key.isin(test_keys), "split_kunz"] = "test"
counts = df[cand].groupby("text").size()
texts = counts.index.to_numpy().copy()
np.random.default_rng(SEED).shuffle(texts)
c = counts.loc[texts].to_numpy(float)
before = (np.cumsum(c) - c) / c.sum()
lbl = np.where(before < 1 - VAL_FRAC, "train", "val")
df.loc[cand, "split_kunz"] = df.loc[cand, "text"].map(dict(zip(texts, lbl)))

held = set(df[df.split.isin(["val", "test"])].text) | set(df[df.split_kunz.isin(["val", "test"])].text)
kun = (df.dataset == "kunz") & (df.corpus == "sentence")
ok = (kun & df.split.eq("train") & df.split_kunz.eq("train")) | (~kun & df.split.eq("aux") & ~df.text.isin(held))
df["pretrain_ok"] = ok.map({True: "True", False: "False"})  # string, so read_csv cannot misparse it

assert not set(df[df.split_kunz == "train"].text) & set(df[df.split_kunz.isin(["val", "test"])].text)
df.to_csv(CACHE / "splits.csv", index=False)
print("test texts:", len(test_texts), "| pretrain_ok trials:", int(ok.sum()))
print(
    df[(df.dataset == "kunz") & (df.corpus == "sentence") & (df.behaviour == "IS") & (df.task == "50word")]
    .groupby(["participant", "split_kunz"])
    .size()
    .unstack(fill_value=0)
)
