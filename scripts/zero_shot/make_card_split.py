#!/usr/bin/env python3
"""Card T15 attempted-speech split for the zero-shot test. Writes to splits/:

  card_t15.csv            key, split_card in {train, val, test, drop}
  card_t15_heldout.txt    held-out days: every 5th day in date order
  card_t15_evaltexts.txt  val + test texts, which no model may train on

The split is by sentence text (80/10/10), because 761 texts occur on more than one day.
Rows already dropped in cache/splits.csv (Kunz val/test texts) stay dropped.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data.helper import _read_meta


def norm(t):
    return " ".join(str(t).lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-csv", default="cache/splits.csv")
    ap.add_argument("--out-dir", default="splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=5, help="hold out every n-th day (index n-1, 2n-1, ...)")
    args = ap.parse_args()

    m = _read_meta(args.splits_csv)
    c = m[m.dataset.eq("card") & m.participant.eq("T15") & m.corpus.eq("sentence") & m.behaviour.eq("AS")].copy()
    c["t"] = c.text.map(norm)
    ok = c.split.ne("drop") & c.t.ne("") & c.t.ne("rest")
    texts = sorted(set(c.loc[ok, "t"]))
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(texts))
    n_val = n_test = int(round(0.1 * len(texts)))
    role = {}
    for r, i in enumerate(perm):
        role[texts[i]] = "val" if r < n_val else "test" if r < n_val + n_test else "train"
    c["split_card"] = np.where(ok, c.t.map(role).fillna("drop"), "drop")

    days = sorted(c.session.unique(), key=lambda s: s.split(":")[1])
    held = [d for i, d in enumerate(days) if i % args.every == args.every - 1]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c[["key", "split_card"]].to_csv(out / "card_t15.csv", index=False)
    (out / "card_t15_heldout.txt").write_text("\n".join(held) + "\n")
    ev = sorted(t for t, r in role.items() if r in ("val", "test"))
    (out / "card_t15_evaltexts.txt").write_text("\n".join(ev) + "\n")

    print(
        f"{len(c)} Card T15 attempted-speech rows on {len(days)} days, {len(texts)} usable texts "
        f"({n_val} val, {n_test} test)"
    )
    print(c.split_card.value_counts().to_string())
    hd = c[c.session.isin(held)]
    print(
        f"held-out days ({len(held)}): "
        + ", ".join(
            f"{d.split(':')[1][4:]} ({(hd.session == d).sum()} trials, {((hd.session == d) & hd.split_card.eq('val')).sum()} val)"
            for d in held
        )
    )
    known = c[~c.session.isin(held)]
    print("known days: " + ", ".join(f"{k} {v}" for k, v in known.split_card.value_counts().items()))
    # each held-out day's previous known day, and the gap
    from datetime import datetime

    dt = lambda s: datetime.strptime(s.split(":")[1][4:], "%Y.%m.%d")
    for d in held:
        prev = max((k for k in days if k not in held and dt(k) < dt(d)), key=dt, default=None)
        print(f"  {d} <- {prev} ({(dt(d) - dt(prev)).days if prev else '-'} days)")


if __name__ == "__main__":
    main()
