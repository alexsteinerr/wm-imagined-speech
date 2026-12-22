#!/usr/bin/env python
"""Pre-registered tests for ALIGN, on a newday_rot.py --arms prev readout.

python scripts/zero_shot/align_stats.py logs/align/readout.json
python scripts/zero_shot/align_stats.py logs/align2/readout.json _align2
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from scripts.zero_shot.newday_ens import paired

N_FLIP = 10000


def main(path, suffix="_align"):
    o = json.load(open(path))
    days = o["held_days"]
    E = {n: np.asarray(r["held"]["prev"]["errors"], float) for n, r in o["runs"].items()}
    P = {n: float(r["held"]["prev"]["per"]) for n, r in o["runs"].items()}
    lens = o["runs"]["card_anchored_swap"]["held"]["prev"]["ref_lens"]
    for n in E:
        if o["runs"][n]["held"]["prev"]["ref_lens"] != lens:
            raise SystemExit(f"{n}: different sentences")
    la, l0, sa, s0 = "card_anchored_swap" + suffix, "card_anchored_swap", "card_swap" + suffix, "card_swap"
    gated = suffix != "_align"  # second try: attribution is only tested if the primary is met
    prim = paired(E[l0], E[la], lens, days, N_FLIP)
    met = P[la] <= 33.3 and prim["p_value"] < 0.01
    scr = paired(E[s0], E[sa], lens, days, N_FLIP)
    attr = paired(E[l0] - E[la], E[s0] - E[sa], lens, days, N_FLIP)
    direct = paired(E[sa], E[la], lens, days, N_FLIP)
    out = {
        "per": P,
        "primary": {**prim, "met": met, "strong": P[la] <= 30.6},
        "scratch_gain": scr,
        "attribution_gain_difference": {
            **attr,
            "met": attr["gain"] >= 2 and attr["p_value"] < 0.05 and (met or not gated),
        },
        "lejepa_align_vs_scratch_align": direct,
    }
    json.dump(out, open(str(Path(path).with_name("stats.json")), "w"), indent=1)
    print(
        f"primary: {la} {P[la]:.1f} vs {l0} {P[l0]:.1f} (rule <= 33.3, p < 0.01): gain {prim['gain']:+.2f}, "
        f"p {prim['p_value']:.4f} -> {'met' if met else 'not met'}{' (strong)' if out['primary']['strong'] else ''}"
    )
    print(f"scratch: {sa} {P[sa]:.1f} vs {s0} {P[s0]:.1f}: gain {scr['gain']:+.2f}, p {scr['p_value']:.4f}")
    print(
        f"attribution (LeJEPA gain - scratch gain, rule >= 2, p < 0.05{', only if the primary is met' if gated else ''}): "
        f"{attr['gain']:+.2f}, "
        f"p {attr['p_value']:.4f} -> {'met' if out['attribution_gain_difference']['met'] else 'not met'}"
    )
    print(f"{la} vs {sa}: gain {direct['gain']:+.2f}, p {direct['p_value']:.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
