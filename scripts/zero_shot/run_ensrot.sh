#!/bin/bash
# Pseudo-label rotation with an ensemble of decoders (pre-registered).
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/ensrot; mkdir -p $A
C=checkpoints
LEJ="a=$C/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319,b=$C/ft_i6v_cellC_card_anchored_swap_align2_cardsplit_ms2_heldout_swap0.25_do0.4_adv0.6n_s42_20261213_024905,c=$C/ft_i6v_cellC_card_anchored_swap5_align2_cardsplit_ms2_heldout_swap0.5_do0.4_adv0.6n_s42_20261214_034245"
SCR="a=$C/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238,b=$C/ft_i6v_cellA_card_swap_align2_cardsplit_ms2_heldout_swap0.25_do0.4_adv0.6n_s42_20261213_060357,c=$C/ft_i6v_cellA_card_swap5_align2_cardsplit_ms2_heldout_swap0.5_do0.4_adv0.6n_s42_20261214_073627"
while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "ensrot: start"
if [ ! -f $A/smoke.ok ]; then
  run python scripts/zero_shot/newday_ensrot.py --bases "$LEJ" --reg 3 --rounds 1 --steps 3 --n-perm 20 --out $A/smoke.json > $A/smoke.out 2>&1
  if [ -f $A/smoke.json ] && grep -q "round 1 |" $A/smoke.out; then touch $A/smoke.ok; log "ensrot: smoke ok"
  else log "ensrot: smoke test failed (see $A/smoke.out)"; exit 1; fi
fi
for e in ens_lejepa ens_scratch; do
  B=$([ $e = ens_lejepa ] && echo "$LEJ" || echo "$SCR")
  for r in 0.3 3; do
    o=$A/held_${e}_reg${r}_d0
    [ -f $o.json ] || { wait_commit 20; run python scripts/zero_shot/newday_ensrot.py --bases "$B" --reg $r --rounds 3 --steps 200 \
        --out $o.json > $o.out 2>&1 || log "ensrot: $e reg $r failed"; }
    grep -E "^start|^round [0-9] \||final vs start" $o.out | sed -E 's/\(t15[^)]*\)//' | while read -r line; do log "ensrot: $e reg $r $line"; done
  done
done
run python scripts/zero_shot/pseudorot_stats.py $A ens_lejepa ens_scratch logs/pseudorot/held_card_anchored_swap_reg0_d0.json \
    > $A/stats.out 2>&1 || log "ensrot: stats failed"
while read -r line; do log "ensrot: $line"; done < $A/stats.out
if grep -q "^primary: ens_lejepa .*: met" $A/stats.out; then
  SET=$(python - <<PY
import json
best = None
for r in ("0.3", "3"):
    o = json.load(open("$A/held_ens_lejepa_reg%s_d0.json" % r))
    for k, t in enumerate([o["start"]] + o["trace"]):
        key = (round(t["per"], 6), -float(r), k)
        if best is None or key < best[0]:
            best = (key, r, k)
print(best[1], best[2])
PY
)
  read R K <<< "$SET"
  log "ensrot: validation primary met; test setting (fixed rule): reg $R, rounds $K"
  for e in ens_lejepa ens_scratch; do
    B=$([ $e = ens_lejepa ] && echo "$LEJ" || echo "$SCR")
    o=logs/zs_test/test_${e}_ensrot
    [ -f $o.json ] || run python scripts/zero_shot/newday_ensrot.py --bases "$B" --reg $R --rounds $K --steps 200 --split test --final \
        --out $o.json > $o.out 2>&1 || log "ensrot: test $e failed"
  done
  python - <<PY 2>&1 | while read -r line; do log "ensrot: TEST $line"; done
import json, sys, numpy as np
sys.path[:0] = [".", "scripts"]
from scripts.zero_shot.newday_ens import paired
L = lambda f: json.load(open(f"logs/zs_test/{f}.json"))
ba, bs = L("test_card_anchored_swap_sup_layer"), L("test_card_swap_sup_layer")
el, es = L("test_ens_lejepa_ensrot"), L("test_ens_scratch_ensrot")
assert ba["days"] == el["days"] == es["days"]
d, n = el["days"], np.asarray(el["start"]["ref_lens"], float)
E = lambda o, k: np.asarray(o[k]["errors"], float)
p = paired(E(ba, "start"), E(el, "final"), n, d, 10000)
met = p["gain"] >= 2 and p["p_value"] < 0.01
print(f"LeJEPA ensemble system {el['final']['per']:.1f} (plain ensemble {el['start']['per']:.1f}) vs baseline {ba['start']['per']:.1f}: gain {p['gain']:+.2f}, p {p['p_value']:.4f} -> primary {'met' if met else 'not met'}")
q = paired(E(bs, "start"), E(es, "final"), n, d, 10000)
print(f"scratch ensemble system {es['final']['per']:.1f} (plain {es['start']['per']:.1f}) vs card_swap {bs['start']['per']:.1f}: gain {q['gain']:+.2f}, p {q['p_value']:.4f}")
at = paired(E(ba, "start") - E(el, "final"), E(bs, "start") - E(es, "final"), n, d, 10000)
print(f"attribution (LeJEPA gain - scratch gain, rule >= 2, p < 0.05, only if the primary is met): {at['gain']:+.2f}, p {at['p_value']:.4f}")
PY
else
  log "ensrot: validation primary not met; test not run (pre-registered)"
fi
log "ensrot done"
