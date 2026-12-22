#!/bin/bash
# Labelled drift between training days, and an alignment restricted to it (pre-registered).
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/drift; mkdir -p $A
S1=checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt
SCR=checkpoints/ft_i6v_cellA_card_scratch_cardsplit_ms2_heldout_do0.4_s42_20261210_105519
ANC=checkpoints/ft_i6v_cellC_card_anchored_cardsplit_ms2_heldout_do0.4_s42_20261210_190441
while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "drift: start"

for pair in "scratch $SCR" "anchored $ANC"; do
  set -- $pair
  [ -f $A/sup_$1.json ] || { wait_commit 20; run python scripts/zero_shot/newday_align.py --base $2 --method sup --param orth \
      --train-pairs --save-maps --steps 600 --eval-every 300 --n-perm 100 --out $A/sup_$1.json > $A/sup_$1.out 2>&1 \
      || log "drift: sup $1 failed"; }
  grep -E "final vs start" $A/sup_$1.out | while read -r line; do log "drift: $1 $line"; done
done
run python scripts/zero_shot_attempts/drift_stats.py $A/sup_scratch $A/sup_anchored --out $A > $A/stats.out 2>&1 || log "drift: stats failed"
grep -vE "^\s*$" $A/stats.out | while read -r line; do log "drift: $line"; done
read K M < $A/decision.txt 2>/dev/null || K=none
if [ "${K:-none}" = none ]; then
  log "drift: no drift family (pre-registered rule); restricted gate and alignment not run"
else
  S=$(python -c "m=float('$M'); print(f'{m:.1f},{2*m:.1f},{4*m:.1f}')")
  [ -f $A/gate_family.json ] || run python scripts/zero_shot_attempts/newday_wm.py --mode gate --s1 $S1 --losses recon_orth \
      --family $A/family.npz --family-k $K --family-sizes $S --out $A/gate_family.json > $A/gate_family.out 2>&1 \
      || log "drift: restricted gate failed"
  grep -E "refit|rotated \||unrotated" $A/gate_family.out | while read -r line; do log "drift: gate $line"; done
  VERDICT=$(python - <<PY 2>/dev/null
import json
o = json.load(open("$A/gate_family.json")); u = o["unrotated"]["card_anchored_swap"]["per"]
for a in sorted(o["angles"], key=float):
    v = o["angles"][a]; cost = v["rotated"]["card_anchored_swap"]["per"] - u
    if cost >= 1:
        rec = v["refit"]["recon_orth"]["recovered_fraction"]["card_anchored_swap"]
        print(("met" if rec >= 0.5 else "notmet") + f" size {a} cost {cost:.1f} recovered {rec:.2f}"); break
else:
    print("uninformative no size costs 1 point")
PY
)
  log "drift: restricted gate: ${VERDICT:-error}"
  if [ "${VERDICT%% *}" = met ]; then
    [ -f $A/align_family.json ] || run python scripts/zero_shot_attempts/newday_wm.py --mode align --s1 $S1 --loss recon_orth \
        --family $A/family.npz --family-k $K --out $A/align_family.json > $A/align_family.out 2>&1 \
        || log "drift: restricted alignment failed"
    grep -E "final vs start" $A/align_family.out | while read -r line; do log "drift: align $line"; done
  else
    log "drift: restricted gate not met (pre-registered); alignment not run"
  fi
fi
log "drift done"
