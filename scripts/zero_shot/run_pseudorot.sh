#!/bin/bash
# LM-corrected pseudo-label rotation with a pull towards the identity (pre-registered).
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/pseudorot; mkdir -p $A
declare -A BASE=(
  [card_anchored_swap]=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319
  [card_swap]=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238)
while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "pseudorot: start"
if [ ! -f $A/smoke.ok ]; then
  run python scripts/zero_shot/newday_align.py --base ${BASE[card_anchored_swap]} --method pseudo --lm --param orth --reg 3 \
      --rounds 1 --steps 5 --n-perm 50 --out $A/smoke.json > $A/smoke.out 2>&1
  if [ -f $A/smoke.json ] && grep -q "round 1 |" $A/smoke.out; then
    touch $A/smoke.ok; log "pseudorot: smoke ok ($(grep -m1 'round 1 |' $A/smoke.out | cut -c1-120))"
  else
    log "pseudorot: smoke test failed (see $A/smoke.out)"; exit 1
  fi
fi
for dec in card_anchored_swap card_swap; do
  for r in 0 0.3 3; do
    o=$A/held_${dec}_reg${r}_d0
    [ -f $o.json ] || { wait_commit 20; run python scripts/zero_shot/newday_align.py --base ${BASE[$dec]} --method pseudo --lm \
        --param orth --reg $r --rounds 3 --steps 200 --out $o.json > $o.out 2>&1 || log "pseudorot: $dec reg $r failed"; }
    grep -E "^round [0-9] \||final vs start" $o.out | while read -r line; do log "pseudorot: $dec reg $r $line"; done
  done
done
run python scripts/zero_shot/pseudorot_stats.py $A > $A/stats.out 2>&1 || log "pseudorot: stats failed"
while read -r line; do log "pseudorot: $line"; done < $A/stats.out
log "pseudorot done"
