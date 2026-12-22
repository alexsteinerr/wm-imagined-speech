#!/bin/bash
# ALIGN combined with the pseudo-label rotation (pre-registered): run_pseudorot.sh with the ALIGN decoders.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/combo; mkdir -p $A
declare -A BASE=(
  [card_anchored_swap_align2]=checkpoints/ft_i6v_cellC_card_anchored_swap_align2_cardsplit_ms2_heldout_swap0.25_do0.4_adv0.6n_s42_20261213_024905
  [card_swap_align2]=checkpoints/ft_i6v_cellA_card_swap_align2_cardsplit_ms2_heldout_swap0.25_do0.4_adv0.6n_s42_20261213_060357)
until grep -qE "^[0-9-]* [0-9:]* pseudorot done" logs/wm/commands.log; do sleep 60; done
while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "combo: start"
for dec in card_anchored_swap_align2 card_swap_align2; do
  for r in 0 0.3 3; do
    o=$A/held_${dec}_reg${r}_d0
    [ -f $o.json ] || { wait_commit 20; run python scripts/zero_shot/newday_align.py --base ${BASE[$dec]} --method pseudo --lm \
        --param orth --reg $r --rounds 3 --steps 200 --out $o.json > $o.out 2>&1 || log "combo: $dec reg $r failed"; }
    grep -E "^start|^round [0-9] \||final vs start" $o.out | while read -r line; do log "combo: $dec reg $r $line"; done
  done
done
run python scripts/zero_shot/pseudorot_stats.py $A card_anchored_swap_align2 card_swap_align2 \
    logs/pseudorot/held_card_anchored_swap_reg0_d0.json > $A/stats.out 2>&1 || log "combo: stats failed"
while read -r line; do log "combo: $line"; done < $A/stats.out
log "combo done"
