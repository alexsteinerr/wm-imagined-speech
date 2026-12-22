#!/bin/bash
# Rotation of a new day's channels from 5 labelled sentences (pre-registered). One amendment, made before any
# held-out run: 2-fold cross-validation over the held-out days instead of stand-in days.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/fewrot; mkdir -p $A
declare -A DEC=(
  [card_anchored_swap]=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319
  [card_swap]=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238 )
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "fewrot: start (cross-validation design)"
for dec in card_anchored_swap card_swap; do
  for reg in 0 0.03 0.3 3; do
    for dr in 0 1 2; do
      o=$A/held_${dec}_reg${reg}_d${dr}.json
      [ -f $o ] && continue
      wait_commit 10
      run python scripts/zero_shot/newday_align.py --base ${DEC[$dec]} --method sup --param orth --k 5 --draw $dr --steps 200 \
          --eval-every 10 --lr 1e-3 --reg $reg --n-perm 10 --out $o > ${o%.json}.out 2>&1 \
          || log "fewrot: $dec reg $reg draw $dr failed"
    done
  done
done
python scripts/zero_shot_attempts/fewrot_stats.py $A > $A/stats.out 2>&1 || log "fewrot: stats failed"
while read -r line; do log "fewrot: $line"; done < $A/stats.out
log "fewrot done"
