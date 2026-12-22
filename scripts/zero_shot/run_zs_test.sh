#!/bin/bash
# The Card zero-shot test pass (pre-registered, one amendment). Every output is written once.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/zs_test; mkdir -p $A
card_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "zs-test: start"
# as registered
for t in card_scratch card_anchored card_swap card_anchored_swap; do
  d=$(card_dir $t)
  [ -n "$d" ] || { log "zs-test: $t has no run dir"; continue; }
  o=$A/test_$t
  [ -f ${o}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base "$d" --method sup --param layer \
      --split test --final --out ${o}_sup_layer.json > ${o}_sup_layer.out 2>&1
  [ -f ${o}_coral.json ] || run python scripts/zero_shot/newday_align.py --base "$d" --method coral \
      --split test --final --out ${o}_coral.json > ${o}_coral.out 2>&1
  grep -E "^start|final vs start" ${o}_sup_layer.out ${o}_coral.out | while read -r line; do log "zs-test: $t $line"; done
done
# the frozen systems (the amendment)
declare -A FROZEN=(
  [card_anchored_swap5_align2]=checkpoints/ft_i6v_cellC_card_anchored_swap5_align2_cardsplit_ms2_heldout_swap0.5_do0.4_adv0.6n_s42_20261214_034245
  [card_swap5_align2]=checkpoints/ft_i6v_cellA_card_swap5_align2_cardsplit_ms2_heldout_swap0.5_do0.4_adv0.6n_s42_20261214_073627)
for t in card_anchored_swap5_align2 card_swap5_align2; do
  d=${FROZEN[$t]}; [ -f "$d/val_results.json" ] || d=
  [ -n "$d" ] || { log "zs-test: $t has no run dir"; continue; }
  o=$A/test_${t}_pseudorot
  [ -f $o.json ] || run python scripts/zero_shot/newday_align.py --base "$d" --method pseudo --lm --param orth --reg 0.3 \
      --rounds 3 --steps 200 --split test --final --out $o.json > $o.out 2>&1
  grep -E "^start|^round [0-9] \||final vs start" $o.out | while read -r line; do log "zs-test: $t pseudorot $line"; done
done
log "zs-test done"
