#!/bin/bash
# Temporal tie on five Card decoders (pre-registered). First finishes the card_swapany readouts of run_wide.sh,
# which was stopped during that run, and restarts run_wide.sh at the end.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
W=logs/wide; T=logs/tie; mkdir -p $W $T
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }

readouts() {   # tag, matched run in ens_existing.json
  local tag=$1 ref=$2 d
  d=$(ft_dir $tag)
  log "wide: $tag done ($d)"
  [ -f $W/control_$tag.json ] || run python scripts/new_days/newday_control.py --run $tag=$d --out $W/control_$tag.json \
      > $W/control_$tag.out 2>&1 || log "wide: newday_control on $tag failed"
  [ -f $W/ens_$tag.json ] || run python scripts/zero_shot/newday_ens.py --run $tag=$d --out $W/ens_$tag.json \
      > $W/ens_$tag.out 2>&1 || log "wide: newday_ens on $tag failed"
  [ -f $W/cmp_${ref}_vs_$tag.json ] || run python scripts/zero_shot/newday_ens.py --compare $W/ens_existing.json:$ref:1 \
      $W/ens_$tag.json:$tag:1 --out $W/cmp_${ref}_vs_$tag.json > $W/cmp_${ref}_vs_$tag.out 2>&1 \
      || log "wide: paired test $ref vs $tag failed"
  log "wide: $tag prev / ensemble: $(grep -h 'K\* = .* vs prev' $W/ens_$tag.out 2>/dev/null | tr -s ' ') | paired vs $ref: $(cat $W/cmp_${ref}_vs_$tag.out 2>/dev/null)"
  [ -f $W/align_${tag}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
      --out $W/align_${tag}_sup_layer.json > $W/align_${tag}_sup_layer.out 2>&1 || log "wide: oracle on $tag failed"
}

tie() {  # name, stage-2 run directory
  [ -f $T/tie_$1.json ] || run python scripts/zero_shot/newday_align.py --base $2 --method tie --param chan --batch 16 \
      --steps 600 --lr 1e-3 --reg 0 --tie-lags 0,1,2,4,8 --seed 0 --out $T/tie_$1.json > $T/tie_$1.out 2>&1 \
      || log "tie: $1 failed"
  log "tie: $1: $(grep -h '^final vs start' $T/tie_$1.out 2>/dev/null)"
}

while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "tie: start"

# card_swapany readouts
if [ -n "$(ft_dir card_swapany)" ]; then readouts card_swapany card_swap; else log "wide: card_swapany did not finish"; fi

# the tie
tie card_swap checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238
tie card_anchored_swap checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319
tie card_scratch checkpoints/ft_i6v_cellA_card_scratch_cardsplit_ms2_heldout_do0.4_s42_20261210_105519
tie card_anchored checkpoints/ft_i6v_cellC_card_anchored_cardsplit_ms2_heldout_do0.4_s42_20261210_190441
[ -n "$(ft_dir card_swapany)" ] && tie card_swapany $(ft_dir card_swapany)
log "tie done"

# the rest of run_wide.sh, then the preprint chain
bash scripts/zero_shot_attempts/run_wide.sh
