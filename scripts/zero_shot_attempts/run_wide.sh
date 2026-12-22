#!/bin/bash
# Wide layer swap (--swap-partner any) and a layer ensemble (pre-registered). Held-out labels are only used
# for scoring.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
W=logs/wide; mkdir -p $W
HELD=card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13
SWAP=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238
ASWAP=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
FT=(python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card --seed 42
    --dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60
    --patience 20 --exclude-sessions $HELD --layer-swap 0.25)
ANCH=(--cell C --pretrained checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt --init-ctc-head
      --stage1-ctc-behaviours AS)

ftrain() {   # tag, extra args...
  local tag=$1; shift
  for attempt in 1 2; do
    [ -n "$(ft_dir $tag)" ] && return 0
    wait_commit 26
    run "${FT[@]}" "$@" --tag $tag >> $W/train_$tag.out 2>&1
  done
  [ -n "$(ft_dir $tag)" ]
}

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

while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "wide: start"

# ensemble on the existing layer-swap models
[ -f $W/ens_existing.json ] || run python scripts/zero_shot/newday_ens.py --run card_swap=$SWAP --run card_anchored_swap=$ASWAP \
    --out $W/ens_existing.json > $W/ens_existing.out 2>&1 || log "wide: newday_ens on the existing models failed"
log "wide: B (ensemble, existing): $(grep -h 'K\* = .* vs prev' $W/ens_existing.out 2>/dev/null | tr -s ' ' | tr '\n' ';')"

# wide layer swap from scratch
if ftrain card_swapany --cell A --swap-partner any; then
  readouts card_swapany card_swap
else
  log "wide: card_swapany did not finish"
fi

# wide layer swap on the anchored encoder
if ftrain card_anchored_swapany "${ANCH[@]}" --swap-partner any; then
  readouts card_anchored_swapany card_anchored_swap
  if [ -f $W/ens_card_swapany.json ] && [ -f $W/ens_card_anchored_swapany.json ]; then
    [ -f $W/cmp_card_swapany_vs_card_anchored_swapany.json ] || run python scripts/zero_shot/newday_ens.py --compare \
        $W/ens_card_swapany.json:card_swapany:1 $W/ens_card_anchored_swapany.json:card_anchored_swapany:1 \
        --out $W/cmp_card_swapany_vs_card_anchored_swapany.json > $W/cmp_card_swapany_vs_card_anchored_swapany.out 2>&1
    log "wide: LeJEPA under wide swap: $(cat $W/cmp_card_swapany_vs_card_anchored_swapany.out 2>/dev/null)"
  fi
else
  log "wide: card_anchored_swapany did not finish"
fi

log "wide done"
