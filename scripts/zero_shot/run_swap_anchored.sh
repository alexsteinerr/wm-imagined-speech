#!/usr/bin/env bash
# Layer swap on the anchored LeJEPA model: card_anchored's command + --layer-swap 0.25, then the same new-day
# tests as card_swap. No self-training, which made layer swap worse (34.8 -> 40.2 / 40.7). Validation only.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
mkdir -p logs/zs_sent
L=logs/zs_sent
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
HELD=$(paste -sd, splits/card_t15_heldout.txt)
S1=checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60 --patience 20"

while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "swap-anchored: start"
[ -f $S1/last.pt ] || { log "swap-anchored: no $S1/last.pt"; log "swap-anchored done"; exit 0; }

TAG=card_anchored_swap
for attempt in 1 2; do
  [ -n "$(ft_dir $TAG)" ] && break
  wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
      --seed 42 --cell C --pretrained $S1/last.pt --init-ctc-head --stage1-ctc-behaviours AS $RCP \
      --exclude-sessions $HELD --layer-swap 0.25 --tag $TAG > $L/ft_${TAG}_try$attempt.out 2>&1
done
d=$(ft_dir $TAG)
if [ -n "$d" ]; then
  [ -f $L/control_$TAG.json ] || run python scripts/new_days/newday_control.py --run $TAG=$d --out $L/control_$TAG.json \
      > $L/control_$TAG.out 2>&1
  [ -f $L/align_${TAG}_coral.json ] || run python scripts/zero_shot/newday_align.py --base $d --method coral \
      --out $L/align_${TAG}_coral.json > $L/align_${TAG}_coral.out 2>&1
  [ -f $L/align_${TAG}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
      --out $L/align_${TAG}_sup_layer.json > $L/align_${TAG}_sup_layer.out 2>&1
else
  log "swap-anchored: $TAG did not finish"
fi
log "swap-anchored done"
