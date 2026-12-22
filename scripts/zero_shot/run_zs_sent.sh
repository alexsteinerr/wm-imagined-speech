#!/usr/bin/env bash
# Zero-shot attempted sentences on the 9 held-out Card T15 days, validation only. Two label-free changes to
# card_scratch / card_anchored: self-training on confident greedy outputs, and layer-swap training (0.25).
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
EP=${EP:-60}; PAT=${PAT:-20}
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs $EP --patience $PAT"

until grep -q "^[0-9-]* [0-9:]* zs-cross done" logs/wm/commands.log && ! pgrep -f "^bash scripts/zero_shot/run_zs_cross.sh" >/dev/null; do
  sleep 120
done
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "zs-sent: start"

pseudo() {   # name, stage-2 run dir
  [ -f $L/align_$1_pseudo.json ] || run python scripts/zero_shot/newday_align.py --base $2 --method pseudo --param layer \
      --out $L/align_$1_pseudo.json > $L/align_$1_pseudo.out 2>&1
}

# pseudo-labels on the two existing models
for n in card_scratch card_anchored; do
  d=$(ft_dir $n)
  [ -n "$d" ] && pseudo $n $d || log "zs-sent: no $n run, pseudo skipped"
done

# layer-swap training from scratch, then its tests
TAG=card_swap
for attempt in 1 2; do
  [ -n "$(ft_dir $TAG)" ] && break
  wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
      --seed 42 --cell A $RCP --exclude-sessions $HELD --layer-swap 0.25 --tag $TAG > $L/ft_${TAG}_try$attempt.out 2>&1
done
d=$(ft_dir $TAG)
if [ -n "$d" ]; then
  [ -f $L/control_$TAG.json ] || run python scripts/new_days/newday_control.py --run $TAG=$d --out $L/control_$TAG.json \
      > $L/control_$TAG.out 2>&1
  [ -f $L/align_${TAG}_coral.json ] || run python scripts/zero_shot/newday_align.py --base $d --method coral \
      --out $L/align_${TAG}_coral.json > $L/align_${TAG}_coral.out 2>&1
  pseudo $TAG $d
  [ -f $L/align_${TAG}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
      --out $L/align_${TAG}_sup_layer.json > $L/align_${TAG}_sup_layer.out 2>&1
else
  log "zs-sent: $TAG did not finish"
fi
log "zs-sent done"
