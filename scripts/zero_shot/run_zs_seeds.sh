#!/usr/bin/env bash
# Fine-tuning seeds 1-4 of card_swap and card_anchored_swap (pre-registered): the seed-42 commands with another
# --seed. Scores the previous day's layer on val, and on test what was registered for seed 42.
# Starts after the final pass and then runs run_label_curve.sh.
#   DRY=1 bash scripts/zero_shot/run_zs_seeds.sh       only print the commands
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
DRY=${DRY:-0}
SEEDS="1 2 3 4"
A=logs/zs_seeds; mkdir -p $A
HELD=$(paste -sd, splits/card_t15_heldout.txt)
S1=checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60 --patience 20"
declare -A ARGS=(
  [card_swap]="--cell A $RCP"
  [card_anchored_swap]="--cell C --pretrained $S1 --init-ctc-head --stage1-ctc-behaviours AS $RCP"
)
log() { [ "$DRY" = 1 ] || echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
exec 3>&1   # DRY output, past the redirections
run() { if [ "$DRY" = 1 ]; then echo "$*" >&3; else log "$*"; "$@"; fi; }
idle() { [ "$DRY" = 1 ] && return; while pgrep -f "^python (scripts|paper)/" >/dev/null; do sleep 60; done; wait_commit "$1"; }
done_dir() {   # tag, seed -> newest finished run
  ls -td checkpoints/ft_i6v_cell?_$1_cardsplit_ms2_heldout_swap0.25_do0.4_s$2_2*[0-9]/val_results.json 2>/dev/null \
    | head -1 | xargs -r dirname
}
score() {   # run dir, output stem, newday_align.py args
  local d=$1 o=$2; shift 2
  [ -f $o.json ] && return
  idle 10
  if [ "$DRY" = 1 ]; then run python scripts/zero_shot/newday_align.py --base "$d" "$@" --out $o.json
  else run python scripts/zero_shot/newday_align.py --base "$d" "$@" --out $o.json > $o.out 2>&1; fi
}

if [ "$DRY" != 1 ]; then
  until grep -qE "^[0-9-]* [0-9:]* final pass done" logs/wm/commands.log; do sleep 300; done
  while pgrep -f "^bash scripts/([a-z_]+/)?run_(preprint_chain|seeds|final).sh" >/dev/null; do sleep 60; done
fi
log "zs-seeds: start"
for t in card_swap card_anchored_swap; do   # seed 42 on val with the same call
  score "$(done_dir $t 42)" $A/val_${t}_s42_zero --method zero
done
for s in $SEEDS; do
  for t in card_swap card_anchored_swap; do
    d=$(done_dir $t $s)
    for attempt in 1 2; do
      [ -n "$d" ] && break
      idle 26
      run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
          --seed $s ${ARGS[$t]} --exclude-sessions $HELD --layer-swap 0.25 --tag $t > $A/ft_${t}_s${s}_try$attempt.out 2>&1
      d=$(done_dir $t $s)
      [ "$DRY" = 1 ] && { d="<${t}_s$s>"; rm -f $A/ft_${t}_s${s}_try$attempt.out; }
    done
    [ -n "$d" ] || { log "zs-seeds: $t seed $s did not finish"; continue; }
    score "$d" $A/val_${t}_s${s}_zero --method zero
    score "$d" $A/test_${t}_s${s}_sup_layer --method sup --param layer --split test --final
    score "$d" $A/test_${t}_s${s}_coral --method coral --split test --final
  done
done
[ "$DRY" = 1 ] && exit 0
python scripts/zero_shot/zs_seeds.py > $A/summary.txt 2>&1
log "zs-seeds done"
export FRACS="0.1 0.25"
exec bash scripts/offline/run_label_curve.sh >> logs/label_curve/queue.out 2>&1
