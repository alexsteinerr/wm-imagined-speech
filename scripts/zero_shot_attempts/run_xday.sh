#!/usr/bin/env bash
# Cross-day views for LeJEPA (pre-registered, validation only): a principal-axes probe on the four Card models,
# stage 1 with --xday-swap 0.25, and fine-tunes with and without layer swap.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
L=logs/xday; mkdir -p $L
HELD=card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
s1_dir() { ls -td checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_xday0.25_2*[0-9] 2>/dev/null | head -1; }
stage1_done() { [ -n "$1" ] && [ "$(tail -n +2 "$1/metrics.csv" 2>/dev/null | wc -l)" -ge 21 ]; }   # epochs 0-20

while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "xday: start"

# principal-axes probe
for t in card_scratch card_anchored card_swap card_anchored_swap; do
  d=$(ft_dir $t)
  [ -n "$d" ] || { log "xday: $t has no run dir"; continue; }
  [ -f $L/align_${t}_pca.json ] || run python scripts/zero_shot/newday_align.py --base "$d" --method pca \
      --out $L/align_${t}_pca.json > $L/align_${t}_pca.out 2>&1
done
log "xday: pca probe done"

# stage 1 with cross-day views
S1C=(python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1
     --ctc-behaviours AS --tag tr_anchor_cardho --cache-dir cache --splits-csv cache/splits.csv --max-bins 600
     --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll
     --ctc-exclude-sessions $HELD,kunz:t15.2024.06.14,kunz:t16.2024.07.17
     --exclude-texts-file splits/card_t15_evaltexts.txt --xday-swap 0.25)
for attempt in 1 2; do
  d=$(s1_dir)
  stage1_done "$d" && break
  wait_commit 34
  if [ -n "$d" ] && [ -f "$d/last.pt" ]; then
    run "${S1C[@]}" --resume "$d/last.pt" >> $L/s1_xday.out 2>&1
  else
    run "${S1C[@]}" >> $L/s1_xday.out 2>&1
  fi
done
S1=$(s1_dir)
if stage1_done "$S1"; then
  log "xday: stage 1 done ($S1)"
  # fine-tunes as card_anchored / card_anchored_swap, and their new-day tests
  RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60 --patience 20"
  ft() {  # tag, extra fine-tune args
    local tag=$1; shift
    for attempt in 1 2; do
      [ -n "$(ft_dir $tag)" ] && break
      wait_commit 26
      run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
          --seed 42 --cell C --pretrained $S1/last.pt --init-ctc-head --stage1-ctc-behaviours AS $RCP \
          --exclude-sessions $HELD "$@" --tag $tag > $L/ft_${tag}_try$attempt.out 2>&1
    done
    local d=$(ft_dir $tag)
    [ -n "$d" ] || { log "xday: $tag did not finish"; return; }
    [ -f $L/control_$tag.json ] || run python scripts/new_days/newday_control.py --run $tag=$d --out $L/control_$tag.json \
        > $L/control_$tag.out 2>&1
    [ -f $L/align_${tag}_coral.json ] || run python scripts/zero_shot/newday_align.py --base $d --method coral \
        --out $L/align_${tag}_coral.json > $L/align_${tag}_coral.out 2>&1
    [ -f $L/align_${tag}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
        --out $L/align_${tag}_sup_layer.json > $L/align_${tag}_sup_layer.out 2>&1
    log "xday: $tag done"
  }
  ft card_xday
  ft card_xday_swap --layer-swap 0.25
else
  log "xday: stage 1 did not finish (needs 21 epoch rows): no fine-tunes"
fi
log "xday done"
