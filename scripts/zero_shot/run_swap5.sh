#!/bin/bash
# Stronger layer swap (0.5) with ALIGN, then the pseudo-label rotation (pre-registered).
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/swap5; mkdir -p $A
HELD=card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13
FT=(python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card --seed 42
    --dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60 --patience 20
    --exclude-sessions $HELD --layer-swap 0.5)
ANC=(--cell C --pretrained checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt --init-ctc-head
     --stage1-ctc-behaviours AS --adv-weight 0.6 --adv-norm --tag card_anchored_swap5_align2)
SCR=(--adv-weight 0.6 --adv-norm --tag card_swap5_align2)
done_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "swap5: start"
[ -f $A/oracle_rot.json ] || run python scripts/zero_shot/newday_align.py \
    --base checkpoints/ft_i6v_cellC_card_anchored_swap_align2_cardsplit_ms2_heldout_swap0.25_do0.4_adv0.6n_s42_20261213_024905 \
    --method sup --param orth --out $A/oracle_rot.json > $A/oracle_rot.out 2>&1 || log "swap5: oracle failed"
grep -E "^start|final vs start" $A/oracle_rot.out | while read -r line; do log "swap5: oracle (labelled rotation, bound) $line"; done
for m in anchored scratch; do
  tag=$([ $m = anchored ] && echo card_anchored_swap5_align2 || echo card_swap5_align2)
  for attempt in 1 2; do
    [ -n "$(done_dir $tag)" ] && break
    wait_commit 20
    if [ $m = anchored ]; then run "${FT[@]}" "${ANC[@]}" > $A/train_$tag.out 2>&1; else run "${FT[@]}" "${SCR[@]}" > $A/train_$tag.out 2>&1; fi
  done
  D=$(done_dir $tag)
  [ -z "$D" ] && { log "swap5: $tag fine-tune incomplete; stopping"; exit 1; }
  log "swap5: $tag done ($D; $(python -c "import json; print(json.load(open('$D/val_results.json')).get('per', 'n/a'))" 2>/dev/null))"
  for r in 0 0.3 3; do
    o=$A/held_${tag}_reg${r}_d0
    [ -f $o.json ] || { wait_commit 20; run python scripts/zero_shot/newday_align.py --base $D --method pseudo --lm --param orth \
        --reg $r --rounds 3 --steps 200 --out $o.json > $o.out 2>&1 || log "swap5: $tag reg $r failed"; }
    grep -E "^start|^round [0-9] \||final vs start" $o.out | while read -r line; do log "swap5: $tag reg $r $line"; done
  done
done
run python scripts/zero_shot/pseudorot_stats.py $A card_anchored_swap5_align2 card_swap5_align2 \
    logs/pseudorot/held_card_anchored_swap_reg0_d0.json > $A/stats.out 2>&1 || log "swap5: stats failed"
while read -r line; do log "swap5: $line"; done < $A/stats.out
log "swap5 done"
