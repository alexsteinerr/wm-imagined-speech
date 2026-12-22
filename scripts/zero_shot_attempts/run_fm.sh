#!/bin/bash
# Frame margin for LeJEPA (pre-registered): a short stage 1 from tr_anchor_cardho with --frame-margin 0.1, a
# manipulation check on known days, then the pred_orth alignment with and without the margin.
# Waits for run_fewrot.sh.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/fm; mkdir -p $A
S1=checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt
S1CMD=(python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1
       --ctc-behaviours AS --cache-dir cache --splits-csv cache/splits.csv --max-bins 600 --batch-size 256
       --dropout 0 --seed 42 --select probe_nll
       --ctc-exclude-sessions card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13,kunz:t15.2024.06.14,kunz:t16.2024.07.17
       --exclude-texts-file splits/card_t15_evaltexts.txt
       --init-from $S1 --frame-margin 0.1 --frame-margin-c 1 --frame-angles 0.1,1.0 --lr 1e-4 --warmup-steps 50)
s1_dir() { ls -td checkpoints/jepa_i6v_P3_strat_$1_fm0.1_2*[0-9] 2>/dev/null | head -1; }
rows() { tail -n +2 "$1/metrics.csv" 2>/dev/null | wc -l; }

until grep -qE "^[0-9-]* [0-9:]* fewrot done" logs/wm/commands.log; do sleep 60; done
while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "fm: start"

if [ ! -f $A/smoke.ok ]; then
  wait_commit 20
  run "${S1CMD[@]}" --epochs 1 --steps-per-epoch 5 --no-monitor --select val_loss --tag smoke_fm > $A/smoke.out 2>&1
  sd=$(s1_dir smoke_fm)
  if grep -q "Frame margin: fm_hinge" $A/smoke.out && [ -n "$sd" ] && [ -f "$sd/frame_margin.jsonl" ] && [ -f "$sd/last.pt" ]; then
    touch $A/smoke.ok
    log "fm: smoke ok ($(grep -o 'Frame margin: fm_hinge.*' $A/smoke.out | tail -1))"
  else
    log "fm: smoke test failed (see $A/smoke.out); nothing trained"
    exit 1
  fi
  [ -n "$sd" ] && mv "$sd" "${sd}_SMOKE"
fi

D=$(s1_dir tr_anchor_cardho)
for attempt in 1 2; do
  [ -n "$D" ] && [ "$(rows $D)" -ge 5 ] && break
  wait_commit 34
  if [ -n "$D" ] && [ -f "$D/last.pt" ]; then   # resume a crashed try
    run python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1 \
        --ctc-behaviours AS --cache-dir cache --splits-csv cache/splits.csv --max-bins 600 --batch-size 256 \
        --dropout 0 --seed 42 --select probe_nll --epochs 4 --steps-per-epoch 250 --tag tr_anchor_cardho \
        --ctc-exclude-sessions card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13,kunz:t15.2024.06.14,kunz:t16.2024.07.17 \
        --exclude-texts-file splits/card_t15_evaltexts.txt --frame-margin 0.1 --frame-margin-c 1 \
        --frame-angles 0.1,1.0 --lr 1e-4 --warmup-steps 50 --resume $D/last.pt >> $A/stage1.out 2>&1
  else
    run "${S1CMD[@]}" --epochs 4 --steps-per-epoch 250 --tag tr_anchor_cardho >> $A/stage1.out 2>&1
  fi
  D=$(s1_dir tr_anchor_cardho)
done
if [ -z "$D" ] || [ "$(rows $D)" -lt 5 ]; then
  log "fm: stage 1 incomplete ($D, $(rows $D) rows); stopping"
  exit 1
fi
log "fm: stage 1 done ($D)"
while read -r line; do log "fm: margin $line"; done < $D/frame_margin.jsonl

[ -f $A/gate.json ] || run python scripts/zero_shot_attempts/newday_wm.py --mode gate --s1 $D/last.pt --losses pred_orth --angles 0.3,1.0 \
    --out $A/gate.json > $A/gate.out 2>&1 || log "fm: gate failed"
grep -E "refit|loss at" $A/gate.out | while read -r line; do log "fm: gate $line"; done
REC=$(python -c "
import json
o = json.load(open('$A/gate.json'))
print(o['angles']['0.3']['refit']['pred_orth']['recovered_fraction']['card_anchored_swap'])" 2>/dev/null)
if python -c "import sys; sys.exit(0 if float('${REC:-nan}') >= 0.5 else 1)"; then
  log "fm: void rule met (card_anchored_swap recovered $REC at angle 0.3 >= 0.5); align runs"
  [ -f $A/align_fm.json ] || run python scripts/zero_shot_attempts/newday_wm.py --mode align --loss pred_orth --s1 $D/last.pt \
      --decoders "card_anchored_swap=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319,card_swap=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238,card_scratch=checkpoints/ft_i6v_cellA_card_scratch_cardsplit_ms2_heldout_do0.4_s42_20261210_105519,card_anchored=checkpoints/ft_i6v_cellC_card_anchored_cardsplit_ms2_heldout_do0.4_s42_20261210_190441" \
      --out $A/align_fm.json > $A/align_fm.out 2>&1 || log "fm: align (margin) failed"
  [ -f $A/align_orig.json ] || run python scripts/zero_shot_attempts/newday_wm.py --mode align --loss pred_orth --s1 $S1 \
      --decoders "card_anchored_swap=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319,card_swap=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238,card_scratch=checkpoints/ft_i6v_cellA_card_scratch_cardsplit_ms2_heldout_do0.4_s42_20261210_105519,card_anchored=checkpoints/ft_i6v_cellC_card_anchored_cardsplit_ms2_heldout_do0.4_s42_20261210_190441" \
      --out $A/align_orig.json > $A/align_orig.out 2>&1 || log "fm: align (original) failed"
  for f in align_fm align_orig; do
    grep -E "final vs start" $A/$f.out | while read -r line; do log "fm: $f $line"; done
  done
else
  log "fm: void rule NOT met (card_anchored_swap recovered ${REC:-?} at angle 0.3 < 0.5); align not run (pre-registered)"
fi
log "fm done"
