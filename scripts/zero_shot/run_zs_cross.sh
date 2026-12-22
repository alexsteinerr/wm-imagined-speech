#!/usr/bin/env bash
# Zero-shot decoding across days, validation only.
#  - imagined words, T15 04-07 -> 06-14 and T16 03-04 -> 07-17 (zs_words.py)
#  - attempted sentences on 9 held-out Card T15 days, from scratch and with an anchored LeJEPA stage 1 that never
#    saw those days' labels or the evaluation texts. The second part only runs if the scratch model reaches
#    <= 45% val PER on known days (fixed before the result).
# The new stage 1 also hides the attempted-speech labels of the two target word days, which the first anchored
# encoder had seen, and is then run through the word test again.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
mkdir -p logs/zs_cross
L=logs/zs_cross
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
LEJ=checkpoints/jepa_i6v_P3_strat_do0_20261126_051947/last.pt
ANC=checkpoints/jepa_i6v_P3_strat_tr_anchor_20261202_172111/last.pt
SUP=checkpoints/jepa_i6v_P3_strat_ctconly_20261126_151946/last.pt
HELD=$(paste -sd, splits/card_t15_heldout.txt)
ZSX=kunz:t15.2024.06.14,kunz:t16.2024.07.17   # target days of the word test
EP=${EP:-60}; PAT=${PAT:-20}
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs $EP --patience $PAT"

while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "zs-cross: start"

# imagined words
if [ ! -f $L/words.json ]; then
  run env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= python scripts/zero_shot/zs_words.py --enc raw --enc random \
      --enc lejepa=$LEJ --enc anchored=$ANC --enc supervised=$SUP --out $L/words.json > $L/words.out 2>&1
fi

tests() {   # name, stage-2 run dir
  local n=$1 d=$2
  [ -f $L/control_$n.json ] || run python scripts/new_days/newday_control.py --run $n=$d --out $L/control_$n.json > $L/control_$n.out 2>&1
  for m in coral mmd; do
    [ -f $L/align_${n}_$m.json ] || run python scripts/zero_shot/newday_align.py --base $d --method $m --out $L/align_${n}_$m.json \
        > $L/align_${n}_$m.out 2>&1
  done
  [ -f $L/align_${n}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
      --out $L/align_${n}_sup_layer.json > $L/align_${n}_sup_layer.out 2>&1
}

# Card from scratch
TAG=card_scratch
for attempt in 1 2; do
  [ -n "$(ft_dir $TAG)" ] && break
  wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
      --seed 42 --cell A $RCP --exclude-sessions $HELD --tag $TAG > $L/ft_${TAG}_try$attempt.out 2>&1
done
d=$(ft_dir $TAG)
[ -n "$d" ] || { log "zs-cross: $TAG did not finish"; log "zs-cross done"; exit 0; }
tests $TAG $d

# gate on the scratch model's known-day val PER
per=$(python -c "import json,sys; r=json.load(open('$d/val_results.json')); print(r.get('per', r.get('best', {}).get('per', 999)))" 2>/dev/null)
log "zs-cross: $TAG known-day val PER $per (gate <= 45)"
GATE=1
if ! python -c "import sys; sys.exit(0 if float('$per') <= 45 else 1)" 2>/dev/null; then
  log "zs-cross: gate not met, Card stage 2 of the anchored run skipped (its stage 1 still runs for the word test)"
  GATE=0
fi

# anchored LeJEPA stage 1 without the held-out labels and evaluation texts, then stage 2
S1=$(ls -td checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_2*[0-9] 2>/dev/null | head -1)
rows() { [ -n "$S1" ] && tail -n +2 "$S1/metrics.csv" 2>/dev/null | wc -l || echo 0; }
for attempt in 1 2; do
  [ "$(rows)" -ge 21 ] && break
  wait_commit 34
  C=(python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1
     --ctc-behaviours AS --tag tr_anchor_cardho --cache-dir cache --splits-csv cache/splits.csv --max-bins 600
     --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll
     --ctc-exclude-sessions "$HELD,$ZSX" --exclude-texts-file splits/card_t15_evaltexts.txt)
  [ -n "$S1" ] && [ -f "$S1/last.pt" ] && C+=(--resume "$S1/last.pt")
  log "${C[*]}"
  "${C[@]}" >> $L/s1_tr_anchor_cardho.out 2>&1
  S1=$(ls -td checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_2*[0-9] 2>/dev/null | head -1)
done
[ "$(rows)" -ge 21 ] || { log "zs-cross: tr_anchor_cardho stage 1 incomplete ($(rows) rows)"; log "zs-cross done"; exit 0; }

# imagined words with the new encoder
[ -f $L/words_cardho.json ] || run env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= python scripts/zero_shot/zs_words.py \
    --enc anchored_noT=$S1/last.pt --out $L/words_cardho.json > $L/words_cardho.out 2>&1
[ "$GATE" = 1 ] || { log "zs-cross done"; exit 0; }

TAG=card_anchored
for attempt in 1 2; do
  [ -n "$(ft_dir $TAG)" ] && break
  wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
      --seed 42 --cell C --pretrained $S1/last.pt --init-ctc-head --stage1-ctc-behaviours AS $RCP \
      --exclude-sessions $HELD --tag $TAG > $L/ft_${TAG}_try$attempt.out 2>&1
done
d=$(ft_dir $TAG)
[ -n "$d" ] && tests $TAG $d || log "zs-cross: $TAG did not finish"
log "zs-cross done"
