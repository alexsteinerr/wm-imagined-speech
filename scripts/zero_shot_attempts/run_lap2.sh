#!/bin/bash
# Laplace SIGReg target (pre-registered, two amendments): tr_anchor_cardho's stage 1 with --sigreg-target
# laplace, then the stage-1 readout (newday_s1.py). Stage 2 with frozen input layers only follows if the target
# was learned, i.e. its SIGReg at least doubles after a 0.3 rotation.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
L=logs/lap; mkdir -p $L
HELD=card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13
s1_ho() { ls -td checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho${1:-}_2*[0-9] 2>/dev/null | head -1; }
stage1_done() { [ -n "$1" ] && [ "$(tail -n +2 "$1/metrics.csv" 2>/dev/null | wc -l)" -ge 21 ]; }   # epochs 0-20
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }

while pgrep -f "^bash scripts/([a-z_]+/)?run_lap.sh" >/dev/null; do sleep 120; done
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "lap2: start"

s1test() {  # name, stage-1 dir
  [ -f $L/s1_$1.json ] || run python scripts/zero_shot_attempts/newday_s1.py --ckpt $2/last.pt --name $1 --out $L/s1_$1.json \
      > $L/s1_$1.out 2>&1 || log "lap2: newday_s1 on $1 failed (see $L/s1_$1.out)"
}

S1C=(python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1
     --ctc-behaviours AS --tag tr_anchor_cardho --cache-dir cache --splits-csv cache/splits.csv --max-bins 600
     --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll
     --ctc-exclude-sessions $HELD,kunz:t15.2024.06.14,kunz:t16.2024.07.17
     --exclude-texts-file splits/card_t15_evaltexts.txt --sigreg-target laplace)
for attempt in 1 2; do
  d=$(s1_ho _lap)
  stage1_done "$d" && break
  wait_commit 34
  if [ -n "$d" ] && [ -f "$d/last.pt" ]; then
    run "${S1C[@]}" --resume "$d/last.pt" >> $L/s1_lap_train.out 2>&1
  else
    run "${S1C[@]}" >> $L/s1_lap_train.out 2>&1
  fi
done
HO=$(s1_ho)
LP=$(s1_ho _lap)
if ! stage1_done "$LP"; then
  log "lap2: stage 1 did not finish (needs 21 epoch rows)"; log "lap2 done"; exit 1
fi
log "lap2: stage 1 done ($LP)"
s1test lap $LP
[ -f $L/s1_gauss.json ] || { stage1_done "$HO" && s1test gauss $HO; }

# was the Laplace target learned?
VOID=$(python - <<'EOF'
import json
try:
    p = json.load(open("logs/lap/s1_lap.json"))["symmetry_probe"]["own_target"]
    r = p["rotated_0.3"] / p["as_is"]
    print(("met" if r >= 2 else "not met") + f" (own-target SIGReg x{r:.2f} after a 0.3 rotation)")
except Exception as e:
    print(f"error ({e})")
EOF
)
log "lap2: void rule $VOID"
case "$VOID" in met*) ;; *) log "lap2: stage-2 readout skipped"; log "lap2 done"; exit 0 ;; esac

RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60 --patience 20"
ft() {  # tag, stage-1 run dir, newday_s1 name
  local tag=$1 s1=$2 nm=$3
  for attempt in 1 2; do
    [ -n "$(ft_dir $tag)" ] && break
    wait_commit 26
    run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
        --seed 42 --cell C --pretrained $s1/last.pt --init-ctc-head --stage1-ctc-behaviours AS $RCP \
        --exclude-sessions $HELD --session-input-lr-mult 0 --tag $tag > $L/ft_${tag}_try$attempt.out 2>&1
  done
  local d=$(ft_dir $tag)
  [ -n "$d" ] || { log "lap2: $tag did not finish"; return; }
  local lay=$L/s1_${nm}_adapt_layers.pt
  [ -f $lay ] || { log "lap2: $lay missing"; }
  [ -f $L/control_$tag.json ] || run python scripts/new_days/newday_control.py --run $tag=$d \
      $( [ -f $lay ] && echo --layers $tag=$lay ) --out $L/control_$tag.json > $L/control_$tag.out 2>&1
  [ -f $L/align_${tag}_coral.json ] || run python scripts/zero_shot/newday_align.py --base $d --method coral \
      --out $L/align_${tag}_coral.json > $L/align_${tag}_coral.out 2>&1
  [ -f $L/align_${tag}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
      --out $L/align_${tag}_sup_layer.json > $L/align_${tag}_sup_layer.out 2>&1
  log "lap2: $tag done"
}
ft card_lap_frozen $LP lap
ft card_anchored_frozen $HO gauss
log "lap2 done"
