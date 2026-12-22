#!/usr/bin/env bash
# Label-scarce test on Card T15 (pre-registered, validation only): can cross-day views chain through unlabelled
# days? T15 keeps the labels of its first 12 training days; the other 24, and its two later Kunz
# attempted-speech days, are only seen unlabelled. The held-out days are the usual 9.
# The gate compares the stage-1 heads with and without cross-day views on the held-out days. The rest only runs
# if the views lower PER by >= 10 points with p < 0.01 against the wrong sentence.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
L=logs/scarce; mkdir -p $L
HELD=card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13
LAB=card:t15.2023.08.11,card:t15.2023.08.13,card:t15.2023.08.18,card:t15.2023.08.20,card:t15.2023.08.27,card:t15.2023.09.01,card:t15.2023.09.03,card:t15.2023.09.24,card:t15.2023.10.01,card:t15.2023.10.06,card:t15.2023.10.08,card:t15.2023.10.13
UNLAB=card:t15.2023.10.20,card:t15.2023.10.22,card:t15.2023.11.03,card:t15.2023.11.04,card:t15.2023.11.19,card:t15.2023.11.26,card:t15.2023.12.03,card:t15.2023.12.08,card:t15.2023.12.17,card:t15.2023.12.29,card:t15.2024.02.25,card:t15.2024.03.03,card:t15.2024.03.15,card:t15.2024.03.17,card:t15.2024.04.25,card:t15.2024.04.28,card:t15.2024.06.14,card:t15.2024.07.19,card:t15.2024.07.21,card:t15.2024.07.28,card:t15.2025.01.12,card:t15.2025.03.14,card:t15.2025.03.16,card:t15.2025.03.30
KUNZ_OFF=kunz:t15.2024.06.14,kunz:t16.2024.07.17          # as tr_anchor_cardho
KUNZ_T15_LATE=kunz:t15.2024.03.03,kunz:t15.2024.04.07    # T15 attempted speech after the cutoff
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
s1_ho() { ls -td checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho${1:-}_2*[0-9] 2>/dev/null | head -1; }
s1_ls() { ls -td checkpoints/jepa_i6v_P3_strat_tr_anchor_cardls${1:-}_2*[0-9] 2>/dev/null | head -1; }
stage1_done() { [ -n "$1" ] && [ "$(tail -n +2 "$1/metrics.csv" 2>/dev/null | wc -l)" -ge 21 ]; }   # epochs 0-20

# after run_xday.sh
until grep -q "^[0-9-]* [0-9:]* xday done" logs/wm/commands.log && ! pgrep -f "^bash scripts/zero_shot_attempts/run_xday.sh" >/dev/null; do
  sleep 120
done
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "scarce: start"

# the day lists must cover T15's Card days exactly once
python - "$HELD" "$LAB" "$UNLAB" <<'EOF' || { log "scarce: day lists do not partition T15's Card days"; exit 1; }
import sys, pandas as pd
h, l, u = (set(a.split(",")) for a in sys.argv[1:])
m = pd.read_csv("cache/splits.csv", usecols=["dataset", "participant", "session"])
t15 = set(m.loc[(m.dataset == "card") & (m.participant == "T15"), "session"])
ok = h | l | u == t15 and not (h & l or h & u or l & u) and max(l) < min(u)
print(len(h), len(l), len(u), len(t15), ok)
sys.exit(0 if ok else 1)
EOF

HO=$(s1_ho); XD=$(s1_ho _xday0.25)
if ! stage1_done "$HO" || ! stage1_done "$XD"; then
  log "scarce: gate needs both finished stage-1 runs ($HO | $XD)"; exit 1
fi

# imagined words with both encoders
[ -f $L/words_xday.json ] || run env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= python scripts/zero_shot/zs_words.py \
    --enc anchored_noT=$HO/last.pt --enc anchored_noT_xday=$XD/last.pt --out $L/words_xday.json > $L/words_xday.out 2>&1
log "scarce: imagined words done"

# gate
[ -f $L/gate_s1head.json ] || run python scripts/core/zero_label.py --protocol card --split val --only-sessions $HELD \
    --exclude-sessions "" --group session --device cuda --run cardho=$HO/last.pt --run cardho_xday=$XD/last.pt \
    --out $L/gate_s1head.json > $L/gate_s1head.out 2>&1
GATE=$(python - <<'EOF'
import json
try:
    r = json.load(open("logs/scarce/gate_s1head.json"))["runs"]
    a, x = r["cardho"]["per_mean_over_sessions"], r["cardho_xday"]["per_mean_over_sessions"]
    p = r["cardho_xday"]["p_value"]
    print(("met" if a - x >= 10 and p < 0.01 else "not met") + f" (no cross-day {a:.1f}, cross-day {x:.1f}, p {p:.4f})")
except Exception as e:
    print(f"error ({e})")
EOF
)
log "scarce: gate $GATE"
case "$GATE" in met*) ;; *) log "scarce done (stopped at the gate)"; exit 0 ;; esac

RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60 --patience 20"
S1C=(python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1
     --ctc-behaviours AS --tag tr_anchor_cardls --cache-dir cache --splits-csv cache/splits.csv --max-bins 600
     --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll
     --ctc-exclude-sessions $HELD,$UNLAB,$KUNZ_OFF,$KUNZ_T15_LATE
     --exclude-texts-file splits/card_t15_evaltexts.txt)

stage1() {   # run name suffix ("" or _xday0.25), extra args
  local sfx=$1; shift
  for attempt in 1 2; do
    local d=$(s1_ls $sfx)
    stage1_done "$d" && break
    wait_commit 34
    if [ -n "$d" ] && [ -f "$d/last.pt" ]; then
      run "${S1C[@]}" "$@" --resume "$d/last.pt" >> $L/s1_cardls$sfx.out 2>&1
    else
      run "${S1C[@]}" "$@" >> $L/s1_cardls$sfx.out 2>&1
    fi
  done
}

tests() {  # tag, run dir
  local tag=$1 d=$2
  [ -f $L/control_$tag.json ] || run python scripts/new_days/newday_control.py --run $tag=$d --out $L/control_$tag.json \
      > $L/control_$tag.out 2>&1
  [ -f $L/align_${tag}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
      --out $L/align_${tag}_sup_layer.json > $L/align_${tag}_sup_layer.out 2>&1
  log "scarce: $tag done"
}

anchored() {  # tag, stage-1 suffix, extra stage-1 args
  local tag=$1 sfx=$2; shift 2
  stage1 "$sfx" "$@"
  local s1=$(s1_ls $sfx)
  stage1_done "$s1" || { log "scarce: stage 1 tr_anchor_cardls$sfx did not finish: no $tag"; return; }
  [ -f $L/s1head_$tag.json ] || run python scripts/core/zero_label.py --protocol card --split val --only-sessions $HELD \
      --exclude-sessions "" --group session --device cuda --run $tag=$s1/last.pt --out $L/s1head_$tag.json \
      > $L/s1head_$tag.out 2>&1
  for attempt in 1 2; do
    [ -n "$(ft_dir $tag)" ] && break
    wait_commit 26
    run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
        --seed 42 --cell C --pretrained $s1/last.pt --init-ctc-head --stage1-ctc-behaviours AS $RCP \
        --exclude-sessions $HELD --unlabelled-sessions $UNLAB --session-input-lr-mult 0 --tag $tag \
        > $L/ft_${tag}_try$attempt.out 2>&1
  done
  local d=$(ft_dir $tag)
  [ -n "$d" ] && tests $tag $d || log "scarce: $tag did not finish"
}

# cross-day views
anchored card_ls_xday _xday0.25 --xday-swap 0.25

# scratch + layer swap, labelled days only
for attempt in 1 2; do
  [ -n "$(ft_dir card_ls_swap)" ] && break
  wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
      --seed 42 --cell A $RCP --exclude-sessions $HELD --unlabelled-sessions $UNLAB --layer-swap 0.25 \
      --tag card_ls_swap > $L/ft_card_ls_swap_try$attempt.out 2>&1
done
d=$(ft_dir card_ls_swap)
[ -n "$d" ] && tests card_ls_swap $d || log "scarce: card_ls_swap did not finish"

# the same without cross-day views
anchored card_ls ""

log "scarce done"
