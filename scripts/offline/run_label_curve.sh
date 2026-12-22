#!/usr/bin/env bash
# Label-efficiency curve: the run_seeds.sh commands with --train-frac F --frac-seed R, planned before any run.
# Three repeats per fraction, with the same sentences for every model within a repeat. The number of gradient
# steps matches the full-data runs (4000, patience 1000, validation every 10 steps).
# Each configuration is then scored once on test, together with the zero-label point (zero_label.py).
#   DRY=1 bash scripts/offline/run_label_curve.sh       only print the commands
#   FRACS="0.1 0.25" bash ...                           choose the fractions
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
DRY=${DRY:-0}
FRACS=${FRACS:-"0.1 0.25 0.5"}
REPEATS="42:0 1:1 2:2"
SBP="--cache-dir cache --splits-csv cache/splits.csv"
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64"
HELD=kunz:t15.2025.01.05,kunz:t16.2024.12.18
ND="--exclude-sessions $HELD"
SUP=checkpoints/jepa_i6v_P3_strat_ctconly_20261126_151946/last.pt
ANC=checkpoints/jepa_i6v_P3_strat_tr_anchor_20261202_172111/last.pt
TAGS="lc_scratch lc_sup lc_lejepa_ctc"
declare -A ARGS=(
  [lc_scratch]="--cell A $RCP $ND --tag lc_scratch"
  [lc_sup]="--cell C --pretrained $SUP --init-ctc-head --stage1-ctc-behaviours AS $RCP $ND --tag lc_sup"
  [lc_lejepa_ctc]="--cell C --pretrained $ANC --init-ctc-head --stage1-ctc-behaviours AS $RCP $ND --tag lc_lejepa_ctc"
)
declare -A NAME=([lc_scratch]=scratch [lc_sup]=supervised [lc_lejepa_ctc]=lejepa_ctc)
declare -A SCHED=(   # 62 / 155 / 308 sentences = 1 / 3 / 5 batches per epoch
  [0.1]="--epochs 4000 --patience 1000 --val-every 10"
  [0.25]="--epochs 1333 --patience 333 --val-every 3"
  [0.5]="--epochs 800 --patience 200 --val-every 2"
)
GPU="^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt|eval_kunz_protocol|lm_decode\.py dump|zero_label)"
wait_gpu() { [ "$DRY" = 1 ] && return; while pgrep -f "$GPU" >/dev/null; do sleep 60; done; }
exec 3>&1   # DRY output, past the redirections
run() { if [ "$DRY" = 1 ]; then echo "$*" >&3; else echo "$(date '+%F %T') $*" >> logs/wm/commands.log; "$@"; fi; }
done_dir() {   # tag, fraction, seed -> newest finished run
  ls -td checkpoints/ft_i6v_cell*_$1_kunzsplit_ms2_frac$2_heldout_do0.4_s$3_2*[0-9]/val_results.json 2>/dev/null \
    | head -1 | xargs -r dirname
}
mkdir -p logs/label_curve

if [ "$DRY" != 1 ]; then   # wait for the final pass and its jobs
  until grep -qE "^[0-9-]* [0-9:]* final pass done" logs/wm/commands.log; do sleep 300; done
  while pgrep -f "^bash scripts/([a-z_]+/)?run_(seeds|final).sh" >/dev/null || pgrep -f "$GPU" >/dev/null; do sleep 60; done
fi

one() {   # tag, fraction, seed, subset seed
  local tag=$1 F=$2 s=$3 fs=$4 base
  base=$(done_dir $tag $F $s)
  for attempt in 1 2; do
    [ -n "$base" ] && break
    wait_gpu; [ "$DRY" = 1 ] || wait_commit 26
    run python scripts/core/finetune_ctc.py --region i6v $SBP --protocol kunz --seed $s --train-frac $F --frac-seed $fs \
        ${SCHED[$F]} ${ARGS[$tag]} > logs/label_curve/ft_${tag}_f${F}_s${s}_try$attempt.out 2>&1
    base=$(done_dir $tag $F $s)
    [ "$DRY" = 1 ] && break
  done
  [ -n "$base" ] || [ "$DRY" = 1 ] || echo "$(date '+%F %T') label curve: $tag F=$F seed $s did not finish" >> logs/wm/commands.log
}

for F in $FRACS; do for r in $REPEATS; do for t in $TAGS; do one $t $F ${r%:*} ${r#*:}; done; done; done

# test, once per configuration, for fractions with every run finished
[ "$DRY" = 1 ] || wait_gpu
for F in $FRACS; do
  out=logs/label_curve/test_frac$F.json
  [ -e $out ] && continue
  RUNS=(); n=0
  for t in $TAGS; do
    ds=$(for r in $REPEATS; do done_dir $t $F ${r%:*}; done | paste -sd,)
    n=$((n + $(echo "$ds" | tr ',' '\n' | grep -c .)))
    RUNS+=(--run "${NAME[$t]}=$ds")
  done
  if [ "$DRY" != 1 ] && [ $n -ne 9 ]; then
    echo "$(date '+%F %T') label curve: F=$F has $n of 9 runs, not scored on test" >> logs/wm/commands.log; continue
  fi
  run python scripts/core/eval_kunz_protocol.py --split test --final "${RUNS[@]}" --reference scratch,supervised \
      --out $out > logs/label_curve/test_frac$F.out 2>&1
done
[ -e logs/label_curve/test_frac0.json ] || \
  run python scripts/core/zero_label.py --split test --final --tasks 50word --exclude-sessions "" --model-smooth 2 \
      --run supervised=$SUP --run lejepa_ctc=$ANC --out logs/label_curve/test_frac0.json \
      > logs/label_curve/test_frac0.out 2>&1
[ "$DRY" = 1 ] || echo "$(date '+%F %T') label curve done" >> logs/wm/commands.log
