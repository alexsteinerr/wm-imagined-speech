#!/usr/bin/env bash
# Fine-tuning seeds 1-4 of the final models; everything but --seed matches the seed-42 runs.
# Every run also gets its new-day scores and a val dump for the LM. The LM weights are then chosen on val over
# all five seeds. Nothing is scored on test. LEJEPA=0 skips plain LeJEPA.
#   DRY=1 bash scripts/offline/run_seeds.sh       only print the commands
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
DRY=${DRY:-0}; LEJEPA=${LEJEPA:-1}
SEEDS="1 2 3 4"
SBP="--cache-dir cache --splits-csv cache/splits.csv"
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 400 --patience 100"
GRU="--cell A --arch gru --lr 0.02 --adam-eps 0.1 --weight-decay 1e-5 --dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --batch-size 64 --epochs 700 --patience 150"
HELD=kunz:t15.2025.01.05,kunz:t16.2024.12.18
ND="--exclude-sessions $HELD"
SUP=checkpoints/jepa_i6v_P3_strat_ctconly_20261126_151946/last.pt
LEJ=checkpoints/jepa_i6v_P3_strat_do0_20261126_051947/last.pt
ANC=checkpoints/jepa_i6v_P3_strat_tr_anchor_20261202_172111/last.pt
declare -A ARGS=(
  [nd_scratch]="--cell A $RCP $ND --tag nd_scratch"
  [nd_sup]="--cell C --pretrained $SUP --init-ctc-head --stage1-ctc-behaviours AS $RCP $ND --tag nd_sup"
  [nd_lejepa_ctc]="--cell C --pretrained $ANC --init-ctc-head --stage1-ctc-behaviours AS $RCP $ND --tag nd_lejepa_ctc"
  [nd_gru]="$GRU $ND --tag nd_gru"
  [nd_lejepa]="--cell C --pretrained $LEJ --stage1-ctc-behaviours AS $RCP $ND --tag nd_lejepa"
)
declare -A NAME=([nd_scratch]=scratch [nd_sup]=supervised [nd_lejepa_ctc]=lejepa_ctc [nd_gru]=gru [nd_lejepa]=lejepa)
GPU="^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt|eval_kunz_protocol|lm_decode\.py dump)"
wait_gpu() { [ "$DRY" = 1 ] && return; while pgrep -f "$GPU" >/dev/null; do sleep 60; done; }
exec 3>&1   # DRY output, past the redirections
run() { if [ "$DRY" = 1 ]; then echo "$*" >&3; else echo "$(date '+%F %T') $*" >> logs/wm/commands.log; "$@"; fi; }
done_dir() {   # tag, seed -> newest finished run
  ls -td checkpoints/ft_i6v_cell*_$1_kunzsplit_*heldout_do0.4_s$2_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname
}

if [ "$DRY" != 1 ]; then   # wait for the behaviour-transfer runs and the LM val dump
  while pgrep -f "^bash scripts/([a-z_]+/)?run_noIS_(matched|anchor).sh" >/dev/null || \
        { pgrep -f "^bash scripts/offline/run_lm_val.sh" >/dev/null && [ ! -e logs/lm/tune_val.out ]; }; do sleep 60; done
fi
mkdir -p logs/newday/seeds logs/lm/dumps logs/wm/seeds

one() {   # tag, seed: fine-tune, new-day scores, val dump
  local tag=$1 s=$2 base
  base=$(done_dir $tag $s)
  for attempt in 1 2; do
    [ -n "$base" ] && break
    wait_gpu; [ "$DRY" = 1 ] || wait_commit 26
    run python scripts/core/finetune_ctc.py --region i6v $SBP --protocol kunz --seed $s ${ARGS[$tag]} \
        > logs/wm/seeds/ft_${tag}_s${s}_try$attempt.out 2>&1
    base=$(done_dir $tag $s)
    [ "$DRY" = 1 ] && break
  done
  [ "$DRY" = 1 ] && base=${base:-"<${tag}_s$s>"}
  [ -n "$base" ] || { echo "$(date '+%F %T') seeds: $tag seed $s did not finish" >> logs/wm/commands.log; return; }
  for m in "zero_prev --mode zero" "zero_stage --mode zero --init stage" "sup_k10_s0 --mode sup --k 10 --seed 0"; do
    set -- $m; local out=logs/newday/seeds/${tag}_s${s}_$1; shift
    [ -f $out.json ] && continue
    wait_gpu; [ "$DRY" = 1 ] || wait_commit 10
    run python scripts/new_days/newday_adapt.py --base "$base" --sessions $HELD "$@" --out $out.json > $out.out 2>&1
  done
  if [ ! -f "logs/lm/dumps/$(basename "$base")_val.pt" ]; then
    wait_gpu; [ "$DRY" = 1 ] || wait_commit 10
    run python scripts/core/lm_decode.py dump --split val --run "${NAME[$tag]}=$base" >> logs/lm/dump_val_seeds.out 2>&1
  fi
}

TAGS="nd_scratch nd_sup nd_lejepa_ctc nd_gru"
for s in $SEEDS; do for t in $TAGS; do one $t $s; done; done   # seed by seed, so an early stop stays balanced
[ "$LEJEPA" = 1 ] && { for s in $SEEDS; do one nd_lejepa $s; done; TAGS="$TAGS nd_lejepa"; }

RUNS=()   # LM weight and word bonus on val, over all seeds
for t in $TAGS; do
  ds=$(for s in 42 $SEEDS; do done_dir $t $s; done | paste -sd,)
  RUNS+=(--run "${NAME[$t]}=$ds")
done
run python scripts/core/lm_decode.py tune "${RUNS[@]}" --out logs/lm/tune_val_5seeds.json > logs/lm/tune_val_5seeds.out 2>&1
[ "$DRY" = 1 ] || echo "$(date '+%F %T') seeds done" >> logs/wm/commands.log
