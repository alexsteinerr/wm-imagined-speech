#!/usr/bin/env bash
# Behaviour transfer for LeJEPA + CTC anchor: stage 1 without imagined speech (P3 -> P3noIS), fine-tuned like
# nd_lejepa_ctc, then the new-day adaptations and bootstraps. Waits for run_noIS_matched.sh.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
SBP="--cache-dir cache --splits-csv cache/splits.csv"
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 400 --patience 100"
PRE="$SBP --max-bins 600 --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll"
HELD=kunz:t15.2025.01.05,kunz:t16.2024.12.18
ND="--exclude-sessions $HELD"
TAG=nd_lejepa_ctc_noIS
wait_gpu() { while pgrep -f "^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt|eval_kunz_protocol)" >/dev/null; do sleep 60; done; }
run() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; "$@"; }
latest() { ls -td checkpoints/$1_2*[0-9] 2>/dev/null | head -1; }

while pgrep -f "^bash scripts/offline/run_noIS_matched.sh" >/dev/null; do sleep 60; done

PFX=jepa_i6v_P3noIS_strat_tr_anchor_noIS
stage1_done() { [ -n "$1" ] && [ "$(tail -n +2 "$1/metrics.csv" 2>/dev/null | wc -l)" -ge 21 ]; }   # epochs 0-20
d=$(latest $PFX)
for attempt in 1 2; do
  stage1_done "$d" && break
  [ -n "$d" ] && mv "$d" "${d}_ABORTED_incomplete"
  wait_gpu; wait_commit 34
  run python scripts/core/pretrain_jepa.py --region i6v --corpus P3noIS --preset none --pred-depths "" --ctc-weight 1 \
      --ctc-behaviours AS --tag tr_anchor_noIS $PRE > logs/tr/tr_anchor_noIS.out 2>&1
  d=$(latest $PFX)
done
stage1_done "$d" || { echo "$(date '+%F %T') stage 1 incomplete for $TAG" >> logs/wm/commands.log; exit 1; }

PAT="ft_i6v_cellC_${TAG}_kunzsplit_ms2_heldout_do0.4_s42_*[0-9]"
for attempt in 1 2; do
  ls -d checkpoints/$PAT/val_results.json >/dev/null 2>&1 && break
  wait_gpu; wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v $SBP --protocol kunz --seed 42 --cell C --pretrained "$d/last.pt" \
      --init-ctc-head --stage1-ctc-behaviours AS $RCP $ND --tag $TAG > logs/wm/ft_$TAG.out 2>&1
done
base=$(ls -td checkpoints/$PAT/val_results.json 2>/dev/null | head -1 | xargs -r dirname)
[ -f "$base/val_results.json" ] || { echo "$(date '+%F %T') no finished base run for $TAG" >> logs/wm/commands.log; exit 1; }
adapt() {   # name, args...
  local name=${TAG}_$1; shift
  [ -f logs/newday/$name.json ] && return
  wait_gpu; wait_commit 10
  run python scripts/new_days/newday_adapt.py --base "$base" --sessions $HELD "$@" --out logs/newday/$name.json > logs/newday/$name.out 2>&1
}
adapt zero_prev --mode zero
adapt zero_stage --mode zero --init stage
for s in 0 1 2; do for k in 10 25; do adapt sup_k${k}_s$s --mode sup --k $k --seed $s; done; done
adapt ssl --mode ssl --ssl-ckpt "$d/last.pt" --ssl-max-bins 600
mkdir -p logs/newday/boot
for init in prev stage; do   # paired bootstraps on the new-day sentences
  cp logs/newday/${TAG}_zero_${init}.json logs/newday/boot/${TAG}_zero_${init}.json
  for ref in nd_lejepa_ctc nd_sup nd_scratch; do
    python scripts/new_days/newday_bootstrap.py --reference $ref $(for t in nd_scratch nd_sup nd_lejepa nd_lejepa_ctc $TAG; do
        echo logs/newday/boot/${t}_zero_${init}.json; done) \
        --out logs/newday/boot/bootstrap_zero_${init}_ctcnoIS_vs_${ref}.json \
        > logs/newday/boot/bootstrap_zero_${init}_ctcnoIS_vs_${ref}.txt 2>&1
  done
done
echo "$(date '+%F %T') anchored behaviour transfer done" >> logs/wm/commands.log
