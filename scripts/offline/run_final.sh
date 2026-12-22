#!/usr/bin/env bash
# The final test pass, run once after run_seeds.sh (refuses to run twice, see logs/final_pass.done).
# Scores test PER over five seeds, test WER with the word LM, the Card zero-shot models, the new days over
# seeds, and draws the raw-data figures. Nothing here selects a model or a hyperparameter.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
[ -e logs/final_pass.done ] && { echo "final pass already ran (logs/final_pass.done)"; exit 1; }
while pgrep -f "^bash scripts/([a-z_]+/)?run_(noIS_matched|noIS_anchor|lm_val|seeds).sh" >/dev/null || \
      pgrep -f "^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt|eval_kunz_protocol|lm_decode)" >/dev/null
do sleep 60; done
[ -f logs/lm/tune_val_5seeds.json ] || { echo "$(date '+%F %T') final pass: no tune_val_5seeds.json" >> logs/wm/commands.log; exit 1; }
run() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; "$@"; }
done_dir() { ls -td checkpoints/ft_i6v_cell*_$1_kunzsplit_*heldout_do0.4_s$2_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }

# GRU seed 3 kept an untrained epoch-2 checkpoint (val PER 84.1) and stopped at epoch 152. Archive that run
# and repeat it with --min-epochs 200 (the other seeds peak at epochs 628-681). Decided before any five-seed
# test score.
GRU_FAIL=checkpoints/ft_i6v_cellA_gru_nd_gru_kunzsplit_heldout_do0.4_s3_20261215_094314
ARCH_ROOT=logs/archive
ARCH=$ARCH_ROOT/gru_s3_stopped_epoch2_20261215
HELD=kunz:t15.2025.01.05,kunz:t16.2024.12.18
if [ ! -e $ARCH/.moved ]; then
  mkdir -p $ARCH
  [ -d $GRU_FAIL ] && mv $GRU_FAIL $ARCH/
  for f in logs/newday/seeds/nd_gru_s3_* logs/lm/dumps/$(basename $GRU_FAIL)_val.pt; do [ -e "$f" ] && mv "$f" $ARCH/; done
  echo "$(date '+%F %T') gru_s3_stopped_epoch2_20261215/: GRU seed-3 fine-tune that kept its untrained epoch-2 checkpoint (val PER 84.1), its new-day files and LM val dump; replaced by the --min-epochs 200 re-run" >> $ARCH_ROOT/MANIFEST.txt
  touch $ARCH/.moved
  echo "$(date '+%F %T') final pass: stopped GRU seed-3 run archived ($ARCH)" >> logs/wm/commands.log
fi
gru3=$(done_dir nd_gru 3)
for attempt in 1 2; do
  [ -n "$gru3" ] && break
  wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol kunz --seed 3 \
      --cell A --arch gru --lr 0.02 --adam-eps 0.1 --weight-decay 1e-5 --dropout 0.4 --noise-std 0.8 --offset-std 0.2 \
      --time-mask 0 --batch-size 64 --epochs 700 --patience 150 --min-epochs 200 --exclude-sessions $HELD --tag nd_gru \
      > logs/wm/seeds/ft_nd_gru_s3_rerun_try$attempt.out 2>&1
  gru3=$(done_dir nd_gru 3)
done
if [ -n "$gru3" ]; then
  for m in "zero_prev --mode zero" "zero_stage --mode zero --init stage" "sup_k10_s0 --mode sup --k 10 --seed 0"; do
    set -- $m; out=logs/newday/seeds/nd_gru_s3_$1; shift
    [ -f $out.json ] && continue
    wait_commit 10
    run python scripts/new_days/newday_adapt.py --base "$gru3" --sessions $HELD "$@" --out $out.json > $out.out 2>&1
  done
  if [ ! -f "logs/lm/dumps/$(basename "$gru3")_val.pt" ]; then
    wait_commit 10
    run python scripts/core/lm_decode.py dump --split val --run "gru=$gru3" >> logs/lm/dump_val_seeds.out 2>&1
  fi
else
  echo "$(date '+%F %T') final pass: GRU seed-3 re-run did not finish; GRU is scored on its other seeds" >> logs/wm/commands.log
fi

declare -A TAG=([scratch]=nd_scratch [supervised]=nd_sup [lejepa_ctc]=nd_lejepa_ctc [gru]=nd_gru [lejepa]=nd_lejepa)
RUNS=()
for n in scratch supervised lejepa_ctc gru lejepa; do
  ds=$(for s in 42 1 2 3 4; do done_dir ${TAG[$n]} $s; done | paste -sd,)
  echo "$(date '+%F %T') final pass: $n seeds $(echo $ds | tr ',' '\n' | wc -l)" >> logs/wm/commands.log
  RUNS+=(--run "$n=$ds")
done
# LM weight and word bonus again on val, now with the new GRU seed; the old choice stays in the archive
if [ -n "$gru3" ] && [ "$gru3/val_results.json" -nt logs/lm/tune_val_5seeds.json ]; then
  for f in tune_val_5seeds.json tune_val_5seeds.out; do [ -e $ARCH/${f%%.*}_with_stopped_gru_s3.${f#*.} ] || cp -p logs/lm/$f $ARCH/${f%%.*}_with_stopped_gru_s3.${f#*.}; done
  wait_commit 10
  run python scripts/core/lm_decode.py tune "${RUNS[@]}" --out logs/lm/tune_val_5seeds.json > logs/lm/tune_val_5seeds.out 2>&1 \
    || { echo "$(date '+%F %T') final pass: LM re-tune failed (logs/lm/tune_val_5seeds.out)" >> logs/wm/commands.log; exit 1; }
fi
wait_commit 10
touch logs/final_pass.done

# test PER, all seeds
run python scripts/core/eval_kunz_protocol.py --split test --final --force "${RUNS[@]}" --reference scratch,supervised \
    --out logs/eval_kunz_test_5seeds.json > logs/eval_kunz_test_5seeds.out 2>&1
# the seed-42 runs must reproduce their earlier PER
python - > logs/eval_kunz_test_5seeds_check.out 2>&1 <<'EOF'
import json
new = json.load(open("logs/eval_kunz_test_5seeds.json"))
old = {**json.load(open("logs/eval_kunz_test_anchor.json")), **json.load(open("logs/eval_kunz_test_final.json"))}
for cfg, r in new.items():
    for s in r["seeds"]:
        for o in old.get(cfg, {}).get("seeds", []):
            if o["dir"] == s["dir"]:
                a, b = s["greedy"]["PER"]["macro"], o["greedy"]["PER"]["macro"]
                print(f"{cfg:11s} seed-42 test PER now {a:.2f}, before {b:.2f}", "OK" if abs(a - b) < 0.05 else "DIFFERS")
EOF
# test WER with the LM
run python scripts/core/lm_decode.py dump --split test --final "${RUNS[@]}" > logs/lm/dump_test.out 2>&1 && \
run python scripts/core/lm_decode.py score --split test --tune logs/lm/tune_val_5seeds.json --reference scratch,supervised \
    "${RUNS[@]}" --out logs/lm/wer_test_5seeds.json > logs/lm/wer_test_5seeds.out 2>&1
# Card zero-shot on test (newday_align.py refuses an existing --out)
card_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
mkdir -p logs/zs_test
for t in card_scratch card_anchored card_swap card_anchored_swap; do
  d=$(card_dir $t)
  [ -n "$d" ] || { echo "$(date '+%F %T') final pass: $t has no run dir" >> logs/wm/commands.log; continue; }
  o=logs/zs_test/test_$t
  [ -f ${o}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base "$d" --method sup --param layer \
      --split test --final --out ${o}_sup_layer.json > ${o}_sup_layer.out 2>&1
  [ -f ${o}_coral.json ] || run python scripts/zero_shot/newday_align.py --base "$d" --method coral \
      --split test --final --out ${o}_coral.json > ${o}_coral.out 2>&1
done
echo "$(date '+%F %T') final pass: card zero-shot test done" >> logs/wm/commands.log
# new days over seeds
python scripts/new_days/newday_seeds.py --out logs/newday/seeds/summary.json > logs/newday/seeds/summary.txt 2>&1
# raw-data figures
python paper/figures.py fig1 fig10 > logs/paper_fig1_fig10.out 2>&1
python paper/figures.py skew > logs/paper_skew.out 2>&1
echo "$(date '+%F %T') final pass done" >> logs/wm/commands.log
