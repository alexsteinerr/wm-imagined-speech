#!/usr/bin/env bash
# Word error rate with the LM, validation only: dump the val log-probabilities of the final models and tune
# the LM weight and word bonus per model.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
while pgrep -f "^bash scripts/([a-z_]+/)?run_noIS_(matched|anchor).sh" >/dev/null || \
      pgrep -f "^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt|eval_kunz_protocol|lm_decode)" >/dev/null; do
  sleep 60
done
dir_of() {   # json, config name -> run directory
  python -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]['seeds'][0]['dir'])" "$1" "$2"
}
F=logs/eval_kunz_test_final.json
RUNS=(--run "gru=$(dir_of $F gru)" --run "scratch=$(dir_of $F scratch)" --run "supervised=$(dir_of $F supervised)"
      --run "lejepa=$(dir_of $F lejepa)" --run "lejepa_ctc=$(dir_of logs/eval_kunz_test_anchor.json lejepa_ctc)")
for t in nd_lejepa_noISm nd_lejepa_ctc_noIS; do
  d=$(ls -td checkpoints/ft_i6v_cellC_${t}_kunzsplit_ms2_heldout_do0.4_s42_*[0-9] 2>/dev/null | head -1)
  [ -f "$d/best_per.pt" ] && RUNS+=(--run "${t#nd_}=$d")
done
mkdir -p logs/lm
wait_commit 10
echo "$(date '+%F %T') python scripts/core/lm_decode.py dump --split val ${RUNS[*]}" >> logs/wm/commands.log
python scripts/core/lm_decode.py dump --split val "${RUNS[@]}" > logs/lm/dump_val.out 2>&1 || {
  echo "$(date '+%F %T') lm val dump failed" >> logs/wm/commands.log; exit 1; }
python scripts/core/lm_decode.py tune "${RUNS[@]}" > logs/lm/tune_val.out 2>&1
echo "$(date '+%F %T') lm val tuning done" >> logs/wm/commands.log
