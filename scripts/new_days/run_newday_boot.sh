#!/usr/bin/env bash
# Score the five new-day models without adaptation, per sentence, then bootstrap the differences.
# Waits for run_paper.sh.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
cd "$(dirname "$0")/../.." || exit 1
HELD=kunz:t15.2025.01.05,kunz:t16.2024.12.18
while pgrep -f "^bash scripts/offline/run_paper.sh" >/dev/null || \
      pgrep -f "^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt|eval_kunz_protocol)" >/dev/null; do
  sleep 60
done
mkdir -p logs/newday/boot
TAGS="nd_gru nd_scratch nd_sup nd_lejepa nd_lejepa_ctc"
for tag in $TAGS; do
  base=$(python -c "import json; print(json.load(open('logs/newday/${tag}_zero_prev.json'))['base'])")
  for init in prev stage; do
    out=logs/newday/boot/${tag}_zero_${init}.json
    [ -f "$out" ] && continue
    echo "$(date '+%F %T') python scripts/new_days/newday_adapt.py --base $base --mode zero --init $init --out $out" >> logs/wm/commands.log
    python scripts/new_days/newday_adapt.py --base "$base" --sessions $HELD --mode zero --init $init --out "$out" \
        > logs/newday/boot/${tag}_zero_${init}.out 2>&1
  done
done
for init in prev stage; do
  for ref in nd_scratch nd_sup nd_lejepa nd_gru; do
    python scripts/new_days/newday_bootstrap.py --reference $ref $(for t in $TAGS; do echo logs/newday/boot/${t}_zero_${init}.json; done) \
        --out logs/newday/boot/bootstrap_zero_${init}_vs_${ref}.json > logs/newday/boot/bootstrap_zero_${init}_vs_${ref}.txt 2>&1
  done
done
echo "$(date '+%F %T') new-day bootstrap done" >> logs/wm/commands.log
