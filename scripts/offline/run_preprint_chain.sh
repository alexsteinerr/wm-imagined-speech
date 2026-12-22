#!/usr/bin/env bash
# Runs the remaining queues in order: the rest of the tr_anchor_noIS stage 1, run_noIS_anchor.sh,
# run_swap_anchored.sh, run_lm_val.sh, run_seeds.sh, run_final.sh.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }

# wait for other queues
while pgrep -f "^bash scripts/([a-z_]+/)?run_(methods|mv_strong|mv_words|asis|zs_cross|zs_sent|zs_lm|oneshot|noIS_anchor|swap_anchored|xday|scarce|isday|cardfix|lap|lap2|lap3|wide|tie|wm|align|align2|wp|fewrot|fm|adv|info|drift).sh" >/dev/null; do
  sleep 120
done
# pauses while logs/wm/HOLD_SEEDS exists
[ -f logs/wm/HOLD_SEEDS ] && log "preprint chain: on hold (logs/wm/HOLD_SEEDS)"
while [ -f logs/wm/HOLD_SEEDS ]; do sleep 300; done
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "preprint chain: start"

# resume the anchored-transfer stage 1
D=checkpoints/jepa_i6v_P3noIS_strat_tr_anchor_noIS_20261203_220924
rows() { tail -n +2 "$D/metrics.csv" 2>/dev/null | wc -l; }
for attempt in 1 2; do
  [ "$(rows)" -ge 21 ] && break
  wait_commit 34
  C=(python scripts/core/pretrain_jepa.py --region i6v --corpus P3noIS --preset none --pred-depths "" --ctc-weight 1
     --ctc-behaviours AS --tag tr_anchor_noIS --cache-dir cache --splits-csv cache/splits.csv --max-bins 600
     --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll --resume "$D/last.pt")
  log "${C[*]}"
  "${C[@]}" >> logs/tr/tr_anchor_noIS.out 2>&1
done
[ "$(rows)" -ge 21 ] || log "preprint chain: tr_anchor_noIS stage 1 still incomplete ($(rows) rows); run_noIS_anchor.sh will start it again"

# the other queues
for q in run_noIS_anchor run_swap_anchored run_lm_val run_seeds run_final; do
  log "preprint chain: bash scripts/*/$q.sh"
  bash scripts/*/$q.sh > logs/wm/chain_$q.out 2>&1
  log "preprint chain: $q.sh exited ($?)"
done
log "preprint chain done"
