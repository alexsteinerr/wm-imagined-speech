#!/usr/bin/env bash
# Self-training with LM-corrected targets on the 9 held-out Card T15 days (pre-registered, validation only).
# Waits for run_zs_sent.sh and the LM of lm125k.py.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
L=logs/zs_sent
mkdir -p $L
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }

until grep -q "^[0-9-]* [0-9:]* zs-sent done" logs/wm/commands.log && ! pgrep -f "^bash scripts/zero_shot/run_zs_sent.sh" >/dev/null; do
  sleep 120
done
# the LM is built by hand; wait for it to finish or fail
while pgrep -f "^[^ ]*python scripts/zero_shot/lm125k.py build" >/dev/null; do sleep 60; done
[ -f logs/lm125k/lm_info.json ] || { log "zs-lm: no language model (logs/lm125k/lm_info.json), skipped"; log "zs-lm done"; exit 0; }
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "zs-lm: start"

for n in card_scratch card_anchored card_swap; do
  d=$(ft_dir $n)
  [ -n "$d" ] || { log "zs-lm: no $n run, skipped"; continue; }
  [ -f $L/align_${n}_pseudolm.json ] && continue
  wait_commit 10
  run python scripts/zero_shot/newday_align.py --base $d --method pseudo --param layer --lm \
      --out $L/align_${n}_pseudolm.json > $L/align_${n}_pseudolm.out 2>&1 || log "zs-lm: $n failed"
done
log "zs-lm done"
