#!/usr/bin/env bash
# Calibrate a new day with 1, 5 or all labelled sentences (pre-registered), on card_scratch and card_anchored.
# The primary runs fit a channel rotation on one sentence. Validation only. Waits for run_zs_lm.sh.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
L=logs/oneshot
mkdir -p $L
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }

until grep -q "^[0-9-]* [0-9:]* zs-lm done" logs/wm/commands.log && ! pgrep -f "^bash scripts/zero_shot_attempts/run_zs_lm.sh" >/dev/null; do
  sleep 120
done
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "oneshot: start"

one() {   # model, param, k (0 = all), draw, steps
  local d out
  d=$(ft_dir $1)
  [ -n "$d" ] || { log "oneshot: no $1 run, skipped"; return; }
  out=$L/$1_$2_k$3_d$4
  [ -f $out.json ] && return
  wait_commit 10
  run python scripts/zero_shot/newday_align.py --base $d --method sup --param $2 --k $3 --draw $4 --steps $5 --eval-every $(( $5 >= 600 ? 100 : 50 )) \
      --out $out.json > $out.out 2>&1 || log "oneshot: $1 $2 k$3 d$4 failed"
}

M="card_scratch card_anchored"
for dr in 0 1 2; do for m in $M; do one $m orth 1 $dr 200; done; done          # primary
for p in layer chan; do for dr in 0 1 2; do for m in $M; do one $m $p 1 $dr 200; done; done; done
for p in orth chan layer; do for m in $M; do one $m $p 5 0 200; done; done
for p in orth chan; do for m in $M; do one $m $p 0 0 600; done; done   # upper bounds, all labels
log "oneshot done"
