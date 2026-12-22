#!/bin/bash
# Recentering + Wasserstein-Procrustes (pre-registered, no training), then the preprint chain.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/wp; mkdir -p $A
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "wp: start"
if [ ! -f $A/wp.json ]; then
  wait_commit 10
  run python scripts/zero_shot_attempts/newday_rot.py --arms prev,recenter32,wp32,wp16,wp64 --gate-arms own_layer,wp32 \
      --out $A/wp.json > $A/wp.out 2>&1 || log "wp: readout failed (see $A/wp.out)"
fi
grep -E "vs prev|gate|held (prev|wp32|recenter32) " $A/wp.out | while read -r line; do log "wp: $line"; done
log "wp done"
