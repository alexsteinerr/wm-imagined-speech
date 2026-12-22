#!/bin/bash
# Rotation information, decoder tolerance and the reconstruction criterion (pre-registered).
# Writes info, tolerance and gate_recon (.json, .out) to logs/info.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/info; mkdir -p $A

while pgrep -f "^python scripts/" >/dev/null; do sleep 30; done
log "info: start"

if [ ! -f $A/info.json ]; then
  wait_commit 20
  run python scripts/zero_shot_attempts/info_rotation.py --out $A/info.json > $A/info.out 2>&1 || log "info: info_rotation failed"
fi
grep -E "^(drift|\[raw\]|\[zca\]|[0-9]+ training days)" $A/info.out | while read -r line; do log "info: $line"; done

[ -f $A/tolerance.json ] || run python scripts/zero_shot_attempts/newday_wm.py --mode gate --losses "" \
    --angles 0.0078,0.0156,0.031,0.062,0.125,0.25 --out $A/tolerance.json > $A/tolerance.out 2>&1 \
    || log "info: tolerance failed"
grep -E "rotated \|" $A/tolerance.out | while read -r line; do log "info: tolerance $line"; done

[ -f $A/gate_recon.json ] || run python scripts/zero_shot_attempts/newday_wm.py --mode gate --losses recon_orth \
    --angles 0.031,0.1,0.3,1.0 --out $A/gate_recon.json > $A/gate_recon.out 2>&1 || log "info: recon gate failed"
grep -E "refit|unrotated" $A/gate_recon.out | while read -r line; do log "info: gate_recon $line"; done
python -c "
import json
o = json.load(open('$A/gate_recon.json')); li = o['loss_identity']['recon']['recon']
for a, v in o['angles'].items():
    r = v['refit']['recon_orth']
    print(f'info: gate_recon angle {a}: reconstruction error after the refit / at the true frame {r[\"loss_after\"][\"recon\"] / li:.4f}; at the rotated start {v[\"loss_rotated\"][\"recon\"][\"recon\"] / li:.4f}')
" 2>/dev/null | while read -r line; do log "$line"; done
log "info done"
