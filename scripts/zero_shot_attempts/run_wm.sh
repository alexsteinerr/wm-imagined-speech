#!/bin/bash
# Align a new day with the world model's prediction loss (pre-registered): smoke tests, the gate on known days,
# then the held-out days if the gate passes, and a SIGReg-only control if the primary is met.
# The rotation-only variants are an amendment made before any gate refit.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
L=logs/wm_align; mkdir -p $L
D1="card_swap=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238"

while pgrep -f "^bash scripts/zero_shot_attempts/run_wide.sh" >/dev/null || pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "wm: start"

smoke() {
  run python scripts/zero_shot_attempts/newday_wm.py --mode gate --angles 0.3 --losses full --steps 2 --n-perm 10 --decoders $D1 \
      --out $L/smoke_gate.json > $L/smoke_gate.out 2>&1 \
  && run python scripts/zero_shot_attempts/newday_wm.py --mode align --loss full --steps 2 --eval-every 1 --n-perm 10 --decoders $D1 \
      --out $L/smoke_align.json > $L/smoke_align.out 2>&1
}
if ! smoke; then
  log "wm: smoke test failed (see $L/smoke_*.out); waiting up to 2 h for $L/retry"
  for i in $(seq 1 60); do [ -f $L/retry ] && break; sleep 120; done
  rm -f $L/retry
  smoke || { log "wm: smoke test failed again; stopping (the chain goes on)"; exit 1; }
fi
log "wm: smoke ok"

[ -f $L/gate.json ] || { wait_commit 10; run python scripts/zero_shot_attempts/newday_wm.py --mode gate --out $L/gate.json \
    > $L/gate.out 2>&1 || { log "wm: gate failed (see $L/gate.out)"; exit 1; }; }

decide() {   # the chosen variant, or none
  python - "$L/gate.json" <<'EOF'
import json, sys
g = json.load(open(sys.argv[1]))
base = g["unrotated"]["card_swap"]["per"]
best, score, lines = "none", -1.0, []
for v in ("full", "pred", "pred_orth", "sigreg", "sigreg_orth"):
    ok = []
    for ang, r in g["angles"].items():
        if v not in r["refit"]:
            continue
        dmg = r["rotated"]["card_swap"]["per"] - base
        rec = r["refit"][v]["recovered_fraction"]["card_swap"]
        res = r["refit"][v]["residual"]
        lines.append(f"{v}@{ang}: cost {dmg:.1f}, recovered {rec:+.2f}, residual {res:.2f}")
        if dmg >= 3 and rec >= 0.5 and res <= 0.5:
            ok.append(rec)
    if ok and not v.startswith("sigreg"):
        m = sum(ok) / len(ok)
        if m > score + 1e-12:
            best, score = v, m
print(best + " | " + "; ".join(lines))
EOF
}
D=$(decide); V=${D%% |*}
log "wm: gate: chosen $D"
if [ "$V" = "none" ]; then log "wm: gate not met; align not run"; log "wm done"; exit 0; fi

[ -f $L/align_$V.json ] || { wait_commit 10; run python scripts/zero_shot_attempts/newday_wm.py --mode align --loss $V \
    --out $L/align_$V.json > $L/align_$V.out 2>&1 || { log "wm: align failed"; exit 1; }; }
log "wm: align ($V): $(grep -h '^card_swap: final vs start' $L/align_$V.out)"
P=$(python -c "
import json; r=json.load(open('$L/align_$V.json')); f=r['final']['card_swap']['per']; p=r['final_vs_start']['card_swap']['p_value']
print('met' if f <= 33.8 and p < 0.01 else 'not met')")
log "wm: primary $P"
CV=sigreg${V#full}; CV=sigreg${V#pred}; [ "$V" = "full" ] && CV=sigreg   # the SIGReg-only control
if [ "$P" = "met" ] && [ ! -f $L/align_$CV.json ]; then
  wait_commit 10
  run python scripts/zero_shot_attempts/newday_wm.py --mode align --loss $CV --out $L/align_$CV.json > $L/align_$CV.out 2>&1 \
      || log "wm: $CV attribution run failed"
  log "wm: align ($CV control): $(grep -h '^card_swap: final vs start' $L/align_$CV.out)"
fi
log "wm done"
