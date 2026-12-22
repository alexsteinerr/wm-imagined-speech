#!/usr/bin/env bash
# Score the main models once on test (the last 30 50-word sentences of T12, T15 and T16), each with the
# fine-tuning dropout chosen on val. All models are scored in one call, and only if every one has finished.
# Called at the end of run_paper.sh.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
cd "$(dirname "$0")/../.." || exit 1
while pgrep -f "^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt)" >/dev/null; do sleep 60; done
chosen() {   # tag, cell -> the finished run with the lower val PER
  python - "$1" "$2" <<'PYEOF'
import glob, json, sys
t, cell = sys.argv[1:]
best = None
for pat in (f"ft_i6v_{cell}_{t}_kunzsplit_ms2_heldout_do0.4_s42_*[0-9]", f"ft_i6v_{cell}_{t}_d01_kunzsplit_ms2_heldout_do0.1_s42_*[0-9]"):
    for d in sorted(glob.glob(f"checkpoints/{pat}")):
        if "FAILED" in d or "ABORTED" in d:
            continue
        try:
            per = json.load(open(f"{d}/val_results.json"))["per"]
        except OSError:
            continue
        if best is None or per < best[0]:
            best = (per, d)
print(best[1] if best else "")
PYEOF
}
GRU=$(ls -d checkpoints/ft_i6v_cellA_gru_nd_gru_kunzsplit_heldout_do0.4_s42_*[0-9] 2>/dev/null | while read -r d; do
        [ -f "$d/val_results.json" ] && echo "$d"; done | tail -1)
SCR=$(chosen nd_scratch cellA)
SUP=$(chosen nd_sup cellC)
LEJ=$(chosen nd_lejepa cellC)
for v in GRU SCR SUP LEJ; do
  [ -n "${!v}" ] || { echo "$(date '+%F %T') no finished run for $v: test NOT scored"; exit 1; }
done
echo "$(date '+%F %T') scoring test once: $GRU $SCR $SUP $LEJ"
python scripts/core/eval_kunz_protocol.py --split test --final --tasks 50word --reference scratch \
    --run "gru=$GRU" --run "scratch=$SCR" --run "supervised=$SUP" --run "lejepa=$LEJ" \
    --out logs/eval_kunz_test_final.json
echo "$(date '+%F %T') done"
