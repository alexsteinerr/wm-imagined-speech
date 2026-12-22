#!/bin/bash
# Laplace SIGReg target again (pre-registered), because lamb = 0.05 in run_lap2.sh was too weak to learn it.
# Three 3-epoch pilots choose lamb by whether the target is learned, never by decoding. Then the full stage 1,
# the refit, and stage 2 if the SIGReg ratio after a 0.3 rotation is at least 1.40.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
L=logs/lap; mkdir -p $L
HELD=card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13
s1dir() { ls -td checkpoints/jepa_i6v_P3_strat_$1_2*[0-9] 2>/dev/null | head -1; }
rows_ok() { [ -n "$1" ] && [ "$(tail -n +2 "$1/metrics.csv" 2>/dev/null | wc -l)" -ge "$2" ]; }
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }

while pgrep -f "^bash scripts/([a-z_]+/)?run_(lap|lap2).sh" >/dev/null; do sleep 120; done
while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "lap3: start"

S1C=(python scripts/core/pretrain_jepa.py --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1
     --ctc-behaviours AS --cache-dir cache --splits-csv cache/splits.csv --max-bins 600
     --batch-size 256 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll
     --ctc-exclude-sessions $HELD,kunz:t15.2024.06.14,kunz:t16.2024.07.17
     --exclude-texts-file splits/card_t15_evaltexts.txt --sigreg-target laplace)

train() {  # stem, rows needed, extra args...
  local stem=$1 need=$2; shift 2
  for attempt in 1 2; do
    local d=$(s1dir $stem)
    rows_ok "$d" $need && return 0
    wait_commit 34
    if [ -n "$d" ] && [ -f "$d/last.pt" ]; then
      run "${S1C[@]}" "$@" --resume "$d/last.pt" >> $L/train_$stem.out 2>&1
    else
      run "${S1C[@]}" "$@" >> $L/train_$stem.out 2>&1
    fi
  done
  rows_ok "$(s1dir $stem)" $need
}

# pilots
for lam in 0.05 0.2 0.5; do
  stem=lappilot_lap_lam$lam
  if train $stem 4 --tag lappilot --epochs 3 --sigreg-lamb $lam; then
    [ -f $L/pilot_lam$lam.json ] || run python scripts/zero_shot_attempts/newday_s1.py --ckpt $(s1dir $stem)/last.pt --name p$lam \
        --probe-only --out $L/pilot_lam$lam.json > $L/pilot_lam$lam.out 2>&1
  else
    log "lap3: pilot lamb $lam did not finish"
  fi
done

# selection rule, fixed in the pre-registration
CHOICE=$(python - <<'EOF'
import csv, glob, json, os
def pilot(lam):
    p = json.load(open(f"logs/lap/pilot_lam{lam}.json"))["symmetry_probe"]["own_target"]
    d = sorted(glob.glob(f"checkpoints/jepa_i6v_P3_strat_lappilot_lap_lam{lam}_2*[0-9]"), key=os.path.getmtime)[-1]
    a = float(list(csv.DictReader(open(f"{d}/metrics.csv")))[-1]["anchor_cardAS_hold_per"])
    return p["rotated_0.3"] / p["as_is"], a
try:
    r0, a0 = pilot("0.05")
    cand = {}
    for lam in ("0.2", "0.5"):
        try:
            r, a = pilot(lam)
        except Exception:
            continue
        if a <= a0 + 10:
            cand[lam] = (r, a)
    note = f"0.05: x{r0:.2f} card {a0:.1f}; " + "; ".join(f"{k}: x{v[0]:.2f} card {v[1]:.1f}" for k, v in cand.items())
    if not cand:
        print(f"stop (no eligible pilot; {note})")
    else:
        best = max(cand, key=lambda k: (round(cand[k][0], 2), -float(k)))
        if len(cand) == 2 and abs(cand["0.2"][0] - cand["0.5"][0]) <= 0.02:
            best = "0.2"
        if cand[best][0] - r0 >= 0.10:
            print(f"lam {best} ({note})")
        else:
            print(f"stop (best x{cand[best][0]:.2f} not >= 0.10 above lamb 0.05's x{r0:.2f}; {note})")
except Exception as e:
    print(f"error ({e})")
EOF
)
log "lap3: pilots: $CHOICE"
case "$CHOICE" in
  lam*) LAM=$(echo "$CHOICE" | awk '{print $2}') ;;
  *) log "lap3: stopped at the pilots"; log "lap3 done"; exit 0 ;;
esac

# full stage 1 with the chosen weight, then the refit
STEM=tr_anchor_cardho_lap_lam$LAM
if ! train $STEM 21 --tag tr_anchor_cardho --epochs 20 --sigreg-lamb $LAM; then
  log "lap3: stage 1 did not finish (needs 21 epoch rows)"; log "lap3 done"; exit 1
fi
LP=$(s1dir $STEM)
log "lap3: stage 1 done ($LP)"
[ -f $L/s1_lapv2.json ] || run python scripts/zero_shot_attempts/newday_s1.py --ckpt $LP/last.pt --name lapv2 --out $L/s1_lapv2.json \
    > $L/s1_lapv2.out 2>&1 || log "lap3: newday_s1 on lapv2 failed"

# stage-2 readout, if the target was learned
VOID=$(python - <<'EOF'
import json
try:
    p = json.load(open("logs/lap/s1_lapv2.json"))["symmetry_probe"]["own_target"]
    r = p["rotated_0.3"] / p["as_is"]
    print(("met" if r >= 1.40 else "not met") + f" (own-target SIGReg x{r:.2f} after a 0.3 rotation)")
except Exception as e:
    print(f"error ({e})")
EOF
)
log "lap3: void rule $VOID"
case "$VOID" in met*) ;; *) log "lap3: stage-2 readout skipped"; log "lap3 done"; exit 0 ;; esac

RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60 --patience 20"
tag=card_lapv2_frozen
for attempt in 1 2; do
  [ -n "$(ft_dir $tag)" ] && break
  wait_commit 26
  run python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card \
      --seed 42 --cell C --pretrained $LP/last.pt --init-ctc-head --stage1-ctc-behaviours AS $RCP \
      --exclude-sessions $HELD --session-input-lr-mult 0 --tag $tag > $L/ft_${tag}_try$attempt.out 2>&1
done
d=$(ft_dir $tag)
if [ -n "$d" ]; then
  lay=$L/s1_lapv2_adapt_layers.pt
  [ -f $L/control_$tag.json ] || run python scripts/new_days/newday_control.py --run $tag=$d \
      $( [ -f $lay ] && echo --layers $tag=$lay ) --out $L/control_$tag.json > $L/control_$tag.out 2>&1
  [ -f $L/align_${tag}_coral.json ] || run python scripts/zero_shot/newday_align.py --base $d --method coral \
      --out $L/align_${tag}_coral.json > $L/align_${tag}_coral.out 2>&1
  [ -f $L/align_${tag}_sup_layer.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
      --out $L/align_${tag}_sup_layer.json > $L/align_${tag}_sup_layer.out 2>&1
  log "lap3: $tag done"
else
  log "lap3: $tag did not finish"
fi
log "lap3 done"
