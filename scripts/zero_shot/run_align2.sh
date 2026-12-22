#!/bin/bash
# ALIGN with a normalised discriminator input (pre-registered). Without --adv-norm the encoder inflated its
# features and training diverged.
# Smoke test, then the LeJEPA model (primary) and the scratch model (control), then the readouts. A run is valid
# if the adversarial loss stays < 10 and the feature RMS < 100 up to the kept epoch.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.." || exit 1
source scripts/core/commit_guard.sh
log() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; }
run() { log "$*"; "$@"; }
A=logs/align2; mkdir -p $A
HELD=card:t15.2023.08.25,card:t15.2023.09.29,card:t15.2023.10.15,card:t15.2023.11.17,card:t15.2023.12.10,card:t15.2024.03.08,card:t15.2024.05.10,card:t15.2025.01.10,card:t15.2025.04.13
SWAP=checkpoints/ft_i6v_cellA_card_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261210_231238
ASWAP=checkpoints/ft_i6v_cellC_card_anchored_swap_cardsplit_ms2_heldout_swap0.25_do0.4_s42_20261211_101319
FT=(python scripts/core/finetune_ctc.py --region i6v --cache-dir cache --splits-csv cache/splits.csv --protocol card --seed 42
    --dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 60
    --patience 20 --exclude-sessions $HELD --layer-swap 0.25)
ANCH=(--cell C --pretrained checkpoints/jepa_i6v_P3_strat_tr_anchor_cardho_20261210_140252/last.pt --init-ctc-head
      --stage1-ctc-behaviours AS)
ADV=(--adv-weight 0.6 --adv-norm)
ft_dir() { ls -td checkpoints/ft_i6v_cell*_$1_cardsplit_*heldout*_do0.4_adv0.6n_s42_2*[0-9]/val_results.json 2>/dev/null | head -1 | xargs -r dirname; }
ftrain() {   # tag, extra args...
  local tag=$1; shift
  for attempt in 1 2; do
    [ -n "$(ft_dir $tag)" ] && return 0
    wait_commit 26
    run "${FT[@]}" "$@" --tag $tag >> $A/train_$tag.out 2>&1
  done
  [ -n "$(ft_dir $tag)" ]
}
stable() {   # run dir -> verdict; exit 0 if the run is valid
  python - "$1" <<'PY'
import csv, json, sys
d = sys.argv[1]
best = json.load(open(f"{d}/val_results.json"))["best_epoch"]
rows = [r for r in csv.DictReader(open(f"{d}/metrics.csv")) if int(r["epoch"]) <= best]
adv = max(float(r["train_adv"]) for r in rows); rms = max(float(r["adv_feat_rms"]) for r in rows)
ok = adv < 10 and rms < 100
print(f"kept epoch {best}: max adversarial loss {adv:.3g}, max feature RMS {rms:.3g} -> {'stable' if ok else 'DIVERGED'}")
sys.exit(0 if ok else 1)
PY
}

while pgrep -f "^python scripts/" >/dev/null; do sleep 60; done
log "align2: start"

if [ ! -f $A/smoke.ok ]; then
  wait_commit 10
  run "${FT[@]}" "${ANCH[@]}" "${ADV[@]}" --epochs 1 --train-frac 0.05 --tag smoke_align2 > $A/smoke.out 2>&1
  sd=$(ls -td checkpoints/ft_i6v_cellC_smoke_align2_* 2>/dev/null | head -1)
  if grep -q "ALIGN adversarial term (normalised features)" $A/smoke.out && grep -qE "adv [0-9.]+ \(acc src .*rms" $A/smoke.out \
      && [ -n "$sd" ] && [ -f "$sd/val_results.json" ]; then
    touch $A/smoke.ok
    log "align2: smoke ok ($(grep -oE 'adv [0-9.]+ \(acc src [^)]*\)' $A/smoke.out | tail -1))"
  else
    log "align2: smoke test failed (see $A/smoke.out); nothing trained"
    exit 1
  fi
  [ -n "$sd" ] && mv "$sd" "${sd}_SMOKE"
fi

ftrain card_anchored_swap_align2 "${ANCH[@]}" "${ADV[@]}" || log "align2: card_anchored_swap_align2 failed twice"
LA=$(ft_dir card_anchored_swap_align2)
LS=""
if [ -n "$LA" ]; then
  log "align2: card_anchored_swap_align2 done ($LA)"
  if v=$(stable $LA); then
    log "align2: validity: $v"
    ftrain card_swap_align2 "${ADV[@]}" || log "align2: card_swap_align2 failed twice"
    LS=$(ft_dir card_swap_align2)
    [ -n "$LS" ] && log "align2: card_swap_align2 done ($LS) [validity: $(stable $LS)]"
  else
    log "align2: validity: $v; diverged again, scratch run not trained (pre-registered)"
  fi
fi

if [ -n "$LA" ] && [ -n "$LS" ]; then
  [ -f $A/readout.json ] || run python scripts/zero_shot_attempts/newday_rot.py --arms prev --skip-gate --n-perm 1000 \
      --decoders "card_anchored_swap_align2=$LA,card_anchored_swap=$ASWAP,card_swap_align2=$LS,card_swap=$SWAP" \
      --out $A/readout.json > $A/readout.out 2>&1 || log "align2: readout failed"
  python scripts/zero_shot/align_stats.py $A/readout.json _align2 > $A/stats.out 2>&1 || log "align2: stats failed"
  while read -r line; do log "align2: $line"; done < $A/stats.out
  for t in card_anchored_swap_align2 card_swap_align2; do
    d=$(ft_dir $t)
    [ -f $A/sup_layer_$t.json ] || run python scripts/zero_shot/newday_align.py --base $d --method sup --param layer \
        --out $A/sup_layer_$t.json > $A/sup_layer_$t.out 2>&1 || log "align2: oracle on $t failed"
  done
fi
log "align2 done"
