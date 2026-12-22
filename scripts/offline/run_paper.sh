#!/usr/bin/env bash
# The paper's main runs, one GPU job at a time. Finished runs are skipped.
set -u
python -c 'import torch' || exit 1   # needs the torch environment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SBP="--cache-dir cache --splits-csv cache/splits.csv"
RCP="--dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0 --model-smooth 2 --batch-size 64 --epochs 400 --patience 100"
GRU="--arch gru --lr 0.02 --adam-eps 0.1 --weight-decay 1e-5 --dropout 0.4 --noise-std 0.8 --offset-std 0.2 --time-mask 0"
GRU="$GRU --batch-size 64 --epochs 700 --patience 150"
PRE="$SBP --max-bins 600 --batch-size 256 --epochs 20 --steps-per-epoch 250 --dropout 0 --seed 42 --select probe_nll"
SUP=checkpoints/jepa_i6v_P3_strat_ctconly_20261126_151946/last.pt
LEJ=checkpoints/jepa_i6v_P3_strat_do0_20261126_051947/last.pt
HELD=kunz:t15.2025.01.05,kunz:t16.2024.12.18
ND="--exclude-sessions $HELD"
mkdir -p logs/wm logs/newday logs/tr

wait_gpu() { while pgrep -f "^python scripts/([a-z_]+/)?(finetune_ctc|pretrain_jepa|newday_adapt|eval_kunz_protocol)" >/dev/null; do sleep 60; done; }
run() { echo "$(date '+%F %T') $*" >> logs/wm/commands.log; "$@"; }
ft() {   # tag, run-dir glob, args... (checked again after waiting)
  local tag=$1 pat=$2; shift 2
  ls -d checkpoints/$pat/val_results.json >/dev/null 2>&1 && return
  wait_gpu
  ls -d checkpoints/$pat/val_results.json >/dev/null 2>&1 && return
  run python scripts/core/finetune_ctc.py --region i6v $SBP --protocol kunz --seed 42 "$@" --tag $tag > logs/wm/ft_$tag.out 2>&1
}
adapt() {   # base tag, mode name, args...
  local base tag=$1 name=$1_$2
  shift 2
  [ -f logs/newday/$name.json ] && return
  wait_gpu
  [ -f logs/newday/$name.json ] && return
  base=$(ls -td checkpoints/ft_i6v_cell?_*${tag}_kunzsplit_*heldout_do*_s42_*[0-9] 2>/dev/null | head -1)
  [ -f "$base/val_results.json" ] || { echo "no finished base run for $name" >> logs/wm/commands.log; return; }
  run python scripts/new_days/newday_adapt.py --base "$base" --sessions $HELD "$@" --out logs/newday/$name.json \
      > logs/newday/$name.out 2>&1
}
adapt_sup() {
  local b=$1 s k
  adapt $b zero_prev --mode zero
  adapt $b zero_stage --mode zero --init stage
  adapt $b sup_all --mode sup --k 0
  for s in 0 1 2; do for k in 10 25; do adapt $b sup_k${k}_s$s --mode sup --k $k --seed $s; done; done
}
adapt_ssl() {   # the base run's own heads if it trained them, else LeJEPA stage 1
  local b=$1 s k L="--ssl-ckpt $LEJ --ssl-max-bins 600"
  adapt $b ssl --mode ssl $L
  adapt $b ssl_stage --mode ssl --init stage $L
  for s in 0 1 2; do
    for k in 10 25; do adapt $b sslsup_k${k}_s$s --mode ssl+sup --k $k --seed $s $L; done
    adapt $b sslsup_stage_k10_s$s --mode ssl+sup --init stage --k 10 --seed $s $L
  done
}
latest() { ls -td checkpoints/$1_2*[0-9] 2>/dev/null | head -1; }
done1() { local d; d=$(latest "$1"); [ -n "$d" ] && [ "$(tail -n +2 "$d/metrics.csv" 2>/dev/null | wc -l)" -ge 21 ]; }
stage1() {   # run-dir prefix, log name, args...
  local pre=$1 log=$2; shift 2
  done1 "$pre" && return
  wait_gpu
  done1 "$pre" && return
  echo "$(date '+%F %T') python scripts/core/pretrain_jepa.py $* $PRE" >> logs/tr/commands.log
  run python scripts/core/pretrain_jepa.py "$@" $PRE > logs/tr/$log.out 2>&1
}
transfer() {   # stage-1 prefix, stage-2 tag: fine-tune like nd_lejepa, then three adaptations
  local d tag=$2
  d=$(latest "$1"); [ -n "$d" ] || { echo "no stage-1 run for $tag" >> logs/wm/commands.log; return; }
  ft $tag "ft_i6v_cellC_${tag}_kunzsplit_ms2_heldout_do${DO_LEJ}_s42_*[0-9]" --cell C --pretrained "$d/last.pt" \
      --stage1-ctc-behaviours AS $RCP $ND --dropout $DO_LEJ
  adapt $tag zero_prev --mode zero
  adapt $tag sup_k10_s0 --mode sup --k 10 --seed 0
  adapt $tag ssl --mode ssl --ssl-ckpt "$d/last.pt" --ssl-max-bins 600
}

# new days
ft nd_scratch "ft_i6v_cellA_nd_scratch_kunzsplit_ms2_heldout_do0.4_s42_*[0-9]" --cell A $RCP $ND
adapt_sup nd_scratch
ft nd_sup "ft_i6v_cellC_nd_sup_kunzsplit_ms2_heldout_do0.4_s42_*[0-9]" --cell C --pretrained $SUP --init-ctc-head \
    --stage1-ctc-behaviours AS $RCP $ND
adapt_sup nd_sup
ft nd_lejepa "ft_i6v_cellC_nd_lejepa_kunzsplit_ms2_heldout_do0.4_s42_*[0-9]" --cell C --pretrained $LEJ \
    --stage1-ctc-behaviours AS $RCP $ND
adapt_sup nd_lejepa; adapt_ssl nd_lejepa; adapt_ssl nd_scratch; adapt_ssl nd_sup

# Dropout 0.4 suits scratch but LeJEPA underfits with it (train CTC 0.42 vs 0.12), so 0.1 is tried too and
# the value with the lower val PER is kept.
ft nd_lejepa_d01 "ft_i6v_cellC_nd_lejepa_d01_kunzsplit_ms2_heldout_do0.1_s42_*[0-9]" --cell C --pretrained $LEJ \
    --stage1-ctc-behaviours AS $RCP $ND --dropout 0.1
better() {   # prints "d01" if dropout 0.1 has the lower val PER
  python - "$1" <<'PYEOF'
import glob, json, sys
t = sys.argv[1]
def per(pat):
    f = sorted(glob.glob(f"checkpoints/{pat}/val_results.json"))
    return json.load(open(f[-1]))["per"] if f else float("inf")
a = per(f"ft_i6v_cell?_{t}_kunzsplit_ms2_heldout_do0.4_s42_*[0-9]")
b = per(f"ft_i6v_cell?_{t}_d01_kunzsplit_ms2_heldout_do0.1_s42_*[0-9]")
print("d01" if b < a else "")
PYEOF
}
for b in nd_lejepa; do   # 0.1 gave LeJEPA 61.3 vs 59.6, so the others were not run
  w=$(better $b)
  echo "$(date '+%F %T') dropout chosen on val for $b: $([ -n "$w" ] && echo 0.1 || echo 0.4)" >> logs/wm/commands.log
  if [ -n "$w" ]; then adapt_sup ${b}_d01; adapt_ssl ${b}_d01; fi
done
DO_LEJ=$([ -n "$(better nd_lejepa)" ] && echo 0.1 || echo 0.4)

# recurrent baseline, then the test set
ft nd_gru "ft_i6v_cellA_gru_nd_gru_kunzsplit_heldout_do0.4_s42_*[0-9]" --cell A $GRU $ND
adapt_sup nd_gru
bash scripts/offline/run_test_final.sh >> logs/wm/test_final.out 2>&1

# behaviour transfer, stage 1 (skipped if the smoke test fails)
TR=1
wait_gpu
if ! ls logs/tr/smoke_runs/*P3noIS*SMOKE* >/dev/null 2>&1; then
  if ! run python scripts/core/pretrain_jepa.py --region i6v --corpus P3noIS $PRE --epochs 1 --steps-per-epoch 3 --probe-every 1 \
        --skip-final --tag SMOKE > logs/tr/smoke_P3noIS.out 2>&1; then
    echo "$(date '+%F %T') smoke test failed: P3noIS; behaviour transfer skipped" >> logs/wm/commands.log; TR=0
  fi
  mkdir -p logs/tr/smoke_runs && mv checkpoints/jepa_*_SMOKE_* logs/tr/smoke_runs/ 2>/dev/null
fi
if [ $TR = 1 ]; then
  stage1 jepa_i6v_P3noIS_strat_tr_noIS tr_noIS --region i6v --corpus P3noIS --tag tr_noIS
fi

# LeJEPA + CTC anchor on attempted speech, fine-tuned like the supervised run. Scratch is scored again
# (--force) only to pair the bootstrap.
AOK=1
if ! ls logs/tr/smoke_runs/*SMOKE_anchor* >/dev/null 2>&1; then
  wait_gpu
  if ! run python scripts/core/pretrain_jepa.py --region i6v --corpus P3 $PRE --preset none --pred-depths "" --ctc-weight 1 \
        --ctc-behaviours AS --epochs 1 --steps-per-epoch 3 --probe-every 1 --skip-final --tag SMOKE_anchor \
        > logs/tr/smoke_anchor.out 2>&1; then
    echo "$(date '+%F %T') smoke test failed: LeJEPA + CTC anchor; skipped" >> logs/wm/commands.log; AOK=0
  fi
  mkdir -p logs/tr/smoke_runs && mv checkpoints/jepa_*_SMOKE_* logs/tr/smoke_runs/ 2>/dev/null
fi
if [ $AOK = 1 ]; then
  stage1 jepa_i6v_P3_strat_tr_anchor tr_anchor --region i6v --corpus P3 --preset none --pred-depths "" --ctc-weight 1 \
      --ctc-behaviours AS --tag tr_anchor
  da=$(latest jepa_i6v_P3_strat_tr_anchor)
  if [ -n "$da" ]; then
    ft nd_lejepa_ctc "ft_i6v_cellC_nd_lejepa_ctc_kunzsplit_ms2_heldout_do0.4_s42_*[0-9]" --cell C --pretrained "$da/last.pt" \
        --init-ctc-head --stage1-ctc-behaviours AS $RCP $ND
    adapt_sup nd_lejepa_ctc
    LEJ_KEEP=$LEJ; LEJ=$da/last.pt; adapt_ssl nd_lejepa_ctc; LEJ=$LEJ_KEEP
    ba=$(ls -td checkpoints/ft_i6v_cellC_nd_lejepa_ctc_kunzsplit_ms2_heldout_do0.4_s42_*[0-9] 2>/dev/null | head -1)
    bs=$(ls -td checkpoints/ft_i6v_cellA_nd_scratch_kunzsplit_ms2_heldout_do0.4_s42_*[0-9] 2>/dev/null | head -1)
    if [ -f "$ba/val_results.json" ] && [ ! -f logs/eval_kunz_test_anchor.json ]; then
      wait_gpu
      run python scripts/core/eval_kunz_protocol.py --split test --final --force --tasks 50word --reference scratch \
          --run "scratch=$bs" --run "lejepa_ctc=$ba" --out logs/eval_kunz_test_anchor.json > logs/wm/test_anchor.out 2>&1
    fi
  fi
fi

# behaviour transfer, stage 2
[ $TR = 1 ] && transfer jepa_i6v_P3noIS_strat_tr_noIS nd_lejepa_noIS

echo "$(date '+%F %T') all paper runs done" >> logs/wm/commands.log
