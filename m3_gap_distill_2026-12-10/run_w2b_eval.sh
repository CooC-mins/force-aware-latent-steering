#!/bin/bash
# run_w2b_eval.sh — W2b 四臂并行评估（80600–80699；逐 ep_seed 断点续跑）
set -u
cd /data/coding/dsrl
PY=/data/miniconda/envs/dsrl/bin/python
E=m3_gap_distill_2026-12-10/w2
mkdir -p $E/logs

$PY m3_gap_distill_2026-12-10/eval_w2b_distill.py --label ps1 > $E/logs/eval_ps1.log 2>&1 &
P1=$!
$PY m3_gap_distill_2026-12-10/eval_w2b_distill.py --label all141 > $E/logs/eval_all141.log 2>&1 &
P2=$!
$PY m2_steer_comply_2026-12-09/eval_m2_pilot.py --arm steer_comply --eval-seeds 80600-80699 \
  --ckpt m2_steer_comply_2026-12-09/ckpt_final_steer_comply.pt --train-seed 7101 --outdir $E \
  > $E/logs/eval_sc.log 2>&1 &
P3=$!
$PY run_phase0_gate.py --seed 1 --arm baseline --eval-seeds 80600-80699 --outdir $E \
  > $E/logs/eval_base.log 2>&1 &
P4=$!

FAIL=0
for P in $P1 $P2 $P3 $P4; do wait $P || FAIL=1; done
if [ $FAIL -eq 0 ]; then echo "W2B_EVAL_DONE"; else echo "W2B_SOME_FAILED"; exit 1; fi
