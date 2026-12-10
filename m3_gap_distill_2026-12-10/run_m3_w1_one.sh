#!/bin/bash
# run_m3_w1_one.sh <train_seed> <eval_lo> <eval_hi>
# W1 单 run 包装：两臂串行训练（保护 4h wall-clock 预算语义），六臂并行评估
# （评估无预算约束；per-seed RNG 逐位确定，进程并发不改变结果——M1c 16-lane 先例）。
set -e
SEED=$1; LO=$2; HI=$3
D=m3_gap_distill_2026-12-10/w1/s${SEED}
E=m3_gap_distill_2026-12-10/w1/eval_s${SEED}
PY=/data/miniconda/envs/dsrl/bin/python
cd /data/coding/dsrl

$PY m2_steer_comply_2026-12-09/train_m2_pilot.py --arm steer_comply --train-seed $SEED --outdir $D
$PY m2_steer_comply_2026-12-09/train_m2_pilot.py --arm blind_steer --train-seed $SEED --outdir $D

# 并行评估（6 进程；逐 episode jsonl 按 ep_seed 去重，支持续跑）
$PY m2_steer_comply_2026-12-09/eval_m2_pilot.py --arm steer_comply --eval-seeds ${LO}-${HI} --ckpt $D/ckpt_final_steer_comply.pt --train-seed $SEED --outdir $E > $E.log_sc 2>&1 &
P1=$!
$PY m2_steer_comply_2026-12-09/eval_m2_pilot.py --arm blind_steer --eval-seeds ${LO}-${HI} --ckpt $D/ckpt_final_blind_steer.pt --train-seed $SEED --outdir $E > $E.log_blind 2>&1 &
P2=$!
PIDS=""
for ARM in baseline stop21 damp21 adm15; do
  $PY run_phase0_gate.py --seed 1 --arm $ARM --eval-seeds ${LO}-${HI} --outdir $E > $E.log_$ARM 2>&1 &
  PIDS="$PIDS $!"
done
FAIL=0
for P in $P1 $P2 $PIDS; do wait $P || FAIL=1; done
if [ $FAIL -ne 0 ]; then echo "EVAL_PARALLEL_SOME_FAILED seed=$SEED"; exit 1; fi
echo "RUN${SEED}_DONE"
