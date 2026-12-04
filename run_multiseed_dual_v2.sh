#!/bin/bash
set -eo pipefail
cd /data/coding/dsrl
source /data/miniconda/etc/profile.d/conda.sh
conda activate dsrl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MAX_SB3_STEPS=340000

cleanup_task_checkpoints() {
  local final_zip="$1"
  local label="$2"
  case "$final_zip" in
    logs/robomimic-dsrl/*/checkpoint/final.zip) ;;
    *) echo "[cleanup] SKIP $label: 非法 final 路径"; return 1 ;;
  esac
  local checkpoint_dir
  checkpoint_dir="$(dirname "$final_zip")"
  local keep_zip="$checkpoint_dir/ft_policy_240000_steps.zip"
  if [[ ! -s "$final_zip" || ! -s "$keep_zip" ]]; then
    echo "[cleanup] SKIP $label: final 或 240000 步 checkpoint 缺失"
    return 1
  fi
  if ! unzip -tqq "$final_zip" || ! unzip -tqq "$keep_zip"; then
    echo "[cleanup] SKIP $label: ZIP 完整性校验失败"
    return 1
  fi
  (
    cd "$checkpoint_dir"
    sha256sum final.zip ft_policy_240000_steps.zip > retained_sha256.txt
  )
  find "$checkpoint_dir" -maxdepth 1 -type f \
    -name 'ft_policy_*_steps.zip' \
    ! -name 'ft_policy_240000_steps.zip' \
    -print -delete
  echo "[cleanup] DONE $label: 保留 final 与 240000 步 checkpoint"
}

# 本任务的 Hydra 配置是 marker 之后最早创建的配置；其它并发任务的 final 不参与判断。
find_own_final() {
  local marker="$1"
  local expected_seed="$2"
  local config
  config=$(
    find logs/robomimic-dsrl -type f -path '*/.hydra/config.yaml' -newer "$marker" \
      -printf '%T@ %p\n' | sort -n | head -1 | cut -d' ' -f2-
  )
  [[ -n "$config" ]] || return 1
  local actual_seed
  actual_seed=$(awk '/^seed:/ {print $2; exit}' "$config")
  [[ "$actual_seed" == "$expected_seed" ]] || {
    echo "run seed 不匹配：期望 $expected_seed，实际 $actual_seed"
    return 1
  }
  local run_dir="${config%/.hydra/config.yaml}"
  printf '%s/checkpoint/final.zip\n' "$run_dir"
}

run_task() {
  local script="$1"
  local name="$2"
  local seed="$3"
  local logfile="logs/${name}_seed${seed}_$(date +%Y%m%d_%H%M).log"
  local marker
  marker=$(mktemp logs/.multiseed_v2_start.XXXXXX)
  echo "=== TASK: $name | SEED: $seed | $(date) ==="
  python "$script" \
    --config-path=cfg/robomimic \
    --config-name=dsrl_square.yaml \
    device=cuda:0 \
    use_wandb=False \
    env.n_envs=4 \
    env.n_eval_envs=25 \
    seed="$seed" \
    save_model_interval=20000 \
    2>&1 | tee "$logfile"
  local final_zip
  final_zip=$(find_own_final "$marker" "$seed")
  cleanup_task_checkpoints "$final_zip" "$name seed=$seed" 2>&1 | tee -a "$logfile"
  rm -f "$marker"
  echo "=== DONE: $name seed=$seed at $(date) ==="
  sleep 60
}

wait_for_current_baseline3() {
  local pid="$1"
  local final_zip="$2"
  local old_parent="$3"
  echo "=== WAIT: 保留当前 baseline seed3（PID=$pid），结束后接管 lane A2 ==="
  while true; do
    local state
    state=$(ps -o stat= -p "$pid" 2>/dev/null | awk '{print $1}' || true)
    [[ -z "$state" || "$state" == Z* ]] && break
    sleep 30
  done
  cleanup_task_checkpoints "$final_zip" "baseline seed=3" 2>&1 | tee -a logs/baseline_seed3_20261124_0627.log
  local parent_args
  parent_args=$(ps -o args= -p "$old_parent" || true)
  if [[ "$parent_args" == bash\ run_multiseed_dual.sh\ a* ]]; then
    kill -TERM "$old_parent"
    kill -CONT "$old_parent"
  elif [[ -n "$parent_args" ]]; then
    echo "旧调度器身份不匹配（$parent_args）；lane A2 停止"
    exit 1
  fi
  echo "=== DONE: 当前 baseline seed=3，旧 lane A 调度器已退出 ==="
}

mode="$1"
case "$mode" in
  a2)
    [[ $# -eq 4 ]] || { echo "用法: $0 a2 <当前PID> <当前final路径> <旧调度器PID>"; exit 2; }
    wait_for_current_baseline3 "$2" "$3" "$4"
    for seed in 4 5; do run_task train_dsrl.py baseline "$seed"; done
    ;;
  b2)
    seeds="${*:2}"
    [[ -z "$seeds" ]] && seeds="3 4 5"
    for seed in $seeds; do run_task train_dsrl_cbf.py cbf "$seed"; done
    ;;
  a3)
    seeds="${*:2}"
    [[ -z "$seeds" ]] && seeds="3 4 5"
    for seed in $seeds; do run_task train_dsrl.py baseline "$seed"; done
    ;;
  *)
    echo "用法: $0 a2 <当前PID> <当前final路径> <旧调度器PID> | $0 b2 [seeds...] | $0 a3 [seeds...]"
    exit 2
    ;;
esac

echo "=== ALL DONE $mode at $(date) ==="
