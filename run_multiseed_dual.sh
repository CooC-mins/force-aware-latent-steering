#!/bin/bash
set -eo pipefail
cd /data/coding/dsrl
source /data/miniconda/etc/profile.d/conda.sh
conda activate dsrl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MAX_SB3_STEPS=340000

# 仅清理明确指定且校验完整的 final；保留最终模型与 96 万底层步模型。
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
    echo "[cleanup] SKIP $label: final 或 240000 步 checkpoint 缺失，保留全部 checkpoint"
    return 1
  fi
  if ! unzip -tqq "$final_zip" || ! unzip -tqq "$keep_zip"; then
    echo "[cleanup] SKIP $label: ZIP 完整性校验失败，保留全部 checkpoint"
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

find_new_final() {
  local snapshot="$1"
  local destination="$2"
  find logs/robomimic-dsrl -type f -path '*/checkpoint/final.zip' | sort | \
    grep -Fxv -f "$snapshot" > "$destination" || true
}

run_task() {
  local script="$1"
  local name="$2"
  local seed="$3"
  local logfile="logs/${name}_seed${seed}_$(date +%Y%m%d_%H%M).log"
  local snapshot
  local final_list
  local final_matches=()
  snapshot=$(mktemp logs/.multiseed_finals_before.XXXXXX)
  final_list=$(mktemp logs/.multiseed_finals_after.XXXXXX)
  find logs/robomimic-dsrl -type f -path '*/checkpoint/final.zip' | sort > "$snapshot"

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

  find_new_final "$snapshot" "$final_list"
  mapfile -t final_matches < "$final_list"
  rm -f "$snapshot" "$final_list"
  if [[ "${#final_matches[@]}" -ne 1 ]]; then
    echo "任务 $name seed=$seed 的新 final.zip 数量=${#final_matches[@]}；lane 停止，保留现场"
    return 1
  fi
  cleanup_task_checkpoints "${final_matches[0]}" "$name seed=$seed" 2>&1 | tee -a "$logfile"
  echo "=== DONE: $name seed=$seed at $(date) ==="
  sleep 60
}

wait_for_current_baseline2() {
  local pid="$1"
  local final_zip="$2"
  local old_parent="$3"
  echo "=== WAIT: 保留当前 baseline seed2（PID=$pid），结束后接管 lane A ==="
  while true; do
    local state
    state=$(ps -o stat= -p "$pid" 2>/dev/null | awk '{print $1}' || true)
    if [[ -z "$state" || "$state" == Z* ]]; then
      break
    fi
    sleep 30
  done

  cleanup_task_checkpoints "$final_zip" "baseline seed=2" 2>&1 | tee -a logs/baseline_seed2_20261122_1447.log

  # 旧串行脚本处于 STOP；仅在确认身份后终止调度器，避免误杀其它进程。
  local parent_args
  parent_args=$(ps -o args= -p "$old_parent" || true)
  if [[ "$parent_args" == "bash run_multiseed_serial.sh" ]]; then
    kill -TERM "$old_parent"
    kill -CONT "$old_parent"
  elif [[ -n "$parent_args" ]]; then
    echo "旧调度器身份不匹配（$parent_args）；lane A 停止以防重复任务"
    exit 1
  fi
  echo "=== DONE: 当前 baseline seed=2，旧串行调度器已退出 ==="
}

lane="$1"
case "$lane" in
  a)
    [[ $# -eq 4 ]] || { echo "用法: $0 a <当前PID> <当前final路径> <旧调度器PID>"; exit 2; }
    wait_for_current_baseline2 "$2" "$3" "$4"
    for seed in 3 4 5; do run_task train_dsrl.py baseline "$seed"; done
    ;;
  b)
    [[ $# -eq 1 ]] || { echo "用法: $0 b"; exit 2; }
    for seed in 2 3 4 5; do run_task train_dsrl_cbf.py cbf "$seed"; done
    ;;
  *)
    echo "用法: $0 a <当前PID> <当前final路径> <旧调度器PID> | $0 b"
    exit 2
    ;;
esac

echo "=== ALL DONE lane $lane at $(date) ==="
