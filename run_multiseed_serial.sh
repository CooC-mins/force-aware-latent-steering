#!/bin/bash
set -eo pipefail
cd /data/coding/dsrl
source /data/miniconda/etc/profile.d/conda.sh
conda activate dsrl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MAX_SB3_STEPS=340000

task_marker=""
trap 'if [[ -n "$task_marker" ]]; then rm -f "$task_marker"; fi' EXIT

# 仅在训练成功且本次运行目录可唯一定位时清理。
# 保留 final.zip（136 万底层步）和 ft_policy_240000_steps.zip（96 万底层步）。
cleanup_task_checkpoints() {
  local marker="$1"
  local label="$2"
  local final_matches=()
  mapfile -t final_matches < <(
    find logs/robomimic-dsrl -type f -path '*/checkpoint/final.zip' -newer "$marker"
  )

  if [[ "${#final_matches[@]}" -ne 1 ]]; then
    echo "[cleanup] SKIP $label: 本次 final.zip 数量=${#final_matches[@]}，保留全部 checkpoint"
    return 0
  fi

  local final_zip="${final_matches[0]}"
  local checkpoint_dir
  checkpoint_dir="$(dirname "$final_zip")"
  local keep_zip="$checkpoint_dir/ft_policy_240000_steps.zip"

  if [[ ! -s "$final_zip" || ! -s "$keep_zip" ]]; then
    echo "[cleanup] SKIP $label: final 或 240000 步 checkpoint 缺失，保留全部 checkpoint"
    return 0
  fi
  if ! unzip -tqq "$final_zip" || ! unzip -tqq "$keep_zip"; then
    echo "[cleanup] SKIP $label: ZIP 完整性校验失败，保留全部 checkpoint"
    return 0
  fi

  (
    cd "$checkpoint_dir"
    sha256sum final.zip ft_policy_240000_steps.zip > retained_sha256.txt
  )
  echo "[cleanup] $label: 校验通过，保留 final.zip 与 ft_policy_240000_steps.zip"
  find "$checkpoint_dir" -maxdepth 1 -type f \
    -name 'ft_policy_*_steps.zip' \
    ! -name 'ft_policy_240000_steps.zip' \
    -print -delete
  echo "[cleanup] DONE $label: 中间 checkpoint 已清理，日志/配置/TensorBoard 均保留"
}

tasks=(
  "train_dsrl.py:baseline:2"
  "train_dsrl.py:baseline:3"
  "train_dsrl.py:baseline:4"
  "train_dsrl.py:baseline:5"
  "train_dsrl_cbf.py:cbf:2"
  "train_dsrl_cbf.py:cbf:3"
  "train_dsrl_cbf.py:cbf:4"
  "train_dsrl_cbf.py:cbf:5"
)

echo "========================================"
echo "Multi-seed Serial Training"
echo "Tasks: ${#tasks[@]} | Start: $(date)"
echo "========================================"

for task in "${tasks[@]}"; do
  IFS=':' read -r script name seed <<< "$task"
  logfile="logs/${name}_seed${seed}_$(date +%Y%m%d_%H%M).log"
  echo ""
  echo "=== TASK: $name | SEED: $seed | $(date) ==="
  task_marker=$(mktemp logs/.multiseed_task_start.XXXXXX)
  
  python "$script" \
    --config-path=cfg/robomimic \
    --config-name=dsrl_square.yaml \
    device=cuda:0 \
    use_wandb=False \
    env.n_envs=4 \
    env.n_eval_envs=25 \
    seed=$seed \
    save_model_interval=20000 \
    2>&1 | tee "$logfile"

  cleanup_task_checkpoints "$task_marker" "$name seed=$seed" 2>&1 | tee -a "$logfile"
  rm -f "$task_marker"
  task_marker=""
  
  echo "=== DONE: $name seed=$seed at $(date) ==="
  sleep 60
done

echo ""
echo "=== ALL DONE at $(date) ==="
