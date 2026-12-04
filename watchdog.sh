#!/bin/bash
# watchdog.sh — DSRL 多 seed 训练看门狗（2026-11-26 新增）
#
# 每 60s 检查两条训练 lane 的 tmux 会话是否存活：
#   lane A: multiseed_a3 → baseline seed3~5（train_dsrl.py）
#   lane B: multiseed_b3 → CBF      seed3~5（train_dsrl_cbf.py）
# 若 lane 死亡且仍有未完成 seed（以 final.zip + hydra config 的 seed 号 +
# run 目录内训练日志文件名三者联合判定），30s 后幂等重启，只跑未完成 seed。
#
# 覆盖场景：训练崩溃 / OOM / 误杀进程（Pod 存活）。
# 不覆盖场景：Pod 整体重建（本脚本会同归于尽），见 MULTISEED_GUIDE §15。
#
# 启动方式：setsid nohup bash watchdog.sh >/dev/null 2>&1 < /dev/null &
# 状态查看：logs/watchdog_status.log（事件）、logs/watchdog_heartbeat.ts（心跳）

cd /data/coding/dsrl || exit 1
STATUS=logs/watchdog_status.log
HB=logs/watchdog_heartbeat.ts

log() { echo "[$(date '+%F %T')] $*" >> "$STATUS"; }

# 单实例保护（flock）
exec 9>logs/.watchdog.lock
flock -n 9 || { echo "[$(date '+%F %T')] watchdog 已在运行，退出重复实例" >> "$STATUS"; exit 1; }

# seed_done <训练日志文件名> <seed>
# 完成判据与 MULTISEED_GUIDE §6 一致：run 目录内存在 final.zip，
# 且 .hydra/config.yaml 的 seed 匹配，且目录内有对应 lane 的训练日志文件
#（用于区分同 seed 的 baseline 与 CBF run）。
seed_done() {
  local joblog="$1" seed="$2" f rd cfg
  for f in logs/robomimic-dsrl/*/*/checkpoint/final.zip; do
    [[ -f "$f" ]] || continue
    rd="${f%/checkpoint/final.zip}"
    cfg="$rd/.hydra/config.yaml"
    [[ -f "$cfg" && -f "$rd/$joblog" ]] || continue
    [[ "$(awk '/^seed:/ {print $2; exit}' "$cfg")" == "$seed" ]] && return 0
  done
  return 1
}

# check_lane <tmux会话> <v2模式> <训练日志文件名> <lane控制日志>
check_lane() {
  local sess="$1" mode="$2" joblog="$3" lanelog="$4"
  tmux has-session -t "$sess" 2>/dev/null && return 0

  local rem="" s
  for s in 3 4 5; do seed_done "$joblog" "$s" || rem="$rem $s"; done
  rem="${rem# }"
  if [[ -z "$rem" ]]; then
    log "$sess 不存在且 seed3~5 全部完成，无需动作"
    return 0
  fi

  log "WARN: $sess 已死亡，剩余 seed: $rem；30s 后重启（缓冲期内人工可抢先恢复）"
  sleep 30 9>&-
  if tmux has-session -t "$sess" 2>/dev/null; then
    log "$sess 已被外部恢复，取消自动重启"
    return 0
  fi
  tmux new -s "$sess" -d "bash run_multiseed_dual_v2.sh $mode $rem 2>&1 | tee -a $lanelog"
  log "OK: 已重启 $sess → run_multiseed_dual_v2.sh $mode $rem（日志: $lanelog）"
}

log "watchdog 启动 (PID $$)"
while true; do
  date '+%F %T' > "$HB"
  check_lane multiseed_a3 a3 train_dsrl.log     logs/multiseed_lane_a_auto.log
  check_lane multiseed_b3 b2 train_dsrl_cbf.log logs/multiseed_lane_b_auto.log
  sleep 60 9>&-
done
