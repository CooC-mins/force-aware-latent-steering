#!/bin/bash
# 收官 watcher（唯一允许的自动流程）：等 formal_reeval 结束 → 汇总 → 完整性检查 →
# 校验清单 → 轻量汇总包 → 确认 GPU 无残留进程 → 退出。绝不启动任何训练/新计算。
cd /data/coding/dsrl
PY=/data/miniconda/envs/dsrl/bin/python
OUT=formal_reeval_96w_2026-12-02
LOG=logs/finisher.log
echo "[finisher] watcher start $(date '+%F %T')" >> "$LOG"
while tmux has-session -t formal_reeval 2>/dev/null; do sleep 120; done
echo "[finisher] formal_reeval 会话结束 $(date '+%F %T')" >> "$LOG"

# 1) 汇总（驱动脚本已成功则不重跑）
if [ ! -s "$OUT/formal_summary.md" ]; then
  echo "[finisher] formal_summary.md 缺失，手动运行 summarize" >> "$LOG"
  $PY formal_reeval_summarize.py >> "$LOG" 2>&1
fi

# 2) 完整性检查
$PY - <<'EOF' >> "$LOG" 2>&1
import json
c = json.load(open('formal_reeval_96w_2026-12-02/completeness_report.json'))
print("[finisher] completeness overall_ok:", c['overall_ok'], "| error rows:", len(c['errors']))
for tag, v in c['files'].items():
    if not v['ok']:
        print("[finisher] NOT-OK:", tag, v)
EOF

# 3) 校验清单（输出目录全部文件）
(cd "$OUT" && find . -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum > checksums.sha256)
echo "[finisher] checksums done" >> "$LOG"

# 4) 轻量汇总包（不含 ~2.5GB 逐接触原始 episodes，原始数据保留在服务器）
tar czf formal_reeval_96w_summary_pack.tar.gz \
  "$OUT/formal_summary.md" "$OUT/success_table.csv" "$OUT/force_threshold_summary.csv" \
  "$OUT/compact_episodes.csv" "$OUT/compact_episodes.jsonl" "$OUT/completeness_report.json" \
  "$OUT/manifest.json" "$OUT/eval_seeds.json" "$OUT/run_meta.json" "$OUT/checksums.sha256" 2>>"$LOG"
echo "[finisher] summary pack: $(du -h formal_reeval_96w_summary_pack.tar.gz | cut -f1)" >> "$LOG"

# 5) GPU / 进程终态确认
sleep 20
{
  echo "=== nvidia-smi $(date '+%F %T')"
  nvidia-smi
  echo "=== python/train 进程"
  ps aux | grep -E "python|train_dsrl" | grep -v grep || echo "无"
  echo "=== tmux"
  tmux ls 2>&1 || true
} >> "$LOG"
echo "[finisher] DONE $(date '+%F %T')" >> "$LOG"
