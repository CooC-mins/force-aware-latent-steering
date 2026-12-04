# Gate 1 v2 交接日志（HANDOFF）— 2026-12-03

> **给新对话的读者**：本文档是当前执行状态的唯一权威交接入口。读完本文即可无缝接手，无需翻历史会话。
> 持久路径：`/data/coding/dsrl/GATE1_V2_HANDOFF_2026-12-03.md`（`/data` 为 PVC，跨 Pod 重启保留）。

## 1. 当前正在运行什么

tmux 会话 `gate1_v2`（18:14:33 启动）执行 `bash gate1_chain_v2.sh`，全自动链条：

```
make_gate1_jobs.py → gate1_pilot_v2.py(PhaseA, 900 eps) → gate1_pilot_v2.py(PhaseB, 800 eps)
→ gate1_diagnostic.py → checksums_v2.sha256 → 停
```

- **PhaseA**（+10mm 紧条件，9 臂 × 100 eps，seeds 50000~50099）：
  baseline(v2 重跑，带首次成功记录)、ForceDamp@{5,10,21}N、ForceStop@{5,10,21}N、ContactFreeze、ContactDampHalf
- **PhaseB**（更紧条件网格，每条件 baseline + ContactFreeze ×100 eps）：
  x+15mm、x+20mm、+10mm 下刚度×2、刚度×4
- ckpt = baseline seed1 `ft_policy_240000`（96万底层步节点），单 seed pilot
- 18:38 快照：60/900 eps，ETA PhaseA ≈ 4.4h

## 2. 完成时间预估

| 阶段 | 规模 | 预计结束（北京时间） |
|---|---|---|
| PhaseA | 900 eps | ≈ 12-03 23:00 |
| PhaseB | 800 eps | ≈ 12-04 03:00~03:30 |
| 诊断汇总 + checksums | ~1 min | ≈ 12-04 03:35 |

**最早可查收时间：12-04 早上**。监控：`tail -f logs/gate1_chain_v2.log`（阶段事件）与 `logs/gate1_pilot_v2.log`（逐臂进度含 ETA 行）。

## 3. 这件事的意义

**科学问题**：论文主张「force-aware noise steering 比保守反应式制动更优」（工作名「Steer, Don't Brake」）。Gate 1 检验其**强动机**：「制动必然有害」（braking kills task performance）。

- 执行单 05 的 900 eps pilot 已显示：在 +10mm 紧条件下，阈值式 hard safety filter（ForceStop/ForceDamp@21~98N）对 success 和 obj×peg 插入力**均未造成可检测代价** → 强动机证据不足。
- **执行单 06（本次链条）是反驳性强化**：用更极端的制动（ContactFreeze＝obj×peg 一接触就冻结位姿，冒烟中把 success 打到 0，证明是"有效制动"positive control）、更低阈值（5/10N，接近"碰一下就刹车"）、更紧条件（更大偏移、更硬接触）主动寻找制动代价。
- **停止规则（执行单 §五）**：
  - 情况 A（强制动/更紧条件出现 CI 不跨 0 的一致代价）→ 动机成立，进 5-seed 正式 Gate 1，之后才讨论 steering；
  - 情况 B（仍无一致代价）→ 不再加难，判强动机不成立，论文主张转向更诚实的表述（如 steering 用于降低保守滤波的干预频率，或改为 fixed penalty/hard filter 的受控实证研究）；
  - 情况 C（力/成功率不降但首次成功时间变长）→ 制动代价体现在效率，主图用 success—completion time 权衡。
- **安全指标主线**：obj×peg（SquareNut×无名 peg geom）底层步接触力系列（ms_peak / sum_norms FTI×0.05s / contact_steps）。gripper×env 高能碰撞（max 1406.7N）是独立失效模式，只做诊断不混入主指标。

## 4. 链条产物（gate1_2026-12-03/）

| 文件 | 内容 |
|---|---|
| `pilot_v2_*.jsonl`（17 个） | 逐 episode：success_native、first_success_env_step/chunk、双口径干预率、steps 数组（10 字段：f_pre, oe_sum_post, oe_ms, ge_ms, intv, type, diff_norm, disp_mm, oe_normal, succ） |
| `gate1_pilot_diagnostic.md` | paired bootstrap CI（B=2000）、双口径干预率、首次成功时间配对分析、干预前后力变化（Δf）、无效触发率 |
| `gate1_positive_control_summary.md` | positive control + 低阈值 + 网格条件表 + **停止规则初步判定（A/B/C，单 seed 描述性，需人工确认）** |
| `gate1_v2_compact.csv` | 全部组紧凑指标合并 |
| `checksums_v2.sha256` | 产物完整性清单 |
| `stiffness_params.json` | 刚度缩放原始默认值与缩放后参数（solref timeconst/stiff ≈ 接触变硬代理） |

注意：冒烟自检时诊断 md 曾被**部分数据**覆盖过一次（当时显示"情况 B 倾向"为占位输出），链条结束时会用完整 1700 eps 重跑覆盖，以最终版为准。

## 5. 接手后要做的验收清单（按序）

1. `grep -E "phaseA|phaseB|diag|ALL DONE" logs/gate1_chain_v2.log` — 确认 ALL DONE 且各 rc=0。
2. **17 组齐全**：`ls gate1_2026-12-03/pilot_v2_*.jsonl | wc -l` = 17，每文件 100 行。
3. **错误行 = 0**：`grep -l '"error"' gate1_2026-12-03/pilot_v2_*.jsonl` 应为空。
4. **init hash 配对**：同一 condition 下 arm 间相同 ep_seed 的 init_state_hash 必须一致（配对前提）。
5. 读 `gate1_positive_control_summary.md` §3 初步判定，**人工确认** A/B/C 后向用户汇报并暂停，不自动进 5-seed 或 steering。
6. 冒烟产物（jobs_smoke.json、pilot_episodes_smoke_*.jsonl）保留在目录中，不删。

## 6. 红线（产出措辞必须遵守）

- gripper×peg/table 碰撞 ≠ 插入接触力，严禁混解；
- contact_steps 下降不得单独解释为"更安全"（与 success 强耦合）；
- 不宣称 ffp（fixed_force_penalty）降低/提高插入接触力；
- 反应式阈值制动统称 **hard safety filter**，不得称 CBF（历史上的"CBF"= fixed_force_penalty 训练惩罚）；
- "没有观察到差异" ≠ "证明无差异"；paired bootstrap CI 跨 0 只是描述性辅助线，不做显著性宣称；
- 刚度条件只是接触变硬代理（solref timeconst 缩放），偏移是初始位姿偏移非实际配合间隙。

## 7. 关键环境备忘

- conda 解释器：`/data/miniconda/envs/dsrl/bin/python`（python 3.10）；GPU Tesla V100-SXM2-32GB
- 单 episode ≈ 19s（100 chunk 步=400 底层步）；episode 不提前终止（ignore_done=True）
- tmux 杀会话用 `tmux kill-session -t <name>`；**pkill 会匹配自身命令行自杀，禁用**
- runner 断点续评幂等：已完成 (arm,seed) 自动跳过，崩溃后重跑同一命令即可
- 阈值口径：21/39/50/98N 来自 baseline obj×peg 非零步分布 p90/p95/固定/p99（实验设计轴非物理规格）；5/10N 为执行单 06 新增低档位

## 8. Pod 重启/关机恢复（重要）

- **tmux 会话是进程态，关机/重启即消失**，链条随之终止；但所有产物都在 `/data`（PVC）持久，不丢。
- 重启后恢复链条（断点续评，幂等）：
  ```bash
  cd /data/coding/dsrl && tmux new-session -d -s gate1_v2 "bash gate1_chain_v2.sh"
  ```
  make_gate1_jobs.py 重新生成 jobs（幂等），runner 自动跳过已完成的 (arm,seed)，从断点继续。
- 若关机时链条已完成（logs/gate1_chain_v2.log 有 `ALL DONE`），无需恢复，直接验收 §5 清单。
- 关机定时务必设在链条结束之后（当前 ETA 明晨 02:00 前 + 缓冲 → 建议 ≥04:00）。

## 9. 持久性检查结论（2026-12-03 19:10 核验）

- 全部关键数据均在 `/data`：10 个 96万步 checkpoint（logs/robomimic-dsrl/*/checkpoint/ft_policy_240000_steps.zip，已数=10）、formal_reeval 2.4G、gate0/gate1 目录、logs 22G、conda 环境 /data/miniconda（8.9G）、本交接日志、科研日志补充。
- `/data` 磁盘用量 45G/146G（31%），余量充足。
- `/data` 之外无关键散落文件（仅 /root/.kimi 计划文件，临时盘，不需保留）。

## 10. 后续进展补记（2026-12-04）

- 链条 03:09:38 ALL DONE（各阶段 rc=0）；§5 验收清单全部通过（17×100 eps、错误行=0、init hash 配对 OK、checksums 全 OK）。
- **用户人工判定：Case B（现实阈值档）**。ContactFreeze 仅作阳性对照（检测灵敏度证据），不触发 Case A；结论措辞=「未检测到可辨识代价」，非「证明无害」。原汇总 §3 的自动初步判定（A 倾向）作废。
- 离线补查完成，产物：`gate1_2026-12-03/gate1_stop_rule_adjudication.md`（判定全文）+ `gate1_sx_audit.py`（可复算脚本）。要点：
  - **力有效性审计**：6 个现实阈值档的 Δoe_ms_peak/Δoe_fti/Δ越限步 CI 全部跨 0，越限步点估计多为正 → 现实阈值档「近似中性」，不能包装成有效安全方案；steering 动机转为「主动约束与更少反应式干预」。
  - **刚度网格补查**：`gate1_diagnostic.py` GROUPS 文件名 bug（`+10s2` vs 实际 `+10sx2`）导致 sx2/sx4 被静默跳过，已修复（仅文件名映射）。补算结果见判定文档附录。
  - **数据空白**：PhaseB 刚度网格仅有 baseline+ContactFreeze 两臂，**无现实阈值档数据**；现实档 Case B 仅由 +10mm 支撑，补网格需新增评估运行（未启动）。
- 下一步（待用户指示）：steering 最小实现与 pilot；不启动 5-seed hard-filter 实验。
