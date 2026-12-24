# 审计总结（audit_summary.md）

日期：2026-12-02 ｜ 执行：Kimi Code（云服务器本地只读审计）｜ 依据：执行单《5组实验数据审计与导出》
方法命名说明：历史名称"CBF"在本报告中统一为 **fixed_force_penalty**（固定权重力惩罚，alpha=0.001，F_max=400），不按 hard CBF 解释。

---

## 1. 10 个正式 run 的完成情况

| method | seed | run_id | status | 终止 num_timesteps | 最后 eval（Logging counter） | final success | 末端 checkpoint |
|---|---|---|---|---|---|---|---|
| baseline | 1 | 2026-11-17_21-11-19_1 | complete | **350000（140万底层步，比 seed2~5 多 4万）** | 1352004 | 0.845 | ft_policy_340000_steps.zip ✅ |
| fixed_force_penalty | 1 | 2026-11-20_14-02-47_1 | complete（短预算） | **252800（约101万底层步）** | 968004 | 0.865 | ft_policy_240000_steps.zip ✅ |
| baseline | 2 | 2026-11-22_14-47-33_2 | complete | 340000 | 1352004 | 0.810 | final.zip ✅ |
| fixed_force_penalty | 2 | 2026-11-22_23-12-12_2 | complete | 340000 | 1352004 | 0.910 | final.zip ✅ |
| baseline | 3 | 2026-11-26_23-26-53_3 | complete | 340000 | 1352004 | 0.865 | final.zip ✅ |
| fixed_force_penalty | 3 | 2026-11-26_23-53-53_3 | complete | 340000 | 1352004 | 0.875 | final.zip ✅ |
| baseline | 4 | 2026-11-28_17-44-40_4 | complete | 340000 | 1352004 | 0.920 | final.zip ✅ |
| fixed_force_penalty | 4 | 2026-11-28_18-01-50_4 | complete | 340000 | 1352004 | 0.930 | final.zip ✅ |
| baseline | 5 | 2026-11-30_11-18-07_5 | complete | 340000 | 1352004 | 0.840 | final.zip ✅ |
| fixed_force_penalty | 5 | 2026-11-30_11-36-48_5 | complete | 340000 | 1352004 | 0.865 | final.zip ✅ |

无缺失 run。另有 9 组预试/失败/中断 run 单独列于 `nonformal_runs.csv`，不计入正式结果（含 11-24 被 Pod 重建 kill 的 seed3 对、11-26 12:30 夭折对、冒烟 run、失败的空 buffer 续训实验等）。

## 2. seed 逐行进入主表的资格判定

| 行 | 96万节点(表A) | 135.2万节点(表B) | 理由 |
|---|---|---|---|
| baseline seed1 | ✅ 可进（0.790@968004，协议一致） | ⚠️ 可进但注意预算：该 run 终点 140万，135.2万是其途中点 | 96万节点与其余 run 同协议同预算；终点预算不同（350000 vs 340000） |
| ffp seed1 | ✅ 可进（0.865@968004，恰为其终点） | ❌ 不可进：训练止于 252800，最后 eval 在 96万节点，**没有** 135.2万 eval 点，也无 135.2万 之后的 checkpoint | 短预算特例 |
| seed2~5（两臂） | ✅ 全部可进 | ✅ 全部可进 | 同预算（340000）、同协议（n_envs=4/n_eval_envs=25/num_evals=200），唯一变量 seed |

**seed1 结论**：seed1 两臂存在可直接比较的共同预算 eval 点（96万节点），可进入 5-seed 主表（表A口径）；seed1 ffp 只能作为 96万节点成员，135.2万节点（表B）只能是 4-seed（seed2~5）。seed1 不是必须降级为历史预实验，但其 baseline 终点预算（140万）与 save_model_interval（5000）与 seed2~5 不同，已在 run_registry 标注。

## 3. 截图终值总表的核查

截图中 seed1 baseline 标注"0.865（历史 @101万步口径）"。**审计发现该数字来源混杂**：

- 0.865 实际出自 `logs/safety_compare_200ep.json`（2026-11-21 对 `final_policy.zip` 的独立 200ep 安全评估），而非训练日志；
- seed1 baseline 训练日志的终值是 **0.845@1352004**（140万预算终点前最后 eval），96万节点为 **0.790**；
- `@101万` 标签也不正确：101万是 **ffp seed1** 的训练预算（252800×4=1,011,200），不是 baseline seed1 的（140万）；
- 更关键：`final_policy.zip` **当前仅 123 字节**（mtime 2026-11-19 13:16，ZIP 结构完整但无法容纳模型权重，疑似保存不完整）。safety_compare 的 0.865 因此**无法用当前文件复现**。
- 截图 seed2~5 数字与训练日志逐行核对**全部一致**（含行号，见 eval_points.csv）。

结论：截图总表混用了不同来源与不同预算口径，seed1 行需要按本审计的表A/表B重新归位。

## 4. 主表候选结果（按预算分开，不混表）

### 表 A：共同约 96 万步节点（eval @ counter=968004 / num_timesteps=240000，全部 10 run 实测）

| seed | baseline | fixed_force_penalty | 差值(ffp−base) |
|---|---:|---:|---:|
| 1 | 0.790 | 0.865 | +0.075 |
| 2 | 0.705 | 0.850 | +0.145 |
| 3 | 0.800 | 0.890 | +0.090 |
| 4 | 0.810 | 0.875 | +0.065 |
| 5 | 0.880 | 0.825 | **−0.055** |
| **均值±std** | **0.797 ± 0.062** | **0.861 ± 0.025** | **+0.064（配对差值均值）** |

### 表 B：共同约 135.2 万步节点（eval @ counter=1352004 / num_timesteps=336000；ffp seed1 缺）

| seed | baseline | fixed_force_penalty | 差值 |
|---|---:|---:|---:|
| 1* | 0.845 | — | — |
| 2 | 0.810 | 0.910 | +0.100 |
| 3 | 0.865 | 0.875 | +0.010 |
| 4 | 0.920 | 0.930 | +0.010 |
| 5 | 0.840 | 0.865 | +0.025 |
| **均值±std（4-seed, seed2~5）** | **0.859 ± 0.041** | **0.895 ± 0.030** | **+0.036（配对差值均值）** |

\* baseline seed1 的 135.2万点为其 140万预算途中点，可作参考但与其余 run 的终点语义略有差异。

### 表 C：各 run 最终值（仅训练曲线参考，预算不一致）

baseline seed1：0.845@135.2万（终点140万）；ffp seed1：0.865@96.8万（终点101万）；其余 run：与表 B 相同（终点136万，最后 eval 135.2万）。

### 历史峰值（不进入主表）

baseline seed2 在 122.4万=0.880 后回落至 0.810；ffp seed5 在 116万=0.905 后回落至 0.865；baseline seed5 在 116万=0.885。按执行单要求，峰值不替代终值，此处仅记录。

## 5. 截图 seed2~5 均值复算与单 seed 贡献

- 复算（表B口径）：baseline = (0.810+0.865+0.920+0.840)/4 = **0.85875**；ffp = (0.910+0.875+0.930+0.865)/4 = **0.89500**；差值均值 = **+0.03625**。与截图"0.859/0.895/+0.036"一致。
- 单 seed 贡献：配对差值 seed2=+0.100、seed3=+0.010、seed4=+0.010、seed5=+0.025。**seed2 一个 seed 贡献了差值总和的 ~69%**；剔除 seed2 后（seed3~5）差值均值仅 +0.015。
- 96万节点（表A）配对差值：+0.075/+0.145/+0.090/+0.065/−0.055，均值+0.064，但 seed5 为负——方向一致性弱于表B。
- 按执行单要求：不做统计显著性与论文结论判断，仅陈述数字。

## 6. 配对数据与分析原料的现状

- **配对初始状态 bootstrap：不可用。** 评估初始状态不可复现（seed 在 `ObservationWrapperRobomimic.reset` 被静默丢弃，见 evaluation_protocol_audit.md F1），且 per-episode 明细 `not_logged`。只能做 seed 级配对差值（如表A/B），不能做任何初始状态配对或 episode 级 bootstrap。
- **力/超限率/干预率分析：部分可用。**
  - ffp seed2~5 训练日志含 `[CBF]` 计数行（仅 4 个训练 worker、每 20000 chunk 步一条，每 run 16 条）：violation 仅出现在训练早期（前 ~6~8万 chunk 步），单 worker 累计 total_violations ≤5（seed4 最多），其后全程为 0；force_mean 约 2~6，force_max 早期偶发超 400（最大 676.9）。
  - baseline 训练日志**无**任何力数据（无 instrumentation）。
  - seed1 两臂有 2026-11-21 的 `logs/safety_compare_200ep.json`（200ep：success/力分位数/violation），但其 baseline 侧的 checkpoint（final_policy.zip）已异常（见 §3）。
- **可直接复用的结果**：全部 214 个训练日志 eval 点（eval_points.csv，逐行带行号）；8 个 seed2~5 的 final.zip；10 个 96万 checkpoint（ft_policy_240000，seed1 两臂同址）；seed1 baseline 的 ft_policy_340000_steps.zip。

## 7. 需要重新评估 / 可能需要重训的清单

**只需加载 checkpoint 重新评估（无需重训）：**

1. baseline seed1 末端模型重新评估：用 `ft_policy_340000_steps.zip` 替代异常的 `final_policy.zip`，复跑 200ep 安全评估（success+力+violation）——当前 0.865 的来源不可复现。
2. seed2~5 的 8 个 final.zip 批量 200ep 安全评估（原手册 §8 计划）：success + 接触力 + violation，补齐主表安全维度。
3.（可选）ffp seed1 的 ft_policy_240000 与 baseline seed1 的 ft_policy_240000 同预算安全对比复评（现有 safety_compare 的 baseline 侧是 140万末端模型，与 cbf 侧 96万 checkpoint 不同预算）。

**若存在下列需求才可能需要重训：**

1. 若主表必须包含 ffp seed1 的 135.2万节点：checkpoint 不存在（最大 240000），只能按 seed2~5 协议从头重训一个新 run（成本 ~42h，且会成为第 6 个 seed 而非补 seed1）。
2. 若要 per-episode / 配对初始状态分析：现有日志不支持（not_logged + seed 丢失 bug），需修改 eval 代码（修复 F1：把顶层 seed 透传到 options）后重跑评估即可，**不必重训**——用现有 8 个 final.zip 做修复后的 eval 即可产出配对数据。

## 8. 审计附带发现（不影响主表数字，建议记录）

- F1：eval/train env 的 seed 在 wrapper 层被静默丢弃（`env_utils.py:73-77`），初始状态不可复现（已验证）。
- F2：Logging counter 的 init 偏移少乘 act_steps，低估 24000 底层步（`train_dsrl.py:181`）。
- F3：cbf_reward_wrapper docstring 声称不改 reward，实际加入 penalty（`cbf_reward_wrapper.py:8` vs `:54-55`）。
- F4：CBF wrapper 同时作用于 eval env，ffp run 的 eval reward 含 penalty 项（边缘影响，未量化）。
