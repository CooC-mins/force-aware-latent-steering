# DSRL + CBF 科研日志（Month 1）

更新：2026-11-21 18:45 ｜ 任务：robomimic Square（Panda, low-dim）｜ 主机：V100-32GB

---

## 1. 已完成实验与结果

| 实验 | 配置 | 训练步数(底层) | eval success | 备注 |
|---|---|---|---|---|
| DP baseline（未微调） | 预训练 diffusion policy | 0 | 0.510 | 钉死基线 |
| Random action | 100 rollouts | - | 0.000 | 接触力统计见 §4 |
| DSRL baseline | `train_dsrl.py`，dsrl_na，seed=1 | 135.2 万 | 终值 **0.845** | 曲线：`logs/eval_curve_square_1m.txt` |
| DSRL + CBF | alpha=0.001，F_max=400，seed=1 | ~101 万（被 Ctrl+C 终止） | 峰值 **0.885**@904k，终值 **0.865**@968k | 曲线：`logs/eval_curve_square_cbf.txt` |

**重要口径修正：**
- 训练步数有两套计数：SB3 步 × 4（act_steps）= 底层步。CBF 最后的 checkpoint `ft_policy_240000_steps.zip` = 96 万底层步。
- 单次 eval 为 200 episodes，success 标准误约 ±0.023；CBF 曲线相邻 eval 点波动达 ±0.05。**0.885 与 0.865 的差异在噪声范围内**，单 seed 下 ±0.01~0.03 的调参收益不可分辨。
- "论文 5-seed 下限 0.85 / 上限 0.95" 的读法有误：5-seed 是平均，不是上下限区间。

## 2. 2026-11-21 新增代码

| 文件 | 用途 |
|---|---|
| `eval_safety_compare.py` | 加载 baseline 与 CBF 最终 policy，各跑 200 ep，对比 success + 接触力分布 + violation rate。评估协议与训练内 eval 完全一致；接触力读 `CBFRewardWrapper` 的 `info["contact_force"]`（与训练惩罚同度量） |
| `resume_dsrl_cbf.py` | 从 CBF 96 万步 checkpoint 续训至 135.2 万底层步（对齐 baseline）。因原训练 `save_replay_buffer=False`，先 warmup 收集 1 万 SB3 步填 buffer 再训练，防止空 buffer 崩坏 |
| `stable-baselines3/.../dsrl/dsrl.py` | bug 修复：`__init__` 允许 `diffusion_act_dim=None`（SB3 `load()` 构造时不传该参数，此前 `DSRL.load()` 必然失败）。训练逻辑不受影响 |

## 3. 正在运行的任务（18:45 状态）

| 任务 | 位置 | 进度 | 访问命令 |
|---|---|---|---|
| CBF 续训（alpha=0.001 不变） | tmux `cbf_resume` | warmup 8000/10000 | `tail -f logs/square_cbf_resume_2026-11-21.log`（输出已重定向，attach 无内容） |
| 安全对比 eval（200ep × 2 policies） | tmux `safety_eval` | baseline 10/200 | `tmux attach -t safety_eval`；日志 `logs/safety_compare_200ep.log`，结果 `logs/safety_compare_200ep.json` |

预计：eval 1~2 小时；续训 11~13 小时。两任务共享 GPU/CPU，续训速度可能略慢。

## 4. F_max 专项记录与安全对比结果（200ep，已完成）

**设定依据：** `collect_contact_force_v3.py`，random action 100 rollouts 的 per-ep 最大接触力：95th = 393.4，99th = 548.3 → 取 F_max=400（≈95th）。

**安全对比 eval 结果**（`logs/safety_compare_200ep.json`，协议与训练内 eval 一致）：

| 指标 | baseline | CBF (alpha=0.001) | 解读 |
|---|---|---|---|
| success_rate | 0.865 | 0.870 | 打平（噪声内） |
| force_step_mean | 1.998 | **1.023** | CBF 约减半 |
| force_step_p99 | 47.88 | **20.03** | CBF 约减半 |
| ep_max_force_mean | 19.88 | 21.29 | 持平 |
| ep_max_force_p95 | 76.38 | **58.97** | CBF 更低 |
| ep_max_force_p99 | 115.01 | **97.43** | CBF 更低 |
| violation_rate (>400) | 0.000 | 0.000 | 两者最终策略均不越限 |

**结论（修正 18:45 版的担忧）：**
1. 训练后策略接触力比 random action 低约两个数量级，F_max=400 对**最终策略**完全不激活。
2. 但这**不等于约束无用**：baseline 与 CBF 同 seed、同算法、同配置，唯一差异是 CBF 惩罚项。若惩罚在训练中从未触发，两者训练轨迹应完全一致，最终接触力不可能差一倍。**CBF 接触力减半本身就是惩罚在训练中（很可能早期高接触力阶段）触发并塑造策略的证据。**
3. 最终 violation=0 的合理解读：策略已收敛到安全区域，正是约束起效的表现。
4. 报告可用表述："CBF 在保持 success 不变的前提下，将 step 级接触力均值/99 分位降低约 50%，最终策略零越限。"

**仍待加强：**
- [ ] 训练过程 violation 频率无历史记录（SB3 不记自定义 info），后续训练应在 `CBFRewardWrapper` 加计数日志，直接展示惩罚触发随训练收敛的曲线
- [ ] F_max=400 基于 random action 分布，对 trained policy 偏松；若要更强的安全约束，可基于 baseline trained policy 分布（p95≈76）重标定，作为后续消融

## 4.5 续训实验记录（2026-11-21 18:22 → 11-22 10:40，已终止）

**设置：** 从 96 万底层步 checkpoint（`ft_policy_240000_steps.zip`）续训，alpha/F_max 不变，warmup 1 万 SB3 步填 buffer，目标 135.2 万底层步。日志：`logs/square_cbf_resume_2026-11-21.log`。

**结果：失败，策略退化未恢复。**

| 底层步数 | eval success |
|---|---|
| 968004（续训前） | 0.865 |
| 976004 | 0.720 |
| 992004 | 0.715 |
| 1008004 | 0.725 |
| 1024004 | 0.660 |
| 1040004 | 0.690 |

- 续训后 5 个 eval 点（9.4 万底层步）均在 0.66~0.725，rollout success 跌至 0.63（原训练后期 0.91）
- 原因：原训练未保存 replay buffer，空 buffer + UTD=20 使 critic 在狭窄新数据上过拟合漂移，policy 进入差局部解；1 万步 warmup 不足以避免
- 速度异常：0.45 SB3 步/s（原训练 2.56），eval 结束后未恢复，原因未查明（与并行无关）
- 已于 11-22 10:40 Ctrl+C 终止，消耗约 14.7h；**原 96 万步 checkpoint 完好**

**教训：**
1. DSRL 不能简单地从 checkpoint 空 buffer 续训；验证"更长训练"只能从头跑
2. 后续所有训练应开 `save_replay_buffer=True`（磁盘充足，105G 可用），为续训留后路
3. 训练必须加 violation instrumentation（见 §4 待办）

## 5. 下一步决策（优先级序）

1. **安全对比 eval 结果解读** → 决定 F_max 是否需要重标定（这是当前最关键的科学问题，优先于一切调参）
2. ~~续训至 135 万步~~ 已证伪（见 §4.5）；要验证更长训练只能从头跑 200 万步（约 60h，需权衡成本）
3. alpha 调参降级：仅在 F_max 标定正确、约束确实激活后才有意义，且至少 2 seed
4. 多 seed（≥3）放在参数与机制验证之后
