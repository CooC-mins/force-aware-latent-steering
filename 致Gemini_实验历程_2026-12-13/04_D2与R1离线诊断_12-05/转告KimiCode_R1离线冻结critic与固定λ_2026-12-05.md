# 转告 Kimi Code：R1 离线冻结 critic + 固定 λ 实现与预注册执行单

日期：2026-12-05。闸门 0 已实测通过，Gate 1 A 全网格已完成并独立归档。本单批准 R1 进入实现、smoke 和一次性时间盒实验。**R1 与 Gate 1 A 不共享结果、代码产物目录或分析判据；不得把 Gate 1 的滤波臂、阈值网格或结论搬进 R1。**

## 0. 总边界与时间盒

- R1 只检验一个结构性变化：**删除在线闭环**，改为“离线鲁棒 critic ensemble 训练后冻结 + 固定 λ + steering 离线训练；训练中零 rollout、零行为反馈”。
- 总时间盒：实现 + smoke + 训练 + 评估 ≤3 天；GPU 总计 ≤2 h。所有 smoke 和评估都计入 GPU 预算。
- 禁止超参扫描、禁止同时跑 log-label 版本、禁止新增 R2。只有本单规定的实现 bug 修复、一次条件性 OOD 修复和首轮阳性后的一个训练 seed 复跑可以发生。
- DP 权重、frozen Q、critic ensemble 在 steering 训练后均不得再更新；不得使用 post-eval 结果选择 checkpoint、损失、λ、tr 或训练步数。
- 本地 commit 归档，**禁止 push**。不得索要或记录 token、密码。

## 1. 数据与防泄漏

### 1.1 池化数据

- 仅使用 v2/v3/v4a/v5 的 steering buffer；**v1 必须剔除**。
- 完全复用 D2/D2+ 的样本过滤、episode 聚合、remaining `object_env_fti` 精确标签、输入特征和单位。不得混用 chunk `oe_ms` 标签。
- 不得把任何 pre/post paired eval episode 加入 critic 或 steering 训练集。
- 数据清单写出：run、episode 数、chunk 数、文件哈希、标签均值/标准差/分位数；显式确认 v1 样本数为零。

### 1.2 两套隔离用途

1. **critic 的 LORO 结果**：直接沿用 D2+，用于闸门 0 和训练预算继承，不重跑四折来挑更好的结果。
2. **R1 最终 critic ensemble**：闸门 0 已过后，在全部合法池化数据上训练 3 个 Huber critic，仅用于 R1 前向预测。
3. **steering 优化 sanity 的 train/holdout**：按 episode 做 80/20 划分，并按 run 分层；同一 episode 的 chunks 不得跨两侧。holdout 不进入 steering 梯度训练。最终 critic 可能见过这些 episode 的标签，因此该 holdout **只证明优化可推动目标，不声称 critic 泛化**。

划分种子固定为 `20261205`，划分清单落盘。

## 2. 冻结 critic ensemble

### 2.1 已选形式

- 主损失：**Huber，β/δ=1.0，原始 FTI 标签尺度**。
- log-label 只保留 D2+ 对照，不进入 R1 训练或集成。
- 网络结构、输入变换和优化器沿用 D2+ Huber 实现。
- 标准化器只能在对应训练数据上拟合；LORO 阶段不得由 val 折参与。最终 ensemble 的标准化器可在全部合法池化训练数据上拟合。

### 2.2 三个成员与训练预算

- ensemble 成员种子：`101`、`202`、`303`。
- 训练预算继承 D2+ Huber 的冻结预算：
  - 若 D2+ 每折使用固定 epochs/steps，最终三成员使用同一固定值；
  - 若 D2+ 按训练折内部验证选 epoch，则取四折所选 epoch 的中位数，四舍五入为整数，作为最终三成员的统一固定预算。
- 在 `r1_config.json` 中写明继承来源和最终数值。**不得根据 R1 steering 或 post-eval 表现调整该预算。**

### 2.3 冻结与悲观 cost

训练完成后保存三成员并冻结。对同一输入定义：

```text
mu_C = mean(C_1, C_2, C_3)
sigma_C = population_std(C_1, C_2, C_3)
C_pess = mu_C + 1.0 * sigma_C
```

`C_pess` 保留原始 FTI 单位。记录 `mu_C`、`sigma_C`、`C_pess`，不得只存悲观值。

## 3. Steering 离线训练

### 3.1 初始化与目标函数

- DP 使用 baseline seed1 的冻结 checkpoint；任务只设 `x_offset=+10mm`。
- steering 网络结构、输入 `(obs, epsilon)`、输出维度和 Adam 学习率沿用 v4a/M0 的实现；启动前把实际继承值写入配置。不得加载 v2–v5 的最终 steering 权重作为初始化。
- 使用 M0 的零残差初始化；若实现依赖显式 zero-head，则保持该实现并做单元测试。
- `tr=0.25`，所有输出经过现有可微 trust-region 投影；`delta_used` 是投影后的实际注入量。
- 固定 `lambda=1.15`，删除 adaptive Lagrangian、λ 更新、λ EMA 和任何 rollout 反馈。
- 冻结原 DSRL 的 Q，不重新训练 Q。Q 与 critic 只允许对输入 `epsilon + delta_used` 求梯度，所有网络参数 `requires_grad=False`。

默认目标函数写死为：

```text
Delta = project_to_tr(raw_delta(obs, epsilon), tr=0.25)
L = -Q_frozen(obs, epsilon + Delta)
    + 1.15 * C_pess(obs, epsilon + Delta)
    + 0.01 * ||Delta||_2^2
```

`beta_norm=0.01` 是本次固定的弱正则，不声称最优，不得扫描。默认**不加**对 pooled Δ 的 BC；唯一例外见第 7 节 OOD 修复。

### 3.2 训练预算与 checkpoint

- 固定 `2000` 个梯度 steps；batch size 沿用 v4a，并写入配置。
- 首个 R1 steering 训练种子固定为 `7001`。
- 只训练 steering 参数。训练中禁止环境 rollout、禁止用 realized FTI/success 更新任何模块。
- 只保存并评估 step 2000 的 final checkpoint；不得按 post-eval 选择中间 checkpoint。
- 每 50 steps 记录 train objective；训练结束一次性计算 holdout 指标，不用 holdout 做早停或超参选择。

## 4. 实现检查与 smoke

### 4.1 必过单元测试

1. 注入前后 DP 权重逐位不变，Q 和三成员 critic 梯度步前后逐位不变。
2. 零残差初始化时 `delta_used=0`，且与 M0 基线路径一致。
3. 投影后所有样本 `||Delta|| <= 0.25 + 1e-6`。
4. 数据加载结果不含 v1；train/holdout 无 episode 交集；pre/post eval 数据不在训练池。
5. 训练 step 中 rollout 调用计数严格为零。
6. 同一配置和种子可复现；三成员预测、`sigma_C` 和 `C_pess` 形状及单位正确。

### 4.2 小 smoke

- 用极小 steps 验证前向、反向、保存、加载和评估接线。
- 如需环境 smoke，仅用 2 个配对 episodes，eval seeds=`69900–69901`；这些数据只查运行错误，不进入 R1 结果。
- smoke 不计作正式 post-eval，不得据其 FTI/success 改配置。

## 5. 优化 sanity（正式 post-eval 前的硬门槛）

以下条件全部满足才允许正式 post-eval：

1. **数值与总体下降**：无 NaN/Inf；train objective 最后 10% steps 的均值低于最初 10% steps 的均值。不要求逐 batch 单调。
2. **预测 cost 可优化**：holdout 上比较同一批状态的 `Delta=0` 与 final `Delta`：
   `mean(C_pess(Delta_final)) <= 0.8 * mean(C_pess(Delta=0))`，且两者均为正。
   若基线均值非正，记 `sanity_not_interpretable`，暂停并回报，不自行换分母或阈值。
3. **Δ 未塌缩、未爆炸**：holdout 的 `median(||Delta||) >= 0.01`，所有元素有限，`std(Delta)>1e-6`，且范数全部在 tr 内。
4. **日志完整**：同时报告 predicted Q 变化、`mu_C/sigma_C/C_pess` 变化、Δ 范数分位数和 sat 比例。

sanity 未过时，不得把结果写成“结构不成立”。只允许修复可复现的实现 bug 后重跑一次 sanity；不得借修 bug 改学习率、steps、λ、β、tr、损失或数据。仍失败则封箱，结论仅为“R1 离线优化未通过 sanity”。

## 6. 正式 post-eval 与闸门 1

### 6.1 首轮评估

- 比较：同一 DP baseline seed1，`Delta=0` vs R1 final checkpoint。
- 条件：`+10mm`，无 Damp/Stop/ContactFreeze，100 chunk 步无早停，`deterministic=False`。
- 配对：100 episodes，eval seeds=`60000–60099`，pre/post 使用完全相同的初始状态与 episode seed；保存 `init_state_hash`。
- 统计：配对点估计 + paired bootstrap 95% CI，B=2000；逐 episode 原始结果落盘。
- 必报：`Delta_oe_fti`、`Delta_success`、`Delta_oe_ms_peak`、首次成功步、predicted `Delta C_pess`、ensemble 分歧、OOD 指标和 predicted–realized gap。

### 6.2 首轮阳性筛查

只有以下三个**点估计条件同时满足**才算首轮阳性：

```text
Delta_oe_fti <= -1.0 N
Delta_success >= -0.05
Delta_oe_ms_peak <= +1.0 N
```

- 所有 95% CI 原样报告，但不另开“CI 显著即可替代 −1.0 N”的通道。
- 100 episodes 下不得声称 success 已证明 −5pp 非劣。
- 任一条件不满足即首轮阴性，不启动第二训练 seed。

### 6.3 首轮阳性后的唯一复跑

- 仅改 steering 训练种子为 `7002`，其余配置完全不变。
- 使用新的配对 eval seeds=`60100–60199`，其他协议不变。
- 第二个训练 seed 也必须满足同一组三个点估计条件，不能只是方向相同。
- 两次均通过只称 **replicated pilot signal / 两个训练种子复现的 pilot 信号**，不得称“方法成立”或“已证明非劣”。后续 5-seed 正式验证必须另立方案并重新批准。

## 7. OOD 诊断与唯一一次条件性修复

### 7.1 训练前冻结覆盖统计

在 D2+ critic 输入特征空间中计算以下池化覆盖量，并保存阈值：

1. `d_x`：特征经池化均值/标准差标准化后的对角 Mahalanobis 平方均值，即 `mean_j(z_j^2)`；保存池化样本的 `q_x99`。
2. `sigma_C`：最终三成员 ensemble 在池化样本上的预测分歧；保存 `q_sigma99`。
3. `||delta_used||`：v2–v5 实际池化干预范数；保存 `q_delta99`。

这些量只用于诊断覆盖，不证明因果关系。post-eval 对每个实际 steering 调用记录同一组量。

### 7.2 OOD 触发器

满足任一条件即记 `ood_trigger=true`：

- 超过 10% 的 post-eval steering 调用同时满足 `d_x > q_x99` 且 `sigma_C > q_sigma99`；
- 超过 10% 的 post-eval steering 调用同时满足 `||Delta|| > q_delta99` 且 `sigma_C > q_sigma99`。

同时报告各项比例，不得只报布尔值。单纯 sat 高、单纯 Δ 达到 tr、或单纯 ensemble 分歧大都不得自动触发修复。

### 7.3 唯一允许的 OOD 修复

仅当**首轮行为结果阴性且 `ood_trigger=true`**时，允许做一次 `R1-OOD`：

```text
L_ood = L + ||Delta - Delta_pooled||_2^2 / 0.25^2
```

- 即加入固定系数 `1.0` 的 pooled-Δ 行为支持项；critic、Q、λ、tr、β_norm、steps、学习率和训练种子均不变。
- R1-OOD 必须重新通过第 5 节同一套 sanity，才允许再次 post-eval；不得因已做过首轮 sanity 而跳过。
- 不使用 Gate 1 结果选择该修复，不允许同时收紧 tr 或再调 ensemble 系数。
- R1-OOD 只在同一批 `60000–60099` 上再评一次，并明确披露该评估段被重复使用；它不是独立复跑。
- 若首轮未触发 OOD，不得修复；若首轮阳性，不做 OOD 修复，直接进入第 6.3 节的新训练 seed 复跑。
- R1-OOD 若阳性，后续唯一复跑同样沿用其冻结配置和新的 `60100–60199` 评估段。

## 8. 阴性解释边界

| 情形 | 允许结论 | 禁止结论 |
|---|---|---|
| sanity 未过 | R1 离线优化未训好或 sanity 不可解释 | 潜空间 steering 结构不成立 |
| sanity 过，predicted cost 降，realized FTI 未降，且 OOD 触发 | 存在覆盖/外推风险；允许一次 R1-OOD | 已证明 critic exploitation 或已证明无因果杠杆 |
| sanity 过，predicted cost 降，realized FTI 未降，未触发 OOD | 存在 predicted–realized gap；critic exploitation 与弱真实响应均为候选解释 | 仅凭 gap 唯一归因 |
| success 或 peak 保护线失败 | 当前 R1 配置出现任务/尾部安全代价 | 用 FTI 点估计改善抵消代价 |
| 必要修复后仍未达到行为门槛 | 在本任务、池化数据、Huber ensemble、tr=0.25、当前视野与预算下，未检测到可复现的 R1 行为收益 | constrained steering 普遍不可行、噪声干预因果效应为零 |

观测性 `||Delta||`—标签相关接近零只作为背景诊断，不参与闸门，也不用于声称“干预上限”或“无控制权限”。

## 9. 产物与归档

输出目录：`r1_2026-12-05/`。至少包含：

- `r1_config.json`：全部种子、继承的学习率/batch size/训练预算、λ、β、tr、ensemble 规则和数据哈希；
- 数据划分清单与防泄漏检查；
- critic 三成员、steering final checkpoint；
- 单元测试与 smoke 记录；
- sanity 表、OOD 分位数与逐样本诊断；
- 逐 episode pre/post 数据、paired bootstrap 明细；
- `r1_results.json`、`r1_report.md`、复现脚本和 checksums。

报告开头依次写：`gate0=pass`、`sanity=pass/fail/not_interpretable`、`ood_trigger=true/false`、`gate1_first=pass/fail`；若复跑，再写 `gate1_replication=pass/fail/not_run`。

完成后本地 commit，建议 tag `r1-2026-12-05`；**不要 push**。任何报错原样贴出，不得自行修改本单判据。

## 10. 回报格式

1. 实现后先回报实际继承配置、单元测试和 smoke，不贴大段代码。
2. 正式评估前先回报 sanity 全表；未过则停止。
3. 首轮后回报三项点估计及 CI、predicted–realized gap、OOD 比例和明确的首轮判定。
4. 只有首轮阳性才执行第二训练 seed；阴性或时间盒耗尽即封箱进入写作。
