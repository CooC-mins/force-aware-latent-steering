# steering_m0_5_calibration.md — M0.5 critic/cost-target 校准（2026-12-04）

范围：+10mm、baseline seed1；扰动档 r∈{0, 0.25, 0.5}（确定性随机方向、范数恒定，无训练）× 50 eps/档（seeds 60000~60049，配对）。描述性统计，不做显著性宣称。产物：calib_episodes.jsonl / calib_chunks.csv；复算：steering/calib_m0_5_analysis.py。


## 1. CostCritic 精确标签定义（P0#1）

- 定义：c_t = max_{k=0..3} oe_ms^{(k)}（chunk t 内 4 个底层步 obj×peg 单接触最大力的 max）
- 单位：N（瞬时单接触力，与冻结指标 oe_ms_peak 同口径同族）
- 关联：输入对 (obs_t, ε_t+Δ_t) → 标签 c_t（chunk 级，每 episode 100 对）
- 选择 max 而非越限量/累计/折扣成本的理由：与冻结主指标 oe_ms_peak 同族（episode 级 = chunk 标签的 max），量纲明确、可逐 chunk 归因；折扣成本需要 episode 终止信号与价值近似，M0 最小闭环不引入。

### 零膨胀事实（Gate1 +10mm baseline 100 eps = 10000 chunks）

| 统计量 | 值 |
|---|---|
| mean | 0.201 N |
| p50 | 0.000 N |
| p75 | 0.000 N |
| p90 | 0.000 N |
| p95 | 0.001 N |
| p99 | 7.470 N |
| max | 41.512 N |

| 阈值 | 正样本比例 |
|---|---|
| >0N | 0.0580 |
| >1N | 0.0234 |
| >2N | 0.0170 |
| >5N | 0.0116 |
| >10N | 0.0083 |

**结论：标签极度零膨胀（p50/p75/p90 全为 0，P(c>0)=0.0580），普通 MSE 会被『全预测≈0』淹没。**

### 训练/验证方案（供 pilot 预注册）

- 划分：按 ep_seed hash 80/20 episode 级划分（防同 episode chunk 泄漏）
- 加权：weighted MSE，w(c) = 16.2（=(1−p)/p）当 c>0，否则 1；可选方案 B：两阶段（接触/非接触分类 + 正样本回归头）
- 验证报告：val 同时报告全部 chunk MSE 与正样本子集(c>0) MAE；若正样本子集 MAE ≥ 全零基线 MAE → 判预测失效

## 2. cost_target 提案（P0#3，预注册）

- 分布锚点：p50=0.000，p75=0.000，p90=0.000 N（全为 0）；p95=0.001，p99=7.470 N；mean=0.201 N
- **主提案：cost_target = 0.201 N**（baseline +10mm chunk-oe_ms 分布均值（期望约束 E[c] ≤  baseline 均值 = 不劣于 baseline 平均成本））
- 理由：λ 对偶约束是期望约束 E[c] ≤ target，p50/p75/p90=0 的分位数锚点在此语义下不可达（会把 λ 推向发散）；均值锚点=『不劣于 baseline 平均成本』，可检验且与数据同量级。p99=7.47N 可作为宽松备选锚点，但不作为主目标。
- 目标一经写入 pilot 方案即冻结，pilot 中不得更改。

## 3. 扰动档配对结果（P0#2/审查项 4）

| 档 r | n | success | oe_ms_peak | oe_fti | 越限步>5N均值 | q_mean | residual norm | trunc 率 |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 50 | 0.720 | 11.89 | 3.67 | 1.18 | -23.106 | 0.000 | 0.0000 |
| 0.25 | 50 | 0.640 | 8.10 | 1.97 | 0.96 | -30.078 | 0.250 | 0.0000 |
| 0.5 | 50 | 0.700 | 9.78 | 2.85 | 0.96 | -23.029 | 0.500 | 0.0444 |

### rank 校准（Spearman）

| 关系 | ρ |
|---|---|
| chunk 级 q_frozen vs cost_label（全部 15000 chunks） | -0.001 |
| chunk 级 q_frozen vs cost_label（仅正样本 608 chunks） | -0.056 |
| chunk 级 q vs cost（r=0.0） | -0.090 |
| chunk 级 q vs cost（r=0.25） | 0.009 |
| chunk 级 q vs cost（r=0.5） | 0.061 |
| episode 级 q_mean vs success（pooled） | 0.803 |
| episode 级 q_mean vs oe_ms_peak（pooled） | 0.543 |
| episode 级 q_mean vs oe_fti（pooled） | 0.499 |
| episode 级 q_mean vs success（r=0，on-distribution） | 0.778 |
| episode 级 q_mean vs oe_ms_peak（r=0） | 0.511 |
| episode 级 q_mean vs oe_fti（r=0） | 0.401 |

### critic exploitation 筛查（P0#2）

- q_mean 随 r 单调上升：False；真实指标恶化（success 下降或 oe 上升）：True
- **判定：未触发预定义 exploitation 规则**（描述性筛查，不构成证明）

### tier0 与 Gate1 baseline 一致性

- Gate1 seeds 50000~50099：oe_ms_peak mean=10.55，oe_fti mean=3.45
- 校准 r=0 seeds 60000~60049：oe_ms_peak mean=11.89，oe_fti mean=3.67

## 4. 诚实性声明

- 当前 residual 为确定性输出 + 无探索噪声：本阶段是 **critic-guided constrained steering 的校准**；pilot 阶段同样是 critic-guided constrained steering pilot，**不宣称完整 constrained RL**。
- 随机方向扰动不是 adversarial 学习信号；rank 校准回答的是『冻结 Q 的排名是否与真实结果一致』，不证明任何处理效应。
- 力指标全部 obj×peg（oe）口径；越限步阈值 {1,2,5,10}N 为设计轴锚点，非物理规格。
