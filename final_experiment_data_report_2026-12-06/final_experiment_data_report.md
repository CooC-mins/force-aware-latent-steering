# 全项目实验数据报告（2026-12-06）

> 编制范围：只读盘点 + 离线复算 + 表格绘图，基于服务器已归档的代码、配置、原始日志、逐 episode 结果与既有分析报告。**本报告不含任何新训练、新 rollout、新 checkpoint 评估或新随机种子。** 缺数据的字段统一标 `not_logged` / `not_run` / `not_evaluated`，复算与冻结值不一致处只记录、不自行改值（见 §11）。
>
> 配套产物：`run_registry.csv`、`data_dictionary.md`、`data_source_manifest.csv`、`recompute_checks.md`、`claim_evidence_matrix.csv`、`tables/`（16 个 CSV）、`figures/`（9 图 + 图数据 CSV）、`checksums.sha256`。
>
> Δ 方向全文统一为 `method − baseline`。success 变化同时给小数与百分点（pp）。力单位：FTI 为 N·s，peak 为 N。

---

## 0. 执行摘要（一页）

**原目标**：冻结 Diffusion Policy（DP），在 DDIM 初始噪声空间进行接触力约束 steering，并检验相对反应式滤波（Damp/Stop）的成功率与力指标收益。

**当前结果**：原定正方法目标尚未实现。

- 反应式滤波（Gate 1 A，5 policy seeds × 6 滤波臂 × 100 paired episodes）：主比较 Stop@21N 观察到小幅 success 下降（Δsuccess=−0.038，CI [−0.072,−0.004]，见 T05）；Damp@21N 未排除小幅代价（−0.032，CI [−0.068,+0.002]）；主比较两臂 oe_fti 均未检测到一致变化；除 Damp@21N 外五臂 oe_ms_peak CI 不跨 0（约 −0.9~−1.8N）。最终措辞不得写成"滤波无害"或"滤波一致有效"。
- 在线 steering（v1–v5 五个 pilot）：在当前任务、观测特征、MSE 标签与 pilot 预算下未检测到可复现的行为收益；D2 四模块离线诊断给出饱和（sat 0.80–0.99）、振荡（FTI 振幅 7.9–27.0）、约束梯度主导（Q/λC=0.046–0.564）、λ 机械积分器、点预测 critic 失效的失效链（T09/F07）。
- D2+ 鲁棒 critic 复核：Huber 四折 MAE ratio 全 <1（0.443–0.673）、pairwise ranking accuracy 中位 0.847，闸门 0 通过——修正了"MSE 下点预测不可靠"的过强表述，但**离线可学不等于 steering 行为有效**（T10/F08）。
- R1（离线冻结 critic ensemble + 固定 λ）：固定 2000 步预算下未通过预注册离线优化充分性检查（holdout C_pess ratio=0.859>0.8，仅降 14.1%），**行为效果未评估**（T11/F09）。

**当前主贡献**：①接触力测量与评估协议（cfrc_ext 覆盖率审计→接触分组→oe_fti/oe_ms_peak 安全指标冻结）；②Gate 1 A 全网格及干预转移分析；③D2 在线 steering 失效诊断；④D2+ 鲁棒 critic 复核。

**当前边界**：单 robomimic Square 任务、单 `+10mm` 偏移；MuJoCo 力仅用于同仿真体系内的相对比较；无实物验证；无形式化硬安全保证（历史名"CBF"实际是固定权重力惩罚；滤波为反应式 Damp/Stop）。

**实验状态**：实验执行已关闭（R1 按批准决策封箱，不开 R2）。本报告只整理已有数据。

## 1. 证据状态总表

| 阶段 | 证据状态 | 说明 |
|---|---|---|
| 测量审计 / 安全指标冻结（E0） | `completed_offline` | 覆盖率审计、接触分组、指标定义；无行为比较 |
| baseline / fixed force penalty 训练 | `completed_behavioral`（训练完成） | 10 个训练 run；训练日志 eval 因 F1 seed 丢弃 bug 不配对，不作正式结论 |
| 正式配对重评（formal_reeval_96w） | `completed_behavioral` | 2000 episodes / 1000 对；冻结 paired re-eval |
| Gate 1 pilot（v1+v2+PhaseB） | `completed_behavioral` | 单 seed 方案形成证据；不与 Gate 1 A 当两次独立复现 |
| Gate 1 A 校准 + 全网格 | `completed_behavioral` | 3500/3500 episodes；seed5 `calibration_out_of_range` 标记保留 |
| Gate 1 A 干预机制补充分析 | `exploratory_analysis` | 不作预注册因果结论 |
| M0 / M0.5 / D1 | `completed_offline` | 实现/校准/标签诊断；无 steering 训练 |
| 在线 steering v1–v5 | `completed_behavioral`（各触发停止规则） | 均为单 seed pilot，CI 宽；v3/v4a 同 eval seeds 非独立复现 |
| D2 离线失效诊断 | `completed_offline` | 结论限离线指标；模块④ suggestive |
| D2+ 鲁棒 critic 复核 | `completed_offline` | 闸门 0=pass；仅离线可学性 |
| **R1** | **`sanity_failed_behavior_not_run`** | 优化检查未通过，行为效果**未评估**；不是 `completed_behavioral`，也不是简单 `not_run` |

## 2. 统计与表格统一口径

- **四类数同现**：每个行为比较同时列 baseline 原值、方法原值、配对差值 Δ=method−baseline、95% CI 与配对数；success 同时给次数/总数与 pp 换算。
- **独立单位**：配对 episode（ffp 重评、Gate 1 A、steering pre/post）；LORO fold（D2/D2+）；bootstrap 重采样单位按各阶段冻结口径（ffp：分层 seed+episode，B=2000，rng=20261203；Gate 1 A：配对 episode 层，B=2000，rng=20261205；D2+ pairwise：B=1000）。同一 episode 的 100 chunks 不是相互独立样本；online iteration 是同一 run 的时间轴不是独立 seed；5 个 policy seeds 不是"总共只有 5 个样本"。
- **冻结主分析不另起口径**：Gate 1 A 的 all-5 配对分析始终是主分析，seed5 标记 `calibration_out_of_range`，seeds1–4 只作敏感性；不用 all-5 平均掩盖 seed2 异质性；不把多次"不显著"合并成"显著"；CI 跨 0 不写成"无效应/等效"；success 的 −5pp 非劣界只用于 success，不套到 FTI/peak。
- **seed 语义区分**：policy training seed（baseline/ffp 各 5 个独立策略）/ steering-critic training seed（v1–v5 同 torch_seed=0；R1 steering=7001、ensemble=101/202/303）/ eval episode seed 段（50000–50199 reeval；50000–50099 Gate1；60000–60099 steering eval；61000–61099 warmup；62000+ train v4a/v5；70000+ train v1–v3）/ bootstrap resample / online iteration。
- **表格机器可读**：本报告全部表格同时以 CSV 存于 `tables/`，由 `scripts/gen_tables.py` 从源文件生成，未手工填数；图与图数据 CSV 同目录存于 `figures/`。

---

## 3. 测量审计与安全指标形成（对应指南 §5.1）

**表：T02_contact_coverage.csv；图：F01_contact_diagram.png。**

1. **为什么 `cfrc_ext` 不能代表全部夹爪接触**：Gate 0 力审计（`gate0_2026-12-02/force_coverage.json`，300 步政策 rollout）显示现行 A 度量（对 `gripper0_eef/rightfinger/leftfinger` 3 个 body 的 `cfrc_ext[:3]` 逐分量取绝对值后向量相加再取欧氏范数）与全部 gripper0 接触逐接触范数和 G 的比值 **A/G=0.3863**（分子 A mean=2.5697N，分母 G mean=7.0472N；G>0 步占 30%；corr(A,G)=0.7973）。漏计原因：pad geom 挂在不在 A 列表内的 body（`gripper0_finger_joint*_tip`）上。即 **A 只捕捉到全部夹爪接触力的约 39%**。
2. **三接触组定义与量级**（`contactgroup_analysis.py` + `contact_pair_census_2026-12-02.csv`，57 个非零接触对）：
   - `gripper-object`：gripper0* × SquareNut_g0..g4；episode peak 中位 55.7N、p90 89.5N、max 227.4N（工具负荷伴随指标）。
   - `object-env`：obj × (peg ∪ env)。实测 SquareNut×table/floor/mount 在 2000 episodes 中零非零接触 → 该组 ≡ obj×peg；episode peak 中位 7.3N、p90 34.6N、max 217.6N；接触步数中位 4/400。
   - `other`：其余全部（gripper×peg、gripper×env/robot 等），只作诊断。最大力在此组：gripper0_hand×peg max=**1406.671N**、gripper×table max=1156.0N。MuJoCo 软接触与 `other` 高力只作诊断，主结论限定为同仿真体系内相对比较。
3. **主安全指标**：`object_env_fti`（逐步对 obj×peg 接触逐接触范数求和 `sum_norms`，episode 聚合 `fti=Σ sum_norms×DT`，DT=0.05s 控制步长内含 25 个物理 substep，单位 **N·s**）与 `object_env_ms_peak`（episode 内最大单接触范数，单位 **N**）。伴随指标 `object_env_sum_peak`、`object_env_contact_steps`（进程诊断）、`gripper_obj_peak`（工具负荷）。
4. **阈值来源**：21/39/50/98 N 来自 baseline obj×peg **非零接触步** sum_norms 分布的分位数（`contactgroup_stats.json → baseline_oe_quantiles`：p90=21.245、p95=38.865、p99=98.464；50 为固定整数介于 p95/p99）。**是实验分布设计轴，不是物理安全规格，不得解释为真实设备安全限。** 旧 250/300/350/400 阈值属旧 A/gripper 口径，不再用于 Gate 1。
5. **审计前后指标差异**：旧口径（A 度量、250–400N 阈值、向量求和 C/D 因挤压对消 ≈0 不可用）→ 新口径（逐接触范数、三接触组、oe 指标、21–98N 分布阈值）。F_max=400 标定来自 random action 100 rollouts per-ep max p95=393.4 的历史记录，与训练度量自洽但不再用于新指标。

## 4. Baseline 与固定力惩罚（对应指南 §5.2）

**表：T03_ffp_per_seed.csv、T03b_ffp_force_metrics.csv。**

### 4.1 训练过程（与正式评估分开）

- 10 个训练 run：baseline × seed1–5、fixed_force_penalty（历史名 `CBF`，**实际是固定权重力惩罚**：force_mag>400 时 `penalty=−0.001×(force_mag−400)²` 叠加 reward，不是形式化 hard CBF）× seed1–5。预算：baseline seed1 350000 num_timesteps（140 万底层步）、ffp seed1 252800（≈101 万，短预算）、seed2–5 均 340000（136 万底层步）。步数换算（`step_unit_audit.md`）：num_timesteps=4×n_calls；底层 env 步=4×num_timesteps；`ft_policy_240000_steps.zip`=96 万底层步=counter 968004。F2 发现：init 偏移 8004 系统性低估 24000 底层步（10 run 一致）。
- 训练日志 eval 成功率（共同 96 万节点，表 A）：baseline 均值 0.797±0.062 vs ffp 0.861±0.025，配对差均值 +0.064；135.2 万节点（表 B，ffp seed1 无此点）：0.859±0.041 vs 0.895±0.030。**禁止用历史峰值替代 final**（峰值：base s2 0.880、ffp s5 0.905 等仅作记录）。
- F1 发现：eval/train env 的 seed 在 `ObservationWrapperRobomimic.reset` 被静默丢弃 → 训练日志 eval 初始状态不可复现、baseline 与 ffp **不配对**。因此训练曲线与正式重评不混为同一证据，正式结论只使用冻结的 paired re-eval。
- checkpoint：全部 10 run 的共同 96 万节点 `ft_policy_240000_steps.zip`（SHA-256 逐条记录于 `formal_reeval_96w_2026-12-02/manifest.json`）；Gate 0 更正了 `final_policy.zip`「123B 异常」的误判（实测为 ft_policy_340000 逐字节副本）。
- walltime：ffp seed1 `time_elapsed=98533s`（≈27.4h）已记录；其余 run 未逐 run 摘录 → `not_logged`（checkpoint mtime 推界 seed2–5 约 39.7–42.3h）。训练执行时无 git → `resolved_commit=not_logged`。

### 4.2 正式配对重评（formal_reeval_96w_2026-12-02）

- **协议**：10 个共同 96 万 checkpoint × 200 paired episodes（eval seeds 50000–50199），共 **2000 episodes = 1000 配对**；配对键=(training_seed, ep_seed)，init_state_hash 配对 0 不一致（晨检）；deterministic=False（确定性只到初始状态，轨迹级因策略采样不配对）；完整 100 chunk 步无早停；completeness_report overall_ok=true（missing/dup/error=0）。
- **success（T03）**：逐 seed（n=200/格）baseline→ffp：s1 0.800→0.820（+0.020）、s2 0.670→0.835（+0.165）、s3 0.785→0.815（+0.030）、s4 0.830→0.840（+0.010）、s5 0.820→0.835（+0.015）。all-5：0.781±0.058（781/1000）→0.829±0.010（829/1000），**Δsuccess=+0.048（+4.8pp）**；seed 级 t CI [−0.0337,+0.1297]；分层 bootstrap 95% CI **[−0.001025,+0.115]**（B=2000，分层=seed 层+episode 层有放回重抽，percentile，rng=20261203）。
- **力指标（T03b，all-5 配对差 ffp−baseline）**：`object_env_fti` −4.377 N·s [−11.60,+2.21]；`object_env_ms_peak` +0.896 N [−2.04,+4.00]；`object_env_sum_peak` +0.762 N [−3.15,+5.05]；`gripper_obj_peak` +1.736 N [−1.52,+5.28]；`object_env_contact_steps` −9.233 [−16.89,−1.28]；旧口径 `old_sg_peak` +8.954 N [+1.29,+18.36]（由 gripper×env 碰撞驱动，**不能解释为插入力上升**）。oe 指标逐 seed 方向不一致（oe_sum_peak 差 s1..s5 = −1.73/+3.12/−4.97/−0.84/+8.23）。
- **结论（冻结措辞）**：固定惩罚 success 满足预设 −5pp 非劣边界（+0.048 > −0.05），**但不等于夹爪或 object-env 力一致改善**；oe peak/FTI 配对 CI 跨 0，尚无一致插入接触力安全收益。
- 注：`success_stratified_objpeg_2026-12-02.json` 与 `contactgroup_stats.json` 个别 bootstrap CI 有两次 bootstrap 执行的轻微差异（如 oe_fti all [−12.07,+2.10] vs [−11.60,+2.21]）；本报告以 `contactgroup_stats.json` 为准并逐表注明来源（§11 mismatch 记录）。

---

## 5. Gate 1 pilot 与 Gate 1 A 全网格（对应指南 §5.3）

**表：T04_gate1a_calibration.csv、T05_gate1a_all5_main.csv、T06_gate1a_21N_per_seed.csv；图：F02_forest_gate1a.png、F03_heatmap_21N.png。**

### 5.1 Gate 1 pilot（gate1_2026-12-03，单 seed 方案形成证据）

- 单 policy seed（seed1，共同 96 万 ckpt），每组 100 paired episodes（eval seeds 50000–50099），约 2600 episodes 总量（v1 组 9 臂：Damp/Stop@{21,39,50,98}+baseline；v2 组 9 臂：Damp/Stop@{5,10,21}+baseline+ContactFreeze 阳性对照+ContactDampHalf；PhaseB 4 条件 × 2 臂：+15/+20mm、刚度×2/×4，仅 baseline+ContactFreeze）。
- 结果要点：v1 组 baseline success=0.760、oe_ms_peak=10.4N、oe_fti=4.19 N·s；v2 组六现实档 Δsuccess CI 全跨 0，阳性对照 ContactFreeze Δsuccess=−0.190 [−0.300,−0.090]（证明流水线灵敏度）。人工判定 **Case B**：现实阈值档既无可辨识任务代价也无可辨识 episode 级力安全收益。pilot 校准：default 41/50=0.82、+10mm 36/50=0.72 → 按「首个 success∈[0.3,0.8]」规则选 +10mm。
- **pilot 只作方案形成的历史证据，不与 Gate 1 A 当作两次独立复现**；主报告以 Gate 1 A 为准。

### 5.2 校准与协议修订（T04）

- 归档校准只覆盖 seed2–5（各 50 episodes，eval seeds 50000–50049）：s2 30/50=0.60、s3 37/50=0.74、s4 39/50=0.78、**s5 42/50=0.84（超出预注册区间 [0.3,0.8]，标记 `calibration_out_of_range`，Wilson 95% CI [0.715,0.917]）**；`calibration_pass=false`。seed1 无本批校准记录（`not_logged`；参照值 0.72 来自 pilot 校准）。
- **PROTOCOL_AMENDMENT（先于结果落盘，时间戳 18:43，网格数据 18:53 起）**：①seed5 越界只写「点估计高于预注册上界，CI 覆盖上界」，不写「seed5 真实难度超区间」；②5 seeds 全保留、统一 +10mm，seed5 标记逐 seed 单列，不作异常值删除；③主分析固定 all-5（不得按结果改换集合）；④seeds1–4 敏感性分析（不替代 all-5）；⑤冻结主比较 Damp@21N/Stop@21N vs baseline；共同主要终点 Δsuccess（NI 界 −0.05）+ Δoe_fti（无等效界，CI 跨 0 只能写「未检测到一致变化」）；次要终点 Δoe_ms_peak、首次成功步、越限/干预，六档全报。**不得写成「原校准全部通过」或把 amendment 伪装成原预注册。**

### 5.3 全网格完整性

- **5 policy seeds × 7 臂（baseline、ForceDamp@{5,10,21}、ForceStop@{5,10,21}）× 100 paired episodes（eval seeds 50000–50099）= 3500 episodes**，error=0，逐 seed 配对 100/100×5，跨臂 init_state_hash 不一致 0 → complete=true。配对键=(policy_seed, eval_seed, init_state_hash)；calibration 段含于 baseline 臂前 50 eps（幂等续跑）。数据归档 commit `5922f98` + `0456e89`；checksums 39/39 一致（干预分析复核 data_files_all_match=true）。逐 lane walltime：s1 6585s / s2 6178s / s3 6071s / s4 6293s / s5 6171s（5-lane 并行）；GPU 型号 `not_logged`（cfg `device: cuda:0`）。

### 5.4 主结果（T05，all-5，n=500 对/臂；paired bootstrap B=2000，rng=20261205）

baseline 原值（复算自 episodes_s\*\_baseline.jsonl）：success=0.748、oe_fti=7.133 N·s、oe_ms_peak=9.130 N。

| 臂 | success | Δsuccess [95% CI] | oe_fti | Δoe_fti [CI] | oe_ms_peak | Δoe_ms_peak [CI] | Δ首次成功步 [CI] |
|---|---|---|---|---|---|---|---|
| Damp@5 | 0.732 | −0.016 [−0.052,+0.018] ◦ | 4.466 | −2.667 [−6.203,+0.205] ◦* | 7.358 | −1.772 [−2.597,−0.932] | −1.98 [−5.13,+0.60] |
| Damp@10 | 0.714 | −0.034 [−0.068,−0.002] ◦ | 5.513 | −1.620 [−5.153,+1.175] ◦* | 7.973 | −1.156 [−2.103,−0.211] | −1.17 [−3.90,+1.44] |
| **Damp@21** | 0.716 | **−0.032 [−0.068,+0.002]** | 8.824 | **+1.691 [−2.656,+6.025]** | 8.699 | −0.431 [−1.398,+0.576] | +2.66 [−1.36,+7.09] |
| Stop@5 | 0.720 | −0.028 [−0.064,+0.008] ◦ | 4.511 | −2.622 [−6.125,+0.173] ◦* | 8.028 | −1.102 [−1.992,−0.243] | +1.61 [−2.51,+5.56] |
| Stop@10 | 0.714 | −0.034 [−0.068,−0.002] ◦ | 3.879 | **−3.254 [−6.808,−0.668]** ◦*（CI 不跨 0） | 7.738 | −1.392 [−2.306,−0.515] | +1.13 [−2.02,+4.09] |
| **Stop@21** | 0.710 | **−0.038 [−0.072,−0.004]** | 5.813 | **−1.320 [−4.902,+1.768]** | 8.232 | −0.898 [−1.819,−0.009] | −2.96 [−6.71,+0.98] |

◦ = 来源为干预探索性重算（`intervention_results.json`，非冻结终点）；◦* = 本报告按冻结口径的探索性复算（`scripts/gen_tables.py`，B=2000 rng=20261205，同一管线逐位复现了冻结 T21 FTI）。**加粗** = 冻结主比较。**frozen anchors 逐点核对通过**：Damp@21N Δsuccess=−0.032 [−0.068,+0.002]、Δoe_fti=+1.69 [−2.66,+6.03]；Stop@21N Δsuccess=−0.038 [−0.072,−0.004]、Δoe_fti=−1.32 [−4.90,+1.77]。

要点：
- Δsuccess 主比较：Stop@21N 满足「观察到小幅下降」但 seeds1–4 为 −0.0475 [−0.0900,−0.0075]，seed2 异质性显著（见 5.5）；Damp@21N CI 未排除小幅代价（下限 −0.068 越过 −5pp NI 界 → 非劣判定 FAIL）。
- Δoe_fti：**只有 T21 两臂是冻结终点（均跨 0）**；T5/T10 四臂为探索性重算，其中 **Stop@10N CI 不跨 0（−3.254 [−6.808,−0.668]）**——因此「六档 FTI CI 全跨 0」的旧表述过强，本报告以「主比较两臂未检测到一致变化」为准（§11 mismatch #3）。
- Δoe_ms_peak：除 Damp@21N（−0.431，跨 0）外五臂 CI 不跨 0，约下降 0.9–1.8N；首次成功步六档 CI 全跨 0。
- **最终措辞不得写成「滤波无害」或「滤波一致有效」。**

### 5.5 21N 逐 seed（T06，n=100 对/格）

- Damp@21N Δsuccess：s1 −0.01 [−0.08,+0.06]、s2 −0.04 [−0.12,+0.04]、s3 −0.06 [−0.16,+0.04]、s4 −0.01 [−0.09,+0.07]、s5 −0.04 [−0.11,+0.03]（calibration_out_of_range）；seeds1–4 −0.0300 [−0.0700,+0.0125]。
- Stop@21N Δsuccess：s1 −0.04 [−0.11,+0.03]、**s2 −0.13 [−0.21,−0.05]**、s3 −0.02 [−0.11,+0.07]、s4 0.00 [−0.07,+0.08]、s5 0.00 [−0.05,+0.05]；seeds1–4 −0.0475 [−0.0900,−0.0075]。**Stop@21N seed2 为一致代价（anchor −0.13 [−0.21,−0.05] 核对通过）**，多数 seed 近似中性——不得用 all-5 平均掩盖 seed2 异质性。
- Δoe_fti 逐 seed（T06 完整）：Stop@21N s1=−11.47 [−24.67,−1.57] 不跨 0，其余逐 seed 均跨 0；方向不一致（Damp@21N s1 −9.04、s3 +6.83、s4 +5.80、s5 +1.80）。
- seed5 分层与 seeds1–4 敏感性只用于检验观察结果是否由 seed5 驱动，**不声称消除 ceiling risk**。

## 6. Gate 1 A 干预机制补充分析（对应指南 §5.4，`exploratory_analysis`，commit `d0ca3aa`）

**表：T07_intervention.csv、T07b_transitions.csv、T07c_decomposition.csv；图：F04_intervention_rates.png、F05_transition_decomp.png。**

1. **干预率（分子/分母）**：全步干预率（分母=5 seeds×100 eps×400 底层步=200000）：Damp@5 2879=1.440%、Damp@10 2124=1.062%、**Damp@21 1653=0.827%**、Stop@5 3106=1.553%、Stop@10 1315=0.657%、**Stop@21 859=0.429%**；episode 级（/500）：Damp@5 275=55.0%、Damp@10 217=43.4%、**Damp@21 140=28.0%**、Stop@5 287=57.4%、Stop@10 225=45.0%、**Stop@21 122=24.4%**。即全步 0.4–1.6% 干预率对应 episode 级 24–57%。每 episode 干预次数 p50/p90/max 与首次干预步 p50 见 T07。
2. **成功转移矩阵（n00/n01/n10/n11，all-5，N=500）**：Stop@21N **96/30/49/325**（净 −19，(n01−n10)/N=−0.0380=Δsuccess 恒等 ✓）；Damp@21N **92/34/50/324**（净 −16，−0.0320 ✓）；次要臂与逐 seed 全表见 T07b（16 项 Δsuccess 复核 vs 冻结 all_match=True）。
3. **按 filter 侧 I=0/I=1 分解**：Stop@21N：I0 n=378（88/19/33/238，净 −14）+ I1 n=122（8/11/16/87，净 −5）；**n10=49 中 I=0 为 33（67.3%）**。Damp@21N：I0 n=360（84/25/39/212，净 −14）+ I1 n=140（8/9/11/112，净 −2）；**n10=50 中 I=0 为 39（78.0%）**。seed2 Stop@21N：I0 净 −8 + I1 净 −5 = **−13**（anchor 核对通过）。条件比例（含 UNSTABLE 标记分母<30 者）见 T07c。
4. **结论边界**：只能说「**成功损失转移未集中于干预 episode**」（干预 episode 占比仅 24.4%/28.0%，而 n10 的 67.3%/78.0% 发生在无干预 episode）——**不能写「Stop 干预造成 3.8pp 下降」**。
5. **无干预层一致性**：I=0 配对中 b≠f 的数量（Damp@5 36、Damp@10 42、Damp@21 64、Stop@5 40、Stop@10 41、Stop@21 52）。日志无动作/状态轨迹哈希与 per-episode RNG 同步信息（deterministic=False）→ **I=0 不能作为严格反事实对照**。
6. **干预时机**：pre_first_oe_contact 档为 0/122、0/140——**结构性为空**（反应式 filter 触发条件 oe_sum_pre>T>0 蕴含接触已存在），非独立发现；缺失字段（首次接触专用字段、轨迹哈希、RNG 同步）明确列出，不手工补标签。

---

## 7. M0/M0.5、D1 与在线 steering v1–v5（对应指南 §5.5）

**表：T08_online_steering_runs.csv、T08b_iter_curves.csv；图：F06_iter_curves.png。**

### 7.1 版本演进总表

| run | 唯一主要结构变化 | iters | 停止原因 | 时长 | 证据状态 |
|---|---|---|---|---|---|
| M0 | 首个实现：ResidualSteering 23→128→128→28 末层零初始化 + CostCritic + AdaptiveLagrangian；DP/Q 冻结 | 0（未训练） | 仅 impl+tests+smoke | smoke 34.9s | `completed_offline` |
| M0.5 | 校准：r∈{0,0.25,0.5}×50 eps（seeds 60000–60049 配对），无训练 | n/a | n/a | 150 eps | `completed_offline` |
| D1 | 标签选择诊断：remaining oe_fti（V1）推荐；配对规则修复+回归测试 | n/a | n/a | 离线 | `completed_offline` |
| v1 | 首个闭环：chunk 即时成本标签 + weighted MSE(w=16.2) + λ 对 chunk cost 对偶（target 0.201） | 5 | `frozen_q_up_but_success_down(mid5)`（后查明为误触发） | 3450.0s | `completed_behavioral` |
| v2 | 标签→remaining oe_fti 精确标签；普通 MSE；λ 对 realized episode oe_fti 对偶（target 3.61） | 6 | `critic_val_worse_than_naive_x3(iter6)` | 3832.6s | 同上 |
| v3 | 唯一改动 trust_region 0.5→0.25 | 4 | 同上（iter4，更早） | 2766.7s | 同上 |
| v4a | 三改动 bundle：buffer cap800 FIFO + warmup critic（61000–61099，Δ=0）+ critic 固定 400 步/mb8192 + 终身冻结固定验证集 | 7 | 同上（iter7） | 5329.6s | 同上 |
| v5 | 唯一改动：独立 EMA network β=0.5（rollout/eval 用 EMA，raw 正常训练）；mid@5 升 100 paired | 5 | `critic_val_worse_than_naive_x3(iter5); paired_oe_ms_peak_worse(mid5,+1.777N)` | 4146.1s | 同上 |

### 7.2 M0/M0.5 关键数

- **DP 权重不变检查**：优化器两步后 DP state_dict 逐位不变（torch.equal），且 steering/critic 参数确实更新（M0 单测 5/5 PASS）；冻结链覆盖 actor/critic/critic_target/critic_noise 与 DiffusionEval。
- **chunk 标签零膨胀**（M0.5，+10mm baseline 10000 chunks）：mean=0.20141，p50/p75/p90=0.000，P(c>0)=0.0580，max=41.512 → 普通 MSE 会被全零预测淹没；加权 w=16.2=(1−p)/p；cost target 主提案 0.201N。
- **Q 与 success/力相关**：episode 级 q_mean vs success ρ=0.8034、vs oe_ms_peak ρ=0.5435、vs oe_fti ρ=0.4986（pooled 150 eps）；chunk 级 q_frozen vs 即时成本 ρ≈−0.001（基本无关）。
- **D1**：代理—精确一致性 ρ=0.9736（V1p proxy vs 精确 remaining fti，n=150）；标签变体早识别（chunk20 预测 vs 最终 episode oe_fti 的 ρ）：V1p=0.770 决定性领先 → 推荐 V1（remaining oe_fti）为唯一主改动；λ counterfactual：as-run（target 0.201）λ 恒≈1 约束不参与；若 target=3.61，iter2 起 λ 被推高（fti_first_exceed_iter=2）。

### 7.3 v1–v5 训练与配对结果

逐 iter 曲线（realized FTI、λ、critic ratio、sat）见 T08b/F06；pre/post 配对评估（post−pre，100 pairs，eval seeds 60000–60099，paired bootstrap B=2000）：

| run | Δsuccess [CI] | Δoe_ms_peak (N) [CI] | Δoe_fti (N·s) [CI] | Δq_mean [CI] |
|---|---|---|---|---|
| v1 | +0.030 [−0.050,+0.110] | −0.644 [−3.03,+1.53] | **+3.560 [−1.79,+12.10]（+99%）** | +3.356 [−3.21,+10.03] |
| v2 | −0.040 [−0.110,+0.030] | +0.134 [−2.295,+2.830] | **+3.950 [−1.593,+11.226]（+109.5%，触发 tail 线）** | −3.066 [−9.477,+3.732] |
| v3 | 0.000 [−0.070,+0.070] | −1.774 [−3.743,+0.144] | −1.220 [−3.757,+0.723]（−33.8%） | −0.315 [−5.568,+5.272] |
| v4a | −0.010 [−0.080,+0.060] | −1.531 [−3.466,+0.441] | −1.193 [−3.591,+0.385] | −0.324 [−6.402,+5.756] |
| v5 | −0.020 [−0.080,+0.040] | −0.833 [−2.822,+1.166] | +0.623 [−2.404,+3.686] | −3.159 [−8.149,+2.337] |

各版必须回答的问题（数据均在 T08/T08b）：

- **v1（Q exploitation 背景）**：λ 全程≈1（实测 chunk 成本均值≈target 0.201，约束临界不参与）；sat iter2–5 连续 0.88–0.93；iter5 停止规则误触发（Q 比较误用非配对均值，D1 已修复并加回归测试）；final Δoe_fti +99% 远超 +10% tail 线 → 第三类停止扩展。
- **v2（约束激活但闭环振荡）**：λ 序列 0.998→1.135→1.195→1.219→1.223→1.306（机械积分，D2-②复核）；realized FTI 3.42→17.26→9.61→6.08→4.00→11.86 剧烈振荡；critic ratio 0.889→0.990→0.967→1.041→1.096→1.167（iter4–6 连 3 次输 naive → 预注册停止）；mid5 改善方向被 iter6 单次批量更新反转（非单调跳变证据）；post Δq=−3.07 与 Δfti=+3.95 反向，非 frozen-Q exploitation 模式。
- **v3（trust region 减半是否足够）**：tr 0.25 后 iter2 spike 13.80 vs v2 17.26（仅 −20%）、振荡形态不变 → **步长假说排除**；norm_post p90 恒=0.2500（钉边界）；critic 失败更早（iter2 起连 3 次）；final 方向首次转正（success 保持、力指标点估计改善），但不稳定，**A 路径（换 trust region）关闭**。
- **v4a（数据与 critic bundle 是否改善）**：iter1–3 首次连 3 次 critic 赢 naive ≥10%（ratio 0.826/0.854/0.881）；**spike 与 critic 恶化时序**：iter1/iter4 spike 出现在 critic 跟踪仍强时，critic 衰减（iter5–7 ratio 1.034→1.138）在 iter4 spike 之后 → 振荡主通道=批量 steering 更新本身，critic 噪声不是必要条件；FTI 振幅 A=7.9475>5.2 严线；mid@5→final 再次非单调反转（Δfti −6.43→−1.19）；success 点估计 −0.010 但 CI 下限 −0.080 越过 −5pp → **禁写非劣成立**（100 seeds CI±7pp 证不了 5pp 非劣）。
- **v5（EMA 阻尼是否对症）**：raw/EMA 双范数均记录（ema_diff L2 1.05–1.31）；FTI 振幅 **A=27.0207** 高于 v3 10.4 / v4a 7.65——相对 v4a 明显恶化；critic ratio 0.847→1.389（iter3 起连 3 次输 naive）；final-vs-mid@5 反转判据双触发（Δfti +1.077>1N、Δsuccess −0.040<−3pp）；收尾措辞：**v5 只证明 β=0.5 这一实现不对症（且可能引入相位滞后），不代表所有阻尼无效**。
- **eval seeds 警示**：v3 与 v4a 的 pre_eval 文件**逐字节相同**（sha256=5ae4389e…）——「点估计方向复现转正」是在同一 eval seeds、同一 pre 数据上的**非独立描述性复现**；v5 pre 为同 seeds 重跑（SAC actor deterministic=False，3 episodes 漂移），且 v5 warmup 分布与 v4a 不同（warmup_fti 7.246 vs 3.317，同 seeds 不同数据），可能贡献 v5 critic 更早崩坏。
- **final checkpoint 原则**：上表全部为 final（停止时参数）的预注册配对结果；中间最佳点（如 v4a mid@5）只作曲线诊断，不替代 final。

## 8. D2 离线失效诊断（对应指南 §5.6，commit `1e30620`，elapsed 45.7s，CPU/GPU cuda:0）

**表：T09_d2_modules.csv；图：F07_d2_failure_chain.png。** 数据：仅 v2/v3/v4a/v5 buffer（v1 剔除，标签语义不同）。

1. **模块① 池化 critic 可学性（LORO 四折，MSE，5000 步，mb=8192，lr=3e-4）**：val run（train runs）= v2（v3,v4a,v5；100000/30000）ratio **1.1339** ρ 0.3718；v3（110000/20000）**1.0838** ρ 0.4130；v4a（85000/45000）**1.1035** ρ 0.3611；v5（95000/35000）**0.8920** ρ 0.4568。判据「4 折 ratio 全≤0.9 且 ρ 中位>0.3」→ 不可学：**3/4 折劣于 naive**，ρ 中位 0.3924。
2. **模块② λ 动力学**：更新公式逐位复核 Δλ=0.01·(fti−3.61)（max err ≤5e-7）→ **λ 是带噪 fti 的机械积分器**；50ep 均值噪声/偏差比 1.3960/1.7462/1.7341/1.6379（v2/v3/v4a/v5）；λ lag1 自相关 0.50–0.86（趋势型）vs fti lag1 多为负（交替振荡）；互相关无 k>0 强正峰 → **未证实独立相位源**（n=4–7，描述性）。
3. **模块③ 目标梯度尺度**（冻结双 Q，n=4096/run）：|∇(−Q)|/|∇(λ·C)| = v2 0.2733、v3 0.3265、v4a 0.5638、v5 0.0461（精确范围 0.046–0.564，全≤10 → 「约束从未咬住」假设被拒，**约束梯度主导**）；norm_pre p50≈tr、超 tr 占比 0.66–0.82、sat 0.80–0.99 → steering 输出长期顶在 trust-region 边界。
4. **模块④ 参数—结果映射**：n=22 点，Spearman ρ=0.0062、R²=0.0054、sign match=0.5000 → **映射被噪声淹没**；**无逐 iter 参数快照、使用代理（Δnorm_out / v5 Δ|θ|），只是 suggestive，不作唯一承重证据**。
5. **失效链（F07）**：MSE critic 不可学（3/4 折 ratio>1）→ λ 机械积分器（噪声/偏差 1.396–1.746）→ 约束梯度主导+投影活跃（Q/λC 0.046–0.564，sat 0.80–0.99）→ 参数→结果映射淹没（n=22）。**结论限定为当前任务、观测特征、MSE 标签和 pilot 预算下的在线闭环失效，不能推广为所有 latent steering 不可行。**

## 9. D2+ 鲁棒 critic 复核（对应指南 §5.7，commit `4559697`，elapsed 128.3s）

**表：T10_d2plus_folds.csv；图：F08_d2plus_folds.png。** 逐折设置与 D2 完全一致（episode 数：v2=300、v3=200、v4a=450、v5=350）。

| 损失 | v2 | v3 | v4a | v5 | ρ 逐折 | ρ 中位 |
|---|---|---|---|---|---|---|
| MSE（引用 D2，未重跑） | 1.1339 | 1.0838 | 1.1035 | 0.8920 | 0.372/0.413/0.361/0.457 | 0.3924 |
| **Huber β=1.0** | **0.6733** | **0.5984** | **0.4430** | **0.6614** | 0.611/0.632/0.610/0.617 | 0.6139 |
| log-label（log1p） | 0.7457 | 0.6429 | 0.5261 | 0.7071 | 0.628/0.626/0.578/0.602 | 0.6144 |

- **pairwise ranking accuracy**（val 1e6 随机对、平局不计分母、B=1000）：Huber 逐折 0.8267/0.8561/0.8386/0.8560，**中位 0.8473，逐折 CI 最低下限 0.8257**；log-label 0.8361/0.8558/0.8190/0.8461，**中位 0.8411，最低下限 0.8180**。MSE 的 pairwise 不可得（D2 未存档 val 预测）→ `not_run`，闸门 0 不依赖 MSE。
- **闸门 0**（预注册写死）：Huber 或 log-label 满足 ①4 折 ratio 全<1 ②pairwise 中位≥0.60 ③逐折 CI 下限>0.5 → **pass**（两种鲁棒损失各自三条件全 True）。
- **其他形式**（quantile/winsorized 等）：未实现未训练 → `not_run`，本报告不补训练。预测方差/真实方差比字段不存在 → `not_logged`。
- **必须同时写**：D2+ 修正了「MSE 下点预测不可靠」的过强表述（点预测与排序信号在鲁棒损失下均可学），但**鲁棒 critic 离线可学不等于 steering 行为有效**。任务二（观测性 ‖Δ‖—标签杠杆诊断）：全池 ρ=0.0326，接近零——只作背景诊断，不参与闸门，也不用于声称「干预上限」或「无控制权限」。

---

## 10. R1：只报告优化检查，不补行为结论（对应指南 §5.8，commit `f752e89`）

**表：T11_r1_sanity.csv、T11b_r1_train_curve.csv；图：F09_r1_appendix.png（仅附录，标注 "OFFLINE SANITY ONLY — behavior not evaluated"）。**

状态头（写死）：

```text
gate0=pass
sanity=fail
ood_trigger=n/a
gate1_first=not_run
gate1_replication=not_run
```

- **配置**：池化 v2/v3/v4a/v5 buffer（**v1 剔除，显式确认样本数=0**；1300 episodes / 130000 chunks；标签=remaining oe_fti 精确标签）；critic ensemble=3× CostCritic(51→256→256→1) Huber β=1.0 原始 FTI 尺度、5000 步、mb=8192、lr=3e-4（继承 D2+ 固定预算），种子 101/202/303；C_pess=mean+1.0×population_std（原始 FTI 单位）；steering=ResidualSteering 零残差初始化、tr=0.25、固定 λ=1.15、β_norm=0.01、lr=3e-4（继承 v4a/M0）、全批量 n=104000、固定 2000 步、种子 7001；冻结 Q=min(Q1,Q2) of critic_noise（baseline seed1 共同 96 万 ckpt）；训练中 rollout 计数=0。train/holdout=episode 级 80/20、按 run 分层、seed=20261205（1040/260 episodes，无交集）。
- **泛化警示**：最终 critic ensemble 在全部合法池化数据（含 holdout episodes）上训练，**可能见过 holdout 标签**——holdout 只证明优化能推动既定目标，**不声称 critic 泛化**。
- **复现性**：训练中断续跑前后三成员 final loss 逐位一致（**2.803591 / 2.164177 / 2.638473**）。ensemble 池化 MAE=2.7757 vs naive=7.0336（ratio 0.3946）。
- **训练数据与曲线（T11b）**：objective 完整曲线首末 10% 均值 **23.8141 / 23.5196**（无 NaN/Inf）；train pess_mean 2.5461→2.1121；predicted Q −21.2466→−21.0877；Δ 范数 median=0.2500（=tr）、std=0.0471、max=0.2500；sat=0.9418。GPU timing：ensemble 31.9s + steering 1426.1s = 1464.7s；单测 6/6 与 smoke（含 2-episode 环境 smoke）记录齐全。
- **sanity 逐项（T11）**：

| # | 门槛 | 实测 | 判定 |
|---|---|---|---|
| 1 | 无 NaN/Inf；objective 末 10% 均值 < 首 10% 均值 | 23.8141 → 23.5196 | **pass** |
| 2 | holdout mean C_pess(Δ_final) ≤ 0.8×mean C_pess(Δ=0)，且两者均正 | 1.6793 → 1.4427，**ratio=0.859**（仅降 14.1%；两者均正 ✓） | **fail** |
| 3 | median‖Δ‖≥0.01、元素有限、std>1e-6、范数全在 tr 内 | median 0.2500、std 0.0471、max 0.2500 | **pass** |
| 4 | predicted Q / mu_C / sigma_C / C_pess 变化、Δ 范数分位数、sat 齐全 | ΔQ_pred=+0.1333；mu_C 1.3766→1.1689；sigma_C 0.3028→0.2738；sat=0.9418 | **pass** |

- **唯一结论**：固定 2000 步预算下未通过预注册离线优化充分性检查；**行为效果未评估，离线结构是否有效不可判**。sat=0.942、训练曲线未平台化仅作优化层描述，不构成延长预算或放宽门槛的理由（批准决策）。未执行 post-eval、R1-OOD、第二训练 seed；**本报告不含任何 R1 success/FTI/peak 行为表，也不把训练 objective 或 predicted cost 下降当作实际行为收益**。

## 11. 复算与完整性检查（对应指南 §8；详表 `recompute_checks.md` / `recompute_checks.json`）

**75 项核对：71 pass、4 mismatch、0 not_archived。**

### 11.1 数量与配对（全过）

- 固定力惩罚正式重评：5 seeds × 2 methods × 200 = **2000 episodes / 1000 对**（completeness overall_ok=true，missing/dup/error=0，init hash 0 不一致）。
- Gate 1 A：**3500/3500 episodes**，error=0，逐 seed 配对 100/100×5，跨臂 init hash 不一致 0，配对键唯一。
- 干预转移矩阵每臂 n00+n01+n10+n11=N ✓；(n01−n10)/N=Δsuccess 恒等（16 项 all_match）✓。
- D2/D2+ LORO train/val 无 run 交叉 ✓；episode/chunk 隔离符合原脚本 ✓。
- R1：v1=0 ✓；train/holdout（1040/260 episodes）无 episode 交集 ✓；训练中 rollout 计数=0 ✓。

### 11.2 四个 mismatch（只记录、不自行改值）

1. **ffp Δsuccess bootstrap CI 转录偏差**：指南/部分文档写 [−0.002,+0.114]；冻结文件 `contactgroup_stats.json` 原值 **[−0.001025,+0.115]**。处置：以冻结文件为准。另外 `success_stratified_objpeg_2026-12-02.json` 个别 boot CI 与 `contactgroup_stats.json` 存在两次 bootstrap 执行的轻微差异（如 oe_fti [−12.07,+2.10] vs [−11.60,+2.21]），报告逐表注明来源。
2. **「六档 FTI CI 全跨 0」表述过强**：归档冻结终点只有 T21 两臂 Δoe_fti（均跨 0 ✓）；T5/T10 四臂任何归档文件均不存在 FTI。commit `5922f98` 提交信息与部分执行单的笼统表述与归档不符。处置：主报告只写「主比较两臂未检测到一致变化」。
3. **复算 Stop@10N Δoe_fti=−3.2539 [−6.8078,−0.6682]，CI 不跨 0**（paired bootstrap B=2000 rng=20261205；同一管线逐位复现冻结 T21 FTI，方法学一致）。该值属探索性重算、非冻结终点；报告与图表以空心点/标注区分，不与冻结结果混排。
4. **校准覆盖范围**：指南称「seed1–5 各 50 episodes」；归档校准实际只有 seed2–5。seed1 参照值 0.72（36/50）来自 pilot 校准（`gate1_2026-12-03/calibration.json`），本批 `not_logged`。

### 11.3 其他 anchor 核对（全过，摘录）

- Gate 1 A：Damp@21N −0.032 [−0.068,+0.002] / +1.69 [−2.66,+6.03]；Stop@21N −0.038 [−0.072,−0.004] / −1.32 [−4.90,+1.77]；Stop@21N seed2 −0.13 [−0.21,−0.05]。
- 干预：859/200000=0.429%、122/500=24.4%、1653/200000=0.827%、140/500=28.0%、96/30/49/325、92/34/50/324、33/49=67.3%、39/50=78.0%、seed2 −13=−8+(−5)。
- D2：MSE ratio 1.134/1.084/1.104/0.892；ρ 0.372/0.413/0.361/0.457；噪声/偏差 1.396–1.746（呈报「1.4–1.75」为四舍五入）；Q/λC 0.0461–0.5638（呈报「0.05–0.56」）；n=22、ρ=0.0062、R²=0.0054、sign=0.5000。
- D2+：Huber 0.673/0.598/0.443/0.661；log 0.746/0.643/0.526/0.707；Huber median 0.847、最低下限 0.826；log median 0.841、最低下限 0.818；Gate 0=pass。
- R1：objective 23.8141/23.5196；C_pess 1.6793→1.4427、ratio 复算 1.4427/1.6793=0.8591≈0.859；median‖Δ‖=0.2500、std=0.0471、sat=0.942；ΔQ=+0.133；mu_C 1.377→1.169；sigma_C 0.303→0.274；三成员 loss 2.803591/2.164177/2.638473。
- 单位/方向/换算：Δ=method−baseline 全文统一；success 小数↔pp 抽查一致；FTI（N·s）/peak（N）单位与图例方向一致；无 NaN/Inf 静默删除（扫描通过），排除记录均列原因与数量。

## 12. 缺失信息与局限专章（对应指南 §9；每项注明影响哪个结论）

1. **单 robomimic Square 任务、单 +10mm 条件**：影响全部结论的外部效度。多 seed（5 个独立 policy seeds）只增强内部证据，不解决跨任务/跨平台泛化；「500 配对 episodes 解决泛化」禁止。PegInsertionSide、第二接触任务、完整间隙×刚度网格、实物验证均 `not_run`；Gate 1 PhaseB 只有 baseline+ContactFreeze 有数据，现实阈值档空白。
2. **MuJoCo 力只做相对比较**：影响所有力指标（oe_fti、oe_ms_peak、gripper_obj_peak）结论的外推——不能据此声称真实系统绝对安全；21/39/50/98N 是分布设计轴不是物理安全限。
3. **形式化 CBF 硬兜底没有形成主结果**：历史名「CBF」实际是固定权重力惩罚（影响训练过程表述）；滤波为反应式 Damp/Stop；无形式化硬安全保证（影响摘要中「安全」措辞）。
4. **配对验证初始状态但动作采样噪声未同步**：影响反事实解释——无干预 episode（I=0 层存在 b≠f：Stop@21N 52/378）不是严格反事实；干预分解结论只能是观察性（影响 C06）。
5. **D2 模块④ 使用代理且 n=22**：只作提示性证据，不作唯一承重（影响 C07 的强度）。
6. **R1 行为未评估**：不能用于支持或否定离线 steering 行为效果（影响 C09 与摘要）；v3/v4a 同 eval seeds 的「方向转正」是非独立描述性复现（影响 §7 的强度）。
7. **训练日志 eval 的 F1 seed 丢弃 bug**：训练过程 eval 不配对，不能用作正式结论来源（影响 §4.1 的证据级别）。
8. **代码/数据归档与开源仍需整理**：本地 commit 不等于公开可复现；部分大体积原始 JSONL（formal_reeval episodes_*.jsonl ≈2.5GB、Gate 1 pilot 17 个 jsonl）未入 git（仅有 checksums），影响第三方独立复算路径。
9. **GPU 型号与 gpu_hours 全链路 not_logged**（仅 cfg `device: cuda:0` 与个别 walltime）：外部「314 GPU·h」数字无出处，成本汇总只能给逐项来源与缺失项。

## 13. 结论—证据矩阵摘要（完整 12 条见 `claim_evidence_matrix.csv`）

| claim_id | 结论（允许措辞） | 证据状态 | 主要证据 |
|---|---|---|---|
| C01 | cfrc_ext 覆盖不足（A/G≈0.386），需接触分组 | completed_offline | T02, F01 |
| C02 | 固定力惩罚 success 非劣（+0.048），力指标未一致改善 | completed_behavioral | T03, T03b |
| C03 | Stop@21N 配置下观察到小幅 success 下降 | completed_behavioral | T05, T06, F02, F03 |
| C04 | Damp@21N 未排除小幅 success 代价 | completed_behavioral | T05, T06 |
| C05 | 主比较两臂 FTI 未检测到一致变化；五臂 peak CI 不跨 0 | completed_behavioral | T05, F02 |
| C06 | 成功损失转移未集中于干预 episode | exploratory_analysis | T07 系列, F04, F05 |
| C07 | 在线 steering 当前设置下出现饱和、振荡、critic 失效链 | completed_offline | T08, T09, F06, F07 |
| C08 | D2+ 鲁棒损失下离线 critic 指标改善 | completed_offline | T10, F08 |
| C09 | R1 优化检查未通过，行为未评估 | sanity_failed_behavior_not_run | T11, T11b, F09（附录） |
| C10 | 单任务单偏移限制外部效度 | not_run（未验证项） | T01 |
| C11 | 无实物、无形式化硬安全、噪声未同步 | completed_behavioral | T02, T05, T07c |
| C12 | Gate 1 A amendment 透明化（seed5 区间外保留标记） | completed_behavioral | T04, T06, F03 |

## 14. 产物清单与复现

- `final_experiment_data_report.md`（本报告）、`data_dictionary.md`（字段/单位/分母/聚合层级/缺失字段）、`run_registry.csv`（43 行全 run 登记）、`tables/T01–T11b`（16 CSV）、`figures/F01–F09`（PNG + `_data.csv`）、`data_source_manifest.csv`（26 行：产物↔源文件↔commit↔checksum）、`recompute_checks.md` + `recompute_checks.json`（75 项）、`claim_evidence_matrix.csv`（12 条）、`checksums.sha256`。
- 生成脚本：`scripts/gen_tables.py`、`scripts/gen_figures.py`、`scripts/recompute_checks.py`、`scripts/gen_registry_and_docs.py`（解释器 `/data/miniconda/envs/dsrl/bin/python`，可重复运行，只读源归档）。
- 归档 commit：`final-data-report-2026-12-06`（tag，本地，不 push）。

## 15. 导读：导师最应先看哪些表（≤10 行）

1. **T05（六档 all-5 主结果）+ F02 森林图**：滤波的效果与代价一页看全，注意空心点=探索性重算。
2. **T06 + F03 热图**：21N 逐 seed 异质性（Stop@21N seed2=−0.13）。
3. **T07c + F05**：干预转移分解——成功损失 67–78% 在无干预 episode。
4. **T03/T03b**：固定力惩罚 success 非劣 vs 力指标 CI 跨 0 的对照。
5. **T10 + F08**：D2+ 鲁棒 critic 四折指标（闸门 0 通过的含义边界）。
6. **T09 + F07**：D2 失效链四条定量证据。
7. **T11**：R1 sanity 表——为什么行为评估从未发生。
8. **T01 + run_registry.csv**：全部实验的数据量与证据状态一表尽览。
9. **recompute_checks.md §3**：4 个 mismatch 是审阅时最该核对的诚实性声明。
10. **claim_evidence_matrix.csv**：每条结论的允许/禁止措辞，防止误引。

---

**报告结束。** 本报告让评审即使不看此前对话，也能区分：实验做了什么、数据有多少、统计怎么做、结果是什么、结论能说到哪里、哪些根本没有评估。
