# contactgroup_analysis_2026-12-02.md — 接触组再分析与安全指标冻结

日期：2026-12-03 ｜ 数据：`formal_reeval_96w_2026-12-02/` 2000 条 episode 逐接触原始数据（离线后处理，无重跑、无训练）

分组规则与 geom 依据：`contact_geom_names.txt`；census：`contact_pair_census_2026-12-02.csv`（57 个非零接触对）；episode 指标：`formal_episode_metrics_contactgroups_2026-12-02.csv`。


## 1. contact pair census 主要发现

- **57 个非零接触对**。主导对是夹爪 pad/finger × SquareNut_g4（约 4 对合计 ~96 万非零底层步，占绝大部分接触记录）——夹持接触的力中位数 ~1.4~2.6N，p95 ~7~12N。
- **object-environment 组全部由 peg（无名 geom）× SquareNut 构成**：`SquareNut × table/floor/mount` 在 2000 条 episode 中**零非零接触**（诊断子组为空），故 object-environment ≡ obj×peg（插入接触），主指标不存在 table 接触混淆问题。
- **最大力不在螺母上，而在 gripper × 环境**：gripper0_hand × peg max=**1406.7N**、gripper × table max=1156.0N、gripper × robot 连杆 max=909.1N。这些是夹爪撞击装配结构/桌面的碰撞，属「other」组诊断项，但与安全相关，应在论文中作为独立失效模式报告。
- 夹爪双 pad 自碰（finger1_pad × finger2_pad，96 episodes，max 56N）属「other」。

## 2. gripper-object 与 object-environment 量级差异

- gripper-object episode peak：中位 55.7N，p90 89.5N，max 227.4N
- object-environment episode peak：中位 7.3N，p90 34.6N，max 217.6N
- object-environment 接触步数/episode：中位 4/400 步（多数 episode 与 peg 接触时间很短或为零）
- 量级：夹持负荷（gripper-object）显著大于插入接触（object-environment）约 4 倍（中位峰值口径），两组不可互相替代。


## 3. 两方法逐 seed 配对统计（ffp − baseline；分层 bootstrap=seed 层+episode 层，B=2000；另报 seed 级 t CI，n=5）

| 指标 | baseline | ffp | 配对差均值 | seed t 95%CI | 分层 boot 95%CI |
|---|---|---|---|---|---|
| success | 0.781 | 0.829 | +0.048 | [-0.03, +0.13] | [-0.00, +0.11] |
| gripper_obj_peak | 51.911 | 53.647 | +1.736 | [-2.45, +5.92] | [-1.52, +5.28] |
| gripper_obj_ms_peak | 15.152 | 15.781 | +0.629 | [-0.61, +1.87] | [-0.54, +1.70] |
| object_env_sum_peak | 13.462 | 14.224 | +0.762 | [-5.54, +7.06] | [-3.15, +5.05] |
| object_env_ms_peak | 8.348 | 9.244 | +0.896 | [-3.67, +5.47] | [-2.04, +4.00] |
| object_env_fti | 8.956 | 4.579 | -4.377 | [-13.79, +5.04] | [-11.60, +2.21] |
| object_env_peg_sum_peak | 13.462 | 14.224 | +0.762 | [-5.54, +7.06] | [-3.54, +4.95] |
| object_env_contact_steps | 24.339 | 15.106 | -9.233 | [-19.48, +1.01] | [-16.89, -1.28] |
| old_sg_peak | 57.814 | 66.768 | +8.954 | [-0.11, +18.02] | [+1.29, +18.36] |

object_env_sum_peak 逐 seed 配对差：s1=-1.73, s2=+3.12, s3=-4.97, s4=-0.84, s5=+8.23（5 个 seed 方向不一致：2 正 3 负）

**解读**：object-environment 各指标配对差的 95% CI（两种口径）均跨 0；success 差值 CI 也跨 0。旧 sum_norms_grip peak 差 +8.95N 的分层 boot CI 不跨 0，但该指标混杂了 gripper×peg/table/robot 碰撞（见 §1、§6），不能解释为插入力上升。object_env_contact_steps 差 −9.2 步（boot CI 不跨 0、t CI 跨 0），但该指标与成功率强相关（失败 episode 根本到不了 peg），不能单独作为安全证据。


## 4. 成功 / 失败 episode 分开的分布

| 方法 | 结局 | n | oe_peak 中位 | oe_peak p90 | go_peak 中位 |
|---|---|---|---|---|---|
| baseline | 成功 | 781 | 8.492 | 33.617 | 56.321 |
| baseline | 失败 | 219 | 0.0 | 42.654 | 43.308 |
| fixed_force_penalty | 成功 | 829 | 11.849 | 35.59 | 56.82 |
| fixed_force_penalty | 失败 | 171 | 0.0 | 22.044 | 38.879 |

失败 episode 的 oe_peak 中位数为 0（未接触 peg）——object-environment 指标与任务进程强耦合，跨方法比较时必须按结局分层或配对解读。


## 5. baseline object-environment 阈值分位数（非零接触步，step 级 sum_norms，N）

| p50 | p75 | p90 | p95 | p99 |
|---|---|---|---|---|
| 0.232 | 4.766 | 21.245 | 38.865 | 98.464 |

## 5b. 候选阈值敏感性（episode 越限率 = 任一步超阈值的 episode 比例；step 率=超阈值底层步比例）

| 阈值名 | 阈值(N) | base ep率 | ffp ep率 | base step率 | ffp step率 |
|---|---|---|---|---|---|
| q50 | 0.232 | 0.689 | 0.723 | 0.03044 | 0.01777 |
| q75 | 4.766 | 0.514 | 0.586 | 0.01521 | 0.01015 |
| q90 | 21.245 | 0.229 | 0.259 | 0.00609 | 0.00378 |
| q95 | 38.865 | 0.078 | 0.084 | 0.00304 | 0.00142 |
| q99 | 98.464 | 0.013 | 0.003 | 0.00061 | 0.00006 |
| f10 | 10.0 | 0.411 | 0.471 | 0.01115 | 0.00645 |
| f20 | 20.0 | 0.249 | 0.278 | 0.00655 | 0.00404 |
| f30 | 30.0 | 0.129 | 0.150 | 0.00408 | 0.00236 |
| f40 | 40.0 | 0.070 | 0.081 | 0.00295 | 0.00134 |
| f50 | 50.0 | 0.051 | 0.042 | 0.00244 | 0.00071 |


## 6. 与现有指标交叉验证

- 逐条 hash/success/长度 与原 compact CSV 比对: mismatch=0/2000
- object-environment 组混入 gripper 接触对: False（应为 False）
- gripper-object peak vs 旧 sum_norms_grip peak: 完全相等比例=0.9090, corr=0.4141, mean(go-sg)=-9.512, mean|diff|=9.512
- 差异来源：旧 `sum_norms_grip` 统计 gripper 与**任何**对象的接触（含 gripper×peg/table/robot 连杆等碰撞，单次可达数百~1406N）；新 gripper-object 仅含 gripper×SquareNut。90.9% 的 episode 两者逐点相等；不相等的 9.1% 正是发生夹爪撞环境的高力 episode（mean|diff|=9.5N，由尾部大碰撞主导，故 corr 只有 0.41）。

## 7. 推荐主安全指标

**推荐：`object_env_peg` 系列（obj×peg 底层步 sum_norms），主报告 peak + FTI + contact_steps 三个统计量。** 理由：
1. 本数据集中 object-environment ≡ obj×peg（无 table/floor/mount 混淆），语义干净，直接对应「螺母—孔壁/钉柱插入接触」；
2. 排除了夹持内力（gripper-object 挤压对消问题）与夹爪撞环境（属另一失效模式，单列诊断）；
3. sum_norms 口径与旧管线一致（范数求和），peak/FTI 分别刻画瞬态峰值与累积负荷。
同时保留 gripper-object（工具负荷）与 other 中的 gripper×env 大碰撞（独立安全诊断）作为伴随指标。


## 8. 推荐 Gate 1 候选阈值（基于 baseline obj×peg 非零步分布；仅为分布参考，非物理任务规格）

| 候选 | 数值(N) | 依据 |
|---|---|---|
| T1 | ~21 | baseline p90 |
| T2 | ~39 | baseline p95 |
| T3 | 50 | 固定整数值，介于 p95 与 p99 之间 |
| T4 | ~98 | baseline p99（尾部极端事件） |

建议 Gate 1 敏感性分析在 {p90, p95, 50, p99} ≈ {21, 39, 50, 98}N 四档上进行，不沿用旧 A/G 口径的 250/300/350/400（旧口径阈值在当前策略分布下几乎不触发）。


## 9. 目前只能诊断为「尚无一致安全收益」的结果（不能下结论项）

- ffp 在 object-environment peak/FTI 上的配对差 CI 跨 0 → **不能宣称**「固定惩罚降低/提高插入接触力」；
- 旧 gripper 口径的正差值由夹爪撞环境驱动，与插入安全无关 → 不能作为安全结论；
- contact_steps 的负差值与成功率纠缠（失败 episode 无 peg 接触）→ 需按结局分层后才能解读；
- 5 个训练 seed 下 seed 级 t CI 普遍比分层 boot CI 宽 → 训练稳定性结论应以 seed 级口径为准，当前 n=5 不足以支撑强结论。

*本报告仅作描述性分析与指标冻结建议，不构成方法优越性或统计显著性宣称。*
