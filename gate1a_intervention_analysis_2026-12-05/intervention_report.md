# Gate 1 A 配对干预机制补充分析报告

**标记：exploratory, paired episode-level analysis**。本报告为探索性补充分析，不追溯修改 Gate 1 A 冻结主结论；全程只陈述干预与转移的关联，不作因果归因。

- 日期：2026-12-05；执行单：转告KimiCode_Gate1A配对干预机制补充分析_2026-12-05.md
- 源目录：`/data/coding/dsrl/gate1_grid_a_2026-12-05`（只读）；源 commit：`5922f989c97d5de6b6cffba713f8f73d47a5cd73`（前缀 5922f98 核对：一致；读自 .git/HEAD，未调用 git 命令）
- 源 checksums：39/39 条目核对，数据文件（35 jsonl + grid_a_results.json）全部一致；非数据条目不一致：无
- 配对键：`(policy_seed, eval_seed, init_state_hash)`；bootstrap：paired percentile 95% CI，B=2000，rng seed=20261205，重采样单位 = 配对 episode（baseline 与 filter 不拆开抽样）。

## 1. Schema、配对完整性与 Δsuccess 复核

- episode 级字段（26 个）：`seed`, `arm`, `filter`, `threshold`, `ep_seed`, `dx_m`, `init_state_hash`, `success_native`, `first_success_env_step`, `first_success_chunk`, `oe_ms_peak`, `oe_sum_peak`, `oe_fti`, `contact_steps`, `ge_flag`, `ge_peak`, `n_intervened`, `intervention_rate_all`, `intervention_rate_contact`, `int_dnorm_mean`, `int_df_mean`, `int_ineffective_rate`, `exceed_steps`, `exceed_rate`, `n_steps`, `steps`
- 逐 step 元组（10 列）：`oe_sum_pre`, `oe_sum_post`, `oe_ms_post`, `ge_ms_post`, `intervened`, `type`, `diff_norm`, `eef_step_mm`, `oe_normal`, `succ_i`
- 配对完整性：3500/3500 episodes，每 seed 每臂 100 对，跨臂 init_state_hash 全部一致；重复/缺失/错配：无；错误行：0。
- 干预标记还原：step[4] flag 为权威字段，触发规则 oe_sum_pre > T（严格大于，gate1_filters.py）。全部 3000 个 filter episode 上无超界不一致；舍入边界样本（|pre−T|≤0.0005，日志 round 到 3 位小数的 artifact）：1 例（seed2 ForceStop_T5 ep50042 step140，pre=5.0 而 flag=1，与「原始力略大于 5、round 后等于 5」兼容）；n_intervened 与逐 step flag 求和 0 例不一致。
- 重算 Δsuccess 与冻结汇总逐点一致（Stop@21N / Damp@21N × 逐 seed / all-5 / seeds1–4 / seed5，共 16 项，all_match=True）；冻结 intervention_stats 全步口径与 episode_any 计数复核一致：True。T5/T10 臂无冻结 Δsuccess 参照，本报告数值为重算的探索性结果。

## 2. 全步口径 vs episode 级干预覆盖率（分子/分母全给）

| 臂 | 全步干预率（干预步/总步数） | episode 级 ≥1 次干预（episodes/500） | 每 episode 干预次数 p50/p90/max | 首次干预步 p50（I=1，n） |
| --- | --- | --- | --- | --- |
| ForceDamp_T5 | 1.440% (2879/200000) | 55.0% (275/500) | 1/8/252 | 105（n=275） |
| ForceDamp_T10 | 1.062% (2124/200000) | 43.4% (217/500) | 0/6/161 | 106（n=217） |
| ForceDamp_T21 | 0.827% (1653/200000) | 28.0% (140/500) | 0/3/229 | 108（n=140） |
| ForceStop_T5 | 1.553% (3106/200000) | 57.4% (287/500) | 2/12/242 | 106（n=287） |
| ForceStop_T10 | 0.657% (1315/200000) | 45.0% (225/500) | 0/5/98 | 107（n=225） |
| ForceStop_T21 | 0.429% (859/200000) | 24.4% (122/500) | 0/2/117 | 110（n=122） |

逐 seed 的 episode 级干预数（≥1 次干预的 episodes/100）：

| 臂 | s1 | s2 | s3 | s4 | s5 |
| --- | --- | --- | --- | --- | --- |
| ForceDamp_T5 | 61 | 46 | 72 | 50 | 46 |
| ForceDamp_T10 | 51 | 37 | 58 | 34 | 37 |
| ForceDamp_T21 | 41 | 21 | 36 | 20 | 22 |
| ForceStop_T5 | 59 | 42 | 71 | 55 | 60 |
| ForceStop_T10 | 64 | 34 | 52 | 34 | 41 |
| ForceStop_T21 | 28 | 21 | 37 | 13 | 23 |

**全步口径 0.4%–1.6% 不能推出 episode 级干预稀少**：episode 级干预覆盖率实际为 24.4%–57.4%（各臂见上表）。本节只回答「干预有多常见」，不做因果解释。

## 3. 配对成功转移矩阵（baseline → filter）

`n00`=持续失败，`n01`=失败→成功（改善转移），`n10`=成功→失败（损失转移），`n11`=持续成功。每行满足 n00+n01+n10+n11=N，且 (n01−n10)/N 逐点等于重算 Δsuccess（主臂与冻结报告一致）。

### 3.1 主臂：Stop@21N / Damp@21N（逐 seed + all-5 + seeds1–4 + seed5）

| 臂 | 集合 | n00 | n01 | n10 | n11 | N | 净转移 n01−n10 | Δsuccess | Δsuccess CI95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ForceStop_T21 | s1 | 17 | 6 | 10 | 67 | 100 | -4 | -0.0400 | -0.0400 [-0.1100, +0.0300] |
| ForceStop_T21 | s2 | 38 | 3 | 16 | 43 | 100 | -13 | -0.1300 | -0.1300 [-0.2100, -0.0500] |
| ForceStop_T21 | s3 | 15 | 10 | 12 | 63 | 100 | -2 | -0.0200 | -0.0200 [-0.1100, +0.0700] |
| ForceStop_T21 | s4 | 13 | 7 | 7 | 73 | 100 | +0 | +0.0000 | +0.0000 [-0.0702, +0.0800] |
| ForceStop_T21 | s5 | 13 | 4 | 4 | 79 | 100 | +0 | +0.0000 | +0.0000 [-0.0500, +0.0500] |
| ForceStop_T21 | **all-5** | 96 | 30 | 49 | 325 | 500 | -19 | -0.0380 | -0.0380 [-0.0720, -0.0040] |
| ForceStop_T21 | seeds1–4 | 83 | 26 | 45 | 246 | 400 | -19 | -0.0475 | -0.0475 [-0.0900, -0.0075] |
| ForceStop_T21 | seed5（calibration_out_of_range，单独标记） | 13 | 4 | 4 | 79 | 100 | +0 | +0.0000 | +0.0000 [-0.0500, +0.0500] |
| ForceDamp_T21 | s1 | 17 | 6 | 7 | 70 | 100 | -1 | -0.0100 | -0.0100 [-0.0800, +0.0600] |
| ForceDamp_T21 | s2 | 34 | 7 | 11 | 48 | 100 | -4 | -0.0400 | -0.0400 [-0.1200, +0.0400] |
| ForceDamp_T21 | s3 | 15 | 10 | 16 | 59 | 100 | -6 | -0.0600 | -0.0600 [-0.1600, +0.0400] |
| ForceDamp_T21 | s4 | 13 | 7 | 8 | 72 | 100 | -1 | -0.0100 | -0.0100 [-0.0900, +0.0700] |
| ForceDamp_T21 | s5 | 13 | 4 | 8 | 75 | 100 | -4 | -0.0400 | -0.0400 [-0.1100, +0.0300] |
| ForceDamp_T21 | **all-5** | 92 | 34 | 50 | 324 | 500 | -16 | -0.0320 | -0.0320 [-0.0680, +0.0020] |
| ForceDamp_T21 | seeds1–4 | 79 | 30 | 42 | 249 | 400 | -12 | -0.0300 | -0.0300 [-0.0700, +0.0125] |
| ForceDamp_T21 | seed5（calibration_out_of_range，单独标记） | 13 | 4 | 8 | 75 | 100 | -4 | -0.0400 | -0.0400 [-0.1100, +0.0300] |

### 3.2 次要臂（5N/10N，完整报告，无冻结参照）

| 臂 | 集合 | n00 | n01 | n10 | n11 | N | 净转移 n01−n10 | Δsuccess | Δsuccess CI95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ForceDamp_T5 | all-5 | 91 | 35 | 43 | 331 | 500 | -8 | -0.0160 | -0.0160 [-0.0520, +0.0180] |
| ForceDamp_T10 | all-5 | 100 | 26 | 43 | 331 | 500 | -17 | -0.0340 | -0.0340 [-0.0680, -0.0020] |
| ForceStop_T5 | all-5 | 87 | 39 | 53 | 321 | 500 | -14 | -0.0280 | -0.0280 [-0.0640, +0.0080] |
| ForceStop_T10 | all-5 | 98 | 28 | 45 | 329 | 500 | -17 | -0.0340 | -0.0340 [-0.0680, -0.0020] |

## 4. 按干预分解成功转移（filter 侧 I=1{干预次数≥1} 分层）

### 4.1 主臂 all-5 分解（主表）

| 臂 | 层 | n | n00 | n01 | n10 | n11 | 净转移 n01−n10 | 净转移率 CI95 | P(f=0\|b=1) 分子/分母 [CI95] | P(f=1\|b=0) 分子/分母 [CI95] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ForceStop_T21 | I0 | 378 | 88 | 19 | 33 | 238 | -14 | -0.0370 [-0.0765, +0.0000] | 33/271 = 0.1218, CI95 [0.0856, 0.1613] | 19/107 = 0.1776, CI95 [0.1062, 0.2478] |
| ForceStop_T21 | I1 | 122 | 8 | 11 | 16 | 87 | -5 | -0.0410 [-0.1225, +0.0413] | 16/103 = 0.1553, CI95 [0.0886, 0.2281] | 11/19 = 0.5789 (UNSTABLE: denominator<30), CI95 [0.3500, 0.8000] |
| ForceStop_T21 | 校验 | — | — | — | — | — | 分层净转移求和 = 全臂净值：True | — | — | — |
| ForceDamp_T21 | I0 | 360 | 84 | 25 | 39 | 212 | -14 | -0.0389 [-0.0822, +0.0028] | 39/251 = 0.1554, CI95 [0.1123, 0.2024] | 25/109 = 0.2294, CI95 [0.1553, 0.3125] |
| ForceDamp_T21 | I1 | 140 | 8 | 9 | 11 | 112 | -2 | -0.0143 [-0.0780, +0.0442] | 11/123 = 0.0894, CI95 [0.0435, 0.1429] | 9/17 = 0.5294 (UNSTABLE: denominator<30), CI95 [0.2857, 0.7778] |
| ForceDamp_T21 | 校验 | — | — | — | — | — | 分层净转移求和 = 全臂净值：True | — | — | — |

seed2 × Stop@21N 单独分解（冻结报告锁定的一致代价 seed）：

| 层 | n | n00 | n01 | n10 | n11 | 净转移 | P(f=0\|b=1) | P(f=1\|b=0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| I0 | 79 | 35 | 2 | 10 | 32 | -8 | 10/42 = 0.2381 | 2/37 = 0.0541 |
| I1 | 21 | 3 | 1 | 6 | 11 | -5 | 6/17 = 0.3529 (UNSTABLE: denominator<30) | 1/4 = 0.2500 (UNSTABLE: denominator<30) |

seeds1–4 敏感性（all-5 始终为主表，seed5 为 calibration_out_of_range 单独标记）：Stop@21N 净转移 I=0 -13 / I=1 -6；Damp@21N 净转移 I=0 -8 / I=1 -4。其余四臂分解见 intervention_results.json。

**注意**：这是干预关联分析。干预由力阈值触发，发生干预的 episode 本身更可能是高接触力/高难度 episode（状态混淆），上表不得读作干预的因果效应。

## 5. 无干预（I=0）一致性审计

| 臂 | I=0 配对数 | b≠f 数 |
| --- | --- | --- |
| ForceDamp_T5 | 225 | 36 |
| ForceDamp_T10 | 283 | 42 |
| ForceDamp_T21 | 360 | 64 |
| ForceStop_T5 | 213 | 40 |
| ForceStop_T10 | 275 | 41 |
| ForceStop_T21 | 378 | 52 |

全部不一致配对键已列入 intervention_results.json (`no_intervention_consistency_audit.*.discordant_pair_keys`)。**限制**：日志只含 init_state_hash，不含动作/状态轨迹哈希与 per-episode RNG 同步信息；policy 采样为 `deterministic=False`，即使 I=0，两臂动作噪声也不同，b≠f 可由采样噪声单独解释。本审计只验证了初始状态一致，未验证轨迹同步；I=0 不能当作严格反事实对照，也不据此声称实现 bug。

## 6. 干预时机（只使用现有字段）

### 6.1 首次干预步分布（按转移分组，all-5，I=1 episodes）

| 臂 | 组 | n | min | p25 | p50 | p75 | p90 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ForceStop_T21 | n10 | 16 | 73 | 106 | 130 | 188 | 324 | 389 |
| ForceStop_T21 | n01 | 11 | 98 | 106 | 111 | 135 | 164 | 345 |
| ForceStop_T21 | other | 95 | 64 | 95 | 108 | 128 | 183 | 364 |
| ForceDamp_T21 | n10 | 11 | 62 | 134 | 217 | 250 | 289 | 289 |
| ForceDamp_T21 | n01 | 9 | 83 | 100 | 103 | 117 | 198 | 233 |
| ForceDamp_T21 | other | 120 | 68 | 93 | 105 | 118 | 161 | 343 |

### 6.2 相对首次 object-env 接触的两档分解

口径：`pre_first_oe_contact`=首次干预步 < 首次 oe 接触步；`after_first_oe_contact`=首次干预步 ≥ 首次 oe 接触步。首次 oe 接触步=首个 (oe_sum_pre>0 或 oe_sum_post>0) 的步；力读数 round 到 3 位小数，oe_sum≤0.0005 的弱接触会漏检，且只覆盖 object-env、不覆盖 gripper-env 接触。

| 臂 | 档 | n | n10 | n01 | 净转移 n01−n10 |
| --- | --- | --- | --- | --- | --- |
| ForceStop_T21 | pre_first_oe_contact | 0 | 0 | 0 | +0 |
| ForceStop_T21 | after_first_oe_contact | 122 | 16 | 11 | -5 |
| ForceDamp_T21 | pre_first_oe_contact | 0 | 0 | 0 | +0 |
| ForceDamp_T21 | after_first_oe_contact | 140 | 11 | 9 | -2 |

**结构性说明**：filter 为反应式（pre-read oe_sum > T 才触发），干预步本身必满足 oe_sum_pre > T > 0，即干预发生时接触必已存在，因此 pre 档为空（Stop@21N 0/122、Damp@21N 0/140）是设计使然，不是「干预都在接触后」的独立发现。两档分解因此只余 after 档有效。

「首次成功步之后」的干预：episode 在首次成功后仍跑满 400 步且 success 锁存，此类干预不可能改变二值 success 结局，仅作描述性计数：Stop@21N 0 例，Damp@21N 2 例。

## 7. 统计口径

- paired bootstrap，B=2000，rng seed=20261205，重采样单位=配对 episode；Δsuccess 与净转移率 (n01−n10)/N 在配对数据上恒等，CI 相同。
- 条件比例同时给原始分子/分母；分母 < 30 或零事件标注 UNSTABLE（如 I=1 层 P(f=1|b=0)，b=0 且 I=1 的 episode 仅 17–19 例），不据此写机制定论。
- 本补充为探索性分析，不新增「显著即机制成立」的闸门；主文只引用 Stop@21N / Damp@21N 的预先指定转移分解，其余四臂为完整次要结果。

## 8. 图

- `fig1_paired_transitions.png`：Stop@21N 与 Damp@21N 配对成功转移（all-5），n00/n01/n10/n11 原始计数，n01/n10 叠加 I=0/I=1 分解。图题：intervention-associated transitions（非因果表述）。
- `fig2_first_intervention_timing.png`：两臂首次干预步按 n10/n01/other 分组的散点+中位数（不画平滑曲线），样本量标于图内。
- 绘图紧凑表：`fig1_data.json`、`fig2_data.json`。

## 9. 产物

`gate1a_intervention_analysis.py`、`analysis_manifest.json`（源 commit、源 checksums 核对、配对键、字段定义与缺失字段）、`paired_episode_transitions.jsonl`（3000 对，每对一行）、`intervention_results.json`（六臂逐 seed/all-5 计数、比例、CI、seeds1–4 敏感性）、`intervention_report.md`、两张图及紧凑表、`checksums_intervention_analysis.sha256`。

## 10. 机制判断（观察性陈述，非因果结论）

**不支持**「成功损失转移集中于干预 episode」：Stop@21N 的 n10=49 中 16 例（32.7%）发生在干预 episode、33 例（67.3%）发生在无干预 episode（干预 episode 占比 122/500=24.4%）；Damp@21N 的 n10=50 中 11 例（22.0%）发生在干预 episode、39 例（78.0%）发生在无干预 episode（干预 episode 占比 140/500=28.0%）。成功损失转移的多数发生在无干预 episode，未呈集中趋势；由于状态难度、接触阶段检测与轨迹同步限制，本分析不作因果归因。
