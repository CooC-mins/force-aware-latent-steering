# CBF（力惩罚微调）vs 零重训 GateSearch vs Baseline 三系统对照正式报告（2026-12-25 20:06:10）

## 0. 预注册与审计元数据

- `study_type`：`confirmatory_pre_registered_system_boundary_comparison`
- PREREG 冻结先于正式数据：`True`；启动后 PREREG 未改动：`True`
- `seed_segment`：`761600-761849 (offset_dx=+0.01, n=250, 50/ps)`（每 ps 50 局）
- `dev_exposure_count`：`0 new dev simulations (79500-79599 untouched by this study)`
- `determinism_mode`：`same_proc_cublas_locked`（`CUBLAS_WORKSPACE_CONFIG=:4096:8`）
- 未标记 `System-GS` vs `System-Baseline` 逐位恒等违例数：**0**，pre-K 最大 `z` 差：**0.0**
- 代码与分类器 sha256 前16：`a0575700dd0e9652` / `4a52439a1dadbb34` / `ff8a58be30885669` / clf `01adb296e47f5134`；10 个权重 sha256 前16 见 `cbf_compare_analysis.json`。
- 口径披露：CBFRewardWrapper 训练惩罚读取夹爪 3 刚体(gripper0_eef/rightfinger/leftfinger)的 cfrc_ext 平动分量绝对值累加模长>400N 触发 -0.001*(F-400)^2；评测真值 oe_* 为 corrected EnvForceExtractor 的 obj×(peg∪env) 接触力 bulk 提取，口径不同

## 1. 三系统核心表现（n=250 同种子配对）

| 系统 | succ_total | succ@60 | 在 baseline easy 集合保留率 | FTI 均值 | 单位力率 (N) | ms_peak 均值 | post-K ms 均值 | 平均时长(s) |
|---|---|---|---|---|---|---|---|---|
| `System-Baseline` | 0.6680 | 0.6320 | 1.0 | 61.98 | 3.575 | 8.28 | 7.94 | 11.03 |
| `System-GS` | 0.6760 | 0.6320 | 1.0 | 34.40 | 2.200 | 8.15 | 7.79 | 11.03 |
| `System-CBF` | 0.7600 | 0.7360 | 0.8383 | 28.51 | 2.034 | 8.62 | 7.92 | 9.59 |

## 2. 配对差与 98.333% Bonferroni CI（主族 M=3；附带普通 95% CI）

- `d_succ_total_cbf_minus_base`：点差 **0.0920**，主报 CI `Bonf98.333%` = **[0.0080, 0.1760]**（Bonf CI `[0.008, 0.176]`，普通 95% CI `[0.024, 0.16]`）
- `d_succ_at60_cbf_minus_base`：点差 **0.1040**，主报 CI `Bonf98.333%` = **[0.0200, 0.1867]**（Bonf CI `[0.02, 0.1867]`，普通 95% CI `[0.0359, 0.172]`）
- `d_fti_cbf_minus_base`：点差 **-33.4645**，主报 CI `Bonf98.333%` = **[-58.6216, -10.2560]**（Bonf CI `[-58.6216, -10.256]`，普通 95% CI `[-53.7981, -14.175]`）
- `d_rate_cbf_minus_base`：点差 **-1.5416**，主报 CI `Bonf98.333%` = **[-2.7867, -0.3695]**（Bonf CI `[-2.7867, -0.3695]`，普通 95% CI `[-2.5522, -0.5759]`）
- `d_ms_total_cbf_minus_base`：点差 **0.3429**，主报 CI `Bonf98.333%` = **[-0.8905, 1.4653]**（Bonf CI `[-0.8905, 1.4653]`，普通 95% CI `[-0.6497, 1.283]`）
- `d_ms_postK_cbf_minus_base`：点差 **-0.0232**，主报 CI `Bonf98.333%` = **[-1.3170, 1.1417]**（Bonf CI `[-1.317, 1.1417]`，普通 95% CI `[-1.034, 0.9539]`）
- `d_succ_total_gs_minus_base`：点差 **0.0080**，主报 CI `Bonf98.333%` = **[0.0000, 0.0240]**（Bonf CI `[0.0, 0.024]`，普通 95% CI `[0.0, 0.02]`）
- `d_succ_at60_gs_minus_base`：点差 **0.0000**，主报 CI `Bonf98.333%` = **[0.0000, 0.0000]**（Bonf CI `[0.0, 0.0]`，普通 95% CI `[0.0, 0.0]`）
- `d_fti_gs_minus_base`：点差 **-27.5709**，主报 CI `Bonf98.333%` = **[-47.0488, -11.5014]**（Bonf CI `[-47.0488, -11.5014]`，普通 95% CI `[-43.0526, -14.1985]`）
- `d_rate_gs_minus_base`：点差 **-1.3750**，主报 CI `Bonf98.333%` = **[-2.3488, -0.5730]**（Bonf CI `[-2.3488, -0.573]`，普通 95% CI `[-2.1473, -0.7048]`）
- `d_ms_postK_gs_minus_base`：点差 **-0.1526**，主报 CI `Bonf98.333%` = **[-0.6265, 0.2630]**（Bonf CI `[-0.6265, 0.263]`，普通 95% CI `[-0.5345, 0.1963]`）
- `d_succ_total_cbf_minus_gs`：点差 **0.0840**，主报 CI `95%` = **[0.0160, 0.1520]**（Bonf CI `[0.0013, 0.168]`，普通 95% CI `[0.016, 0.152]`）
- `d_fti_cbf_minus_gs`：点差 **-5.8935**，主报 CI `95%` = **[-17.7549, 6.3408]**（Bonf CI `[-20.7358, 8.8234]`，普通 95% CI `[-17.7549, 6.3408]`）
- `d_rate_cbf_minus_gs`：点差 **-0.1666**，主报 CI `95%` = **[-0.7808, 0.4605]**（Bonf CI `[-0.9301, 0.591]`，普通 95% CI `[-0.7808, 0.4605]`）

## 3. 预注册双向分支裁决：`mixed_or_indeterminate_report_all_ci`

> 结果落入预注册混合/未明确分档区间：不强行套叙事，如实报告全部配对 CI、条件转移表与按 5 策略簇分布，仅陈述区间估计直接支持的结论。

分支判定输入布尔量：`{"cbf_succ_adv_base": true, "cbf_force_adv_base": true, "gs_force_adv_base": true, "cbf_lower_fti_rate_than_gs": false}`

## 4. 按 GateSearch 标记状态与 Baseline 成败分层的 CBF 条件转移表

| 分层 | n | GS 成功 | CBF 成功 | CBF - GS 成功差 |
|---|---|---|---|---|
| `gs_flag=False_base_succ=False` | 33 | 0 | 23 | 0.697 |
| `gs_flag=False_base_succ=True` | 165 | 165 | 139 | -0.1576 |
| `gs_flag=True_base_succ=False` | 50 | 2 | 27 | 0.5 |
| `gs_flag=True_base_succ=True` | 2 | 2 | 1 | -0.5 |

门控描述：{"n_flagged": 52, "n_flag_hard": 50, "n_flag_easy": 2, "hard_recall_flagged": 0.6024, "easy_fpr_flagged": 0.012, "gs_unflagged_bitwise_mismatch_count": 0, "max_preK_z_diff": 0.0}

封箱段 `81000–81199` 全程未触碰。本实验不改变 Stage 1b 在线潜搜索止损裁决。
