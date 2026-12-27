# CBF（力惩罚微调）vs 零重训 GateSearch vs Baseline 三系统对照正式报告（2026-12-26 00:56:30）

## 0. 预注册与审计元数据

- `study_type`：`confirmatory_pre_registered_system_boundary_comparison`
- PREREG 冻结先于正式数据：`True`；启动后 PREREG 未改动：`True`
- `seed_segment`：`762000-762249 (offset_dx=+0.01, n=250, 50/ps)`（每 ps 50 局）
- `dev_exposure_count`：`0 new dev simulations (79500-79599 untouched by this study)`
- `determinism_mode`：`same_proc_cublas_locked`（`CUBLAS_WORKSPACE_CONFIG=:4096:8`）
- 未标记 `System-GS` vs `System-Baseline` 逐位恒等违例数：**0**，pre-K 最大 `z` 差：**0.0**
- 代码与分类器 sha256 前16：`9d5f59f9ccbaccb2` / `522005df4cc8b86e` / `2103866270bab058` / clf `01adb296e47f5134`；10 个权重 sha256 前16 见 `cbf_compare_analysis.json`。
- 口径披露：CBFRewardWrapper 训练惩罚读取夹爪 3 刚体(gripper0_eef/rightfinger/leftfinger)的 cfrc_ext 平动分量绝对值累加模长>400N 触发 -0.001*(F-400)^2；评测真值 oe_* 为 corrected EnvForceExtractor 的 obj×(peg∪env) 接触力 bulk 提取，口径不同

## 1. 三系统核心表现（n=250 同种子配对）

| 系统 | succ_total | succ@60 | 在 baseline easy 集合保留率 | FTI 均值 | 单位力率 (N) | ms_peak 均值 | post-K ms 均值 | 平均时长(s) |
|---|---|---|---|---|---|---|---|---|
| `System-Baseline` | 0.6280 | 0.6000 | 1.0 | 55.06 | 3.284 | 8.78 | 8.24 | 11.68 |
| `System-GS` | 0.6360 | 0.5920 | 0.9682 | 42.67 | 2.670 | 8.70 | 8.19 | 11.71 |
| `System-CBF` | 0.7000 | 0.6640 | 0.7643 | 41.84 | 2.683 | 8.57 | 7.96 | 10.66 |

## 2. 配对差与 98.333% Bonferroni CI（主族 M=3；附带普通 95% CI）

- `d_succ_total_cbf_minus_base`：点差 **0.0720**，主报 CI `Bonf98.333%` = **[-0.0200, 0.1600]**（Bonf CI `[-0.02, 0.16]`，普通 95% CI `[-0.004, 0.144]`）
- `d_succ_at60_cbf_minus_base`：点差 **0.0640**，主报 CI `Bonf98.333%` = **[-0.0280, 0.1560]**（Bonf CI `[-0.028, 0.156]`，普通 95% CI `[-0.012, 0.14]`）
- `d_fti_cbf_minus_base`：点差 **-13.2131**，主报 CI `Bonf98.333%` = **[-36.2489, 10.7202]**（Bonf CI `[-36.2489, 10.7202]`，普通 95% CI `[-32.2974, 5.9891]`）
- `d_rate_cbf_minus_base`：点差 **-0.6016**，主报 CI `Bonf98.333%` = **[-1.7404, 0.5675]**（Bonf CI `[-1.7404, 0.5675]`，普通 95% CI `[-1.5492, 0.3452]`）
- `d_ms_total_cbf_minus_base`：点差 **-0.2140**，主报 CI `Bonf98.333%` = **[-1.5764, 1.1850]**（Bonf CI `[-1.5764, 1.185]`，普通 95% CI `[-1.3439, 0.9366]`）
- `d_ms_postK_cbf_minus_base`：点差 **-0.2840**，主报 CI `Bonf98.333%` = **[-1.7145, 1.1551]**（Bonf CI `[-1.7145, 1.1551]`，普通 95% CI `[-1.4569, 0.9158]`）
- `d_succ_total_gs_minus_base`：点差 **0.0080**，主报 CI `Bonf98.333%` = **[-0.0240, 0.0400]**（Bonf CI `[-0.024, 0.04]`，普通 95% CI `[-0.02, 0.036]`）
- `d_succ_at60_gs_minus_base`：点差 **-0.0080**，主报 CI `Bonf98.333%` = **[-0.0320, 0.0120]**（Bonf CI `[-0.032, 0.012]`，普通 95% CI `[-0.028, 0.012]`）
- `d_fti_gs_minus_base`：点差 **-12.3843**，主报 CI `Bonf98.333%` = **[-22.2523, -4.1052]**（Bonf CI `[-22.2523, -4.1052]`，普通 95% CI `[-20.4678, -5.4291]`）
- `d_rate_gs_minus_base`：点差 **-0.6146**，主报 CI `Bonf98.333%` = **[-1.1049, -0.2074]**（Bonf CI `[-1.1049, -0.2074]`，普通 95% CI `[-1.0108, -0.2718]`）
- `d_ms_postK_gs_minus_base`：点差 **-0.0545**，主报 CI `Bonf98.333%` = **[-0.5372, 0.4184]**（Bonf CI `[-0.5372, 0.4184]`，普通 95% CI `[-0.4502, 0.3225]`）
- `d_succ_total_cbf_minus_gs`：点差 **0.0640**，主报 CI `95%` = **[-0.0120, 0.1360]**（Bonf CI `[-0.028, 0.152]`，普通 95% CI `[-0.012, 0.136]`）
- `d_fti_cbf_minus_gs`：点差 **-0.8289**，主报 CI `95%` = **[-17.3417, 16.0040]**（Bonf CI `[-20.5286, 20.2748]`，普通 95% CI `[-17.3417, 16.004]`）
- `d_rate_cbf_minus_gs`：点差 **0.0129**，主报 CI `95%` = **[-0.8138, 0.8467]**（Bonf CI `[-0.9763, 1.0513]`，普通 95% CI `[-0.8138, 0.8467]`）

## 3. 预注册双向分支裁决：`branchC_cbf_succ_adv_not_replicated_gs_load_stable`

> CBF 在 +10mm 新协议下未复现相对 baseline 的显著成功率优势，而 GateSearch 保持稳定 FTI/力率降载：支持训练期力惩罚效果随卡阻偏移工况变化，零重训推理期哨兵具跨工况稳健性。

分支判定输入布尔量：`{"cbf_succ_adv_base": false, "cbf_force_adv_base": false, "gs_force_adv_base": true, "cbf_lower_fti_rate_than_gs": false}`

## 4. 按 GateSearch 标记状态与 Baseline 成败分层的 CBF 条件转移表

| 分层 | n | GS 成功 | CBF 成功 | CBF - GS 成功差 |
|---|---|---|---|---|
| `gs_flag=False_base_succ=False` | 49 | 0 | 35 | 0.7143 |
| `gs_flag=False_base_succ=True` | 150 | 150 | 117 | -0.22 |
| `gs_flag=True_base_succ=False` | 44 | 7 | 20 | 0.2955 |
| `gs_flag=True_base_succ=True` | 7 | 2 | 3 | 0.1429 |

门控描述：{"n_flagged": 51, "n_flag_hard": 44, "n_flag_easy": 7, "hard_recall_flagged": 0.4731, "easy_fpr_flagged": 0.0446, "gs_unflagged_bitwise_mismatch_count": 0, "max_preK_z_diff": 0.0}

## 5. 预注册的跨偏移描述综合（+10mm 冻结结果 vs 本实验 +15mm，独立段不作配对 CI）

| 系统 | succ(+10 → +15) | baseline easy 保留(+10 → +15) | FTI 均值(+10 → +15) | 力率均值(+10 → +15) |
|---|---|---|---|---|
| `System-Baseline` | 0.668 → 0.628 | 1.000 → 1.000 | 61.98 → 55.06 | 3.575 → 3.284 |
| `System-GS` | 0.676 → 0.636 | 1.000 → 0.968 | 34.40 → 42.67 | 2.200 → 2.670 |
| `System-CBF` | 0.760 → 0.700 | 0.838 → 0.764 | 28.51 → 41.84 | 2.034 → 2.683 |

+10mm 分支：`mixed_or_indeterminate_report_all_ci`；+15mm 分支：`branchC_cbf_succ_adv_not_replicated_gs_load_stable`。
封箱段 `81000–81199` 全程未触碰。本实验不改变 Stage 1b 在线潜搜索止损裁决。
