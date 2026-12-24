# recompute_checks.md — 复算核对报告（2026-12-06）

数据源：`recompute_checks.json`（由 scripts/recompute_checks.py 生成）。冻结值=指南参照值；复算值=脚本从源归档读取/复算。处置原则：**只记录并回报，不自行改值**。

## §1 数量与配对核对

- **ffp 重评**：2000 episodes / 1000 配对（10 文件各 200，无 error）→ completeness_report.json overall_ok=True ✓
- **Gate1A**：3500/3500 episodes、error_rows=0、配对 100/100×5 seeds、配对键唯一性（无重复 ep_seed/哈希不匹配/缺失对）→ complete=True ✓
- **干预分析配对完整性**：n_files=35、complete=True；paired_episode_transitions.jsonl 3000 对（六臂×500）✓
- **(n01−n10)/N = Δsuccess 恒等**：6 臂全部 pass（值见 §2）✓
- **转移矩阵行和**：6 臂 n00+n01+n10+n11=N 全部 pass ✓
- **D2/D2+ LORO train/val 无 run 交叉**：4 folds，val run 不出现在 train_runs → 成立（d2_results.json m1 folds）✓
- **R1 防泄漏**：v1_samples_in_pool=0；train 1040 / holdout 260 无交集=[]；eval 段 60000-60099/60100-60199 与 smoke env 69900-69901 均不在池；rollout_calls_during_training=0（unit_tests 6/6 all_pass=True）✓

## §2 数值复核（全部 anchors 逐项）

| check_id | 冻结值（指南参照） | 复算值 | 差异 | 状态 | 源文件 |
|---|---|---|---|---|---|
| ffp_dsuccess_all5 | 0.048 | 0.048 | 0.0 | ✓ pass | contactgroup_stats.json:stats(metric=success) |
| ffp_boot_ci_transcription | [-0.002, +0.114] | [-0.001025, 0.115] | — | ✗ mismatch | contactgroup_stats.json:stats(metric=success).hier_boot_CI |
| gate1a_damp_t21_dsuccess | -0.032 | -0.032 | 0.0 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_damp_t21_dsuccess_ci | [-0.068, 0.002] | [-0.068, 0.0020499999999997274] | 4.9999999999727346e-05 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_damp_t21_doe_fti | 1.69 | 1.6908015999999997 | 0.0008015999999997359 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_damp_t21_doe_fti_ci | [-2.66, 6.03] | [-2.65623113, 6.025205384999997] | 0.004794615000003333 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_stop_t21_dsuccess | -0.038 | -0.038 | 0.0 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_stop_t21_dsuccess_ci | [-0.072, -0.004] | [-0.072, -0.004] | 0.0 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_stop_t21_doe_fti | -1.32 | -1.32021 | -0.00021000000000004349 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_stop_t21_doe_fti_ci | [-4.9, 1.77] | [-4.902071629999999, 1.7681763449999974] | 0.0020716299999987697 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_stop_t21_seed2_dsuccess | -0.13 | -0.13 | 0.0 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| gate1a_stop_t21_seed2_dsuccess_ci | [-0.21, -0.05] | [-0.21, -0.05] | 0.0 | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| fti_archived_only_t21_cross0 | 六档 FTI CI 全跨 0（指南表述） | 归档仅 T21 两臂，跨0={'ForceDamp_T21': True, 'ForceStop_T21': True} | — | ✗ mismatch | gate1_grid_a_2026-12-05/grid_a_results.json; gate1a T5/T10 Δoe_fti not archived |
| fti_stop_t10_recompute_cross0 | 跨 0（指南含义） | {"point": -3.253935, "ci_lo": -6.807829, "ci_hi": -0.668184, "cross0": false} | — | ✗ mismatch | gate1_grid_a_2026-12-05/episodes_s*_ForceStop_T10.jsonl（本脚本复算，B=2000 rng=20261205） |
| calibration_seed_coverage | seed1-5 各 50 eps（指南表述） | {"archived_seeds": ["seed2", "seed3", "seed4", "seed5"], "seed1_reference": 0.72, "seed… | — | ✗ mismatch | gate1_grid_a_2026-12-05/calibration_summary.json; gate1_2026-12-03/calibration.json |
| intervention_steps_stop_t21 | 859/200000=0.429% | {"num": 859, "den": 200000, "pct": 0.429} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| intervention_episodes_stop_t21 | 122/500=24.4% | {"num": 122, "den": 500, "pct": 24.4} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| intervention_steps_damp_t21 | 1653/200000=0.827% | {"num": 1653, "den": 200000, "pct": 0.827} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| intervention_episodes_damp_t21 | 140/500=28.0% | {"num": 140, "den": 500, "pct": 28.0} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transitions_stop_t21 | [96, 30, 49, 325] | [96, 30, 49, 325] | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transitions_damp_t21 | [92, 34, 50, 324] | [92, 34, 50, 324] | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| share_n10_I0_stop_t21 | 33/49=67.3% | 33/49=67.3% | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| share_n10_I0_damp_t21 | 39/50=78.0% | 39/50=78.0% | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| seed2_stop_decomposition | -13 = -8 + (-5) | {"I0_net": -8, "I1_net": -5, "sum": -13, "transition_net": -13} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| identity_n01_minus_n10_over_N_ForceDamp_T5 | Δsuccess = (n01−n10)/N | {"identity": -0.016, "delta_success": -0.016} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| identity_n01_minus_n10_over_N_ForceDamp_T10 | Δsuccess = (n01−n10)/N | {"identity": -0.034, "delta_success": -0.034} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| identity_n01_minus_n10_over_N_ForceDamp_T21 | Δsuccess = (n01−n10)/N | {"identity": -0.032, "delta_success": -0.032} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| identity_n01_minus_n10_over_N_ForceStop_T5 | Δsuccess = (n01−n10)/N | {"identity": -0.028, "delta_success": -0.028} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| identity_n01_minus_n10_over_N_ForceStop_T10 | Δsuccess = (n01−n10)/N | {"identity": -0.034, "delta_success": -0.034} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| identity_n01_minus_n10_over_N_ForceStop_T21 | Δsuccess = (n01−n10)/N | {"identity": -0.038, "delta_success": -0.038} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transition_row_sum_ForceDamp_T5 | n00+n01+n10+n11 = N | {"sum": 500, "N": 500} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transition_row_sum_ForceDamp_T10 | n00+n01+n10+n11 = N | {"sum": 500, "N": 500} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transition_row_sum_ForceDamp_T21 | n00+n01+n10+n11 = N | {"sum": 500, "N": 500} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transition_row_sum_ForceStop_T5 | n00+n01+n10+n11 = N | {"sum": 500, "N": 500} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transition_row_sum_ForceStop_T10 | n00+n01+n10+n11 = N | {"sum": 500, "N": 500} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| transition_row_sum_ForceStop_T21 | n00+n01+n10+n11 = N | {"sum": 500, "N": 500} | — | ✓ pass | gate1a_intervention_analysis_2026-12-05/intervention_results.json |
| d2_m1_ratios | [1.134, 1.084, 1.104, 0.892] | [1.1339, 1.0838, 1.1035, 0.892] | 0.000500000000000167 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m1_rhos | [0.372, 0.413, 0.361, 0.457] | [0.3718, 0.413, 0.3611, 0.4568] | 0.00020000000000003348 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m1_median_rho | 0.3924 | 0.3924 | 0.0 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m1_verdict_false | 0 | 0 | 0.0 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m2_noise_dev_range | 1.4–1.75 | {"min": 1.396, "max": 1.7462} | — | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m3_Q_over_lamC_range | 0.05–0.56 | {"min": 0.0461, "max": 0.5638} | — | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m4_n | 22 | 22 | 0.0 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m4_rho | 0.0062 | 0.0062 | 0.0 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m4_R2 | 0.0054 | 0.0054 | 0.0 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m4_slope | 3.5396 | 3.539557 | -4.300000000023729e-05 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m4_sign_match | 0.5 | 0.5 | 0.0 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2_m4_drowned_verdict | 1 | 1 | 0.0 | ✓ pass | d2_2026-12-05/d2_results.json |
| d2plus_huber_ratios | [0.673, 0.598, 0.443, 0.661] | [0.6733, 0.5984, 0.443, 0.6614] | 0.00040000000000006697 | ✓ pass | d2plus_2026-12-05/d2plus_results.json |
| d2plus_log_ratios | [0.746, 0.643, 0.526, 0.707] | [0.7457, 0.6429, 0.5261, 0.7071] | 0.00029999999999996696 | ✓ pass | d2plus_2026-12-05/d2plus_results.json |
| d2plus_huber_median_acc | 0.847 | 0.847294 | 0.00029400000000001647 | ✓ pass | d2plus_2026-12-05/d2plus_results.json |
| d2plus_huber_min_ci_lo | 0.826 | 0.825692 | -0.00030799999999997496 | ✓ pass | d2plus_2026-12-05/d2plus_results.json |
| d2plus_loglabel_median_acc | 0.841 | 0.841101 | 0.00010100000000001774 | ✓ pass | d2plus_2026-12-05/d2plus_results.json |
| d2plus_loglabel_min_ci_lo | 0.818 | 0.817961 | -3.8999999999900226e-05 | ✓ pass | d2plus_2026-12-05/d2plus_results.json |
| d2plus_gate0 | pass | true | — | ✓ pass | d2plus_2026-12-05/d2plus_results.json |
| r1_objective_first10 | 23.8141 | 23.814100971221922 | 9.712219224411456e-07 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_objective_last10 | 23.5196 | 23.519560499191286 | -3.9500808714620916e-05 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_cpess_d0 | 1.6793 | 1.6793149709701538 | 1.4970970153793672e-05 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_cpess_dfinal | 1.4427 | 1.4426543712615967 | -4.562873840341375e-05 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_cpess_ratio_recompute | ≈0.859 (=1.4427/1.6793 复算) | 0.859073 | — | ✓ pass | r1_2026-12-05/sanity.json |
| r1_delta_median | 0.25 | 0.25 | 0.0 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_delta_std | 0.0471 | 0.0471116378903389 | 1.163789033889473e-05 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_sat | 0.942 | 0.9418076923076923 | -0.0001923076923076028 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_dq_pred | 0.133 | 0.13330934941768646 | 0.0003093494176864553 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_mu_C_d0 | 1.377 | 1.3765530586242676 | -0.00044694137573242365 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_mu_C_dfinal | 1.169 | 1.1688917875289917 | -0.00010821247100833986 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_sigma_C_d0 | 0.303 | 0.30276206135749817 | -0.00023793864250182262 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_sigma_C_dfinal | 0.274 | 0.27376270294189453 | -0.00023729705810549007 | ✓ pass | r1_2026-12-05/sanity.json |
| r1_sanity_pattern | {"1": true, "2": false, "3": true, "4": true} | {"1": true, "2": false, "3": true, "4": true} | — | ✓ pass | r1_2026-12-05/sanity.json |
| r1_member_losses | [2.803591, 2.164177, 2.638473] | [2.803591, 2.164177, 2.638473] | 0.0 | ✓ pass | r1_2026-12-05/stage1_summary.json |
| ffp_completeness | 2000 episodes / 1000 pairs, overall_ok | {"overall_ok": true, "n_eps_total": 2000, "ok_files": 10} | — | ✓ pass | formal_reeval_96w_2026-12-02/completeness_report.json |
| gate1a_pairing_integrity | 3500/3500 eps, error 0, 100×5 pairs | {"n_episodes_total": 3500, "n_error_rows": 0, "complete": true, "n_pairs_per_seed": {"1… | — | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json:pairing_integrity |
| r1_leakage | v1=0; train 1040 / holdout 260 无交集; rollout=0 | {"v1_samples_in_pool": 0, "train_holdout_intersection": [], "n_train_ep": 1040, "n_hold… | — | ✓ pass | r1_2026-12-05/leakage_checks.json; unit_tests.json; r1_config.json |
| units_direction_dsuccess_pp | −0.13 (小数) = −13pp（指南 pp 换算） | {"decimal": -0.13, "pp": -13.0} | — | ✓ pass | gate1_grid_a_2026-12-05/grid_a_results.json |
| tables_no_nan_inf | 无 NaN/Inf 静默删除（指南声明） | {"n_offending_rows": 0, "details": []} | — | ✓ pass | final_experiment_data_report_2026-12-06/tables/*.csv |

## §3 四个 mismatch 专节

### ① ffp success bootstrap CI：指南转录偏差

- 冻结表述：[-0.002, +0.114]
- 复算值：[-0.001025, 0.115]
- 源文件：contactgroup_stats.json:stats(metric=success).hier_boot_CI
- 说明/可能原因：指南写 [-0.002,+0.114]；冻结文件（contactgroup_stats.json）为 [-0.001025,+0.115]。点估计 +0.048 与 seed_t CI [-0.0337,+0.1297] 均一致，仅 boot CI 转录有舍入级偏差。
- 处置：**记录并回报，不自行改值**。

### ②「六档 FTI CI 全跨 0」表述过强

- 冻结表述：六档 FTI CI 全跨 0（指南表述）
- 复算值："归档仅 T21 两臂，跨0={'ForceDamp_T21': True, 'ForceStop_T21': True}"
- 源文件：gate1_grid_a_2026-12-05/grid_a_results.json; gate1a T5/T10 Δoe_fti not archived
- 说明/可能原因：指南表述「六档 FTI CI 全跨 0」；实际归档仅 T21 两臂的 Δoe_fti（均跨 0 ✓），T5/T10 四臂未归档。可能原因：commit 5922f98 提交信息（「Δoe_fti六档CI全跨0」）把探索性重算当作了冻结终点；T5/T10 FTI 属探索性重算，非冻结终点。
- 处置：**记录并回报，不自行改值**。

### ③ 复算 Stop_T10 Δoe_fti 不跨 0

- 冻结表述：跨 0（指南含义）
- 复算值：{"point": -3.253935, "ci_lo": -6.807829, "ci_hi": -0.668184, "cross0": false}
- 源文件：gate1_grid_a_2026-12-05/episodes_s*_ForceStop_T10.jsonl（本脚本复算，B=2000 rng=20261205）
- 说明/可能原因：复算（paired bootstrap B=2000 rng=20261205，500 对）Stop_T10 Δoe_fti = −3.2539 [−6.8078,−0.6682]，CI **不跨 0**；与指南「全跨 0」矛盾。但该终点为探索性重算（非冻结终点），按纪律只记录并回报，不改写冻结表述之外的数据。
- 处置：**记录并回报，不自行改值**。

### ④ 校准归档仅 seed2-5

- 冻结表述：seed1-5 各 50 eps（指南表述）
- 复算值：{"archived_seeds": ["seed2", "seed3", "seed4", "seed5"], "seed1_reference": 0.72, "seed1_n": 50}
- 源文件：gate1_grid_a_2026-12-05/calibration_summary.json; gate1_2026-12-03/calibration.json
- 说明/可能原因：指南称校准 seed1-5 各 50 eps；归档（calibration_summary.json）仅 seed2-5。seed1 参照值 0.72（36/50）来自 pilot 校准（gate1_2026-12-03/calibration.json，offset_x_+10mm 条件），本批 grid_a 无 seed1 calibration 记录。
- 处置：**记录并回报，不自行改值**。

## §4 单位/方向/换算一致性

- Δ = method − baseline 全文统一（success/fti/peak 同方向；F02/T05 同口径）。
- success 小数↔pp 换算抽查：Stop_T21 seed2 Δsuccess −0.13 = −13pp ✓（units_direction_dsuccess_pp）。
- 无 NaN/Inf 静默删除：脚本扫描 tables/*.csv 全部单元格，无 NaN/Inf 字面量；缺失字段统一写 not_logged / 空串并注释（tables_no_nan_inf pass）。
- oe_fti 单位 N·s = Σ sum_norms × 0.05s（control_timestep，见 run_meta.json）；阈值 21/39/50/98N 为分布设计轴（baseline oe 分位数 p90/p95/固定/p99），非物理安全限。

## §5 总结

- 总核对 75 项：**pass 71 / mismatch 4 / not_archived 0**。
- mismatch：ffp_boot_ci_transcription, fti_archived_only_t21_cross0, fti_stop_t10_recompute_cross0, calibration_seed_coverage。
- 全部 mismatch 均为指南表述层问题（转录偏差/表述过强/归档范围），**未改任何冻结数值**；以冻结归档文件为准。
