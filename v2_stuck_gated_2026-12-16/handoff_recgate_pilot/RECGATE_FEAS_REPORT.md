# Recoverability-Gate Handoff（可恢复性门控潜交接）纯训练段可行性正式报告（2026-12-26 17:45:31）

## 0. 预注册与协议核验

- PREREG 未改动：`True`；`seed_segment`：`760702-760851 (fresh pure training segment; disjoint from gate_clf train 760000-760499, pilot1 760500-760619, snapshot bank; offset +0.01)`
- 共享同一个冻结底座扩散策略对象：`base_dp_sha16=e4b391aedc33e8a9`；`determinism_mode`：`same_proc_cublas_locked_shared_base_dp`
- `dev_exposure_count`：`0 new dev simulations`；sealed 未触碰；代码与门参 sha 核验全部一致。
- baseline：`succ=0.7267`（easy=109，hard=41，到 K 未成功=150）。
- 预注册描述对照（不占主检验族 M）：`U_CBF`（到 K 未成功者全部切 CBF actor）`{'succ_total': 0.7733, 'hard_rec': 0.2927, 'easy_ret': 0.9541, 'd_fti': [1.6565, -17.8145, 22.715], 'd_ms': [0.6893, -0.4033, 1.742]}`；`U_ADM_K`（到 K 未成功者全部 baseline actor+adm15）`{'succ_total': 0.7267, 'hard_rec': 0.1707, 'easy_ret': 0.9358, 'd_fti': [-6.2922, -19.2938, 6.3366], 'd_ms': [-0.5807, -1.3802, 0.1972]}`

## 1. 两个候选的门控反事实组装结果（门阈值在采集本段前已冻结）

| 变体 | 门规则 | 标记数(hard/easy) | Gated succ_total | G2 hard_rec (≥0.25) | easy 保留 (≥0.92) | 标记 hard 转化 | d_FTI [Bonf97.5 CI] | d_MS_peak [Bonf97.5 CI] | pass_succ | pass_full |
|---|---|---|---|---|---|---|---|---|---|---|
| `R_CBF` | p_fail≤0.5 | 120 (15/105) | 0.753 (+0.027) | 0.1463 | 0.9817 | 0.4000 | [-5.3824, -16.2712, 3.8746] | [0.209, -0.9227, 1.2464] | False | **False** |
| `R_CBF_ADM` | p_fail≤0.6 | 125 (20/105) | 0.740 (+0.013) | 0.1951 | 0.9450 | 0.4000 | [-4.4777, -17.232, 7.8793] | [-0.2107, -1.3571, 0.8412] | False | **False** |

## 2. 补充与描述性指标（不作主门放宽依据）

- `R_CBF`：post-K FTI 差 95%CI `[-5.3824, -14.6331, 2.8867]`；无门控该分支在全部 hard 上的 raw 恢复率 `0.2927`；对 `CF_U_ADM_K`（0.7267）的参考项 `pass_g1_adm_fromK_ref_plus05_supplementary=False`（succ - CF_U_ADM_K = +0.0266（参照为 K 后 adm15，非 t=0 全程 adm15））。
- `R_CBF_ADM`：post-K FTI 差 95%CI `[-4.4777, -15.7056, 6.0807]`；无门控该分支在全部 hard 上的 raw 恢复率 `0.2683`；对 `CF_U_ADM_K`（0.7267）的参考项 `pass_g1_adm_fromK_ref_plus05_supplementary=False`（succ - CF_U_ADM_K = +0.0133（参照为 K 后 adm15，非 t=0 全程 adm15））。

## 3. 预注册推进裁决

- `pass_full_feas` 候选：`[]`；仅成功率预演过：`[]`
- **`selected_for_dev_candidate` = `None`**（`auto_run_dev=False`，sealed 严禁触碰；进 dev 须用户单独批准并另写 dev 预注册）

> 两个 Recoverability-Gate Handoff 候选变体均未通过成功率预演门：说明从可恢复性导向门控（p_fail<=t）切入仍不足以在 K=20 事后接管上同时达成 hard 恢复与 easy 保留/净增益，如实封存负结果，不触碰 dev/sealed。

注：本试验 G3 的 `oe_ms_peak` 为全程峰值（标记局含 pre-K 最大峰值）；普通 95% CI 与 post-K 描述指标见 `recgate_feas_analysis.json`。
