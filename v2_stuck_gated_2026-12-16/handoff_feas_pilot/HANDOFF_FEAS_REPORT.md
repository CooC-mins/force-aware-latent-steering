# Gated Latent Handoff 纯训练段可行性分支正式报告（2026-12-26 15:40:23）

## 0. 预注册与协议核验

- PREREG 未改动：`True`；`seed_segment`：`760500-760619 (pure training segment, outside gate_clf training 760000-760499; offset +0.01)`
- 共享同一个冻结底座扩散策略对象：`base_dp_sha16=e4b391aedc33e8a9`；`determinism_mode`：`same_proc_cublas_locked_shared_base_dp`
- `dev_exposure_count`：`0 new dev simulations`；sealed 未触碰。
- 分类器门控在 120 个留出训练种子上的情况：{"succ_total": 0.7, "n_easy": 84, "n_hard": 36, "flagged_n": 20, "n_flag_hard": 18, "n_flag_easy": 2, "hard_flag_recall": 0.5, "easy_fpr": 0.0238}

## 1. 两个交接执行器的门控反事实组装结果（τ=0.7 冻结门）

| 变体 | Gated succ_total (base+0.02 门) | G2 hard_rec (≥0.25) | easy 保留 (≥0.92) | 标记 hard 转化 | d_FTI [Bonf97.5 CI] | d_MS_peak [Bonf97.5 CI] | pass_succ_feas | pass_full_feas |
|---|---|---|---|---|---|---|---|---|
| `H_CBF` | 0.717 (+0.017, base=0.700) | 0.0833 | 0.9881 | 0.1667 (18 标记 hard) | [0.1573, -22.528, 24.7167] | [0.1364, -0.5206, 0.9386] | False | **False** |
| `H_CBF_ADM` | 0.692 (-0.008, base=0.700) | 0.0278 | 0.9762 | 0.0556 (18 标记 hard) | [-9.1583, -29.9759, 7.1772] | [-0.2659, -0.8344, 0.2186] | False | **False** |

## 2. 预注册推进裁决

- `pass_full_feas` 候选：`[]`；仅成功率预演过：`[]`
- **`selected_for_dev_candidate` = `None`**（`auto_run_dev=False`，sealed 严禁触碰；进 dev 须用户单独批准并另写 dev 预注册）

> 两个 Gated Latent Handoff 执行器变体均未在训练留出种子上通过成功率预演门（hard 转化或 easy 保留或净增益未过线）：说明 CBF 训练好的潜 actor 在 baseline 已卡死的 chunk-20 状态上同样难以高效接管解卡（或交接损伤 easy），如实作为 CBF 事前重塑与事后接手的边界证据封存，不触碰 dev/sealed。

注：本试验 G3 的 `oe_ms_peak` 为全程峰值（含未标记恒等的 pre-K 与门控后峰值）；普通 95% CI 见 `handoff_feas_analysis.json`。
