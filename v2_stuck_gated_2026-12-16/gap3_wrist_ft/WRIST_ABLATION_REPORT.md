# Gap 3 腕力传感器非理想消融正式报告（2026-12-25 22:31:16）

## 0. 预注册与审计元数据

- `study_type`：`confirmatory_pre_registered_wrist_sensor_triage_robustness`
- PREREG 先于数据且未改动：`True`；W2 模型冻结先于闭环数据：`True`
- `seed_segment`：`761200-761399 (offset_dx=+0.01, n=200, 40/ps), W1 train 760000-760499`；`dev_exposure_count`：`0 new dev simulations (79500-79599 untouched)`
- `determinism_mode`：`same_proc_cublas_locked`
- 口径披露：所有门控臂导纳滤波输入统一用 exact fx.read() 以隔离门控特征单变量；全部物理力真值 oe_* 由 corrected EnvForceExtractor 采集；离线 R1 裸喂表为训练人口非 OOF 压力描述

## 1. 闭环主结果（每腕力臂 Bonferroni M=2 校正 97.5% CI）

Baseline（n=200）：succ=0.7100，baseline easy=142、hard=58。

| 臂 | K/τ | succ_total | easy 保留(≥0.92) | 标记 hard 召回 / easy FPR | ΔFTI [Bonf97.5 CI] vs Base | 力率差 [Bonf97.5 CI] vs Base | post-K ΔMS [CI] | 未标记违例 | 单臂主门 |
|---|---|---|---|---|---|---|---|---|---|
| `Exact-GS` | 20/0.7 | 0.6950 | 0.9648 | 0.3966 / 0.0423 | [-12.9494, -25.5018, -3.3668] | [-0.6612, -1.2875, -0.1841] | [-0.1718, -0.6575, 0.2685] | 0 | **True** |
| `R1c` | 20/0.7 | 0.7000 | 0.9648 | 0.3793 / 0.0423 | [-11.8772, -24.3155, -2.491] | [-0.603, -1.2212, -0.135] | [-0.2078, -0.6716, 0.1795] | 0 | **True** |
| `R2` | 20/0.8 | 0.7200 | 0.9789 | 0.4138 / 0.0423 | [-14.6522, -27.4609, -4.6155] | [-0.7589, -1.4025, -0.2512] | [-0.1064, -0.6441, 0.4106] | 0 | **True** |

## 2. 预注册总裁决：`both_R1c_and_R2_pass`

> 两种适配路线（R1c 仅训练段仿射校准+冻结分类器权重、R2 腕力特征重训）均在 realistic 腕力噪声/残余零偏/50ms 延迟下达到 easy 保留与 FTI/力率双降载门：支撑 GateSearch 门控机制对非理想腕力传感具有可部署鲁棒性。

## 3. 附：训练人口离线力特征压力表（R1 裸喂失配与 R1c 校准效果描述，非 OOF）

- 冻结分类器在训练人口精确力特征上：{'n': 500, 'flag_n': 82, 'hard_recall': 0.5714, 'easy_fpr': 0.0163}，mean p_fail=0.266
- 直接裸喂原始腕力特征（R1 压力测试）：{'n': 500, 'flag_n': 119, 'hard_recall': 0.6992, 'easy_fpr': 0.0708}，mean p_fail=0.3469
- R1c 仿射尺度校准后喂同一冻结权重：{'n': 500, 'flag_n': 75, 'hard_recall': 0.5263, 'easy_fpr': 0.0136}，mean p_fail=0.2624

封箱段 `81000–81199` 全程未触碰；本实验不涉及在线潜搜索变体迭代。
