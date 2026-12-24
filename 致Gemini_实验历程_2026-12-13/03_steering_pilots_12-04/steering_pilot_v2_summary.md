# Steering Pilot v2 归档分析（remaining-FTI 约束重构）

- 归档日期：2026-12-04；代码 commit：`0306302`（运行时代码与 commit 0306302 一致）
- 运行配置：trust_region=0.5，cost_target=3.61（realized episode oe_fti），λ_init=1.0/λ_lr=0.01，critic=普通MSE/200更新，steering/100更新，lr=0.0003，torch_seed=0，+10mm/baseline seed1
- 规模：pre 100 + train 6 iter × 50 + mid25（iter5）+ post 100 = 475 eps；用时 3833s ≈ 1.06h（≈1.8元）
- 停止原因：`critic_val_worse_than_naive_x3(iter6)`（iter 6，critic val MAE 连续 3 次不优于 naive 全局均值基线，预注册规则）

## 1. paired post-eval（final 参数，100 pairs，bootstrap B=2000 seed=20261204）

| 指标 | pre | post | paired Δ [CI95] |
|---|---|---|---|
| success | 0.690 | 0.650 | -0.040 [-0.110, +0.030] 跨0 |
| oe_ms_peak | 9.12 | 9.26 | +0.134 [-2.295, +2.830] 跨0 |
| oe_fti | 3.61 | 7.56 | +3.950 [-1.593, +11.226] 跨0 |
| q_mean | -26.50 | -29.57 | -3.066 [-9.477, +3.732] 跨0 |

**判定：第三类——paired oe_fti 点估计 +3.95（相对 +109.5%）触发预注册 tail 保护线（>10%），停止扩展，不进 5-seed。**CI 跨 0 仅作描述性辅助；tail 保护线按点估计判定（与 v1 一致）。Δsuccess=−0.040 未过 −0.05 预警线；Δoe_ms_peak=+0.13 未过 +1N 线。

## 2. paired mid-eval @iter5（25 pairs，iter5 参数）

| 指标 | paired Δ [CI95] |
|---|---|
| success | -0.080 [-0.200, +0.000] 不跨0 |
| oe_ms_peak | -5.302 [-9.678, -1.065] 不跨0 |
| oe_fti | -5.072 [-14.872, +0.959] 跨0 |
| q_mean | -5.271 [-13.652, +1.440] 跨0 |

**mid5 改善、final 反转说明**：iter 5 参数下 paired Δoe_fti=−5.07、Δoe_ms_peak=−5.30（力指标改善方向）、Δsuccess=−0.08（触发预警线但未过 −0.10 停止线）；iter 6 的批量更新（该 iter train realized fti=11.86，λ 升至 1.3058）使 final 参数反转为 Δoe_fti=+3.95。即单个 iter 的批量 steering 更新即可造成从「改善」到「恶化」的非单调跳变，是更新动力学不稳定的直接证据；也再次验证「只评估 final、不挑最佳 iter」的预注册纪律是必要的（若按 iter5 挑点会得出误导性结论）。

## 3. 逐 iter 轨迹

| iter | train succ | realized fti | fti−target | λ pre→post（Δλ） | sat | critic val / naive | beats naive | train q_mean |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.680 | 3.42 | -0.19 | 1.0000→0.9981（-0.0019） | 0.804 | 2.38 / 2.68 | ✓ | -26.60 |
| 2 | 0.740 | 17.26 | +13.65 | 0.9981→1.1346（+0.1365） | 0.994 | 17.03 / 17.20 | ✓ | -23.69 |
| 3 | 0.740 | 9.61 | +6.00 | 1.1346→1.1946（+0.0600） | 0.943 | 13.33 / 13.79 | ✓ | -19.19 |
| 4 | 0.680 | 6.08 | +2.47 | 1.1946→1.2193（+0.0247） | 0.921 | 12.25 / 11.76 | ✗ | -27.73 |
| 5 | 0.700 | 4.00 | +0.39 | 1.2193→1.2232（+0.0039） | 0.919 | 10.73 / 9.78 | ✗ | -22.61 |
| 6 | 0.840 | 11.86 | +8.25 | 1.2232→1.3058（+0.0825） | 0.953 | 10.90 / 9.34 | ✗ | -13.17 |

轨迹解读：
- **λ 激活机制工作正常**（v1 核心缺陷已修复）：iter 2 realized fti=17.26（偏离 target +13.65）→ λ 从 0.9981 升至 1.1346，此后随 realized fti 高于 target 持续上升至 1.3058。约束确实参与 steering loss 加权。
- **realized fti 剧烈振荡**：3.42 → 17.26 → 9.61 → 6.08 → 4.00 → 11.86。λ 每次修正伴随 overshoot 反弹，对偶更新（每 iter 一次批量）+ critic 滞后形成振荡回路。
- **residual 全程钉在 trust region 边界**：饱和率 0.80 → 0.99 → 0.92–0.95；norm_pre p90 见下表。说明 steering 梯度方向始终要求超过 tr=0.5 的步长——每 iter 行为偏移过大。
- **critic 追不上分布漂移**：标签均值随行为漂移从 ~2.4 跳到 ~17 再回落到 ~10，val MAE 在 iter 4/5/6 连续 3 次不优于 naive 全局均值基线 → 按预注册停止。

| iter | residual norm_pre mean | norm_pre p90 |
|---|---|---|
| 1 | 0.0000 | 0.0000 |
| 2 | 0.5373 | 0.6060 |
| 3 | 0.5900 | 0.6797 |
| 4 | 0.5619 | 0.6562 |
| 5 | 0.6141 | 0.7237 |
| 6 | 0.5763 | 0.6199 |

## 4. 冻结 Q 预测与真实 success/FTI 对照

| 阶段 | q_mean | success | oe_fti | 说明 |
|---|---|---|---|---|
| pre | -26.50 | 0.690 | 3.61 | Δ=0 基线 |
| mid5 | -31.77 | 0.680 | 2.63 | paired Δq=−5.27，Δfti=−5.07（同向） |
| post | -29.57 | 0.650 | 7.56 | paired Δq=−3.07，Δfti=+3.95（反向） |

- mid5 阶段 Δq 与 Δfti 同向下降（Q 降、力也降）：该 iter 参数下冻结 Q 排序与力约束不冲突；
- post 阶段 Δq=−3.07 且 Δfti=+3.95：**本次不是 frozen-Q exploitation 模式**（Q 没有上升），steering 同时伤害任务 Q 与力指标，说明恶化来源是更新动力学（过大步长下的过冲），而非目标冲突；
- 措辞边界：paired Δ 的 CI 均跨 0，以上为点估计描述，不做显著性宣称。

## 5. 结论与后续（用户已批准）

- v2 证明 remaining-FTI 约束机制**能激活**（λ 随 realized fti 上升），但暴露**更新动力学不稳定**（振荡 + critic 跟踪失败 + residual 钉在边界）。
- 下一步（预注册）：Pilot v3 **单变量改动 trust_region 0.5 → 0.25**，其余全部不变；
- 判读：振荡明显减弱且 success 不恶化 → 证实步长过大是主因；振荡减弱但无收益 → 进入 B（critic 稳定化）；振荡未减弱 → 检查 λ 更新/批量更新/critic 标签，不换第三档 trust region；任何情况下不进 5-seed。

## 6. 产物清单与 checksums

| 文件 | sha256（前16） |
|---|---|
| STOP.json | 476aa478a68cff5e |
| final_summary.json | 7d1af4e2db9eeb15 |
| iter_log.jsonl | 48e8e1c5f9e6c605 |
| mid_eval_iter_05.jsonl | 1850b81790f6bb78 |
| pilot_v2_paired_compact.csv | 49bb841358b30703 |
| post_eval.jsonl | 7d2a477949097ab4 |
| pre_eval.jsonl | 3064ebe3242b3cec |
| run_header.json | 41bd73f1beee3b07 |
| train_iter_01.jsonl | d8c05dce61ac1cae |
| train_iter_02.jsonl | 97bd98fce8d78d84 |
| train_iter_03.jsonl | 92c980b72e67b81c |
| train_iter_04.jsonl | 9d2cacb8f36a9317 |
| train_iter_05.jsonl | e0e8f31f588de464 |
| train_iter_06.jsonl | 7c24541ada589c3c |
| v2_analysis.json | d36b55c449fce4af |

（buffer_iter_*.npz 与 pilot_state.pt 为大文件，本地保留，未纳入 checksums 表；console.log 同。）
