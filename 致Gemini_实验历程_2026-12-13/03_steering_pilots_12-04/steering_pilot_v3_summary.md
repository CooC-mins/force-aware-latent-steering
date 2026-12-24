# Steering Pilot v3 归档分析（单变量 trust_region 0.5→0.25）

**定性结论（预注册措辞）：点估计方向首次转正，但动力学不稳定，不构成稳定信号，不进入 5-seed；步长假说排除（tr 减半不改振荡形态）。**

- 归档日期：2026-12-04；代码 commit：`2918823`（运行时代码 = commit 66b53f3 锁定版）
- 配置：trust_region=0.25（v3 唯一改动），其余与 v2 相同：cost_target=3.61，λ_lr=0.01，普通MSE critic/200更新，steering/100更新，lr=0.0003，+10mm/baseline seed1
- 规模：pre 100 + train 4 iter × 50 + post 100 = 400 eps；用时 2767s ≈ 0.77h（≈1.3元）
- 停止原因：`critic_val_worse_than_naive_x3(iter4)`（iter 4 起 critic val MAE 连续 3 次不优于 naive；iter 5 未执行故无 mid-eval 数据）

## 1. paired post-eval（final=iter4 参数，100 pairs，bootstrap B=2000 seed=20261204）

| 指标 | pre | post | paired Δ [CI95] |
|---|---|---|---|
| success | 0.690 | 0.690 | +0.000 [-0.070, +0.070] 跨0 |
| oe_ms_peak | 9.12 | 7.35 | -1.774 [-3.743, +0.144] 跨0 |
| oe_fti | 3.61 | 2.39 | -1.220 [-3.757, +0.723] 跨0 |
| q_mean | -26.50 | -26.81 | -0.315 [-5.568, +5.272] 跨0 |

配对分布：success 6 升 / 6 降 / 88 持平；oe_fti 42/100 seeds 改善。
**首次出现 success 完全保持（Δ=0.000）+ 力指标点估计改善方向（fti −33.8%、peak −1.77N）的 final 结果**（v1: fti +98%、v2: +109% 均为恶化方向）。措辞边界：CI 全跨 0，以上为点估计描述，不做显著性宣称；tail 保护线按点估计判定——本轮点估计未越线。

## 2. 逐 iter 轨迹

| iter | train succ | realized fti | fti−target | λ pre→post（Δλ） | sat | critic val / naive | beats | train q_mean |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.680 | 3.42 | -0.19 | 1.0000→0.9981（-0.0019） | 0.867 | 2.38 / 2.68 | ✓ | -26.60 |
| 2 | 0.800 | 13.80 | +10.19 | 0.9981→1.1000（+0.1019） | 0.997 | 9.08 / 7.36 | ✗ | -19.87 |
| 3 | 0.740 | 5.35 | +1.74 | 1.1000→1.1173（+0.0174） | 0.959 | 6.89 / 5.97 | ✗ | -20.31 |
| 4 | 0.620 | 8.28 | +4.67 | 1.1173→1.1640（+0.0467） | 0.954 | 7.53 / 5.87 | ✗ | -29.29 |

| iter | norm_pre mean | norm_pre p90 | norm_post mean | norm_post p90 |
|---|---|---|---|---|
| 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 0.2717 | 0.3148 | 0.2483 | 0.2500 |
| 3 | 0.3841 | 0.4388 | 0.2500 | 0.2500 |
| 4 | 0.2926 | 0.3555 | 0.2463 | 0.2500 |

轨迹解读：
- **振荡未减弱**：realized fti 3.42 → 13.80 → 5.35 → 8.28（v2: 3.42 → 17.26 → …）；iter2 spike 仅 −20%，模式与 v2 相同。Δ 范数上限减半（0.25）未能消除第一次批量更新后的失稳；
- **residual 仍钉边界**：norm_post p90 恒等于 0.2500（=tr），sat 0.95–0.997；norm_pre p90=0.31–0.44 仅略超 tr——原始范数需求已随 tr 减半而降低，但梯度方向仍把 residual 推到边界；
- **critic 失败更早**：iter 2 起 val MAE 连续 3 次不优于 naive（v2 从 iter 4 起）→ iter 4 早停，mid-eval 未执行；
- **λ 激活正常**：1.0 → 1.164（realized fti 高于 target 时单调上升）。

## 3. 冻结 Q 与真实 success/FTI 对照

- paired Δq_mean=−0.31（CI 跨 0），Δsuccess=0.000，Δfti=−1.22：Q 基本持平、success 持平、力改善——
本轮没有出现 v1 的 frozen-Q exploitation（Q 升+success 降），也没有 v2 的 Q/力同恶化；
描述性事实：v2 的 iter5 参数（mid-eval Δfti=−5.07）与本轮 iter4 参数同呈改善方向，而 v2 的 iter6 单次批量更新将其反转——**失稳源头指向「每 iter 一次的批量 steering 更新」本身**，而非 critic 标签或 λ 规则。

## 4. 结论与后续（用户已批准）

- 点估计方向首次转正但不稳定 → **不构成「稳定且方向正确」信号，不进 5-seed**（预注册硬性规则）；
- **步长假说排除（tr 减半不改振荡形态）**：不再换 trust region 第三档；
- 下一步 = Pilot v4a（B 路径，稳定化三改动）：① 缓冲跨 iter 累积 cap 800 episodes recency FIFO；② 独立 warmup seeds 61000–61099 跑 100 eps 只训 critic（不碰 pre-eval 数据）；③ 每 iter critic 固定步数 = 2×v3（400 步）minibatch 采样，不随缓冲增长。EMA 不开（v4a 失败归因后由 v4b 单独加）。trust_region=0.25、steering/λ/停止规则/配对评估协议全部不动。

## 5. 产物清单与 checksums

| 文件 | sha256（前16） |
|---|---|
| STOP.json | a993dad4fa26a920 |
| final_summary.json | 5344ff50fb3eb8de |
| iter_log.jsonl | fd181d074a568a0f |
| pilot_v3_paired_compact.csv | aa0736d2db6a9a9e |
| post_eval.jsonl | 1e73607bda6944e2 |
| pre_eval.jsonl | 5ae4389e4d3168b2 |
| run_header.json | 0ce66b5e42b109cd |
| train_iter_01.jsonl | 03ced2858324a624 |
| train_iter_02.jsonl | 23758430ff2e9d36 |
| train_iter_03.jsonl | 58f067c14994dc30 |
| train_iter_04.jsonl | 292cbb0c6f2cef99 |
| v3_analysis.json | a24dceec13b7e9ab |

（buffer_iter_*.npz、pilot_state.pt、console.log 为大文件本地保留，未纳入表。）
