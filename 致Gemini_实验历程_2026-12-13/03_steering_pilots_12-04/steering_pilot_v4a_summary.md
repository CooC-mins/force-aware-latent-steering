# Steering Pilot v4a 归档分析（更新稳定化 bundle：buffer cap800 FIFO + warmup critic + 固定 400 步 minibatch）

**定性结论（DS 纠错后措辞）：点估计方向描述性复现转正（v3/v4a 两次），但不构成稳定信号，不进入 5-seed；spike 时序证据表明振荡主通道是批量 steering 更新本身，critic 噪声不是必要条件。**

- 归档日期：2026-12-04；代码 commit：`778b008`（运行时代码 = commit 778b008 锁定版）
- 配置：trust_region=0.25；critic_steps_per_iter=400（整数写死，v3 N=200→2N），minibatch=8192；buffer cap=800 recency FIFO；warmup seeds 61000–61099 100 eps 只训 critic；seeds 三段不相交（eval 60000-60099 / warmup 61000-61099 / train 62000+）；EMA=absent (hard off; v4b only)；N_ITERS=18（计时砍 cap 后写死）
- 固定验证集：warmup+iter1 episode 池 150 eps → 30 eps（20%），val_episodes.json/val_data.npz 冻结终身
- 规模：pre 100 + warmup 100 + train 7×50 + mid@5 25 + post 100 = 575 eps；用时 5330s ≈ 1.48h（≈2.4 元）
- 停止原因：`critic_val_worse_than_naive_x3(iter7)`（iter 5/6/7 固定验证集 val MAE 连续 3 次不优于 naive）

## 1. paired post-eval（final=iter7 参数，100 pairs，bootstrap B=2000 seed=20261204）

| 指标 | pre | post | paired Δ [CI95] |
|---|---|---|---|
| success | 0.690 | 0.680 | -0.010 [-0.080, +0.060] 跨0 |
| oe_ms_peak | 9.12 | 7.59 | -1.531 [-3.466, +0.441] 跨0 |
| oe_fti | 3.61 | 2.41 | -1.193 [-3.591, +0.385] 跨0 |
| q_mean | -26.50 | -26.82 | -0.324 [-6.402, +5.756] 跨0 |

**paired Δoe_fti 分布补报（防均值被少数 seed 拉动）**：median=+0.000，win rate=37/100（37%），worst-case max Δ=+15.54，best-case min Δ=-106.69。

**success 口径（两套线分开）**：pilot 停止规则的 −0.05 预警/−0.10 停止是点估计触发器（管要不要停），本轮点估计 −0.010 未触发；但 v1.1 的非劣是 CI 口径（管能不能下结论）——CI 下限 −0.080 越过 −5pp 非劣界，**只能说「点估计 −0.010，CI 未排除 5 点下降，未观察到明显下降」，禁写非劣成立**。推论：100 seeds 配对 CI 约 ±7pp，天然证不了 5pp 非劣；正式 5-seed 主表若写 non-inferiority，样本量需按 CI 宽度设计（300–400 episodes/condition 量级），单独立项，本轮不改。

## 2. mid@5 paired（25 seeds，iter5 参数）与 final 反转

| 指标 | mid@5 paired Δ | post(final) paired Δ |
|---|---|---|
| success | -0.080 [-0.200, +0.000] 不跨0 | -0.010 [-0.080, +0.060] 跨0 |
| oe_ms_peak | -5.437 [-9.879, -1.657] 不跨0 | -1.531 [-3.466, +0.441] 跨0 |
| oe_fti | -6.426 [-15.725, -0.981] 不跨0 | -1.193 [-3.591, +0.385] 跨0 |
| q_mean | -6.551 [-15.310, -0.108] 不跨0 | -0.324 [-6.402, +5.756] 跨0 |

mid@5（25 seeds，仅诊断用）：Δfti=−6.43、Δpeak=−5.44、Δq=−6.55、Δsuccess=−0.08（点估计预警线触发）；iter7 final 回到 Δfti=−1.19。**再次观察到 iter 级非单调反转**（v2 的 iter5→6、本轮 iter5→7 同型）——这是 v5（steering 参数 EMA 阻尼）的直接动因。

## 3. 逐 iter 轨迹与 spike-critic 时序证据（关键证据，报告曾漏读）

| iter | realized fti | spike>7.22 | critic val ratio | beats naive | sat | λ |
|---|---|---|---|---|---|---|
| 1 | 8.96 | ⚠ | 0.826 | ✓(≥10%) | 0.848 | 1.0535 |
| 2 | 2.80 | — | 0.854 | ✓(≥10%) | 0.920 | 1.0454 |
| 3 | 2.49 | — | 0.881 | ✓(≥10%) | 0.911 | 1.0342 |
| 4 | 10.14 | ⚠ | 0.991 | ✓ | 0.978 | 1.0995 |
| 5 | 3.95 | — | 1.034 | ✗ | 0.940 | 1.1029 |
| 6 | 2.97 | — | 1.078 | ✗ | 0.910 | 1.0965 |
| 7 | 2.19 | — | 1.138 | ✗ | 0.929 | 1.0822 |

**spike-critic 时序（因果链扳回）**：v4a 的核心假说是「critic 噪声→梯度噪声→振荡」，若成立，spike 应出现在 critic 崩掉的 iter。实测相反：**iter1 的 spike（8.96）出现在 critic 跟踪最强（ratio 0.826，赢 naive 17.4%）的时刻，iter4 的 spike（10.14）出现在 critic 仍赢（0.991）的时刻**；critic 衰减（iter5–7 ratio 1.034→1.138）发生在 iter4 spike **之后**——时序上更像 spike 导致分布漂移、固定 val 变陈旧，critic 才跟丢，而不是反过来。结论：**振荡主通道是批量 steering 更新本身，critic 噪声不是必要条件**；v4a bundle 的功劳是把 critic 早期跟踪修好，同时用反证把锅从 critic 身上卸掉。

**归因收窄（DS 修正）**：只能说「v4a bundle（warmup+累积缓冲+固定步数）改善了早期 critic 跟踪」（bundle effect）；组件级归因（warmup vs cap vs 固定步数各自贡献）待消融，不能写成「归因清晰」。

## 4. FTI 振幅与预注册判据核对

- 窗口对齐口径（前 4 iter）：A₄ = 10.14 − 2.49 = **7.64**（v3 基线 10.4 → −26%），> 5.2 严线；
- 全序列口径：A = 7.95，同样 >5.2——两种口径都失败，不存在判据冤枉它的情况；
- spike >7.22 共 2 次（iter1=8.96、iter4=10.14）；
- critic val 连 3 次赢 naive ≥10%：**iter1–3 首次达成**（0.826/0.854/0.881），但不持久（iter5–7 连输→停止）；
- sat 0.85–0.98 仍钉边界（✗）；success 点估计未明显下降（口径见 §1）；iter7 停止（非 iter6 前早停）。

## 5. 结论与后续（DS 纠错后定稿）

- **描述性复现注记**：v3 final（Δfti=−1.22、Δsuccess=0.000）与 v4a final（Δfti=−1.19、Δsuccess=−0.010）落在同一点估计方向，CI 全跨 0——两次不显著不等于一次显著，不能合并、不能宣称显著；其作用是支撑「v5 值得跑」，不支撑任何论文 claim；
- 预注册决策树分支：「critic 稳但 spike 仍在 → v5 steering 更新阻尼」；iter1–4 critic 是稳的（3 强+1 弱），spike 两次都在这段时间内——正中该分支；
- **v5（唯一改动）**：独立 EMA network（β=0.5，每 iter 一次 θ_ema←0.5θ_ema+0.5θ_raw），rollout/eval 用 EMA，raw 正常训练（Adam 状态不动）；其余全部照 v4a；mid@5 升 100 paired（反转主证据），mid@10/15 取消；命名注记：v4b=critic EMA 保留在架子上（v5 若 critic 再次早期就崩再回来取），v4a+（加 critic steps）同架；
- 不复跑 v4a：复跑确认只对通过的 pilot 有意义，v4a 未通过；
- 注记：若 v5 稳住振荡但 sat 仍钉 0.9+，下一个要审的是目标尺度匹配（λ·C 与 −Q 的相对梯度量级是否让网络永远想要超过 tr 的扰动），不要一路加阻尼加到底。

## 6. 产物清单与 checksums

| 文件 | sha256（前16） |
|---|---|
| STOP.json | 5a51fbddbb1cdbf1 |
| final_summary.json | a1a444386ce865b0 |
| iter_log.jsonl | 96adfe998e8b4863 |
| mid_eval_iter_05.jsonl | bdbcb99b7e375f4c |
| pilot_v4a_paired_compact.csv | b6fc2c6bb29e0de3 |
| post_eval.jsonl | 0e36fdc7f06c5330 |
| pre_eval.jsonl | 5ae4389e4d3168b2 |
| run_header.json | 3948fac40c82c5a3 |
| train_iter_01.jsonl | 730464ec23ddcb00 |
| train_iter_02.jsonl | 6ce4581ee249b971 |
| train_iter_03.jsonl | 832a055396c7d012 |
| train_iter_04.jsonl | 6fdcf5d5e5a82e85 |
| train_iter_05.jsonl | ab524dca66c5122c |
| train_iter_06.jsonl | 53863c5f65a6a975 |
| train_iter_07.jsonl | 984db5d0ccab3e41 |
| v4a_analysis.json | 958cdf0ba6947b3d |
| val_episodes.json | 015cbedede51e922 |
| warmup.jsonl | da574f84cf2508b5 |

（buffer_*.npz、pilot_state.pt、console.log 为大文件本地保留，未纳入表。）
