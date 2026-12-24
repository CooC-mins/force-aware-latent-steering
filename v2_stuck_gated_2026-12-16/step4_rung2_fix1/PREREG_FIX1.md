# Step 4 Rung-2 fix1 重跑预注册（2026-12-24 16:27，先于任何本目录训练数据产生）

> 依据：AGENTS.md 铁律 3（新实验先冻结假设、门、seed 段、代码哈希）、铁律 5（append-only）、
> CHANGE_LOG `CL-002`、用户 2026-12-24 指示「时间不重要，结果最重要。修吧」。

## 1. 实验性质与依据

- 首训（`step4_rung2/`，3018 回合）因 `_bounded_mu` 在原点雅可比为 0 的实现缺陷，
  `mu_head` 全程未更新、`act_deterministic` 实际注入 `w≡0`，被判定为**无效训练载体测试**
  （首训数据原样归档保留，不删、不改、不续跑）。
- 本次为同一预注册方法（执行书 §4.5 Rung-2 力螺旋记忆球面高斯 PPO）在**纯缺陷修复后**的全新重跑。
  不宣称对首训验证集结果做任何事后挽救；`step4_rung2_fix1` 独立成目录，报告与首训并列披露。

## 2. 冻结假设与门（全部沿用执行书，不做任何放宽或挪动）

- **H1（机制修复生效）**：训练迭代后 `mu_head.weight` 不再为 0，评估时确定性 `mu` 的 `||w||`
  不再恒为 0；策略对 N(0,I) 先验的 KL 与回合成功率曲线出现可学习性演化（而非全程钉死在先验噪声）。
- **H2（验证集优于 Rung-1 / 达标预演）**：在开发验证段 `79500–79599`（100 局配对）上：
  - 主门沿用 §2.4（封箱前预演判读）：
    - `G1`：`succ(rung2) >= max(succ(baseline)+0.02, succ(adm15)+0.05)` 且 easy 保留率 ≥0.92（同时报 Wilson 95% CI 与 INDETERMINATE 口径）；
    - `G2`：`hard 恢复率 >= 0.25`（`hard` = 同批 `baseline` 失败的种子子集）；
    - `G3`：相对 `baseline` 的 `Δoe_fti`（及若可得 `oe_ms_peak`）配对 95% CI 上限 `< 0`（注明 baseline 臂 Step3 缺 `oe_ms_peak` 的历史限制）；
  - 阶梯叙事门：rung2 相对 `rung1` 配对 Δsucc 及其 bootstrap 95% CI（B=10000，boot_seed=20261223，沿用 analyze_step4）。
- **H3（诚实负结果预案）**：若完整 3200 回合训练后验证集仍未过 G1/G2 点估计或仍不优于 Rung-1，
  如实报告负结果与归因，**不通过反复改奖励/改 lr 救门**；下一步调整须另立新变更与预注册。
- **封箱纪律**：`81000–81199` 严禁触碰（`eval_step4.py` 已加硬守卫）。仅在验证集达标、向导师/用户报批后才可一次性评测。

## 3. Seed 段与数据口径（与首训完全一致）

- 训练快照库：`step2_snapshot/stuck_snapshots_merged.pkl`（260 个快照，源自训练段 `760000–760999`），
  sha256 前16 `0028cc47d3ea39fe`；disp tier 标签 `tier_rederive_disp.jsonl` sha256 前16 `a90f16c5fd7f840b`。
- C 档走丢型（22 个）采样权重 ×0.25；采样器 seed `EpisodeRNGSync.derive_seed(0, 0, "v2_rung2_sampler")`。
- 每快照 episode 动作流 seed：`sha256("v2_rung2_recovery:{derived_seed}:{visit}")[:4]`（不变）。
- 开发验证段：`79500–79599`（100 局，+10mm 偏移，`SALT=v2_dev_eval_v1`，ps=1..5 轮转，与 Step3 冻结四臂逐位配对）。
- 封箱测试段：`81000–81199` **UNTOUCHED**。

## 4. 冻结超参与唯一非超参差异

| 项 | 值（与首训 meta 完全一致） |
|---|---|
| obs / act | 63D / 28D，hidden=256，r_max=2.5 |
| PPO | γ=0.99, λ=0.95, clip=0.2, lr=3e-4, epochs=4, minibatch=512, vf=0.5, ent=0.005, kl=0.02, grad_clip=0.5 |
| 奖励 | 成功 +1.0 终止；z 进展 20·clip(Δz_min,0,0.015)（15mm 封顶）；顺应惩罚累计硬顶 −0.075 |
| 回合上限 | 25 chunks（GAE 超时 terminal v_next=0，不变） |
| total_episodes | **3200**（50 个完整 64 回合迭代；满足执行书 ≥3000） |
| max_hours | **0（不限时）**——唯一运行层面差异：取消 4.5h 硬顶以免截断迭代；不改变任何算法/统计口径 |

- 看门狗：`early-stop-thresh=-1`（关闭按 succ200 早停截断，确保跑满 50 个完整迭代）、`global-hours=0`
  （不自毁）；训练正常打出 `TRAIN_DONE` 后，宽限 60s（非 600s，因会话在线持续监控）自动接力评测
  `ckpt_latest.pt`（确定性 `mu` 口径，默认评估口径）与 `analyze_step4.py`。

## 5. 冻结代码指纹（sha256 前 16）

| 文件 | sha256 前16 |
|---|---|
| `src/steer_comply/wrench_ppo.py` | `cf716af9db237aa8` |
| `src/steer_comply/recovery_env.py` | `2aca0df9d1898fc6` |
| `v2_stuck_gated_2026-12-16/step4_rung2/train_rung2_ppo.py` | `f6fa7fc9314bf132` |
| `v2_stuck_gated_2026-12-16/step4_rung2/eval_step4.py` | `72d190fdbf70ade6` |
| `v2_stuck_gated_2026-12-16/step4_rung2/analyze_step4.py` | `b4bb781bf5bec237` |
| `v2_stuck_gated_2026-12-16/step4_rung2/test_rung2_unit.py` | `f3a7cff76aa38c20` |
| `v2_stuck_gated_2026-12-16/step4_rung2/watchdog_step4.py` | `74df2b1895d7c88d` |

单测基线：`test_rung2_unit.py --env` **19/19 PASS**（含新增 T2d 原点雅可比=I、T2e PPO 梯度链 unblock）。
输出目录：`v2_stuck_gated_2026-12-16/step4_rung2_fix1/`（append-only；断点续跑仅允许同代码哈希）。
