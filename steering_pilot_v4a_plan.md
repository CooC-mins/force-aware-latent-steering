# Steering Pilot v4a 预注册计划（更新稳定化：buffer + critic steps，EMA 不开）

- 日期：2026-12-04
- 依据：v3 归档（`steering_pilot_v3_summary.md`，tag `pilot-v3-archive`）+ 指挥部预注册收紧 6 条
- 代码：`steering/pilot_v4a_run.py`（本计划批准后锁定）

## 三处改动（仅此三处，归因干净）

1. **缓冲跨 iter 累积**，cap **800 episodes**，recency FIFO；
2. **独立 warmup seeds 61000–61099** 跑 100 eps **只训 critic**（400 步 minibatch）；
   不碰 pre-eval 数据，warmup 期间 steering 保持 Δ=0；
3. **critic 每 iter 固定步数 = 400**（整数写死；v3 当前值 N=200，v4a = 2N），
   **minibatch = 8192** 从训练子集采样，步数不随缓冲增长。

EMA：**开关不存在**（代码中无任何 EMA）；v4a 失败归因后由 v4b 单独加。

## 预注册收紧（指挥部 6 条，写死）

1. `critic_steps_per_iter = 400` 整数写死（注释：v3 N=200，v4a=2N；复现只看 config）；
2. **固定验证集**：warmup+iter1 的 episode 池（150 eps）按 episode 划 20%（`ep_seed%5==0` → 30 eps），
   冻结终身（`val_episodes.json` + `val_data.npz` 独立冻结保存，不受 FIFO 影响）；
   同一 episode 的 chunks 不跨 train/val；后续 iter 的 episode 全部只进 train；
3. **FTI 振幅判据公式**：`A = max(FTI_1..k) − min(FTI_1..k)`；
   v3 基线 `A_v3 = 13.8 − 3.4 = 10.4` → **v4a 通过线 A ≤ 5.2**（= 0.5×A_v3）；
   **辅判据**：任一 iter realized FTI ≤ 7.22（= 2×3.61）。两数逐 iter 进 iter_log（回报判据，非停止条件）；
4. **预算公式**：eval 段含 pre/post + 3 次 mid-eval 共 275 eps，train 段含 warmup+train 共 1100 eps；
   `275×t_eval + 1100×t_train + 20×t_update > 3.5h` → 砍 train cap 到 16–18 iter（下限 16）再启动；
   t_eval / t_train 分别实测，禁止按统一 8.9s 估算放行。
   **计时结果（smoke 实测）：t_eval=9.21s、t_train=9.43s、t_update≈2.6s；20 iter 预测 3.60h 超线 → N_ITERS=18 写死（预测 3.34h）**；
5. seeds 三段不相交：**eval 60000–60099 / warmup 61000–61099 / train 62000+**，写进 run_header 与日志头部；
6. v4a 通过 → **同配置重复一次 v4a**（稳定性复现）→ 正式主表仍 **5-seed**；3-seed 只作中间检查，不进主表。

## 不变项（全部与 v3 相同）

- trust_region=0.25、steering 100 步全批量更新、lr_steering=3e-4；
- λ 规则（对 realized episode oe_fti 对偶，λ_lr=0.01，init=1.0，target=3.61）；
- remaining episode oe_fti 精确标签（逐子步 oe_sum，0.05×后缀和）、普通 MSE、naive 全局均值基线；
- +10mm、baseline seed1、pre/post paired（60000–60099）、只评估 final checkpoint、
  mid-eval @5/10/15（25 seeds，仅停止监控）、硬上限 3.5h / ~4.8 元；
- 停止规则不动：loss 非有限；λ>100 或连续 10 iter 单调升；paired success 降>0.10（>0.05 预警）；
  frozen_q_up_but_success_down（paired）；paired oe_ms_peak 恶化>+1N；paired oe_fti 相对恶化>10%；
  约束实现失效（iter>3，fti>1.05×target 持续 3 iter 且 λ 完全不升）；
  **critic val 连 3 次不优于 naive（在固定验证集上评估）**；λ 升+饱和+paired 双恶化（mid/post）。

## 回报判据（预注册，启动后逐 iter 对照）

1. critic val 是否**连 3 次赢 naive ≥10%**（val_mae ≤ 0.9×naive，固定验证集上）；
2. FTI 振幅收敛：A ≤ 5.2 且任一 iter FTI ≤ 7.22；
3. residual sat 是否 <0.8；
4. paired success 非劣（Δsuccess > −0.05）；
5. 是否 iter6 前早停。
