# Steering Pilot v3 预注册计划（单变量：trust_region 0.5 → 0.25）

- 日期：2026-12-04
- 依据：Pilot v2 归档结论（`steering_pilot_v2_summary.md`，commit 86d3e77）+ 用户批准决定
- 代码：`steering/pilot_v3_run.py`（与 v2 逐行 diff 仅 44 行：docstring/OUTDIR/TRUST_REGION/header/env var/1 个额外日志字段）

## 唯一改动

`trust_region = 0.25`（v2 为 0.5）。选 0.25 而非 0.1：0.25 在 M0.5 校准范围（r∈{0,0.25,0.5}）内，
是不过度反应的最小一步；0.1 可能使 residual 影响过小，无法判断机制有效性。

## 不变项（全部沿用 v2 预注册）

- steering_lr=3e-4、λ 更新规则（对 realized episode oe_fti 对偶，λ_lr=0.01，init=1.0）、
  critic 200 / steering 100 更新、cost_target=3.61、remaining episode oe_fti 精确标签
  （逐子步 oe_sum，0.05×后缀和，同冻结指标口径）、普通 MSE + naive 全局均值基线、
  +10mm、baseline seed1、eval seeds 60000–60099 paired、train seeds 70000+、
  pre/post paired、只评估 final checkpoint、最多 20 iter × 50 eps、
  mid-eval @5/10/15（25 seeds，仅停止监控）、预算 3.5h / ~4.8 元硬上限。

## 额外记录（不改变方法）

- residual_norm_post_mean（= base 与 steered 噪声差异 ‖Δ‖ 投影后范数，episode 级）；
- residual norm pre-projection 分布（episode 级 mean，iter 级 p90 由分析聚合）；
- realized FTI 相对 target 偏差、λ 更新量（iter_log 已含，分析显式列示）。

## 停止条件（沿用 v2，不改）

loss 非有限；λ>100 或连续 10 iter 单调升；paired success 降>0.10（>0.05 预警）；
frozen_q_up_but_success_down（paired）；paired oe_ms_peak 恶化>+1N；paired oe_fti 相对恶化>10%；
约束实现失效（iter>3，fti>1.05×target 持续 3 iter 且 λ 完全不升）；
critic val 连续 3 次不优于 naive；λ 升+饱和+paired success/fti 双恶化（mid/post）；20 iter / 3.5h。

## 判读（用户批准）

- FTI 振荡明显减弱、success 不恶化 → 证实 v2 主因是步长过大；
- 振荡减弱但 success/FTI 仍无收益 → 进入 B（critic 稳定化）；
- 振荡未减弱 → 优先检查 λ 更新/批量更新/critic 标签，不换 trust region 第三档；
- 任何情况下不进 5-seed，直到出现稳定且方向正确的 pilot 信号。
