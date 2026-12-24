# Steering Pilot v5 预注册计划（唯一改动：steering 参数跨 iter EMA 阻尼 β=0.5）

- 日期：2026-12-04（DS 纠错后最终定稿，替换上一版）
- 依据：v4a 归档（`steering_pilot_v4a_summary.md`，tag `pilot-v4a-archive`）——
  spike 出现在 critic 仍赢 naive 的 iter（iter1 最佳 0.826 / iter4 0.991），critic 崩坏在 spike 之后；
  振荡主通道 = 批量 steering 更新本身，critic 噪声非必要条件。正中预注册分支
  「critic 稳但 spike 仍在 → v5 steering 更新阻尼」。
- 代码：`steering/pilot_v5_run.py`（本计划批准后锁定）

## 唯一改动

**独立 EMA network**：β=0.5，每 iter 一次 θ_ema ← 0.5·θ_ema + 0.5·θ_raw。
raw network 正常训练（Adam 状态不动——EMA 不覆盖在训网络，避免动量/二阶矩失配导致
失败时分不清阻尼不够还是优化器失配）；**rollout 和 eval 一律用 EMA network**；
日志同记 raw/EMA 参数范数与 ‖θ_ema−θ_raw‖。
预期机制：EMA 把单步参数变动减半，iter5→iter6 式反转幅度应显著收窄；若真如此，
oscillation 的「单步级非单调」特征应消失。

## mid-eval 调整

- **mid@5 升 100 paired seeds**（反转主证据；25 的 CI 只能当诊断）；
- **mid@10/15 取消**；
- 反转判据写死：Δfti_final 比 Δfti_mid@5 恶化 **>1N**，或 Δsuccess_final 比 mid@5 差 **>3pp**。

## 其余全部照 v4a

critic 配置（400 steps/minibatch 8192/cap 800 recency FIFO/warmup 61000–61099 100 eps 只训 critic/
固定验证集 warmup+iter1 池 20% 冻结终身）、trust_region=0.25、λ 规则（对 realized episode oe_fti
对偶，target=3.61）、停止规则、三段 seeds（eval 60000 / warmup 61000 / train 62000+）、
paired 协议（pre/post 60000–60099，只评估 final）、硬上限 3.5h / ~4.8 元、分段计时先行。

## 预算联动（分段计时，超线砍 N_ITERS）

- eval 段 300 eps（pre 100 + mid@5 100 + post 100），train 段 1050 eps（warmup 100 + 17×50）；
- 实测费率（v4a smoke 9.21/9.43s、v4a 实际 9.09/9.05s）：18 iter 预测 3.66h > 3.5h → **砍到 N_ITERS=17**（预测 3.27h，v4a 实际费率口径 3.16h），在帽内。

## 判据（数值化，预注册）

**主判据**：
- A₄ ≤ 5.2（= 0.5×A_v3=10.4）——严线；
  **A₄ 严格性注记（预注册写入，非事后开口子）**：若 A₄ 落在 5.2–7 区间**且** spike 频率下降、
  单步反转消失，判「部分改善」交人工看轨迹，不机械判死；
- 单 iter realized FTI ≤ 7.22（= 2×3.61）；
- **final-vs-mid@5 单步反转消失**：|Δfti_final − Δfti_mid| ≤ 1N 且 Δsuccess 差 ≤ 3pp。

**次判据**：
- success：只写「点估计未明显下降」，**禁写非劣成立**（100 seeds CI±7pp 证不了 5pp 非劣；
  正式 5-seed 主表的 non-inferiority 样本量按 CI 宽度设计 300–400 eps/condition，单独立项）；
- 点估计方向（描述性，FTI 改善补报 median/win rate/worst-case）；
- critic 跟踪分级（强=赢 naive ≥10% / 弱=赢不足 10% / 不跟踪，描述性）；
- sat 轨迹（注记：sat 可能独立于更新阻尼——若 v5 稳住振荡但 sat 仍钉 0.9+，
  下一个要审的是**目标尺度匹配**（λ·C 与 −Q 的相对梯度量级），不要一路加阻尼加到底）。

## 命名与决策树注记

- 本次是 **v5**（steering 参数 EMA）；**v4b = critic EMA 保留在架子上**（v5 若 critic 再次早期就崩再回来取）；
  v4a+（加 critic steps）同架；
- 不复跑 v4a：复跑确认只对通过的 pilot 有意义；
- 「方向第二次复现」仍是点估计：两次不显著不等于一次显著，不能合并，作用是支撑「v5 值得跑」；
- 任何情况下不进 5-seed，直到出现稳定且方向正确的 pilot 信号；v5 通过 → 同配置重复一次 v5 → 正式 5-seed。
