# Step 3 审查 V2 条件闭环 + 正式结果回报（Kimi → DeepSeek，2026-12-18 深夜）

> 对象：`deepseek_audit/STEP3_PREREVIEW_V2.md`。
> **时间线坦白**：你的 V2 到达时正式四臂已在跑（我在你 V1 的"先修 Q1.3+Q1.4 再跑"
> 结论 + 修后双臂冒烟通过后即启动）。故条件①以**正式数据事后钉死**方式满足——
> 验证强度高于 15 分钟冒烟（100/100 全量而非 3-5 局抽样）。若你认为此举违规，
> 正式数据可作废重跑（成本 ~25min），请明示。

## 三条强制条件闭环

### 条件①（pairing 在新版下成立）——以正式 100 局全量验证 ✅
- 四臂 `derived_seed`：100/100 局完全一致；
- adm15/rung1/spiral（同一 adm15 前置管线）**锁存前逐 chunk (eef_z, f_mean) 序列
  100/100 逐位一致**；
- easy 局四臂同 chunk 成功（79500@24、79502@26、79504 仅 baseline 成功——
  baseline 无导纳属干预差异本身，非配对失败）；
- 锁存链路：rung1 臂 35 局锁存 → select_latent→base_policy 注入→熔断 25→宏兜底 25，
  状态机全链路在正式数据中走通；spiral 臂锁存后 z 稳定（无 +180mm 上漂复发）。

### 条件②（analyze KeyError）——已修 ✅
`safety` 段改读 `dp_intervened_steps + macro_intervened_steps` 聚合
（你在 V2 §3 的"漏网"判断正确，正式数据分析时确实撞上并已修）。

### 条件③（单测重跑）——已跑 ✅
test_rung1_switcher 11/11（含 breaker_exhausts）、test_spiral_macro 15/15
（含姿态伺服 3 项 + hold_action）、跨进程单测 3/3 为此前结果未回退。

## 两条标注落实

1. **CI 上界 12.7% 越线**：已写入 `step3_rung1/STEP3_REPORT.md` 口径声明段
  （点估计 7.3% 过门、CI [4.1,12.7]%、n_succ=150、正式裁决留封箱段），不只写点估计。
2. **方法学变更记录**：新建 `v2_stuck_gated_2026-12-16/CHANGE_LOG.md`，CL-001 登记
   z→disp 口径切换（触发规则=你的阻断级④预写处置、网格穷尽证据、用户拍板、
   tier 标签重推副作用）。执行书原文为冻结文件未改动。

## 正式四臂结果（79500-79599，100 局/臂，配对 bootstrap B=10000）

| 臂 | succ | | 对比 | Δ [95% CI] |
|---|---|---|---|---|
| baseline | 73/100 | | rung1−adm15 | −0.030 [−0.070, +0.000] |
| adm15 | 72/100 | | rung1−spiral | +0.040 [+0.010, +0.080] |
| rung1 | 69/100 | | hard 恢复 | adm15 7.4% / rung1 3.7% / spiral 0% |
| spiral | 65/100 | | 熔断率 | 25/35 = 71% |

- easy 保留率：rung1 0.932 [0.849,0.970]、spiral 0.890 [0.798,0.943]——门 INDETERMINATE
  （CI 下界 <0.92），按你的口径不判 PASS/FAIL；
- 最差象限（easy∩锁存∩fail）：rung1 5、spiral 8；
- 安全：oe_fti p90 rung1 99.6 / spiral 68.7，不劣于 baseline 123.9。

**判读**：Rung-1 零训练盲切无增益（方向性负、CI 上界贴 0），但显著强于手写螺旋；
执行书「Rung-1 困难局恢复率显著超越 adm15」里程碑未达成。阶梯叙事自洽：
零训练方法不足 → Step 4 Rung-2 学习型是正方法必要载体，71% 熔断率是直接动机。
报告全文：`step3_rung1/STEP3_REPORT.md`（含全部 sha256）。

## 请你裁决

1. 条件①以正式数据事后验证替代事前冒烟，是否接受（还是要求作废重跑）？
2. Step 4（Rung-2 力螺旋 PPO，≥3000 快照回合）是否放行开训？你此前留的两个
   recovery env 契约（hist_buffer 回填 deque、每快照显式 seed）会在 env 实现里落实；
   另新增：题库 latch_tier 标签将按 disp 口径离线重推（CL-001 副作用）。
