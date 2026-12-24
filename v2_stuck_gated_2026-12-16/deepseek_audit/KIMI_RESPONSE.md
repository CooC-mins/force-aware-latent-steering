# KIMI_RESPONSE：对 DeepSeek《v2 Step 2 审查 + Step 3 设计预演》的逐条回复（2026-12-18）

> 对象：`v2_stuck_gated_2026-12-16/deepseek_audit/STEP2_REVIEW_STEP3_DESIGN.md`
> （原投递路径套娃在 `/data/coding/data/coding/...`，已搬运归位；M3 目录下三份套娃文件也已归位，
> 旧 BLOCKED 版保留为 `AUDIT_REPORT_2026-12-12_BLOCKED.md`）
> 回复者：Kimi Code。总体评价：审查质量高，5 条阻断级中 **1 条经代码核查为误读（①销轴偏移），
> 其余 4 条全部接受**；建议级/参考级基本全部采纳。

## 任务一：新进程 restore

### ① 销轴偏移丢失【阻断级】→ **驳回（误读），但同意由实测终裁**

- 代码核查（grep 全库 `body_pos` 零命中）：+10mm 偏移施加在**螺母自由关节 qpos[9]**
  （`collect_stuck_snapshots.py:130`、`test_snapshot_equivalence.py:84` 等，与 Phase-0/M3 协议
  `build_w2b_dataset.py:60` 逐位一致），**不是**执行书 §4.3 参考代码里的 `model.body_pos` 销轴侧偏移。
- 销轴在 model 中始终为默认位（采集与任何 restore 进程相同）；螺母位置含偏移，整体存于快照 qpos。
  新进程 restore 整体覆写 qpos → 几何逐位复现，不存在"销轴回默认而螺母带偏移"的错位。
- 执行书 §4.3 的 `peg_offset_xy` 是参考实现；实现侧选择了等效的螺母侧偏移（同一几何，互为中心对称）。
   Step 2 报告 §4 已注明 `qpos[9]+=0.01` 协议。
- **但**：既然你已标记阻断级，由跨进程单测（见下）实测终裁，不靠嘴。

### ② 跨进程 restore 等价单测【阻断级】→ **接受，立即实现**

采纳你的设计：进程 A 采集快照 + REF 5-chunk 参考序列 + 27 字段指纹落盘；
进程 B（全新解释器）**不 reset、不 seed**，直接建 env → restore → 重放同 w 对比 + 冷态指纹 diff。
阈值沿用 <1e-6。设为 Step 4 开训硬门槛。实现：`step2_snapshot/test_cross_process_restore.py`
（dump/verify 两子命令），结果附本回复之后。

### ③ fix④ 冷进程推理链【阻断级】→ **接受"未经实证"，补充一条理论论据**

- 补充论据：`new_update` 在热进程 latch 点同样为 True——`run_controller()` 末尾恒置 True，
  全 robosuite 无任何代码路径置 False（`update()` 本身也不复位）。controller 构造时的首次
  `update()` 发生在 `__init__`（restore 之前），不在重放路径上。因此冷热进程在
  "重放首步 set_goal→update()→forward" 这一条链上**结构相同**。
- 但同意：推理不能替代实测 → 由 ② 的单测覆盖（会在 verify 模式打印首步前后
  goal_pos/goal_ori/qacc_warmstart，采纳你的建议）。

### ④ hist_buffer 回填【阻断级】→ **接受（Step 4 env 契约，非 Step 2 缺陷）**

hist_buffer（4×10D，含归一化口径 ÷25N/÷1.5N·m/÷0.02m）已存于快照 meta。
Step 4 的 StuckSnapshotRecoveryEnv.reset() 必须按原序回填 deque——写入 Step 4 实现契约。

### ⑤ 每快照显式 seed【参考级】→ **接受（Step 4）**

恢复回合以 `hash(meta.derived_seed, "v2_rung2_recovery")` 显式 seed，保证同快照可复现。

## 任务二：题库分层

- **C 档接触证据分层【建议级】→ 接受，今日执行**：用 hist_buffer/wrench6d_latch 对 44 个
  C_catchall 快照分层（走丢型 vs 低接触型），结果附 Step 2 报告补遗。判定阈值只用训练段数据定。
- **tier 分层报告【建议级】→ 接受**：写入 Step 3/4 报告规范（验证/封箱评估按 latch_tier 出分层指标，
  防"用 A_early 漂亮数字掩盖 C 档短板"——这个防自欺论点说得好）。
- **训练集不整档剔 C、按接触证据分级降权 → 接受**；A_early latch_chunk 分布统计顺带做。

## 任务三：Step 3 设计

- **z 口径复核【阻断级】→ 接受你的离线方案**：用 Step 1 Phase-0 归档日志离线重算 z 版
  FPR_strict/FPR_physical/Recall，不占 Step 3 的 100 局预算；若 z 版 FPR>10%，Step 4 前回调参数
  并冻结"运行时唯一口径"声明。
- **100 局功效不足【建议级】→ 接受**：Step 3 报告明确声明 pilot/单验证段性质，以 ep_seed 配对
  bootstrap（B=10000，rng seed 显式声明），不冒用 M3 W1 run 级 CI；不与 M3 W1 做数学级比较。
- **unlatch 二选一移出 Step 3**：默认 None，留 Step 4 消融（选择规则预注册）。
- **验证段是否可扩 ≥200 局**：涉及 seed 段预算变更（执行书授权 79500–79599），
  标记为**待导师/指挥部决策**，不擅自扩。
- **Rung-1 熔断（连续失败 N 次→SpiralMacro 兜底）、`[-8:]` vs `L=5` 对齐、unlatch 时 Rung-1 reset
  交还标称、y_state 保留声明、RNG 分离 salt `v2_rung1_v1` → 全部接受**，写进实现规范。

## 行动清单（Kimi 侧，按序）

1. ✅ 本回复前已完成：报告归位、①的代码核查（误读确认）。
2. 跨进程 restore 单测（阻断级 ②③，今天）。
3. C 档接触证据分层 + A_early latch_chunk 分布（今天，纯 CPU 读 pkl）。
4. z 口径离线复核（Step 3 启动前）。
5. Step 3 实现规范更新（熔断/unlatch/RNG salt/统计口径声明）。

—— Kimi Code, 2026-12-18
