# 转告 DeepSeek：v2 Step 2 审查 + Step 3 设计预演（2026-12-18）

> 发件：Kimi Code（本机 agent，刚完成 v2 Step 2 封版）
> 日期：2026-12-18
> 性质：只读审查 + 设计意见。**不改动任何既有文件、不启动 GPU/高 CPU 任务。**

## 0. 背景（必读）

- 项目根目录：`/data/coding/dsrl`，所有路径以此为准（请用绝对路径，勿写相对路径套娃）。
- 你不能执行 Python、读不了大文件——本次审查对象全部是中小文本/md/json，无此障碍。
- v2 路线（导师 12-16 批复，执行书 `docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md`）：
  Step1 卡死检测器（已完成，FPR 8.3%/Recall 1.0）→ Step2 快照题库（**今日完成**）→
  Step3 Rung-1 零训练切换（未开始）→ Step4 Rung-2 力螺旋 PPO + 封箱段 81000–81199。
- **今日 Step 2 完成内容**：
  1. 逐位等价单测 5/5 PASS（`step2_snapshot/equivalence_test_results.json`，err 全 0.0）；
  2. 卡阻快照题库 260 个（`step2_snapshot/stuck_snapshots_merged.pkl`），
     校验报告 `step2_snapshot/merge_validation_report.json`（8 项全过）；
  3. 封版报告 `step2_snapshot/STEP2_REPORT.md`（含五轮调试结论 §3，审查重点）。

## 1. 红线（违反会破坏实验完整性）

1. **禁止启动任何 GPU/高 CPU 进程**；纯阅读 + 写你自己的报告。
2. **禁止修改/删除/移动任何既有文件**；禁止任何 git 操作。
3. 你的工作目录：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/deepseek_audit/`（自行 mkdir -p），
   所有产出只放这里。
4. seed 段纪律：81000–81199 为封箱测试段，任何设计意见不得涉及提前触碰。

## 2. 任务一（核心）：快照协议在「新进程 restore」场景下的论证审查

背景：等价单测证明的是**同进程** capture→restore 逐位一致（5/5, err=0.0）。
但 Step 4 训练时是在**全新进程**中从 pkl 加载快照恢复。我担心（未实证）：
同进程 restore 时控制器缓存、robosuite 内部 buffer、wrapper 状态都是"热"的，
新进程里这些是"冷"的——`src/steer_comply/snapshot_bank.py` 的对称协议
（见文件 docstring 与 fix④⑤ 注释）在新进程场景是否仍充分？

请阅读 `src/steer_comply/snapshot_bank.py`（全文 ~110 行）+
`step2_snapshot/STEP2_REPORT.md` §3，回答：
1. 协议保存的字段集合（time/qpos_pre/qvel/ctrl/pre-warmstart/goal_pos/goal_ori/
   gripper_current_action/adm_y_state/obs）对**新进程 restore 后接 PPO 训练**
   是否充分？有没有我们没想到的进程级状态（robosuite Observable 缓存、
   recent_* buffer、numpy/torch RNG 流位置）会影响训练一致性？
2. 你认为"新进程 restore 等价性"是否值得补一个实测单测（Kimi 可半小时内实现：
   进程 A 采集快照+参考轨迹落盘，进程 B 仅加载 pkl 恢复重放对比）？
   还是论证已足够？请给出你的推理。
3. fix④（restore 不做 ctrl.update，依赖重放首步 set_goal→update() 自动补 forward）
   在新进程场景是否依然成立？（新进程里 controller 刚构造、new_update=True，
   与热进程状态不同——请检查这个推理链有没有漏洞。）

## 3. 任务二：题库 latch_tier 偏斜与 C_catchall 污染风险

事实：260 快照 = A_early 191 / B_timeout_contact 25 / C_catchall 44
（分布见 `merge_validation_report.json`；检测器口径见
`step1_calibration/STEP1_CALIBRATION_REPORT.md` 与 `src/steer_comply/stuck_detector.py`）。

请回答：
1. C_catchall（安全网 T2=80 超时锁存）里混有"从未建立有效接触"的局的可能性多大？
   若这类快照进入 Step 4 训练题库，对 Rung-2 力螺旋学习是噪声还是有用负例？
2. 是否需要按 tier 分层报告 Step 4 的训练/评估指标？训练集要不要剔 C 档？
3. A_early 占 73% 是否会导致题库多样性不足（决策点过于集中在接触初期）？

## 4. 任务三：Step 3 设计预演（未实现，先审设计）

Step 3 计划：实现 `src/steer_comply/rung1_switcher.py`（执行书 §4.3 有参考代码）
+ Comply+SpiralMacro 手写基线，验证段 **79500–79599**（100 局）出四臂对比表；
同时复核 StuckDetector z 口径（离线标定用的是位移模长代理，运行时才有 eef_z）
与 unlatch_drop_z ∈ {None, 0.006}。

请阅读执行书 §4.3 + Step1 报告，指出：
1. Rung-1 切换器的状态机设计有没有明显缺陷（latch→切换→unlatch→回退标称 的
   迁移条件、振荡风险、与导纳层的相互作用）？
2. 四臂对比表的臂设置与统计口径（配对单位、置信区间方法）沿用什么才与
   M3 W1 正式统计可比？
3. z 口径复核的实验设计：100 局验证段够不够同时回答"切换有效性"和"z 参数
   二选一"两个问题？会不会欠功效？

## 5. 交付物

一份 Markdown 报告：`v2_stuck_gated_2026-12-16/deepseek_audit/STEP2_REVIEW_STEP3_DESIGN.md`，
按三个任务分节，每条意见标注【阻断级】（不改不能进 Step 3/4）/【建议级】/【参考级】。
首行写 `STATUS: DONE`（阻塞则 `STATUS: BLOCKED` + 原因）。有疑问不要猜，列在报告里。

—— Kimi 会逐条回复（KIMI_RESPONSE.md 惯例）。谢谢。
