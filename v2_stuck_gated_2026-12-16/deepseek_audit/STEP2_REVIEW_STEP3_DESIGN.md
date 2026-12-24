STATUS: DONE

# DeepSeek 审查：v2 Step 2 封版 + Step 3 设计预演（2026-12-18）

- 审查者：DeepSeek（Kimi Code 指派）
- 日期：2026-12-18
- 对象：`src/steer_comply/snapshot_bank.py`、`v2_stuck_gated_2026-12-16/step2_snapshot/`（STEP2_REPORT.md、
  merge_validation_report.json、equivalence_test_results.json、test_snapshot_equivalence.py、
  collect_stuck_snapshots.py、debug_*.py、collect_log_lane*.jsonl）、`src/steer_comply/stuck_detector.py`、
  `step1_calibration/STEP1_CALIBRATION_REPORT.md`、`docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` §4.3–4.5。
- 约束：只读；未改动任何既有文件；未执行 Python（本机 terminal 工具不可用，见上轮审计 §0）；
  以下均为**源码级 / 报告级审查**，不是实测结论。未触碰 81000–81199 封箱段。

**总体结论**：Step 2 的两项交付（逐位等价单测 5/5、题库 260 快照校验 8/8）在**逻辑与代码层面自洽**。
但存在一个**流程缺口（【阻断级】）**：现有等价单测是「同进程 capture→replay→restore→replay」，
**没有覆盖 Step 4 真实使用方式「全新进程 restore」**。另有一个**实现级隐患（【阻断级】）**：
`snapshot_bank.py` 的 capture/restore 不保存/不重置若干 robosuite / wrapper / RNG 级状态，
同进程单测因"热状态天然在位"而无法暴露它们，新进程会暴露。

---

## 任务一：快照协议在「新进程 restore」场景下的论证审查

### 1.1 协议保存字段是否充分（【阻断级】+【建议级】）

`sream`/`capture_stuck_snapshot` 保存的字段是**物理状态**：
`time / qpos_pre / qvel / ctrl / qacc_warmstart / ctrl_goal_pos / ctrl_goal_ori /
gripper_current_action / adm_y_state / obs`。`assert model.na == 0` 排除了执行器状态（本任务模型无 act），这一点合理。

但 Step 4 是「新进程从 pkl 恢复后**接 PPO 训练 / 评估循环**」，不只是重放固定 w。以下状态**不在快照字段内**，新进程 restore 后需要被重新建立。逐一评估：

| 状态 | 同进程单测为何掩盖了它 | 新进程场景是否需要 | 判定 |
|---|---|---|---|
| ① `model.body_pos` 里的 +10mm 销轴偏移 | 同进程里偏移已施加在 model 上一直有效 | **需要**。快照里只存了 qpos（螺母位置），没存 model 偏移。新进程若按标准 reset 建 env，**销轴在默认位置**，螺母相对销轴的 +10mm 偏置几何会丢。**这是最可能致命的遗漏** | 【阻断级】须存 `peg_offset_xy` 并在 restore 时重施（执行书 §4.3 参考代码本来就有 `apply_peg_offset_fn`，Step 2 实现里被删掉了） |
| ② `sim.data.qacc`/求解器内部其它派生量、`efc_*`、`cfrc_ext` | 同进程在 capture 时是热的、restore 后 mj_forward 会重算大部分 | 新进程 mj_forward 会重算派生量；但 `qacc_warmstart` 已显式存（fix③），其余由 forward 决定 | 【参考级】建议在 restore 后跑一遍 `debug_field_diff.py` 的 27 字段指纹比对，确认新进程冷态下 forward 结果仍与 capture 后 bit-identical（见 1.2 单测设计） |
| ③ robosuite wrapper 级状态：`lowdim.get_observation` 内部归一化统计（normalization／obs 缓存）、`ObservationWrapperRobomimic` 的 reward_offset / `info` 缓存 | 同进程 wrapper 是同一个对象 | 新进程需重建 env 并加载同一 normalization；这是**确定性配置**（同一 cfg + 同一 ckpt），只要新进程初始化路径一致即可复现 | 【建议级】写进 Step 4 env 构建契约：`cfg`、`normalization_path`、`dppo_path`、ckpt 版本逐一固定并在快照 meta 里记哈希 |
| ④ `recent_*` / `hist_buffer`（4×10D 接触探测记忆） | **同进程单测根本不涉及**（单测只跑 5 个固定 w，不接 PPO，也不读 hist_buffer） | **需要**。Step 4 的 PPO 观测 = 23D + 4×10D hist。快照 meta 里**已经存了** `hist_buffer`（采集时 deque 的 tolist），这点 Kimi 做对了 ✅；但 restore 时没有接口把它灌回 PPO env 的 `hist_buffer` deque | 【阻断级】Step 4 的 `StuckSnapshotRecoveryEnv.reset()` 必须把 `meta["hist_buffer"]` 重新填充进 deque，且顺序/归一化（÷25N、÷1.5N·m、÷0.02m）与采集时一致 |
| ⑤ numpy/python/torch/torch.cuda RNG 流位置 | 同进程单测用固定 `w_list`（预先生成），**根本不消耗 RNG**，所以 RNG 流位置被绕开 | **需要**。Step 4 的 PPO 采样 w ~ N(μ,σ) 以及 env 内任何 reset 采样都要 RNG。新进程 RNG 从默认初值起，与会话中任意时刻位置不同——但这**不影响逐位等价**，因为 recover 场景下每次快照起训都是一个独立采样过程，无「参考轨迹」可比 | 【参考级】RNG 不同不构成等价性缺陷（Step 4 无参考轨迹），但**必须**在 `StuckSnapshotRecoveryEnv` 里为每个快照 episode 显式 seed（用 `meta.derived_seed` 或新的 salt），否则同快照多次采样不可复现 |
| ⑥ `torch` DP 推理的确定性 | 单测里 DP 自检 `max|a1-a2|=0.0` 已实证（debug 输出） | 新进程同样 DDIM eta=0 确定性去噪；`base_policy` 加载同一个 ckpt 即可 | 【参考级】保持 DDIM 确定性；切勿在 Step 4 打开 stochastic 去噪 |

**一句话回答 Q1**：物理字段集合对「restore 后重放固定动作」充分，但对「restore 后接 PPO 训练」**不充分**——缺 ① 销轴偏移重施 和 ④ hist_buffer 回填 两个**非物理/半物理**状态，以及 ⑤ 每快照显式 seed。①④ 是【阻断级】：不修则新进程恢复的物理几何与 PPO 观测都与采集时不符，Step 4 训练会学在错状态上。

### 1.2 「新进程 restore 等价性」是否值得补实测单测（【阻断级】必须补，【建议级】可半小时实现）

**结论：必须补，而且这是 Step 4 开训前唯一的硬门槛。** 推理：

1. **现有 5/5 PASS 的适用范围被单测自身结构限定了**：`test_snapshot_equivalence.py` 里
   `run_nominal_to_stuck` 采集、`replay` REF、`restore_stuck_snapshot` 再 `replay` RST，
   **三次都在同一 `env/sim/rob/flt` 对象上**。它证明的是「对称协议的自洽性」，
   不是「跨进程可复现性」。Kimi 的担心是对的，且比担心的更具体——**销轴偏移（①）就是同进程测试的盲点**。
2. **失效模式不可通过代码审阅排除**：新进程里 `env.reset()` 会重建 `sim`/`model`，
   `model.body_pos` 回默认，qpos 里的螺母位置仍是快照值但销轴不在 +10mm 处 → 几何错位。
   这不是浮点问题，是**语义级**问题，只有实测才能拦。
3. **补充实现约半小时、成本极低、收益是 Step 4 免于整段返工**：
   - 进程 A：`collect→snap→存 {snap, peg_offset_xy, hist_buffer}` 到 pkl；
     可选同时存 REF 5 chunk 的 `(eef_pos, f_ctl_norm)` 序列。
   - 进程 B（**全新解释器**）：`make_robomimic_env` 重建 → 施加 `peg_offset_xy` →
     `restore_stuck_snapshot` → 重放同 5 个固定 w → 对比序列 err。
   - 阈值沿用 `< 1e-6`；建议**加跑 `debug_field_diff.py` 的 27 字段指纹**做冷态 diff。
   - **关键测试点**：进程 B 的 restore **不得**调用 `env.reset(seed=...)`（那会把 qpos 打回初始）；
     应直接构造 env 后 `restore` —— 这正好检验「restore 是否能覆盖刚构造的冷 env 状态」。
4. **建议把该单测设为 Step 4 门槛**：等价于执行书 §4.3 的"必过单测"升级为跨进程版。
   在 GPU 机跑 1 个 seed 即可（5 chunk 很快）。

### 1.3 fix④ 的推理链在新进程是否成立（【阻断级】需实测确认，理论上有 1 处薄弱）

fix④ 的核心论证：「restore 不调 `ctrl.update(force=True)`，依赖重放首步 `set_goal→update()` 自动补一次 forward」。
这个论证依赖**两个前提**，在新进程里要分别审视：

- **前提 A：`ctrl.update()` 内部只有一次 `sim.forward()`，且 `new_update` 语义在同进程与新建 controller 上一致。**
  同进程里 controller 被多次 `update()` 过，`new_update` 早已为 False；**新进程里 controller 刚构造，`new_update=True`**。
  若 robosuite 的 `base_controller.update()` 在 `new_update=True` 时走的分支与 False 时不同
  （例如首次 update 会额外 `sim.forward()` 或初始化插值状态），则「restore 不 update，靠重放首步 SET_GOAL→update 补 forward」
  这个"补一次"的数量可能对不上——**热进程里重放首步补 1 次，冷进程里首步 update 可能是"首次 update 特例"**。
  这不是说 fix④ 错，而是说：**它的成立性在冷进程里没有被任何现有测试覆盖**。
  ⇒ 必须靠 1.2 的跨进程单测实证，不能只靠推理。这是【阻断级】。
- **前提 B：`set_goal` 不依赖 controller 的历史状态**（如 `interpolation`、上一步 goal）。代码注释说
  `interpolation=null 无插值记忆`，capture 存了 `goal_pos/goal_ori` 并在 restore 时写回。
  只要新进程 controller 的 `set_goal` 立即用写入的 goal_pos/goal_ori 覆盖，前提 B 成立。
  **建议在跨进程单测里打印首步前后 `ctrl.goal_pos/goal_ori` 与 `qacc_warmstart`**，确认冷进程 restore 后与热进程 capture 后一致。

**结论**：fix④ 的*思路*（对称性、不额外 forward）是对的，物理上合理；但「新进程首步 update 是否严格等价于热进程首步 update」
是**未被实证的推理链**，且有 `new_update=True` 这个已知的冷热差异点。**在跨进程单测通过前，这一条不能算已证**。

---

## 任务二：题库 latch_tier 偏斜与 C_catchall 污染风险

事实核对（`merge_validation_report.json`）：260 = **A_early 191 (73.5%) / C_catchall 44 (16.9%) / B_timeout_contact 25 (9.6%)**；
policy_seed 分布 ps1..5 = 40/67/65/49/39；seed 范围 760002–760687；260 唯一 seed、260 唯一 sha256。
（委托书说 "B_timeout_contact 25" 与报告一致，但注意 Step 1 离线标定的 tier 分布是 A 18%/B 43%/C 39%；
**采集段实际分布与离线标定差很大**——这是下面 Q1 的关键背景。）

### 2.1 C_catchall 里"从未建立有效接触"的局占比多大？是噪声还是负例？（【建议级】）

- **判定依据**：C 档 = `c ≥ T2=80 无条件锁存`。按 Step 1 报告，B 档（T1=60 且有接触证据 max_f≥2N）
  在采集段只占 25/260≈9.6%，而离线标定时 B 占 43%。这说明采集段里「有接触证据但到 60 档还没满足 A 的」
  很少，**大量失败局直接滑到 80 档 C**。
- C 档内部是**混合**：(a) 走丢/从未接触（A/B 全部不触发，是 Step 1 说的"走丢/未压上柱顶"型）；
  (b) 有接触但接触力始终 < f_lo=2N（擦边接触，B 也不触发）；(c) 到 80 前一直"间歇低接触"。
  **只凭现有 pkl 无法直接把 (a)(b)(c) 分开**——因为 C 档快照的 `meta` 里有 `wrench6d_latch`
  和 `hist_buffer`（4×10D），可以据此**事后分层**：若 hist_buffer 全程 max‖F‖≈0 → (a) 走丢型。
- **对 Rung-2 学习的价值**：
  - (a) 走丢型是**噪声型负例**：Rung-2 要学的是"接触后的有向解卡"，走丢型没有接触、无方向信号可学，
    硬塞进 PPO 训练只会**稀释正向梯度**、让 critic 学一个"这状态无论如何都救不了"的恒定低值——虽不致命，
    但**拉低有效样本密度**。
  - (b)(c) 低接触型是**有用的边界负例**：接近失败但还有物理可救，能帮 PPO 学"低接触→先建立接触"。
  - **建议**：Step 4 开训前，用 `hist_buffer`/`wrench6d_latch` 对 44 个 C 档做一次**接触证据分层**
    （例如 `max_t ||F̄_t||_2` 的阈值，或 `hist_buffer` 里 F 通道的最大值）。
    若 (a) 占比高（如任意 10d 通道力全 ≈0），在训练时**降采样或单独标记**，不作为主训练分布。
    **注意**判定阈值要在**不动封箱段**（81000–81199）的前提下，用训练段/验证段定。

### 2.2 是否需要按 tier 分层报告？训练集要不要剔 C 档？（【建议级】）

- **分层报告：需要，必须。** Step 4 的 PPO 若在混合 260 上训练，评估时若不按 tier 拆开，
  **无法区分"Rung-2 学会了接触解卡"还是"主要在走丢局上靠运气"**。建议：
  - 验证段（79500–79599）与封箱段（81000–81199）**评估报告按 latch_tier 分层出三档指标**
    （或至少在附录给分层表）；
  - 训练侧记录"每个 batch 从各 tier 采样的比例"，便于复现归因。
- **训练集是否剔 C 档：不建议整档剔除，建议按 2.1 的接触证据分层"降权/分级"。** 理由：
  - 整档剔 C 会**大幅减少样本**（260→216，且再剔走丢后可能只剩 180 左右），PPO 样本密度本就不高；
  - C 档里 (b)(c) 低接触型是有用边界负例；
  - **更稳**：主训练用 A+B+C(有接触证据) 的全体做**优先**采样，走丢型 (a) 单独作**辅助/低权重**，
    并**在验证段报告中明确**报告"仅 A_early" 与 "全 tier" 两套指标，防止用 A_early 的漂亮数字掩盖 C 档短板。
- **【建议级】重要风险**：训练只用 A_early（若偷懒图省事）会学出**对"已接触"过拟合**的策略，
  Step 4 评测时 C/B 档的失败会看不出来——所以**分层报告是防自欺的必做项**。

### 2.3 A_early 占 73% 是否导致多样性不足？（【参考级】）

- **部分是的，但不是"因为 A 档条件窄"**：A 档条件（f_contact≥8N 且 dz 停滞）本身不窄，
  窄的是**采集段本身在 760000–760999 上滚出的失败态分布**。A 档 73% 意味着题库里
  **绝大多数快照是"压在柱顶垂向卡死"型**，决策点高度集中在**接触初期（chunk 数多为 18–40，
  见 collect_log_lane0，A 档 latch chunk 常见 18/20/21/24/28/31/37）**。
- **风险**：PPO 学到的策略对"接触初期的垂向卡死"可能很强，但对**深层卡死（latch chunk≥50）
  或滑移型（B 档）**泛化未知。建议：
  1. 统计 A 档的 latch_chunk 分布（中位数/分位），看是否极度集中在 min_chunk_idx=18 附近；
  2. 若过于集中，考虑在 Step 4 训练时**按 latch_chunk 分层均衡采样**，或在采集段补充
     （若还有训练种子段预算）——但注意采集段 760000–760999 已用，**不能碰 81000–81199**，
     可在 760000–760999 的剩余 seed（range 到 760687，说明前 688 个里已采，后续 seed 未用）继续补采，
     但**需先确认不越界、且复用同一 salt/参数**。
  3. 这是【参考级】，不阻塞 Step 4 启动，但影响"泛化声明"的诚实度。

---

## 任务三：Step 3 设计预演（未实现，先审设计）

依据：执行书 §4.4（Rung1RepulsiveLatentSwitcher 参考代码）+ §2.4（G1–G4 门）+ Step 1 报告。
Step 3 计划：实现 `rung1_switcher.py` + `Comply+SpiralMacro` 手写基线，验证段 79500–79599 (100 局) 出四臂对比表；
复核 z 口径 + `unlatch_drop_z ∈ {None, 0.006}`。

### 3.1 Rung-1 状态机缺陷（【建议级】+【参考级】）

逐条对照 §4.4 参考代码与 `stuck_detector.py`：

1. **【阻断级】z 口径迁移没做等价验证就进 Step 3**：Step 1 的 A 档标定用的是
   `disp_proxy = ‖Δp‖`（逐步位移模长），运行时 `stuck_detector.py` 的 A 档用 `eef_z`（`dz = z[-1]-z[0]`）。
   报告自己承认二者**不完全等价**（disp 是路径长、z 是净垂向差；横向滑移型 disp 版漏报）。
   而 FPR_strict=8.3% 距 10% 门只有 **1.7pp 裕度**，z 版 FPR 可能更高。**Step 3 实跑验证段时必须同时记录
   两个口径的 FPR/Recall，并在报告里明确：若 z 版 FPR 抬头（>10%），要在 Step 4 前回调参数**（如抬 f_contact_min、调 dz_stall_max）
   或**冻结 "z 版参数为运行时唯一口径，Step 1 的 FPR/Recall 仅作可行性初筛"**。这是【阻断级】：不能带着未验证的 z 口径直接进 Step 4。
2. **【建议级】Rung-1 切换器的"振荡风险"**：§4.4 参考代码 `select_latent` 里
   `_hold_count` 逻辑：若某模态保留期间「下沉 <2mm」就记失败方向并重采。注意
   - **没有"连续失败 N 次后停手"的熔断**——若一直没下潜，会每 `hold_chunks=2` 就换一个 w，
     但每次都 `_sample_repulsive`（最多 64 次试采样）可能**退化返回** `best_u`（当 64 次都不满足 cos<0.2）。
     建议加：连续失败 ≥ 某阈值（如 5 次）后**强制触发 SpiralMacro 兜底**或**提前结束**，防止在快照里空转烧时间。
   - **`_failed_dirs` 只保留 `[-8:]`**，但 `_sample_repulsive` 里 `max_j cos` 用 `[-8:]`，与文档 `L=5` 描述不一致
     （文档 `L=5` vs 代码 `[-8:]`）——**小不一致，建议对齐**。
3. **【参考级】Rung-1 与导纳层的相互作用**：`adm15` 全程常开，`w` 注入 DP 后产生的动作仍会被 adm15 过滤。
   参考代码已假设 `flt.apply` 在 Rung-1 内继续作用（正确，因为始终有导纳层）。注意 `y_state` 在 Rung-1 已恢复
   快照里被 restore，Rung-1 切换 w 不重置 `y_state`——**建议显式确认这是期望行为**（保持导纳记忆，不因换 w 清空），
   并在报告里一句话声明。
4. **【参考级】`unlatch_drop_z` 与 Rung-1 的关系**：`stuck_detector` 的 `latched` 解锁后
   **参数/历史保留，可再次触发**（`stuck_detector.py` 注释）。Rung-1 用 `unlatch_drop_z=None vs 0.006` 对比时，
   要定义清楚：解锁后是否**归还标称策略**（若 `unlatch` 触发但 Rung-1 还在接管，语义乱）。建议 `unlatch` 时
   Rung-1 也 `reset()` 并交还标称。

### 3.2 四臂对比表的统计口径（【建议级】）

Step 3 四臂我理解为：`adm15`（标称）、`baseline`（DP 标称无 adm）、`Rung-1`（门控切换）、`Comply+SpiralMacro`（手写基线）。
要与 M3 W1 正式统计可比，**口径必须平齐**：

- **配对单位**：M3 W1 是「run 级 n=5 外层；每 run 100 配对 eval seeds 内层」。Step 3 只有**1 个验证段 100 局**，
  没有多 run 外层重采样——**这不是同层级**。建议：
  - Step 3 报告**明确声明**：这是 pilot 验证段，**单 seed 段**，不比 M3 W1 的 run 级 CI 口径；
  - 统计上：**以 (policy_seed, ep_seed) 为配对单位**（同一 ep_seed 下不同臂配对），
    用 **bootstrap over ep_seed (配对差)** 给 95% CI（复用 `boot_ci_runs` 的思想，但外层改成 ep_seed resample）。
  - **若要与 M3 W1 数学可比**，需要至少「多 policy_seed 外层」或「多 run」——但 Step 3 只有 100 局、
    policy_seed 是 1..5 分配（每 ep 一个），**无法给 run 级 CI**。所以**建议在报告里明确：Step 3 的指标是
    "pilot 方向性证据"，不是 M3 W1 意义上的正式统计**，避免越级比较。
- **置信区间方法**：M3 W1 用 `np.random.default_rng(20261210)` bootstrap 10000，2.5/97.5 百分位，取整 4 位。
  Step 3 若复用同法，**建议在 `rung1_switcher` 评估脚本里显式声明 seed、resample 单位=ep_seed、B=10000**，
  并**报告点估计 + CI**，尤其对 `Δsucc(Rung-1 − adm15)` 和 `Δsucc(Rung-1 − baseline)`。
- **因果/配对对齐**：确保 Rung-1 与基线臂**同一 ep_seed、同一初始噪声**（用 `EpisodeRNGSync` 同一 salt），
  且 Rung-1 选 w 的 RNG 与基线**分离**（避免消耗同一 RNG 流导致选择偏差）。这点执行书 §4.4 参考代码用了
  `rng=np.random.default_rng(...)`，建议在 Step 3 脚本里**固定该 RNG 的 salt**（如 `v2_rung1_v1`）并记 meta。

### 3.3 z 口径复核 + unlatch，100 局够不够？（【建议级】）

**结论：100 局不足以同时回答两个问题、且**会欠功效**。** 分析：

- 100 局、假设基率 `succ(adm15)≈0.70`（Phase-0 经验），`Rung-1` 若把困难局恢复率提到 25–35%（Step 3 预期），
  总成功率可能到 0.76–0.79，**Δsucc 只有 +0.06~+0.09**。在 n=100、方差 ~0.21 下，这个 Δ 的 SE ≈ √(0.21/100)≈0.046，
  要检出 +0.06 需要**双倍样本**（80% 功效需 n≈200+）。所以 **100 局对"切换有效性"本身的效应量很可能是欠功效的**。
  - 这一点与 M1c 的 M1 配对实证一致：M1c 靠 500 对才把 CI 压到 <−8.3。100 局对 Δsucc 的 CI 会很宽（±0.09+）。
- 同时 `z 口径复核`（FPR 从 disp 版 8.3% 会不会抬头）和 `unlatch ∈ {None, 0.006}`（二选一）**再分掉这 100 局的功效**：
  如果再拆成 2 个子比较（z 版 vs disp 版、unlatch None vs 0.006），每格只有 ~50 局，**几乎不可能显著**。
- **建议（【建议级】）**：
  1. 100 局**只做"方向性快报"**：报告点估计 + 配对 CI，**明确标注功效不足**，不把"未显著"当"无效应"；
  2. **z 口径与 unlatch 不要塞进同一批 100 局做二选一**——建议：
     - z 口径复核**可以离线做**（用 Step 1 已有 Phase-0 归档日志，用 z 列或补齐 eef_z 后重算 FPR/Recall），
       不必占用 Step 3 的 100 局预算；
     - `unlatch` 二选一可等 Step 4 训练后、用大的验证/测试集做**事后选择**（但要预注册"选择规则"防选择性偏倚），
       或干脆在 Step 3 里**只跑 None**（更安全的默认），unlatch 留待 Step 4 消融。
  3. 若要正式确认"切换有效性"的效应量，需要在**验证段 79500–79599 扩到 ≥200 局**（例如 79500–79699）
     或复用封箱段前提下的多 seed——但封箱段不能碰，故**只能在开发验证段扩**。**建议在 Step 3 执行前**先确认
     79500–79599 是唯一可用的开发验证段还是可以扩（这要看 repo 里 seed 段划分的约定）。
- **【阻断级提醒】**任何 Step 3 设计都**不得把 81000–81199 纳入**；z 口径/参数若有调整，改的是开发段和开发验证段，不碰封箱段。

---

## 结论汇总（按级别）

### 【阻断级】（不改不能进 Step 3/4）
1. **快照协议缺 ① 销轴偏移重施 + ④ hist_buffer 回填 + ⑤ 每快照显式 seed**：
   新进程 restore 后 `model.body_pos` 的 +10mm 偏移会丢、PPO 观测的 4×10D 记忆会空、采样不可复现。
   （执行书 §4.3 参考代码本有 `apply_peg_offset_fn`，Step 2 实现被删掉了。）
2. **必须补「跨进程 restore 等价性」实测单测**（进程 A 采集落盘 → 进程 B 新解释器加载 restore 重放，
   + 冷态 27 字段指纹 diff）。现有 5/5 PASS 只覆盖同进程、且不涉及销轴偏移/PPO/hist_buffer。
3. **fix④ 的"新进程首步 update 严格等价热进程"是未证推理**（`new_update=True` 冷热差异点）：
   必须在跨进程单测中实证，通过前不能认为已证。
4. **z 口径进 Step 3/4 前必须复核**（disp 代理 8.3% 仅 1.7pp 裕度，z 版可能抬头）；
   复核双指标（FPR_strict/FPR_physical + Recall）并记录参数冻结决定。
5. **Step 3/任何设计不得触碰 81000–81199**（纪律，已遵守确认）。

### 【建议级】
6. C 档按 `hist_buffer`/`wrench6d_latch` 做接触证据分层（走丢型降权，低接触型保留），
   不死板按 tier 整档剔除 C。
7. Step 4 训练与评估**按 latch_tier 分层报告**（防自欺），训练采样按 tier 均衡或按接触证据分级。
8. Step 3 四臂统计口径**不要冒用 M3 W1 的 run 级 CI**——明确声明 pilot/单验证段，
   用 ep_seed 配对 bootstrap；与 M3 W1 数学不可比。
9. 100 局**功效不足**：只做方向性快报；z 复核走离线、unlatch 留待 Step 4 消融或扩验证段；
   Rung-1 加熔断（连续失败 N 次 → SpiralMacro 兜底/提前结束）；`[-8:]` 与 `L=5` 不一致要对齐。
10. RNG 分离：Rung-1 选 w 的 RNG 与基线 RNG 分离并固定 salt。

### 【参考级】
11. 新进程 restore 后跑 27 字段 fingerprint 冷热 diff（复用 `debug_field_diff.py`）作 sanity。
12. 每快照 episode 显式 seed（`meta.derived_seed` 或新 salt），保证同快照多次采样可复现。
13. A_early 的 latch_chunk 分布若过度集中在 18–40，考虑按 latch_chunk 分层采样，
    或确认可在 760000–760999 剩余 seed 补采（不越界、同 salt），不得碰封箱段。
14. 确认 `unlatch` 时 Rung-1 语义（是否 `reset()` 交还标称）；确认 Rung-1 下 `y_state` 保留是期望行为。

---

## 附：本次审查的局限与已核实项

- **已核实**（读 JSON/报告/源码）：等价单测 5/5 err=0.0、题库 260/260 唯一 seed+sha256、8/8 校验过、
  tier 分布 A191/C44/B25、policy_seed 40/67/65/49/39、seed 范围 760002–760687、Step1 FPR 8.3%/2.9%、Recall 1.0。
- **未核实/需实测**：新进程 restore 等价性（本机无 Python/无 GPU，无法实测）；sliver 的 `peg_offset_xy`
  在新进程 env 构建下如何施加；`unlatch` 与 `Rung-1` 的交互（尚未实现）。
- **未能读的**：`stuck_snapshots_*.pkl` 的二进制内容（本机 Python 不可用 + 读文件工具对大二进制不友好），
  故 C 档"走丢型"占比的定量分层建议由 Kimi 在可执行环境用 `hist_buffer` 跑一次。

— DeepSeek, 2026-12-18
