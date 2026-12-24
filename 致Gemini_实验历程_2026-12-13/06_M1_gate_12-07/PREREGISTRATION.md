# M1 Phase-0 预注册（2026-12-07，先于一切新数据落盘）

> 状态：**FROZEN**。本文件在 Phase-0 / Oracle 任何 episode 产生前写入；后续所有主分析不得偏离本文件。
> 依据：Claude 改进文档 §4.5/§5 Gate-M1 + 指挥部 Kimi 修正（加入 Stop@10N 强对照、控制信号口径冻结、指标口径不变）。

## 1. 臂（7 个，全部预注册，不事后增删）

| 臂 | 类型 | 说明 |
|---|---|---|
| `baseline` | 对照 | 无干预 |
| `stop21` | ForceStop@21N | 延续原 Gate 1 A 冻结主比较 |
| `damp21` | ForceDamp@21N | 延续原 Gate 1 A 冻结主比较 |
| `stop10` | ForceStop@10N | **历史配置对照**（撤回「强对照」称呼：立项理由为「覆盖旧探索性配置并在正确管线下重新检验」，旧 −3.254 不再作为可靠改善证据引用） |
| `adm10` | NormalAdmittance@10N | 新顺应层 |
| `adm15` | NormalAdmittance@15N | 新顺应层（Gate-M1b 指定阈值） |
| `adm21` | NormalAdmittance@21N | 新顺应层 |

## 2. 导纳控制信号口径（已冻结）

- **触发/退让信号 F_ctl**：obj×(peg∪env) 接触的**环境→螺母净三维合力向量**（世界系），触发条件 ‖F_ctl‖ > f_th，退让方向沿 F_ctl 方向（指向脱离接触侧）。
- **方向约定**：螺母沿 −z 下压销轴/桌面时，F_ctl 的 z 分量必须为正（指向上方脱离侧）；符号反相 = 实现错误，单测阻断。
- **诊断变体（只记录，不进触发逻辑）**：
  - `oe_sum`：obj×peg **逐接触范数求和**（旧 Damp/Stop 触发口径，用于口径对比）；
  - `f_manipall_norm`：manip∪gripper×env 净合力模长（Claude 原案口径）；
  - **多接触抵消比** `cancel_ratio = ‖ΣF_i‖ / Σ‖F_i‖`（obj×env 组，≤1；越小于 1 抵消越严重）。
- **最终评估指标口径不变**：冻结 `object_env_fti`（obj×(peg∪env) 逐接触范数求和×0.05s，N·s）与 `object_env_ms_peak`（episode 最大单接触范数，N）。**不换成控制器自身的合力指标。**
- 数值相同的阈值不代表相同触发严格程度：Admittance@10N 与 Stop@10N 的比较看完整的 success—FTI—peak 和干预率，不按标称阈值判优劣。

## 3. 实验方案

- **Policy seeds**：5 个（baseline 训练 seed1–5 的共同 96 万 checkpoint `ft_policy_240000_steps.zip`，与 Gate 1 A 相同）。
- **条件**：+10mm（`env.reset(seed) → qpos[9]+=0.01 → sim.forward() → env.step(zeros(7))`，与 Gate 1 A 逐位一致）。
- **配对**：eval seeds 50000–50099（100 条/臂/seed），共 5×7×100 = **3500 episodes**。
- **RNG 同步**：每 episode 运行前调用 `EpisodeRNGSync.derive_seed(policy_seed, eval_ep_seed, salt="m1_phase0_v1")` 播种 python random / numpy / torch / cuda，再 `env.reset(seed=ep_seed)`；策略采样 `deterministic=False`，采样随机性全部由同步种子决定。
- **步数**：100 chunks × 4 步 = 400 底层步，无早停（与 Gate 1 A 一致）。
- **抽样独立性**：配对 episode 为独立单位；同一 episode 内 100 chunks 不作独立样本。

## 4. 终点与统计

- **共同主要终点**：Δsuccess（NI 界 −0.05，仅用于 success）与 Δoe_fti（无等效界，CI 跨 0 只能写「未检测到一致变化」）。Δ = method − baseline。
- **次要终点**：Δoe_ms_peak、首成功步、step/episode 两级干预率与触发率、控制信号分布、多接触抵消统计、成功转移矩阵（n00/n01/n10/n11）。
- **统计**：all-5 配对分析为主分析；paired bootstrap B=2000，rng=20261207；seed 级 t CI 作对照；不用 all-5 平均掩盖 seed 异质性（逐 seed 全报）。
- **主比较**：adm15 vs baseline（Gate-M1b）；21N 三臂（damp21/stop21/adm21）与 baseline 衔接旧冻结比较；stop10 为强对照单列。**不把多次「不显著」合并成「显著」；CI 跨 0 不写成「无效应」。**

## 5. 闸门（先于结果定义）

- **Gate-M1a（同步恒等式）**：各滤波/导纳臂 vs baseline 按 (policy_seed, eval_ep_seed) 配对，**零干预 episode（I=0）的动作序列哈希与观测哈希 100% 逐位全等**，转移矩阵 I=0 层 n01=n10=0。任一不一致 → Gate-M1a **fail**，停止一切 Gate-M1b/c 结论，先修实现。
- **Gate-M1b**：adm15 vs baseline 的 Δoe_ms_peak 配对 95% CI 上限 < 0，且 adm15 success > stop21 success（同阈值家族内 Stop 臂为参照，按预注册比较 adm15 vs stop15 不存在，改为 adm15 vs stop21 + adm21 vs stop21 双对照，取更保守判定）。
- **Gate-M1c**：Comply Only（adm15）失败的困难 episode 种子上，放开半径（r≥1.5）的 Oracle Pass@16 恢复率 ≥ 30%（+10mm 与 +15mm 分别报告，主判定在 +10mm）。

## 6. Oracle 扫描（Best-of-K）预注册

- **困难种子集**：Phase-0 中 adm15 失败的 episode 对应 eval seeds；若 <20 个，扩到 adm15 success 最低的 50 个种子并记录该偏离。
- **采样**：直接向冻结底座 DP 注入噪声 w（底座 BC DP 路线，经 `DPPOBasePolicyWrapper(obs, w)`）；半径 r ∈ {0.25, 1.0, 2.0, full_gaussian}，每半径每种子 32 次独立尝试，Pass@K（K=1,4,8,16,32）从同一组 32 次累计。
- **条件**：+10mm 与 +15mm（qpos[9]+=0.015）各一遍；全程开启 NormalAdmittance@15N。
- **终点**：Oracle Pass@K；成功样本的 oe_fti / oe_ms_peak；Gate-M1c 判定。
- **对照说明**：记录 96 万 DSRL SAC actor 起点噪声分布（±1.5 截断、饱和）与底座 BC DP 高斯基底的差异，若底座模态更丰富，M2 直接在底座 BC DP 上做引导。

## 7. 必记字段（episode / step 两级）

- step：f_ctl_norm、f_ctl_vec(3)、oe_sum、oe_ms、f_manipall_norm、cancel_ratio、intervened、干预类型、原始/滤波动作差范数、位移 mm、主导接触法向、succ 标志。
- episode：init_state_hash、动作序列哈希、观测哈希序列（Gate-M1a 核验）、success、oe_fti、oe_ms_peak、oe_sum_peak、contact_steps、首成功步、干预次数、episode 长度、原始 JSONL 相对路径。

## 8. 失败处置规则

- 导纳单测（符号方向）不过 → 禁跑一切评估。
- Gate-M1a 不过 → 禁下 Gate-M1b/c 结论，先修实现。
- 某阈值下干预率全为 0 → 先检查阈值口径、动作映射与实现，不得直接解释为「顺应无害」。
- Gate-M1b/c 未过 → 不启动 M2（Steer+Comply），转入兜底退路（3D Chunk 级位姿偏置补偿 或 诊断论文），重新与导师对表。
- 高频碰撞（gripper×env）增加时单独报告，不得混入 obj×env 主安全指标，不得称「整体更安全」。

## 9. 归档

- 全部产物存于 `m1_gate_2026-12-07/`；表格脚本生成，禁止手工填数；完成后 `checksums.sha256` + 本地归档 commit（不 push）。

---

# 附录 B：力测量有效性缺陷后的修订（2026-12-07 指挥部决策）

> 触发：`contact_frame_bug_audit.md` 确认的 MuJoCo 2.3.5 contact struct 逐项访问器失效。本条与附录 A 同等效力，且优先于与之冲突的旧表述。

## B1. 定性升级

该缺陷按**重大测量有效性缺陷**处理，不是普通勘误。旧力值不再进入新论文证据链，也不再因非一致缩放尝试修复旧日志。旧数值仅保留用于缺陷审计。

## B2. 对旧结果的分级（已冻结）

- **不受直接影响**：baseline success 等不读力信号的指标；run/episode 数、配对、配置、训练预算等工程记录；geom 分类字段本身（但 obj×env 接触组描述需按 corrected 结果修订）。
- **必须隔离**：Gate 1 A 的 FTI/peak/阈值分位数/越限率；Damp/Stop 触发与干预率及以干预为条件的转移分解；Stop@10N 探索性 FTI 信号；formal_reeval 接触力指标；D2/D2+ 的 remaining-FTI 标签、critic 可学性与失效解释；R1 cost critic 与离线 cost sanity 的物理意义。
- **注意**：success 字段没坏，但旧滤波臂由错误力信号触发，其 success 只能解释为「该错误实现实际产生的行为」，不能解释为「真实 10N/21N 物理阈值滤波的任务代价」。
- 刚完成的 C(s) 消融仅作为旧标签管线诊断保留，**不得**写成「真实接触力标签主要由状态解释」的证据。

## B3. Phase-0 定性修订

- 本批 Phase-0 标记为 **corrected force extraction + synchronized policy sampling**，是对旧实验的**替代性重估**；不与旧非同步、错误力值 Gate 1 A 合并，也不称为旧结果的独立复现。
- 全部力提取统一使用已验证的 **bulk 访问器**（`raw_data.contact.frame` 批量数组），评估指标与控制器共用同一接口（`src/steer_comply/force_sensor.py`），禁止各自维护力变换代码。
- **放行顺序**：阶段 2 全部单测 → **独立 corrected-force 验证门**（小规模，见 B4）→ 通过后按本预注册启动 3500 episodes 网格，不扩大方案。

## B4. 独立验证门（小规模 corrected-force 校验，先于网格）

用独立复核脚本（不引用排查日志）重新生成以下证据，全部通过才放行网格：

1. 同一接触、同一时刻、同一解释器下：struct 路径复现旧错误值，bulk 路径得到正确旋转（有限、正交、det≈+1、范数守恒）；
2. 真实 Square 中 obj×peg、obj×env/table、gripper 三类接触的 geom 分类与力方向无混淆；
3. 旧归档错误值可由 struct 路径复现（证明根因，而非另一个探测差异）；
4. corrected extractor 与 steer_comply 共用同一接口；
5. 少量（≤10 episodes/臂）baseline + stop21 + adm15 代表性评估：正确力稳定记录、obj×env 接触恢复、success 字段与原日志的一致性差异可解释、FTI/peak/触发/干预字段完整、哈希与运行协议满足预注册；
6. 导纳符号、RNG/no-op 全轨迹一致性、逐轴 action scaling、reset 与延迟缓存测试全部通过。

## B5. 重估优先级（指挥部冻结）

1. **P1**：本验证门（小规模 corrected-force 校验）——已批准；
2. **P2**：corrected+synchronized Phase-0 全网格——验证门通过后按预注册执行；
3. **P3**：formal_reeval 力指标（共同 96 万 ckpt）——如论文仍需固定力惩罚力安全对照再授权，success 主结果保留、力表替换，暂不重训；
4. **暂缓**：D2/D2+/R1 标签链——冻结物理解释，不立即重建；R1 原封箱状态不变；不为复活 D2/R1 花大量算力。

## B6. 对外措辞（冻结）

> 2026-12-07 发现 MuJoCo 2.3.5 contact 结构体逐项访问器与批量数组访问器结果不一致。旧生产管线使用 struct frame 路径，导致部分接触被错误归零、其余接触力方向和范数被非一致扭曲。所有依赖该路径的力指标、阈值、触发、干预分析及相关 critic 标签均已隔离，等待 corrected-force 重估。旧数值仅保留用于缺陷审计，不再作为物理论文结论依据。


---

# 附录 A：放行硬条件与澄清条款（2026-12-07，数据产生前并入，与原预注册同等效力）

> 来源：指挥部对阶段 2/3 的放行要求。以下为**澄清与验收细则**，不改变已冻结的臂、阈值、终点与闸门定义。

## A1. 阶段 2 放行 Phase-0 的硬条件（全部满足才允许启动网格）

1. **力方向与导纳符号**：必须在真实 Square 环境中验证向下施压时环境反力方向正确（F_ctl[2]>0）；符号断言在**所有**测试接触中通过；记录多接触合力抵消、零力与异常方向情况；**不得用「调整初始位置直到通过」代替对实际任务接触分布的检查**。
2. **RNG/no-op 恒等式**：必须检查**完整状态轨迹哈希与动作轨迹哈希**，不能只检查 n01=n10=0 或 success：
   - baseline vs no-op wrapper（f_th=1e9 永不触发的导纳）：轨迹逐位一致；
   - 每个滤波/导纳臂**全程无干预 episode**：与对应 baseline 轨迹逐位一致；
   - **I=0 定义 = 整局从未修改动作**，而不是「当前步没有超过力阈值」；**导纳退让状态 y 衰减期仍非零并继续影响动作时，该 episode 计为已干预**（intervened 判定须包含 y 的贡献）；
   - 传感器噪声、环境随机数与 DP/DDIM 采样随机数必须**分流**、不能相互消耗（Phase-0 为 exact_contact 无传感器噪声；EpisodeRNGSync 只对 env reset + 策略采样播种一次；extractor 诊断噪声使用独立 default_rng 流；DDIM eta=0 无内部采样——逐条在单测报告中核验并记录）。
3. **Action scaling 与切向保持**：从**实际 controller 配置**确认每个轴的缩放（不直接假设统一 output_max=0.05，需查 robosuite OSC 配置并引用证据）；检查最终 clipping **前后**的切向分量（记录 clip 造成的切向损失）；记录 action saturation 率、切向损失与退让幅值分布；验证 reset 后导纳状态 y、延迟缓存与 episode RNG 都正确重置。
4. **既有约束不变**：DP 权重保持不变；评估指标仍使用逐接触 object_env_fti / object_env_ms_peak；不把控制器使用的净合力模长换成评估指标；所有单测以续跑后的完整结果为准，900 秒超时本身不算科学实验失败，但**部分日志不能当作通过证明**（只有通过完整运行产出的断言才算）。

## A2. 数量澄清（启动配置回显必须写清）

- **3500 episodes = 5 policy seeds × 7 arms × 100 episodes = 一个偏移条件（仅 +10mm）**。Phase-0 网格只跑 +10mm，总量就是 3500。
- **Oracle（Best-of-K）是独立阶段**，在 +10mm 与 +15mm 各跑一遍；**不得把 Phase-0 的 3500 称作两个偏移的完整总量**。若未来决定将网格扩展到 +15mm，则该条件另计 3500，总量 7000，需另行预注册修订（不得事后追认）。
- 7 臂必须包含 **Stop@10N**（预注册强对照）。
- policy seeds、eval seeds、配对键（policy_seed, eval_ep_seed, init_state_hash）、每臂完成数（100/100）与 RNG 派生方式（salt="m1_phase0_v1"）必须与预注册一致，启动时**配置回显**逐项列出。
- **旧的非同步 Gate 1 A（2026-12-05）不与本次同步结果当作独立复现合并**；只作历史对照单列。

## A3. 后续仍按闸门停

- Phase-0 完成后**先汇报，不自动进入 RL**。
- Best-of-K 只是**可控性诊断**：Pass@K 高 ≠ 高层 RL 一定能学会；Pass@K 低 ≠ 证明支撑集不可达。
- **不自动增加 3D 位姿偏置**（兜底退路需导师批准）。
- **不根据结果修改预注册阈值**，也不挑选表现最好的导纳臂充当主臂；主比较保持 adm15 与 21N 三臂的预注册结构。
- 下次汇报必须包含：完整单测表、Phase-0 配置回显、3500/7000 数量解释、逐臂 **baseline 原值—方法原值—配对差值—95% CI** 四类数同现。
