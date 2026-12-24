# 转告 Kimi Code：Steer with Compliance（M1收尾→M2→M3→M4）执行书

日期：2026-12-09  
项目路径：`/data/coding/dsrl/`  
环境：`/data/miniconda/envs/dsrl/bin/python`  
依据：《曹向课题推进与一键执行指南_IROS2027_RAL》、corrected-force 事故原则、M1 Phase-0 与 Gate-M1c 最终结果。

## 0. 用户决策与本次授权范围

用户已明确选择 **Claude 指导书的正方法路线**：目标是完成 `Steer with Compliance`，冲击 IROS 2027 / RA-L，而不是现在就把项目收缩为测量/负结果论文。

原 M1 最终状态必须原样保留：

- **Gate-M1a：PASS**。508 条 `I=0` episode 的 act/obs hash 与 baseline 逐位一致，`n01=n10=0`。
- **Gate-M1b：FAIL**。`adm15` 的 `Δoe_ms_peak=-0.784 N`，95%CI `[-1.161,-0.422]`，峰值力条件通过；但 `success(adm15)=0.718 < success(stop21)=0.720`，成功率条件未通过。不得改写为 M1b PASS。
- **Gate-M1c：PASS**。+10mm 主判定：`r=2.0` 恢复率@16=`0.730 (103/141)`，95%CI `[0.660,0.801]`；`full_gaussian=0.879 (124/141)`，95%CI `[0.823,0.929]`。+15mm 单列描述为 `0.638/0.844`。36,096 unique tries 全部落盘。

**M2 的科学依据**：M1b 表明 Comply Only 未满足严格优于 Stop 的原放行条件；M1c 则表明在 adm15 失败种子上，大半径噪声候选中存在大量任务成功模态。新的待检验假设是：

> Comply 提供物理柔顺与可恢复轨迹，Steer 负责在线选择成功模态；二者协同可能把 Oracle 可达性转化为在线行为和力指标收益。

本次授权是：**完成任务 A（M1c 归档与离线补分析）、任务 B（M2 新预注册）、任务 C（实现/单测/smoke）、任务 D（有界 M2 pilot），随后停止并汇报。**

- M2 pilot 是看到 M1 全部结果后启动的**新研究阶段**，不是追溯修改 M1b，也不是宣称原 M1 总 Gate 已通过。
- **未授权**直接扩 5-seed 正式训练、启动 M3、多任务训练、长时间超参搜索或自动执行 M4 投稿。
- M2 全量、M3、M4 必须按本执行书的闸门逐级批准。
- 若 M2 pilot 失败，回退到路线 A+：corrected 测量＋同步反事实＋导纳权衡＋Oracle 可达性论文；不恢复 R1，不开 R2。

## 1. 不可违反的硬约束

1. **力读取**：复用 M1 Phase-0 已验证的 corrected bulk extractor。禁止复制 Claude 指导书 §4.2 中逐接触 `d.contact[i].frame` / `con.frame` 的旧读取示例。批量 `d.contact.frame` 的正交性、`det=+1`、旋转范数保持与符号验证必须保留。
2. **两套语料不混合**：old-corrupted 仅用于缺陷审计；新论文力结论只能来自 corrected corpus。旧 D2/D2+/R1 力标签不得进入 M2 的训练、阈值或主结论。
3. **不恢复旧方法**：禁止 R1、R2、cost critic、remaining-FTI 标签、adaptive Lagrangian λ。M2 使用新的 31D 状态、直接噪声动作和单目标奖励。
4. **底座冻结**：训练前后冻结 DP/checkpoint 的 state_dict 或文件哈希必须完全一致。不得重训底座 DP。
5. **不做事后救门**：M1b/M1c 的结果、口径和数据均冻结。M2 pilot 的任何行为门槛不得根据结果调整。
6. **不做超参扫荡**：pilot 只跑本执行书锁定配置。实现 bug 可在行为评估前修复；看到最终行为结果后不得通过改半径、奖励、阈值、训练步数或 checkpoint 选择续命。
7. **正式评估**：同步 RNG、共同 eval seeds、100 chunks×4 控制步、无早停；报告配对差与 95%CI。pilot 点估计只用于是否扩量，不冒充非劣/优效证明。
8. **归档纪律**：所有新 run 写入 run registry，保留 config/code/checkpoint hash、逐 episode JSONL、checksums。只本地 commit/tag，**禁止 push，禁止在输出中索要或记录任何凭据**。
9. **措辞**：Normal Admittance 是经验性柔顺层，不称形式化 CBF，不声称真实硬件硬安全保证；MuJoCo 力只支持同仿真体系内结论。
10. 若本执行书与 Claude 指导书参考代码冲突，以 **corrected-force、本执行书冻结协议和已验证 M1 实现**为准；架构目标仍遵循 Claude 指导书。

## 2. 任务 A：M1c 收尾与现有数据离线补分析

### A1. 归档核验

若 M1c 已归档，核对并返回 commit/tag；若尚未归档，则执行：

- 归档修正后的分析脚本、独立复算脚本与结果、`m1c_summary.md`、`oracle/gate_m1c.json`、完整性报告、逐 seed/逐 try 汇总、amendment、checksums。
- `oracle/analysis_freeze.json` 必须保留显示层 bug 的旧/新脚本哈希、原因、修复时间，以及“原始 36,096 tries、主 Gate、候选顺序、恢复定义、K、预算均未改变”的说明。
- 大型逐 try JSONL 可不直接提交 git，但必须通过 manifest、文件大小、SHA-256 与 commit 关联。
- 建议 tag：`m1c-pass-2026-12-09`。完成后返回 commit hash、tag、`git status --short` 和校验结果。

### A2. force-aware Oracle 离线分析（不得新增 rollout）

只读取现有 36,096 tries 与 M1 Phase-0 数据，生成 `m1c_force_aware_analysis/`：

1. 按 offset、radius、K 报告恢复成功 tries 的 `oe_fti`、`oe_ms_peak` 分布（n、均值、SD、p50/p90/p95），不只报均值。
2. 与同一困难种子的原始 adm15 失败局做描述性对照，明确失败局可能因缺少接触而 FTI 偏低，禁止把 `FTI<=失败局` 当成唯一安全门。
3. 与 Phase-0 中成功 episode 的力分布做成功状态匹配的描述性对照，分开报告 baseline/stop21/adm15，不把不同接触暴露的解释混为因果。
4. 画 success–FTI 与 success–peak 的分布/Pareto 或阈值敏感性曲线。阈值扫描全部公开，不事后挑选最佳阈值。
5. 将恢复结果分为：任务成功且力指标处于参考成功分布内、任务成功但高 FTI/peak、未恢复。所有定义写在结果生成前。
6. 这是 **post hoc 次要分析**，不改变 M1c PASS，不生成新的 M2 放行门，不据此扩样。

## 3. 任务 B：M2 新预注册与代码映射

在任何 M2 最终行为评估之前，创建：

`m2_steer_comply_2026-12-09/PREREGISTRATION.md`

至少写入：

- 上述研究假设、M1a/M1b/M1c 原结果与新 M2 的透明关系。
- 冻结配置、训练种子、训练/评估 seed 段、训练预算、评估臂、主终点、pilot 放量门、停止规则。
- 所有待比较方法的精确定义；checkpoint 只使用最终预算点，禁止按测试表现选最佳。
- 配置文件、运行器、冻结 DP、extractor、wrapper 的 SHA-256。
- 代码映射：DP 噪声注入路径、DSRL/SAC trainer、NormalAdmittanceWrapper、RNG sync、corrected extractor、Phase-0 评估入口、run registry。
- 旧 trust region 定义只作历史代码核查，不得把 M1c 结果倒写成“旧 tr=0.25 已被证明是在线失败根因”。

建议 seed 段，先审计是否碰撞；若已使用，必须在数据产生前换成未使用连续段并记录：

- smoke：`79000–79009`；
- pilot 最终评估：`80100–80199`；
- M2 全量正式评估预留：`81000–81199`；
- M2 训练 rollout 使用独立训练 seed 派生段，禁止复用上述 eval seeds。

## 4. 任务 C：M2 主方法实现与硬性测试

### C1. 冻结底座与直接噪声动作

- 沿用 M1c 相同的冻结底座、checkpoint 与噪声注入语义，保证 Oracle 与 M2 的候选空间可比。
- 新 SAC/DSRL 环境直接输出 28D `w`，不是在旧饱和 SAC actor 上叠加 `||Δ||<=0.25` 残差。
- pilot 锁定 `w_max=2.0`，动作映射与 clip 语义必须有单测；训练中不得切换 1.5/2.0/full Gaussian。
- `full_gaussian` 的 M1c 结果只作为动机；不得声称有界 `w_max=2.0` 与其完全等价。

### C2. Normal Admittance（锁定 pilot 参数）

复用 Phase-0 实现并锁定：

- `f_th=15 N`；
- `k_adm=3e-4 m/N`；
- `beta_adm=0.65`；
- `d_max=0.015 m`；
- `output_max=0.05 m`；
- 20Hz 控制步，保留下发动作的旋转与夹爪维度；
- 过载时阻断向内法向分量、保留切向分量，并沿经过符号验证的环境反力方向退让。

### C3. 31D 接触记忆状态

每个 chunk 结束后构造 8D `h_k`：

- 3D 平均接触力 `/25.0`；
- 1D chunk 峰值力 `/25.0`；
- 3D 平均导纳退让 `/d_max`；
- 1D 接触活跃比例（力范数 `>1N` 的控制步比例）。

下一 chunk 的观测为 `[s_k, h_{k-1}]`，共 31D；初始 `h_{-1}=0_8`。严禁把当前 chunk 未来信息泄漏进当前动作。

### C4. 单目标激励相容奖励

不使用 cost critic 或 λ。每个 chunk：

`r_k = r_task,k - clip(eta_y*yield_mag + eta_f*max(0,(F_peak-F_th)/F_th), 0, c_max)/K_max`

锁定：`eta_y=0.15`、`eta_f=0.10`、`c_max=0.25`、`K_max=100`。分别记录 task reward、yield penalty、force penalty 和总奖励。

“激励相容”在本阶段是设计假设与有界惩罚性质，不得在论文中提前写成已证明所有任务/折扣条件下严格回报排序。

### C5. 必过测试

新增/复用自动测试并保存日志：

1. bulk frame 正交、det、范数保持及非法矩阵检测；
2. 向下压触时环境反力符号正确；
3. 过载步 `dot(dp_yield,F)>=-1e-7`；
4. 无法向导纳退让时切向投影分量保持；
5. `I=0` 时 baseline 与各臂 act/obs 轨迹逐位一致，`n01=n10=0`；
6. 31D 维度、首 chunk 零记忆、跨 chunk 一步延迟与无数值泄漏；
7. 直接噪声动作维度、clip/radius 语义与同 try_seed 复现；
8. 奖励各项、每 episode 惩罚上界与无 NaN/Inf；
9. 优化前后 DP 权重逐位不变，steering/SAC 参数确实更新；
10. reset、action scaling、100 chunk 终止和日志字段完整性。

任一硬测试失败，禁止训练/正式评估。

## 5. 任务 D：已授权的 M2 有界 pilot

### D1. 训练臂与预算

pilot 只训练两个臂，其他对照复用冻结策略和评估 wrapper：

| 臂 | 状态 | 底层导纳 | 奖励 | 用途 |
|---|---|---|---|---|
| **Steer+Comply（主方法）** | 31D | 开，adm15 | 任务＋有界柔顺/力惩罚 | 检验完整协同假设 |
| **Blind Steer Only** | 23D | 关 | 仅任务奖励 | 排除只靠开放噪声随机探索的解释 |

无需训练的对照：Baseline、ForceStop@21N、ForceDamp@21N、Comply Only@15N。

锁定设置：

- 冻结底座：policy seed1；两个训练臂使用相同训练种子 `7101`，保证对照结构一致。
- 每臂最多 `20 iterations × 50 training episodes = 1000 episodes`，即最多约 `100,000 chunk MDP steps`；若现有 runner 不是 iteration 制，使用等价的 episode/chunk 上限并记录换算。
- 每臂硬上限 **4 GPU 小时**，两臂合计最多 **8 GPU 小时**；达到预算即停止，不延长。
- SAC/DSRL 的优化器、batch、discount、network 等继承当前代码库默认并写进预注册；不得为 pilot 做网格搜索。
- 只使用最终预算 checkpoint 做最终行为评估。训练日志中的最佳点不得替代 final。
- 训练期只监控 NaN/Inf、DP 冻结、符号断言、硬件/日志完整性；不得根据测试集成功率挑 checkpoint。

### D2. 最终配对评估

训练完成后，对六个臂使用同一批 **100 个全新 paired eval seeds（建议 80100–80199）**：

`Baseline / Stop21 / Damp21 / Comply15 / Blind Steer Only / Steer+Comply`

所有臂共享初始状态、per-episode 动作/扩散采样 RNG 派生规则；每局 100 chunks×4 步无早停。逐 episode 至少记录：

- success、首次成功步；
- `oe_fti`、`oe_ms_peak`；
- 干预 step/episode、首次干预步、退让幅度；
- noise/w 范数、task/force/yield reward（适用时）；
- policy/training/eval seed、init_state_hash、act/obs hash、代码/config/checkpoint hash。

输出逐 seed 原值、配对 Δ、95%CI 和转移矩阵。pilot 的 CI 全报，但不以 pilot CI 宣称非劣或显著优效。

### D3. pilot 放量门（全部为点估计规则，CI 不改判）

只有同时满足以下条件，才允许申请 M2 全量：

1. `Δsuccess(Steer+Comply − Comply Only) >= +0.05`；
2. `success(Steer+Comply) > success(Stop21)`；
3. `Δsuccess(Steer+Comply − Baseline) >= -0.05`；
4. `Δoe_ms_peak` 与 `Δoe_fti` 相对 Baseline 均 `<=0`；
5. `Δoe_ms_peak` 与 `Δoe_fti` 相对 Blind Steer Only 均 `<=0`；
6. 无 DP 权重变化、RNG/符号/日志完整性失败或灾难性数值异常。

判定规则：

- **全过**：标记 `pilot=pass_expansion_candidate`，停止，提交完整报告，等待用户批准 5-seed 全量。不能自动扩量。
- **任一行为条件失败**：标记 `pilot=fail`，不继续调参，不训练第二种子，不启动 M3；归档后转路线 A+。
- **仅工程完整性失败**：不得作行为结论；修复经独立复核后可重跑受影响部分，但必须记录 amendment，不得借机改变任何行为门槛。
- 不因 CI 跨 0 而豁免点估计门，也不因单一力指标改善而豁免成功率门。

### D4. pilot 停止与汇报

完成上述内容后停止所有训练/rollout。提交：

1. M1c 归档 commit/tag 与 force-aware 离线分析摘要；
2. M2 PREREGISTRATION 及 config/code hashes；
3. 单测、smoke、训练预算和 wall/GPU 时间；
4. 六臂配对主表、逐 episode 数据、CI、干预与力指标；
5. `pilot=pass_expansion_candidate / fail / engineering_invalid` 的唯一状态；
6. 本地 commit/tag（建议 `m2-pilot-2026-12-09`）和 checksums，不 push；
7. 若申请全量，给出逐臂预计 GPU 小时与磁盘占用，但不得提前运行。

## 6. 条件式任务 E：M2 全量（本次不自动授权）

只有用户根据 pilot 报告明确批准后执行。

### E1. 正式训练设计

- 主方法扩至 **5 个独立 run**：对应 frozen base policy seeds 1–5，steering training seeds 建议 `7101–7105`。
- 每个正式 run 使用与 pilot 相同且冻结的配置和训练预算；不得因 pilot 结果修改 f_th、w_max、奖励或训练步数。若必须修改，视为新协议并重新预注册。
- 每个 run 用 **200 个新鲜 paired eval seeds**（预留 81000–81199），评估 Baseline、Stop21、Damp21、Comply Only、Blind Steer Only、Steer+Comply。
- 23D+Comply（去力记忆）、31D 无 Comply（Steer Only）、受限噪声（旧小范围）为必要消融；具体种子数与预算在全量执行单中锁定，不能用单 seed 消融冒充跨 seed 结论。

### E2. Gate-M2（正式 CI 门）

主方法正式通过需满足：

1. 相对 Comply Only 与 Stop21 的 `Δsuccess` 配对 bootstrap 95%CI 下限均 `>0`；Damp21 全报为关键对照。
2. 相对 Baseline 的 `Δsuccess` 95%CI 下限 `>-0.05`，方可称成功率非劣；若下限 `>0` 才可称成功率优效。
3. 相对 Baseline 与 Blind Steer Only，`Δoe_ms_peak` 和 `Δoe_fti` 的 95%CI 上限均 `<0`。
4. 31D 相对 23D 的力记忆消融在预先冻结的困难种子恢复基准上报告配对恢复率差与聚类 CI；不能用总体 success 替代卡阻恢复指标。
5. 全部 seeds、失败 run、异质性和敏感性分析完整披露，不删除差 seed。

Gate-M2 未过时：停止主方法扩量，不启动 M3；已有 corrected 数据转路线 A+。不得新增奖励项或训练轮次寻找事后阳性。

## 7. 条件式任务 F：M3 通用性与传感器真实性（Gate-M2 后才授权）

M2 正式通过后，按 Claude 指导书执行，不跨引擎迁移 ManiSkill3：

1. **Task 2：NutAssemblyRound**，复测 corrected extractor、RNG、Baseline/Brake/Comply/Steer+Comply 与核心消融。
2. **Task 3：ToolHang 或 FurnitureBench one_leg**，只有在 Task 2 成功且时间/预算允许时二选一；不得同时铺大工程。
3. Square 代表性 OOD 网格：`+5/+10/+15mm × stiffness 1x/2x/4x`，主比较与方法集合在跑前冻结。
4. 模拟腕部 F/T：去皮/静载零偏、`0.5 N` 高斯噪声、1 步（50ms）延迟；与 exact-contact 控制输入版本配对比较。
5. Gate-M3：至少 2 个接触任务出现一致的成功率—peak/FTI 帕累托趋势；带噪腕部版本成功率回落目标 `<=5pp`，且力指标不出现不可接受恶化。具体 CI 口径在 M3 数据产生前冻结。
6. 若 M3 部分失败，不通过新增任务寻找支持性结果；按实际证据缩小主会主张或转 RA-L/workshop。

## 8. 条件式任务 G：M4 图表、复现与论文

M4 是最终交付阶段，不是额外调参阶段：

1. 所有主表/主图由脚本从归档 JSONL 生成；禁止手工填数，新管线目标 `mismatch=0`。
2. 正方法主图：多任务 success–peak/FTI Pareto、偏移×刚度热力图、31D/23D 与 Comply 消融、单局力波形/退让/噪声切换图。
3. 测量与同步反事实作为方法基础，不再以旧 corrupted 力数值支撑主结论。
4. 完成 8 页 IEEE 双栏英文稿、1 分钟仿真分屏视频、run registry、数据/代码 manifest、checksums 与复现说明。
5. M1c 的显示层 bug 与独立复算在技术报告/附录透明披露；第一版 0.007/FAIL 是失效中间分析，不作为实验结果。
6. 若 M2 未通过，M4 自动采用路线 A+ 骨架：corrected 测量、同步反事实、导纳权衡、Oracle 可达性与 force-aware 边界；不得把 M2 阴性写成在线 steering 普遍不可行。

## 9. 当前执行顺序（给 Kimi Code 的停止点）

严格按顺序：

`A1 归档 → A2 离线分析 → B 预注册 → C 实现/测试 → D pilot → 停止汇报`

- 不允许把“条件式 E/F/G”理解为当前已授权。
- 不允许因为 pilot 阳性而自动跑 E，也不允许因为 pilot 阴性而自行设计新变体。
- 当前唯一终点是：**给出可复核的 M2 pilot 报告和明确的放量/回退状态。**
