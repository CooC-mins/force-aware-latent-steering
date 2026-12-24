# 00 导读：DSRL 接触装配项目实验历程（给第一次接触本项目的读者）

> 本包用途：让一位**完全不了解背景**的读者（Gemini）理解这个项目做了什么、为什么这么做、得到了什么结论。
> 整理日期：2026-12-13。包内全部为**文档与统计结果**（markdown / 小型 JSON），不含原始训练数据与模型权重。
> 包内文件均为只读副本，未改动任何原始文件；每个数字可在对应源目录中复核。

## 1. 项目是干什么的（30 秒版）

- 任务：robomimic **Square** 接触装配（Franka Panda 臂，low-dim 状态），把方形销插入孔中；插入阶段接触力大，关心**成功率**与**接触力安全**两个指标。
- 底座：预训练 **Diffusion Policy（DP）**，未微调时成功率 0.51。
- 方法主线：用 RL（本仓库称 **DSRL**，对 DP 的残差/转向式微调）提升成功率，同时用各种**安全机制**压接触力：
  - **fixed_force_penalty**（固定权重力惩罚，历史曾名 "CBF"，12-02 起统一改名，它不是硬 CBF）；
  - **hard safety filter**：ForceStop@阈值 / ForceDamp@阈值（超阈即停/阻尼修正动作）；
  - **NormalAdmittance（导纳，adm15=15N）**：超阈后按导纳律柔顺修正；
  - **steer_comply / blind_steer**：M2 起的主方法"转向+合规"与其消融臂。
- 安全指标（冻结口径）：`oe_fti`（越限力时间积分，N·s）、`oe_ms_peak`（单接触峰值力，N）、`oe_sum_peak`。
- 实验纪律：所有正式实验**先预注册**（假设、门、seed 段、代码哈希冻结），数据 append-only，门判定不事后改；阴性结果如实报告。M3 阶段起有第二独立 agent（DeepSeek）做代码级交叉审查。

## 2. 一句话总结论

**安全机制确实能显著降力（导纳/合规臂峰值力与 FTI 大幅下降），但"在线闭环转向"无法把 Oracle 事后证明存在的成功候选转化为在线成功率（M2 pilot D3=fail，n=5 稳健）；机制上 selection gap 是序列级现象，单步开环方向不携带 Oracle 的 selection 信息（W2a/W2b 双重印证，蒸馏无增益 ≈ 随机）。阴性结论，归因为扰动部分可观性 + 恢复的序列本质，不归因于 steering 范式本身。**

## 3. 时间线（每阶段一个目录）

| 目录 | 时间 | 内容 | 结论 |
|---|---|---|---|
| `01_早期基线与数据审计_11月~12-02` | 2026-11 → 12-02 | DSRL baseline 与 fixed_force_penalty 各 5 seeds 训练（~96–140 万底层步）；10 run 全量审计导出；共同 96 万 checkpoint × 200 eps 正式重评；Gate 0 配对评估 pilot（32 eps） | baseline 终值 0.845；力惩罚版 succ 打平、step 级接触力约减半；配对/复现协议验证通过 |
| `02_Gate1安全滤波_12-03~05` | 12-03 → 12-05 | +10mm 紧条件下 hard safety filter（Stop/Damp 多阈值）pilot → 全网格（5 seeds × 7 臂 × 100 eps）+ 配对干预机制补充分析 | 滤波臂 succ 与 baseline 差 ≤4pp；力指标改善有限；接触组/安全指标口径在此阶段冻结 |
| `03_steering_pilots_12-04` | 12-04 | 在线 steering（冻结 DP + 小型 SAC actor 输出 chunk 偏置 w）v1→v5 五轮 pilot，含灾难性碰撞诊断、约束诊断、标定 | 五轮均被停止规则提前终止或未显出收益；暴露了 critic 可学性、碰撞风险等问题 |
| `04_D2与R1离线诊断_12-05` | 12-05 | D2 四模块离线诊断（critic 可学性 LORO 等）+ D2+ 鲁棒损失复核 + R1（离线冻结 critic + 固定 λ）封箱实验 | R1 sanity=fail，按执行单封箱不救；critic 信号弱被确认为瓶颈之一 |
| `05_全项目数据报告_12-06` | 12-06 | 全项目只读盘点 + 复算（run registry、16 表 9 图、claim-evidence 矩阵） | **发现旧力测量口径有误（见 00_FORCE_MEASUREMENT_WARNING）→ 触发后续 corrected 重测，旧 Gate 结论作废重估** |
| `06_M1_gate_12-07` | 12-07 | M1 三门：M1a 同步恒等式、M1b 导纳主臂、M1c Oracle Best-of-K（corrected 力口径 + 同步采样，3500 eps） | **M1a PASS / M1b FAIL**（导纳峰值力显著降但 succ 未超 Stop 参照）**/ M1c PASS**（困难种子 Oracle 恢复率@16 = 0.730 [0.660,0.801]→ 候选空间事后可达） |
| `07_M2_pilot_12-09` | 12-09~10 | M2 steer-with-compliance pilot（执行书 M2-M4）：六臂 × 100 paired seeds，D3 放量门 | **D3=fail**：SC succ 0.150 vs baseline 0.700（三成功率门全败），力门全过；不调参、不放量、永久关闭 M2 全量 |
| `08_M3_gap_distill_12-10~12` | 12-10~12 | M3（预注册 + 6 次 Amendment）：W1 多种子稳健性（n=5）、W2a 机制（方向余弦）、W2b Oracle 蒸馏（四门） | W1：D3=fail 对训练 seed 稳健（run 级 SC succ 0.064±0.046）；W2a：chunk-0 方向无信号（cos 中位 −0.045）；W2b=fail（蒸馏 0.220 ≈ 随机 0.2247）→ **gap 是序列级现象**；W3 不进入 |
| `09_后续规划_正方法v2` | 12-12 | 待导师决策的两条路线 | A = 路线 A+ 论文（素材已齐，IROS 2027 / RA-L）；B = 正方法 v2 有界 pilot（门草案 G1–G4，≤2 周） |

## 4. 建议阅读顺序

- **10 分钟**：`00_总览与现状/实验结果摘要_致导师_2026-12-13.md` → `致指挥部_执行书任务A-G状态报告_2026-12-12.md`
- **30 分钟**：加读 `08_M3.../M3_FINAL_REPORT.md`（正式结论与全部限制声明）+ `06_M1.../m1c_summary.md`
- **深入**：按目录编号 01→09 顺序读；每目录内先看预注册/执行单（"转告*.md"、PREREGISTRATION.md），再看报告。
- 全项目最完整的数据盘点在 `05_全项目数据报告_12-06/final_experiment_data_report.md`（注意其力口径已被 06 的 corrected 重测取代，读时以 06 之后为准）。

## 5. 阅读时的注意事项（避免误读）

1. **力口径分两代**：12-06 之前的力数值基于有缺陷的测量（见 `05.../00_FORCE_MEASUREMENT_WARNING.md`）；M1（12-07）起全部为 corrected 口径。跨代比较力值无意义。
2. **命名**："CBF" = fixed_force_penalty（软惩罚），与 hard safety filter（Stop/Damp）、导纳（adm15）是三套不同机制，不要混用。
3. **门判定全部点估计、事前冻结**：CI 只描述不确定性，从不用于改判；看到 FAIL 不要问"为什么不换阈值"——预注册禁止。
4. **统计单位**：配对单位是 (policy_seed, eval_seed) 配对 episode；run 级结论的重采样单位是训练 run（n=5，CI 宽，只支撑定性结论）。
5. **eval seed 分段**：50000–50099（M1 及以前）、80100–80599（M2/M3 W1）、80600–80699（W2b），互不交叠。
6. 训练剂量声明：M3 各 run 训练量由 4h GPU 上限决定（219–230 episodes，±3%），run 级比较不分离 seed 与剂量效应。

## 6. 包内校验

- `checksums.sha256`：包内全部文件的 SHA-256（副本层面）。
- 各阶段原始目录自带 manifest / 指纹表（如 `08.../w1_fingerprint_full.json` 的源文件），如需向原始数据溯源，以原始目录为准。
