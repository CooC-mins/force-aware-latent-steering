# M3 最终报告：Oracle—在线缺口机制与 Run 层级稳健性（W1+W2 定稿）

- 日期：2026-12-12
- 依据：`PREREGISTRATION.md`（2026-12-10 冻结版）及 Amendment #1–#6
- 范围声明：本报告只对 M3 W1/W2 结果负责。全部 M1/M2 冻结结论逐位有效；
  M3 不设行为门、不重开 D3、不对 M2 pilot 的 D3=fail 做任何事后改判（预注册 §1）。
- 外部复核：全部数据经独立 agent（DeepSeek）代码级审查 + 本机（Kimi Code）全量逐行
  数据审计，交互记录与决议存档于 `w1/deepseek_audit/`。

---

## 1. 执行摘要

| 工作流 | 性质 | 结果 |
|---|---|---|
| W1（run 层级统计，n=5） | 机械重跑，无新行为假设 | steer_comply 低成功率在 5 个训练 run 上**定性一致**（run 级 succ 0.02–0.15），M2 D3=fail 结论对训练 seed 稳健 |
| W2a（机制分析，描述性，无门） | 同初始状态对齐 | 在线 w 与 Oracle 成功 w0 的 chunk-0 方向余弦中位数 **−0.045**，符号一致率 0.485 ≈ 随机（0.5）→ **chunk-0 方向无信号** |
| W2b（Oracle 蒸馏，四门） | 正结果候选 | **verdict = fail**（g2 FAIL）；蒸馏成功率 0.220 ≈ Oracle 单 try 随机成功率 0.2247，无增益。如实报告负结果，归路线 A+ 素材 |

机制结论（Amendment #6 第 2 条收敛措辞）：**selection gap 是序列级现象，
chunk-0 单步开环无法承载 Oracle 的 selection 信息**——由 W2a 方向统计与 W2b 蒸馏无增益
两次独立印证支持。

---

## 2. W1 — Run 层级统计（n=5：7101 + 7202/7303/7404/7505）

外层重采样单位 = 训练 run（n=5）；内层 = 每 run 100 个配对 eval seeds
（80100–80599 五段互不交叠，预注册 §4）。数据：`w1/w1_run_level_report.json`
（分析脚本 `analyze_m3_w1.py`，内建逐 run coverage assert 全部通过）。

### 2.1 逐 run 主指标

| 指标 | s7101 | s7202 | s7303 | s7404 | s7505 | run 级 mean±std [CI95] |
|---|---|---|---|---|---|---|
| succ_steer_comply | 0.150 | 0.070 | 0.030 | 0.050 | 0.020 | **0.064±0.046 [0.030, 0.110]** |
| succ_blind_steer | 0.020 | 0.120 | 0.070 | 0.040 | 0.120 | 0.074±0.041 [0.038, 0.110] |
| succ_baseline | 0.700 | 0.780 | 0.760 | 0.680 | 0.750 | 0.734±0.038 [0.700, 0.766] |
| succ_adm15 | 0.690 | 0.760 | 0.700 | 0.650 | 0.710 | 0.702±0.035 [0.670, 0.736] |
| oe_fti_steer_comply | 36.5 | 40.3 | 24.7 | 27.1 | 31.9 | **32.1±5.7 [27.1, 37.1]** |
| oe_fti_blind_steer | 76.0 | 100.9 | 85.8 | 94.3 | 96.2 | 90.6±8.8 [82.0, 97.7] |
| oe_fti_baseline | 72.9 | 39.8 | 47.6 | 63.8 | 52.4 | 55.3±11.7 [45.4, 66.0] |
| oe_peak_steer_comply | 5.79 | 6.31 | 4.40 | 5.17 | 6.36 | **5.61±0.74 [4.94, 6.22]** |
| oe_peak_baseline | 8.00 | 7.90 | 8.41 | 8.23 | 8.52 | 8.21±0.24 [8.00, 8.42] |

配对 Δ（SC − 参照，逐 run 内对齐 ep_seed 后取 run 级）：

| Δ 指标 | mean±std [CI95] | 解读 |
|---|---|---|
| Δsucc(SC−baseline) | −0.670±0.070 [−0.726, −0.602] | 任务代价大且跨 run 一致 |
| Δsucc(SC−blind) | −0.010±0.078 [−0.068, 0.062] | 成功率与 blind 无可靠差异 |
| Δfti(SC−blind) | −58.5±9.8 [−64.8, −48.7] | 力接触显著低于 blind，跨 run 一致 |
| Δpeak(SC−baseline) | −2.61±0.85 [−3.44, −1.94] | 峰值力低于 baseline，跨 run 一致 |

### 2.2 剂量声明（Amendment #6 第 1 条，强制）

各 run 训练剂量由 4h wall-clock cap 决定且逐 run 不同：episodes_done(steer_comply)
= 229/229/219/228/228，episodes_done(blind_steer) = 228/230/226/229/228
（全部 stop_reason = gpu_hour_cap_4.0h）。**run 级比较无法分离 seed 效应与训练量效应**；
剂量变异 ~±3% 为二阶因素，主结论仅依赖跨 run 定性一致性。
s7101 的 succ(SC)=0.150 为 5 run 最高值——M2 pilot 单 run 结论（B 层级）的局限与
预注册预期相符，run 层级（n=5）均值 0.064 为代表性估计。

### 2.3 W1 结论

1. steer_comply 的低任务成功率（相对 baseline 约 −0.67）在 5 个独立训练 run 上定性一致，
   M2 的 D3=fail 判定**对训练 seed 稳健**（本报告不改判，仅提供方差与稳健性证据）。
2. SC 的安全指标优势（fti、peak 低于 baseline 与 blind）同样跨 run 一致，
   「以任务代价换力合规」的定性画像在 run 层级成立。

---

## 3. W2a — 机制分析（描述性，无门）

同初始状态对齐：M2 SC(7101) 在 M1c 的 21 个 ps1 困难（policy_seed, ep_seed）对上按同一协议
（policy_seed=1、salt=m1_phase0_v1、100×4 无早停）在线重估（21/21 init_state_hash 对齐通过，
Amendment #4）。禁止跨种子集直接比较（Rev1.1），以下比较均在该对齐集内。

| 指标 | 数值 | 说明 |
|---|---|---|
| 在线 SC 成功率（hard21） | 0.0952 | |
| Oracle 恢复率（r=2.0, 32 tries） | 19/21 | |
| 在线 w0 范数 | mean 6.42（5.78–7.51） | **口径见下注** |
| cos（在线 w0, 最近成功 Oracle w0） | 中位 **−0.045**（p25 −0.18, p75 +0.08），n=19 | ≈ 0，方向无信号 |
| cos（在线 w0, 失败 Oracle w0 中位方向） | 0.023 | 成功/失败方向不可分 |
| 逐维符号一致率 | 0.485 | ≈ 随机水平 0.5 |

> **量纲口径说明（外部复核意见，强制写入）**：在线 w 为逐维 ×2.0 clip 后的 28D 向量
> （L2 范数上界 2√28≈10.58）；Oracle w 为逐 chunk 单位方向×2.0（4×7 拼接，‖w‖≡2.0）。
> 两者范数口径不同，**W2a 仅比较方向 cosine，不做范数对比**；在线 w 范数 6.42
> 不得解读为「在线比 Oracle 更激进」。

**结论（描述性，不作因果声称）**：在线策略在 chunk-0 时刻的 w 方向与 Oracle 成功 tries
的方向无可测对齐（余弦中位数 ≈ 0、符号一致率 ≈ 随机），且 Oracle 成功/失败 tries 的方向
也不可分——chunk-0 的单步方向不携带 selection 信号。

---

## 4. W2b — Oracle 蒸馏（四门判定，负结果）

### 4.1 设置

- 数据：M1c +10mm、r=2.0 全部 tries；蒸馏目标 = 每个困难种子首个成功 try 的 w*
  （规则先于结果冻结）；输入 = try 起始 obs23。
  主分析集 **ps1：n_pairs=19（train 15 / val 4）**；探索集 all141：n=118（94/24），
  all141 不支撑终点（预注册 §8.3）。
- 模型：监督 MLP（obs23→28D w，clip w_max=2.0 语义），仅 chunk-0 单步开环输出，
  不迭代、不微调底座 DP。
- 评估：fresh 块 80600–80699，对照 = Baseline 与 SC(7101) 同批 seeds，点估计判定、
  CI 全报不改判。

### 4.2 小样本限制声明（外部复核意见，强制写入）

**ps1 蒸馏为小样本可行性验证（train 15 / val 4），不是可泛化模型**——早停依据仅
4 个验证样本，best_loss 0.151 的拟合本质是对 15 个 (obs23→w0*) 对的记忆。
因此：①ps1 的 W2b 数值可用作「该蒸馏管线在本任务无增益」的证据；②**不得**用其外推
「蒸馏方法本身不行」——样本量根本不足以训练可泛化映射。W2b=fail 的机制解释归因为
「chunk-0 方向无信号 + gap 为序列级现象」（与 W2a 中位 cos=−0.045 互证），
**不归因于蒸馏容量或训练不足**。

### 4.3 门判定（与 `w2/w2b_gate_report.json` 逐位一致）

| 指标 | distilled_ps1 | SC(7101) | baseline | （参考：distilled_all141） |
|---|---|---|---|---|
| succ | 0.220 | 0.170 | 0.710 | 0.220 |
| oe_fti | 45.80 | 37.70 | 57.83 | 45.68 |
| oe_ms_peak | 5.81 | 6.11 | 8.43 | 5.32 |

| 门 | 判据 | 结果 |
|---|---|---|
| g1 succ ≥ SC+0.05 | 22−17=5，整数计数 ≥5（Am#5 精确化） | **PASS** |
| g2 succ ≥ baseline−0.10 | 0.220 vs 需 ≥0.610 | **FAIL** |
| g3 安全不劣化 | Δfti −12.03 ≤ +5、Δpeak −2.62 ≤ +0.5 | **PASS** |
| g4 完整性 | DP 冻结哈希一致、无 NaN、覆盖完整 | **PASS** |

**verdict = fail**（g2 未过）。机制一致性证据：distilled 两臂 succ 0.220 ≈ Oracle 单 try
随机成功率 1013/4512 = 0.2247——蒸馏输出等价于从成功 w* 分布中随机抽一次，无 selection
增益，与 W2a「chunk-0 方向无信号」互证。

### 4.4 工程事件如实记录（Amendment #5）

- W2b 首次并行启动因 shell 优先级错误 3/4 进程即死；改脚本化重跑，断点续跑按 ep_seed
  去重（含一次 100s 试跑并入的 4 条 episode，同脚本同参数，等价续跑）。
- g1 判定点估计恰卡阈值，float64 路径产生伪 FAIL；改整数计数实现预注册阈值精确语义。
  修正后 g1=PASS，**verdict 不变（g2 FAIL），不构成事后救门**。

---

## 5. 数据完整性与可审计性

### 5.1 全量逐行审计（Kimi Code 执行，DeepSeek 交叉复核认可）

范围：5 个 run × 六臂（每臂 100 episodes）+ W2 四臂（80600–80699）。
结果：每臂 ep_seed 集合恰为对应 seed 块、无缺失/重复、success/oe_fti/oe_ms_peak
全部有限、臂间配对集合完全对齐——**ALL_OK**。
存档：`w1/deepseek_audit/KIMI_integrity_audit_2026-12-12.json` 与
`KIMI_integrity_audit_s7505.json`（脚本同目录，可重跑复核）。

### 5.2 Provenance（区分两类来源——外部复核意见，强制措辞）

- **训练臂**（steer_comply / blind_steer）：provenance 由 **eval 记录内
  `ckpt_final_sha256` 字段**保证。5 run × 2 臂 = 10/10 记录内哈希唯一且 ==
  磁盘 ckpt 实算 sha256。
- **蒸馏臂与四对照臂**（distilled_*、baseline/stop21/damp21/adm15）：记录层无 ckpt
  哈希字段，provenance 由 **manifest/指纹表中的 .pt 文件哈希**间接保证
  （w2 两个蒸馏 .pt 在 m3_manifest 可核；对照臂为冻结底座 DP，policy_seed=1）。
- 已知 cosmetic 缺陷（不修，注明备查）：六臂并行评估时各臂同写 `run_header_1.json`，
  末位臂（baseline）覆盖其余，header 汇总层不完整；记录层 provenance 不受影响。

### 5.3 指纹清单与覆盖范围（外部复核意见，强制限定）

- `m3_manifest.json` = **s7202 run + w2 产物**的首批清单（24 条，全部重算校验通过），
  **不构成 W1 全量数据指纹**。
- **W1 全量指纹** = `w1/w1_fingerprint_full.json`（50 条：5 run × 每 run
  6 eval jsonl + 2 ckpt_final + 2 train_summary，missing=0；与 m3_manifest 重叠条目
  交叉验证 8/8 一致）。

---

## 6. 终点条款执行

按预注册 §7：**W1+W2 已完成，M3 工作流至此停止汇报**。W2b = fail，
「W2b=pass 且获批准 → 才进入 W3」的条件未满足，**W3（第二任务泛化）不进入、不预注册**。
E/F/G 及任何超参扫荡未授权，未执行。

## 7. 限制

1. run 级 n=5 的 bootstrap CI 较宽，只支撑定性稳健性结论，不支撑精细效应量比较。
2. 剂量混淆不可分离（§2.2 声明）。
3. ps1 蒸馏结论受小样本限制（§4.2 声明）；all141 为探索性，不支撑终点。
4. 在线/Oracle 的范数口径不同，方向以外的比较不作声称（§3 注）。
5. M2 eval 记录的 init_state_hash 为 31D float32 口径，仅内部自洽；跨协议配对一律按
   ep_seed，不靠 hash（Am#4）。

## 8. 产物清单

| 产物 | 路径 |
|---|---|
| W1 run 级统计 | `w1/w1_run_level_report.json`（脚本 `analyze_m3_w1.py`） |
| W2a 机制指标 | `w2/w2a_gap_metrics.json` |
| W2b 门判定 | `w2/w2b_gate_report.json` |
| 全量审计 | `w1/deepseek_audit/KIMI_integrity_audit_2026-12-12.json`、`KIMI_integrity_audit_s7505.json` |
| W1 全量指纹 | `w1/w1_fingerprint_full.json`；w2/首批指纹 `m3_manifest.json` |
| 外部复核往来 | `w1/deepseek_audit/`（KIMI_CODE_REVIEW_DECISIONS.md / KIMI_RESPONSE.md / DEEPSEEK_RECHECK_OF_KIMI.md） |
| 预注册与修订 | `PREREGISTRATION.md`（Amendment #1–#6） |
