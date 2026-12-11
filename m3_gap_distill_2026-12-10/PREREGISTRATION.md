# M3 预注册：Oracle—在线缺口闭合、Run 层级统计与泛化（2026-12-10 冻结版）

> 状态：**待批准**。批准前不动 GPU。本预注册延续 M2（`m2_steer_comply_2026-12-09/PREREGISTRATION.md`），
> 全部 M1/M2 冻结结论逐位有效；M3 不对既有 Gate 做任何事后改判（尤其：不得用 W1 新数据重审 M2 pilot 的 D3=fail 判定）。
> 纪律继承：corrected bulk extractor 唯一力路径；底座 DP 冻结（哈希前后一致）；不做事后救门/超参扫荡；
> 同步 RNG + 共同 seeds + 100×4 无早停；只本地 commit 不 push；Normal Admittance 不称 CBF、不声称真机安全保证。

## 1. 动机与定位

M2 pilot 终点=`fail`（D3: g1/g2/g3 FAIL, g4/g5/g6 PASS），揭示"Oracle 事后可达（M1c 0.730@16）
≠ 在线可学（SC succ 0.150）"。M2 pilot 为单次训练 run（seed 7101），结论限于该 run（B 层级声明）。
M3 三个工作流（W1/W2/W3）针对论文级弱点补强，全部预注册在先。

## 2. W1 — Multi-seed run 层级统计（机械重跑，无新行为假设）

- **做法**：以 M2 冻结管线（脚本哈希见 §6）原样重跑两臂（steer_comply 31D / blind_steer 23D），
  新训练 seed = **7202 / 7303 / 7404 / 7505**（与原 7101 合计 5 runs）。
  每 run 预算不变：≤1000 eps 且 ≤4 GPU·h/臂，先到先停，只用最终预算点 checkpoint。
- **评估**：每 run 使用**独立 fresh eval seed 块**（每块 100 seeds，见 §4），
  两臂 + 四冻结对照臂（baseline/stop21/damp21/adm15，policy_seed=1，run_phase0_gate.py 原协议）。
- **统计层级声明**：外层重采样单位 = 训练 run（n=5）；100 eval seeds 为内层配对单位。
  报告 run 级 mean 与 bootstrap CI（对 run 重采样），以及每 run 的配对 Δ（对齐 ep_seed）。
- **判定条款**：W1 不设行为门、不重开 D3。产出 = D3 六门各指标的 run 级方差与稳健性
  （"fail 是否 run 间稳定"）。若出现 run 间结论翻转，如实报告，不改判 M2。

## 3. W2 — Oracle—在线 selection gap 机制分析 + Oracle 蒸馏

### W2a（机制分析，描述性，无门）
- **同初始状态对齐**：M1c 的 141 困难种子（adm15_fail，+10mm 条件）与 M2 评估用 seeds
  （80100–80199）属不同种子集——**禁止跨种子集直接比较**（Rev1.1）。
  因此用 M2 steer_comply 最终 checkpoint（seed 7101）在这 141 个困难种子的初始状态上按同一协议
  （policy_seed=1、salt=m1_phase0_v1、100×4 无早停）新跑一次在线评估，与 M1c 原始 tries 对齐比较。
- **预注册指标**：在线逐 chunk w 与 Oracle r=2.0 成功 tries 的 w 的范数分布、
  逐维符号一致率、在线 w 与最近 Oracle 成功 w 的余弦相似度分位数、成功率。
  上述指标定义先于结果冻结；只报告分布，不作因果声称。

### W2b（Oracle 蒸馏 → 正结果候选）
- **数据**：M1c +10mm、r=2.0 主半径的全部 tries（141 seeds × 32 tries），含 w 向量、初始状态、成败。
  蒸馏目标 = 每个困难种子上**首个成功 try 的 w***（若无成功 try 则该种子不入训练集；
  该规则先于结果冻结，防止事后挑选）。输入 = try 起始时刻 obs23（与 M2 chunk env 的 23D 口径一致）。
- **模型**：监督 MLP（obs23 → 28D w，输出 clip 到 w_max=2.0 语义），隐藏层 ≤2048×3（不超出现有网络族）。
  训练/验证切分按种子 8:2（切分种子由 sha256 派生固定）。蒸馏模型**只在 chunk 0 输出一次 w**
  （单步开环，与 Oracle 协议一致），不迭代、不微调底座 DP。
- **评估**：fresh eval seed 块（§4），同六指标套件；对照 = Baseline 与 SC(seed 7101) 在同一批 seeds。
- **W2b 行为门（点估计，CI 全报不改判）**：
  ① succ(distilled) ≥ succ(SC) + 0.05；
  ② succ(distilled) ≥ succ(Baseline) − 0.10（允许小幅代价，因蒸馏源自困难种子）；
  ③ Δoe_ms_peak 与 Δoe_fti(distilled − Baseline) ≤ +0.5N / +5 N·s（不得显著恶化安全指标）；
  ④ 完整性：DP 冻结哈希一致、无 NaN、日志完整。
  判定：**pass → 候选正结果写入论文**；**fail → 如实报告负结果，归路线 A+ 素材**，不救门。

## 4. Seed 段审计（无碰撞）

| 用途 | 段 | 状态 |
|---|---|---|
| 既有占用 | 50000–50199 formal_reeval/M1c、60000–60049 calib、79000–79009 M2 smoke、80100–80199 M2 pilot eval、81000–81199 M2 全量预留 | 不动 |
| W1 eval run2–run5 | 80200–80299 / 80300–80399 / 80400–80499 / 80500–80599 | 新申请 |
| W2b 蒸馏评估 | 80600–80699 | 新申请 |
| W1 训练 seed | 7202/7303/7404/7505（train ep seed = seed×10000+counter） | 新申请，与 7101 段无交叠 |
| W2a 在线对齐 | 复用 M1c 困难种子初始状态（分析专用，不产生新 Gate 声明） | 合法 |

## 5. 预算（单卡 V100 串行）

- W1：训练 4 runs × ≤8h ≈ ≤32h；评估 4 runs ×(2 训练臂+4 对照臂)×100 eps×~21s ≈ ≤14h
- W2a：141 eps ≈ ≤1h；W2b：监督训练 ≤1h + 评估 ≤2h
- 合计 **≤~50 GPU·h**（约 2.1 天 wall），超预算即按已完成 run 数如实报告，不追加
- W3（第二任务泛化）：**本预注册不授权**。决策条款：W1+W2 完成后，若 W2b 门 pass，
  另立新预注册做完整版（transport 预训练+协议重建，~4–6 天）；否则只做 square +15mm 弱泛化附录。

## 6. 冻结哈希（sha256 前 16 位）

| 文件 | hash |
|---|---|
| train_m2_pilot.py | e70bc9930ce892ca（W1 参数化后） |
| eval_m2_pilot.py | dc34e57ccc3e0af6（W1 参数化后） |
| m2_chunk_env.py | a6a3d49096dbfdb7（W1 参数化后） |
| m2_sac.py | 84f1e925b3d02398 |
| analyze_m2_pilot.py | dd9f16fa3e3e075c |
| analyze_m3_w1.py | bfc0b9e803c93c4f |
| run_phase0_gate.py | 65c250d843d9c152 |
| rng_sync.py | 363bbfca7f18d9ab |
| force_sensor.py | ce34fadf…（M1 冻结） |
| admittance_wrapper.py | 6aec256f…（M1 冻结） |

**Amendment #1（2026-12-10，数据收集前）**：train/eval/m2_chunk_env 三脚本做 W1 种子参数化
（`--train-seed`/`--eval-seeds`/`--ckpt` 参数；ep_seed 派生改为 `seed*10000+counter`，
seed=7101 时与原 `71010000+counter` 逐位等价）。属参数化非行为改动，改后先行 smoke 验证
（ep_seed=72020000 派生正确、eval 参数块正确），再补哈希、commit，然后才启动 W1。
新增 W2 脚本（gap 分析/蒸馏）在写入后立即补哈希并 commit，先于运行。

## 7. 终点条款

W1+W2 完成后停止汇报；W2b=pass 且获批准 → 才进入 W3 预注册。E/F/G 及任何超参扫荡未授权。

## 8. Amendment #2（2026-12-10，W2 数据收集前）——结构澄清与协议修正

以下澄清/修正均在任何 W2 数据收集前冻结，不改变任何已收集数据或既有判定。

### 8.1 结构澄清：141 困难种子 = (policy_seed, eval_ep_seed) 对
`adm15_fail_seeds.json` 的 141 条为 5 个 policy seed 的 (ps, es) 对：
ps dist {1:21, 2:47, 3:27, 4:24, 5:22}（Phase-0 为 5 seeds×7 arms）。
tries 数据经 (ps, es, try_idx) 三元组复核：4512 unique tries / 141 pairs / 每对 32 tries，
与归档 checksums.sha256 逐位一致（本日初查曾误以 (es,try) 为键误报 70 seeds/重复，已纠正并记录）。

### 8.2 Oracle 协议澄清（纠正本文 §3 W2b 的错误描述）
- Oracle **逐 chunk 重采样** w（每 chunk 独立 w=r·u，r=2.0 时 ‖w‖≡2.0；torch cuda 全局流，
  由 per-try salt→try_seed 播种，可逐位复现）；tries 记录仅存 w_norm_mean，w 本体由 try_seed 重建。
- Oracle tries 期间 adm15 ON（records: intervention_episode=True）。
- 因此蒸馏目标 = 首个成功 try 的 **chunk-0 w（w\_0\*）**；蒸馏臂评估协议 = **chunk0 蒸馏 w
  （2.0·MLP(obs23)/‖MLP(obs23)‖，固定范数投影，与 oracle 候选族一致），chunks 1–99 逐 chunk
  i.i.d. r=2.0（episode 流播种，与 oracle 协议一致），adm15 ON**。纠正 §3 中「单步开环」表述。

### 8.3 主/次分析范围
- **主分析限定 ps=1 子集**（21 pairs，其中 19 对 ≥1 成功 try @r=2.0/10mm），与评估底座
  （Baseline/SC=ps1 底座）严格对齐；W2a 在线对齐也限定 ps=1 的 21 个 eval_ep_seed。
- **次要探索（预注册，不支撑终点判定）**：全 141 pairs 混合底座训练，检验「跨底座 w\* 迁移/初始几何主导」假设。
- 数据集实际规模如实记录（主 19 对、次 118 对）；规模小是既定事实，不事后改设计。

### 8.4 W2 新增脚本清单（写入后立即补哈希并 commit，先于运行）
run_w2a_online.py / build_w2b_dataset.py / train_w2b_distill.py / eval_w2b_distill.py / analyze_w2b.py。
评估 seed 块 80600–80699；对照 Baseline（run_phase0_gate.py）与 SC(ps1, seed7101 ckpt，eval_m2_pilot.py）同块配对。

哈希（sha256 前 16 位，py_compile 通过）：
| 文件 | hash |
|---|---|
| run_w2a_online.py | 9ddd5c6daf938442（Am#4 后） |
| build_w2b_dataset.py | 81133336bfd72f7b |
| train_w2b_distill.py | 5574f0a0fbb0de35（Am#4 后） |
| eval_w2b_distill.py | 1c5959550c36b236 |
| analyze_w2b.py | 688c91e7cc50aa8c |
| analyze_w2a.py | ff0a48803c0cfcee |

## 10. Amendment #4（2026-12-11，W2b 评估数据收集前）——W2 脚本两处 bug 修复

- **run_w2a_online.py**：init_state_hash 口径误写。Phase-0 口径 = 23D **float64**
  （env obs 原生 f64；取证实证 f64 逐位 match `1416c8113f1b`）。初版误哈希 31D obs，
  第一次修复误用 float32 转换；最终版直接哈希 `m2env._s`（f64），重跑后 **21/21 对齐通过**。
  注意：M2 eval 记录的 init_state_hash 为 31D float32 口径，仅内部自洽，不可与 Phase-0/Oracle
  记录交叉比对（配对一律按 ep_seed，不靠 hash）。
- **train_w2b_distill.py**：运算符优先级 bug（`Xv, Yv = t if cond else (None,None)` 误拆包），已修复。
- 两修复均发生于对应输出数据收集/门判定之前；蒸馏数据集（118 对）重建逻辑未变、无需重跑。
- 另：新增 analyze_w2a.py（gap 度量脚本，纯 CPU，指标定义见 §3 W2a 与脚本 docstring）。

## 11. Amendment #5（2026-12-11，W2b 判定时）——两处工程事件与一处精确化

- **并行评估编排失败**：W2b 首次并行启动时 shell 优先级错误（`cd && PY=… && E=… && cmd &`
  将变量赋值吞入第一个后台任务），3/4 进程即死；ps1 臂完整跑完证明脚本无损。改用脚本文件
  `run_w2b_eval.sh` 重跑，断点续跑无重复。期间曾以前台 timeout 100s 试跑 all141 产生 4 条 episode，
  与后续正式运行同一脚本同一参数，按 ep_seed 去重后并入（等价于续跑）。
- **analyze_w2b.py 成功率门改整数计数比较**：g1 点估计恰好卡在阈值（Δ=5/100），float64 路径
  (22/100)−(17/100)=0.0499… 产生伪 FAIL。改为整数计数（nD−nS≥5）实现预注册阈值的精确语义；
  修正后 g1=PASS，**verdict 不变（g2 FAIL）**，不构成事后救门。
- W2b 终判：**fail**。g1 PASS（distilled_ps1 0.220 vs SC 0.170，恰 +0.05）、
  g2 FAIL（0.220 vs baseline 0.710，需 ≥0.610）、g3 PASS（Δoe_fti −12.03、Δoe_peak −2.621，均不劣化）、g4 PASS。
  机制一致性证据：distilled 两臂成功率 0.220 ≈ oracle 单 try 随机成功率 1013/4512=0.2247——
  蒸馏相对随机单次尝试无增益，与 W2a「chunk-0 方向无信号」互证。selection gap 为序列级现象。

## 9. Amendment #3（2026-12-10，runs 2–4 启动前）——评估并行化（纯工程优化）

- **动机**：评估阶段 GPU 占用 ~5%（瓶颈为 CPU MuJoCo 物理步进），串行六臂评估耗时 3.5h/run。
- **改动**：runs 2–4 采用 `run_m3_w1_one.sh` 包装——两臂**仍严格串行训练**（保护 4h wall-clock
  预算语义与 run 7101 的可比性），评估改为**六臂六进程并行**（每进程独立跑 100 seeds）。
- **正确性论证**：评估结果由 (policy_seed, ep_seed, salt) 逐位决定，进程并发不改变数值
  （M1c 16-lane 先例已验证）；断点续跑按 ep_seed 去重逻辑不变；任一进程失败即整 run 失败。
- **run1（7202）**：保持启动时的串行链不动，不中途重构。
- 性质：执行并发度优化，协议/配置/行为零改动；总时间 46h → ~36h。

## 12. Amendment #6（2026-12-11，runs 3–5 数据前）——外部审核三条意见的处理

外部复核（独立 AI 审核员，纯文本口径）提出三条，处理如下：
1. **剂量混淆（接受）**：4h wall-clock cap 为实际剂量变量，episodes_done 逐 run 不同
  （229/219/226/…）。analyze_m3_w1.py 增补 per-run episodes_done/stop_reason 显式报告与
  剂量混淆声明（run 级比较不可分离 seed 与训练量效应）。新哈希 07db32e6c9e0ebdf。
2. **W2b g1 卡界（同意）**：机制结论按两次独立印证收敛为「chunk-0 不可承载 selection，
  gap 为序列级现象」，写入 M3 最终报告。
3. **tag 归档（部分误报）**：m1c-pass-2026-12-09 存在（loose ref，非 packed-refs）；
  m2-pilot tag 确缺，补打 m2-pilot-2026-12-09→a8b6ee5、m3-w2-2026-12-11→c73a5f5（待批准）。
