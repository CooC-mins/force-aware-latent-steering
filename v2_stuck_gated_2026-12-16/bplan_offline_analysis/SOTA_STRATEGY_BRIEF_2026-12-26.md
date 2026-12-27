# SOTA 导向独立战略会诊简报（2026-12-26 23:58）

> 请你作为独立的资深机器人学习审稿人 + 实验战略顾问，只读分析（不要修改任何文件、不要跑 GPU）。给出直接、诚实、可执行的战略裁决，不要讨好用户或导师。如需核实代码细节，可读文末列出的文件路径。

## 0. 决策背景（用户最新明确指示）
- 导师不懂具体技术细节，其规划书（含 G1–G4 门）也是用 Claude 写的；问导师等于问另一个 AI，浪费时间。导师只要**能发顶刊（IROS/RA-L/CoRL 级别）的 SOTA / 强正向结果**，对具体实现完全放权。
- 用户要求我们**靠自己制定路线**，不盲目守一份 Claude 写的执行书门槛（G1–G4），但也不许伪造数据、不许事后改门冒充预注册 PASS。G4（冻结单一共享扩散底座 DP sha 不变）与“不碰在线随机潜 w 盲搜冲 G2”（Stage 1b 止损纪律）仍是底线；已训练好的 CBF 潜策略 actor（`predict_diffused` 注入同一冻结底座）是允许使用的。
- 论文原定 2027 年投稿（IROS 2027 通常截止在次年 3 月左右，距今约 2 个月；但导师阶段汇报在 **12/29–30**，需拿出拿得出手的阶段性正向主线）。本地算力：**仅 1 张 V100-32GB，每天凌晨 03:00 定时关机重建容器**（持久盘 `/data/coding` 保留；新实验若逐 seed 原子 append 落盘可安全断点续跑）。现在是 **12/26 23:58**，离今晚 03:00 约 3 小时。

## 1. 任务、资产与协议口径
- 环境：robosuite `NutAssemblyRound`（方形螺母套柱，ManiSkill 之外本机仅有此环境具备完整预训练 DSRL 底座与 5+5 权重；第 2 任务从零采离线数据+训 DSRL 底座估计需 ~10 天连续 GPU，但每天 03:00 会重启打断）。
- 偏移工况：+10mm 横向 nut 初始偏移（`qpos[NUT_ADR] += 0.01`）为主，另有 +5mm / +15mm 偏移对照经验。
- 冻结底座：DSRL（Wagenmaker 2025）潜空间 RL steering 框架，5 个策略训练种子 `ps=1..5`（`ft_policy_240000_steps.zip`），共享同一个冻结 `base_policy` 扩散先验（`state_3000.pt`，sha16 `e4b391aedc33e8a9`）。评测动作为 `model.predict_diffused(obs, deterministic=False)`（每个 chunk 输出 4 步动作 = 20 env steps，ACT=4, DT=0.05）。
- CBF 权重：`fixed_force_penalty_seed{ps}`（2026-12-02 训练），在 DSRL 基础上用 `CBFRewardWrapper(f_max=400, alpha=0.001)` 微调——惩罚夹爪 3 刚体 `cfrc_ext` 平动模长 >400N。**注意：CBF 训练期不使用 `NormalAdmittance(15N)` 导纳滤波器**（给 CBF 后段强加 adm15 已实测使 easy 崩到 0.917）。
- 评测力真值 `oe_*`：corrected EnvForceExtractor 提取的 obj×(peg∪env) 接触力；`oe_fti` 为全程力积分（N·s），`oe_ms_peak` 为全程最大力峰值（N），与 CBF 训练惩罚的 `cfrc_ext` 口径不同（引用必须披露）。
- 协议：100 chunks = 400 env steps = 20s 不早停，`success` 全程 OR 锁存（消除早成功减时的 FTI 时长混杂）；`K=20` 表示前 20 chunk（ci=0..19，共 80 步）用前策略，在 `ci==20` 步进前判一次是否切换，切换锁存不回翻。同进程配对 + `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`，逐局 `EpisodeRNGSync` 重置 RNG，已验证重复跑逐字段完全相等、未切换 I=0 精确成立。

## 2. 已冻结的真实实验证据（全部可直接引用，无编造）

### 2.1 今晚 23:29 刚收官的 PT 4 臂纯训练预注册实验（`763000–763199` n=200，+10mm，100-chunk 不早停）
- PREREG 先于数据冻结（mtime/哈希全程未变），冻结前过 Gemini 预审 `PASS_TO_FREEZE`。四臂直接闭环（不是快照分叉近似）：
  - `baseline`（全程 base）：succ **0.755**（easy 151 / hard 49），FTI 均值 37.74，MS_peak 均值 8.490。
  - `adm15`（t=0 全程 base+15N 导纳）：succ **0.735**，hard_rec 0.1224，easy_ret 0.9338，FTI 43.10，MS 7.612。
  - `V1`（前 20 chunk base → K 后若未成功切 CBF）：succ **0.805**（对 base +0.050，配对 95%CI **[+0.005,+0.10]**；对 adm15 +0.070，CI [+0.015,+0.125]），hard_rec **0.3469**（17/49），easy_ret **0.9536**（144/151），FTI 34.75（ΔFTI -2.99，Bonf97.5% CI [-19.79, +15.26]），MS 8.666（ΔMS +0.18，CI [-0.88,+1.22]）。
  - `V4`（前 20 chunk base+adm15 → K 后切 CBF）：succ **0.810**（+0.055，95%CI [+0.005,+0.105]），hard_rec **0.3673**，easy_ret **0.9536**，FTI 39.22（ΔFTI +1.48，CI [-17.56,+22.76]），MS 8.535（ΔMS +0.04，CI [-1.04,+1.10]）。
- **关键结构性事实**：在 `ci=20` 切换时刻之前，200 局中 baseline/adm15 **0 局成功**（baseline 成功 chunk 中位数 28、IQR [25,32]、90% 分位 39，即绝大多数成功集中在 chunk 21–40）。所以 V1/V4 实际 **100% 全部切换（switched=200/200）**，没有任何“未切换局 I=0 保护”在正式段发生；`V1` 实质等价于“前 80 步 baseline 预热 + 后 320 步无条件 CBF”。
- 点门结果：V1、V4 均过原 Claude 版 G1（`succ>=max(base+0.02, adm15+0.05)=0.785` 且 `easy>=0.92`）与 G2（`hard>=0.25`）点门，但 **G3（ΔFTI 与 ΔMS 的 Bonf97.5% CI 上界全 <0）未过**，预注册裁决 `g12_full_pass_g3_fail`、`selected_for_dev=None`，未跑 dev。
- 跨底座簇异质性（事后描述）：V1-base 的 succ 差 ps1..5 为 +5pp / +20pp / +5pp / **-2.5pp / -2.5pp**；V1 的 ΔFTI 在 ps2/ps3 为正（+5.69/+7.86）。

### 2.2 CBF 三系统对照（2026-12-25 预注册，`cbff_system_compare` +10mm 新段 `761600–761849` n=250，100-chunk 不早停）
- `System-Baseline`：succ **0.668**，FTI **61.98**，力率 3.575 N，MS 8.28。
- `System-GS`（GateSearch 零重训分类器哨兵+力触发干预）：succ 0.676（+0.008，基本不涨），FTI **34.40**（ΔFTI -27.57，Bonf CI [-47.05,-11.50]），力率 2.200（Δ -1.375，CI<0），easy_ret **1.000**，MS 8.15。
- `System-CBF`（从 t=0 全程跑 CBF actor，无 adm）：succ **0.760**（对 base **+9.2pp，Bonf CI [+0.008,+0.176] 显著为正**；对 GS +8.4pp CI [+0.001,+0.168]），FTI **28.51**（对 base **ΔFTI -33.46，Bonf CI [-58.62,-10.26] 显著降载，数值上甚至比 GS 的 34.40 更低**；对 GS ΔFTI -5.89 CI 跨0），力率 **2.034**（Δrate -1.54，CI [-2.79,-0.37]），easy_ret 仅 **0.8383**（毁了 26 个 base-easy），MS_peak 8.623（ΔMS +0.34 CI 跨0）。
- 注意：同为 +10mm，该段 base succ 0.668，而 PT 段 base succ 0.755（相差 8.7pp，批次/seed 抽样差异不小）。
- +15mm 强卡阻对照（`762000–762249` n=250）：base succ 0.628、CBF 0.700（Δ+0.072，CI [-0.02,0.16] 跨0）、CBF easy_ret 0.764、ΔFTI -13.2 CI 跨0；GS 在 +15mm 仍稳降 FTI（Δ-12.38，CI [-22.25,-4.11]）、easy_ret 0.968。

### 2.3 失败搜索/点均值/分类器门的历史证据链（全部已冻结）
- 点均值引导 M3 / Rung-1 / Step4 fix1：蒸馏 ≈ 随机（0.220 vs 0.225），点均值 μ 与 baseline dev 0 差异（0.690，hard 0.037）。
- 在线随机潜 `w` 搜索：GateSearch v1 dev succ 0.73（G1/G2 fail）、hard 仅 0.037，但 easy 0.986 与 ΔFTI -8.27 CI<0 子门过；Stage 1（57 网格）0/57 达 hard≥0.25；Stage 1b（OU 平滑探索 3 变体）0/3 触发硬止损，**已永久禁止在线随机潜 w 盲搜冲 G2**。
- M1c Oracle Pass@16 = 0.730 [0.66,0.80]：证明允许重置重试时多模态解可达，但单次盲跑不是 Pass@K。
- 两轮分类器 `p_fail` 门控 CBF 交接（独立训练种子段，n=120 与 n=150）：`p_fail>=0.7` 正选（hard_rec 0.083）和 `p_fail<=0.5` 反选（hard_rec 0.146）**双双 none_pass**；事后诊断 `p_fail` 与 CBF 接管成功的 Spearman 相关分别为 -0.408 和 -0.076。两轮预注册内的无分类器描述对照 `U_CBF`（到 K 未成功全切 CBF）在两批分别给出点估计 succ 0.758/hard 0.361/easy 0.929 与 succ 0.773/hard 0.293/easy 0.954。
- 竞品边界核查（定位文档 `docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md`）：DSRL 已占冻结扩散底座潜空间 RL steering；SDN（2026）按图像 kNN 挑扩散噪声种子主打 do-no-harm；**FIRe（投 RA-L 2026 预印本）冻结 VLA + 动作空间力残差 RL，真机三任务 +64.5pp（Peg Insert 23.3→96.7%）**；Tactile-VLA / TORL-VLA 等力触恢复率卷到 85–95%。我们本机 CBF 微调后的策略在 +10mm 训练段成功率约 0.70–0.76（远未 95%+）。

## 3. 原 Claude 版 G1–G4 门
G1: `succ(v2)>=max(succ(base)+0.02, succ(adm15)+0.05)` 且 `easy_ret>=0.92`；G2: `succ(v2|hard)>=0.25`（hard=同批 baseline 失败局）；G3: `Δoe_fti` 与 `Δoe_ms_peak`（相对 baseline 全程 400 步）配对 Bonf97.5% CI 上界<0；G4: 冻结底座哈希不变。开发段 `79500–79599`（已暴露 9 个结果文件，全部历史仿真零新增最近 3 天），sealed `81000–81199`（200 局）从未触碰。另有纯训练种子域 `763200–763999` 等大量从未使用的新种子可用（与 dev 同为 +10mm 同分布、但 0 历史暴露）。

## 4. 请你回答的核心战略问题（请给出明确裁决与理由，不要模棱两可）
1. **门与叙事解绑**：G1–G4 是 Claude 写的执行书口径（特别是 G3 要求全程 400 步 MS_peak CI<0、G1 的 adm15+0.05 点门）。既然导师只要 SOTA/顶刊，继续死磕原 G1–G4（尤其原 G3）是否是错配资源？顶刊审稿人真正会认的**最低统计与方法门槛**是什么（例如：配对 Δsucc 的 95%CI 排除 0、跨偏移/跨底座 seed、与 CBF-from-t=0 / GS / adm15 / 随机搜索 / SDN 类选噪声基线对比、sealed 盲测）？原 G1–G4 在论文里应降级为内部参考还是彻底放弃？
2. **方法新颖性与护城河（最尖锐的一问）**：CBF 本身只是“用力阈值 400N 惩罚微调 DSRL”（在 +10mm 把 succ 从 0.668 提到 0.760、FTI 从 62 降到 28.5，但 easy_ret 0.838），而 CBF 本身也能降 FTI/力率，**GS 零重训导纳式哨兵的 FTI 优势相比 CBF 并没有显著优势（ΔFTI CBF-GS CI 跨0）**。在 FIRe 等强基线存在、CBF 绝对成功率仅 ~0.70–0.81 的现实下：
   - “前 K 步 base + 后段 CBF”这种**双潜策略时序交接**够不够顶刊主方法新颖性？审稿人会不会说“这不就是 early stop/切换到一个微调策略，调 K 谁不会？”
   - 如果不够，怎样把它升级成**真正有方法贡献、有理论/机制深度且我们 2 个月内用 1 张 V100 做得到**的方法？（例如：冻结单一扩散先验下多专家潜策略的接触状态条件切换 / 无需分类器的力-进度相位检测门 + I=0 恒等保证 / 潜策略插值或引导混合 / 恢复专家再训练改进奖励口径使力峰值与 FTI 双降？请评估每条路线的工作量、GPU 天数与成功概率。）
   - 绝对成功率只有 0.76–0.81（不像 FIRe 真机 23→97%），在这个底座上还能不能再训/微调一个更强的恢复专家（例如重新设计 CBF reward：把惩罚对齐到评测 `oe_*` 力峰值与 FTI、或加成功塑形/课程，训练一个 `CBF-v2` 专家）？这样能不能同时抬高上限和过力门？用 5 个 seed 各训多少步、在 V100 上大约要几小时？（可读 `train_dsrl_cbf.py` 核实单 seed 训练耗时与代码接口。）
3. **下一步 72 小时（尤其今晚 23:59–03:00 这 3 小时，以及明后两天）具体干什么**：
   - 用 `79500–79599` dev 还是**全新的零暴露种子段**（如 `763200–763399`）做下一步验证更聪明？sealed `81000–81199` 什么时候、以什么最小门限动用？
   - 建议的最小预注册实验矩阵（臂数、n、偏移、门指标、预计 GPU 时长——注意实测 4 臂 × 100 chunk 不早停 × 200 种子跑了 302 分钟，即 **1.51 分钟/种子·4臂**），以及如何优先利用今晚 03:00 前的 3 小时（能否跑一个 ~2.5 小时的可断点续跑实验？）。
4. **诚实风险**：最可能被审稿人一票否决的 3 个点是什么？我们现在最不该做的 3 件事是什么？

## 5. 可读取核实的关键路径（只读）
- `/data/coding/dsrl/v2_stuck_gated_2026-12-16/progress_timeout_pilot/pt_analysis.json`（本轮完整 JSON）
- `/data/coding/dsrl/v2_stuck_gated_2026-12-16/progress_timeout_pilot/PT_HANDOFF_REPORT.md`
- `/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_system_compare/cbf_compare_analysis.json`（+10mm CBF/GS/base）
- `/data/coding/dsrl/v2_stuck_gated_2026-12-16/handoff_recgate_pilot/recgate_feas_analysis.json`（上轮描述对照 U_CBF）
- `/data/coding/dsrl/docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md`（定位与竞品核查）
- CBF 训练脚本：请用 Glob/Grep 在 `/data/coding/dsrl` 下定位 `train_dsrl_cbf.py` 或 `CBFRewardWrapper` 以核实训练超参、总步数与训练吞吐量。
