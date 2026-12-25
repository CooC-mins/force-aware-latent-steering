# Gemini 独立只读审查简报（B 计划转向 + 跨进程恒等性审计 + 缺口 2/3 设计）

你是独立敌对审稿人/方法学审查员。请只读审查（严禁修改或创建任何实验数据/代码文件；可在回复中直接给出结论与建议，或把完整审查正文作为最终文本输出）。所有路径为绝对路径。请精炼使用工具（优先直接读下列指定文件，不要全库泛搜），总输出控制在 ~1500–2200 中文字内，重证据与可执行建议。

## 背景与铁律
- 项目：DSRL 冻结底座 + 接触卡阻机制/门控/评测协议研究，目标 IROS 2027（2027-03-01 截稿），12/29–30 向导师交阶段报告。
- 铁律：门不事后挪；新实验先预注册后采数据；数据 append-only；sealed `81000–81199` 严禁触碰（未触碰）；dev `79500–79599` 已多次用于探索，须如实披露。
- 规划基准：`/data/coding/dsrl/docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md`。

## 审查问题 1：Stage 1b 硬止损触发与 B 计划叙事口径
- Stage 1b（OU 时间相关潜探索 + 停滞/力过载重采样，3 变体 FDM_A/B/C）正式跑完：
  - 摘要 JSON：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/search_study_fdm/fdm_summary.json`
  - 预注册：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/search_study_fdm/STAGE1B_PREREG.md` 与修订 `STAGE1B_AMENDMENT_01.md`（首启 00:35 因 `r_tr["label_hard"]` KeyError 崩于 0 数据，00:41 修为 `(not r_tr["base_success"])` 后今天 14:08 重跑，15:38 完成，579/579 分支，`max_pre_z_diff=0.0`，未跑 dev）。
  - 主阈值 τ=0.30（固定唯一主检验，标记 112 局=103 hard+9 easy；总 193 训练状态=133 个 baseline 失败 hard + 60 抽样 easy）：
    - FDM_A：marked_hard_conv=0.1748（18/103），easy_ret=0.9167，IPW ΔFTI CI=[-30.269,-9.448]（过），IPW Δms CI=[-0.969,0.498]（不过）→ pass_full=False。
    - FDM_B：mhc=0.1165，easy_ret=0.9333，ΔFTI CI=[-27.931,-4.154]，Δms CI=[-0.852,0.533] → False。
    - FDM_C：mhc=0.1068，easy_ret=0.9667，ΔFTI CI=[-29.595,-8.788]，Δms CI=[-0.786,0.494] → False（仅 easy 和 FTI 两项过）。
  - `passing_full=[]`，`passing_if_ms_not_required=[]`，`stop_loss_triggered=true`。
- **请审查**：预注册硬止损（永久放弃在线潜随机搜索冲 G2，不跑 dev Stage 2，转 B 计划）是否已正当触发、无规则漏洞？B 计划主线称“点均值 μ 与在线潜随机搜索的双重失效（Dual Failure）”是否准确？注意：这 133 个 hard 本身是 baseline 失败子集（baseline 在其上成功率恒 0），随机/OU 搜索在其上拿到 ~11–20% 分支成功率，只是没达到 32% 门控后条件转化线、且 easy/瞬时峰值力门未全过——“双重失效”应如何精确措辞以免被审稿人指为夸大（例如改为“面向全门正收益原型的双重不足”或明确限定在 G2 目标下）？请给 2–3 句可直接写进论文的精确中文/英文表述建议。

## 审查问题 2：新发现——GateSearch v1“未标记局恒等”只是成败标签恒等，跨进程轨迹非逐位恒等（涉及支柱 3 与 ΔFTI 证据）
- 文件：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1/dev_gate_search_v1.jsonl` 与 `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1/step3_baseline.jsonl`（Step3 baseline 于 12-18 采集，GateSearch v1 于 12-24 采集，两次独立 Python 进程，SALT 均为 `v2_dev_eval_v1`）。
- 代码：`gate_search_v1/eval_gate_search.py`（行 104–172）与 `step3_rung1/eval_step3.py`（行 104–172）的 baseline 分支。
- 实测复核结果：
  - 81 个未标记局：**outcome 成败标签差异 = 0**（此前“与 baseline 0 差异”仅检查了 outcome 字符串）；
  - 但 **81 局里只有 4 局完整 chunk 日志（四舍五入到 eef_z 1e-6 / disp 1e-4 / f_mean 1e-4）完全相等**；其余 77 局首次分歧出现在 chunk 索引 7～33（中位数附近约 13–15，**远早于 K=20 的门控决策点**），首次差异极小（如 `eef_z` 差 `1e-6` m、`disp_mm` 差 `1e-4`），随后混沌放大：最大未标记 `|Δoe_fti|` 达 **40.314**（如 ep 79501：baseline n_chunks=89/FTI=131.84，GS 未标记 n_chunks=70/FTI=112.148）；未标记 `mean ΔFTI = +0.457`（sd 5.22，95% bootstrap CI `[-0.522, 1.743]`，median 0）。
  - 标记的 19 局平均 `ΔFTI = -45.454`（普通 95% CI `[-82.022, -11.625]`），总体 100 局配对 `ΔFTI=-8.266 [-16.372, -1.315]`。
  - 我在**训练段**同进程对照实验（只用训练 seed 760000/760005/760001，不落盘正式文件）：`eval_step3` baseline 与 `eval_gate_search` 未标记分支（无论 `force_flag=False` 还是真实分类器 `force_flag=None` 判未标记）chunk 日志 **100% 逐位相等**，且中间穿插强制 search 分叉局后再重放仍逐位相等。两脚本均设 `torch.backends.cudnn.deterministic=True, benchmark=False`，但均未设 `CUBLAS_WORKSPACE_CONFIG` 或 `torch.use_deterministic_algorithms(True)`。
- **请审查并给判断**：
  1. “首次分歧在 K=20 之前的 chunk 7–15、幅度 ~1e-6”是否足以排除门控代码因果干扰、指向跨进程 GPU 浮点非确定性（如 cuBLAS GEMM 归约顺序/workspace 对齐差异）经 DDIM 与接触动力学混沌放大？还需要做什么最小成本确证实验（例如设 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)` 跨两进程各重跑若干训练局比对）？
  2. 这对 GateSearch v1 的 `Δoe_fti` 结论和论文支柱 3“逐位反事实恢复/恒等”叙事分别构成什么程度的威胁？（注意 M1a 的 `n01=n10=0` 是早期另一实验，不要默认它与这里跨进程条件相同。）标记局 `-45.45` 的平均 FTI 下降在修正跨进程噪声后是否依然稳健可信（尤其相对 `n_chunks` 早停/超时机制）？必须指出：配对基线 `oe_fti` 的积分长度是否因回合提前成功而截断——若门控改变了 `n_chunks` 或终止时刻，`oe_fti` 配对差是否混入了“回合时长差异”而非纯每步力降低？请核查代码确认积分终止规则并评估这个混淆！

## 审查问题 3：B 计划下缺口 2 / 缺口 3 的可行性与最小预算路线（12/29–30 汇报在即）
- 离线已有冻结数据的 5 policy_seed 分层结果已算好：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/bplan_offline_analysis/offline_bplan_summary.json`（含 dev GateSearch 分层、rung2 μ 分层、训练 FDM/w0 分层、以及“限时主动解卡 vs 迟发成功”截断敏感性——例如 dev adm15 的 2 次 hard 成功 `first_succ_chunk` 中位 89，截断到 chunk≤60 时 hard 恢复从 2/27=7.4% 掉到 0/27；训练随机 hold=4 硬恢复中 >60 chunk 后成功者占 62.1%）。请评价这组离线分析对 B 计划的价值与表述边界（注意 n=5 个底座 seed 簇，单簇标记 hard 分母仅 10–32）。
- **新发现的第 2 任务资产缺口**：本机 `dppo/log/robomimic-pretrain/` 只有 `square` 预训练 DP ckpt，`dppo/log/robomimic/` 只有 `square` 离线数据与 normalization，`logs/robomimic-dsrl/` 也只有 Square 的 DSRL ckpt。**本机没有 `NutAssemblyRound` 的预训练底座、离线数据或 DSRL 微调权重**（尽管 robosuite 环境 `NutAssembly` 可 import，`geom_kind` 支持 `RoundNut`）。要在 Round 上跑 DSRL 门控泛化，需先下载 Round 离线数据+预训练底座或从头预训练 DP，再做 DSRL RL 微调（Square 的 5 seed DSRL 微调历史上跑了约 10 天）。
- **缺口 3 传感器现实性**：`/data/coding/dsrl/src/steer_comply/wrench_6d.py` 的 `wrist_ft_realistic` 用 `robot.ee_force/ee_torque` 去皮（reset 时把当前读数全部扣为 tare）+ 独立高斯噪声（f_std=0.5N）+ 可选 1 step 延迟；而 GateSearch 冻结分类器特征 `f_mean/f_max`（见 `gate_search_v1/gate_features.py` 和 `collect_gate_data.py`）来自精确接触力 `oe_sum_pegenv`。腕力传感器测的是腕部合力/力矩（含坚果自重/运动惯性/夹爪传递力与力臂效应），与 peg-env 接触力分布不同。
- **请给出**：
  1. 距 12/29–30 导师汇报只剩 4–5 天，Gap 2 第 2 任务应选哪条现实路线（A：紧急下载 D-PPO 官方 Round 预训练底座与离线数据并微调 DSRL，估计最少要多久/风险；B：Gap 2 暂用 Square 的 5 底座 seed × 偏移 `+5/+15mm` × 接触刚度分层 + 机制/门控泛化 + 截断口径分析顶上，把第 2 任务顺延到 1 月并明确条件；C：其他同构且无需重新训练 DSRL 的方案）？
  2. Gap 3 在放弃“冲 G2 恢复率”、主打“GateSearch 安全分流/FTI 降载”后，如何设计干净的闭环消融预注册（冻结旧分类器直接喂腕力特征 vs 仅在训练段用腕力特征重训分类器；真值 `oe_fti/oe_ms_peak` 仍用仿真精确接触力；去皮残余零偏怎么建模才不被人为清零；建议用哪段 seed、设什么合理的“性能衰减可接受”门）？

请直接输出结构化审查报告（三大问题分节，每节先给一句裁决，再给理由与行动清单）。
