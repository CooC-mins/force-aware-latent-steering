# 独立只读方法学审查报告

## 一、Stage 1b 硬止损触发与 B 计划叙事口径

**裁决**：Stage 1b 预注册硬止损已**正当、无漏洞地触发**，永久停止在线潜随机搜索冲 G2 并转 B 计划完全合规；但“点均值与在线潜随机搜索的双重失效（Dual Failure）”措辞**存在夸大风险，必须收窄为“面向部署级全门正收益的机制性不足（Dual Insufficiency for Deployment-Grade Recovery）”**。

**理由与证据**：
1. **程序合规性**：`STAGE1B_AMENDMENT_01.md` 仅在 0 字节落盘前修复 1 行 `KeyError`（`label_hard` 改由 `base_success` 取反），未改任何超参、种子、IPW 权重或判据；唯一主阈值固定 $\tau=0.30$、$M=3$ Bonferroni 校正，`max_pre_z_diff=0.0`，未触碰 dev 与 sealed `81000-81199`。三变体 `marked_hard_conv` 仅 `0.1068–0.1748`（全距 `0.32` 门槛 >14pp），`IPW Δms` CI 全跨 0，`passing_full=[]`，即便放宽 $\tau$ 网格（`0.2–0.6`）最高也仅 `0.181`。止损铁证成立。
2. **“双重失效”的审稿靶点**：在这 133 个 baseline 恒 0% 的 hard 状态下，后段随机/OU 搜索实则拿到 **10.7%–21.8%** 分支成功率（`FDM_A` 全 hard 分支 `27/133=20.3%`，Stage 1 `hold=4` 为 `29/133=21.8%`），`fresh_from0` 全程盲搜在 dev 上达 `8/27=29.6%`，且 `FDM_A/B/C` 显著降低了 `IPW ΔFTI`（`-14.7` 至 `-18.5` N·s）。审稿人会立刻反驳：“20% 恢复且显著降力并非‘失效’，只是没过你自定的 32% 门与峰值力门”。同时须同步修订 `IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` 中“如何用搜索做到正向原型”的支柱 2 口径，避免与 Stage 1b 负结果自相矛盾。

**论文可用精确表述建议**：
- **中文**：*“我们定位了黑盒潜空间脱困的两类结构性瓶颈：点均值策略 $\mu(s)$ 因多模态方向坍缩而失效（信号能量占比仅 3.4%，困难恢复与无学习基线无异）；而在门控介入后执行在线时间相关潜搜索虽可唤醒约 17%–22% 的分支恢复并显著降低累计接触力冲量（FTI），但受限于前期卡阻状态锁定及峰值接触力约束，仍未能同时满足高恢复率（≥32%）、易集保底（≥94%）与峰值力下降的部署级正收益门槛。”*
- **英文 1**：*"Our findings reveal a dual bottleneck in black-box latent recovery: deterministic mean-steering $\mu(s)$ collapses under multi-modal escape directions, whereas post-stall online latent search—despite recovering 17–22% of failed branches and markedly reducing force-time integral (FTI)—hits a physical ceiling imposed by pre-gate wedging and fails to jointly clear deployment-grade recovery, easy-retention, and peak-force gates."*
- **英文 2**：*"Rather than claiming that stochastic latent search fails altogether, we show that neither point-mean regression nor post-stall unguided latent exploration suffices as a drop-in positive-gain solver once contact jamming has already developed during the first $K$ chunks."*

**行动清单**：
1. 立即冻结 Stage 1b 为终局，不启动 dev Stage 2，不跑任何新在线随机搜索变体。
2. 更新定位文档与导师汇报 PPT：将支柱 1–2 从“Search works as a G2 solver”改为“**Why Mean Fails & Why Post-Stall Search Plateaus + Safe Triage & FTI Reduction**”。

---

## 二、GateSearch v1 跨进程非逐位恒等与 `Δoe_fti` 时长混淆审计

**裁决**：chunk 7–15 的首次分歧（早于 $K=20$）**足以排除门控代码因果干扰**，指向跨进程 GPU 浮点非确定性经接触动力学混沌放大；该发现**严重威胁支柱 3“跨进程逐位恒等”现有表述**，但 GateSearch v1 标记局 `-45.45` N·s 的 FTI 下降方向依然稳健；同时，核查代码证实 `oe_fti` **存在与回合时长（`n_chunks`）的结构性耦合混淆**。

**理由与证据**：
1. **排除门控干扰与归因**：核查 `eval_gate_search.py`（L107–168）与 `eval_step3.py`（L104–172）：在 `ci < K-1`（`0..18`）期间，两脚本执行完全一致的 `predict_diffused` 与无滤波 `env.step`，`w_gen` 为局部 CPU Generator 且未触及全局流，`predict_proba` 直到 `ci == 19` 才首次调用；且贵方同进程测试已证 100% 逐位一致。两脚本虽设 `cudnn.deterministic=True`，均未设 `CUBLAS_WORKSPACE_CONFIG` 与 `torch.use_deterministic_algorithms(True)`，cuBLAS/GEMM 归约顺序受跨进程内存/workspace 对齐影响产生 `~1e-6` 初始漂移，经 DDIM 与 MuJoCo 接触切换非线性放大（甚至出现 `ep 79501` 从 89 chunk 跳变到 70 chunk、`|\Delta \text{oe\_fti}|=40.314`）。
2. **对支柱 3 与 `Δoe_fti` 的威胁评估**：
   - **支柱 3 叙事（高威胁）**：`IROS2027_POSITIONING_AND_GAP_PLAN` 所写“GateSearch v1 未标记 81 局与 baseline 0 差异”**不能成立**（仅成败标签 0 差异，77/81 轨迹分歧）。若审稿人复现发现 77/81 轨迹不一致，会直接质疑评测协议的严谨性。必须将“**同进程条件分支逐位恒等**”与“**跨进程未开 `CUBLAS_WORKSPACE_CONFIG` 的标签恒等与零均值漂移（mean `+0.457`, median `0`）**”严格区分。
   - **GateSearch v1 `Δoe_fti` 稳健性（低–中威胁，但有口径隐患）**：19 标记局中 18 局为 hard（仅 1 局在 chunk 57 成功，其余 17 局均跑满 `n_chunks=100`），1 局为 easy 失败（`n_chunks=100` 反而受惩罚）。由于 17/18 配对 hard 局时长完全相等（20s）且未标记漂移均值偏正（`+0.457` 略不利于 GS），`-45.454 [-82.022, -11.625]` 的 FTI 降载主要由导纳+搜索切出高阻死锁贡献，结论稳健。
   - **代码核查确认的 `oe_fti` 时长混淆（重大方法学漏洞）**：`eval_step3.py`（L147, 175）与 `eval_gate_search.py`（L129, 167）均在 `if succeeded: break` 时截断 `oe_fti += oe_step * DT` 积分。这意味着任何**成功更早**（如 `ep 79501` 提前 19 chunks）或**恢复成功**（从 100 chunks 缩短到 57 chunks）的臂都会天然降低总 `oe_fti`，把“缩短回合耗时”混入“降低接触力”。且冻结 `step3_baseline.jsonl` 缺失 `oe_ms_peak`，封箱前若不修，无法通过 G3 双指标审计。

**行动清单**：
1. **最小确证实验（训练段 `760000–760019`，20 局，不写正式文件）**：设 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `torch.use_deterministic_algorithms(True)`（若个别算子报错则记录 `warn_only` 并定位），分别在两独立 Python 进程运行 `eval_step3 --arm baseline` 与 `eval_gate_search`，核查全 100 chunk 的 `max|Δeef_z|` 是否严格为 `0.0`（并与未设该环境变量的跨进程对照）。
2. **立即修正力指标拆解脚本（纯离线重算，零新仿真）**：对现有冻结数据补充报告 **平均每秒/每接触步力（`oe_fti / (n_chunks * ACT * DT)`）** 与 **前 $K=20$ 到截断窗口（如 `chunk 20..59` 或对齐最短公共时长 `min(n_chunks_A, n_chunks_B)`）的截断配对 FTI**，把“早成功减时收益”与“单位时间降载收益”彻底解耦。
3. **修订支柱 3 文本**：不再声称跨进程未加 CUBLAS 锁时 GS v1 逐位恒等；同时将 M1a（`n01=n10=0`）仅限为其原实验条件，不混同跨进程保证。

---

## 三、B 计划下缺口 2 / 缺口 3 的可行性与最小预算路线

**裁决**：`offline_bplan_summary.json` 提供了支撑 B 计划的高价值簇异质性与时间截断证据，但须严守 $N_{\text{cluster}}=5$ 与 dev 极小分母的披露边界；距 12/29–30 仅剩 4–5 天，**Gap 2 应选“路线 B + 零重训跨物理扰动扩展（Square 5 seed × 偏移/刚度）”**，坚决放弃 4 天内硬上 `RoundNut` 训练（路线 A）；**Gap 3 须先修正 `wrench_6d.py` 零残余去皮与坐标系风险，再在干净训练扩展段 `761000–761199` 上跑双臂对比预注册**。

**理由与证据**：
1. **`offline_bplan_summary.json` 价值与边界**：
   - **高价值证据**：(a) 5 个冻结底座 `ps=1..5` 展现极强策略簇异质性——训练 `FDM_A` `flag_hard_conv` 从 `ps=5` 的 `5.0% (1/20)` 跨越到 `ps=4` 的 `29.4% (5/17)`，dev GS 标记局 `ΔFTI` 从 `ps=2` 的 `-93.74` 跨越到 `ps=5` 的 `+8.60`，证明不能用混合 100 局掩盖底座差异；(b) 截断敏感性坐实了支柱 3 指标偏差——dev `adm15` `2/27` hard 成功 100% 发生在 `chunk > 60`（中位 `89`），训练随机搜索 `39%–70%` hard 恢复发生在 `chunk > 60`（`hold=4` 为 `62.1%`，`FDM_B` 为 `70.0%`）。
   - **表述边界**：`offline_bplan_summary.json` 明确为冻结日志的事后描述性审计；dev 单 `ps` 下 `n=20, n_hard=4..8, gs_flagged=2..6`，**dev 分层结果严禁做显著性推论，只作异质性展示**；训练层跨 `ps` 汇报必须以 **5 个独立策略簇（报 range/中位）** 为单位，不可将 133 个状态视作独立底座样本。
2. **Gap 2 路线对比（A vs B vs C）**：
   - 本机 `dppo/log/robomimic-pretrain/`、`dppo/log/robomimic/`、`logs/robomimic-dsrl/` 均只有 `square`，甚至 `cfg/robomimic/` 也没有 `dsrl_round.yaml`。从收集/下载 Round 离线数据、训练 DP 底座到微调 5 个 DSRL seed（Square 历史耗时 ~10 天），在 4–5 天内强走 **路线 A** 必然导致赶工崩溃或牺牲预注册纪律，且 `RoundNut` 圆对称几何在插装中本身更不易周向锁死。
   - **推荐路线 B + 零重训扩展（C 的同构变体）**：12/29–30 汇报用 **5 底座 seed 分层 + 截断口径审计 + 1 项快速零重训泛化**（利用现有 5 个冻结 Square DSRL 权重，新增 `+5mm/+15mm` 与反向 `-10mm` 偏移，或在 robosuite 中微调销轴摩擦/接触刚度）验证**早判分类门与力降载/机制瓶颈**在跨扰动强度下的泛化；将 `NutAssemblyRound` 明确列为 **1 月中旬第二阶段任务**，向导师申请是投入 ~10 天算力从头预训+微调 Round，还是集中验证多物理/几何间隙扰动。
3. **Gap 3 `wrist_ft_realistic` 闭环消融设计**：
   - **代码隐患排查**：`src/steer_comply/wrench_6d.py` 存在两处必须预注册修正的真实性缺口：(a) `reset()` 直接将 `robot.ee_force` 完整扣除为 `_tare_wrench`，导致**零残余零偏**，且运动中手腕所受坚果重力分量旋转与惯性力会污染读数；(b) `get_wrench_world()` 在 `wrist_ft_realistic` 模式下未对 `robot.ee_force` 做末端姿态旋转（若 robosuite `ee_force` 为传感器局部系，直喂需世界系 `f_ctl_vec` 的 `NormalAdmittance` 会产生**坐标系错位**！对仅用标量力模长 `f_mean/f_max` 的 `gate_features.py` 则无方向错位，但仍受重力/惯性/偏置影响）。

**Gap 2/3 行动清单**：
1. **Gap 2 节前（4 天内）**：查重全库后启用 **`761000–761149`**（每偏移档 150 局 = 30/ps）预注册跑 `+5mm` 与 `+15mm` 跨扰动泛化（开 `CUBLAS_WORKSPACE_CONFIG`），验证 `gate_clf` 分流召回/误伤与 FTI 降载趋势，零 RL 重训、1 天可完；12/29–30 汇报时向导师单列 `RoundNut` 1 月预算审批。
2. **Gap 3 闭环消融预注册（建议干净段 `761200–761399`，n=200，40/ps；不使用已被多次探索的 dev `79500–79599`）**：
   - **传感器模型修正**：保留 `f_std=0.5N, t_std=0.03N·m, one_step_delay=True`，新增**每回合独立采样的残余去皮零偏** $b_f \sim \mathcal{N}(0, 0.8^2)\text{ N}$（严禁清零），并在接入 `NormalAdmittance` 前用单测核实 `robot.ee_force` 坐标系与符号（若只测试门控传感退化，导纳保持 exact 或分设 R1a/R1b）。
   - **四臂配对**：`Baseline`（现采 `oe_fti` + `oe_ms_peak` + 时长归一化力率）vs `Exact-GateSearch` vs **Arm R1（冻结旧分类器直喂腕力特征，压力测试）** vs **Arm R2（仅在 `760000–760499` 用腕力特征按同 `L2`/OOF 规则重训分类器，评估闭环）**；所有真实物理安全指标一律由 `EnvForceExtractor` 测真值。
   - **合理的“可接受衰减”预注册门**（主看 R2，对照 R1）：① `easy_ret >= 0.94` 且与 `Exact-GateSearch` 配对差 $\Delta \text{easy} \ge -0.03$；② `hard_recall_flagged >= 0.55`（相对精确传感 `0.667` 衰减 $\le 12\text{pp}$）；③ 相对 `Baseline` 的 `Δoe_fti` 配对 95% CI 上界 $< 0$ 且单位时间力率不恶化、`Δoe_ms_peak` CI 上界 $\le +1.0\text{ N}$。
