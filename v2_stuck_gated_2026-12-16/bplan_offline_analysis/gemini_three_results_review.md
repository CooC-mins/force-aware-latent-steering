### 一、故事线整合：从“潜搜索解卡”转向“双瓶颈机理 + 黑盒安全分流边界”

#### 1. 核心冲突与叙事重塑
你当前的敏锐直觉完全正确：今晚 CBF 三系统对照的结果（CBF 救回 **50/83 = 60.2%** 的 baseline 失败局，而 GS 门控后段搜索仅救 **2/50 = 4%**）**彻底终结了“推理期时序随机搜索能高效解决卡阻”的旧卖点**，但非但没有毁掉论文，反而把故事升级成一条逻辑自洽、审稿人极难反驳的**“机理—权衡—协议”闭环**：

1. **机理闭环（为什么需要“卡阻前”改轨迹 vs“卡阻后”再搜太晚）**：
   - 在未标记 hard 上（`n=33`），CBF 依然救回 **23 局（69.7%）**；在已标记 hard 上（`n=50`），CBF 救回 **27 局（54.0%）**而 GS 仅救 2 局。这说明真正解决硬卡阻的关键在于**改变卡阻形成前的接近轨迹几何**（训练期惩罚迫使策略学出更柔顺的预接触姿态）。
   - 一旦冻结策略在前 $K=20$ chunk 已经走入接触死结，**不仅点均值 $\mu(s)$ 坍缩（信号能量仅 3.4%），在线潜空间探索同样陷入平台期**——这把原来的“随机搜索能解 hard”强化为更深刻的双瓶颈（Dual Bottleneck）结论：**冻结底座下，卡阻前轨迹无法靠推理期局部噪声补救**。
2. **权衡闭环（为什么仍需要 GateSearch 安全哨兵）**：
   - CBF 的 60.2% hard 恢复不是免费的：它同时改坏了 **27/167（16.2%）** 的 baseline easy（`easy_ret = 0.8383`，其中未标记 easy 改坏 26/165），且要求**重训权重、修改奖励函数并承担策略分布漂移**。
   - 当部署约束为**“底座权重冻结 / 不可回归破坏既有成功集”**时，GateSearch 展现了精准的**非侵入式安全哨兵（Safety Sentinel）**价值：未标记局保持 `I=0` 逐位恒等（0 违例），在 `+5/+10/+15mm` 三档偏移下保持 `96.4%–100%` easy 保留与稳定的 FTI/单位力率双降载（`-8.0` 至 `-27.6 N·s`），且只需仿射校准（`R1c`）或重训门控（`R2`）即可耐受真实腕力传感的零偏（0.8N）、噪声（0.5N）与延迟（50ms）。
3. **协议闭环（如何可靠度量）**：
   - 同进程 CUBLAS 锁保证 `I=0` 零干扰归因、FTI 与单位力率并列排除“早成功减时假象”、限时截断（`succ@60`）与全预算（`succ_total`）拆解防止排名翻转。

#### 2. 可直接放入 Abstract / Introduction 的表述（4 句）
> 1. **问题与机理**：We identify a *dual bottleneck* in latent-space recovery for frozen diffusion-based assembly policies: point-mean steering $\mu(s)$ collapses under multimodal contact ambiguity, while post-stall stochastic latent exploration plateaus once physical jamming has developed within the first $K$ chunks (recovering only 4%–9% of flagged failures in closed-loop rollouts).
> 2. **训练期对照定位**：Comparing against training-time force-penalty fine-tuning (CBF), we confirm that reshaping pre-contact trajectories can recover 60.2% of baseline failures, yet incurs a severe 16.2% regression on nominal baseline-easy episodes (`0.838` retention) and requires modifying frozen policy weights.
> 3. **安全哨兵定位**：When policy retraining is prohibited and non-regression on easy episodes is mandatory, we propose *GateSearch*, an inference-time early-triage safety sentinel that leaves unflagged episodes bitwise identical (`I=0`), retains `96.4%–100%` of easy episodes, and significantly reduces cumulative contact force impulse (FTI) and force rate across `+5/+10/+15 mm` jamming offsets.
> 4. **传感鲁棒性与协议**：We further show that this triage-and-mitigation behavior transfers to realistic wrist F/T sensing (residual tare bias, noise, 50 ms delay) via lightweight affine calibration without retraining, and establish a CUBLAS-locked counterfactual evaluation protocol decoupling contact load from episode duration and late-horizon truncation artifacts.

#### 3. 必须改名或降权的旧表述
- **论文标题必须改名**：弃用 *Search, Not Direction*（“Search”已不再是解卡主角，会被 CBF 反杀）。建议改为 ***Before vs. After Stall: Pre-Contact Shaping, Post-Stall Bottlenecks, and Zero-Retrain Force Triage in Diffusion Assembly*** 或 ***Triage, Not Retraining: ...***。
- **降权的表述**：① 弃用“时序随机搜索能独立解决大部分卡阻”；② 降级 `M1c Pass@16` 与 `fresh_from0 29.6%` 为“**多模态解存在但无门控或事后重置的盲搜不可部署**”的机制辅证；③ 严禁把 `GateSearch` 写成提升成功率的方案，严格收束为“**零重训保 easy 的接触力负荷削减模块**”。

---

### 二、统计与审稿漏洞自查（基于三个 JSON 的具体隐患）

1. **`d_succ_total_gs_minus_base` CI 下界 `0.000` 不是非劣证明**
   - `+10mm` CBF 对照中，`d_succ_total_gs_minus_base = +0.008`，Bonf98.333% CI 为 `[0.000, 0.024]`（95% CI `[0.000, 0.020]`），`succ@60` 更是 `[0.000, 0.000]`；Gap2 `+15mm` 中 `gs_succ_rate` 甚至从 `0.695` 微降至 `0.685`。下界压在 `0.0` 是因为未标记局逐位恒等、离散配对变化极少（仅 2 局 `0->1`）。
   - **修正措辞**：不可写“显著不降”或“统计意义上保成功率”，应改写为“不损害总成功率的描述性一致性”，并补充**预先设定的非劣界（如 $\Delta\text{succ} \ge -0.02$）**或直接报告配对 McNemar 四格数 `(n01, n10)`（如 GS `+10mm` 为 `(2, 0)`，CBF 为 `(50, 27)`）。
2. **`easy_ret` 点估计过门 vs. Wilson CI 下界跌破 `0.92`（及条件分母偏置）**
   - Gap2 `+15mm` 的 `easy_ret = 0.964`，但其 Bonf97.5 Wilson CI 为 **`[0.9095, 0.9862]`**，下界低于 `0.92` 门槛；Gap3 的 `Exact-GS` 与 `R1c`（`0.9648`, 137/142）Wilson 下界同样在 `0.91–0.92` 边缘。审稿人会质疑“为何 FTI 用 CI 上界过门、`easy_ret` 却只看点估计”。此外，按 `System-Baseline` 成功集条件切分也会放大 CBF 的“坏 easy”感官（忽略其救回的 50 个 hard）。
   - **修正措辞**：正文必须明确注明“预注册 `easy_ret >= 0.92` 为点估计门槛”并**同时披露 Wilson CI 下界**；在 CBF 对照中并列展示全样本配对转移 `(n01, n10)`，让收益与代价在同一分母 $n=250$ 下透明可见。
3. **`policy_seed` 5 簇异质性与 i.i.d. Bootstrap 单元错配**
   - 现有 `B=10000` bootstrap 按局（episode）独立重采样，忽略了 5 个底层训练 `policy_seed` 的簇内相关性。`+10mm` CBF 的 `per_policy_seed_succ_descriptive` 暴露出极大簇异质性：**`ps=2` 上 Baseline 仅 `0.42` 而 CBF 跃升至 `0.76`（+34pp），但 `ps=4` 上 Baseline `0.78` 而 CBF 反而跌至 `0.72`（-6pp）**！CBF 的 `+9.2pp` 总增益高度依赖 `ps=2` 单簇拉动。审稿人极易以“未做簇级推断”质疑置信区间偏窄。
   - **修正措辞**：立即补做按 5 簇分层的聚类/分层敏感性重算（见下文候选 D）。
4. **瞬时峰值力 `postK_ms` 全跨 0 与力口径混用风险**
   - 三个实验的所有门控臂与 CBF 臂，`d_ms_postK` CI **全部跨 0**（如 Gap2 `+15mm` `[-0.75, +0.64]`，Gap3 `R1c [-0.67, +0.18]`）。论文必须明确界定：**安全模块降的是“卡阻后持续磨蹭的累积力冲量（FTI）与平均力率”，而非首次撞击或解锁瞬间的“瞬时峰值力”**。
   - 同时须在方法表注中显式隔离三种力：① CBF 训练用夹爪 `cfrc_ext > 400N`；② 门控特征在 Gap3 用 `ft_frame` 旋转去皮腕力；③ 所有安全性评定统一用 `oe_sum_pegenv` 真值，且 Gap3 中 `NormalAdmittance` 仍吃 exact 力以作单变量隔离（不把该设计吹成“全链路腕力闭环”）。
5. **跨偏移非配对与历史数据禁用边界**
   - Gap2（`761000+`, `n=200`）、CBF `+10mm`（`761600–761849`, `n=250`）、CBF `+15mm`（`762000–762249`, `n=250`）与 `0mm` Dec-02（`50000–50199`）来自不同 seed 段甚至不同评估脚本。严禁跨段做配对 CI，只做同协议下的系统级描述性对照。

---

### 三、下一步实验优先级建议（经费充足但拒绝铺摊子）

在今晚 `+15mm` CBF 跑完后，推荐按以下 **3 步紧致序列**收尾，不要再发散开新战线：

#### 第 1 步（零 GPU，立即执行）：**候选 D — 5 个 `policy_seed` 簇级 / 分层 Bootstrap 敏感性重算**
- **理由（ROI 最高）**：不用任何新仿真，直接在已冻结的 Gap2、CBF `+10/+15mm`、Gap3 逐局数据上，分别按 5 个 `policy_seed` 做**分层重采样（stratified bootstrap）**与**簇重采样 / 留一簇敏感性（leave-one-seed-out）**，重算核心 `d_fti`、`d_rate` 与 `d_succ` 的区间，并列出 `ps=2` 剔除前后 CBF 优势的变化。这能直接堵死 IROS 审稿人对“5 个权重非独立、单 seed 异常拉高总均值”的统计学攻击。

#### 第 2 步（最高优先 GPU 实验）：**候选 A — Gap 3“导纳控制器也吃腕力误差”全链路闭环对照**
- **理由（消除最致命方法学漏洞）**：目前 Gap3 的审稿硬伤是“门控吃有偏/有噪/延迟的腕力，导纳层 `NormalAdmittance` 却偷吃无噪精确 `EnvForceExtractor`”。查看 `wrist_sensor_model.py` 与 `admittance_wrapper.py` 可见：`WristSensorModel6D` 已经把 `ft_frame` 局部力旋转到世界系，**只需按物理定律明确反作用力符号（`ft_frame` 测夹爪受力，而 `f_ctl_vec` 为 `env->obj` 合力，需验证方向符号、夹爪/坚果重力惯性残余与 `f_th=15N` 在 0.8N 零偏+0.5N 噪声下的误触发率）**，即可构成“仅门控腕力（R1c/R2）vs 全链路门控+导纳腕力”的预注册单变量对照（`n=200`, 新段 `762300–762499`）。这一步跑过，Gap3 的真机迁移可信度才真正闭环。

#### 第 3 步（二选一优先顺序，视今晚 `+15mm` 结果而定）：**候选 B（`0mm` CBF 三系统对照） > 候选 C（刚度/摩擦物理扰动）**
- **为何优先选 B（`0mm` 偏移补一档，新段 `762500+`, `n=250`）**：虽然 12-02 跑过 `0mm`（CBF `0.829` vs Base `0.781`），但当时没有 `System-GS`、没有 `oe_*` 真实力指标，也没有单局配对的 `easy_ret` 分析。补齐 `0mm` 同协议三系统后，你将得到 **`0mm / +10mm / +15mm` 完整三点曲线**，可以直接检验一个核心科学问题：**CBF 在无偏移名义分布（`0mm`）下是否同样损坏 ~16% baseline easy？** 若在 `0mm` 下 CBF 仍伤 easy 而 GS 保持 `I=0` 与降载，则“培训期力惩罚的分布漂移代价 vs 推理期门控的无损安全优势”将成为极漂亮的柱状/折线主图。
- **何时加做 C（`solref`/`solimp`/摩擦物理扰动，新段 `n=200`）**：鉴于已确认本地无 `NutAssemblyRound` 的 DP/DSRL 底模（重训需 ~10 天 GPU，性价比过低），如果预算和 1 月时间充裕，可在做完 A+B 后用 C 补一档**物理接触参数 OOD 泛化**（零重训冻结门控），作为对单任务 `Square` 多维泛化（空间偏移 + 传感非理想 + 接触物理扰动）的最后一块拼图。

#### 明确裁决：是否重评估“冲 dev G1/G2 正向原型并碰封箱 `81000–81199`”？
- **坚决不重开、不碰封箱。** 理由有三：① 算账已明确——GS 后段搜索在 `+5/+10/+15mm` 转化率均仅 4%–9%，Stage 1b 三种 OU 搜索亦已正当触发硬止损，没有理由指望原搜索家族过 25%–32% G2；② 逆转止损规则会破坏全文最核心的“预注册方法学严谨性”人设；③ `81000–81199` 必须严格保留给未来**真正的卡阻前干预新机制**（如学习轻量化门控前轨迹修正或离线蒸馏耦合策略），而当前 B 计划依靠 `761000+` 全新独立段与 CUBLAS 同进程配对，已经完全具备投稿 IROS 2027 所需的干净确证证据。
