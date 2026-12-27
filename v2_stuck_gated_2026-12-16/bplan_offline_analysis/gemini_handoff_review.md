以下基于对 `PREREG_HANDOFF_FEAS.md`、`PREREG_AMENDMENT_01.md`、`handoff_core.py`、`analyze_handoff_feas.py`、`eval_handoff_feas.py`、`CBF_COMPARE_REPORT.md` 及 `docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md` §5.6 的只读核查，逐题给出审稿与战略裁决（严格未读取 `feas_branches.jsonl` 半成品，未修改任何文件）。

---

### 1. 机制合理性与 G4 边界：是“潜空间交接”还是“策略切换”？

从代码实现看，G4 边界**完全站得住**：`eval_handoff_feas.py` 通过 `custom_objects={"diffusion_policy": base_policy}` 加载两套 DSRL 权重，并断言 `models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy`，动作解码器（`state_3000.pt`）严格共享且零改动，差异仅在 28D steering actor 产出的潜变量 `w_k` 分布。

但**审稿人几乎一定会质疑这是“双策略切换（policy switching / gated MoE）而非新潜空间引导算法”**。原因很直接：CBF actor 是从 `t=0` 用全局力惩罚 PPO 微调出的独立策略，并非专门针对卡阻快照训练的残差/测试时潜引导器；把它接在分类器后面，本质是“门控策略路由”。

**诚实且贴合导师立意的表述与补强建议**：
- **不要硬包装成“单策略潜引导新算法”**，应直接定义为**“冻结扩散底座下的门控异构潜策略组合（Triage-Gated Latent Policy Handoff）”**。论证逻辑上把其与支柱 1 严密挂钩：正因为卡阻后单靠点均值回归出现多模态方向坍缩（`μ` 信号能量仅 3.4%），且无导引在线随机 `w` 搜索转化率不足（Stage 1b 止损），**有效的潜空间脱困必须依赖具备接触顺应先验的“分布级潜策略（learned recovery distribution）”，而门控的作用正是隔离该保守潜策略对正常工况的退化**。
- **轻量对照建议**：若后续进 dev，必须保留 **无门控全程 CBF** 与 **`adm15`（动作空间顺应）** 作为同场对照，证明增益来自“门控 + 潜空间分布切换”的协同，而非单纯多跑了一个好策略或靠动作空间滤波。

---

### 2. P15 新证据对 Handoff 前景的影响与理论上限测算

`CBF_COMPARE_REPORT.md` 展示的逻辑方向成立：**未标记 easy（150/157）通过 `I=0` 恒等完全规避了 CBF 全程运行造成的 33/150（22.0%）easy 退化**；即便最坏假设 7 局误报 easy 在交接后全败，easy 保留率下界仍高达 `150/157 = 0.9554 > 0.92`。

但 **hard 侧存在两个严峻隐忧，`hard_rec_e2e >= 0.25` 在 P15 下极为吃紧**：
1. **召回瓶颈导致的数学上限压缩**：P15 中 baseline hard 共 93 局，`τ=0.7` 仅标出 44 局（`hard_recall_flagged = 0.4731`），其余 49 局未标记 hard 被锁死在 0% 恢复。即便交接在标记 hard 上达到 **100%** 成功，`hard_rec_e2e` 理论上限也仅为 `0.4731`。若按 CBF 在同 44 局上的条件成功率 `20/44 = 0.4545` 估算，端到端 `hard_rec_e2e ≈ 0.4731 × 0.4545 = 20/93 = 0.2151`——**已低于 0.25 门槛**；要过 0.25（需救回 ≥24/93），标记 hard 条件转化率需达到 `24/44 = 54.5%` 以上。
2. **分布偏移反例（从 `t=0` 到 `K=20` 快照）**：CBF 报告中的 20/44 是在 **CBF 自身从 `t=0` 轨迹演化到 `K=20`** 的状态分布上取得的；而 Handoff 是在 **baseline 已卡死在 `K=20` 快照**后才让 CBF actor 接管。处于分布外卡阻构型的 CBF actor，其接手转化率大概率 **≤** 其从 `t=0` 的 45.5%。相对而言，+10mm 下 CBF 全局恢复率（60.2%）与门控召回更高，pilot 过线希望明显大于 +15mm。

---

### 3. Pilot 判据、统计严谨性与 Amendment 01 审计

- **(a) 两级门与 Bonf CI 一致性**：核对 `handoff_core.py` 与 `analyze_handoff_feas.py`，`pass_succ_feas`（`hard≥0.25 & easy≥0.92 & succ≥base+0.02`）与 `pass_full_feas`（加 `d_fti`、`d_ms_peak` 的 Bonf M=2 `97.5%` CI `[1.25%, 98.75%]` 上界 `<0`，`B=10000`, `BOOT_SEED=20261223`）与 `PREREG_HANDOFF_FEAS.md` 完全一致。注意统计细节：pilot 的 G1/G2 门卡的是**点估计**（`n=120` 时 `n_hard≈35–42`，`0.25` 对应的 Wilson 区间很宽），且合理省略了 `adm15+0.05` 项，因此过 pilot 仅代表采样入场券，进入 dev 仍存在样本波动回落风险。
- **(b) `d_ms_peak` 结构性卡死与候选排序**：
  - `assemble_counterfactual` 对标记局取 `max(pre_ms, branch_ms)`。**只要基线轨迹的瞬时碰撞峰值发生在 `K=20` 之前（`pre_ms >= base_postK_ms`），就有 `handoff.ms >= pre_ms = base.oe_ms_peak`，导致 `d_ms >= 0` 数学必真**；未标记局 `d_ms = 0`。
  - 对无导纳的 `H_CBF`，在无法降低 `pre_ms` 且 CBF 本身在 P15 下 `d_ms_total` 95% CI 宽跨 0（`[-1.34, +0.94]`）的情况下，冲 `d_ms_peak` Bonf 上界 `<0` **几乎必败**。`H_CBF_ADM` 虽用 `NormalAdmittance(f_th=15)` 抑制 post-K 尖峰，但同样无法抹去门控前已发生的 `pre_ms`。“`full_ok` 内按 `hard_rec_e2e` 优先选唯一候选”本身逻辑合理（优先保 G2），但现实中很可能只有 `H_CBF_ADM` 才具备冲过 G3 的机会。
- **(c) Amendment 01 审计结论**：合规且无数据污染。原 PREREG 本体及 `mtime` 未动，两次报错（`specs` 3/4 元组解包、`run_baseline_capture` 缺 `e` 参数）均发生在 0 正式数据前且留存了 `*.smoke_fail_*` 现场，修改后经过 `HANDOFF_SMOKE_PASS` 整行逐字段复现断言。小提示：`eval_handoff_feas.py` 对未标记但未在 K 前成功的局也跑了 `branch` 并写入 `branch_{v}_raw`（仅用于 `descriptive_unconditional_branch_hard_rec` 诊断），`assemble_counterfactual` 严格以 `flagged` 为准隔离，未污染反事实结果；唯一需注意对外报告时说明 `feas_meta.json` 中的新 sha16 `5bc8e4e8756f66cb` 需对照 `PREREG_AMENDMENT_01.md` 核验。

---

### 4. 若结果为 `only_succ_feas` 或 `none_pass` 的守纪律出路

严格维持“不在 `760500–760619` 调参确证、未全过不碰 dev、Stage 1b 在线随机搜索止损不变”：

- **若为 `only_succ_feas`（成功率过线、G3 败，大概率卡 `d_ms_peak`）**：
  - **我的明确倾向：优先向导师申请修订 G3 口径，而非盲目降导纳阈值硬压峰值。** 理由：`oe_ms_peak` 的全程最大值定义与“post-K 事后门控”存在**因果时间错位**——门控前 `t<20` 的初碰峰值事后不可逆，且脱困本就需有效接触力。若 `d_fti` 与单位时间力率双双显著 `<0`、且 `post-K` 峰值不恶化（或 `ms_peak` 满足非劣效），建议书面报请导师将 post-K 架构的 G3 明确为**“持续卡阻负荷（FTI + 力率）CI<0 + 峰值力不显著恶化（或仅检 post-K 峰值）”**；若导师坚持全程 `ms_peak CI<0` 不可动摇，则只能另立新纯训练段预注册（如 `760620–760739`），测试**提前门控（如 `K=8/10` 在初碰尖峰成型前切入）+ 更紧导纳阈值**，但需警惕提前切入推高 `easy_fpr` 的代价。
- **若为 `none_pass`（G1/G2 不过）**：
  - 先读取 `handoff_feas_analysis.json` 中的 `descriptive_unconditional_branch_hard_rec`（即 `raw_branch_conv_all_hard`）一刀定位根因：
    1. **若无门控全交接转化 `≥0.30` 但门控后 `<0.25`**：说明 CBF actor 能解 K=20 卡阻，瓶颈在 `τ=0.7` 漏报太多 hard。出路是在**纯训练新段**另立预注册，利用既有的 CBF 宽容度（即使误伤 easy 也保留 ~76–84%）测试**基于训练集 `760000–760499` OOF 重标定的更低阈值 `τ` 或 `K=20/40` 双点复检**。
    2. **若无门控全交接转化同样 `<0.25`**：则直接坐实机制结论——**CBF 的优势主要来自 `t<20` 事前避堵，而非 `K=20` 事后解卡**。此时应停止“复用全程 CBF 权重”的修补，要么转报导师以**“范围/机制+评测协议”主线收口**，要么单独预算立项**直接在 `K=20` 卡阻快照分布上微调专门的潜空间脱困 actor**。

---

### 5. 论文叙事兼容（若 Handoff 最终全门通过）

切忌写成“我们用 CBF 做了一个门控补丁”，而应将 CBF 的缺陷与 Handoff 的增益统一为**“全局正则化困境 vs 局部风险门控解耦”**：

- **核心定位话术（可直接改写入摘要/引言）**：
  > *“全局力惩罚微调（CBF）虽能降低稳态接触负荷，却因过早改变名义轨迹而导致高达 16%–24% 的简单工况退化且跨强偏移不稳；本文提出**分流门控潜策略交接（Triage-Gated Latent Handoff）**，在单一冻结扩散底座不变的前提下，将日常高效执行的名义潜策略与仅在卡阻前兆触发的风险感知恢复潜策略在潜空间解耦组合，从而在几乎零退化下兼得高难卡阻恢复与接触力降载。”*
- **主对比基线设置（4 组缺一不可）**：
  1. `Baseline`（冻结底座 + 名义潜 actor）：锚定净成功率（G1）、hard 恢复（G2）与力安全（G3）增益；
  2. `Unconditional CBF`（冻结底座 + 全程 CBF 潜 actor，无门控）：**核心机制消融**，直接证明“无门控 CBF 伤 easy 且跨工况不稳，门控交接才是帕累托突破关键”；
  3. `Baseline + Action-Space Admittance (adm15)`：证明潜空间策略交接优于反应式动作空间阻抗顺应（满足 G1 `≥adm15+0.05`）；
  4. `GateSearch`（门控 + 在线潜随机搜索）与 `Post-Stall Point-Mean RL`（M3/Step4）：作为机制对照，闭环印证“为什么必须从无导引潜搜索升级为门控分布级潜策略交接”。
