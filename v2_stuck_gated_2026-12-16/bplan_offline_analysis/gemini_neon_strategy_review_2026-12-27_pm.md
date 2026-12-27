RECOMMENDED_MAIN_LINE: 路线 C（卡阻态条件化潜恢复专家 RCL-DSRL + 物理停滞门 I=0 路由 + 5h 纯盆地对照诊断 + 1-seed 快筛与单策略 OE-DSRL_t0 公平头对头）——拒绝在现有“伪力正则权重”上硬推路线 A 当顶刊主卖点，更拒绝直接重训 t=0 新专家再路由的路线 B（该路线陷入致命 Catch-22）。

---

## 0. 简报事实核查与偏差纠正（基于源码、日志与冻结 JSON 直接取证）

核对 `GEMINI_STRATEGY_BRIEF_2026-12-27_PM.md`、`train_dsrl_cbf.py`、`cbf_reward_wrapper.py`、`resume_dsrl_cbf.py`、`dsrl.py`、`env_utils.py`、`buffers.py`、`off_policy_algorithm.py`、`logs/cbf_seed2..5_*.log` 与冻结报告后，指出 **4 处事实偏差/关键补充**：

1. **偏差 1（§3 `[CBF]` 日志表述不够精确）**：简报写“`penalty_mean = 0.000000`（最多窗口 `total_violations` 为 0 或 1），对梯度贡献实质为 0”。**实查 `logs/cbf_seed2..5_*.log` 并非全 0**：
   - `violation_rate` 确为极稀有（`0.000000–0.000150`，单 worker 8 万步累计仅 `0–5` 次）。
   - **但一旦触发，平方项制造了极端奖励尖峰**：
     - `cbf_seed3_20261126_2353.log` L15215：`force_max=971.963N`, `penalty_mean=-0.016357` → 单步惩罚 `-0.001*(971.963-400)^2 = -327.14`；
     - `cbf_seed4_20261128_1801.log` L11364：`force_max=676.904N`, `violation_rate=0.000150`, `penalty_mean=-0.004346` → 窗口 3 次违例合计惩罚 `-86.92`；
     - `cbf_seed2_20261122_2312.log` L3647：`force_max=627.648N`, `penalty_mean=-0.002591` → 单步惩罚 `-51.82`；
     - 而 `cbf_seed5` 全程 4 个 worker 32 万步仅 **1 次违例**（`force_max=479.018N`，单步 `-6.24`）。
   - 因 DSRL 正常整局（400 步，`reward_offset=1`）回报仅在 `[-400, 0]`，在 `UTD=20` 下 replay buffer 里塞进一条 `-327` 离群样本**并非“零梯度”**，而是**不可控的极端 TD-outlier 冲击**。但这反而**更彻底坐实了战略判决**：`models_cbf` 不是“受控接触力正则专家”，而是**独立 RL 盆地 + 偶发非受控夹爪力尖峰污染的产物**。
2. **偏差 2（`resume_dsrl_cbf.py` 的 bug 严重性定位）**：`resume_dsrl_cbf.py`（及 `utils.py:collect_rollouts`）跳过 `OffPolicyAlgorithm._store_transition` 直接调 `replay_buffer.add()`，确会把 `SubprocVecEnv` 自动 reset 后的**新局初始 obs** 错当 `done=True` 步的 `next_obs` 存入 buffer。但查 `env_utils.py:183-189` 与 `buffers.py:348`：`ActionChunkWrapper` 永远返回 `truncated=False`（不写 `TimeLimit.truncated`），`self.timeouts` 全 0，故 `dsrl.py:284` 中 `(1 - replay_data.dones)` 把该步 `next_q_values` 乘零，**当前代码下不会破坏 TD target**（但一旦启用 timeout truncation 立即静默中毒）。**真正致命的暖启动陷阱**是：新奖励改变 Q 值尺度时，若直接加载旧 `critic / critic_target / critic_noise` 并以 `UTD=20` 更新，旧 Q 误差会立刻把 actor 冲崩。
3. **补充 3（简报低估了一个顶刊级重磅实证：对称盆地互补与 85–89% 联合天花板）**：
   - 从 `pg_analysis.json`、`cbff_system_compare/CBF_COMPARE_REPORT.md`、`cbff_p15_system_compare/CBF_COMPARE_REPORT.md` 直接算 Oracle Union `max(base, CBF_t0)`：
     - **PG（+10mm, n=200）**：`base=75.5%`、`CBF_t0=72.5%`，但 **Union = 178/200 = 89.0%（+13.5pp）**；不仅 `CBF_t0` 救了 `base` 失败局的 **55.1%（27/49）**，反过来 `base` 也救了 `CBF_t0` 失败局的 **60.0%（33/55）**！
     - **CB10（+10mm, n=250）**：`base=66.8%`、`CBF=76.0%`，**Union = 217/250 = 86.8%（+20.0pp）**；
     - **CB15（+15mm, n=250）**：`base=62.8%`、`CBF=70.0%`，**Union = 212/250 = 84.8%（+22.0pp）**。
   - **这是高度对称的双向策略盆地互补**，根本不是“标称 vs 力正则专家”的单向特化！
4. **细小笔误提示**：`cbff_p15_system_compare/CBF_COMPARE_REPORT.md` L7 报告头把 `offset_dx` 误印为 `+0.01`（实测为 `+0.015`），写论文制表时勿照抄；此外本地 `dppo/log/robomimic-pretrain/` 下**确实只有 `square` 一个底座**，无其他任务预训练权重。

---

## 1. 重大事实冲击：叙事生死判决、重构故事线、勘误边界与 PG/SG 定位

### 1.1 原“力正则 CBF 专家 vs 标称专家”叙事是否致命？
**100% 致命，顶刊（RSS/CoRL/T-RO/IJRR）必拒且有学术诚信风险。**
任何一个认真读附录或开源代码的审稿人，只要看到 `CBFRewardWrapper(f_max=400N)` 测的是夹爪三刚体 `cfrc_ext`、触发率 `<=0.00015`（seed5 全程仅触发 1 次），就会直接以 **False Causal Attribution（虚假归因）** 给出 Strong Reject——哪怕你所有评测数字都绝对真实。

### 1.2 更真实且更有顶刊冲击力的新故事线
不要把这件事当成“遮丑”，它反而是你们手上**最有科学洞见的发现**：

> **核心科学故事：Frozen-Prior Latent Basin Fragmentation & The Handoff Paradox（冻结扩散先验下的潜策略盆地分裂与中途接管悖论）**
> 1. **现象发现（实证已坐实）**：在同一冻结扩散先验 `base_policy` 上独立微调的 DSRL 潜策略（`base` 与 `Indep-DSRL`，含偶发尖峰扰动）虽单策略成功率仅 72–76%，却形成了高度互补的轨迹盆地（双向失败互救率 55–60%，Union 高达 **85–89%**）。
> 2. **悖论揭示（PG §5.1 是全项目最值钱的诊断结果）**：既然两专家共享同一冻结扩散先验且 Union 高达 89%，直觉上“卡阻后切给另一个专家”就能白拿 +10~15pp。**错！** 实证表明，哪怕早在 `ci=8..25` 切换，`hard_rec` 也从 `t=0` 的 **55.1%** 断崖跌至 **14.3–22.4%**（损失 >55% 恢复力）！原因是 `t=0` 训练的潜策略靠前段抓持/接近位姿避开卡阻，一旦被前者拖入卡阻态，中途切入即进入 **状态分布外（OOD）死锁**。
> 3. **正向方法突破（要补做的核心 SOTA）**：既然“点均值坍缩（M3）+ 随机潜搜索停滞（Stage 1b）+ 两个 `t=0` 盆地中途切换 OOD 坍塌（PG）”三条路都已被你们严格证伪，唯一能打通 **85–90%+ 成功率 + 严格 `I=0` 标称零退化 + 真 `oe` 降载** 的正向机制，就是 **Stall-Conditioned Latent Recovery Actor（RCL-DSRL）**：共享同一冻结扩散底座，直接从物理停滞门触发的**真实卡阻态分布**起训，配合**与 `oe_sum_pegenv` 物理对齐的连续力正则奖励**，只在物理门触发时接管。

### 1.3 旧实验结论：哪些成立，哪些必须进勘误表（新增 `Q9`）？
- **100% 成立（可放心进正文/图表）**：
  - 全部评测真值数据：`native_success`、`oe_fti`、`oe_ms_peak`、配对 CI、双向互补矩阵、Oracle Union 85–89%、未切换 `I=0` 逐位零违例；
  - M1a/M1c/M2/M3/Stage 1b 冻结负结果（证明点均值坍缩、随机 `w` 盲搜天花板、分类器 `p_fail` 不能预测可解性）；
  - GateSearch 在 Exp①（+5/+15mm）和 Gap3（非理想腕力传感）下的 FTI/力率降载结论；
  - MuJoCo `contact.frame` 测量缺陷审计与修复。
- **必须隔离勘误（须在 `ledger/QUARANTINE_ERRATA.md` 新增 `Q9`）**：
  - 严禁再将 `fixed_force_penalty_seed1..5` 称为“力正则专家”“接触力约束微调策略”或“CBF 安全专家”。所有旧报告（`CBF_COMPARE_REPORT`、`PREREG_PG`、`PREREG_SG`、`IROS2027 §5.5`）中关于“力正则训练导致高恢复/低 easy”的**因果归因句全部挂勘误标签**；论文中统一改名为 **`Indep-DSRL (B)`**（并在附录如实披露其训练期含 `cfrc_ext>400N` 包装器、触发率 `<=1.5e-4` 及偶发尖峰）。

### 1.4 对刚收官的 PG 和在跑的 SG 的论文定位
- **PG（已收官）**：**定位为“机制诊断主表 / Figure 2（The Handoff Paradox）”**，绝不当主方法结果。它以严苛同批 4 臂数据证明了“为什么简单给两个 `t=0` 专家加物理门无法兑现 89% 联合天花板”。
- **SG（正在跑，18:10 结题）**：**无论 PASS 还是 FAIL，都绝不是顶刊 SOTA 终局**。
  - **SG 诚实胜率预估（基于 `gate_design_offline_check.json` 数学测算）**：PG 基线轨迹上 `PhaseStallGate` 触发 `37/49` hard（中位 `ci=33`）与 `14/151` easy（成功前）。按 PG §5.1 晚切转化率 `18%–28%` 计，预计救回 `7–10` hard、损失 `2–4` easy，净增益 **`Δsucc ≈ +2.0pp 至 +3.5pp`（+4 至 +7 局）**。因 SG 为 `M=1` 普通 95% CI（`SE ≈ 1.7pp`，需净 `+7` 局即 `+3.5pp` 过门），**SG 通过 Step1+Step2 的诚实概率约 45%–55%**。
  - **更残酷的预警**：SG 中描述对照 `Timer20`（PT 中已打出 `+5.0pp`, `0.805`）**大概率在 `+10mm` 成功率上压过或打平 `PhaseStallGate`**！一旦 `PhaseStallGate = 0.785` 而 `Timer20 = 0.805`，你无法拿 SG 当顶刊主方法，它只能作为 **“Zero-Retraining Lower-Bound Baseline（免重训双盆地物理门下界）”**。

---

## 2. 公平性红线与核心灵魂拷问：门控路由到底能不能赢过从头跑的强专家？

**先给明确表态，绝不含糊：**
> **如果你重训的是一个“从 `t=0` 起训的新专家 `CBF_v2`”（标准路线 B），门控路由 `Gate(Base -> CBF_v2)` 赢过 `max(Base, CBF_v2_t0)` 的诚实胜率 `< 15–20%`！标准路线 B 是死胡同，不要做！**

**定量证明（为什么标准路线 B 陷入必死 Catch-22）**：
1. 我们在 PG §5.1 已经实测出铁律：**从 `t=0` 训练的策略在中途（哪怕 `ci=8..25`）接管，恢复率直接腰斩（55.1% → 22.2%；`ci=20..35` 更跌至 16.7%）**。
2. 在公平 4 臂评审（`baseline`、`CBF_v2_t0`、`Gate`、`Timer20`）下，路线 B 只有三种结局：
   - **结局 1（概率 ~40%）**：`oe` 力惩罚让 `CBF_v2` 变胆小，单策略和恢复力双弱 → 路由仅涨 `+1–3pp`，非 SOTA。
   - **结局 2（概率 ~40%）**：`CBF_v2` 训得极强（如 `CBF_v2_t0 = 0.86–0.90`, `easy_ret >= 0.94`, FTI 更低）→ 中途切入因 OOD 只能拿到 `0.80–0.83`，**被 `CBF_v2_t0` 吊打 5–8pp**！审稿人一句“直接全程跑 `CBF_v2_t0` 不就完了，要你的门干嘛？”直接毙掉。
   - **结局 3（概率 <20% 的刀锋区间）**：`CBF_v2_t0` 必须刚好“既在 easy 上拉胯（<0.85），又在 OOD 晚切时神奇高恢复（>45%）”——这在数学上与 `t=0` 训练目标自相矛盾。

**那什么时候该保路由，什么时候必须砍掉路由转向单策略 SOTA？**
- **唯一能让路由在公平对比下正面打赢 `Single_Expert_t0` 的方法，就是路线 C（非对称专职恢复专家 `RCL-DSRL`）**：
  - `RCL-DSRL` **从 `PhaseStallGate` 触发的真实卡阻快照起训**（完全消除 PG §5.1 的 OOD 坍塌），目标直指 **45–60% 后段硬核恢复** + **真 `oe` 降载**；同时前段保 `Base` 严格 `I=0`。
  - **公平性红线（必须同批上场）**：不能只比旧 `Base`，必须加一条**同扰动/同 `oe` 奖励从 `t=0` 起训的单策略对照 `Single_OE_t0`**，在 **`0mm`（标称保真）+ `+10/+15mm`（强卡阻）** 双工况头对头！
  - **清晰的分叉判决（不赌信仰，用 1-seed 快筛见真章）**：
    - 若 `Gate(Base -> RCL-DSRL)` 在 `0mm` 严格保住标称（`Δsucc >= -0.01`, `I=0 >= 85%`），且在 `+10mm` 达到 `0.85+`（打赢或打平 `Single_OE_t0` 同时 `Single_OE_t0` 在 `0mm` 退化或力/速度更差）→ **路由框架大获全胜，顶刊 SOTA 稳了！**
    - **反过来，如果 `Single_OE_t0` 在 `0mm` 零退化、在 `+10/+15mm` 自己就干到 `0.90+` 且 FTI 全面碾压路由** → **立刻、果断放弃路由框架！** 诚实承认“在有真 `oe` 力奖励对齐后，单策略潜微调已消除冲突”，直接转向 **路线 D（单策略 `OE-Force-DSRL` + 跨任务 SOTA）**，绝不为了保“路由”两个字去发弱结果！

---

## 3. 全路线硬排名（顶刊 SOTA 说服力 / 单卡 V100 GPU 小时）

| 排名 | 路线 | 核心卖点与顶刊适配度 | 预估 GPU 小时（单卡 V100） | 顶刊正向胜率 | 关键风险 |
|---|---|---|---|---|---|
| **#1（唯一主推）** | **路线 C：`RCL-DSRL` 卡阻态潜恢复专家 + 物理停滞门 `I=0` 路由**（先 5h 纯盆地对照，再 1-seed 快筛对比 `Single_OE_t0`） | 直接解决 PG 揭示的“中途接管 OOD 悖论”，把 `+10mm` 推向 **0.85–0.90+** + 显著 `ΔFTI<0` + `0mm` 严格 `I=0`；故事完整闭环（**RSS/CoRL/T-RO 级别**） | 诊断 5h + 1-seed 快筛（含公平单策略对照）**~22–28h**；过门后扩 5-seed + 跨偏移 + 盲测 **~80–95h** | **55%–65%**（含快筛后转路线 D 的组合胜率 **>75%**） | 若 `RCL-DSRL` 无法克服已卡阻几何锁死，1-seed 快筛在 25h 内硬止损 |
| **#2（条件强备胎）** | **路线 D：砍掉路由，做单策略 Contact-Force-Aware DSRL + 第 2 任务（DPPO 官方预训练 `Can`/`Transport`）** | 若快筛发现 `Single_OE_t0` 全面吊打路由，或单任务不够投顶刊；靠 **多任务（Square + 1–2 个 robomimic 接触任务）+ 真力对齐 + 强绝对成功率** 冲 **CoRL/RA-L/T-RO** | 单策略 5-seed 训练 ~100–130h（若用暖启动 ~50h）；加第 2 任务（若能下载官方 DPPO 底座）~60–80h | **50%–60%**（若仅靠给 DSRL 加 reward penalty，创新度偏薄，需补机制如力条件化 critic/自适应力权重） | 创新度易被批“只是给 DSRL 加力奖励”，必须叠加结构/算法创新（如 Lagrangian 力约束 / 接触相位价值分解） |
| **#3（快速兜底线）** | **路线 A+：纯盆地多样性路由（`base_i → base_j` 替代脏 CBF 权重）+ `PhaseStallGate` 跨偏移 + Gap2/3 + 盲测** | 0 训练成本，把故事彻底改写为 **“免重训多盆地物理门路由 + 严格 I=0 诊断系统”**；适合 **IROS / RA-L**，冲 RSS/CoRL 明显偏弱 | **~25–35h**（纯评估，0 重训） | 冲 RA-L/IROS **~60%**；冲 RSS/CoRL/T-RO **<15%** | 绝对增益天花板仅 `+3–5pp`（0.79–0.81），易被 `Timer20` 反杀，且单任务 |
| **#4（明确淘汰）** | **路线 B：从 `t=0` 重训 `oe` 力正则专家 `CBF_v2` 再套物理门路由** | 逻辑自洽但违背 PG §5.1 实证律，陷入 `CBF_v2_t0` 吊打路由或全员平庸的 Catch-22 | **~150–180h**（极差性价比） | **<15–20%** | 最高算力浪费风险，**明确否决** |

---

## 4. 精确决策树、实验排序表与硬止损预算上限

### 4.1 实验执行排序表（按时间与 GPU 小时严格排期）

| 顺序 | 实验 / 任务 | GPU 小时 | 前置条件 / 分支 | 预期科学收益与硬通过门（Go/No-Go） |
|---|---|---|---|---|
| **0（当前在跑）** | **SG 4 臂预注册**（`763400–763599`, n=200, `+10mm`） | 5h（18:10 结题） | 已冻结，不干涉 | 测出免重训 `PhaseStallGate` 真实上限，并拿到同批 `Timer20` 参照 |
| **1（18:10 后首跑）** | **D0：纯盆地对照 + `0mm` 体检**（新段 `763600–763799` n=200，`+10mm` 跑 `base_i / base_j(t0) / PhaseStallGate(base_i→base_j) / Timer20(base_i→base_j)`；另 `763800–763999` n=200 在 `0mm` 跑 `base / CBF_t0 / PhaseStallGate / Timer20`） | **9–10h**（可先只跑 `+10mm` 纯盆地 **5h**） | SG 收官且 `ledger` 归档完成 | **一箭双雕**：① 彻底查清 55% 互补是来自纯独立 RL 盆地还是 `400N` 尖峰；② 在 `0mm` 直接击毙 `Timer20`（验证 `PhaseStallGate` 标称 `I=0` 优势） |
| **2（核心破局战）** | **C1：1-seed `RCL-DSRL` 快筛 + `Single_OE_t0` 公平对照**（选 `ps=4` 或 `ps=1`——强烈推荐 **`ps=4`** 因 PG 中 `ps=4` 旧 CBF 狂跌 `-17.5pp`，最能检验真本事！收集 `PhaseStallGate` 卡阻快照池 → 用真 `oe` 软阈值/对数惩罚训练 `RCL-DSRL` 60k–100k SB3 步，同预算训 `Single_OE_t0`；在全新段 `0mm` n=100 + `+10mm` n=200 评测） | **~22–28h**（快照收集 2h + `RCL-DSRL` 短局训 ~10h + `Single_OE_t0` ~12h + 评测 4h） | 预审通过 `PASS_TO_FREEZE` + CPU 确认 `oe` 惩罚量纲健康 | **硬过门（全过才扩 5-seed）**：① `+10mm` `Gate(Base→RCL)` 相比 `Base` **`Δsucc >= +6pp`（95% CI lo > 0）** 且 **`hard_rec >= 0.40`**；② `ΔFTI` 95% CI hi < 0 且 `ΔMS_peak` hi < +0.5N；③ 在 `(0mm 保真, +10mm 成功率, FTI)` 三维上严格不被 `Single_OE_t0` 支配 |
| **3A（C1 过门）** | **C2：5-seed 正式 `RCL-DSRL` + 跨偏移矩阵**（`0 / +5 / +10 / +15mm` 及 `-10mm` 反向验证，每工况 n=200，全新零重叠段） | **~65–80h**（4 剩余 seed 训练 ~40h + 跨偏移 5 工况评测 ~25–30h） | C1 全部硬过门 | 产出 RSS/CoRL/T-RO 主表：`+10mm` 冲 **0.85–0.90**、`0mm` 严格 `I=0` 非劣、跨正负偏移一致支配 |
| **3B（C1 路由败给 `Single_OE_t0`）** | **D1：转向单策略 SOTA + 第 2 任务（DPPO 预训练 `Can`/`Transport`）** | **~60–90h** | C1 中 `Single_OE_t0` 在 `0mm` 零退化且 `+10mm >= 0.88` 碾压路由 | 放弃路由包袱，转向力约束单策略多任务 SOTA（如 Lagrangian Force-Constrained DSRL） |
| **4（终局盲测）** | **Sealed `81000–81199` 一次性启封**（n=200, `+10mm`） | **~5h** | 最终方法 100% 冻结 + 独立段全过门 + 用户当场单独批准 | 论文唯一最终盲测裁决表 |

### 4.2 SG 结果分支与硬止损规则（绝不拖泥带水）
- **若 SG PASS（`PhaseStallGate` 过 Step1+Step2）**：
  - **绝不要立刻开香槟去跑路线 A 扩验！** 先看 `Timer20`：若 `PhaseStallGate` 赢了 `Base` 但输/平 `Timer20` 或绝对成功率仍在 `0.78–0.81`，**仍按表推进 D0（5h）→ C1（25h）**，把 SG 锁定为论文中的“免重训下界基线”。只有当你明确把投稿目标降格为 **IROS/RA-L** 时，才跳过 C1 直接走路线 A+ 扩偏移。
- **若 SG FAIL（`Δsucc` 95% CI 跨 0）**：
  - 彻底宣告“免重训 `t=0` 双盆地物理门”在 `+10mm` 增益不足以支撑独立方法；**跳过不必要的 A 线扩验**，仅跑 5h D0（确认盆地本质）后立刻全力进 **C1（`RCL-DSRL` 快筛）**。
- **硬止损上限（Hard Stop-Loss）**：
  1. **路线 C 止损线**：**30 GPU 小时**（D0 5h + C1 25h）。若 C1 结束后 `RCL-DSRL` 的 `hard_rec < 0.35` 或净增益 `< +5pp`（且 `Single_OE_t0` 也不达 `0.86+`），**立即永久止损重训**，不许把烂 1-seed 扩到 5-seed！立刻退回零训练成本的 **路线 A+（纯盆地路由 + Gap2/3 + 完整负结果诊断论文）** 投 RA-L/IROS。
  2. **绝不触碰路线 B**：0 GPU 小时预算给“从 `t=0` 重训 `CBF_v2` 再路由”。
  3. **第 2 任务止损线**：仅当官方 DPPO 预训练底座（如 `can` / `transport`）可直接下载免预训练时才立项；若需从零预训练 DP 底座（>10 天 GPU），**坚决不碰**，改用 `Square` 多方向/多模态扰动（`±x, ±y, yaw`, 摩擦/刚度扰动 + Gap3 真实腕力闭环）替代。

---

## 5. `RCL-DSRL` 奖励与训练设计细节（回答简报 §6.2，避免再训出 `penalty≈0` 或训崩）

1. **力度量与 wrapper 位置**：
   - 必须直接用 `EnvForceExtractor(sim).read()["oe_sum_pegenv"]`（或物理可测代理 `wrist_ft` 与 `oe` 对照），严禁再用 `cfrc_ext`。
   - Wrapper 必须放在 **`ActionChunkWrapper` 内部**（包裹单步 `ObservationWrapperRobomimic`），保证 4 个 env step 逐步计算力惩罚再累加到 chunk reward，且 `step()` 仅对已存在的 `EnvForceExtractor` 实例调用 `read()`（无需重复建对象，CPU 开销极低）。
2. **从 `oe` 零膨胀重尾分布出发的惩罚函数（防零惩罚 + 防尖峰爆炸）**：
   - 已知 `oe_sum_pegenv` 中位 `0.155N`、p95 `~18N`、p99 `~40.8N`、hard p99 `~67.1N`；DSRL 原始每 env step 奖励为 `-1`（未成功）/`0`（成功），每 chunk 为 `-4..0`。
   - **禁用平方惩罚**（重尾 100N+ 必爆出 `-300` TD-outlier！）。推荐 **有界平滑对数超额惩罚（Soft-Threshold Log Penalty）**：
     $$p_{\text{step}}(F) = -\lambda \cdot \log\!\left(1 + \frac{\max(0, F - F_0)}{s}\right), \quad F_0 = 10.0\,\text{N},\; s = 10.0\,\text{N},\; \lambda \in [0.05, 0.15]$$
   - 数量级验算：自由空间/正常轻接触（`F < 10N`）惩罚严格为 `0`（不伤 easy！）；持续卡阻 `F = 30N` 时每步罚 `-0.11`（每 chunk `-0.44`，约占原始 `-4` 步惩罚的 **11%**）；极端 `F = 100N` 时单步罚 `-0.23`（绝不爆炸！）。
   - **10 分钟开训前标定门**：先纯 CPU 回放 PG/CB10 冻结轨迹，验证：① `easy` 局总力惩罚占总任务回报 `< 5%`；② `hard` 局非零惩罚步占比 `25%–55%`、总力惩罚占任务回报 `15%–35%`；③ 单步最大惩罚 `|p_max| <= 0.5`（彻底杜绝 `-327` 尖峰）。
3. **暖启动与 `resume_dsrl_cbf.py` 正确修法**：
   - `RCL-DSRL` 从卡阻快照起训时，**不要沿用 `resume_dsrl_cbf.py` 直接加载旧 critic**！正确做法：
     - **Actor 暖启动**（从 `baseline` actor 权重初始化，保持初始输出在扩散先验有效支撑集内），**Critic & Target Critic & Noise Critic 重置或用 15k 步纯 warmup + 低 LR（`actor_lr=1e-4`、前 5k 步冻结 actor 只训 critic！）完成 Q 值尺度对齐后再解冻 actor**；
     - Warmup 写入 buffer 必须走 `model._store_transition(...)`（正确替换 `infos[i]["terminal_observation"]`），或显式修正 `next_obs[i] = info[i]["terminal_observation"]`；
     - `ActionChunkWrapper` 保持一致（`max_episode_steps` 在卡阻恢复训练期缩短为剩余步数如 `240–320` 步），并在重置时按 `80% 卡阻快照 + 20% 轻接触邻域状态` 混合采样，防止过拟合单一静态构型。

---

## 6. 跨偏移主门、样本量功效、Sealed 盲测协议与当前 CPU 并行清单

### 6.1 跨偏移（`0 / +5 / +10 / +15mm` + `-10mm`）主门与非劣门设计
- **`0mm`（标称零退化门，审稿人必查）**：主门为 **非劣性检验** `Δsucc(Method − Base)` 95% CI **`lo > -0.02`** + **`easy_ret >= 0.97`** + **`I=0` 严格未切换比例 `>= 0.85`**。同期展示 `Timer20` 与 `Single_OE_t0` 在 `0mm` 的退化或高切换代价。
- **`+10mm` / `+15mm`（主战优势门，M=1 固定序列）**：
  - Step 1：`Δsucc(Method − Base)` 95% CI **`lo > 0`**；
  - Step 2（条件于 Step 1）：对强单策略 `Expert_t0` / `Single_OE_t0` 达成 **帕累托支配**（`Δsucc(Method − Expert_t0)` 95% CI `lo > -0.02` 且 `d_easy_ret` CI `lo > 0`, `easy_ret >= 0.94`；或直接 `Δsucc(Method − Expert_t0)` 95% CI `lo > 0`）；
  - 次级安全门：`ΔFTI` 95% CI **`hi < 0`**（真降载）且 `ΔMS_peak` 95% CI **`hi < +0.5N`**（峰值非劣）。
- **`+5mm`（轻度偏移）**：因 `base` 成功率已高达 ~85%，`n=200` 下 `n_hard` 仅 ~30 局、单设优效门必然功效不足。主门设 **非劣（`lo > -0.02`）**，并把 `{+5, +10, +15mm}` 做预注册 **Pooled Perturbed Superiority** 联合检验。
- **`-10mm`（反向偏移，或 `+10mm` y 向）**：`n=200` 证明方法未过拟合 `+x` 方向。

### 6.2 样本量功效计算（`n = 200 / 300 / 400`）
配对二值结局中，设分歧率 $p_d = p_{01} + p_{10}$、净效应 $\Delta = p_{01} - p_{10}$，$\text{SE}(\Delta) = \sqrt{(p_d - \Delta^2)/n}$，80% 功效（$\alpha=0.05$ 单侧/双侧95% CI）需 $\Delta \gtrsim 2.8\,\text{SE}$：
- **若效应量只有 `+3.5pp`（路线 A 现状，$p_d \approx 0.07$）**：`n=200`（`SE=1.8pp`）功效仅 **~48%**；`n=300`（`SE=1.5pp`）功效 **~65%**；需 **`n=400`**（`SE=1.3pp`）才勉强过 80%——但靠 `n=400` 才勉强显著的 `+3.5pp` 根本打动不了顶刊审稿人。
- **若效应量达 `+8–12pp`（路线 C 目标，$p_d \approx 0.14$）**：**`n=200`（`SE=2.5pp`）对 `+8pp` 功效已 >88%、对 `+10pp` 功效 >97%**！直接匹配 `sealed 81000–81199 (n=200)`，无需无谓拉到 `n=400` 烧 GPU。

### 6.3 Sealed `81000–81199` 一次性盲测启封纪律
- **启封五前置条件（缺一不可）**：① 最终专家权重、门阈值、全部代码 100% 冻结（零后续微调）；② 最终方案已在全新内部独立段（`n>=200`）通过 `+10mm` 主门 + `0mm` 非劣门；③ `PREREG_SEALED.md` 以 **M=1 单候选** 冻结（`chmod 444`，同批强制含 `baseline`、`Single_OE_t0/Expert_t0`、`Timer20`）；④ 用户当场明示批准；⑤ **一次性运行，无论 PASS 或 FAIL 均如实写进论文最终主表**。

### 6.4 现在至 18:10（SG 跑完前）CPU 立即并行的最高价值工作（0 GPU，不碰 SG 数据）
1. **起草勘误 `Q9` 证据表**：写纯 CPU 离线解析脚本扫描全部 `logs/cbf_seed*.log`，汇总每个 seed 的 `total_violations`、最大单步惩罚（`-6.24` 到 `-327.14`）与 0 违例窗口占比，准备 SG 收官后一次并入 `ledger/QUARANTINE_ERRATA.md`。
2. **PG/CB10/CB15 “Handoff Paradox” 机制解剖（直接出论文 Figure 2）**：纯 CPU 对比 PG 中 `CBF_t0` 救回的 27 个 hard 局上 `base` vs `CBF_t0` 在 `ci=0..25` 的 `eef_z / disp_mm / f_mean` 轨迹分叉点，定量证明“早段轨迹盆地分叉 → 晚切 OOD 锁死”。
3. **`oe` 软阈值对数惩罚的 10 分钟纯 CPU 标定**：在冻结的 PG/CB10/CB15 轨迹上扫 `(F0, s, λ)`，锁定满足“easy 惩罚 <5%、hard 惩罚 15–35%、单步上界 <=0.5”的唯一冻结超参组，并写好 `OEForceRewardWrapper` 及 CPU 单测。
4. **预写两套脚本并通过本地 CPU 单测 + 准备好 Gemini 氢预审材料**：
   - 脚本 1（D0，`base_i → base_j` 纯盆地对照 + `0mm` 评估，5–10h）；
   - 脚本 2（C1，`RCL-DSRL` 卡阻快照采集 + Actor 暖启动 / Critic 冻结预热训练器 + 修正 `_store_transition` 终端 obs 处理 + `Single_OE_t0` 公平对照）。
5. **纯离线核查 DPPO 开源第 2 任务底座**：确认 Robomimic `can` / `transport` 的官方 DPPO 预训练扩散权重是否可免训练直接获取（决定若走 D 线或冲 RSS/CoRL 补第 2 任务是否可行）。

---

## 7. 顶刊审稿人拒稿雷区清单（逐条自检，触碰任一条即高危拒稿）

1. **【必杀】继续把现有 `models_cbf` 叫“力正则 CBF 专家”**：日志触发率 `<=1.5e-4` + `cfrc_ext` 口径错位，一查即死。
2. **【必杀】在路线 B/C 中隐藏 `Expert_t0` / `Single_OE_t0` 对照或只在 `+10mm` 偏移上微调却宣称“零样本泛化”**：任何用到偏移/卡阻训练分布的新专家，必须同批汇报相同数据分布训出的单策略 `t=0` 对照，且必须在未见偏移（`0mm`, `+5mm`, `+15mm`, `-10mm`）上验证。
3. **【高危】`PhaseStallGate` 输给 1 行代码的 `Timer20`**：必须在 `0mm`（标称保真）和 `+10/+15mm`（配合 `RCL-DSRL` 打破 OOD 上限）双线压倒 `Timer20`。
4. **【高危】单任务（仅 `NutAssemblySquare`）+ 小幅增益（`+3pp`）硬冲 RSS/CoRL/T-RO**：若最终只有单任务 `+3–4pp`，请理性降档投 RA-L/IROS 并主打“严格预注册 + 诊断机制 + 负结果剖析”；要冲 RSS/CoRL/T-RO，至少要拿到 **强绝对跃升（`0.75 → 0.86–0.90+`，`+10pp` 以上 + 显著降载）**，并尽量补上 **第 2 任务或真实 6D 腕力闭环 + 多向物理扰动矩阵**。
5. **【高危】把早停旧实验（`cbff_system_compare` FTI=28.51）与不早停新实验（PG/SG FTI=30–41）混表对比**：必须严格隔离口径，论文主表一律统一 **100-chunk 不早停 + 同进程确定性配对**。
6. **【纪律红线】过早启封 `sealed 81000–81199` 或对同一批数据反复改门重报**：这是你们目前相对绝大多数机器人论文最大的审稿加分护城河，绝不能自己毁掉。
