# 作废与勘误总簿（QUARANTINE & ERRATA，跨阶段集中索引）

> 维护原则：append-only 登记。任何隔离只标记**具体数据字段/代码实现/分析口径/表述范围**，不删除历史文件，不改动其他已冻结正确结论。最新状态由 `build_ledger.py` 与 `verify_and_tabulate.py` 交叉核验。

## Q1. 12-07 MuJoCo contact struct `frame` 字段偏移缺陷（项目最大测量隔离）
- **根因**：MuJoCo 2.3.5 `sim.data.contact[i].frame`（struct 逐项访问）字段偏移错位：plane 类接触 frame 全零、其余为垃圾矩阵（det≠1、范数不守恒）；`d.contact.frame` 批量数组访问器正确。
- **证据文件**：`m1_gate_2026-12-07/contact_frame_bug_audit.md`；隔离警示 `final_experiment_data_report_2026-12-06/00_FORCE_MEASUREMENT_WARNING.md`。
- **受影响（一律挂 `[QUARANTINED]` 禁引用）**：12-07 之前旧生产管线（`formal_reeval.py` `step_records`、`gate1_filters.py` `ForceReader`、Gate 1 pilot/grid、D2/D2+ 标签链）中的力指标、阈值（21/39/50/98N）越限、触发/干预率、remaining-FTI 标签、`formal_reeval_96w_2026-12-02` 报告中的力列与 FTI 列。具体引用旧目录文件时**只准取 `native_success`（及权重/种子/预算元信息）**，取力列即触发校验警告。
- **不受影响（仍有效）**：`native_success` 成败字段、M1 门控中同步种子恒等类非力指标、所有改用 `EnvForceExtractor`（bulk `contact.frame` + `mj_contactForce` 重建 + `R.T @ res` 已实证标定）的新力数据（Step1 之后 v2 全系列）。
- **连带命名映射**：历史文档中的“CBF”统一映射为 `fixed_force_penalty`（`CBFRewardWrapper`：夹爪刚体 `cfrc_ext` 合力超 `400N` 时奖励惩罚 `-0.001*(F-400)^2` 的 RL 微调权重），**不是** QP 动作投影安全滤波器；其训练惩罚力口径（`cfrc_ext` 三刚体绝对值求和）与评估真值 `oe_*`（`obj×(peg∪env)` 接触力）不同，对比报告必须披露。

## Q2. 基线偏移与协议错位（0mm vs +10mm、不早停 vs 成功即停）
- `formal_reeval_96w_2026-12-02` 的 `baseline 0.781 / ffp 0.829` 是在 **0mm 无偏移**、`50000–50199` 种子、100 chunk 不提前终止协议下取得（已核查 `formal_reeval.py` 无 `qpos` 偏移）。
- v2 系列（Step3 / Step4 / GateSearch v1 的 dev `0.690–0.730`）全部带 **`OFFSET_DX = +0.01`（+10mm）初始偏移**、`seed_all_for_episode` 派生随机流、成功即停（成功状态在 100 chunk 内锁存）。
- **纪律**：跨偏移（0mm vs +10mm）或跨初始 RNG 协议的成功率**禁止直接相减比大小**；跨策略对比必须在同协议、同 seed、同偏移下现采或同批配对。

## Q3. Step 4 CL-002 实现 bug（首训 μ≡0 隔离，与 fix1 严格区分）
- **缺陷**：首训 `_bounded_mu` 在原点雅可比为 0，零初始化 `mu_head` 训练全程精确为 0，确定性评估实际注入 `w≡0`。
- **处置**：首训目录 `step4_rung2/` 与 `step4_rung2.jsonl`（dev 0.690）保留 append-only，但**结论作废（`quarantined`）**；证据记入 `v2_stuck_gated_2026-12-16/CHANGE_LOG.md` CL-002。
- **替代正式结论**：修复（`tanh(x)/x` 可去奇点，原点 Jacobian=I）并冻结 `PREREG_FIX1.md` 后重训的 `step4_rung2_fix1/`（3200 回合跑满，`μ` 已非零、权重哈希 `d14babfab688aa80`）才是正式结论：**dev succ 0.690、hard 0.037（与 rung1 逐局 0 差异）负结果**。

## Q4. Stage 1 未加权 bootstrap 与网格选择失真（作废选点，不改实验原始轨迹）
- `search_study_v1` 193 态中只抽样 60 easy（而训练人口 easy=367），原 bootstrap 未做 IPW 加权，easy 子抽样权重失真约 6 倍；57 网格挑选还带来多重比较偏差。
- **处置**：`study_selection.json` 选出的 `(hold=4, τ=0.95)` **作废，不得进入 Stage 2 或 dev**（原始 193 态仿真分支数据本身有效、append-only 可用，后续 P0/IPW 重算与 `KIMI_RESPONSE.md` 即基于有效原始分支做的纠正分析）。
- **后续纪律**：所有富集 easy 子样本的力差指标一律使用 IPW（easy 权重 `367/60`）并做多重比较 Bonferroni 校正（Stage 1b 已落实）。

## Q5. Stage 1b 预注册硬止损与未触发的 Stage 2 模板
- Stage 1b（OU 时间相关潜搜索 FDM_A/B/C）固定主阈值 `τ=0.30` 下 `passing_full=[]`、`passing_if_ms_not_required=[]`、`stop_loss_triggered=true`（`fdm_summary.json`）。
- **永久约束**：停止一切在线潜随机搜索（纯高斯 hold 或 OU 平滑）冲 G2 的新原型迭代；`PREREG_STAGE2_FDM_TEMPLATE.md` 与 `eval_stage2_fdm.py` 永不触发、严禁运行。
- **历史首启崩损记录**：12-25 00:35 首启因 `label_hard` 键名 `KeyError` 在 0 字节正式数据时崩溃，00:41 `STAGE1B_AMENDMENT_01.md` 仅修 1 行标签读取（新脚本哈希 `f844bd5a29a3cadc`），合规有效。

## Q6. 跨进程“逐位恒等 I=0”边界与代码注释残留勘误
- **已更正的过度表述**：`gate_search_v1/eval_gate_search.py` 文件头注释第 7 行写有“未标记：本局后续永久走 baseline 路径（与 baseline 逐位同轨迹同结局）”。该承诺只在**同进程/同内存分配布局**下成立（`determinism_check/DET_CHECK_REPORT.md` 已实证同布局跨进程 20/20 pre-K、17/17 未标记逐位相同）。
- **跨日期生产数据事实**：12-24 `dev_gate_search_v1.jsonl` 与 12-18 `step3_baseline.jsonl` 的 81 个未标记局中，成败标签 0 差异，但 77/81 chunk 日志不逐位相同（分歧始于 chunk 7–15），最大 `|ΔFTI|=40.314`，均值差 `+0.457 N·s`（95% CI `[-0.520, 1.768]` 跨 0）。
- **规则**：跨历史批次只准主张统计层一致；逐位恒等 `I=0` 必须来自同进程分叉或同批次加 CUBLAS 锁且 pre-K/`p_fail` 实测一致的两臂。

## Q7. `oe_fti` 时长截断耦合与缺失字段补算规范
- **耦合机制**：旧脚本 `oe_fti` 在 `if succeeded: break` 停止累加，回合越早结束积分时间越短。
- **规范**：凡报告积分 FTI 必同时报告 **单位时间力率 `force_rate = oe_fti/(n_chunks*4*0.05)`** 与 **post-K 公共观察窗口 FTI**（及显式标注的截断窗口）。
- **历史字段断档**：Step3 冻结四臂（`step3_*.jsonl`）未记 `oe_ms_peak`（标为 `not_logged`，严禁拿 GS 的 `oe_ms_peak` 与 NaN/0 强行配对）；旧 `chunks` 含逐 chunk `f_mean`（索引 3），可用只读脚本派生重建分段 FTI（`ACT*DT*f_mean`，实测与总 `oe_fti` 最大重建误差 <0.0012）并在表注标明“派生重建、受 4 位小数舍入限制”。所有新实验（Gap2 起）一律全臂现采 `oe_ms_peak` 与 `oe_ms_postK_peak`。

## Q8. 预注册文件自身的 mtime 刷新纪律（本次自报勘误）
- 实验①（Gap2 偏移泛化）PREREG 原始冻结 mtime 实测为 `17:08:03.957`，早于正式 meta `17:08:12.876` 与正式数据（证据与实测记录见 `ledger/EXP1_PREREG_FREEZE_PROVENANCE.json`）。开跑后仅因把正文手写的时钟字符串改为精确 mtime 而触发了文件 mtime 刷新（参数/门/哈希零改动，脚本每次复核哈希一致）。**未使用 touch 回改任何时间戳**；今后冻结后的 PREREG 文件一律只读，勘误另立 AMENDMENT。

## Q10. CBF 正式首启 FileNotFoundError 0 数据事故与 Amendment 01（已修复在跑）
- CBF 三系统对照在 18:33 冒烟通过（`CBF_SMOKE_PASS`）后首次启动正式时，先写 `cbf_compare_meta.json` 再无条件 `open(out_path)` 读 `done`，因新 run 的 `cbf_compare_episodes.jsonl` 尚未创建而抛 `FileNotFoundError` 退出（`PIPELINE_EXIT=1`），**0 行正式回合数据产生**（`episodes.jsonl` 从未生成）。根因同 Stage 1b 首启：冒烟分支不经过正式 resume 初始化段。
- 处置完全按 append-only 与 0 数据修订先例：原 meta 原地改名 `cbf_compare_meta.zero_data_crash_18-33-33.json`（sha256 前后一致 `12af6ce9494dee...`），旧退出码与日志一并改名保留；仅补 `if os.path.exists(out_path):` 守卫，另立 `PREREG_AMENDMENT_01.md`（原 PREREG 未改，sha16 `59c55f2c0359e647`），新 `eval_cbf_compare.py` sha16 `a0575700dd0e9652`。重启再次冒烟通过后于 18:42 正式开跑，首行 `unflag_eq=True`。
- 连带运维规范：所有“先写 meta 再读 out”模式必须先判断 `out_path` 存在；链条等待条件一律用**原子退出文件存在性**或 **PID `kill -0`**，禁止用 `pgrep -f` 匹配脚本名。

## Q11. `fixed_force_penalty`（历史称 CBF）训练力惩罚几乎零激活——机制表述勘误（行为实测数据不作废）
- **发现时间**：2026-12-27 下午（SG 实验在跑期间，纯 CPU 只读审计源码、hydra 配置、tensorboard 与训练 stdout 日志）。
- **代码与配置事实**：
  1. `train_dsrl_cbf.py` 与 `train_dsrl.py` 经 `diff -w` 核对**仅差两行**（`CBFRewardWrapper` 的 import 与包装）；5 对 `CKPTS_BASE[ps]` 与 `fixed_force_penalty_seed{ps}` 的 `.hydra/config.yaml` **逐键完全一致**（同为 `seed=ps` 1..5、`utd=20`、`actor_lr=0.0003`、`ent_coef=-1`、`init_rollout_steps=2001`、`n_envs=4` 等，且训练脚本未锁 `cudnn.deterministic`/`use_deterministic_algorithms`）。
  2. `CBFRewardWrapper(f_max=400.0, alpha=0.001)` 包在 `ActionChunkWrapper` **外层**：每个 4 步 chunk 只在其 `step` 末尾读一次力；力读取对象是 **3 个夹爪刚体**（`gripper0_eef`/`gripper0_rightfinger`/`gripper0_leftfinger`）`cfrc_ext` 分量绝对值累加后取 L2 范数，**不是**评测指标 `oe_sum_pegenv`（后者为 `SquareNut`（`geom_kind='obj'`）与孔板/环境接触的逐接触力范数之和，见 `src/steer_comply/force_sensor.py`）。阈值 `400` 与真实 `cfrc_ext` 读数尺度错配。
- **训练日志铁证**：`logs/cbf_seed2_20261122_2312.log`、`logs/cbf_seed5_20261130_1136.log`、`logs/multiseed_lane_b_auto.log` 等真实 stdout 中 `[CBF]` 窗口统计显示 `force_mean≈1.58–4.83`、`force_max` 多在 `134.9–373.4`、`violation_rate <= 0.00015`（绝大多数窗口 `0.000000`）、**`penalty_mean=0.000000`**。即训练期 `-0.001*(F-400)^2` 惩罚几乎从未触发，对策略梯度的实际贡献近似 0。
- **隔离/勘误范围（只勘误机制归因与命名，不删除/作废实测行为数据）**：
  - **继续有效**：所有在冻结评测协议下实测的 `fixed_force_penalty` 权重的 `success`、`oe_fti`、`oe_ms_peak`、轨迹、hard_rec/easy_ret 数字（含 12-02 native success、CBFF、PG 的 `CBF_t0` 等），其数值与配对统计本身不受影响。
  - **必须更正的表述**：历史文档、台账 claim 文本（含 Q1 连带命名映射与 `CBF_SYSTEM_COMPARE_MIXED` 中“训练期力惩罚微调（CBF）”措辞）凡把该权重行为差异归因于“力惩罚/力正则生效”的说法一律挂 `[ERRATA-Q11]`。正确表述为：**一组与 baseline 配置完全相同、仅多套了一个几乎零惩罚 wrapper 的独立 DSRL 微调训练产物，因 RL 训练非确定性与探索轨迹混沌分叉落在不同的策略盆地**（tensorboard `rollout/success_rate` 早期轨迹显著不同佐证）。
  - **对论文叙事的影响**：`CBF` 不能再无修饰地称为“力正则专家/力惩罚专家”；相关双专家机制解释改为基于实测行为的能力互补/策略盆地多样性，或须以真正受控、惩罚确实非零且作用在 `oe` 口径上的新训练实验重新建立“力正则”因果链。PG 预注册主裁决 `easy_protection_only_no_sig_succ_gain` 与 PT 归档裁决不受此勘误改变（它们本就只判行为指标）。
- **附带核实的正确代码事实**：`DSRL.load` 加载的 checkpoint zip 内 `policy.pth` 同时包含 `actor.*`（16 键）与 `critic.*`（28 键），并另存 `critic_noise.pth` 与 optimizer，故 `DSRL.load` 可恢复 actor+critic；DSRL 的 replay buffer 存的是**去噪后的环境动作块**（`dsrl.py:451 buffer_action = action`），故 `resume_dsrl_cbf.py` 手动 `replay_buffer.add` 传入 `predict_diffused` 动作的量纲类型方向一致，但其手动循环在 episode `done` 边界及 `terminal_observation` 处理上是否严谨须在使用前另行静态审查（建议改用官方 `utils.collect_rollouts` 或经过审查的等价实现）。

## Q12. 对 Q11 的精度修正（补正“惩罚梯度贡献≈0”的过度简化；Q11 的因果隔离结论保留并加强）
- **缘起**：2026-12-27 14:10 Gemini Neon 审查时指出 Q11 把多数零违例窗口外推成“梯度贡献实质为 0”不精确。Kimi 随后用脚本逐行扫了 `logs/cbf_seed2_*.log`..`cbf_seed5_*.log` 的**全部 16 行/worker 序列**（非只抽样第 0/4/8/12/15 行）核实，Neon 的数字全部属实。
- **核实后的精确事实**：
  - 每个日志含 16 行 `[CBF]`（4 worker × 20k 本地 chunk 步 × 4 窗口）。非零惩罚窗口数：seed2 为 **3/16**、seed3 **4/16**、seed4 **5/16**、seed5 **1/16**（合计 13/80 个已记录 worker 窗口非零，其余 67/80 严格为 0）。
  - **但触发的少数惩罚是巨大平方尖峰**（`alpha=0.001`）：seed3 `force_max=971.963` 对应单 chunk `penalty_mean=-0.016357`（单步惩罚 **`-327.14`**）；seed4 `force_max=676.904`（3 次违例合计窗口惩罚 `-86.92`）；seed2 `force_max=627.648`（单步 **`-51.82`**）；seed5 `force_max=479.018`（单步 `-6.24`）。
  - 对照任务奖励尺度（`reward_offset=1`）：单 env step 任务奖励 `r_task = 1 - 1 = 0`（成功时）或 `0 - 1 = -1`（未成功时），故 `ActionChunkWrapper` 单 chunk 原始任务奖励区间为 **`[-4, 0]`**，整局 400 步任务回报区间为 **`[-400, 0]`**。一个 `-327` 的 chunk 奖励尖峰相当于单 chunk 任务回报的 **80 倍量级**，在 `UTD=20` 与 replay buffer 中构成**极端离群 TD 冲击（TD outlier）**，绝非受控连续力正则；同时它对正常低力状态又 0 覆盖（67/80 窗口严格无信号）。
  - 另核实 `DSRL` checkpoint `policy.pth` 实测同时含 `actor`（16 键）、`critic`（28 键）与 **`critic_target`（28 键）**；`critic_noise` 单独存于 `critic_noise.pth`，而 `DSRL._get_torch_save_params` **未列 `critic_noise.optimizer`**（暖启动加载时其 Adam 动量会重置，需知情）。
- **修正后的统一结论（取代 Q11 中“梯度贡献实质为 0”的措辞）**：`fixed_force_penalty` 的训练奖励 = **99.99%+ 步与 baseline 完全相同 + 极稀疏但幅度可达 `-327`/chunk 的夹爪 `cfrc_ext>400N` 极端离群惩罚尖峰（作用于错误刚体、末步采样、无平滑覆盖）**。因此它**不是**受控平滑力正则专家，也不能简单当作“零惩罚同分布复跑”——它是“独立随机 RL 训练盆地 + 极端稀疏尖峰扰动”混合产物。Q11 的核心裁决（**禁止在论文中称为受控 force-regularized / CBF 安全专家；实测行为数据仍有效**）不变且更加坚实。
