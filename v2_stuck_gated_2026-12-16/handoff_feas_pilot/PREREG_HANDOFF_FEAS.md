# Gated Latent Handoff（门控潜策略交接）纯训练段可行性快照分支预注册（冲导师 G1–G4 正向原型路线）

> 冻结时间：2026-12-26 00:14:53（UTC+8，文件 mtime 由脚本硬锁定）。**本文件落盘时已核实目录内不存在 `feas_branches.jsonl` 或 `feas_meta.json`（零正式分支数据产生）**。
> 冻结后纪律：**本文件从此只读，绝不编辑**；正式脚本记录并硬比对 `prereg_mtime_epoch`（发现变动拒绝运行/续跑）。
> 用户直接指令与动机：用户指出“现在还是范围型论文，对比老师之前要求的差太多了吧”，并授权经费充足、把后续实验做好、准许 git。导师批复 `docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` §2.4 的原门是**全门正向原型**（G1 成功率与 easy、G2 hard≥0.25、G3 双力 CI<0、G4 底座哈希不变），不是只划边界。Stage 1b 止损仅判死“在线潜空间纯/平滑随机 `w` 探索冲 G2”，**并未判死学习型/训练后潜策略 actor**。
> 本试验严格限定在**纯训练段**、零 dev/sealed、零 API 调用，评估一个面向 G1–G4 的新正向候选架构的可行性；通过可行性门也只获得“申请写 dev 预注册”的资格，**绝不自动跑 dev 或 sealed**。

## 1. 候选机制与为什么符合导师架构与 G4 冻结铁律
- **候选机制 `Gated Latent Handoff`（门控潜策略交接）**：
  - 前 K=20 chunk 走原 `baseline` 策略 `model.predict_diffused(obs, deterministic=False)`（与 GateSearch 分类器训练与开发验证时的门控前轨迹完全同源）；
  - 第 K=20 chunk 末（`ci==19` 完成、未成功时），用**冻结分类器 `gate_clf.npz`（sha16 `01adb296e47f5134`）与冻结 `gate_features.py`（sha16 `904b17d1d4596a40`）**计算 `p_fail` 与 `flagged = (p_fail >= τ)`，阈值固定为原 GateSearch 冻结值 **`τ=0.7`**（读取 `clf_config.json` 断言，不调参）；
  - **未标记局**：后续永久走 `baseline` 原策略路径（闭环下与 baseline 逐位同轨迹同结局，保护 easy）；
  - **标记局（执行器交接）**：切换到 **`fixed_force_penalty`（CBF 力惩罚微调）DSRL 模型**的 `predict_diffused` 动作流——已核查源码 `stable-baselines3/.../dsrl.py` L461–474：`predict_diffused` 先由各模型自身的 `policy.predict`（训练好的 28D 噪声 steering actor）产潜变量 `w_k`，再调用 `self.diffusion_policy(obs, w_k)` 解码动作；且加载 baseline 与 CBF 模型时 `custom_objects={"diffusion_policy": base_policy}` 注入的是**同一个 `base_policy` 实例**（脚本启动断言 `models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy` 为 True，并在 meta 记录 `state_3000.pt` 文件 sha256）。
    - 因此该交接**不是换掉冻结底座扩散策略、也不是手写笛卡尔宏**，而是**在同一个冻结底座扩散模型不变（G4 底座哈希严格不变）的前提下，把潜空间 w_k 的产生策略从原 actor 切换为 CBF 微调训练好的潜 actor**——严格落在导师“冻结底座 BC DP + 潜空间 w 驱动恢复”立意内，且完全不含在线随机 `N(0,I)`/OU 搜索。
- **为什么有正向希望与核心未知**：今晚 CBF 权重在自身从头闭环的分布下救回 60.2% baseline hard（证明其潜 actor 已学会有效插装/卸阻行为），而 GS 后段随机 w 在标记 hard 上只救回 2/50。但 CBF 的优势部分来自 chunk 0 起就不同的轨迹，**从 baseline 已卡阻的 K=20 物理快照接手还能不能解卡**正是本可行性试验要回答的核心问题（包括两种执行器对 G3 双力 CI 的影响）。

## 2. 冻结执行器变体（M=2）与快照/随机流协议
- **两个冻结变体**（共用完全相同的 `branch_seed` 扩散随机流，互相配对）：
  - `H_CBF`：恢复快照后，`torch.manual_seed(branch_seed)`（`branch_seed = derive_seed(ps, ep_seed, "v2_gated_handoff_branch_v1")`）一次，随后每个分支 chunk `ci=K..99` 执行 `models_cbf[ps].predict_diffused(obs_b, deterministic=False)` 的 4 步子步动作（**不启用导纳滤波**，即 CBF actor 的原生动作路径，与 CBF 单策略对照臂一致）；
  - `H_CBF_ADM`：与 `H_CBF` **完全相同的 `torch.manual_seed(branch_seed)` 与 `predict_diffused` 调用序列**（两变体采到相同扩散随机序列），唯一差异为每个子步动作经新建且 `reset()` 过的 `NormalAdmittance(f_th=15.0)` 滤波后送入 `env.step`（检验导纳能否压低峰值力满足 G3 同时保留 CBF 交接转化）。
- **Baseline 全程参照与快照点**：每个 seed 用 `SALT="v2_dev_eval_v1"` 经 `EpisodeRNGSync.seed_all_for_episode` 播种，`qpos[9] += 0.01`（+10mm），初始 `env.step(np.zeros(7))` 后跑 baseline 全程（`predict_diffused(deterministic=False)`、无滤波、100 chunk 上限、成功即停并锁存 `success`）。在 `ci==19` 子步执行完且尚未成功时记录 `pre_fti`、`pre_ms`（前 K 段 FTI 与峰值）并调用已验证 `<1e-6` 协议的 `capture_stuck_snapshot` 捕获内存快照（`obs_fn` 直接存当前 `env.step` 返回的观测数组）。若 baseline 在 K=20 前已成功结束（早成功 easy），闭环门控永不触发，不捕获快照也不跑分支，`branch_executed=False`，两变体反事实结果直接等于 baseline。
- **精确反事实闭环组装（`handoff_core.assemble_counterfactual`，单测覆盖）**：
  - 未标记（含 K 前早成功）：`handoff.success = base.success`、`oe_fti = base.oe_fti`、`oe_ms_peak = base.oe_ms_peak`（逐字取 baseline，保证未标记 `I=0`）；
  - 标记：`handoff.success = branch.success`、`handoff.oe_fti = pre_fti + branch_fti`、`handoff.ms = max(pre_ms, branch_ms)`。
  - **与在线闭环的一致性说明**：因两变体在分叉开始显式 `torch.manual_seed(branch_seed)`，若在线闭环策略在 `ci==K` 决策为标记的同一时刻执行相同的 `torch.manual_seed(branch_seed)`（未标记分支不执行任何额外 RNG 抽取也不改 seed），则标记分支轨迹与在线交接轨迹同 RNG 流；恢复协议与 Stage 1/Stage 1b 相同（其重放误差实测 0.0），且冒烟对整行 `make_row` 连跑两次（除 `elapsed_s`）做**逐字段相等断言**，证明分支结果完全可复现。
- **Branch 循环上限**：从 `ci=20` 到 `ci=99`（总回合最多 100 chunk），成功即停。两个变体各自独立恢复快照互不干扰（顺序 `H_CBF` 再 `H_CBF_ADM`）。

## 3. Seed 段、样本量与留出性质
- `ep_seed ∈ [760500, 760619]`（连续 **120 个训练种子**，`ps = 1 + (ep_seed - 760500) % 5` 轮转 → `ps=1..5` 各 **24 局**），`+10mm`。
- **纯训练段隔离**：全部落在 v2 授权训练段 `760000–760999` 内；**与冻结分类器训练集 `760000–760499` 零重叠**（保证分类器对这些种子的评估近似 out-of-sample；另注这些 seed 中部分曾出现在 Step4 PPO 的失败训练 episode 或 Step2 快照库记录中，但 PPO 的 μ  actor 与本试验的冻结分类器/CBF actor 无参数共享，CBF 权重是 11 月独立训练的，对两者均无泄漏）。硬守卫拒绝 `760000–760499`、段外、dev `79500–79599`、sealed `81000–81199`。**本试验明确为纯训练段可行性预演，不冒充 dev 或封箱确证**。

## 4. 冻结指标与两级可行性门（对齐导师 §2.4 门形式，先于数据冻结）
- 主阈值固定为原 GateSearch 冻结 `τ=0.7`；`easy` = 本 120 种子中 `baseline` 成功子集，`hard` = `baseline` 失败子集。
- 指标（全部基于第 2 节精确反事实组装序列）：`succ_total`、`hard_rec_e2e`（门控后总 hard 恢复率，对齐 G2）、`easy_ret`（门控后 easy 保留，对齐 G1 easy）、`marked_hard_conv`（`τ=0.7` 标记 hard 上的条件转化，描述）、配对成功率差 `d_succ` 95% CI，以及相对 baseline 的配对 `d_fti` 与 `d_ms_peak`（全程 `oe_ms_peak` 峰值差，未标记差为 0）。
- 配对 bootstrap：`B=10000, boot_seed=20261223`，按 seed 行共享 `idx`（两变体与 baseline 同进退）。
- **每个变体输出两级预注册布尔（M=2 多重校正用于 G3 力 CI：Bonferroni `α=0.05/2=0.025` → 双侧 **97.5% CI `[1.25%, 98.75%]`**，同时报告普通 95% CI 作参考）**：
  1. **`pass_succ_feas`** := ① `hard_rec_e2e >= 0.25`（G2 原阈值）**且** ② `easy_ret >= 0.92`（G1 easy 原阈值）**且** ③ `succ_total >= base_succ_rate + 0.02`（G1 相对 baseline 净收益原阈值）。
     - 透明说明：导师 G1 还有一项 `>= succ(adm15)+0.05` 因本快照分支试验只跑 baseline 参照未跑 adm15 臂，本可行性阶段**不强判也不声称满足该项**，留到若批准后的 dev 三臂预注册中完整核验；
  2. **`pass_full_feas`** := `pass_succ_feas` **且** ④ `d_fti` Bonferroni 97.5% CI 上界 `< 0` **且** ⑤ `d_ms_peak` Bonferroni 97.5% CI 上界 `< 0`（严格对齐导师 G3 双力 CI<0 方向，且用更严的 Bonf 97.5% CI）。

## 5. 推进规则（事先写死，杜绝事后挑指标刷 dev）
- 若 `pass_full_feas=True` 的候选存在（集合 `full_ok`）：在 `full_ok` 内按 `hard_rec_e2e` 高者（平手再比 `easy_ret`）选出唯一 **`selected_for_dev_candidate`**，报告输出 `w_key="has_full_candidate"`。这只表示“有资格申请进入 dev”，**本试验后仍必须向用户单独报批，并经用户同意后另写 dev 预注册（补齐 adm15 臂以核 G1 `adm15+0.05` 项、现场采全臂 `oe_ms_peak` 与 `oe_fti`），才允许在 dev `79500–79599` 跑一次**；dev 若四门全过仍须用户再次批准才碰 sealed `81000–81199`。
- 若没有任何候选过 `pass_full_feas`，但有候选过 `pass_succ_feas`（集合 `succ_only`）：`selected_for_dev_candidate = None`（`auto_run_dev=False`），报告输出 `w_key="only_succ_feas"`——如实报告训练 pilot 中出现了成功率/easy 正收益信号但卡在 G3 力指标（具体披露是 FTI 还是 MS 峰值 CI 没过及点差），不自动碰 dev；后续若要专攻 G3，只能另立纯训练段预注册，不得用本 pilot 同批数据挑超参后当确证。
- 若两者皆空：`selected_for_dev_candidate = None`，报告输出 `w_key="none_pass"`——如实封存负可行性结果（说明 CBF 训好的潜 actor 从 baseline 已卡阻快照接管同样转化不足或伤 easy），作为机制边界证据，不碰 dev/sealed。

## 6. 测试、冒烟与 7 元字段要求
- 纯 CPU 单测 `test_handoff_unit.py` PASS（训练分类器段 `760000–760499` 与 dev/sealed/段外拒绝、每 ps 24 局平衡、未标记组装严格等于 baseline、标记组装取 pre+branch FTI 与 max 峰值、两级门布尔手算核对）；`analyze_handoff_feas.py --self-test` PASS；4 文件 `py_compile` 通过。
- `--smoke` 在训练种子 `760001`（ps=2，已知 baseline 失败必产快照）和 `760900`（ps=1，force_flag=True 强制标记分支）上跑完整 `make_row` 写独立 `smoke_records.jsonl`，并**额外把第一个 `make_row` 完整重跑一遍**，断言除 `elapsed_s` 外**整行字典完全相等**才输出 `HANDOFF_SMOKE_PASS`（同时断言 `models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy` 共享底座对象成立）。冒烟通过前绝不写正式文件。
- 正式报告（`handoff_feas_analysis.json` 与 `HANDOFF_FEAS_REPORT.md`）必须含七个强制元字段（`study_type`、`seed_segment`、`dev_exposure_count`、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`）及 `prereg_unmodified` 核验，完成后由脚本更新 `ledger/` 总账。

## 7. 冻结代码指纹（sha256 前 16）
| 文件 | sha256 前16 |
|---|---|
| `eval_handoff_feas.py` | `3293cfe21edbff2f` |
| `handoff_core.py` | `7a751254c0f9d593` |
| `analyze_handoff_feas.py` | `2524f548732ab380` |
| `test_handoff_unit.py` | `b467168ee5ed73c6` |

外部冻结引用（运行时断言）：`gate_clf.npz` sha16 `01adb296e47f5134`、`gate_features.py` sha16 `904b17d1d4596a40`、`train_gate_clf.py` sha16 匹配 `clf_config.json`；5 个 CBF 权重完整 sha256 启动时从 12-02 `manifest.json` 核验一致才加载。

## 8. 时间安全窗口（避开 03:00）
- P15 `+15mm` CBF 对照正在 GPU 收尾（预计 ~00:57 完成）。本试验排队脚本 `run_handoff_feas_after_p15.sh` 纯文件等待 P15 `PIPELINE_EXIT_CODE`（无 `pgrep`）：若 P15 完成时刻 ≤ `01:20`（留 >1.5h 窗口跑约 50 分钟试验），自动调用 `run_handoff_feas_now.sh` 今晚跑完；若晚于 `01:20` 则写 `CHAIN_STATE.txt = DEFERRED_SAFE_WINDOW` 干净退出并建 `CHAIN_DONE`，留 `run_handoff_feas_now.sh` 一键原样启动。
