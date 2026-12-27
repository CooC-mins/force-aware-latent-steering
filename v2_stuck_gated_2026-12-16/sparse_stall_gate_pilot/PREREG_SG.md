# PREREG：稀疏物理停滞门双专家潜路由（Sparse Phase-Stall Physical Gate）4 臂不早停预注册

> 状态：**冻结前草稿（待 Gemini 氢冻结前代码预审通过后冻结，冻结时 chmod 444 并记录 mtime/sha16）**。正式数据文件 `sg_episodes.jsonl`、`sg_meta.json`、`sg_analysis.json` 在本文件冻结前均不存在。
> 预算与纪律：用户 2026-12-27 12:53 明确“批准”按首选方案推进本 4 臂实验（预算约 5 小时 GPU，新种子段 n=200）。纯训练/零暴露新段内部机制验证，**不使用 dev `79500–79599`、不使用 sealed `81000–81199`**，也不事后重报 PG 段 `763200–763399` 或 PT 段 `763000–763199`。完成后 `auto_run_new_sim=False`，不自动启动任何后续实验。

## 1. 假设与机制动机（可证伪陈述）
- 核心概念：**Phase-Dependent Steering Conflict（相位依赖的潜策略 steering 冲突）**。在同一冻结扩散先验（`base_policy`）下，力正则微调得到的 CBF 专家与标称 DSRL baseline 在自由空间对准/插入阶段和卡阻解卡阶段各有优劣；用零学习、纯物理因果门在适当时机把少数“受阻无进展”局切给 CBF，同时对未触发多数局保持严格 `I=0` 零干预。
- 已有证据边界（全部历史裁决归档不改）：
  1. PT（`763000–763199`）：`V1`/`V4` 在 `ci=20` 切换，切换前 0/200 局成功，切换率 100%，实质是“前 20 chunk 预热 + 后 80 chunk 无条件 CBF”的定时器；点门 G1/G2 过但旧 G3 双力 CI 跨 0，且配对差 95%CI 下界仅 ~0.005（在 Bonf M=2 下会跨 0）。
  2. PG（`763200–763399`，刚收官的 4 臂同协议预注册）：预注册主裁决 `easy_protection_only_no_sig_succ_gain`（两候选均未过 Step1 Bonf M=2 97.5% CI 下界>0）。同批不早停 `CBF_t0` 总成功 0.725（低于 base 0.755），但 **hard_rec=0.551（27/49）**、**easy_ret=0.7815**——直接证实 CBF 是强恢复专家但毁标称 easy。PG 的 `StallGate`（`f_mean>=2N` 且 `disp_mm<0.5mm/step` 持续 3 chunk + ci=50 兜底）easy_ret=0.9934、succ=0.785（Δsucc=+0.03，95%CI [0.005,0.06]、Bonf97.5 CI [0.0,0.065]），但切换率 100%（85% 局走 ci=50 兜底）。
  3. PG 事后探索性拆解（**非预注册确证，仅作假设生成**）：`StallGate` 的 `disp_mm<0.5` 条件过严漏掉大量真卡阻（baseline hard 局 chunk 20–40 的位移范数均值仍有 2.5–4 mm/step，存在原地抖动打滑）；`StallGate` 在 `ci∈[25,40)` 提前触发的子组（n=19）hard 恢复 5/17、easy 损失 0/2，而 ci=50 兜底组剩余 hard 仅救回 2/24（同组 CBF_t0 能救 12/24）——说明 (a) 门特征需排除“无净高度进展的带力停滞”而非低位移范数，(b) 过晚兜底切换低效且让切换率退化为 100%。
- 本实验可证伪预测：以“持续接触力 + EEF 高度区间窄幅停滞”触发的**稀疏物理门 `PhaseStallGate`（无固定超时兜底，预期切换率约 25–35%、多数局保持 I=0）**，能在 100-chunk 不早停协议下相对 baseline 取得配对显著的 Δsucc 增益（95% CI 下界>0），同时保住 easy（easy_ret≥0.94 且显著优于全程 CBF_t0），并通过与 `Timer20` 定时参照臂的同批头对头对比回答“稀疏物理门是否优于无条件定时切换”。

## 2. 门常量离线定参披露（先写死来源，零新段数据触碰）
- 新种子段 `763400–763599` 在冻结前**未运行过任何仿真**。门常量在旧三批已收官的 baseline 轨迹上由纯 CPU 触发回放选定（脚本 `gate_design_offline_check.py`，输出 `gate_design_offline_check.json`，在 PREREG 冻结前已生成）：
  1. PG `baseline`（`763200–763399`，+10mm，100-chunk 不早停，n=200）；
  2. CBFF `System-Baseline`（`761600–761849`，+10mm，成功早停前的精确 baseline 前缀，n=250）；
  3. CBFF-P15 `System-Baseline`（`762000–762249`，+15mm，成功早停前前缀，n=250）。
- 选定规则 `ci>=20` 且最近 8 chunk 平均 `f_mean>=2.0N` 且 `max(eef_z)-min(eef_z)<=0.015m`（无兜底）在三批回放结果：
  - PG：hard 触发 37/49、easy 切换总计 17（其中 `switch_ci<=fsc` 的风险切换 14）、**切换率 0.27**、**easy 严格 I=0 保护占比 0.9073**、切换中位 ci=33；
  - CB10：hard 触发 57/83、切换率 0.30、easy 严格 I=0 保护占比 0.8922；
  - CB15：hard 触发 63/93、切换率 0.344、easy 严格 I=0 保护占比 0.8535。
- 诚实披露：离线回放**只能精确给出沿 baseline 轨迹的触发时刻、切换率与未切换 I=0 保护比例，不能模拟切换后的反事实恢复率**。上述批次仅用于定参；本实验在全新 `763400–763599` 上做一次性确证，开跑后绝不调参重报。

## 3. 种子段、环境与共享底座（G4 硬约束）
- 任务：`NutAssemblySquare`（robomimic `square`，`cfg/robomimic/dsrl_square.yaml`），横向偏移 `qpos[NUT_ADR=9] += 0.01`（+10mm），`SALT="v2_dev_eval_v1"`。
- 全新种子段：**`763400–763599`（`SG_N=200`）**，`policy_seed = POLICY_SEEDS[(seed - 763400) % 5]`（`POLICY_SEEDS=[1,2,3,4,5]`），每个 `ps` 恰好 40 局。开写代码前已全库扫描 `.jsonl` 中所有 `"ep_seed"`/`"seed"` 字段，与本段重叠数 **0**，且 PREREG/文档无其它预留冲突（`762400–762649` AdmitGate 预留段不重叠）。
- 硬守卫 `assert_sg_seed`：硬拒绝 `[79500,79599]`（dev）、`[81000,81199]`（sealed）以及 `[763400,763600)` 之外任何种子（正式循环每 seed 调用，`expected_ps` 内再次调用，续跑读取每行也调用）。冒烟只用训练段冒烟惯例种子 `760001(ps=2)`、`760900(ps=1)` 并写入独立的 `smoke_records.jsonl`（与正式 `sg_episodes.jsonl` 完全分离）。
- 底座：5 个 baseline ckpt 与 5 个 CBF ckpt（来自 `formal_reeval_96w_2026-12-02/manifest.json` 的 `fixed_force_penalty_seed{1..5}`，加载前逐文件核验完整 sha256）均通过 `DSRL.load(..., custom_objects={"diffusion_policy": base_policy})` 注入**同一个 `load_base_policy(cfg)` 实例**，运行时断言 `models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy`。底座 ckpt sha256 写入 `sg_meta.json` 并在报告中披露前 16 位。
- 确定性：正式强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `torch.use_deterministic_algorithms(True)`（cudnn deterministic=True、benchmark=False）；同进程按 `ARMS` 固定顺序串行跑 4 臂，每臂开头 `EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)` 重置全部 RNG、`env.reset` 后施加 `+0.01` 偏移并 `sim.forward()`、再 `env.step(np.zeros(7))[0]` 取初始观测（与 PT/PG 完全一致的初始化流程）。

## 4. 四臂定义与因果物理规则（100 chunks = 400 env steps 不早停）
通用循环：`for ci in range(100)` 内**无任何 `break` 或 `continue`**；每臂动作为 `model.predict_diffused(obs_b, deterministic=False)` 输出的 `ACT=4` 步，`四臂全程均不套导纳滤波器（无 adm15）`，直接 `env.step(a_raw)`。`success` 为全程 `info["is_success"]` OR 锁存；`first_succ_chunk` 为首次 `is_success` 的 0 索引 chunk 号（无则 None）；`oe_fti` 为全 400 步 `oe_sum_pegenv*DT` 累加（`DT=0.05`），`oe_ms_peak` 为全 400 步 `oe_ms` 最大值。

- `baseline`（参照臂）：全程 `models_base[ps]`，记录 `switched=None, switch_ci=None, n_cbf_chunks=0`。
- `CBF_t0`（参照臂）：从 `ci=0` 起全程 `models_cbf[ps]`，记录 `switched=None, switch_ci=None, n_cbf_chunks=100`。**不是候选，仅作同批不早停头对头参照。**
- `PhaseStallGate`（**唯一确证候选**）：
  - 前段走 `models_base[ps]`；每 chunk **动作生成之前**调用 `update_switched(arm, ci, chunks_log, switched, None)` 更新锁存 `switched`，一旦 True **永不回翻**。`use_cbf=True` 当 chunk 起全部改用 `models_cbf[ps]`。
  - `chunks_log` 元素为 `[ci, eef_z_round6, disp_mm_round4, f_mean_round4, succeeded_bool]`，其中 `f_mean = 该 chunk 4 步 oe_sum_pegenv 之和 / 4`（N），`disp_mm = ||p_end - p_start|| / ACT * 1000`（mm/step），`eef_z_round6 = round(sim.data.site_xpos[eef_site_id][2], 6)`（m）。
  - 触发条件（**纯因果物理量，无任何超时兜底**）：`ci >= K_MIN_STALL(=20)` 且 `len(chunks_log) >= W_STALL(=8)` 且最近 `8` 个已完成 chunk 的**平均 `f_mean`（下标 3）>= `F_STALL(=2.0 N)`** 且其 **`eef_z`（下标 1）极差 `max-min` <= `Z_RANGE_STALL(=0.015 m)`**。物理含义：过了前 20 chunk 共同对准期后，连续 32 env steps 平均接触力 ≥2N 但高度活动范围 ≤1.5cm（持续承压而无净高度爬升/插入进展，排除正常自由空间快速抬升对位）。
  - **门函数绝不读取下标 4 `succeeded`、绝不使用 `is_success` 或任何特权真值**（单测专门断言只翻转第 5 列时触发结果完全不变）；无学习分类器、无 `w` 插值、无在线随机潜搜索。
  - 记录 `switch_ci` = 首次以 CBF 执行的 chunk 索引（未切换为 `None`）。完整性恒等式：未切换时 `n_cbf_chunks==0` 且整段轨迹（含 `chunks`、`oe_fti`、`oe_ms_peak`、`success`）与 baseline 完全相等（`I=0`）；切换时 `0 <= switch_ci < 100`、`n_cbf_chunks == 100 - switch_ci` 且 `chunks[:switch_ci]` 与 `baseline.chunks[:switch_ci]` 逐项完全相等。正式与冒烟均强制断言。
- `Timer20`（**预注册描述性定时参照臂，不是确证候选、不参与多重性校正**）：
  - 纯 chunk 索引规则：`ci < TIMER_K(=20)` 走 baseline，`ci >= 20` 起锁存切 CBF（`update_switched` 中该臂只判 `ci >= TIMER_K`，不读力、不读 `is_success`，且不受冒烟 `gate_opts` 测试覆盖参数影响）。
  - 前 20 chunk 与 baseline 逐字段恒等、`switch_ci` 恒等于 20、`n_cbf_chunks=80`（`check_row_integrity` 与分析端双重断言）。用于同批检验“PG/PT 的无条件 K=20 定时切换”作为参照，并与稀疏物理门做描述性配对对比（`Δsucc` 95%CI，不作确证 PASS 声明）。

## 5. 预注册统计分析与主/次判据（先写死后跑数）
- 样本与完整性：必须跑满 200 行方进正式分析（`analyze_sg_handoff.py` 断言 200 行、seed 集合恰为 `763400–763599`、`policy_seed == expected_ps(ep_seed)`、行 `script_sha256_16` 与 `offset_dx` 匹配、PREREG mtime 与 `sg_meta.json` 一致（差 `<1e-3`）且当前 eval/core/analyze 三脚本 sha16 与 meta 一致、逐行从 JSONL `chunks` 因果复算 `PhaseStallGate` 与 `Timer20` 的 `switch_ci` 全部一致、I=0/切换前恒等违例 0）。不满足则报错退出、不写 `sg_analysis.json`。
- 配对 Bootstrap：`B=10000`。主重采样索引 `idx` 由 `np.random.default_rng(20261228)` 生成形状 `(10000, 200)`，全部全样本指标共享同一组 `idx` 保持配对；easy 子集重采样索引 `easy_idx` 由 `np.random.default_rng(20261229)` 生成形状 `(10000, max(n_easy,1))`（条件于观测到的 baseline-easy 集合）。分位数为普通 **95% CI（2.5%, 97.5%）**。
- **为什么 M=1 且层级两步用 95% CI 不膨胀 FWER**：本实验只有 **1 个确证候选**（`M_CAND=1`，不像 PG 同时检验 2 个候选故需 Bonf M=2），因此候选间无需 Bonferroni 校正。对唯一候选采用 **fixed-sequence gatekeeping**：先检验 Step1，**仅当 Step1 拒绝原假设后才检验 Step2**；按固定顺序层级检验理论，家族错误率 FWER 严格等于单步 α=0.05，每步用普通 95% CI 即可保证 FWER≤0.05（无需在 Step1 与 Step2 之间再做 Bonf）。`Timer20` 与 `CBF_t0` 的所有对比 CI 均明确标注为预注册描述性参照，绝不用于事后改判确证 PASS。
- **唯一确证主门（`pass_primary_pareto`）**：
  - 第 1 步 `step1_succ_vs_base`：`d_succ = (PhaseStallGate.success - baseline.success)` 配对均值（全 200 局，`idx` 重采样）的 **95% CI 下界严格 `> 0`**。
  - 第 2 步 `step2_easy_vs_cbf_and_floor`（仅在 Step1 为 True 时判定）：在观测 `baseline-easy` 子集（`n_easy` 局，`easy_idx` 重采样）上 `d_easy = (PhaseStallGate.success - CBF_t0.success)[easy]` 配对均值的 **95% CI 下界严格 `> 0`** **且** `easy_ret` 点值 `>= EASY_RET_FLOOR(=0.94)`（`easy_ret` = 候选成功且 baseline 成功的局数 / `n_easy`；若 `n_easy==0` 记 0.0 使第 2 步失败）。
  - `pass_primary_pareto = step1_succ_vs_base AND step2_easy_vs_cbf_and_floor`。
- 次级参考判据（`fti_sig_vs_base`、`ms_ni_ok_vs_base` 在 JSON/报告中明确标注“次级”，**不改判主门**）：`d_fti` 95% CI 上界 `<0`；`d_ms` 95% CI 上界 `< +0.5 N`（`MS_NI_DELTA=0.5`）。另如实报告 `hard_rec`（对 baseline-hard 子集，含 Wilson 95% CI）、`switch_rate`、`median_switch_ci`、`unswitched_n`、`easy_strict_i0_protected_frac`（baseline-easy 中全程未切换或 `fsc < switch_ci` 的比例）、`d_succ_vs_timer20_95`、`d_succ_vs_cbf_t0_95`，以及参照对比 `timer20_vs_base_d_succ_95`/`d_fti_95` 与 `cbf_t0_vs_base_d_succ_95`/`d_fti_95`。
- 分层一致性（描述性，防单簇绑架）：按 `ps=1..5` 输出各层 `n`、base/CBF_t0 succ、PhaseStallGate 与 Timer20 的 succ、Δsucc vs base、ΔFTI vs base、switch_rate（本研究不设预注册簇硬门，但禁止隐瞒负增益簇）。
- 裁决汇总分支 `w_key`（对唯一候选互斥且穷尽）与 `recommended_next_stage_candidate`（仅内部后续推荐标签，**绝不自动跑新仿真、绝不碰 dev/sealed**）：
  1. `pass_primary_pareto=True` → `w_key="sparse_pareto_candidate_found"`，`recommended_next_stage_candidate="PhaseStallGate"`。
  2. 否则 `step1_succ_vs_base=True` → `w_key="succ_gain_only_easy_incomplete"`，`recommended=None`。
  3. 否则 `easy_ret >= 0.94` → `w_key="easy_protection_only_no_sig_succ_gain"`，`recommended=None`。
  4. 否则 → `w_key="none_pass_primary"`，`recommended=None`。
- 7 个强制元字段同时写入 `sg_analysis.json` 顶层与 `SG_HANDOFF_REPORT.md` 第 0 节表格：`study_type`、`seed_segment`、`dev_exposure_count`、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`。`metric_scope` 显式披露力口径差异（`oe_*` vs CBF 训练 `cfrc_ext>400N`）与旧 G1/G2/G3 退役（PT/PG 历史裁决归档不改）。

## 6. 冒烟、单测、续跑与代码防改守卫
- 纯 CPU 单测 `test_sg_unit.py`（3 组：种子硬守卫与 5-ps 各 40 分层；PhaseStallGate 的 K_MIN/W/F/Z 边界、因果窗口、不使用 succeeded 第 5 列真值、锁存不回翻、Timer20 纯 ci>=20 且不受 `gate_opts` 干扰、`disable_switch`/`force_trigger_ci` 测试参数；层级主门布尔边界含下界=0 与 easy=0.94 边界）须打印 `ALL SG UNIT TESTS PASS (3/3 groups)`；`analyze_sg_handoff.py --self-test` 须打印 `SG ANALYZE SELF-TEST PASS`（末尾显式 `return`）。流水线用 `{ $PY test_sg_unit.py && $PY analyze_sg_handoff.py --self-test; }` 防末条命令掩盖失败。
- 本地预检已完成：`py_compile` 5 个 `.py`、单测 3/3 PASS、analyze 自测 PASS、`eval_sg_handoff.py` 模块 import 成功（不启动仿真）、在 `/tmp` 临时目录用合成 200 行数据完整运行未改动的 `analyze_sg_handoff.py` 主函数（覆盖普通分支与 `sparse_pareto_candidate_found` 通过分支，验证报告 MD 与 7 元字段生成，正式目录零污染）。
- GPU 冒烟（独立写 `smoke_records.jsonl` / `smoke_meta.json`，不触碰正式 `sg_*`）：
  - 对 `(760001, ps=2)` 与 `(760900, ps=1)` 各跑正常参数完整 4 臂，执行 `check_row_integrity`（每臂 400 步/100 chunks/`nan_free`、PhaseStallGate 未切换 `traj_payload`（排除 `'arm','switched'` 两键）与 baseline 完全相等、切换前 `switch_ci` chunk 相等、Timer20 `switch_ci==20` 且前 20 chunk 与 baseline 相等）。`traj_payload` 排除 `'switched'` 是因为 baseline 为 `None` 而未切换候选为 `False`（状态标签差异非轨迹差异）。
  - `gate_opts={"disable_switch": True}` 在 `(760001, ps=2)` 跑完整 4 臂：非空断言 PhaseStallGate `switch_ci is None` 且全轨迹载荷与 baseline 完全相等（Timer20 仍按规则在 ci=20 切换并通过完整性校验）。
  - `gate_opts={"force_trigger_ci": 5}` 在 `(760001, ps=2)` 跑完整 4 臂：断言 PhaseStallGate `switch_ci==5`、`n_cbf_chunks==95`、前 5 chunk 与 baseline 相等。
  - 独立重跑 `760001` 的 `PhaseStallGate` 与 `Timer20` 单臂，断言返回 dict 与冒烟行对应 arm dict **逐字段完全相等**。
  - 全部通过打印 `SG_SMOKE_PASS (nonstop_400_steps=True, pre_switch_traj_identity=True, unswitched_I0_smoke_nonempty=True, forced_switch_path=True, timer20_ref=True, repeatable=True)`，流水线 grep 到 `SG_SMOKE_PASS` 才进入 `FORMAL`（注：`unswitched_I0_smoke_nonempty` 指冒烟 `disable_switch` 用例非空；正式段不硬设 `unswitched_n>0` 断言，如实报告实测 `unswitched_n`）。
- 防改与断点续跑守卫：
  - 正式拒绝条件：`CUBLAS_WORKSPACE_CONFIG != ":4096:8"`、`PREREG_SG.md` 不存在、`sg_analysis.json` 已存在。
  - 首次正式写 `sg_meta.json`（记录 PREREG mtime epoch、run/core/analyze sha16、`gate_constants`、种子范围、CKPT 完整 sha 等）。若 `sg_meta.json` 已存在（断点续跑），断言当前 run/core/analyze sha16 与 meta 完全一致、`gate_constants` 一致、PREREG mtime 与 meta 差 `<1e-3`（否则拒绝运行）。注意冒烟分支也会写 `smoke_meta.json`，但正式守卫只读 `sg_meta.json`，互不干扰；流水线 `run_sg_now.sh` 顶部有 `sg_analysis.json` 存在则拒绝重复运行并退出 0。
  - 续跑前 `ensure_clean_tail` 截掉无尾换行残行；逐行解析 `sg_episodes.jsonl`，对每行跑 `check_row_integrity`（坏行直接抛错不静默跳过）并断言 `ep_seed` 不重复、`assert_sg_seed` 与 `expected_ps` 匹配，收集 `done`。主循环跳过 `done` 种子，每个新种子 4 臂全部跑完且通过 `check_row_integrity` 后一次性写入，`flush()` + `os.fsync()`。
  - 正式连续跑完 200 局（无 03:00 停机限制）。若外部意外中断，直接重新执行 `bash run_sg_now.sh`（自动重过单测/冒烟后按 `done` 跳过已完成 seed 续跑）。

## 7. 冻结代码 sha256 前16（送预审后若有改动则更新本表再冻结）
| 文件 | sha256 前16 |
|---|---|
| `sg_core.py` | `cae870e80c849237` |
| `eval_sg_handoff.py` | `0ea276a180c1181b` |
| `analyze_sg_handoff.py` | `7deef849312570b4` |
| `test_sg_unit.py` | `cd3934ada0326745` |
| `run_sg_now.sh` | `334ea8b92f4c1820` |

辅助离线定参留痕（不被运行时代码 import，不进运行时哈希锁）：`gate_design_offline_check.py` sha16 `11eb9401215eaafc`，`gate_design_offline_check.json`（冻结前已生成）。

底座与 CBF ckpt：与 PG/PT 相同的 `base_policy`（sha16 `e4b391aedc33e8a9`）及 12-02 manifest 核验的 `fixed_force_penalty_seed1..5`。
