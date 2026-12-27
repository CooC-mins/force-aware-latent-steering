# PREREG：物理相位/卡阻双专家潜路由（Physical Phase/Stall-Gated Dual-Expert Latent Routing）4 臂不早停预注册

> 状态：**冻结前草稿（待 Gemini 氢冻结前代码预审通过后冻结，冻结时 chmod 444 并记录 mtime/sha16）**。正式数据文件 `pg_episodes.jsonl` 在本文件冻结前不存在。
> 背景与纪律：用户 2026-12-27 00:05 拍板批准本 4 臂方案并指示“没有 3 点限制，效率至上，连着跑”。本研究为纯训练/零暴露新段内部机制验证，**不使用 dev `79500–79599`、不使用 sealed `81000–81199`**，也不触碰旧 PT 段 `763000–763199` 重报。

## 1. 假设与机制动机（可证伪陈述）
- 机制假说（Phase-Dependent Steering Conflict）：在同一冻结扩散先验（`base_policy`）下，力惩罚微调策略（CBF）在接触/解卡阶段有更强恢复与更低接触力负荷能力，但从 `t=0` 启用会在自由空间抓取/对准/进近阶段干扰名义轨迹；名义 DSRL 策略（baseline）前段精准，但遇到偏移卡阻时恢复弱。
- 已有证据边界：两轮学习的 `p_fail` 分类器门（正向与反向）均 `none_pass`；PT `K=20` 进度超时在 `ci=20` 切换前 200 局 0 局成功、切换率 100%，退化为定时切换；旧 `cbff_system_compare` 采用成功早停（`if succeeded: break`），其 FTI/easy_ret 与本协议不可跨协议直接比较。
- 本实验可证伪预测：零学习、纯物理量触发的 `ContactGate`（接触相位门）或 `StallGate`（力-停滞卡阻门）在同批、同为 100-chunk 不早停协议下，能够在 `easy_ret` 显著优于 `CBF_t0` 的同时实现相对 `baseline` 的显著总成功率增益（层级固定顺序主门，见 §4）。

## 2. 种子段、环境与共享底座（G4 硬约束）
- 任务：`NutAssemblySquare`（robomimic `square`，`cfg/robomimic/dsrl_square.yaml`），横向偏移 `qpos[NUT_ADR=9] += 0.01`（+10mm），`SALT="v2_dev_eval_v1"`。
- 全新种子段：**`763200–763399`（`PG_N=200`）**，`policy_seed = POLICY_SEEDS[(seed - 763200) % 5]`（`POLICY_SEEDS=[1,2,3,4,5]`），每个 `ps` 恰好 40 局。开写代码前已全库扫描 `.jsonl` 的 `ep_seed`，与本段重叠数 **0**。
- 硬守卫 `assert_pg_seed`：硬拒绝 `[79500,79599]`（dev）、`[81000,81199]`（sealed）以及 `[763200,763400)` 之外任何种子（正式循环每 seed 调用，且 `expected_ps` 内再次调用）。冒烟只用 `760001(ps=2)`、`760900(ps=1)` 并写入独立的 `smoke_records.jsonl`。
- 底座：5 个 baseline ckpt 与 5 个 CBF ckpt（来自 `formal_reeval_96w_2026-12-02/manifest.json` 的 `fixed_force_penalty_seed{1..5}`，加载前逐文件核验完整 sha256）均通过 `DSRL.load(..., custom_objects={"diffusion_policy": base_policy})` 注入**同一个 `load_base_policy(cfg)` 实例**，运行时断言 `models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy`。底座 ckpt 路径取 `cfg.base_policy_path`，sha256 写入 `pg_meta.json` 并在报告中披露其前 16 位。
- 确定性：正式强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `torch.use_deterministic_algorithms(True)`（cudnn deterministic=True、benchmark=False）；同进程按 `ARMS` 固定顺序串行跑 4 臂，每臂开头 `EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)` 重置全部 RNG、`env.reset` 后施加 `+0.01` 偏移并 `sim.forward()`、再 `env.step(np.zeros(7))[0]` 取初始观测（与 PT 完全一致的初始化流程）。

## 3. 四臂定义与因果物理门规则（100 chunks = 400 env steps 不早停）
通用循环：`for ci in range(100)` 内**无任何 `break` 或 `continue`**；每臂动作为 `model.predict_diffused(obs_b, deterministic=False)` 输出的 `ACT=4` 步（chunk  reshape），**四臂全程均不套任何导纳滤波器（无 adm15）**，直接 `env.step(a_raw)`。`success` 为全程 `info["is_success"]` OR 锁存；`first_succ_chunk` 为首次 `is_success` 的 0 索引 chunk 号（若无则 None）；`oe_fti` 为全 400 步 `oe_sum_pegenv*DT` 累加（`DT=0.05`），`oe_ms_peak` 为全 400 步 `oe_ms` 最大值。

- `baseline`（参照臂）：全程使用 `models_base[ps]`，不切换（记录 `switched=None, switch_ci=None, n_cbf_chunks=0`）。
- `CBF_t0`（同批不早停头对头参照臂）：从 `ci=0` 起全程使用 `models_cbf[ps]`，不切换（记录 `switched=None, switch_ci=None, n_cbf_chunks=100`）。**本臂不是候选，仅作头对头配对参照。**
- `ContactGate`（候选 1，接触相位门）与 `StallGate`（候选 2，力-停滞卡阻门）：
  - 每臂前段走 `models_base[ps]`；在每 chunk 的**动作生成之前**调用纯函数 `update_switched(arm, ci, chunks_log, switched, None)` 更新锁存 `switched`，一旦为 True **永不回翻**（即使后续力消失或进度恢复也不切回 baseline）。`use_cbf = use_cbf_for_arm(arm, switched)`，一旦 `use_cbf=True` 当 chunk 起全部改用 `models_cbf[ps]`。
  - `chunks_log` 元素为 `[ci, eef_z_round6, disp_mm_round4, f_mean_round4, succeeded_bool]`，其中 `f_mean = (该 chunk 4 步 oe_sum_pegenv 之和)/4`（单位 N），`disp_mm = ||p_end - p_start|| / ACT * 1000`（`p = sim.data.site_xpos[eef_site_id]`，单位 mm/step）。**门判定读取的就是这个已落盘格式的 `chunks_log`**（含 4 位小数舍入值），保证任何人仅凭落盘 JSONL 就能离线精确复算每一局的触发时刻。
  - `ContactGate` 触发条件：`ci >= K_MIN_CONTACT(=8)` 且 `len(chunks_log) >= W_CONTACT(=2)` 且最近 `2` 个已完成 chunk 的平均 `f_mean >= F_CONTACT(=0.8 N)`。**无固定 K 兜底**（纯接触相位触发，若始终无接触则全程不切换并保持 baseline）。
  - `StallGate` 触发条件（满足其一）：`ci >= K_FALLBACK_STALL(=50)` 兜底超时；或 `ci >= K_MIN_STALL(=20)` 且 `len(chunks_log) >= W_STALL(=3)` 且最近 `3` 个已完成 chunk 平均 `f_mean >= F_STALL(=2.0 N)` 且平均 `disp_mm < D_STALL(=0.5 mm/step)`。
  - 触发条件**不使用 `is_success` / `succeeded` 真值**（仅使用 `ci`、历史 `f_mean`、`disp_mm`），无学习分类器，无 `w` 空间插值混合，无在线随机潜搜索（动作仅来自已训练 actor 的 `predict_diffused`）。
  - 记录 `switch_ci` = 首次以 CBF 执行的 chunk 索引（未切换为 `None`）。完整性恒等式：未切换时 `n_cbf_chunks==0` 且整段轨迹与 baseline 完全一致（`I=0`）；切换时 `0 <= switch_ci < 100`、`n_cbf_chunks == 100 - switch_ci` 且 `chunks[:switch_ci]` 与 `baseline.chunks[:switch_ci]` 逐项完全相等。正式与冒烟均强制断言上述恒等式成立。

## 4. 预注册统计分析与主/次判据（先写死后跑数）
- 样本：`n=200` 全部跑满方进正式分析（`analyze_pg_handoff.py` 断言 200 行、seed 集合恰为 `763200–763399`、`policy_seed == expected_ps(ep_seed)`、PREREG mtime 与 `pg_meta.json` 一致且当前三脚本 sha16 与 meta 一致、复算 `switch_ci` 全部一致、I=0 违例 0）。不满足则报错退出、不写 `pg_analysis.json`（原子完成判断由流水线先检查 `PG_RUN_DONE` 再跑分析保证）。
- 配对 Bootstrap：`B=10000`，主重采样索引 `idx` 由 `np.random.default_rng(20261227)` 生成形状 `(10000, 200)`，全部全样本指标共享同一组 `idx`（跨臂/跨指标同步抽样保持配对性）。
- 描述指标（全部报告，不做选择性隐藏）：四臂 `succ_total`、相对 baseline 成功子集（baseline-easy，`n_easy`）的 `easy_ret`（含 Wilson 95% CI）与相对 baseline 失败子集（baseline-hard，`n_hard`）的 `hard_rec`（含 Wilson 95% CI）、FTI/MS 均值、各候选 `switch_rate`、`median_switch_ci`、`unswitched_n`、`easy_strict_i0_protected_frac`（baseline-easy 中在切换前已成功或全程未切换的比例）。`CBF_t0` 相对 baseline 的 `d_succ` 与 `d_fti` 同时报普通 95% 与 Bonf97.5% CI。
- **候选主门（固定顺序层级检验 fixed-sequence gatekeeping，家族错误率 FWER α=0.05）**：
  - 对每个候选分别计算：① `Δsucc_v_base`（候选 success − baseline success 的配对均值）的 **Bonferroni M=2（2 个候选）97.5% CI**（分位 `1.25%` 与 `98.75%`），下界记 `d_succ_vs_base_bonf975[1]`；② 在固定的观测 `baseline-easy` 子集上，`d_easy_v_cbf = (候选 success − CBF_t0 success)[easy]` 的配对均值 **Bonferroni M=2 97.5% CI**（用 `np.random.default_rng(20261228)` 生成的 `(10000, n_easy)` 独立重采样索引在 `n_easy` 子集上重采样，该 CI 条件于观测到的 baseline-easy 集合），下界记 `d_easy_ret_vs_cbf_t0_on_base_easy_bonf975[1]`。`easy_ret` 点值 = `候选成功且 baseline 成功` 局数 / `n_easy`（若无 easy 局则记 0.0 并导致第 2 步失败）。
  - **第 1 步 `step1_succ_vs_base`**：`d_succ_vs_base_bonf975` 区间下界 `> 0`。
  - **第 2 步 `step2_easy_vs_cbf_and_floor`**：在第 1 步通过的前提下判定 `d_easy_ret_vs_cbf_t0_on_base_easy_bonf975` 下界 `> 0` **且** `easy_ret >= 0.94`（`EASY_RET_FLOOR=0.94`）。
  - **`pass_primary_pareto = step1_succ_vs_base AND step2_easy_vs_cbf_and_floor`**（fixed-sequence 保证在 Step1 空假设下 Step2 不会被误检放大 FWER）。
- 次级参考判据（不改判主门，如实报告）：`fti_sig_vs_base`（`d_fti` Bonf97.5% CI 上界 `<0`）、`ms_ni_ok_vs_base`（`d_ms` Bonf97.5% CI 上界 `< +0.5 N`，`MS_NI_DELTA=0.5`）。`d_FTI`/`d_MS` 同时报告点均值、Bonf97.5% CI 与普通 95% CI；`d_succ` 另报普通 95% CI 与对 `CBF_t0` 的 `d_succ` 95% CI。
- 分层一致性（描述性，防单簇绑架）：按 `ps=1..5` 输出各层 `n`、base/CBF_t0 succ、两候选 succ、Δsucc vs base、ΔFTI vs base、switch_rate，写入 `per_policy_seed` 并在报告第 3 节列出（本研究不设预注册簇硬门，但禁止隐瞒负增益簇）。
- 裁决汇总分支 `w_key`（互斥且穷尽）与 `recommended_next_stage_candidate`（仅内部后续优先级推荐，**绝不自动跑新仿真、绝不碰 dev/sealed**）：
  1. `pareto_ok_candidates`（`pass_primary_pareto` 的候选）非空 → `w_key="pareto_dominant_candidate_found"`，在 `pareto_ok` 内按 `(succ_total, easy_ret, -fti_mean)` 字典序取最大者作 `recommended_next_stage_candidate`。
  2. 否则若 `step1_succ_vs_base=True` 但未过主门的候选非空 → `w_key="succ_gain_only_pareto_incomplete"`，`recommended=None`。
  3. 否则若存在 `easy_ret >= 0.94`（且未过 Step1）候选 → `w_key="easy_protection_only_no_sig_succ_gain"`，`recommended=None`。
  4. 否则 → `w_key="none_pass_primary"`，`recommended=None`。
- 7 个强制元字段同时写入 `pg_analysis.json` 顶层与 `PG_HANDOFF_REPORT.md` 第 0 节表格：`study_type`、`seed_segment`、`dev_exposure_count`、`determinism_mode`、`code_and_ckpt_sha256_16`、`metric_scope`、`falsification_rule`。`metric_scope` 中显式披露：`oe_*` 评测力口径与 CBF 训练期 `cfrc_ext>400N` 奖励口径不同；本研究不再使用旧 Claude G1/G2/G3 门（旧 PT 段 `g12_full_pass_g3_fail` 历史裁决保持归档不改）。

## 5. 冒烟、单测、续跑与代码防改守卫
- 纯 CPU 单测 `test_pg_unit.py`（3 组：种子硬守卫与 5-ps 各 40 分层；Contact/Stall 边界阈值、因果窗口、锁存不回翻、`disable_switch`/`force_trigger_ci` 测试参数；层级主门布尔边界）须打印 `ALL PG UNIT TESTS PASS (3/3 groups)`；`analyze_pg_handoff.py --self-test` 须打印 `PG ANALYZE SELF-TEST PASS`。流水线用 `{ $PY test_pg_unit.py && $PY analyze_pg_handoff.py --self-test; }` 防末条命令掩盖失败。
- GPU 冒烟（独立写 `smoke_records.jsonl`，不触碰 `pg_episodes.jsonl` / `pg_meta.json`）：
  - 对 `(760001, ps=2)` 与 `(760900, ps=1)` 各跑正常参数完整 4 臂，断言 `check_row_integrity`（每臂 400 步/100 chunks/`nan_free`/`len(chunks)==100`、候选 `switched` 与 `switch_ci` 布尔一致性、未切换 `traj_payload` 与 baseline 完全相等、切换时 `n_cbf_chunks==100-switch_ci` 且前 `switch_ci` 个 chunk 与 baseline 完全相等）。注：`traj_payload` 定义为排除 `('arm', 'switched')` 两键后的字典（因为 baseline 记录 `switched=None` 而未切换候选记录 `switched=False`，二者是状态标签差异而非轨迹差异；`switch_ci=None` 与 `n_cbf_chunks=0` 仍保留在校验字段内）。
  - 用 `gate_opts={"disable_switch": True}` 在 `(760001, ps=2)` 跑一次完整 4 臂，非空断言两候选 `switch_ci is None` 且全轨迹载荷与 baseline 完全相等（覆盖纯未切换 I=0 分支）。
  - 用 `gate_opts={"force_trigger_ci": 5}` 在 `(760001, ps=2)` 跑一次完整 4 臂，断言两候选 `switch_ci == 5`、`n_cbf_chunks == 95` 且前 5 个 chunk 与 baseline 完全相等（覆盖固定路径强制切换分支）。
  - 独立重跑 `760001` 的 `ContactGate` 与 `StallGate` 单臂，断言返回 dict 与冒烟行对应 arm dict **逐字段完全相等**。
  - 全部通过打印 `PG_SMOKE_PASS`（含标志子串），流水线 grep 到该标志才进入 `FORMAL`。
- 防改与断点续跑守卫：
  - 正式拒绝条件：`CUBLAS_WORKSPACE_CONFIG != ":4096:8"`、`PREREG_PG_HANDOFF.md` 不存在、`pg_analysis.json` 已存在。
  - 首次正式写 `pg_meta.json`（记录 PREREG mtime epoch、run/core/analyze sha16、`gate_constants`、种子范围、CKPT sha 等）。若 `pg_meta.json` 已存在（断点续跑），断言当前 run/core/analyze sha16 与 meta 完全一致、`gate_constants` 一致、PREREG mtime 与 meta 差 `<1e-3`（否则拒绝运行）。
  - 续跑前 `ensure_clean_tail` 截掉因硬中断可能产生的无尾换行残行；逐行解析 `pg_episodes.jsonl`，对每行先跑 `check_row_integrity`（坏行直接抛错不静默跳过）并断言 `ep_seed` 不重复，收集 `done` 种子集。主循环跳过 `done` 中种子，每个新种子 4 臂全部跑完且通过 `check_row_integrity` 后一次性 `write(json.dumps(row)+"\n")`，`flush()` + `os.fsync()` 落盘，保证已落盘每一行都是完整同进程配对的 4 臂行。
  - 用户已确认今晚无 03:00 停机限制，正式连续跑完 200 局；若外部意外中断，直接重新执行 `bash run_pg_now.sh`（会自动重过单测/冒烟后按 `done` 跳过已完成 seed 续跑，且 `pg_analysis.json` 存在时拒绝重复跑）。

## 6. 冻结代码 sha256 前16（送预审后若有改动则更新本表再冻结）
| 文件 | sha256 前16 |
|---|---|
| `gate_core.py` | `fdeb47f9d2bdc4dc` |
| `eval_pg_handoff.py` | `e389b3fafa6e3ee8` |
| `analyze_pg_handoff.py` | `b3ca7e4c5b79650b` |
| `test_pg_unit.py` | `fe47032b23857512` |
| `run_pg_now.sh` | `39a49d780c7a7dad` |

底座与 CBF ckpt：与 `progress_timeout_pilot/pt_meta.json` 相同的 `base_policy`（sha16 `e4b391aedc33e8a9`）及 12-02 manifest 核验的 `fixed_force_penalty_seed1..5`。
