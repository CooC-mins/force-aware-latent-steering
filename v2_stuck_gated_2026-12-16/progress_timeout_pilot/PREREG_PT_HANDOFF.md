# PREREG（已正式冻结于 2026-12-26 18:19:33，只读）：Progress-Timeout Dual-Mode Handoff 纯训练 4 臂闭环预注册

> 状态：**正式冻结（2026-12-26 18:19:33，UTC+8）**；冻结前已断言 `pt_episodes.jsonl`、`pt_meta.json`、`pt_analysis.json` 均不存在（正式数据 0）。正式开跑前已通过 Gemini 氢静态代码预审（2026-12-26 18:19，耗时 207s，1 次调用，`VERDICT: PASS_TO_FREEZE`，Blocker=0、Major=0；终审 4 条 Minor 加固已落地并复测单测/自测，见 `gemini_preflight_review.md`）。
> 冻结后纪律：`PREREG_PT_HANDOFF.md` 只读不编辑（chmod 444）；`eval_pt_handoff.py` 在首次正式运行时记录 `prereg_mtime_epoch`，断点续跑断言 mtime 变化 `<1e-3s`；`analyze_pt_handoff.py` 断言 PREREG mtime 不变且 run/core/analyze 的 sha16 与 `pt_meta.json` 完全一致。

## 1. 立项依据、候选机制与阶段定位（纯训练阶段，不冒充 dev 或封箱）
- 背景：两轮使用冻结分类器 `gate_clf`（`p_fail>=0.7` 或 `p_fail<=0.5/0.6`）门控 CBF 潜 actor 交接的纯训练 pilot 均判 `none_pass`。分类器 `p_fail` 对“CBF 能否救活”预测弱且跨批不稳定，门控反而筛掉可恢复 hard。相反，**无分类器的固定 K=20 进度超时交接**（K 前走标称策略、到 K 未成功则切到 CBF 微调训好的潜 actor 注入同一冻结底座扩散模型）在 Batch 1（n=120，事后 τ=0）与 Batch 2（n=150，预注册描述对照 `cf_U_CBF`）中点估计一致：`hard_rec` 0.361/0.293（均≥0.25）、`easy_ret` 0.929/0.954（均≥0.92）、`succ` 比 baseline 高 +5.83/+4.67pp。代码核查 `train_dsrl_cbf.py` 确认 CBF 训练只有 `ActionChunkWrapper` + `CBFRewardWrapper`，**无 `NormalAdmittance` 滤波器**，解释了推理强加 adm15 到 CBF 动作上的滤波失配（两轮 `U_CBF_ADM` 的 easy_ret 均卡在 0.917）。
- **名称与叙事诚实性**：命名 **Progress-Timeout Dual-Mode Handoff（进度超时双模态潜交接）**，明确定位为“基于固定进度时间边界的快慢双模态交接”，**不**把 K=20 包装成物理卡阻检测器（K 前已成功局不切换是额外保护）。K=20 明文继承自既有 `gate_clf`/两轮 pilot 固定边界，**严禁在新段扫描或调整 K**。
- **G4 与止损纪律**：底座扩散模型实例完全共享（启动断言 `models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy` 为 True，记录底座文件 sha256）；仅切换产生 28D 潜变量 `w_k` 的 steering actor。无在线随机 `N(0,I)`/OU 搜索（符合 Stage 1b 止损），无 `gate_clf` 依赖（本实验连分类器都不加载）。

## 2. 冻结种子段与隔离
- 验证段：`763000–763199`（**n=200**，纯训练种子段；`expected_ps` 为 `POLICY_SEEDS[(seed-763000)%5]`，ps=1..5 各 **40** 局），`offset_dx=0.01`（+10mm，对齐导师 §2.4 偏移口径）。
- 隔离核验：扫描全库 json/jsonl 中 `"ep_seed"`/`"seed"` 字段在 `[762800,763300]` 命中 **0**；Step2 全部快照 pkl 种子最大 760687，与本段重叠 **0**；与分类器训练集 `760000–760499`、pilot 1 `760500–760619`、pilot 2 `760702–760851`、冒烟种子 `760001/760700/760701/760900–760902` 全部零重叠。
- `assert_pt_seed` 硬拒绝段外种子及 dev `79500–79599`、sealed `81000–81199`；段外种子只允许在 `--smoke` 模式通过固定冒烟种子 `760001`(ps=2) 和 `760900`(ps=1) 调用，正式循环逐行先过 `assert_pt_seed`。

## 3. 四臂闭环控制律、100-chunk 不早停协议与 RNG 配对
- **统一 100-chunk 不早停协议**：`MAX_CHUNKS=100`（400 个底层 env step），任何臂均**不因 `succeeded` 或 `_d` 提前 break**；`n_chunks==100`、`n_steps==400` 在代码与离线分析中双重断言。`success` 定义为 100 chunks 内 `info_i["is_success"]` 的**累计 OR 锁存**（首次成功 chunk 记为 `first_succ_chunk`）；`oe_fti` 与 `oe_ms_peak` 在固定全程 400 步上累计（`oe_sum_pegenv*DT` 与 `oe_ms` 最大值，post-step `EnvForceExtractor` 口径），固定窗口彻底消除时长混杂。本轮刻意统一改用导师 §2.2 的 100-chunk 不早停口径，避免封箱前再换口径；与历史早停 pilot 的数字只做定性参照、不做直接配对比较。
- **初始状态与随机流**：每臂开头调用 `EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)`（`SALT="v2_dev_eval_v1"`，内部重置 `random/np/torch` 种子并 `env.reset(seed=eval_ep_seed)`），随后统一执行 `qpos[NUT_ADR=9] += 0.01`、`sim.forward()`、`env.step(np.zeros(7))`。`NormalAdmittance(f_th=15)` **每臂新建实例并 `flt.reset()`**（无跨臂共享可变状态）。四臂按固定顺序 `ARMS = ["baseline", "adm15", "V1", "V4"]` 同进程串行执行，环境 `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`。
- **四臂精确控制律**（`controller_for_chunk` 纯函数定义，单测覆盖边界）：
  - `baseline`：全程 `models_base[ps].predict_diffused` 原生动作，不套导纳。
  - `adm15`：全程 `models_base[ps].predict_diffused` + `flt.apply`（真 `t=0` 全程 adm15 臂，用于 G1 `adm15+0.05` 原项）。
  - `V1`：在 `ci==K`（20，即第 21 个 chunk 顶部）一次性锁存 `switched = not succeeded`（`succeeded` 为前 20 chunk 累计 is_success）；`ci<K` 时 `switched=False` 走 `models_base` 无导纳；`ci>=K` 且 `switched=True` 走 `models_cbf` 原生动作（不加 adm），`switched=False` 继续走 `models_base` 无导纳。
  - **晚成功 easy 局口径说明**：`easy` 集合按 `baseline` 臂 100-chunk 全程结局定义；而 `V1` 按自身（前 20 chunk 同 baseline）在 `ci==20` 时是否已成功锁存，因此**前 20 chunk 未成功、20 之后才首次成功的晚成 easy 局在 `V1` 中同样会切换**；`V4` 按自身（前 20 chunk 为 adm15 控制律）的 `succeeded` 独立锁存，故 `V1` 与 `V4` 的 `switched_n` 合法不同。
  - `V4`：切换前（`ci<K`）或 `switched=False` 时走 `models_base + flt.apply`（adm15）；在 `ci==K` 一次性锁存 `switched = not succeeded`，`switched=True` 时 `ci>=K` 走 `models_cbf` 原生动作（不加 adm）。锁存后即使后续成功也不切回，直到 100 chunks 末。
- **精确 I=0 恒等与 CRN 性质**：由于每臂独立同 `seed_all_for_episode` 重置 RNG 且模型调用次数在切换前一致，未切换的 `V1` 与 `baseline` 在全部 100 chunks 逐位一致；未切换的 `V4` 与 `adm15` 在全部 100 chunks 逐位一致（包括 `flt.y_state` 演化）。`analyze` 对每条 `switched_at_K=False` 记录核验 `success/oe_fti/oe_ms_peak` 三字段与对应参照臂完全相等并断言违例数为 **0**。

## 4. 预注册指标、门与推进规则（先于数据冻结）
- `easy` = 本批 `baseline` 臂成功的种子子集，`hard` = `baseline` 臂失败子集。配对 bootstrap：`B=10000, boot_seed=20261227`，共享同一 `idx`（形状 `(10000,200)`）作用于所有 4 臂差值（按 seed 行同进退）。主候选 `CANDIDATES = ["V1","V4"]`，`M_CAND=2`。
- 相对 `baseline` 的配对指标：`d_succ`（95% CI 参考）、`d_fti` 与 `d_ms_peak`（主报 **Bonferroni M=2 97.5% CI `[1.25%, 98.75%]`**，另报普通 95% CI）；`hard_rec_e2e`（附 Wilson 95% CI）、`easy_ret`、`succ_total`（附对 `adm15` 点差与 95% CI）。另在 `arms` 汇总表报告 4 臂各自 `fti_mean`、`ms_peak_mean` 等作完整对照。
- **完整 G1+G2 布尔 `pass_g12_full`** := `easy_ret >= 0.92` 且 `succ_v >= base_succ + 0.02 - 1e-12`（G1 基础项）且 `succ_v >= adm15_succ + 0.05 - 1e-12`（真全程 adm15 原项，不再推迟）且 `hard_rec_e2e >= 0.25`（G2）。
- **`pass_full_feas`** := `pass_g12_full` 且 `d_fti` Bonf 97.5% CI 上界 `< 0` 且 `d_ms_peak` Bonf 97.5% CI 上界 `< 0`（对齐导师 G3 双力 CI 原门并加更严的 M=2 Bonf）。`pass_succ_feas` 字段在报告中显式定义为 `pass_g12_full` 的别名（保持与既往报告字段兼容但语义写明为完整 G1+G2）。
- **推进规则（严格防自动碰 dev）**：
  - `selected_for_dev_candidate` **仅从 `pass_full_feas=True` 候选集合 `full_ok` 中产生**（按 `(hard_rec_e2e, easy_ret)` 最大取唯一），对应 `w_key="has_full_candidate"`；即便如此，`auto_run_dev=False`，仍须**用户单独批准并另写 dev PREREG** 才可跑一次 dev `79500–79599`；sealed `81000–81199` 须 dev 四门全过且用户再次批准才可碰。
  - 若无 `full_ok` 但有候选过 `pass_g12_full`（`g12_full_only` 非空）：`selected=None`，`w_key="g12_full_pass_g3_fail"`——如实报告候选已同时过完整 G1（含 adm15+0.05）与 G2、仅卡在 G3 双力 CI，供用户/导师决定是否修订 G3 口径；按纪律不自动进 dev。
  - 若无 `pass_g12_full` 但有候选过 `g1_basic_ok & g2_ok`：`w_key="only_basic_g12_pass"`，`selected=None`；其余为 `none_pass`。后三类均不授予 dev 资格，不在 `763000–763199` 同批数据上改 K/改定义后当确证重报。

## 5. 冒烟、测试、防错守卫与冻结代码指纹
- 本地已通过 `py_compile`、纯 CPU 单测（3/3 组）、`analyze --self-test` 和模块 import 测试；正式开跑前须经 Gemini 氢静态代码预审通过。
- `--smoke`（独立 `smoke_records.jsonl` 以 `"w"` 覆盖写）：对 `(760001, ps=2)` 与 `(760900, ps=1)` 各跑完整 4 臂（100-chunk 不早停），断言：① 每臂 `n_steps==400 & n_chunks==100 & nan_free`；② `V1` 与 `baseline`、`V4` 与 `adm15` 的 `preK_fti` 与 `preK_ms` 精确相等；③ 任一未切换候选整段 `oe_fti/oe_ms_peak/success` 与参照臂完全相等（I=0）；④ `rows[0]`（760001, ps=2）的 `V1.switched_at_K is True`；④b **非空覆盖未切换 I=0**：取 `rows[1]` 实测 `baseline.first_succ_chunk`（断言非 None 且 <95）+1 作为纯软件测试用 K（不改候选 K=20，仅用于冒烟函数分支测试）再跑一次 `run_seed_row`，断言 `V1.switched_at_K is False` 且 `V1` 的 `oe_fti/oe_ms_peak` 与 `baseline` 精确相等；⑤ 用单臂函数独立重跑 `760001` 的 `V1` 与 `V4` 整条 100-chunk 轨迹，断言返回 dict **逐字段完全相等**（arm 返回 dict 不含时间字段）。全部通过打印 `PT_SMOKE_PASS`。
- 防错守卫：正式要求 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、PREREG 文件存在、`pt_analysis.json` 不存在；`pt_meta.json` 存在时断言 run/core/analyze sha 一致且 PREREG mtime 不变后按 `ep_seed` 断点续跑（每行 4 臂齐后才一次性 append 并 flush，中断只会重跑未完成该 seed 的 4 臂）；analyze 核对 PREREG mtime、meta 与当前文件 sha、400 步计数、无 NaN、I=0 违例 0。
- 正式报告 7 个强制元字段齐全；ledger 登记由 Kimi 后续用 `ledger/build_ledger.py` 统一维护。

### 代码 sha256 前16（冻结前实测核验）
| 文件 | sha256 前16 |
|---|---|
| `eval_pt_handoff.py` | `46f282ba048f4a8c` |
| `pt_core.py` | `480277b6f3447d6f` |
| `analyze_pt_handoff.py` | `4bbeecb1f7becbf9` |
| `test_pt_unit.py` | `f12c5837b7e0eb9d` |
