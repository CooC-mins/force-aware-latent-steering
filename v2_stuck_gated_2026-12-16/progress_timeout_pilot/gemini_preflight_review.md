VERDICT: PASS_TO_FREEZE

### Blocker
无（经逐行静态走查，5 个目标文件与底层依赖 `env_utils.py`、`src/steer_comply/{rng_sync,force_sensor,admittance_wrapper}.py`、`stable_baselines3/dsrl/dsrl.py`、`dppo/cfg/robomimic/env_meta/square.json` 全部对齐，未发现运行时崩溃或必错缺陷。`pt_core.py:29` 混合大小写常量 `UNSwitched_REF_ARM` 在 `eval_pt_handoff.py:41,217` 与 `analyze_pt_handoff.py:12,89` 中拼写一字不差；导出/导入符号、4 个核心函数实参个数顺序及 `controller_for_chunk` 二元组解包全部一致；`run_arm_episode`（`eval_pt_handoff.py:89-121`）循环内无任何 `break`/`continue`、`ObservationWrapperRobomimic.step` 仅透传 `self.env.step` 且 `square.json` 已置 `"ignore_done": true`，400 步不早停安全；`first_succ_chunk` 与 `switched` 锁存语义严格满足“首次成功赋值、进入 `ci==K` 一次性锁存且后续不翻回”；`models_base[ps]`/`models_cbf[ps]` 共享同一底座实例且 `flt.apply(a_raw, fx.read())[0]` 与 `NormalAdmittance` 返回元组匹配、每臂新建 `flt.reset()` 不耗 RNG；跨文件 `row["arms"][arm]` 与 `candidate_gate_flags` 键名、`boot_ci`/`wilson`/`idx` 维度 `(10000,200)`、`pass_succ_feas=gflags["pass_g12_full"]`、4 组 `w_key`/`WORDING` 映射及报告格式化字段全部自洽；`run_pt_now.sh` 与跑通的 `run_handoff_feas_now.sh` 风格一致，标记字符串 `PT_SMOKE_PASS`、`PT_RUN_DONE` 与 Python 输出完全匹配。）

### Major
无

### Minor
1. **`eval_pt_handoff.py:208-224` — `--smoke` 对 `760001` 硬断言的适用性与未切换路径覆盖度**：
   - 在相同 `SALT="v2_dev_eval_v1"`、`OFFSET_DX=0.01`、`K=20`、`ps=2` 下，`handoff_feas_pilot` 与 `handoff_recgate_pilot` 的 `smoke_gpu.log` 均已实证 `seed=760001` 的 `baseline` 全程失败（`base_succ=False`）且 `branch_executed=True`（K 前未成功），因此 `rows[0]["arms"]["V1"]["switched_at_K"] is True` 在当前冻结参数下必然成立，不会误报失败。同时 `EpisodeRNGSync.seed_all_for_episode` + `env.reset` 已在前两轮冒烟（`make_row` 同进程连跑逐字段相等）证明跨臂/重跑状态完全隔离。
   - **明确意见与建议**：当前 `760001` 硬断言无需阻塞冻结；但需注意历史日志显示 `760900 (ps=1)` 在 chunk 34 成功（`>= K=20`），故 `760001` 与 `760900` 上的 `V1` 都会触发切换，导致 `eval_pt_handoff.py:216-219` 的 `if not a[v]["switched_at_K"]`（I=0 未切换恒等分支）在冒烟中大概率对 `V1` 跳过。若希望冒烟非空覆盖未切换 I=0 路径且去除对历史结局的硬编码依赖，可补充一行以 `K_gate=40`（已知 `760900` 于 chunk 34 早于 40 成功）重跑的断言（若改代码须同步更新 PREREG 哈希）：
     ```python
     r_unsw = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, 760900, 1, "SMOKE_UNSW", 40)
     assert r_unsw["arms"]["V1"]["switched_at_K"] is False
     assert r_unsw["arms"]["V1"]["oe_fti"] == r_unsw["arms"]["baseline"]["oe_fti"]
     ```

2. **`run_pt_now.sh:11-18` — 花括号复合命令只检查末条退出码**：
   - 当前 `{ $PY test_pt_unit.py; $PY analyze_pt_handoff.py --self-test; }` 在 `test_pt_unit.py` 失败但 `--self-test` 成功时，`$?` 为 `0` 会放行后续流程。建议改为 `&&` 串联；另第 33 行仅在 `AN -eq 0` 时写 `DONE`：
     ```bash
     {
       $PY test_pt_unit.py && $PY analyze_pt_handoff.py --self-test
     } > unit_test_run.log 2>&1
     ```
     并在第 33 行改为 `[ "$AN" -eq 0 ] && echo "DONE" > STAGE.txt || echo "ANALYZE_FAIL" > STAGE.txt`。

3. **`PREREG_PT_HANDOFF_DRAFT.md` §3–§5 — 口径微补与冻结落地提醒**：
   - **晚成功 easy 局切换说明**：建议在 PREREG §3/§4 补一句明确口径——`easy` 按 `baseline` 100-chunk 结局定义，而 `V1` 在 `ci==20` 按自身（即 `baseline`）前 20-chunk 是否成功锁存切换，因此 `ci>=20` 才成功的晚成 `easy` 局在 `V1` 同样会触发 `switched_at_K=True`；`V4` 则按 `adm15` 前 20-chunk 结局独立锁存，与 `V1` 的 `switched_n` 可合法不同。
   - **冻结动作**：开跑前务必将 `PREREG_PT_HANDOFF_DRAFT.md` 正式定稿落盘为只读的 `PREREG_PT_HANDOFF.md`（`eval_pt_handoff.py:148` 硬断言该文件存在）；若采纳上述任一代码建议，须先重算 §5 的 sha256 前 16 位再冻结。

本次验证严格限定在全新未触碰的纯训练种子段 `763000–763199`（n=200，ps=1..5 各 40 局，`assert_pt_seed` 硬拒绝 dev `79500–79599` 与 sealed `81000–81199`，冒烟仅用 `760001/760900` 写独立 `smoke_records.jsonl`），且 `auto_run_dev=False`，严格遵守 dev/sealed 隔离与推进纪律。
