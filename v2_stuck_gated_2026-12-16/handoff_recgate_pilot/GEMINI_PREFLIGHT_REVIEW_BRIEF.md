# Gemini 氢正式开跑前强制代码+协议预审请求（只读 plan 模式，严禁改文件、严禁跑 GPU、严禁碰 jsonl 仿真半成品）

用户新立硬纪律：任何正式实验开跑前必须经 Gemini 氢静态代码审核，减少因低级代码笔误浪费数小时 GPU。本目录 `eval_recgate.py` 尚未跑过 GPU，PREREG 目前仅为草稿（`PREREG_RECGATE_FEAS_DRAFT.md`，未冻结），本预审发生在 PREREG 冻结前。

## 背景与目标（一句话）
上一轮 pilot 用冻结 baseline 失败分类器 `p_fail>=0.7` 门控 CBF 潜 actor 交接（从 K=20 快照切 CBF actor 注入共享冻结扩散底座），在 120 个纯训练种子上 `none_pass`（门内标记 hard 转化仅 16.7%，而未标记 hard raw 转化 55.6%，p_fail 与恢复率负相关 ρ=-0.408）。本轮改为**可恢复性导向低 p_fail 门控**（`p_fail <= t_v`），阈值仅从旧训练段 120 行按确定性规则离线冻结（`gate_thresholds.json` sha16 `9223b8c10a846550`，t_cbf=0.50, t_adm=0.60），在**全新未触碰纯训练种子 `760702–760851`（n=150，ps 各 30，+10mm）**上做预注册快照分支反事实验证。严格只跑纯训练段，dev `79500–79599` 与 sealed `81000–81199` 零触碰；只有 `pass_full_feas` 过线才有 dev 申请资格且仍需用户单独批准。

## 请只读审查以下文件（绝对路径，全部在本目录 `/data/coding/dsrl/v2_stuck_gated_2026-12-16/handoff_recgate_pilot/`）
1. `PREREG_RECGATE_FEAS_DRAFT.md`（预注册草稿：门规则、反事实公式、两级门、推进纪律）
2. `recgate_core.py`（常量、种子守卫、`compute_flags`、`assemble_counterfactual`、`feas_gate_flags`）
3. `eval_recgate.py`（GPU 仿真主脚本，未跑过，重点审查对象）
4. `analyze_recgate.py`（离线统计、两级门、bootstrap CI 与报告生成）
5. `test_recgate_unit.py` 与 `select_gate_thresholds.py`
6. 对照参考（如需要可只读抽查几行以确认接口一致）：
   - 上一轮已真实跑通 120/120 的脚本：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/handoff_feas_pilot/eval_handoff_feas.py`（可对比 `run_baseline_capture`、`run_branch_from_snap`、`make_row` 和 main 环境初始化、模型加载是否完整一致）
   - `NormalAdmittance.apply` 定义：`/data/coding/dsrl/src/steer_comply/` 下对应文件（确认 `flt.apply(a_raw, fx.read())[0]` 用法正确）
   - 快照函数：`/data/coding/dsrl/src/steer_comply/snapshot_bank.py`（确认传底层 `e` 的必要性与 `obs_fn` 一致性）
   - **严禁读 `feas_branches.jsonl` 大文件内容做新调参**（你已知道上面给出的汇总数字即可）。

## 重点必查项（请像编译器+仿真器一样逐行静态走查）
1. **运行时 NameError/KeyError/TypeError/解包错误**：变量定义顺序（例如 `CKPTS_BASE`、`branch_seed`、`pre_fti` 等）、函数签名与调用实参个数顺序、`specs` 元组长度与解包、字典键名读写两端完全一致（特别是 `row["handoff_R_CBF"]`、`row["flagged_R_CBF"]`、`branch_CBF_raw` 等键在 `eval` 写入和 `analyze` 读取是否一字不差；`branch` dict 的 `pre_fti/pre_ms/branch_fti/branch_ms` 键与 `assemble_counterfactual` 期望键是否一致）。
2. **底层 env 与模型对象正确性**：`e` 是否由 `env` 逐层 `.env` 解包得到并正确传给 `capture_stuck_snapshot(e, ...)` 与 `restore_stuck_snapshot(e, ...)`；`models_base[ps]` vs `models_cbf[ps]` 在 baseline 与三条分支中的选择是否严格符合 PREREG（`B_ADM_K` 应使用 `models_base[ps]`，`CBF`/`CBF_ADM` 使用 `models_cbf[ps]`）；`CKPTS_BASE` 5 个相对路径相对 `os.chdir("/data/coding/dsrl")` 是否拼写正确。
3. **协议与因果一致性**：`pre_fti`/`pre_ms` 是否真是 K=20 前（`ci==K_gate-1`）的因果量；若某局在 K 前成功（`branch_executed=False`），`make_row` 的所有 `handoff_*`/`cf_U_*` 是否都精确等于 baseline（无 `None` 解引用）；`force_pfail` 是否只在 `--smoke` 传入、正式循环绝不可能非 None；共享 `branch_seed` 是否让 3 条分支扩散随机流严格配对（检查分支间有没有别的全局 RNG 抽取破坏配对——例如 `NormalAdmittance` 或 `predict_diffused` 内部除了显式 manual_seed 外的 RNG 行为是否与上轮跑通脚本一致）。
4. **冒烟断言是否会误报失败或漏测**：3 条 smoke `specs` 中 `force_pfail=0.99`、`p_mid`、`0.01` 的预期 flag 计算是否与 `compute_flags` 完全一致；第 2 行重跑整行相等断言里 `elapsed_s` 排除方式是否正确；`seed=760900` 和 `760001` 在上轮冒烟已证实 `branch_executed=True`，检查 `ps` 传参是否一致（上轮 760001 用 ps=2、760900 用 ps=1）。
5. **断点续跑与自锁守卫**：`done` 读取、meta 断言、PREREG mtime 检查、`recgate_feas_analysis.json` 拒绝重跑守卫是否逻辑自洽（有没有首次正常运行时反而误触断言的情况？例如 `analyze` 断言 `meta["analyze_sha256_16"] == sha16(analyze_recgate.py)` 在 meta 写入时用的是同一 sha 变量吗？）。
6. **统计与报告公式**：`analyze` 中 `fl_hard_n`、`marked_hard_conv` 是否按变体各自的 flag 计算（上轮两变体共享 flag，本轮两变体阈值不同不能共享！）；`pass_g12`/`pass_full` 的 CI 切片 `dfti_bonf[1:]` 传给 `feas_gate_flags` 是否为二元 `[lo, hi]`；bootstrap `idx` 维度和 `boot_ci` 计算是否正确；7 个强制元字段是否齐全；报告 MD 字符串格式化有没有键名或格式说明符错误（如 `%` 或 `{}` 不匹配）。
7. **协议设计层面的评审**：`p_fail <= t`（t_cbf=0.5, t_adm=0.6）门控物理叙事是否自洽；在快照反事实里对未标记局直接取 baseline 而标记局取分支、但**标记规则与 p_fail 有关且两条变体共享同一份 baseline 轨迹**，这种配对反事实是否无偏代表“同 seed 闭环门控策略”？还有没有需要预注册里补一句话澄清的混淆点（可在不改判据的前提下补充口径说明）？

## 输出格式要求（必须严格按此结构，中文，1200–2000 字）
1. 第一行单独写裁决：**`VERDICT: PASS_TO_FREEZE`** 或 **`VERDICT: BLOCK`**（只要存在任何 1 个 Blocker 或 Major 未解决问题就必须 `BLOCK`）。
2. `### Blocker（不修必崩/必错结果）`：逐条列出 `文件名:行号`、问题描述、精确修复代码建议；若无写“无”。
3. `### Major（协议/统计/逻辑失真风险）`：同上格式；若无写“无”。
4. `### Minor（可读性/表述澄清，不阻塞冻结）`：简要列出。
5. 一句话确认：正式种子段、dev/sealed 隔离与推进规则是否符合纪律。
