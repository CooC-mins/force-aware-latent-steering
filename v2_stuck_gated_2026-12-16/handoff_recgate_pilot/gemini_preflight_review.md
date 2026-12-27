VERDICT: BLOCK

### Blocker（不修必崩/必错结果）
1. **`eval_recgate.py:206, 272, 304` — 分类器权重 `clf` 仅校验哈希却从未加载，必现 `NameError`**
   - **问题描述**：`eval_recgate.py:206` 对 `gate_clf.npz` 执行了 `sha16` 校验，但 `main()` 中全程未加载该文件，导致变量 `clf` 从未定义。无论是 `--smoke` 模式（`eval_recgate.py:272`）还是正式循环（`eval_recgate.py:304`），首次调用 `make_row(..., clf, ...)` 并执行到 `run_baseline_capture` 内 `predict_proba(clf, vec[None, :])`（`eval_recgate.py:117`）时都会直接抛出 `NameError: name 'clf' is not defined` 崩溃。
   - **精确修复代码建议**：参照 `eval_handoff_feas.py:250-251`，在 `eval_recgate.py:206` 哈希断言之后（或 `eval_recgate.py:264` `assert shared_base_ok` 之后）补上权重加载：
     ```python
     npz = np.load(os.path.join(GS_DIR, "gate_clf.npz"))
     clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}
     ```
   - **联动更新要求**：修复 `eval_recgate.py` 后，须重跑 `--smoke` 与单元测试，并同步更新 `PREREG_RECGATE_FEAS_DRAFT.md` 第 5 节的 `eval_recgate.py` sha256 前 16 位指纹，随后再冻结重命名为 `PREREG_RECGATE_FEAS.md`。

### Major（协议/统计/逻辑失真风险）
无（经逐行静态核查：底层未包装环境 `e` 解包并传给 `capture_stuck_snapshot` / `restore_stuck_snapshot` 的接口与 `snapshot_bank.py` 完全一致；`CKPTS_BASE` 5 条路径相对于 `/data/coding/dsrl` 与 `state_3000.pt` 路径均实存且拼写无误；`models_base[ps]` 与 `models_cbf[ps]` 在 baseline 与 `CBF`/`CBF_ADM`/`B_ADM_K` 三条分支中的指派符合预注册；共享 `branch_seed` 下 `predict_diffused` 与 `NormalAdmittance.apply` 无分支间额外全局 RNG 消耗，配对流严格对齐；`pre_fti`/`pre_ms` 仅在 `ci==K_gate-1` 计算且在 `branch_executed=False` 时全部 `handoff_*` 与 `cf_U_*` 恒等回落到 `base` 无 `None` 解引用；`analyze_recgate.py` 对两变体分别计算 `flag`、`fl_hard_n`、`marked_hard_conv`，Bonferroni 97.5% CI `[1.25%, 98.75%]`、`(10000, 150)` bootstrap 索引、7 个强制元字段及 Markdown 表格格式均自洽无误）。

### Minor（可读性/表述澄清，不阻塞冻结）
1. **`analyze_recgate.py:90-94` — 正式数据应核验未发生 `force_pfail` 覆盖**：当前交叉核验重算 `compute_flags(r["gate_p_fail"], t_cbf, t_adm)` 只用了 `gate_p_fail`；虽然正式循环写死 `force_pfail=None`，建议在 `analyze_recgate.py:92` 前补充 `assert r["gate_p_fail"] == r["p_fail"]` 并对 `r["p_fail"]` 重算，确保离线审计能直接证明正式数据零强制覆盖。
2. **`eval_recgate.py:229-231` — 断点续跑对 `analyze_sha256_16` 的前置核验**：续跑分支已校验 `script_sha256_16`、`core_sha256_16`、`gate_params_sha256_16` 与 `prereg_mtime_epoch`，可顺带检查 `prev["analyze_sha256_16"] == analyze_sha`，避免中途误改分析脚本到跑完后才在 `analyze_recgate.py:66` 报错。
3. **`PREREG_RECGATE_FEAS_DRAFT.md` §2-§3 口径澄清（不改阈值与判据）**：
   - **“可恢复性门控”的物理覆盖范围说明**：按 `gate_thresholds.json` 在旧 120 局训练数据上的统计，`t_cbf=0.50` 会标记 `89/120` 局（其中仅 `12/36` 为 hard，却覆盖了 `77/84` 即 91.7% 的 easy 局），`t_adm=0.60` 标记 `95/120` 局（覆盖 `15/36` hard 与 `80/84` easy）。因此 `p_fail <= t` 在数值行为上并非“仅拦截可救 hard 局”，而是“剔除高失败风险尾部后的大范围放行”，其成败同时取决于对已标记大比例 easy 局的保留率与安全性。建议在冻结稿中补一句该物理口径说明，避免后续论文/汇报叙事误读。
   - **配对反事实与“同 seed 闭环门控策略”的无偏等价条件**：对未标记局（含 `branch_executed=False`）取 baseline 原轨（`I=0`），对标记局从 K=20 快照分支并显式 `torch.manual_seed(branch_seed)`，这与“同 seed 闭环线上策略在 `ci==K-1` 判门并在决定交接时以同一确定性 `branch_seed` 重设 PyTorch RNG”逐位等价；两条变体（`R_CBF`、`R_CBF_ADM`）共享同一份基于 `p_fail` 的 baseline 轨迹构成有效 CRN 配对，对各自边际闭环分布**无偏**（且由于 `p_fail<=0.50` 嵌套于 `p_fail<=0.60`，两臂正相关下 Bonferroni M=2 检验更保守）。仅需在 PREREG 中明确一句：等价成立的前提是线上交接实现同样在 K=20 处按 `branch_seed` 重置采样流。
4. **`PREREG_RECGATE_FEAS_DRAFT.md` 冻结落地提醒**：开跑前请确认将更新哈希后的文件正式落盘为 `PREREG_RECGATE_FEAS.md`（当前目录仅存在草稿文件名），否则 `eval_recgate.py:216` 会触发断言拒绝运行。

### 纪律核验确认
正式实验严格限定在全新未触碰纯训练段种子 `760702–760851`（n=150，5 个 `policy_seed` 各 30 局），`assert_rec_seed` 硬拒绝 dev `79500–79599` 与 sealed `81000–81199`（仅 `--smoke` 使用非正式种子 `760001`/`760900` 并写独立 `smoke_records.jsonl`），且仅当 `pass_full_feas` 非空并经用户单独批准与另写 dev 预注册后方可申请一次 dev，完全符合 dev/sealed 隔离与推进纪律。
