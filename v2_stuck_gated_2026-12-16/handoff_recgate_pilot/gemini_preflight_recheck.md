VERDICT: PASS_TO_FREEZE

复核结果如下（共核查 `eval_recgate.py`、`analyze_recgate.py`、`recgate_core.py` 与 `PREREG_RECGATE_FEAS_DRAFT.md`）：

1. **原 Blocker 已修复**：`eval_recgate.py:211-212` 已补 `npz = np.load(...)` 与 `clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}`，`clf` 传入 `make_row` -> `run_baseline_capture` -> `predict_proba` 链路完整，消除 `NameError`。
2. **原 Minor 1–3 已解决**：
   - `eval_recgate.py:236` 续跑分支已补 `assert prev["analyze_sha256_16"] == analyze_sha`。
   - `analyze_recgate.py:101-103` 已补 `assert all(r["gate_p_fail"] == r["p_fail"] for r in rows)` 并改用 `r["p_fail"]` 重算，确保正式数据零 `force_pfail` 覆盖。
   - `PREREG_RECGATE_FEAS_DRAFT.md` §2–§3 已补 `p_fail<=t` 物理覆盖范围说明（89/120 与 95/120）及线上在 K=20 按 `branch_seed` 重置采样流的等价前提。
3. **无新 Blocker**：静态逻辑、参数传递、反事实回落与守卫断言均自洽；`gate_thresholds.json` sha16（`9223b8c10a846550`）与 `recgate_core.py` 硬编码一致。
4. **sha16 实算边界与冻结提醒**：当前会话为只读 Plan Mode（无 shell 工具），无法本地实算各脚本 sha256；请先用 `sha256sum` 核验 §5 表中 `fd67ae2c0c3904c2`、`3b2ae71f8c03d517` 等指纹无误，重跑单测与 `--smoke` 后再正式改名冻结为 `PREREG_RECGATE_FEAS.md`。
