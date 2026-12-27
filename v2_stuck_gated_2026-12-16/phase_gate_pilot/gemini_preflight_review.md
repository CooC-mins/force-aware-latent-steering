VERDICT: BLOCK

### Blocker
1. **`v2_stuck_gated_2026-12-16/phase_gate_pilot/eval_pg_handoff.py:72-74, 130-131, 169, 293` — `traj_payload()` 未排除 `switched` 字段，导致未切换 `I=0` 恒等断言必崩**
   - **原因**：`run_arm_episode` 第 131 行对非候选臂（含 `baseline`）写入 `switched=None`，而对未切换候选臂（`ContactGate` / `StallGate`）写入 `switched=False`。`traj_payload(d)`（第 72–74 行）仅过滤了 `"arm"`（`{k: v for k, v in d.items() if k != "arm"}`），保留了 `"switched"`。由于 Python 中 `False != None`，一旦任何候选臂未触发（包括 `--smoke` 第 289–293 行 `disable_switch=True` 强制未切换分支，以及正式跑中任何始终未触发的 `ContactGate` 局），`check_row_integrity` 第 169 行 `assert traj_payload(a) == traj_payload(b)` 与冒烟第 293 行断言均会直接抛出 `AssertionError: unswitched I=0 violated`。
   - **精确修法**：将 `eval_pg_handoff.py:74` 改为同时排除 `"arm"` 与 `"switched"`（`switch_ci` 同为 `None`、`n_cbf_chunks` 同为 `0`，仍保留参与校验）：
     ```python
     def traj_payload(d):
         """去掉臂名与候选锁存标志字段的轨迹载荷，用于 I=0 / 未切换恒等比较（baseline.switched 为 None，未切换候选为 False）。"""
         return {k: v for k, v in d.items() if k not in ("arm", "switched")}
     ```
     并在补丁后同步更新 `PREREG_PG_HANDOFF.md` §6 中 `eval_pg_handoff.py` 的 sha16 指纹。

### Major
None

### Minor
1. **`v2_stuck_gated_2026-12-16/phase_gate_pilot/eval_pg_handoff.py:242-246` — 断点续跑对 JSON 损坏行静默跳过，与 PREREG §5 约定不符**
   - **原因**：`ensure_clean_tail`（第 176–187 行）已负责截断尾部的半行残缺；但第 242–246 行仍用 `try: r = json.loads(l) except Exception: continue` 静默跳过损坏的 JSON 行。这与 `PREREG_PG_HANDOFF.md` §5（“对每行先跑 `check_row_integrity`（坏行直接抛错不静默跳过）”）相悖，且若文件中段存在坏行，后续 `analyze_pg_handoff.py:75` 整行 `json.loads` 时会直接崩溃。
   - **精确修法**：去掉 `try / except Exception: continue`，直接执行 `r = json.loads(l)`；另可在正式续跑分支补充 `assert_pg_seed(r["ep_seed"])` 与 `assert r["policy_seed"] == expected_ps(r["ep_seed"])`。
2. **`v2_stuck_gated_2026-12-16/phase_gate_pilot/PREREG_PG_HANDOFF.md` §6 — 冻结 sha16 表格需在修复 Blocker 后重算（本次只读审查无法实算磁盘 sha256）**
   - **原因**：本次在只读 Plan Mode 下无 shell 工具可执行 `sha256sum`，无法独立核验 §6 表格中 5 个文件当前字节对应的 sha16 字面值；且修复上述 Blocker 后 `eval_pg_handoff.py` 的 sha16 必然变化。经核对代码实现，无自哈希悖论（`eval_pg_handoff.py` 仅校验 `eval`/`gate_core`/`analyze` 三脚本 sha16 及 `PREREG` 的 `mtime`，`analyze_pg_handoff.py` 仅校验该三脚本 sha16 与 `PREREG` 的 `mtime`，不对其输出文件或包含自身哈希的文本做反向自校验）；`base_policy` 的 sha16 `e4b391aedc33e8a9` 与 `progress_timeout_pilot/pt_meta.json` 一致。
   - **精确修法**：修改 `eval_pg_handoff.py` 后重新计算 5 个文件的 sha256 前 16 位更新至 `PREREG_PG_HANDOFF.md` §6，再执行 `chmod 444` 冻结。
3. **`v2_stuck_gated_2026-12-16/phase_gate_pilot/analyze_pg_handoff.py:75-86` — 未逐行复核 `offset_dx` 与 `script_sha256_16`（可选加固）**
   - **原因**：`analyze_pg_handoff.py` 校验了 `block`、`early_stop`、`max_chunks`、`ep_seed`、`policy_seed`、`n_steps`、`n_chunks`、`nan_free`、`len(chunks)`、`oe_fti`、`oe_ms_peak` 及三脚本 sha16，未像 `eval_pg_handoff.py:157` 那样复查每行的 `offset_dx == OFFSET_DX` 及 `r["script_sha256_16"] == meta["script_sha256_16"]`。
   - **精确修法**：若一并更新 `analyze_pg_handoff.py` 的 sha16，可在第 78 行补充 `r["offset_dx"] == 0.01` 与 `r["script_sha256_16"] == meta["script_sha256_16"]`。

### 核查通过项摘要
- **元组/列表索引与函数签名**：`chunks` 五元组 `[ci, eef_z_round6, disp_mm_round4, f_mean_round4, succeeded_bool]` 在 `eval_pg_handoff.py:130`、`gate_core.py:76,82-83`（`[2]=disp_mm`, `[3]=f_mean`）、`analyze_pg_handoff.py:64,67`、`test_pg_unit.py:13` 中全部一致；`update_switched`、`use_cbf_for_arm`、`candidate_primary_flags`（含 `d_*_bonf[1:]` 切片取 `[lo, hi]` 后 `[0]` 为下界、`[1]` 为上界，与 `PREREG` §4 中 `d_succ_vs_base_bonf975[1]` 记号一致）、`run_arm_episode`、`run_seed_row`、`boot_ci` 全部形参/实参顺序与类型匹配。
- **底层环境、偏移与力传感器接口**：与 `progress_timeout_pilot/eval_pt_handoff.py` 完全对齐：`ObservationWrapperRobomimic(make_robomimic_env(...))` 剥壳 `while hasattr(e, "env"): e = e.env`、`sim, rob = e.sim, e.robots[0]`、`rob.eef_site_id`、`NUT_ADR=9`、`OFFSET_DX=0.01`、`SALT="v2_dev_eval_v1"`、`EnvForceExtractor(sim).read()` 键名 `"oe_sum_pegenv"` 与 `"oe_ms"` 均经源码核验无误。
- **因果性、锁存与触发前恒等**：`update_switched` 在每个 chunk 动作生成前调用，仅读取已完成的 `chunks_log`（`0..ci-1`）；`ci=0` 与 `len(chunks_hist) < w` 均有前置守卫无负索引越界；`switched` 一旦为 `True` 永不回翻；`chunks_log` 写入与门读取均采用舍入后 4 位小数（JSONL 无损往返），`analyze_pg_handoff.py` 的 `recomputed_switch_ci` 与在线判定逐位等价；四臂均以相同 `EpisodeRNGSync.seed_all_for_episode`、`torch.use_deterministic_algorithms(True)`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、共享 `base_policy` 实例及完全相同的随机流消费顺序运行，切换前 `chunks[:switch_ci]` 恒等断言在正常物理逻辑下成立。
- **统计公式、Bootstrap 与层级门逻辑**：`B=10000`、`idx` `(10000, 200)` 共享重采样与 `easy_idx` `(10000, max(n_easy, 1))` 维度匹配（`n_easy=0` 时退化为 `np.zeros(1)` 不崩溃且 `step2_easy_vs_cbf_and_floor=False`）；Bonferroni `M=2`（`1.25%` / `98.75%`）、`EASY_RET_FLOOR=0.94`、`MS_NI_DELTA=0.5`、`step1_succ_vs_base` / `step2_easy_vs_cbf_and_floor` / `pass_primary_pareto` 及 4 个互斥穷尽 `w_key` 分支、`recommended_next_stage_candidate` 字典序规则、7 个强制元字段与 `falsification_rule` 全部键均与 `PREREG_PG_HANDOFF.md` §4 逐字一致。
- **脚本路径、文件状态与流水线守卫**：`pg_episodes.jsonl`、`pg_meta.json`、`pg_analysis.json` 当前均不存在（零正式数据）；`test_pg_unit.py`（3 组）、`analyze_pg_handoff.py --self-test`、`eval_pg_handoff.py --smoke` 分支覆盖及 `run_pg_now.sh`（`UNIT_FAIL`/`SMOKE_FAIL`/`FORMAL_FAIL`/`ANALYZE_FAIL`/`DONE` 退出码、`PG_SMOKE_PASS` 与 `PG_RUN_DONE` grep 守卫）逻辑完整一致。
