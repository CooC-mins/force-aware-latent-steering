VERDICT: PASS_TO_FREEZE

### Blocker
None

### Major
None

### Minor
None

### 已核对的关键不变量（A–F）
- **A. 索引、解包与键名一致性**：
  - `eval_sg_handoff.py:118` 写入 `[ci, round(float(p_end[2]), 6), round(disp_mm, 4), round(f_mean, 4), bool(succeeded)]`；`sg_core.py:78-80` 的 `trigger_condition_met` 对 `PhaseStallGate` 仅读取下标 `3`（`f_mean`）与下标 `1`（`eef_z`），绝不读取下标 `4`（`succeeded`）或 `is_success`；`Timer20` 仅判 `ci >= TIMER_K`（`sg_core.py:72`）。
  - `EpisodeRNGSync.seed_all_for_episode` 返回 `(obs, ep_rng_seed)` 2 元组，与 `eval_sg_handoff.py:77` 解包及 `env.step` 4 元组解包一致；`sg_core.py`、`eval_sg_handoff.py`、`analyze_sg_handoff.py`、`test_sg_unit.py` 之间的 `ARMS`/`CANDIDATES`/`REF_SWITCH_ARMS`/`GATE_CONSTANTS`、行与臂字典键名以及 `candidate_primary_flags` 关键字参数及返回键完全一致。
- **B. 门因果性与离线可复算一致性**：
  - `eval_sg_handoff.py:88-90` 在每个 `ci` 动作生成前调用 `update_switched(arm, ci, chunks_log, switched, gate_opts)`，此时 `chunks_log` 恰好包含已完成且已按 `round(z, 6)`、`round(f, 4)` 舍入的 `0..ci-1` 共 `ci` 项；`analyze_sg_handoff.py:39-46` 的 `recomputed_switch_ci` 在每个 `ci` 传入 `chunks[:ci]` 且 `gate_opts=None`，长度、舍入精度、首切 `switch_ci` 锁存逻辑与在线完全一致。
  - `PhaseStallGate` 无任何超时兜底分支；`Timer20` 在 `sg_core.py:98-99` 不读取 `gate_opts`，在冒烟 `disable_switch`/`force_trigger_ci` 覆盖用例中仍恒在 `ci=20` 切换，与 `eval_sg_handoff.py:154-160` 的 `check_row_integrity` 断言完全一致。
- **C. 未切换 `I=0` 与 `traj_payload` 一致性**：
  - 对同 `(ep_seed, ps)`，每臂开头经 `EpisodeRNGSync.seed_all_for_episode` 重置全部全局 RNG 并施加相同 `+0.01` 偏移与空步初始化。当 `PhaseStallGate` 全程未触发切换时，`switched` 保持 `False`、`use_cbf` 恒 `False`、每步均使用同一 `models_base[ps]`、且门函数不消耗任何 RNG，因此 `obs`、动作、`env.step`、`is_success` 锁存与 `first_succ_chunk` 逐位一致（baseline 成功局二者 `first_succ_chunk` 均为同一整数 `fsc`）；`traj_payload` 仅排除 `"arm"` 与 `"switched"`（`baseline` 为 `None`、未切换候选为 `False`），保留 `switch_ci=None`、`n_cbf_chunks=0`、`first_succ_chunk`、`oe_fti`、`oe_ms_peak`、`chunks` 均严格相等。
- **D. 断点续跑与防篡改自锁守卫**：
  - `eval_sg_handoff.py` 正式模式读写 `sg_meta.json` 与 `sg_episodes.jsonl`，冒烟模式写 `smoke_records.jsonl`（`"w"` 覆盖）且跳过 `sg_meta.json` 读取，二者完全隔离；`run_sg_now.sh` 重跑时 `--smoke` 不会因 `smoke_records.jsonl` 已存在而报错，若 `sg_analysis.json` 已存在则拒绝重复运行并安全退出 0。
  - 正式首跑写入 `sg_meta.json`（含 `PREREG_SG.md` mtime、eval/core/analyze `sha16`、`gate_constants`），续跑时校验全部一致后再调用 `ensure_clean_tail` 并逐行校验 `check_row_integrity`、`assert_sg_seed`、`expected_ps`、无重复 `ep_seed` 后跳过 `done` 续跑。
- **E. 统计公式、边界与格式安全**：
  - `analyze_sg_handoff.py` 使用 `B=10000`、`idx`（`seed=20261228`，shape `(10000, 200)`）共享全样本配对重采样，`easy_idx`（`seed=20261229`，shape `(10000, max(n_easy, 1))`）条件重采样；`M=1` fixed-sequence 两步均使用 `LO_95=2.5`、`HI_95=97.5`（Step1 `d_succ` 下界 `> 0`，Step2 `d_easy_vs_cbf` 下界 `> 0` 且 `easy_ret >= 0.94`）。
  - 4 个 `w_key` 分支互斥且穷尽，与 `WORDING` 键 1:1 匹配；7 个强制元字段均完整写入 `sg_analysis.json` 顶层与 `SG_HANDOFF_REPORT.md` 第 0 节；`--self-test` 末尾显式 `return` 不会跌入正式分支；所有可能为 `None` 的字段（如 `easy_ret_on_base_easy`、`hard_rec_on_base_hard`、`switch_rate`、`median_switch_ci`、`switch_ci`）均未使用浮点格式符，无 bytes/str 混写或未定义变量。
- **F. 路径存在性与 sha16 说明**：
  - 已核实磁盘存在：`cfg/robomimic/dsrl_square.yaml`、`state_3000.pt`、`normalization.npz`、`formal_reeval_96w_2026-12-02/manifest.json`、5 个 `CKPTS_BASE` `ft_policy_240000_steps.zip` 及 `gate_design_offline_check.json`（其中回放数值与 `PREREG_SG.md` 第 2 节一致）；运行时在 `eval_sg_handoff.py:184-190` 逐一核验 CBF ckpt 完整 `sha256` 与 `manifest.json` 一致。
  - 注：本只读静态审查模式未提供 shell/哈希执行工具，故 `PREREG_SG.md` 第 7 节 5 个脚本 `sha256[:16]` 无法在纯静态读文本中做密码学复算，请在执行 `chmod 444` 冻结前用 `sha256sum` 最终核对一次（`eval_sg_handoff.py` 与 `analyze_sg_handoff.py` 运行时自锁定直接读取磁盘实时计算的 `sha16`）。
