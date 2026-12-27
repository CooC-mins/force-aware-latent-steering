# Gemini 氢正式开跑前强制代码+协议预审（PREREG 冻结前，只读 plan 模式）

严禁修改任何文件、严禁跑 GPU 或 Python 仿真、严禁读取正式数据（正式数据目前 0 行，尚未运行）。请对以下 5 个文件做编译器+协议级静态走查，目录 `/data/coding/dsrl/v2_stuck_gated_2026-12-16/progress_timeout_pilot/`：
1. `PREREG_PT_HANDOFF_DRAFT.md`
2. `pt_core.py`
3. `eval_pt_handoff.py`（重点，GPU 仿真脚本）
4. `analyze_pt_handoff.py`
5. `test_pt_unit.py` 与 `run_pt_now.sh`

## 项目背景速览
导师要 G1–G4 全门正向原型（G1 `succ>=max(base+0.02, adm15+0.05)` 且 `easy>=0.92`；G2 `hard>=0.25`；G3 `d_fti` 与 `d_ms_peak` 相对 baseline 配对 CI 上界<0；G4 底座冻结）。两轮 `p_fail` 分类器门控交接 pilot 均 `none_pass`，而**无分类器 K=20 进度超时切 CBF 潜 actor**在两批纯训练数据点估计一致好。本轮在全新纯训练种子 `763000–763199`（n=200，+10mm）做 **4 臂直接闭环（baseline / 全程 adm15 / V1 / V4）**预注册验证，全部臂 **100 chunks（400 步）不早停**、success 累计锁存。dev/sealed 严格隔离。

## 必查清单（逐项静态核对，尤其注意跨文件键名与协议一致性）
1. **运行时崩溃风险（NameError/ImportError/KeyError/TypeError/属性名大小写）**：`pt_core.py` 中常量名 `UNSwitched_REF_ARM`（混合大小写）在 `eval_pt_handoff.py` 和 `analyze_pt_handoff.py` 中的 import 与使用拼写是否一字不差；`pt_core` 导出的所有名字在 `eval`/`analyze` import 列表中是否存在；函数签名与调用实参个数顺序（`run_arm_episode`、`run_seed_row`、`controller_for_chunk`、`candidate_gate_flags`）；`controller_for_chunk` 返回二元组解包是否一致。
2. **100-chunk 不早停正确性与环境状态**：`for ci in range(MAX_CHUNKS)` 内有没有任何 `break` 会导致不满 100 chunks（应无）；忽略 `_d` 继续调用 `env.step(a_use)` 在 `ObservationWrapperRobomimic`（只透传 `self.env.step` 并减 reward_offset）下是否安全；`first_succ_chunk` 逻辑 `if bool(info_i.get("is_success", False)): if not succeeded: first_succ_chunk = ci; succeeded = True` 是否只在首次成功赋值一次；`switched` 锁存是否在 `ci==K` 顶部用前 20 chunk 的 `succeeded` 判断一次并在后续 chunk 保持（特别是 V1/V4 切换后若中途成功是否会被翻回 False——检查代码逻辑）。
3. **四臂控制律与模型/导纳映射**：`use_cbf, use_adm = controller_for_chunk(...)` 后 `model = model_cbf if use_cbf else model_base`，传进来的 `model_base`/`model_cbf` 在 `run_seed_row` 中是否为 `models_base[ps]`/`models_cbf[ps]`；`use_adm` 时 `flt.apply(a_raw, fx.read())[0]` 用法与 `NormalAdmittance`（`/data/coding/dsrl/src/steer_comply/admittance_wrapper.py`）是否匹配；V1 未切换是否全程等于 baseline、V4 未切换是否全程等于 adm15（包括 `flt` 每臂新建 reset 是否保证 `flt.y_state` 初值一致，从而 `preK_fti` 精确相等断言不会浮点误报）。
4. **RNG 重置与 pre-K 逐位恒等**：`EpisodeRNGSync.seed_all_for_episode` 每臂开头执行（含 `env.reset(seed=...)`）+ 相同 `OFFSET_DX` + `sim.forward()` + `env.step(0)`，在 `V1` pre-K 与 `baseline` pre-K、`V4` pre-K 与 `adm15` pre-K 之间，动作序列是否严格相同（即两次 `predict_diffused` 调用之间没有消耗 torch RNG 的其他代码；`flt.apply` 和 `fx.read()` 是否完全不消耗 torch RNG）；冒烟中 `preK_fti == preK_fti` 的浮点精确相等断言是否有风险（参照上一轮 `eval_handoff_feas.py` 实测未标记逐位恒等经验判断）。
5. **冒烟断言逻辑**：`specs` 2 元组/3 元组长度与解包；`rows[0]["arms"]["V1"]["switched_at_K"] is True` 对 seed 760001 ps=2 是否必然成立（注意：这里判断的是 `ci==K` 时 `not succeeded`——若 baseline 在 K 前成功了 `switched` 就是 False 导致冒烟失败！请对比 `eval_handoff_feas.py` 在相同 `SALT`/seed 下 760001 的 `base` 结局判断风险）；单臂重跑 `run_arm_episode(..., "V1", 760001, 2, K)` 与 `run_seed_row` 内调用时该臂前的其他臂执行是否会影响后续 `run_arm_episode`（考虑每臂开头 `seed_all_for_episode` 与 `env.reset` 是否完全隔离状态，特别是 `robosuite` 控制器 `initial_joint`、Observation 缓存、torch RNG/CUDA RNG 状态——上一轮 pilot 同进程连跑多局且 `make_row` 重跑逐字段相等已验证）。若担心 seed 760001 在 100-chunk 不早停下 `switched_at_K` 依赖历史行为，建议是否把该硬断言改为非硬编码预期或换成强制验证逻辑？给出明确意见。
6. **跨文件 dict 键与统计计算**：`row["arms"][arm]` 内层 dict 的键（`success/oe_fti/oe_ms_peak/preK_fti/preK_ms/n_steps/n_chunks/nan_free/switched_at_K` 等）在 `eval` 生成与 `analyze`/smoke 读取是否完全一致；`analyze` 中 `pass_succ_feas=gflags["pass_g12_full"]` 与报告文字是否一致；`candidate_gate_flags` 返回的键名在 `analyze` 读取是否全部存在；`boot_ci`/`wilson`/`idx`（`(10000,200)`）维度是否正确；`pass_full` 与 `selected`/`w_key`/`WORDING` 的 key 字符串是否一一对应（`w_key` 4 个取值在 `WORDING` dict 中是否都有同名 key）；报告 md 表格格式化字段引用是否有 KeyError 或格式符错误。
7. **run_pt_now.sh 流程**：bash `set -u` 下退出码判断（`$?` 在 if 条件块中的写法是否与上一轮跑通的 `run_handoff_feas_now.sh` 一致——注：上一轮 `run_handoff_feas_now.sh` 用同样写法已成功跑完 `rc=0`）；`STAGE.txt`、`PIPELINE_EXIT_CODE`、日志 grep 标记（`PT_SMOKE_PASS`、`PT_RUN_DONE`）与 python print 字符串是否完全一致。
8. **协议/统计层面**：在 100-chunk 不早停下，`succeeded` 是累计 OR 锁存，未切换 V1 在 K 前成功后继续保持 baseline 动作到 100 步末，其 FTI/MS 仍与 baseline 全程相等；K 后 `V1` 在已成功后才切？（不会，ci==K 锁存后中途成功也不改 switched——核对这点是否符合 PREREG 文字）。有没有必须写进 PREREG 的口径遗漏？

## 输出格式（中文，1200–1800 字）
第一行单独写：`VERDICT: PASS_TO_FREEZE` 或 `VERDICT: BLOCK`（存在任一 Blocker 或 Major 必须 `BLOCK`）。
随后三节：`### Blocker`、`### Major`、`### Minor`（每条含文件名+定位+具体修复代码建议，无则写“无”）。最后一句话确认种子/dev/sealed 隔离纪律。
