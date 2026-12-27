# PREREG Amendment 01 — 冒烟未覆盖路径笔误修复（0 正式数据，不改动原 PREREG 本体）

- 修订时间：2026-12-26 14:42（UTC+8）
- 原预注册：`PREREG_HANDOFF_FEAS.md`（冻结于 2026-12-26 00:14:53，sha256 前16 `d8acdb902a96833c`）。
  **本修订不编辑原 PREREG 文件**，其 mtime 保持 `2026-12-26 00:14:53` 不变，脚本内 `prereg_mtime_epoch` 断言照常通过。
- 0 数据核验（两次冒烟失败均发生在冒烟阶段，正式协议/判据/种子/阈值零改动）：
  - 目录内始终不存在 `feas_branches.jsonl` 与 `feas_meta.json`；未触碰 dev（`79500–79599`）或 sealed（`81000–81199`）。
  - 首跑（00:58:10，`rc=1`，`SMOKE_FAIL`）：`specs` 为 3 元组列表而循环解包 4 变量（`ValueError`），未进入任何 `make_row`。
  - 二次冒烟（14:41，`NameError`）：首处修复后进入 `run_baseline_capture` 第 19 chunk 末快照捕获，发现该函数体内调用 `capture_stuck_snapshot(e, ...)` 但未在形参接收未包装 env `e`（`env._observables` 需底层 robosuite env，与 `restore_stuck_snapshot(e, ...)` 对称）。首跑 `make_row` 尚未返回，未写任何分支结果。
- 两处唯一代码改动（纯接通既有协议变量，不改变算法语义）：
  1. 冒烟段 `specs` 改为 `[("smoke_real", 760001, 2, None), ("smoke_forced_flag", 760900, 1, True)]`，严格对应 PREREG §6 指定的 760001(ps=2, None) 与 760900(ps=1, True)。
  2. `run_baseline_capture` 签名增加 `e`（位于 `env` 之后），`make_row` 调用处传入已有的 `e`，使 `capture_stuck_snapshot(e, sim, rob, None, ...)` 与分支恢复 `restore_stuck_snapshot(e, ...)` 使用同一个未包装 env。
- 其余脚本静态 `symtable` 未绑定名扫描已做（除列表推导内部作用域误报外无遗漏）。
- 修订后脚本 sha256 前16（其余 3 个脚本与原 PREREG §7 完全一致）：

| 文件 | 原 sha256 前16 | 修订后 sha256 前16 |
|---|---|---|
| `eval_handoff_feas.py` | `3293cfe21edbff2f` | `5bc8e4e8756f66cb` |
| `handoff_core.py` | `7a751254c0f9d593` | `7a751254c0f9d593`（未变） |
| `analyze_handoff_feas.py` | `2524f548732ab380` | `2524f548732ab380`（未变） |
| `test_handoff_unit.py` | `b467168ee5ed73c6` | `b467168ee5ed73c6`（未变） |

- 失败现场留存：00:58 失败产物改名 `*.smoke_fail_20261226_0058`；14:41 失败产物改名 `*.smoke_fail_20261226_1441`。
- 执行方式：白天安全时段（远离 03:00 关机窗口）直接运行 `bash run_handoff_feas_now.sh`（单测→自测→GPU 冒烟含整行复现断言→正式 120 种子→自动分析）。
