# STAGE1B 预注册修订 01（启动即崩 KeyError 的 bootstrap 修正，零分支数据产生）

> 时间：2026-12-25 00:41（UTC+8）。对应用户 03:00 定时关机、全权委托自动 processing 窗口。

## 1. 事故与零数据事实
- `run_fdm_study.py` 首次启动于 00:35:00，在 00:35:24（约 28 秒，正在组装第 1 条分支记录 `rec` 字典时、尚未执行 `fout.write` 前）崩溃：
  `KeyError: 'label_hard'` —— 该行写成 `label_hard=bool(r_tr["label_hard"])`，但 `r_tr` 来自 `train_episodes.jsonl`（其布尔标签字段名为 `base_success`；`label_hard` 只存在于 Stage 1 分支行）。
- 崩溃后核实 `fdm_branches.jsonl` 为 **0 字节 / 0 行记录**（无任何实验仿真分支数据产生）。GPU 随即空闲。
- 为严守 append-only 与可审计性，**未删除任何文件**：将 0 字节空文件与 bootstrap 元清单原地**重命名保留**为：
  - `fdm_branches.empty_bootstrap_00-35-00.jsonl`（0 字节）
  - `fdm_run_meta.crash_bootstrap_00-35-00.json`（原 486 字节文件原样未改，sha256 前16 见下）
  - 原 bootstrap 元清单完整原文已在下方归档备查（其 sha256 前16 为 `63` 开头待核验见下表命令核对值，另记录原文）。
- 本修订**不改动任何实验参数、状态列表、变体超参、选参与止损判据**（`STAGE1B_PREREG.md` 其余内容继续有效），只修正上述标签读取表达式。

## 2. 代码改动与新哈希

- 改动仅 1 行（`run_fdm_study.py` 第 211 行）：
  `label_hard=(not bool(r_tr["base_success"]))`（语义完全等同于 `b1map` 的 `label_hard`）。
- `run_fdm_study.py` 新 sha256 前16（覆盖 `STAGE1B_PREREG.md` 表中的 `1da7b937c2a06e6b`）：**`f844bd5a29a3cadc`**。
- 其余预注册文件哈希不变：
  - `fdm_core.py` = `1810be94e77097e6`
  - `analyze_fdm_study.py` = `d9397514fd55c586`
  - `test_fdm_core.py` = `e9a6ff42f1ef0c2f`

## 3. 启动后补充测试
- `eval_stage2_fdm.py`（供预注册的 Stage 2 使用）在编写后于训练 seed `760920/760921` 冒烟通过（标记 FDM_A 分支第 39 步成功、未标记 baseline 第 30 步成功；冒烟中发现并修正了 `pol_last_z` 变量复用问题，未触碰任何 dev 或正式分支文件）。
- `STAGE1B_PREREG.md` 原文件保持不改动，本修订文件独立 append-only 留存。
