# CBF 三系统对照 PREREG 修订 01（启动即崩 FileNotFoundError 修复，零正式分支数据产生）

> 时间：2026-12-25 18:38:56（UTC+8）。对应原 `PREREG_CBF_COMPARE.md`（原文未改动）。

## 1. 事故与零数据事实
- 18:30:46 自动接力链跑完训练段冒烟（`CBF_SMOKE_PASS`，3 组全部 `preK_diff=0.00`、未标记 `unflag_eq=True`）后，于 **18:33:33** 启动正式 `eval_cbf_compare.py`。
- 正式主流程先写入 `cbf_compare_meta.json`，随后在尚未执行 `open(out_path, "a")` 之前，**无条件执行了 `for l in open(out_path)` 读取已完成记录**，因新 run 的 `cbf_compare_episodes.jsonl` 尚不存在而抛 `FileNotFoundError`（行 259）退出，`PIPELINE_EXIT=1`（18:33:53）。
- **零正式数据核实**：`cbf_compare_episodes.jsonl` 从未被创建，0 条正式回合记录落盘；唯一生成的 `cbf_compare_meta.json` 只是空跑元清单，完整 sha256 见下。错误暴露的是正式 resume `done` 初始化代码路径未做空文件存在判断（冒烟分支不执行该段代码，与 Stage 1b 首启盲区同类，但本次在 0 数据时立即暴露）。

## 2. Append-only 留存与新代码哈希
- 未删除/修改任何旧文件，原地重命名留存：
  - `cbf_compare_meta.json` → `cbf_compare_meta.zero_data_crash_18-33-33.json`（重命名前后 sha256 一致：`12af6ce9494deeeefc47485dfda270d664f8e2888580d7afdd1f8cc3faa5ecc1`）；
  - `PIPELINE_EXIT_CODE` → `PIPELINE_EXIT.bootstrap_crash_18-33-33.txt`；
  - `pipeline.log` → `pipeline.bootstrap_crash.log`。
- 代码改动仅 1 处（2 行缩进守卫）：在读 `done` 集合前加 `if os.path.exists(out_path):` 判断。仿真循环、`run_episode`、`make_row`、三系统参数、seed 段、统计门与分支规则**全部零改动**。
- `eval_cbf_compare.py` sha256 前16 由 `22e27792f3495287` 更新为 **`a0575700dd0e9652`**。
- 其他冻结文件哈希不变：
  - `cbf_compare_core.py` = `4a52439a1dadbb34`
  - `analyze_cbf_compare.py` = `ff8a58be30885669`
  - `test_cbf_compare_unit.py` = `b0c1a978f06b2d99`
  - `PREREG_CBF_COMPARE.md` 原文完整 sha256 前16 = `59c55f2c0359e647`（mtime 保持 17:26:38 未动，脚本启动将记录新的当前 meta 与 PREREG mtime 关系）。
- 重启前再次确认 `cbf_compare_meta.json` 与 `cbf_compare_episodes.jsonl` 均不存在（新 run 全新写入，hash 守卫与 mtime 守卫正常生效）。冒烟已于 18:33 通过且本次只改正式 done 读取守卫，重启仍按纪律先跑 `--smoke` 快速复验或确认既有冒烟记录后启动正式（本次启动器选择重跑一次冒烟双保险，约 2 分钟）。
