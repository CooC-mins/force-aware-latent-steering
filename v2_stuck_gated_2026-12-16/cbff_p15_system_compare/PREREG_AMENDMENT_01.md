# PREREG_CBF_P15 修订 01（冒烟阶段文件名引用错误 0 数据修复）

> 时间：2026-12-25 23:26:17（UTC+8）。原 `PREREG_CBF_P15.md` 原文未改动。

1. **事故与零数据事实**：23:25:49 PREREG 冻结后，首次冒烟在导入/启动主函数行 204 处因查找旧文件名 `cbf_compare_core.py`（拷贝脚本时未同步改内部 `sha256_16` 文件名参数）抛 `FileNotFoundError` 退出，`PIPELINE_EXIT_CODE` 写 `SMOKE_FAIL`。**正式 `cbf_compare_episodes.jsonl` 与 `cbf_compare_meta.json` 从未创建（0 正式数据）**；冒烟自身也尚未写任何行（`smoke_records.jsonl` 不存在）。
2. **Append-only 留存**：旧退出文件改名 `PIPELINE_EXIT.smoke_crash_23-25-49.txt`，旧冒烟日志改名 `smoke_gpu.crash_23-25-49.log`，均原样保留。
3. **代码修改**：仅把 `eval_cbf_p15.py` 第 204–205 行的两个哈希自检文件名字符串改为 `"cbf_p15_core.py"` 与 `"analyze_cbf_p15.py"`；全局搜索确认已无残留旧 `.py` 文件名引用（`analyze_cbf_p15.py` 中引用的 `../cbff_system_compare/cbf_compare_analysis.json` 为预期的 +10mm 冻结参考 JSON，路径正确）。仿真逻辑、参数、seed 段、门与分支规则零改动。
4. **新哈希**：`eval_cbf_p15.py` sha256 前16 由 `ecc68f5affb5ff3e` 更新为 **`9d5f59f9ccbaccb2`**；其余文件哈希不变（`cbf_p15_core.py` = `522005df4cc8b86e`、`analyze_cbf_p15.py` = `2103866270bab058`、`test_cbf_p15_unit.py` = `7abb8be83929a75f`）。原 `PREREG_CBF_P15.md` sha16 = `e1bf1737233f0540`，mtime 保持 23:25:49 不变。
