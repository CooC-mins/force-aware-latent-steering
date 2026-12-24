# formal_local_analysis_2026-12-02 — 本地分析包 README

正式重评（10 个共同 96 万 checkpoint × 200 episodes = 2000 episodes，eval seeds 50000~50199，
deterministic=False，完整 100 chunk 步）的小体积分析包。不含 checkpoint 与逐接触原始数据。

| 文件 | 含义 | 行数/大小 | 缺失 |
|---|---|---|---|
| formal_episode_metrics.csv | 逐 episode 紧凑指标（见表头；raw_task_reward=Σ原始稀疏奖励；act_mean_abs=逐分量动作幅度均值，非向量范数） | 2000 行 | 无 |
| formal_run_manifest.csv | 10 ckpt 清单（路径/SHA-256/完成数/中断续评记录） | 10 行 | 无 |
| formal_summary.md | 描述性汇总（success 表、配对差值、力与阈值汇总、完整性） | - | 无 |
| completeness_report.json | 完整性检查明细 | - | 无 |
| morning_check_report.txt | 6 项晨检结果 | - | 无 |
| eval_seeds.json | 200 个 eval seeds 清单 | - | 无 |
| manifest.json / checksums.sha256 | 代码+配置+ckpt SHA-256 / 输出目录全部文件校验 | - | 无 |
| success_table.csv / force_threshold_summary.csv | success 汇总 / 力与 250/300/350/400 阈值越限率 | - | 无 |
| code_snapshot/ | 重评脚本+env_utils+utils+配置快照+CODE_NOTES.md（Gate 0 差异说明） | - | 无 |
| logs_excerpt/ | 10 个训练 run 的日志尾部摘录（50 行/run） | - | 无 |
| force_audit.md / pilot_summary.md / checkpoint_recheck.md / pilot_v2_check.json | Gate 0 审计与 pilot 复核文档 | - | 无 |

单条 episode 原始数据追溯：用服务器端 `formal_raw_data_index_2026-12-02.csv` 的
(raw_jsonl, byte_offset, line_bytes) 直接定位读取，无需下载全部 ~2.5GB。

协议备注：配对只到初始状态（deterministic=False，策略采样有随机性）；
native success 与旧 reward-proxy 的差异属协议诊断，不作主结果；本包数据不做显著性宣称。
