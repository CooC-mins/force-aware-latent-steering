# Kimi Code 执行单 03：正式重评数据下载与本地分析包

## 任务目标

正式重评已经完成。请在服务器上生成一个适合下载到本地主机的小体积分析包。本地主机只用于统计、绘图和结果核查，不用于模型推理，因此不需要下载大模型和完整逐接触原始数据。

## 严格禁止

- 不重新训练；
- 不修改正式结果文件；
- 不删除逐接触原始数据或 checkpoint；
- 不下载／打包全部 2.5 GB 逐接触数据；
- 不打包 455 MB 级别的模型 checkpoint；
- 不为追求漂亮结果修改或过滤正式记录；
- 不直接宣称统计显著或方法有效。

## 一、先生成 episode 级紧凑指标

如果当前还没有可直接下载的紧凑 episode 指标，请基于正式重评原始 JSONL／CSV，在 CPU 上生成：

`formal_episode_metrics.csv`

每行对应一条 episode，必须包含：

- method；
- training seed；
- checkpoint 路径与 checkpoint step；
- eval episode id；
- eval seed；
- initial-state hash；
- native task success；
- reward-proxy success；
- episode 长度，分别给出 chunk 步和底层 env 步；
- raw task reward；
- 平均动作范数；
- 旧训练口径 chunk 采样力：峰值、均值、episode 超限标记；
- 新逐接触口径底层步力：主候选指标峰值、接触期均值、力—时间积分；
- `max_single_contact_force`；
- `sum_contact_force_norms`；
- 250／300／350／400 各阈值的 step 超限率与 episode 超限标记；
- 是否有异常、是否完整、是否成功；
- 原始 JSONL 相对路径。

所有正式 episode 都必须存在，失败和异常 episode 不得删除。

同时生成：

`formal_run_manifest.csv`

包含：

- 10 个 checkpoint；
- 代码版本或当前文件哈希；
- 配置文件；
- eval seeds 范围与清单；
- SHA-256 manifest 路径；
- 每个 checkpoint 完成 episode 数；
- 中断、重试、跳过和异常数量。

## 二、本地分析包内容

生成目录：

`formal_local_analysis_2026-12-02/`

至少打包以下文件：

1. `formal_summary.md`；
2. `formal_episode_metrics.csv`；
3. `formal_run_manifest.csv`；
4. 完整性检查报告；
5. 200 个 eval seeds 清单；
6. 本次正式重评所用代码版本、配置快照和差异说明；
7. 10 个 checkpoint 的路径、SHA-256 和用途说明；
8. 各训练 seed 的 stdout／stderr 日志或小型错误摘录；
9. `force_audit.md`；
10. `pilot_summary.md`；
11. `checkpoint_recheck.md`；
12. `README.md`，说明每个文件含义、总行数、是否有缺失。

目标体积：**小于 100 MB**。若已经超过，检查是否误打包了 checkpoint 或逐接触原始数据。

生成：

`formal_local_analysis_2026-12-02.tar.gz`

并创建 SHA-256 文件。原始逐接触数据与模型 checkpoint 留在服务器，不放入该包。

## 三、服务器端保留清单

在服务器保留一个索引文件：

`formal_raw_data_index_2026-12-02.csv`

逐条登记：

- eval episode id；
- 对应 method／training seed；
- native success；
- 峰值接触力；
- 原始 JSONL 路径；
- 文件大小；
- SHA-256。

这样后续本地分析若发现某条 episode 异常，可以只下载该条原始数据，而不需要下载全部 2.5 GB。

## 四、本地计算应完成的内容

下载分析包后，本地只做以下计算：

1. 校验 10 个 checkpoint × 200 episodes 是否齐全；
2. 检查两方法相同 eval seed 的 initial-state hash 是否一致；
3. 按 training seed 汇总：
   - success；
   - 力峰值；
   - 各阈值超限率；
   - 力—时间积分；
   - 动作范数；
4. 计算 baseline 与 fixed_force_penalty 的 per-seed paired difference；
5. 对 paired episode 差异做按 initial-state 分层的 bootstrap；
6. 再按 training seed 做第二层 bootstrap 或报告 seed 级均值区间；
7. 报告 95% CI 和效应量，不追求二进制“显著／不显著”结论；
8. 成功和失败 episode 分开统计，并保留总体统计；
9. 将 native success 与旧 reward-proxy 的差异列为协议诊断，不作为主结果；
10. 生成训练 seed 散点图、配对差值图、力分布图和阈值超限率图。

## 五、异常情况处理

如果 compact CSV 发现某条 episode：

- initial-state hash 不配对；
- 缺力数据；
- native 与 reward-proxy 严重不一致；
- 长度异常；
- 文件不完整；

不要修改它。先在分析报告中标记，然后按 `formal_raw_data_index_2026-12-02.csv` 单独下载对应原始 JSONL 核查。

## 六、完成标准

- 本地包小于 100 MB；
- 包含全部 2000 条 episode 的紧凑指标；
- 包含 manifest、配置、eval seeds 和完整性报告；
- 原始数据索引可追溯；
- 本地包通过 SHA-256 校验；
- 不打包 checkpoint 和完整逐接触原始数据；
- 返回本地包路径、实际大小、episode 数和任何异常项。
