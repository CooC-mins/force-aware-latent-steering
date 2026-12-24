# Kimi Code 执行单 01：现有 5 对 seed 的只读审计与导出

## 任务定位

请直接在云服务器项目中执行本执行单。项目根目录预计为 `/data/coding/dsrl/`，如实际位置不同，先定位再记录。

本任务只做**只读盘点、日志解析和轻量文件导出**。目的是确认现有 baseline 与固定力惩罚（历史名称 CBF）各 5 个 seed 能否进入后续主表，以及哪些结果只需重新评估、哪些可能缺失。

## 严格禁止

- 不启动任何新训练或大规模重新评估。
- 不停止、重启或修改当前进程；如有进程仍在运行，只记录状态。
- 不修改训练代码、配置、原始日志和 checkpoint。
- 不删除、移动或重命名任何实验文件。
- 不下载或复制大体积 checkpoint 到审计包中。
- 不把历史名称 `CBF` 当作 hard CBF；当前方法统一解释为固定权重力惩罚。
- 不使用峰值 checkpoint 结果替代终值，不补造缺失数据，不猜测初始状态协议。
- 不做“显著提升”“论文已经成立”等结论。

## 已知背景

现有结果截图给出一张“135.2 万底层步终值总表”，但 seed1 baseline 标注为“历史 @101 万步口径”，因此它可能与其他行不属于同一训练预算。seed2—5 的截图数据为：

| seed | baseline | 固定力惩罚 | 差值 |
|---|---:|---:|---:|
| 2 | 0.810 | 0.910 | +0.100 |
| 3 | 0.865 | 0.875 | +0.010 |
| 4 | 0.920 | 0.930 | +0.010 |
| 5 | 0.840 | 0.865 | +0.025 |

seed1 截图数据为 baseline 0.865（历史 @101 万步口径）、固定力惩罚 0.870。以上数字只用于交叉核对，不能代替原始日志。

## 一、先确认服务器与运行状态

1. 定位项目目录、日志目录和 checkpoint 根目录。
2. 记录磁盘剩余空间。
3. 只读检查当前是否仍有 `train_dsrl`／`train_dsrl_cbf` 相关进程及 GPU 占用。
4. 若有活跃训练，仅在报告中注明，不做任何处理。

## 二、建立 run registry

定位 baseline seed1—5 与固定力惩罚 seed1—5 对应的全部 run。预期得到 10 个正式 run；如有预试、失败重启或重复 run，单独列出，不能混入正式结果。

生成 `run_registry.csv`，至少包含以下字段：

- `method_raw`：原始方法名称；
- `method_normalized`：`baseline` 或 `fixed_force_penalty`；
- `seed`；
- `run_id`；
- `run_dir`；
- `status`：complete／running／failed／incomplete／unknown；
- `config_path`；
- `resolved_config_available`：是否存在完整解析后配置；
- `n_envs`；
- `n_eval_envs`；
- `num_evals_or_eval_rounds`；
- `eval_episodes_reported`：代码或日志能够证实的每次评估 episode 数；
- `configured_max_steps`；
- `last_sb3_steps`；
- `last_logging_steps`；
- `last_env_steps`：只有能明确确认时才填写；
- `last_checkpoint_path`；
- `last_checkpoint_exists`；
- `eval_point_count`；
- `final_eval_step`；
- `final_eval_success`；
- `source_log_path`；
- `notes`。

找不到的字段填 `unknown` 或 `not_logged`，并解释原因，禁止猜测。

## 三、导出全部原始评估点

生成 `eval_points.csv`，每个评估点一行，至少包含：

- `method_normalized`；
- `seed`；
- `run_id`；
- `eval_step_raw`；
- `step_unit_raw`；
- `eval_step_sb3`；
- `eval_step_logging`；
- `eval_step_env`：仅在换算关系有代码证据时填写；
- `success_rate`；
- `eval_reward`；
- `episodes_reported`；
- `source_log_path`；
- `source_line_or_record`；
- `is_final`；
- `is_common_960k_node`；
- `is_common_1352k_node`。

另外生成 `step_unit_audit.md`：

1. 根据代码解释 SB3 timesteps、Logging 步数和底层 env 步数的关系；
2. 给出对应文件和行号；
3. 说明截图中的“96 万步”“101 万步”“135.2 万步”“136 万步”分别对应哪一种单位；
4. 不允许直接沿用此前“乘 4”等经验换算，必须从当前代码和日志验证。

## 四、核查共同训练预算与 seed1 特例

分别提取并列表比较：

1. 所有方法在共同约 96 万 Logging 步节点的评估结果；
2. 所有方法在共同约 135.2 万／136 万 Logging 步节点的评估结果；
3. 各 run 自己的最后评估结果；
4. 对应 checkpoint 是否真实存在。

如果某个精确节点不存在，记录最近节点及其距离，禁止插值后冒充实测值。

重点回答：

- seed1 两臂是否存在可直接比较的共同预算评估点；
- seed1 是否适合进入 5-seed 主表，还是只能作为历史预实验；
- seed2—5 是否全部采用相同训练预算、环境数量和评估协议；
- 截图中的终值总表是否混用了不同训练预算。

## 五、核查评估 episode 与初始状态生成方式

只做代码和现有日志审计，不重新跑实验。回答：

1. `n_eval_envs=25` 与实际每次评估 episode 数是什么关系；
2. 每次评估是否确实为 200 条 episode，给出代码或日志证据；
3. 25 个并行环境的 seed 如何设置；
4. reset 时是否显式传入 seed 或 options；
5. 同一评估内是否重复使用相同初始状态；
6. baseline 与固定力惩罚是否真正共用相同初始状态；
7. 当前是否保存了 per-episode success、episode length、initial-state hash；
8. 如果没有保存，明确标为 `not_logged`，不要根据 success_rate 反推逐条结果。

将关键代码位置、调用链和结论写入 `evaluation_protocol_audit.md`。相同 seed 编号不能自动视为相同初始状态，必须区分“已验证”“未验证”和“不成立”。

## 六、建立 checkpoint 清单

生成 `checkpoint_manifest.csv`，只盘点共同预算节点和最后 checkpoint，至少包含：

- method、seed、run_id；
- checkpoint step 及单位；
- 完整路径；
- 文件是否存在；
- 文件大小；
- 修改时间；
- 用途建议：common-budget reeval／final reeval／historical only／unknown。

不要把 checkpoint 放入导出包，不要批量计算所有大文件哈希而浪费大量时间。若只对少量关键文件计算 SHA-256，可另列；否则记录 `not_computed`。

## 七、形成审计结论

生成 `audit_summary.md`，控制在 2—4 页，必须包含：

1. 10 个正式 run 的完成情况和缺失情况；
2. seed1—5 各自行是否可以进入主表，以及理由；
3. 哪些结果可以直接复用；
4. 哪些问题只需加载 checkpoint 重新评估；
5. 哪些问题若存在才可能需要重训；
6. 当前是否具备计算配对 seed 差值、配对初始状态 bootstrap 的原始数据；
7. 现有日志能否支持力、超限率、干预率分析；不能支持时明确缺失；
8. 对截图 seed2—5 均值进行复算，并指出单个 seed 对均值的贡献；
9. 不做统计显著性和论文结论判断。

主表候选结果按以下结构单独列出，不把不同预算混成一张表：

- 表 A：共同约 96 万步节点；
- 表 B：共同约 135.2 万／136 万步节点；
- 表 C：各 run 最终值，仅作训练曲线参考；
- 历史峰值单独列出，不进入主表。

## 八、导出轻量审计包

在服务器创建目录 `audit_export_2026-12-02/`，内容包括：

- `run_registry.csv`；
- `eval_points.csv`；
- `checkpoint_manifest.csv`；
- `step_unit_audit.md`；
- `evaluation_protocol_audit.md`；
- `audit_summary.md`；
- `config_snapshot/`：仅保存相关 YAML、解析后配置等小型文本；
- `source_refs/`：关键代码片段或文件路径与行号说明；
- `logs/`：相关原始评估日志或保留完整上下文的小型摘录。

将目录打包为 `audit_export_2026-12-02.tar.gz`，排除所有 `.zip`、`.pt`、`.pth` 等模型权重以及无关大文件。

## 完成标准

- baseline 与固定力惩罚各 seed1—5 均有记录，缺失项明确标注；
- 每个成功率均可追溯到具体日志和记录位置；
- 训练步数单位有代码依据；
- seed1 的历史口径问题得到明确解释；
- 初始状态与 200 episode 协议有证据或明确标为未验证；
- 没有启动训练，没有修改、移动或删除原始实验文件；
- 最后返回：审计包路径、10-run 状态简表、可复用结论、需要下一步重新评估的项目清单。
