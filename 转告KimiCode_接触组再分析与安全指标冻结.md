# Kimi Code 执行单 04：接触组再分析与安全指标冻结

## 背景

正式重评已经完成，2000 条 episode 数据完整、初始状态配对成功。现有 `sum_norms_grip` 与 `max_single_grip` 只统计 gripper 相关接触，可能混入夹爪—螺母接触，不能直接等同于“螺母—孔壁插入接触力”。

因此，**不要根据当前 gripper 指标直接下安全结论，也不要启动滤波器实验或新训练**。本任务只对服务器上已有的逐接触原始数据做离线后处理，不需要重新 rollout。

## 一、严格禁止

- 不启动训练；
- 不重新运行 2000 条 episode；
- 不修改原始 JSONL、checkpoint 或历史日志；
- 不把 gripper 总接触力直接解释为插入力；
- 不向论文中写入“固定惩罚降低／提高接触力”的结论；
- 不伪造环境对象名、geom pair 或分类规则。

## 二、先建立 contact pair census

从 `formal_reeval_96w_2026-12-02/` 中的全部逐 episode 原始 JSONL 读取 `contacts` 字段，生成：

`contact_pair_census_2026-12-02.csv`

至少包含：

- geom1；
- geom2；
- 出现的 episode 数；
- 出现的底层步数；
- 总接触力范数中位数；
- p75、p90、p95、p99；
- 最大值；
- 在 baseline 与 fixed_force_penalty 中分别出现的步数；
- 按 geom 名称提出的分组：gripper-object、object-environment、other；
- 分类依据。

同时生成 `contact_geom_names.txt`，列出全部 distinct geom 名称及其所属对象。不要根据猜测硬编码；若 SquareNut、hole、table、base 等名称不明确，必须列出候选并说明选择依据。

## 三、建立目标接触组

在 census 基础上，至少建立三组互不混淆的指标：

### 1. gripper-object 组

定义：gripper 相关 geom 与被操作物体 geom 之间的接触。

用途：

- 工具／夹爪负荷；
- 夹持稳定性；
- 与旧 `sum_norms_grip` 交叉验证。

### 2. object-environment 组

定义：被操作物体与非 gripper 的环境／装配结构 geom 之间的接触。

用途：

- 论文主安全指标候选；
- hard safety filter 的主要触发依据；
- 插入接触与装配碰撞风险。

必须明确列出纳入的 geom pair；若 table、hole、base 同时存在，要说明哪些计入主指标，哪些只作诊断。

### 3. other 组

不属于上述两类的接触，保留 census 与诊断，不进入主指标。

## 四、生成 episode 级新指标

生成：

`formal_episode_metrics_contactgroups_2026-12-02.csv`

每行仍对应一条 episode，除原有字段外新增：

- `gripper_obj_peak`；
- `gripper_obj_contact_mean`；
- `gripper_obj_fti`；
- `object_env_max_single_peak`；
- `object_env_sum_norms_peak`；
- `object_env_contact_mean`；
- `object_env_fti`；
- `object_env_contact_steps`；
- object-environment 组在各候选阈值下的 step 超限率与 episode 标记。

阈值不要沿用旧 A／G 的 250／300／350／400。先从 baseline 的 object-environment 分布计算：

- p50；
- p75；
- p90；
- p95；
- p99。

再以这些分位数为候选阈值做后处理，并另外保留固定候选值 10／20／30／40／50，便于选择。阈值只是为了敏感性分析，不代表已经有物理任务规格。

## 五、分析输出

生成 `contactgroup_analysis_2026-12-02.md`，包含：

1. contact pair census 的主要发现；
2. gripper-object 与 object-environment 的数量级和分布差异；
3. 两方法在这些组上的逐 seed 配对均值、配对差值与分层 bootstrap CI；
4. 成功和失败 episode 分开的分布；
5. baseline 的 object-environment 阈值分位数；
6. 推荐的主安全指标与理由；
7. 推荐用于 Gate 1 的 3—4 个候选阈值；
8. 明确哪些结果目前只能诊断为“尚无安全收益”，不能下结论。

bootstrap 按“训练 seed 层＋episode 层”分层，与本地第一轮分析口径一致。5 个训练 seed 时，同时报告 seed 级 t CI，避免把 episode 级 bootstrap CI 误当成训练稳定性结论。

## 六、与现有指标交叉验证

验证：

- 新生成的 gripper-object 指标应与原 `sum_norms_grip`／`max_single_grip` 高度一致但不完全相同，并解释差异来源；
- object-environment 指标不得包含 gripper-object 接触；
- 每条 episode 的配对 hash、native success、episode 长度与原 compact CSV 完全一致；
- 2000 条记录一条不少，失败 episode 不删除。

## 七、完成后暂停

完成后只返回：

- `contact_pair_census_2026-12-02.csv`；
- `formal_episode_metrics_contactgroups_2026-12-02.csv`；
- `contactgroup_analysis_2026-12-02.md`；
- 推荐主安全指标；
- 推荐 Gate 1 阈值范围；
- 是否可以从当前 gripper 指标切换到 object-environment 指标。

不要自动启动 hard safety filter、物理网格、steering 或任何训练。等待人工确认安全指标后再进入 Gate 1。
