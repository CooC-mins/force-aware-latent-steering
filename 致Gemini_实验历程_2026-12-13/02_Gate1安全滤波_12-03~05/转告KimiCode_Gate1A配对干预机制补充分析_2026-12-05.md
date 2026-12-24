# 转告 Kimi Code：Gate 1 A 配对干预机制补充分析执行单

日期：2026-12-05。本任务只分析已经归档的 Gate 1 A 全网格日志，**不新增 rollout、不使用 GPU、不改主终点、不重跑任何滤波臂，也不修改 R1 执行单**。

## 0. 目的与边界

主结果已经冻结：Stop@21N 有小幅总体 success 代价，Damp@21N 未排除小幅代价，六档 FTI 未检测到一致变化。本补充只回答一个探索性问题：

> **配对到相同初始状态后，filter 带来的成功／失败转移，是否集中出现在发生干预的 episode 及其特定干预时机？**

不得预设“rare but consequential”已经成立。现有 0.4%–1.6% 是**全步口径**，不能推出 episode 级干预稀少，更不能证明干预导致失败。

- 原始目录：`/data/coding/dsrl/gate1_grid_a_2026-12-05/`。
- 冻结版本：本地 commit `5922f98`。开始前核对 `git rev-parse HEAD`、数据 checksums 和 3500/3500 episodes；若 HEAD 不同，记录实际版本并确认原始数据哈希未变。
- 新产物写入独立目录 `gate1a_intervention_analysis_2026-12-05/`，不得覆盖原 JSONL、报告或统计结果。
- 本分析统一标记为 **exploratory, paired episode-level analysis**，不追溯修改原预注册主结论。

## 1. 数据审计与配对键

### 1.1 先打印 schema，不猜字段

检查现有逐 episode／逐 step 日志，列出实际可用字段及含义，至少确认：

- policy seed、arm、eval/episode seed、`init_state_hash`；
- success（沿用修复后的 `info['is_success']` 口径）、首次成功步；
- `oe_fti`、`oe_ms_peak`；
- 干预次数、干预步列表或可由现有逐步字段唯一还原的干预标记；
- 若存在：object-env 接触时刻、动作/状态轨迹哈希、per-episode RNG 同步信息。

字段缺失时只做可支持的部分并明确记录，**不得手工猜接触阶段，也不得为补字段重新运行环境**。

### 1.2 配对与完整性

- 配对键优先为 `(policy_seed, eval_seed, init_state_hash)`；若实际唯一键不同，先打印并验证唯一性。
- 每个 policy seed 下，六个 filter 臂分别与该 seed 的 baseline 配对；每臂每 seed 应有 100 对，all-5 每臂 500 对。
- 检查重复、缺失、跨 seed 错配和 hash 不一致。任何配对失败单列，不得静默丢弃。
- success、FTI、peak 等主指标直接复用冻结汇总结果；本脚本重算的 Δsuccess 必须与原报告逐点一致，否则先停止并报差异。

## 2. 全步与 episode 级干预覆盖率

对全部六臂、逐 seed 和 all-5 分别报告：

1. 原全步干预率，保留原分母定义；
2. `episode_any_intervention = 干预次数 >= 1` 的数量和比例；
3. 每 episode 干预次数的 min/p50/p75/p90/max；
4. 首次干预步的 min/p25/p50/p75/p90/max；
5. 有干预与无干预 episode 数，避免小样本比例被误读。

必须同时给分子／分母，不允许只给百分比。此节只回答“干预有多常见”，不做因果解释。

## 3. 核心分析：baseline ↔ filter 配对成功转移矩阵

对每臂每对 episode 定义 `b=baseline success`、`f=filter success`，统计：

| 转移 | 记号 | 含义 |
| --- | --- | --- |
| baseline 失败 → filter 失败 | `n00` | 持续失败 |
| baseline 失败 → filter 成功 | `n01` | 成功改善转移 |
| baseline 成功 → filter 失败 | `n10` | 成功损失转移 |
| baseline 成功 → filter 成功 | `n11` | 持续成功 |

每个“臂 × 分析集合”均满足 `n00+n01+n10+n11=N`。逐 seed、all-5 报告四个计数和比例，并验证：

```text
Delta_success = (n01 - n10) / N
```

该值必须与原冻结报告的配对 Δsuccess 点估计一致。

重点展示 Stop@21N 和 Damp@21N；5N／10N 四臂同样完整报告，不得只挑符合叙事的臂。

## 4. 按干预分解成功转移

将每个配对 episode 按 filter 侧 `I=1{干预次数>=1}` 分层，分别报告：

- `I=0` 与 `I=1` 中的 `n00/n01/n10/n11`；
- `P(f=0 | b=1, I)` 与 `P(f=1 | b=0, I)`，同时给分子／分母；
- 净成功转移贡献：`(n01-n10)`，并检查各层求和等于全臂净值；
- seed2 在 Stop@21N 的单独分解，以及其他 seed 的描述性对照；
- seed5 单独标记；另给 seeds1–4 敏感性版本，但 all-5 始终为主表。

这是一项**干预关联分析**。不得把“困难 episode 更容易触发干预”的状态混淆写成干预的因果效应。

## 5. 无干预一致性审计

对 `I=0` 的配对 episodes：

1. 统计 `b != f` 的数量，并列出对应配对键；
2. 若日志含动作／状态轨迹哈希，检查其是否一致；
3. 若存在不一致，先区分：

- 仅配对了初始状态，未同步 policy action noise；
- 配对键或 RNG 对齐问题；
- filter 在“无干预”标记之外仍改变了动作；
- 日志或 success 汇总错误。

未查清前不得把 `I=0` 当作严格反事实对照，也不得据此声称实现 bug。若只验证 init hash、未验证轨迹同步，报告中必须写明这一限制。

## 6. 干预时机分析：只使用现有字段

### 6.1 无接触时刻字段时

仅报告首次干预步的分布，并按 `n10`、`n01`、其他转移分层。不得自行发明“接触前／接触中／插入后”标签。

### 6.2 有可靠 object-env 首次接触时刻时

预先只使用两档，避免事后挑切点：

- `pre_first_oe_contact`：首次干预步 < 首次 object-env 接触步；
- `after_first_oe_contact`：首次干预步 ≥ 首次 object-env 接触步。

对两档分别报告 `n10/n01`、净转移及分子／分母。若首次接触字段本身只覆盖部分接触组或有已知漏检，必须注明。

“首次成功步之后”的干预只有在现有日志能明确解释其语义时才单列；不得把成功后的干预直接解释为失败原因。

## 7. 统计口径

- 沿用 Gate 1 A 的 paired bootstrap 框架，B=2000；重采样单位是配对 episode，不得把 baseline 与 filter 拆开独立抽样。
- 对 `Delta_success`、净转移 `(n01-n10)/N` 和关键条件比例给 95% CI；逐 seed 与 all-5 分开。
- 条件比例同时报告原始计数。零事件或小分母时明确标注估计不稳定，不据此写机制定论。
- 本补充为探索性分析，不新增“显著即机制成立”的闸门，不根据 CI 结果反复增加分层、切点或亚组。
- 主文若引用，只使用 Stop@21N、Damp@21N 的预先指定转移分解；其余四臂作为完整次要结果呈现。

## 8. 两张图

1. **配对成功转移图**：Stop@21N 与 Damp@21N 并列，展示 `n00/n01/n10/n11`，并叠加 `I=0/I=1` 的 `n10`、`n01` 分解。图标出原始计数，不只画百分比。
2. **首次干预时机图**：仅在数据字段支持时绘制；按 `n10/n01/其他` 分组展示首次干预步分布。样本过少时给散点＋中位数，不画掩盖样本量的平滑曲线。

图题使用 `intervention-associated transitions`，不用 `causal effect of interventions`。

## 9. 产物

目录 `gate1a_intervention_analysis_2026-12-05/` 至少包含：

- `gate1a_intervention_analysis.py`；
- `analysis_manifest.json`：源 commit、源文件 checksums、配对键、字段定义和缺失字段；
- `paired_episode_transitions.jsonl`：每对一行，含配对键、b/f、干预计数、首次干预步和可用相位字段；
- `intervention_results.json`：全部六臂逐 seed/all-5 的计数、比例、CI 与 seeds1–4 敏感性结果；
- `intervention_report.md`；
- 两张图及绘图所需紧凑表；
- 新产物 checksums。

完成后单独本地 commit，**不要 push**。不得把新分析混入 R1 目录或 R1 commit。

## 10. 报告措辞红线

允许：

- “x/y episodes 至少发生一次干预”；
- “成功损失转移在干预组中更集中／未呈集中趋势”；
- “结果与干预关联的关键失败转移一致”；
- “由于状态难度、接触阶段和轨迹同步限制，本分析不作因果归因”。

禁止：

- “1% 全步干预率意味着只有 1% episodes 被干预”；
- “少数干预造成了 3.8pp 失败”；
- “已证明 rare but consequential”；
- “Stop 对所有 seed 都有同等代价”；
- “Damp 已证明无代价”；
- “FTI 收益为零”或“滤波无害”。

## 11. 回报格式

1. 先回报 schema、配对完整性和原 Δsuccess 复核是否逐点一致。
2. 回报全步干预率与 episode 级干预率的对照表。
3. 回报 Stop@21N／Damp@21N 的完整转移矩阵、按干预分解及 CI。
4. 回报 seed2、seed5、无干预一致性审计和干预时机能支持到哪一步。
5. 最后只给一句机制判断：**支持／不支持“成功损失转移集中于干预 episode”这一观察性陈述**，不得升级为因果结论。

CPU 分析时间盒 2 小时；字段审计发现重大缺失或配对不一致时先回报，不为补分析启动新实验。本任务不阻塞 R1 的实现、单测、smoke 或 sanity。