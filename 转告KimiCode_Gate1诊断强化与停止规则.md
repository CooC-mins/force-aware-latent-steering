# Kimi Code 执行单 06：Gate 1 诊断强化与停止规则

## 当前结果的正确解释

已完成 pilot 只能说明：

> 在 +10 mm x 偏移、反应式阈值制动、baseline seed1、100 条配对 episodes 的条件下，没有观察到明显 success 代价。

它不能证明：

- hard brake 普遍无害；
- “Steer, Don’t Brake” 的强动机不成立；
- 可以直接进入 steering 训练或多 seed 正式实验。

## 一、先补分析，不急着新增 rollout

基于现有 `gate1_pilot_compact.csv` 和底层步干预日志，先生成 `gate1_pilot_diagnostic.md`。

必须包含：

1. 每个组的 paired success、object×peg peak／FTI、干预率与干预幅度的 bootstrap CI；
2. 干预率在两种口径下分别报告：
   - 占全部 400 底层步；
   - 仅在 object×peg 非零接触步中；
3. **首次成功时间**：
   - first native success 所在 chunk；
   - 对应底层 env step；
   - baseline／Damp／Stop 逐 seed 配对差值；
4. 若成功事件没有提前终止，必须解释：success 可能掩盖“变慢”这一制动代价；
5. 干预发生前后的 object×peg 力变化，而不是只报 episode 峰值；
6. 各阈值下的无效触发检查。

如果现有日志无法离线提取首次成功时间，先修改评估记录逻辑，只重跑 baseline、ForceDamp、ForceStop 三组各 100 条相同 paired episodes，不得重跑其他组。

## 二、增加强制动 positive control

当前阈值式制动触发太少。新增两个最大反应式制动组，在 +10 mm 紧条件下运行：

1. `ContactFreezeOnObjectEnv`  
   一旦出现 object×peg 非零接触，就 hold／zero action，直到该接触结束。

2. `ContactDampHalfOnObjectEnv`  
   在 object×peg 非零接触期间，将动作位移幅度衰减到 50%。

要求：

- 与 baseline 使用相同 100 个 eval seeds；
- 保存原始动作、滤波动作、逐底层步接触状态；
- 若 positive control 也无 success／完成时间代价，说明当前任务和反应式制动下强动机确实较弱；
- 若 positive control 出现 success 或完成时间代价，而阈值式制动没有，说明原 pilot 的制动强度不足，而不是“brake 无害”。

另外将 ForceDamp／ForceStop 的低阈值档位补测为：

- 5 N；
- 10 N；
- 21 N。

98 N 与 50 N 暂时不再扩大。

## 三、预规定更紧条件，不无限调任务

只在以下网格内继续，不得为了凑出想要结果无限加难：

1. `x_offset=+15 mm`；
2. `x_offset=+20 mm`；
3. 在 `x_offset=+10 mm` 下，接触刚度 `×2`；
4. 在 `x_offset=+10 mm` 下，接触刚度 `×4`。

每个条件先运行：

- baseline；
- ContactFreezeOnObjectEnv。

各 100 条配对 episodes。若 x 方向无信号，可将 `x_offset=+15 mm` 换成同幅值 y 方向偏移一次，但不要同时展开 x／y 全因子。

这些仍是初始位姿偏移，不得写成实际配合间隙；刚度变化应使用接触参数并在报告中明确。

## 四、必须记录的指标

每组保存：

- native success；
- first native success 时间；
- object×peg ms_peak；
- object×peg FTI；
- object×peg sum_peak；
- 各阈值超限率；
- intervention rate，分别按全部步与接触步计算；
- intervention magnitude；
- gripper×environment 高能碰撞；
- episode 内动作幅度；
- 失败 episode。

## 五、停止规则

完成上述诊断强化后，按以下规则决策：

### 情况 A：强制动或更紧条件出现明确代价

若 ContactFreeze／低阈值制动在 success、首次成功时间或 object×peg 力中出现一致代价：

- Gate 1 动机可继续；
- 再进入 5-seed 正式 Gate 1；
- 之后才讨论 steering。

### 情况 B：强制动与更紧条件仍无代价

若 ContactFreeze、+15／+20 mm 与刚度 ×2／×4 下仍无一致代价：

- 不再继续加难；
- 判定“Steer, Don’t Brake”的强动机在当前 Square／反应式制动设置下不成立；
- 转向更诚实的论文主张，例如“force-aware noise steering to reduce conservative safety-filter interventions”；
- 或转为 fixed penalty／hard filter 的受控实证研究。

### 情况 C：力不下降但完成时间变长

这仍然是有价值结果：

- 说明制动代价主要体现为效率损失；
- 主图应使用 success—completion time／intervention 的权衡，而不是只看 success。

## 六、禁止事项

- 不启动 steering 训练；
- 不进入多 seed 正式实验，除非情况 A 成立；
- 不切换任务或平台；
- 不把反应式阈值制动称为 CBF；
- 不把“没有观察到差异”写成“证明无差异”；
- 不无限增加偏移或刚度。

## 七、完成后返回

- `gate1_pilot_diagnostic.md`；
- `gate1_positive_control_summary.md`；
- 更新后的 compact CSV；
- 首次成功时间分析；
- 按停止规则做出的 Gate 1 初步判定；
- 下一阶段建议是“5-seed 正式 Gate 1”还是“调整论文主张／转向 steering 弱动机版本”。
