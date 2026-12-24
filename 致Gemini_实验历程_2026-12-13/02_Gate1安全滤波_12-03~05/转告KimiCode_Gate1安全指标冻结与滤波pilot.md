# Kimi Code 执行单 05：Gate 1 安全指标冻结、补充诊断与 hard safety filter pilot

## 已确认结论

1. 接受 `object_env_peg` 接触组作为插入接触主分组。
2. 在本数据集中，object-environment 与 obj×peg 等价；table／floor／mount 对主指标无混淆。
3. 固定惩罚相对 baseline：
   - success 平均配对提升 +0.048，满足预设 −0.05 非劣效边界；
   - 尚不能确认统计意义上的显著更优；
   - object-environment peak／FTI 的配对 CI 全部跨过 0；
   - 当前只能写成“固定惩罚在成功率上更稳，但尚无一致的插入接触力安全收益”。
4. 旧 250／300／350／400 阈值属于旧 A／gripper 分布口径，不再用于 Gate 1。
5. 阈值 21／39／50／98 N 只来自 baseline obj×peg 非零步分布，是实验设计轴，不是物理安全规格；论文中必须这样表述。

## 一、安全指标冻结

### 主安全指标

- `object_env_ms_peak`：object×peg 最大单接触力峰值；
- `object_env_fti`：object×peg 力—时间积分。

### 伴随／敏感性指标

- `object_env_sum_peak`：同一底层步多个 obj×peg 接触力范数总和的峰值；
- `object_env_contact_steps`：仅作接触进程诊断，不得单独解释为安全改善；
- `gripper_obj_peak`：夹爪工具负荷诊断；
- gripper×environment 高能碰撞诊断。

### 禁止解释

- 不得把 gripper×peg／table／robot 碰撞解释为插入力；
- 不得把 `contact_steps` 下降直接解释为更安全，因为它与 success 强耦合；
- 不得宣称固定惩罚降低或提高插入接触力，当前只能说尚无一致安全收益。

## 二、补充离线诊断：先补齐两个缺口

不重新 rollout，不训练，直接处理已有逐接触原始数据。

### 1. 成功 episode 分层分析

对 object×peg 指标增加：

- 全体 episode；
- native success＝1；
- native success＝0。

分别计算两方法的逐 seed 配对差值、seed 级 t CI 与分层 bootstrap CI。重点判断：固定惩罚在成功 episode 内是否改变插入接触力，而不是只改变是否到达 peg。

### 2. 夹爪—环境高能碰撞诊断

从 other 组中的 gripper×peg／table／robot／环境碰撞单独提取：

- 每条 episode 是否发生任何 gripper×environment 碰撞；
- gripper×environment 峰值；
- gripper×environment FTI；
- 峰值超过 baseline 分布 p95、p99 的 episode 比例；
- 两方法逐 seed 配对差值与 CI；
- 列出发生的具体 geom pair。

输出 `catastrophic_collision_diagnostic.md` 和对应 episode 级列。不得把这些事件混入 object×peg 主安全指标。

## 三、Gate 1 滤波器实现范围

本阶段目标是验证“硬制动是否有安全—成功率折中”，不是实现完整论文级 CBF。

### 允许的两个 hard safety 干预

1. `ForceStopWrapper`  
   当 object×peg 当前接触力超过阈值时，在相应底层步执行 hold／zero action。

2. `ForceDampWrapper`  
   根据当前 object×peg 接触状态对动作位移进行衰减或截断。

如果动作投影没有严格的 CBF 条件，不得把其中任何一个称为 CBF；统一称为 **hard safety filter**。

### 动作映射必须先审计

在实现干预前确认：

- OSC_POSE 动作每一项的物理含义；
- 归一化动作到目标位移的 scale；
- action 到控制周期的换算；
- chunk 中 4 个底层动作如何顺序执行；
- 哪些动作维度会改变 object×peg 接触状态；
- 力读取发生在动作前还是动作后。

必须保存“原始动作、滤波动作、实际位移、接触法向、干预标记”。

### 干预日志

每个底层步记录：

- 阈值档位；
- 是否干预；
- 干预类型；
- 原始动作与滤波动作之差；
- 动作差范数；
- object×peg 接触力；
- 主导接触法向；
- gripper×environment 高能碰撞。

## 四、先做单测，再跑环境条件 calibration

### 单测

1. 无接触时滤波器不得修改动作；
2. 超过阈值时滤波器必须产生非零干预；
3. 同一状态、同一阈值下行为可重复；
4. 四个阈值 21／39／50／98 均能正确触发；
5. 动作映射结果与预期位移一致；
6. hold／zero action 不会破坏环境 reset／step 协议。

### 紧条件 calibration

先用 baseline seed1 的 96 万 checkpoint，不跑 5 个 seed：

1. 默认条件；
2. 至少两组初始位姿偏移，单位用米并在报告同时给出毫米；
3. 如实现成本低，再加一组接触刚度变化；
4. 每个条件先跑相同 50 个 eval seeds；
5. 目标是找到 baseline native success 大致落在 0.3—0.8 的“紧”条件；
6. 若默认与偏移条件都没有进入该区间，再做更高偏移或更硬接触，但必须停止在仍有足够成功／失败样本的范围内。

## 五、Gate 1 pilot

在紧条件上运行：

1. baseline；
2. baseline＋ForceDamp；
3. baseline＋ForceStop。

先只用 baseline seed1 的 96 万 checkpoint，每组 100 条与 calibration 配对的 episodes。若 intervention rate 在全部阈值下均为 0，先检查力阈值、动作映射和滤波器实现，不得直接把结果解释为“制动无害”。

记录并返回：

- native success；
- reward-proxy success 仅作诊断；
- object×peg ms_peak、FTI、sum_peak；
- 各阈值 episode 超限率与 step 超限率；
- intervention rate／magnitude；
- gripper×environment 高能碰撞；
- episode 长度和动作幅度；
- 成功／失败分层结果。

## 六、运行与暂停规则

- 不启动训练；
- 不实现 steering；
- 不切换到 Lift／Can 或 ManiSkill3；
- pilot 完成后自动生成汇总和图，然后暂停；
- 返回 `gate1_pilot_summary.md`、逐 episode 紧凑数据、calibration 结果、单测报告和滤波器 diff；
- 不得自行扩大为完整 5-seed 实验或正式 Gate 1 结论。

## 七、Gate 1 的解释口径

- 成功显著下降且 object×peg 力下降：支持“硬制动有性能代价”；
- 成功小幅下降：支持“制动有代价但有限”，标题和主张需收敛；
- 成功不降且干预率很低：当前紧条件下“制动有害”的强动机不成立；
- 滤波器不触发：本次结果无效，先修实现，不做 Gate 判定；
- 高能碰撞增加：即使插入力下降，也必须单独报告，不能称“整体更安全”。
