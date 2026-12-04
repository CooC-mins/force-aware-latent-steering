# gate1_action_mapping_audit.md — OSC_POSE 动作映射审计（Gate 1 滤波器前置）

日期：2026-12-03 ｜ 性质：配置审计 + 运行时实证（只读，不改训练/评估协议）

## 1. 动作空间与物理含义

- `action_space = Box(-1, 1, (7,))`（robomimic wrapper 层实测）。
- 7 维 = `[Δx, Δy, Δz, Δroll, Δpitch, Δyaw, grip]`：
  - 前 6 维 → OSC_POSE 控制器的**位姿增量设定**（`control_delta=True`：目标位姿 = 当前位姿 + 增量）；
  - 第 7 维 → PandaGripper（dof=1）。**符号约定（实测）**：`+1 = 闭合`（指间距 58.7mm→19.6mm），`-1 = 张开`（→88.6mm）。

## 2. 归一化 → 物理位移 scale

来源：`dppo/cfg/robomimic/env_meta/square.json` 的 controller_configs + 运行时 controller 属性：

| 项 | 值 |
|---|---|
| input range | [-1, 1] 每维 |
| output_max（位置） | ±0.05 m/步（x,y,z 各维） |
| output_max（姿态） | ±0.5 rad/步 |
| kp / damping | 150 / 1（fixed impedance，uncouple_pos_ori=True，ramp_ratio=0.2） |
| control_freq | 20 Hz → **control_timestep = 0.05 s/底层步** |
| 物理 substep | model_timestep=0.002s → 每底层步 25 个物理步 |

即：归一化动作 a∈[-1,1] 线性映射为目标位姿增量 a×0.05m（位置）/a×0.5rad（姿态）。这是**设定值**而非实际位移——OSC 阻抗跟踪受 kp/动力学限制。

## 3. 实测行为（实证）

- **零动作保持**：`a=0` 连续 20 步 → raw env 路径位移 0.000mm；**wrapper 链（真实评估路径）存在一次性暂态**：reset 后 OSC goal 保留构造时的陈旧值（goal_pos 不随 wrapper 链 reset 同步），前 ~40 个零增量步内 eef 向陈旧 goal 漂移 ~25mm，goal 同步后（gap<1mm）hold 稳定（20 步残差漂移 ~4.4mm，重力/气动微振）。含义：① 策略 episode 不受影响（动作恒非零，goal 始终跟随策略目标）；② 滤波器的 hold 在 episode 中段是近似冻结（量级 mm/秒），reset 后立刻持续 hold 会叠加该暂态。
- **满幅动作**：`a=[1,0,…]` 单步 → 实际 eef Δx = **5.46 mm**（设定 50mm；单步实际跟踪约 10.9%，等效速度上限 ~0.11 m/s）；
- **chunk 执行**：策略一次输出 4 个底层动作，顺序执行 4 个底层步（每步 0.05s，一个 chunk = 0.2s）；每底层步后 MuJoCo 接触状态更新；
- **episode 终止**：env_meta `ignore_done=True` → robosuite 永不主动结束，episode 恒为 100 chunks（400 底层步）——与正式重评观测一致。

## 4. 哪些动作维度影响 object×peg 接触状态

- 插入方向：主要为 **Δz**（压入）与 **Δx,Δy**（对中误差）；姿态增量（Δroll/Δpitch）在插入时可能放大孔壁接触；
- **grip 维**：松开（-1）会直接结束夹持接触（gripper-object 归零），滤波器**不得干预 grip 维**（避免掉螺母）；干预只作用于前 6 维位姿增量。

## 5. 力读取时序（滤波器语义的关键）

- 本管线在**每底层步 step 之后**读取 `mj_contactForce`（post-action 状态）；
- 因此第 i 步的滤波决策只能基于 **第 i−1 步之后**的力读数（当前 sim 状态）——即"反应式"制动，非预测式；
- 每 chunk 边界策略重采样一次，滤波器在 4 个底层步各自独立判断（chunk 内可修正未执行的后续动作，这是滤波器相对纯策略的优势通道）。

## 6. 滤波器设计约束（据此实现）

1. 干预仅限位置增量维（0–2），可选姿态维（3–5）；**grip 维（6）永不修改**；
2. ForceStop：超阈值时将位姿增量清零（hold），实测 0.000mm 位移保证协议安全；
3. ForceDamp：按超阈值比例衰减位姿增量（scale = min(1, T/F)，或分段），保留方向；
4. 每底层步记录：阈值档、是否干预、类型、原始/滤波动作差及范数、obj×peg 力、主导接触法向、gripper×env 高能碰撞标记；
5. 滤波器不称为 CBF——无严格障碍函数投影条件，统一命名 **hard safety filter**。
