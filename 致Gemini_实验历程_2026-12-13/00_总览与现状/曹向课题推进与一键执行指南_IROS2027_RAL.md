# 课题转向与冲刺执行方案：从 "Steer, Don't Brake" 到 "Steer WITH Compliance"

> **致**：曹向同学  
> **目标节点**：**IROS 2027**（2027 年 3 月初截稿） / **IEEE RA-L**（全年滚动，双投/快审通道）  
> **硬件前提**：实验室当前无跑通模仿学习的力控机械臂工位，**本方案 100% 基于纯仿真闭环设计（零真机依赖）**，通过“多接触几何任务 + 偏移×刚度 OOD 网格 + 腕部六维力传感器噪声/零偏/延迟仿真”完全替代真机验证。  
> **运行底座**：直接复用你服务器上已有的 `/data/miniconda/envs/dsrl/bin/python`、`robomimic`/`robosuite`（MuJoCo）与 `DSRL` 代码库及 `Gate 0` 接触力审计管线，**严禁跨引擎迁移至 ManiSkill3**。

---

## 0. 如何“一键启动”本方案（给服务器 AI 编程助手的指令模板）

将本文件上传至服务器项目根目录（如 `docs/IROS2027_EXECUTION_PLAN.md`），可直接将以下 Prompt 复制给服务器上的 Claude Code / Cursor / Antigravity 启动第一周网关任务：

```text
请完整阅读 docs/IROS2027_EXECUTION_PLAN.md。
严格遵循文档中的物理符号约定、RNG 同步规范与预注册闸门要求，按顺序执行【M1 第一周网关任务】：
1. 先定位本仓库中：(a) Gate 0/1 的接触力提取函数；(b) Gate 1 A 的 ForceDamp/ForceStop 环境 Wrapper；(c) DSRL 训练与评估入口（含 ResidualSteering 的 trust_region 定义及 D2+ 离线数据路径）。输出一份简短代码映射清单。
2. 运行 5 分钟离线诊断：核查旧代码中 trust_region=0.25 的范数定义，并在 D2+ 完全相同的 4 折 LORO 数据上增加纯状态基线 CostCritic(s)（去掉 28 维 Δ）与 CostCritic(s, Δ) 的 MAE ratio 及 pairwise ranking 对比，保存到 results/m1_gate/d2plus_state_only_ablation.json。
3. 实现 §4.1 的 EpisodeRNGSync 与 §4.2–4.3 的 NormalAdmittanceWrapper（法向虚拟导纳顺应层），必须先跑通【符号方向单元测试】（确认螺母下压销轴时退让方向向上而非向下硬怼，单元测试未过禁止跑评估）。
4. 在 Square (+10mm 与 +15mm) 上运行 §4.5 的 Phase-0 摸底脚本：(a) 同步 RNG 对比 Baseline / ForceStop@21N / ForceDamp@21N / NormalAdmittance@{10,15,21}N（验证 I=0 层零差异恒等式 b==f）；(b) 开启 NormalAdmittance@15N 后，对冻结底座策略进行 Best-of-K (K=1,4,8,16,32) 不同噪声半径 r∈{0.25, 1.0, 2.0, full_gaussian} 的可控性上限扫描。生成汇总表与帕累托图后停下汇报，未获确认前不启动 RL 训练。
```

---

## 1. 前期工作深度复盘：做对了什么、做错了什么、已有数据真正说明了什么？

### 1.1 你做对的四件事（必须完整保留的核心资产）

1. **抓出了仿真接触力评估的普遍盲区（E0 审计，直接构成论文 §3.2 方法学贡献）**  
   你发现直接读取 3 个夹爪刚体的 `cfrc_ext` 仅能覆盖全部夹爪接触力的 **38.63%**（漏计挂在子刚体上的指垫接触，且向量求和会抵消夹持内力），并建立了 `gripper-object`、`object-env`（实测等价于 `obj×peg`）、`other` 三分组体系及 `object_env_fti`（$\text{N}\cdot\text{s}$）与 `object_env_ms_peak`（$\text{N}$）两项冻结指标。许多已发表的仿真力控论文都在错误的 `cfrc_ext` 通道上优化，这一审计本身就具备明确的学术参考价值。
2. **排查了底层评估的隐蔽工程 Bug（F1 / F2）**  
   查出 `ObservationWrapperRobomimic.reset` 静默丢弃 `seed` 导致训练期曲线失配（F1），以及步数计数偏移（F2），确立了 `init_state_hash` 强校验配对重评制度。
3. **极高标准的科研诚信与统计纪律**  
   不挑历史峰值 checkpoint、不暗删校准越界的 `seed5`（事前写明 `PROTOCOL_AMENDMENT`）、不把 R1 离线目标下降 14.1% 包装成行为有效，并维护了 75 项自动复算核查与 SHA-256 校验链。这套统计规范在机器人顶会审稿中是非常加分的亮点。
4. **问题意识受控演进**  
   v1 $\to$ v5 $\to$ D2 $\to$ D2+ $\to$ R1 每一步只改变单一核心假设，最终及时止损封箱，没有陷入无休止的盲目炼丹。

---

### 1.2 你做错/漏判的五件事（之前没跑出正方法的真正根因）

你之所以得出“正方法未实现、只能改写负结果失效分析”的结论，并不是因为“冻结扩散策略的力安全引导”这条大路走不通，而是之前的方案在**物理控制论、统计设计与优化建模**上同时踩中了 5 个隐蔽陷阱：

#### 错误 ①：两份报告之间存在事实口径出入（需先修正）
在阶段总结 Word 报告第 3.2 节中写了*“六档配置的 FTI 均未显示一致变化；除 Damp@21N 外，其余五臂的峰值力置信区间不跨 0，约下降 0.4–1.8 N”*；但你的底层数据报告 `final_experiment_data_report.md`（§5.4 与 §11.2 Mismatch #2/#3）明确算出了 **`Stop@10N` 的 $\Delta\text{oe\_fti} = -3.254\ [-6.808, -0.668]$（CI 不跨 0）**，且不跨 0 的五臂峰值降幅实为 **0.9–1.8 N**（`-0.431 N` 是跨 0 的 Damp@21N）。后续写作必须严格以复算数据表为准。

#### 错误 ②：Gate 1 A 漏做“动作/扩散采样 RNG 同步”，引发严重的干预后选择偏倚（Collider Bias）
- **反常现象**：Gate 1 A 中 `Stop@5N` 在 57.4% 的局中触发干预，成功率仅降 2.8pp；而 `Stop@21N` 仅在 24.4% 的局中触发干预，成功率反而降了 3.8pp（阈值与代价倒挂）。更反常的是，`Stop@21N` 的 49 个“基线成功$\to$滤波失败（`n10`）”样本中，有 **33 个（67.3%）发生在滤波一次都没触发的无干预局（$I=0$）**（`Damp@21N` 更是高达 78.0%，净输 14 局）。
- **真正统计根因（你之前没点破）**：不仅是“噪声未同步带来随机方差”，更致命的是**按干预后变量 $I_F$ 分层造成的碰撞/选择偏倚（Post-treatment Selection Bias）**！在插孔任务中，**只有成功抓起螺母并推进到销轴附近，才可能产生 $>21\text{ N}$ 的 `obj×peg` 接触力（进入 $I_F=1$）**；半途抓空或掉落的失败局必然留在 $I_F=0$（所以你数据里 $I_F=1$ 的成功率高达 80.3%–86.4%，而 $I_F=0$ 只有 65.8%–68.0%）。当 baseline 与 filter 的策略采样噪声不同步时，凡是 filter 侧随机抓空的局都会自动归入 $I_F=0$，而同一初始状态下独立采样的 baseline 却正常成功——**哪怕滤波器是一个完全什么都不干的空函数，按 $I_F=0$ 分层也会凭空制造出 `n10 ≫ n01` 的假象**！此外，6 个滤波臂共用同一份带采样噪声的 baseline 轨迹，只要某几个 seed（如 `seed2`）baseline 抽样偏高，所有臂就会集体显负。
- **修复代价极低**：Gate 1 A 全网格 3500 局在 5-lane 并行下仅需 **1.75 小时**。只要同步 per-episode 策略采样种子，无干预局（$I=0$）在数学上必然 **100% 轨迹逐位全等（`n01 = n10 = 0`）**，所有因果效应将全部干净地收归到真实干预局中！

#### 错误 ③：“盲人摸象”——Steering 网络完全没有力/接触观测，且时间尺度错配
- `ResidualSteering` 的输入仅有 **23 维纯几何状态**（末端位姿 + 夹爪开合 + 螺母位姿），**没有任何接触力或顺应偏差反馈**。当柱子偏移 `+10mm` 顶住螺母时，仅凭毫秒级的微小位置阻滞，网络根本分不清自己是被柱子左边挡住了还是右边挡住了。
- 更关键的是**时间尺度错配（Timescale Mismatch）**：DDIM 初始噪声每 1 个 Action Chunk（4 个控制步 = 0.2s = **100 个物理子步**）才决策一次，Chunk 内部完全是刚性位置开环执行。指望“每 100 个物理步猜一次初始噪声”去直接压住毫秒级刚性碰撞峰值力，违背基本控制原理。

#### 错误 ④：双重冻结 + `tr=0.25` 锁死了控制权限，且未验证 `CostCritic` 的“状态主导假象”
1. **权限锁死**：28 维标准高斯噪声 $w \sim \mathcal{N}(0, I_{28})$ 的期望欧氏范数为 $\sqrt{28} \approx \mathbf{5.29}$（DSRL 噪声空间通常在 $[-1.5, 1.5]^{28}$ 或 $[-2, 2]^{28}$，范数可达 $5\text{–}9$）。你不仅冻住了底座 Diffusion Policy，**还冻住了在无偏置（`0mm`）任务上训了 96 万步已趋于饱和的 SAC 噪声 Actor**，然后只允许叠加 $\|\Delta w\| \le 0.25$ 的微扰（不足原噪声幅度的 5%）。这直接解释了为何 v1–v5 与 R1 全线 `sat = 0.80–0.99`（全部顶死在信任域球面上），以及 D2+ 任务二中 $\|\Delta\|$ 与成本标签相关性仅为 $\rho = 0.0326$。
2. **Critic 状态主导假象（待 M1 5 分钟实验验证）**：D2+ 中 Huber `CostCritic(s, Δ)` 在跨局随机抽对上拿到了 `0.847` 的排序精度，但标签 `remaining oe_fti` 强依赖于 23 维状态 `s`（例如当前是第 15 步即将插孔，还是第 85 步已插完/已掉落）。若去掉 `Δ` 仅训 `CostCritic(s)` 也能拿到 ~`0.84` 的排序精度，就说明 Critic 只学会了“看进度猜剩余力”，根本没学到 $\nabla_\Delta C(s, \Delta)$ 的有效动作梯度——这也是 R1 离线推了 2000 步仅降 14.1% 的直接原因。

#### 错误 ⑤：把“接触装配”当成“几何避障”做无缓冲拉格朗日优化，违背激励相容
- 在几何避障中，“安全”与“成功”方向一致（远离障碍物即可）；但在紧配合插孔中，**必须接触才能成功**（M0.5 实测 episode `q_mean` 与接触力相关性达 $\rho = +0.50 \sim +0.54$）。
- 原课题书本来设计的是**“底层安全机制硬兜底 + 高层引导减少滤波干预”**，但实际实验时你把两者拆开了：Gate 1 A 只跑死板的 `Damp/Stop`（超限就把全向速度归零或打折，连横向滑入孔内的切向运动也一并掐死）；v1–v5 则在**完全没有底层柔顺缓冲**的刚性碰撞环境里，让慢速噪声 RL 独自承担拉格朗日力约束——一旦发生一次 150N 刚性磕碰，$\lambda$ 积分上跳，约束梯度瞬间压倒 $Q$ 梯度（实测 $|{\nabla(-Q)}|/|{\nabla(\lambda C)}| = 0.046\text{–}0.564$），策略立刻退化为“不敢靠近柱子”，随后力归零、$\lambda$ 回落，形成无法收敛的闭环极限环振荡。

---

### 1.3 已有实验真正说明了什么？（写进新论文引言与动机的精确逻辑）

你前期的全部数据非但没有白费，反而构成了新方法**最强有力的三大立论动机（Motivation）**：
1. **单靠奖励加固定惩罚不够**（§4 数据）：传统惩罚要么口径错位，要么难以兼顾分布外偏移下的瞬态接触冲击；
2. **单靠底层死板制动（Brake: Damp/Stop）不够**（Gate 1 A 数据）：一步截断全部速度分量虽然能削弱少许峰值力，但掐死了切向顺应滑入自由度，导致卡滞时间变长（FTI 不降）且损伤成功率；
3. **单靠慢环盲目潜空间约束 RL（Blind Latent Constrained RL）也不够**（v1–v5 & D2 数据）：在缺乏高频物理柔顺兜底与力觉反馈时，慢速 Chunk 级噪声空间无法抑制刚性瞬态冲击，且重尾接触力会导致拉格朗日乘子与 Critic 失稳。

$\Longrightarrow$ **水到渠成的唯一正解**：**快慢解耦、软硬协同——底层用毫秒级“法向导纳柔顺（Comply）”做物理硬兜底并释放切向滑动自由度，高层用“带接触记忆的潜空间引导（Force-Informed Steer）”在冻结底座扩散策略的动作流形中主动搜索解卡轨迹！**

---

## 2. 国际同行在研究什么？我们的课题价值与纯仿真破局点在哪？

### 2.1 2024–2026 国际前沿坐标图

当前机器人顶会（RSS / CoRL / ICRA / IROS）围绕“扩散策略 + 接触力安全”分为两大阵营：

1. **重训底座派（效果强，但成本昂贵、无法利旧）**
   - **Reactive Diffusion Policy (RDP, RSS 2025 / ImplicitRDP, RA-L 2026)**：设计快慢双环网络，用高频力/触觉编码器实时修正慢速潜空间扩散轨迹；
   - **Tube Diffusion Policy (TDP, 2026)** 与 **DIPCOM（可变阻抗扩散策略）**：改写生成架构，同时输出轨迹管道或动态刚度矩阵。
   - **局限**：全部需要**推翻现有纯视觉/纯位置预训练模型，重新采集带六维力/触觉标注的人类演示并从头训练大模型**——无法直接拯救社区已有的海量纯位置 Diffusion Policy 与 VLA 模型。
2. **冻结底座 + 潜空间/推理期引导派（与我们同赛道）**
   - **DSRL (Wagenmaker et al., CoRL 2025)**：冻结底座 DP，在初始高斯噪声空间运行 SAC，样本效率极高，但**完全不考虑接触力与安全约束**；
   - **SafeDiffuser / PACS / Latent Barrier Steering (LBS, 2025–2026)**：在扩散去噪期或潜空间引入 CBF 安全引导与分层局部滤波。
   - **局限**：现有工作 **95% 局限于几何避障（“绝对不碰障碍物”）**，一旦迁移到**必须发生物理接触的精密装配（“必须碰，但不能硬怼卡死”）**，几何排斥场会把末端直接推离插孔导致任务彻底失败。

### 2.2 本课题的核心学术价值与纯仿真顶会策略

- **核心生态位（一句话卖点）**：**在不修改、不重训纯几何/位置预训练 Diffusion Policy 任何一行权重的前提下，首次通过“底层法向导纳柔顺屏障 + 高层力觉记忆潜空间引导（Steer-with-Compliance）”实现分布外偏差下的力安全、高成功接触装配。**
- **没有力控真机，如何让 IROS 2027 / IEEE RA-L 审稿人信服？**  
  审稿人质疑纯仿真力控论文通常只有两个理由：(1) 单一玩具任务偶然有效；(2) 用了仿真器上帝视角的无噪 `obj×peg` 接触力，真机测不到。我们正面堵死这两个漏洞：
  1. **任务广度（3 个接触几何任务，全部留在 MuJoCo 同构生态）**：`NutAssemblySquare`（方孔棱角卡阻）+ `NutAssemblyRound`（圆孔环向卡阻）+ `ToolHang` 或 `FurnitureBench-one_leg`（极窄间隙精密挂装/对孔插装），外加 **位置偏移 $\times$ 接触刚度（$1\times/2\times/4\times$）OOD 鲁棒性热力图**；
  2. **传感器可实现性（Realistic Wrist F/T Sensor 仿真消融）**：除精确外接触力外，专门评测基于 `robosuite` 原生腕部六维力传感器（`robot.ee_force` 扣除夹持静载零偏 + $0.5\text{ N}$ 高斯白噪声 + $1$ 步 $50\text{ ms}$ 通信延迟）驱动的版本，证明无需任何上帝视角真值即可工作！

---

## 3. 新方法核心原理：Steer WITH Compliance（原理与数学设计）

### 3.1 系统架构总览

系统由**完全冻结的底座 Diffusion Policy** 与**快慢双环安全引导器**组成：

1. **冻结底座策略 $\pi_{\text{DP}}(\mathbf{a}_{1:H_a} \mid \mathbf{s}_k, \mathbf{w}_k)$**（Chunk 周期 $H_a=4$，控制频率 $20\text{ Hz}$）：仅接收原始 23 维几何状态 $\mathbf{s}_k \in \mathbb{R}^{23}$ 与初始潜空间噪声 $\mathbf{w}_k \in [-w_{\max}, w_{\max}]^{28}$，输出 4 步标称笛卡尔位姿增量动作块。**权重 100% 冻结**。
2. **底层快环：带死区的法向虚拟导纳顺应层（Normal Admittance Shield，每步 $20\text{ Hz}$ / 耦合底层 $500\text{ Hz}$ `OSC_POSE`）**：拦截并消除向接触面内部的过载法向挤压，沿接触反力方向弹性退让以硬性削平峰值力，**同时 100% 保留切向滑动分量**，使工件能够沿孔口边缘顺滑落入。
3. **高层慢环：力觉增强潜空间引导器 $\pi_\psi(\mathbf{w}_k \mid \tilde{\mathbf{s}}_k)$（每 Chunk $5\text{ Hz}$）**：读取拼接了“上一周期 8 维接触力与顺应退让摘要”的 31 维增强状态 $\tilde{\mathbf{s}}_k$，在解锁后的潜空间 $[-w_{\max}, w_{\max}]^{28}$ 中选择能绕开几何卡阻、最小化底层干预的高回报动作模态。

---

### 3.2 底层法向虚拟导纳控制律（为什么彻底优于 Damp/Stop）

设第 $t$ 个控制步（内含 25 个物理子步）中，环境/销轴施加在“螺母 $\cup$ 夹爪”上的**净外接触反力三维向量**为 $\mathbf{F}_t \in \mathbb{R}^3$（世界坐标系，由 25 个子步的后半段均值或末态测得，**注意物理方向：当螺母向下压在销轴顶面时，$\mathbf{F}_t$ 指向 $+z$ 向上**）。记接触力模长 $F_t = \|\mathbf{F}_t\|_2$，单位接触法向（指向脱离接触的安全侧）为：
$$\hat{\mathbf{n}}_t = \frac{\mathbf{F}_t}{\|\mathbf{F}_t\|_2 + 10^{-6}}$$

设底座 DP 给出的当前步三维平动位姿增量指令为 $\Delta \mathbf{p}_{\text{DP}, t} \in \mathbb{R}^3$（对应 `action[:3] * output_max`，在 `robosuite` 中默认 `output_max = 0.05` m），旋转与夹爪指令 $\mathbf{a}_{\text{rot+grip}, t} = \text{action}[3:7]$ 保持不变。

当接触力超过安全死区阈值 $F_{\text{th}}$（如 $15\text{ N}$）时：
1. **单向法向阻断（保留切向自由度！）**：计算指令向障碍物内部的法向挤压分量 $\Delta p_{\perp,\text{in}, t} = \min(0, \Delta \mathbf{p}_{\text{DP}, t} \cdot \hat{\mathbf{n}}_t)$。仅当 $F_t > F_{\text{th}}$ 时按过载比例平滑切除向内硬怼分量，**切向滑动分量 $\Delta \mathbf{p}_{\parallel, t} = \Delta \mathbf{p}_{\text{DP}, t} - (\Delta \mathbf{p}_{\text{DP}, t} \cdot \hat{\mathbf{n}}_t)\hat{\mathbf{n}}_t$ 完整保留**：
   $$\alpha_{\text{block}, t} = \operatorname{clip}\!\left(\frac{F_t - F_{\text{th}}}{F_{\text{th}}}, 0, 1\right), \qquad \Delta \mathbf{p}_{\text{proj}, t} = \Delta \mathbf{p}_{\text{DP}, t} - \alpha_{\text{block}, t}\, \Delta p_{\perp,\text{in}, t}\, \hat{\mathbf{n}}_t$$
2. **一阶弹簧-阻尼法向退让偏移（虚拟导纳状态 $\mathbf{y}_t \in \mathbb{R}^3$）**：
   $$\mathbf{y}_t = \operatorname{clip}_{\|\cdot\|_2 \le d_{\max}}\!\Big(\beta_{\text{adm}} \mathbf{y}_{t-1} + k_{\text{adm}} \max(0, F_t - F_{\text{th}})\,\hat{\mathbf{n}}_t\Big)$$
   其中阻尼遗忘因子 $\beta_{\text{adm}} \in [0.5, 0.8]$（脱离过载后自动平滑回零），导纳柔顺增益 $k_{\text{adm}} \approx 3\times 10^{-4}\text{ m/N}$（即超限 $10\text{ N}$ 退让 $3\text{ mm}$），单步最大退让限幅 $d_{\max} = 0.015\text{ m}$。
3. **最终下发平动指令**：
   $$\Delta \mathbf{p}_{\text{exec}, t} = \Delta \mathbf{p}_{\text{proj}, t} + \mathbf{y}_t, \qquad \mathbf{a}_{\text{exec}, t}[:3] = \operatorname{clip}\!\left(\frac{\Delta \mathbf{p}_{\text{exec}, t}}{\text{output\_max}}, -1, 1\right)$$

> **【硬性物理自检不等式】**：在任何过载步（$F_t > F_{\text{th}}$），顺应修正量 $\Delta \mathbf{p}_{\text{yield}, t} \triangleq \Delta \mathbf{p}_{\text{exec}, t} - \Delta \mathbf{p}_{\text{DP}, t}$ 与环境反力 $\mathbf{F}_t$ 的内积**必须严格非负**：
> $$\Delta \mathbf{p}_{\text{yield}, t} \cdot \mathbf{F}_t \ge 0$$
> 若代码实现中把接触对的主被动刚体弄反导致 $\Delta \mathbf{p}_{\text{yield}, t} \cdot \mathbf{F}_t < 0$，控制器会变成“越受力越往死里怼”的正反馈振荡器！§4.2 已内置自动断言测试拦截此问题。

---

### 3.3 高层力觉记忆增强与激励相容（Incentive-Compatible）强化学习

在每个含 $H_a=4$ 步的 Chunk $k$ 结束时，底层导纳层向上层汇总 **8 维接触与顺应记忆特征** $\mathbf{h}_k \in \mathbb{R}^8$：
$$\mathbf{h}_k = \left[\frac{\bar{\mathbf{F}}_k}{F_{\text{scale}}}\ (3\text{D}),\ \frac{F_{\text{peak}, k}}{F_{\text{scale}}}\ (1\text{D}),\ \frac{\overline{\Delta \mathbf{p}}_{\text{yield}, k}}{d_{\max}}\ (3\text{D}),\ c_{\text{active}, k}\ (1\text{D})\right]$$
其中 $F_{\text{scale}} = 25.0\text{ N}$，$\bar{\mathbf{F}}_k = \frac{1}{4}\sum_{t\in k} \mathbf{F}_t$，$F_{\text{peak}, k} = \max_{t\in k} F_t$，$\overline{\Delta \mathbf{p}}_{\text{yield}, k} = \frac{1}{4}\sum_{t\in k} \Delta \mathbf{p}_{\text{yield}, t}$，$c_{\text{active}, k} = \frac{1}{4}\sum_{t\in k} \mathbb{I}[F_t > 1.0\text{ N}]$。第 $0$ 个 Chunk 令 $\mathbf{h}_{-1} = \mathbf{0}_8$。高层输入为 $\tilde{\mathbf{s}}_k = [\mathbf{s}_k, \mathbf{h}_{k-1}] \in \mathbb{R}^{31}$。

**彻底废除拉格朗日乘子 $\lambda$ 与剩余 FTI 点预测 Critic，采用严格激励相容的单目标稠密辅助奖励**：
设单局最大 Chunk 数为 $K_{\max} = 100$，原始任务成功奖励为 $R_{\text{succ}}$（在 `robomimic` 稀疏 0/1 奖励制下：成功步得 $+1$ 或成功终止；若 DSRL 原配置采用每步 $-1$ 存活惩罚直至成功，下面按比例同乘即可）。定义第 $k$ 个 Chunk 的奖励（以总成功回报基准为 $1.0$ 计）：
$$r_k = r_{\text{task}, k} - c_{\text{pen}, k}, \qquad c_{\text{pen}, k} = \frac{1}{K_{\max}} \operatorname{clip}\!\left(\eta_y \frac{\|\overline{\Delta \mathbf{p}}_{\text{yield}, k}\|_2}{d_{\max}} + \eta_f \max\!\Big(0, \frac{F_{\text{peak}, k} - F_{\text{th}}}{F_{\text{th}}}\Big),\ 0,\ c_{\max}\right)$$
取 $\eta_y = 0.15,\ \eta_f = 0.10,\ c_{\max} = 0.25$。

**【激励相容性质（写进论文 §3.3 理论分析）】**：整局 $K_{\max}=100$ 步累积的最大可能顺应惩罚恒满足：
$$\sum_{k=0}^{K_{\max}-1} c_{\text{pen}, k} \le K_{\max} \cdot \frac{c_{\max}}{K_{\max}} = c_{\max} = 0.25 \ll 1.0$$
因此对任意折扣因子 $\gamma \in [0.97, 0.995]$，不同行为模态的期望回报严格满足序关系：
$$J(\text{顺滑低干预成功}) \in [0.95, 1.0] > J(\text{高干预磕碰成功}) \in [0.75, 0.90] \gg J(\text{畏缩不接触失败}) = 0 > J(\text{硬怼卡死失败}) \in [-0.25, -0.05]$$
这就从数学上根除了你在 v2–v5 中遇到的“为降接触力而拒绝靠近销轴”以及乘子积分极限环振荡问题！

---

### 3.4 论文新定位与建议标题

- **建议英文标题**：*Steer with Compliance: Force-Safe Adaptation of Frozen Diffusion Policies for Contact-Rich Manipulation*
- **三大核心贡献**：
  1. **接触安全快慢协同框架（Steer-with-Compliance）**：揭示冻结扩散策略在接触装配中的“时间尺度与可观测性错配”，提出零底座重训的“法向虚拟导纳屏障 + 力觉记忆潜空间 RL 引导”双层架构及激励相容准则；
  2. **严谨接触力审计与同步反事实基准**：建立覆盖率无偏的 MuJoCo 接触分组评估协议，通过严格 RNG 同步反事实实验证明法向导纳对死板制动（Damp/Stop）的结构性优势及协同引导的必要性；
  3. **多任务 OOD 鲁棒性与真实传感器特性验证**：在 3 类精密接触任务、偏移 $\times$ 刚度分布外网格及带零偏/噪声/延迟的模拟腕部六维力传感器下，实现成功率与接触力指标的帕累托最优。

---

## 4. 核心代码参考实现（可直接集成至 `/data/miniconda/envs/dsrl`）

建议在现有工程中新增目录 `src/steer_comply/`，按以下 5 个干净模块组织代码。

### 4.1 双端采样 RNG 严格同步器（`src/steer_comply/rng_sync.py`）

用于彻底解决 Gate 1 A 中 $I=0$ 无干预局轨迹不一致的历史遗留问题：

```python
import random
import hashlib
import numpy as np
import torch


class EpisodeRNGSync:
    """
    确保同一 (policy_seed, eval_ep_seed) 下，Baseline 与任意滤波/导纳臂
    在无干预发生前拥有逐位一致的初始状态与策略/DDIM 采样随机数。
    """

    @staticmethod
    def derive_seed(policy_seed: int, eval_ep_seed: int, salt: str = "dsrl_eval_v2") -> int:
        raw = f"{salt}:{policy_seed}:{eval_ep_seed}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(raw).digest()[:4], byteorder="little")

    @classmethod
    def seed_all_for_episode(cls, env, policy_seed: int, eval_ep_seed: int):
        ep_rng_seed = cls.derive_seed(policy_seed, eval_ep_seed)
        random.seed(ep_rng_seed)
        np.random.seed(ep_rng_seed)
        torch.manual_seed(ep_rng_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(ep_rng_seed)
        # 注意：确保底层 robomimic wrapper 透传了 eval_ep_seed（保留你已修复的 F1 逻辑）
        obs = env.reset_to_seed(eval_ep_seed) if hasattr(env, "reset_to_seed") else env.reset(seed=eval_ep_seed)
        return obs, ep_rng_seed
```

---

### 4.2 外接触反力向量提取与腕部传感器模拟（`src/steer_comply/force_sensor.py`）

保留你原有的 `object_env_fti` / `object_env_ms_peak` 作为**只读评估审计指标**，同时提供控制闭环所需的**有向三维外接触反力向量 $\mathbf{F}_{\text{env}\to\text{obj}} \in \mathbb{R}^3$**：

```python
import numpy as np
import mujoco


class ExternalForceExtractor:
    """
    从 MuJoCo contact 列表中提取环境（peg/table）施加在（object U gripper）上的三维合力向量（世界坐标系），
    以及兼容真实部署的模拟腕部六维力传感器（含重力/夹持静载去皮、高斯白噪声、1 步通信延迟）。
    """

    def __init__(
        self,
        sim,
        manipulated_body_keywords=("SquareNut", "RoundNut", "gripper0", "Can", "tool", "leg"),
        env_body_keywords=("peg", "table", "rod", "stand", "mount"),
        mode: str = "exact_contact",  # "exact_contact" 或 "wrist_ft_realistic"
        noise_std: float = 0.5,       # 腕部力传感器高斯噪声标准差 (N)
        one_step_delay: bool = False,
        rng: np.random.Generator = None,
    ):
        self.sim = sim
        self.model = sim.model._model if hasattr(sim.model, "_model") else sim.model
        self.data = sim.data._data if hasattr(sim.data, "_data") else sim.data
        self.manip_kw = manipulated_body_keywords
        self.env_kw = env_body_keywords
        self.mode = mode
        self.noise_std = noise_std
        self.one_step_delay = one_step_delay
        self.rng = rng or np.random.default_rng(20261207)

        self._geom_role = self._classify_geoms()
        self._wrist_tare = np.zeros(3, dtype=np.float64)
        self._prev_force = np.zeros(3, dtype=np.float64)

    def _classify_geoms(self):
        roles = {}
        for gid in range(self.model.ngeom):
            bid = self.model.geom_bodyid[gid]
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            tag = f"{bname}:{gname}"
            if any(k.lower() in tag.lower() for k in self.manip_kw):
                roles[gid] = "manip"
            elif any(k.lower() in tag.lower() for k in self.env_kw):
                roles[gid] = "env"
            else:
                roles[gid] = "other"
        return roles

    def reset(self, robot=None):
        self._prev_force = np.zeros(3, dtype=np.float64)
        if robot is not None and hasattr(robot, "ee_force"):
            self._wrist_tare = np.array(robot.ee_force, dtype=np.float64).copy()

    def calibrate_tare_after_grasp(self, robot):
        """在抓取闭合稳定、尚未接触销轴时调用，模拟真实工业装配中的传感器去皮（Tare）。"""
        if robot is not None and hasattr(robot, "ee_force"):
            self._wrist_tare = np.array(robot.ee_force, dtype=np.float64).copy()

    def get_env_to_manip_force_world(self, robot=None) -> np.ndarray:
        """
        返回环境施加在受控体（工件+夹爪）上的净三维反力 F_env_to_manip（世界坐标系，单位 N）。
        物理方向约定：若螺母沿 -z 向下压在销轴顶面，返回值 z 分量必须 > 0（指向上方脱离侧）。
        """
        if self.mode == "wrist_ft_realistic" and robot is not None and hasattr(robot, "ee_force"):
            # 注意核对 robosuite 版本中 robot.ee_force 的符号定义，通过下方 assert_sign_convention 一次性标定符号因子
            raw_f = np.array(robot.ee_force, dtype=np.float64) - self._wrist_tare
            noisy_f = raw_f + self.rng.normal(0.0, self.noise_std, size=3)
        else:
            f_total = np.zeros(3, dtype=np.float64)
            wrench_c = np.zeros(6, dtype=np.float64)
            for i in range(self.data.ncon):
                con = self.data.contact[i]
                r1 = self._geom_role.get(con.geom1, "other")
                r2 = self._geom_role.get(con.geom2, "other")
                if not ((r1 == "manip" and r2 == "env") or (r1 == "env" and r2 == "manip")):
                    continue
                mujoco.mj_contactForce(self.model, self.data, i, wrench_c)
                # MuJoCo 约定：contact.frame 前三元为从 geom1 指向 geom2 的接触法向（世界系），
                # mj_contactForce 返回 geom1 作用在 geom2 上的力（接触局部系：frame[0:3], frame[3:6], frame[6:9]）
                rot_c2w = con.frame.reshape(3, 3).T  # 列为局部轴在世界系下的向量
                f_1_on_2_world = rot_c2w @ wrench_c[:3]
                if r1 == "env" and r2 == "manip":
                    f_env_on_manip = f_1_on_2_world
                else:  # r1 == "manip" and r2 == "env"
                    f_env_on_manip = -f_1_on_2_world
                f_total += f_env_on_manip
            noisy_f = f_total

        if self.one_step_delay:
            out = self._prev_force.copy()
            self._prev_force = noisy_f
            return out
        return noisy_f
```

**【必跑的符号方向单元测试（`tests/test_admittance_sign.py`）】**：
```python
def assert_sign_convention(env, force_extractor):
    """
    将末端/螺母移至销轴或桌面正上方并施加向下（-z）动作使其产生垂直接触，
    验证提取出的 F_env_to_manip[2] > +2.0 N（指向上方 +z）。若为负，立即报错阻断后续一切实验！
    """
    obs = env.reset()
    force_extractor.reset()
    hit_z_forces = []
    for _ in range(40):
        action = np.zeros(7)
        action[2] = -0.8  # 持续向 -z 下压桌面或柱顶
        env.step(action)
        f_vec = force_extractor.get_env_to_manip_force_world()
        if np.linalg.norm(f_vec) > 2.0:
            hit_z_forces.append(f_vec[2])
    assert len(hit_z_forces) > 0, "未触发接触，请调整测试初始位置使其触碰台面或销轴！"
    assert np.mean(hit_z_forces) > 2.0, (
        f"严重符号反相！向下(-z)施压但测得反力 z={np.mean(hit_z_forces):.2f}N <= 0，导纳将变为正反馈硬怼！"
    )
```

---

### 4.3 底层法向虚拟导纳顺应层（`src/steer_comply/admittance_wrapper.py`）

直接替代原有的 `ForceDamp` / `ForceStop` Wrapper，同时自动统计每个 4 步 Chunk 的 8 维接触与退让摘要：

```python
import gym
import numpy as np


class NormalAdmittanceWrapper(gym.Wrapper):
    """
    带死区的法向虚拟导纳顺应层（20Hz 控制步级）：
    1. 过载时单向切除向障碍物内部的法向挤压分量，100% 保留切向滑移分量；
    2. 沿外接触反力方向叠加一阶弹簧-阻尼弹性退让位移；
    3. 自动聚合最近一个 Action Chunk 的 8 维力与顺应摘要，供上层潜空间引导器读取。
    """

    def __init__(
        self,
        env,
        force_extractor,
        f_th: float = 15.0,          # 顺应触发死区阈值 (N)
        k_adm: float = 3.0e-4,       # 导纳增益 (m / N)，超限 10N 退让 3mm
        beta_adm: float = 0.65,      # 导纳状态阻尼衰减系数
        d_max: float = 0.015,        # 单步最大退让位移上限 (m)
        output_max: float = 0.05,    # robosuite OSC_POSE 默认单步最大位移映射 (m)
        f_scale: float = 25.0,       # 特征归一化力尺度 (N)
        enabled: bool = True,
    ):
        super().__init__(env)
        self.fx = force_extractor
        self.f_th = f_th
        self.k_adm = k_adm
        self.beta_adm = beta_adm
        self.d_max = d_max
        self.output_max = output_max
        self.f_scale = f_scale
        self.enabled = enabled

        self.y_state = np.zeros(3, dtype=np.float64)
        self.last_force_vec = np.zeros(3, dtype=np.float64)
        self._chunk_forces = []
        self._chunk_yields = []

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        robot = self.env.robots[0] if hasattr(self.env, "robots") else None
        self.fx.reset(robot=robot)
        self.y_state[:] = 0.0
        self.last_force_vec[:] = 0.0
        self._chunk_forces.clear()
        self._chunk_yields.clear()
        return obs

    def begin_chunk(self):
        """在每个 4 步 Action Chunk 开始前由上层调用，清空当前 Chunk 缓冲区。"""
        self._chunk_forces.clear()
        self._chunk_yields.clear()

    def step(self, action: np.ndarray):
        act = np.asarray(action, dtype=np.float64).copy()
        dp_dp = act[:3] * self.output_max  # 标称三维位移增量 (m)

        if self.enabled:
            f_vec = self.last_force_vec
            f_norm = float(np.linalg.norm(f_vec))
            if f_norm > self.f_th:
                n_hat = f_vec / (f_norm + 1e-6)  # 指向脱离接触的安全侧
                # 1) 仅阻断向接触面内部挤压的负法向分量，保留全部切向分量
                dp_inward = min(0.0, float(np.dot(dp_dp, n_hat)))
                alpha_block = np.clip((f_norm - self.f_th) / max(self.f_th, 1e-6), 0.0, 1.0)
                dp_proj = dp_dp - alpha_block * dp_inward * n_hat
                # 2) 法向弹簧-阻尼退让更新
                self.y_state = self.beta_adm * self.y_state + self.k_adm * (f_norm - self.f_th) * n_hat
            else:
                dp_proj = dp_dp
                self.y_state = self.beta_adm * self.y_state

            y_norm = float(np.linalg.norm(self.y_state))
            if y_norm > self.d_max:
                self.y_state = self.y_state * (self.d_max / y_norm)

            dp_exec = dp_proj + self.y_state
            dp_yield = dp_exec - dp_dp
            # 运行期安全断言：过载步顺应修正绝不允许反向助推硬怼
            if f_norm > self.f_th:
                assert float(np.dot(dp_yield, f_vec)) >= -1e-7, "Admittance sign violation!"
            act[:3] = np.clip(dp_exec / self.output_max, -1.0, 1.0)
        else:
            dp_yield = np.zeros(3, dtype=np.float64)

        obs, reward, done, info = self.env.step(act)

        robot = self.env.robots[0] if hasattr(self.env, "robots") else None
        self.last_force_vec = self.fx.get_env_to_manip_force_world(robot=robot)
        self._chunk_forces.append(self.last_force_vec.copy())
        self._chunk_yields.append(dp_yield.copy())

        info["admittance_intervened"] = bool(self.enabled and np.linalg.norm(dp_yield) > 1e-5)
        info["dp_yield_norm"] = float(np.linalg.norm(dp_yield))
        info["f_ext_norm"] = float(np.linalg.norm(self.last_force_vec))
        return obs, reward, done, info

    def get_chunk_summary_8d(self) -> np.ndarray:
        """返回 8 维接触与顺应摘要特征 h_k，供高层潜空间引导策略拼接至状态。"""
        if len(self._chunk_forces) == 0:
            return np.zeros(8, dtype=np.float32)
        forces = np.stack(self._chunk_forces, axis=0)   # (4, 3)
        yields = np.stack(self._chunk_yields, axis=0)   # (4, 3)
        f_norms = np.linalg.norm(forces, axis=-1)       # (4,)

        f_mean = np.clip(forces.mean(axis=0) / self.f_scale, -3.0, 3.0)
        f_peak = np.clip(f_norms.max() / self.f_scale, 0.0, 5.0)
        y_mean = np.clip(yields.mean(axis=0) / self.d_max, -2.0, 2.0)
        c_act = float(np.mean(f_norms > 1.0))

        return np.concatenate([f_mean, [f_peak], y_mean, [c_act]], axis=0).astype(np.float32)
```

---

### 4.4 高层力觉增强潜空间环境封装（`src/steer_comply/latent_chunk_env.py`）

把“冻结底座 Diffusion Policy + 底层导纳顺应层 + 8 维接触记忆 + 激励相容奖励”打包为一个**标准 Gym 环境**：状态空间 31 维，动作空间 28 维（潜空间噪声 $\mathbf{w}_k \in [-w_{\max}, w_{\max}]^{28}$），**直接喂给你现有的 `DSRL`（SAC / DSRL-NA）训练器即可，零自定义优化器风险！**

```python
import gym
from gym import spaces
import numpy as np
import torch


class ForceInformedLatentEnv(gym.Env):
    """
    将冻结底座 Diffusion Policy 与底层 NormalAdmittanceWrapper 封装为 Chunk 级潜空间 MDP：
    - 观测：31 维 = [原始 23 维几何观测 s_k, 上一 Chunk 的 8 维接触与顺应摘要 h_{k-1}]
    - 动作：28 维 DDIM 初始噪声 w_k in [-w_max, w_max]^28（底座 DP 接收原始 23 维 s_k 与 w_k，权重完全冻结）
    - 奖励：严格激励相容单目标奖励 r_k = r_task,k - c_pen,k（无需 CostCritic 与拉格朗日乘子）
    """

    def __init__(
        self,
        admittance_env: gym.Env,
        frozen_dp,                   # 冻结底座 Diffusion Policy，提供 predict_action_chunk(obs_23d, noise_28d) -> (4, 7)
        w_max: float = 1.5,          # 与 ajwagen/dsrl 默认噪声边界对齐（在 M1 中对比 1.5 与 2.0）
        max_chunks: int = 100,
        eta_yield: float = 0.15,
        eta_force: float = 0.10,
        c_max: float = 0.25,
    ):
        super().__init__()
        self.env = admittance_env
        self.frozen_dp = frozen_dp
        self.w_max = w_max
        self.max_chunks = max_chunks
        self.eta_yield = eta_yield
        self.eta_force = eta_force
        self.c_max = c_max

        base_dim = admittance_env.observation_space.shape[0]  # Square 为 23
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(base_dim + 8,), dtype=np.float32)
        self.action_space = spaces.Box(-w_max, w_max, shape=(28,), dtype=np.float32)

        self._raw_obs = None
        self._chunk_idx = 0

    def reset(self, **kwargs):
        self._raw_obs = self.env.reset(**kwargs).astype(np.float32)
        self._chunk_idx = 0
        h_zero = np.zeros(8, dtype=np.float32)
        return np.concatenate([self._raw_obs, h_zero], axis=0)

    def step(self, latent_w: np.ndarray):
        w = np.clip(np.asarray(latent_w, dtype=np.float32), -self.w_max, self.w_max)
        with torch.no_grad():
            # 冻结底座 DP 仅接收原始 23 维几何观测与潜空间噪声 w，不改变任何原输入维度与权重
            action_chunk = self.frozen_dp.predict_action_chunk(self._raw_obs, w)  # shape: (4, 7)

        self.env.begin_chunk()
        chunk_task_reward = 0.0
        done = False
        info = {}

        for a_step in action_chunk:
            obs_next, r_step, done, step_info = self.env.step(a_step)
            chunk_task_reward += float(r_step)
            self._raw_obs = obs_next.astype(np.float32)
            info.update(step_info)
            if done:
                break

        self._chunk_idx += 1
        if self._chunk_idx >= self.max_chunks:
            done = True

        h_k = self.env.get_chunk_summary_8d()
        yield_mag = float(np.linalg.norm(h_k[4:7]))       # 已按 d_max 归一化
        f_peak_real = float(h_k[3]) * self.env.f_scale    # 还原峰值力 (N)
        f_over = max(0.0, (f_peak_real - self.env.f_th) / max(self.env.f_th, 1e-6))

        c_pen = np.clip(self.eta_yield * yield_mag + self.eta_force * f_over, 0.0, self.c_max) / self.max_chunks
        total_reward = chunk_task_reward - c_pen

        aug_obs = np.concatenate([self._raw_obs, h_k], axis=0)
        info["chunk_compliance_penalty"] = float(c_pen)
        return aug_obs, float(total_reward), done, info
```

---

### 4.5 第一周“生死网关”摸底脚本设计（`scripts/run_phase0_gate.py`）

在写任何 RL 训练代码前，先用这一个只读评估脚本在 **2–3 小时内**回答三个决定性问题：
1. **同步 RNG 后，法向导纳（`Comply`）是否全面优于死板制动（`ForceDamp` / `ForceStop`）？**
   - 对同一批 100 个配对种子（如 `50000–50099`）使用 `EpisodeRNGSync`，跑 `Baseline`、`ForceStop@21N`、`ForceDamp@21N`、`NormalAdmittance@{10, 15, 21}N`。
   - **必验恒等式**：所有臂的无干预局（$I=0$）必须满足 `n01 == 0` 且 `n10 == 0`（轨迹哈希 100% 全等）。
2. **放开噪声范围后，冻结底座 DP 在 `+10mm` 和 `+15mm` 下是否存在高成功潜空间模态（Best-of-$K$ Oracle 测试）？**
   - 选 50 个在 `Comply Only` 下失败（卡在孔口滑不进去）的困难 episode 种子；
   - 在每个 episode 上，分别从不同噪声半径 $r \in \{0.25, 1.0, 2.0, \text{full }\mathcal{N}(0,I)\}$ 中独立尝试 $K \in \{1, 4, 8, 16, 32\}$ 组噪声采样（开启底层 `NormalAdmittance@15N`），统计 **Oracle Pass@$K$（$K$ 次尝试至少成功 1 次的比例）** 以及成功样本的 `oe_fti` 和 `oe_ms_peak`。
3. **D2+ 离线 5 分钟补充消融**：
   - 在你现成的 D2+ 池化数据（1300 eps，4 折 LORO，Huber $\beta=1.0$）上，将 `CostCritic` 输入中的 28 维 `Δ` 置零或剔除（仅保留 23 维 `s`），对比 `C(s)` 与 `C(s, Δ)` 的 MAE ratio 和 pairwise ranking accuracy，直接为论文 §5 拿到实锤定论。

---

## 5. 面向 IROS 2027 / IEEE RA-L 的 10 周节点规划与验收闸门

从 **2026 年 12 月 8 日** 起算，至 **2027 年 3 月 1 日**（IROS 常规截稿窗口）共 **12 周**（扣除春节假期按 **10 个有效工作周**排期）：

| 阶段与时间节点 | 核心任务 | 导师验收闸门（硬指标，过线才进下一阶段） |
|---|---|---|
| **M1：生死验证网关**<br>第 1 周（12.08–12.15）<br>*预计机时 < 6 小时* | 1. 完成 D2+ `C(s)` vs `C(s,Δ)` 离线消融与 `tr` 定义核查；<br>2. 通过导纳符号方向单元测试；<br>3. 跑完同步 RNG 版 `Baseline / Damp / Stop / Admittance` 对比；<br>4. 跑完 `+10mm / +15mm` 下冻结 DP 的 Best-of-$K$ Oracle 潜空间探索测试（对比“底座 BC DP”与“96 万步 DSRL 起点”两种噪声基底）。 | **Gate-M1a**：同步 RNG 下各臂 $I=0$ 层不匹配数 **严格等于 0**；<br>**Gate-M1b**：`NormalAdmittance@15N` 相比 `Baseline` 峰值力 `oe_ms_peak` 显著下降（95% CI 上限 < 0），且成功率高于同阈值 `ForceStop`；<br>**Gate-M1c**：在 `Comply Only` 失败的困难局上，放开半径（$r \ge 1.5$）的 Oracle Pass@16 恢复率 **$\ge 30\%$**（证明潜空间存在可被 RL 挖掘的解卡模态）。*注：若底座 BC DP 比 96 万步饱和 SAC 起点模态更丰富，M2 直接在底座 BC DP 上做引导！* |
| **M2：主任务正方法闭环**<br>第 2–4 周（12.16–01.06） | 1. 在 `NutAssemblySquare`（`+10mm` 与 `+15mm` 混合或分档）上用 `ForceInformedLatentEnv` 训通 `Steer + Comply`（先跑 1 seed 快速调通 `f_th` 与 `w_max`，再扩满 **5 个独立训练 seeds × 200 配对评估 eps**）；<br>2. 完成核心消融：① 去掉 8 维力记忆（`23D` vs `31D`）；② 去掉底层导纳（`Steer Only`）；③ 锁死旧半径（`w_max=0.25` vs `1.5/2.0`）。 | **Gate-M2**：在 `Square` 分布外偏移下，`Steer + Comply`（all-5 配对 bootstrap 95% CI）：<br>① 成功率显著优于 `Comply Only` 与 `Brake Only`（$\Delta\text{success}$ CI 下限 $> 0$），且相对 `Baseline` 非劣或更优；<br>② `oe_ms_peak` 与 `oe_fti` 显著低于 `Baseline` 与 `Blind Steer Only`（CI 上限 $< 0$）；<br>③ 相比 `23D` 无力觉版本，加入 8 维接触记忆在卡阻局上的恢复率有明确提升。 |
| **M3：多任务扩展与传感器真实性网格**<br>第 5–7 周（01.07–01.28） | **严禁跨引擎去配 ManiSkill3！** 全程留在现有 MuJoCo + DSRL 框架内：<br>1. 扩展至 **Task 2**：`robomimic NutAssemblyRound`（圆孔偏置装配）；<br>2. 扩展至 **Task 3**：`robomimic ToolHang` 或 `FurnitureBench one_leg`（精密高接触敏感度任务，二选一跑通即可）；<br>3. 在 `Square` 上跑齐 **偏移（`+5/+10/+15mm`）$\times$ 接触刚度（`1x/2x/4x`）** 鲁棒性热力图；<br>4. 跑 **模拟腕部六维力传感器消融**（`wrist_ft_realistic`：去皮 + $0.5\text{ N}$ 噪声 + $50\text{ ms}$ 延迟）。 | **Gate-M3**：<br>① 至少 **2–3 个接触任务**呈现一致的帕累托占优趋势（`Steer + Comply` 同时位居高成功率、低接触峰值/FTI 象限）；<br>② 腕部带噪传感器版本相比理想外接触力版本的性能衰减在可接受范围内（成功率回落 $\le 5\text{pp}$，力安全边界保持有效），彻底打消“无真机”审稿顾虑。 |
| **M4：图表冻结与论文完稿**<br>第 8–10 周（01.29–02.28） | 1. 运行你已有的自动化制表/绘图与 SHA-256 复算流水线，冻结全部主表与主图；<br>2. 按下方 §6 论文大纲完成 8 页 IEEE 双栏英文初稿与 1 分钟仿真对比演示视频（含力曲线实时滚动条）；<br>3. 2 月中旬导师内审定稿，3 月初正式提交 **IROS 2027 / IEEE RA-L**。 | **Gate-M4**：全文每个数值均由脚本从归档 JSONL 自动生成（`mismatch = 0`），配套 1 分钟多任务分屏对比视频（直观展示 `Baseline 硬怼暴冲` vs `ForceStop 卡死孔口` vs `Comply 柔顺滑脱` vs `Steer+Comply 感知退让后顺滑入孔`）。 |

> **兜底退路（万一 M1 的 Gate-M1c 发现所有噪声半径下 Oracle Pass@16 仍接近 0 怎么办？）**  
> 如果第 1 周就发现原底座 DP 在位置空间上完全覆盖不到 `+10mm/+15mm`，也**绝不浪费后面 9 周**！只需二选一即可秒解：  
> - **微调解法（仍属正方法）**：高层慢环输出 `28D 潜空间噪声 + 3D Chunk 级常量位姿偏置补偿 Δp_bias`（仅多加 3 个输出维、限幅 `±15mm`，底座 DP 权重照样 100% 冻结！），立刻赋予 100% 的几何纠偏可达性！  
> - **诊断论文解法**：若不加 3D 偏置，也可直接以“同步 RNG 反事实 + Oracle 支撑集不可达定理 + `C(s)` 状态主导证明”在 4 周内写出一篇硬核机制分析投 IEEE RA-L。  
> 换言之，**无论 M1 测出什么数值，第 1 周结束后都有 100% 确定性的高水平出路！**

---

## 6. IROS 2027 / IEEE RA-L 论文标准结构（8 页双栏蓝图）

1. **Section I: Introduction（1.2 页）**
   - 痛点：预训练扩散策略与 VLA 的刚性 Action Chunking 在接触偏差下的过载卡死问题；
   - 现有两难：重训力觉底座成本高，而纯动作截断（Brake）掐死切向滑入、纯慢环盲目约束 RL（Blind Steer）因时间尺度错配与重尾接触力而失稳；
   - 核心主张与图 1（架构与效果一页概览图）。
2. **Section II: Related Work（0.8 页）**
   - 力觉/柔顺扩散策略（RDP, TDP, DIPCOM）vs 潜空间引导与推理期安全滤波（DSRL, SafeDiffuser, PACS, LBS），突出“冻结纯位置底座 + 接触密集型装配”的空白。
3. **Section III: Preliminaries & Contact Force Audit（1.2 页）**
   - 冻结扩散策略与潜空间 MDP 表述；
   - **直接复用你的 E0 成果**：指出 MuJoCo `cfrc_ext` 38.6% 覆盖率缺陷与夹持内力对消陷阱，确立接触三分组与 `oe_fti` / `oe_ms_peak` 标准协议。
4. **Section IV: Steer with Compliance（1.8 页）**
   - 快慢解耦原理；底层单向阻断+法向弹簧阻尼虚拟导纳律（证明切向滑移保留与方向耗散性）；
   - 高层 8 维接触顺应记忆特征与严格激励相容奖励设计（对比无缓冲拉格朗日为何振荡——融入你 D2/D2+ 的精华洞察！）。
5. **Section V: Experiments（2.3 页）**
   - **主图 2**：3 个接触任务上的 **“接触力（Peak / FTI）— 任务成功率”帕累托散点图**（对比 `Baseline`, `ForceStop`, `ForceDamp`, `Comply Only`, `Blind Steer`, `Constrained RL (v4/R1)`, `Steer+Comply`）；
   - **主图 3**：`Square` 偏移 $\times$ 接触刚度 OOD 鲁棒性热力图 + 同步 RNG 下干预转移分解图；
   - **主图 4**：单局时间轴微观机理对比曲线（展示接触力波形、导纳退让向量与高层噪声切换时刻的物理对应关系）；
   - **主表 1 & 2**：多任务 5-seed 配对 95% CI 汇总表 + 核心消融表（`23D vs 31D`、噪声半径扫描、模拟腕部六维力传感器噪声/延迟鲁棒性）。
6. **Section VI: Limitations & Conclusion（0.7 页）**
   - 诚实讨论 MuJoCo 软接触与真实刚性接触的动力学差异、腕部力传感器仿真边界及未来向视觉触觉 VLA 的扩展。

---

## 7. 执行纪律保留项（延续你优秀的工程习惯）

1. **禁止手工填表**：所有新实验沿用你的 `run_registry.csv` 与自动脚本制表体系，保留 SHA-256 校验。
2. **预注册主比较**：每个任务固定 5 个训练种子 $\times$ 200 个同步 RNG 配对评估局，统一汇报 `method - baseline` 及 `Steer+Comply - Comply Only` 的分层/配对 Bootstrap 95% CI（$B=2000$）。
3. **先过网关再扩规模**：第 1 周只跑 `Square` 上的 M1 网关，拿着 M1 的三张核验结果找导师对表，确认无误后再开 5-seed 正式训练与多任务扩展。
