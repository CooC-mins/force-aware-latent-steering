# 正方法 v2 导师批复与一键执行书（致曹向及 Kimi Code / DeepSeek 团队）

> **签发日期**：2026-12-16  
> **目标节点**：**IROS 2027 主会**（2027 年 3 月初截稿） + **IEEE RA-L**（双保险）  
> **核心裁决**：**正式批准《正方法 v2 立项建议书》的选项 B（启动正方法 v2 pilot，周期 10–14 天，12 月 30 日前完成判定），暂不转入路线 A+。** 但在冻结 v2 预注册并动用 V100 GPU 之前，必须完整合并本执行书指出的 **4 项物理/算法修正** 与 **两级阶梯验证架构**。

---

## 0. 给 Kimi Code 的一键启动指令（直接复制到服务器终端/Agent）

将本文件保存至服务器仓库 `docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md`，发送以下指令给 Kimi Code：

```text
请完整阅读 docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md。
严格按导师批复的修订条款，分四步执行正方法 v2（未经前一步门槛核验通过，禁止跨步启动 GPU 长时训练）：

Step 1（纯离线，30 分钟）：基于 Phase-0 已归档的 adm15 轨迹日志（500 eps），标定 §3.1 的 StuckDetector 参数，输出离线标定报告（要求：easy 局误触发率 FPR < 10%，hard 失败局召回率 Recall > 85%）。
Step 2（快照题库与等价性单测，1 小时）：实现 §4.1 的 6D 力螺旋提取器 WrenchExtractor6D（补齐倾覆力矩 τ_xyz）与 §4.3 的 MuJoCoSnapshotBank。必须先跑通【快照恢复逐位等价单测】（恢复快照后输入相同动作序列，位置与接触力误差 < 1e-6），再从训练种子段采集 ≥250 个真实卡阻瞬间快照存入磁盘。
Step 3（Rung-1 零训练保底正方法验证，1–2 小时）：在验证集种子段（严禁触碰最终测试段 81000–81199！）上运行 §4.4 的 Rung1RepulsiveLatentSwitcher（未卡阻走原 adm15；触发 stuck 后切换至底座 BC DP 的余弦排斥高斯/球面潜空间采样）。对比 adm15、baseline 与手写笛卡尔螺旋搜索基线 Comply+SpiralMacro，出表汇报。
Step 4（Rung-2 主力闭环学习方法，单卡 V100 3–5 小时）：在卡阻快照题库上运行 §4.5 的 Wrench-Memory Latent PPO（吃 6D 力螺旋 + 4 步探测历史记忆，Epoch-0 零均值初始化等价于高斯先验采样，彻底杜绝 28D SAC Q 值过估计与 [-2,2]^28 超立方体越界；跑满 ≥3,000 个 25-chunk 纯解卡快照 episode）。验证集达标后，在预留测试段 81000–81199 上按 §2.4 修订版 G1–G4 一次性正式封箱评测！
```

---

## 1. 对前期实验（M1–M3）与《v2 立项建议书》的科学评估

### 1.1 已取得的重大突破（予以高度肯定）

1. **M1 彻底打通了物理与统计底座**：
   - **Gate-M1a（PASS）**：508 条无干预配对局 `n01 = n10 = 0`，彻底消除了历史报告中的采样噪声混杂与干预后碰撞偏倚。
   - **法向导纳（`NormalAdmittance`）的物理有效性与剂量单调性已获实证**：在 500 对严格配对评估中，`adm15` 与 `adm21` 将力时间积分 `oe_fti` 大幅削减 **30.6%–33.3%**（从 `55.92` 降至 `37.31 / 38.79 N·s`，CI 上限 `< -8.3`），单接触峰值力显著下降，而 `stop21 / damp21` 对 FTI 几乎零改善（`-0.30 / +1.11 N·s`）。且同为 21N 阈值时，`adm21` 成功率（`0.726`）实际已高于 `stop21`（`0.720`）。
   - **Gate-M1c（PASS）**：在 `adm15` 失败的 141 个困难种子上，放开半径后底座 BC DP + `adm15` 的恢复率高达 **`0.730`（`r=2.0@16`）** 与 **`0.879`（`full_gaussian@16`）**，即使在 `+15mm` 下仍达 **`0.844`**；且更关键的是：**单次盲抽（`恢复率@1`，零事后挑选！）在 `full_gaussian` 下就已经救回了 `29.8%`（`+10mm`）与 `27.7%`（`+15mm`）的困难种子！**
2. **《v2 立项建议书》抓准了第一病灶**：
   - 你将 M2 pilot 按 easy（70 局）/ hard（30 局）拆解，一眼看穿 **`adm15` 在 easy 局保留了 95.7% 成功率，而 v1 全程注入 steer 噪声毁掉了 59 个 easy 局（占失败的 85%）**，进而提出 **`comply 常开 + stuck 门控 + 序列级恢复`**，这一诊断非常精准。

---

### 1.2 为什么不能现在走“路线 A+”，以及 M2/M3 真正的四个技术盲区

你和审计 Agent 将 M2/W1/W2b 归纳为“在线闭环不可转化，已有完备素材可随时退守路线 A+ 投 IROS/RA-L”，**这一判断过于乐观——若不修正以下 4 个技术硬伤，现有旧数据投主会必被审稿人击穿，而 v2 若沿用旧训练写法也会再次撞墙**：

#### 盲区 ①：M2 阳性对照臂 `blind_steer` 跌至 `2%–7%`，证明是“RL 欠训练 + 噪声越界”，而非“科学证伪”
- 在 W1 的 5 次运行中，普通无导纳对照臂 `blind_steer`（本应等价于标准 DSRL）成功率仅有 **`0.074`**（pilot 更是仅 **`0.020`**），远低于底座 DP 注入纯随机高斯噪声的水平！
- **根因有二**：
  1. **严重欠训练（剂量不足 1/10）**：受 4h wall-clock 截断，从零随机初始化的 28 维 SAC 仅跑了 **`219–230` 个完整 episode**（其中 80% 物理步消耗在抓螺母和失败空转上，真正接触销轴的有效探索不足几十局；对比你之前的 baseline DSRL 训了 **2400 局 / 96 万步**）。把一个仅训 229 局未收敛的脚本重跑 5 遍（W1），只能证明“欠训练跨种子一致”，审稿人绝不会认可这是对在线引导的科学证伪。
  2. **超立方体动作越界（`‖w‖ = 6.42` 破坏底座流形）**：M1c 成功使用的是固定球面 `‖w‖_2 = 2.0` 或标准高斯 $\mathcal{N}(0, I_{28})$（期望范数 $\sqrt{28} \approx 5.29$）；而 M2 SAC 使用了逐维 `[-2.0, 2.0]^28` 截断，在 28 维最大熵驱动下推向超立方体角落，实测 `‖w0‖` 均值达 **`6.42`（最高 `7.51`）**，叠加 28 维动作空间离策略 Q 值过估计，直接把底座 DP 推入分布外（OOD）连抓螺母都抓不稳。

#### 盲区 ②：刚体静力学可观测性缺失——平底螺母压平顶方柱时，**纯三维力 $\mathbf{F}_{xyz}$ 无法分辨水平偏置方向，必须引入倾覆力矩 $\boldsymbol{\tau}_{xyz}$！**
- 为什么 W2a 发现单步无方向信号？从经典柔顺装配力学（Whitney RCC 理论）看一目了然：当 `SquareNut` 平底向下（$-z$）压在偏置 `+10mm` 的方柱平顶边缘时，无论柱子偏在左边（$+x$）还是右边（$-x$），接触面法向都是垂直向上，**三维反力都近似为 $\mathbf{F} \approx (0, 0, +15\text{ N})$，左右完全对称不可分！**
- **真正暴露孔位方向的是力臂产生的倾覆力矩（Moment / Torque）**：
  $$\boldsymbol{\tau}_{\text{eef}} = (\mathbf{p}_{\text{contact}} - \mathbf{p}_{\text{eef}}) \times \mathbf{F}$$
  当柱顶顶在螺母 $+x$ 侧边缘时，$\tau_y = -\Delta x \cdot F_z < 0$；顶在 $-x$ 侧边缘时，$\tau_y = +\Delta x \cdot F_z > 0$！再加上**过去 $H=4$ 个 Chunk 的试探位移与力螺旋变化历史 $(\Delta \mathbf{p}, \mathbf{F}, \boldsymbol{\tau})_{k-4:k-1}$**，偏置方向将从“部分不可观”立刻变为“完全可辨识”！（而且真实机械臂的腕部六维力传感器原生就同时输出 3 维力 + 3 维力矩，物理上 100% 可实现。）

#### 盲区 ③：W2b 只用 15 个样本训了尚未接触销轴的 `chunk-0`，不能代表接触期闭环能力
- 在 `chunk-0`（第 0 步），夹爪还在半空，尚未抓起螺母、更未触碰偏置销轴；且第 `1–99` 个 Chunk 全部注入纯随机噪声，用 15 个样本拟合 28 维输出自然只能得到随机基线成功率（`0.220` vs `0.2247`）。因此 v2 必须把决策点放在 **`stuck` 发生后的接触阶段**，绝不能在 `chunk-0` 做开环猜测。

#### 盲区 ④：《建议书》中的“序列级恢复”不能写成纯硬编码螺旋宏，且 G2=`0.40` 门槛有误杀风险
1. **严禁拿纯硬编码笛卡尔螺旋搜索（`scripted probe macro`）冒充主方法**：如果卡住后直接脱离 Diffusion Policy 走手写几何螺旋线，整篇论文就失去了“冻结生成式扩散策略潜空间引导”的核心立意，审稿人会直接拒稿。**正确定位**：手写笛卡尔螺旋搜索应作为论文中的一个**强经典控制对比基线（`Comply + SpiralMacro`）**，而我们的主方法必须是通过 **在冻结底座 BC DP 的潜空间输出 $w_k \in \mathbb{R}^{28}$** 来驱动恢复！
2. **修正 G1/G2 门槛防误杀**：若 `baseline = 0.73`、`adm15 = 0.70`，当 v2 保住 95% easy 局并救回 **35%** 的 hard 局时，总成功率已达 **`0.789`**（反超 baseline **+6pp**、反超 `adm15` **+9pp**，且 FTI 降 **33%+**）——这已经是足以发表在 **IROS 2027 / IEEE RA-L** 的强正结果，但按原草案 `G2 >= 0.40` 却会被硬判失败枪毙！

---

## 2. 正式批准的 v2 架构与预注册修订条款（冻结执行口径）

### 2.1 核心架构：快慢门控双模态协同（Jamming-Gated Wrench-Memory Latent Recovery）

- **底层快环（全程常开）**：`NormalAdmittance@15N`（或与 21N 对比，主臂固定 `adm15` 以保持与 M1 无缝衔接），20Hz 步级单向阻断向内过载挤压、100% 保留切向滑移自由度。
- **高层标称态（`stuck_latched == False`）**：100% 运行 Phase-0 已验证的标称策略（`ft_policy_240000_steps.zip` + `adm15`），**零噪声扰动，100% 锁住 easy 局高成功率与抓取稳定性**。
- **高层恢复态（一旦 `StuckDetector` 触发，锁存 `stuck_latched = True` 直至进孔解卡或回合结束）**：
  - 接管潜空间输入：将噪声 $w_k \in \mathbb{R}^{28}$ **直接注入冻结底座 BC Diffusion Policy**（与 M1c Oracle 验证通过的高可达通道完全一致！底座权重 100% 冻结）；
  - 观测输入：`23D 原始几何状态` + **`最近 4 个 Chunk 的 10D 接触探测记忆`（共 `23 + 4×10 = 63D`）**，每步 10D 包含：归一化三维外力 $\bar{\mathbf{F}}/25\text{N}$ (3D)、归一化三维倾覆力矩 $\bar{\boldsymbol{\tau}}/1.5\text{N}\cdot\text{m}$ (3D)、三维实际末端位移增量 $\Delta \mathbf{p}_{\text{eef}}/0.02\text{m}$ (3D)、顺应干预激活比例 $c_{\text{act}}$ (1D)。

### 2.2 算力十倍加速方案：`Stuck-State Snapshot Reset`（卡阻快照直训）

- **禁止从 `t=0` 训整局**！先用标称 `adm15` 在独立训练种子段（如 `760000–760999`）上滚动，每当首次触发 `stuck` 时，将该时刻的 **MuJoCo 完整物理状态 + 当前局销轴偏移坐标 + 控制器/导纳内部状态** 存入 `stuck_snapshots.pkl`（采集 `250–300` 个真实卡阻快照）。
- **恢复策略训练环境（`StuckSnapshotRecoveryEnv`）**：每次 `reset()` 随机抽取一个卡阻快照直接原地起训，最大长度仅 **`25` 个 Chunk（100 个底层步）**！一旦检测到 `env._check_success()`（或螺母成功落入孔内），立即给予任务完成奖励 `+1.0` 并提前终止（训练期开启成功早停以加速，**正式评估期仍保持 100 Chunks 无早停协议**）。
- **单卡 V100 预算核算**：25-chunk 短回合比 100-chunk 快 4 倍以上，4–5 小时即可跑完 **3,000–4,000 个纯接触解卡回合（75,000–100,000 个高密度接触 Chunk）**，有效解卡样本量是 M2 v1 的 **30 倍以上**！

### 2.3 优化算法升级：用“零均值初始化球面高斯 PPO”替代“从零 28D SAC”

为什么在卡阻恢复上必须用 **On-Policy PPO** 而不是离策略 28D SAC？
1. **无 28 维 Q 值过估计**：PPO 的 Critic $V_\phi(\tilde{\mathbf{s}})$ 仅拟合 63 维状态价值，彻底规避 28 维连续动作空间的 OOD Q 值爆炸；
2. **Epoch-0 起点即拥有 ~30% 正样本率（告别稀疏奖励冷启动！）**：将 PPO Actor $\boldsymbol{\mu}_\theta(\tilde{\mathbf{s}})$ 末层零初始化（$\boldsymbol{\mu}_0 \equiv \mathbf{0}$），初始探索标准差设为 $\sigma_0 = 1.0$（配合球面软限幅或 $\mathcal{N}(0, I_{28})$ KL 正则 $\beta_{\text{KL}} = 0.02$）。**这意味着训练第 0 步时，策略在卡阻态输出的就是标准高斯分布 $w \sim \mathcal{N}(0, I_{28})$**——按 M1c `恢复率@1 = 29.8%` 的实测事实，**第 0 个 Batch 里就会自然涌现约 25%–30% 的成功进孔正样本**！PPO 沿着这 30% 成功轨迹的优势信号与力矩方向梯度稳步推高 $\boldsymbol{\mu}_\theta(\tilde{\mathbf{s}})$，完全不存在冷启动盲搜。

### 2.4 修订后的预注册验收门（测试段 `81000–81199`，`n=200` 配对局，先于测试冻结）

在**独立开发验证集**（如 `79500–79599`，100 局）上完成 Step 1–Step 4 验证后，最终在全新预留测试集 **`81000–81199`（200 局，`+10mm`）** 上一次性评测以下四门（记 `hard` 为同批次 `baseline` 失败的种子子集，`easy` 为 `baseline` 成功的种子子集）：
- **G1（总体净收益与基本盘保护）**：`succ(v2) >= max(succ(baseline) + 0.02, succ(adm15) + 0.05)`，且 `succ(v2 | easy) >= 0.92`；
- **G2（困难样本显著恢复）**：`succ(v2 | hard) >= 0.25`（约为纯导纳 `adm15` 6.7% 恢复率的 4 倍，消除小样本苛刻误杀）；
- **G3（力安全显著占优）**：相对 `baseline`，$\Delta\text{oe\_fti}$ 与 $\Delta\text{oe\_ms\_peak}$ 配对 95% CI 上限均 $< 0$（力时间积分与峰值力双降）；
- **G4（完整性与冻结铁律）**：底座 BC DP 权重 SHA-256 前后逐位一致、无 NaN、200 局配对无缺漏。

---

## 3. 两级阶梯验证路线（先拿 2 小时零训练正结果，再冲闭环学习上限）

为了确保 100% 稳扎稳打，严禁一上来盲跑两周，按两级阶梯递进（**Rung-1 同时作为论文消融表中的关键无学习基线**）：

1. **第一级（Rung-1，零训练，2 小时出表）：`Stuck-Gated Repulsive Latent Switching`（门控余弦排斥潜空间模态切换）**
   - 机制：未卡阻走 `adm15`；一旦触发 `stuck`，不训任何神经网络，每持续 $m=2$ 个 Chunk 未发生垂向落孔进展（$\Delta z > -2\text{ mm}$），就从底座 BC DP 的合法球面/高斯分布中重采一个与最近 $L=5$ 次已失败噪声方向保持余弦排斥（$\max_j \cos(w, w_{\text{fail}, j}) < 0.2$）的新潜空间向量 $w$。
   - **预期意义**：由于避免了在同一个错误方向死磕，仅此零训练机制大概率即可将困难局恢复率推至 `25%–35%`（总成功率从 `0.70` 升至 `0.76–0.79`），**当天就能验证门控架构的正收益！**
2. **第二级（Rung-2，主力贡献，单卡 V100 训 3–5 小时）：`Wrench-Memory Closed-Loop Latent PPO`（力螺旋记忆闭环潜空间恢复）**
   - 机制：利用 6D 力螺旋（含倾覆力矩 $\tau_x, \tau_y$）与 4 步探测历史，学会**“感知边缘倾覆力矩 $\to$ 有向选择朝孔口滑移的潜空间模态”**，在更少的接触步数、更低的 `oe_fti` 下实现比 Rung-1 无向盲切和 `Comply + SpiralMacro` 更高的一次进孔成功率。

---

## 4. 核心新增代码规范（可直接合入 `src/steer_comply/`）

### 4.1 6D 接触力螺旋提取器（补齐关键的倾覆力矩 $\boldsymbol{\tau}_{\text{eef}}$，`src/steer_comply/wrench_6d.py`）

```python
import numpy as np
import mujoco


class WrenchExtractor6D:
    """
    提取环境（peg/table）作用在受控体（nut U gripper）上、折算到末端参考点 p_eef 的六维外力螺旋：
    wrench = [F_x, F_y, F_z, tau_x, tau_y, tau_z]（世界坐标系，单位：N 与 N·m）。
    同时支持 realistic 腕部六维力/力矩传感器模式（去皮 + 高斯噪声 + 1 步延迟）。
    """

    def __init__(
        self,
        sim,
        manip_keywords=("SquareNut", "RoundNut", "gripper0", "Can", "tool", "leg"),
        env_keywords=("peg", "table", "rod", "stand", "mount"),
        mode: str = "exact_contact",   # "exact_contact" 或 "wrist_ft_realistic"
        force_noise_std: float = 0.5,  # N
        torque_noise_std: float = 0.03,# N·m
        one_step_delay: bool = False,
        rng: np.random.Generator = None,
    ):
        self.sim = sim
        self.model = sim.model._model if hasattr(sim.model, "_model") else sim.model
        self.data = sim.data._data if hasattr(sim.data, "_data") else sim.data
        self.manip_kw = manip_keywords
        self.env_kw = env_keywords
        self.mode = mode
        self.f_std = force_noise_std
        self.t_std = torque_noise_std
        self.one_step_delay = one_step_delay
        self.rng = rng or np.random.default_rng(20261216)

        self._geom_role = self._classify_geoms()
        self._tare_wrench = np.zeros(6, dtype=np.float64)
        self._prev_wrench = np.zeros(6, dtype=np.float64)

    def _classify_geoms(self):
        roles = {}
        for gid in range(self.model.ngeom):
            bid = self.model.geom_bodyid[gid]
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            tag = f"{bname}:{gname}".lower()
            if any(k.lower() in tag for k in self.manip_kw):
                roles[gid] = "manip"
            elif any(k.lower() in tag for k in self.env_kw):
                roles[gid] = "env"
            else:
                roles[gid] = "other"
        return roles

    def reset(self, robot=None):
        self._prev_wrench[:] = 0.0
        if robot is not None and hasattr(robot, "ee_force") and hasattr(robot, "ee_torque"):
            self._tare_wrench[:3] = np.asarray(robot.ee_force, dtype=np.float64)
            self._tare_wrench[3:] = np.asarray(robot.ee_torque, dtype=np.float64)

    def get_wrench_world(self, eef_pos_world: np.ndarray, robot=None) -> np.ndarray:
        if self.mode == "wrist_ft_realistic" and robot is not None:
            raw = np.concatenate([robot.ee_force, robot.ee_torque]).astype(np.float64) - self._tare_wrench
            noise = np.concatenate([
                self.rng.normal(0.0, self.f_std, size=3),
                self.rng.normal(0.0, self.t_std, size=3),
            ])
            w_out = raw + noise
        else:
            f_total = np.zeros(3, dtype=np.float64)
            tau_total = np.zeros(3, dtype=np.float64)
            wrench_c = np.zeros(6, dtype=np.float64)
            for i in range(self.data.ncon):
                con = self.data.contact[i]
                r1 = self._geom_role.get(con.geom1, "other")
                r2 = self._geom_role.get(con.geom2, "other")
                if not ((r1 == "manip" and r2 == "env") or (r1 == "env" and r2 == "manip")):
                    continue
                mujoco.mj_contactForce(self.model, self.data, i, wrench_c)
                rot_c2w = con.frame.reshape(3, 3).T
                f_1_on_2 = rot_c2w @ wrench_c[:3]
                t_1_on_2 = rot_c2w @ wrench_c[3:6]
                sign = 1.0 if (r1 == "env" and r2 == "manip") else -1.0
                f_env = sign * f_1_on_2
                t_env = sign * t_1_on_2
                lever_arm = con.pos - eef_pos_world  # 接触点相对末端中心力臂 r
                f_total += f_env
                tau_total += np.cross(lever_arm, f_env) + t_env
            w_out = np.concatenate([f_total, tau_total], axis=0)

        if self.one_step_delay:
            delayed = self._prev_wrench.copy()
            self._prev_wrench = w_out
            return delayed
        return w_out
```

---

### 4.2 卡阻门控检测器与离线标定准则（`src/steer_comply/stuck_detector.py`）

```python
from collections import deque
import numpy as np


class StuckDetector:
    """
    接触卡阻门控器（需先在 Phase-0 adm15 日志上离线标定 window/f_contact_min/dz_stall_max）：
    触发条件（同时满足即锁存 latched=True）：
    1. 当前 chunk 索引 >= min_chunk_idx（例如 >= 18，跳过前期抓取阶段，彻底防抓取误触发）；
    2. 最近 window=3 个 Chunk 平均外接触力模长 >= f_contact_min（例如 8.0 N，确认已压在柱顶/孔口）；
    3. 最近 window=3 个 Chunk 末端累计向下进展 eef_z_now - eef_z_old > -dz_stall_max（例如未下降超过 1.5mm）。
    可选解锁（hysteresis unlatch）：若螺母/末端相较卡阻触发高度成功下落超过 unlatch_drop_z（如 6mm），可交还标称策略收尾。
    """

    def __init__(
        self,
        min_chunk_idx: int = 18,
        window: int = 3,
        f_contact_min: float = 8.0,
        dz_stall_max: float = 0.0015,
        unlatch_drop_z: float = None,  # None 表示触发后全程由恢复器接管；可在 Step 3 验证集中对比 None vs 0.006
    ):
        self.min_chunk_idx = min_chunk_idx
        self.window = window
        self.f_contact_min = f_contact_min
        self.dz_stall_max = dz_stall_max
        self.unlatch_drop_z = unlatch_drop_z

        self._f_hist = deque(maxlen=window)
        self._z_hist = deque(maxlen=window + 1)
        self.latched = False
        self.latch_z = None

    def reset(self):
        self._f_hist.clear()
        self._z_hist.clear()
        self.latched = False
        self.latch_z = None

    def update(self, chunk_idx: int, eef_z: float, chunk_mean_force_norm: float) -> bool:
        self._f_hist.append(float(chunk_mean_force_norm))
        self._z_hist.append(float(eef_z))

        if not self.latched:
            if chunk_idx >= self.min_chunk_idx and len(self._f_hist) == self.window and len(self._z_hist) == self.window + 1:
                mean_f = float(np.mean(self._f_hist))
                dz = self._z_hist[-1] - self._z_hist[0]  # 正常向下插入时 dz 应显著为负（如 < -0.005m）
                if mean_f >= self.f_contact_min and dz > -self.dz_stall_max:
                    self.latched = True
                    self.latch_z = float(eef_z)
        else:
            if self.unlatch_drop_z is not None and (self.latch_z - float(eef_z)) >= self.unlatch_drop_z:
                self.latched = False

        return self.latched
```

---

### 4.3 MuJoCo 卡阻快照题库与逐位等价自检（`src/steer_comply/snapshot_bank.py`）

```python
import copy
import numpy as np
import mujoco


def capture_stuck_snapshot(raw_robosuite_env, admittance_wrapper, peg_offset_xy, hist_buffer, chunk_idx: int) -> dict:
    sim = raw_robosuite_env.sim
    data = sim.data._data if hasattr(sim.data, "_data") else sim.data
    return {
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "act": data.act.copy() if data.act is not None and len(data.act) > 0 else None,
        "peg_offset_xy": np.asarray(peg_offset_xy, dtype=np.float64).copy(),
        "adm_y_state": admittance_wrapper.y_state.copy(),
        "adm_last_force": admittance_wrapper.last_force_vec.copy(),
        "hist_buffer": copy.deepcopy(list(hist_buffer)),
        "chunk_idx": int(chunk_idx),
    }


def restore_stuck_snapshot(raw_robosuite_env, admittance_wrapper, apply_peg_offset_fn, snap: dict):
    """
    恢复卡阻瞬间物理状态。必须同时恢复：
    1. 当前局的销轴位置偏移（model.body_pos）并调用 mj_forward；
    2. qpos / qvel / act 并再次 mj_forward；
    3. robosuite OSC_POSE 控制器内部目标状态（防止控制器跳变拉扯！）；
    4. NormalAdmittanceWrapper 的 y_state 与上一步接触力缓存。
    """
    apply_peg_offset_fn(raw_robosuite_env, snap["peg_offset_xy"])
    sim = raw_robosuite_env.sim
    model = sim.model._model if hasattr(sim.model, "_model") else sim.model
    data = sim.data._data if hasattr(sim.data, "_data") else sim.data

    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]
    if snap["act"] is not None and data.act is not None and len(data.act) > 0:
        data.act[:] = snap["act"]
    mujoco.mj_forward(model, data)

    # 关键：同步刷新 robosuite 机械臂与 OSC_POSE 控制器缓存状态，禁止残存旧 goal_pos
    robot = raw_robosuite_env.robots[0]
    robot.update_state()
    if hasattr(robot, "controller"):
        robot.controller.update(force=True)
        if hasattr(robot.controller, "reset_goal"):
            robot.controller.reset_goal()

    admittance_wrapper.y_state[:] = snap["adm_y_state"]
    admittance_wrapper.last_force_vec[:] = snap["adm_last_force"]
    return raw_robosuite_env._get_observations()
```

> **【Step 2 必过单测】**：任取 5 个触发 `stuck` 的回合，在不中断继续跑 5 个固定噪声 Chunk 得到的 `(eef_pos, f_ext_norm)` 序列，与通过 `restore_stuck_snapshot` 恢复后输入相同 5 个噪声 Chunk 得到的序列对比，最大绝对误差必须 `< 1e-6`！未通过此单测说明控制器或偏移状态漏存，严禁往下跑 RL。

---

### 4.4 Rung-1 零训练门控排斥模态切换器（`src/steer_comply/rung1_switcher.py`）

```python
import numpy as np


class Rung1RepulsiveLatentSwitcher:
    """
    零训练保底恢复器：
    触发 stuck 后，在底座 BC DP 的合法球面半径 r=2.0（或标准高斯）上采样潜空间方向，
    若 hold_chunks=2 个周期内末端未向下进孔超过 2mm，则拒绝旧方向群（余弦相似度 < 0.2）切换新模态。
    """

    def __init__(self, latent_dim: int = 28, radius: float = 2.0, hold_chunks: int = 2, cos_thresh: float = 0.2):
        self.dim = latent_dim
        self.radius = radius
        self.hold_chunks = hold_chunks
        self.cos_thresh = cos_thresh
        self._failed_dirs = []
        self._curr_w = None
        self._hold_count = 0
        self._anchor_z = None

    def reset(self):
        self._failed_dirs.clear()
        self._curr_w = None
        self._hold_count = 0
        self._anchor_z = None

    def _sample_repulsive(self, rng: np.random.Generator) -> np.ndarray:
        best_u, best_max_cos = None, 2.0
        for _ in range(64):
            z = rng.normal(0.0, 1.0, size=self.dim)
            u = z / (np.linalg.norm(z) + 1e-8)
            if not self._failed_dirs:
                return (self.radius * u).astype(np.float32)
            max_cos = max(float(np.dot(u, prev_u)) for prev_u in self._failed_dirs[-8:])
            if max_cos < self.cos_thresh:
                return (self.radius * u).astype(np.float32)
            if max_cos < best_max_cos:
                best_max_cos, best_u = max_cos, u
        return (self.radius * best_u).astype(np.float32)

    def select_latent(self, eef_z: float, rng: np.random.Generator) -> np.ndarray:
        if self._curr_w is None:
            self._anchor_z = eef_z
            self._hold_count = 1
            self._curr_w = self._sample_repulsive(rng)
            return self._curr_w

        if self._hold_count >= self.hold_chunks:
            # 若过去 hold_chunks 内成功下沉 >= 2mm，保留该有效模态继续顺滑入孔；否则记入失败方向并切换
            if (self._anchor_z - eef_z) < 0.002:
                self._failed_dirs.append(self._curr_w / (np.linalg.norm(self._curr_w) + 1e-8))
                self._curr_w = self._sample_repulsive(rng)
            self._anchor_z = eef_z
            self._hold_count = 1
        else:
            self._hold_count += 1
        return self._curr_w
```

---

### 4.5 Rung-2 力螺旋记忆球面高斯 PPO 关键模型定义（`src/steer_comply/wrench_ppo.py`）

彻底杜绝 M2 v1 的 `[-2, 2]^28` 超立方体角落越界（`‖w‖=6.42`）与零样本冷启动：

```python
import math
import torch
import torch.nn as nn
from torch.distributions import Normal


class SphericalGaussianLatentActorCritic(nn.Module):
    """
    输入：63 维 = [23D 几何状态, 4 × 10D (F_3d, tau_3d, dp_3d, c_act_1d) 接触探测历史]
    输出：28 维潜空间高斯策略 N(mu(s), diag(sigma^2))
      - 末层零初始化 => Epoch-0 时 mu(s) ≡ 0, sigma ≡ 1.0，即严格等价于标准高斯先验 N(0, I_28)！
        第 0 批采样即可复现 M1c 约 25%~30% 的进孔正样本率，彻底消除冷启动！
      - 均值球面软限幅：||mu(s)||_2 <= r_max (默认 2.5)，严禁滑入超立方体 OOD 角落。
    """

    def __init__(self, obs_dim: int = 63, act_dim: int = 28, hidden_dim: int = 256, r_max: float = 2.5):
        super().__init__()
        self.r_max = r_max
        self.backbone_pi = nn.Sequential(
            nn.LayerNorm(obs_dim),
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        # 铁律：末层零初始化，保证训练起点在底座 DP 原生高斯分布中心
        nn.init.zeros_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)

        self.log_std = nn.Parameter(torch.zeros(act_dim))  # sigma_0 = exp(0) = 1.0

        self.critic = nn.Sequential(
            nn.LayerNorm(obs_dim),
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _bounded_mu(self, raw_mu: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.norm(raw_mu, dim=-1, keepdim=True)
        scale = self.r_max * torch.tanh(norm / self.r_max) / (norm + 1e-6)
        return raw_mu * scale

    def forward(self, obs: torch.Tensor):
        h = self.backbone_pi(obs)
        mu = self._bounded_mu(self.mu_head(h))
        std = torch.exp(torch.clamp(self.log_std, min=math.log(0.25), max=math.log(1.2)))
        dist = Normal(mu, std)
        val = self.critic(obs).squeeze(-1)
        return dist, val

    @staticmethod
    def kl_to_standard_normal(dist: Normal) -> torch.Tensor:
        """与底座 DP 标准高斯先验 N(0, I) 的解析 KL 散度正则，防止策略漂移至 OOD 区域。"""
        var = dist.scale.pow(2)
        kl_per_dim = 0.5 * (var + dist.loc.pow(2) - 1.0 - torch.log(var + 1e-8))
        return kl_per_dim.sum(dim=-1).mean()
```

**卡阻快照训练环境（`StuckSnapshotRecoveryEnv`，最大 25 Chunks）奖励设计**：
- 成功进孔（`is_success == True`）：`+1.0` 并终止当前快照回合；
- 垂向进孔进展稠密引导（仅奖励低于卡阻初始高度 `z_latch` 的真实下沉，防止反复抬起刷分！）：定义历史最低高度 $z_{\min, k} = \min_{0 \le j \le k} z_j$，单步进展奖励 $r_{\text{prog}, k} = 20.0 \cdot \operatorname{clip}(z_{\min, k-1} - z_{\min, k}, 0, 0.015)$（累计下沉 $15\text{ mm}$ 封顶贡献 $+0.30$，天然势函数无环路刷分可能！）；
- 顺应过载微惩罚：每步 $-0.003 \cdot (\|\Delta \mathbf{p}_{\text{yield}, k}\| / d_{\max})$（25 步累计上限 $\le 0.075 \ll 1.0$，严格激励相容）；
- PPO 损失函数加入先验正则：`loss = policy_loss + 0.5 * value_loss - 0.005 * entropy + 0.02 * kl_to_standard_normal(dist)`。

---

## 5. 严格时间节点与后续推进路线（瞄准 IROS 2027 / IEEE RA-L）

| 日期节点 | 执行内容 | 交付与判定标准 |
|---|---|---|
| **12.16 – 12.18（3 天）** | 完成 Step 1（离线门控标定）、Step 2（6D 力矩提取 + 卡阻快照库与逐位恢复单测）、Step 3（Rung-1 零训练排斥切换 vs `Comply+SpiralMacro` 验证集评测） | 提交验证集（`79500–79599`）快报：确认 easy 局零出血（保留率 $\ge 92\%$），且 Rung-1 困难局恢复率已显著超越纯导纳 `adm15` |
| **12.19 – 12.28（10 天）** | 完成 Step 4（Rung-2 力螺旋记忆球面高斯 PPO，在卡阻快照库上跑满 $\ge 3,000$ 回合），验证集确认优于 Rung-1 后，在 `81000–81199`（200 局）一次性跑 G1–G4 正式门判定 | 12 月 29–30 日向导师提交 v2 Pilot 终判报告。**G1–G4 全过 $\to$ 立即进入 1 月多任务冲刺** |
| **01.01 – 01.28（4 周）** | 1. `Square` 扩满 5 个训练 seeds + `+5/+10/+15mm × 刚度 1x/2x/4x` 鲁棒性热力图；<br>2. 同构 MuJoCo 生态扩第 2、第 3 任务（`NutAssemblyRound` + `ToolHang` 或 `FurnitureBench-one_leg`，**禁跨 ManiSkill3**）；<br>3. 跑 `wrist_ft_realistic` 模拟腕部六维力传感器（去皮+噪声+延迟）消融 | 完成 IROS 2027 / RA-L 全部主表、帕累托主图与消融表数据冻结 |
| **01.29 – 02.28（4 周）** | 自动脚本出图制表、录制四分屏实时力螺旋曲线演示视频、撰写 8 页 IEEE 双栏英文论文 | **2027 年 3 月初投递 IROS 2027 主会（或同步走 IEEE RA-L 通道）** |
