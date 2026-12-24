# M1 Stage-2 阻断诊断报告：mjContact.frame/pos 访问器失效（Scenario C）

> 日期：2026-12-07。结论先行：**SCENARIO C** — robosuite 生产路径（`gate1_filters.py` / `formal_reeval.py` 的逐项 `c.frame` 读取）返回无效 frame，全部 Gate 0/1 接触力指标（oe_sum / oe_ms / oe_normal / oe_fti / oe_ms_peak / ge_sum / ge_ms）被污染。
> 按指挥部指令：已 STOP — 未实现 steer_comply wrapper，未启动 Phase-0。旧结果不重跑、不覆盖。

## 1. 判定树结论

| 场景 | 条件 | 结果 |
|---|---|---|
| A | robosuite 生产路径 frame 有效（‖RRᵀ−I‖<1e-6, det≈+1, pos 有限） | ❌ 不成立 |
| B | 仅 Python view 异常，有效期内 copy 有效 | ❌ 不成立（同 step 立即 copy 仍垃圾） |
| **C** | **生产路径 frame 同样无效** | ✅ **成立 → STOP** |

诊断脚本：`m1_gate_2026-12-07/smoke/frame_diagnostic.py`（stdout 对照表）；
结构化数据：`m1_gate_2026-12-07/smoke/frame_diagnostic.json`。

## 2. 对照表（指挥部指定行）

环境：mujoco 2.3.5，python `/data/miniconda/envs/dsrl/bin/python`，robosuite 1.4.1。

### 2.1 robosuite NutAssemblySquare（reset seed=50000，+10mm offset sync，settle −z ×30，ncon=6）

| # | 接触对 | 逐项 frame（生产路径）orth/det | ‖res[:3]‖(接触系，正确) | 逐项 ‖fw‖ | 集合 frame orth/det | 集合 pos | 集合 fw（世界系） |
|---|---|---|---|---|---|---|---|
| 0 | table×finger2 | 1.732 / 0 | 242.28 | **0.00** | 2.9e-44 / 1.000 | (-0.112, 0.029, 0.819) | (-96.04, 28.83, **+220.56**) |
| 1 | table×SquareNut_g0 | 1.732 / 0 | 4.71 | **0.00** | 0 / 1.000 | (-0.159, 0.128, 0.818) | (-0.93, -1.24, **+4.45**) |
| 2 | table×SquareNut_g0 | 1.732 / 0 | 2.57 | **0.00** | 0 / 1.000 | (-0.149, 0.147, 0.819) | (-0.58, -1.02, **+2.29**) |
| 3 | table×SquareNut_g1 | 1.732 / 0 | 3.43 | **0.00** | 0 / 1.000 | (-0.153, 0.139, 0.818) | (-0.72, -1.11, **+3.16**) |
| 4 | table×SquareNut_g1 | 1.732 / 0 | 2.28 | **0.00** | 0 / 1.000 | (-0.135, 0.129, 0.819) | (-0.55, -1.01, **+1.97**) |
| 5 | SquareNut×hand | 1.424 / 0 | 12.81 | 10.04 | 4.2e-16 / 1.000 | (-0.130, 0.111, 0.836) | (-2.79, -4.39, **+11.71**) |

- **逐项路径（生产）**：frame 全零或 broadcast（如 c5 frame 为 0.384×9 的方阵），fw=[0,0,0] 或 (−5.796,−5.796,−5.796) 无物理意义。
- **集合访问器（`raw_data.contact.frame` / `.pos`）**：正交误差 ≤ 4e-16，det=1.000，pos 落在桌面/接触面正确坐标（z≈0.818=桌面 0.82），fw 物理合理（见 §4 符号验证）。

### 2.2 纯 mujoco box-on-plane（1 kg 盒子静置平面，ncon=4）

- 逐项：frame 全零（orth=1.732, det=0），pos 为首元素 broadcast（如 (-0.05,-0.05,-0.05)）；‖res‖=2.452 N = mg/4 **正确**，‖fw‖=0 **错误**。
- 集合：frame=[[0,0,1],[0,1,0],[-1,0,0]]（法向 +z，正交 det=1），pos=角点正确坐标（z≈-5e-5），fw_z=+2.452 N 与重力平衡一致 **正确**。

### 2.3 view 持久性（指挥部行 9）

- 持 `c.frame` ndarray 跨 1 个 `env.step`：6 个 view 中 2 个内容变化 ⇒ live view。
- 但同 step 内**立即 copy** 读到的已是垃圾 ⇒ 主因是**绑定访问器 bug**，不是 stale view。指挥部假设证伪。

### 2.4 生产证据（gate1 jsonl）

`gate1_grid_a_2026-12-05/episodes_s1_ForceStop_T10.jsonl` 前 5 episode 中 611 个非零 `oe_normal`：
范数 min=0.0035，max=**1.7320508=√3**，mean=1.0986。合法接触法向范数应≈1.0；max=√3 恰为 (±1,±1,±1) 行 ⇒ **生产 oe_normal 全为 garbage**。

## 3. 根因

mujoco 2.3.5 pybind 的 `d.contact[i].frame` / `d.contact[i].pos` 逐项访问器有 bug：返回首元素 broadcast 的数组（对 box 接触 frame[0]=0 故全零；pos[0] 为真实 x 坐标被复制三遍）。集合访问器 `d.contact.frame` / `d.contact.pos` 走另一转换路径，返回正确数据。`mj_contactForce` 输出的接触系力 `res[:3]`（解码 pyramid `efc_force`）**本身正确**（box probe：mg/4；范数合理）。

污染机制：生产 `fw = frame_garbage.T @ res`，frame_garbage = R[0,0]·全1矩阵，故
**‖fw‖ = √3·|n_x|·|N+f₁+f₂|**，真值 ‖res‖ = √(N²+f₁²+f₂²)。其中 n_x = 接触法向的世界 x 分量。

## 4. 符号口径验证（集合路径，物理正确）

依据 `mj_rnePostConstraint`（mujoco 2.3.5 源码 engine_core_smooth.c）：`mj_contactForce` 世界系力 = **作用在 geom2 所在 body 上的力**（body2 +=cfrc，body1 −=cfrc）。故：

- **F_ctl（env/peg→obj）= +fw（obj 为 geom2）/ −fw（obj 为 geom1）**。
- 实测：nut 下压桌面（settle −z ×30）时，4 个 table×SquareNut 接触求和 F_ctl = (−2.79, −4.39, **+11.86** N)，F_ctl_z = **+11.86 > +2N** ✓ — 与 PREREGISTRATION §2 方向约定一致（下压 → F_ctl[2]>0）。c5 手×nut：手受 nut 力 +11.71N(+z)，nut 受手压 −11.71N(−z)，物理自洽。
- 即：若采用集合访问器修复 extractor，符号单测口径可通过；但按 Scenario C 未实现。

## 5. 影响面（需审计，不重跑/不覆盖旧结果）

1. `gate1_filters.py` ForceReader（L13–66）、`formal_reeval.py` step_records（L132–159）、`contactgroup_analysis.py`（同 transform）产出的 **oe_sum、oe_ms、oe_normal、ge_sum、ge_ms** 全部失真；进而 oe_fti、oe_ms_peak、Gate 0 的 A/G 覆盖率、Gate 1 A 的 ForceStop/ForceDamp 触发与全部结论受影响。
2. 具体假象实例：
   - **「2000 episodes obj×env 实测零非零接触」是 bug 假象**：桌面接触法向≈±z ⇒ n_x=0 ⇒ 逐项 fw=0。本诊断在同一环境 settle 状态下实测 4 个 table×nut 接触带 2.3–4.7 N 真实力。
   - SquareNut×hand 接触真值 12.81 N，生产读 10.04 N，方向无意义。
3. ForceStop/ForceDamp 的触发阈值（10/15/21 N）口径建立在失真的 ‖fw‖ 上；触发时刻与强度均需重审。

## 6. 修复方案（待指挥部批准；未执行）

- **方案 1（推荐）**：改用集合访问器 `raw_data.contact.frame` / `raw_data.contact.pos`（本报告已验证：正交、det=1、pos 正确、方向物理自洽）。无需 monkey patch / 安装 / site-packages 改动。代价：需修改 `gate1_filters.py`（当前禁止改动），且**冻结指标数值口径变化，Gate 0/1 全部旧数据需按新口径重评**（旧文件保留不覆盖）。
- 方案 2：升级 mujoco 包（违反「无安装」约束，不推荐）。
- 修复后 steer_comply 可直接实现：`EnvForceExtractor` 用集合 frame + `mj_contactForce` + §4 符号规则；符号单测预期通过（本报告 §4 已预演）。

## 7. 处置状态

- steer_comply 包、NormalAdmittance、RNG 同步、单元测试：**未实现**（Scenario C STOP）。
- Phase-0：**未启动**。
- 旧 Gate 0/1 数据：未动、未覆盖。待指挥部对修复方案与重评范围决策。
