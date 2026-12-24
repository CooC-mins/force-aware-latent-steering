# M1 阶段 2 单测报告（2026-12-07）

> 放行硬条件（预注册附录 A1/B4-6）：全部单测通过才允许 Phase-0。
> 全部以续跑后的完整结果为准；机器产出 JSON 存于 `m1_gate_2026-12-07/smoke/`。
> **总体判定：PASS（15/15 + 16/16 + 5/5 项）**

## 1. test_admittance_sign.py（力方向与导纳符号）→ smoke/sign_test.json

| 检查 | 结果 | 关键数 |
|---|---|---|
| p1 bulk frame 正交性（box-on-plane） | PASS | max ortho err = 0.00 |
| p1 env→box 力方向 | PASS | ΣFz = **+9.809N**（≈mg，> +2N，指向脱离侧） |
| p1 struct 路径复现旧错误 | PASS | struct 访问器 frame 全零（根因复现） |
| p2 受控 Square 下压（teleport 卡阻 + xfrc −30N）obj×peg 施压接触 | PASS | 20 步接触，min Fz=11.248N，mean=31.093N，**全部 > +2N** |
| p3 真实 rollout 范数守恒 | PASS | n=20085 接触，max \|ratio−1\| = 0.00 |
| p3 正交误差 | PASS | max = 1.04e−15 |
| p3 geom 分类无混淆 | PASS | obj×peg 接触 43 条，分类字段正确 |
| p3 obj×env 恢复 | PASS | obj×env(table) 接触 6843 条（旧 struct 路径下被错误归零） |

说明：p2 受控场景用于方向断言（合成下压方向已知）；p3 真实任务 rollout 用于分布与分类检查——未用「调初始位置直到通过」代替分布检查。

## 2. test_action_scaling.py（逐轴缩放与切向保持）→ smoke/action_scaling_test.json

| 检查 | 结果 | 关键数 |
|---|---|---|
| controller 配置（实证读取 OperationalSpaceController） | PASS | input ±1/维；Δxyz output ±**0.05 m/step**；Δrot ±**0.5 rad/step**（逐轴） |
| 逐轴实测位移（a=+1.0 单步） | PASS | [6.4, 1.0, 6.3] mm；跟踪比 [0.128, 0.021, 0.125]（OSC 阻抗限速，非瞬时到位；与 gate1_action_mapping_audit.md 一致） |
| 无接触恒等（位透明） | PASS | dp_yield=0，动作逐位不变（容差 1e−12） |
| 阈值 10/15/21 触发 | PASS | 阈值下不触发、上触发 |
| 触发非零干预 + dp_yield·F ≥ 0 | PASS | dp_yield_norm=0.023；dot=0.46 ≥ 0 |
| 切向完整保留 | PASS | Δy 0.8 → 0.8（clip 前后一致） |
| 法向硬怼阻断 | PASS | Δx=−0.4 → +0.06（阻断+退让） |
| clip 切向损失记录 | PASS | clip_loss_tangential=0.1（字段存在） |
| 饱和 clip | PASS | clip 后 \|a\| ≤ 1 |
| **y 衰减期计为干预** | PASS | 衰减期 y_norm=0.003>0 → intervened=True, triggered=False（I=0 = 整局从未修改动作） |
| y 衰减回零 | PASS | 15 步内衰减至干预阈值以下 |
| grip/旋转维不动 | PASS | 触发下 a[3:6]、a[6] 逐位不变 |
| 可重复性 | PASS | 两次相同序列逐位一致 |
| reset 清零 | PASS | y_norm 0.006 → 0 |

## 3. test_rng_identity.py（RNG/no-op 全轨迹恒等式）→ smoke/rng_identity.json

| 检查 | 结果 | 关键数 |
|---|---|---|
| r1 可重复性 | PASS | episode 50000 两次运行动作+观测哈希逐位一致 |
| r2 no-op 恒等（baseline vs admittance f_th=1e9） | PASS | 2 episodes 逐位一致、无干预标记（修复：不干预时位透明返回原动作） |
| r3 I=0 恒等（ForceStop@21N corrected oe_sum） | PASS | seeds 50000–50003：零干预 episode 轨迹全等 **3/3**；干预 episode 1 个 |
| r3 首分歧步 = 首干预步 | PASS | 干预 episode 前缀逐位一致 |
| r4 RNG 分流记录 | PASS | EpisodeRNGSync 播种时机（reset 前）/extractor 无随机源/DDIM eta=0 确定性/reset 内部采样覆盖——已记录 |

## 4. 接口与代码纪律

- 评估指标与控制器共用 `src/steer_comply/force_sensor.py EnvForceExtractor`（bulk 访问器唯一路径）；全库无 struct frame 访问器残留（verification_gate g4 静态检查）。
- 未修改任何既有文件（gate1_filters.py / gate1_grid_a.py / env_utils.py 等保持原样）。
- 方向约定实证：`mj_contactForce` 局部力经 frame 变换后为**施加在 geom2 上的力**（box-on-plane 实证 +9.809N）；F_ctl = env→obj 净合力。

**结论：阶段 2 单测全部通过，允许进入 B4 独立验证门（小规模 smoke 评估）。**
