# force_audit.md — 接触力度量审计（cfrc_ext vs mj_contactForce）

日期：2026-12-02 ｜ 性质：只读代码审计 + 小样本测量（随机动作 10ep、训练策略 rollout ≤5ep，无训练）
数据文件：`gate0_2026-12-02/force_audit_data.json`、`force_coverage.json`

## 1. 现行度量 A（训练 CBF 惩罚所用）的定义

`cbf_reward_wrapper.py:29-43`：对 3 个 body（`gripper0_eef`、`gripper0_rightfinger`、`gripper0_leftfinger`）读取 `sim.data.cfrc_ext[bid][:3]`，逐分量取绝对值后向量相加，再取欧氏范数：

```
A = ‖ Σ_b |cfrc_ext[b]_{1:3}| ‖   （单位 N，世界系）
```

- `cfrc_ext[b]`：MuJoCo 输出的该 body 所受外部约束力的 6D wrench（前 3 分量为力），包含该 body 所有 geom 上的接触力以及（可能的）关节限位/等式约束力；采样位置为 body 质心，世界坐标系。
- `collect_contact_force_simple.py:52-61` 与 `collect_contact_force_v3.py`（方式1）使用同族度量（v3 为逐 body 取范数再相加 B=Σ‖cfrc_ext[b]‖）。**F_max=400 的标定与训练惩罚度量同族一致**（v3 random 100 rollouts，per-ep max p95=393.4 → 取 400）。
- 实测（随机动作 1000 步）：A 与 B 数值逐点相同（非零步集中在单一 body），故 A≈B，不再区分。

## 2. mj_contactForce 侧（逐接触力"真值"）

`mujoco.mj_contactForce(model._model, data._data, i, res)`（mujoco 2.3.5；robosuite 的 MjModel/MjData 包装类需取其 `._model`/`._data` 底层对象）给出第 i 个接触的 6D 力，前 3 分量为接触系力（x 轴=法向），旋转不改变范数。

两种汇总对比（训练策略 rollout，baseline seed2 96万 ckpt）：

| 汇总 | 定义 | mean | p95 | max | 说明 |
|---|---|---|---|---|---|
| A | 现行 cfrc_ext 度量 | 1.13~2.57 | 4.79~11.54 | 32.5~98.5 | 训练日志 force_mean 1.3~6.7 同量级 ✅ |
| C = ‖Σ gripper 接触力向量‖ | 净力 | ~0.0005 | — | 0.013 | **向量对消**：夹持/挤压时左右指力互相抵消，净力≈0 ❌不可用 |
| D = ‖Σ 全部接触力向量‖ | 全接触净力 | ~0.003 | — | 0.048 | 同理被对消 ❌不可用 |
| G = Σ gripper 相关接触力范数 | 逐接触范数求和（含 pad 等全部 gripper0 geom） | 7.05 | 31.0 | 55.4 | **覆盖最全** |

结论：**向量求和类度量（C/D）因挤压对消不可用；只有"范数求和"类度量（A/G）有意义。**

## 3. 覆盖审计：A 漏掉了 pad 接触

- 接触对 census（政策 rollout 实测示例）：`SquareNut_g4 ~ gripper0_finger1_collision`（14.0N）属于 A 覆盖的 body；但 `gripper0_finger1_pad_collision ~ SquareNut_g4`（21.6N）的 pad geom 挂在**不在 A 列表内的 body** 上 → **A 漏计**。
- 量化（300 步政策 rollout）：`A/G = 0.386`（A 只捕捉到全部 gripper 接触力的 ~39%），corr(A,G)=0.80；gripper 接触发生在 ~30% 的步。
- 即：A 是 gripper 接触力的**一致但有系统性低估的子集度量**（漏 pad 等 geom）。

## 4. 对 F_max=400 与训练记录的解读

- F_max=400 以 A 族度量标定（random-action per-ep max p95=393），训练惩罚也用 A 度量 → **自洽**。惩罚/越限判定内部一致，无单位错位。
- 训练日志 `[CBF] force_max` 早期达 627/676（>400 触发 penalty），属 A 度量的真实尖峰；`force_mean` 2~6 与本次政策 rollout 实测 A mean 1.13~2.57 一致。
- 随机动作在本机复测 A mean=0.09（极少接触），与 v3 标定时（per-ep max p95=393）分布差异大——原因是 v3 看 per-ep **max**（尾部），本审计看 step 均值；协议不同，不构成矛盾。

## 5. 底层步级逐接触记录（Gate 0 v2，2026-12-02）

评估专用聚合（`gate0_pilot_eval_v2.py`）已把力记录粒度从 chunk 级提升为**底层步级**，定义如下（每底层步记录一次，每 episode = 100 chunks × 4 = 400 条）：

| 字段 | 定义 | 用途 |
|---|---|---|
| `contacts` | 逐接触 `[geom1, geom2, 世界系力向量(x,y,z), 接触法向(x,y,z)]`（`mj_contactForce`，法向=接触 frame x 轴；含零力接触条目） | 原始数据，全部保留（不因挤压对消删除） |
| `max_single_grip` | 过滤 gripper0 目标接触后的最大单接触力范数 | 峰值指标候选 |
| `sum_norms_grip` | gripper0 相关接触力范数之和（含 pad 等全部 gripper0 geom，即 §2 的 G） | 总接触负荷指标候选 |
| `net_grip_norm` | gripper 接触力**向量求和**后的净力范数 | **仅作净外力诊断**，不能单独代表总接触负荷（挤压对消，见 §2） |
| `sum_norms_all` | 全部接触力范数之和 | 全局接触诊断 |
| `A`（chunk 边界） | 旧训练口径 cfrc_ext 3-body abs-sum-norm | F_max=400 追溯与训练一致性 |

**关于挤压对消**：向量求和（`net_grip_norm`）因左右指挤压对消而 ≈0，不可用作总负荷代表，但作为净外力诊断予以保留；逐接触原始数据全部保存，后续分析可自行重建任何汇总方式。

**阈值后处理**：阈值 250/300/350/400 的越限率从**同一 rollout 的记录**统一后处理（`pilot_v2_check.json`），不重复跑四遍。注意：A 为 chunk 边界采样（训练口径），`sum_norms_grip`/`max_single_grip` 为底层步级——同一阈值在不同度量上的数值含义不同，跨度量比较阈值越限率时需在报告中声明所用度量。

**采样粒度边界声明**：A 仍是每 4 底层步采样 1 次（与训练口径一致）；底层步级候选标量才是完整的 400 点/episode。正式重评将同时产出两者。

## 6. 建议（供 Gate 0 与正式重评使用）

1. 继续以 A 作为惩罚/越限追溯度量（与训练完全一致），保证与历史日志的可比性。
2. 正式重评每 episode 同时保存：A（chunk 级）、全部底层步逐接触记录、候选标量、native success、episode 长度、initial-state hash——已在 v2 pilot 实现并通过最小复核（8/8 episode 完整、hash 配对 4/4、proxy=native 8/8）。
3. 不要把 cfrc_ext 的 A 与 mj_contactForce 的净力（向量求和）直接互换使用——后者会因对消而失效；净力仅保留为诊断量。
4. 若未来要重标定 F_max 的物理含义，应基于 G（sum_norms_grip）度量重新定义阈值。
