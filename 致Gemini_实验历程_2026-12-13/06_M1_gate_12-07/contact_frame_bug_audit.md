# 重大审计发现：MuJoCo 2.3.5 接触 frame 结构体访问器失效（2026-12-07）

> 状态：**Phase-0 暂停中**（按指挥部情景树执行）。本文档为根因报告，不改动任何旧归档、不重跑任何旧数据。
> 触发：M1 阶段 2 导纳符号单测前置探测。

## 1. 最小对照表（指挥部要求格式）

| 检查项 | 纯 mujoco 探测（box-on-plane） | robosuite 实际环境（Square, +10mm） |
|---|---|---|
| MuJoCo 版本与解释器路径 | 2.3.5 / `/data/miniconda/envs/dsrl/bin/python` | 同左（robosuite binding 包装同一对象） |
| frame 原始 9 元素（struct 访问器 `d.contact[i].frame`） | **全零** | **部分全零（plane 类接触）、部分非零垃圾** |
| frame 原始 9 元素（bulk 访问器 `d.contact.frame[i]`） | **合法旋转矩阵**（如 `[[0,0,1],[0,1,0],[-1,0,0]]`） | **合法旋转矩阵** |
| 正交误差 ‖R Rᵀ−I‖ | struct: 1.732（即全零矩阵距单位阵）; bulk: ~0 | 同左 |
| det(R) | struct: 0; bulk: **+1.0** | 同左 |
| c.pos 是否有限 | struct: 有限但**值错误**（[-0.1,-0.1,-0.1]，应为接触点 [-0.1,-0.1,≈0]）; bulk: 正确 | 同左 |
| 局部力范数 ‖res[:3]‖（`mj_contactForce`） | 正确（box-on-plane ≈ mg/4 = 2.45N/contact） | 正确 |
| 世界变换后力范数 | struct: 0 或扭曲（不守恒）; bulk: **= 局部范数，ratio 精确 1.000000** | 同左 |
| 已知下压接触的力方向 | bulk: +z（正确） | bulk: obj×peg 接触方向合理；struct: 不可用 |
| step 前后复制/视图是否变化 | bulk 视图在 step 后更新（活视图，须同一步内复制） | 同左 |

**机制结论**：mujoco 2.3.5 Python bindings 中 `MjContact` 结构体逐项访问器（`d.contact[i].frame` / `.pos`）字段偏移错位，读取到错误内存；批量数组访问器（`_MjContactList.frame`，`d.contact.frame` → shape (ncon,9)）读取同一底层 buffer 的正确偏移，数据完全有效（正交、det=+1、范数守恒精确 1.0）。`geom1/geom2/dim` 字段在 struct 访问器中仍然正确（接触对分类未受影响）。

## 2. 旧生产路径受损评估（情景 C 确认）

**全部旧接触力管线使用坏访问器**（`c = sim.data.contact[i]` → `c.frame.reshape(3,3)`）：
- `gate1_filters.py` `ForceReader.read()` L43–47（Gate 1 pilot / Gate 1 A 全网格 / 干预分析）；
- `formal_reeval.py` `step_records()` L139–147（正式重评 2000 episodes、contactgroup 分析、阈值分位数、ffp T03b、D2/D2+ 标签源 steering pilot buffer 的 `oe_sum_steps` 同源于 `gate1_filters.ForceReader`）。

用正确 bulk 访问器对真实策略 rollout（baseline seed1, 96 万 ckpt, seed 50000, +10mm）逐接触对比：

| 接触组 | n | struct 影响 | 真值 loc_norm 均值 | struct fn 均值 | struct/bulk 逐接触比 |
|---|---|---|---|---|---|
| obj×peg | 11 | 非零垃圾 frame | 2.568 | 6.231 | **median 2.54，range 0.09–2.78（随机扭曲）** |
| obj×env（table 等 plane 类） | 6906 | **frame 全零 → fn=0，接触全部隐形丢弃** | 0.008 | 0.000 | 0.000 |

**直接后果（只记录、不自行改值）**：

1. **「obj×(peg∪env) ≡ obj×peg，因为 obj×env 零非零接触」的冻结结论是访问器 bug 的假象**：obj×env（桌面/平面类）接触真实存在但被全零 frame 静默归零。三接触组体系中 obj×env 组需要按正确访问器重估（2000 episodes 的「零非零接触」不成立）。
2. **obj×peg 的旧力值被随机扭曲**（逐接触 0.09–2.78 倍），不是一致缩放：Gate 1 A 的 oe_fti / oe_ms_peak、阈值分位数 21/39/50/98N、滤波器触发与干预记录、干预率、转移矩阵、以及 formal_reeval 的接触组指标与 ffp T03b 力指标、D2/D2+ 的 `oe_sum_steps` 标签，全部基于扭曲值。
3. **归档 JSONL 中保存的 fw 分量与 oe_normal 是垃圾变换的输出，真值不可从归档恢复**（每接触的垃圾矩阵不同且未保存 res[:3]）。恢复路径只有授权后按正确访问器重跑评估——**本次未获授权，未重跑**。
4. **相对比较的有效性存疑**：扭曲逐接触变化（非一致标量），baseline 与 filter 臂之间的配对差值受到注入噪声的影响；success 等不依赖力的指标不受影响。

## 3. 修复路径（仅限新管线，已验证）

新 `steer_comply` 管线使用 **bulk 访问器**（`np.asarray(raw_data.contact.frame)[i].reshape(3,3)`，同一步内复制），已验证：范数守恒精确 1.000000、正交误差 ~0、det=+1、已知下压方向 +z。旧脚本一律不改动。

## 4. 待指挥部决策

1. 旧 oe 指标与 Gate 1 A / formal_reeval / D2 结论的处置（重估授权与否）；
2. Phase-0 是否按新 bulk 访问器继续（阶段 2 单测继续，Phase-0 网格仍暂停待批）；
3. 勘误文档是否追加本条（影响 ERRATA 中 Gate 1 A 相关数字的可解释性）。

**本文档不改变任何冻结归档；旧数据原样保留。**
