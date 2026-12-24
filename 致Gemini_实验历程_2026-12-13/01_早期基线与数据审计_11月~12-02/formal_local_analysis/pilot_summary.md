# pilot_summary.md — Gate 0 小样本配对评估 pilot 总结

日期：2026-12-02 ｜ 范围：按执行单 02 第七节——**仅** baseline seed1 与 fixed_force_penalty seed1 的 `ft_policy_240000_steps.zip`，8 个 eval seeds（50000~50007），相同 seeds 完整重复 1 遍，总计 32 episodes，实测耗时 9m58s（预期 8~10 分钟 ✓）。
数据文件：`gate0_2026-12-02/pilot_episodes.jsonl`、`pilot_summary.json`、`pilot_32ep.log`
**未运行其余 8 个 checkpoint；未扩大样本量；pilot 数据不用于方法性能比较。**

## 1. 配对 hash 检查结果 ✅

| 检查 | 结果 |
|---|---|
| pass 内配对：同一 (pass, ep_seed) 下 baseline 与 ffp 的 init_state_hash 一致 | **16/16 一致** |
| pass 间复现：同一 (method, ep_seed) 在 pass0 与 pass1 的 init_state_hash 一致 | **16/16 一致** |

即 F1 修复后，同 seed → 逐字节相同初始状态（obs hash = reset obs 的 md5 前 12 位），且 baseline 与 ffp 面对**相同初始状态集合**。Gate 0 的"配对初始状态"条件成立。

**注意边界**：确定性只到初始状态为止。`deterministic=False` 的策略推理带随机性，pass0 与 pass1 的轨迹/力序列不同（例：baseline pass0 force_mean=1.59 vs pass1=2.85），success 恰好一致（0.875）。即配对消除了初始状态方差，**不消除策略采样方差**；正式重评的配对分析应基于 per-episode 配对差值 + 多次采样。

## 2. native success vs reward-proxy success ✅

- 32 episodes 中不一致数 = **0/32**（两组方法、两遍均一致）。
- 本 pilot 的评估链不带 CBF wrapper，proxy（reward > -1 ⇔ 原始 sparse reward > 0）与 robosuite 原生 `is_success` 在此任务上等价。
- 附带说明：训练日志中 ffp run 的 eval 曾把 CBFRewardWrapper 包在 eval env 上（F4），其 proxy 受 penalty 污染的可能性存在；pilot 表明在无 wrapper 的干净评估下 proxy=native，因此正式重评采用原生判定（已接入 `utils.py`）后结果口径干净可比。

## 3. 力记录完整性（v2 复核后已补齐底层步级）✅

- **v2 复核（2026-12-02，阻塞项修复）**：`gate0_pilot_eval_v2.py` 采用**评估专用聚合**——评估驱动绕开 `ActionChunkWrapper`，手动复现其 chunk 语义（每 chunk = predict 一次 + 顺序执行 4 个底层步；chunk reward = Σ(底层步 reward − reward_offset)；done = any(底层步 done) 或满 100 chunks；保持 `deterministic=False` 与完整 100 chunk 步）。**训练路径未动**：`ActionChunkWrapper` 的 reward/action/done/success 语义与固定惩罚行为不变，历史 checkpoint 不需要重训。
- 每个底层步记录：`mj_contactForce` 逐接触 `[geom1, geom2, 世界系力向量(x,y,z), 接触法向(x,y,z)]`（法向 = 接触 frame x 轴），及候选标量：过滤 gripper0 目标接触后的 `max_single_grip`（最大单接触力）、`sum_norms_grip`（逐接触范数求和）、`net_grip_norm`（向量求和净力范数，仅作诊断）、`sum_norms_all`（全部接触）；chunk 边界另记录旧训练口径 A 度量（cfrc_ext 3-body abs-sum-norm，用于 F_max=400 追溯）。
- **v2 最小复核结果（baseline seed1 + ffp seed1 × 4 eval seeds = 8 episodes，耗时 2m50s）**：
  - hash 配对：两方法同 seed 初始状态 hash **4/4 一致** ✅
  - 力完整性：每 episode **100 chunk 点 + 400 底层步记录**，8/8 完整 ✅（`pilot_v2_check.json`）
  - 失败 episode 不丢失：8 episodes 全部记录（本批 8/8 native success，失败样本未出现；代码路径对失败/成功一视同仁）
  - proxy vs native：8/8 一致 ✅
  - 阈值 250/300/350/400 均从**同一 rollout 的记录**后处理（`pilot_v2_check.json` thresholds 节，不重复跑）：本批 A(chunk) max=41.4、sum_norms_grip(底层步) max=74.4，均远低于 250 → 越限率全 0（与训练日志 violation 后期≈0 一致）；该表仅演示管线，不构成方法比较。
  - 数据文件：`pilot_episodes_v2.jsonl`（8 行，10.1MB，~1.26MB/episode）

## 4. 实测耗时与正式重评时间估算

- v2 实测（含底层步力记录开销）：每 (checkpoint × 4 episodes) ≈ **74~75s**（含 ~5s 模型加载），即单 episode ≈ **17.5s**（100 chunk 步，V100 单跑），与 v1 的 17.3s 基本持平——逐接触记录开销可忽略。
- 正式重评（10 个共同 96 万 checkpoint × 200 episodes，单 pass）：10 × 200 × 17.5s ≈ **9.7 GPU 小时**（含加载开销）。
- 数据量：~1.26MB/episode × 2000 episodes ≈ **2.5GB**，当前 /data 余量充足。
- 若需 pass 间复现验证，可追加第二 pass（总 ~19.4 小时），但 Gate 0 v1 已验证 pass 间初始状态复现，单 pass 即可。
- pilot 全程 CPU 占用单核、GPU 显存 ~1.5GB，可与其它任务并行。

## 5. Gate 0 交付物清单

| 交付物 | 路径 | 状态 |
|---|---|---|
| checkpoint_recheck.md | `gate0_2026-12-02/checkpoint_recheck.md` | ✅（21 条目全存在、ZIP 全 OK、SHA-256 全 OK、4 个代表 ckpt 可加载；final_policy.zip=ft_policy_340000 完整副本，原"123B 异常"结论更正） |
| force_audit.md | `gate0_2026-12-02/force_audit.md` | ✅（A 度量≈39% 覆盖率、漏 pad；向量求和因挤压对消不可用；F_max=400 与训练度量自洽） |
| pilot_summary.md | 本文档 | ✅ |
| pilot v2 数据 | `gate0_2026-12-02/pilot_episodes_v2.jsonl`、`pilot_v2_check.json` | ✅（8 episodes 底层步级逐接触记录 + 阈值 250/300/350/400 同 rollout 后处理演示） |
| 配对 hash 检查 | 本文 §1 | ✅ 16/16 + 16/16 |
| native vs proxy | 本文 §2 | ✅ 0/32 不一致 |
| 力记录完整性 | 本文 §3 | ✅ v2 已补齐：chunk 级 100/100 + 底层步级 400/400（逐接触 geom pair/力向量/法向 + 候选标量），8/8 完整 |
| 时间估算 | 本文 §4 | ✅ ~9.6 GPU 小时（10 ckpt × 200 ep） |

## 6. Gate 0 之后

按执行单约定：**pilot v2 复核完成后暂停，未启动正式重评或训练**。Gate 0 阻塞项（底层步力记录）已修复并复核通过；正式重评（10 个共同 96 万 checkpoint × 200 episodes 配对评估，预计 ~9.7 GPU 小时）等待你的手动开启指令。已知约束：长时间任务启动前必须由用户手动开启并知会。正式重评时扩展 `gate0_pilot_eval_v2.py` 的 `CKPTS` 到 10 个 `ft_policy_240000` + `SEEDS` 到 200 个（每 episode 一个 seed），一次产出：success（native）、逐接触力、阈值 250/300/350/400 越限率、力—时间积分。
