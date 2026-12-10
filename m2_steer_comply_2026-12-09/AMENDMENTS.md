# M2 Amendments（任务 C 实施期记录）

所有修改均为**测试脚本/日志层面**，不涉及冻结文件（admittance_wrapper.py / force_sensor.py /
rng_sync.py / cfg / 底座 DP），不涉及任何已冻结的行为门槛、奖励公式、超参或 seed 段。
预注册 PREREGISTRATION.md（任务 B 冻结版）无需改判。

## #1 test_m2_hard.py — 补注册 OmegaConf `now` resolver（2026-12-09）
- 现象：`UnsupportedInterpolationType: Unsupported interpolation type now`（首次运行即失败，未产生任何数据）。
- 修复：test/train/eval 三脚本统一注册 `eval`/`round_up`/`round_down`/`now` 四个 resolver（与既有运行器一致）。
- 性质：环境加载 plumbing，无行为影响。

## #2 test_m2_hard.py / train_m2_pilot.py / eval_m2_pilot.py — `import gym` → `import gymnasium as gym`（2026-12-09）
- 现象：`ModuleNotFoundError: No module named 'gym'`（环境只有 gymnasium 1.2.0，与仓库内 stable-baselines3 一致）。
- 修复：三脚本统一改 gymnasium。
- 性质：依赖名修正，无行为影响。

## #3 test_m2_hard.py — T3/T7 两处测试自身缺陷修复（2026-12-09）
- T3 根因：测试用 `(a2-a)*0.05` 重建 `dp_yield`，但 `a2` 在 wrapper 出口经 `clip(±1)` 饱和，
  截断损耗使重建值偏离内部未截断量，`dot` 出现 −0.0625 伪违例（wrapper 内部断言从未触发，
  其 `dp_active = 阻断项 + k(f−f_th)n̂` 沿 n̂ 恒 ≥0）。
  修复：测试输入限幅 |a[:3]|≤0.6（|dp_exec|≤0.045<0.05，clip 永不介入），截断效应属动作空间饱和，
  由 `clip_loss_tangential` 日志另行覆盖。**wrapper 逐位未动。**
- T7a 根因：`bp.__call__ = spy` 设在实例上，`bp(...)` 走 `type(bp).__call__`，spy 未触发（KeyError）。
  修复：patch 类方法并在 finally 恢复。
- T7b 根因：`w` 为 float32，`np.linalg.norm` float32 累加舍入 ~2e-7 超出 1e-9 容差。
  修复：cast float64 后算范数（元素 ±2.0 在 float32 精确表示，语义不变）。
- 结果：第五次运行 **ALL PASS (11/11)**，结果落盘 `test_m2_hard_results.json`。

## #4 train_m2_pilot.py — 训练记录增补 h 分量统计（2026-12-09）
- 依据：Rev1.1 C3「需记录 8 分量 min/max/p50/p95/饱和比例/NaN 检查」。
- 增补：每 episode 聚合 `ep_log["chunks"]` 的 8D h → `h_stats{min,max,p50,p95,sat_frac,nan}`；
  NaN/Inf 直接 raise（与既有 NaN 监控同级）。饱和口径：|h_i|≥1.0 的 chunk 比例。
- 性质：**纯日志增补**，训练循环/奖励/超参/checkpoint 逻辑零改动。

## #5 六臂评估运行事件：夜间系统挂起与断点续跑（2026-12-10）
- 事件：评估链 00:50 启动后，00:55–11:29 系统 suspend，进程冻结 10.5h；11:29 唤醒自动继续。
- 处置：旧后台任务 12h wall-clock 超时将至（12:50），主动 TaskStop；验证末行 JSON 完整后
  以新窗口重启。eval_m2_pilot.py / run_phase0_gate.py 均按 ep_seed 去重续跑，无重复、无丢失。
- 数据影响：**无**。最终 6×100 唯一 ep_seed 全覆盖 80100–80199（analysis_report g6 核验）。
- 性质：运行环境事件，方法/协议/数据零改动。
