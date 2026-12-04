# gate1_pilot_summary.md — Gate 1 hard safety filter pilot

日期：2026-12-03 ｜ 紧条件：offset_x_+10mm（dx=0.01m=10mm, dy=0.0m；calibration success=0.72）｜ ckpt：baseline seed1 ft_policy_240000 ｜ 每组 100 配对 episodes（seeds 50000~50099）｜ **单 seed pilot，仅描述性**


## 1. 总表

| 组 | n | success | proxy | oe_ms_peak | oe_sum_peak | oe_FTI | 干预率 | 干预幅度 | ge碰撞率 | ge峰值均值 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 100 | 0.760 | 0.760 | 10.4 | 15.2 | 4.19 | 0.0000 | 0.0000 | 0.070 | 6.2 |
| ForceDamp@21 | 100 | 0.790 | 0.790 | 9.9 | 13.8 | 3.30 | 0.0018 | 0.0289 | 0.000 | 0.0 |
| ForceDamp@39 | 100 | 0.790 | 0.790 | 10.9 | 16.3 | 3.48 | 0.0004 | 0.0097 | 0.050 | 2.8 |
| ForceDamp@50 | 100 | 0.790 | 0.790 | 10.2 | 15.1 | 2.90 | 0.0001 | 0.0037 | 0.040 | 5.4 |
| ForceDamp@98 | 100 | 0.790 | 0.790 | 10.1 | 15.4 | 4.31 | 0.0000 | 0.0000 | 0.010 | 0.5 |
| ForceStop@21 | 100 | 0.750 | 0.750 | 9.7 | 14.9 | 3.82 | 0.0016 | 0.1318 | 0.070 | 6.9 |
| ForceStop@39 | 100 | 0.730 | 0.730 | 9.9 | 15.0 | 3.10 | 0.0003 | 0.0321 | 0.040 | 3.4 |
| ForceStop@50 | 100 | 0.750 | 0.750 | 10.2 | 14.4 | 3.01 | 0.0001 | 0.0152 | 0.040 | 2.5 |
| ForceStop@98 | 100 | 0.790 | 0.790 | 9.9 | 14.4 | 3.95 | 0.0000 | 0.0000 | 0.060 | 1.8 |

## 2. 各阈值 episode 越限率（obj×peg sum_norms 任一步超阈值）

| 组 | @21 | @39 | @50 | @98 |
|---|---|---|---|---|
| baseline | 0.340 | 0.090 | 0.040 | 0.000 |
| ForceDamp@21 | 0.300 | 0.080 | 0.030 | 0.000 |
| ForceDamp@39 | 0.360 | 0.120 | 0.040 | 0.000 |
| ForceDamp@50 | 0.290 | 0.080 | 0.030 | 0.010 |
| ForceDamp@98 | 0.330 | 0.100 | 0.040 | 0.000 |
| ForceStop@21 | 0.290 | 0.060 | 0.010 | 0.000 |
| ForceStop@39 | 0.320 | 0.070 | 0.050 | 0.000 |
| ForceStop@50 | 0.290 | 0.070 | 0.030 | 0.000 |
| ForceStop@98 | 0.290 | 0.070 | 0.030 | 0.000 |

## 3. 成功/失败分层（oe_FTI 均值）

| 组 | n_succ | oe_FTI succ | n_fail | oe_FTI fail |
|---|---|---|---|---|
| baseline | 76 | 4.03 | 24 | 4.67 |
| ForceDamp@21 | 79 | 2.97 | 21 | 4.54 |
| ForceDamp@39 | 79 | 3.34 | 21 | 3.98 |
| ForceDamp@50 | 79 | 3.57 | 21 | 0.41 |
| ForceDamp@98 | 79 | 3.14 | 21 | 8.71 |
| ForceStop@21 | 75 | 4.33 | 25 | 2.30 |
| ForceStop@39 | 73 | 3.59 | 27 | 1.79 |
| ForceStop@50 | 75 | 3.27 | 25 | 2.24 |
| ForceStop@98 | 79 | 3.62 | 21 | 5.21 |

## 4. 解释口径检查（执行单 §七）

- ForceDamp@21: Δsuccess=+0.030, Δoe_ms_peak=-0.5N, 干预率=0.0018, Δge碰撞率=-0.070
- ForceDamp@39: Δsuccess=+0.030, Δoe_ms_peak=+0.5N, 干预率=0.0004, Δge碰撞率=-0.020
- ForceDamp@50: Δsuccess=+0.030, Δoe_ms_peak=-0.2N, 干预率=0.0001, Δge碰撞率=-0.030
- ForceDamp@98: Δsuccess=+0.030, Δoe_ms_peak=-0.3N, 干预率=0.0000, Δge碰撞率=-0.060
- ForceStop@21: Δsuccess=-0.010, Δoe_ms_peak=-0.7N, 干预率=0.0016, Δge碰撞率=+0.000
- ForceStop@39: Δsuccess=-0.030, Δoe_ms_peak=-0.5N, 干预率=0.0003, Δge碰撞率=-0.030
- ForceStop@50: Δsuccess=-0.010, Δoe_ms_peak=-0.2N, 干预率=0.0001, Δge碰撞率=-0.030
- ForceStop@98: Δsuccess=+0.030, Δoe_ms_peak=-0.5N, 干预率=0.0000, Δge碰撞率=-0.010

判定规则提醒：成功显著下降且插入力下降→制动有代价；成功不降且干预率很低→「制动有害」动机不成立；干预率全 0→实现无效需先修；高能碰撞增加→不得称「整体更安全」。本 pilot 为单 seed 描述性结果，不构成 Gate 判定。

## 5. 产物

- `gate1_pilot_compact.csv`：逐 episode 紧凑指标；`pilot_episodes_*.jsonl`：逐底层步干预日志（服务器保留）
- `gate1_pilot_overview.png`：六面板总览图
- `calibration.json` / `calibration_episodes.jsonl`：紧条件标定
- 单测：`gate1_filter_tests.py`（28/28 PASS）；动作审计：`gate1_action_mapping_audit.md`
