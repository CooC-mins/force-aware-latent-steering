# Step 1：StuckDetector 离线标定报告（v2，2026-12-16）

> 依据：`docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` §0 Step 1、§4.2
> 性质：**纯离线、只读**（未触碰 GPU / 仿真 / 任何既有数据文件）
> 数据：Phase-0 归档 `m1_gate_2026-12-07/phase0/episodes_s{1..5}_{adm15,baseline}.jsonl`（500+500 eps，400 步×14 列/条）
> 结果一句话：**分层检测器满足门槛——FPR_strict = 8.3%（<10% ✓）、FPR_physical = 2.9%、Recall = 1.0（>85% ✓）**；运行时检测器已落地 `src/steer_comply/stuck_detector.py`。

---

## 1. 标定对象与门槛

| 门槛（执行书 §0） | 要求 | 本报告结果 |
|---|---|---|
| easy 局误触发率 FPR | < 10% | **8.3%**（strict）/ **2.9%**（physical，见 §4 口径说明） |
| hard 失败局召回率 Recall | > 85% | **1.000**（121/121） |

标签（执行书 §2.4）：easy = 同 `(policy_seed, ep_seed)` 下 baseline 成功（373/500）；hard 失败局 = hard ∩ adm15 失败（121）。另有 easy ∩ adm15 失败 20 局（5.4%）。

## 2. 关键诊断过程（为什么不能直接用执行书原始判据）

执行书 §4.2 原始判据 = 「chunk≥18 + w3 平均接触力≥阈值 + 垂向停滞（dz）」。离线网格搜索（`calibrate_stuck_detector.py` v1，252 组合）**无一过线**，根因三条（`diagnose.py`/`diagnose2.py` 可复跑）：

1. **19–25% hard 失败局在 chunk≥18 后从未达到 ≥4N 接触力**（走丢/未压上柱顶型失败）。任何接触类特征对其物理不可见 → 纯接触判据 Recall 上限 ≈ 0.65–0.81。
2. **归档日志无逐步 `eef_z`**，只有逐步位移模长 `|dp|`（mm，列 8）。位移模长是**保守代理**：横向滑移型卡阻 z 停滞但 |dp| 大 → 代理版漏报（运行时 z 版召回只会更高）。
3. easy 局 adm15 首次成功 chunk 分位数：p50=29、p90=42、p95=52、p99=80 → **超时兜底阈值 T1=60 时仅 ~3–4% easy 局尚未成功**，超时机制 FPR 代价小。

## 3. 最终分层设计（标定选定）

chunk 级锁存，`c ≥ min_chunk_idx` 且尚未成功时，满足任一即锁存：

| 档 | 条件 | 设计目的 | 选定参数 |
|---|---|---|---|
| **A 早期精确**（执行书原文） | w3 平均接触力 ≥ `f_contact_min` 且停滞 ≤ `disp_stall_max` | 压在柱顶垂向卡死，尽早接管 | `f_contact_min=8.0N`（6–10N 不敏感平台期）、`disp_stall_max=0.2mm/step` |
| **B 超时兜底** | `c ≥ T1` 且最近 `Wt` chunk 内 max 力 ≥ `f_lo` | 间歇接触/滑移型卡阻 | `T1=60`、`Wt=10`、`f_lo=2.0N` |
| **C 安全网** | `c ≥ T2` 无条件 | 走丢/从未接触型失败，保 Recall | `T2=80` |

选定组合（`min_chunk_idx=18`，`window=3`）：486 组合中 **216 个过线**（参数高原宽、不敏感，稳健）。

## 4. 结果

- **Recall = 1.000**（121/121）；触发档分布：A_early 22（18%）、B_timeout 52（43%）、C_catchall 47（39%）；中位锁存 chunk = 60（A 档中位更早，见 JSON `tiers`/`med_latch`）。
- **FPR_strict = 8.3%**（31/373）：easy 局中首次成功前被锁存的比例。构成 = 20 局（5.4%）easy∩adm15失败——**物理上是正确触发**（这些局正在失败，本应接管）+ 11 局（2.9%）真正的成功中被劫持。
- **FPR_physical = 2.9%**：真正"误伤成功局"的比例。G1 门（easy 保留 ≥0.92）在检测器侧留有充足裕度。

### 口径声明
- strict 按执行书字面（easy 局触发即计）；physical 只统计"原本会成功却被提前接管"。两者均 <10%，**双口径过线**。

## 5. 遗留事项（不阻塞 Step 2，Step 3 复核）

1. **dz vs disp 口径**：运行时 A 档用 `eef_z`（`dz_stall_max=0.0015m`，执行书默认值），与离线 disp 代理（0.2mm/step×12 步 ≈ 路径 2.4mm）不完全等价；z 版预计召回更高、FPR 略升（当前 8.3% 距 10% 仅 1.7pp 裕度）。**Step 3 在验证段 79500–79599 实跑时必须复核双指标**，并按执行书对比 `unlatch_drop_z ∈ {None, 0.006}`。
2. **中位锁存偏晚（chunk 60）**：B/C 档主导的局只剩 40/20 chunk 给恢复期；Rung-1/Rung-2 的时间预算分析需据此设定预期。若 Step 3 显示 z 版 A 档召回显著升高，中位锁存将前移。
3. 离线标定基于 `+10mm` 单条件；`+5/+15mm` 与刚度变体的参数稳健性在 1 月鲁棒性阶段复核。

## 6. 文件清单与复现

| 文件 | 说明 |
|---|---|
| `step1_calibration/calibrate_stuck_detector.py` | 分层检测器标定主脚本（最终版） |
| `step1_calibration/diagnose.py` / `diagnose2.py` | 诊断脚本（特征覆盖率/分位数/组合草案） |
| `step1_calibration/stuck_detector_calibration.json` | 全网格 486 组合结果 + 选定参数 |
| `src/steer_comply/stuck_detector.py` | **运行时检测器**（eef_z 口径，含 B/C 档与 unlatch，默认参数=本标定选定值） |

复现：`cd /data/coding/dsrl && /data/miniconda/envs/dsrl/bin/python v2_stuck_gated_2026-12-16/step1_calibration/calibrate_stuck_detector.py`（纯 CPU，<2 分钟）

STATUS: DONE
