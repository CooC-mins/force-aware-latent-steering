# Step 3 快报：Rung-1 零训练排斥切换 vs 三臂（v2，2026-12-18）

**性质：pilot 方向性快报**（DeepSeek §3.2 口径：100 局对 Δsucc≈+0.06 欠功效，
不冒用 run 级 CI；ep_seed 配对 bootstrap B=10000，boot_seed=20261218）。

## 数据

验证段 79500–79599（100 局/臂，+10mm 偏移协议，四臂同 salt `v2_dev_eval_v1` 逐位配对）：

| 文件 | sha256前16 | 行数 |
|---|---|---|
| step3_baseline.jsonl | 774e8637e65ab462 | 100 |
| step3_adm15.jsonl | 9ff0c19d15041613 | 100 |
| step3_rung1.jsonl | 51fe73f68e6c9622 | 100 |
| step3_spiral.jsonl | c578e19548e4a889 | 100 |
| step3_analysis.json | fe4e1a9ad62cfd25 | — |

检测器：disp 口径（d_max=0.2mm/step，z 复核后切换，见 §4）。Rung-1：r=2.0 球面排斥、
hold_chunks=2、cos<0.2、fail_memory=8、max_fails=8 熔断→SpiralMacro 兜底、
unlatch=None。SpiralMacro：r_max=12mm、96 步、dz=-1mm/step（f≥25N 暂停）、姿态伺服锁定。

## 结果

### 成功率（n=100 配对）

| 臂 | succ | rate |
|---|---|---|
| baseline | 73/100 | 0.730 |
| adm15 | 72/100 | 0.720 |
| rung1 | 69/100 | 0.690 |
| spiral | 65/100 | 0.650 |

### 配对 Δsucc（Rung-1 减各臂，bootstrap 95% CI）

| 对比 | Δ | CI |
|---|---|---|
| rung1 − adm15 | **−0.030** | [−0.070, +0.000] |
| rung1 − baseline | −0.040 | [−0.090, +0.000] |
| rung1 − spiral | **+0.040** | [+0.010, +0.080] |

### easy/hard 分层（easy=baseline 成功 73 局，hard=27 局）

| 臂 | easy 保留率 [Wilson CI] | 门(CI下界≥0.92) | hard 恢复率 |
|---|---|---|---|
| adm15 | 0.959 [0.886, 0.986] | INDETERMINATE | 0.074 (2/27) |
| rung1 | 0.932 [0.849, 0.970] | INDETERMINATE | 0.037 (1/27) |
| spiral | 0.890 [0.798, 0.943] | INDETERMINATE | 0.000 (0/27) |
| baseline | — | — | 0.000 |

hard 上 rung1 − adm15 = −0.037 [−0.111, +0.000]。

### 门控机制

- 锁存率：adm15/rung1/spiral 三臂逐位一致 35/100（A_early 8 / B 19 / C 8）——配对纪律成立；
  baseline 臂轨迹不同（无导纳）旁观锁存 29。
- **rung1 锁存局中熔断 25/35（71%）**：8 个排斥方向全部无效是常态而非例外。
- 最差象限（easy∩锁存∩最终失败）：rung1 5 局、spiral 8 局。
- 安全：oe_fti p90 — baseline 123.9 / adm15 108.5 / rung1 99.6 / spiral 68.7，
  恢复臂无接触力退化。

## 判读（诚实版）

1. **Rung-1 零训练盲切对本任务无增益**：方向性为负（−3pp vs adm15），CI 上界贴 0；
   hard 恢复率反而低于纯 adm15（3.7% vs 7.4%——adm15 的 2 局是超时后自然甩进孔）。
   执行书 12.16–12.18 里程碑的「Rung-1 困难局恢复率显著超越 adm15」**未达成**。
2. Rung-1 显著强于手写螺旋基线（+4pp [+0.01,+0.08]）：潜空间盲切 > 无反馈几何扫描，
   但两者都不足以恢复 hard 局。
3. **对 Step 4 的含义**：零训练方法（无论潜空间盲切还是经典螺旋）都不够——
   「感知 6D 力螺旋 → 有向选模态」的学习型 Rung-2 是正方法的必要载体，pilot 结局
   与执行书的阶梯设计逻辑自洽。熔断率 71% 提供了直接动机：盲切方向空间已被穷举无效。
4. easy 出血存在但有限（rung1 最差象限 5/73）；保留率点估计 0.932 过 0.92 线但
   CI 下界 0.849 —— 100 局功效不足以判定门，正式裁决留 81000–81199 封箱（200 局）。

## 口径与合规声明

- 本快报为 pilot 方向性结论；所有 CI 为配对 bootstrap（B=10000），非 run 级 CI。
- z→disp 口径切换发生在本段采集**之前**，四臂全部使用 disp 口径检测器；变更正式登记于
  `v2_stuck_gated_2026-12-16/CHANGE_LOG.md` CL-001（含触发规则与裁决人）。
- **disp 口径 FPR 精度限制（DeepSeek V2 标注）**：点估计 7.3% ≤ 10% 门，但 95% CI =
  [4.1%, 12.7%]（n_succ=150），CI 上界越线；门的正式裁决依赖封箱段更大样本。
- **SpiralMacro 恢复率下界限制**：深蹲姿锁存点存在 ~+0.1-0.2mm/step 的 OSC 零空间偏置
  上漂（控制器层面物理事实，非实现 bug；DeepSeek V2 §5 确认方向保守、固定不再调），
  故 spiral 臂恢复率应读作经典基线的**下界**。r_max=12mm 覆盖充分性无法从本批日志
  直接测量（chunk 日志未记 x/y），留待后续需要时补插桩。
- 未触碰封箱段 81000–81199。easy/hard 划分以本批 baseline 臂为准，仅用于本报告分层。
- **配对验证（正式数据事后钉死，DeepSeek V2 条件①）**：100/100 局四臂 derived_seed
  完全一致；adm15/rung1/spiral 锁存前逐 chunk 的 (eef_z, f_mean) 序列 100/100 逐位一致；
  easy 局四臂同 chunk 成功（如 79500@24、79502@26）。

## 附：DeepSeek V3 四条件闭环（2026-12-18）

### ① safety 分报 DP/宏干预（阻断级）

oe_fti p90：baseline 123.9 / adm15 108.5 / rung1 99.6 / spiral 68.7。
锁存局(n=35)内：rung1 dp_iv 均值 71.0 / macro_iv 均值 4.0；spiral dp_iv 42.6 / macro_iv 5.3
（宏动作小、adm 很少拦宏；DP/w 注入动作大、adm 干预多）。全量中位数均为 0（未锁存局占多数）。

### ② adm15 hard 恢复 2 局的归因（阻断级）

- 79512（旁观锁存 C_catchall@80 → 成功@89）：c89 disp=9.5mm/step、f=0.25N——超时安全网后
  大力甩进孔；
- 79581（旁观锁存 B@63 → 成功@89）：c85-c89 disp 4.3-9.2mm/step 大力甩进。
- **两局均为「时间换成功」的自然甩入（非受控恢复），且都发生在 chunk 89/90 预算边缘**。
  Rung-2 的 reward/评价基线不得把此类末段运气计入「恢复」——Step 4 设计 reward 时
  应以「锁存后快速有向进孔」计功。

### ③ worst-quadrant tier 归因（建议级）

- rung1 5 局：C@80 ×1、B@60-70 ×3、A_early@52 ×1——**不集中 A_early**（1/5），
  「min_chunk_idx=18 偏早」疑虑弱支撑；按 V3 意见 Step 4 不动 A_early，记入 Step 5 再议。
- spiral 8 局：A_early ×3（@32/@42/@52）、B ×4、C ×1。
- 对照：rung1 有 3 局 easy∩锁存∩**成功**（79531 B、79553 A@32、79556 A@42）——
  即 Rung-1 在 3 个 easy 锁存局上真实恢复成功，spiral 为 0。

### ④ CL-001 tier 重推（建议级，Step 4 训前完成 ✅）

`step2_snapshot/rederive_tier_disp.py` 产出 `tier_rederive_disp.jsonl`
（sha256前16 a90f16c5fd7f840b）+ `tier_rederive_summary.json`。交叉表（z标签 × disp重推）：

| z＼disp | A_early | B | C | no_latch_here |
|---|---|---|---|---|
| A_early (191) | 29 | 0 | 0 | **162** |
| B (25) | 0 | 24 | 1 | 0 |
| C (44) | 0 | 0 | 44 | 0 |

**z 口径的 A_early 中 85%（162/191）在 disp 口径下不会在该 chunk 锁存**——与 z 版
FPR=18% 的误伤机制互证。Step 4 训练若用 tier 标签做分层/特征，必须用 disp 重推标签。
快照物理状态不受影响。
