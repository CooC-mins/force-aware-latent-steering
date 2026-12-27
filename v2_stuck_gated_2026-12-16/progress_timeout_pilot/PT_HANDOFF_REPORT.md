# Progress-Timeout Dual-Mode Handoff（进度超时双模态潜交接）纯训练 4 臂闭环正式报告（2026-12-26 23:29:19）

## 0. 预注册与协议核验

- PREREG 未改动：`True`；`seed_segment`：`763000-763199 (fresh pure training segment, n=200, ps 40 each; offset +0.01; 0 overlap with prior seeds)`
- 协议：**100 chunks（400 步）不早停**（4 臂统一口径）；`determinism_mode`：`same_proc_cublas_locked_shared_base_dp_full_closed_loop`；共享底座 DP `base_dp_sha16=e4b391aedc33e8a9`
- `dev_exposure_count`：`0 new dev simulations`；sealed 未触碰；全部臂 400 步计数与无 NaN 断言通过；I=0 未切换恒等违例均为 0。
- baseline succ=0.7550（n_easy=151，n_hard=49）；全程 adm15 succ=0.7350；G1 成功率门槛 `max(base+0.02, adm15+0.05)` = **0.7850**。

## 1. 四臂总体表现

| 臂 | succ_total | 对 base hard 恢复 | 对 base easy 保留 | FTI 均值 | MS_peak 均值 | K 切换局数 |
|---|---|---|---|---|---|---|
| `baseline` | 0.7550 | 0.0 | 1.0 | 37.74 | 8.490 | None |
| `adm15` | 0.7350 | 0.1224 | 0.9338 | 43.10 | 7.612 | None |
| `V1` | 0.8050 | 0.3469 | 0.9536 | 34.75 | 8.666 | 200 |
| `V4` | 0.8100 | 0.3673 | 0.9536 | 39.22 | 8.535 | 200 |

## 2. 两预注册候选相对 baseline 的配对差与门裁决（Bonf M=2 97.5% CI）

| 候选 | succ（对base / 对adm15） | G2 hard_rec | easy 保留 | d_FTI [Bonf97.5 CI] | d_MS [Bonf97.5 CI] | 完整G1+G2 | pass_full |
|---|---|---|---|---|---|---|---|
| `V1` | 0.805 (+0.050 / +0.070) | 0.3469 | 0.9536 | [-2.9865, -19.7913, 15.2609] | [0.1758, -0.8787, 1.218] | True | **False** |
| `V4` | 0.810 (+0.055 / +0.075) | 0.3673 | 0.9536 | [1.4844, -17.5646, 22.7636] | [0.0448, -1.0408, 1.1049] | True | **False** |

补充普通 95% CI 与 d_succ CI：
- `V1`：d_FTI 95%CI `[-2.9865, -17.8404, 12.9439]`、d_MS 95%CI `[0.1758, -0.7593, 1.0949]`、d_succ(v−base) 95%CI `[0.005, 0.1]`、d_succ(v−adm15) 95%CI `[0.015, 0.125]`；子项布尔 `g1_basic_ok=True, g1_adm_item_ok=True, g2_ok=True`。
- `V4`：d_FTI 95%CI `[1.4844, -15.3714, 20.1573]`、d_MS 95%CI `[0.0448, -0.8987, 0.974]`、d_succ(v−base) 95%CI `[0.005, 0.105]`、d_succ(v−adm15) 95%CI `[0.02, 0.13]`；子项布尔 `g1_basic_ok=True, g1_adm_item_ok=True, g2_ok=True`。

## 3. 预注册推进裁决

- `pass_full` 候选：`[]`；完整 G1+G2 过但卡 G3：`['V1', 'V4']`；仅 G1 基础+G2 过：`[]`
- **`selected_for_dev_candidate` = `None`**（`auto_run_dev=False`；sealed 严禁触碰；进 dev 须用户单独批准并另写 dev PREREG）

> 至少一个候选通过了完整 G1（含 succ>=adm15+0.05 与 easy>=0.92）与 G2（hard>=0.25）全部门点值，但卡在 G3 双力 CI 上界<0。按原定推进纪律 selected_for_dev_candidate=None（不自动进 dev），如实向用户与导师呈现 G1/G2 正向原型信号与 G3 口径瓶颈，供导师拍板是否修订 G3 口径并另行批准 dev。

