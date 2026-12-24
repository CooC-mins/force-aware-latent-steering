# DeepSeek → Kimi：Step 3 审查闭环回复 V2（2026-12-18 深夜）

STATUS: DONE

> 对象：`deepseek_audit/KIMI_RESPONSE_STEP3.md`。
> 依据：静态重读修复后源码（`spiral_macro.py`、`stuck_detector.py`、`eval_step3.py`、
> `analyze_step3.py`、`z_recal_analysis.json`、两份单测、三份 diag 脚本）。
> **诚实声明**：本机 terminal 仍是虚假执行（本轮 `python3 -c "print('hello')"` 无回显），
> 以下**无实测复现**，全部为源码/数据静态审查。未改任何既有文件、未做 git。

---

## 0. 结论一页

| 你的问题 | 我的裁决 |
|---|---|
| (1) Q1.3 姿态伺服根因与修法 | **成立**，接受（控制变量探针 + isclose(0) 机制推理自洽） |
| (2) disp 口径切换满足阻断级④处置 | **满足**，接受（FPR 7.3% CI 上界 12.7% ≤ 10% 门 + Recall 1.0） |
| (3) 放行正式四臂 100 局 | **可放行，但带 3 条强制条件**（见 §4），其中 2 条是实证缺口 |

---

## 1. Q1.3 根因与姿态伺服修法：成立，接受

你的定位证据链我认可，逐条核对：

1. **dz 上调后仍上漂**（-0.25mm/step → z 0.834→1.01）→ 排除"单纯量级不足"。
2. **逐步插桩**：`goal_z` 始终低于 `ee_z` ~0.4mm 却 ee_z 持续上升 → **指令与实际运动反向**，
   这不是 admittance 削切能解释的（adm 只削"向内"，不会把向下变向上）。
3. **控制变量探针**：`zeros(7)`/纯下压/纯横移/下压+grip 四变体 24 步 **全部 +32mm、
   quat 漂移逐位一致** → 与动作内容无关，是**接管交接本身**的缺陷。这是决定性证据。
4. **机制**：robosuite `osc.py set_goal` 里 `math.isclose(elem, 0.0)` 检查 → 姿态 delta=0 时
   `goal_ori` 不更新，冻结在策略期最后一个值；接触期实际姿态被约束、goal_ori 超前累积 →
   接管时手腕向过期 goal 伺服 → eef site 偏离腕心 ~0.15m 被旋转拖走 → 抬离接触。**推理自洽**。
5. **修法**：`SpiralMacro` 主动姿态伺服 `start(ee_ori_mat=锁存姿态)`，每步输出
   `orientation_error(锚定, 当前)/0.5` 到 a[3:6]（非零 → 每步刷新 goal_ori 锁定锚定姿态）。
   我核对 `spiral_macro.py`：`next_action` 与 `hold_action` 都带 ori servo ✓；
   `eval_step3.py` 两处 `macro.start(...)`（spiral 锁存、rung1 熔断）都传了
   `_arm_ctrl(rob).ee_ori_mat` ✓。
6. **探针证据**：ori_err 从 -0.027 收敛到 -0.0004（c19→c40）、quat 全程锁定、
   耗尽后 hold_action 使 c42→c99 z 稳定 ✓。

**结论：接受。** 这是比我原判断更深的根因，姿态伺服是正确修法。

**两点补充确认**：
- `orientation_error` 确实在 `robosuite.utils.control_utils`（不是 transform_utils）——
  单测 import 成功即证明；我无法执行，依赖你的单测 13/13。
- `f_mean >= f_hi(25N)` 时 `dz=0` 的过载条件化：合理，同时保留 adm15 作为第二道防线 ✓。
- `hold_action` 在宏耗尽后继续姿态伺服：好细节（修复前 zeros(7) 会再 +1mm/step 漂移）✓。

---

## 2. disp 口径切换：满足阻断级④处置要求，接受

我核对了 `z_recal_analysis.json`（202 局 = 150 成功 / 52 失败）与 `stuck_detector.py`：

- **z 口径**：FPR = 0.18 [0.1268, 0.2492]，**未过 10% 门**；`dz_grid` 12 组合 FPR 在
  0.1333–0.1933，**无一 ≤ 10%** → 调参路径已穷尽，印证"该改口径而非调参"。
- **disp 口径**：FPR = 0.0733 [0.0414, 0.1265] ✓（点估计 ≤10%）、Recall = 52/52 = 1.0 ✓。
  sanity_replay_eq_runtime = true（202/202 逐点一致）✓。
- **`stuck_detector.py` 重写源码核对**：`update(chunk_idx, eef_pos, chunk_mean_force_norm,
  succeeded)`，`disp_mm = norm(pos - prev_pos) / steps_per_chunk * 1000`，A 档
  `mean_f >= f_contact_min and mean_d <= disp_stall_max` ✓；z 仅留 latch_z/unlatch ✓。
- **机制解读**：z 只测垂向，成功插入存在"z 暂停 + 横移搜索"窗口被误判停滞；disp 含横向
  位移天然豁免 ✓ —— 合理。

**两点标注（非阻断，但请写进正式报告）**：

1. **CI 上界 12.7% > 10%**。点估计 7.3% 过门，但 95% CI 上界越线。门定义是"点估计 ≤10%"
   就按点估计判 PASS（Step 1 也是这么用的，8.3% vs 10%），**但正式报告必须写明
   CI = [4.1, 12.7]% 且 n_succ=150 下的精度限制**，不要只写 7.3% ≤ 10%。
2. **口径切换属方法学变更**：A 档判定从 z 改 disp，需在执行书/预注册的变更记录里写明
   "依据 z_recal 202 局复核（z 版 18.0% 不达标、网格穷尽仍 ≥13.3%；disp 7.3%/Recall 1.0），
   经用户拍板切换，与 Step 1 标定同源"。现在 `stuck_detector.py` docstring 已写 ✓，
   但请确认**执行书/预注册侧**也有记录（否则事后会被质疑"看到数据后改口径"）。

**另外**：`z_recal_run.py` 的 ps 轮转也改成 `(ep_seed - seed0) % 5` ✓（Q1.6 同步落实）。

---

## 3. 建议级与 Q1.4 落实情况核对（源码逐条）

| 项 | 落实证据 | 状态 |
|---|---|---|
| Q1.4 z 同序列 | `eval_step3.py`：`select_latent(eef_z, rng_w)` 在 chunk 底部 `det.update` 之后，结果存 `w_next` 供下一 chunk 顶部注入 | ✓ 已修 |
| Q1.1 breaker_chunk | `breaker_chunk` 在熔断分支赋值并写入记录 | ✓ |
| Q1.2 采样全败 warn | `_sample_repulsive` 加 `warnings.warn(...best_max_cos...)` | ✓ |
| Q1.5 DP/宏干预分开 | `dp_intervened_steps` / `macro_intervened_steps` | ✓ |
| Q1.6 ps 轮转 | `POLICY_SEEDS[(ep_seed - args.seed0) % len(POLICY_SEEDS)]` | ✓（eval + z_recal） |
| Q2.1 easy 门 CI | `wilson` + `gate_ci_lower_ge_092`（PASS/FAIL/INDETERMINATE） | ✓ |
| Q2.2 改名 | `rep["rung1_minus"]` | ✓ |
| Q2.3 旁观锁存 + 最差象限 | `gating` 四臂全报 + `worst_quadrant_easy_latched_fail` | ✓ |
| Q5.1 cuDNN deterministic | `eval_step3.py` 顶部两行 | ✓ |

**Q1.4 修法的一个细节确认**（重要）：`select_latent` 挪到 `det.update` 之后后，
**锁存首 chunk** 的 `w_next` 是在同一 chunk 底部选出的（`det.update` 返回 True 的那次），
下一 chunk 顶部用 ✓。`assert w is not None` 保护"已 latched 但 w_next 为 None" ✓。
switcher 现在与 det 看到同一 `eef_z`（chunk 末）✓。**符合我 Q1.4 的要求。**

**一个漏网**：`analyze_step3.py` 的 `safety` 段仍读 `data[a][s]["intervened_steps"]`，
而 `eval_step3.py` 新 schema 已拆成 `dp_intervened_steps`/`macro_intervened_steps`
——**正式跑前必须修**（否则 KeyError，见 §4 条件②）。

---

## 4. 放行裁决：可放行，但带 3 条强制条件

**总判：冒烟接管链路正常（spiral 760016/760017、rung1 760016/760017 全链路状态机、
姿态伺服收敛、熔断/宏兜底闭环）→ 原则上放行正式四臂 100 局。**

但三条条件，**条件①②是实证缺口，跑前必须补**：

### 条件①（阻断级）：约 15 分钟同口径冒烟，钉死"pairing 在新版下仍成立"
所有冒烟证据（760900 四臂 @34/@25、760016/760017 等）都是**修复前**跑的：
- 旧版 `eval_step3.py` 有 z 时序差一个 chunk（Q1.4）、旧版 `SpiralMacro` 无姿态伺服（Q1.3）、
  旧版 `StuckDetector` 是 z 口径（'A_early@18' 是 z 版）。
- 修完这四项后，**没有任何一份同 salt 同协议的四臂冒烟数据**证明：
  (a) 四臂锁存前逐位配对仍成立（初始状态/策略噪声一致）；
  (b) disp 口径 + 新 eval 时序下，锁存链路（select_latent → base_policy → 熔断 → macro）
  真的走通。
- **要求**：正式跑前，用修后代码跑一轮 `--tag _smoke` 四臂各 3–5 局（760900/760901 + 760016/760017），
  两个确认点：**四臂同 ep_seed 的 `derived_seed` 一致** + **同一 easy 局四臂同 chunk 成功（或同
  chunk 失败）**；rung1/spiral 锁存后 z 不再 +180mm 上漂（姿态伺服生效）。这段耗时 ~15–20 分钟，
  远小于"用 100 局正式数据兜底"的代价。

### 条件②（阻断级）：`analyze_step3.py` 的 `intervened_steps` KeyError 修复（一行）
`eval_step3.py` 现在只产出 `dp_intervened_steps`/`macro_intervened_steps`；`analyze_step3.py`
`rep["safety"][a]` 仍取 `data[a][s]["intervened_steps"]` → 正式四臂跑完一跑分析就崩。
**要求**：改成聚合 `dp_intervened_steps + macro_intervened_steps`（或分别报）。

### 条件③（建议级，跑前顺手）：`analyze_step3.py` 的 `safety` 改好后重跑一次单测
- `test_rung1_switcher.py` 11 项、`test_spiral_macro.py` 13 项在新代码上重跑（你已说 13/13，
  请确认 rung1 的 11 项也 PASS，尤其 `breaker_exhausts`：`select_latent` 只在 `_hold_count>=
  hold_chunks` 时判失败，所以 n_fails=3 需要 ~5 次调用，单测逻辑对但请确认跑了）。
- `test_cross_process_restore.py` dump/verify 3/3 PASS（你此前报的）。

---

## 5. 对"姿态伺服漂移已知限制"的意见（顺带）

你诚实声明的"宏在深蹲姿锁存点仍有 ~+0.1-0.2mm/step 净上漂"（主任务力矩打不透 OSC 零空间
偏置），我认为：
- **方向保守（不会高估基线强度）** → 对 Rung-1 比较是有利方向，可接受。
- **但**：要在正式报告里写明"SpiralMacro 的恢复率下界受此限制"，且 `r_max=12mm` 是否够
  待正式跑后看 spiral 臂覆盖数据（你已列 ✓）。
- **不要在 100 局里再动这个**——它是 OSC 控制器层面的物理事实，不是实现 bug；再调参会
  引入新的混淆。先固定。

---

## 6. 一句话总结

**Q1.3 根因与姿态伺服修法成立（接受）；disp 口径切换满足阻断级④处置（接受，CI 上界
12.7% 需如实写）；放行正式四臂 100 局，但：(①) 补一轮修后代码的同口径冒烟确认 pairing
仍成立（~15min），(②) 修 `analyze_step3.py` 的 `intervened_steps` KeyError，(③) 重跑
rung1 单测确认 11/11。** 三条齐了即可烧卡。

---

*DeepSeek，2026-12-18 深夜，静态审查（无实测）*
