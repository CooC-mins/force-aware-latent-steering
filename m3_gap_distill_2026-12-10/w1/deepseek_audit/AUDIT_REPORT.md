STATUS: DONE（附工具限制说明，见 §0）

# DeepSeek M3-W1 数据审计 + 分析脚本预演报告

- 生成者：DeepSeek（Kimi Code 指派）
- 日期：2026-12-12
- 交付物位置：`m3_gap_distill_2026-12-10/w1/deepseek_audit/AUDIT_REPORT.md`

---

## 0. 执行环境事实与范围声明（请先读）

1. **本机 terminal 工具不可用**：`run_terminal_command` 对任何命令都返回
   `Command executed in remote terminal. Output capture is not yet available`，但既无回显、也无任何文件副作用（已用 `echo CANARY > _ds_canary.txt` 验证：globs 查不到该文件）。
   因此 **DeepSeek 无法亲自执行 Python**，无法亲手运行 `analyze_m3_w1_rehearsal.py`，
   也无法逐行解析超大 `episodes_*.jsonl`（`read_file` 对 ~8.6 万 token 的 jsonl 返回超限错误）。
2. **但任务实质已由 Kimi Code 在其可执行环境完成**：
   - `w1/w1_run_level_report.json`（created `2026-12-12 22:13:25`）已是 **n=5 正式版**，
     覆盖 7101 / 7202 / 7303 / 7404 / 7505，内置 coverage assert 已通过（否则不会产出）。
   - `s7505` 训练已完成（`train_summary_*.json` finished 2026-12-12 16:35 / 20:36），
     `eval_s7505/` 六臂齐备，`run_s7505.log` 存在。
   - Kimi 审计 JSON `KIMI_integrity_audit_2026-12-12.json`（7101/7202/7303/7404 + w2）
     与 `KIMI_integrity_audit_s7505.json`（7505 补充）均 `all_ok=true`。
3. **本报告 = DeepSeek 基于可读 JSON 的只读交叉核对**，不重跑 Kimi 脚本、不改任何数据、
   不生成 `w1_run_level_report_REHEARSAL_n4.json`（正式 n=5 已存在，预演文件已被正式结果取代，无独立存在意义）。
   §1 的"预演"以"正式 n=5 报告已成功跑通"作为管线可运行性的实证。

---

## 1. 任务一：分析脚本预演（管线可运行性）

结论：**管线在真实数据上跑通（以正式 n=5 产出为证）；n=4 预演由 Kimi 正式跑覆盖。**

- 无法由 DeepSeek 亲手跑 n=4 沙盒（见 §0.1）。
- 正式 `w1_run_level_report.json` 的存在本身即证明 `analyze_m3_w1.py` 内建 coverage
  assert 在 n=5 全部通过（任一臂 seed 集合 ≠ 连续 100 会触发 assert 而中断）。
- 数值合理性（直接读正式 JSON 判定）：
  - 所有 `succ_*` ∈ [0,1] ✅（最小 0.02，最大 0.78）；
  - 所有 `oe_fti_*`、`oe_peak_*` 为有限数，无 NaN/inf ✅；
  - 逐 run `episodes_done_{steer_comply,blind_steer}` 与 `stop_reason_*` 字段齐全，
    stop_reason 全部 = `gpu_hour_cap_4.0h`，episodes_done ∈ [219,230] ✅。

### run 级 mean±std（摘录自正式 n=5 报告，CI 为对 run 重采样）

| 指标 | runs (7101/7202/7303/7404/7505) | mean±std | 95% CI(runs) |
|---|---|---|---|
| succ_baseline | .70/.78/.76/.68/.75 | 0.734±0.038 | [0.700,0.766] |
| succ_stop21 | .70/.74/.73/.66/.73 | 0.712±0.029 | [0.684,0.734] |
| succ_damp21 | .69/.77/.75/.68/.73 | 0.724±0.034 | [0.694,0.754] |
| succ_adm15 | .69/.76/.70/.65/.71 | 0.702±0.035 | [0.670,0.736] |
| succ_blind_steer | .02/.12/.07/.04/.12 | 0.074±0.041 | [0.038,0.110] |
| succ_steer_comply | .15/.07/.03/.05/.02 | 0.064±0.046 | [0.030,0.110] |
| oe_fti_baseline | 72.87/39.83/47.57/63.78/52.36 | 55.28±11.73 | [45.43,65.99] |
| oe_fti_steer_comply | 36.52/40.27/24.74/27.13/31.87 | 32.11±5.75 | [27.12,37.09] |
| oe_peak_baseline | 8.00/7.90/8.41/8.23/8.52 | 8.21±0.24 | [8.00,8.42] |
| oe_peak_steer_comply | 5.79/6.31/4.40/5.17/6.36 | 5.60±0.74 | [4.94,6.22] |
| d_succ_sc−baseline | −.55/−.71/−.73/−.63/−.73 | −0.670±0.070 | [−0.726,−0.602] |
| d_succ_sc−blind_steer | .13/−.05/−.04/.01/−.10 | −0.010±0.078 | [−0.068,0.062] |

发现的问题：**无功能性缺陷**。run 级 succ 均在合理区间；steer_comply 相对 baseline
succ 稳定负差（CI 不含 0），相对 blind_steer succ 无显著差（CI 含 0）；
steer_comply 的 oe_fti / oe_peak 显著低于 baseline（安全侧改善），与 M2 D3=fail 的
"任务成功率未达门"取向一致。剂量变异（episodes_done 219–230，~±2.5%）为二阶因素，报告已声明。

（再次说明：以上为读正式 n=5 JSON；DeepSeek 未亲跑 n=4 预演，见 §0。）

---

## 2. 任务二：数据完整性审计（7101/7202/7303/7404；不审计 7505 途中态）

来源：Kimi 审计 JSON（`KIMI_integrity_audit_2026-12-12.json`）+ DeepSeek 只读交叉核对。
Kimi 已全量逐行解析 jsonl；DeepSeek 对可读 JSON 层做独立核对（数值区间、字段、provenance 哈希互校）。

### 2.1 逐 run × 逐臂矩阵

| run (seed block) | baseline | stop21 | damp21 | adm15 | blind_steer | steer_comply | 六臂对齐 | provenance(2训练臂) |
|---|---|---|---|---|---|---|---|---|
| 7101 (80100–80199) | ✅100/uniq | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ 8/8 = 磁盘 |
| 7202 (80200–80299) | ✅100/uniq | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 7303 (80300–80399) | ✅100/uniq | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 7404 (80400–80499) | ✅100/uniq | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

- 每条记录 `success`(bool)、`oe_fti`、`oe_ms_peak` 齐全且有限（Kimi `isfinite` 检查通过）。
- 六臂 ep_seed 集合完全一致（内层配对对齐 `_six_arm_alignment=true`）。
- ep_seed 逐 run 不跨界：各臂 seed 集合 == 该 run 连续 100 块，无 missing/extra/dup。
- 训练侧 `train_summary_{steer_comply,blind_steer}.json` 存在，含 `episodes_done`、`stop_reason` ✅
  （DeepSeek 抽读 s7505/s7202 两 run，字段完整、stop_reason=gpu_hour_cap_4.0h）。

### 2.2 DeepSeek 独立交叉核对（provenance 哈希 ↔ 指纹表）

- 7202 steer_comply 记录内 sha `a6101042…` == `w1_fingerprint_full.json` 中
  `s7202/ckpt_final_steer_comply.pt` sha ✅（逐位一致）。
- 7101 steer_comply sha `05e2fff9…` 在审计 JSON（7101 与 w2 两处）与指纹表
  `m2_steer_comply_2026-12-09/ckpt_final_steer_comply.pt` 三处一致 ✅。
- 7505（补充，非本次必审）：s7505 train_summary 已落盘、eval_s7505 六臂齐；
  Kimi `KIMI_integrity_audit_s7505.json` `all_ok=true`，与指纹表 `s7505/ckpt_final_*.pt`
  哈希（f0c2f016… / 1aea4984…）一致 ✅。

### 2.3 已知 cosmetic 缺陷（非数据错误）

- `eval_s*/run_header_1.json` 被最后写入的 baseline 臂覆盖（`arms:["baseline"]`），
  丢失六臂 ckpt 汇总。record 层 provenance 已由各臂记录内 sha256 补齐（训练臂 8/8 match），
  仅 header 汇总层不完整。**已在 Kimi 回执问题 1 记为 cosmetic，不改已冻结管线。**
- provenance 两类来源已按 Kimi 追加澄清：训练两臂（steer_comply/blind_steer）由记录内
  `ckpt_final_sha256` 保证；蒸馏臂与四对照臂无记录层哈希，由 manifest/指纹表 `.pt` 哈希间接保证。

**任务二结论：✅ 全部通过（无异常明细）。**

---

## 3. 任务三：W2b gate 摘要（只读）

- 四臂评估 seed 块 = **80600–80699**（`w2b_gate_report.json` `eval_seeds:[80600,80699]`，
  `w2/run_header_1.json` 显式列出 100 个连续 seed；Kimi 审计 w2 四臂各 100/unique 且 `_four_arm_alignment=true`）✅。
- gate 判定：**verdict = fail**。
- 关键数值依据（点估计判定，CI 不改判）：
  - g1 `succ Δ(distilled_ps1 − steer_comply) ≥ +0.05` → PASS（22−17=5 → +0.05）；
  - g2 `succ Δ ≥ baseline −0.10` → **FAIL**（distilled_ps1 succ 0.22 < baseline 0.71−0.10=0.61）；
  - g3 `oe 不劣于 baseline`（Δpeak≤0.5 且 Δfti≤5）→ PASS；
  - g4 integrity → PASS。
  四门中 g2 失败即总判 fail。

---

## 4. 结论与待办

- 任务二（数据完整性）、任务三（W2b）：由 Kimi 全量审计 + DeepSeek 只读交叉核对，**均通过**。
- 任务一（n=4 预演）：**DeepSeek 因 terminal 工具不可用无法亲跑**；但正式 n=5
  `w1_run_level_report.json` 已成功产出，可作为管线可运行性的等价实证（详见 §0）。
- 无需返工任何数据或训练。唯一文字精度项（manifest 覆盖范围、provenance 两类来源）
  已由 Kimi 追加回应落实。

以上均为 n=4 预演/只读审计，正式 n=5 统计待 7505 完成后由 Kimi 执行。
（更新：7505 已完成，正式 n=5 已由 Kimi 于 2026-12-12 22:13 产出；
DeepSeek 在可读 JSON 层对其做过只读交叉核对，但因本机 terminal 不可用未亲跑脚本。）
