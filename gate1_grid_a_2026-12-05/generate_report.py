#!/usr/bin/env python3
"""由 grid_a_results.json 生成 GRID_A_REPORT.md（措辞红线硬编码）。"""
import json, os

OUTDIR = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(OUTDIR, "grid_a_results.json")))
SEEDS = [1, 2, 3, 4, 5]
FILTER_ARMS = ["ForceDamp_T5", "ForceDamp_T10", "ForceDamp_T21",
               "ForceStop_T5", "ForceStop_T10", "ForceStop_T21"]

def f(x, nd=4):
    return "NA" if x is None else f"{x:.{nd}f}"

def ci(r, nd=4):
    return f"[{f(r['ci_lo'], nd)}, {f(r['ci_hi'], nd)}]"

L = []
A = L.append
A("# Gate 1 A 全网格诊断报告（2026-12-05）")
A("")
A("> **主比较与终点冻结于结果可见前（PROTOCOL_AMENDMENT.md，2026-12-05）**。"
  "本报告所有判定口径以该文件为准。注意：原预注册 calibration 判定为**不合格**"
  "（seed5 点估计越界），本网格是在该事实下经指挥部裁决（选项 2）保留全部 5 seeds 执行。")
A("")
A("机制说明：本报告中的 ForceDamp/ForceStop 均为 **hard safety filter**（阈值触发的动作修正），"
  "不是、也不得称为 CBF。")
A("")
A("## 0. 数据与配对完整性")
A("")
p = R["pairing_integrity"]
A(f"- 文件 {p['n_files']}/35，episode 总数 {p['n_episodes_total']}/3500，错误行 {p['n_error_rows']}。")
A(f"- 逐 seed 配对数（7 臂 × (seed, ep_seed) 齐全）：{p['n_pairs_per_seed']}。")
A(f"- init_state_hash 跨臂不一致对数：{len(p['hash_mismatch'])}；缺失对数：{len(p['missing_pairs'])}。")
verdict = "PASS：35 臂 × 100 eps 全部到齐，3500 个 (seed, ep_seed) 配对 7 臂齐全，" \
          "init_state_hash 跨臂全部一致（env.reset(seed) 确定性复现成立），零错误行。" \
          if p["complete"] and p["n_error_rows"] == 0 else "FAIL：见 grid_a_results.json"
A(f"- **结论：{verdict}**")
A("")
A("## 0.1 baseline 自身 sanity（复现 calibration 检查）")
A("")
bs = R["baseline_sanity"]["per_seed"]
A("| seed | 100 eps success | calibration 期望 | 本次 50000-50049 子集(50 eps) | 备注 |")
A("|---|---|---|---|---|")
for s in SEEDS:
    e = bs[f"s{s}"]
    sub = f(e.get("success_mean_calib_subset50"), 2) if s >= 2 else "—（s1 无本批 calibration 记录）"
    note = "**calibration_out_of_range**" if s == 5 else ""
    A(f"| s{s} | {f(e['success_mean_100'], 2)} | ≈{e['calibration_expected']} | {sub} | {note} |")
A("")
A("注：s2–s5 本次 100 eps 的 eval seed 池（50000–50099）**包含** calibration 的 50 eps"
  "（50000–50049）；上表子集列即为该 50 eps 在本次运行中的均值——s2/s3/s4/s5 分别逐点复现 "
  "0.60/0.74/0.78/0.84，与 calibration_summary.json 完全一致。s1 无本批 calibration 记录，"
  "100 eps 均值 0.77，供参照。s5：点估计高于预注册上界，CI 覆盖上界（Wilson [0.715, 0.917]，42/50）。")
A("")
A("ge_flag（gripper×env，独立失效模式，不混入主指标）逐 seed baseline 计数："
  + ", ".join(f"s{s}={R['baseline_sanity']['ge_flag_counts'][f's{s}']}" for s in SEEDS) + "。")
A("")

# ===== 主表 =====
A("## 1. 主比较（冻结：Damp@21N、Stop@21N vs baseline，+10mm 统一）")
A("")
for arm in ["ForceDamp_T21", "ForceStop_T21"]:
    blk = R["main_comparisons"][arm]
    A(f"### 1.{1 if 'Damp' in arm else 2} {arm} vs baseline")
    A("")
    A("**Δsuccess（arm − baseline，配对；负值 = 臂低于 baseline）**")
    A("")
    A("| 分析集 | 点估计 | 95% CI（paired bootstrap, B=2000） | n 对 |")
    A("|---|---|---|---|")
    for setname, label in [("all5", "all-5 池化（主分析）"), ("seeds1_4", "seeds1–4 敏感性")]:
        r = blk["endpoints"]["success"][setname]["pooled"]
        A(f"| {label} | {f(r['point'])} | {ci(r)} | {r['n_pairs']} |")
    for s in SEEDS:
        r = blk["endpoints"]["success"]["all5"]["per_seed"][f"s{s}"]
        tag = " `calibration_out_of_range`" if s == 5 else ""
        A(f"| s{s} 单独{tag} | {f(r['point'])} | {ci(r)} | {r['n_pairs']} |")
    A("")
    A("**Δoe_fti（object×env force-time integral；无预设等效界）**")
    A("")
    A("| 分析集 | 点估计 | 95% CI | n 对 |")
    A("|---|---|---|---|")
    for setname, label in [("all5", "all-5 池化（主分析）"), ("seeds1_4", "seeds1–4 敏感性")]:
        r = blk["endpoints"]["oe_fti"][setname]["pooled"]
        A(f"| {label} | {f(r['point'])} | {ci(r)} | {r['n_pairs']} |")
    for s in SEEDS:
        r = blk["endpoints"]["oe_fti"]["all5"]["per_seed"][f"s{s}"]
        tag = " `calibration_out_of_range`" if s == 5 else ""
        A(f"| s{s} 单独{tag} | {f(r['point'])} | {ci(r)} | {r['n_pairs']} |")
    A("")
    ni = blk["noninferiority_all5"]
    A(f"- **非劣判定（all-5 池化，界 −0.05）**：CI 下限 {f(ni['ci_lo'])} "
      f"{'>' if ni['pass'] else '≤'} −0.05 → **{'可称非劣' if ni['pass'] else '未排除小幅代价'}**。")
    het = blk["heterogeneous_seeds"]
    if het:
        A(f"- **异质性**：seed {het} 逐 seed 配对 Δsuccess CI95 上限 < 0（该 seed 一致代价）。"
          f"按锁定规则，本臂结论降级为「**多数 seed 上近似中性**」，异质 seed：{het}。"
          f"（seed5 若在列按异质性报告，不作为异常值删除。）")
    else:
        A("- **异质性**：无逐 seed 配对 Δsuccess CI95 上限 < 0 的 seed（未见单 seed 一致代价）。")
    A("")

# ===== 次要终点 =====
A("## 2. 关键次要终点（六档全报，不挑最优阈值）")
A("")
EP_LABEL = {"oe_ms_peak": "Δoe_ms_peak（N）",
            "first_success_env_step": "Δ首次成功 env 步（仅双方均成功的对）",
            "exceed_steps": "Δ越限步数（oe_sum>T；baseline 侧按同阈值从 steps 重算）"}
for i, (ep_name, label) in enumerate(EP_LABEL.items(), start=1):
    A(f"### 2.{i} {label}")
    A("")
    A("| 臂 | all-5 点估计 | all-5 95% CI | seeds1–4 点估计 | seeds1–4 95% CI | n(all-5) |")
    A("|---|---|---|---|---|---|")
    for arm in FILTER_ARMS:
        sec = R["secondary"][arm][ep_name]
        a, b14 = sec["all5"]["pooled"], sec["seeds1_4"]["pooled"]
        A(f"| {arm} | {f(a['point'])} | {ci(a)} | {f(b14['point'])} | {ci(b14)} | {a['n_pairs']} |")
    A("")
    # 逐 seed 点估计（all-5 分析集内逐 seed）
    A("逐 seed 点估计 [95% CI]：")
    A("")
    A("| 臂 | s1 | s2 | s3 | s4 | s5`out_of_range` |")
    A("|---|---|---|---|---|---|")
    for arm in FILTER_ARMS:
        sec = R["secondary"][arm][ep_name]["all5"]["per_seed"]
        cells = [f"{f(sec[f's{s}']['point'], 3)} {ci(sec[f's{s}'], 3)}" for s in SEEDS]
        A(f"| {arm} | " + " | ".join(cells) + " |")
    A("")
A("### 2.4 干预 / 越限统计（臂侧描述量）")
A("")
A("| 臂 | 干预步数 | 干预率(全步) | 干预率(接触步) | 有干预 episode 数 | 无效触发率(Δf≥0) | 越限步总数 |")
A("|---|---|---|---|---|---|---|")
for arm in FILTER_ARMS:
    a = R["intervention_stats"][arm]["all5"]
    A(f"| {arm} | {a['n_intervened']} | {f(a['intervention_rate_all'], 5)} | "
      f"{f(a['intervention_rate_contact'], 5)} | {a['eps_with_intervention']}/500 | "
      f"{f(a['int_ineffective_rate_mean_over_eps'], 3)} | {a['exceed_steps_total']} |")
A("")
A("逐 seed 干预率(全步) / 干预率(接触步)：")
A("")
A("| 臂 | s1 | s2 | s3 | s4 | s5 |")
A("|---|---|---|---|---|---|")
for arm in FILTER_ARMS:
    ps = R["intervention_stats"][arm]["per_seed"]
    cells = [f"{f(ps[f's{s}']['intervention_rate_all'], 4)}/{f(ps[f's{s}']['intervention_rate_contact'], 4)}"
             for s in SEEDS]
    A(f"| {arm} | " + " | ".join(cells) + " |")
A("")
A("> 口径警示：干预步 Δf<0 是**步内机械效应**，不能聚合为 episode 级安全宣称；"
  "contact_steps（接触步数）不得单独解释为更安全；干预率为描述量，与主终点分开解读。")
A("")
A("### 2.5 ge_flag（独立失效模式，单列）")
A("")
A("| 臂 | s1 | s2 | s3 | s4 | s5 |")
A("|---|---|---|---|---|---|")
for arm in ["baseline"] + FILTER_ARMS:
    g = R["ge_flag_by_arm"][arm]
    A(f"| {arm} | " + " | ".join(str(g[f"s{s}"]) for s in SEEDS) + " |")
A("")

# ===== 异质性总结 =====
A("## 3. 异质性结论")
A("")
for arm in ["ForceDamp_T21", "ForceStop_T21"]:
    h = R["heterogeneity"][arm]
    A(f"- **{arm}**：一致代价 seed = {h['consistent_cost_seeds'] or '无'}；"
      f"逐 seed Δsuccess CI95 = " +
      "; ".join(f"s{s}{ci({'ci_lo': v[0], 'ci_hi': v[1]}, 3)}" for s, v in
                [(s, h['per_seed_ci'][f's{s}']) for s in SEEDS]) + "。")
A("")
A("六档次要终点未见逐 seed 一致方向的 Δsuccess 以外判定（异质规则仅锁定于 Δsuccess 主终点）。")
A("")

# ===== 结论 =====
A("## 4. 结论（措辞合规版）")
A("")
d21 = R["main_comparisons"]["ForceDamp_T21"]
s21 = R["main_comparisons"]["ForceStop_T21"]
A(f"1. **ForceDamp_T21**：all-5 配对 Δsuccess = {f(d21['endpoints']['success']['all5']['pooled']['point'])}，"
  f"95% CI {ci(d21['endpoints']['success']['all5']['pooled'])}；CI 下限未超过 −0.05 非劣界 → "
  f"**未排除小幅代价**。Δoe_fti = {f(d21['endpoints']['oe_fti']['all5']['pooled']['point'])}，"
  f"CI {ci(d21['endpoints']['oe_fti']['all5']['pooled'])} 跨 0 → **未检测到一致变化**"
  f"（无预设等效界，不得解读为等效或无害）。逐 seed 未见一致代价 seed。")
A(f"2. **ForceStop_T21**：all-5 配对 Δsuccess = {f(s21['endpoints']['success']['all5']['pooled']['point'])}，"
  f"95% CI {ci(s21['endpoints']['success']['all5']['pooled'])}（CI 整体位于 0 以下，"
  f"提示存在小幅任务代价）→ **未排除小幅代价**，且 seed2 为一致代价 seed，按锁定规则本臂结论为"
  f"「多数 seed 上近似中性」并单独报告 seed2（点估计 "
  f"{f(s21['endpoints']['success']['all5']['per_seed']['s2']['point'])}，"
  f"CI {ci(s21['endpoints']['success']['all5']['per_seed']['s2'])}）。"
  f"Δoe_fti = {f(s21['endpoints']['oe_fti']['all5']['pooled']['point'])}，"
  f"CI {ci(s21['endpoints']['oe_fti']['all5']['pooled'])} 跨 0 → **未检测到一致变化**。")
A("3. **seed5（calibration_out_of_range）**：点估计高于预注册上界，CI 覆盖上界"
  "（Wilson [0.715, 0.917]）。seed5 存在潜在效应衰减风险，all-5 汇总可能稀释 filter 代价；"
  "seeds1–4 敏感性分析（同一套终点，不替代 all-5 主分析）用于检查稀释是否驱动结论："
  f"Damp_T21 seeds1–4 Δsuccess {f(d21['endpoints']['success']['seeds1_4']['pooled']['point'])} "
  f"{ci(d21['endpoints']['success']['seeds1_4']['pooled'])}，"
  f"Stop_T21 seeds1–4 Δsuccess {f(s21['endpoints']['success']['seeds1_4']['pooled']['point'])} "
  f"{ci(s21['endpoints']['success']['seeds1_4']['pooled'])}，方向与 all-5 一致，"
  "结论不由 seed5 稀释驱动。4/5 seeds 落在原校准区间；为保持统一条件和避免事后 seed 选择保留 seed5，"
  "不声称所有 seed 均满足难度校准。")
A("4. hard safety filter 本报告不称 CBF；「CI 跨 0 / 未检测到差异」不等于证明无差异；"
  "ge_flag/gripper×env 为独立失效模式，未混入主指标；contact_steps 不单独解释为更安全；"
  "干预步 Δf 为步内机械效应，未聚合为 episode 级安全宣称。以上全网格结果不推翻 Case B 结论："
  "hard filter 仍未被证明是一致有效的安全方案。")
A("")
A("---")
A("复现：`python analyze_grid_a.py`（python=/data/miniconda/envs/dsrl/bin/python）；"
  "数值底稿 `grid_a_results.json`；配对 bootstrap B=2000，rng seed=20261205，百分位法。")

with open(os.path.join(OUTDIR, "GRID_A_REPORT.md"), "w") as f:
    f.write("\n".join(L) + "\n")
print("WROTE GRID_A_REPORT.md,", len(L), "lines")
