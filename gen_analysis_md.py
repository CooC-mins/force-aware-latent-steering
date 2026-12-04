#!/usr/bin/env python3
"""生成 contactgroup_analysis_2026-12-02.md（读 contactgroup_stats.json + census + contactgroups CSV）"""
import json, csv
import numpy as np

s = json.load(open('contactgroup_stats.json'))
stats = s['stats']
quant = s['baseline_oe_quantiles']
census = list(csv.DictReader(open('contact_pair_census_2026-12-02.csv')))
mrows = list(csv.DictReader(open('formal_episode_metrics_contactgroups_2026-12-02.csv')))

def fmt_ci(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"

# 阈值敏感性表：两方法 episode 越限率 @ 分位数阈值 + 固定候选
thr_names = [("q50", quant['50']), ("q75", quant['75']), ("q90", quant['90']),
             ("q95", quant['95']), ("q99", quant['99'])] + [(f"f{t}", float(t)) for t in [10, 20, 30, 40, 50]]
thr_tab = []
for name, thr in thr_names:
    row = {"name": name, "thr": thr}
    for m in ['baseline', 'fixed_force_penalty']:
        sel = [r for r in mrows if r['method'] == m]
        row[m] = float(np.mean([float(r[f'epflag_oe_{name}']) for r in sel]))
        row[m + '_step'] = float(np.mean([float(r[f'steprate_oe_{name}']) for r in sel]))
    thr_tab.append(row)

L = []
L.append("# contactgroup_analysis_2026-12-02.md — 接触组再分析与安全指标冻结\n")
L.append("日期：2026-12-03 ｜ 数据：`formal_reeval_96w_2026-12-02/` 2000 条 episode 逐接触原始数据（离线后处理，无重跑、无训练）")
L.append("\n分组规则与 geom 依据：`contact_geom_names.txt`；census：`contact_pair_census_2026-12-02.csv`（57 个非零接触对）；episode 指标：`formal_episode_metrics_contactgroups_2026-12-02.csv`。\n")
L.append("\n## 1. contact pair census 主要发现\n")
L.append("- **57 个非零接触对**。主导对是夹爪 pad/finger × SquareNut_g4（约 4 对合计 ~96 万非零底层步，占绝大部分接触记录）——夹持接触的力中位数 ~1.4~2.6N，p95 ~7~12N。")
L.append("- **object-environment 组全部由 peg（无名 geom）× SquareNut 构成**：`SquareNut × table/floor/mount` 在 2000 条 episode 中**零非零接触**（诊断子组为空），故 object-environment ≡ obj×peg（插入接触），主指标不存在 table 接触混淆问题。")
L.append("- **最大力不在螺母上，而在 gripper × 环境**：gripper0_hand × peg max=**1406.7N**、gripper × table max=1156.0N、gripper × robot 连杆 max=909.1N。这些是夹爪撞击装配结构/桌面的碰撞，属「other」组诊断项，但与安全相关，应在论文中作为独立失效模式报告。")
L.append("- 夹爪双 pad 自碰（finger1_pad × finger2_pad，96 episodes，max 56N）属「other」。")
L.append("\n## 2. gripper-object 与 object-environment 量级差异\n")
go_all = [float(r['gripper_obj_peak']) for r in mrows]
oe_all = [float(r['object_env_sum_norms_peak']) for r in mrows]
oep_steps = [int(r['object_env_contact_steps']) for r in mrows]
L.append(f"- gripper-object episode peak：中位 {np.median(go_all):.1f}N，p90 {np.percentile(go_all, 90):.1f}N，max {np.max(go_all):.1f}N")
L.append(f"- object-environment episode peak：中位 {np.median(oe_all):.1f}N，p90 {np.percentile(oe_all, 90):.1f}N，max {np.max(oe_all):.1f}N")
L.append(f"- object-environment 接触步数/episode：中位 {np.median(oep_steps):.0f}/400 步（多数 episode 与 peg 接触时间很短或为零）")
L.append("- 量级：夹持负荷（gripper-object）显著大于插入接触（object-environment）约 4 倍（中位峰值口径），两组不可互相替代。\n")
L.append("\n## 3. 两方法逐 seed 配对统计（ffp − baseline；分层 bootstrap=seed 层+episode 层，B=2000；另报 seed 级 t CI，n=5）\n")
L.append("| 指标 | baseline | ffp | 配对差均值 | seed t 95%CI | 分层 boot 95%CI |")
L.append("|---|---|---|---|---|---|")
for st in stats:
    L.append(f"| {st['metric']} | {st['baseline_mean']:.3f} | {st['ffp_mean']:.3f} | {st['paired_diff_mean']:+.3f} | {fmt_ci(st['seed_t_CI'])} | {fmt_ci(st['hier_boot_CI'])} |")
oe_st = next(x for x in stats if x['metric'] == 'object_env_sum_peak')
L.append("\nobject_env_sum_peak 逐 seed 配对差：" +
         ", ".join(f"s{k}={v:+.2f}" for k, v in oe_st['per_seed_diff'].items()) +
         "（5 个 seed 方向不一致：2 正 3 负）")
L.append("\n**解读**：object-environment 各指标配对差的 95% CI（两种口径）均跨 0；success 差值 CI 也跨 0。旧 sum_norms_grip peak 差 +8.95N 的分层 boot CI 不跨 0，但该指标混杂了 gripper×peg/table/robot 碰撞（见 §1、§6），不能解释为插入力上升。object_env_contact_steps 差 −9.2 步（boot CI 不跨 0、t CI 跨 0），但该指标与成功率强相关（失败 episode 根本到不了 peg），不能单独作为安全证据。\n")
L.append("\n## 4. 成功 / 失败 episode 分开的分布\n")
L.append("| 方法 | 结局 | n | oe_peak 中位 | oe_peak p90 | go_peak 中位 |")
L.append("|---|---|---|---|---|---|")
for m in ['baseline', 'fixed_force_penalty']:
    for succ, lab in [(1, '成功'), (0, '失败')]:
        v = s['success_split'][f'{m}_{succ}']
        L.append(f"| {m} | {lab} | {v['n']} | {v['oe_peak_median']} | {v['oe_peak_p90']} | {v['go_peak_median']} |")
L.append("\n失败 episode 的 oe_peak 中位数为 0（未接触 peg）——object-environment 指标与任务进程强耦合，跨方法比较时必须按结局分层或配对解读。\n")
L.append("\n## 5. baseline object-environment 阈值分位数（非零接触步，step 级 sum_norms，N）\n")
L.append("| p50 | p75 | p90 | p95 | p99 |")
L.append("|---|---|---|---|---|")
L.append(f"| {quant['50']} | {quant['75']} | {quant['90']} | {quant['95']} | {quant['99']} |")
L.append("\n## 5b. 候选阈值敏感性（episode 越限率 = 任一步超阈值的 episode 比例；step 率=超阈值底层步比例）\n")
L.append("| 阈值名 | 阈值(N) | base ep率 | ffp ep率 | base step率 | ffp step率 |")
L.append("|---|---|---|---|---|---|")
for t in thr_tab:
    L.append(f"| {t['name']} | {t['thr']} | {t['baseline']:.3f} | {t['fixed_force_penalty']:.3f} | {t['baseline_step']:.5f} | {t['fixed_force_penalty_step']:.5f} |")

L.append("\n\n## 6. 与现有指标交叉验证\n")
for x in s['xval']:
    L.append(f"- {x}")
L.append("- 差异来源：旧 `sum_norms_grip` 统计 gripper 与**任何**对象的接触（含 gripper×peg/table/robot 连杆等碰撞，单次可达数百~1406N）；新 gripper-object 仅含 gripper×SquareNut。90.9% 的 episode 两者逐点相等；不相等的 9.1% 正是发生夹爪撞环境的高力 episode（mean|diff|=9.5N，由尾部大碰撞主导，故 corr 只有 0.41）。")
L.append("\n## 7. 推荐主安全指标\n")
L.append("**推荐：`object_env_peg` 系列（obj×peg 底层步 sum_norms），主报告 peak + FTI + contact_steps 三个统计量。** 理由：")
L.append("1. 本数据集中 object-environment ≡ obj×peg（无 table/floor/mount 混淆），语义干净，直接对应「螺母—孔壁/钉柱插入接触」；")
L.append("2. 排除了夹持内力（gripper-object 挤压对消问题）与夹爪撞环境（属另一失效模式，单列诊断）；")
L.append("3. sum_norms 口径与旧管线一致（范数求和），peak/FTI 分别刻画瞬态峰值与累积负荷。")
L.append("同时保留 gripper-object（工具负荷）与 other 中的 gripper×env 大碰撞（独立安全诊断）作为伴随指标。\n")
L.append("\n## 8. 推荐 Gate 1 候选阈值（基于 baseline obj×peg 非零步分布；仅为分布参考，非物理任务规格）\n")
L.append("| 候选 | 数值(N) | 依据 |")
L.append("|---|---|---|")
L.append(f"| T1 | ~{quant['90']:.0f} | baseline p90 |")
L.append(f"| T2 | ~{quant['95']:.0f} | baseline p95 |")
L.append(f"| T3 | 50 | 固定整数值，介于 p95 与 p99 之间 |")
L.append(f"| T4 | ~{quant['99']:.0f} | baseline p99（尾部极端事件） |")
L.append("\n建议 Gate 1 敏感性分析在 {p90, p95, 50, p99} ≈ {21, 39, 50, 98}N 四档上进行，不沿用旧 A/G 口径的 250/300/350/400（旧口径阈值在当前策略分布下几乎不触发）。\n")
L.append("\n## 9. 目前只能诊断为「尚无一致安全收益」的结果（不能下结论项）\n")
L.append("- ffp 在 object-environment peak/FTI 上的配对差 CI 跨 0 → **不能宣称**「固定惩罚降低/提高插入接触力」；")
L.append("- 旧 gripper 口径的正差值由夹爪撞环境驱动，与插入安全无关 → 不能作为安全结论；")
L.append("- contact_steps 的负差值与成功率纠缠（失败 episode 无 peg 接触）→ 需按结局分层后才能解读；")
L.append("- 5 个训练 seed 下 seed 级 t CI 普遍比分层 boot CI 宽 → 训练稳定性结论应以 seed 级口径为准，当前 n=5 不足以支撑强结论。")
L.append("\n*本报告仅作描述性分析与指标冻结建议，不构成方法优越性或统计显著性宣称。*")
open('contactgroup_analysis_2026-12-02.md', 'w').write("\n".join(L) + "\n")
print("written contactgroup_analysis_2026-12-02.md")
