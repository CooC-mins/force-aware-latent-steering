#!/usr/bin/env python3
"""Gate1 v2 诊断汇总（执行单 06）：读 pilot v1（9 字段 step，无 success 标志）与 v2（10 字段）日志，产出
- gate1_pilot_diagnostic.md（§一：paired bootstrap CI、双口径干预率、首次成功时间、干预前后力变化、无效触发）
- gate1_positive_control_summary.md（§二/§三/§五：positive control、低阈值、网格条件、停止规则初步判定）
- gate1_v2_compact.csv（v1+v2 合并紧凑指标）
单 seed（seed1 ckpt），episode 配对 bootstrap（B=2000），描述性，不做显著宣称。
"""
import os, json, csv
import numpy as np

OUT = "gate1_2026-12-03"
DT = 0.05
BOOT_B = 2000
rng = np.random.default_rng(20261203)

def parse(fp):
    eps = {}
    with open(fp) as f:
        for line in f:
            r = json.loads(line)
            steps = r.get("steps", [])
            v2 = len(steps[0]) == 10 if steps else False
            f_pre = np.array([s[0] for s in steps]) if steps else np.zeros(0)
            oe_sum = np.array([s[1] for s in steps]) if steps else np.zeros(0)
            oe_ms = np.array([s[2] for s in steps]) if steps else np.zeros(0)
            ge_ms = np.array([s[3] for s in steps]) if steps else np.zeros(0)
            intv = np.array([s[4] for s in steps]) if steps else np.zeros(0)
            dnorm = np.array([s[6] for s in steps]) if steps else np.zeros(0)
            n = len(steps)
            contact = f_pre > 0
            m = {
                "ep_seed": r["ep_seed"], "success": r.get("success_native"),
                "oe_ms_peak": float(oe_ms.max()) if n else None,
                "oe_sum_peak": float(oe_sum.max()) if n else None,
                "oe_fti": float(oe_sum.sum()) * DT if n else None,
                "ge_peak": float(ge_ms.max()) if n else None,
                "ge_flag": int(n and (ge_ms > 0).any()),
                "int_rate_all": float(intv.mean()) if n else 0.0,
                "int_rate_contact": float(intv[contact].mean()) if contact.any() else 0.0,
                "int_dnorm_mean": float(dnorm[intv > 0].mean()) if (intv > 0).any() else 0.0,
                "n_steps": n,
                "first_succ_step": r.get("first_success_env_step"),
                "first_succ_chunk": r.get("first_success_chunk"),
                "int_df_mean": None, "int_ineffective_rate": None,
            }
            if (intv > 0).any():
                df = oe_sum[intv > 0] - f_pre[intv > 0]   # 干预步：步后力 − 决策力
                m["int_df_mean"] = float(df.mean())
                m["int_ineffective_rate"] = float((df >= 0).mean())   # 干预后力未降的比例
            eps[r["ep_seed"]] = m
    return eps

def boot_ci(diffs):
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) == 0:
        return None, None, 0.0
    mean = float(diffs.mean())
    boots = [float(diffs[rng.integers(0, len(diffs), len(diffs))].mean()) for _ in range(BOOT_B)]
    return mean, (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), len(diffs)

def paired(arm_eps, base_eps, metric):
    common = sorted(set(arm_eps) & set(base_eps))
    diffs = []
    for s in common:
        a, b = arm_eps[s][metric], base_eps[s][metric]
        if a is None or b is None:
            continue
        diffs.append(a - b)
    return boot_ci(diffs)

def group_abs(eps, metric):
    vals = [e[metric] for e in eps.values() if e[metric] is not None]
    return float(np.mean(vals)) if vals else None

def fs_mean(eps):
    v = [e["first_succ_step"] for e in eps.values() if e["first_succ_step"] is not None]
    return float(np.mean(v)) if v else None

GROUPS = {
    # v1（旧日志，无首次成功）
    "baseline(v1)": "pilot_episodes_baseline.jsonl",
    "Damp@21(v1)": "pilot_episodes_ForceDamp_T21.jsonl",
    "Damp@39(v1)": "pilot_episodes_ForceDamp_T39.jsonl",
    "Damp@50(v1)": "pilot_episodes_ForceDamp_T50.jsonl",
    "Damp@98(v1)": "pilot_episodes_ForceDamp_T98.jsonl",
    "Stop@21(v1)": "pilot_episodes_ForceStop_T21.jsonl",
    "Stop@39(v1)": "pilot_episodes_ForceStop_T39.jsonl",
    "Stop@50(v1)": "pilot_episodes_ForceStop_T50.jsonl",
    "Stop@98(v1)": "pilot_episodes_ForceStop_T98.jsonl",
    # v2 PhaseA
    "baseline(v2)": "pilot_v2_baseline.jsonl",
    "Damp@5": "pilot_v2_ForceDamp_T5.jsonl",
    "Damp@10": "pilot_v2_ForceDamp_T10.jsonl",
    "Damp@21": "pilot_v2_ForceDamp_T21.jsonl",
    "Stop@5": "pilot_v2_ForceStop_T5.jsonl",
    "Stop@10": "pilot_v2_ForceStop_T10.jsonl",
    "Stop@21": "pilot_v2_ForceStop_T21.jsonl",
    "ContactFreeze": "pilot_v2_ContactFreeze.jsonl",
    "ContactDampHalf": "pilot_v2_ContactDampHalf.jsonl",
    # v2 PhaseB 网格
    "baseline_x15": "pilot_v2_baseline_x_+15.jsonl",
    "Freeze_x15": "pilot_v2_ContactFreeze_x_+15.jsonl",
    "baseline_x20": "pilot_v2_baseline_x_+20.jsonl",
    "Freeze_x20": "pilot_v2_ContactFreeze_x_+20.jsonl",
    "baseline_x10s2": "pilot_v2_baseline_x_+10sx2.jsonl",
    "Freeze_x10s2": "pilot_v2_ContactFreeze_x_+10sx2.jsonl",
    "baseline_x10s4": "pilot_v2_baseline_x_+10sx4.jsonl",
    "Freeze_x10s4": "pilot_v2_ContactFreeze_x_+10sx4.jsonl",
}

data = {}
for tag, fn in GROUPS.items():
    fp = os.path.join(OUT, fn)
    if os.path.exists(fp):
        data[tag] = parse(fp)
        print(f"[load] {tag}: {len(data[tag])} eps")

V1_BASE, V2_BASE = "baseline(v1)", "baseline(v2)"
METRICS = [("success", "success"), ("oe_ms_peak", "oe_ms_peak"), ("oe_sum_peak", "oe_sum_peak"),
           ("oe_fti", "oe_fti"), ("int_rate_all", "干预率(全部步)"), ("int_rate_contact", "干预率(接触步)"),
           ("int_dnorm_mean", "干预幅度"), ("ge_flag", "ge碰撞率"), ("ge_peak", "ge峰值")]

def paired_block(base_tag, arm_tags, title, v2_succ_time=False):
    L = [f"\n### {title}\n"]
    base = data[base_tag]
    for arm in arm_tags:
        if arm not in data:
            continue
        L.append(f"\n**{arm}**（绝对值：success={group_abs(data[arm],'success'):.3f}，"
                 f"oe_ms_peak={group_abs(data[arm],'oe_ms_peak'):.1f}N，oe_fti={group_abs(data[arm],'oe_fti'):.2f}N·s）\n")
        L.append("| 指标 | 差均值(arm−base) | boot 95%CI | n_pairs |")
        L.append("|---|---|---|---|")
        for mk, lab in METRICS:
            mean, ci, n = paired(data[arm], base, mk)
            if mean is None:
                continue
            L.append(f"| {lab} | {mean:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {n} |")
        if v2_succ_time:
            mean, ci, n = paired(data[arm], base, "first_succ_step")
            if mean is not None:
                L.append(f"| 首次成功env步 | {mean:+.1f} | [{ci[0]:+.1f}, {ci[1]:+.1f}] | {n} |")
        a = data[arm]
        df = [e["int_df_mean"] for e in a.values() if e["int_df_mean"] is not None]
        ie = [e["int_ineffective_rate"] for e in a.values() if e["int_ineffective_rate"] is not None]
        if df:
            L.append(f"| 干预步力变化Δf均值 | {float(np.mean(df)):+.3f} | （正=干预后力反而升） | {len(df)} |")
            L.append(f"| 无效触发比例 | {float(np.mean(ie)):.3f} | （干预后力未降的占比） | {len(ie)} |")
    return L

# ===== gate1_pilot_diagnostic.md =====
L = []
L.append("# gate1_pilot_diagnostic.md — Gate 1 pilot 诊断强化\n")
L.append("日期：2026-12-03 ｜ 单 seed（baseline seed1 ckpt）episode 配对 bootstrap（B=2000）｜ 描述性，不做显著性宣称\n")
L.append("\n## 0. 数据说明\n")
L.append("- v1 组（旧日志，9 字段 step，无逐 success 标志）：baseline/Damp@{21,39,50,98}/Stop@{21,39,50,98}，+10mm 紧条件，seeds 50000~50099；")
L.append("- v2 组（新日志，含首次成功时间）：baseline 重跑 + Damp/Stop@{5,10,21} + ContactFreeze + ContactDampHalf，同条件同 seeds；")
L.append("- 干预率双口径：全部 400 步 与 仅 obj×peg 非零接触步（决策力 f_pre>0）。\n")

v1_arms = [t for t in data if t.endswith("(v1)") and not t.startswith("baseline")]
v2_arms = ["Damp@5", "Damp@10", "Damp@21", "Stop@5", "Stop@10", "Stop@21", "ContactFreeze", "ContactDampHalf"]
if V1_BASE in data and v1_arms:
    L += paired_block(V1_BASE, v1_arms, "v1 组：阈值式制动 vs baseline（paired bootstrap）")
if V2_BASE in data:
    L += paired_block(V2_BASE, [t for t in v2_arms if t in data], "v2 组：低阈值 + positive control vs baseline（paired bootstrap）", v2_succ_time=True)

L.append("\n## 首次成功时间分析（v2）\n")
L.append("episode 不提前终止（ignore_done=True，恒 400 步），success 只记录「到达过」，不记录快慢——**success 可能掩盖「变慢」这一制动代价**，因此用首次成功 env 步作为效率指标：\n")
L.append("| 组 | 成功 eps | 首次成功步均值 | 中位 | 配对差 vs baseline(v2) | boot CI |")
L.append("|---|---|---|---|---|---|")
for tag in [V2_BASE] + [t for t in v2_arms if t in data]:
    if tag not in data:
        continue
    eps = data[tag]
    fs = [e["first_succ_step"] for e in eps.values() if e["first_succ_step"] is not None]
    ns = len(fs)
    mean_fs = float(np.mean(fs)) if fs else None
    med = float(np.median(fs)) if fs else None
    if tag == V2_BASE:
        L.append(f"| {tag} | {ns} | {f'{mean_fs:.1f}' if mean_fs is not None else '-'} | {f'{med:.0f}' if med is not None else '-'} | — | — |")
    else:
        mean, ci, n = paired(eps, data[V2_BASE], "first_succ_step")
        dm = f"{mean:+.1f}" if mean is not None else "-"
        dc = f"[{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else "-"
        L.append(f"| {tag} | {ns} | {f'{mean_fs:.1f}' if mean_fs is not None else '-'} | {f'{med:.0f}' if med is not None else '-'} | {dm} | {dc} |")
L.append("\n注：失败 episode 无首次成功时间；配对差只在双方均成功的 ep_seed 上计算。\n")

open(os.path.join(OUT, "gate1_pilot_diagnostic.md"), "w").write("\n".join(L) + "\n")
print("[write] gate1_pilot_diagnostic.md")

# ===== gate1_positive_control_summary.md =====
P = []
P.append("# gate1_positive_control_summary.md — positive control 与更紧条件（执行单 06 §二/§三/§五）\n")
P.append("日期：2026-12-03 ｜ 单 seed 描述性；判定为初步判定，需人工确认\n")
P.append("\n## 1. positive control 与低阈值结果（+10mm 紧条件，100 配对 eps/组）\n")
P.append("| 组 | success | 首次成功步均值 | oe_ms_peak | oe_fti | 干预率(全部步) | 干预率(接触步) | 干预幅度 | ge碰撞率 |")
P.append("|---|---|---|---|---|---|---|---|---|")
for tag in [V2_BASE, "Damp@5", "Damp@10", "Damp@21", "Stop@5", "Stop@10", "Stop@21", "ContactFreeze", "ContactDampHalf"]:
    if tag not in data:
        continue
    eps = data[tag]
    fm = fs_mean(eps)
    ns = sum(1 for e in eps.values() if e["first_succ_step"] is not None)
    row = (f"| {tag} | {group_abs(eps,'success'):.3f} | {f'{fm:.1f}' if fm is not None else '-'} ({ns}成功) | "
           f"{group_abs(eps,'oe_ms_peak'):.1f} | {group_abs(eps,'oe_fti'):.2f} | "
           f"{group_abs(eps,'int_rate_all'):.4f} | {group_abs(eps,'int_rate_contact'):.4f} | "
           f"{group_abs(eps,'int_dnorm_mean'):.4f} | {group_abs(eps,'ge_flag'):.3f} |")
    P.append(row)
P.append("\n## 2. 更紧条件网格（baseline vs ContactFreeze，各 100 配对 eps）\n")
P.append("| 条件 | baseline success | Freeze success | baseline 首次成功步 | Freeze 首次成功步 | baseline oe_fti | Freeze oe_fti |")
P.append("|---|---|---|---|---|---|---|")
COND_MAP = [("+15mm", "baseline_x15", "Freeze_x15"), ("+20mm", "baseline_x20", "Freeze_x20"),
            ("+10mm 刚度×2", "baseline_x10s2", "Freeze_x10s2"), ("+10mm 刚度×4", "baseline_x10s4", "Freeze_x10s4")]
grid_tags = []
for cname, bt, ft in COND_MAP:
    if bt not in data or ft not in data:
        continue
    b, f_ = data[bt], data[ft]
    fb = fs_mean(b); ff = fs_mean(f_)
    P.append(f"| {cname} | {group_abs(b,'success'):.3f} | {group_abs(f_,'success'):.3f} | "
             f"{f'{fb:.1f}' if fb is not None else '-'} | {f'{ff:.1f}' if ff is not None else '-'} | "
             f"{group_abs(b,'oe_fti'):.2f} | {group_abs(f_,'oe_fti'):.2f} |")
    grid_tags.append((cname, bt, ft))
P.append("\n注：刚度条件实现 = SquareNut + peg（无名）geom 的 solref timeconst 原始值/stiff（约束时间常数减小≈接触变硬代理），确切参数见 stiffness_params.json；该偏移为初始位姿偏移，不代表实际配合间隙。\n")

# ===== 停止规则初步判定 =====
P.append("\n## 3. 停止规则初步判定（执行单 §五）\n")
verdict_lines = []
cost_success = False
cost_time = False
cost_force = False
if "ContactFreeze" in data and V2_BASE in data:
    m, ci, n = paired(data["ContactFreeze"], data[V2_BASE], "success")
    verdict_lines.append(f"ContactFreeze Δsuccess={m:+.3f} CI=[{ci[0]:+.3f},{ci[1]:+.3f}]")
    if m is not None and ci[1] < 0:
        cost_success = True
    m2, ci2, _ = paired(data["ContactFreeze"], data[V2_BASE], "first_succ_step")
    if m2 is not None:
        verdict_lines.append(f"ContactFreeze Δ首次成功步={m2:+.1f} CI=[{ci2[0]:+.1f},{ci2[1]:+.1f}]")
        if ci2[0] > 0:
            cost_time = True
    m3, ci3, _ = paired(data["ContactFreeze"], data[V2_BASE], "oe_fti")
    if m3 is not None:
        verdict_lines.append(f"ContactFreeze Δoe_fti={m3:+.2f} CI=[{ci3[0]:+.2f},{ci3[1]:+.2f}]")
        if ci3[1] < 0:
            cost_force = True
for t in ["Damp@5", "Damp@10", "Damp@21", "Stop@5", "Stop@10", "Stop@21"]:
    if t in data and V2_BASE in data:
        m, ci, n = paired(data[t], data[V2_BASE], "success")
        m2, ci2, _ = paired(data[t], data[V2_BASE], "first_succ_step")
        line = f"{t}: Δsuccess={m:+.3f}[{ci[0]:+.3f},{ci[1]:+.3f}]"
        if m2 is not None:
            line += f", Δ首次成功步={m2:+.1f}[{ci2[0]:+.1f},{ci2[1]:+.1f}]"
        verdict_lines.append(line)
        if m is not None and ci[1] < 0:
            cost_success = True
        if m2 is not None and ci2[0] > 0:
            cost_time = True
grid_cost = False
for cname, bt, ft in grid_tags:
    m, ci, n = paired(data[ft], data[bt], "success")
    m2, ci2, _ = paired(data[ft], data[bt], "first_succ_step")
    line = f"网格 {cname} Freeze: Δsuccess={m:+.3f}[{ci[0]:+.3f},{ci[1]:+.3f}]"
    if m2 is not None:
        line += f", Δ首次成功步={m2:+.1f}[{ci2[0]:+.1f},{ci2[1]:+.1f}]"
    verdict_lines.append(line)
    if m is not None and ci[1] < 0:
        grid_cost = True
    if m2 is not None and ci2[0] > 0:
        grid_cost = True
P.append("\n```\n" + "\n".join(verdict_lines) + "\n```\n")
if cost_success or cost_force or grid_cost:
    verdict = "情况 A 倾向：强制动/低阈值/网格条件中出现 CI 不跨 0 的一致代价（success 或 oe 力）→ Gate 1 动机可继续，建议进入 5-seed 正式 Gate 1，之后才讨论 steering。"
elif cost_time and not cost_success:
    verdict = "情况 C 倾向：力/成功率无一致代价，但首次成功时间显著变长 → 制动代价主要体现为效率损失；主图应使用 success—completion time/intervention 权衡。"
else:
    verdict = "情况 B 倾向：强制动与更紧条件均未出现 CI 不跨 0 的一致代价 → 按停止规则不再加难，「Steer, Don’t Brake」强动机在当前 Square/反应式制动设置下不成立；建议转向更诚实的论文主张（force-aware noise steering 以降低保守滤波干预）或 fixed penalty/hard filter 的受控实证研究。"
P.append(f"\n**初步判定：{verdict}**\n")
P.append("注：判定基于单 seed（seed1）配对 bootstrap CI，CI 是否跨 0 只是描述性辅助线；最终判定需人工确认。")

open(os.path.join(OUT, "gate1_positive_control_summary.md"), "w").write("\n".join(P) + "\n")
print("[write] gate1_positive_control_summary.md |", verdict[:60])

# ===== compact CSV =====
fields = ["group", "ep_seed", "success", "oe_ms_peak", "oe_sum_peak", "oe_fti", "ge_peak", "ge_flag",
          "int_rate_all", "int_rate_contact", "int_dnorm_mean", "first_succ_step", "first_succ_chunk",
          "int_df_mean", "int_ineffective_rate", "n_steps"]
with open(os.path.join(OUT, "gate1_v2_compact.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(fields)
    for tag, eps in data.items():
        for s, e in sorted(eps.items()):
            w.writerow([tag, s, e["success"], e["oe_ms_peak"], e["oe_sum_peak"], e["oe_fti"],
                        e["ge_peak"], e["ge_flag"], e["int_rate_all"], e["int_rate_contact"],
                        e["int_dnorm_mean"], e["first_succ_step"], e["first_succ_chunk"],
                        e["int_df_mean"], e["int_ineffective_rate"], e["n_steps"]])
print("[write] gate1_v2_compact.csv")
