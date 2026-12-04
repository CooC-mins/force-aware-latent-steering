#!/usr/bin/env python3
"""Gate 1 pilot 汇总 + 图。读 gate1_2026-12-03/pilot_episodes_*.jsonl，产出：
- gate1_pilot_summary.md
- gate1_pilot_compact.csv（逐 episode 紧凑指标）
- 图：success/intervention/力分布/碰撞 PNG
描述性汇总，不做显著性宣称（单 seed pilot）。
"""
import os, json, glob, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "gate1_2026-12-03"
THRS = [21.0, 39.0, 50.0, 98.0]

def ep_metrics(r):
    steps = r.get("steps", [])
    oe_sum = np.array([s[1] for s in steps]) if steps else np.zeros(0)
    oe_ms = np.array([s[2] for s in steps]) if steps else np.zeros(0)
    ge_ms = np.array([s[3] for s in steps]) if steps else np.zeros(0)
    row = {
        "arm": r["arm"], "filter": r["filter"], "threshold": r["threshold"],
        "ep_seed": r["ep_seed"], "init_state_hash": r.get("init_state_hash"),
        "success_native": r.get("success_native"), "success_proxy": r.get("success_proxy"),
        "ep_len_chunks": r.get("ep_len_chunks"),
        "oe_ms_peak": float(oe_ms.max()) if len(oe_ms) else None,
        "oe_sum_peak": float(oe_sum.max()) if len(oe_sum) else None,
        "oe_fti": float(oe_sum.sum()) * 0.05 if len(oe_sum) else None,
        "ge_peak": float(ge_ms.max()) if len(ge_ms) else None,
        "ge_flag": int(len(ge_ms) and (ge_ms > 0).any()),
        "n_intervened": r.get("n_intervened"), "intervention_rate": r.get("intervention_rate"),
        "intervention_diff_norm_mean": r.get("intervention_diff_norm_mean"),
        "act_mean_abs": r.get("act_mean_abs"),
        "error": r.get("error", "")[:100],
    }
    for t in THRS:
        row[f"epflag_oe_{int(t)}"] = int(len(oe_sum) and (oe_sum > t).any())
        row[f"steprate_oe_{int(t)}"] = round(float((oe_sum > t).mean()), 6) if len(oe_sum) else None
    return row

def main():
    files = sorted(glob.glob(f"{OUT}/pilot_episodes_*.jsonl"))
    eps = []
    for fp in files:
        with open(fp) as f:
            for line in f:
                eps.append(ep_metrics(json.loads(line)))
    with open(f"{OUT}/gate1_pilot_compact.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eps[0].keys()))
        w.writeheader(); w.writerows(eps)

    # 分组汇总
    groups = {}
    for e in eps:
        key = (e["arm"], e["threshold"])
        groups.setdefault(key, []).append(e)

    order = [("baseline", None)] + [("ForceDamp", t) for t in THRS] + [("ForceStop", t) for t in THRS]
    summ = []
    for key in order:
        if key not in groups:
            continue
        sel = groups[key]
        ok = [e for e in sel if not e["error"]]
        arm, T = key
        tag = arm if T is None else f"{arm}@{int(T)}"
        v = {
            "tag": tag, "n": len(sel), "n_err": len(sel) - len(ok),
            "success": float(np.mean([e["success_native"] for e in ok])),
            "proxy": float(np.mean([e["success_proxy"] for e in ok])),
            "oe_ms_peak": float(np.mean([e["oe_ms_peak"] for e in ok])),
            "oe_sum_peak": float(np.mean([e["oe_sum_peak"] for e in ok])),
            "oe_fti": float(np.mean([e["oe_fti"] for e in ok])),
            "ge_flag_rate": float(np.mean([e["ge_flag"] for e in ok])),
            "ge_peak_mean": float(np.mean([e["ge_peak"] for e in ok])),
            "int_rate": float(np.mean([e["intervention_rate"] or 0 for e in ok])),
            "int_dnorm": float(np.mean([e["intervention_diff_norm_mean"] or 0 for e in ok])),
            "act_mean_abs": float(np.mean([e["act_mean_abs"] for e in ok])),
        }
        for t in THRS:
            v[f"eprate_oe_{int(t)}"] = float(np.mean([e[f"epflag_oe_{int(t)}"] for e in ok]))
        # 成功/失败分层
        for sc, lab in [(1, "succ"), (0, "fail")]:
            ssel = [e for e in ok if e["success_native"] == sc]
            v[f"oe_fti_{lab}"] = float(np.mean([e["oe_fti"] for e in ssel])) if ssel else None
            v[f"n_{lab}"] = len(ssel)
        summ.append(v)

    # ===== 图 =====
    tags = [v["tag"] for v in summ]
    x = np.arange(len(tags))
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    spec = [("success", "native success"), ("oe_ms_peak", "obj×peg max-single peak (N)"),
            ("oe_fti", "obj×peg FTI (N·s)"), ("int_rate", "intervention rate"),
            ("ge_flag_rate", "gripper×env collision ep rate"), ("act_mean_abs", "action |a| mean")]
    for ax, (k, title) in zip(axes.flat, spec):
        vals = [v[k] for v in summ]
        colors = ["gray"] + ["tab:blue"] * 4 + ["tab:red"] * 4
        ax.bar(x, vals, color=colors[:len(vals)])
        ax.set_xticks(x); ax.set_xticklabels(tags, rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
    fig.suptitle(f"Gate1 pilot (tight condition, baseline seed1 ckpt, 100 paired eps/arm)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/gate1_pilot_overview.png", dpi=110)
    plt.close(fig)

    # ===== md =====
    L = []
    L.append("# gate1_pilot_summary.md — Gate 1 hard safety filter pilot\n")
    calib = json.load(open(f"{OUT}/calibration.json"))
    L.append(f"日期：2026-12-03 ｜ 紧条件：{calib['tight_condition']}（dx={calib['tight_dx_m']}m={calib['tight_dx_m']*1000:.0f}mm, dy={calib['tight_dy_m']}m；calibration success={calib['tight_success']}）｜ ckpt：baseline seed1 ft_policy_240000 ｜ 每组 100 配对 episodes（seeds 50000~50099）｜ **单 seed pilot，仅描述性**\n")
    L.append("\n## 1. 总表\n")
    L.append("| 组 | n | success | proxy | oe_ms_peak | oe_sum_peak | oe_FTI | 干预率 | 干预幅度 | ge碰撞率 | ge峰值均值 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for v in summ:
        L.append(f"| {v['tag']} | {v['n']} | {v['success']:.3f} | {v['proxy']:.3f} | {v['oe_ms_peak']:.1f} | {v['oe_sum_peak']:.1f} | {v['oe_fti']:.2f} | {v['int_rate']:.4f} | {v['int_dnorm']:.4f} | {v['ge_flag_rate']:.3f} | {v['ge_peak_mean']:.1f} |")
    L.append("\n## 2. 各阈值 episode 越限率（obj×peg sum_norms 任一步超阈值）\n")
    L.append("| 组 | " + " | ".join(f"@{int(t)}" for t in THRS) + " |")
    L.append("|---|" + "---|" * len(THRS))
    for v in summ:
        L.append(f"| {v['tag']} | " + " | ".join(f"{v[f'eprate_oe_{int(t)}']:.3f}" for t in THRS) + " |")
    L.append("\n## 3. 成功/失败分层（oe_FTI 均值）\n")
    L.append("| 组 | n_succ | oe_FTI succ | n_fail | oe_FTI fail |")
    L.append("|---|---|---|---|---|")
    for v in summ:
        f1 = f"{v['oe_fti_succ']:.2f}" if v['oe_fti_succ'] is not None else "-"
        f0 = f"{v['oe_fti_fail']:.2f}" if v['oe_fti_fail'] is not None else "-"
        L.append(f"| {v['tag']} | {v['n_succ']} | {f1} | {v['n_fail']} | {f0} |")
    L.append("\n## 4. 解释口径检查（执行单 §七）\n")
    base = next((v for v in summ if v["tag"] == "baseline"), None)
    if base:
        for v in summ:
            if v["tag"] == "baseline":
                continue
            ds = v["success"] - base["success"]
            df = v["oe_ms_peak"] - base["oe_ms_peak"]
            L.append(f"- {v['tag']}: Δsuccess={ds:+.3f}, Δoe_ms_peak={df:+.1f}N, 干预率={v['int_rate']:.4f}, Δge碰撞率={v['ge_flag_rate']-base['ge_flag_rate']:+.3f}")
        L.append("\n判定规则提醒：成功显著下降且插入力下降→制动有代价；成功不降且干预率很低→「制动有害」动机不成立；干预率全 0→实现无效需先修；高能碰撞增加→不得称「整体更安全」。本 pilot 为单 seed 描述性结果，不构成 Gate 判定。")
    L.append("\n## 5. 产物\n")
    L.append("- `gate1_pilot_compact.csv`：逐 episode 紧凑指标；`pilot_episodes_*.jsonl`：逐底层步干预日志（服务器保留）")
    L.append("- `gate1_pilot_overview.png`：六面板总览图")
    L.append("- `calibration.json` / `calibration_episodes.jsonl`：紧条件标定")
    L.append("- 单测：`gate1_filter_tests.py`（28/28 PASS）；动作审计：`gate1_action_mapping_audit.md`")
    open(f"{OUT}/gate1_pilot_summary.md", "w").write("\n".join(L) + "\n")
    print("summary done;", len(eps), "episodes")
    for v in summ:
        print(f"  {v['tag']}: success={v['success']:.3f} oe_ms={v['oe_ms_peak']:.1f} int={v['int_rate']:.4f} ge={v['ge_flag_rate']:.3f}")

if __name__ == "__main__":
    main()
