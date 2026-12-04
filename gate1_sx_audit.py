#!/usr/bin/env python3
"""Gate1 v2 停止规则人工判定后的离线补查（Case B 判定配套，2026-12-04）
只读已有 jsonl，不跑实验、不覆盖任何已校验产物。两项任务：
1. 刚度网格补查：gate1_diagnostic.py 的 GROUPS 中刚度组文件名写成 pilot_v2_*_x_+10s2/+10s4，
   与实际文件名 *_x_+10sx2/+10sx4 不匹配，导致 sx2/sx4 被静默跳过。此处用正确文件名补算
   baseline vs ContactFreeze 的配对 bootstrap 指标。
2. 力有效性审计：+10mm 下 6 个现实阈值档（Damp/Stop @ 5/10/21N）相对配对 baseline 的
   Δoe_ms_peak / Δoe_fti / 越限步（步后力 oe_sum_post > 阈值 T）/ 干预率 / 无效触发率。
方法与 gate1_diagnostic.py 一致：episode 配对 bootstrap（B=2000，seed=20261203），描述性，不做显著性宣称。
"""
import os, json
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
            f_pre  = np.array([s[0] for s in steps]) if steps else np.zeros(0)
            oe_sum = np.array([s[1] for s in steps]) if steps else np.zeros(0)  # 步后力
            oe_ms  = np.array([s[2] for s in steps]) if steps else np.zeros(0)
            intv   = np.array([s[4] for s in steps]) if steps else np.zeros(0)
            n = len(steps)
            contact = f_pre > 0
            m = {
                "ep_seed": r["ep_seed"], "success": r.get("success_native"),
                "oe_ms_peak": float(oe_ms.max()) if n else None,
                "oe_fti": float(oe_sum.sum()) * DT if n else None,
                "int_rate_all": float(intv.mean()) if n else 0.0,
                "int_rate_contact": float(intv[contact].mean()) if contact.any() else 0.0,
                "first_succ_step": r.get("first_success_env_step"),
                "oe_sum_arr": oe_sum, "f_pre_arr": f_pre,
                "int_df_mean": None, "int_ineffective_rate": None,
            }
            if (intv > 0).any():
                df = oe_sum[intv > 0] - f_pre[intv > 0]
                m["int_df_mean"] = float(df.mean())
                m["int_ineffective_rate"] = float((df >= 0).mean())
            eps[r["ep_seed"]] = m
    return eps

def boot_ci(diffs):
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) == 0:
        return None, None, 0
    mean = float(diffs.mean())
    boots = [float(diffs[rng.integers(0, len(diffs), len(diffs))].mean()) for _ in range(BOOT_B)]
    return mean, (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), len(diffs)

def paired(arm_eps, base_eps, key):
    common = sorted(set(arm_eps) & set(base_eps))
    diffs = []
    for s in common:
        a, b = arm_eps[s][key], base_eps[s][key]
        if a is None or b is None:
            continue
        if callable(key):
            continue
        diffs.append(a - b)
    return boot_ci(diffs)

def paired_arr(arm_eps, base_eps, fn):
    common = sorted(set(arm_eps) & set(base_eps))
    diffs = [fn(arm_eps[s]) - fn(base_eps[s]) for s in common]
    return boot_ci(diffs)

def fmt(m, ci, n, nd=4):
    if m is None:
        return "n/a"
    return f"{m:+.{nd}f} [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}] (n={n})"

def abs_mean(eps, key):
    v = [e[key] for e in eps.values() if e[key] is not None]
    return float(np.mean(v)) if v else None

# ============ 1. 刚度网格补查 ============
print("=" * 78)
print("§A 刚度网格补查（正确文件名）：baseline vs ContactFreeze，100 配对 eps")
print("=" * 78)
GRID = [("+10mm 刚度x2", "pilot_v2_baseline_x_+10sx2.jsonl", "pilot_v2_ContactFreeze_x_+10sx2.jsonl"),
        ("+10mm 刚度x4", "pilot_v2_baseline_x_+10sx4.jsonl", "pilot_v2_ContactFreeze_x_+10sx4.jsonl")]
for cname, bfn, ffn in GRID:
    b = parse(os.path.join(OUT, bfn))
    a = parse(os.path.join(OUT, ffn))
    print(f"\n[{cname}]  baseline: success={abs_mean(b,'success'):.3f} oe_ms_peak={abs_mean(b,'oe_ms_peak'):.1f}N oe_fti={abs_mean(b,'oe_fti'):.2f}N.s")
    print(f"           Freeze  : success={abs_mean(a,'success'):.3f} oe_ms_peak={abs_mean(a,'oe_ms_peak'):.1f}N oe_fti={abs_mean(a,'oe_fti'):.2f}N.s")
    for key, lab in [("success", "success"), ("first_succ_step", "首次成功env步"),
                     ("oe_ms_peak", "oe_ms_peak"), ("oe_fti", "oe_fti"),
                     ("int_rate_all", "干预率(全部步)"), ("int_rate_contact", "干预率(接触步)")]:
        nd = 1 if key == "first_succ_step" else 4
        print(f"  Δ{lab:14s} {fmt(*paired(a, b, key), nd=nd)}")

# ============ 2. 力有效性审计（+10mm，现实阈值档） ============
print("\n" + "=" * 78)
print("§B 力有效性审计（+10mm 紧条件）：现实阈值档 vs 配对 baseline(v2)")
print("=" * 78)
BASE = parse(os.path.join(OUT, "pilot_v2_baseline.jsonl"))
ARMS = [("Damp@5",  "pilot_v2_ForceDamp_T5.jsonl",  5),
        ("Damp@10", "pilot_v2_ForceDamp_T10.jsonl", 10),
        ("Damp@21", "pilot_v2_ForceDamp_T21.jsonl", 21),
        ("Stop@5",  "pilot_v2_ForceStop_T5.jsonl",  5),
        ("Stop@10", "pilot_v2_ForceStop_T10.jsonl", 10),
        ("Stop@21", "pilot_v2_ForceStop_T21.jsonl", 21)]
for tag, fn, T in ARMS:
    a = parse(os.path.join(OUT, fn))
    over = lambda e: int((e["oe_sum_arr"] > T).sum())          # 越限步：步后力超阈值
    b_over = np.mean([over(e) for e in BASE.values()])
    a_over = np.mean([over(e) for e in a.values()])
    mo, cio, no = paired_arr(a, BASE, over)
    print(f"\n[{tag}] 阈值 {T}N | baseline 越限步均值={b_over:.2f}/400, arm={a_over:.2f}/400")
    for key, lab, nd in [("success", "success", 4), ("first_succ_step", "首次成功env步", 1),
                         ("oe_ms_peak", "oe_ms_peak", 4), ("oe_fti", "oe_fti", 4)]:
        print(f"  Δ{lab:14s} {fmt(*paired(a, BASE, key), nd=nd)}")
    print(f"  Δ越限步(post>{T}N) {fmt(mo, cio, no, nd=2)}")
    df = [e["int_df_mean"] for e in a.values() if e["int_df_mean"] is not None]
    ie = [e["int_ineffective_rate"] for e in a.values() if e["int_ineffective_rate"] is not None]
    print(f"  干预率(全部步)={abs_mean(a,'int_rate_all'):.4f}  干预率(接触步)={abs_mean(a,'int_rate_contact'):.4f}"
          f"  Δf均值={np.mean(df):+.3f}  无效触发率={np.mean(ie):.3f}")
print("\n[done] 仅读取已有 jsonl；未写/覆盖任何已校验产物。")
