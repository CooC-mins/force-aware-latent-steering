#!/usr/bin/env python3
"""执行单 05 §二：两个补充离线诊断（纯 CPU，不重跑不训练）。
诊断1：object×peg 指标按 native success 分层（全体/成功/失败）的逐 seed 配对差 + t CI + 分层 boot CI。
诊断2：gripper×environment 高能碰撞（gripper × {peg, table/floor/mount, robot}）：
       per-episode 发生标记/峰值/FTI、超 baseline p95/p99 比例、逐 seed 配对差+CI、geom pair 清单。
输出：
- success_stratified_objpeg_2026-12-02.{csv,json}
- catastrophic_collision_diagnostic.md
- episode_gripenv_metrics_2026-12-02.csv（episode 级碰撞列）
"""
import json, glob, csv, math
import numpy as np
from collections import defaultdict

OUT = "formal_reeval_96w_2026-12-02"
DT = 0.05

def gkind(g):
    if g is None: return 'peg'
    if g.startswith('gripper0'): return 'gripper'
    if g.startswith('SquareNut'): return 'obj'
    if g.startswith('RoundNut'): return 'roundnut'
    if g in ('table_collision', 'floor') or g.startswith('mount0'): return 'env'
    if g.startswith('robot0'): return 'robot'
    return 'othergeom'

ENV_KINDS = {'peg', 'env', 'robot'}   # gripper×environment 碰撞的环境侧定义（含装配结构 peg 与机械臂自身）

episodes = []
ge_pairs = defaultdict(lambda: {"eps": set(), "steps": 0, "forces": []})
files = sorted(glob.glob(f"{OUT}/episodes_*.jsonl"))
for fp in files:
    with open(fp) as f:
        for line in f:
            r = json.loads(line)
            eid = f"{r['method']}_s{r['seed_no']}_e{r['ep_seed']}"
            oe_sum, oe_ms, ge_sum, ge_ms = [], [], [], []
            for c in r['chunks']:
                for s in c['steps']:
                    oe_s = oe_m = ge_s = ge_m = 0.0
                    for ct in s['contacts']:
                        g1, g2 = ct[0], ct[1]
                        fn = math.sqrt(ct[2]**2 + ct[3]**2 + ct[4]**2)
                        if fn <= 1e-9: continue
                        k1, k2 = gkind(g1), gkind(g2)
                        kk = tuple(sorted((k1, k2)))
                        if kk == ('obj', 'peg'):
                            oe_s += fn; oe_m = max(oe_m, fn)
                        if (k1 == 'gripper' and k2 in ENV_KINDS) or (k2 == 'gripper' and k1 in ENV_KINDS):
                            ge_s += fn; ge_m = max(ge_m, fn)
                            key = (str(g1), str(g2))
                            ge_pairs[key]["eps"].add(eid)
                            ge_pairs[key]["steps"] += 1
                            ge_pairs[key]["forces"].append(fn)
                    oe_sum.append(oe_s); oe_ms.append(oe_m)
                    ge_sum.append(ge_s); ge_ms.append(ge_m)
            oe_sum = np.array(oe_sum); oe_ms = np.array(oe_ms)
            ge_sum = np.array(ge_sum); ge_ms = np.array(ge_ms)
            episodes.append({
                "episode_id": eid, "method": r['method'], "seed": r['seed_no'],
                "ep_seed": r['ep_seed'], "success": r['success_native'],
                "oe_ms_peak": float(oe_ms.max()), "oe_sum_peak": float(oe_sum.max()),
                "oe_fti": float(oe_sum.sum()) * DT,
                "oe_steps": int((oe_sum > 0).sum()),
                "ge_flag": int((ge_ms > 0).any()), "ge_peak": float(ge_ms.max()),
                "ge_fti": float(ge_sum.sum()) * DT, "ge_steps": int((ge_sum > 0).sum()),
            })
    print("[scan]", fp.split('/')[-1], len(episodes), flush=True)
assert len(episodes) == 2000

# episode 级碰撞列 CSV
with open("episode_gripenv_metrics_2026-12-02.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(episodes[0].keys()))
    w.writeheader(); w.writerows(episodes)

# ===== 统计工具 =====
rng = np.random.default_rng(20261203)
by = defaultdict(dict)
for e in episodes:
    by[(e['method'], e['seed'])][e['ep_seed']] = e

def paired_stats(metric, strata='all'):
    """strata: all / succ(双方成功) / fail(双方失败)"""
    per_seed = {}
    for s in range(1, 6):
        bmap, fmap = by[('baseline', s)], by[('fixed_force_penalty', s)]
        common = sorted(set(bmap) & set(fmap))
        if strata == 'succ':
            common = [ep for ep in common if bmap[ep]['success'] == 1 and fmap[ep]['success'] == 1]
        elif strata == 'fail':
            common = [ep for ep in common if bmap[ep]['success'] == 0 and fmap[ep]['success'] == 0]
        diffs = np.array([fmap[ep][metric] - bmap[ep][metric] for ep in common]) if common else np.array([0.0])
        per_seed[s] = (diffs, len(common))
    d_means = np.array([per_seed[s][0].mean() for s in range(1, 6)])
    grand = float(d_means.mean())
    tcrit = 2.776
    tci = (grand - tcrit * d_means.std(ddof=1) / math.sqrt(5), grand + tcrit * d_means.std(ddof=1) / math.sqrt(5))
    boots = []
    for _ in range(2000):
        sd = rng.choice([1, 2, 3, 4, 5], size=5)
        ms_ = []
        for s in sd:
            d, n = per_seed[s]
            ms_.append(d[rng.integers(0, len(d), size=len(d))].mean())
        boots.append(np.mean(ms_))
    bci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    n_pairs = {s: per_seed[s][1] for s in range(1, 6)}
    # 绝对水平
    def absmean(m):
        vals = []
        for s in range(1, 6):
            eps_ = by[(m, s)]
            if strata == 'all':
                sel = list(eps_.values())
            else:
                tgt = 1 if strata == 'succ' else 0
                sel = [e for e in eps_.values() if e['success'] == tgt]
            vals.append(np.mean([e[metric] for e in sel]) if sel else float('nan'))
        return float(np.nanmean(vals))
    return {"metric": metric, "strata": strata, "baseline": absmean('baseline'),
            "ffp": absmean('fixed_force_penalty'), "diff": grand,
            "t_CI": [round(tci[0], 3), round(tci[1], 3)], "boot_CI": [round(bci[0], 3), round(bci[1], 3)],
            "n_pairs_per_seed": n_pairs}

# ===== 诊断1：成功分层 =====
strat_rows = []
for metric in ["oe_ms_peak", "oe_sum_peak", "oe_fti", "oe_steps"]:
    for strata in ["all", "succ", "fail"]:
        st = paired_stats(metric, strata)
        strat_rows.append(st)
        print("[strat]", metric, strata, "diff=", round(st['diff'], 3), st['t_CI'], st['boot_CI'], flush=True)
with open("success_stratified_objpeg_2026-12-02.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["metric", "strata", "baseline", "ffp", "diff", "t_CI_lo", "t_CI_hi", "boot_CI_lo", "boot_CI_hi", "n_pairs_per_seed"])
    for st in strat_rows:
        w.writerow([st["metric"], st["strata"], round(st["baseline"], 3), round(st["ffp"], 3),
                    round(st["diff"], 3), *st["t_CI"], *st["boot_CI"], json.dumps(st["n_pairs_per_seed"])])
json.dump(strat_rows, open("success_stratified_objpeg_2026-12-02.json", "w"), ensure_ascii=False, indent=2)

# ===== 诊断2：gripper×environment 高能碰撞 =====
base_ge_peaks = np.array([e["ge_peak"] for e in episodes if e['method'] == 'baseline'])
ge_p95 = float(np.percentile(base_ge_peaks, 95))
ge_p99 = float(np.percentile(base_ge_peaks, 99))
ge_rate = {}
for m in ['baseline', 'fixed_force_penalty']:
    sel = [e for e in episodes if e['method'] == m]
    ge_rate[m] = {
        "n": len(sel),
        "any_collision_rate": float(np.mean([e["ge_flag"] for e in sel])),
        "peak_median": float(np.median([e["ge_peak"] for e in sel])),
        "peak_p95": float(np.percentile([e["ge_peak"] for e in sel], 95)),
        "peak_max": float(np.max([e["ge_peak"] for e in sel])),
        "fti_mean": float(np.mean([e["ge_fti"] for e in sel])),
        "rate_gt_base_p95": float(np.mean([e["ge_peak"] > ge_p95 for e in sel])),
        "rate_gt_base_p99": float(np.mean([e["ge_peak"] > ge_p99 for e in sel])),
    }
ge_paired = {mm: paired_stats(mm) for mm in ["ge_flag", "ge_peak", "ge_fti"]}
for mm, st in ge_paired.items():
    print("[ge]", mm, "diff=", round(st['diff'], 4), st['t_CI'], st['boot_CI'], flush=True)

pairs_list = []
for (g1, g2), v in sorted(ge_pairs.items(), key=lambda kv: -max(kv[1]["forces"])):
    arr = np.asarray(v["forces"])
    pairs_list.append({"geom1": g1, "geom2": g2, "n_episodes": len(v["eps"]), "n_steps": v["steps"],
                       "median": round(float(np.median(arr)), 3), "p95": round(float(np.percentile(arr, 95)), 3),
                       "max": round(float(arr.max()), 3)})
json.dump({"baseline_episode_peak_p95": ge_p95, "baseline_episode_peak_p99": ge_p99,
           "rates": ge_rate, "paired": {k: v for k, v in ge_paired.items()}, "pairs": pairs_list},
          open("gripenv_collision_stats.json", "w"), ensure_ascii=False, indent=2, default=str)

# ===== catastrophic_collision_diagnostic.md =====
L = []
L.append("# catastrophic_collision_diagnostic.md — gripper×environment 高能碰撞诊断\n")
L.append("日期：2026-12-03 ｜ 数据：正式重评 2000 episodes 逐接触原始数据（离线后处理）")
L.append("\n定义：gripper×environment = gripper0* geom × {peg（无名装配结构）, table_collision, floor, mount0_*, robot0_*} 的接触。**不混入 object×peg 主安全指标**（主指标只含 SquareNut×peg）。\n")
L.append(f"\nbaseline episode 峰值分布参考：p95={ge_p95:.1f}N, p99={ge_p99:.1f}N\n")
L.append("\n## 1. 两方法总体发生率\n")
L.append("| 方法 | n | 任一碰撞 episode 率 | 峰值中位 | 峰值p95 | 峰值max | FTI 均值 | >base p95 比例 | >base p99 比例 |")
L.append("|---|---|---|---|---|---|---|---|---|")
for m in ['baseline', 'fixed_force_penalty']:
    v = ge_rate[m]
    L.append(f"| {m} | {v['n']} | {v['any_collision_rate']:.3f} | {v['peak_median']:.1f} | {v['peak_p95']:.1f} | {v['peak_max']:.1f} | {v['fti_mean']:.2f} | {v['rate_gt_base_p95']:.3f} | {v['rate_gt_base_p99']:.3f} |")
L.append("\n## 2. 逐 seed 配对差（ffp − baseline）\n")
L.append("| 指标 | diff | seed t 95%CI | 分层 boot 95%CI |")
L.append("|---|---|---|---|")
for mm in ["ge_flag", "ge_peak", "ge_fti"]:
    st = ge_paired[mm]
    L.append(f"| {mm} | {st['diff']:+.4f} | [{st['t_CI'][0]:+.2f}, {st['t_CI'][1]:+.2f}] | [{st['boot_CI'][0]:+.2f}, {st['boot_CI'][1]:+.2f}] |")
L.append("\n## 3. 发生的 geom pair（按 max 降序）\n")
L.append("| geom1 | geom2 | episodes | steps | median | p95 | max |")
L.append("|---|---|---|---|---|---|---|")
for p in pairs_list:
    L.append(f"| {p['geom1']} | {p['geom2']} | {p['n_episodes']} | {p['n_steps']} | {p['median']} | {p['p95']} | {p['max']} |")
L.append("\n## 4. 解读约束\n")
L.append("- 这些碰撞是夹爪撞击装配结构/桌面/机械臂自身的**独立失效模式**，与 obj×peg 插入接触无关；")
L.append("- 即使未来某方法降低插入力，若此类碰撞增加，也不得宣称「整体更安全」；")
L.append("- 单接触 max 达 1406N（gripper0_hand × peg），量级远超 obj×peg 插入接触（max ~218N）与夹持力（max ~85N）。")
open("catastrophic_collision_diagnostic.md", "w").write("\n".join(L) + "\n")
print("[done] catastrophic_collision_diagnostic.md")
