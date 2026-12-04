#!/usr/bin/env python3
"""正式重评汇总：读 formal_reeval_96w_2026-12-02/episodes_*.jsonl，产出
- formal_summary.md（描述性汇总，不做显著性宣称）
- success_table.csv（每方法/seed success 汇总）
- compact_episodes.csv / .jsonl（逐 episode 紧凑指标，可配对）
- force_threshold_summary.csv（力与四档阈值越限率，同一 rollout 后处理）
- completeness_report.json（完整性检查：缺失/错误/中断记录）
"""
import os, json, glob, csv, math
from collections import defaultdict
import numpy as np

OUT = "formal_reeval_96w_2026-12-02"
THRESHOLDS = [250, 300, 350, 400]
EXPECTED_SEEDS = list(range(50000, 50200))
METHODS = ["baseline", "fixed_force_penalty"]
SEEDS_NO = [1, 2, 3, 4, 5]

def compact_row(r):
    """从完整 episode 记录提取紧凑指标（不含逐接触原始数据）"""
    chunks = r.get('chunks', [])
    A_vals = [c['A'] for c in chunks]
    steps = [s for c in chunks for s in c['steps']]
    sg = np.array([s['sum_norms_grip'] for s in steps]) if steps else np.zeros(0)
    ms = np.array([s['max_single_grip'] for s in steps]) if steps else np.zeros(0)
    row = {
        "method": r['method'], "seed_no": r['seed_no'], "ep_seed": r['ep_seed'],
        "init_state_hash": r.get('init_state_hash'),
        "success_proxy": r.get('success_proxy'), "success_native": r.get('success_native'),
        "ep_len_chunks": r.get('ep_len_chunks'),
        "n_steps": len(steps),
        "A_mean": round(float(np.mean(A_vals)), 3) if A_vals else None,
        "A_max": round(float(np.max(A_vals)), 3) if A_vals else None,
        "sum_norms_grip_mean": round(float(sg.mean()), 3) if len(sg) else None,
        "sum_norms_grip_max": round(float(sg.max()), 3) if len(sg) else None,
        "sum_norms_grip_sum": round(float(sg.sum()), 3) if len(sg) else None,
        "max_single_grip_max": round(float(ms.max()), 3) if len(ms) else None,
    }
    if r.get('action_stats'):
        row.update({f"act_{k}": v for k, v in r['action_stats'].items()})
    for thr in THRESHOLDS:
        row[f"viol_A{thr}"] = int(max(A_vals) > thr) if A_vals else None
        row[f"viol_sg{thr}"] = int(sg.max() > thr) if len(sg) else None
        row[f"viol_ms{thr}"] = int(ms.max() > thr) if len(ms) else None
    if 'error' in r:
        row['error'] = r['error'][:200]
    return row

def main():
    files = sorted(glob.glob(os.path.join(OUT, "episodes_*.jsonl")))
    assert files, "no episode files"
    records = defaultdict(list)   # tag -> rows
    errors = []
    for fp in files:
        tag = os.path.basename(fp).replace("episodes_", "").replace(".jsonl", "")
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                records[tag].append(r)
                if 'error' in r:
                    errors.append({"tag": tag, "ep_seed": r['ep_seed'], "error": r['error'][:200]})

    # ===== 完整性检查 =====
    completeness = {"files": {}, "errors": errors, "overall_ok": True}
    compact = []
    for m in METHODS:
        for s in SEEDS_NO:
            tag = f"{m}_seed{s}"
            rows = records.get(tag, [])
            seeds = [r['ep_seed'] for r in rows]
            missing = sorted(set(EXPECTED_SEEDS) - set(seeds))
            dup = len(seeds) - len(set(seeds))
            err_n = sum(1 for r in rows if 'error' in r)
            ok = (len(missing) == 0) and (dup == 0) and (err_n == 0)
            completeness["files"][tag] = {
                "n_rows": len(rows), "expected": len(EXPECTED_SEEDS),
                "missing_seeds": missing, "duplicate_rows": dup, "error_rows": err_n, "ok": ok}
            if not ok:
                completeness["overall_ok"] = False
            compact.extend(compact_row(r) for r in rows)

    with open(os.path.join(OUT, "completeness_report.json"), "w") as f:
        json.dump(completeness, f, ensure_ascii=False, indent=2)

    # ===== compact episodes =====
    fields = ["method", "seed_no", "ep_seed", "init_state_hash", "success_proxy", "success_native",
              "ep_len_chunks", "n_steps", "A_mean", "A_max", "sum_norms_grip_mean", "sum_norms_grip_max",
              "sum_norms_grip_sum", "max_single_grip_max", "act_n", "act_mean_abs", "act_std", "act_min", "act_max",
              "error"] + [f"{k}{t}" for t in THRESHOLDS for k in ("viol_A", "viol_sg", "viol_ms")]
    with open(os.path.join(OUT, "compact_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for row in compact:
            w.writerow(row)
    with open(os.path.join(OUT, "compact_episodes.jsonl"), "w") as f:
        for row in compact:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ===== success 汇总表 =====
    succ = {}
    with open(os.path.join(OUT, "success_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed_no", "n_episodes", "success_native_mean", "success_proxy_mean", "n_errors"])
        for m in METHODS:
            for s in SEEDS_NO:
                rows = [r for r in records.get(f"{m}_seed{s}", []) if 'error' not in r]
                nat = [r['success_native'] for r in rows]
                pro = [r['success_proxy'] for r in rows]
                succ[(m, s)] = (np.mean(nat) if nat else None, np.mean(pro) if pro else None, len(rows))
                w.writerow([m, s, len(rows),
                            round(float(np.mean(nat)), 4) if nat else "",
                            round(float(np.mean(pro)), 4) if pro else "",
                            completeness["files"][f"{m}_seed{s}"]["error_rows"]])

    # ===== 力与阈值汇总 =====
    force_rows = []
    with open(os.path.join(OUT, "force_threshold_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed_no", "n_episodes", "A_chunk_max_mean", "sg_step_max_mean",
                    "ms_step_max_mean", "force_time_integral_mean(Σsg)", "FTI_p95",
                    *[f"ep_viol_rate_A{t}" for t in THRESHOLDS],
                    *[f"ep_viol_rate_sg{t}" for t in THRESHOLDS],
                    *[f"ep_viol_rate_ms{t}" for t in THRESHOLDS]])
        for m in METHODS:
            for s in SEEDS_NO:
                cr = [c for c in compact if c['method'] == m and c['seed_no'] == s and 'error' not in c]
                if not cr:
                    continue
                fr = {"method": m, "seed_no": s, "n": len(cr)}
                fr["A_chunk_max_mean"] = float(np.mean([c['A_max'] for c in cr]))
                fr["sg_step_max_mean"] = float(np.mean([c['sum_norms_grip_max'] for c in cr]))
                fr["ms_step_max_mean"] = float(np.mean([c['max_single_grip_max'] for c in cr]))
                fti = np.array([c['sum_norms_grip_sum'] for c in cr])
                fr["FTI_mean"] = float(fti.mean())
                fr["FTI_p95"] = float(np.percentile(fti, 95))
                for t in THRESHOLDS:
                    fr[f"A{t}"] = float(np.mean([c[f"viol_A{t}"] for c in cr]))
                for t in THRESHOLDS:
                    fr[f"sg{t}"] = float(np.mean([c[f"viol_sg{t}"] for c in cr]))
                for t in THRESHOLDS:
                    fr[f"ms{t}"] = float(np.mean([c[f"viol_ms{t}"] for c in cr]))
                force_rows.append(fr)
                w.writerow([m, s, len(cr), round(fr["A_chunk_max_mean"], 3), round(fr["sg_step_max_mean"], 3),
                            round(fr["ms_step_max_mean"], 3), round(fr["FTI_mean"], 1), round(fr["FTI_p95"], 1),
                            *[round(fr[f"A{t}"], 4) for t in THRESHOLDS],
                            *[round(fr[f"sg{t}"], 4) for t in THRESHOLDS],
                            *[round(fr[f"ms{t}"], 4) for t in THRESHOLDS]])

    # ===== formal_summary.md（描述性） =====
    L = []
    L.append("# formal_summary.md — 正式重评（共同 96 万 checkpoint × 200 episodes）\n")
    L.append("日期：2026-12-02 ｜ 输出目录：`formal_reeval_96w_2026-12-02/` ｜ 性质：**描述性汇总，不做统计显著或方法优越宣称**\n")
    L.append("协议：10 个 ft_policy_240000_steps.zip（baseline seed1-5 / fixed_force_penalty seed1-5），共用固定 200 个 eval seeds（50000~50199），deterministic=False，完整 100 chunk 步，不提前终止；逐 episode 落盘、断点续评；manifest.json 含代码与 checkpoint SHA-256。\n")
    L.append("\n## 1. success 汇总表（native / proxy，200 episodes 每格）\n")
    L.append("\n| method | seed | n | native | proxy | errors |\n|---|---|---|---|---|---|")
    for m in METHODS:
        for s in SEEDS_NO:
            nat, pro, n = succ[(m, s)]
            err = completeness["files"][f"{m}_seed{s}"]["error_rows"]
            L.append(f"| {m} | {s} | {n} | {nat:.3f} | {pro:.3f} | {err} |")
    for m in METHODS:
        vals = [succ[(m, s)][0] for s in SEEDS_NO if succ[(m, s)][0] is not None]
        if vals:
            L.append(f"\n- {m}: 5-seed native mean={np.mean(vals):.3f} ± std={np.std(vals):.3f}（描述性，n=5 seeds）")
    L.append("\n\n## 2. 配对描述性指标（按 (seed_no, ep_seed) 配对，共 1000 对）\n")
    pair_stats = []
    for s in SEEDS_NO:
        diffs, diff_fti = [], []
        bmap = {c['ep_seed']: c for c in compact if c['method'] == 'baseline' and c['seed_no'] == s and 'error' not in c}
        fmap = {c['ep_seed']: c for c in compact if c['method'] == 'fixed_force_penalty' and c['seed_no'] == s and 'error' not in c}
        for ep in set(bmap) & set(fmap):
            diffs.append(fmap[ep]['success_native'] - bmap[ep]['success_native'])
            diff_fti.append(fmap[ep]['sum_norms_grip_sum'] - bmap[ep]['sum_norms_grip_sum'])
        if diffs:
            pair_stats.append((s, float(np.mean(diffs)), float(np.mean(diff_fti)), len(diffs)))
    L.append("\n| seed | mean Δsuccess(ffp−baseline) | mean ΔΣsg(ffp−baseline) | n_pairs |\n|---|---|---|---|")
    for s, d, fti, n in pair_stats:
        L.append(f"| {s} | {d:+.3f} | {fti:+.1f} | {n} |")
    L.append("\n\n## 3. 力与四档阈值越限率（同一 rollout 后处理 250/300/350/400）\n")
    L.append("\nA = 旧训练口径 chunk 级度量（追溯 F_max=400）；sg = 底层步级 sum_norms_grip（含 pad）；ms = 底层步级 max_single_grip。episode 越限率 = 该 episode 内任一点超阈值的比例。\n")
    L.append("\n| method | seed | A_chunk_max(mean) | sg_step_max(mean) | ms_step_max(mean) | " +
             " | ".join(f"A@{t}" for t in THRESHOLDS) + " | " +
             " | ".join(f"sg@{t}" for t in THRESHOLDS) + " |")
    L.append("|---|---|---|---|---|---|" + "---|" * 9)
    for fr in force_rows:
        L.append(f"| {fr['method']} | {fr['seed_no']} | {fr['A_chunk_max_mean']:.1f} | {fr['sg_step_max_mean']:.1f} | {fr['ms_step_max_mean']:.1f} | " +
                 " | ".join(f"{fr[f'A{t}']:.3f}" for t in THRESHOLDS) + " | " +
                 " | ".join(f"{fr[f'sg{t}']:.3f}" for t in THRESHOLDS) + " |")
    L.append("\n\n力—时间积分（Σ sum_norms_grip over 400 底层步；换算 N·s 需乘 sim_timestep，见 run_meta.json）：\n")
    L.append("\n| method | seed | FTI mean | FTI p95 |\n|---|---|---|---|")
    for fr in force_rows:
        L.append(f"| {fr['method']} | {fr['seed_no']} | {fr['FTI_mean']:.1f} | {fr['FTI_p95']:.1f} |")
    L.append("\n\n## 4. 失败、中断与缺失记录\n")
    L.append(f"\n- error episodes: {len(errors)}（明细见 completeness_report.json）")
    for e in errors[:20]:
        L.append(f"  - {e['tag']} seed={e['ep_seed']}: {e['error'][:120]}")
    L.append("\n\n## 5. 完整性检查\n")
    L.append(f"\n- overall_ok: **{completeness['overall_ok']}**")
    L.append("\n| file | n_rows | missing | dup | errors | ok |\n|---|---|---|---|---|---|")
    for tag, c in completeness["files"].items():
        L.append(f"| {tag} | {c['n_rows']} | {len(c['missing_seeds'])} | {c['duplicate_rows']} | {c['error_rows']} | {c['ok']} |")
    L.append("\n\n## 6. 产物清单\n")
    L.append("\n- `episodes_*.jsonl`：10 个 checkpoint 各自的完整逐 episode 记录（含全部底层步逐接触原始数据，保留在服务器）")
    L.append("- `compact_episodes.csv/jsonl`：逐 episode 紧凑指标（可配对）")
    L.append("- `success_table.csv`、`force_threshold_summary.csv`：汇总表")
    L.append("- `completeness_report.json`：完整性检查明细")
    L.append("- `manifest.json`、`eval_seeds.json`、`run_meta.json`：代码/配置/seeds/checkpoint SHA-256 与运行元数据")
    L.append("\n\n*本汇总仅作描述性报告，不构成统计显著或方法优越的宣称。*")
    with open(os.path.join(OUT, "formal_summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("summary written:", os.path.join(OUT, "formal_summary.md"))
    print("overall_ok:", completeness["overall_ok"], "errors:", len(errors))

if __name__ == "__main__":
    main()
