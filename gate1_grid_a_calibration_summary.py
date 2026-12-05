#!/usr/bin/env python3
"""Gate 1 A calibration 汇总（指挥部预注册口径，判定写死）：
seed2/3/4/5 各自 baseline 臂 × eval seeds 50000–50049（50 eps，+10mm offset），
success 点估计 = 50 eps success_native 均值。
判定：四个 seed 的 baseline success 全部落在 [0.3, 0.8] → calibration 合格；任一超出 → 不合格。
产物：{outdir}/calibration_summary.json + 打印。
"""
import os, json, sys

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "gate1_grid_a_2026-12-05"
SEEDS = [2, 3, 4, 5]
EVAL_SEEDS = list(range(50000, 50050))
LO, HI = 0.3, 0.8   # 预注册判定区间（写死）

summary = {"outdir": OUTDIR, "eval_seeds": f"{EVAL_SEEDS[0]}-{EVAL_SEEDS[-1]}",
           "offset": "+10mm", "arm": "baseline", "bounds": [LO, HI], "per_seed": {}}
all_pass = True
for s in SEEDS:
    fp = os.path.join(OUTDIR, f"episodes_s{s}_baseline.jsonl")
    rows = {}
    if os.path.exists(fp):
        for line in open(fp):
            try:
                r = json.loads(line)
                if "error" not in r:
                    rows[r["ep_seed"]] = r
            except Exception:
                pass
    n_expected = len(EVAL_SEEDS)
    seeds_missing = sorted(set(EVAL_SEEDS) - set(rows))
    succ = [rows[k]["success_native"] for k in sorted(rows)]
    mean_succ = sum(succ) / len(succ) if succ else None
    in_bounds = mean_succ is not None and LO <= mean_succ <= HI
    if not in_bounds:
        all_pass = False
    summary["per_seed"][f"seed{s}"] = {
        "n_eps": len(succ), "n_expected": n_expected, "missing_seeds": seeds_missing,
        "success_mean": round(mean_succ, 4) if mean_succ is not None else None,
        "in_bounds": in_bounds,
    }
summary["calibration_pass"] = all_pass
with open(os.path.join(OUTDIR, "calibration_summary.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"[write] {OUTDIR}/calibration_summary.json")
for s in SEEDS:
    d = summary["per_seed"][f"seed{s}"]
    flag = "OK" if d["in_bounds"] else "FAIL"
    print(f"  seed{s}: success={d['success_mean']} ({d['n_eps']}/{d['n_expected']} eps) [{flag}]")
print(f"判定（写死区间 [{LO}, {HI}]）：{'calibration 合格' if all_pass else 'calibration 不合格'}")
sys.exit(0 if all_pass else 1)
