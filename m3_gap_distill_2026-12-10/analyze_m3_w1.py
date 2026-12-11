#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_m3_w1.py — M3 W1 run 层级统计（预注册 §2）。

5 runs：7101（M2 pilot，eval seeds 80100–80199）+ 7202/7303/7404/7505
（eval blocks 80200/80300/80400/80499… 见预注册 §4）。
外层重采样单位 = 训练 run（n=5）；内层 = 每 run 的 100 配对 eval seeds。
不设行为门、不重开 D3、不改判 M2；只报告 run 级 mean/CI 与逐 run 六门指标。
"""
import os, json, glob
import numpy as np

M2EVAL = "m2_steer_comply_2026-12-09/eval"
M3DIR = "m3_gap_distill_2026-12-10"
RUNS = [
    {"train_seed": 7101, "block": (80100, 80199), "dir": M2EVAL,
     "ckpt_dir": "m2_steer_comply_2026-12-09"},
    {"train_seed": 7202, "block": (80200, 80299), "dir": os.path.join(M3DIR, "w1", "eval_s7202"),
     "ckpt_dir": os.path.join(M3DIR, "w1", "s7202")},
    {"train_seed": 7303, "block": (80300, 80399), "dir": os.path.join(M3DIR, "w1", "eval_s7303"),
     "ckpt_dir": os.path.join(M3DIR, "w1", "s7303")},
    {"train_seed": 7404, "block": (80400, 80499), "dir": os.path.join(M3DIR, "w1", "eval_s7404"),
     "ckpt_dir": os.path.join(M3DIR, "w1", "s7404")},
    {"train_seed": 7505, "block": (80500, 80599), "dir": os.path.join(M3DIR, "w1", "eval_s7505"),
     "ckpt_dir": os.path.join(M3DIR, "w1", "s7505")},
]
ARMS = ["baseline", "stop21", "damp21", "adm15", "blind_steer", "steer_comply"]
BOOT = 10000
RNG = np.random.default_rng(20261210)


def load(path):
    recs = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            recs[r["ep_seed"]] = r
    return recs


def run_metrics(run):
    seeds = list(range(run["block"][0], run["block"][1] + 1))
    d = {}
    for arm in ARMS:
        fn = f"episodes_{arm}.jsonl" if arm in ("blind_steer", "steer_comply") \
            else f"episodes_s1_{arm}.jsonl"
        recs = load(os.path.join(run["dir"], fn))
        assert sorted(recs.keys()) == seeds, f"{run['train_seed']}/{arm}: coverage"
        d[arm] = recs
    m = {"train_seed": run["train_seed"], "seeds": [run["block"][0], run["block"][1]]}
    # 剂量协变量（同事审核第1条：episodes_done 逐 run 不同，必须显式报告）
    for arm in ("steer_comply", "blind_steer"):
        sp = os.path.join(run["ckpt_dir"], f"train_summary_{arm}.json")
        s = json.load(open(sp))
        m[f"episodes_done_{arm}"] = s["episodes_done"]
        m[f"stop_reason_{arm}"] = s["stop_reason"]
    for arm in ARMS:
        m[f"succ_{arm}"] = float(np.mean([float(d[arm][s]["success"]) for s in seeds]))
        m[f"oe_fti_{arm}"] = float(np.mean([d[arm][s]["oe_fti"] for s in seeds]))
        m[f"oe_peak_{arm}"] = float(np.mean([d[arm][s]["oe_ms_peak"] for s in seeds]))
    for ref in ["adm15", "stop21", "baseline", "blind_steer"]:
        m[f"d_succ_sc_minus_{ref}"] = float(np.mean(
            [float(d["steer_comply"][s]["success"]) - float(d[ref][s]["success"]) for s in seeds]))
    for ref in ["baseline", "blind_steer"]:
        m[f"d_fti_sc_minus_{ref}"] = float(np.mean(
            [d["steer_comply"][s]["oe_fti"] - d[ref][s]["oe_fti"] for s in seeds]))
        m[f"d_peak_sc_minus_{ref}"] = float(np.mean(
            [d["steer_comply"][s]["oe_ms_peak"] - d[ref][s]["oe_ms_peak"] for s in seeds]))
    return m


def boot_ci_runs(vals):
    v = np.asarray(vals, dtype=float)
    n = len(v)
    idx = RNG.integers(0, n, size=(BOOT, n))
    ms = v[idx].mean(axis=1)
    return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]


def main():
    per_run = [run_metrics(r) for r in RUNS]
    keys = [k for k in per_run[0] if k not in ("train_seed", "seeds")
            and not k.startswith(("episodes_done_", "stop_reason_"))]
    run_level = {}
    for k in keys:
        vals = [m[k] for m in per_run]
        run_level[k] = {"runs": [round(v, 4) for v in vals],
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "ci95_runs": boot_ci_runs(vals)}
    out = {"created": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
           "note": "外层单位=训练run(n=5)；无行为门，不改判M2 D3=fail；CI对run重采样。"
                   "剂量声明：各run episodes_done由4h wall-clock cap决定且逐run不同（见dose字段），"
                   "run级比较无法分离seed效应与训练量效应；剂量变异~±3%为二阶因素，"
                   "主结论仅依赖跨run定性一致性。",
           "per_run": [{k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in m.items()} for m in per_run],
           "run_level": run_level}
    op = os.path.join(M3DIR, "w1", "w1_run_level_report.json")
    json.dump(out, open(op, "w"), indent=2, ensure_ascii=False)
    print(f"{'metric':28s} " + " ".join(f"s{m['train_seed']}" for m in per_run) + "   mean±std")
    for k in keys:
        rl = run_level[k]
        print(f"{k:28s} " + " ".join(f"{v:7.3f}" for v in rl["runs"]) +
              f"   {rl['mean']:+.3f}±{rl['std']:.3f} CI{rl['ci95_runs']}")
    print(f"-> {op}")


if __name__ == "__main__":
    main()
