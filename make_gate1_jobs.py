#!/usr/bin/env python3
"""生成 Gate1 v2 两阶段 jobs JSON（执行单 06 §二/§三）。"""
import json, os

SEEDS = list(range(50000, 50100))
OUT = "gate1_2026-12-03"
os.makedirs(OUT, exist_ok=True)

# Phase A：+10mm 紧条件；baseline 重跑（带首次成功记录）+ Damp/Stop@{5,10,21} + 2 positive control
condA = {"name": "offset_x_+10mm", "dx": 0.01, "dy": 0.0, "stiff": 1.0}
armsA = [{"arm": "baseline", "filter": None, "threshold": None, "tag": "pilot_v2_baseline"}]
for f, name in [("damp", "ForceDamp"), ("stop", "ForceStop")]:
    for t in [5.0, 10.0, 21.0]:
        armsA.append({"arm": name, "filter": f, "threshold": t, "tag": f"pilot_v2_{name}_T{int(t)}"})
armsA.append({"arm": "ContactFreeze", "filter": "freeze", "threshold": None, "tag": "pilot_v2_ContactFreeze"})
armsA.append({"arm": "ContactDampHalf", "filter": "damp_half", "threshold": None, "tag": "pilot_v2_ContactDampHalf"})
phaseA = [{"condition": condA, "arms": armsA, "seeds": SEEDS}]
json.dump(phaseA, open(f"{OUT}/jobs_phaseA.json", "w"), ensure_ascii=False, indent=2)

# Phase B：更紧条件网格（执行单 §三预规定），每条件 baseline + ContactFreeze ×100
phaseB = []
for name, dx, dy, stiff in [
    ("offset_x_+15mm", 0.015, 0.0, 1.0),
    ("offset_x_+20mm", 0.02, 0.0, 1.0),
    ("offset_x_+10mm_stiffx2", 0.01, 0.0, 2.0),
    ("offset_x_+10mm_stiffx4", 0.01, 0.0, 4.0),
]:
    arms = [{"arm": "baseline", "filter": None, "threshold": None,
             "tag": f"pilot_v2_baseline_{name.replace('offset_','').replace('_stiff','s').replace('mm','')}"},
            {"arm": "ContactFreeze", "filter": "freeze", "threshold": None,
             "tag": f"pilot_v2_ContactFreeze_{name.replace('offset_','').replace('_stiff','s').replace('mm','')}"}]
    phaseB.append({"condition": {"name": name, "dx": dx, "dy": dy, "stiff": stiff},
                   "arms": arms, "seeds": SEEDS})
json.dump(phaseB, open(f"{OUT}/jobs_phaseB.json", "w"), ensure_ascii=False, indent=2)
print("phaseA arms:", len(armsA), "× 100 eps =", 100 * len(armsA))
print("phaseB:", len(phaseB), "conditions × 2 arms × 100 eps =", 100 * 2 * len(phaseB))
