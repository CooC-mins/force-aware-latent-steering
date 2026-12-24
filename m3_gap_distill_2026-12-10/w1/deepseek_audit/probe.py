#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：查看各 run 各臂 jsonl 的首条记录字段、行数、ep_seed 范围。只读。"""
import os, json, glob

M3 = "m3_gap_distill_2026-12-10"
M2EVAL = "m2_steer_comply_2026-12-09/eval"
ARMS = ["baseline", "stop21", "damp21", "adm15", "blind_steer", "steer_comply"]

def fn(arm):
    return f"episodes_{arm}.jsonl" if arm in ("blind_steer", "steer_comply") else f"episodes_s1_{arm}.jsonl"

targets = [
    ("7101", M2EVAL),
    ("7202", os.path.join(M3, "w1", "eval_s7202")),
    ("7303", os.path.join(M3, "w1", "eval_s7303")),
    ("7404", os.path.join(M3, "w1", "eval_s7404")),
]
out = []
for name, d in targets:
    out.append(f"### run {name}  dir={d}")
    for arm in ARMS:
        p = os.path.join(d, fn(arm))
        if not os.path.exists(p):
            out.append(f"  {arm}: MISSING")
            continue
        seeds = []
        nlines = 0
        first = None
        for line in open(p):
            if not line.strip():
                continue
            nlines += 1
            r = json.loads(line)
            if first is None:
                first = r
            if "ep_seed" in r:
                seeds.append(r["ep_seed"])
        out.append(f"  {arm}: lines={nlines} uniq_seeds={len(set(seeds))} "
                   f"range=[{min(seeds) if seeds else '-'},{max(seeds) if seeds else '-'}]")
        if first is not None:
            out.append(f"      fields={sorted(first.keys())}")
open(os.path.join(M3, "w1", "deepseek_audit", "probe_out.txt"), "w").write("\n".join(out))
print("done")
