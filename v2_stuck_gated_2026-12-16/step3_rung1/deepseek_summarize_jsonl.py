#!/usr/bin/env python3
import json, glob, os

for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "step3_*.jsonl"))):
    fn = os.path.basename(f)
    if "_smoke" in fn:
        continue
    print("===", fn, "===")
    n = 0
    stats = {}
    for line in open(f):
        r = json.loads(line)
        n += 1
        arm = r["arm"]
        st = stats.setdefault(arm, {"succ": 0, "fail": 0, "latch": 0, "macro": 0,
                                    "brk": 0, "wa": 0, "wa_notnone": 0})
        if r["outcome"] == "success":
            st["succ"] += 1
        else:
            st["fail"] += 1
        if r.get("latch_chunk") is not None:
            st["latch"] += 1
        if r.get("macro_used"):
            st["macro"] += 1
        if r.get("breaker_fired"):
            st["brk"] += 1
        for k in ("dp_intervened_steps", "macro_intervened_steps", "intervened_steps"):
            if r.get(k) is not None:
                st.setdefault("num_fields", set()).add(k)
    for arm, st in stats.items():
        print(f"  {arm}: {st}")
    if n == 0:
        print("  (empty)")
