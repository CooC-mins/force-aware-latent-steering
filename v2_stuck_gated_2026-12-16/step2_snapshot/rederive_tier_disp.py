#!/usr/bin/env python3
"""CL-001 副作用处置：题库 latch_tier 按 disp 口径重推（DeepSeek V3 条件④）。

不改动 stuck_snapshots_merged.pkl（append-only）；输出 sidecar 标签文件。
重推规则（与 disp 口径 StuckDetector 对齐）：
  - chunk_idx >= 80 → C_catchall（无条件）
  - 60 <= chunk_idx < 80 → B_timeout_contact（锁存点有接触证据）
  - c >= 18 且 hist_buffer 末 3 chunk 均力 >= 8N 且均位移 <= 0.2mm/step → A_early
  - 其余 → no_latch_here（disp 口径下该局此 chunk 不会锁存，会更晚落入 B/C）
hist_buffer 通道口径：[w3/25N, tau3/1.5N·m, dp3/0.02m, c_act]（采集脚本 meta 注释）。
"""
import pickle, json
import numpy as np
from collections import Counter

SRC = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step2_snapshot/stuck_snapshots_merged.pkl"
OUT = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step2_snapshot/tier_rederive_disp.jsonl"
SUM = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step2_snapshot/tier_rederive_summary.json"


def disp_tier(meta):
    c = meta["chunk_idx"]
    H = np.array(meta["hist_buffer"])
    f = np.linalg.norm(H[:, 0:3] * 25.0, axis=1)
    disp = np.linalg.norm(H[:, 6:9] * 0.02, axis=1) / 4 * 1000
    w3f, w3d = f[-3:], disp[-3:]
    a_fires = bool(c >= 18 and len(w3f) >= 3 and w3f.mean() >= 8.0 and w3d.mean() <= 0.2)
    if c >= 80:
        return "C_catchall", a_fires
    if c >= 60:
        return "B_timeout_contact", a_fires
    if a_fires:
        return "A_early", True
    return "no_latch_here", False


def main():
    snaps = pickle.load(open(SRC, "rb"))
    cross = Counter()
    with open(OUT, "w") as f:
        for s in snaps:
            m = s["meta"]
            zt = m["latch_tier"]
            dt, a_fires = disp_tier(m)
            cross[(zt, dt)] += 1
            f.write(json.dumps(dict(
                ep_seed=int(m["ep_seed"]), policy_seed=int(m["policy_seed"]),
                chunk_idx=int(m["chunk_idx"]), derived_seed=int(m["derived_seed"]),
                z_tier=zt, disp_tier_at_latch=dt, disp_a_would_fire=a_fires)) + "\n")
    summary = {
        "n_snapshots": len(snaps),
        "cross_table": {f"{z}|{d}": n for (z, d), n in sorted(cross.items())},
        "note": "disp_tier_at_latch=no_latch_here 表示 disp 口径下该局此 chunk 不锁存"
                "（会更晚落入 B/C）；快照物理状态不受影响，仅标签语义变更。",
    }
    with open(SUM, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary["cross_table"], indent=1))
    print("->", OUT)
    print("->", SUM)


if __name__ == "__main__":
    main()
