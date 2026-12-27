#!/usr/bin/env python3
"""离线触发回放留痕（纯 CPU，零新仿真，只读 3 个历史已收官 baseline 轨迹集）。

用途：在新种子 763400–763599 任何仿真产生之前，验证 PhaseStallGate 门常量
(K_MIN=20, W=8, F_STALL=2.0N, Z_RANGE=0.015m, 无兜底) 在旧批次上的触发率与 easy 严格 I=0 保护率。
注意：离线回放只能精确给出“沿 baseline 轨迹何时触发、哪些局不触发（I=0）”，不能模拟切换后的反事实恢复率。
"""
import json
import os
from sg_core import trigger_condition_met

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = "/data/coding/dsrl/v2_stuck_gated_2026-12-16"


def replay(baseline_arms):
    n = len(baseline_arms)
    hard_n = easy_n = 0
    h_sw = e_sw_risk = e_sw_tot = i0_prot = 0
    sws = []
    for a in baseline_arms:
        ch = a["chunks"]
        succ = a["success"]
        fsc = a.get("first_succ_chunk")
        sw = None
        for ci in range(len(ch)):
            # 离线复算与在线完全一致：在 chunk 起点用已完成 ch[:ci] 判定
            if trigger_condition_met("PhaseStallGate", ci, ch[:ci], None):
                sw = ci
                break
        sws.append(sw)
        if not succ:
            hard_n += 1
            if sw is not None:
                h_sw += 1
        else:
            easy_n += 1
            if sw is not None:
                e_sw_tot += 1
                if fsc is None or sw <= fsc:
                    e_sw_risk += 1
            if sw is None or (fsc is not None and fsc < sw):
                i0_prot += 1
    return dict(
        n=n, hard_n=hard_n, easy_n=easy_n,
        hard_triggered=h_sw, easy_switched_total=e_sw_tot, easy_switched_at_or_before_fsc=e_sw_risk,
        switch_rate=round(sum(1 for x in sws if x is not None) / n, 4),
        easy_strict_i0_protected_frac=round(i0_prot / easy_n, 4) if easy_n else None,
        median_switch_ci=(float(sorted(x for x in sws if x is not None)[len([x for x in sws if x is not None]) // 2])
                          if any(x is not None for x in sws) else None),
    )


def main():
    pg_rows = [json.loads(l) for l in open(f"{V2}/phase_gate_pilot/pg_episodes.jsonl")]
    cb10 = [json.loads(l)["System-Baseline"] for l in open(f"{V2}/cbff_system_compare/cbf_compare_episodes.jsonl")]
    cb15 = [json.loads(l)["System-Baseline"] for l in open(f"{V2}/cbff_p15_system_compare/cbf_compare_episodes.jsonl")]
    out = dict(
        rule="PhaseStallGate: ci>=20 and mean f_mean(last 8)>=2.0 N and (max eef_z - min eef_z)(last 8)<=0.015 m; NO fallback timer; never uses is_success",
        note="Pure-CPU trigger replay on old frozen baseline trajectories only; closed-loop post-switch outcomes NOT simulated.",
        batches=dict(
            PG_baseline_763200_763399_nonstop_n200=replay([r["arms"]["baseline"] for r in pg_rows]),
            CBFF_SystemBaseline_761600_761849_plus10mm_n250=replay(cb10),
            CBFF_P15_SystemBaseline_762000_762249_plus15mm_n250=replay(cb15),
        ),
    )
    with open(os.path.join(HERE, "gate_design_offline_check.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out["batches"], indent=2))


if __name__ == "__main__":
    main()
