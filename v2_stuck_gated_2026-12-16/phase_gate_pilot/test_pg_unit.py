#!/usr/bin/env python3
"""phase_gate_pilot 纯 CPU 单元测试（无需 GPU/env）。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gate_core import (PG_SEED0, PG_N, POLICY_SEEDS, ARMS, CANDIDATES, assert_pg_seed, expected_ps,
                       update_switched, use_cbf_for_arm, candidate_primary_flags,
                       K_MIN_CONTACT, K_MIN_STALL, K_FALLBACK_STALL)


def ch(ci, disp=1.0, f=0.0, succ=False):
    return [ci, 1.0, disp, f, succ]


def main():
    # Group 1: seed hard guards & stratification
    for bad in [79500, 79599, 81000, 81199, PG_SEED0 - 1, PG_SEED0 + PG_N, 760001, 760900]:
        try:
            assert_pg_seed(bad)
            raise AssertionError(f"should reject {bad}")
        except ValueError:
            pass
    assert assert_pg_seed(PG_SEED0) and assert_pg_seed(PG_SEED0 + PG_N - 1)
    from collections import Counter
    cnt = Counter(expected_ps(s) for s in range(PG_SEED0, PG_SEED0 + PG_N))
    assert cnt == {ps: 40 for ps in POLICY_SEEDS}, cnt
    assert [expected_ps(PG_SEED0 + i) for i in range(5)] == [1, 2, 3, 4, 5]

    # Group 2: ContactGate & StallGate trigger thresholds, causality window, and non-reversing latch
    # ContactGate: ci<K_MIN_CONTACT must not fire even with huge force
    hist_hot = [ch(j, f=50.0) for j in range(K_MIN_CONTACT)]
    assert update_switched("ContactGate", K_MIN_CONTACT - 1, hist_hot[:-1], False) is False
    assert update_switched("ContactGate", K_MIN_CONTACT, hist_hot, False) is True
    # boundary: 2-chunk mean exactly F_CONTACT=0.8
    h_edge = [ch(K_MIN_CONTACT - 2, f=1.2), ch(K_MIN_CONTACT - 1, f=0.4)]
    assert update_switched("ContactGate", K_MIN_CONTACT, h_edge, False) is True
    h_below = [ch(K_MIN_CONTACT - 2, f=1.5), ch(K_MIN_CONTACT - 1, f=0.09)]
    assert update_switched("ContactGate", K_MIN_CONTACT, h_below, False) is False

    # StallGate: no trigger before K_MIN_STALL; stall at K_MIN_STALL; fallback at K_FALLBACK_STALL
    h_stall = [ch(K_MIN_STALL - j, disp=0.3, f=3.0) for j in range(3)][::-1]
    assert update_switched("StallGate", K_MIN_STALL - 1, h_stall, False) is False
    assert update_switched("StallGate", K_MIN_STALL, h_stall, False) is True
    h_high_disp = [ch(K_MIN_STALL - j, disp=0.9, f=5.0) for j in range(3)]
    assert update_switched("StallGate", K_MIN_STALL, h_high_disp, False) is False
    h_low_f = [ch(K_MIN_STALL - j, disp=0.1, f=1.0) for j in range(3)]
    assert update_switched("StallGate", K_MIN_STALL, h_low_f, False) is False
    assert update_switched("StallGate", K_FALLBACK_STALL, h_low_f, False) is True
    # latch non-reversal and reference arms never latch
    assert update_switched("StallGate", K_MIN_STALL + 5, h_low_f, True) is True
    for ref in ("baseline", "CBF_t0"):
        assert update_switched(ref, 80, hist_hot, False) is False
        assert use_cbf_for_arm(ref, False) == (ref == "CBF_t0")
    assert use_cbf_for_arm("ContactGate", True) is True and use_cbf_for_arm("StallGate", False) is False
    # smoke-only options
    assert update_switched("ContactGate", 50, hist_hot, False, {"disable_switch": True}) is False
    assert update_switched("ContactGate", 5, [], False, {"force_trigger_ci": 5}) is True
    assert update_switched("StallGate", 4, [], False, {"force_trigger_ci": 5}) is False

    # Group 3: candidate_primary_flags boundary semantics
    f_ok = candidate_primary_flags([0.01, 0.12], 0.95, [0.03, 0.2], [-8.0, -1.0], [-0.5, 0.3])
    assert f_ok["pass_primary_pareto"] and f_ok["fti_sig_vs_base"] and f_ok["ms_ni_ok_vs_base"]
    f_no_ci = candidate_primary_flags([0.0, 0.12], 0.96, [0.03, 0.2], [-8.0, -1.0], [-0.5, 0.6])
    assert not f_no_ci["step1_succ_vs_base"] and not f_no_ci["pass_primary_pareto"]
    assert not f_no_ci["ms_ni_ok_vs_base"]  # 0.6 >= 0.5
    f_easy_fail = candidate_primary_flags([0.01, 0.12], 0.939, [0.03, 0.2], [0.0, 2.0], [-0.5, 0.1])
    assert f_easy_fail["step1_succ_vs_base"] and not f_easy_fail["step2_easy_vs_cbf_and_floor"] and not f_easy_fail["pass_primary_pareto"]
    f_easy_ci0 = candidate_primary_flags([0.01, 0.12], 0.95, [0.0, 0.2], [-8.0, -1.0], [-0.5, 0.1])
    assert not f_easy_ci0["pass_primary_pareto"]

    print("ALL PG UNIT TESTS PASS (3/3 groups)")


if __name__ == "__main__":
    main()
