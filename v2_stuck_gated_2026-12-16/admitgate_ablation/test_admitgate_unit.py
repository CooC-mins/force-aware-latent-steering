#!/usr/bin/env python3
"""纯 CPU 单测：seed 守卫、ps 平衡、执行模式映射与主门函数。"""
from admitgate_core import (SEED0, N_EPISODES, ARMS, EXEC_MODES, assert_legal_seed, expected_ps, pass_safety_gate)


def main():
    for bad in [81000, 81100, 79500, 79599, 760000, 761600, 761849, 762000, 762249, 762250, 762399, 762650]:
        try:
            assert_legal_seed(bad)
            raise AssertionError(f"should reject {bad}")
        except ValueError:
            pass
    cnt = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for s in range(SEED0, SEED0 + N_EPISODES):
        assert_legal_seed(s)
        cnt[expected_ps(s)] += 1
    assert cnt == {1: 50, 2: 50, 3: 50, 4: 50, 5: 50}
    assert EXEC_MODES["System-AdmitGate"] == "admit_only" and EXEC_MODES["System-GS"] == "gs_random_w"
    assert pass_safety_gate(0.93, [-20.0, -2.0], [-1.0, -0.1]) is True
    assert pass_safety_gate(0.91, [-20.0, -2.0], [-1.0, -0.1]) is False
    assert pass_safety_gate(0.95, [-20.0, 0.5], [-1.0, -0.1]) is False
    print("ALL ADMITGATE UNIT TESTS PASS")


if __name__ == "__main__":
    main()
