#!/usr/bin/env python3
"""纯 CPU 单测：可行性 seed 守卫（含排除分类器训练段）、反事实组装恒等与可行性门判据。"""
from handoff_core import (FEAS_SEED0, FEAS_N, VARIANTS, assert_feas_seed, expected_ps,
                          assemble_counterfactual, feas_gate_flags)


def main():
    for bad in [81000, 79500, 760000, 760499, 760499 + 0, 760499 - 1, 760620, 761000]:
        try:
            assert_feas_seed(bad)
            raise AssertionError(f"should reject {bad}")
        except ValueError:
            pass
    cnt = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for s in range(FEAS_SEED0, FEAS_SEED0 + FEAS_N):
        assert_feas_seed(s)
        cnt[expected_ps(s)] += 1
    assert cnt == {1: 24, 2: 24, 3: 24, 4: 24, 5: 24}, cnt
    assert VARIANTS == ["H_CBF", "H_CBF_ADM"]

    base = dict(success=True, oe_fti=12.3456, oe_ms_peak=8.7654)
    br = dict(success=False, pre_fti=5.0, branch_fti=30.0, pre_ms=6.0, branch_ms=20.0)
    # 未标记即使 branch 失败也严格等于 baseline
    u = assemble_counterfactual(base, False, br, 20)
    assert u["success"] is True and abs(u["oe_fti"] - 12.3456) < 1e-12 and abs(u["oe_ms_peak"] - 8.7654) < 1e-12
    # 标记则用 branch 总分（pre + branch）和峰值 max
    base_f = dict(success=False, oe_fti=99.0, oe_ms_peak=50.0)
    f = assemble_counterfactual(base_f, True, br, 20)
    assert f["success"] is False and abs(f["oe_fti"] - 35.0) < 1e-9 and abs(f["oe_ms_peak"] - 20.0) < 1e-9

    assert feas_gate_flags(0.30, 0.95, 0.76, 0.72, [-20.0, -2.0], [-1.0, -0.1]) == (True, True)
    assert feas_gate_flags(0.30, 0.95, 0.76, 0.72, [-20.0, -2.0], [-1.0, 0.2]) == (True, False)
    assert feas_gate_flags(0.24, 0.95, 0.80, 0.72, [-20.0, -2.0], [-1.0, -0.1]) == (False, False)
    assert feas_gate_flags(0.30, 0.95, 0.735, 0.72, [-20.0, -2.0], [-1.0, -0.1])[0] is False  # succ 未达 base+0.02
    print("ALL HANDOFF UNIT TESTS PASS (3/3 groups)")


if __name__ == "__main__":
    main()
