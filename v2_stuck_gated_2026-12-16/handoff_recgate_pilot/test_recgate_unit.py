#!/usr/bin/env python3
"""纯 CPU 单元测试（零 GPU、零仿真）。"""
import json
import os
import recgate_core as c

HERE = os.path.dirname(os.path.abspath(__file__))


def test_seed_guard_and_ps():
    assert c.assert_rec_seed(760702) and c.assert_rec_seed(760851)
    for bad in [760000, 760499, 760500, 760619, 760701, 760852, 760900, 79500, 79550, 81000, 81199]:
        try:
            c.assert_rec_seed(bad)
            raise AssertionError(f"seed {bad} should be rejected")
        except ValueError:
            pass
    seeds = [760702 + i for i in range(c.REC_N)]
    ps_list = [c.expected_ps(s) for s in seeds]
    assert all(ps_list[i] != ps_list[i + 1] for i in range(len(ps_list) - 1))
    for ps in c.POLICY_SEEDS:
        assert ps_list.count(ps) == 30, f"ps {ps} count != 30"


def test_compute_flags():
    assert c.compute_flags(0.5, 0.5, 0.6) == (True, True)    # <= 闭区间边界：0.5<=0.5 且 0.5<=0.6
    assert c.compute_flags(0.55, 0.5, 0.6) == (False, True)  # 区间 (0.5, 0.6]：仅 ADM 标记
    assert c.compute_flags(0.6, 0.5, 0.6) == (False, True)   # t_adm 边界闭区间
    assert c.compute_flags(0.61, 0.5, 0.6) == (False, False)
    assert c.compute_flags(0.01, 0.5, 0.6) == (True, True)
    assert c.compute_flags(None, 0.5, 0.6) == (False, False)


def test_counterfactual_identity_and_math():
    b = dict(success=False, oe_fti=30.0, oe_ms_peak=9.0, n_chunks=100)
    br = dict(success=True, pre_fti=8.0, pre_ms=7.5, branch_fti=5.0, branch_ms=6.0)
    cf_u = c.assemble_counterfactual(b, False, br, 20)
    assert cf_u == dict(success=False, oe_fti=30.0, oe_ms_peak=9.0)
    assert cf_u["oe_fti"] == b["oe_fti"] and cf_u["oe_ms_peak"] == b["oe_ms_peak"]
    cf_f = c.assemble_counterfactual(b, True, br, 20)
    assert cf_f == dict(success=True, oe_fti=13.0, oe_ms_peak=7.5)  # max(pre_ms=7.5, branch_ms=6.0)=7.5


def test_feas_gates_and_frozen_params():
    assert c.feas_gate_flags(0.25, 0.92, 0.72, 0.70, [-5.0, -0.01], [-1.0, -0.001]) == (True, True)
    assert c.feas_gate_flags(0.249, 0.92, 0.75, 0.70, [-5.0, -0.01], [-1.0, -0.001]) == (False, False)
    assert c.feas_gate_flags(0.30, 0.95, 0.76, 0.70, [-5.0, 0.0], [-1.0, -0.001]) == (True, False)
    gpath = os.path.join(HERE, "gate_thresholds.json")
    import hashlib
    h = hashlib.sha256(open(gpath, "rb").read()).hexdigest()[:16]
    assert h == c.GATE_PARAMS_SHA16
    g = json.load(open(gpath))
    assert g["thresholds"]["t_cbf"] == 0.5 and g["thresholds"]["t_adm"] == 0.6


if __name__ == "__main__":
    test_seed_guard_and_ps()
    test_compute_flags()
    test_counterfactual_identity_and_math()
    test_feas_gates_and_frozen_params()
    print("ALL RECGATE UNIT TESTS PASS (4/4 groups)")
