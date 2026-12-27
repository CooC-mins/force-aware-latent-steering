#!/usr/bin/env python3
"""纯 CPU 单元测试（零 GPU、零仿真）。"""
import pt_core as c


def test_seed_guard_ps():
    assert c.assert_pt_seed(763000) and c.assert_pt_seed(763199)
    for bad in [762999, 763200, 760001, 760900, 79500, 79599, 81000, 81199]:
        try:
            c.assert_pt_seed(bad)
            raise AssertionError(f"seed {bad} should be rejected")
        except ValueError:
            pass
    ps_list = [c.expected_ps(763000 + i) for i in range(c.PT_N)]
    for ps in c.POLICY_SEEDS:
        assert ps_list.count(ps) == 40


def test_controller_for_chunk():
    # baseline / adm15 恒定
    for sw in (False, True):
        for ci in (0, 19, 20, 99):
            assert c.controller_for_chunk("baseline", ci, sw, 20) == (False, False)
            assert c.controller_for_chunk("adm15", ci, sw, 20) == (False, True)
            # V1：ci<K 恒无 CBF；ci>=K 仅 switched=True 时用 CBF，永不加 adm
            assert c.controller_for_chunk("V1", ci, sw, 20) == ((sw and ci >= 20), False)
            # V4：未切用 adm15，切后纯 CBF 不加 adm
            use_cbf = bool(sw and ci >= 20)
            assert c.controller_for_chunk("V4", ci, sw, 20) == (use_cbf, (not use_cbf))


def test_gates():
    f = c.candidate_gate_flags(0.25, 0.92, 0.77, 0.73, 0.72, [-10, -1], [-1, -0.1])
    assert f == dict(g1_basic_ok=True, g1_adm_item_ok=True, g2_ok=True, pass_g12_full=True, pass_full_feas=True)
    # adm15+0.05 卡死（0.76 < 0.72+0.05），但基础项过
    f2 = c.candidate_gate_flags(0.30, 0.95, 0.76, 0.73, 0.72, [-10, -1], [-1, -0.1])
    assert f2["g1_basic_ok"] and not f2["g1_adm_item_ok"] and not f2["pass_g12_full"] and not f2["pass_full_feas"]
    # G3 CI 上界=0 不算 <0
    f3 = c.candidate_gate_flags(0.30, 0.95, 0.80, 0.73, 0.72, [-10, 0.0], [-1, -0.1])
    assert f3["pass_g12_full"] and not f3["pass_full_feas"]


if __name__ == "__main__":
    test_seed_guard_ps()
    test_controller_for_chunk()
    test_gates()
    print("ALL PT UNIT TESTS PASS (3/3 groups)")
