#!/usr/bin/env python3
"""Sparse Phase-Stall Physical Gate 纯 CPU 单元测试（3 组）。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sg_core import (ACT, MAX_CHUNKS, SG_SEED0, SG_N, ARMS, CANDIDATES, REF_SWITCH_ARMS, GATE_CONSTANTS,
                     K_MIN_STALL, W_STALL, F_STALL, Z_RANGE_STALL, TIMER_K, EASY_RET_FLOOR,
                     assert_sg_seed, expected_ps, trigger_condition_met, update_switched,
                     use_cbf_for_arm, candidate_primary_flags)


def test_1_seed_guard_and_balance():
    assert SG_SEED0 == 763400 and SG_N == 200 and MAX_CHUNKS == 100 and ACT == 4
    assert ARMS == ["baseline", "CBF_t0", "PhaseStallGate", "Timer20"]
    assert CANDIDATES == ["PhaseStallGate"] and REF_SWITCH_ARMS == ["Timer20"]
    assert assert_sg_seed(763400) is True and assert_sg_seed(763599) is True
    counts = {ps: 0 for ps in [1, 2, 3, 4, 5]}
    for s in range(763400, 763600):
        assert expected_ps(s) in counts
        counts[expected_ps(s)] += 1
    assert all(v == 40 for v in counts.values()), counts
    bad = [763200, 763399, 763600, 0, 79500, 79599, 81000, 81199, True, False, 763400.5, "763400x"]
    for s in bad:
        try:
            assert_sg_seed(s)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"assert_sg_seed should reject {s!r}")


def _hist(n, f=0.0, z=0.85, succ=False):
    return [[i, z, 1.0, f, succ] for i in range(n)]


def test_2_gate_rules_latch_and_causality():
    assert (K_MIN_STALL, W_STALL, F_STALL, Z_RANGE_STALL, TIMER_K) == (20, 8, 2.0, 0.015, 20)
    # K_MIN 与 W 边界：ci<20 即使力大也不触发；窗口不满 8 不触发
    h_hot19 = _hist(19, f=5.0, z=0.85)
    assert update_switched("PhaseStallGate", 19, h_hot19, False) is False
    # ci=20 且最近 8 chunk（12..19）平均 f>=2 且 z 极差小 -> True
    h20 = _hist(12, f=0.0) + _hist(8, f=2.0, z=0.85)
    assert update_switched("PhaseStallGate", 20, h20, False) is True
    # 窗口内 f 均值恰好 2.0 触发，1.999 不触发
    h_fexact = _hist(12, f=0.0) + _hist(8, f=2.0, z=0.85)
    assert trigger_condition_met("PhaseStallGate", 20, h_fexact) is True
    h_flow = _hist(12, f=0.0) + _hist(8, f=1.999, z=0.85)
    assert trigger_condition_met("PhaseStallGate", 20, h_flow) is False
    # 平均 f 高于阈值但窗口内某 chunk 为 0 拉低均值 -> False
    h_mix = _hist(12, f=0.0) + _hist(7, f=2.4, z=0.85) + [[19, 0.85, 1.0, 0.0, False]]
    assert abs((7 * 2.4 + 0.0) / 8 - 2.1) < 1e-9  # 均值 2.1 仍 >=2.0，应 True
    assert trigger_condition_met("PhaseStallGate", 20, h_mix) is True
    h_mix_low = _hist(12, f=0.0) + _hist(4, f=3.0, z=0.85) + _hist(4, f=0.5, z=0.85)
    # 均值 (4*3+4*0.5)/8=1.75 < 2.0 -> False
    assert trigger_condition_met("PhaseStallGate", 20, h_mix_low) is False

    # z 极差（max-min）边界：0.015 阈值内触发，超出（如 0.016）不触发（使用二进制精确小数避免浮点误差）
    h_zin = [[i, (0.5 if i != 16 else 0.515625), 1.0, 5.0, False] for i in range(20)]  # 极差 0.015625 略超 -> False
    assert trigger_condition_met("PhaseStallGate", 20, h_zin) is False
    h_zin2 = [[i, (0.5 if i != 16 else 0.5078125), 1.0, 5.0, False] for i in range(20)]  # 极差 0.0078125 -> True
    assert trigger_condition_met("PhaseStallGate", 20, h_zin2) is True
    h_zex = [[i, (0.5 if i != 16 else 0.515), 1.0, 5.0, False] for i in range(20)]
    # 直接测试构造精确极差函数输入（替换 gc 避免浮点近似歧义，另测默认 gc 下 0.015 附近行为）
    z_hi = 0.5
    z_lo = 0.5 + 0.0149
    h_z_ok = [[i, (z_lo if i != 16 else z_hi), 1.0, 5.0, False] for i in range(20)]
    assert trigger_condition_met("PhaseStallGate", 20, h_z_ok) is True
    z_lo_bad = 0.5 + 0.0151
    h_z_no = [[i, (z_lo_bad if i != 16 else z_hi), 1.0, 5.0, False] for i in range(20)]
    assert trigger_condition_met("PhaseStallGate", 20, h_z_no) is False

    # 严禁使用 is_success/succeeded（下标 4）真值：仅翻转第 5 列，触发结果必须完全一致
    for c in h_z_ok:
        pass
    h_succ_true = [[row[0], row[1], row[2], row[3], True] for row in h_z_ok]
    assert trigger_condition_met("PhaseStallGate", 20, h_z_ok, GATE_CONSTANTS) == \
           trigger_condition_met("PhaseStallGate", 20, h_succ_true, GATE_CONSTANTS) == True

    # 锁存不回翻：后续力降到 0、高度大幅变化仍保持 True
    sw = update_switched("PhaseStallGate", 20, h_z_ok, False)
    assert sw is True
    sw_later = update_switched("PhaseStallGate", 60, _hist(60, f=0.0, z=1.2), sw)
    assert sw_later is True

    # Timer20：纯定时参照，ci<20 不触发，ci=20 无条件触发（不看力/不看成功），不受 gate_opts 覆盖影响
    assert trigger_condition_met("Timer20", 19, h_hot19) is False
    assert trigger_condition_met("Timer20", 20, _hist(20, f=0.0)) is True
    assert update_switched("Timer20", 20, _hist(20), False, gate_opts={"disable_switch": True}) is True
    assert update_switched("Timer20", 10, _hist(10), False, gate_opts={"force_trigger_ci": 5}) is False
    assert update_switched("PhaseStallGate", 5, _hist(5), False, gate_opts={"force_trigger_ci": 5}) is True
    assert update_switched("PhaseStallGate", 50, h_hot19, False, gate_opts={"disable_switch": True}) is False
    assert update_switched("baseline", 50, h_hot19, False) is False
    assert update_switched("CBF_t0", 0, [], False) is False
    assert use_cbf_for_arm("baseline", True) is False
    assert use_cbf_for_arm("CBF_t0", False) is True
    assert use_cbf_for_arm("PhaseStallGate", True) is True and use_cbf_for_arm("PhaseStallGate", False) is False
    assert use_cbf_for_arm("Timer20", True) is True and use_cbf_for_arm("Timer20", False) is False
    try:
        update_switched("UnknownArm", 20, h20, False)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown arm must raise ValueError")


def test_3_primary_flags_boundaries():
    ok = candidate_primary_flags(succ_ci_95=[0.01, 0.08], easy_ret=EASY_RET_FLOOR,
                                 d_easy_vs_cbf_ci_95=[0.001, 0.3], dfti_ci_95=[-5.0, -0.1], dms_ci_95=[-0.2, 0.4])
    assert ok == dict(step1_succ_vs_base=True, step2_easy_vs_cbf_and_floor=True,
                      pass_primary_pareto=True, fti_sig_vs_base=True, ms_ni_ok_vs_base=True)
    # 下界恰好等于 0 不算严格 >0
    b0 = candidate_primary_flags(succ_ci_95=[0.0, 0.08], easy_ret=0.99,
                                 d_easy_vs_cbf_ci_95=[0.01, 0.3], dfti_ci_95=[-5.0, 0.0], dms_ci_95=[-0.2, 0.5])
    assert not b0["step1_succ_vs_base"] and not b0["pass_primary_pareto"]
    assert not b0["fti_sig_vs_base"] and not b0["ms_ni_ok_vs_base"]
    # easy_ret 恰好 0.94 过下限，0.9399 不过；d_easy CI 下界须 >0
    e94 = candidate_primary_flags(succ_ci_95=[0.01, 0.08], easy_ret=0.94,
                                  d_easy_vs_cbf_ci_95=[0.0, 0.3], dfti_ci_95=[-5.0, -0.1], dms_ci_95=[-0.2, 0.4])
    assert e94["step1_succ_vs_base"] and not e94["step2_easy_vs_cbf_and_floor"] and not e94["pass_primary_pareto"]


if __name__ == "__main__":
    test_1_seed_guard_and_balance()
    test_2_gate_rules_latch_and_causality()
    test_3_primary_flags_boundaries()
    print("ALL SG UNIT TESTS PASS (3/3 groups)")
