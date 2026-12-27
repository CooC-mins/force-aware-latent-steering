#!/usr/bin/env python3
"""Controlled-OE-DSRL B1 纯 CPU 单元测试（4 组，0 GPU / 0 MuJoCo 仿真）。"""
import io
import os
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cv2_core import (B1_PS, B1_N, B1_R1_SEED0, ARMS, FIXED_SEQ_CANDIDATES, PRECHECK_CONFIGS, PRECHECK_BANDS,
                      assert_b1_eval_seed, expected_b1_ps, assert_precheck_seed, huber_step_penalty,
                      model_kind_for_arm, trigger_route_v2, update_switched, candidate_flags,
                      select_penalty_config)
from oe_penalty_wrapper import OEForcePenaltyWrapper


def test_1_seeds_and_constants():
    assert B1_PS == 1 and B1_N == 200 and B1_R1_SEED0 == 763600
    assert ARMS == ["baseline", "CBF_v2_t0", "Route_v2", "CBF_old_t0"]
    assert FIXED_SEQ_CANDIDATES == ["CBF_v2_t0", "Route_v2"]
    assert assert_b1_eval_seed(763600) and assert_b1_eval_seed(763799)
    assert expected_b1_ps(763650) == 1
    assert assert_precheck_seed(760100) and assert_precheck_seed(760147)
    for bad in [763599, 763800, 79500, 81050, True, 763600.5]:
        try:
            assert_b1_eval_seed(bad)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"seed guard failed for {bad}")
    for bad_p in [760099, 760148, 79550, 81000]:
        try:
            assert_precheck_seed(bad_p)
        except ValueError:
            pass
        else:
            raise AssertionError(f"precheck seed guard failed for {bad_p}")


def test_2_huber_and_inner_wrapper_4tuple():
    # Config A: F_TH=4, DELTA=4, BETA=0.04, PEN_CAP=0.6
    f_th, d, b, cap = 4.0, 4.0, 0.04, 0.6
    assert huber_step_penalty(0.0, f_th, d, b, cap) == 0.0
    assert huber_step_penalty(4.0, f_th, d, b, cap) == 0.0
    assert abs(huber_step_penalty(6.0, f_th, d, b, cap) - (-0.02)) < 1e-12       # x=2, h=0.5 -> -0.02
    assert abs(huber_step_penalty(8.0, f_th, d, b, cap) - (-0.08)) < 1e-12       # x=4, h=2.0 -> -0.08
    assert abs(huber_step_penalty(12.0, f_th, d, b, cap) - (-0.24)) < 1e-12      # x=8, h=6.0 -> -0.24
    assert abs(huber_step_penalty(100.0, f_th, d, b, cap) - (-0.6)) < 1e-12      # cap
    assert abs(huber_step_penalty(1e6, f_th, d, b, cap) - (-0.6)) < 1e-12
    try:
        huber_step_penalty(float("nan"), f_th, d, b, cap)
    except ValueError:
        pass
    else:
        raise AssertionError("NaN force must raise")

    # Mock inner 4-tuple env 模拟 ActionChunkWrapper 内层调用，验证 4 步累加与 info
    class MockEnv2:
        action_space = None
        observation_space = None
        def step(self, action):
            return [0.1], -1.0, False, {"is_success": False}
        def reset(self, **kwargs):
            return [0.0]
        def seed(self, s=None):
            return None
    f_list = [0.1, 10.0, 40.0, 100.0] * 2
    idx_box = {"i": 0}
    def reader():
        v = f_list[idx_box["i"] % len(f_list)]
        idx_box["i"] += 1
        return v
    w2 = OEForcePenaltyWrapper(MockEnv2(), f_th, d, b, cap, log_interval=4, force_reader=reader)
    obs = w2.reset(seed=123)
    assert obs == [0.0]
    chunk_r, chunk_p, first4_r = 0.0, 0.0, 0.0
    buf = io.StringIO()
    with redirect_stdout(buf):
        for k in range(8):
            o, r, done, info = w2.step([0.0])
            assert isinstance(r, float) and done is False and "oe_pen_step" in info and "oe_f_step" in info
            chunk_r += r
            chunk_p += info["oe_pen_step"]
            if k < 4:
                first4_r += r
    out = buf.getvalue()
    # forces 0.1,10,40,100：pen 分别 0、-0.16（x=6,h=4）、-0.6(cap)、-0.6(cap) → 4步合计 pen=-1.36，task=-4，总=-5.36
    assert abs(first4_r - (-5.36)) < 1e-9, first4_r
    assert "[OE_CBF] total_steps=4" in out and "total_violations=" in out
    assert abs(chunk_p - 2 * (-1.36)) < 1e-9, chunk_p
    assert abs(chunk_r - (2 * (-5.36))) < 1e-9, chunk_r
    assert w2._total_env_steps == 8 and w2._total_violations == 6


def test_3_route_gate_and_model_kind():
    assert model_kind_for_arm("baseline", False) == "base"
    assert model_kind_for_arm("CBF_v2_t0", False) == "new_cbf"
    assert model_kind_for_arm("CBF_old_t0", False) == "old_cbf"
    assert model_kind_for_arm("Route_v2", False) == "base" and model_kind_for_arm("Route_v2", True) == "new_cbf"

    h = [[i, 0.85, 1.0, (3.0 if 12 <= i <= 19 else 0.0), True] for i in range(20)]
    assert trigger_route_v2(20, h) is True
    # 翻转第 5 列（succeeded 标签）结果必须不变
    h_f = [[row[0], row[1], row[2], row[3], False] for row in h]
    assert trigger_route_v2(20, h_f) is True
    assert trigger_route_v2(19, h[:19]) is False
    # 高度区间极差过大不触发
    hz = [[i, (0.90 if i == 15 else 0.85), 1.0, 5.0, False] for i in range(20)]
    assert trigger_route_v2(20, hz) is False
    # 锁存与 override 仅作用于 Route_v2
    sw = update_switched("Route_v2", 20, h, False)
    assert sw and update_switched("Route_v2", 40, [[i, 1.0, 1.0, 0.0, False] for i in range(40)], True)
    for arm in ("baseline", "CBF_v2_t0", "CBF_old_t0"):
        assert update_switched(arm, 50, h, False, gate_opts={"force_trigger_ci": 5}) is False


def test_4_candidate_and_precheck_selection():
    f1 = candidate_flags("CBF_v2_t0", [0.01, 0.08], 0.94, [-1, 1], [-5, 0.1], [-0.2, 0.6])
    assert f1["pass_primary_pareto"] and f1["tested_in_fixed_sequence"]
    fr_not_tested = candidate_flags("Route_v2", [0.05, 0.1], 0.99, [0.05, 0.1], [-5, -1], [-0.2, 0.1], tested_in_sequence=False)
    assert not fr_not_tested["pass_primary_pareto"] and not fr_not_tested["tested_in_fixed_sequence"]
    fr2 = candidate_flags("Route_v2", [0.05, 0.1], 0.99, [0.0, 0.2], [-5, -1], [-0.2, 0.1], tested_in_sequence=True)
    assert not fr2["pass_primary_pareto"]  # d_easy 下界=0 不过

    # 构造 A 通过且 B 也通过时优先选 A 的合成 per-step 力序列
    traces = []
    for k in range(10):
        f = [0.1] * 390 + [8.0] * 10
        r = [-1.0] * 100 + [0.0] * 300
        traces.append(dict(f=f, r_task=r, success=True))
        f2 = [20.0] * 50 + [0.1] * 350
        r2 = [-1.0] * 400
        traces.append(dict(f=f2, r_task=r2, success=False))
    sel, stats = select_penalty_config(traces, PRECHECK_CONFIGS, PRECHECK_BANDS)
    assert sel is not None and sel["name"] == "A", stats

    # 自定义候选：第 1 个阈值过高导致 viol_rate=0 不通过，选第 2 个
    cfgs = [dict(name="X", F_TH=100.0, DELTA=4.0, BETA=0.04, PEN_CAP=0.6),
            dict(name="Y", F_TH=4.0, DELTA=4.0, BETA=0.04, PEN_CAP=0.6)]
    sel2, _ = select_penalty_config(traces, cfgs, PRECHECK_BANDS)
    assert sel2 is not None and sel2["name"] == "Y"

    # 全空力序列 -> 全失败返回 None
    empty_t = [dict(f=[0.0] * 400, r_task=[-1.0] * 400, success=False) for _ in range(4)]
    sel3, _ = select_penalty_config(empty_t, cfgs, PRECHECK_BANDS)
    assert sel3 is None


if __name__ == "__main__":
    test_1_seeds_and_constants()
    test_2_huber_and_inner_wrapper_4tuple()
    test_3_route_gate_and_model_kind()
    test_4_candidate_and_precheck_selection()
    print("ALL CV2 B1 UNIT TESTS PASS (4/4 groups)")
