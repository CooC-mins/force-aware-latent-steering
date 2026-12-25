#!/usr/bin/env python3
"""纯 CPU 单测：训练/评测 seed 硬守卫、平衡 ps、R1c 仿射恢复与替换字段正确性、主门判据。"""
import numpy as np
from wrist_exp_core import (assert_train_seed, assert_eval_seed, expected_ps_train, expected_ps_eval,
                            fit_affine, arm_wrist_features, force_rate, wrist_pass_bool,
                            SENSOR_PARAMS, EVAL_SEED0, TRAIN_SEED0)


def main():
    # 1. 非法 seed 拒绝（sealed/dev/交叉区间）
    for bad in [81000, 79500, 761000, 761200, 760499 + 1, 759999]:
        try:
            assert_train_seed(bad)
            raise AssertionError(f"train guard failed {bad}")
        except ValueError:
            pass
    for bad in [81000, 81100, 79500, 761199, 761400, 760000]:
        try:
            assert_eval_seed(bad)
            raise AssertionError(f"eval guard failed {bad}")
        except ValueError:
            pass
    assert expected_ps_train(760000) == 1 and expected_ps_train(760001) == 2
    assert expected_ps_eval(761200) == 1 and expected_ps_eval(761201) == 2
    ps_cnt = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for s in range(761200, 761400):
        assert_eval_seed(s)
        ps_cnt[expected_ps_eval(s)] += 1
    assert ps_cnt == {1: 40, 2: 40, 3: 40, 4: 40, 5: 40}

    # 2. 仿射恢复与特征替换：wf = 2*exact + 4 → 校准后应精确回到 exact，且不改动 obs23/f_max 之外的字段
    rng = np.random.default_rng(5)
    exact_m = rng.uniform(0, 10, 100)
    wrist_m = 2.0 * exact_m + 4.0
    a_m, b_m = fit_affine(wrist_m, exact_m)
    assert abs(a_m - 0.5) < 1e-9 and abs(b_m + 2.0) < 1e-9
    calib = dict(a_mean=a_m, b_mean=b_m, a_max=1.0, b_max=0.0)
    raw = [dict(obs23=[1.0] * 23, f_mean=float(wrist_m[i]), f_max=7.0, eef_z=1.0, disp_mm=2.0) for i in range(20)]
    out_r1c = arm_wrist_features(raw, "R1c", 20, calib)
    for i in range(20):
        assert abs(out_r1c[i]["f_mean"] - exact_m[i]) < 1e-9
        assert out_r1c[i]["f_max"] == 7.0 and out_r1c[i]["obs23"] == [1.0] * 23
    out_r2 = arm_wrist_features(raw, "R2", 20, calib)
    assert out_r2[0]["f_mean"] == raw[0]["f_mean"], "R2 should keep raw wrist features"

    # 3. 主门与传感器参数
    assert wrist_pass_bool(0.95, [-8.0, -1.0], [-0.5, -0.1]) is True
    assert wrist_pass_bool(0.91, [-8.0, -1.0], [-0.5, -0.1]) is False
    assert wrist_pass_bool(0.95, [-8.0, 1.0], [-0.5, -0.1]) is False
    assert SENSOR_PARAMS["delay_steps"] == 1 and SENSOR_PARAMS["bias_f_std"] > 0
    e = dict(oe_fti=20.0, n_chunks=50)
    assert abs(force_rate(e) - 20.0 / (50 * 0.2)) < 1e-12
    print("ALL WRIST EXP UNIT TESTS PASS (3/3 groups)")


if __name__ == "__main__":
    main()
