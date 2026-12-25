#!/usr/bin/env python3
"""纯 CPU 单测（无需 MuJoCo 环境）：坐标旋转与参考点平移公式、非零残余零偏、50ms 延迟精确性、RNG 隔离。"""
import math
import numpy as np

from wrist_sensor_model import local_wrench_to_world, WristSensorModel6D


class _FakeSim:
    def __init__(self):
        self.model = self
        self.data = self
        self.site_xmat = [np.eye(3)]
        self.site_xpos = [np.zeros(3)]

    def site_name2id(self, _):
        return 0


class _FakeRobot:
    def __init__(self):
        self.ee_force = np.array([1.0, 2.0, 3.0])
        self.ee_torque = np.array([0.1, 0.2, 0.3])


def main():
    # 1. 绕 z 旋转 90°：local x=(1,0,0) -> world y=(0,1,0)
    th = math.pi / 2
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    ft_p = np.array([0.0, 0.0, 1.10])
    ref_p = np.array([0.0, 0.0, 1.00])  # ref 在 ft 下方 10cm → ft - ref = (0,0,0.10)
    w = local_wrench_to_world([2.0, 0.0, 0.0], [0.0, 0.0, 0.0], R, ft_p, ref_p)
    # f_w = (0, 2, 0)；lever=(0,0,0.1)，lever×f_w = (0,0,0.1)×(0,2,0) = (-0.2, 0, 0)
    exp = np.array([0.0, 2.0, 0.0, -0.2, 0.0, 0.0])
    assert np.allclose(w, exp, atol=1e-12), (w, exp)

    # 2. 残余零偏非零且回合内恒定、跨回合独立；同种子逐位复现
    sim, rob = _FakeSim(), _FakeRobot()
    m1 = WristSensorModel6D(sim, rng=np.random.default_rng(42), delay_steps=0, f_noise_std=0.0, t_noise_std=0.0)
    m2 = WristSensorModel6D(sim, rng=np.random.default_rng(42), delay_steps=0, f_noise_std=0.0, t_noise_std=0.0)
    for m in (m1, m2):
        m.reset_for_episode(rob, tare_now=True)
    seq1, seq2 = [], []
    for ep in range(30):
        if ep > 0:
            m1.reset_for_episode(rob, tare_now=True)
            m2.reset_for_episode(rob, tare_now=True)
        # 模拟姿态不变、无外力：无噪声读数应恒等于残余零偏
        a = m1.advance_step(rob)
        b = m2.advance_step(rob)
        assert np.array_equal(a, b), "same seed not reproducible"
        seq1.append(a)
        # 改机器人读数再加回：验证 bias 恒定（噪声=0 时 advance 输出 = raw - tare_ref + bias = 0 + bias）
        assert abs(np.linalg.norm(a[:3])) > 0 or ep == -1
    b_norms = [np.linalg.norm(x[:3]) for x in seq1]
    assert np.std(b_norms) > 0.2, f"bias looks degenerate: {b_norms[:5]}"
    # 单回合内 bias 恒定
    m1.reset_for_episode(rob, tare_now=True)
    rob.ee_force = np.array([5.0, 0.0, 0.0])
    rob.ee_torque = np.array([0.0, 0.0, 0.0])
    # tare_now 以 [5,0,0] 建基准，再把 robot 读数变回 [1,2,3] → 输出 = raw_world - tare + bias，用两次连续步差验证无噪声时恒定
    r_a = m1.advance_step(rob)
    r_b = m1.advance_step(rob)
    assert np.allclose(r_a, r_b), "residual bias must be constant within episode"

    # 3. 50ms 整数步延迟（delay_steps=1）：第 t 步输出第 t-1 步的读数，第 0 步输出 0
    md = WristSensorModel6D(sim, rng=np.random.default_rng(7), delay_steps=1, f_noise_std=0.0, t_noise_std=0.0)
    md.reset_for_episode(rob, tare_now=True)  # bias_f_std 非 0 → 先把 bias 也关掉测试纯延迟
    mdz = WristSensorModel6D(sim, rng=np.random.default_rng(7), delay_steps=1, bias_f_std=0.0, bias_t_std=0.0,
                             f_noise_std=0.0, t_noise_std=0.0)
    mdz.reset_for_episode(rob, tare_now=True)
    out0 = mdz.advance_step(rob)  # robot 读数=基准 → 当前真实输入 0，延迟首步应为 0
    assert np.allclose(out0, 0.0)
    rob.ee_force = np.array([1.0, 0.0, 0.0]) + mdz._tare_ref[:3]  # 制造阶跃 +1N
    out1 = mdz.advance_step(rob)  # 延迟 1 步 → 仍输出上一拍的 0
    assert np.allclose(out1, 0.0), f"step 1 should still be delayed 0, got {out1}"
    out2 = mdz.advance_step(rob)  # 现在才输出上一拍的 +1N
    assert np.allclose(out2[:3], [1.0, 0.0, 0.0]), f"step 2 expected [1,0,0], got {out2[:3]}"

    # 4. 不消耗 numpy 全局随机状态
    np.random.seed(123)
    s_before = np.random.get_state()[1].copy()
    mm = WristSensorModel6D(sim, rng=np.random.default_rng(99))
    mm.reset_for_episode(rob, tare_now=True)
    mm.advance_step(rob)
    s_after = np.random.get_state()[1].copy()
    assert np.array_equal(s_before, s_after), "global np.random state was consumed"

    print("ALL WRIST SENSOR MODEL UNIT TESTS PASS (5/5 groups)")


if __name__ == "__main__":
    main()
