"""修正版模拟腕部六维力传感器模型（独立于冻结的 src/steer_comply/wrench_6d.py，不改动任何冻结文件）。

针对 2026-12-25 审计发现的两个问题的修正：
1. 坐标系：robosuite `robot.ee_force` / `ee_torque` 来自 `<force site="ft_frame">`（panda_gripper.xml），
   是 ft_frame 局部坐标系读数。本模型用 `sim.data.site_xmat[ft_site_id]` 旋转到世界系，并将力矩参考点
   从 ft_frame 原点平移到指定参考点（默认 eef site）：M_A = M_B + (B - A) × F。
2. 非零残余去皮零偏：去皮以自由悬停稳定后的无噪世界系读数均值为基准，随后每回合注入一次恒定的
   随机残余零偏 b_f ~ N(0, bias_f_std^2)、b_t ~ N(0, bias_t_std^2)（回合内不变、跨回合独立，严禁清零），
   再叠加逐步高斯测量噪声与整数 control-step 延迟（control_freq=20 时 delay_steps=1 即 50 ms）。

采样纪律：所有随机抽样只走显式传入的 np.random.Generator，不消耗 numpy 全局随机状态。
调用纪律：每个 env.step 物理控制步恰好调用一次 `advance_step(robot, sim)` 返回本步传感器读数，
保证延迟队列步数严格等于物理 control-step 数（不由调用者重复 read 破坏延迟口径）。
"""
import numpy as np

FT_SITE_NAME = "gripper0_ft_frame"


def local_wrench_to_world(f_local, t_local, R_world_ft, ft_pos_world, ref_pos_world):
    """纯函数：局部力/力矩 → 世界系力 + 平移到 ref_pos_world 参考点的力矩。供纯 CPU 单测直接核对。"""
    R = np.asarray(R_world_ft, dtype=np.float64).reshape(3, 3)
    f_w = R @ np.asarray(f_local, dtype=np.float64)
    t_ft = R @ np.asarray(t_local, dtype=np.float64)
    lever = np.asarray(ft_pos_world, dtype=np.float64) - np.asarray(ref_pos_world, dtype=np.float64)
    t_ref = t_ft + np.cross(lever, f_w)
    return np.concatenate([f_w, t_ref])


class WristSensorModel6D:
    def __init__(self, sim, ft_site_id=None, ref_site_id=None,
                 f_noise_std=0.5, t_noise_std=0.03,
                 bias_f_std=0.8, bias_t_std=0.03,
                 delay_steps=1, tare_settle_samples=10, rng=None):
        assert delay_steps >= 0 and delay_steps <= 5
        assert f_noise_std >= 0 and t_noise_std >= 0 and bias_f_std >= 0 and bias_t_std >= 0
        self.sim = sim
        self.ft_site_id = (int(ft_site_id) if ft_site_id is not None
                           else int(sim.model.site_name2id(FT_SITE_NAME)))
        self.ref_site_id = ref_site_id  # None 则用 ft 原点自身作参考点
        self.f_std = float(f_noise_std)
        self.t_std = float(t_noise_std)
        self.bias_f_std = float(bias_f_std)
        self.bias_t_std = float(bias_t_std)
        self.delay_steps = int(delay_steps)
        self.tare_n = int(tare_settle_samples)
        self.rng = rng if rng is not None else np.random.default_rng(20261225)

        self._tare_ref = np.zeros(6, dtype=np.float64)
        self._bias = np.zeros(6, dtype=np.float64)
        self._queue = []
        self._tare_buf = []
        self._tared = False

    def _raw_world_wrench(self, robot):
        f_l = np.asarray(robot.ee_force, dtype=np.float64)
        t_l = np.asarray(robot.ee_torque, dtype=np.float64)
        R = np.asarray(self.sim.data.site_xmat[self.ft_site_id], dtype=np.float64)
        ft_pos = np.asarray(self.sim.data.site_xpos[self.ft_site_id], dtype=np.float64)
        ref_pos = ft_pos if self.ref_site_id is None else np.asarray(
            self.sim.data.site_xpos[self.ref_site_id], dtype=np.float64)
        return local_wrench_to_world(f_l, t_l, R, ft_pos, ref_pos)

    def reset_for_episode(self, robot, tare_now=False):
        """清空延迟队列；抽样本回合残余去皮零偏。若 tare_now=True 立即以当前读数建基准，否则等 collect_tare 完成。"""
        self._queue = [np.zeros(6, dtype=np.float64) for _ in range(self.delay_steps)]
        self._bias[:3] = self.rng.normal(0.0, self.bias_f_std, size=3)
        self._bias[3:] = self.rng.normal(0.0, self.bias_t_std, size=3)
        self._tare_buf = []
        self._tared = False
        if tare_now:
            self._tare_ref = self._raw_world_wrench(robot)
            self._tared = True

    def collect_tare_sample(self, robot):
        """在自由悬停无接触窗口逐步收集无噪基准读数；攒满 tare_settle_samples 后完成去皮。"""
        assert not self._tared, "tare already completed for this episode"
        self._tare_buf.append(self._raw_world_wrench(robot))
        if len(self._tare_buf) >= self.tare_n:
            self._tare_ref = np.mean(np.stack(self._tare_buf, axis=0), axis=0)
            self._tared = True

    def advance_step(self, robot):
        """每个 env.step 调用一次，返回叠加去皮、残余零偏、高斯噪声并经整数步延迟后的世界系 6D 读数。"""
        assert self._tared, "must finish collect_tare_sample before advance_step"
        raw_w = self._raw_world_wrench(robot) - self._tare_ref
        noise = np.concatenate([self.rng.normal(0.0, self.f_std, size=3),
                                self.rng.normal(0.0, self.t_std, size=3)])
        w_now = raw_w + self._bias + noise
        if self.delay_steps == 0:
            return w_now
        out = self._queue.pop(0)
        self._queue.append(w_now)
        return out

    def scalar_force_mag(self, w6):
        """门控标量力特征口径：世界系三轴力范数 ||F||（对方向符号不敏感，单位为 N）。"""
        return float(np.linalg.norm(np.asarray(w6[:3], dtype=np.float64)))

    @property
    def current_bias_force_norm(self):
        return float(np.linalg.norm(self._bias[:3]))
