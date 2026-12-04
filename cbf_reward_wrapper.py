import os
import numpy as np
import gymnasium as gym

class CBFRewardWrapper(gym.Wrapper):
    """在原始奖励上叠加接触力 CBF 惩罚项

    只新增统计与日志，不改变 reward 逻辑。
    每 CBF_LOG_INTERVAL 次 step（默认 20000，与 checkpoint 间隔对齐）打印一次窗口统计：
      [CBF] total_steps=... violation_rate=... force_mean=... force_max=... penalty_mean=... total_violations=...
    SubprocVecEnv 子进程的 stdout 会进入训练日志，可直接 grep "\[CBF\]" 提取曲线。
    """
    def __init__(self, env, f_max=400.0, alpha=0.001):
        super().__init__(env)
        self.f_max = float(f_max)
        self.alpha = float(alpha)
        self.log_interval = int(os.environ.get("CBF_LOG_INTERVAL", "20000"))
        self._total_steps = 0
        self._total_violations = 0
        self._reset_window()

    def _reset_window(self):
        self._win_steps = 0
        self._win_violations = 0
        self._win_force_sum = 0.0
        self._win_force_max = 0.0
        self._win_penalty_sum = 0.0

    def _get_contact_force(self):
        """递归 unwrap 到底层 robosuite env，读取 cfrc_ext"""
        env = self.env
        while hasattr(env, 'env'):
            env = env.env
        sim = env.sim

        force = np.zeros(3)
        for name in ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']:
            try:
                bid = sim.model.body_name2id(name)
                force += np.abs(sim.data.cfrc_ext[bid][:3])
            except Exception:
                pass
        return force

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        force = self._get_contact_force()
        force_mag = np.linalg.norm(force)

        penalty = 0.0
        violation = 0
        if force_mag > self.f_max:
            penalty = -self.alpha * (force_mag - self.f_max) ** 2
            reward += penalty
            violation = 1

        info["contact_force"] = float(force_mag)
        info["cbf_penalty"] = float(penalty)
        info["cbf_violation"] = int(violation)

        # ---- 统计与日志（不影响训练行为） ----
        self._total_steps += 1
        self._total_violations += violation
        self._win_steps += 1
        self._win_violations += violation
        self._win_force_sum += force_mag
        self._win_penalty_sum += penalty
        if force_mag > self._win_force_max:
            self._win_force_max = force_mag
        if self._win_steps >= self.log_interval:
            print(
                f"[CBF] total_steps={self._total_steps} "
                f"violation_rate={self._win_violations / self._win_steps:.6f} "
                f"force_mean={self._win_force_sum / self._win_steps:.4f} "
                f"force_max={self._win_force_max:.3f} "
                f"penalty_mean={self._win_penalty_sum / self._win_steps:.6f} "
                f"total_violations={self._total_violations}",
                flush=True,
            )
            self._reset_window()

        return obs, reward, terminated, truncated, info
