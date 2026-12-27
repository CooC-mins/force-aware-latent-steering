"""内层单步 OE 接触力 Huber 惩罚包装器（放在 ObservationWrapperRobomimic 外层、ActionChunkWrapper 内层）。

协议：继承旧 gym.Env 风格，step 返回 4 元组 (obs, reward + penalty, done, info)，reset(**kwargs) 原样透传。
每个底层 env step 被 ActionChunkWrapper 调用一次，因此 chunk 内全部 4 个 env step 的 oe_sum_pegenv 都会独立计罚并由
ActionChunkWrapper 累加（彻底解决旧 CBFRewardWrapper 在外层只看末步、读错夹爪刚体、400N 阈值失效的问题）。
"""
import os
import gymnasium as gym

from cv2_core import huber_step_penalty


class OEForcePenaltyWrapper(gym.Env):
    def __init__(self, env, f_th, delta, beta, pen_cap, log_interval=20000, force_reader=None):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.f_th = float(f_th)
        self.delta = float(delta)
        self.beta = float(beta)
        self.pen_cap = float(pen_cap)
        # 纯参数合法性预校验（构造时失败比训练中失败好）
        huber_step_penalty(0.0, self.f_th, self.delta, self.beta, self.pen_cap)
        self.log_interval = int(log_interval)
        self._external_reader = force_reader  # 仅供纯 CPU 单测注入 mock；生产为 None
        self._fx = None
        if force_reader is None:
            from src.steer_comply import EnvForceExtractor
            e = env
            while hasattr(e, "env"):
                e = e.env
            self._fx = EnvForceExtractor(e.sim)

        self._win_steps = 0
        self._win_viol = 0
        self._win_f_sum = 0.0
        self._win_pen_sum = 0.0
        self._win_max_abs_pen = 0.0
        self._total_env_steps = 0
        self._total_violations = 0
        self._last_f_step = None
        self._last_pen_step = None

    def __getattr__(self, name):
        # 仅兜底未定义属性转发；自身已定义属性不会触发 __getattr__
        if name == "env":
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "env"), name)

    def seed(self, seed=None):
        if hasattr(self.env, "seed"):
            return self.env.seed(seed)
        return None

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def _read_oe_force(self):
        if self._external_reader is not None:
            return float(self._external_reader())
        fr = self._fx.read()
        return float(fr["oe_sum_pegenv"])

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        f_step = self._read_oe_force()
        pen = huber_step_penalty(f_step, self.f_th, self.delta, self.beta, self.pen_cap)

        # info 复制避免污染底层共享 dict 引用
        out_info = dict(info) if isinstance(info, dict) else {"inner_info": info}
        out_info["oe_f_step"] = f_step
        out_info["oe_pen_step"] = pen

        self._last_f_step = f_step
        self._last_pen_step = pen
        self._win_steps += 1
        self._win_f_sum += f_step
        self._win_pen_sum += pen
        self._total_env_steps += 1
        if f_step > self.f_th:
            self._win_viol += 1
            self._total_violations += 1
        if abs(pen) > self._win_max_abs_pen:
            self._win_max_abs_pen = abs(pen)

        if self._win_steps >= self.log_interval:
            print(
                f"[OE_CBF] total_steps={self._total_env_steps} "
                f"violation_rate={self._win_viol / self._win_steps:.6f} "
                f"force_mean={self._win_f_sum / self._win_steps:.4f} "
                f"pen_mean={self._win_pen_sum / self._win_steps:.6f} "
                f"max_abs_step_pen={self._win_max_abs_pen:.4f} "
                f"total_violations={self._total_violations}",
                flush=True,
            )
            self._win_steps = 0
            self._win_viol = 0
            self._win_f_sum = 0.0
            self._win_pen_sum = 0.0
            self._win_max_abs_pen = 0.0

        return obs, float(reward) + pen, done, out_info
