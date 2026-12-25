"""Stage 1b：平稳 Ornstein-Uhlenbeck 时间相关潜空间探索 + 停滞/过载触发重采样。

性质：AR(1) 系数 rho∈(0,1)，更新 w_t = rho*w_{t-1} + sqrt(1-rho^2)*eps_t，eps~N(0,I)。
只要 w_0~N(0,I)，任意时刻边际分布严格为 N(0,I)（不越出底座 DDIM 原生先验尺度）；
独立重采样时令 w_prev 重新为一次 N(0,I) 抽样，同样保持边际 N(0,I)。
全部随机流来自显式传入的独立 torch.Generator。
"""
import math
import numpy as np
import torch

FDM_VARIANTS = {
    "FDM_A": dict(rho=0.80, k_stale=6, force_guard=None),
    "FDM_B": dict(rho=0.95, k_stale=10, force_guard=None),
    "FDM_C": dict(rho=0.80, k_stale=4, force_guard=30.0),
}


class FDMExploration:
    def __init__(self, gen: torch.Generator, rho: float, k_stale: int, force_guard, progress_eps_m: float = 0.0002):
        assert 0.0 <= rho < 1.0 and k_stale >= 1
        self.gen = gen
        self.rho = float(rho)
        self.k_stale = int(k_stale)
        self.force_guard = force_guard
        self.progress_eps = float(progress_eps_m)
        self.w = None
        self.z_min = None
        self.stale = 0
        self.n_resets = 0
        self.n_ou_steps = 0

    def _fresh(self):
        return torch.randn(28, generator=self.gen, dtype=torch.float32).numpy()

    def next_w(self, initial_z: float, last_z, last_f_mean):
        """每个搜索 chunk 调用一次：传初始 eef_z（首次）与上一 chunk 结束后的 (eef_z, f_mean)。"""
        if self.w is None:
            assert initial_z is not None and last_z is None
            self.w = self._fresh()
            self.z_min = float(initial_z)
            self.stale = 0
            return self.w.copy()

        assert last_z is not None and last_f_mean is not None
        if float(last_z) < self.z_min - self.progress_eps:
            self.z_min = float(last_z)
            self.stale = 0
        else:
            self.stale += 1

        trigger_stale = self.stale >= self.k_stale
        trigger_force = (self.force_guard is not None) and (float(last_f_mean) > float(self.force_guard))
        if trigger_stale or trigger_force:
            self.w = self._fresh()
            self.stale = 0
            self.n_resets += 1
        else:
            eps = torch.randn(28, generator=self.gen, dtype=torch.float32).numpy()
            self.w = self.rho * self.w + math.sqrt(1.0 - self.rho * self.rho) * eps
            self.n_ou_steps += 1
        return self.w.copy()
