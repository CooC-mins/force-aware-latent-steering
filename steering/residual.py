"""Residual steering 模块：obs 条件的可学习 residual + trust-region projection。

残差 Δ 只加在 DDIM 初始噪声上（noise space，shape (B, 28) = 4×7 chunk）。
trust-region projection：每行（每条样本）L2 范数投影到半径 eps 的球内，
并记录投影前后范数、截断率（被投影样本占比）、饱和率（范数达到 eps 容差内的占比）。
投影是映射的一部分（恒生效），而非事后裁剪——保证任何时刻使用的 Δ 都在信任域内。
"""
import torch
import torch.nn as nn


class ResidualSteering(nn.Module):
    """Δ = steering(obs)，shape (B, noise_dim)。

    mode="mlp"  : obs-conditioned MLP，最后一层零初始化（构造时 Δ 恒为 0，
                  保证 zero-residual 与原策略输出逐位一致）。
    mode="param": 无条件可学习向量（广播到 batch），零初始化。
    """

    def __init__(self, obs_dim=23, noise_dim=28, hidden=128, trust_region=0.5,
                 mode="mlp", sat_tol=1e-3):
        super().__init__()
        assert mode in ("mlp", "param")
        self.obs_dim = int(obs_dim)
        self.noise_dim = int(noise_dim)
        self.trust_region = float(trust_region)
        self.mode = mode
        self.sat_tol = float(sat_tol)
        if mode == "mlp":
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, noise_dim),
            )
            # 最后一层零初始化：初始 Δ 恒为 0
            last = self.net[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        else:
            self.delta_param = nn.Parameter(torch.zeros(noise_dim))
        # 累计统计（跨调用）
        self.total_calls = 0
        self.total_truncated = 0
        self.total_saturated = 0
        self.last_stats = {}

    def raw_delta(self, obs):
        if self.mode == "mlp":
            return self.net(obs)
        B = obs.shape[0]
        return self.delta_param.unsqueeze(0).expand(B, -1)

    def forward(self, obs):
        """返回投影后的 Δ（(B, noise_dim)），并更新统计。"""
        raw = self.raw_delta(obs)
        norm = raw.norm(dim=-1)                          # (B,)
        scale = (self.trust_region / norm.clamp_min(1e-12)).clamp(max=1.0)
        proj = raw * scale.unsqueeze(-1)
        truncated = norm > self.trust_region
        saturated = norm >= self.trust_region * (1.0 - self.sat_tol)
        with torch.no_grad():
            self.total_calls += norm.numel()
            self.total_truncated += int(truncated.sum())
            self.total_saturated += int(saturated.sum())
            self.last_stats = {
                "norm_pre_mean": float(norm.mean()),
                "norm_pre_max": float(norm.max()),
                "norm_post_mean": float(proj.norm(dim=-1).mean()),
                "trunc_rate_batch": float(truncated.float().mean()),
                "sat_rate_batch": float(saturated.float().mean()),
            }
        return proj

    def cumulative_stats(self):
        return {
            "total_calls": self.total_calls,
            "trunc_rate": (self.total_truncated / self.total_calls) if self.total_calls else 0.0,
            "sat_rate": (self.total_saturated / self.total_calls) if self.total_calls else 0.0,
        }

    def reset_stats(self):
        self.total_calls = self.total_truncated = self.total_saturated = 0
        self.last_stats = {}
