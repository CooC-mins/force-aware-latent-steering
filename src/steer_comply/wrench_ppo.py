"""Wrench-Memory 球面高斯 PPO（Rung-2，v2 Step 4，2026-12-23）。

依据 docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16 §4.5 实现，彻底杜绝
M2 v1 的两大病灶：
  1. `[-2, 2]^28` 超立方体角落越界（实测 ‖w‖ 均值 6.42，把底座 DP 推入 OOD）；
  2. 从零 28D SAC 的 Q 值过估计 + 零样本冷启动。

机制：
  - 输入 63D = [23D 归一化几何状态, 4 × 10D 接触探测历史]
    （10D = F̄/25N(3) + τ̄/1.5N·m(3) + Δp_eef/0.02m(3) + c_act(1)，与采集口径一致）；
  - 输出 28D 潜空间高斯策略 N(mu(s), diag(sigma^2))，注入冻结底座 BC DP 的
    DDIM 初始噪声通道（4×7 展平）；
  - mu_head 末层零初始化 => Epoch-0 时 mu(s) ≡ 0、sigma = exp(0) = 1.0，
    即严格等价标准高斯先验 N(0, I_28)（M1c 实测该先验恢复率@1 ≈ 29.8%），
    第 0 批采样即含 ~25-30% 正样本，无冷启动；
  - 均值球面软限幅 ‖mu‖_2 <= r_max（tanh 软界，默认 2.5），不会滑入 OOD 角落；
  - log_std 硬夹 [log(0.25), log(1.2)]；
  - PPO 损失附解析 KL( pi || N(0, I) ) 先验正则（kl_coef=0.02）。
"""
import math

import torch
import torch.nn as nn
from torch.distributions import Normal


class SphericalGaussianLatentActorCritic(nn.Module):
    """63D 力螺旋记忆 -> 28D 潜空间高斯策略 + 状态价值（执行书 §4.5 逐字口径）。"""

    OBS_DIM = 63
    ACT_DIM = 28

    def __init__(self, obs_dim: int = 63, act_dim: int = 28,
                 hidden_dim: int = 256, r_max: float = 2.5):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.r_max = float(r_max)
        self.backbone_pi = nn.Sequential(
            nn.LayerNorm(self.obs_dim),
            nn.Linear(self.obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, self.act_dim)
        # 铁律：末层零初始化，保证训练起点在底座 DP 原生高斯分布中心
        nn.init.zeros_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)

        self.log_std = nn.Parameter(torch.zeros(self.act_dim))  # sigma_0 = exp(0) = 1.0

        self.critic = nn.Sequential(
            nn.LayerNorm(self.obs_dim),
            nn.Linear(self.obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _bounded_mu(self, raw_mu: torch.Tensor) -> torch.Tensor:
        # 执行书原稿 scale = r_max*tanh(norm/r_max)/(norm+1e-6) 在 raw_mu==0 精确原点处
        # scale=0 且 Jacobian ∂mu/∂raw_mu == 0，导致零初始化 mu_head 策略梯度自锁（CL-002）。
        # 改为 tanh(x)/x 的可去奇点形式：x=0 处取泰勒展开 1-x²/3，value=1 且 dscale/dx=0，
        # 原点雅可比严格为 I；||mu|| = r_max*tanh(||raw_mu||/r_max) < r_max 严格成立。
        norm = torch.linalg.norm(raw_mu, dim=-1, keepdim=True)
        x = norm / self.r_max
        scale = torch.where(
            x > 1e-6,
            torch.tanh(x) / torch.clamp(x, min=1e-6),
            1.0 - (x * x) / 3.0,
        )
        return raw_mu * scale

    def forward(self, obs: torch.Tensor):
        h = self.backbone_pi(obs)
        mu = self._bounded_mu(self.mu_head(h))
        std = torch.exp(torch.clamp(self.log_std, min=math.log(0.25), max=math.log(1.2)))
        dist = Normal(mu, std)
        val = self.critic(obs).squeeze(-1)
        return dist, val

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @staticmethod
    def kl_to_standard_normal(dist: Normal) -> torch.Tensor:
        """与底座 DP 标准高斯先验 N(0, I) 的解析 KL（逐维求和后对 batch 取均值）。"""
        var = dist.scale.pow(2)
        kl_per_dim = 0.5 * (var + dist.loc.pow(2) - 1.0 - torch.log(var + 1e-8))
        return kl_per_dim.sum(dim=-1).mean()

    def sample_seeded(self, obs: torch.Tensor, generator: torch.Generator):
        """用显式 per-episode Generator 采样（DeepSeek 契约：每快照 episode 显式 seed）。

        采样在 CPU 上以 generator 完成再搬到 obs 所在设备，保证与 cuDNN/全局流无关、
        可逐位复现。返回 (w, log_prob, value)。
        """
        dist, val = self.forward(obs)
        eps = torch.randn(dist.loc.shape, generator=generator, dtype=torch.float32)
        eps = eps.to(dist.loc.device)
        w = dist.loc + dist.scale * eps
        logp = dist.log_prob(w).sum(dim=-1)
        return w, logp, val

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor):
        """评估口径：取均值 mu(s)（有界），不采样。"""
        dist, val = self.forward(obs)
        return dist.loc, val
